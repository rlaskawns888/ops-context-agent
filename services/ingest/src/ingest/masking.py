"""PII 마스킹 v2 — 임베딩·LLM 추출 전에 개인정보를 토큰으로 치환한다.

정규식은 회사 개인정보 형식 규정과 흔한 표기 변형만 보고 만든다
(정답 라벨·평가 문장에 맞춘 튜닝 없음).
- email: 사내 도메인 `opsctx.example`(서브도메인 포함), 대소문자 무시, 로컬파트 `+ . - _` 허용
- internal_ip: 사설 대역 IPv4 (10/8, 172.16/12, 192.168/16)만. 바로 앞에 버전 표현이 있으면 제외
- phone: 휴대폰 010 (구분자 `-`/공백/`.`/없음), `+82` 국제 표기, 지역번호(괄호 유무)
- employee_no: 입사연도(19xx/20xx) 4자리 + 일련번호 3자리. 구분자(`-`/공백) 형식은 그대로,
  붙여쓴 7자리는 앞에 사번 키워드가 있고 뒤에 금액·수량 단위가 없을 때만
- pc_name: `PC-` + 7자리 숫자, 대소문자 무시

v1 대비 변경 이유는 EXP-001 (스트레스셋 형식 변형 미대응·문맥 없는 7자리/10.x 오탐).

적용 순서는 email → ip → phone → emp_no → pc. 먼저 잡힌 구간과 겹치는 후보는 버린다.
문맥 조건에 걸린 후보는 구간을 차지하지 않는다.
raw를 재귀 순회하며 문자열 값에 적용하고, 구조 필드(ID·상태·날짜 등)는 키로 제외한다.

로그(MaskHit)에는 위치와 원래 값의 HMAC-SHA256(키: PII_HASH_KEY)만 남기고 원래 값 자체는
저장하지 않는다. 키 없는 SHA256은 짧은 PII(전화·사번)를 전수 대입으로 되돌릴 수 있어 쓰지 않는다.
field_path 표기: `title`, `messages[3].text`, `agenda[0]`, `action_items[1].task`.
"""

import copy
import hashlib
import hmac
import re
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from typing import Any

from ingest.models import Document, content_hash

VERSION = "v2"  # 평가 결과 파일 이름·기록에 쓰는 마스킹 규칙 버전

# 구조 필드 — 이 키의 값(하위 전체)은 마스킹하지 않는다
STRUCTURAL_KEYS: frozenset[str] = frozenset(
    {
        "doc_id",
        "source_type",
        "created_at",
        "author_user_ids",
        "channel",
        "slack_user_id",
        "ts",
        "ticket_no",
        "category",
        "status",
        "requester_user_id",
        "assignee_user_id",
        "resolved_at",
        "user_id",
        "version",
        "updated_at",
        "meeting_date",
        "attendees",
        "owner_user_id",
        "due_date",
    }
)

_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
# 경계: 앞뒤가 숫자/영문/`._-`로 이어지면 다른 토큰(코드·ID·URL)의 일부로 본다.
# 한글은 \w라서 \b를 쓰지 않는다 → 값 뒤에 한글 조사가 바로 붙어도 매칭된다.
_L = r"(?<![0-9A-Za-z_.\-])"
_R = r"(?![0-9A-Za-z_\-]|\.[0-9A-Za-z])"
# 국내 지역번호: 서울 02, 경기·인천·강원 031~033, 충청 041~044, 경상 051~055, 전라·제주 061~064
_AREA = r"(?:2|3[1-3]|4[1-4]|5[1-5]|6[1-4])"

# 버전 표기 단서. `v`·`ver`는 단독 단어일 때만 (VPN·server 같은 단어 속 v는 제외)
_VERSION_CUE = re.compile(r"(?:버전|(?<![a-z])ver(?:sion)?|(?<![a-z])v)(?![a-z])", re.IGNORECASE)
# 사번을 가리키는 일반 용어 (도메인 상식으로 정의, 평가 문장에서 가져오지 않음)
_EMP_CUE = re.compile(
    r"사번|(?:임?직원|사원|인사)\s?번호|사원\s?코드|employee\s?(?:no|id|number)|emp\.?\s?(?:no|id)",
    re.IGNORECASE,
)
# 숫자 바로 뒤의 금액·수량 단위
_UNIT_AFTER = re.compile(r"[원개건대]")
VERSION_WINDOW = 10  # 버전 단서를 찾는 IP 앞 글자 수
EMP_CUE_WINDOW = 15  # 사번 키워드를 찾는 7자리 숫자 앞 글자 수

Accept = Callable[[str, int, int], bool]  # (text, start, end) -> 채택 여부


def _not_after_version(text: str, s: int, e: int) -> bool:
    return _VERSION_CUE.search(text, max(0, s - VERSION_WINDOW), s) is None


def _emp_cue_and_no_unit(text: str, s: int, e: int) -> bool:
    if _UNIT_AFTER.match(text, e):
        return False
    return _EMP_CUE.search(text, max(0, s - EMP_CUE_WINDOW), s) is not None


@dataclass(frozen=True)
class Rule:
    pii_type: str
    token: str
    pattern: re.Pattern[str]
    accept: Accept | None = None  # 문맥 조건. None이면 정규식 매칭만으로 채택


def _re(body: str, flags: int = 0) -> re.Pattern[str]:
    return re.compile(_L + body + _R, flags)


# 리스트 순서가 적용 순서 (같은 유형 안에서도 앞 규칙이 우선)
RULES: tuple[Rule, ...] = (
    # 메일 주소는 대소문자 구분이 없고, 부서별 서브도메인과 `+태그`·`.`·`-`·`_` 로컬파트가 흔하다.
    # 로컬파트 전체를 한 구간으로 잡아야 `+태그` 앞부분이 노출되지 않는다
    Rule(
        "email",
        "[EMAIL]",
        _re(r"[a-z0-9._+-]+@(?:[a-z0-9-]+\.)*opsctx\.example", re.IGNORECASE),
    ),
    # 사설 대역만 PII. `10.x.x.x` 형태 버전 번호(버전 10.4.2.1)는 앞 단서로 걸러낸다
    Rule(
        "internal_ip",
        "[IP]",
        _re(
            r"(?:10\."
            + rf"{_OCTET}\.{_OCTET}\.{_OCTET}"
            + r"|172\.(?:1[6-9]|2\d|3[01])\."
            + rf"{_OCTET}\.{_OCTET}"
            + r"|192\.168\."
            + rf"{_OCTET}\.{_OCTET})"
        ),
        _not_after_version,
    ),
    # 국제 표기는 국가번호 뒤 맨 앞 0을 뺀다 (+82 10-…, +82 2-…). 국가번호 뒤 구분자는 생략되기도
    Rule("phone", "[PHONE]", _re(rf"\+82[-. ]?(?:10|{_AREA})[-. ]?\d{{3,4}}[-. ]?\d{{4}}")),
    # 지역번호를 괄호로 감싸면 뒤 공백은 있을 수도 없을 수도 있다: (02) 1234-5678, (031)123-4567
    Rule("phone", "[PHONE]", _re(rf"\(0{_AREA}\) ?\d{{3,4}}[-. ]\d{{4}}")),
    # 괄호 없는 지역번호는 구분자가 있을 때만 (붙여쓴 9~10자리 숫자는 다른 번호와 구별이 안 된다)
    Rule("phone", "[PHONE]", _re(rf"0{_AREA}(?P<s>[-. ])\d{{3,4}}(?P=s)\d{{4}}")),
    # 휴대폰 010은 구분자가 `-`·공백·`.`·없음 중 하나로 일관되게 쓰인다. 010+8자리는 붙여 써도 고유
    # (011 등 구형 식별번호는 2021년 종료돼 제외 — 기존 테스트의 비대상 형식)
    Rule("phone", "[PHONE]", _re(r"010(?P<s>[-. ]?)\d{4}(?P=s)\d{4}")),
    # 입사연도-일련번호 사이 구분자 표기는 형식 자체가 사번 고유라 문맥 없이 잡는다
    Rule("employee_no", "[EMP_NO]", _re(r"(?:19|20)\d{2}[- ]\d{3}")),
    # 붙여쓴 7자리는 주문번호·재고번호·금액과 모양이 같아서 사번 키워드가 앞에 있을 때만,
    # 뒤에 단위(원·개·건·대)가 붙으면 금액·수량이라 제외한다
    Rule("employee_no", "[EMP_NO]", _re(r"(?:19|20)\d{5}"), _emp_cue_and_no_unit),
    # 장비명은 소문자로 적는 경우가 많다
    Rule("pc_name", "[PC]", _re(r"PC-\d{7}", re.IGNORECASE)),
)
TOKENS: dict[str, str] = {r.pii_type: r.token for r in RULES}
PII_TYPES: tuple[str, ...] = tuple(TOKENS)


@dataclass(frozen=True)
class MaskHit:
    doc_id: str
    field_path: str
    pii_type: str
    start: int  # 마스킹 전 텍스트 기준 위치
    end: int
    value_hmac: str  # HMAC-SHA256(key, value) hex

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MaskedDocument(Document):
    masked_hash: str  # 마스킹 후 raw의 content_hash (content_hash는 원본 기준 그대로)


def value_hmac(key: bytes, value: str) -> str:
    if not key:
        raise ValueError("HMAC 키가 비어 있습니다")
    return hmac.new(key, value.encode("utf-8"), hashlib.sha256).hexdigest()


def find_pii(text: str) -> list[tuple[str, int, int]]:
    """(pii_type, start, end) 목록, 위치순. 먼저 적용한 규칙과 겹치는 후보는 버린다."""
    taken: list[tuple[str, int, int]] = []
    for rule in RULES:
        for m in rule.pattern.finditer(text):
            s, e = m.span()
            if rule.accept is not None and not rule.accept(text, s, e):
                continue
            if all(e <= ts or s >= te for _, ts, te in taken):
                taken.append((rule.pii_type, s, e))
    return sorted(taken, key=lambda x: x[1])


def mask_text(text: str) -> tuple[str, list[tuple[str, int, int]]]:
    spans = find_pii(text)
    out: list[str] = []
    pos = 0
    for pii_type, s, e in spans:
        out.append(text[pos:s])
        out.append(TOKENS[pii_type])
        pos = e
    out.append(text[pos:])
    return "".join(out), spans


def _walk(node: Any, path: str) -> Iterator[tuple[str, Any, Any]]:
    """(field_path, 부모 컨테이너, 키/인덱스) — 구조 필드를 뺀 문자열 값만."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k in STRUCTURAL_KEYS:
                continue
            child = f"{path}.{k}" if path else k
            if isinstance(v, str):
                yield child, node, k
            else:
                yield from _walk(v, child)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            child = f"{path}[{i}]"
            if isinstance(v, str):
                yield child, node, i
            else:
                yield from _walk(v, child)


def mask_raw(doc_id: str, raw: dict[str, Any], key: bytes) -> tuple[dict[str, Any], list[MaskHit]]:
    """raw 사본을 마스킹해 (새 raw, 로그)를 돌려준다. 입력은 바꾸지 않는다."""
    masked = copy.deepcopy(raw)
    hits: list[MaskHit] = []
    for field_path, parent, slot in list(_walk(masked, "")):
        text = parent[slot]
        new_text, spans = mask_text(text)
        if not spans:
            continue
        parent[slot] = new_text
        hits += [
            MaskHit(doc_id, field_path, t, s, e, value_hmac(key, text[s:e])) for t, s, e in spans
        ]
    return masked, hits


def mask_document(doc: Document, key: bytes) -> tuple[MaskedDocument, list[MaskHit]]:
    raw, hits = mask_raw(doc.doc_id, doc.raw, key)
    title = raw.get("title") if "title" in raw else doc.title
    masked = MaskedDocument(
        **{**doc.model_dump(), "title": title, "raw": raw},
        masked_hash=content_hash(raw),
    )
    return masked, hits
