import copy
import hashlib
import json

import pytest

from ingest.config import IngestSettings
from ingest.masking import (
    STRUCTURAL_KEYS,
    find_pii,
    mask_document,
    mask_raw,
    mask_text,
    value_hmac,
)
from ingest.models import Document, content_hash
from ingest.run import run_step

KEY = b"test-pii-hash-key"


def _types(text: str) -> list[tuple[str, str]]:
    return [(t, text[s:e]) for t, s, e in find_pii(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # phone
        ("연락은 010-1234-5678 번호로 부탁드려요.", [("phone", "010-1234-5678")]),
        ("급하시면 휴대폰(010-9876-0001)으로 연락 주세요.", [("phone", "010-9876-0001")]),
        # email
        (
            "메일은 kim.minsu@opsctx.example로 보내주시면 됩니다.",
            [("email", "kim.minsu@opsctx.example")],
        ),
        (
            "처리되면 메일(lee_01@opsctx.example)로 알려주세요.",
            [("email", "lee_01@opsctx.example")],
        ),
        # employee_no
        ("사번 2019001입니다.", [("employee_no", "2019001")]),
        ("확인용으로 사번 남깁니다: 2023117", [("employee_no", "2023117")]),
        # internal_ip (사설 3대역)
        ("제 PC IP는 10.46.240.152입니다.", [("internal_ip", "10.46.240.152")]),
        ("현재 할당된 IP 주소: 192.168.0.15", [("internal_ip", "192.168.0.15")]),
        ("내부 IP 172.20.1.9 확인", [("internal_ip", "172.20.1.9")]),
        # pc_name
        ("PC 이름은 PC-6514678입니다.", [("pc_name", "PC-6514678")]),
        ("원격 지원 필요하시면 제 PC(PC-1000000)로 접속해 주세요.", [("pc_name", "PC-1000000")]),
    ],
)
def test_detects_each_type(text, expected):
    assert _types(text) == expected


def test_multiple_types_in_one_text_masked_with_tokens():
    text = "제 PC명은 PC-1234567입니다. 메일(a.b@opsctx.example), 번호 010-1111-2222, 사번 2020005"
    masked, spans = mask_text(text)
    assert masked == "제 PC명은 [PC]입니다. 메일([EMAIL]), 번호 [PHONE], 사번 [EMP_NO]"
    assert [t for t, _, _ in spans] == ["pc_name", "email", "phone", "employee_no"]
    for _, s, e in spans:  # 위치는 마스킹 전 텍스트 기준
        assert text[s:e] in {"PC-1234567", "a.b@opsctx.example", "010-1111-2222", "2020005"}


@pytest.mark.parametrize(
    "text",
    [
        "VPN 접속 시 E-102 오류가 뜹니다",
        "티켓 SR-20251209-0001 참고",
        "2026-06-03 09:12에 발생",
        "2026-06-03T09:12:00",
        "버전 1.0, 2.1 배포",
        "공인 IP 8.8.8.8, 203.0.113.5, 172.32.0.1, 192.169.1.1 은 제외",
        "20251209 일자 로그",
        "PC-12345 는 형식 밖",
        "외부 메일 someone@gmail.com",
        "011-1234-5678",
    ],
)
def test_no_false_positive(text):
    masked, spans = mask_text(text)
    assert spans == [] and masked == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # phone: 010 구분자 변형
        ("연락처 010 1234 5678 입니다", [("phone", "010 1234 5678")]),
        ("연락처 010.1234.5678 입니다", [("phone", "010.1234.5678")]),
        ("연락처 01012345678 입니다", [("phone", "01012345678")]),
        ("번호는 01012345678로 주세요", [("phone", "01012345678")]),  # 조사 바로 붙음
        # phone: +82 (10 앞 0 생략)
        ("해외에서는 +82-10-1234-5678 로", [("phone", "+82-10-1234-5678")]),
        ("해외에서는 +82 10 1234 5678 로", [("phone", "+82 10 1234 5678")]),
        ("해외에서는 +821012345678 로", [("phone", "+821012345678")]),
        ("대표번호 +82-2-123-4567 입니다", [("phone", "+82-2-123-4567")]),
        # phone: 지역번호 괄호 유무
        ("사무실 (02) 1234-5678 입니다", [("phone", "(02) 1234-5678")]),
        ("사무실 (031)123-4567 입니다", [("phone", "(031)123-4567")]),
        ("사무실 02-1234-5678 입니다", [("phone", "02-1234-5678")]),
        ("사무실 051.123.4567 입니다", [("phone", "051.123.4567")]),
        # email: 대소문자·서브도메인·로컬파트 기호
        ("메일 KIM.MINSU@OPSCTX.EXAMPLE 입니다", [("email", "KIM.MINSU@OPSCTX.EXAMPLE")]),
        ("메일 kim@OpsCtx.Example 입니다", [("email", "kim@OpsCtx.Example")]),
        ("메일 kim@it.opsctx.example 입니다", [("email", "kim@it.opsctx.example")]),
        ("메일 kim@a.b.opsctx.example 입니다", [("email", "kim@a.b.opsctx.example")]),
        ("메일 kim-lee_01.x@opsctx.example 입니다", [("email", "kim-lee_01.x@opsctx.example")]),
        # employee_no: 구분자 형식
        ("대상자 2019-001 확인", [("employee_no", "2019-001")]),
        ("대상자 2019 001 확인", [("employee_no", "2019 001")]),
        ("사번:2019001", [("employee_no", "2019001")]),
        ("사원번호는 2019001입니다", [("employee_no", "2019001")]),
        ("임직원번호 2019001", [("employee_no", "2019001")]),
        # pc_name: 대소문자 무시
        ("장비 pc-1234567 입니다", [("pc_name", "pc-1234567")]),
        ("장비 Pc-1234567에서 오류", [("pc_name", "Pc-1234567")]),
        # internal_ip: 버전 단어가 아닌 v 포함 단어(VPN)는 제외 조건에 걸리지 않음
        ("VPN 서버 10.1.2.3 접속 불가", [("internal_ip", "10.1.2.3")]),
    ],
)
def test_v2_format_variants(text, expected):
    assert _types(text) == expected


def test_email_plus_tag_masked_as_whole_address():
    text = "메일 taehoon90+vpn@opsctx.example 로 보내주세요"
    masked, spans = mask_text(text)
    assert masked == "메일 [EMAIL] 로 보내주세요"
    assert _types(text) == [("email", "taehoon90+vpn@opsctx.example")]


@pytest.mark.parametrize(
    "text",
    [
        "버전 10.4.2.1",
        "클라이언트 버전은 10.12.0.8 입니다",
        "ver 10.4.2.1 배포",
        "v 10.4.2.1 배포",
        "주문번호 2019001",
        "2050000원",
        "사번 확인 후 2050000원 정산",  # 키워드가 있어도 금액 단위면 제외
        "재고 2019001개",
        "2019001",  # 키워드 없는 7자리
        "kim@opsctx.example.com",  # 사내 도메인 뒤에 더 이어지면 다른 도메인
        "A2019-001 코드",  # 앞이 영문이면 경계 위반
        "010-1234-56789",  # 뒤가 숫자면 경계 위반
        "pc-12345678",
        "0101234-5678",  # 구분자가 일관되지 않음
        "021234567 번호",  # 괄호·구분자 없는 지역번호
    ],
)
def test_v2_context_and_boundary_negatives(text):
    masked, spans = mask_text(text)
    assert spans == [] and masked == text


def test_employee_keyword_masks_seven_digits():
    assert mask_text("사번 2019001")[0] == "사번 [EMP_NO]"
    assert mask_text("주문번호 2019001")[0] == "주문번호 2019001"


def test_employee_keyword_window_is_limited():
    far = "사번 문의드립니다. 다른 건으로 2019001"  # 키워드가 15자보다 앞
    assert find_pii(far) == []


def _ticket_doc() -> Document:
    raw = {
        "doc_id": "TK-0009",
        "source_type": "ticket",
        "created_at": "2025-12-09T09:50:00",
        "title": "VPN 오류 (연락처 010-2222-3333)",
        "author_user_ids": ["U0154", "U0076"],
        "ticket_no": "SR-20251209-0009",
        "category": "네트워크",
        "status": "RESOLVED",
        "requester_user_id": "U0154",
        "assignee_user_id": "U0076",
        "resolved_at": "2025-12-09T10:15:00",
        "description": "E-102 오류입니다. 제 PC IP는 10.1.2.3입니다.",
        "comments": [
            {"user_id": "U0076", "created_at": "2025-12-09T09:58:00", "text": "확인"},
            {
                "user_id": "U0154",
                "created_at": "2025-12-09T10:00:00",
                "text": "사번 2019001입니다.",
            },
        ],
        "resolution": "재설치",
    }
    return Document(
        doc_id="TK-0009",
        source_type="ticket",
        created_at="2025-12-09",
        title=raw["title"],
        raw=raw,
        content_hash=content_hash(raw),
    )


def test_mask_document_paths_hashes_and_structure():
    doc = _ticket_doc()
    original_raw = copy.deepcopy(doc.raw)

    masked, hits = mask_document(doc, KEY)

    assert doc.raw == original_raw  # 입력 불변
    assert [(h.field_path, h.pii_type) for h in hits] == [
        ("title", "phone"),
        ("description", "internal_ip"),
        ("comments[1].text", "employee_no"),
    ]
    assert masked.raw["description"] == "E-102 오류입니다. 제 PC IP는 [IP]입니다."
    assert masked.raw["comments"][1]["text"] == "사번 [EMP_NO]입니다."
    assert masked.title == masked.raw["title"] == "VPN 오류 (연락처 [PHONE])"
    assert masked.content_hash == doc.content_hash
    assert masked.masked_hash == content_hash(masked.raw) != doc.content_hash


def test_structural_fields_unchanged_even_if_pii_like():
    raw = {
        "doc_id": "SL-2019001",
        "source_type": "slack",
        "created_at": "2026-06-03T09:12:00",
        "title": "t",
        "author_user_ids": ["2019001"],
        "channel": "#it-helpdesk",
        "messages": [{"slack_user_id": "PC-1234567", "ts": "2026-06-03T09:12:00", "text": "hi"}],
        "version": "10.0.0.1",
    }
    masked, hits = mask_raw("SL-2019001", raw, KEY)
    assert hits == [] and masked == raw
    assert {"doc_id", "ticket_no", "status", "category", "ts"} <= STRUCTURAL_KEYS


def test_list_of_strings_field_path():
    raw = {"agenda": ["안건", "담당 010-1234-5678"], "action_items": [{"task": "PC-7654321 교체"}]}
    _, hits = mask_raw("MN-001", raw, KEY)
    assert [(h.field_path, h.pii_type) for h in hits] == [
        ("agenda[1]", "phone"),
        ("action_items[0].task", "pc_name"),
    ]


def test_mask_step_writes_outputs_without_original_values(tmp_path):
    doc = _ticket_doc()
    load_dir = tmp_path / "out" / "01_load"
    load_dir.mkdir(parents=True)
    (load_dir / "documents.jsonl").write_text(doc.model_dump_json() + "\n", encoding="utf-8")
    settings = _settings(tmp_path, KEY.decode())

    summary = run_step("mask", settings)

    assert summary["documents"] == 1 and summary["masked_documents"] == 1
    assert summary["by_type"] == {
        "email": 0,
        "internal_ip": 1,
        "phone": 1,
        "employee_no": 1,
        "pc_name": 0,
    }
    out = tmp_path / "out" / "02_mask"
    docs_text = (out / "documents.jsonl").read_text("utf-8")
    log_text = (out / "mask_log.jsonl").read_text("utf-8")
    rows = [json.loads(line) for line in log_text.splitlines()]
    assert set(rows[0]) == {"doc_id", "field_path", "pii_type", "start", "end", "value_hmac"}
    for value in ("010-2222-3333", "10.1.2.3", "2019001"):
        assert value not in log_text
        assert value not in docs_text
    assert "masked_hash" in json.loads(docs_text)


def test_mask_step_requires_load_output(tmp_path):
    settings = _settings(tmp_path, KEY.decode())
    with pytest.raises(FileNotFoundError, match="load"):
        run_step("mask", settings)


def _settings(tmp_path, key: str | None) -> IngestSettings:
    kwargs = {} if key is None else {"PII_HASH_KEY": key}
    return IngestSettings(
        _env_file=None, raw_dir=tmp_path / "raw", out_dir=tmp_path / "out", **kwargs
    )


@pytest.mark.parametrize("key", [None, ""])
def test_mask_step_fails_without_key(tmp_path, monkeypatch, key):
    monkeypatch.delenv("PII_HASH_KEY", raising=False)
    load_dir = tmp_path / "out" / "01_load"
    load_dir.mkdir(parents=True)
    (load_dir / "documents.jsonl").write_text(_ticket_doc().model_dump_json() + "\n", "utf-8")

    with pytest.raises(ValueError, match="PII_HASH_KEY"):
        run_step("mask", _settings(tmp_path, key))
    assert not (tmp_path / "out" / "02_mask").exists()


def test_pii_hash_key_read_from_env(monkeypatch):
    monkeypatch.setenv("PII_HASH_KEY", "from-env")
    settings = IngestSettings(_env_file=None)
    assert settings.require_pii_hash_key() == b"from-env"
    assert "from-env" not in repr(settings)  # SecretStr


def test_hmac_same_key_same_value_different_key_different_value():
    value = "010-1234-5678"
    assert value_hmac(KEY, value) == value_hmac(KEY, value)
    assert value_hmac(KEY, value) != value_hmac(b"other-key", value)
    assert value_hmac(KEY, value) != value_hmac(KEY, "010-1234-5679")
    assert value_hmac(KEY, value) != hashlib.sha256(value.encode()).hexdigest()  # 키 없는 해시 아님
    with pytest.raises(ValueError):
        value_hmac(b"", value)


def test_mask_log_hmac_depends_on_key():
    raw = {"text": "번호 010-1234-5678"}
    (_, [a]), (_, [b]), (_, [c]) = (
        mask_raw("D", raw, KEY),
        mask_raw("D", raw, KEY),
        mask_raw("D", raw, b"other-key"),
    )
    assert a.value_hmac == b.value_hmac == value_hmac(KEY, "010-1234-5678")
    assert a.value_hmac != c.value_hmac
