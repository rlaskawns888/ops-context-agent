"""검색 평가셋 질문 생성 프롬프트와 LLM 출력 스키마.

입력은 gold YAML(dict)과 world 시스템 이름뿐이다. data/raw 원문은 이 모듈에 들어오지 않는다.
- 질문 프롬프트: gold에서 id·render_as·evidence를 뺀 요약만 넣는다 (메타 노출·근거 문장 복사 방지).
- no_answer 프롬프트: 카테고리 설명 + world 시스템 이름(제외 목록) + 재시도 시 금지 명사.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

PROMPT_VERSION = "v1"

QType = Literal["base", "variant", "no_answer"]
VariantStyle = Literal["alias", "colloquial", "symptom"]

NO_ANSWER_CATEGORIES: dict[str, str] = {
    "general_affairs": (
        "IT가 아닌 총무·인사·재무성 사내 문의 (예: 법인카드, 주차 등록, 사원증, 회의실 예약, "
        "택배·우편, 경조사 지원, 출장비 정산 같은 주제)"
    ),
    "unknown_it": (
        "IT 문의이지만 아래 '이미 있는 시스템'에 없는 다른 사내 시스템·도구·장비에 관한 문의 "
        "(예: 화상회의 장비, 프린터·복합기, 사내 위키, 전자결재 양식, 모바일 단말 관리 같은 주제)"
    ),
}


# ---------------------------------------------------------------------------
# 출력 스키마 (strict)
# ---------------------------------------------------------------------------


class GeneratedQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(description="직원이 Slack 헬프데스크에 올리는 한국어 질문 (1~2문장)")


class NoAnswerItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(description="직원이 Slack 헬프데스크에 올리는 한국어 질문 (1~2문장)")
    key_terms: list[str] = Field(
        description="질문의 핵심 명사 1~3개 (질문에 실제로 쓰인 표기 그대로)"
    )


class NoAnswerBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[NoAnswerItem]


# ---------------------------------------------------------------------------
# gold 요약
# ---------------------------------------------------------------------------

_DROP_KEYS = {"id", "render_as", "evidence"}


def _strip(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip(v) for k, v in value.items() if k not in _DROP_KEYS}
    if isinstance(value, list):
        return [_strip(v) for v in value]
    return value


def gold_brief(gold: dict[str, Any]) -> dict[str, Any]:
    """프롬프트에 넣을 gold 요약: id·render_as·evidence 제거. 관계는 (source, type, target)만."""
    brief = _strip(gold)
    brief["relations"] = [
        f"{r['source_name']} -{r['relation_type']}-> {r['target_name']}"
        for r in gold.get("relations") or []
    ]
    return brief


def error_codes(gold: dict[str, Any]) -> list[str]:
    return [
        e["code"] for e in gold.get("entities") or [] if e.get("type") == "Error" and e.get("code")
    ]


# ---------------------------------------------------------------------------
# 질문 프롬프트
# ---------------------------------------------------------------------------

_COMMON_RULES = """\
규칙
- 사내 직원이 Slack IT 헬프데스크 채널에 올리는 한국어 질문 1문장(최대 2문장)만 만든다.
- 직원은 답을 모르는 상태다. 지식의 결론(해결 방법·정책 결과)을 질문에 미리 쓰지 않는다.
- 지식 설명 문장을 그대로 옮기거나 거의 그대로 바꿔 쓰지 않는다. 직원 자신의 상황에서 묻는다.
- 지식 번호, 문서 번호, 'gold', '지식', '시나리오' 같은 메타 정보를 쓰지 않는다.
- 정책 관련 질문은 '지금 기준'으로 묻는다. 날짜·연도·'예전에는' 같은 과거 시점을 넣지 않는다.
"""

_STYLE_RULES: dict[str, str] = {
    "base": (
        "말투: 평범하고 정중한 업무 문의. 시스템·오류 이름은 지식에 나온 정식 이름을 써도 된다."
    ),
    "alias": (
        "말투: 정중한 문의. 시스템·권한·그룹·오류를 정식 이름(canonical_name) 대신 "
        "aliases에 있는 다른 이름이나 약칭으로 부른다. aliases가 없는 것은 자연스러운 약칭을 쓴다."
    ),
    "colloquial": (
        "말투: 바쁜 직원이 Slack에 급하게 쓰는 두서없는 구어체 (반말·줄임말·'ㅠㅠ' 정도 허용). "
        "상황 설명이 앞뒤 섞여도 된다."
    ),
    "symptom": (
        "말투: 정중한 문의. 오류 코드(예: E-123)와 오류 이름을 절대 쓰지 않고, "
        "화면에서 겪는 증상만 설명한다."
    ),
}


def build_question_messages(
    gold: dict[str, Any], qtype: QType, style: VariantStyle | None
) -> list[dict[str, str]]:
    if qtype == "no_answer":
        raise ValueError("no_answer는 build_no_answer_messages를 쓴다")
    key = "base" if qtype == "base" else style
    if key not in _STYLE_RULES:
        raise ValueError(f"알 수 없는 변형 방식: {style!r}")
    system = (
        "너는 사내 IT 헬프데스크 검색 평가용 질문을 만드는 도우미다.\n"
        "주어진 사내 IT 지식 하나에 대해, 이 지식을 찾아야 답할 수 있는 직원 질문을 만든다.\n\n"
        + _COMMON_RULES
        + "- "
        + _STYLE_RULES[key]
    )
    user = "지식 (YAML을 JSON으로 옮긴 것):\n" + json.dumps(
        gold_brief(gold), ensure_ascii=False, indent=1, default=str
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ---------------------------------------------------------------------------
# no_answer 프롬프트
# ---------------------------------------------------------------------------


def build_no_answer_messages(
    category: str,
    n: int,
    world_system_names: list[str],
    banned_terms: list[str],
    existing_questions: list[str],
) -> list[dict[str, str]]:
    if category not in NO_ANSWER_CATEGORIES:
        raise ValueError(f"알 수 없는 no_answer 카테고리: {category!r}")
    system = (
        "너는 사내 IT 헬프데스크 검색 평가용 '답이 없는 질문'을 만드는 도우미다.\n"
        "사내 헬프데스크에 올라올 법하지만, "
        "회사 IT 지식 문서에는 답이 없는 주제의 질문을 만든다.\n\n"
        "규칙\n"
        "- 사내 직원이 Slack 헬프데스크 채널에 올리는 한국어 질문 1문장(최대 2문장).\n"
        "- 아래 '이미 있는 시스템'의 이름·별칭·관련 기능(계정, 로그인, 인증, VPN, 메일 등)을 "
        "질문에 쓰지 않는다.\n"
        "- 오류 코드(E-123 같은 형식)를 쓰지 않는다.\n"
        "- key_terms에는 질문 주제를 나타내는 핵심 명사 1~3개를 질문에 쓴 표기 그대로 넣는다.\n"
        "- 질문끼리 주제가 겹치지 않게 한다."
    )
    lines = [
        f"카테고리: {NO_ANSWER_CATEGORIES[category]}",
        f"만들 개수: {n}",
        "이미 있는 시스템: " + ", ".join(world_system_names),
    ]
    if banned_terms:
        lines.append("쓰면 안 되는 명사 (사내 문서에 이미 등장): " + ", ".join(banned_terms))
    if existing_questions:
        lines.append("이미 만든 질문 (주제 겹치지 않게):\n- " + "\n- ".join(existing_questions))
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n".join(lines)}]
