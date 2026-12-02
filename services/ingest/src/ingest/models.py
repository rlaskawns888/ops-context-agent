"""적재 파이프라인 공통 문서 모델과 소스별 원천 레코드 스키마.

`Document.raw`는 원본 레코드를 그대로 보존한다. 마스킹 단계가 `messages[3].text` 같은
field_path로 원본 필드에 접근하므로, 스키마 검증은 통과 여부만 판단하고 raw를 바꾸지 않는다.
"""

import hashlib
import json
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

SourceType = Literal["slack", "ticket", "guide", "minutes"]
SOURCE_TYPES: tuple[SourceType, ...] = ("slack", "ticket", "guide", "minutes")


class Document(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    source_type: SourceType
    created_at: date
    title: str | None
    raw: dict[str, Any]
    content_hash: str


def content_hash(raw: dict[str, Any]) -> str:
    """raw를 키 정렬 JSON으로 직렬화한 SHA256 (캐시·중복 판단용)."""
    payload = json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---- 소스별 원천 레코드 스키마 (검증 전용; 추가 필드는 허용) ----


class _RawBase(BaseModel):
    model_config = ConfigDict(extra="allow", strict=False)

    doc_id: str
    source_type: SourceType
    created_at: datetime
    title: str | None
    author_user_ids: list[str]


class SlackMessage(BaseModel):
    slack_user_id: str
    ts: datetime
    text: str


class RawSlack(_RawBase):
    source_type: Literal["slack"]
    channel: str
    messages: list[SlackMessage]


class TicketComment(BaseModel):
    user_id: str
    created_at: datetime
    text: str


class RawTicket(_RawBase):
    source_type: Literal["ticket"]
    ticket_no: str
    category: str
    status: str
    requester_user_id: str
    assignee_user_id: str | None
    resolved_at: datetime | None
    description: str
    comments: list[TicketComment]
    resolution: str | None


class RawGuide(_RawBase):
    source_type: Literal["guide"]
    version: str
    updated_at: date
    body: str


class ActionItem(BaseModel):
    owner_user_id: str
    task: str
    due_date: date | None


class RawMinutes(_RawBase):
    source_type: Literal["minutes"]
    meeting_date: date
    attendees: list[str]
    agenda: list[str]
    discussion: str
    decisions: list[str]
    action_items: list[ActionItem]


RAW_SCHEMAS: dict[SourceType, type[_RawBase]] = {
    "slack": RawSlack,
    "ticket": RawTicket,
    "guide": RawGuide,
    "minutes": RawMinutes,
}


# ---- 청크 ----


class Chunk(BaseModel):
    """검색·LLM 추출 단위. text는 머리말 1줄을 포함한다."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str  # {doc_id}#{seq}
    doc_id: str
    source_type: SourceType
    created_at: date
    title: str | None
    section: str | None  # guide만 (병합 시 "개요 / 증상"), 그 외 None
    seq: int
    text: str
    token_count: int  # cl100k_base, 머리말 포함
    chunk_hash: str  # SHA256(text)
    meta: dict[str, Any]  # 원본 식별자 (본문에 넣지 않는 user_id 등)
