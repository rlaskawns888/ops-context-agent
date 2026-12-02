"""마스킹된 문서 → 텍스트 렌더링 → 완전 중복 제거 → 청크.

렌더링 규칙 (본문에는 사용자 ID·내부 식별자를 넣지 않고 meta로만 보존, ticket_no만 예외):
- slack: `사용자N: text` (N은 스레드 내 첫 등장 순서)
- ticket: `{ticket_no} | 분류 | 상태 | 생성일 | 해결일` → 요청 내용 → 댓글(요청자/담당자) → 해결
- guide: body 그대로, `## ` 헤딩 단위 섹션
- minutes: 안건 → 논의 → 결정사항 → 액션아이템

청킹 규칙:
- 문서 1개 = 청크 1개가 기본. guide는 `## ` 섹션 단위, 150토큰 미만 섹션은 다음 섹션과 병합
  (마지막에 남은 짧은 섹션은 앞 묶음에 병합)
- 청크 최대 800토큰(머리말 포함). 넘으면 slack은 메시지 경계(이전 청크 마지막 메시지 1개 겹침),
  그 외는 문단(빈 줄) 경계로 분할. 단위 1개가 넘으면 문장 단위로 자른다.
"""

import hashlib
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import tiktoken

from ingest.models import Chunk, Document

log = logging.getLogger("ingest.chunking")

MAX_TOKENS = 800
GUIDE_MIN_SECTION_TOKENS = 150
ENCODING = "cl100k_base"

_HEADING_RE = re.compile(r"(?m)^(?=## )")
_PARA_RE = re.compile(r"\n[ \t]*\n+")
_SENT_RE = re.compile(r"(?<=[.!?。])\s+|\n+")
_WS_RE = re.compile(r"\s+")


@lru_cache
def _encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding(ENCODING)


def count_tokens(text: str) -> int:
    return len(_encoder().encode(text))


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---- 렌더링 ----


@dataclass(frozen=True)
class Section:
    """청킹 입력 단위. units를 sep으로 이으면 본문이 된다."""

    units: list[str]
    sep: str  # slack "\n", 그 외 "\n\n"
    label: str | None = None  # guide 섹션 헤딩


@dataclass(frozen=True)
class Rendered:
    doc: Document
    sections: list[Section]
    overlap: bool  # slack: 분할 시 메시지 1개 겹침
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def body(self) -> str:
        """머리말 제외 전체 본문 (중복 판단용)."""
        return "\n\n".join(s.sep.join(s.units) for s in self.sections)


def header(doc: Document, section: str | None = None) -> str:
    h = f"[{doc.source_type} | {doc.created_at.isoformat()} | {doc.title or '-'}]"
    return f"{h} > {section}" if section else h


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in _PARA_RE.split(text) if p.strip()]


def _date(value: str | None) -> str:
    return value[:10] if value else "-"


def _render_slack(doc: Document) -> Rendered:
    raw = doc.raw
    speakers: dict[str, str] = {}
    lines: list[str] = []
    for m in raw["messages"]:
        uid = m["slack_user_id"]
        name = speakers.setdefault(uid, f"사용자{len(speakers) + 1}")
        lines.append(f"{name}: {m['text'].strip()}")
    meta = {
        "author_user_ids": raw.get("author_user_ids", []),
        "channel": raw.get("channel"),
        "speakers": {name: uid for uid, name in speakers.items()},
    }
    return Rendered(doc, [Section(lines, "\n")], overlap=True, meta=meta)


def _render_ticket(doc: Document) -> Rendered:
    raw = doc.raw
    roles = {raw["requester_user_id"]: "요청자"}
    if raw.get("assignee_user_id"):
        roles.setdefault(raw["assignee_user_id"], "담당자")
    others: dict[str, str] = {}

    def who(uid: str) -> str:
        return roles.get(uid) or others.setdefault(uid, f"사용자{len(others) + 1}")

    meta_line = (
        f"{raw['ticket_no']} | 분류: {raw['category']} | 상태: {raw['status']} | "
        f"생성일: {_date(raw['created_at'])} | 해결일: {_date(raw.get('resolved_at'))}"
    )
    desc = _paragraphs(raw["description"]) or [""]
    units = [meta_line, f"요청 내용: {desc[0]}", *desc[1:]]
    units += [f"{who(c['user_id'])}: {c['text'].strip()}" for c in raw["comments"]]
    if raw.get("resolution"):
        units.append(f"해결: {raw['resolution'].strip()}")
    meta = {
        "author_user_ids": raw.get("author_user_ids", []),
        "ticket_no": raw["ticket_no"],
        "requester_user_id": raw["requester_user_id"],
        "assignee_user_id": raw.get("assignee_user_id"),
        "comment_user_ids": [c["user_id"] for c in raw["comments"]],
    }
    return Rendered(doc, [Section(units, "\n\n")], overlap=False, meta=meta)


def split_guide_sections(body: str) -> list[tuple[str | None, str]]:
    """(헤딩, 섹션 텍스트) 목록. 섹션 텍스트는 `## 헤딩` 줄을 포함한다."""
    out: list[tuple[str | None, str]] = []
    for part in _HEADING_RE.split(body):
        part = part.strip()
        if not part:
            continue
        first = part.splitlines()[0]
        heading = first[3:].strip() if first.startswith("## ") else None
        out.append((heading, part))
    return out


def merge_guide_sections(
    sections: list[tuple[str | None, str]], min_tokens: int = GUIDE_MIN_SECTION_TOKENS
) -> list[tuple[list[str], list[str]]]:
    """짧은 섹션을 다음 섹션과 병합. 끝에 남은 짧은 묶음은 앞 묶음에 붙인다.

    반환: (헤딩 목록, 섹션 텍스트 목록) 묶음들.
    """
    groups: list[tuple[list[str], list[str]]] = []
    cur_heads: list[str] = []
    cur_texts: list[str] = []
    for heading, text in sections:
        if heading:
            cur_heads.append(heading)
        cur_texts.append(text)
        if count_tokens("\n\n".join(cur_texts)) >= min_tokens:
            groups.append((cur_heads, cur_texts))
            cur_heads, cur_texts = [], []
    if cur_texts:
        if groups:
            groups[-1][0].extend(cur_heads)
            groups[-1][1].extend(cur_texts)
        else:
            groups.append((cur_heads, cur_texts))
    return groups


def _render_guide(doc: Document) -> Rendered:
    raw = doc.raw
    groups = merge_guide_sections(split_guide_sections(raw["body"]))
    sections = [
        Section(
            [p for t in texts for p in _paragraphs(t)],
            "\n\n",
            label=" / ".join(heads) or None,
        )
        for heads, texts in groups
    ]
    meta = {
        "author_user_ids": raw.get("author_user_ids", []),
        "version": raw.get("version"),
        "updated_at": raw.get("updated_at"),
    }
    return Rendered(doc, sections, overlap=False, meta=meta)


def _render_minutes(doc: Document) -> Rendered:
    raw = doc.raw
    units = ["안건:\n" + "\n".join(f"- {a}" for a in raw["agenda"])]
    disc = _paragraphs(raw["discussion"]) or [""]
    units += [f"논의:\n{disc[0]}", *disc[1:]]
    if raw["decisions"]:
        units.append("결정사항:\n" + "\n".join(f"- {d}" for d in raw["decisions"]))
    if raw["action_items"]:
        items = [
            f"- {a['task']}" + (f" (기한: {a['due_date']})" if a.get("due_date") else "")
            for a in raw["action_items"]
        ]
        units.append("액션아이템:\n" + "\n".join(items))
    meta = {
        "author_user_ids": raw.get("author_user_ids", []),
        "meeting_date": raw.get("meeting_date"),
        "attendees": raw.get("attendees", []),
        "action_owner_user_ids": [a["owner_user_id"] for a in raw["action_items"]],
    }
    return Rendered(doc, [Section(units, "\n\n")], overlap=False, meta=meta)


_RENDERERS = {
    "slack": _render_slack,
    "ticket": _render_ticket,
    "guide": _render_guide,
    "minutes": _render_minutes,
}


def render(doc: Document) -> Rendered:
    return _RENDERERS[doc.source_type](doc)


# ---- 중복 제거 ----


def body_hash(rendered: Rendered) -> str:
    return sha256(_WS_RE.sub(" ", rendered.body).strip())


def _sort_key(r: Rendered) -> tuple[str, str]:
    return (str(r.doc.raw.get("created_at") or r.doc.created_at.isoformat()), r.doc.doc_id)


def dedup(rendered: Iterable[Rendered]) -> tuple[list[Rendered], list[dict[str, Any]]]:
    """본문(머리말 제외) 정규화 해시가 완전히 같은 문서 중 created_at이 가장 이른 것만 남긴다.

    반환: (남긴 문서 — 입력 순서 유지, 제거 기록)
    """
    items = list(rendered)
    kept_by_hash: dict[tuple[str, str], Rendered] = {}
    removed: list[dict[str, Any]] = []
    for r in sorted(items, key=_sort_key):
        key = (r.doc.source_type, body_hash(r))
        kept = kept_by_hash.setdefault(key, r)
        if kept is not r:
            removed.append(
                {
                    "removed_doc_id": r.doc.doc_id,
                    "kept_doc_id": kept.doc.doc_id,
                    "source_type": r.doc.source_type,
                    "body_hash": key[1],
                    "removed_created_at": _sort_key(r)[0],
                    "kept_created_at": _sort_key(kept)[0],
                }
            )
    removed_ids = {x["removed_doc_id"] for x in removed}
    return [r for r in items if r.doc.doc_id not in removed_ids], removed


# ---- 청킹 ----


def _hard_split(text: str, budget: int) -> list[str]:
    """문장 1개가 예산을 넘을 때 토큰 단위로 자른다."""
    enc = _encoder()
    ids = enc.encode(text)
    return [enc.decode(ids[i : i + budget]) for i in range(0, len(ids), budget)]


def _split_oversized_unit(unit: str, budget: int, doc_id: str) -> list[str]:
    log.warning("단위 1개가 %d토큰 예산 초과 → 문장 분할 (%s)", budget, doc_id)
    sentences = [s for s in _SENT_RE.split(unit) if s.strip()]
    pieces: list[str] = []
    for s in sentences:
        pieces += _hard_split(s, budget) if count_tokens(s) > budget else [s]
    return _pack(pieces, " ", budget, overlap=False)


def _pack(units: list[str], sep: str, budget: int, overlap: bool) -> list[str]:
    """units를 예산 안에서 순서대로 묶는다. 모든 unit은 budget 이하라고 가정."""
    chunks: list[list[str]] = []
    cur: list[str] = []
    for u in units:
        if not cur or count_tokens(sep.join([*cur, u])) <= budget:
            cur.append(u)
            continue
        chunks.append(cur)
        carry = [cur[-1]] if overlap and count_tokens(sep.join([cur[-1], u])) <= budget else []
        cur = [*carry, u]
    if cur:
        chunks.append(cur)
    return [sep.join(c) for c in chunks]


def chunk_section(section: Section, budget: int, overlap: bool, doc_id: str) -> list[str]:
    units: list[str] = []
    for u in section.units:
        if count_tokens(u) > budget:
            units += _split_oversized_unit(u, budget, doc_id)
        else:
            units.append(u)
    return _pack(units, section.sep, budget, overlap)


def chunk_document(rendered: Rendered, max_tokens: int = MAX_TOKENS) -> list[Chunk]:
    doc = rendered.doc
    chunks: list[Chunk] = []
    for section in rendered.sections:
        head = header(doc, section.label)
        budget = max_tokens - count_tokens(head + "\n")
        for body in chunk_section(section, budget, rendered.overlap, doc.doc_id):
            text = f"{head}\n{body}"
            seq = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{seq}",
                    doc_id=doc.doc_id,
                    source_type=doc.source_type,
                    created_at=doc.created_at,
                    title=doc.title,
                    section=section.label if doc.source_type == "guide" else None,
                    seq=seq,
                    text=text,
                    token_count=count_tokens(text),
                    chunk_hash=sha256(text),
                    meta=rendered.meta,
                )
            )
    return chunks
