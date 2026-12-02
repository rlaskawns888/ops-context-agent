"""data/raw/{source}.jsonl → Document.

스키마 불일치 레코드는 중단하지 않고 사유와 함께 rejected로 모은다.
doc_id 중복은 이후 단계 전체를 오염시키므로 즉시 실패한다.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ingest.models import RAW_SCHEMAS, SOURCE_TYPES, Document, SourceType, content_hash


class DuplicateDocIdError(ValueError):
    pass


@dataclass
class Rejected:
    source_type: SourceType
    line_no: int
    reason: str
    doc_id: str | None
    record: Any  # 파싱된 레코드, JSON 파싱 실패 시 원문 줄

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_type": self.source_type,
            "line_no": self.line_no,
            "doc_id": self.doc_id,
            "reason": self.reason,
            "record": self.record,
        }


@dataclass
class LoadResult:
    documents: list[Document] = field(default_factory=list)
    rejected: list[Rejected] = field(default_factory=list)

    def counts_by_source(self) -> dict[str, int]:
        counts = dict.fromkeys(SOURCE_TYPES, 0)
        for d in self.documents:
            counts[d.source_type] += 1
        return counts


def _format_validation_error(err: ValidationError) -> str:
    parts = []
    for e in err.errors():
        loc = ".".join(str(x) for x in e["loc"]) or "<root>"
        parts.append(f"{loc}: {e['msg']}")
    return "schema: " + "; ".join(parts)


def to_document(source_type: SourceType, record: Any) -> Document:
    """원천 레코드 1건 검증 후 Document로 변환. 실패 시 ValueError(사유)."""
    if not isinstance(record, dict):
        raise ValueError(f"schema: record must be an object, got {type(record).__name__}")
    rec_source = record.get("source_type")
    if rec_source != source_type:
        raise ValueError(f"source_type mismatch: file={source_type} record={rec_source!r}")
    try:
        parsed = RAW_SCHEMAS[source_type].model_validate(record)
    except ValidationError as err:
        raise ValueError(_format_validation_error(err)) from err
    return Document(
        doc_id=parsed.doc_id,
        source_type=source_type,
        created_at=parsed.created_at.date(),
        title=parsed.title,
        raw=record,
        content_hash=content_hash(record),
    )


def load_source(path: Path, source_type: SourceType, result: LoadResult) -> None:
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as err:
                result.rejected.append(
                    Rejected(source_type, line_no, f"json: {err.msg}", None, line.rstrip("\n"))
                )
                continue
            doc_id = record.get("doc_id") if isinstance(record, dict) else None
            try:
                result.documents.append(to_document(source_type, record))
            except ValueError as err:
                result.rejected.append(Rejected(source_type, line_no, str(err), doc_id, record))


def load_raw(raw_dir: Path) -> LoadResult:
    """raw_dir의 소스 파일 4종을 모두 읽는다. 파일이 없으면 FileNotFoundError."""
    missing = [s for s in SOURCE_TYPES if not (raw_dir / f"{s}.jsonl").is_file()]
    if missing:
        raise FileNotFoundError(f"raw 파일 없음 ({raw_dir}): {', '.join(missing)}")

    result = LoadResult()
    for source_type in SOURCE_TYPES:
        load_source(raw_dir / f"{source_type}.jsonl", source_type, result)

    seen: dict[str, str] = {}
    dups = []
    for d in result.documents:
        if d.doc_id in seen:
            dups.append(f"{d.doc_id} ({seen[d.doc_id]}, {d.source_type})")
        seen[d.doc_id] = d.source_type
    if dups:
        raise DuplicateDocIdError(f"doc_id 중복 {len(dups)}건: {', '.join(dups[:10])}")
    return result
