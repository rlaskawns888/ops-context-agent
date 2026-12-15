from __future__ import annotations

from dataclasses import dataclass

KNOWLEDGE_SCHEMA = "knowledge"


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    doc_id: str
    score: float
    rank: int  # 1부터


@dataclass(frozen=True)
class CorpusChunk:
    chunk_id: str
    doc_id: str
    text: str


def ranked_hits(scored: list[tuple[str, str, float]], k: int) -> list[SearchHit]:
    """(chunk_id, doc_id, score) → 점수 내림차순(동점은 chunk_id 오름차순) 상위 k개."""
    ordered = sorted(scored, key=lambda x: (-x[2], x[0]))[:k]
    return [
        SearchHit(chunk_id=c, doc_id=d, score=float(s), rank=i)
        for i, (c, d, s) in enumerate(ordered, start=1)
    ]
