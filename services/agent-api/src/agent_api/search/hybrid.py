"""하이브리드 검색: 벡터 상위 N + BM25 상위 N을 청크 단위 RRF로 합산.

score = Σ w_i / (k + rank_i), rank는 1부터. 목록에 없는 청크는 그 항이 0이다.
동점은 chunk_id 오름차순.

- 벡터·BM25 검색기는 기존 모듈을 설정 그대로 재사용하고 순차 실행한다.
- 벡터 쪽은 hnsw.ef_search=40이라 N > 40으로 지정해도 HNSW 인덱스 스캔에서는 40개까지만 나온다.
  N을 40보다 크게 쓰려면 ef_search도 함께 올려야 한다.
- BM25 쪽은 점수 0 이하 청크를 빼므로 N개보다 적거나 비어 있을 수 있다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from agent_api.search.types import SearchHit, ranked_hits

DEFAULT_RRF_K = 60
DEFAULT_TOP_N = 40
DEFAULT_WEIGHT = 1.0


@dataclass(frozen=True)
class HybridHit(SearchHit):
    """score는 RRF 점수, rank는 합산 순위. *_rank는 각 검색기 목록에서의 순위 (없으면 None)."""

    vector_rank: int | None = None
    bm25_rank: int | None = None


class Searcher(Protocol):
    def search(self, question: str, k: int) -> Sequence[SearchHit]: ...


def rrf_fuse(
    vector_hits: Sequence[SearchHit],
    bm25_hits: Sequence[SearchHit],
    limit: int,
    *,
    rrf_k: int = DEFAULT_RRF_K,
    vector_weight: float = DEFAULT_WEIGHT,
    bm25_weight: float = DEFAULT_WEIGHT,
) -> list[HybridHit]:
    vector_ranks = {h.chunk_id: h.rank for h in vector_hits}
    bm25_ranks = {h.chunk_id: h.rank for h in bm25_hits}
    doc_ids = {h.chunk_id: h.doc_id for h in (*vector_hits, *bm25_hits)}

    def term(weight: float, rank: int | None) -> float:
        return 0.0 if rank is None else weight / (rrf_k + rank)

    scored = [
        (
            chunk_id,
            doc_id,
            term(vector_weight, vector_ranks.get(chunk_id))
            + term(bm25_weight, bm25_ranks.get(chunk_id)),
        )
        for chunk_id, doc_id in doc_ids.items()
    ]
    return [
        HybridHit(
            chunk_id=h.chunk_id,
            doc_id=h.doc_id,
            score=h.score,
            rank=h.rank,
            vector_rank=vector_ranks.get(h.chunk_id),
            bm25_rank=bm25_ranks.get(h.chunk_id),
        )
        for h in ranked_hits(scored, limit)
    ]


class HybridSearcher:
    def __init__(
        self,
        vector: Searcher,
        bm25: Searcher,
        *,
        top_n: int = DEFAULT_TOP_N,
        rrf_k: int = DEFAULT_RRF_K,
        vector_weight: float = DEFAULT_WEIGHT,
        bm25_weight: float = DEFAULT_WEIGHT,
    ) -> None:
        self._vector = vector
        self._bm25 = bm25
        self.top_n = top_n
        self.rrf_k = rrf_k
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight

    def search(self, question: str, k: int) -> list[HybridHit]:
        """합산 상위 k개. 후보는 두 목록의 합집합이라 최대 2 * top_n개."""
        vector_hits = self._vector.search(question, self.top_n)
        bm25_hits = self._bm25.search(question, self.top_n)
        return rrf_fuse(
            vector_hits,
            bm25_hits,
            k,
            rrf_k=self.rrf_k,
            vector_weight=self.vector_weight,
            bm25_weight=self.bm25_weight,
        )

    def config(self) -> dict[str, Any]:
        return {
            "fusion": "rrf",
            "rrf_k": self.rrf_k,
            "top_n": self.top_n,
            "weights": {"vector": self.vector_weight, "bm25": self.bm25_weight},
            "score": "sum(w_i / (rrf_k + rank_i)), 목록에 없으면 0",
            "tie_break": "chunk_id asc",
            "execution": "sequential",
        }
