"""하이브리드 + 그래프: 벡터·BM25에 그래프 문서 목록을 세 번째 순위 목록으로 더한 청크 단위 RRF.

score = Σ w_i / (k + rank_i) (벡터, BM25, 그래프 순으로 더함), 목록에 없는 청크는 그 항이 0.
동점은 chunk_id 오름차순. hybrid.rrf_fuse와 같은 규칙이고, 그래프 목록이 비면 결과가 같다.

그래프 목록 (graph_list)
- 문서: GraphSearcher(max_hop=1)의 hop0 → hop1 순. 두 홉에 다 나오면 hop0으로 본다.
  같은 홉 안에서는 경로 수(GraphCandidates.paths) 내림차순, 동률이면 doc_id 오름차순.
- 문서 → 청크 1개: 그 질문의 벡터 목록(상위 top_n)에서 가장 높은 청크,
  벡터 목록에 없으면 청크 번호(chunk_id의 '#' 뒤 정수)가 가장 앞선 청크.
  코퍼스에 청크가 없는 문서는 건너뛴다 (skipped_docs에 기록).
- 상한 graph_top_n개 (기본은 벡터·BM25와 같은 N).

시간 (last_timing, 질문 임베딩 제외)
- hybrid_ms: 벡터 DB 검색 + BM25
- graph_ms: 엔티티 링크 + Neo4j 조회 (원격 DB면 네트워크 시간 포함)
- total_ms: 전체 (그래프 목록 구성 + 합산 포함)
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from agent_api.search.entity_link import LinkedEntities
from agent_api.search.graph_search import GraphCandidates
from agent_api.search.hybrid import (
    DEFAULT_RRF_K,
    DEFAULT_TOP_N,
    DEFAULT_WEIGHT,
    HybridHit,
    Searcher,
)
from agent_api.search.types import CorpusChunk, SearchHit, ranked_hits

GRAPH_MAX_HOP = 1


@dataclass(frozen=True)
class GraphListItem:
    doc_id: str
    chunk_id: str
    hop: int
    paths: int
    rank: int  # 그래프 목록 순위, 1부터


@dataclass(frozen=True)
class HybridGraphHit(HybridHit):
    graph_rank: int | None = None
    graph_hop: int | None = None


class Linker(Protocol):
    def link(self, question: str) -> LinkedEntities: ...


class GraphLike(Protocol):
    max_hop: int

    def candidates(self, linked: LinkedEntities) -> GraphCandidates: ...


def chunk_number(chunk_id: str) -> int:
    """'GD-008#3' → 3. 형식이 다르면 매우 큰 값 (맨 뒤)."""
    _, sep, tail = chunk_id.rpartition("#")
    return int(tail) if sep and tail.isdigit() else 1 << 30


def chunks_by_doc(chunks: Iterable[CorpusChunk]) -> dict[str, list[str]]:
    """doc_id → chunk_id 목록 (청크 번호순)."""
    out: dict[str, list[str]] = {}
    for c in chunks:
        out.setdefault(c.doc_id, []).append(c.chunk_id)
    for ids in out.values():
        ids.sort(key=lambda c: (chunk_number(c), c))
    return out


def order_graph_docs(
    cand: GraphCandidates, max_hop: int = GRAPH_MAX_HOP
) -> list[tuple[str, int, int]]:
    """(doc_id, hop, 경로 수) — hop 오름차순, 경로 수 내림차순, doc_id 오름차순."""
    seen: set[str] = set()
    out: list[tuple[str, int, int]] = []
    for hop in range(max_hop + 1):
        docs = [d for d in cand.hop(hop) if d not in seen]
        seen.update(docs)
        out += sorted(
            ((d, hop, cand.path_count(hop, d)) for d in docs), key=lambda x: (-x[2], x[0])
        )
    return out


def pick_chunk(
    doc_id: str, vector_ranks: Mapping[str, int], doc_chunks: Mapping[str, Sequence[str]]
) -> str | None:
    """벡터 목록에서 가장 높은 청크, 없으면 청크 번호가 가장 앞선 청크. 청크가 없으면 None."""
    chunks = doc_chunks.get(doc_id)
    if not chunks:
        return None
    ranked = [c for c in chunks if c in vector_ranks]
    if ranked:
        return min(ranked, key=lambda c: vector_ranks[c])
    return chunks[0]


def build_graph_list(
    cand: GraphCandidates,
    vector_hits: Sequence[SearchHit],
    doc_chunks: Mapping[str, Sequence[str]],
    limit: int,
    max_hop: int = GRAPH_MAX_HOP,
) -> tuple[list[GraphListItem], list[str]]:
    """(그래프 목록 상위 limit개, 청크가 없어 건너뛴 doc_id)."""
    vector_ranks = {h.chunk_id: h.rank for h in vector_hits}
    items: list[GraphListItem] = []
    skipped: list[str] = []
    for doc_id, hop, paths in order_graph_docs(cand, max_hop):
        if len(items) >= limit:
            break
        chunk_id = pick_chunk(doc_id, vector_ranks, doc_chunks)
        if chunk_id is None:
            skipped.append(doc_id)
            continue
        items.append(GraphListItem(doc_id, chunk_id, hop, paths, rank=len(items) + 1))
    return items, skipped


def rrf_fuse3(
    vector_hits: Sequence[SearchHit],
    bm25_hits: Sequence[SearchHit],
    graph_items: Sequence[GraphListItem],
    limit: int,
    *,
    rrf_k: int = DEFAULT_RRF_K,
    vector_weight: float = DEFAULT_WEIGHT,
    bm25_weight: float = DEFAULT_WEIGHT,
    graph_weight: float = DEFAULT_WEIGHT,
) -> list[HybridGraphHit]:
    vector_ranks = {h.chunk_id: h.rank for h in vector_hits}
    bm25_ranks = {h.chunk_id: h.rank for h in bm25_hits}
    graph_by_chunk = {g.chunk_id: g for g in graph_items}
    doc_ids = {h.chunk_id: h.doc_id for h in (*vector_hits, *bm25_hits)}
    for g in graph_items:
        doc_ids.setdefault(g.chunk_id, g.doc_id)

    def term(weight: float, rank: int | None) -> float:
        return 0.0 if rank is None else weight / (rrf_k + rank)

    def graph_rank(chunk_id: str) -> int | None:
        g = graph_by_chunk.get(chunk_id)
        return g.rank if g else None

    scored = [
        (
            chunk_id,
            doc_id,
            term(vector_weight, vector_ranks.get(chunk_id))
            + term(bm25_weight, bm25_ranks.get(chunk_id))
            + term(graph_weight, graph_rank(chunk_id)),
        )
        for chunk_id, doc_id in doc_ids.items()
    ]
    out = []
    for h in ranked_hits(scored, limit):
        g = graph_by_chunk.get(h.chunk_id)
        out.append(
            HybridGraphHit(
                chunk_id=h.chunk_id,
                doc_id=h.doc_id,
                score=h.score,
                rank=h.rank,
                vector_rank=vector_ranks.get(h.chunk_id),
                bm25_rank=bm25_ranks.get(h.chunk_id),
                graph_rank=g.rank if g else None,
                graph_hop=g.hop if g else None,
            )
        )
    return out


class HybridGraphSearcher:
    def __init__(
        self,
        vector: Searcher,
        bm25: Searcher,
        linker: Linker,
        graph: GraphLike,
        doc_chunks: Mapping[str, Sequence[str]],
        *,
        top_n: int = DEFAULT_TOP_N,
        graph_top_n: int | None = None,
        rrf_k: int = DEFAULT_RRF_K,
        vector_weight: float = DEFAULT_WEIGHT,
        bm25_weight: float = DEFAULT_WEIGHT,
        graph_weight: float = DEFAULT_WEIGHT,
    ) -> None:
        if graph.max_hop != GRAPH_MAX_HOP:
            raise ValueError(f"그래프 검색기는 max_hop={GRAPH_MAX_HOP}이어야 함: {graph.max_hop}")
        self._vector = vector
        self._bm25 = bm25
        self._linker = linker
        self._graph = graph
        self._doc_chunks = doc_chunks
        self.top_n = top_n
        self.graph_top_n = top_n if graph_top_n is None else graph_top_n
        self.rrf_k = rrf_k
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.graph_weight = graph_weight
        self.last_timing: dict[str, float] = {}
        self.last_info: dict[str, Any] = {}

    def search(self, question: str, k: int) -> list[HybridGraphHit]:
        t0 = time.perf_counter()
        vector_hits = self._vector.search(question, self.top_n)
        bm25_hits = self._bm25.search(question, self.top_n)
        t1 = time.perf_counter()
        linked = self._linker.link(question)
        cand = self._graph.candidates(linked)
        t2 = time.perf_counter()
        items, skipped = build_graph_list(cand, vector_hits, self._doc_chunks, self.graph_top_n)
        hits = rrf_fuse3(
            vector_hits,
            bm25_hits,
            items,
            k,
            rrf_k=self.rrf_k,
            vector_weight=self.vector_weight,
            bm25_weight=self.bm25_weight,
            graph_weight=self.graph_weight,
        )
        t3 = time.perf_counter()
        self.last_timing = {
            "hybrid_ms": (t1 - t0) * 1000,
            "graph_ms": (t2 - t1) * 1000,
            "total_ms": (t3 - t0) * 1000,
        }
        self.last_info = {
            "link": {"error_codes": list(linked.error_codes), "systems": list(linked.systems)},
            "graph_mode": cand.mode,
            "graph_docs_hop_le_1": len(cand.upto(GRAPH_MAX_HOP)),
            "graph_list_len": len(items),
            "graph_skipped_docs": skipped,
            "graph_list": [
                {
                    "rank": g.rank,
                    "doc_id": g.doc_id,
                    "chunk_id": g.chunk_id,
                    "hop": g.hop,
                    "paths": g.paths,
                }
                for g in items
            ],
        }
        return hits

    def config(self) -> dict[str, Any]:
        return {
            "fusion": "rrf",
            "lists": ["vector", "bm25", "graph"],
            "rrf_k": self.rrf_k,
            "top_n": self.top_n,
            "graph_top_n": self.graph_top_n,
            "weights": {
                "vector": self.vector_weight,
                "bm25": self.bm25_weight,
                "graph": self.graph_weight,
            },
            "score": "sum(w_i / (rrf_k + rank_i)), 목록에 없으면 0",
            "tie_break": "chunk_id asc",
            "graph_list": {
                "max_hop": GRAPH_MAX_HOP,
                "doc_order": "hop asc (hop0 우선), 경로 수 desc, doc_id asc",
                "chunk": "질문의 벡터 목록에서 가장 높은 청크, 없으면 청크 번호가 가장 앞선 청크",
                "no_link": "링크 엔티티가 없으면 빈 목록 (기존 하이브리드와 같음)",
            },
            "timing": (
                "hybrid_ms(벡터 DB + BM25) / graph_ms(엔티티 링크 + Neo4j 조회) / "
                "total_ms(전체, 그래프 목록 구성·합산 포함), 질문 임베딩 제외"
            ),
            "execution": "sequential (벡터 → BM25 → 링크·그래프)",
        }
