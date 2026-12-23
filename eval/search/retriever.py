"""검색 평가용 Retriever 공통 인터페이스.

검색기(벡터, BM25, 하이브리드 등)는 Retriever 프로토콜을 따르고 RETRIEVERS에 이름으로 등록한다.
run_search_eval.py가 --retriever <이름>으로 골라 같은 기준으로 채점한다.

- retrieve(question, k)는 청크 단위 Hit를 rank 1부터 순서대로 최대 k개 반환한다.
- 채점은 doc_id 기준 (같은 문서 청크가 여러 개면 가장 높은 순위만 인정, run_search_eval 참고).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    doc_id: str
    score: float
    rank: int  # 1부터
    extra: dict[str, Any] | None = None  # 검색기별 부가 정보 (있으면 per_question에 저장)


class Retriever(Protocol):
    name: str

    def config(self) -> dict[str, Any]:
        """결과 파일 config에 기록할 설정 (모델명, 파라미터 등)."""
        ...

    def retrieve(self, question: str, k: int) -> list[Hit]: ...


QUERY_EMBED_CACHE_DIR = Path(".cache/query_embeddings")  # 레포 루트 기준, gitignore


def _to_hits(search_hits: list[Any]) -> list[Hit]:
    return [
        Hit(chunk_id=h.chunk_id, doc_id=h.doc_id, score=h.score, rank=h.rank) for h in search_hits
    ]


class VectorTe3lRetriever:
    """agent_api.search.vector 어댑터.

    선택 메서드 (run_search_eval이 있으면 사용):
    - planned_embed_calls(questions): 캐시에 없는 질문 수 (API 호출 없음)
    - prepare(questions): 캐시 미스 질문을 채점 전에 배치 임베딩 → latency에서 임베딩 시간 제외
    - close(): DB 연결 종료, Langfuse flush
    """

    name = "vector_te3l"
    latency_includes_query_embedding = False

    def __init__(self, cache_dir: Path = QUERY_EMBED_CACHE_DIR) -> None:
        from agent_api.search.embed_cache import FileEmbeddingCache
        from agent_api.search.vector import DEFAULT_EF_SEARCH, PgVectorStore, VectorSearcher
        from common.db import PostgresConnectionError, connect_postgres
        from common.settings import get_settings

        settings = get_settings()
        if not settings.azure_openai_embedding_deployment:
            raise RuntimeError(".env 미설정: AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
        try:
            self._conn = connect_postgres(settings, autocommit=True)
        except PostgresConnectionError as exc:
            raise RuntimeError(str(exc)) from exc
        store = PgVectorStore(self._conn, ef_search=DEFAULT_EF_SEARCH)
        self._llm: Any = None
        self._settings = settings
        self._searcher = VectorSearcher(
            embed=self._embed,
            query=store.query,
            cache=FileEmbeddingCache(cache_dir),
            deployment=settings.azure_openai_embedding_deployment,
            ef_search=store.ef_search,
        )

    def _embed(self, texts: Any) -> list[list[float]]:
        from common.llm import LLMClient

        if self._llm is None:  # 캐시만으로 끝나면 클라이언트를 만들지 않는다
            self._llm = LLMClient(self._settings)
        return self._llm.embed(list(texts), name="search_query_embed").vectors

    def planned_embed_calls(self, questions: list[str]) -> int:
        return len(self._searcher.missing(questions))

    def prepare(self, questions: list[str]) -> int:
        return self._searcher.prepare(questions)

    def config(self) -> dict[str, Any]:
        return {**self._searcher.config(), "embed_calls_this_run": self._searcher.embed_calls}

    def retrieve(self, question: str, k: int) -> list[Hit]:
        return _to_hits(self._searcher.search(question, k))

    def close(self) -> None:
        self._conn.close()
        if self._llm is not None:
            from langfuse import get_client

            get_client().flush()


class BM25Retriever:
    """agent_api.search.bm25 어댑터. 코퍼스는 생성 시 DB에서 한 번 읽는다."""

    name = "bm25"
    latency_includes_query_embedding = False

    def __init__(self) -> None:
        from agent_api.search.bm25 import BM25Searcher, load_chunks
        from common.db import PostgresConnectionError, connect_postgres

        try:
            conn = connect_postgres(autocommit=True)
        except PostgresConnectionError as exc:
            raise RuntimeError(str(exc)) from exc
        with conn:
            chunks = load_chunks(conn)
        self.chunks = chunks  # hybrid_rrf_graph가 문서 → 청크 선택에 재사용
        self._searcher = BM25Searcher(lambda: chunks)
        self._searcher.corpus_size  # noqa: B018 — 인덱스를 채점 전에 생성 (latency 제외)

    def config(self) -> dict[str, Any]:
        return self._searcher.config()

    def retrieve(self, question: str, k: int) -> list[Hit]:
        return _to_hits(self._searcher.search(question, k))


class HybridRRFRetriever:
    """agent_api.search.hybrid 어댑터. 기준선 벡터·BM25 retriever를 설정 그대로 조합한다.

    latency = 벡터 DB 검색 + BM25 + 합산 (순차 실행, 질문 임베딩 시간 제외).
    """

    name = "hybrid_rrf"
    latency_includes_query_embedding = False

    def __init__(
        self,
        vector: VectorTe3lRetriever | None = None,
        bm25: BM25Retriever | None = None,
    ) -> None:
        from agent_api.search.hybrid import HybridSearcher

        self._bm25 = bm25 or BM25Retriever()
        self._vector = vector or VectorTe3lRetriever()
        self._searcher = HybridSearcher(self._vector._searcher, self._bm25._searcher)

    def planned_embed_calls(self, questions: list[str]) -> int:
        return self._vector.planned_embed_calls(questions)

    def prepare(self, questions: list[str]) -> int:
        return self._vector.prepare(questions)

    def config(self) -> dict[str, Any]:
        return {
            **self._searcher.config(),
            "retrievers": {r.name: r.config() for r in (self._vector, self._bm25)},
        }

    def retrieve(self, question: str, k: int) -> list[Hit]:
        return [
            Hit(
                chunk_id=h.chunk_id,
                doc_id=h.doc_id,
                score=h.score,
                rank=h.rank,
                extra={"vector_rank": h.vector_rank, "bm25_rank": h.bm25_rank},
            )
            for h in self._searcher.search(question, k)
        ]

    def close(self) -> None:
        self._vector.close()


RERANK_SCORE_CACHE_DIR = Path(".cache/rerank_scores")  # 레포 루트 기준, gitignore
RERANK_LATENCY_NOTE = (
    "리랭크 점수 캐시를 쓰면 latency가 캐시 영향을 받으므로 비교에 쓰지 않는다. "
    "지연시간은 eval/results/bench_rerank_latency.json (캐시 off) 기준"
)


class HybridRRFRerankRetriever:
    """agent_api.search.rerank 어댑터. hybrid_rrf(설정 그대로) 상위 candidates개를 리랭크.

    hybrid·reranker·chunks를 넘기면 공유한다 (같은 모델로 N만 바꿔 여러 개 만들 때).
    """

    latency_includes_query_embedding = False

    def __init__(
        self,
        candidates: int,
        *,
        use_cache: bool = True,
        cache_dir: Path = RERANK_SCORE_CACHE_DIR,
        hybrid: HybridRRFRetriever | None = None,
        reranker: Any = None,
        chunks: Any = None,
    ) -> None:
        from agent_api.search.rerank import (
            CrossEncoderReranker,
            FileScoreCache,
            RerankSearcher,
            load_rerank_chunks,
        )

        self.name = f"hybrid_rrf_rerank_n{candidates}"
        self.hybrid = hybrid or HybridRRFRetriever()
        if chunks is None:
            chunks = load_rerank_chunks(self.hybrid._vector._conn)
        self.chunks = chunks
        self.reranker = reranker or CrossEncoderReranker(
            cache=FileScoreCache(cache_dir) if use_cache else None
        )
        self._searcher = RerankSearcher(
            self.hybrid._searcher, self.reranker, chunks, candidates=candidates
        )

    @property
    def last_timing(self) -> dict[str, float]:
        return self._searcher.last_timing

    def planned_embed_calls(self, questions: list[str]) -> int:
        return self.hybrid.planned_embed_calls(questions)

    def prepare(self, questions: list[str]) -> int:
        return self.hybrid.prepare(questions)

    def config(self) -> dict[str, Any]:
        return {
            **self._searcher.config(),
            "reranker": self.reranker.config(),
            "hybrid": self.hybrid.config(),
            "latency_note": RERANK_LATENCY_NOTE,
        }

    def retrieve(self, question: str, k: int) -> list[Hit]:
        return [
            Hit(
                chunk_id=h.chunk_id,
                doc_id=h.doc_id,
                score=h.score,
                rank=h.rank,
                extra={
                    "hybrid_rank": h.hybrid_rank,
                    "vector_rank": h.vector_rank,
                    "bm25_rank": h.bm25_rank,
                },
            )
            for h in self._searcher.search(question, k)
        ]

    def close(self) -> None:
        self.hybrid.close()


HYBRID_REFERENCE_PATH = Path("eval/results/search_hybrid_rrf_k60_n40.json")  # 레포 루트 기준
WORLD_PATH = Path("data/world/world.yaml")
GRAPH_LATENCY_NOTE = (
    "Neo4j는 AuraDB(원격)라 graph_ms·total_ms에 네트워크 왕복 시간이 포함된다 "
    "(엔티티 링크 1회 + 질문당 Cypher 여러 번 순차 실행)"
)


def _hit_key(h: dict[str, Any]) -> tuple[Any, ...]:
    extra = h.get("extra") or {}
    return (
        h["rank"],
        h["chunk_id"],
        h["doc_id"],
        h["score"],
        extra.get("vector_rank"),
        extra.get("bm25_rank"),
    )


def check_empty_graph_matches_hybrid(
    per_question: list[dict[str, Any]], reference: dict[str, Any], dataset_sha256: str
) -> dict[str, Any]:
    """그래프 목록이 빈 문항은 결과 상위 k개가 기존 하이브리드 결과와 완전히 같아야 한다.

    비교: rank·chunk_id·doc_id·score·vector_rank·bm25_rank. 다르면 ValueError.
    """
    if reference["config"]["dataset_sha256"] != dataset_sha256:
        raise ValueError("정합성 체크 실패: 기존 하이브리드 결과와 dataset_sha256이 다름")
    ref_hits = {r["qid"]: r["hits"] for r in reference["per_question"]}
    checked: list[str] = []
    bad: list[str] = []
    for r in per_question:
        if (r.get("retrieval_info") or {}).get("graph_list_len") != 0:
            continue
        checked.append(r["qid"])
        ref = ref_hits.get(r["qid"])
        if ref is None or [_hit_key(h) for h in r["hits"]] != [_hit_key(h) for h in ref]:
            bad.append(r["qid"])
    if bad:
        raise ValueError(
            f"정합성 체크 실패: 그래프 목록이 빈 문항의 결과가 기존 하이브리드와 다름 {bad}"
        )
    return {"status": "pass", "checked_qids": checked, "n_checked": len(checked)}


class HybridRRFGraphRetriever:
    """agent_api.search.hybrid_graph 어댑터. hybrid_rrf(설정 그대로) + 그래프 목록(hop≤1).

    hybrid·driver·linker·chunks를 넘기면 그대로 쓴다 (테스트 대역).
    """

    name = "hybrid_rrf_graph"
    latency_includes_query_embedding = False

    def __init__(
        self,
        hybrid: HybridRRFRetriever | None = None,
        driver: Any = None,
        linker: Any = None,
        chunks: Any = None,
        reference_path: Path = HYBRID_REFERENCE_PATH,
    ) -> None:
        from agent_api.search.entity_link import EntityLinker
        from agent_api.search.graph_search import GraphSearcher
        from agent_api.search.hybrid_graph import GRAPH_MAX_HOP, HybridGraphSearcher, chunks_by_doc

        self.hybrid = hybrid or HybridRRFRetriever()
        if driver is None:
            from common.graphdb import Neo4jConnectionError, connect_neo4j

            try:
                driver = connect_neo4j()
            except Neo4jConnectionError as exc:
                self.hybrid.close()
                raise RuntimeError(str(exc)) from exc
        self._driver = driver
        self.reference_path = reference_path
        base = self.hybrid._searcher
        self._searcher = HybridGraphSearcher(
            self.hybrid._vector._searcher,
            self.hybrid._bm25._searcher,
            linker or EntityLinker.from_path(WORLD_PATH),
            GraphSearcher(driver, max_hop=GRAPH_MAX_HOP),
            chunks_by_doc(self.hybrid._bm25.chunks if chunks is None else chunks),
            top_n=base.top_n,
            rrf_k=base.rrf_k,
            vector_weight=base.vector_weight,
            bm25_weight=base.bm25_weight,
        )

    @property
    def last_timing(self) -> dict[str, float]:
        return self._searcher.last_timing

    @property
    def last_info(self) -> dict[str, Any]:
        return self._searcher.last_info

    def planned_embed_calls(self, questions: list[str]) -> int:
        return self.hybrid.planned_embed_calls(questions)

    def prepare(self, questions: list[str]) -> int:
        return self.hybrid.prepare(questions)

    def config(self) -> dict[str, Any]:
        return {
            **self._searcher.config(),
            "retrievers": self.hybrid.config()["retrievers"],
            "graph_db": "Neo4j AuraDB (원격)",
            "world": WORLD_PATH.as_posix(),
            "latency_note": GRAPH_LATENCY_NOTE,
            "result_check_reference": self.reference_path.as_posix(),
        }

    def retrieve(self, question: str, k: int) -> list[Hit]:
        return [
            Hit(
                chunk_id=h.chunk_id,
                doc_id=h.doc_id,
                score=h.score,
                rank=h.rank,
                extra={
                    "vector_rank": h.vector_rank,
                    "bm25_rank": h.bm25_rank,
                    "graph_rank": h.graph_rank,
                    "graph_hop": h.graph_hop,
                },
            )
            for h in self._searcher.search(question, k)
        ]

    def check_result(
        self, per_question: list[dict[str, Any]], dataset_sha256: str
    ) -> dict[str, Any]:
        reference = json.loads(self.reference_path.read_text(encoding="utf-8"))
        return {
            "reference": self.reference_path.as_posix(),
            **check_empty_graph_matches_hybrid(per_question, reference, dataset_sha256),
        }

    def close(self) -> None:
        try:
            self.hybrid.close()
        finally:
            self._driver.close()


# 이름 → 생성 함수.
RETRIEVERS: dict[str, Callable[[], Retriever]] = {
    "vector_te3l": VectorTe3lRetriever,
    "bm25": BM25Retriever,
    "hybrid_rrf": HybridRRFRetriever,
    "hybrid_rrf_graph": HybridRRFGraphRetriever,
    **{
        f"hybrid_rrf_rerank_n{n}": partial(HybridRRFRerankRetriever, n)  # type: ignore[misc]
        for n in (10, 20, 40)
    },
}


def get_retriever(name: str) -> Retriever:
    factory = RETRIEVERS.get(name)
    if factory is None:
        available = ", ".join(sorted(RETRIEVERS)) or "(없음)"
        raise KeyError(f"등록되지 않은 retriever: {name!r}. 사용 가능: {available}")
    return factory()


def validate_hits(hits: list[Hit], k: int) -> None:
    """검색기 출력 검증: 최대 k개, rank는 1부터 연속, rank 순서로 정렬."""
    if len(hits) > k:
        raise ValueError(f"retriever가 k={k}보다 많은 결과를 반환: {len(hits)}개")
    for i, hit in enumerate(hits, start=1):
        if hit.rank != i:
            ranks = [h.rank for h in hits]
            raise ValueError(f"rank는 1부터 연속·정렬되어야 함: {ranks}")
