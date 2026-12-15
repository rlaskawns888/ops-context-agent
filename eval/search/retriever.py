"""검색 평가용 Retriever 공통 인터페이스.

검색기(벡터, BM25, 하이브리드 등)는 Retriever 프로토콜을 따르고 RETRIEVERS에 이름으로 등록한다.
run_search_eval.py가 --retriever <이름>으로 골라 같은 기준으로 채점한다.

- retrieve(question, k)는 청크 단위 Hit를 rank 1부터 순서대로 최대 k개 반환한다.
- 채점은 doc_id 기준 (같은 문서 청크가 여러 개면 가장 높은 순위만 인정, run_search_eval 참고).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    doc_id: str
    score: float
    rank: int  # 1부터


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
        self._searcher = BM25Searcher(lambda: chunks)
        self._searcher.corpus_size  # noqa: B018 — 인덱스를 채점 전에 생성 (latency 제외)

    def config(self) -> dict[str, Any]:
        return self._searcher.config()

    def retrieve(self, question: str, k: int) -> list[Hit]:
        return _to_hits(self._searcher.search(question, k))


# 이름 → 생성 함수.
RETRIEVERS: dict[str, Callable[[], Retriever]] = {
    "vector_te3l": VectorTe3lRetriever,
    "bm25": BM25Retriever,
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
