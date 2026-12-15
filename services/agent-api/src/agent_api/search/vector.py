"""벡터 검색 (text-embedding-3-large → knowledge.chunk_emb_te3l, pgvector HNSW cosine).

- 질문 임베딩은 common.llm(Langfuse 추적)으로 만들고 FileEmbeddingCache에 저장한다.
  캐시에 있으면 임베딩 API를 호출하지 않는다.
- prepare(questions)는 캐시에 없는 질문만 한 번에 배치 임베딩한다 (평가 실행 전 예열).
- score = 1 - 코사인 거리.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from psycopg import sql

from agent_api.search.embed_cache import FileEmbeddingCache, cache_key
from agent_api.search.types import KNOWLEDGE_SCHEMA, SearchHit, ranked_hits

TE3L_TABLE = "chunk_emb_te3l"
TE3L_DIMENSIONS = 3072
DEFAULT_EF_SEARCH = 40  # pgvector 기본값을 명시적으로 고정

# texts → 입력 순서와 같은 벡터 목록
EmbedFn = Callable[[Sequence[str]], list[list[float]]]
# (질문 벡터, k) → [(chunk_id, doc_id, cosine_distance)] 거리 오름차순
QueryFn = Callable[[list[float], int], list[tuple[str, str, float]]]


def vector_literal(vec: Sequence[float]) -> str:
    """pgvector 텍스트 표현 ('[0.1,0.2,...]'). halfvec 캐스팅 입력."""
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


class PgVectorStore:
    """autocommit 연결 1개를 재사용한다. 연결 시 세션 단위로 hnsw.ef_search를 설정한다."""

    def __init__(
        self,
        conn: Any,
        *,
        ef_search: int = DEFAULT_EF_SEARCH,
        table: str = TE3L_TABLE,
        schema: str = KNOWLEDGE_SCHEMA,
    ) -> None:
        self.conn = conn
        conn.execute(sql.SQL("SET hnsw.ef_search = {}").format(sql.Literal(int(ef_search))))
        self.ef_search = int(conn.execute("SHOW hnsw.ef_search").fetchone()[0])
        self._query = sql.SQL(
            """SELECT c.chunk_id, c.doc_id, e.embedding <=> %(q)s::halfvec AS dist
FROM {emb} e JOIN {chunks} c USING (chunk_id)
ORDER BY e.embedding <=> %(q)s::halfvec
LIMIT %(k)s"""
        ).format(emb=sql.Identifier(schema, table), chunks=sql.Identifier(schema, "chunks"))

    def query(self, vector: list[float], k: int) -> list[tuple[str, str, float]]:
        rows = self.conn.execute(self._query, {"q": vector_literal(vector), "k": k}).fetchall()
        return [(c, d, float(dist)) for c, d, dist in rows]


class VectorSearcher:
    def __init__(
        self,
        *,
        embed: EmbedFn,
        query: QueryFn,
        cache: FileEmbeddingCache,
        deployment: str,
        ef_search: int,
    ) -> None:
        self._embed = embed
        self._query = query
        self._cache = cache
        self.deployment = deployment
        self.ef_search = ef_search
        self.embed_calls = 0  # embed()에 넘긴 텍스트 수 (캐시 미스)

    def missing(self, questions: Sequence[str]) -> list[str]:
        """캐시에 없는 질문 (중복 제거, 입력 순서 유지)."""
        seen: set[str] = set()
        out = []
        for q in questions:
            if q in seen:
                continue
            seen.add(q)
            if self._cache.get(cache_key(q, self.deployment)) is None:
                out.append(q)
        return out

    def _embed_and_store(self, questions: list[str]) -> None:
        if not questions:
            return
        vectors = self._embed(questions)
        if len(vectors) != len(questions):
            raise RuntimeError(f"임베딩 개수 불일치: {len(questions)} → {len(vectors)}")
        self.embed_calls += len(questions)
        for q, v in zip(questions, vectors, strict=True):
            self._cache.put(
                cache_key(q, self.deployment), v, question=q, deployment=self.deployment
            )

    def prepare(self, questions: Sequence[str]) -> int:
        """캐시에 없는 질문을 배치 임베딩해 저장. 반환: 임베딩한 질문 수."""
        todo = self.missing(questions)
        self._embed_and_store(todo)
        return len(todo)

    def embedding_for(self, question: str) -> list[float]:
        key = cache_key(question, self.deployment)
        vec = self._cache.get(key)
        if vec is None:
            self._embed_and_store([question])
            vec = self._cache.get(key)
            assert vec is not None
        return vec

    def search(self, question: str, k: int) -> list[SearchHit]:
        rows = self._query(self.embedding_for(question), k)
        return ranked_hits([(c, d, 1.0 - dist) for c, d, dist in rows], k)

    def config(self) -> dict[str, Any]:
        return {
            "embedding_model": "text-embedding-3-large",
            "embedding_deployment": self.deployment,
            "dimensions": TE3L_DIMENSIONS,
            "table": f"{KNOWLEDGE_SCHEMA}.{TE3L_TABLE}",
            "vector_type": "halfvec",
            "distance": "cosine",
            "index": "hnsw (halfvec_cosine_ops, m·ef_construction 기본값)",
            "hnsw_ef_search": self.ef_search,
            "score": "1 - cosine_distance",
            "query_cache_key": "sha256(question + '\\n' + deployment)",
        }
