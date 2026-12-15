"""BM25 검색 (rank_bm25 BM25Okapi, 메모리 인덱스).

knowledge.chunks 본문(머리말 포함) 전체로 인덱스를 한 번 만들고 재사용한다.
질문 토큰과 겹치는 단어가 하나도 없는 청크(점수 0 이하)는 결과에서 뺀다.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from psycopg import sql
from rank_bm25 import BM25Okapi

from agent_api.search.tokenizer import tokenize, tokenizer_config
from agent_api.search.types import KNOWLEDGE_SCHEMA, CorpusChunk, SearchHit, ranked_hits

# rank_bm25 BM25Okapi 기본값
K1 = 1.5
B = 0.75
EPSILON = 0.25


def load_chunks(conn: Any, schema: str = KNOWLEDGE_SCHEMA) -> list[CorpusChunk]:
    query = sql.SQL("SELECT chunk_id, doc_id, text FROM {} ORDER BY chunk_id").format(
        sql.Identifier(schema, "chunks")
    )
    rows = conn.execute(query).fetchall()
    return [CorpusChunk(chunk_id=c, doc_id=d, text=t) for c, d, t in rows]


class BM25Searcher:
    def __init__(
        self,
        load_corpus: Callable[[], Sequence[CorpusChunk]],
        tokenizer: Callable[[str], list[str]] = tokenize,
    ) -> None:
        self._load_corpus = load_corpus
        self._tokenize = tokenizer
        self._chunks: list[CorpusChunk] | None = None
        self._index: BM25Okapi | None = None

    def _ensure_index(self) -> tuple[list[CorpusChunk], BM25Okapi]:
        if self._index is None or self._chunks is None:
            chunks = list(self._load_corpus())
            if not chunks:
                raise RuntimeError("BM25 코퍼스가 비어 있음")
            self._index = BM25Okapi(
                [self._tokenize(c.text) for c in chunks], k1=K1, b=B, epsilon=EPSILON
            )
            self._chunks = chunks
        return self._chunks, self._index

    @property
    def corpus_size(self) -> int:
        chunks, _ = self._ensure_index()
        return len(chunks)

    def search(self, question: str, k: int) -> list[SearchHit]:
        chunks, index = self._ensure_index()
        tokens = self._tokenize(question)
        if not tokens:
            return []
        scores = index.get_scores(tokens)
        scored = [
            (c.chunk_id, c.doc_id, float(s)) for c, s in zip(chunks, scores, strict=True) if s > 0
        ]
        return ranked_hits(scored, k)

    def config(self) -> dict[str, Any]:
        return {
            "algorithm": "rank_bm25.BM25Okapi",
            "k1": K1,
            "b": B,
            "epsilon": EPSILON,
            "corpus": "knowledge.chunks.text (머리말 포함)",
            "corpus_size": self.corpus_size,
            "drop_zero_score": True,
            "tie_break": "chunk_id asc",
            "tokenizer": tokenizer_config(),
        }
