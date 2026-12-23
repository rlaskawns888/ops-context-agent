"""리랭크: 하이브리드 상위 N개 청크를 cross-encoder(bge-reranker-v2-m3)로 다시 점수 매긴다.

- CrossEncoderReranker.score(question, chunks)는 (질문, 청크 본문) 쌍마다 독립 점수를 낸다.
  모델은 생성 시 1회 로드한다 (CPU). max_length를 넘는 쌍은 모델이 잘라서 계산하고, 그 쌍 수를 센다.
- 점수 캐시(선택): 키 = sha256(모델명 + "\\n" + 질문 + "\\n" + chunk_hash), 키 1개 = JSON 파일 1개.
  저장 위치는 호출 측이 정한다 (평가 실행은 레포 루트 .cache/rerank_scores/, gitignore).
- RerankSearcher: HybridSearcher 상위 N → 리랭크 점수 내림차순(동점이면 하이브리드 순위) → 상위 k.
  hybrid_ms / rerank_ms / total_ms를 따로 잰다 (질문 임베딩은 캐시·prepare 전제, 측정 제외).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from psycopg import sql

from agent_api.search.types import KNOWLEDGE_SCHEMA, SearchHit

DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_MAX_LENGTH = 1024  # 청크 최대 800토큰 + 질문을 자르지 않도록
DEFAULT_BATCH_SIZE = 16
DEFAULT_CANDIDATES = 40

# [(질문, 본문)] → 입력 순서와 같은 점수
PredictFn = Callable[[list[tuple[str, str]]], Sequence[float]]
# [(질문, 본문)] → 쌍별 토큰 수 (특수 토큰 포함, 자르기 전)
PairTokensFn = Callable[[list[tuple[str, str]]], Sequence[int]]


@dataclass(frozen=True)
class RerankChunk:
    chunk_id: str
    text: str
    chunk_hash: str


def load_rerank_chunks(conn: Any, schema: str = KNOWLEDGE_SCHEMA) -> dict[str, RerankChunk]:
    query = sql.SQL("SELECT chunk_id, text, chunk_hash FROM {}").format(
        sql.Identifier(schema, "chunks")
    )
    return {c: RerankChunk(c, t, h) for c, t, h in conn.execute(query).fetchall()}


def score_cache_key(model: str, question: str, chunk_hash: str) -> str:
    return hashlib.sha256(f"{model}\n{question}\n{chunk_hash}".encode()).hexdigest()


class FileScoreCache:
    """값 = {"score": float, "truncated": bool}."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, key: str, score: float, truncated: bool) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(key)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"score": score, "truncated": truncated}), encoding="utf-8")
        os.replace(tmp, path)


class CrossEncoderReranker:
    """predict·pair_tokens를 주입하면 모델을 로드하지 않는다 (테스트용)."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        max_length: int = DEFAULT_MAX_LENGTH,
        batch_size: int = DEFAULT_BATCH_SIZE,
        cache: FileScoreCache | None = None,
        predict: PredictFn | None = None,
        pair_tokens: PairTokensFn | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.cache = cache
        if predict is None or pair_tokens is None:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(model_name, max_length=max_length, device="cpu")
            tokenizer = model.tokenizer

            def predict(pairs: list[tuple[str, str]]) -> Sequence[float]:
                return model.predict(pairs, batch_size=batch_size, show_progress_bar=False)

            def pair_tokens(pairs: list[tuple[str, str]]) -> Sequence[int]:
                enc = tokenizer(
                    [q for q, _ in pairs], [t for _, t in pairs], truncation=False, verbose=False
                )
                return [len(ids) for ids in enc["input_ids"]]

        self._predict = predict
        self._pair_tokens = pair_tokens
        self.model_calls = 0  # 모델로 계산한 쌍 수 (캐시 미스)
        self.cache_hits = 0
        self._truncated: set[str] = set()  # max_length를 넘은 (모델, 질문, 청크) 키

    @property
    def truncated_pairs(self) -> int:
        """지금까지 본 서로 다른 쌍 중 max_length를 넘어 잘린 쌍 수."""
        return len(self._truncated)

    def score(self, question: str, chunks: Sequence[RerankChunk]) -> list[float]:
        keys = [score_cache_key(self.model_name, question, c.chunk_hash) for c in chunks]
        scores: list[float | None] = [None] * len(chunks)
        if self.cache is not None:
            for i, key in enumerate(keys):
                cached = self.cache.get(key)
                if cached is not None:
                    scores[i] = float(cached["score"])
                    if cached["truncated"]:
                        self._truncated.add(key)
            self.cache_hits += sum(s is not None for s in scores)

        todo = [i for i, s in enumerate(scores) if s is None]
        if todo:
            pairs = [(question, chunks[i].text) for i in todo]
            predicted = [float(s) for s in self._predict(pairs)]
            if len(predicted) != len(pairs):
                raise RuntimeError(f"리랭크 점수 개수 불일치: {len(pairs)} → {len(predicted)}")
            lengths = self._pair_tokens(pairs)
            self.model_calls += len(pairs)
            for i, s, n in zip(todo, predicted, lengths, strict=True):
                scores[i] = s
                truncated = n > self.max_length
                if truncated:
                    self._truncated.add(keys[i])
                if self.cache is not None:
                    self.cache.put(keys[i], s, truncated)
        return [s for s in scores if s is not None]

    def config(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "device": "cpu",
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "score_cache": self.cache is not None,
            "score_cache_key": "sha256(model + '\\n' + question + '\\n' + chunk_hash)",
            "truncated_pairs": self.truncated_pairs,
            "model_calls_this_run": self.model_calls,
            "cache_hits_this_run": self.cache_hits,
        }


@dataclass(frozen=True)
class RerankHit(SearchHit):
    """score = rerank_score, rank는 리랭크 후 순위. hybrid_rank는 하이브리드 합산 순위."""

    rerank_score: float = 0.0
    hybrid_rank: int = 0
    vector_rank: int | None = None
    bm25_rank: int | None = None


class Reranker(Protocol):
    def score(self, question: str, chunks: Sequence[RerankChunk]) -> list[float]: ...


class HybridLike(Protocol):
    def search(self, question: str, k: int) -> Sequence[Any]: ...


class RerankSearcher:
    def __init__(
        self,
        hybrid: HybridLike,
        reranker: Reranker,
        chunks: Mapping[str, RerankChunk],
        *,
        candidates: int = DEFAULT_CANDIDATES,
    ) -> None:
        self._hybrid = hybrid
        self._reranker = reranker
        self._chunks = chunks
        self.candidates = candidates
        self.last_timing: dict[str, float] = {}

    def search(self, question: str, k: int) -> list[RerankHit]:
        t0 = time.perf_counter()
        fused = list(self._hybrid.search(question, self.candidates))
        t1 = time.perf_counter()
        missing = [h.chunk_id for h in fused if h.chunk_id not in self._chunks]
        if missing:
            raise KeyError(f"청크 본문 없음: {missing}")
        scores = self._reranker.score(question, [self._chunks[h.chunk_id] for h in fused])
        order = sorted(zip(fused, scores, strict=True), key=lambda x: (-x[1], x[0].rank))[:k]
        hits = [
            RerankHit(
                chunk_id=h.chunk_id,
                doc_id=h.doc_id,
                score=s,
                rank=i,
                rerank_score=s,
                hybrid_rank=h.rank,
                vector_rank=getattr(h, "vector_rank", None),
                bm25_rank=getattr(h, "bm25_rank", None),
            )
            for i, (h, s) in enumerate(order, start=1)
        ]
        t2 = time.perf_counter()
        self.last_timing = {
            "hybrid_ms": (t1 - t0) * 1000,
            "rerank_ms": (t2 - t1) * 1000,
            "total_ms": (t2 - t0) * 1000,
        }
        return hits

    def config(self) -> dict[str, Any]:
        return {
            "candidates": self.candidates,
            "order": "rerank_score desc, hybrid_rank asc",
            "timing": "hybrid_ms(벡터 DB + BM25 + RRF) / rerank_ms(점수 + 정렬), 질문 임베딩 제외",
        }
