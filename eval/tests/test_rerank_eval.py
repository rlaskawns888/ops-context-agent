"""hybrid_rrf_rerank 어댑터·레지스트리, 지연시간 벤치 집계 (DB·모델 없음)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import bench_rerank_latency as bench_mod
import retriever as retriever_mod
from agent_api.search.rerank import CrossEncoderReranker, FileScoreCache, RerankChunk
from retriever import HybridRRFRerankRetriever, validate_hits


class FakeHybridSearcher:
    def search(self, question: str, k: int) -> list[Any]:
        from agent_api.search.hybrid import HybridHit

        order = ["A#0", "B#0", "C#0"][:k]
        return [
            HybridHit(c, c[0], 1.0 / i, i, vector_rank=i, bm25_rank=None)
            for i, c in enumerate(order, 1)
        ]


class FakeHybridRetriever:
    """HybridRRFRetriever 대역."""

    def __init__(self) -> None:
        self._searcher = FakeHybridSearcher()
        self.closed = False

    def planned_embed_calls(self, questions: list[str]) -> int:
        return 0

    def prepare(self, questions: list[str]) -> int:
        return 0

    def config(self) -> dict[str, Any]:
        return {"rrf_k": 60, "top_n": 40}

    def close(self) -> None:
        self.closed = True


SCORES = {"A#0": 0.2, "B#0": 0.1, "C#0": 0.9}
CHUNKS = {c: RerankChunk(c, c, f"h{c}") for c in SCORES}


def fake_reranker(cache: FileScoreCache | None = None) -> CrossEncoderReranker:
    return CrossEncoderReranker(
        cache=cache,
        predict=lambda pairs: [SCORES[t] for _, t in pairs],
        pair_tokens=lambda pairs: [10] * len(pairs),
    )


def make(n: int, cache: FileScoreCache | None = None) -> HybridRRFRerankRetriever:
    return HybridRRFRerankRetriever(
        n,
        hybrid=FakeHybridRetriever(),  # type: ignore[arg-type]
        reranker=fake_reranker(cache),
        chunks=CHUNKS,
    )


def test_registry_names() -> None:
    for n in (10, 20, 40):
        factory = retriever_mod.RETRIEVERS[f"hybrid_rrf_rerank_n{n}"]
        assert factory.args == (n,)  # type: ignore[attr-defined]


def test_adapter_hits_extra_and_config(tmp_path: Path) -> None:
    r = make(2, FileScoreCache(tmp_path))
    assert r.name == "hybrid_rrf_rerank_n2"
    hits = r.retrieve("q", 5)
    validate_hits(hits, 5)
    # 후보 2개(A, B)만 리랭크 → A(0.2), B(0.1)
    assert [(h.chunk_id, h.extra) for h in hits] == [
        ("A#0", {"hybrid_rank": 1, "vector_rank": 1, "bm25_rank": None}),
        ("B#0", {"hybrid_rank": 2, "vector_rank": 2, "bm25_rank": None}),
    ]
    cfg = r.config()
    assert cfg["candidates"] == 2
    assert cfg["reranker"]["model"] == "BAAI/bge-reranker-v2-m3"
    assert cfg["reranker"]["max_length"] == 1024
    assert cfg["reranker"]["score_cache"] is True
    assert cfg["reranker"]["truncated_pairs"] == 0
    assert cfg["hybrid"] == {"rrf_k": 60, "top_n": 40}
    assert "비교에 쓰지 않는다" in cfg["latency_note"]
    r.close()
    assert r.hybrid.closed  # type: ignore[attr-defined]


def test_n40_fills_cache_then_n10_uses_it(tmp_path: Path) -> None:
    r40 = make(40, FileScoreCache(tmp_path))
    assert [h.chunk_id for h in r40.retrieve("q", 5)] == ["C#0", "A#0", "B#0"]
    r10 = make(10, FileScoreCache(tmp_path))
    r10.retrieve("q", 5)
    assert r10.reranker.model_calls == 0 and r10.reranker.cache_hits == 3


def test_bench_excludes_warmup() -> None:
    class Timed:
        def __init__(self) -> None:
            self.calls = 0
            self.last_timing: dict[str, float] = {}

        def retrieve(self, question: str, k: int) -> list[Any]:
            self.calls += 1
            v = 1000.0 if self.calls == 1 else float(self.calls)  # warm-up만 느림
            self.last_timing = {"hybrid_ms": 1.0, "rerank_ms": v, "total_ms": v + 1}
            return []

        _searcher = None

    t = Timed()
    stats = bench_mod.bench(t, ["q1", "q2", "q3"])
    assert t.calls == 4
    assert stats["rerank_ms"] == {"n": 3, "p50_ms": 3.0, "p95_ms": 4.0, "max_ms": 4.0}
    assert stats["total_ms"]["max_ms"] == 5.0


def test_bench_refuses_existing(tmp_path: Path) -> None:
    (tmp_path / bench_mod.OUT_NAME).write_text("x", encoding="utf-8")
    assert bench_mod.main(["--out-dir", str(tmp_path)]) == 1


@pytest.mark.parametrize("key", ["cpu", "logical_cores", "torch"])
def test_machine_info(key: str) -> None:
    assert bench_mod.machine_info()[key]
