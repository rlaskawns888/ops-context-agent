"""hybrid_rrf_graph 어댑터·정합성 체크, run_search_eval 단계별 시간·부가 정보 (DB·Neo4j 없음)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

import retriever as retriever_mod
from agent_api.search.entity_link import LinkedEntities
from agent_api.search.graph_search import GraphSearcher
from agent_api.search.types import CorpusChunk, SearchHit
from retriever import Hit, check_empty_graph_matches_hybrid, validate_hits
from run_search_eval import evaluate, main

DATASET = Path("eval/datasets/search_v1.jsonl")


def load_rows() -> list[dict[str, Any]]:
    with DATASET.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------- 정합성 체크 ----------


def hit(rank: int, chunk_id: str, score: float, **extra: Any) -> dict[str, Any]:
    return {
        "rank": rank,
        "chunk_id": chunk_id,
        "doc_id": chunk_id.split("#")[0],
        "score": score,
        "extra": {"vector_rank": rank, "bm25_rank": None} | extra,
    }


def reference(sha: str = "s") -> dict[str, Any]:
    return {
        "config": {"dataset_sha256": sha},
        "per_question": [
            {"qid": "Q1", "hits": [hit(1, "A#0", 0.5), hit(2, "B#0", 0.4)]},
            {"qid": "Q2", "hits": [hit(1, "C#0", 0.5)]},
        ],
    }


def record(qid: str, hits: list[dict[str, Any]], graph_list_len: int) -> dict[str, Any]:
    return {"qid": qid, "hits": hits, "retrieval_info": {"graph_list_len": graph_list_len}}


def test_check_passes_for_identical_empty_graph_questions() -> None:
    per_question = [
        # graph_rank 등 추가 extra는 비교하지 않는다
        record("Q1", [hit(1, "A#0", 0.5, graph_rank=None), hit(2, "B#0", 0.4)], 0),
        record("Q2", [hit(1, "Z#0", 0.9)], 3),  # 그래프 목록이 있으면 비교 안 함
    ]
    got = check_empty_graph_matches_hybrid(per_question, reference(), "s")
    assert got == {"status": "pass", "checked_qids": ["Q1"], "n_checked": 1}


@pytest.mark.parametrize(
    "hits",
    [
        [hit(1, "B#0", 0.5), hit(2, "A#0", 0.4)],  # 순서
        [hit(1, "A#0", 0.5000001), hit(2, "B#0", 0.4)],  # 점수
        [hit(1, "A#0", 0.5)],  # 개수
        [hit(1, "A#0", 0.5, vector_rank=9), hit(2, "B#0", 0.4)],  # 구성 순위
    ],
)
def test_check_fails_on_any_difference(hits: list[dict[str, Any]]) -> None:
    with pytest.raises(ValueError, match="Q1"):
        check_empty_graph_matches_hybrid([record("Q1", hits, 0)], reference(), "s")


def test_check_fails_on_dataset_mismatch_or_unknown_qid() -> None:
    with pytest.raises(ValueError, match="dataset_sha256"):
        check_empty_graph_matches_hybrid([], reference("other"), "s")
    with pytest.raises(ValueError, match="Q9"):
        check_empty_graph_matches_hybrid([record("Q9", [], 0)], reference(), "s")


# ---------- 어댑터 ----------


class FakeComponent:
    def __init__(self, name: str, chunk_ids: list[str]) -> None:
        self.name = name
        self._searcher = self
        self.hits = [SearchHit(c, c.split("#")[0], 1.0, i) for i, c in enumerate(chunk_ids, 1)]
        self.closed = False

    def search(self, question: str, k: int) -> list[Any]:
        return self.hits[:k]

    def config(self) -> dict[str, Any]:
        return {"of": self.name}

    def planned_embed_calls(self, questions: list[str]) -> int:
        return 0

    def close(self) -> None:
        self.closed = True


class FakeLinker:
    def link(self, question: str) -> LinkedEntities:
        return LinkedEntities(error_codes=["E-101"]) if "E-101" in question else LinkedEntities()


class FakeDriver:
    def __init__(self) -> None:
        self.closed = False

    def execute_query(self, query: str, parameters: Any = None, **kw: Any):
        from agent_api.search import graph_search as g

        if query == g.ERROR_SOURCES_QUERY:
            return [{"source_id": "D", "paths": 1}], None, None
        return [], None, None

    def close(self) -> None:
        self.closed = True


def make_adapter(tmp_path: Path) -> tuple[retriever_mod.HybridRRFGraphRetriever, Any, Any]:
    vector = FakeComponent("vector_te3l", ["A#0", "B#0"])
    bm25 = FakeComponent("bm25", ["B#0", "C#0"])
    hybrid = retriever_mod.HybridRRFRetriever(vector=vector, bm25=bm25)  # type: ignore[arg-type]
    driver = FakeDriver()
    chunks = [CorpusChunk(c, c[0], "") for c in ("A#0", "B#0", "C#0", "D#0", "D#1")]
    r = retriever_mod.HybridRRFGraphRetriever(
        hybrid=hybrid,
        driver=driver,
        linker=FakeLinker(),
        chunks=chunks,
        reference_path=tmp_path / "ref.json",
    )
    return r, vector, driver


def test_registry_has_graph_retriever() -> None:
    assert retriever_mod.RETRIEVERS["hybrid_rrf_graph"] is retriever_mod.HybridRRFGraphRetriever


def test_adapter_no_link_equals_hybrid(tmp_path: Path) -> None:
    r, _, _ = make_adapter(tmp_path)
    got = r.retrieve("q", 5)
    expected = r.hybrid.retrieve("q", 5)

    validate_hits(got, 5)
    assert [(h.chunk_id, h.score, h.rank) for h in got] == [
        (h.chunk_id, h.score, h.rank) for h in expected
    ]
    assert all(h.extra["graph_rank"] is None for h in got)  # type: ignore[index]
    assert r.last_info["graph_list_len"] == 0


def test_adapter_graph_list_and_config(tmp_path: Path) -> None:
    r, _, driver = make_adapter(tmp_path)
    got = r.retrieve("E-101 오류", 5)

    d = next(h for h in got if h.doc_id == "D")
    assert d.chunk_id == "D#0"  # 벡터 목록에 없음 → 청크 번호가 가장 앞선 것
    assert d.extra == {"vector_rank": None, "bm25_rank": None, "graph_rank": 1, "graph_hop": 0}
    assert r.last_info["graph_list_len"] == 1
    assert set(r.last_timing) == {"hybrid_ms", "graph_ms", "total_ms"}

    cfg = r.config()
    assert (cfg["rrf_k"], cfg["top_n"], cfg["graph_top_n"]) == (60, 40, 40)
    assert cfg["weights"] == {"vector": 1.0, "bm25": 1.0, "graph": 1.0}
    assert cfg["graph_list"]["max_hop"] == 1
    assert "AuraDB" in cfg["latency_note"] and "네트워크" in cfg["latency_note"]
    assert set(cfg["retrievers"]) == {"vector_te3l", "bm25"}

    r.close()
    assert driver.closed


def test_adapter_check_result_reads_reference(tmp_path: Path) -> None:
    r, _, _ = make_adapter(tmp_path)
    (tmp_path / "ref.json").write_text(json.dumps(reference()), encoding="utf-8")
    got = r.check_result([record("Q2", [hit(1, "C#0", 0.5)], 0)], "s")
    assert got["status"] == "pass" and got["reference"].endswith("ref.json")


def test_graph_searcher_used_with_max_hop_1(tmp_path: Path) -> None:
    r, _, _ = make_adapter(tmp_path)
    graph = r._searcher._graph
    assert isinstance(graph, GraphSearcher) and graph.max_hop == 1


# ---------- run_search_eval: last_timing / last_info / check_result ----------


class TimedRetriever:
    name = "timed"

    def __init__(self, fail_check: bool = False) -> None:
        self.fail_check = fail_check
        self.last_timing: dict[str, float] = {}
        self.last_info: dict[str, Any] = {}
        self.n = 0

    def config(self) -> dict[str, Any]:
        return {}

    def retrieve(self, question: str, k: int) -> list[Hit]:
        self.n += 1
        self.last_timing = {"hybrid_ms": 1.0, "graph_ms": float(self.n), "total_ms": self.n + 1.0}
        self.last_info = {"graph_list_len": 0}
        return [Hit("A#0", "A", 1.0, 1)]

    def check_result(self, per_question: list[dict[str, Any]], sha: str) -> dict[str, Any]:
        if self.fail_check:
            raise ValueError("불일치 Q1")
        assert sha == hashlib.sha256(DATASET.read_bytes()).hexdigest()
        return {"status": "pass", "n_checked": len(per_question)}


def test_evaluate_records_timing_and_info() -> None:
    rows = load_rows()[:3]
    result = evaluate(TimedRetriever(), rows)

    assert [r["timing_ms"]["graph_ms"] for r in result["per_question"]] == [1.0, 2.0, 3.0]
    assert result["per_question"][0]["retrieval_info"] == {"graph_list_len": 0}
    assert result["latency_breakdown"]["graph_ms"]["p50_ms"] == 2.0
    assert set(result["latency_breakdown"]) == {"hybrid_ms", "graph_ms", "total_ms"}


def test_evaluate_without_timing_has_no_breakdown() -> None:
    class Plain:
        name = "plain"

        def config(self) -> dict[str, Any]:
            return {}

        def retrieve(self, question: str, k: int) -> list[Hit]:
            return []

    result = evaluate(Plain(), load_rows()[:2])
    assert "latency_breakdown" not in result
    assert "timing_ms" not in result["per_question"][0]


@pytest.mark.parametrize("fail", [False, True])
def test_cli_result_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool) -> None:
    monkeypatch.setattr(retriever_mod, "RETRIEVERS", {"timed": lambda: TimedRetriever(fail)})
    code = main(["--retriever", "timed", "--exp", "g", "--out-dir", str(tmp_path), "--core30"])
    out = tmp_path / "search_g.json"
    if fail:
        assert code == 3 and not out.exists()
    else:
        assert code == 0
        cfg = json.loads(out.read_text(encoding="utf-8"))["config"]
        assert cfg["result_check"] == {"status": "pass", "n_checked": 30}
