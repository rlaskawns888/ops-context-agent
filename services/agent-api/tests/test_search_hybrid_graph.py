"""하이브리드 + 그래프 RRF 테스트 (DB·Neo4j 없음: 가짜 검색기·링크·그래프)."""

from __future__ import annotations

from typing import Any

import pytest

from agent_api.search import hybrid_graph as hg
from agent_api.search.entity_link import LinkedEntities
from agent_api.search.graph_search import GraphCandidates
from agent_api.search.hybrid import rrf_fuse
from agent_api.search.types import CorpusChunk, SearchHit


def hits(*chunk_ids: str) -> list[SearchHit]:
    return [
        SearchHit(chunk_id=c, doc_id=c.split("#")[0], score=1.0 / i, rank=i)
        for i, c in enumerate(chunk_ids, 1)
    ]


def cand(paths: dict[int, dict[str, int]], mode: str = "error") -> GraphCandidates:
    return GraphCandidates(
        mode=mode,  # type: ignore[arg-type]
        hops={h: frozenset(p) for h, p in paths.items()},
        paths=paths,
    )


DOC_CHUNKS = {
    "A": ["A#0", "A#1", "A#2"],
    "B": ["B#0"],
    "C": ["C#0", "C#1"],
    "D": ["D#0"],
    "E": ["E#0"],
}


# -- 그래프 목록 순위 ---------------------------------------------------------


def test_order_hop0_first_then_paths_desc_then_doc_id() -> None:
    c = cand({0: {"D": 1, "B": 3}, 1: {"A": 2, "C": 2, "E": 5}})
    assert hg.order_graph_docs(c) == [
        ("B", 0, 3),
        ("D", 0, 1),
        ("E", 1, 5),
        ("A", 1, 2),  # 경로 수 동률 → doc_id 순
        ("C", 1, 2),
    ]


def test_doc_in_both_hops_counts_as_hop0_with_hop0_paths() -> None:
    c = cand({0: {"A": 1}, 1: {"A": 9, "B": 1}})
    assert hg.order_graph_docs(c) == [("A", 0, 1), ("B", 1, 1)]


def test_hop2_is_never_used() -> None:
    c = cand({0: {}, 1: {"A": 1}, 2: {"B": 99}})
    assert [d for d, _, _ in hg.order_graph_docs(c)] == ["A"]


# -- 문서 → 청크 ----------------------------------------------------------------


def test_pick_chunk_best_vector_rank() -> None:
    vector_ranks = {"X#0": 1, "A#2": 3, "A#1": 7}
    assert hg.pick_chunk("A", vector_ranks, DOC_CHUNKS) == "A#2"


def test_pick_chunk_falls_back_to_first_chunk_number() -> None:
    chunks = {"A": ["A#2", "A#10", "A#1"]}
    by_doc = hg.chunks_by_doc(CorpusChunk(c, "A", "") for c in chunks["A"])
    assert by_doc == {"A": ["A#1", "A#2", "A#10"]}  # 문자열 순이 아니라 번호 순
    assert hg.pick_chunk("A", {}, by_doc) == "A#1"


def test_pick_chunk_none_when_doc_has_no_chunks() -> None:
    assert hg.pick_chunk("Z", {}, DOC_CHUNKS) is None


def test_build_graph_list_ranks_skips_and_caps() -> None:
    c = cand({0: {"Z": 5, "A": 1}, 1: {"B": 1, "C": 1, "D": 1}})
    items, skipped = hg.build_graph_list(c, hits("C#1", "A#2"), DOC_CHUNKS, limit=3)

    assert [(g.rank, g.doc_id, g.chunk_id, g.hop) for g in items] == [
        (1, "A", "A#2", 0),
        (2, "B", "B#0", 1),
        (3, "C", "C#1", 1),
    ]
    assert skipped == ["Z"]  # 코퍼스에 청크 없음


# -- RRF ----------------------------------------------------------------------


def test_empty_graph_list_equals_hybrid_rrf() -> None:
    v = hits("A#0", "B#0", "C#0", "D#0")
    b = hits("C#0", "E#0", "A#1", "B#0")
    expected = rrf_fuse(v, b, 5)
    got = hg.rrf_fuse3(v, b, [], 5)

    assert [(h.chunk_id, h.doc_id, h.score, h.rank, h.vector_rank, h.bm25_rank) for h in got] == [
        (h.chunk_id, h.doc_id, h.score, h.rank, h.vector_rank, h.bm25_rank) for h in expected
    ]
    assert all(h.graph_rank is None and h.graph_hop is None for h in got)


def test_graph_list_adds_third_term_and_new_chunks() -> None:
    v = hits("A#0", "B#0")
    b = hits("B#0", "A#0")
    graph = [hg.GraphListItem("C", "C#0", hop=0, paths=1, rank=1)]
    got = hg.rrf_fuse3(v, b, graph, 3, rrf_k=60)

    by_chunk = {h.chunk_id: h for h in got}
    assert by_chunk["C#0"].score == pytest.approx(1 / 61)
    assert by_chunk["C#0"].graph_rank == 1 and by_chunk["C#0"].graph_hop == 0
    assert by_chunk["C#0"].vector_rank is None
    assert by_chunk["A#0"].score == pytest.approx(1 / 61 + 1 / 62)
    assert [h.chunk_id for h in got] == ["A#0", "B#0", "C#0"]  # A·B 동점 → chunk_id 순


def test_graph_term_can_lift_chunk() -> None:
    v = hits("A#0", "B#0")
    b = hits("A#0", "B#0")
    graph = [hg.GraphListItem("B", "B#0", hop=0, paths=1, rank=1)]
    got = hg.rrf_fuse3(v, b, graph, 2)
    assert [h.chunk_id for h in got] == ["B#0", "A#0"]


# -- 검색기 ---------------------------------------------------------------------


class FakeSearcher:
    def __init__(self, result: list[SearchHit]) -> None:
        self.result = result
        self.calls: list[int] = []

    def search(self, question: str, k: int) -> list[SearchHit]:
        self.calls.append(k)
        return self.result[:k]


class FakeLinker:
    def __init__(self, linked: LinkedEntities) -> None:
        self.linked = linked

    def link(self, question: str) -> LinkedEntities:
        return self.linked


class FakeGraph:
    max_hop = 1

    def __init__(self, result: GraphCandidates) -> None:
        self.result = result
        self.calls: list[LinkedEntities] = []

    def candidates(self, linked: LinkedEntities) -> GraphCandidates:
        self.calls.append(linked)
        return self.result


def make_searcher(linked: LinkedEntities, graph_cand: GraphCandidates, **kw: Any):
    v = FakeSearcher(hits("A#0", "B#0", "C#1"))
    b = FakeSearcher(hits("B#0", "D#0"))
    graph = FakeGraph(graph_cand)
    s = hg.HybridGraphSearcher(v, b, FakeLinker(linked), graph, DOC_CHUNKS, **kw)
    return s, v, b, graph


def test_no_link_gives_same_result_as_hybrid() -> None:
    s, v, b, _ = make_searcher(LinkedEntities(), cand({}, mode="none"))
    got = s.search("q", 5)
    expected = rrf_fuse(v.result, b.result, 5)

    assert [(h.chunk_id, h.score, h.rank) for h in got] == [
        (h.chunk_id, h.score, h.rank) for h in expected
    ]
    assert s.last_info["graph_list_len"] == 0
    assert s.last_info["graph_mode"] == "none"


def test_search_uses_top_n_and_records_timing_and_info() -> None:
    s, v, b, graph = make_searcher(
        LinkedEntities(error_codes=["E-101"]), cand({0: {"C": 2}, 1: {"E": 1}}), top_n=3
    )
    got = s.search("q", 5)

    assert v.calls == [3] and b.calls == [3]
    assert graph.calls == [LinkedEntities(error_codes=["E-101"])]
    c = next(h for h in got if h.doc_id == "C")
    assert c.chunk_id == "C#1"  # 벡터 목록의 청크
    assert (c.graph_rank, c.graph_hop) == (1, 0)
    assert set(s.last_timing) == {"hybrid_ms", "graph_ms", "total_ms"}
    assert s.last_timing["total_ms"] >= s.last_timing["graph_ms"]
    assert s.last_info["graph_list"][1] == {
        "rank": 2,
        "doc_id": "E",
        "chunk_id": "E#0",
        "hop": 1,
        "paths": 1,
    }
    assert s.config()["weights"] == {"vector": 1.0, "bm25": 1.0, "graph": 1.0}
    assert s.config()["graph_top_n"] == 3


def test_requires_graph_max_hop_1() -> None:
    graph = FakeGraph(cand({}))
    graph.max_hop = 2
    with pytest.raises(ValueError):
        hg.HybridGraphSearcher(
            FakeSearcher([]), FakeSearcher([]), FakeLinker(LinkedEntities()), graph, {}
        )
