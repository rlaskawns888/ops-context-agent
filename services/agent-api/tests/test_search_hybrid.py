"""RRF 합산: 손계산 예시, 동점, BM25 빈 목록, 구성 검색기 순위 기록."""

import pytest

from agent_api.search.hybrid import HybridSearcher, rrf_fuse
from agent_api.search.types import SearchHit


def hits(*chunk_ids):
    return [
        SearchHit(chunk_id=c, doc_id=c.split("#")[0], score=1.0 / i, rank=i)
        for i, c in enumerate(chunk_ids, start=1)
    ]


class FakeSearcher:
    def __init__(self, result):
        self.result = result
        self.seen: list[tuple[str, int]] = []

    def search(self, question, k):
        self.seen.append((question, k))
        return self.result[:k]


def test_rrf_chunks_in_both_lists():
    # A: 1/61 + 1/63 = 0.0163934 + 0.0158730 = 0.0322664
    # B: 1/62 + 1/61 = 0.0161290 + 0.0163934 = 0.0325225
    # C: 1/63 + 1/62 = 0.0158730 + 0.0161290 = 0.0320020
    out = rrf_fuse(hits("A#0", "B#0", "C#0"), hits("B#0", "C#0", "A#0"), 5)
    assert [h.chunk_id for h in out] == ["B#0", "A#0", "C#0"]
    assert [h.rank for h in out] == [1, 2, 3]
    assert [h.score for h in out] == pytest.approx([0.0325225, 0.0322664, 0.0320020], abs=1e-7)


def test_rrf_chunks_in_one_list_only():
    # B: 1/62 + 1/61 = 0.0325225, A: 1/61 + 0 = 0.0163934, C: 0 + 1/62 = 0.0161290
    out = rrf_fuse(hits("A#0", "B#0"), hits("B#0", "C#0"), 5)
    assert [h.chunk_id for h in out] == ["B#0", "A#0", "C#0"]
    assert [h.score for h in out] == pytest.approx([0.0325225, 0.0163934, 0.0161290], abs=1e-7)
    assert [(h.vector_rank, h.bm25_rank) for h in out] == [(2, 1), (1, None), (None, 2)]
    assert [h.doc_id for h in out] == ["B", "A", "C"]


def test_rrf_k_and_weights():
    # k=10, 가중치 2:1 → A: 2/11 = 0.1818182, B: 1/11 = 0.0909091
    out = rrf_fuse(hits("A#0"), hits("B#0"), 5, rrf_k=10, vector_weight=2.0)
    assert [(h.chunk_id, round(h.score, 7)) for h in out] == [
        ("A#0", 0.1818182),
        ("B#0", 0.0909091),
    ]


def test_tie_breaks_by_chunk_id():
    # 두 목록에서 순위가 서로 뒤바뀌면 점수가 같다. 벡터 1위가 Z여도 A가 먼저.
    out = rrf_fuse(hits("Z#0", "A#0"), hits("A#0", "Z#0"), 5)
    assert out[0].score == out[1].score
    assert [h.chunk_id for h in out] == ["A#0", "Z#0"]


def test_empty_bm25_keeps_vector_order():
    vector = hits("D#0", "B#1", "E#0", "A#0", "C#0", "F#0")
    s = HybridSearcher(FakeSearcher(vector), FakeSearcher([]))
    out = s.search("q", 5)
    assert [h.chunk_id for h in out] == [h.chunk_id for h in vector[:5]]
    assert [h.vector_rank for h in out] == [1, 2, 3, 4, 5]
    assert all(h.bm25_rank is None for h in out)


def test_searcher_requests_top_n_and_truncates_to_k():
    vector, bm25 = FakeSearcher(hits("A#0", "B#0", "C#0")), FakeSearcher(hits("C#0", "D#0"))
    out = HybridSearcher(vector, bm25).search("질문", 2)
    assert vector.seen == bm25.seen == [("질문", 40)]
    assert [(h.chunk_id, h.vector_rank, h.bm25_rank) for h in out] == [
        ("C#0", 3, 1),
        ("A#0", 1, None),
    ]


def test_config_records_parameters():
    cfg = HybridSearcher(FakeSearcher([]), FakeSearcher([])).config()
    assert (cfg["rrf_k"], cfg["top_n"]) == (60, 40)
    assert cfg["weights"] == {"vector": 1.0, "bm25": 1.0}
