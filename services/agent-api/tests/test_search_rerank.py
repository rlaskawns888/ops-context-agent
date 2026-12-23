"""리랭크: 정렬·동점·후보 부족·캐시 (가짜 scorer, 모델 없음). 실제 모델은 -m model."""

import pytest

from agent_api.search.hybrid import HybridHit
from agent_api.search.rerank import (
    DEFAULT_MODEL,
    CrossEncoderReranker,
    FileScoreCache,
    RerankChunk,
    RerankSearcher,
    score_cache_key,
)

# 본문 → 가짜 점수, 본문 → 가짜 토큰 수
SCORES = {"a": 0.1, "b": 0.9, "c": 0.5, "d": 0.5, "long": 0.3}


class FakeModel:
    def __init__(self):
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs):
        self.calls.append(pairs)
        return [SCORES[t] for _, t in pairs]

    @staticmethod
    def pair_tokens(pairs):
        return [2000 if t == "long" else 10 for _, t in pairs]


def make_reranker(model, cache=None, max_length=1024):
    return CrossEncoderReranker(
        cache=cache, max_length=max_length, predict=model.predict, pair_tokens=model.pair_tokens
    )


def chunk(cid):
    return RerankChunk(chunk_id=f"{cid.upper()}#0", text=cid, chunk_hash=f"h-{cid}")


CHUNKS = {c.chunk_id: c for c in map(chunk, SCORES)}


class FakeHybrid:
    def __init__(self, order):
        self.order = order
        self.seen: list[int] = []

    def search(self, question, k):
        self.seen.append(k)
        return [
            HybridHit(
                chunk_id=f"{c.upper()}#0",
                doc_id=c.upper(),
                score=1.0 / i,
                rank=i,
                vector_rank=i,
                bm25_rank=None,
            )
            for i, c in enumerate(self.order[:k], start=1)
        ]


def test_sort_by_rerank_score_and_keep_hybrid_ranks():
    hybrid = FakeHybrid(["a", "b", "c"])
    s = RerankSearcher(hybrid, make_reranker(FakeModel()), CHUNKS, candidates=40)
    out = s.search("q", 5)
    assert hybrid.seen == [40]
    assert [h.chunk_id for h in out] == ["B#0", "C#0", "A#0"]
    assert [h.rank for h in out] == [1, 2, 3]
    assert [h.hybrid_rank for h in out] == [2, 3, 1]
    assert [h.score for h in out] == [h.rerank_score for h in out] == [0.9, 0.5, 0.1]
    assert (out[0].vector_rank, out[0].bm25_rank, out[0].doc_id) == (2, None, "B")
    assert set(s.last_timing) == {"hybrid_ms", "rerank_ms", "total_ms"}
    t = s.last_timing
    assert t["total_ms"] == pytest.approx(t["hybrid_ms"] + t["rerank_ms"])


def test_tie_broken_by_hybrid_rank():
    # c·d 둘 다 0.5 → 하이브리드 순위가 앞선 쪽이 먼저
    for order, expected in ((["d", "c"], ["D#0", "C#0"]), (["c", "d"], ["C#0", "D#0"])):
        s = RerankSearcher(FakeHybrid(order), make_reranker(FakeModel()), CHUNKS)
        assert [h.chunk_id for h in s.search("q", 5)] == expected


def test_candidates_cut_and_fewer_than_n():
    model = FakeModel()
    s = RerankSearcher(FakeHybrid(["a", "b", "c", "d"]), make_reranker(model), CHUNKS, candidates=2)
    # 후보 2개(a, b)만 점수 매김 → c(0.5)는 결과에 없다
    assert [h.chunk_id for h in s.search("q", 5)] == ["B#0", "A#0"]
    assert [t for _, t in model.calls[0]] == ["a", "b"]

    s = RerankSearcher(FakeHybrid(["a"]), make_reranker(FakeModel()), CHUNKS, candidates=40)
    assert [h.chunk_id for h in s.search("q", 5)] == ["A#0"]
    assert RerankSearcher(FakeHybrid([]), make_reranker(FakeModel()), CHUNKS).search("q", 5) == []


def test_top_k_after_rerank():
    s = RerankSearcher(FakeHybrid(["a", "b", "c"]), make_reranker(FakeModel()), CHUNKS)
    assert [h.chunk_id for h in s.search("q", 1)] == ["B#0"]


def test_missing_chunk_text_raises():
    s = RerankSearcher(FakeHybrid(["a"]), make_reranker(FakeModel()), {})
    with pytest.raises(KeyError, match="A#0"):
        s.search("q", 5)


def test_cache_key():
    k = score_cache_key("m", "질문", "h1")
    assert k == score_cache_key("m", "질문", "h1") and len(k) == 64
    assert len({k, score_cache_key("m2", "질문", "h1"), score_cache_key("m", "질문2", "h1"),
                score_cache_key("m", "질문", "h2")}) == 4  # fmt: skip


def test_cache_hit_and_miss(tmp_path):
    cache = FileScoreCache(tmp_path)
    model = FakeModel()
    r = make_reranker(model, cache)
    assert r.score("q", [chunk("a"), chunk("b")]) == [0.1, 0.9]
    assert (r.model_calls, r.cache_hits) == (2, 0)

    # 같은 질문: a·b는 캐시, c만 모델 계산 (입력 순서 유지)
    assert r.score("q", [chunk("b"), chunk("c"), chunk("a")]) == [0.9, 0.5, 0.1]
    assert [t for _, t in model.calls[-1]] == ["c"]
    assert (r.model_calls, r.cache_hits) == (3, 2)

    # 다른 질문 → 미스, 새 인스턴스(같은 디렉터리)는 모델 호출 없이 캐시만 사용
    r.score("q2", [chunk("a")])
    assert r.model_calls == 4
    model2 = FakeModel()
    r2 = make_reranker(model2, FileScoreCache(tmp_path))
    assert r2.score("q", [chunk("a"), chunk("c")]) == [0.1, 0.5]
    assert model2.calls == [] and r2.cache_hits == 2
    assert cache.get(score_cache_key(DEFAULT_MODEL, "q", "h-a")) == {
        "score": 0.1,
        "truncated": False,
    }


def test_cache_off_always_calls_model(tmp_path):
    model = FakeModel()
    r = make_reranker(model)
    r.score("q", [chunk("a")])
    r.score("q", [chunk("a")])
    assert len(model.calls) == 2 and r.cache_hits == 0
    assert r.config()["score_cache"] is False


def test_truncated_pairs_counted_once_and_restored_from_cache(tmp_path):
    model = FakeModel()
    r = make_reranker(model, FileScoreCache(tmp_path))
    r.score("q", [chunk("long"), chunk("a")])
    r.score("q", [chunk("long")])  # 같은 쌍 → 중복 카운트 안 함
    assert r.truncated_pairs == 1
    r2 = make_reranker(FakeModel(), FileScoreCache(tmp_path))
    r2.score("q", [chunk("long")])  # 캐시 히트에서도 잘림 여부 복원
    assert r2.truncated_pairs == 1 and r2.config()["truncated_pairs"] == 1
    assert make_reranker(FakeModel(), max_length=4096).score("q", [chunk("long")]) == [0.3]


def test_score_count_mismatch_raises():
    r = CrossEncoderReranker(predict=lambda pairs: [0.1], pair_tokens=lambda pairs: [1, 1])
    with pytest.raises(RuntimeError, match="개수 불일치"):
        r.score("q", [chunk("a"), chunk("b")])


@pytest.mark.model
def test_real_model_ranks_relevant_first():
    r = CrossEncoderReranker()
    scores = r.score(
        "VPN E-102 오류 해결 방법",
        [
            RerankChunk("x", "점심 메뉴는 김치찌개입니다.", "hx"),
            RerankChunk("y", "VPN E-102 오류는 인증서 만료가 원인입니다. 재발급하세요.", "hy"),
        ],
    )
    assert scores[1] > scores[0]
