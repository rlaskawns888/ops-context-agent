"""후보 상한 측정 테스트 (DB·API 없음)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import measure_candidate_ceiling as mod
from retriever import Hit


def make_hits(*doc_ids: str) -> list[Hit]:
    return [Hit(f"{d}#{i}", d, 1.0 / i, i) for i, d in enumerate(doc_ids, 1)]


def record(qid: str, strict: int | None, wide: int | None = 1, **kw: Any) -> dict[str, Any]:
    return {
        "qid": qid,
        "qtype": "base",
        "gold_type": "policy",
        "answer_doc_ids_strict": ["A"],
        "first_strict_rank": strict,
        "first_wide_rank": wide,
        "fused_len": 80,
    } | kw


def test_first_gold_rank_uses_chunk_rank_of_first_chunk() -> None:
    # X의 청크 3개가 앞을 차지하면 A는 문서 순위 2가 아니라 청크 순위 4
    hits = make_hits("X", "X", "X", "A", "A", "B")
    assert mod.first_gold_rank(hits, ["A"]) == 4
    assert mod.first_gold_rank(hits, ["B", "A"]) == 4


def test_first_gold_rank_none_when_absent() -> None:
    assert mod.first_gold_rank(make_hits("X", "Y"), ["A"]) is None
    assert mod.first_gold_rank([], ["A"]) is None


def test_ceiling_boundary_and_null() -> None:
    s = mod.ceiling_stats([5, 6, 40, 41, None])
    assert s["n"] == 5
    assert [s[f"count@{n}"] for n in mod.NS] == [1, 2, 2, 2, 3]
    assert s["ceiling@5"] == 0.2 and s["ceiling@40"] == 0.6


def test_summarize_groups() -> None:
    s = mod.summarize([record("Q1", 1), record("Q2", 7, 2, qtype="variant", gold_type="multihop")])
    assert s["strict"]["all"]["count@5"] == 1 and s["wide"]["all"]["count@5"] == 2
    assert set(s["strict"]["qtype"]) == {"base", "variant"}
    assert s["strict"]["gold_type"]["multihop"]["ceiling@5"] == 0.0
    assert s["strict"]["gold_type"]["multihop"]["ceiling@10"] == 1.0


def test_check_reference() -> None:
    ref = {
        "config": {"dataset_sha256": "s"},
        "per_question": [
            {"qid": "Q1", "strict": {"hit": 1}},
            {"qid": "Q2", "strict": {"hit": 0}},
            {"qid": "Q3", "strict": None},
        ],
    }
    mod.check_reference([record("Q1", 5), record("Q2", 6)], "s", ref)
    with pytest.raises(ValueError, match="Q2"):
        mod.check_reference([record("Q1", 5), record("Q2", 5)], "s", ref)
    with pytest.raises(ValueError, match="dataset_sha256"):
        mod.check_reference([record("Q1", 5)], "other", ref)


def test_render_lists_only_beyond_top5() -> None:
    rows = [record("Q1", 5), record("Q2", 6), record("Q3", None)]
    md = mod.render(mod.summarize(rows), rows)
    assert "| Q1 |" not in md
    assert "| Q2 | policy | 6 | A |" in md
    assert "| Q3 | policy | null | A |" in md


class FakeRetriever:
    name = "hybrid_rrf"

    def __init__(self, misses: int) -> None:
        self.misses = misses
        self.closed = False

    def planned_embed_calls(self, questions: list[str]) -> int:
        assert len(questions) == 90  # no_answer 제외
        return self.misses

    def config(self) -> dict[str, Any]:
        return {"top_n": 40}

    def retrieve(self, question: str, k: int) -> list[Hit]:
        assert self.misses == 0, "캐시 미스면 검색하지 않아야 함"
        assert k == 80
        return []

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize(("misses", "code"), [(3, 2), (0, 3)])
def test_main_aborts_without_writing(
    misses: int,
    code: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """캐시 미스(2)·정합성 불일치(3)면 파일을 쓰지 않고 중단."""
    fake = FakeRetriever(misses)
    monkeypatch.setattr(mod, "get_retriever", lambda name: fake)
    assert mod.main(["--out-dir", str(tmp_path)]) == code
    assert f"캐시 미스 {misses}건" in capsys.readouterr().out
    assert fake.closed and not list(tmp_path.iterdir())


@pytest.mark.parametrize("ext", ["json", "md"])
def test_main_refuses_existing(ext: str, tmp_path: Path) -> None:
    (tmp_path / f"{mod.OUT_STEM}.{ext}").write_text("x", encoding="utf-8")
    assert mod.main(["--out-dir", str(tmp_path)]) == 1
