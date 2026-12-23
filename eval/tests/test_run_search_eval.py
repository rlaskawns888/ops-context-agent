"""run_search_eval: 채점 지표, 청크 중복, coverage 분모, no_answer 제외, 넓은/엄격 기준, CLI."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

import retriever as retriever_mod
from retriever import Hit, validate_hits
from run_search_eval import (
    evaluate,
    fail_qids,
    main,
    percentile,
    read_qids_file,
    score_question,
    select_questions,
)

DATASET = Path("eval/datasets/search_v1.jsonl")


def load_rows() -> list[dict[str, Any]]:
    with DATASET.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def hits_for(doc_ids: list[str]) -> list[Hit]:
    return [
        Hit(chunk_id=f"{d}#{i}", doc_id=d, score=1.0 - i * 0.1, rank=i)
        for i, d in enumerate(doc_ids, start=1)
    ]


class OracleRetriever:
    """질문 → 정답 문서를 1위부터 (엄격 기준 먼저, 이어서 나머지 넓은 기준)."""

    name = "oracle"

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.by_question = {r["question"]: r for r in rows}

    def config(self) -> dict[str, Any]:
        return {"kind": "test-oracle"}

    def retrieve(self, question: str, k: int) -> list[Hit]:
        row = self.by_question[question]
        strict = row["answer_doc_ids_strict"]
        ordered = strict + [d for d in row["answer_doc_ids"] if d not in strict]
        return hits_for(ordered[:k])


class EmptyRetriever:
    name = "empty"

    def config(self) -> dict[str, Any]:
        return {}

    def retrieve(self, question: str, k: int) -> list[Hit]:
        return []


# ---------- 가짜 retriever: 전체 평가셋 ----------


def test_oracle_retriever_scores_all_ones() -> None:
    rows = load_rows()
    result = evaluate(OracleRetriever(rows), rows)
    summary = result["summary"]
    assert summary["n_no_answer"] == 10
    assert summary["n_scored"] == 90
    for criterion in ("wide", "strict"):
        all_ = summary[criterion]["all"]
        assert all_["n"] == 90
        assert all_["hit@5"] == all_["mrr@5"] == all_["coverage@5"] == 1.0
        for group in ("qtype", "variant_style", "gold_type"):
            for stats in summary[criterion][group].values():
                assert stats["hit@5"] == stats["mrr@5"] == stats["coverage@5"] == 1.0
        assert summary[criterion]["core30"]["n"] == 30
    assert fail_qids(result["per_question"]) == []


def test_empty_retriever_scores_all_zeros() -> None:
    rows = load_rows()
    result = evaluate(EmptyRetriever(), rows)
    for criterion in ("wide", "strict"):
        all_ = result["summary"][criterion]["all"]
        assert all_["hit@5"] == all_["mrr@5"] == all_["coverage@5"] == 0.0
    answerable = [r["qid"] for r in rows if r["qtype"] != "no_answer"]
    assert fail_qids(result["per_question"]) == answerable
    assert result["latency"]["n"] == 100


def test_summary_groups() -> None:
    rows = load_rows()
    summary = evaluate(EmptyRetriever(), rows)["summary"]["wide"]
    assert set(summary["qtype"]) == {"base", "variant"}
    assert set(summary["variant_style"]) == {"alias", "colloquial", "symptom"}
    assert (
        sum(s["n"] for s in summary["variant_style"].values()) == summary["qtype"]["variant"]["n"]
    )
    assert set(summary["gold_type"]) == {
        "tacit_fix",
        "multihop",
        "official_procedure",
        "policy",
        "policy_revision",
    }


# ---------- 채점 단위 케이스 ----------


def test_duplicate_chunks_count_first_rank_only() -> None:
    hits = [
        Hit("A#1", "A", 0.9, 1),
        Hit("A#2", "A", 0.8, 2),
        Hit("B#1", "B", 0.7, 3),
        Hit("A#3", "A", 0.6, 4),
        Hit("C#1", "C", 0.5, 5),
    ]
    s = score_question(hits, ["A", "X"], k=5)
    assert s == {"hit": 1, "first_rank": 1, "mrr": 1.0, "coverage": 0.5}  # A 1번만

    s = score_question(hits, ["B"], k=5)
    assert s["first_rank"] == 3  # 청크 순위 기준
    assert s["mrr"] == pytest.approx(1 / 3)
    assert s["coverage"] == 1.0


def test_coverage_denominator_capped_at_k() -> None:
    gold = [f"D{i}" for i in range(14)]
    assert score_question(hits_for(gold[:5]), gold, k=5)["coverage"] == 1.0
    assert score_question(hits_for(gold[:3] + ["X", "Y"]), gold, k=5)["coverage"] == 0.6
    # 정답 2개면 분모 2
    assert score_question(hits_for(["D0", "X"]), ["D0", "D1"], k=5)["coverage"] == 0.5


def test_hits_beyond_k_ignored() -> None:
    hits = hits_for(["X1", "X2", "X3", "X4", "X5", "G"])
    assert score_question(hits, ["G"], k=5)["hit"] == 0


def test_wide_strict_differ_when_only_followup_ticket_found() -> None:
    row = {
        "qid": "Q900",
        "question": "VPN E-102",
        "qtype": "base",
        "variant_style": None,
        "gold_type": "tacit_fix",
        "core30": False,
        "answer_doc_ids": ["SL-0001", "TK-0001", "TK-0036"],
        "answer_doc_ids_strict": ["SL-0001", "TK-0001"],
    }

    class FollowupOnly(EmptyRetriever):
        def retrieve(self, question: str, k: int) -> list[Hit]:
            return hits_for(["X", "TK-0036"])  # 재문의 티켓만

    rec = evaluate(FollowupOnly(), [row])["per_question"][0]
    assert rec["wide"] == {"hit": 1, "first_rank": 2, "mrr": 0.5, "coverage": pytest.approx(1 / 3)}
    assert rec["strict"] == {"hit": 0, "first_rank": None, "mrr": 0.0, "coverage": 0.0}


def test_no_answer_excluded_but_hits_recorded() -> None:
    rows = [r for r in load_rows() if r["qtype"] == "no_answer"][:2]
    rows.append(next(r for r in load_rows() if r["qtype"] == "base"))

    class Fixed(EmptyRetriever):
        def retrieve(self, question: str, k: int) -> list[Hit]:
            return hits_for(["Z"])

    result = evaluate(Fixed(), rows)
    assert result["summary"]["n_no_answer"] == 2
    assert result["summary"]["wide"]["all"]["n"] == 1
    na = result["per_question"][0]
    assert na["wide"] is None and na["strict"] is None
    assert na["hits"] == [{"rank": 1, "doc_id": "Z", "chunk_id": "Z#1", "score": 0.9}]
    assert fail_qids(result["per_question"]) == [rows[2]["qid"]]


def test_score_question_rejects_empty_gold() -> None:
    with pytest.raises(ValueError):
        score_question([], [], k=5)


# ---------- 검증·보조 함수 ----------


def test_validate_hits() -> None:
    validate_hits(hits_for(["A", "B"]), k=5)
    with pytest.raises(ValueError, match="많은"):
        validate_hits(hits_for(list("ABCDEF")), k=5)
    with pytest.raises(ValueError, match="rank"):
        validate_hits([Hit("A#1", "A", 1.0, 2)], k=5)
    with pytest.raises(ValueError, match="rank"):
        validate_hits([Hit("B#1", "B", 1.0, 2), Hit("A#1", "A", 1.0, 1)], k=5)


def test_evaluate_rejects_bad_retriever_output() -> None:
    class Bad(EmptyRetriever):
        def retrieve(self, question: str, k: int) -> list[Hit]:
            return hits_for(list("ABCDEF"))

    with pytest.raises(ValueError):
        evaluate(Bad(), load_rows()[:1])


def test_select_questions() -> None:
    rows = load_rows()
    assert len(select_questions(rows, None, core30=True)) == 30
    picked = select_questions(rows, ["Q001", "Q002"], core30=False)
    assert [r["qid"] for r in picked] == ["Q001", "Q002"]
    core_q001 = select_questions(rows, ["Q001", "Q002"], core30=True)
    expected = [r["qid"] for r in rows if r["qid"] in {"Q001", "Q002"} and r["core30"]]
    assert [r["qid"] for r in core_q001] == expected
    with pytest.raises(ValueError, match="Q999"):
        select_questions(rows, ["Q001", "Q999"], core30=False)


def test_read_qids_file_skips_comments(tmp_path: Path) -> None:
    p = tmp_path / "q.txt"
    p.write_text("# header\nQ001\n\n  Q002  \n", encoding="utf-8")
    assert read_qids_file(p) == ["Q001", "Q002"]


def test_percentile_nearest_rank() -> None:
    values = [float(i) for i in range(1, 101)]
    assert percentile(values, 50) == 50.0
    assert percentile(values, 95) == 95.0
    assert percentile([3.0], 95) == 3.0
    assert percentile([], 50) is None


# ---------- CLI ----------


class HalfRetriever(OracleRetriever):
    """홀수 번호 qid만 맞히는 retriever (fail 목록 재실행 확인용)."""

    name = "half"

    def retrieve(self, question: str, k: int) -> list[Hit]:
        row = self.by_question[question]
        if int(row["qid"][1:]) % 2:
            return super().retrieve(question, k)
        return []


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = load_rows()
    monkeypatch.setattr(
        retriever_mod,
        "RETRIEVERS",
        {"half": lambda: HalfRetriever(rows), "empty": EmptyRetriever},
    )


@pytest.mark.usefixtures("registry")
def test_cli_writes_result_and_fail_file(tmp_path: Path) -> None:
    assert main(["--retriever", "half", "--exp", "t1", "--out-dir", str(tmp_path)]) == 0

    out = json.loads((tmp_path / "search_t1.json").read_text(encoding="utf-8"))
    assert set(out) == {"config", "summary", "per_question", "latency"}
    cfg = out["config"]
    assert cfg["retriever"] == "half"
    assert cfg["retriever_config"] == {"kind": "test-oracle"}
    assert cfg["dataset_sha256"] == hashlib.sha256(DATASET.read_bytes()).hexdigest()
    assert cfg["k"] == 5
    assert cfg["filter"] == {"qids_file": None, "core30": False, "n_questions": 100}
    assert len(out["per_question"]) == 100
    assert {"p50_ms", "p95_ms"} <= set(out["latency"])

    fail_file = tmp_path / "search_t1_fail.txt"
    fails = read_qids_file(fail_file)
    assert fails
    assert all(int(q[1:]) % 2 == 0 for q in fails)
    assert fail_file.read_text(encoding="utf-8").startswith("#")

    # fail 목록을 그대로 --qids-file로 재실행
    assert (
        main(
            [
                "--retriever",
                "half",
                "--exp",
                "t1_rerun",
                "--qids-file",
                str(fail_file),
                "--out-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    rerun = json.loads((tmp_path / "search_t1_rerun.json").read_text(encoding="utf-8"))
    assert [r["qid"] for r in rerun["per_question"]] == fails
    assert rerun["summary"]["wide"]["all"]["hit@5"] == 0.0
    assert read_qids_file(tmp_path / "search_t1_rerun_fail.txt") == fails


@pytest.mark.usefixtures("registry")
def test_cli_core30(tmp_path: Path) -> None:
    args = ["--retriever", "empty", "--exp", "c", "--core30", "--out-dir", str(tmp_path)]
    assert main(args) == 0
    out = json.loads((tmp_path / "search_c.json").read_text(encoding="utf-8"))
    assert out["config"]["filter"]["n_questions"] == 30
    assert all(r["core30"] for r in out["per_question"])


@pytest.mark.usefixtures("registry")
def test_cli_refuses_overwrite(tmp_path: Path) -> None:
    args = ["--retriever", "empty", "--exp", "o", "--out-dir", str(tmp_path)]
    assert main(args) == 0
    assert main(args) == 1
    assert main([*args, "--overwrite"]) == 0


@pytest.mark.usefixtures("registry")
def test_cli_unknown_retriever_or_qid(tmp_path: Path) -> None:
    assert main(["--retriever", "nope", "--exp", "x", "--out-dir", str(tmp_path)]) == 2
    qf = tmp_path / "q.txt"
    qf.write_text("Q999\n", encoding="utf-8")
    args = [
        "--retriever",
        "empty",
        "--exp",
        "x",
        "--qids-file",
        str(qf),
        "--out-dir",
        str(tmp_path),
    ]
    assert main(args) == 2
    assert not (tmp_path / "search_x.json").exists()


def test_registry_names() -> None:
    assert set(retriever_mod.RETRIEVERS) == {
        "vector_te3l",
        "bm25",
        "hybrid_rrf",
        "hybrid_rrf_graph",
        "hybrid_rrf_rerank_n10",
        "hybrid_rrf_rerank_n20",
        "hybrid_rrf_rerank_n40",
    }


class PreparingRetriever(OracleRetriever):
    """임베딩 예열 훅이 있는 retriever: 호출 순서 기록."""

    name = "prep"
    latency_includes_query_embedding = False

    def __init__(self, rows: list[dict[str, Any]], log: list[str]) -> None:
        super().__init__(rows)
        self.log = log

    def planned_embed_calls(self, questions: list[str]) -> int:
        self.log.append(f"planned:{len(questions)}")
        return 7

    def prepare(self, questions: list[str]) -> int:
        self.log.append("prepare")
        return 7

    def retrieve(self, question: str, k: int) -> list[Hit]:
        if self.log[-1] != "retrieve":
            self.log.append("retrieve")
        return super().retrieve(question, k)

    def close(self) -> None:
        self.log.append("close")


@pytest.fixture
def prep_log(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    rows = load_rows()
    log: list[str] = []
    monkeypatch.setattr(
        retriever_mod, "RETRIEVERS", {"prep": lambda: PreparingRetriever(rows, log)}
    )
    return log


def test_cli_prepare_before_scoring_and_close(
    tmp_path: Path, prep_log: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--retriever", "prep", "--exp", "p", "--out-dir", str(tmp_path), "--core30"]) == 0
    assert prep_log == ["planned:30", "prepare", "retrieve", "close"]
    assert "임베딩 호출 예정 7건" in capsys.readouterr().out
    cfg = json.loads((tmp_path / "search_p.json").read_text(encoding="utf-8"))["config"]
    assert cfg["latency_includes_query_embedding"] is False


def test_cli_dry_run_does_not_search_or_write(tmp_path: Path, prep_log: list[str]) -> None:
    assert main(["--retriever", "prep", "--exp", "d", "--out-dir", str(tmp_path), "--dry-run"]) == 0
    assert prep_log == ["planned:100", "close"]
    assert not list(tmp_path.iterdir())


# ---------- Hit.extra, hybrid_rrf 어댑터 ----------


def test_extra_saved_only_when_present() -> None:
    row = load_rows()[0]

    class ExtraRetriever(EmptyRetriever):
        def retrieve(self, question: str, k: int) -> list[Hit]:
            return [
                Hit("A#0", "A", 0.2, 1, extra={"vector_rank": 1, "bm25_rank": None}),
                Hit("B#0", "B", 0.1, 2),
            ]

    saved = evaluate(ExtraRetriever(), [row])["per_question"][0]["hits"]
    assert saved[0]["extra"] == {"vector_rank": 1, "bm25_rank": None}
    assert set(saved[1]) == {"rank", "doc_id", "chunk_id", "score"}


class FakeComponent:
    """HybridRRFRetriever에 주입하는 구성 retriever (DB·API 없음)."""

    def __init__(self, name: str, chunk_ids: list[str]) -> None:
        from agent_api.search.types import SearchHit

        self.name = name
        self._searcher = self
        self.hits = [SearchHit(c, c.split("#")[0], 1.0, i) for i, c in enumerate(chunk_ids, 1)]
        self.prepared: list[str] = []
        self.closed = False

    def search(self, question: str, k: int) -> list[Any]:
        return self.hits[:k]

    def config(self) -> dict[str, Any]:
        return {"of": self.name}

    def planned_embed_calls(self, questions: list[str]) -> int:
        return len(questions)

    def prepare(self, questions: list[str]) -> int:
        self.prepared = questions
        return len(questions)

    def close(self) -> None:
        self.closed = True


def test_hybrid_rrf_adapter() -> None:
    assert retriever_mod.RETRIEVERS["hybrid_rrf"] is retriever_mod.HybridRRFRetriever
    vector = FakeComponent("vector_te3l", ["A#0", "B#0"])
    bm25 = FakeComponent("bm25", ["B#0", "C#0"])
    r = retriever_mod.HybridRRFRetriever(vector=vector, bm25=bm25)  # type: ignore[arg-type]

    hits = r.retrieve("q", 5)
    validate_hits(hits, 5)
    assert [(h.chunk_id, h.extra) for h in hits] == [
        ("B#0", {"vector_rank": 2, "bm25_rank": 1}),
        ("A#0", {"vector_rank": 1, "bm25_rank": None}),
        ("C#0", {"vector_rank": None, "bm25_rank": 2}),
    ]
    cfg = r.config()
    assert (cfg["rrf_k"], cfg["top_n"]) == (60, 40)
    assert cfg["weights"] == {"vector": 1.0, "bm25": 1.0}
    assert cfg["retrievers"] == {"vector_te3l": {"of": "vector_te3l"}, "bm25": {"of": "bm25"}}

    assert r.planned_embed_calls(["q"]) == 1
    r.prepare(["q"])
    r.close()
    assert vector.prepared == ["q"] and vector.closed
