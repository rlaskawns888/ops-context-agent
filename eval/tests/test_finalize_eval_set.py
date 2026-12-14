"""finalize_eval_set: fix 교체·원문 보존, drop 제외, core30, leak 재계산, qid 불일치 에러."""

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from finalize_eval_set import finalize, load_review, write_final


def tokenize(text: str) -> list[str]:
    return text.split()


GOLDS: dict[str, dict[str, Any]] = {
    "K001": {"id": "K001", "relations": [{"evidence": "VPN 재부팅 하면 해결"}]},
    "K002": {"id": "K002", "policies": [{"evidence": "계정 잠금 해제 절차"}]},
}


def draft_rec(qid: str, question: str, gold_id: str | None, flag: bool = False) -> dict[str, Any]:
    return {
        "qid": qid,
        "question": question,
        "qtype": "base" if gold_id else "no_answer",
        "variant_style": None,
        "gold_id": gold_id,
        "gold_type": "tacit_fix" if gold_id else None,
        "answer_doc_ids": ["D1"] if gold_id else [],
        "answer_doc_ids_strict": ["D1"] if gold_id else [],
        "leak_score": 0.9 if flag else 0.1,
        "leak_flag": flag,
    }


def review_row(qid: str, verdict: str, fixed: str = "", core30: str = "") -> dict[str, str]:
    return {"qid": qid, "verdict": verdict, "fixed_question": fixed, "core30": core30}


@pytest.fixture
def draft() -> list[dict[str, Any]]:
    return [
        # 초안은 evidence와 똑같아 누수 → fix로 고친 질문은 누수 없음
        draft_rec("Q001", "VPN 재부팅 하면 해결", "K001", flag=True),
        draft_rec("Q002", "로그인 안 돼요", "K002"),
        draft_rec("Q003", "버릴 질문", "K002"),
        draft_rec("Q004", "식당 메뉴 알려줘", None),
    ]


@pytest.fixture
def review() -> list[dict[str, str]]:
    return [
        review_row("Q001", "fix", "VPN이 안 붙어요", core30="Y"),
        review_row("Q002", "ok"),
        review_row("Q003", "drop", core30=""),
        review_row("Q004", "ok", core30="Y"),
    ]


def test_fix_replaces_question_and_keeps_original(draft, review):
    records, final = finalize(draft, review, GOLDS, tokenize)
    q1 = next(r for r in records if r["qid"] == "Q001")
    assert q1["question"] == "VPN이 안 붙어요"
    assert q1["original_question"] == "VPN 재부팅 하면 해결"
    q2 = next(r for r in records if r["qid"] == "Q002")
    assert q2["question"] == "로그인 안 돼요"
    assert q2["original_question"] is None
    assert final["fixed_qids"] == ["Q001"]
    # 다른 필드·qid는 그대로
    assert q1["answer_doc_ids"] == ["D1"]


def test_drop_excluded(draft, review):
    records, final = finalize(draft, review, GOLDS, tokenize)
    assert [r["qid"] for r in records] == ["Q001", "Q002", "Q004"]
    assert final["dropped_qids"] == ["Q003"]
    assert final["verdict"] == {"ok": 2, "fix": 1, "drop": 1}
    assert final["total"] == 3


def test_core30(draft, review):
    records, final = finalize(draft, review, GOLDS, tokenize)
    assert {r["qid"]: r["core30"] for r in records} == {"Q001": True, "Q002": False, "Q004": True}
    assert final["core30"] == 2
    assert final["core30_gold_type"] == {"tacit_fix": 1, "no_answer": 1}


def test_leak_recomputed_on_final_question(draft, review):
    records, final = finalize(draft, review, GOLDS, tokenize)
    q1 = next(r for r in records if r["qid"] == "Q001")
    assert q1["leak_score"] == pytest.approx(0.0)
    assert q1["leak_flag"] is False
    q4 = next(r for r in records if r["qid"] == "Q004")
    assert q4["leak_score"] is None and q4["leak_flag"] is False
    assert final["leak_flag"] == 0
    assert final["leak_flag_draft"] == 1


def test_leak_flag_set_when_fixed_question_leaks(draft, review):
    review[1] = review_row("Q002", "fix", "계정 잠금 해제 절차")
    records, final = finalize(draft, review, GOLDS, tokenize)
    q2 = next(r for r in records if r["qid"] == "Q002")
    assert q2["leak_score"] == pytest.approx(1.0)
    assert q2["leak_flag"] is True
    assert final["leak_flag"] == 1


@pytest.mark.parametrize(
    "mutate",
    [
        lambda rv: rv.pop(),  # review에 qid 누락
        lambda rv: rv.append(review_row("Q999", "ok")),  # review에만 있는 qid
        lambda rv: rv.__setitem__(0, review_row("Q00X", "ok")),  # qid 오타
    ],
)
def test_qid_mismatch_raises(draft, review, mutate):
    mutate(review)
    with pytest.raises(ValueError, match="qid가 맞지 않습니다"):
        finalize(draft, review, GOLDS, tokenize)


def test_duplicate_review_qid_raises(draft, review):
    review.append(review_row("Q001", "ok"))
    with pytest.raises(ValueError, match="중복"):
        finalize(draft, review, GOLDS, tokenize)


def test_fix_without_fixed_question_raises(draft, review):
    review[1] = review_row("Q002", "fix", "  ")
    with pytest.raises(ValueError, match="fixed_question"):
        finalize(draft, review, GOLDS, tokenize)


def test_unknown_verdict_raises(draft, review):
    review[1] = review_row("Q002", "maybe")
    with pytest.raises(ValueError, match="verdict"):
        finalize(draft, review, GOLDS, tokenize)


def test_write_final_adds_manifest_section(tmp_path: Path, draft, review):
    (tmp_path / "search_v1_manifest.json").write_text(
        json.dumps({"dataset": "search_v1", "counts": {"total": 4}}), encoding="utf-8"
    )
    # BOM 붙은 CSV + 무시할 claude_note 열도 읽힌다
    csv_path = tmp_path / "search_v1_review.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[*review[0], "claude_note"])
        w.writeheader()
        w.writerows({**r, "claude_note": "메모"} for r in review)
    records, final = finalize(draft, load_review(csv_path), GOLDS, tokenize)
    paths = write_final(records, final, tmp_path)

    lines = paths["final"].read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["qid"] for x in lines] == ["Q001", "Q002", "Q004"]
    assert "claude_note" not in json.loads(lines[0])
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert manifest["counts"] == {"total": 4}  # 기존 섹션 유지
    assert manifest["final"]["fixed_qids"] == ["Q001"]
