"""검색 평가셋 최종본 생성 — 초안 + 사람 검토 결과 → search_v1.jsonl.

실행 (레포 루트):
    uv run python eval/search/finalize_eval_set.py

입력
- eval/datasets/search_v1_draft.jsonl (make_eval_set.py 산출물)
- eval/datasets/search_v1_review.csv
  (사람 검토: verdict, fixed_question, core30. claude_note는 무시)
- data/gold/knowledge/K*.yaml (leak 재계산용 evidence 문장)

규칙
- draft와 review의 qid 집합이 하나라도 다르면 에러 (중복 qid도 에러)
- verdict: ok → 그대로 / fix → question을 fixed_question으로 교체, 원래 질문은
  original_question에 보존 / drop → 제외. 그 밖의 값, fixed_question 없는 fix는 에러
- core30: Y → true, 빈칸 → false
- leak_score·leak_flag: 최종 질문 기준으로 다시 계산 (make_eval_set.leak_score, 같은 임계값).
  gold 없는 no_answer는 leak_score None, leak_flag False
- qid는 바꾸지 않는다

출력: eval/datasets/search_v1.jsonl, search_v1_manifest.json에 final 섹션 추가(덮어쓰기)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from make_eval_set import (
    DATASET,
    GOLD_DIR,
    LEAK_THRESHOLD,
    OUT_DIR,
    Tokenizer,
    kiwi_content_tokenizer,
    leak_score,
    load_golds,
)

VERDICTS = ("ok", "fix", "drop")


def load_draft(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_review(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _index_review(review: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for row in review:
        qid = row["qid"].strip()
        if qid in out:
            raise ValueError(f"review.csv에 qid 중복: {qid}")
        out[qid] = row
    return out


def check_qids(draft: list[dict[str, Any]], review_by_qid: dict[str, dict[str, str]]) -> None:
    draft_qids = [r["qid"] for r in draft]
    dup = sorted(q for q, n in Counter(draft_qids).items() if n > 1)
    if dup:
        raise ValueError(f"draft에 qid 중복: {dup}")
    only_draft = sorted(set(draft_qids) - set(review_by_qid))
    only_review = sorted(set(review_by_qid) - set(draft_qids))
    if only_draft or only_review:
        raise ValueError(
            f"draft와 review.csv의 qid가 맞지 않습니다. "
            f"draft에만: {only_draft}, review에만: {only_review}"
        )


def _verdict(row: dict[str, str]) -> str:
    v = row["verdict"].strip().lower()
    if v not in VERDICTS:
        raise ValueError(
            f"{row['qid']}: verdict '{row['verdict']}'는 {VERDICTS} 중 하나여야 합니다"
        )
    if v == "fix" and not row.get("fixed_question", "").strip():
        raise ValueError(f"{row['qid']}: verdict=fix인데 fixed_question이 비어 있습니다")
    return v


def _core30(row: dict[str, str]) -> bool:
    v = row.get("core30", "").strip().upper()
    if v not in ("Y", ""):
        raise ValueError(f"{row['qid']}: core30 '{row['core30']}'는 Y 또는 빈칸이어야 합니다")
    return v == "Y"


def finalize(
    draft: list[dict[str, Any]],
    review: list[dict[str, str]],
    golds: dict[str, dict[str, Any]],
    tokenize: Tokenizer,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(최종 레코드, manifest final 섹션)."""
    review_by_qid = _index_review(review)
    check_qids(draft, review_by_qid)

    records: list[dict[str, Any]] = []
    verdicts: Counter[str] = Counter()
    fixed: list[str] = []
    dropped: list[str] = []
    for rec in draft:
        row = review_by_qid[rec["qid"]]
        verdict = _verdict(row)
        core30 = _core30(row)
        verdicts[verdict] += 1
        if verdict == "drop":
            dropped.append(rec["qid"])
            continue

        question = rec["question"]
        original = None
        if verdict == "fix":
            original = question
            question = row["fixed_question"].strip()
            fixed.append(rec["qid"])

        if rec.get("gold_id"):
            gold = golds.get(rec["gold_id"])
            if gold is None:
                raise ValueError(f"{rec['qid']}: gold {rec['gold_id']}를 찾을 수 없습니다")
            score: float | None = leak_score(question, gold, tokenize)
            flag = score >= LEAK_THRESHOLD
        else:
            score, flag = None, False

        records.append(
            {
                **rec,
                "question": question,
                "original_question": original,
                "leak_score": score,
                "leak_flag": flag,
                "core30": core30,
            }
        )

    final = {
        "finalized_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "total": len(records),
        "verdict": {v: verdicts.get(v, 0) for v in VERDICTS},
        "fixed_qids": fixed,
        "dropped_qids": dropped,
        "core30": sum(r["core30"] for r in records),
        "core30_gold_type": dict(
            Counter(r["gold_type"] or "no_answer" for r in records if r["core30"])
        ),
        "leak_flag": sum(r["leak_flag"] for r in records),
        "leak_flag_draft": sum(r["leak_flag"] for r in draft if r["qid"] not in dropped),
        "leak_threshold": LEAK_THRESHOLD,
        "note": (
            "leak_flag: 최종 질문으로 재계산한 값. "
            "leak_flag_draft: 같은 문항(drop 제외)의 초안 질문 기준 값"
        ),
    }
    return records, final


def write_final(
    records: list[dict[str, Any]], final: dict[str, Any], out_dir: Path
) -> dict[str, Path]:
    paths = {
        "final": out_dir / f"{DATASET}.jsonl",
        "manifest": out_dir / f"{DATASET}_manifest.json",
    }
    with paths["final"].open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    manifest["final"] = final
    paths["manifest"].write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return paths


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, default=OUT_DIR, help="draft·review·manifest 위치")
    args = ap.parse_args(argv)

    draft = load_draft(args.dir / f"{DATASET}_draft.jsonl")
    review = load_review(args.dir / f"{DATASET}_review.csv")
    records, final = finalize(draft, review, load_golds(GOLD_DIR), kiwi_content_tokenizer())
    paths = write_final(records, final, args.dir)
    print(json.dumps(final, ensure_ascii=False, indent=2))
    for p in paths.values():
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
