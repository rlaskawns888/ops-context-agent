"""FP 검토 CSV 집계 — verdict별 개수와 보정 정밀도.

실행 (레포 루트):
    uv run python eval/ingest/summarize_fp_review.py
    uv run python eval/ingest/summarize_fp_review.py --version v1

입력
- 검토 CSV: eval/results/fp_review_<버전>.csv
  (export_fp_review.py로 만들고 사람이 verdict를 채운 것)
- 평가 결과: eval/results/extraction_<버전>.json (엔티티·관계·정책 overall TP·FP)

verdict: correct / partial / wrong. 빈칸이나 다른 값이 하나라도 있으면 중단한다.
sampling: sample(무작위 샘플) / census(전수). 한 kind 안에서 섞여 있으면 중단한다.
census인 kind는 행 수가 평가 결과의 FP 수와 같아야 한다 (다르면 중단).

집계 (엔티티·관계·정책 각각)
- n과 방식(sample/census), verdict별 개수, partial 비율 = partial / n
- correct 비율 = correct / n (partial은 오답으로 본다)
- 보정 정밀도 = (TP + FP × correct 비율) / (TP + FP)
  - sample: FP 중 실제 맞는 비율을 샘플로 추정한 값. n이 작으면 참고용.
  - census: FP 전부를 확인했으므로 (TP + correct 수) / (TP + FP)와 같고 추정이 아니다.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from eval_extraction import RESULTS_DIR

VERDICTS = ("correct", "partial", "wrong")
SAMPLINGS = ("sample", "census")
KINDS = {"entity": "entities", "relation": "relations", "policy": "policies"}


class ReviewIncomplete(ValueError):
    pass


def read_review(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def validate(rows: list[dict[str, str]]) -> None:
    blank = [r["id"] for r in rows if not (r.get("verdict") or "").strip()]
    if blank:
        raise ReviewIncomplete(f"verdict 빈칸: id {', '.join(blank)}")
    bad = [
        f"{r['id']}={r['verdict']!r}" for r in rows if r["verdict"].strip().lower() not in VERDICTS
    ]
    if bad:
        raise ReviewIncomplete(f"verdict 허용값({'/'.join(VERDICTS)}) 아님: {', '.join(bad)}")
    unknown = [f"{r['id']}={r['kind']!r}" for r in rows if r["kind"] not in KINDS]
    if unknown:
        raise ReviewIncomplete(f"알 수 없는 kind: {', '.join(unknown)}")
    bad_s = [f"{r['id']}={r.get('sampling')!r}" for r in rows if r.get("sampling") not in SAMPLINGS]
    if bad_s:
        raise ReviewIncomplete(f"sampling 허용값({'/'.join(SAMPLINGS)}) 아님: {', '.join(bad_s)}")
    for kind in KINDS:
        methods = {r["sampling"] for r in rows if r["kind"] == kind}
        if len(methods) > 1:
            raise ReviewIncomplete(f"{kind}에 sample과 census가 섞여 있다")


def overall_counts(report: dict[str, Any], kind: str) -> tuple[int, int]:
    section = report[KINDS[kind]]
    c = section.get("overall", section)  # policies는 overall 없이 바로 tp·fp
    return c["tp"], c["fp"]


def summarize(rows: list[dict[str, str]], report: dict[str, Any]) -> dict[str, Any]:
    validate(rows)
    out: dict[str, Any] = {}
    for kind in KINDS:
        kind_rows = [r for r in rows if r["kind"] == kind]
        verdicts = Counter(r["verdict"].strip().lower() for r in kind_rows)
        n = len(kind_rows)
        method = kind_rows[0]["sampling"] if kind_rows else None
        tp, fp = overall_counts(report, kind)
        if method == "census" and n != fp:
            raise ReviewIncomplete(f"{kind} census 행 수 {n} != 평가 결과 FP {fp}")
        raw = tp / (tp + fp) if tp + fp else None
        correct_rate = verdicts["correct"] / n if n else None
        corrected = (
            (tp + fp * correct_rate) / (tp + fp) if correct_rate is not None and tp + fp else None
        )
        out[kind] = {
            "n": n,
            "sampling": method,
            "verdicts": {v: verdicts[v] for v in VERDICTS},
            "partial_rate": verdicts["partial"] / n if n else None,
            "correct_rate": correct_rate,
            "tp": tp,
            "fp": fp,
            "precision": raw,
            "corrected_precision": corrected,
        }
    return out


def _fmt(x: float | None) -> str:
    return "-" if x is None else f"{x:.4f}"


def format_table(summary: dict[str, Any]) -> str:
    head = (
        "kind      방식     n/FP   correct partial wrong  partial비율  correct비율"
        "    TP   FP  정밀도   보정정밀도"
    )
    lines = [head, "-" * len(head)]
    for kind, s in summary.items():
        v = s["verdicts"]
        nfp = f"{s['n']}/{s['fp']}"
        note = {"sample": " (추정)", "census": " (전수 확정)"}.get(s["sampling"], "")
        lines.append(
            f"{kind:<8}  {s['sampling'] or '-':<7} {nfp:>7}  {v['correct']:>7} {v['partial']:>7}"
            f" {v['wrong']:>5}  {_fmt(s['partial_rate']):>10}  {_fmt(s['correct_rate']):>10}"
            f"  {s['tp']:>4} {s['fp']:>4}  {_fmt(s['precision'])}"
            f"  {_fmt(s['corrected_precision'])}{note}"
        )
    total = Counter()
    for s in summary.values():
        total.update(s["verdicts"])
    lines.append("")
    lines.append("verdict 합계: " + ", ".join(f"{v} {total[v]}" for v in VERDICTS))
    lines.append("partial은 오답으로 계산. sample 방식은 n이 작으면 보정 정밀도를 참고로만 본다.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", default="v1")
    parser.add_argument("--review", type=Path, help="기본: <results>/fp_review_<버전>.csv")
    parser.add_argument("--report", type=Path, help="기본: <results>/extraction_<버전>.json")
    args = parser.parse_args(argv)

    review = args.review or RESULTS_DIR / f"fp_review_{args.version}.csv"
    report_path = args.report or RESULTS_DIR / f"extraction_{args.version}.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    try:
        summary = summarize(read_review(review), report)
    except ReviewIncomplete as e:
        raise SystemExit(f"중단: {e}") from None
    print(format_table(summary))


if __name__ == "__main__":
    main()
