"""검색 결과 비교 — run_search_eval 결과 파일 여러 개를 실험별 열로 나란히 출력한다.

실행 (레포 루트):
    uv run python eval/search/compare_search.py \\
        eval/results/search_baseline_vector_te3l.json eval/results/search_baseline_bm25.json \\
        [--out eval/results/compare_baselines.md]

출력 (마크다운)
- 넓은/엄격 기준 각각: all / qtype / variant_style / gold_type / core30 행의
  n, hit@5·mrr@5·coverage@5
- latency p50·p95
- 문항별 차이 (hit@5 기준): 첫 파일 A와 나머지 각 파일 B를 비교해 A만 / B만 / 둘 다 실패 qid
- dataset_sha256 또는 문항 집합이 서로 다르면 경고
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

K = 5
CRITERIA = (("wide", "넓은 기준"), ("strict", "엄격 기준"))
METRICS = (f"hit@{K}", f"mrr@{K}", f"coverage@{K}")
GROUPS = ("qtype", "variant_style", "gold_type")


def exp_name(path: Path) -> str:
    stem = path.stem
    return stem.removeprefix("search_")


def load_result(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def slice_rows(summary: dict[str, Any], criterion: str) -> list[tuple[str, dict[str, Any] | None]]:
    """(행 이름, 지표 dict) 목록. 키는 결과 파일 순서와 무관하게 정렬."""
    s = summary[criterion]
    rows: list[tuple[str, dict[str, Any] | None]] = [("all", s["all"])]
    for g in GROUPS:
        for name in sorted(s[g]):
            rows.append((f"{g}={name}", s[g][name]))
    rows.append(("core30", s["core30"]))
    return rows


def metrics_table(names: list[str], results: list[dict[str, Any]], criterion: str) -> list[str]:
    # 모든 결과의 행 이름 합집합 (순서는 첫 등장 순)
    row_names: list[str] = []
    per_exp: list[dict[str, dict[str, Any] | None]] = []
    for r in results:
        rows = slice_rows(r["summary"], criterion)
        per_exp.append(dict(rows))
        for n, _ in rows:
            if n not in row_names:
                row_names.append(n)

    header = ["slice", "n"] + [f"{m} {e}" for m in METRICS for e in names]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for rn in row_names:
        ns = {_fmt((p.get(rn) or {}).get("n")) for p in per_exp}
        n = (
            ns.pop()
            if len(ns) == 1
            else "/".join(_fmt((p.get(rn) or {}).get("n")) for p in per_exp)
        )
        cells = [rn, n]
        for m in METRICS:
            for p in per_exp:
                cells.append(_fmt((p.get(rn) or {}).get(m)))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def latency_table(names: list[str], results: list[dict[str, Any]]) -> list[str]:
    lines = ["| exp | n | p50_ms | p95_ms |", "|---|---|---|---|"]
    for name, r in zip(names, results, strict=True):
        lat = r["latency"]
        lines.append(f"| {name} | {lat['n']} | {_fmt(lat['p50_ms'])} | {_fmt(lat['p95_ms'])} |")
    return lines


def hit_map(result: dict[str, Any], criterion: str) -> dict[str, int]:
    """qid → hit (no_answer 제외)."""
    return {
        r["qid"]: r[criterion]["hit"] for r in result["per_question"] if r[criterion] is not None
    }


def diff_qids(a: dict[str, int], b: dict[str, int]) -> dict[str, list[str]]:
    common = sorted(set(a) & set(b))
    return {
        "a_only": [q for q in common if a[q] and not b[q]],
        "b_only": [q for q in common if b[q] and not a[q]],
        "both_fail": [q for q in common if not a[q] and not b[q]],
    }


def warnings(names: list[str], results: list[dict[str, Any]]) -> list[str]:
    out = []
    shas = {r["config"].get("dataset_sha256") for r in results}
    if len(shas) > 1:
        out.append("dataset_sha256이 서로 다름")
    qsets = [frozenset(q["qid"] for q in r["per_question"]) for r in results]
    for name, qs in zip(names[1:], qsets[1:], strict=True):
        if qs != qsets[0]:
            out.append(f"문항 집합이 다름: {names[0]} vs {name}")
    return out


def render(paths: list[Path]) -> str:
    names = [exp_name(p) for p in paths]
    if len(set(names)) != len(names):
        raise ValueError(f"실험명이 중복됨: {names}")
    results = [load_result(p) for p in paths]

    lines = [f"# 검색 비교 (k={K})", "", "파일: " + ", ".join(p.as_posix() for p in paths), ""]
    for w in warnings(names, results):
        lines.append(f"> 경고: {w}")
    if lines[-1].startswith("> "):
        lines.append("")

    for criterion, label in CRITERIA:
        lines += [f"## {label} ({criterion})", ""]
        lines += metrics_table(names, results, criterion)
        lines.append("")

    lines += ["## latency", ""] + latency_table(names, results) + [""]

    lines += [f"## 문항별 차이 (hit@{K})", ""]
    for criterion, label in CRITERIA:
        a = hit_map(results[0], criterion)
        for name, r in zip(names[1:], results[1:], strict=True):
            d = diff_qids(a, hit_map(r, criterion))
            lines += [
                f"### {label}: A={names[0]} vs B={name}",
                "",
                f"- A만 ({len(d['a_only'])}): {', '.join(d['a_only']) or '-'}",
                f"- B만 ({len(d['b_only'])}): {', '.join(d['b_only']) or '-'}",
                f"- 둘 다 실패 ({len(d['both_fail'])}): {', '.join(d['both_fail']) or '-'}",
                "",
            ]
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("results", nargs="+", type=Path, help="search_<실험명>.json (첫 파일이 A)")
    p.add_argument("--out", type=Path, help="마크다운 저장 경로")
    args = p.parse_args(argv)
    if len(args.results) < 2:
        print("결과 파일을 2개 이상 지정해야 함", file=sys.stderr)
        return 2
    try:
        text = render(args.results)
    except ValueError as e:
        print(f"오류: {e}", file=sys.stderr)
        return 2
    sys.stdout.write(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
