"""마스킹 버전 간 비교표 — eval_masking.py 결과 JSON을 읽어 재현율·정밀도를 나란히 보여준다.

실행 (레포 루트, 각 버전·셋의 eval_masking.py 결과가 있어야 한다):
    uv run python eval/ingest/compare_masking.py                  # v1 → v2, corpus·stress·holdout
    uv run python eval/ingest/compare_masking.py --base v1 --new v2 --datasets stress holdout

결과 파일: eval/results/masking_<버전>_<dataset>.json
(v1 코퍼스 결과는 이름 규칙 전에 만든 masking_v1.json도 찾는다)
측정을 새로 돌리지 않는다. 저장된 결과만 읽는다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "eval" / "results"
DATASETS = ("corpus", "stress", "holdout")
ROWS = ("all", "phone", "email", "employee_no", "internal_ip", "pc_name")
METRICS = ("recall", "precision")


def find_result(results: Path, version: str, dataset: str) -> Path:
    candidates = [results / f"masking_{version}_{dataset}.json"]
    if dataset == "corpus":
        candidates.append(results / f"masking_{version}.json")
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"결과 없음: {' / '.join(str(p) for p in candidates)}")


def _cell(block: dict[str, Any]) -> str:
    if block["value"] is None:
        return f"- ({block['ok']}/{block['total']})"
    return f"{block['value']:.4f} ({block['ok']}/{block['total']})"


def _delta(a: dict[str, Any], b: dict[str, Any]) -> str:
    if a["value"] is None or b["value"] is None:
        return "-"
    return f"{b['value'] - a['value']:+.4f}"


def compare(base: dict[str, Any], new: dict[str, Any]) -> list[dict[str, str]]:
    """행 = (metric, 유형). base·new는 eval_masking 결과 JSON."""
    rows: list[dict[str, str]] = []
    for metric in METRICS:
        for t in ROWS:
            a, b = base[metric][t], new[metric][t]
            rows.append(
                {
                    "metric": metric,
                    "type": t,
                    "base": _cell(a),
                    "new": _cell(b),
                    "delta": _delta(a, b),
                }
            )
    return rows


def render(dataset: str, base_v: str, new_v: str, rows: list[dict[str, str]]) -> str:
    lines = [
        f"### {dataset}",
        "",
        f"| 지표 | 유형 | {base_v} | {new_v} | 차이 |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {r['metric']} | {r['type']} | {r['base']} | {r['new']} | {r['delta']} |" for r in rows
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="마스킹 버전 비교표")
    parser.add_argument("--base", default="v1")
    parser.add_argument("--new", default="v2")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)

    for ds in args.datasets:
        base = json.loads(find_result(args.results, args.base, ds).read_text(encoding="utf-8"))
        new = json.loads(find_result(args.results, args.new, ds).read_text(encoding="utf-8"))
        print(render(ds, args.base, args.new, compare(base, new)))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
