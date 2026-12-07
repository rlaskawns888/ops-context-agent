"""병합 정책 검토 — 06_normalize policies_merged.jsonl의 정책 키를 gold 정책과 비교한다.

실행 (레포 루트):
    uv run python -m ingest.run --step normalize
    uv run python eval/ingest/review_policies_vs_gold.py

입력
- 예측: data/ingest_out/06_normalize/policies_merged.jsonl (전체 코퍼스 병합 정책)
- 정답: data/gold/knowledge/K*.yaml 전체 정책 (문서 구분 없이 합친다)
- 세계관: data/world/world.yaml (UserGroup·Permission alias → canonical)

비교 키: (UserGroup, Permission, effect, valid_from). UserGroup·Permission은 world canonical로
바꾼 뒤 공백 제거 + casefold로 비교한다. gold 정책의 Permission은 eval_extraction.py와 같이
같은 gold의 GOVERNS 대상으로 정한다.
- gold 일치: 키 4개가 모두 같은 gold 정책이 있다
- valid_from만 다름: (UserGroup, Permission, effect)가 같은 gold 정책은 있지만 valid_from이 다르다
- 완전 불일치: (UserGroup, Permission, effect)가 같은 gold 정책이 없다

출력: eval/results/policy_review_full.csv (UTF-8 BOM). gold 일치가 아닌 정책만 넣는다.
컬럼: policy_id, name, user_group, permission, effect, valid_from,
      mismatch(valid_from / all), gold_valid_from(valid_from만 다를 때 gold 값),
      chunk_ids(";"로 구분), evidence(서로 다른 근거 문장, 줄바꿈 구분), verdict(빈칸)
검토 내용을 덮어쓰지 않도록 출력 파일이 이미 있으면 중단한다 (--force로 덮어쓰기).

주의: gold에 없는 정책도 원문에 맞는 사실일 수 있다. verdict는 사람이 채운다.
LLM을 호출하지 않는다.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from eval_extraction import GOLD_DIR, RESULTS_DIR, WORLD, World, build_doc_gold, load_golds

POLICIES = Path("data/ingest_out/06_normalize/policies_merged.jsonl")
OUT = RESULTS_DIR / "policy_review_full.csv"
COLUMNS = [
    "policy_id",
    "name",
    "user_group",
    "permission",
    "effect",
    "valid_from",
    "mismatch",
    "gold_valid_from",
    "chunk_ids",
    "evidence",
    "verdict",
]
MATCH, VALID_FROM, ALL = "match", "valid_from", "all"

type BaseKey = tuple[str, str, str]  # (UserGroup, Permission, effect) 정규화


def gold_index(world: World, golds: list[dict[str, Any]]) -> dict[BaseKey, set[str | None]]:
    """(UserGroup, Permission, effect) → gold valid_from 집합."""
    out: dict[BaseKey, set[str | None]] = {}
    for item in build_doc_gold(world, golds).policies:
        out.setdefault(item.key, set()).add(item.valid_from)
    return out


def pred_key(world: World, p: dict[str, Any]) -> BaseKey:
    return (
        world.key_name("UserGroup", p["user_group"]),
        world.key_name("Permission", p["permission"]),
        p["effect"],
    )


def classify(
    world: World, p: dict[str, Any], gold: dict[BaseKey, set[str | None]]
) -> tuple[str, list[str | None]]:
    """(match / valid_from / all, valid_from만 다를 때 gold valid_from 목록)."""
    versions = gold.get(pred_key(world, p))
    if versions is None:
        return ALL, []
    if p["valid_from"] in versions:
        return MATCH, []
    return VALID_FROM, sorted(versions, key=lambda v: (v is not None, v or ""))


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def to_row(p: dict[str, Any], mismatch: str, gold_versions: list[str | None]) -> dict[str, Any]:
    occs = p["occurrences"]
    return {
        "policy_id": p["policy_id"],
        "name": p["canonical_name"],
        "user_group": p["user_group"],
        "permission": p["permission"],
        "effect": p["effect"],
        "valid_from": p["valid_from"] or "",
        "mismatch": mismatch,
        "gold_valid_from": ";".join(v or "null" for v in gold_versions),
        "chunk_ids": ";".join(sorted({o["chunk_id"] for o in occs})),
        "evidence": "\n".join(_unique([o["evidence"] for o in occs])),
        "verdict": "",
    }


def review(
    world: World, policies: list[dict[str, Any]], golds: list[dict[str, Any]]
) -> tuple[Counter[str], list[dict[str, Any]]]:
    """(구분별 건수, gold 일치가 아닌 정책 CSV 행). 행은 (mismatch, name) 순."""
    gold = gold_index(world, golds)
    counts: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    for p in policies:
        mismatch, versions = classify(world, p, gold)
        counts[mismatch] += 1
        if mismatch != MATCH:
            rows.append(to_row(p, mismatch, versions))
    order = {VALID_FROM: 0, ALL: 1}
    rows.sort(key=lambda r: (order[r["mismatch"]], r["name"], r["policy_id"]))
    return counts, rows


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policies", type=Path, default=POLICIES)
    parser.add_argument("--gold-dir", type=Path, default=GOLD_DIR)
    parser.add_argument("--world", type=Path, default=WORLD)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--force", action="store_true", help="출력 파일이 있어도 덮어쓴다")
    args = parser.parse_args(argv)

    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} 가 이미 있다. 검토 내용을 덮어쓰지 않도록 중단한다.")

    policies = load_jsonl(args.policies)
    counts, rows = review(
        World.load(args.world), policies, list(load_golds(args.gold_dir).values())
    )
    write_csv(rows, args.out)
    print(f"전체 정책: {len(policies)}")
    print(f"gold 일치: {counts[MATCH]}")
    print(f"valid_from만 다름: {counts[VALID_FROM]}")
    print(f"완전 불일치: {counts[ALL]}")
    print(f"→ {args.out} ({len(rows)}행)")


if __name__ == "__main__":
    main()
