"""extract dry-run 견적 보정 검증: 견적 vs 추출 캐시에 저장된 실제 usage.

LLM을 호출하지 않는다. 실제값은 추출 캐시(05_extract/cache)에 저장된 usage를 쓴다.
비교 범위는 --doc-ids-file(기본 scope_gold_docs.txt)의 doc_id 청크다.

모드 1 (기본): 입력 토큰만 비교한다. 청크 견적을 지금 코드로 다시 계산하고, 현재 프롬프트
버전·모델의 캐시가 있는 청크만 비교한다. 보정 전(residual=0: system + 청크 + 스키마 + 메시지
오버헤드)과 보정 후(측정 잔차 상수 포함)를 함께 출력한다. 보정 전 총합 오차가 5%를 넘으면
잔차 평균을 보정 상수 후보로 표시한다. 잔차 상수(extraction.MEASURED_RESIDUAL_TOKENS)는
계산식이 아니라 이 스크립트로 얻은 측정치다.

모드 2 (--estimate-json): 파일럿 실행 전에 저장한 dry-run JSON(05_extract/_dryrun/*.json)의
청크별 견적과, 그 뒤 실행으로 캐시에 쌓인 실제 usage를 비교한다. 입력 총합 오차,
source_type별 출력 토큰 오차, source_type별 cached 비율(견적 vs 실제)을 낸다.
dry-run 시점에 캐시 적중이던 청크는 그 실행에서 호출되지 않았으므로 제외한다.

판정: 입력 총합 오차 ±5% 이내 (모드 2는 추가로 source_type별 출력 오차 ±20% 이내)면 PASS.

    uv run python scripts/calibrate_extract_estimate.py [--out-dir data/ingest_out]
        [--doc-ids-file PATH] [--estimate-json data/ingest_out/05_extract/_dryrun/X.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

TOLERANCE_PCT = 5.0  # 입력 토큰 총합
OUTPUT_TOLERANCE_PCT = 20.0  # source_type별 출력 토큰 총합


@dataclass(frozen=True)
class Row:
    chunk_id: str
    source_type: str
    estimated: int
    actual: int

    @property
    def error(self) -> int:
        return self.estimated - self.actual

    @property
    def error_pct(self) -> float:
        return 100.0 * self.error / self.actual


def p95(values: list[float]) -> float:
    """nearest-rank 방식 95 백분위수."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def stats(rows: list[Row]) -> dict:
    est = sum(r.estimated for r in rows)
    act = sum(r.actual for r in rows)
    worst = sorted(rows, key=lambda r: abs(r.error_pct), reverse=True)[:5]
    return {
        "chunks": len(rows),
        "estimated_total": est,
        "actual_total": act,
        "total_error_pct": round(100.0 * (est - act) / act, 3),
        "mean_error_per_call": round(sum(r.error for r in rows) / len(rows), 1),
        "abs_error_pct_p95": round(p95([abs(r.error_pct) for r in rows]), 3),
        "worst_chunks": [
            {
                "chunk_id": r.chunk_id,
                "source_type": r.source_type,
                "estimated": r.estimated,
                "actual": r.actual,
                "error_pct": round(r.error_pct, 3),
            }
            for r in worst
        ],
    }


def read_doc_ids(path: Path) -> set[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and not line.startswith("#")}


def error_pct(estimated: int, actual: int) -> float | None:
    return None if actual == 0 else round(100.0 * (estimated - actual) / actual, 3)


def _ratio(part: int, whole: int) -> float | None:
    return None if whole == 0 else round(part / whole, 4)


def compare_estimate(detail: list[dict], actual_usage: dict[str, dict], scope: set[str]) -> dict:
    """dry-run 청크별 견적(`chunks_detail`)과 실제 usage를 비교한다.

    `actual_usage`는 chunk_hash → usage(input_tokens·cached_input_tokens·output_tokens).
    비교 대상은 범위(doc_id) 안이면서 dry-run 시점 캐시 미적중이고 실제 usage가 있는 청크다.
    """
    in_scope = [d for d in detail if d["doc_id"] in scope]
    called = [d for d in in_scope if not d["cache_hit"]]
    matched = [
        (d, actual_usage[d["chunk_hash"]]) for d in called if d["chunk_hash"] in actual_usage
    ]

    sums: dict[
        str, list[int]
    ] = {}  # source → [calls, est_in, est_cached, est_out, in, cached, out]
    for d, u in matched:
        s = sums.setdefault(d["source_type"], [0] * 7)
        for i, v in enumerate(
            (
                1,
                d["input_tokens"],
                d["cached_input_tokens"],
                d["output_tokens"],
                u["input_tokens"],
                u.get("cached_input_tokens", 0),
                u.get("output_tokens", 0),
            )
        ):
            s[i] += v
    total = [sum(col) for col in zip(*sums.values(), strict=True)] if sums else [0] * 7

    def summarize(s: list[int]) -> dict:
        n, e_in, e_cached, e_out, a_in, a_cached, a_out = s
        return {
            "calls": n,
            "output_estimated": e_out,
            "output_actual": a_out,
            "output_error_pct": error_pct(e_out, a_out),
            "cached_ratio_estimated": _ratio(e_cached, e_in),
            "cached_ratio_actual": _ratio(a_cached, a_in),
        }

    return {
        "chunks": {
            "in_scope": len(in_scope),
            "cache_hit_at_dry_run": len(in_scope) - len(called),
            "no_actual_usage": len(called) - len(matched),
            "compared": len(matched),
        },
        "input": {
            "estimated_total": total[1],
            "actual_total": total[4],
            "total_error_pct": error_pct(total[1], total[4]),
        },
        "by_source": {k: summarize(v) for k, v in sorted(sums.items())},
        "all_sources": summarize(total),
    }


def judge(input_error_pct: float | None, output_error_pct: dict[str, float | None]) -> list[str]:
    """판정 실패 사유 목록. 비어 있으면 PASS."""
    fails = []
    if input_error_pct is None or abs(input_error_pct) > TOLERANCE_PCT:
        fails.append(f"입력 총합 오차 {input_error_pct}% (허용 ±{TOLERANCE_PCT}%)")
    for source, pct in output_error_pct.items():
        if pct is None or abs(pct) > OUTPUT_TOLERANCE_PCT:
            fails.append(f"{source} 출력 오차 {pct}% (허용 ±{OUTPUT_TOLERANCE_PCT}%)")
    return fails


def print_verdict(fails: list[str]) -> None:
    print(f"\n판정: {'FAIL' if fails else 'PASS'}")
    for f in fails:
        print(f"  - {f}")


def run_estimate_json(out: Path, estimate_path: Path, scope: set[str]) -> int:
    from ingest.extract_prompt import EXTRACT_PROMPT_VERSION
    from ingest.extraction import cache_key

    est = json.loads(estimate_path.read_text(encoding="utf-8"))
    if "chunks_detail" not in est:
        print(
            f"chunks_detail 없음: {estimate_path} (extract --dry-run 저장 파일이 아니다)",
            file=sys.stderr,
        )
        return 1
    version, model = est["prompt_version"], est["model"]
    print(f"견적 {estimate_path.as_posix()} · 프롬프트 {version} · 모델 {model}")
    if version != EXTRACT_PROMPT_VERSION:
        print(
            f"주의: 현재 코드 프롬프트 버전은 {EXTRACT_PROMPT_VERSION}"
            " — 견적 시점 버전의 캐시로 비교한다"
        )

    cache_dir = out / "05_extract" / "cache"
    actual: dict[str, dict] = {}
    for d in est["chunks_detail"]:
        path = cache_dir / f"{cache_key(d['chunk_hash'], version, model)}.json"
        if path.is_file():
            usage = json.loads(path.read_text(encoding="utf-8")).get("usage") or {}
            if usage.get("input_tokens"):
                actual[d["chunk_hash"]] = usage

    result = compare_estimate(est["chunks_detail"], actual, scope)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["chunks"]["compared"] == 0:
        print("비교할 청크가 없다 (범위·캐시 적중·실행 여부 확인)", file=sys.stderr)
        return 1
    fails = judge(
        result["input"]["total_error_pct"],
        {k: v["output_error_pct"] for k, v in result["by_source"].items()},
    )
    print_verdict(fails)
    return 1 if fails else 0


def main(argv: list[str] | None = None) -> int:
    from common.schema.world import load_world
    from ingest.config import IngestSettings
    from ingest.extract_prompt import EXTRACT_PROMPT_VERSION, build_system_prompt
    from ingest.extraction import (
        MEASURED_RESIDUAL_TOKENS,
        ExtractCache,
        estimate_input_tokens,
        observed_usage,
    )
    from ingest.models import Chunk

    settings = IngestSettings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=settings.out_dir)
    parser.add_argument(
        "--doc-ids-file",
        type=Path,
        help="비교 범위 doc_id 목록 (기본 <out-dir>/scope_gold_docs.txt)",
    )
    parser.add_argument(
        "--estimate-json",
        type=Path,
        help="실행 전에 저장한 extract --dry-run JSON (출력·cached 비교)",
    )
    args = parser.parse_args(argv)

    out: Path = args.out_dir
    scope_file: Path = args.doc_ids_file or out / "scope_gold_docs.txt"
    scope = read_doc_ids(scope_file)
    print(f"비교 범위 {scope_file.as_posix()} (doc {len(scope)}개)")
    if args.estimate_json is not None:
        return run_estimate_json(out, args.estimate_json, scope)

    with (out / "03_chunk" / "chunks.jsonl").open(encoding="utf-8") as f:
        chunks = [Chunk.model_validate_json(line) for line in f if line.strip()]
    gold_chunks = [c for c in chunks if c.doc_id in scope]

    cache_dir = out / "05_extract" / "cache"
    entries = [json.loads(p.read_text(encoding="utf-8")) for p in cache_dir.glob("*.json")]
    by_hash = {
        e["chunk_hash"]: e
        for e in entries
        if e.get("prompt_version") == EXTRACT_PROMPT_VERSION
        and (e.get("usage") or {}).get("input_tokens")
    }
    models = {e["model"] for e in by_hash.values()}
    if len(models) > 1:
        print(
            f"캐시에 모델이 여러 개다: {sorted(models)} — 모델별로 나눠 측정해야 한다",
            file=sys.stderr,
        )
        return 1

    system_prompt = build_system_prompt(load_world(settings.world_path))
    raw_rows, rows = [], []
    for c in gold_chunks:
        e = by_hash.get(c.chunk_hash)
        if e is None:
            continue
        actual = e["usage"]["input_tokens"]
        raw = estimate_input_tokens(system_prompt, c.text, residual=0)
        raw_rows.append(Row(c.chunk_id, c.source_type, raw, actual))
        rows.append(Row(c.chunk_id, c.source_type, raw + MEASURED_RESIDUAL_TOKENS, actual))

    print(f"프롬프트 {EXTRACT_PROMPT_VERSION} · 모델 {sorted(models)}")
    print(f"범위 청크 {len(gold_chunks)}개 중 실측 usage 있는 청크 {len(rows)}개")
    if not rows:
        print("비교할 실측 usage가 없다", file=sys.stderr)
        return 1

    before = stats(raw_rows)
    after = stats(rows)
    residual_mean = -before["mean_error_per_call"]  # actual - estimated 평균
    print("\n[보정 전] system + 청크 + 스키마 + 메시지 오버헤드")
    print(json.dumps(before, ensure_ascii=False, indent=2))
    if abs(before["total_error_pct"]) > TOLERANCE_PCT:
        print(
            f"→ 총합 오차 {before['total_error_pct']}%가 ±{TOLERANCE_PCT}%를 넘는다. "
            f"보정 상수 후보(측정치, 잔차 평균) = {residual_mean:+.1f}"
        )
    print(
        "\n[보정 후] 측정 잔차 상수 "
        f"MEASURED_RESIDUAL_TOKENS={MEASURED_RESIDUAL_TOKENS:+d} (측정치)"
    )
    print(json.dumps(after, ensure_ascii=False, indent=2))
    fails = judge(after["total_error_pct"], {})

    observed = observed_usage(
        ExtractCache(cache_dir, EXTRACT_PROMPT_VERSION, next(iter(models))),
        {c.chunk_id: c.source_type for c in chunks},
    )
    print("\n[실측 usage] source_type별 호출당 출력 토큰 · cached 입력 비율 (dry-run이 쓰는 값)")
    print(json.dumps({k: v.to_dict() for k, v in observed.items()}, ensure_ascii=False, indent=2))
    print_verdict(fails)
    print("(입력만 판정. 출력·cached 견적 비교는 --estimate-json으로 실행)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
