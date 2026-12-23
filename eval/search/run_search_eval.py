"""검색 채점기 — 평가셋(search_v1.jsonl)으로 retriever 성능을 측정한다.

실행 (레포 루트):
    uv run python eval/search/run_search_eval.py --retriever <이름> --exp <실험명>
        [--qids-file eval/results/search_<실험명>_fail.txt] [--core30] [--overwrite] [--dry-run]

임베딩 호출 수: retriever에 planned_embed_calls가 있으면 실행 전에 예정 건수를 출력한다.
--dry-run은 예정 건수만 출력하고 종료한다 (검색·API 호출 없음).
prepare(questions)가 있으면 채점(시간 측정) 전에 호출한다 (질문 임베딩 예열).

채점 (k=5, 넓은 기준 answer_doc_ids / 엄격 기준 answer_doc_ids_strict 두 벌)
- 상위 k개 청크를 rank 순으로 보며 문서별로 처음 나온 청크 순위만 인정 (순위 = 청크 순위)
- hit@k: 정답 문서가 하나라도 있으면 1
- mrr@k: 1 / 첫 정답 문서의 청크 순위, 없으면 0
- coverage@k: 찾은 서로 다른 정답 문서 수 / min(정답 문서 수, k)
- no_answer 문항은 지표에서 제외 (per_question에는 검색 결과만 기록)

출력
- eval/results/search_<실험명>.json: config, summary, per_question, latency
- eval/results/search_<실험명>_fail.txt: 넓은 기준 hit=0 qid (--qids-file 입력으로 재사용)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from retriever import Hit, Retriever, get_retriever, validate_hits

DATASET_PATH = Path("eval/datasets/search_v1.jsonl")
RESULTS_DIR = Path("eval/results")
K = 5
CRITERIA = {"wide": "answer_doc_ids", "strict": "answer_doc_ids_strict"}
METRICS = ("hit", "mrr", "coverage")


# ---------- 채점 ----------


def first_rank_by_doc(hits: list[Hit], k: int) -> dict[str, int]:
    """상위 k개 청크에서 문서별 첫 등장 청크 순위. 같은 문서의 뒤쪽 청크는 무시."""
    ranks: dict[str, int] = {}
    for hit in sorted(hits, key=lambda h: h.rank)[:k]:
        ranks.setdefault(hit.doc_id, hit.rank)
    return ranks


def score_question(hits: list[Hit], gold_ids: list[str], k: int) -> dict[str, Any]:
    if not gold_ids:
        raise ValueError("정답 문서가 없는 문항은 채점하지 않는다")
    doc_ranks = first_rank_by_doc(hits, k)
    found = [doc_ranks[d] for d in set(gold_ids) if d in doc_ranks]
    first_rank = min(found) if found else None
    return {
        "hit": 1 if found else 0,
        "first_rank": first_rank,
        "mrr": 1 / first_rank if first_rank else 0.0,
        "coverage": len(found) / min(len(set(gold_ids)), k),
    }


# ---------- 집계 ----------


def _slice_stats(rows: list[dict[str, Any]], criterion: str) -> dict[str, Any]:
    n = len(rows)
    stats: dict[str, Any] = {"n": n}
    for m in METRICS:
        stats[f"{m}@{K}"] = round(sum(r[criterion][m] for r in rows) / n, 4) if n else None
    return stats


def _group(rows: list[dict[str, Any]], key: str, criterion: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r[key] is not None:
            groups.setdefault(r[key], []).append(r)
    return {g: _slice_stats(groups[g], criterion) for g in sorted(groups)}


def summarize(per_question: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in per_question if r["qtype"] != "no_answer"]
    summary: dict[str, Any] = {
        "n_scored": len(scored),
        "n_no_answer": len(per_question) - len(scored),
    }
    for criterion in CRITERIA:
        summary[criterion] = {
            "all": _slice_stats(scored, criterion),
            "qtype": _group(scored, "qtype", criterion),
            "variant_style": _group(scored, "variant_style", criterion),
            "gold_type": _group(scored, "gold_type", criterion),
            "core30": _slice_stats([r for r in scored if r["core30"]], criterion),
        }
    return summary


def percentile(values: list[float], p: float) -> float | None:
    """nearest-rank 백분위."""
    if not values:
        return None
    ordered = sorted(values)
    idx = max(math.ceil(p / 100 * len(ordered)) - 1, 0)
    return ordered[idx]


def latency_stats(latencies_ms: list[float]) -> dict[str, Any]:
    def r(v: float | None) -> float | None:
        return round(v, 3) if v is not None else None

    return {
        "n": len(latencies_ms),
        "p50_ms": r(percentile(latencies_ms, 50)),
        "p95_ms": r(percentile(latencies_ms, 95)),
        "max_ms": r(max(latencies_ms) if latencies_ms else None),
    }


# ---------- 실행 ----------


def load_dataset(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_qids_file(path: Path) -> list[str]:
    qids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            qids.append(line)
    return qids


def select_questions(
    rows: list[dict[str, Any]], qids: list[str] | None, core30: bool
) -> list[dict[str, Any]]:
    if qids is not None:
        known = {r["qid"] for r in rows}
        unknown = [q for q in qids if q not in known]
        if unknown:
            raise ValueError(f"평가셋에 없는 qid: {unknown}")
        wanted = set(qids)
        rows = [r for r in rows if r["qid"] in wanted]
    if core30:
        rows = [r for r in rows if r["core30"]]
    return rows


def evaluate(retriever: Retriever, rows: list[dict[str, Any]], k: int = K) -> dict[str, Any]:
    per_question = []
    latencies_ms = []
    breakdown: dict[str, list[float]] = {}
    for row in rows:
        t0 = time.perf_counter()
        hits = retriever.retrieve(row["question"], k)
        latencies_ms.append((time.perf_counter() - t0) * 1000)
        validate_hits(hits, k)
        # 선택: 검색기가 단계별 시간(last_timing)·부가 정보(last_info)를 내면 문항별로 남긴다
        timing = getattr(retriever, "last_timing", None)
        info = getattr(retriever, "last_info", None)

        rec: dict[str, Any] = {
            "qid": row["qid"],
            "qtype": row["qtype"],
            "variant_style": row["variant_style"],
            "gold_type": row["gold_type"],
            "core30": row["core30"],
            "hits": [
                {"rank": h.rank, "doc_id": h.doc_id, "chunk_id": h.chunk_id, "score": h.score}
                | ({"extra": h.extra} if h.extra is not None else {})
                for h in hits
            ],
        }
        for criterion, field in CRITERIA.items():
            rec[criterion] = (
                None if row["qtype"] == "no_answer" else score_question(hits, row[field], k)
            )
        if timing is not None:
            rec["timing_ms"] = {name: round(v, 3) for name, v in timing.items()}
            for name, v in timing.items():
                breakdown.setdefault(name, []).append(v)
        if info is not None:
            rec["retrieval_info"] = dict(info)
        per_question.append(rec)

    result: dict[str, Any] = {
        "summary": summarize(per_question),
        "per_question": per_question,
        "latency": latency_stats(latencies_ms),
    }
    if breakdown:
        result["latency_breakdown"] = {name: latency_stats(v) for name, v in breakdown.items()}
    return result


def fail_qids(per_question: list[dict[str, Any]]) -> list[str]:
    return [r["qid"] for r in per_question if r["wide"] is not None and r["wide"]["hit"] == 0]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--retriever", required=True, help="RETRIEVERS에 등록된 이름")
    p.add_argument("--exp", required=True, help="실험명 (출력 파일명에 사용)")
    p.add_argument("--qids-file", type=Path, help="실행할 qid 목록 (한 줄에 하나, # 주석 허용)")
    p.add_argument("--core30", action="store_true", help="core30 문항만 실행")
    p.add_argument("--dataset", type=Path, default=DATASET_PATH)
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--overwrite", action="store_true", help="기존 결과 파일 덮어쓰기 허용")
    p.add_argument("--dry-run", action="store_true", help="예정 임베딩 호출 수만 출력하고 종료")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_path = args.out_dir / f"search_{args.exp}.json"
    fail_path = args.out_dir / f"search_{args.exp}_fail.txt"
    if not (args.overwrite or args.dry_run) and (out_path.exists() or fail_path.exists()):
        print(f"결과 파일이 이미 있음: {out_path} (덮어쓰려면 --overwrite)", file=sys.stderr)
        return 1

    try:
        retriever = get_retriever(args.retriever)
        qids = read_qids_file(args.qids_file) if args.qids_file else None
        rows = select_questions(load_dataset(args.dataset), qids, args.core30)
    except (KeyError, ValueError, RuntimeError) as e:
        print(f"오류: {e.args[0]}", file=sys.stderr)
        return 2

    try:
        return _run(retriever, rows, args, out_path, fail_path)
    finally:
        close = getattr(retriever, "close", None)
        if close is not None:
            close()


def _run(
    retriever: Retriever,
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
    out_path: Path,
    fail_path: Path,
) -> int:
    questions = [r["question"] for r in rows]
    planned = getattr(retriever, "planned_embed_calls", None)
    if planned is not None:
        print(
            f"[{args.exp}] 질문 {len(rows)}건, 임베딩 호출 예정 {planned(questions)}건 (캐시 미스)"
        )
    if args.dry_run:
        print("--dry-run: 실행하지 않고 종료")
        return 0
    prepare = getattr(retriever, "prepare", None)
    if prepare is not None:
        prepare(questions)

    result = evaluate(retriever, rows, K)
    dataset_sha256 = sha256_file(args.dataset)
    # 선택: 검색기별 결과 정합성 체크 (실패하면 ValueError → 결과 파일을 쓰지 않는다)
    check = getattr(retriever, "check_result", None)
    result_check = None
    if check is not None:
        try:
            result_check = check(result["per_question"], dataset_sha256)
        except (OSError, ValueError) as e:
            print(f"오류: {e}", file=sys.stderr)
            return 3
    output = {
        "config": {
            "retriever": retriever.name,
            "retriever_config": retriever.config(),
            "dataset": args.dataset.as_posix(),
            "dataset_sha256": dataset_sha256,
            "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "k": K,
            "latency_includes_query_embedding": getattr(
                retriever, "latency_includes_query_embedding", None
            ),
            "filter": {
                "qids_file": args.qids_file.as_posix() if args.qids_file else None,
                "core30": args.core30,
                "n_questions": len(rows),
            },
            **({"result_check": result_check} if result_check is not None else {}),
        },
        **result,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fails = fail_qids(result["per_question"])
    header = f"# search_{args.exp}: 넓은 기준 hit@{K}=0 {len(fails)}건\n"
    fail_path.write_text(header + "".join(f"{q}\n" for q in fails), encoding="utf-8")

    wide = result["summary"]["wide"]["all"]
    strict = result["summary"]["strict"]["all"]
    print(f"[{args.exp}] n={wide['n']} (no_answer {result['summary']['n_no_answer']} 제외)")
    for name, s in (("wide", wide), ("strict", strict)):
        print(
            f"  {name:6s} hit@{K}={s[f'hit@{K}']} mrr@{K}={s[f'mrr@{K}']} "
            f"coverage@{K}={s[f'coverage@{K}']}"
        )
    lat = result["latency"]
    print(f"  latency p50={lat['p50_ms']}ms p95={lat['p95_ms']}ms")
    for name, b in result.get("latency_breakdown", {}).items():
        print(f"    {name}: p50={b['p50_ms']}ms p95={b['p95_ms']}ms")
    if result_check is not None:
        print(f"  정합성 체크: {result_check.get('status')} (n={result_check.get('n_checked')})")
    print(f"  → {out_path}, {fail_path} (실패 {len(fails)}건)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
