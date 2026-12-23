"""리랭크 지연시간 측정 — core30 질문, 리랭크 점수 캐시 off, 후보 N=10/20/40.

실행 (레포 루트, Postgres 필요. 질문 임베딩은 캐시만 사용, API 호출 없음):
    uv run python eval/search/bench_rerank_latency.py [--overwrite]

- 모델은 1회 로드해 N 세 가지가 공유한다 (로드 시간 제외).
- N마다 warm-up 1회(첫 질문)를 먼저 돌리고 결과에서 뺀 뒤 core30 30문항을 잰다.
- hybrid_ms / rerank_ms / total_ms의 p50·p95·max (nearest-rank, run_search_eval.percentile).
- rerank_ms에는 잘린 쌍 수를 세기 위한 토크나이저 호출도 포함된다.

출력: eval/results/bench_rerank_latency.json (+ 머신 정보)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from retriever import HybridRRFRerankRetriever
from run_search_eval import DATASET_PATH, RESULTS_DIR, K, latency_stats, load_dataset, sha256_file

NS = (10, 20, 40)
TIMINGS = ("hybrid_ms", "rerank_ms", "total_ms")
OUT_NAME = "bench_rerank_latency.json"


def cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def machine_info() -> dict[str, Any]:
    import sentence_transformers
    import torch
    import transformers

    return {
        "cpu": cpu_name(),
        "logical_cores": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "sentence_transformers": sentence_transformers.__version__,
    }


def bench(retriever: Any, questions: list[str]) -> dict[str, Any]:
    """warm-up 1회 후 questions 전체를 재고 timing별 통계를 낸다."""
    retriever.retrieve(questions[0], K)  # warm-up (제외)
    samples: dict[str, list[float]] = {t: [] for t in TIMINGS}
    for q in questions:
        retriever.retrieve(q, K)
        for t in TIMINGS:
            samples[t].append(retriever.last_timing[t])
    return {t: latency_stats(samples[t]) for t in TIMINGS}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--overwrite", action="store_true", help="기존 결과 파일 덮어쓰기 허용")
    args = p.parse_args(argv)
    out_path = args.out_dir / OUT_NAME
    if out_path.exists() and not args.overwrite:
        print(f"결과 파일이 이미 있음: {out_path} (덮어쓰려면 --overwrite)", file=sys.stderr)
        return 1

    rows = [r for r in load_dataset(DATASET_PATH) if r["core30"]]
    questions = [r["question"] for r in rows]
    first = HybridRRFRerankRetriever(NS[0], use_cache=False)
    try:
        misses = first.planned_embed_calls(questions)
        print(f"core30 {len(questions)}건, 임베딩 캐시 미스 {misses}건")
        if misses:
            print("캐시에 없는 질문이 있어 중단 (API 호출 안 함)", file=sys.stderr)
            return 2
        retrievers = [first] + [
            HybridRRFRerankRetriever(
                n,
                use_cache=False,
                hybrid=first.hybrid,
                reranker=first.reranker,
                chunks=first.chunks,
            )
            for n in NS[1:]
        ]
        results = {}
        for r in retrievers:
            results[f"n{r._searcher.candidates}"] = stats = bench(r, questions)
            print(
                f"  N={r._searcher.candidates}: "
                + "  ".join(
                    f"{t} p50={stats[t]['p50_ms']} p95={stats[t]['p95_ms']}" for t in TIMINGS
                )
            )
        output = {
            "config": {
                "dataset": DATASET_PATH.as_posix(),
                "dataset_sha256": sha256_file(DATASET_PATH),
                "questions": "core30",
                "n_questions": len(questions),
                "warmup": "N마다 첫 질문 1회, 통계에서 제외",
                "score_cache": False,
                "k": K,
                "percentile": "nearest-rank",
                "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "candidates": list(NS),
                "reranker": first.reranker.config(),
                "hybrid": first.hybrid.config(),
                "machine": machine_info(),
            },
            "latency": results,
        }
    finally:
        first.close()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"  → {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
