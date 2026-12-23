"""하이브리드 후보 상한 측정 — 리랭커에 넘길 후보 수 N별 이론상 최대 hit@5.

실행 (레포 루트, Postgres 필요. LLM·임베딩 API 호출 없음):
    uv run python eval/search/measure_candidate_ceiling.py [--overwrite]

측정
- hybrid_rrf(설정 그대로)의 합산 후보 전체를 받아 정답 문서의 청크가 처음 나오는 순위를 기록
- ceiling@N: first_rank <= N인 문항 비율 (순위 = 청크 순위). no_answer 문항은 제외
- 질문 임베딩은 캐시만 사용. 캐시에 없는 질문이 있으면 건수를 출력하고 중단

정합성 체크: 엄격 기준 상위 5개 적중 문항이 기존 결과(REFERENCE_PATH)와 같아야 한다.
다르면 결과 파일을 쓰지 않고 중단한다.

출력: eval/results/candidate_ceiling_hybrid_rrf.json, .md
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from retriever import Hit, Retriever, get_retriever, validate_hits
from run_search_eval import (
    CRITERIA,
    DATASET_PATH,
    RESULTS_DIR,
    K,
    first_rank_by_doc,
    load_dataset,
    sha256_file,
)

RETRIEVER_NAME = "hybrid_rrf"
REFERENCE_PATH = RESULTS_DIR / "search_hybrid_rrf_k60_n40.json"
OUT_STEM = "candidate_ceiling_hybrid_rrf"
NS = (5, 10, 20, 30, 40)
GROUPS = ("qtype", "gold_type")
LABELS = {"strict": "엄격", "wide": "넓은"}


def first_gold_rank(hits: list[Hit], gold_ids: list[str]) -> int | None:
    """정답 문서의 청크가 처음 나오는 순위. 후보에 없으면 None."""
    doc_ranks = first_rank_by_doc(hits, len(hits))
    return min((doc_ranks[d] for d in gold_ids if d in doc_ranks), default=None)


def ceiling_stats(ranks: list[int | None]) -> dict[str, Any]:
    """N별 first_rank <= N 문항 수(count@N)와 비율(ceiling@N)."""
    n = len(ranks)
    stats: dict[str, Any] = {"n": n}
    for top in NS:
        count = sum(r is not None and r <= top for r in ranks)
        stats[f"count@{top}"] = count
        stats[f"ceiling@{top}"] = round(count / n, 4) if n else None
    return stats


def summarize(per_question: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"n_scored": len(per_question)}
    for criterion in CRITERIA:
        field = f"first_{criterion}_rank"
        summary[criterion] = {"all": ceiling_stats([r[field] for r in per_question])}
        for key in GROUPS:
            summary[criterion][key] = {
                name: ceiling_stats([r[field] for r in per_question if r[key] == name])
                for name in sorted({r[key] for r in per_question})
            }
    return summary


def measure(retriever: Retriever, rows: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    per_question = []
    for row in rows:
        hits = retriever.retrieve(row["question"], k)
        validate_hits(hits, k)
        per_question.append(
            {
                "qid": row["qid"],
                "qtype": row["qtype"],
                "gold_type": row["gold_type"],
                "answer_doc_ids_strict": row["answer_doc_ids_strict"],
                "first_strict_rank": first_gold_rank(hits, row["answer_doc_ids_strict"]),
                "first_wide_rank": first_gold_rank(hits, row["answer_doc_ids"]),
                "fused_len": len(hits),
            }
        )
    return per_question


def check_reference(
    per_question: list[dict[str, Any]], dataset_sha256: str, reference: dict[str, Any]
) -> None:
    """엄격 기준 상위 K 적중 문항이 기존 채점 결과와 다르면 ValueError."""
    if reference["config"]["dataset_sha256"] != dataset_sha256:
        raise ValueError("정합성 체크 실패: 기존 결과와 dataset_sha256이 다름")
    expected = {
        r["qid"] for r in reference["per_question"] if r["strict"] and r["strict"]["hit"] == 1
    }
    actual = {
        r["qid"]
        for r in per_question
        if r["first_strict_rank"] is not None and r["first_strict_rank"] <= K
    }
    if actual != expected:
        raise ValueError(
            f"정합성 체크 실패: 엄격 ceiling@{K} {len(actual)}건, 기존 hit@{K} {len(expected)}건, "
            f"차이 qid {sorted(actual ^ expected)}"
        )


def beyond_top_k(per_question: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """엄격 정답이 상위 K 밖이거나 후보에 없는 문항."""
    return [r for r in per_question if r["first_strict_rank"] is None or r["first_strict_rank"] > K]


def ceiling_table(summary: dict[str, Any]) -> list[str]:
    lines = [
        "| N | "
        + " | ".join(f"{label} ceiling | {label} 문항" for label in LABELS.values())
        + " |",
        "|" + "---|" * (1 + 2 * len(LABELS)),
    ]
    for top in NS:
        cells = [str(top)]
        for criterion in LABELS:
            s = summary[criterion]["all"]
            cells += [f"{s[f'ceiling@{top}']:.4f}", f"{s[f'count@{top}']}/{s['n']}"]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render(summary: dict[str, Any], per_question: list[dict[str, Any]]) -> str:
    missed = beyond_top_k(per_question)
    lines = ["# 하이브리드 후보 상한 (hybrid_rrf)", "", "## N별 ceiling", ""]
    lines += ceiling_table(summary)
    lines += [
        "",
        f"## 엄격 first_rank가 {K + 1} 이상이거나 null인 문항 ({len(missed)}건)",
        "",
        "| qid | gold_type | first_strict_rank | 정답 doc_id (엄격) |",
        "|---|---|---|---|",
    ]
    for r in missed:
        rank = "null" if r["first_strict_rank"] is None else r["first_strict_rank"]
        docs = ", ".join(r["answer_doc_ids_strict"])
        lines.append(f"| {r['qid']} | {r['gold_type']} | {rank} | {docs} |")
    return "\n".join(lines) + "\n"


def _run(retriever: Any, out_dir: Path) -> int:
    rows = [r for r in load_dataset(DATASET_PATH) if r["qtype"] != "no_answer"]
    misses = retriever.planned_embed_calls([r["question"] for r in rows])
    print(f"질문 {len(rows)}건, 임베딩 캐시 미스 {misses}건")
    if misses:
        print("캐시에 없는 질문이 있어 중단 (API 호출 안 함)", file=sys.stderr)
        return 2

    config = retriever.config()
    fused_max = 2 * config["top_n"]  # 두 목록의 합집합 최대 크기
    per_question = measure(retriever, rows, fused_max)
    dataset_sha256 = sha256_file(DATASET_PATH)
    try:
        reference = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
        check_reference(per_question, dataset_sha256, reference)
    except (OSError, ValueError) as e:
        print(f"오류: {e}", file=sys.stderr)
        return 3

    summary = summarize(per_question)
    output = {
        "config": {
            "retriever": retriever.name,
            "retriever_config": config,
            "dataset": DATASET_PATH.as_posix(),
            "dataset_sha256": dataset_sha256,
            "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "ns": list(NS),
            "retrieve_k": fused_max,
            "reference": REFERENCE_PATH.as_posix(),
        },
        "summary": summary,
        "per_question": per_question,
    }
    markdown = render(summary, per_question)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{OUT_STEM}.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / f"{OUT_STEM}.md").write_text(markdown, encoding="utf-8")
    print(f"정합성 체크 통과 (엄격 {summary['strict']['all'][f'count@{K}']}/{len(rows)})\n")
    print(markdown)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--overwrite", action="store_true", help="기존 결과 파일 덮어쓰기 허용")
    args = p.parse_args(argv)

    existing = [
        path for ext in ("json", "md") if (path := args.out_dir / f"{OUT_STEM}.{ext}").exists()
    ]
    if existing and not args.overwrite:
        print(f"결과 파일이 이미 있음: {existing[0]} (덮어쓰려면 --overwrite)", file=sys.stderr)
        return 1

    try:
        retriever = get_retriever(RETRIEVER_NAME)
    except (KeyError, RuntimeError) as e:
        print(f"오류: {e.args[0]}", file=sys.stderr)
        return 2
    try:
        return _run(retriever, args.out_dir)
    finally:
        retriever.close()  # type: ignore[attr-defined]


if __name__ == "__main__":
    sys.exit(main())
