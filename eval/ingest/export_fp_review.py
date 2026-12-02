"""FP 검토용 CSV를 내보낸다 (엔티티·관계는 무작위 샘플, 정책은 전수).

실행 (레포 루트):
    uv run python eval/ingest/export_fp_review.py
    # 검토 후
    uv run python eval/ingest/summarize_fp_review.py

입력
- FP 샘플: eval/results/extraction_<버전>_fp_samples.json (eval_extraction.py 산출물,
  FP 전체에서 kind 구분 없이 seed 42로 무작위 추출한 20개)
- 평가 결과: eval/results/extraction_<버전>.json (전수 대상 kind의 FP 전체를 per_doc에서 모은다)
- 원문 청크: data/ingest_out/03_chunk/chunks.jsonl (마스킹 후 청크)
- 문서↔gold: data/labels/doc_gold.jsonl, 정답: data/gold/knowledge/K*.yaml

출력: eval/results/fp_review_<버전>.csv (UTF-8 BOM, 엑셀에서 바로 열림)

행 구성
- 전수 대상 kind(기본 policies): 샘플 파일의 해당 kind 행은 버리고 평가 결과의 FP 전체를 넣는다.
  샘플에 있던 행은 전수에 이미 들어 있으므로 중복되지 않는다.
- 나머지 kind: 샘플 파일 그대로.
- 정렬: kind(entity → relation → policy), 그 안에서 doc_id.

컬럼
- id: 1부터 순번
- kind: entity / relation / policy
- sampling: sample(무작위 샘플) / census(전수)
- type: entity는 엔티티 타입, relation은 관계 타입, policy는 "Policy"
- prediction: entity는 이름, relation은 평가 키 문자열, policy는 "UserGroup | Permission | effect"
  (+ valid_from). 이름 앞 "?"는 gold와 짝이 없다는 표시
- chunk_excerpt: 근거 문장 주변 ±200자. 예측의 chunk_ids를 먼저, 없으면 문서의 모든 청크를 찾는다.
  원문 그대로 못 찾으면 공백·문장부호를 무시하고 다시 찾고, 그래도 없으면 "[근거 미발견]" 표시와
  첫 청크 앞부분을 넣는다. 앞에 "[청크ID]"를 붙인다.
- gold_has_type: 그 문서 gold(gold_ids 합집합)에 같은 type이 있는지 Y/N.
  entity는 같은 엔티티 타입, relation은 같은 관계 타입, policy는 정책이 1개 이상.
- verdict, note: 빈칸. verdict는 correct / partial / wrong 중 하나로 채운다.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from eval_extraction import DOC_GOLD, GOLD_DIR, RESULTS_DIR, load_doc_gold, load_golds

CHUNKS = Path("data/ingest_out/03_chunk/chunks.jsonl")
RADIUS = 200
KIND_LABEL = {"entities": "entity", "relations": "relation", "policies": "policy"}
KIND_ORDER = list(KIND_LABEL)
CENSUS_KINDS = ("policies",)
COLUMNS = [
    "id",
    "doc_id",
    "kind",
    "sampling",
    "type",
    "prediction",
    "evidence",
    "chunk_excerpt",
    "gold_has_type",
    "verdict",
    "note",
]

_REL_TYPE = re.compile(r" -([A-Z_]+)-> ")
_SKIP = re.compile(r"[\W_]")


def relation_type(relation: str) -> str:
    m = _REL_TYPE.search(relation)
    return m.group(1) if m else ""


def find_loose(text: str, needle: str) -> tuple[int, int] | None:
    """공백·문장부호를 무시하고 needle을 찾아 원문 기준 (시작, 끝) 위치를 돌려준다."""
    keep = [i for i, ch in enumerate(text) if not _SKIP.match(ch)]
    hay = "".join(text[i] for i in keep).casefold()
    nd = _SKIP.sub("", needle).casefold()
    if not nd:
        return None
    pos = hay.find(nd)
    if pos < 0:
        return None
    return keep[pos], keep[pos + len(nd) - 1] + 1


def excerpt(evidence: str, chunks: list[tuple[str, str]], radius: int = RADIUS) -> str:
    for cid, text in chunks:
        pos = text.find(evidence) if evidence else -1
        span = (pos, pos + len(evidence)) if pos >= 0 else find_loose(text, evidence)
        if span:
            lo, hi = max(0, span[0] - radius), min(len(text), span[1] + radius)
            return f"[{cid}] {text[lo:hi]}"
    if not chunks:
        return "[근거 미발견] (청크 없음)"
    cid, text = chunks[0]
    return f"[근거 미발견] [{cid}] {text[: 2 * radius]}"


def gold_types(golds: list[dict[str, Any]]) -> dict[str, set[str]]:
    return {
        "entity": {e["type"] for g in golds for e in g.get("entities") or []},
        "relation": {r["relation_type"] for g in golds for r in g.get("relations") or []},
        "policy": {"Policy"} if any(g.get("policies") for g in golds) else set(),
    }


def to_row(
    idx: int,
    sample: dict[str, Any],
    sampling: str,
    doc_chunks: list[tuple[str, str]],
    golds: list[dict[str, Any]],
) -> dict[str, Any]:
    kind = KIND_LABEL[sample["kind"]]
    if kind == "entity":
        type_, pred = sample["type"], sample["name"]
    elif kind == "relation":
        type_, pred = relation_type(sample["relation"]), sample["relation"]
    else:
        type_ = "Policy"
        pred = " | ".join(sample["policy"])
        if sample.get("valid_from"):
            pred += f" (valid_from={sample['valid_from']})"

    preferred = set(sample.get("chunk_ids") or [])
    ordered = [c for c in doc_chunks if c[0] in preferred] + [
        c for c in doc_chunks if c[0] not in preferred
    ]
    has_type = type_ in gold_types(golds)[kind]
    return {
        "id": idx,
        "doc_id": sample["doc_id"],
        "kind": kind,
        "sampling": sampling,
        "type": type_,
        "prediction": pred,
        "evidence": sample.get("evidence", ""),
        "chunk_excerpt": excerpt(sample.get("evidence", ""), ordered),
        "gold_has_type": "Y" if has_type else "N",
        "verdict": "",
        "note": "",
    }


def load_chunks(path: Path) -> dict[str, list[tuple[str, str]]]:
    out: dict[str, list[tuple[str, int, str]]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                c = json.loads(line)
                out.setdefault(c["doc_id"], []).append((c["chunk_id"], c["seq"], c["text"]))
    return {d: [(cid, t) for cid, _, t in sorted(cs, key=lambda x: x[1])] for d, cs in out.items()}


def select_items(
    samples: list[dict[str, Any]],
    report: dict[str, Any],
    census_kinds: tuple[str, ...] = CENSUS_KINDS,
) -> list[tuple[dict[str, Any], str]]:
    """(FP 항목, sampling) 목록. 전수 kind는 report의 per_doc FP 전체로 대체한다."""
    picked = [(s, "sample") for s in samples if s["kind"] not in census_kinds]
    picked += [
        ({"doc_id": d["doc_id"], "kind": kind, **item}, "census")
        for kind in census_kinds
        for d in report["per_doc"]
        for item in d["fp"][kind]
    ]
    return sorted(picked, key=lambda x: (KIND_ORDER.index(x[0]["kind"]), x[0]["doc_id"]))


def build_rows(
    items: list[tuple[dict[str, Any], str]],
    chunks: dict[str, list[tuple[str, str]]],
    doc_gold: dict[str, list[str]],
    golds: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        to_row(
            i,
            s,
            sampling,
            chunks.get(s["doc_id"], []),
            [golds[g] for g in doc_gold.get(s["doc_id"], [])],
        )
        for i, (s, sampling) in enumerate(items, start=1)
    ]


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", default="v1")
    parser.add_argument(
        "--samples", type=Path, help="기본: <results>/extraction_<버전>_fp_samples.json"
    )
    parser.add_argument("--report", type=Path, help="기본: <results>/extraction_<버전>.json")
    parser.add_argument("--chunks", type=Path, default=CHUNKS)
    parser.add_argument("--doc-gold", type=Path, default=DOC_GOLD)
    parser.add_argument("--gold-dir", type=Path, default=GOLD_DIR)
    parser.add_argument("--out", type=Path, help="기본: <results>/fp_review_<버전>.csv")
    args = parser.parse_args(argv)

    samples_path = args.samples or RESULTS_DIR / f"extraction_{args.version}_fp_samples.json"
    report_path = args.report or RESULTS_DIR / f"extraction_{args.version}.json"
    out = args.out or RESULTS_DIR / f"fp_review_{args.version}.csv"
    if out.exists():
        raise SystemExit(f"{out} 가 이미 있다. 검토 내용을 덮어쓰지 않도록 중단한다.")

    samples = json.loads(samples_path.read_text(encoding="utf-8"))["samples"]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows = build_rows(
        select_items(samples, report),
        load_chunks(args.chunks),
        load_doc_gold(args.doc_gold),
        load_golds(args.gold_dir),
    )
    write_csv(rows, out)
    missing = sum(r["chunk_excerpt"].startswith("[근거 미발견]") for r in rows)
    counts = Counter((r["kind"], r["sampling"]) for r in rows)
    by_kind = ", ".join(f"{k} {n}({how})" for (k, how), n in counts.items())
    print(f"{len(rows)}행 [{by_kind}] -> {out.as_posix()} (근거 미발견 {missing}행)")


if __name__ == "__main__":
    main()
