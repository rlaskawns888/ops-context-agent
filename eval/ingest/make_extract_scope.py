"""추출 범위 파일 생성 — gold 원문 문서의 doc_id 목록.

실행 (레포 루트):
    uv run python eval/ingest/make_extract_scope.py
    uv run python -m ingest.run --step extract --doc-ids-file data/ingest_out/scope_gold_docs.txt

입력: data/labels/doc_gold.jsonl (gold_ids가 비어 있지 않은 문서만 선택)
출력: data/ingest_out/scope_gold_docs.txt — doc_id만 줄당 1개, 정렬.
정답 내용(gold_ids 등)은 쓰지 않는다.
"""

import argparse
import json
from pathlib import Path

DOC_GOLD = Path("data/labels/doc_gold.jsonl")
OUT = Path("data/ingest_out/scope_gold_docs.txt")


def gold_doc_ids(doc_gold_path: Path) -> list[str]:
    ids = set()
    with doc_gold_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("gold_ids"):
                ids.add(row["doc_id"])
    return sorted(ids)


def write_scope(doc_ids: list[str], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{d}\n" for d in doc_ids), encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--doc-gold", type=Path, default=DOC_GOLD)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    doc_ids = gold_doc_ids(args.doc_gold)
    write_scope(doc_ids, args.out)
    print(f"{len(doc_ids)}개 doc_id -> {args.out.as_posix()}")


if __name__ == "__main__":
    main()
