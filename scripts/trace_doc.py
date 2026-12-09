"""[학습용] 문서 1건이 적재 파이프라인 각 단계에서 어떻게 바뀌는지 순서대로 보여준다.

실행:
    uv run python scripts/trace_doc.py SL-0001
    uv run python scripts/trace_doc.py GD-017 --extract-dir 05_extract_v3 --max-chars 300

01_load 원문 → 02_mask 마스킹 → 03_chunk 청크 → 05_extract LLM 추출 → 06_normalize 병합 결과.
읽기 전용: data/ingest_out 산출물을 읽기만 하고 아무것도 쓰지 않는다.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "ingest_out"
META_KEYS = {"doc_id", "source_type", "created_at", "title", "author_user_ids"}
NOISY_LEAVES = ("ts", "slack_user_id", "user_id", "created_at")  # 원문 출력에서 숨기는 메시지 메타


# ---------- 공통 ----------


def short(text: object, n: int) -> str:
    """한 줄로 접고 n자에서 자른다."""
    s = " ".join(str(text).split())
    return s if len(s) <= n else s[:n] + f"… (+{len(s) - n}자)"


def iter_doc_rows(path: Path, doc_id: str) -> Iterator[dict]:
    """jsonl에서 doc_id가 일치하는 행만. 파일이 없으면 아무것도 내지 않는다."""
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            if doc_id not in line:  # 빠른 사전 필터 (전체 파싱 회피)
                continue
            row = json.loads(line)
            if row.get("doc_id") == doc_id:
                yield row


def iter_jsonl(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def flatten(obj: object, prefix: str = "") -> Iterator[tuple[str, str]]:
    """raw 문서의 문자열 필드를 mask_log의 field_path 형식(messages[3].text)으로 펼친다."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from flatten(v, f"{prefix}[{i}]")
    elif isinstance(obj, str):
        yield prefix, obj


def header(title: str) -> list[str]:
    return ["", "=" * 70, f"■ {title}", "=" * 70]


def missing(path: Path) -> list[str]:
    return [f"  (파일 없음: {path})"]


# ---------- 단계별 ----------


def section_load(out: Path, doc_id: str, n: int) -> tuple[list[str], dict | None]:
    path = out / "01_load" / "documents.jsonl"
    lines = header("01_load  원문")
    if not path.exists():
        return lines + missing(path), None
    doc = next(iter_doc_rows(path, doc_id), None)
    if doc is None:
        rejected = list(iter_doc_rows(out / "01_load" / "_rejected.jsonl", doc_id))
        msg = "  적재 거부됨: " + short(rejected[0], n) if rejected else "  문서를 찾을 수 없음"
        return lines + [msg], None
    raw = doc["raw"]
    lines += [
        f"  {doc['doc_id']} | {doc['source_type']} | {doc['created_at']}",
        f"  제목: {doc['title']}",
        f"  작성자: {', '.join(raw.get('author_user_ids') or []) or '-'}",
        "  본문 필드:",
    ]
    body = {k: v for k, v in raw.items() if k not in META_KEYS}
    lines += [
        f"    {path_}: {short(text, n)}"
        for path_, text in flatten(body)
        if not path_.endswith(tuple("." + k for k in NOISY_LEAVES))
    ]
    return lines, doc


def section_mask(out: Path, doc_id: str, original: dict | None, n: int) -> list[str]:
    path = out / "02_mask" / "documents.jsonl"
    lines = header("02_mask  마스킹 결과")
    if not path.exists():
        return lines + missing(path)
    masked = next(iter_doc_rows(path, doc_id), None)
    if masked is None:
        return lines + ["  마스킹 산출물에 문서 없음"]
    log = list(iter_doc_rows(out / "02_mask" / "mask_log.jsonl", doc_id))
    by_field: dict[str, list[str]] = defaultdict(list)
    for e in log:
        by_field[e["field_path"]].append(e["pii_type"])
    counts = Counter(e["pii_type"] for e in log)
    lines.append(
        "  탐지 PII: " + (", ".join(f"{t} {c}건" for t, c in counts.most_common()) or "없음")
    )
    before = dict(flatten(original["raw"])) if original else {}
    changed = [(p, t) for p, t in flatten(masked["raw"]) if before.get(p, t) != t or p in by_field]
    if not changed:
        lines.append("  변경된 필드 없음")
    for p, text in changed:
        types = ", ".join(by_field.get(p, [])) or "?"
        lines.append(f"    {p} [{types}]: {short(text, n)}")
    return lines


def section_chunk(out: Path, doc_id: str, n: int) -> tuple[list[str], list[str]]:
    path = out / "03_chunk" / "chunks.jsonl"
    lines = header("03_chunk  청크")
    if not path.exists():
        return lines + missing(path), []
    chunks = sorted(iter_doc_rows(path, doc_id), key=lambda c: c.get("seq", 0))
    lines.append(f"  청크 {len(chunks)}개")
    for c in chunks:
        sec = f" | 섹션: {c['section']}" if c.get("section") else ""
        lines.append(f"  [{c['chunk_id']}] {c.get('token_count', '?')} tokens{sec}")
        lines.append(f"    {short(c['text'], n)}")
    return lines, [c["chunk_id"] for c in chunks]


def _fmt_entity(e: dict, n: int) -> list[str]:
    aliases = f" (별칭: {', '.join(e['aliases'])})" if e.get("aliases") else ""
    skip = {"type", "canonical_name", "aliases", "evidence"}
    attrs = ", ".join(f"{k}={v}" for k, v in e.items() if k not in skip and v not in (None, [], ""))
    out = [f"    - [{e.get('type')}] {e.get('canonical_name')}{aliases}"]
    if attrs:
        out.append(f"        속성: {short(attrs, n)}")
    out.append(f"        근거: {short(e.get('evidence', ''), n)}")
    return out


def _fmt_relation(r: dict, n: int) -> list[str]:
    return [
        f"    - ({r.get('source_type')}) {r.get('source_name')} "
        f"-[{r.get('relation_type')}]-> ({r.get('target_type')}) {r.get('target_name')}",
        f"        근거: {short(r.get('evidence', ''), n)}",
    ]


def _fmt_policy(p: dict, n: int) -> list[str]:
    cond = f" | 조건: {p['conditions']}" if p.get("conditions") else ""
    valid = ""
    if p.get("valid_from") or p.get("valid_to"):
        valid = f" | 유효: {p.get('valid_from') or '…'} ~ {p.get('valid_to') or '…'}"
    return [
        f"    - {p.get('name')}",
        f"        {p.get('subject_group')} / {p.get('system_name')} / {p.get('level')} "
        f"→ {p.get('effect')}{cond}{valid}",
        f"        근거: {short(p.get('evidence', ''), n)}",
    ]


def section_extract(out: Path, extract_dir: str, doc_id: str, n: int) -> list[str]:
    base = out / extract_dir
    path = base / "extractions.jsonl"
    lines = header(f"05_extract  LLM 추출 ({extract_dir})")
    if not path.exists():
        return lines + missing(path)
    rows = sorted(iter_doc_rows(path, doc_id), key=lambda r: r["chunk_id"])
    if not rows:
        lines.append("  추출 결과 없음")
    for row in rows:
        res = row.get("result") or {}
        ents, rels, pols = (res.get(k) or [] for k in ("entities", "relations", "policies"))
        lines.append(
            f"  [{row['chunk_id']}] 엔티티 {len(ents)} · 관계 {len(rels)} · 정책 {len(pols)}"
        )
        for title, items, fmt in (
            ("엔티티", ents, _fmt_entity),
            ("관계", rels, _fmt_relation),
            ("정책", pols, _fmt_policy),
        ):
            if items:
                lines.append(f"   {title}:")
                for it in items:
                    lines += fmt(it, n)
        dropped = row.get("dropped") or []
        if dropped:
            lines.append(f"   검증 탈락 {len(dropped)}건:")
            for d in dropped:
                name = (d.get("item") or {}).get("canonical_name") or (d.get("item") or {}).get(
                    "name", ""
                )
                lines.append(
                    f"    - {d.get('kind')}#{d.get('index')} {name} → {d.get('reason')}: "
                    f"{short(d.get('detail', ''), n)}"
                )
    rejected = list(iter_doc_rows(base / "_rejected.jsonl", doc_id))
    for r in rejected:
        lines.append(f"  [거부] {r.get('chunk_id', '')}: {short(r, n)}")
    return lines


def section_normalize(out: Path, normalize_dir: str, doc_id: str, n: int) -> list[str]:
    base = out / normalize_dir
    lines = header(f"06_normalize  병합 후 ({normalize_dir})")

    def mine(occs: list[dict]) -> list[dict]:
        return [o for o in occs if o.get("doc_id") == doc_id]

    ent_path = base / "entities.jsonl"
    lines.append("  엔티티 (병합 후 이름 ← 이 문서에서 추출된 이름):")
    if not ent_path.exists():
        lines += missing(ent_path)
    found = 0
    for e in iter_jsonl(ent_path):
        occ = mine(e.get("occurrences") or [])
        if not occ:
            continue
        found += 1
        names = sorted({o.get("name", "") for o in occ} - {e["canonical_name"]})
        src = f" ← {', '.join(names)}" if names else ""
        flag = " [unresolved]" if e.get("unresolved") else ""
        total_docs = len({o.get("doc_id") for o in e.get("occurrences") or []})
        name = f"[{e['type']}] {e['canonical_name']}{src}{flag}"
        lines.append(f"    - {name}  (전체 {total_docs}개 문서에 등장)")
    if ent_path.exists() and not found:
        lines.append("    없음")

    pol_path = base / "policies_merged.jsonl"
    lines.append("  정책 (병합 후 이름 ← 이 문서에서 추출된 이름):")
    if not pol_path.exists():
        lines += missing(pol_path)
    found = 0
    for p in iter_jsonl(pol_path):
        occ = mine(p.get("occurrences") or [])
        if not occ:
            continue
        found += 1
        others = sorted({o.get("doc_id") for o in p.get("occurrences") or []} - {doc_id})
        lines.append(f"    - {p['canonical_name']}  (policy_id {p.get('policy_id')})")
        lines.append(
            f"        {p.get('user_group')} / {p.get('system_name')} / {p.get('permission')} "
            f"→ {p.get('effect')}"
        )
        for o in occ:
            lines.append(f"        ← {o.get('name')}  [{o.get('chunk_id')}]")
        if others:
            more = f" 외 {len(others) - 10}개" if len(others) > 10 else ""
            lines.append(f"        함께 병합된 문서: {', '.join(others[:10])}{more}")
    if pol_path.exists() and not found:
        lines.append("    없음")
    return lines


# ---------- 진입점 ----------


def trace(
    doc_id: str,
    out: Path = DEFAULT_OUT,
    extract_dir: str = "05_extract",
    normalize_dir: str = "06_normalize",
    max_chars: int = 200,
) -> tuple[list[str], bool]:
    """출력할 줄 목록과 01_load에서 문서를 찾았는지 여부."""
    lines, doc = section_load(out, doc_id, max_chars)
    lines += section_mask(out, doc_id, doc, max_chars)
    chunk_lines, _ = section_chunk(out, doc_id, max_chars)
    lines += chunk_lines
    lines += section_extract(out, extract_dir, doc_id, max_chars)
    lines += section_normalize(out, normalize_dir, doc_id, max_chars)
    return lines, doc is not None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="문서 1건의 단계별 적재 산출물 추적 (읽기 전용)")
    ap.add_argument("doc_id", help="예: SL-0001")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="ingest 산출물 루트")
    ap.add_argument("--extract-dir", default="05_extract", help="예: 05_extract_v3")
    ap.add_argument("--normalize-dir", default="06_normalize", help="예: 06_normalize_gold")
    ap.add_argument("--max-chars", type=int, default=200, help="긴 본문 표시 길이")
    args = ap.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔 한글 깨짐 방지
    lines, found = trace(
        args.doc_id, args.out, args.extract_dir, args.normalize_dir, args.max_chars
    )
    print("\n".join(lines))
    return 0 if found else 1


if __name__ == "__main__":
    sys.exit(main())
