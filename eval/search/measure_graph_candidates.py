"""그래프 후보 측정 — 질문 엔티티 링크 → Neo4j 홉별 문서 집합에 정답이 들어 있는지 (LLM 호출 없음).

실행 (레포 루트, Neo4j·Postgres 필요. 질문 임베딩은 캐시만 사용):
    uv run python eval/search/measure_graph_candidates.py [--overwrite]

측정
- 정답 있는 문항: 링크된 엔티티, hop별 문서 수(그 홉만 / 누적), hop별 엄격·넓은 정답 포함 여부,
  하이브리드 top40(청크 순위 40 이내, hybrid_rrf 설정 그대로)에 없던 엄격 정답을 그래프가 가져오는지
- no_answer 문항: 링크 결과만 기록 (엔티티 1개 이상이면 오링크)
- 하이브리드 정합성: 엄격 상위 5개 적중 문항이 기존 결과(REFERENCE_PATH)와 같아야 한다
- 특별 확인: Q021의 E-101 링크·GD-008 포함, GD-008 본문의 오류 코드, 그래프의 GD-008 추출 노드

문서 순서·결합·순위는 다루지 않는다 (집합만).
출력: eval/results/graph_candidates_v1.json, .md (있으면 --overwrite 없이는 중단)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent_api.search.entity_link import EntityLinker, LinkedEntities, find_error_codes
from agent_api.search.graph_search import HOPS, GraphCandidates, GraphSearcher
from measure_candidate_ceiling import REFERENCE_PATH, check_reference, first_gold_rank
from retriever import Hit, get_retriever, validate_hits
from run_search_eval import (
    CRITERIA,
    DATASET_PATH,
    RESULTS_DIR,
    load_dataset,
    percentile,
    sha256_file,
)

WORLD_PATH = Path("data/world/world.yaml")
INGEST_OUT = Path("data/ingest_out")
OUT_STEM = "graph_candidates_v1"
HYBRID_RETRIEVER = "hybrid_rrf"
HYBRID_TOP = 40
GROUPS = ("gold_type", "qtype")
LABELS = {"strict": "엄격", "wide": "넓은"}
SPECIAL_QID = "Q021"
SPECIAL_DOC = "GD-008"
SPECIAL_CODE = "E-101"
SYMPTOM_QIDS = ("Q064",)

# 진단용 (읽기 전용): 문서에서 추출된 노드, 특정 코드의 Error 노드, Error.code 채움 현황
DOC_EXTRACTED_NODES_QUERY = """
MATCH (n)-[x:EXTRACTED_FROM]->(src:Source {source_id: $doc_id})
RETURN labels(n)[0] AS label, coalesce(n.canonical_name, n.policy_id) AS name,
       n.code AS code, x.chunk_id AS chunk_id
ORDER BY label, name, chunk_id
"""
CODE_ERROR_NODES_QUERY = """
MATCH (e:Error {code: $code})
OPTIONAL MATCH (e)-[:EXTRACTED_FROM]->(src:Source)
RETURN e.canonical_name AS error, e.origin AS origin,
       [s IN collect(DISTINCT src.source_id) WHERE s IS NOT NULL] AS sources
ORDER BY error
"""
ERROR_CODE_STATS_QUERY = """
MATCH (e:Error {origin: $origin})
RETURN count(e) AS errors, sum(CASE WHEN e.code IS NULL THEN 1 ELSE 0 END) AS errors_without_code
"""


# ---------------------------------------------------------------------------
# 문항별 기록 (DB 없이)
# ---------------------------------------------------------------------------


def link_summary(linked: LinkedEntities) -> dict[str, Any]:
    return {
        **linked.to_dict(),
        "linked": not linked.is_empty,
        "short_matches": sorted({s.name for s in linked.matched_spans if s.short}),
    }


def gold_in(docs: frozenset[str] | set[str], gold: list[str]) -> list[str]:
    return sorted(set(gold) & set(docs))


def question_record(
    row: dict[str, Any],
    linked: LinkedEntities,
    cand: GraphCandidates,
    hybrid_docs: set[str],
    hybrid_first_strict_rank: int | None,
) -> dict[str, Any]:
    golds = {c: row[field] for c, field in CRITERIA.items()}
    hops: dict[str, Any] = {}
    for h in HOPS:
        only, upto = cand.hop(h), cand.upto(h)
        hops[str(h)] = {
            "n_docs": len(only),
            "n_docs_upto": len(upto),
            **{f"{c}_docs": gold_in(only, g) for c, g in golds.items()},
            **{f"{c}_docs_upto": gold_in(upto, g) for c, g in golds.items()},
        }
    graph_all = cand.upto(max(HOPS))
    strict = golds["strict"]
    graph_strict = gold_in(graph_all, strict)
    hybrid_strict = gold_in(hybrid_docs, strict)
    new_strict = sorted(set(graph_strict) - set(hybrid_strict))
    return {
        "qid": row["qid"],
        "qtype": row["qtype"],
        "variant_style": row.get("variant_style"),
        "gold_type": row["gold_type"],
        "question": row["question"],
        "answer_doc_ids_strict": strict,
        "link": link_summary(linked),
        "graph": {
            "mode": cand.mode,
            "errors": cand.errors,
            "hop_systems": {str(h): s for h, s in sorted(cand.hop_systems.items())},
            "hops_docs": {str(h): sorted(cand.hop(h)) for h in HOPS},
        },
        "hops": hops,
        "graph_strict_docs": graph_strict,
        "graph_wide_docs": gold_in(graph_all, golds["wide"]),
        "hybrid40": {
            "n_docs": len(hybrid_docs),
            "first_strict_rank": hybrid_first_strict_rank,
            "strict_docs": hybrid_strict,
            "wide_docs": gold_in(hybrid_docs, golds["wide"]),
        },
        "new_strict_docs": new_strict,  # 하이브리드 top40에 없고 그래프에만 있는 엄격 정답
        "union_strict_docs": sorted(set(graph_strict) | set(hybrid_strict)),
        "union_wide_docs": sorted(
            set(gold_in(graph_all, golds["wide"])) | set(gold_in(hybrid_docs, golds["wide"]))
        ),
    }


def no_answer_record(row: dict[str, Any], linked: LinkedEntities) -> dict[str, Any]:
    return {
        "qid": row["qid"],
        "qtype": row["qtype"],
        "question": row["question"],
        "link": link_summary(linked),
    }


# ---------------------------------------------------------------------------
# 집계
# ---------------------------------------------------------------------------


def rate(count: int, n: int) -> dict[str, Any]:
    return {"count": count, "n": n, "rate": round(count / n, 4) if n else None}


def distribution(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "min": None, "median": None, "p95": None, "max": None}
    return {
        "n": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "p95": percentile(values, 95),
        "max": max(values),
    }


def ceilings(records: list[dict[str, Any]]) -> dict[str, Any]:
    """기준별: hop별(그 홉만 / 누적) ceiling, 그래프 단독, 하이브리드 top40, 합집합."""
    n = len(records)
    out: dict[str, Any] = {"n": n}
    for c in CRITERIA:
        out[c] = {
            "hop": {
                str(h): rate(sum(bool(r["hops"][str(h)][f"{c}_docs"]) for r in records), n)
                for h in HOPS
            },
            "hop_upto": {
                str(h): rate(sum(bool(r["hops"][str(h)][f"{c}_docs_upto"]) for r in records), n)
                for h in HOPS
            },
            "graph": rate(sum(bool(r[f"graph_{c}_docs"]) for r in records), n),
            "hybrid40": rate(sum(bool(r["hybrid40"][f"{c}_docs"]) for r in records), n),
            "union": rate(sum(bool(r[f"union_{c}_docs"]) for r in records), n),
        }
    return out


def link_rate(records: list[dict[str, Any]]) -> dict[str, Any]:
    return rate(sum(r["link"]["linked"] for r in records), len(records))


def summarize(records: list[dict[str, Any]], no_answer: list[dict[str, Any]]) -> dict[str, Any]:
    linked = [r for r in records if r["graph"]["mode"] != "none"]
    by_mode = {
        m: sum(r["graph"]["mode"] == m for r in records) for m in ("error", "system", "none")
    }
    summary: dict[str, Any] = {
        "n_answerable": len(records),
        "link": {
            "all": link_rate(records),
            "with_error_code": rate(
                sum(bool(r["link"]["error_codes"]) for r in records), len(records)
            ),
            "graph_mode": by_mode,
            "with_short_match": sum(bool(r["link"]["short_matches"]) for r in records),
            **{
                key: {
                    name: link_rate([r for r in records if r[key] == name])
                    for name in sorted({r[key] for r in records})
                }
                for key in GROUPS
            },
        },
        "no_answer": {
            "n": len(no_answer),
            "mislinked": sum(r["link"]["linked"] for r in no_answer),
            "mislinked_qids": [r["qid"] for r in no_answer if r["link"]["linked"]],
        },
        "ceiling": {
            "all": ceilings(records),
            **{
                key: {
                    name: ceilings([r for r in records if r[key] == name])
                    for name in sorted({r[key] for r in records})
                }
                for key in GROUPS
            },
        },
        # 문서 수 분포는 그래프 조회를 한 문항(mode != none)만
        "doc_count": {
            "n_questions": len(linked),
            "hop": {
                str(h): distribution([r["hops"][str(h)]["n_docs"] for r in linked]) for h in HOPS
            },
            "hop_upto": {
                str(h): distribution([r["hops"][str(h)]["n_docs_upto"] for r in linked])
                for h in HOPS
            },
        },
        "new_strict": [
            {
                "qid": r["qid"],
                "gold_type": r["gold_type"],
                "new_strict_docs": r["new_strict_docs"],
                "hybrid40_had_strict": bool(r["hybrid40"]["strict_docs"]),
                "first_hop": min(
                    (
                        h
                        for h in HOPS
                        if set(r["new_strict_docs"]) & set(r["hops"][str(h)]["strict_docs"])
                    ),
                    default=None,
                ),
            }
            for r in records
            if r["new_strict_docs"]
        ],
    }
    return summary


# ---------------------------------------------------------------------------
# 특별 확인: 문서 본문 (trace_doc 방식으로 01_load·03_chunk 산출물을 읽기만)
# ---------------------------------------------------------------------------


def _doc_rows(path: Path, doc_id: str) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            if doc_id in line:
                row = json.loads(line)
                if row.get("doc_id") == doc_id:
                    yield row


def _strings(obj: Any) -> Iterator[str]:
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)
    elif isinstance(obj, str):
        yield obj


def doc_text_check(out: Path, doc_id: str, code: str) -> dict[str, Any]:
    """원문(01_load)·청크(03_chunk)에 코드가 문자 그대로 / 정규화 후 있는지."""
    load_path = out / "01_load" / "documents.jsonl"
    chunk_path = out / "03_chunk" / "chunks.jsonl"
    doc = next(_doc_rows(load_path, doc_id), None)
    raw_text = "\n".join(_strings(doc["raw"])) if doc else ""
    chunks = sorted(_doc_rows(chunk_path, doc_id), key=lambda c: c.get("seq", 0))

    def codes(text: str) -> list[str]:
        return sorted({s.canonical for s in find_error_codes(text)})

    return {
        "doc_id": doc_id,
        "code": code,
        "load_path": load_path.as_posix(),
        "found_in_load": doc is not None,
        "title": doc.get("title") if doc else None,
        "raw_literal": code in raw_text,
        "raw_codes": codes(raw_text),
        "chunks": [
            {
                "chunk_id": c["chunk_id"],
                "literal": code in c["text"],
                "codes": codes(c["text"]),
            }
            for c in chunks
        ],
    }


def special_checks(
    records: list[dict[str, Any]],
    no_answer: list[dict[str, Any]],
    driver: Any,
    out: Path,
) -> dict[str, Any]:
    by_qid = {r["qid"]: r for r in [*records, *no_answer]}
    q = by_qid.get(SPECIAL_QID)
    q021: dict[str, Any] = {"qid": SPECIAL_QID, "found": q is not None}
    if q is not None:
        q021 |= {
            "question": q["question"],
            "linked_error_codes": q["link"]["error_codes"],
            "code_linked": SPECIAL_CODE in q["link"]["error_codes"],
            "graph_mode": q["graph"]["mode"],
            "graph_errors": q["graph"]["errors"],
            "doc_in_hops": [h for h in HOPS if SPECIAL_DOC in q["graph"]["hops_docs"][str(h)]],
            "hybrid40_strict_docs": q["hybrid40"]["strict_docs"],
            "hybrid40_first_strict_rank": q["hybrid40"]["first_strict_rank"],
        }
    records_doc, _, _ = driver.execute_query(DOC_EXTRACTED_NODES_QUERY, {"doc_id": SPECIAL_DOC})
    records_code, _, _ = driver.execute_query(CODE_ERROR_NODES_QUERY, {"code": SPECIAL_CODE})
    doc_nodes = [dict(r) for r in records_doc]
    code_nodes = [dict(r) for r in records_code]
    return {
        SPECIAL_QID: q021,
        "doc_text": doc_text_check(out, SPECIAL_DOC, SPECIAL_CODE),
        "graph_doc_nodes": doc_nodes,
        "graph_code_nodes": code_nodes,
        "graph_edge_exists": any(
            n["label"] == "Error" and n["code"] == SPECIAL_CODE for n in doc_nodes
        ),
        "symptom": [
            {
                "qid": qid,
                "question": by_qid[qid]["question"],
                "link": by_qid[qid]["link"],
                "graph_mode": by_qid[qid].get("graph", {}).get("mode"),
            }
            for qid in SYMPTOM_QIDS
            if qid in by_qid
        ],
    }


# ---------------------------------------------------------------------------
# 출력
# ---------------------------------------------------------------------------


def _pct(r: dict[str, Any]) -> str:
    return "-" if r["rate"] is None else f"{r['rate']:.4f} ({r['count']}/{r['n']})"


def render(summary: dict[str, Any], special: dict[str, Any]) -> str:
    link = summary["link"]
    lines = ["# 그래프 후보 측정 (graph_candidates_v1)", "", "## 링크", ""]
    lines += [
        f"- 링크 성공(엔티티 1개 이상): {_pct(link['all'])}",
        f"- 오류 코드 링크: {_pct(link['with_error_code'])}",
        f"- 그래프 조회 모드: {link['graph_mode']}",
        f"- 짧은 이름(2글자 이하) 매칭 포함 문항: {link['with_short_match']}",
        f"- no_answer 오링크: {summary['no_answer']['mislinked']}/{summary['no_answer']['n']} "
        f"{summary['no_answer']['mislinked_qids']}",
        "",
    ]
    for key in GROUPS:
        lines += [f"| {key} | 링크 성공 |", "|---|---|"]
        lines += [f"| {name} | {_pct(r)} |" for name, r in link[key].items()]
        lines.append("")

    c_all = summary["ceiling"]["all"]
    lines += ["## hop별 ceiling (정답 있는 문항)", ""]
    lines += [
        "| hop | 엄격 (그 홉만) | 엄격 (누적) | 넓은 (그 홉만) | 넓은 (누적) |",
        "|---|---|---|---|---|",
    ]
    for h in map(str, HOPS):
        lines.append(
            f"| {h} | {_pct(c_all['strict']['hop'][h])} | {_pct(c_all['strict']['hop_upto'][h])} "
            f"| {_pct(c_all['wide']['hop'][h])} | {_pct(c_all['wide']['hop_upto'][h])} |"
        )
    lines += ["", "| 후보 | 엄격 | 넓은 |", "|---|---|---|"]
    for name, label in (
        ("graph", "그래프 단독 (hop≤2)"),
        ("hybrid40", "하이브리드 top40"),
        ("union", "하이브리드 top40 ∪ 그래프"),
    ):
        lines.append(f"| {label} | {_pct(c_all['strict'][name])} | {_pct(c_all['wide'][name])} |")

    for key in GROUPS:
        lines += ["", f"### {key}별 엄격 ceiling", ""]
        lines += [
            f"| {key} | n | hop≤0 | hop≤1 | hop≤2 | 하이브리드 top40 | 합집합 |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, c in summary["ceiling"][key].items():
            s = c["strict"]
            lines.append(
                f"| {name} | {c['n']} | {_pct(s['hop_upto']['0'])} | {_pct(s['hop_upto']['1'])} "
                f"| {_pct(s['hop_upto']['2'])} | {_pct(s['hybrid40'])} | {_pct(s['union'])} |"
            )

    dc = summary["doc_count"]
    lines += ["", f"## 문서 수 분포 (그래프 조회 문항 {dc['n_questions']}건)", ""]
    lines += ["| hop | 구분 | min | median | p95 | max |", "|---|---|---|---|---|---|"]
    for h in map(str, HOPS):
        for kind, label in (("hop", "그 홉만"), ("hop_upto", "누적")):
            d = dc[kind][h]
            lines.append(
                f"| {h} | {label} | {d['min']} | {d['median']} | {d['p95']} | {d['max']} |"
            )

    new = summary["new_strict"]
    lines += ["", f"## 하이브리드 top40에 없던 엄격 정답을 그래프가 가져온 문항 ({len(new)}건)", ""]
    lines += [
        "| qid | gold_type | 새 엄격 정답 | 처음 나온 hop | 하이브리드 top40에 엄격 정답 있었음 |",
        "|---|---|---|---|---|",
    ]
    for r in new:
        lines.append(
            f"| {r['qid']} | {r['gold_type']} | {', '.join(r['new_strict_docs'])} "
            f"| {r['first_hop']} | {'예' if r['hybrid40_had_strict'] else '아니오'} |"
        )

    q = special[SPECIAL_QID]
    dt = special["doc_text"]
    lines += ["", "## 특별 확인", "", f"### {SPECIAL_QID}", ""]
    if q["found"]:
        lines += [
            f"- 질문: {q['question']}",
            f"- 링크된 오류 코드: {q['linked_error_codes']} "
            f"({SPECIAL_CODE} 링크: {q['code_linked']})",
            f"- 그래프 모드: {q['graph_mode']}, 찾은 Error: {q['graph_errors']}",
            f"- {SPECIAL_DOC}가 나온 hop: {q['doc_in_hops'] or '없음'}",
            f"- 하이브리드 top40 엄격 정답: {q['hybrid40_strict_docs']} "
            f"(first_strict_rank {q['hybrid40_first_strict_rank']})",
        ]
    lines += [
        "",
        f"### {SPECIAL_DOC} 본문·그래프",
        "",
        f"- 01_load 원문: 찾음={dt['found_in_load']}, 제목={dt['title']}, "
        f"'{SPECIAL_CODE}' 문자 그대로={dt['raw_literal']}, 정규화 코드={dt['raw_codes']}",
    ]
    lines += [
        f"- 청크 {c['chunk_id']}: 문자 그대로={c['literal']}, 정규화 코드={c['codes']}"
        for c in dt["chunks"]
    ]
    lines += [
        f"- 그래프 {SPECIAL_CODE} -EXTRACTED_FROM-> {SPECIAL_DOC}: {special['graph_edge_exists']}",
        f"- 그래프에서 {SPECIAL_DOC}로부터 추출된 노드:",
    ]
    lines += [
        f"  - [{n['label']}] {n['name']} (code={n['code']}, chunk={n['chunk_id']})"
        for n in special["graph_doc_nodes"]
    ] or ["  - 없음"]
    lines.append(f"- 그래프의 code={SPECIAL_CODE} Error 노드:")
    lines += [
        f"  - {n['error']} (origin={n['origin']}) 출처: {', '.join(n['sources']) or '없음'}"
        for n in special["graph_code_nodes"]
    ] or ["  - 없음"]
    lines += ["", "### 오류 코드 없는 symptom 문항 (링크 결과만)", ""]
    for s in special["symptom"]:
        lk = s["link"]
        lines.append(
            f"- {s['qid']}: 코드={lk['error_codes']}, 시스템={lk['systems']}, "
            f"짧은 매칭={lk['short_matches']}, 그래프 모드={s['graph_mode']}"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------


def hybrid_docs(hits: list[Hit]) -> set[str]:
    return {h.doc_id for h in hits}


def measure(
    rows: list[dict[str, Any]],
    linker: EntityLinker,
    searcher: GraphSearcher,
    retrieve: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """retrieve(question) → 하이브리드 상위 HYBRID_TOP개 Hit."""
    records, no_answer = [], []
    for row in rows:
        linked = linker.link(row["question"])
        if row["qtype"] == "no_answer":
            no_answer.append(no_answer_record(row, linked))
            continue
        cand = searcher.candidates(linked)
        hits = retrieve(row["question"])
        records.append(
            question_record(
                row,
                linked,
                cand,
                hybrid_docs(hits),
                first_gold_rank(hits, row["answer_doc_ids_strict"]),
            )
        )
    return records, no_answer


def _run(args: argparse.Namespace, driver: Any, retriever: Any) -> int:
    rows = load_dataset(DATASET_PATH)
    answerable = [r for r in rows if r["qtype"] != "no_answer"]
    misses = retriever.planned_embed_calls([r["question"] for r in answerable])
    print(f"질문 {len(rows)}건 (정답 있음 {len(answerable)}), 임베딩 캐시 미스 {misses}건")
    if misses:
        print("캐시에 없는 질문이 있어 중단 (API 호출 안 함)", file=sys.stderr)
        return 2

    def retrieve(question: str) -> list[Hit]:
        hits = retriever.retrieve(question, HYBRID_TOP)
        validate_hits(hits, HYBRID_TOP)
        return hits

    linker = EntityLinker.from_path(args.world)
    searcher = GraphSearcher(driver)
    records, no_answer = measure(rows, linker, searcher, retrieve)

    dataset_sha256 = sha256_file(DATASET_PATH)
    try:
        reference = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
        check_reference(
            [
                {"qid": r["qid"], "first_strict_rank": r["hybrid40"]["first_strict_rank"]}
                for r in records
            ],
            dataset_sha256,
            reference,
        )
    except (OSError, ValueError) as e:
        print(f"오류: {e}", file=sys.stderr)
        return 3

    special = special_checks(records, no_answer, driver, args.ingest_out)
    stats, _, _ = driver.execute_query(ERROR_CODE_STATS_QUERY, {"origin": "extracted"})

    summary = summarize(records, no_answer)
    output = {
        "config": {
            "dataset": DATASET_PATH.as_posix(),
            "dataset_sha256": dataset_sha256,
            "world": Path(args.world).as_posix(),
            "world_sha256": sha256_file(Path(args.world)),
            "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "hops": list(HOPS),
            "hybrid": {
                "retriever": retriever.name,
                "retriever_config": retriever.config(),
                "top_chunks": HYBRID_TOP,
                "reference": REFERENCE_PATH.as_posix(),
            },
            "graph_error_code_stats": dict(stats[0]) if stats else None,
            "doc_count_scope": "그래프 조회 문항(mode != none)만",
        },
        "summary": summary,
        "special": special,
        "per_question": records,
        "no_answer": no_answer,
    }
    markdown = render(summary, special)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{OUT_STEM}.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    (out_dir / f"{OUT_STEM}.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--world", type=Path, default=WORLD_PATH)
    p.add_argument("--ingest-out", type=Path, default=INGEST_OUT, help="GD-008 본문 확인용")
    p.add_argument("--overwrite", action="store_true", help="기존 결과 파일 덮어쓰기 허용")
    args = p.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    existing = [
        path for ext in ("json", "md") if (path := args.out_dir / f"{OUT_STEM}.{ext}").exists()
    ]
    if existing and not args.overwrite:
        print(f"결과 파일이 이미 있음: {existing[0]} (덮어쓰려면 --overwrite)", file=sys.stderr)
        return 1

    from common.graphdb import Neo4jConnectionError, connect_neo4j

    try:
        driver = connect_neo4j()
    except Neo4jConnectionError as e:
        print(f"오류: {e}", file=sys.stderr)
        return 2
    try:
        retriever = get_retriever(HYBRID_RETRIEVER)
    except (KeyError, RuntimeError) as e:
        driver.close()
        print(f"오류: {e.args[0]}", file=sys.stderr)
        return 2
    try:
        return _run(args, driver, retriever)
    finally:
        retriever.close()
        driver.close()


if __name__ == "__main__":
    sys.exit(main())
