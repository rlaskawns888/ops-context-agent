# ruff: noqa: E501
"""추출 프롬프트 버전 비교표 (v1·v2·v3·v3.1, 마크다운 출력). LLM 호출 없음.

eval_extraction의 함수를 그대로 써서 버전마다 같은 지표를 다시 계산하고, 아래를 더 센다.
- K001·K003 관련 문서 제외 행 (v1 프롬프트 예시 누수 대상)
- 문서 유형(guide/minutes/slack/ticket)별 정책 P/R, gold 개정 문서 / 비개정 문서별 정책 P/R
  (개정 예시가 비개정 문서에서 정책 과추출을 일으키는지 확인)
- SUPERSEDES 방향: gold와 같음 / 반대 / gold에 없음, 예측 valid_from 역전(source < target)
- evidence drop 사유별 건수 (diagnose_v2_regression.drop_subreason)
- 실행 비용·토큰 (05_extract*/summary*.json 합계)

실행 (레포 루트):
    uv run python eval/ingest/compare_v1_v2.py [--out 결과.md]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import eval_extraction as ev
from diagnose_v2_regression import CHUNKS, evidence_drops, load_chunk_text

VERSIONS: dict[str, Path] = {
    "v1": Path("data/ingest_out/05_extract_v1"),
    "v2": Path("data/ingest_out/05_extract_v2"),
    "v3": Path("data/ingest_out/05_extract_v3"),
    "v3.1": Path("data/ingest_out/05_extract"),
}
"""버전 → 추출 디렉터리 (4열 고정). 05_extract는 현재 버전(v3.1) 산출물이다.
버전을 올리면 이전 산출물을 05_extract_<버전>으로 옮기고 여기에 새 열을 추가한다."""
LEAK = {"K001", "K003"}
DOC_TYPES = {"GD": "guide", "MN": "minutes", "SL": "slack", "TK": "ticket"}


# ---------------------------------------------------------------------------
# 계산
# ---------------------------------------------------------------------------


def doc_type(doc_id: str) -> str:
    return DOC_TYPES.get(doc_id.split("-", 1)[0], "other")


def leak_docs(doc_gold_rows: Iterable[dict[str, Any]]) -> set[str]:
    """gold_ids 또는 related_gold_ids에 K001·K003이 있는 문서."""
    out = set()
    for row in doc_gold_rows:
        ids = set(row.get("gold_ids") or []) | set(row.get("related_gold_ids") or [])
        if ids & LEAK:
            out.add(row["doc_id"])
    return out


def is_revision_doc(golds: Iterable[dict[str, Any]]) -> bool:
    """gold 지식에 SUPERSEDES 관계가 있는 문서 = 정책 개정 문서."""
    return any(r["relation_type"] == "SUPERSEDES" for g in golds for r in g.get("relations") or [])


def policy_counts_by(
    results: Iterable[ev.DocResult], group: Callable[[str], str]
) -> dict[str, ev.Counts]:
    out: dict[str, ev.Counts] = defaultdict(ev.Counts)
    for r in results:
        out[group(r.doc_id)].add(r.policy_counts)
    return dict(out)


def supersedes_check(
    golds: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    world: ev.World,
    matcher: ev.EvidenceMatcher,
) -> Counter:
    """예측 SUPERSEDES 분류 (문서 1개).

    gold 비교는 evaluate_doc과 같은 매칭으로 끝점 이름을 gold로 바꾼 뒤 한다.
    - same: gold와 같은 방향 / reversed: gold와 반대 방향
    - unmatched_in_revision_doc: gold 개정 문서지만 gold 관계와 맞지 않음
    - in_non_revision_doc: gold에 SUPERSEDES가 없는 문서에서 나온 SUPERSEDES
    - date_inverted: (gold와 무관) 예측 source 정책 valid_from < target 정책 valid_from
    """
    gold = ev.build_doc_gold(world, golds)
    preds = ev.collect_pred_entities(world, chunks)
    mapping, _ = ev.match_entities(preds, gold, matcher)
    pred_pols, _ = ev.collect_pred_policies(world, chunks, mapping)
    assigned = ev.match_policies(pred_pols, gold.policies)
    ev.assign_policy_entities(mapping, pred_pols, assigned, gold)
    revision = any(k[2] == "SUPERSEDES" for k in gold.relations)

    out: Counter = Counter()
    seen: set[ev.RelKey] = set()
    for ch in chunks:
        res = ch["result"]
        vf = {ev.norm_name(p["name"]): ev._date_str(p.get("valid_from")) for p in res["policies"]}
        for r in res["relations"]:
            if r["relation_type"] != "SUPERSEDES":
                continue
            src, tgt = (
                vf.get(ev.norm_name(r["source_name"])),
                vf.get(ev.norm_name(r["target_name"])),
            )
            if src and tgt and src < tgt:
                out["date_inverted"] += 1
            key = (
                "Policy",
                ev.resolve(mapping, world, "Policy", r["source_name"]),
                "SUPERSEDES",
                "Policy",
                ev.resolve(mapping, world, "Policy", r["target_name"]),
            )
            if key in seen:
                continue
            seen.add(key)
            if key in gold.relations:
                out["same"] += 1
            elif (key[0], key[4], key[2], key[3], key[1]) in gold.relations:
                out["reversed"] += 1
            elif revision:
                out["unmatched_in_revision_doc"] += 1
            else:
                out["in_non_revision_doc"] += 1
    return out


def summarize_runs(extract_dir: Path) -> dict[str, Any]:
    """summary*.json을 합산한다 (재실행분 포함). drop 통계는 최종 summary.json 기준.

    최종 summary.json과 prompt_version이 다른 파일(이전 버전 실행 잔여물)은 합산하지 않는다.
    """
    final = json.loads((extract_dir / "summary.json").read_text(encoding="utf-8"))
    files = []
    for f in sorted(extract_dir.glob("summary*.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        if s.get("prompt_version") == final.get("prompt_version"):
            files.append((f, s))
    tokens: Counter = Counter()
    cost = 0.0
    calls = failed = 0
    for _, s in files:
        tokens.update(s.get("tokens") or {})
        cost += s.get("cost_usd") or 0.0
        calls += s["chunks"]["llm_calls"]
        failed += s["chunks"]["failed"]
    return {
        "runs": [f.name for f, _ in files],
        "model": final.get("model"),
        "llm_calls": calls,
        "failed_any_run": failed,
        "failed_final": final["chunks"]["failed"],
        "tokens": dict(tokens),
        "cost_usd": round(cost, 6),
        "dropped_total": final.get("dropped_total"),
        "dropped_by_reason": final.get("dropped_by_reason"),
        "policies": final.get("policies"),
        "relations_by_type": final.get("relations_by_type"),
    }


def evaluate_version(
    extract_dir: Path,
    doc_gold: dict[str, list[str]],
    excluded: set[str],
    golds: dict[str, dict[str, Any]],
    world: ev.World,
    matcher: ev.EvidenceMatcher,
    chunk_text: dict[str, str],
    tokenize: Any,
) -> dict[str, Any]:
    extractions = ev.load_extractions(extract_dir / "extractions.jsonl")
    report, results = ev.run(doc_gold, golds, extractions, world, matcher)
    report_x, _ = ev.run(
        {d: g for d, g in doc_gold.items() if d not in excluded}, golds, extractions, world, matcher
    )
    revision = {d: is_revision_doc(golds[g] for g in gids) for d, gids in doc_gold.items()}
    sup: Counter = Counter()
    for d, gids in sorted(doc_gold.items()):
        sup.update(
            supersedes_check([golds[g] for g in gids], extractions.get(d, []), world, matcher)
        )
    in_scope = {d: c for d, c in extractions.items() if d in doc_gold}
    drops = evidence_drops(in_scope, chunk_text, tokenize)
    return {
        "report": report,
        "report_excl": report_x,
        "policy_by_doc_type": policy_counts_by(results, doc_type),
        "policy_by_revision": policy_counts_by(
            results, lambda d: "개정 문서" if revision[d] else "비개정 문서"
        ),
        "supersedes": sup,
        "drops": Counter("+".join(x["subreason"]) for x in drops),
        "drops_solution": Counter("+".join(x["subreason"]) for x in drops if x["solution_related"]),
        "runs": summarize_runs(extract_dir),
    }


# ---------------------------------------------------------------------------
# 출력
# ---------------------------------------------------------------------------


def fmt_prf(c: dict[str, Any]) -> str:
    return f"{c['precision']:.3f} / {c['recall']:.3f} / {c['f1']:.3f}"


def fmt_counts(c: ev.Counts | None) -> str:
    if c is None:
        return "-"
    r = c.report()
    p = f"{r['precision']:.3f}" if c.tp + c.fp else "n/a"
    rc = f"{r['recall']:.3f}" if c.tp + c.fn else "n/a"
    return f"{p} / {rc} (tp{c.tp} fp{c.fp} fn{c.fn})"


def table(header: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return out


def render(res: dict[str, dict[str, Any]], excluded: set[str]) -> str:
    vs = list(res)
    last, prev = vs[-1], vs[-2]
    dlabel = f"ΔF1 ({last}−{prev})"
    lines = [f"제외 문서 {len(excluded)}개: {sorted(excluded)}", ""]

    def prf_rows(get: Callable[[dict[str, Any]], dict[str, Any]], label: str) -> list[Any]:
        vals = [get(res[v]) for v in vs]
        return [label, *(fmt_prf(x) for x in vals), f"{vals[-1]['f1'] - vals[-2]['f1']:+.3f}"]

    lines += [
        "### 전체 P / R / F1",
        *table(
            ["항목", *vs, dlabel],
            [
                *(
                    prf_rows(lambda r, k=k: r["report"][k]["overall"], k)
                    for k in ["entities", "relations"]
                ),
                prf_rows(lambda r: r["report"]["policies"], "policies"),
                ["**K001·K003 관련 문서 제외**", *[""] * (len(vs) + 1)],
                *(
                    prf_rows(lambda r, k=k: r["report_excl"][k]["overall"], f"{k} (제외)")
                    for k in ["entities", "relations"]
                ),
                prf_rows(lambda r: r["report_excl"]["policies"], "policies (제외)"),
            ],
        ),
        "",
    ]

    for k, title in [("entities", "엔티티 타입별"), ("relations", "관계 타입별")]:
        types = sorted({t for v in vs for t in res[v]["report"][k]["by_type"]})
        zero = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        lines += [
            f"### {title} P / R / F1",
            *table(
                ["타입", *vs, dlabel],
                [
                    prf_rows(lambda r, t=t, k=k, z=zero: r["report"][k]["by_type"].get(t, z), t)
                    for t in types
                ],
            ),
            "",
        ]

    def pol(r: dict[str, Any], key: str) -> Any:
        return r["policies"]["permission_resolution"].get(key, 0)

    def rate(x: dict[str, Any]) -> str:
        return f"{x['agree']}/{x['total']} ({x['rate']:.3f})" if x["total"] else "-"

    detail = [
        ("missing_governs", lambda r: pol(r, "missing_governs")),
        ("governs 해석", lambda r: pol(r, "governs")),
        ("valid_from 일치", lambda r: rate(r["policies"]["valid_from_agreement"])),
        ("knowledge_type 일치", lambda r: rate(r["knowledge_type_agreement"])),
    ]
    lines += [
        "### 정책 세부 / knowledge_type",
        *table(
            ["지표", *vs, *(f"{v} (제외)" for v in vs)],
            [
                [lbl, *(g(res[v]["report"]) for v in vs), *(g(res[v]["report_excl"]) for v in vs)]
                for lbl, g in detail
            ],
        ),
        "",
    ]

    for key, title in [
        ("policy_by_doc_type", "문서 유형별 정책 P / R"),
        ("policy_by_revision", "gold 개정 문서 / 비개정 문서별 정책 P / R"),
    ]:
        groups = sorted({g for v in vs for g in res[v][key]})
        lines += [
            f"### {title}",
            *table(
                ["그룹", *vs], [[g, *(fmt_counts(res[v][key].get(g)) for v in vs)] for g in groups]
            ),
            "",
        ]

    sup_keys = [
        "same",
        "reversed",
        "unmatched_in_revision_doc",
        "in_non_revision_doc",
        "date_inverted",
    ]
    lines += [
        "### SUPERSEDES 방향 (예측 관계, 문서 내 중복 제거; date_inverted는 청크 단위)",
        *table(
            ["분류", *vs], [[k, *(res[v]["supersedes"].get(k, 0) for v in vs)] for k in sup_keys]
        ),
        "",
    ]

    for key, title in [
        ("drops", "evidence drop 사유별 (evidence_not_in_chunk)"),
        ("drops_solution", "그중 Solution 관련"),
    ]:
        reasons = sorted({x for v in vs for x in res[v][key]})
        lines += [
            f"### {title}",
            *table(
                ["사유", *vs],
                [
                    *([x, *(res[v][key].get(x, 0) for v in vs)] for x in reasons),
                    ["합계", *(sum(res[v][key].values()) for v in vs)],
                ],
            ),
            "",
        ]

    scen = sorted({s for v in vs for s in res[v]["report"]["recall_by_scenario"]})

    def sc(r: dict[str, Any], s: str) -> str:
        a = r["report"]["recall_by_scenario"].get(s, {}).get("all")
        return f"{a['tp']}/{a['total']} ({a['recall']:.3f})" if a else "-"

    lines += [
        "### scenario_type별 재현율 (all = 엔티티+관계+정책)",
        *table(["scenario", *vs], [[s, *(sc(res[v], s) for v in vs)] for s in scen]),
        "",
    ]

    lines += [
        "### 비용·토큰",
        *table(
            ["", *vs],
            [
                ["실행 파일", *(", ".join(res[v]["runs"]["runs"]) for v in vs)],
                ["model", *(res[v]["runs"]["model"] for v in vs)],
                ["LLM 호출 (합계)", *(res[v]["runs"]["llm_calls"] for v in vs)],
                [
                    "실패 (전 실행 합 / 최종)",
                    *(
                        f"{res[v]['runs']['failed_any_run']} / {res[v]['runs']['failed_final']}"
                        for v in vs
                    ),
                ],
                ["tokens", *(json.dumps(res[v]["runs"]["tokens"]) for v in vs)],
                ["cost_usd (합계)", *(res[v]["runs"]["cost_usd"] for v in vs)],
                [
                    "dropped (최종)",
                    *(
                        f"{res[v]['runs']['dropped_total']} {json.dumps(res[v]['runs']['dropped_by_reason'], ensure_ascii=False)}"
                        for v in vs
                    ),
                ],
                ["policies 수", *(res[v]["runs"]["policies"] for v in vs)],
            ],
        ),
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="마크다운 저장 경로 (없으면 출력만)")
    args = parser.parse_args(argv)

    rows = [
        json.loads(x) for x in ev.DOC_GOLD.read_text(encoding="utf-8").splitlines() if x.strip()
    ]
    excluded = leak_docs(rows)
    doc_gold = ev.load_doc_gold(ev.DOC_GOLD)
    golds = ev.load_golds(ev.GOLD_DIR)
    world = ev.World.load(ev.WORLD)
    tokenize = ev.kiwi_tokenizer()
    matcher = ev.EvidenceMatcher(tokenize)
    chunk_text = load_chunk_text(CHUNKS)
    res = {
        v: evaluate_version(d, doc_gold, excluded, golds, world, matcher, chunk_text, tokenize)
        for v, d in VERSIONS.items()
    }
    md = render(res, excluded)
    if args.out:
        args.out.write_text(md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    # Windows 콘솔(cp949)에서 한글 출력 시 UnicodeEncodeError 방지
    sys.stdout.reconfigure(encoding="utf-8")
    main()
