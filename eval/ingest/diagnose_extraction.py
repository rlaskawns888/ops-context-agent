"""지식 추출 진단 리포트 — eval_extraction 결과의 원인 분석용 추가 출력.

실행 (레포 루트, eval_extraction.py 실행 후):
    uv run python eval/ingest/diagnose_extraction.py

지표 계산 규칙은 eval_extraction과 같다. 이 스크립트는 eval_extraction의 매칭 함수를 그대로
호출해 문서별 내부 상태(예측 엔티티의 청크, 매칭 결과)를 다시 만들고, evaluate_doc이 낸 관계 FN
수와 같은지 확인한 뒤 진단만 덧붙인다. 지표 값은 바꾸지 않는다.

출력: eval/results/extraction_<버전>_diagnosis.json
1. 관계 FN: 분할 문서(청크 2개 이상) / 비분할 문서별 원인 집계.
   분할 문서 FN의 양 끝 엔티티 위치 (둘 다 추출 + 같은 청크 있음 / 둘 다 추출 + 서로 다른 청크뿐
   / 한쪽 이상 미추출)
2. scenario_type별 분할 문서 비율 (gold 지식 하나라도 해당 scenario면 그 scenario 문서로 센다)
3. SUPERSEDES FP·FN 샘플 각 5개 (예측 정책 2개, 정답 정책 2개, 근거 문장)
4. official_procedure 문서의 엔티티 FN 샘플 5개 (청크 원문 일부 포함)
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval_extraction import (
    DOC_GOLD,
    EXTRACT_DIR,
    GOLD_DIR,
    RESULTS_DIR,
    SEED,
    WORLD,
    DocGold,
    EvidenceMatcher,
    Key,
    PredEntity,
    RelKey,
    World,
    _date_str,
    _rel_str,
    assign_policy_entities,
    build_doc_gold,
    classify_relation_fn,
    collect_pred_entities,
    collect_pred_policies,
    evaluate_doc,
    governed_permissions,
    kiwi_tokenizer,
    load_doc_gold,
    load_extractions,
    load_golds,
    match_entities,
    match_policies,
    norm_name,
    norm_text,
    resolve,
)

CHUNKS = Path("data/ingest_out/03_chunk/chunks.jsonl")
SAMPLE_SIZE = 5
SNIPPET_RADIUS = 150

# ---------------------------------------------------------------------------
# 문서 내부 상태 (evaluate_doc과 같은 순서로 같은 함수를 호출)
# ---------------------------------------------------------------------------


@dataclass
class DocState:
    gold: DocGold
    preds: dict[Key, PredEntity]
    mapping: dict[Key, Key | None]
    pred_rels: dict[RelKey, str]
    matched_gold: set[Key]


def doc_state(
    golds: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    world: World,
    matcher: EvidenceMatcher,
) -> DocState:
    gold = build_doc_gold(world, golds)
    preds = collect_pred_entities(world, chunks)
    mapping, _ = match_entities(preds, gold, matcher)
    pred_pols, _ = collect_pred_policies(world, chunks, mapping)
    assigned = match_policies(pred_pols, gold.policies)
    assign_policy_entities(mapping, pred_pols, assigned, gold)
    pred_rels: dict[RelKey, str] = {}
    for ch in chunks:
        for r in ch["result"]["relations"]:
            key = (
                r["source_type"],
                resolve(mapping, world, r["source_type"], r["source_name"]),
                r["relation_type"],
                r["target_type"],
                resolve(mapping, world, r["target_type"], r["target_name"]),
            )
            pred_rels.setdefault(key, r["evidence"])
    return DocState(gold, preds, mapping, pred_rels, {g for g in mapping.values() if g})


def gold_entity_chunks(state: DocState) -> dict[Key, set[str]]:
    """gold 엔티티 키 → 그 엔티티로 매칭된 예측 엔티티가 나온 청크들."""
    out: dict[Key, set[str]] = defaultdict(set)
    for pkey, gkey in state.mapping.items():
        if gkey is not None:
            out[gkey] |= state.preds[pkey].chunk_ids
    return out


# ---------------------------------------------------------------------------
# 1. 관계 FN 분할 여부별 집계
# ---------------------------------------------------------------------------

BOTH_SAME_CHUNK = "both_extracted_shared_chunk"
BOTH_DIFF_CHUNKS = "both_extracted_different_chunks_only"
ENDPOINT_MISSING = "endpoint_not_extracted"


def endpoint_location(fn_key: RelKey, ent_chunks: dict[Key, set[str]]) -> str:
    src = ent_chunks.get((fn_key[0], fn_key[1]), set())
    tgt = ent_chunks.get((fn_key[3], fn_key[4]), set())
    if not src or not tgt:
        return ENDPOINT_MISSING
    return BOTH_SAME_CHUNK if src & tgt else BOTH_DIFF_CHUNKS


def relation_fn_rows(doc_id: str, state: DocState, n_chunks: int) -> list[dict[str, Any]]:
    fp_keys = [k for k in state.pred_rels if k not in state.gold.relations]
    ent_chunks = gold_entity_chunks(state)
    rows = []
    for k in state.gold.relations:
        if k in state.pred_rels:
            continue
        rows.append(
            {
                "doc_id": doc_id,
                "split": n_chunks >= 2,
                "relation_type": k[2],
                "cause": classify_relation_fn(k, fp_keys, state.matched_gold),
                "location": endpoint_location(k, ent_chunks),
                "gold": _rel_str(k),
            }
        )
    return rows


def summarize_relation_fn(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def group(split: bool) -> dict[str, Any]:
        sel = [r for r in rows if r["split"] == split]
        out: dict[str, Any] = {
            "fn": len(sel),
            "docs": len({r["doc_id"] for r in sel}),
            "by_cause": dict(Counter(r["cause"] for r in sel).most_common()),
            "by_relation_type": dict(Counter(r["relation_type"] for r in sel).most_common()),
        }
        if split:
            loc = Counter(r["location"] for r in sel)
            out["endpoint_location"] = {
                k: loc[k] for k in (BOTH_SAME_CHUNK, BOTH_DIFF_CHUNKS, ENDPOINT_MISSING)
            }
            out["different_chunks_by_cause"] = dict(
                Counter(r["cause"] for r in sel if r["location"] == BOTH_DIFF_CHUNKS).most_common()
            )
            out["different_chunks_items"] = [
                {k: r[k] for k in ("doc_id", "cause", "gold")}
                for r in sel
                if r["location"] == BOTH_DIFF_CHUNKS
            ]
        return out

    return {"total": len(rows), "split_docs": group(True), "unsplit_docs": group(False)}


# ---------------------------------------------------------------------------
# 2. scenario_type별 분할 문서 비율
# ---------------------------------------------------------------------------


def split_ratio_by_scenario(
    doc_gold: dict[str, list[str]], scenario_of: dict[str, str], n_chunks: dict[str, int]
) -> dict[str, Any]:
    docs: dict[str, set[str]] = defaultdict(set)
    for doc_id, gids in doc_gold.items():
        for gid in gids:
            docs[scenario_of.get(gid, "unknown")].add(doc_id)
    out = {}
    for st, ds in sorted(docs.items()):
        split = sum(n_chunks.get(d, 0) >= 2 for d in ds)
        out[st] = {
            "docs": len(ds),
            "split_docs": split,
            "ratio": round(split / len(ds), 4),
            "chunk_count_hist": dict(sorted(Counter(n_chunks.get(d, 0) for d in ds).items())),
        }
    return out


# ---------------------------------------------------------------------------
# 3. SUPERSEDES 샘플
# ---------------------------------------------------------------------------


def pred_policy_info(chunks: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    """예측 정책 이름(원문)과 같은 이름의 예측 정책들. Permission은 같은 청크 GOVERNS."""
    out = []
    for ch in chunks:
        res = ch["result"]
        for p in res["policies"]:
            if norm_name(p["name"]) != norm_name(name):
                continue
            out.append(
                {
                    "chunk_id": ch["chunk_id"],
                    "name": p["name"],
                    "subject_group": p["subject_group"],
                    "permission": governed_permissions(res["relations"], p["name"]) or None,
                    "effect": p["effect"],
                    "valid_from": _date_str(p.get("valid_from")),
                    "evidence": p["evidence"],
                }
            )
    return out


def gold_policy_info(golds: list[dict[str, Any]], world: World, name_key: str) -> dict[str, Any]:
    """gold 정책 (정규화 이름으로 찾음)."""
    for g in golds:
        for p in g.get("policies") or []:
            if world.key_name("Policy", p["name"]) == name_key:
                return {
                    "gold_id": g["id"],
                    "name": p["name"],
                    "subject_group": p["subject_group"],
                    "permission": governed_permissions(g.get("relations") or [], p["name"]),
                    "effect": p["effect"],
                    "valid_from": _date_str(p.get("valid_from")),
                    "evidence": p.get("evidence"),
                }
    return {"name": name_key, "note": "gold 정책 목록에 이 이름이 없음"}


def _raw_pred_supersedes(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"chunk_id": ch["chunk_id"], **r}
        for ch in chunks
        for r in ch["result"]["relations"]
        if r["relation_type"] == "SUPERSEDES"
    ]


def _pred_rel_view(r: dict[str, Any], chunks: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "chunk_id": r["chunk_id"],
        "relation": f"{r['source_name']} -SUPERSEDES-> {r['target_name']}",
        "evidence": r["evidence"],
        "source_policy": pred_policy_info(chunks, r["source_name"]),
        "target_policy": pred_policy_info(chunks, r["target_name"]),
    }


def pred_policy_status(infos: list[dict[str, Any]]) -> str:
    """SUPERSEDES 끝점 정책이 예측 policies에 어떻게 나왔는지."""
    if not infos:
        return "not_extracted_as_policy"
    if all(i["permission"] is None for i in infos):
        return "policy_without_governs"
    return "policy_with_governs"


def _gold_rel_view(
    k: RelKey, item_evidence: str, golds: list[dict[str, Any]], world: World
) -> dict[str, Any]:
    return {
        "relation": _rel_str(k),
        "evidence": item_evidence,
        "source_policy": gold_policy_info(golds, world, k[1]),
        "target_policy": gold_policy_info(golds, world, k[4]),
    }


def supersedes_samples(
    docs: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]], DocState]],
    world: World,
    seed: int,
) -> dict[str, Any]:
    """FP: 예측 SUPERSEDES 1건 + 같은 문서 gold SUPERSEDES. FN: 그 반대."""
    fp_pool, fn_pool = [], []
    for doc_id, golds, chunks, st in docs:
        raw = _raw_pred_supersedes(chunks)
        gold_sup = [(k, it) for k, it in st.gold.relations.items() if k[2] == "SUPERSEDES"]
        for r in raw:
            key = (
                r["source_type"],
                resolve(st.mapping, world, r["source_type"], r["source_name"]),
                "SUPERSEDES",
                r["target_type"],
                resolve(st.mapping, world, r["target_type"], r["target_name"]),
            )
            if key in st.gold.relations:
                continue
            fp_pool.append(
                {
                    "doc_id": doc_id,
                    "resolved": _rel_str(key),
                    "pred": _pred_rel_view(r, chunks),
                    "gold_in_doc": [
                        _gold_rel_view(k, it.evidence, golds, world) for k, it in gold_sup
                    ],
                }
            )
        for k, it in gold_sup:
            if k in st.pred_rels:
                continue
            fn_pool.append(
                {
                    "doc_id": doc_id,
                    "gold": _gold_rel_view(k, it.evidence, golds, world),
                    "pred_in_doc": [_pred_rel_view(r, chunks) for r in raw],
                }
            )
    rng = random.Random(seed)

    def pick(pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(rng.sample(pool, min(SAMPLE_SIZE, len(pool))), key=lambda x: x["doc_id"])

    def endpoint_status(views: Iterable[dict[str, Any]]) -> dict[str, dict[str, int]]:
        views = list(views)
        return {
            side: dict(Counter(pred_policy_status(v[side]) for v in views).most_common())
            for side in ("source_policy", "target_policy")
        }

    return {
        "fp_total": len(fp_pool),
        "fn_total": len(fn_pool),
        "fp_pred_endpoint_status": endpoint_status(x["pred"] for x in fp_pool),
        "fn_with_pred_supersedes_in_doc": sum(bool(x["pred_in_doc"]) for x in fn_pool),
        "fn_pred_endpoint_status": endpoint_status(v for x in fn_pool for v in x["pred_in_doc"]),
        "fp_samples": pick(fp_pool),
        "fn_samples": pick(fn_pool),
    }


# ---------------------------------------------------------------------------
# 4. official_procedure 엔티티 FN 샘플
# ---------------------------------------------------------------------------


def locate_evidence(evidence: str, chunk_texts: list[tuple[str, str]]) -> dict[str, Any]:
    """근거 문장이 들어 있는 청크와 주변 원문. 못 찾으면 첫 청크 앞부분."""
    for cid, text in chunk_texts:
        pos = text.find(evidence) if evidence else -1
        if pos >= 0:
            lo, hi = max(0, pos - SNIPPET_RADIUS), pos + len(evidence) + SNIPPET_RADIUS
            return {"chunk_id": cid, "evidence_found": "exact", "snippet": text[lo:hi]}
    ne = norm_text(evidence)
    for cid, text in chunk_texts:
        if ne and ne in norm_text(text):
            return {
                "chunk_id": cid,
                "evidence_found": "normalized",
                "snippet": text[: 2 * SNIPPET_RADIUS],
            }
    if not chunk_texts:
        return {"chunk_id": None, "evidence_found": "no_chunk", "snippet": ""}
    cid, text = chunk_texts[0]
    return {"chunk_id": cid, "evidence_found": "not_found", "snippet": text[: 2 * SNIPPET_RADIUS]}


def official_entity_fn_samples(
    docs: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]], DocState]],
    chunk_text: dict[str, list[tuple[str, str]]],
    scenario_of: dict[str, str],
    seed: int,
) -> dict[str, Any]:
    pool = []
    for doc_id, golds, _chunks, st in docs:
        official = {g["id"] for g in golds if scenario_of.get(g["id"]) == "official_procedure"}
        if not official:
            continue
        for gkey, ge in st.gold.entities.items():
            if gkey in st.matched_gold or not (ge.gold_ids & official):
                continue
            loc = locate_evidence(ge.evidence, chunk_text.get(doc_id, []))
            same_type_preds = sorted(
                pe.name
                for pk, pe in st.preds.items()
                if pe.type == ge.type
                and st.mapping[pk] is None
                and (loc["chunk_id"] is None or loc["chunk_id"] in pe.chunk_ids)
            )
            pool.append(
                {
                    "doc_id": doc_id,
                    "n_chunks": len(chunk_text.get(doc_id, [])),
                    "gold_ids": sorted(ge.gold_ids),
                    "type": ge.type,
                    "name": ge.canonical_name,
                    "evidence": ge.evidence,
                    **loc,
                    "unmatched_same_type_preds_in_chunk": same_type_preds,
                }
            )
    rng = random.Random(seed)
    picked = sorted(rng.sample(pool, min(SAMPLE_SIZE, len(pool))), key=lambda x: x["doc_id"])
    return {
        "fn_total": len(pool),
        "by_type": dict(Counter(p["type"] for p in pool).most_common()),
        "evidence_found": dict(Counter(p["evidence_found"] for p in pool).most_common()),
        "samples": picked,
    }


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------


def load_chunk_texts(path: Path, doc_ids: set[str]) -> dict[str, list[tuple[str, str]]]:
    out: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row["doc_id"] in doc_ids:
                    out[row["doc_id"]].append((row["chunk_id"], row["seq"], row["text"]))
    return {d: [(c, t) for c, _, t in sorted(rows, key=lambda x: x[1])] for d, rows in out.items()}


def diagnose(
    doc_gold: dict[str, list[str]],
    golds: dict[str, dict[str, Any]],
    extractions: dict[str, list[dict[str, Any]]],
    chunk_text: dict[str, list[tuple[str, str]]],
    world: World,
    matcher: EvidenceMatcher,
    seed: int = SEED,
) -> dict[str, Any]:
    scenario_of = {gid: g["scenario_type"] for gid, g in golds.items()}
    n_chunks = {d: len(chunk_text.get(d, [])) for d in doc_gold}
    docs = []
    rel_rows: list[dict[str, Any]] = []
    for doc_id, gids in sorted(doc_gold.items()):
        doc_golds = [golds[g] for g in gids]
        chunks = extractions.get(doc_id, [])
        st = doc_state(doc_golds, chunks, world, matcher)
        rows = relation_fn_rows(doc_id, st, n_chunks[doc_id])
        # 지표 규칙과 어긋나지 않았는지 evaluate_doc 결과와 대조
        ref = evaluate_doc(doc_id, doc_golds, chunks, world, matcher)
        ref_fn = sum(c.fn for c in ref.relation_counts.values())
        if ref_fn != len(rows):
            raise AssertionError(f"{doc_id}: 관계 FN 불일치 ({len(rows)} != {ref_fn})")
        rel_rows.extend(rows)
        docs.append((doc_id, doc_golds, chunks, st))
    return {
        "relation_fn_by_split": summarize_relation_fn(rel_rows),
        "split_ratio_by_scenario": split_ratio_by_scenario(doc_gold, scenario_of, n_chunks),
        "supersedes": supersedes_samples(docs, world, seed),
        "official_procedure_entity_fn": official_entity_fn_samples(
            docs, chunk_text, scenario_of, seed
        ),
    }


def print_summary(rep: dict[str, Any]) -> None:
    rel = rep["relation_fn_by_split"]
    print(f"[1] 관계 FN {rel['total']}건")
    for name, label in (("split_docs", "분할 문서"), ("unsplit_docs", "비분할 문서")):
        g = rel[name]
        print(f"  {label}: FN {g['fn']}건 (문서 {g['docs']}개) 원인 {g['by_cause']}")
        if "endpoint_location" in g:
            print(f"    양 끝 위치: {g['endpoint_location']}")
            print(f"    서로 다른 청크뿐인 FN의 원인: {g['different_chunks_by_cause']}")
    print("[2] scenario_type별 분할 문서 비율")
    for st, v in rep["split_ratio_by_scenario"].items():
        print(
            f"  {st:<20} {v['split_docs']}/{v['docs']} = {v['ratio']:.3f}  "
            f"청크 수 분포 {v['chunk_count_hist']}"
        )
    sup = rep["supersedes"]
    print(
        f"[3] SUPERSEDES FP {sup['fp_total']}건 / FN {sup['fn_total']}건 "
        f"(샘플 {len(sup['fp_samples'])}/{len(sup['fn_samples'])}개는 JSON 참고)"
    )
    print(f"    FP 예측 끝점 정책 상태: {sup['fp_pred_endpoint_status']}")
    print(
        f"    FN 중 같은 문서에 예측 SUPERSEDES 있음: {sup['fn_with_pred_supersedes_in_doc']}건, "
        f"그 예측 끝점 상태: {sup['fn_pred_endpoint_status']}"
    )
    off = rep["official_procedure_entity_fn"]
    print(
        f"[4] official_procedure 엔티티 FN {off['fn_total']}건 {off['by_type']} "
        f"근거 위치 {off['evidence_found']} (샘플 {len(off['samples'])}개는 JSON 참고)"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--doc-gold", type=Path, default=DOC_GOLD)
    parser.add_argument("--gold-dir", type=Path, default=GOLD_DIR)
    parser.add_argument("--world", type=Path, default=WORLD)
    parser.add_argument("--extract-dir", type=Path, default=EXTRACT_DIR)
    parser.add_argument("--chunks", type=Path, default=CHUNKS)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    from ingest.extract_prompt import EXTRACT_PROMPT_VERSION

    doc_gold = load_doc_gold(args.doc_gold)
    rep = diagnose(
        doc_gold,
        load_golds(args.gold_dir),
        load_extractions(args.extract_dir / "extractions.jsonl"),
        load_chunk_texts(args.chunks, set(doc_gold)),
        World.load(args.world),
        EvidenceMatcher(kiwi_tokenizer()),
    )
    rep = {"prompt_version": EXTRACT_PROMPT_VERSION, "seed": SEED, **rep}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"extraction_{EXTRACT_PROMPT_VERSION}_diagnosis.json"
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_summary(rep)
    print(f"\n-> {out.as_posix()}")


if __name__ == "__main__":
    main()
