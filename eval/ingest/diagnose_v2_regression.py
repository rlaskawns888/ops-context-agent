"""v2 추출 악화 원인 진단 — v1(05_extract_v1)과 v2(05_extract) 출력만 비교한다. LLM 호출 없음.

실행 (레포 루트):
    uv run python eval/ingest/diagnose_v2_regression.py

매칭 규칙은 eval_extraction과 같다. 이 스크립트는 eval_extraction의 매칭 함수를 그대로 호출해
문서별 상태를 v1·v2 각각 다시 만들고 두 버전을 비교한다. 지표 값은 바꾸지 않는다.

출력: eval/results/v2_regression.json
1. valid_from: v1 일치 → v2 불일치 정책 전부 (gold·v1·v2 값, 원문에서 gold 날짜가 나온 문장)
   분류 a: v2 null + 원문에 한국어 날짜 표기 / b: v2가 다른 날짜 / c: 원문에 gold 날짜 없음
   / d: v2 null + 원문에 숫자형 날짜 표기만 있음
2. v2 missing_governs 정책 전부 (v1 존재 여부, SUPERSEDES 역할, 같은 청크의 Permission 엔티티)
3. Solution: v1 TP → v2 FN 전부 (gold·v1·v2 evidence, steps 개수, 원인)
   + v2 evidence_not_in_chunk drop 전부 (Solution 여부, 세부 사유)
4. 각 항목 분류별 건수 요약
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from eval_extraction import (
    DOC_GOLD,
    EXTRACT_DIR,
    F1_BORDERLINE,
    GOLD_DIR,
    RESULTS_DIR,
    WORLD,
    DocGold,
    EvidenceMatcher,
    Key,
    PredEntity,
    PredPolicy,
    PredPolicyKey,
    World,
    _date_str,
    assign_policy_entities,
    build_doc_gold,
    collect_pred_entities,
    collect_pred_policies,
    governed_permissions,
    kiwi_tokenizer,
    load_doc_gold,
    load_extractions,
    load_golds,
    match_entities,
    match_policies,
    norm_name,
    norm_text,
    policy_permissions,
    resolve,
    token_f1,
)

V1_DIR = Path("data/ingest_out/05_extract_v1")
V2_DIR = EXTRACT_DIR
CHUNKS = Path("data/ingest_out/03_chunk/chunks.jsonl")
OUT_NAME = "v2_regression.json"

# ---------------------------------------------------------------------------
# 문서 상태 (evaluate_doc과 같은 순서로 같은 함수를 호출)
# ---------------------------------------------------------------------------


@dataclass
class VerState:
    chunks: list[dict[str, Any]]
    preds: dict[Key, PredEntity]
    mapping: dict[Key, Key | None]
    pred_pols: dict[PredPolicyKey, PredPolicy]
    assigned: dict[PredPolicyKey, int]

    def gold_to_pred_policy(self) -> dict[int, PredPolicyKey]:
        return {i: pk for pk, i in self.assigned.items()}


def ver_state(
    gold: DocGold, chunks: list[dict[str, Any]], world: World, matcher: EvidenceMatcher
) -> VerState:
    preds = collect_pred_entities(world, chunks)
    mapping, _ = match_entities(preds, gold, matcher)
    pred_pols, _ = collect_pred_policies(world, chunks, mapping)
    assigned = match_policies(pred_pols, gold.policies)
    assign_policy_entities(mapping, pred_pols, assigned, gold)
    return VerState(chunks, preds, mapping, pred_pols, assigned)


def gold_policy_meta(golds: list[dict[str, Any]], world: World) -> list[dict[str, Any]]:
    """build_doc_gold의 gold.policies와 같은 순서로 원본 정책 정보를 낸다."""
    out = []
    for g in golds:
        for p in g.get("policies") or []:
            perms = policy_permissions(
                g.get("relations") or [], p["name"], lambda n: world.key_name("Permission", n)
            )
            out.extend(
                {"gold_id": g["id"], "policy": p, "relations": g.get("relations") or []}
                for _ in perms
            )
    return out


def pred_policy_sources(
    world: World, chunks: list[dict[str, Any]], mapping: dict[Key, Key | None]
) -> dict[PredPolicyKey, list[dict[str, Any]]]:
    """collect_pred_policies와 같은 키로 예측 정책의 출처(청크·이름·근거)를 모은다."""
    out: dict[PredPolicyKey, list[dict[str, Any]]] = defaultdict(list)
    for ch in chunks:
        res = ch["result"]
        for p in res["policies"]:
            perms = policy_permissions(
                res["relations"], p["name"], lambda n: resolve(mapping, world, "Permission", n)
            )
            ug = resolve(mapping, world, "UserGroup", p["subject_group"])
            for perm in perms:
                pk = ((ug, perm, p["effect"]), _date_str(p.get("valid_from")))
                out[pk].append(
                    {
                        "chunk_id": ch["chunk_id"],
                        "name": p["name"],
                        "valid_from": _date_str(p.get("valid_from")),
                        "valid_to": _date_str(p.get("valid_to")),
                        "evidence": p["evidence"],
                    }
                )
    return out


# ---------------------------------------------------------------------------
# 원문 문장·날짜
# ---------------------------------------------------------------------------

_HEADER = re.compile(r"^\[[^\]]*\]$")
_SENT_END = re.compile(r"(?<=[.!?])\s+")
_ANY_DATE = re.compile(
    r"\d{4}\s*년\s*\d{1,2}\s*월(\s*\d{1,2}\s*일)?|(?<!\d)\d{1,2}\s*월\s*\d{1,2}\s*일"
    r"|\d{4}\s*[-./]\s*\d{1,2}\s*[-./]\s*\d{1,2}"
)


def header_date(text: str) -> str | None:
    """청크 첫 줄 메타 헤더 [source | YYYY-MM-DD | 제목]의 날짜 (문서 작성일)."""
    first = text.split("\n", 1)[0].strip()
    m = re.match(r"^\[[^|\]]*\|\s*(\d{4}-\d{2}-\d{2})\s*\|", first)
    return m.group(1) if m else None


def split_sentences(text: str) -> list[str]:
    """청크 원문 → 문장. 맨 앞 메타 헤더 줄([source | 날짜 | 제목])은 날짜 오탐을 막으려 뺀다."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or _HEADER.match(line):
            continue
        out.extend(s.strip() for s in _SENT_END.split(line) if s.strip())
    return out


def date_patterns(iso: str) -> dict[str, re.Pattern[str]]:
    d = date.fromisoformat(iso)
    y, m, dd = d.year, d.month, d.day
    return {
        # 연도 없는 "3월 1일"도 포함 ("2026년 3월 1일"은 이 패턴의 부분 문자열로 잡힌다)
        "korean": re.compile(rf"(?<!\d)0?{m}\s*월\s*0?{dd}\s*일"),
        # "2025년에는"처럼 월·일 없이 연도만 쓴 표기 (gold는 보통 그 해 1월 1일로 둔다)
        "korean_year_only": re.compile(rf"(?<!\d){y}\s*년(?!\s*\d{{1,2}}\s*월)"),
        "numeric": re.compile(
            rf"(?<!\d){y}\s*[-./]\s*0?{m}\s*[-./]\s*0?{dd}(?!\d)"
            rf"|(?<!\d){y % 100:02d}\.\s*0?{m}\.\s*0?{dd}(?!\d)"
        ),
    }


def find_date_sentences(iso: str | None, sentences: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """(chunk_id, 문장) 목록에서 gold 날짜가 나온 문장.

    form: korean / korean_year_only / numeric.
    """
    if iso is None:
        return []
    pats = date_patterns(iso)
    out = []
    for cid, s in sentences:
        forms = [f for f in pats if pats[f].search(s)]
        if forms:
            out.append({"chunk_id": cid, "forms": forms, "sentence": s})
    return out


def classify_valid_from(v2: str | None, date_sentences: list[dict[str, Any]]) -> str:
    forms = {f for s in date_sentences for f in s["forms"]}
    if v2 is not None:
        return "b_v2_other_date"
    if not forms:
        return "c_no_date_in_text"
    if forms & {"korean", "korean_year_only"}:
        return "a_v2_null_korean_date_in_text"
    return "d_v2_null_numeric_date_in_text"


# ---------------------------------------------------------------------------
# 1. valid_from
# ---------------------------------------------------------------------------


def valid_from_regressions(
    doc_id: str,
    gold: DocGold,
    meta: list[dict[str, Any]],
    v1: VerState,
    v2: VerState,
    world: World,
    sentences: list[tuple[str, str]],
    header_dates: dict[str, str | None],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(v1 일치 → v2 불일치, v1 일치 → v2 정책 자체 미매칭)."""
    g1, g2 = v1.gold_to_pred_policy(), v2.gold_to_pred_policy()
    src2 = pred_policy_sources(world, v2.chunks, v2.mapping)
    regress, unmatched = [], []
    for i, g in enumerate(gold.policies):
        pk1 = g1.get(i)
        if pk1 is None or pk1[1] != g.valid_from:
            continue
        base = {
            "doc_id": doc_id,
            "gold_id": meta[i]["gold_id"],
            "policy_name": meta[i]["policy"]["name"],
            "policy_key": list(g.key),
            "gold_valid_from": g.valid_from,
            "gold_evidence": g.evidence,
            "v1_valid_from": pk1[1],
        }
        pk2 = g2.get(i)
        if pk2 is None:
            unmatched.append(base)
            continue
        if pk2[1] == g.valid_from:
            continue
        found = find_date_sentences(g.valid_from, sentences)
        v2_srcs = src2.get(pk2, [])
        regress.append(
            {
                **base,
                "v2_valid_from": pk2[1],
                "v2_date_is_doc_header_date": pk2[1] is not None
                and any(header_dates.get(x["chunk_id"]) == pk2[1] for x in v2_srcs),
                "v2_policies": v2_srcs,
                "gold_date_sentences": found,
                "other_date_sentences": [
                    {"chunk_id": c, "sentence": s}
                    for c, s in sentences
                    if _ANY_DATE.search(s) and all(s != f["sentence"] for f in found)
                ],
                "category": classify_valid_from(pk2[1], found),
            }
        )
    return regress, unmatched


def policy_transitions(gold: DocGold, v1: VerState, v2: VerState) -> Counter:
    """gold 정책별 상태 전이 v1 -> v2. 상태: agree / disagree(valid_from 다름) / unmatched."""
    g1, g2 = v1.gold_to_pred_policy(), v2.gold_to_pred_policy()

    def state(pk: PredPolicyKey | None, vf: str | None) -> str:
        if pk is None:
            return "unmatched"
        return "agree" if pk[1] == vf else "disagree"

    return Counter(
        f"{state(g1.get(i), g.valid_from)}->{state(g2.get(i), g.valid_from)}"
        for i, g in enumerate(gold.policies)
    )


# ---------------------------------------------------------------------------
# 2. missing_governs
# ---------------------------------------------------------------------------


def _policy_content(world: World, p: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        world.key_name("UserGroup", p["subject_group"]),
        world.key_name("System", p.get("system_name") or ""),
        str(p.get("level") or "").casefold(),
        p["effect"],
    )


def supersedes_roles(relations: list[dict[str, Any]], policy_name: str) -> list[str]:
    """SUPERSEDES에서 정책의 역할: new(source, 새 정책) / old(target, 이전 정책)."""
    target = norm_name(policy_name)
    roles = set()
    for r in relations:
        if r["relation_type"] != "SUPERSEDES":
            continue
        if norm_name(r["source_name"]) == target:
            roles.add("new")
        if norm_name(r["target_name"]) == target:
            roles.add("old")
    return sorted(roles)


def match_gold_policies(
    world: World, p: dict[str, Any], gold_pols: list[tuple[dict[str, Any], dict[str, Any]]]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """예측 정책에 대응하는 gold 정책.

    (UserGroup, effect)가 같은 것을 고르고, 여럿이면 valid_from으로 좁힌다.

    system_name·level은 예측과 gold의 표기가 자주 달라(예: 메일/WRITE ↔ 메일/외부발송) 쓰지 않는다.
    """
    ug = world.key_name("UserGroup", p["subject_group"])
    same = [
        (g, gp)
        for g, gp in gold_pols
        if world.key_name("UserGroup", gp["subject_group"]) == ug and gp["effect"] == p["effect"]
    ]
    if len(same) > 1:
        vf = _date_str(p.get("valid_from"))
        same = [x for x in same if _date_str(x[1].get("valid_from")) == vf] or same
    return same


MG_DROPPED = "governs_dropped_by_validator"
MG_APPLIES_ONLY = "applies_to_only"
MG_NONE = "no_policy_relation_emitted"


def governs_cause(
    chunk: dict[str, Any], policy_name: str
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """GOVERNS가 없는 이유. (분류, 버려진 정책 관계, 버려진 같은 이름 Policy 엔티티)."""
    target = norm_name(policy_name)
    rel_drops, ent_drops = [], []
    for d in chunk.get("dropped") or []:
        item = d["item"]
        if d["kind"] == "relation" and norm_name(item.get("source_name") or "") == target:
            rel_drops.append(
                {
                    "relation_type": item["relation_type"],
                    "reason": d["reason"],
                    "detail": d["detail"],
                }
            )
        elif (
            d["kind"] == "entity"
            and item.get("type") == "Policy"
            and norm_name(item.get("canonical_name") or "") == target
        ):
            ent_drops.append({"reason": d["reason"], "detail": d["detail"]})
    if any(d["relation_type"] == "GOVERNS" for d in rel_drops):
        return MG_DROPPED, rel_drops, ent_drops
    applies = any(
        r["relation_type"] == "APPLIES_TO" and norm_name(r["source_name"]) == target
        for r in chunk["result"]["relations"]
    )
    return (MG_APPLIES_ONLY if applies else MG_NONE), rel_drops, ent_drops


def missing_governs_items(
    doc_id: str,
    golds: list[dict[str, Any]],
    v1: VerState,
    v2: VerState,
    world: World,
) -> list[dict[str, Any]]:
    v1_by_name: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    v1_by_content: dict[tuple[str, str, str, str], list[tuple[dict, dict]]] = defaultdict(list)
    for ch in v1.chunks:
        for p in ch["result"]["policies"]:
            v1_by_name[norm_name(p["name"])].append((p, ch))
            v1_by_content[_policy_content(world, p)].append((p, ch))
    gold_pols = [(g, p) for g in golds for p in g.get("policies") or []]
    v2_all_rels = [r for ch in v2.chunks for r in ch["result"]["relations"]]

    out = []
    for ch in v2.chunks:
        res = ch["result"]
        for p in res["policies"]:
            if governed_permissions(res["relations"], p["name"]):
                continue
            content = _policy_content(world, p)
            v1_same_name = v1_by_name.get(norm_name(p["name"]), [])
            v1_same_content = v1_by_content.get(content, [])
            v1_match = v1_same_name or v1_same_content
            v1_had_governs = any(
                governed_permissions(c["result"]["relations"], q["name"]) for q, c in v1_match
            )
            gmatch = match_gold_policies(world, p, gold_pols)
            cause, rel_drops, ent_drops = governs_cause(ch, p["name"])
            gold_perm_keys = {
                world.key_name("Permission", n)
                for g, gp in gmatch
                for n in governed_permissions(g.get("relations") or [], gp["name"])
            }
            chunk_perms = [e for e in res["entities"] if e["type"] == "Permission"]
            chunk_perm_keys = {
                world.key_name("Permission", e["canonical_name"]) for e in chunk_perms
            }
            on_system = {
                world.key_name("Permission", r["source_name"])
                for r in res["relations"]
                if r["relation_type"] == "ON"
                and world.key_name("System", r["target_name"]) == content[1]
            }
            out.append(
                {
                    "doc_id": doc_id,
                    "chunk_id": ch["chunk_id"],
                    "policy_name": p["name"],
                    "subject_group": p["subject_group"],
                    "system_name": p.get("system_name"),
                    "level": p.get("level"),
                    "effect": p["effect"],
                    "valid_from": _date_str(p.get("valid_from")),
                    "valid_to": _date_str(p.get("valid_to")),
                    "evidence": p["evidence"],
                    "cause": cause,
                    "policy_entity_in_chunk": any(
                        e["type"] == "Policy"
                        and norm_name(e["canonical_name"]) == norm_name(p["name"])
                        for e in res["entities"]
                    ),
                    "dropped_policy_entity": ent_drops,
                    "dropped_policy_relations": rel_drops,
                    "chunk_governs_sources": sorted(
                        {
                            r["source_name"]
                            for r in res["relations"]
                            if r["relation_type"] == "GOVERNS"
                        }
                    ),
                    "in_v1": {
                        "same_name": bool(v1_same_name),
                        "same_content": bool(v1_same_content),
                        "v1_had_governs": v1_had_governs if v1_match else None,
                    },
                    "supersedes": {
                        "pred_chunk": supersedes_roles(res["relations"], p["name"]),
                        "pred_doc": supersedes_roles(v2_all_rels, p["name"]),
                        "gold": sorted(
                            {
                                role
                                for g, gp in gmatch
                                for role in supersedes_roles(g.get("relations") or [], gp["name"])
                            }
                        ),
                        "gold_valid_to": [_date_str(gp.get("valid_to")) for _, gp in gmatch],
                    },
                    "gold_policies": [gp["name"] for _, gp in gmatch],
                    "permission": {
                        "chunk_permission_entities": [e["canonical_name"] for e in chunk_perms],
                        "gold_permissions": sorted(gold_perm_keys),
                        "gold_permission_entity_in_chunk": (
                            bool(gold_perm_keys & chunk_perm_keys) if gold_perm_keys else None
                        ),
                        "permission_on_same_system_in_chunk": bool(on_system & chunk_perm_keys),
                    },
                }
            )
    return out


# ---------------------------------------------------------------------------
# 3. Solution
# ---------------------------------------------------------------------------


def raw_solutions(chunks: list[dict[str, Any]], world: World, key: Key) -> list[dict[str, Any]]:
    return [
        {"chunk_id": ch["chunk_id"], **e}
        for ch in chunks
        for e in ch["result"]["entities"]
        if e["type"] == "Solution"
        and (e["type"], world.key_name(e["type"], e["canonical_name"])) == key
    ]


def _steps_counts(raws: list[dict[str, Any]]) -> list[int]:
    return [len(r.get("steps") or []) for r in raws]


def best_overlap(evidences: list[str], gold_ev: str, matcher: EvidenceMatcher) -> dict[str, Any]:
    best = {"f1": 0.0, "contained": False, "matched": False, "evidence": None}
    best_score = (-1.0, -1.0)
    for ev in evidences:
        ov = matcher.overlap(ev, gold_ev)
        if (ov.score, ov.f1) > best_score:
            best_score = (ov.score, ov.f1)
            best = {
                "f1": round(ov.f1, 4),
                "contained": ov.contained,
                "matched": ov.matched,
                "evidence": ev,
            }
    return best


SOL_DROPPED = "v2_dropped_by_validator"
SOL_BELOW = "v2_evidence_below_threshold"
SOL_MISSING = "v2_not_extracted"
SOL_OTHER_GOLD = "v2_matched_other_gold"
SOL_OTHER_EVIDENCE = "v2_same_solution_other_evidence"
NAME_F1_SAME = 0.5  # 이름 형태소 F1이 이 값 이상이면 같은 Solution을 다른 근거로 뽑은 것으로 본다
MINOR_EDIT_F1 = 0.85  # 가장 가까운 청크 문장과의 형태소 F1이 이 값 이상이면 단어 일부 수정


def solution_regressions(
    doc_id: str,
    gold: DocGold,
    v1: VerState,
    v2: VerState,
    world: World,
    matcher: EvidenceMatcher,
) -> list[dict[str, Any]]:
    m1 = {g for g in v1.mapping.values() if g}
    m2 = {g for g in v2.mapping.values() if g}
    v2_dropped = [
        {"chunk_id": ch["chunk_id"], **d}
        for ch in v2.chunks
        for d in ch.get("dropped") or []
        if (d["kind"] == "entity" and d["item"].get("type") == "Solution")
        or (d["kind"] == "relation" and d["item"].get("target_type") == "Solution")
    ]
    out = []
    for gkey, ge in gold.entities.items():
        if ge.type != "Solution" or gkey not in m1 or gkey in m2:
            continue
        v1_keys = [pk for pk, g in v1.mapping.items() if g == gkey]
        v1_raw = [r for pk in v1_keys for r in raw_solutions(v1.chunks, world, pk)]
        cands = []
        for pk, pe in v2.preds.items():
            if pe.type != "Solution":
                continue
            bo = best_overlap(pe.evidences, ge.evidence, matcher)
            mapped = v2.mapping.get(pk)
            name_f1 = max(
                (
                    token_f1(matcher.tokens(pe.name), matcher.tokens(n))
                    for n in [ge.canonical_name, *(r["canonical_name"] for r in v1_raw)]
                ),
                default=0.0,
            )
            cands.append(
                {
                    "name": pe.name,
                    "name_f1": round(name_f1, 4),
                    "evidences": pe.evidences,
                    "best": bo,
                    "mapped_to": gold.entities[mapped].canonical_name if mapped else None,
                    "steps": _steps_counts(raw_solutions(v2.chunks, world, pk)),
                    "chunk_ids": sorted(pe.chunk_ids),
                }
            )
        cands.sort(key=lambda c: max(c["best"]["f1"], c["name_f1"]), reverse=True)
        drops = []
        for d in v2_dropped:
            ev = d["item"].get("evidence") or ""
            ov = matcher.overlap(ev, ge.evidence)
            drops.append(
                {
                    "chunk_id": d["chunk_id"],
                    "kind": d["kind"],
                    "reason": d["reason"],
                    "name": d["item"].get("canonical_name") or d["item"].get("target_name"),
                    "evidence": ev,
                    "steps": len(d["item"].get("steps") or []) if d["kind"] == "entity" else None,
                    "f1_to_gold": round(ov.f1, 4),
                    "matched_gold": ov.matched,
                }
            )
        drops = [d for d in drops if d["f1_to_gold"] >= F1_BORDERLINE or d["matched_gold"]]
        top = cands[0] if cands else None
        if any(d["matched_gold"] for d in drops):
            cause = SOL_DROPPED
        elif top and top["best"]["matched"]:
            cause = SOL_OTHER_GOLD
        elif top and top["name_f1"] >= NAME_F1_SAME:
            cause = SOL_OTHER_EVIDENCE
        elif top and top["best"]["f1"] >= F1_BORDERLINE:
            cause = SOL_BELOW
        else:
            cause = SOL_MISSING
        out.append(
            {
                "doc_id": doc_id,
                "gold_ids": sorted(ge.gold_ids),
                "gold_name": ge.canonical_name,
                "gold_evidence": ge.evidence,
                "v1": {
                    "names": sorted({r["canonical_name"] for r in v1_raw}),
                    "evidences": [e for pk in v1_keys for e in v1.preds[pk].evidences],
                    "steps": _steps_counts(v1_raw),
                },
                "v2_candidates": cands[:2],
                "v2_dropped": drops,
                "cause": cause,
            }
        )
    return out


# ---------------------------------------------------------------------------
# 3b. v2 evidence_not_in_chunk drop 세부 사유
# ---------------------------------------------------------------------------

_SPEAKER = re.compile(r"^([^\s:]{1,20})\s*:\s*")


def normalize_ws(text: str) -> str:
    """ingest.extraction.normalize_ws와 같은 규칙 (연속 공백 → 공백 1개, 앞뒤 공백 제거)."""
    return " ".join(text.split())


def drop_subreason(evidence: str, chunk_text: str, closest_f1: float = 0.0) -> list[str]:
    """evidence가 청크에 그대로 없는 이유. 해당하는 표시를 모두 낸다.

    closest_f1: 청크 문장 중 evidence와 가장 가까운 문장의 형태소 F1.
    """
    hay = normalize_ws(chunk_text)
    ev = normalize_ws(evidence)
    flags = []
    m = _SPEAKER.match(ev)
    if m and ev[m.end() :]:
        ev = ev[m.end() :]
        if ev in hay:  # 화자 표시를 떼면 원문에 그대로 있음
            return ["speaker_prefix_added"]
        flags.append("speaker_prefix")
    if norm_text(ev) and norm_text(ev) in norm_text(hay):
        return [*flags, "punct_or_space_diff"]
    parts = [s for s in _SENT_END.split(ev) if s]
    if len(parts) >= 2:
        inside = [normalize_ws(s) in hay or norm_text(s) in norm_text(hay) for s in parts]
        if all(inside):
            return [*flags, "sentences_joined"]
        if any(inside):
            return [*flags, "partially_in_chunk"]
    return [*flags, "minor_word_edit" if closest_f1 >= MINOR_EDIT_F1 else "paraphrased"]


def evidence_drops(
    v2_chunks: dict[str, list[dict[str, Any]]],
    chunk_text: dict[str, str],
    tokenize: Any,
) -> list[dict[str, Any]]:
    out = []
    for doc_id, chunks in sorted(v2_chunks.items()):
        for ch in chunks:
            text = chunk_text.get(ch["chunk_id"], "")
            sents = split_sentences(text)
            for d in ch.get("dropped") or []:
                if d["reason"] != "evidence_not_in_chunk":
                    continue
                item = d["item"]
                if d["kind"] == "entity":
                    label = item.get("type")
                    solution = label == "Solution"
                elif d["kind"] == "relation":
                    label = item.get("relation_type")
                    solution = "Solution" in (item.get("source_type"), item.get("target_type"))
                else:
                    label = "policy"
                    solution = False
                ev = item.get("evidence") or ""
                closest = max(
                    ((round(token_f1(tokenize(ev), tokenize(s)), 4), s) for s in sents),
                    default=(0.0, None),
                )
                out.append(
                    {
                        "doc_id": doc_id,
                        "chunk_id": ch["chunk_id"],
                        "kind": d["kind"],
                        "type": label,
                        "solution_related": solution,
                        "name": item.get("canonical_name")
                        or item.get("name")
                        or f"{item.get('source_name')} -> {item.get('target_name')}",
                        "evidence": ev,
                        "subreason": drop_subreason(ev, text, closest[0]),
                        "closest_chunk_sentence": {"f1": closest[0], "sentence": closest[1]},
                    }
                )
    return out


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------


def load_chunk_text(path: Path) -> dict[str, str]:
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[row["chunk_id"]] = row["text"]
    return out


def diagnose(
    doc_gold: dict[str, list[str]],
    golds: dict[str, dict[str, Any]],
    ext1: dict[str, list[dict[str, Any]]],
    ext2: dict[str, list[dict[str, Any]]],
    chunk_text: dict[str, str],
    world: World,
    matcher: EvidenceMatcher,
) -> dict[str, Any]:
    vf, vf_unmatched, mg, sol = [], [], [], []
    transitions: Counter = Counter()
    for doc_id, gids in sorted(doc_gold.items()):
        g_list = [golds[g] for g in gids]
        gold = build_doc_gold(world, g_list)
        meta = gold_policy_meta(g_list, world)
        c1, c2 = ext1.get(doc_id, []), ext2.get(doc_id, [])
        s1 = ver_state(gold, c1, world, matcher)
        s2 = ver_state(gold, c2, world, matcher)
        sentences = [
            (ch["chunk_id"], s)
            for ch in c2
            for s in split_sentences(chunk_text.get(ch["chunk_id"], ""))
        ]
        headers = {ch["chunk_id"]: header_date(chunk_text.get(ch["chunk_id"], "")) for ch in c2}
        r, u = valid_from_regressions(doc_id, gold, meta, s1, s2, world, sentences, headers)
        transitions += policy_transitions(gold, s1, s2)
        vf += r
        vf_unmatched += u
        mg += missing_governs_items(doc_id, g_list, s1, s2, world)
        sol += solution_regressions(doc_id, gold, s1, s2, world, matcher)
    drops = evidence_drops({d: ext2[d] for d in doc_gold if d in ext2}, chunk_text, matcher.tokens)

    def count(items: list[dict[str, Any]], f: Any) -> dict[str, int]:
        return dict(Counter(f(x) for x in items).most_common())

    summary = {
        "valid_from": {
            "v1_agree_v2_disagree": len(vf),
            "by_category": count(vf, lambda x: x["category"]),
            "v2_date_is_doc_header_date": sum(x["v2_date_is_doc_header_date"] for x in vf),
            "v1_agree_v2_policy_unmatched": len(vf_unmatched),
            "gold_policy_transitions_v1_to_v2": dict(sorted(transitions.items())),
        },
        "missing_governs": {
            "total": len(mg),
            "by_cause": count(mg, lambda x: x["cause"]),
            "in_supersedes_pair_doc": sum(bool(x["supersedes"]["pred_doc"]) for x in mg),
            "supersedes_pred_vs_gold_role": count(
                [x for x in mg if x["supersedes"]["pred_doc"] and x["gold_policies"]],
                lambda x: (
                    "same"
                    if x["supersedes"]["pred_doc"] == x["supersedes"]["gold"]
                    else f"pred={'/'.join(x['supersedes']['pred_doc'])},"
                    f"gold={'/'.join(x['supersedes']['gold']) or 'none'}"
                ),
            ),
            "in_v1": count(
                mg,
                lambda x: (
                    "v1_same_name"
                    if x["in_v1"]["same_name"]
                    else "v1_same_content_only"
                    if x["in_v1"]["same_content"]
                    else "v2_only"
                ),
            ),
            "v1_had_governs": count(mg, lambda x: str(x["in_v1"]["v1_had_governs"])),
            "supersedes_pred_doc": count(
                mg, lambda x: "/".join(x["supersedes"]["pred_doc"]) or "none"
            ),
            "supersedes_gold": count(
                mg,
                lambda x: (
                    ("/".join(x["supersedes"]["gold"]) or "none")
                    if x["gold_policies"]
                    else "no_gold_policy"
                ),
            ),
            "gold_permission_entity_in_chunk": count(
                mg, lambda x: str(x["permission"]["gold_permission_entity_in_chunk"])
            ),
            "any_permission_entity_in_chunk": count(
                mg, lambda x: str(bool(x["permission"]["chunk_permission_entities"]))
            ),
        },
        "solution": {
            "v1_tp_v2_fn": len(sol),
            "by_cause": count(sol, lambda x: x["cause"]),
        },
        "evidence_drops": {
            "total": len(drops),
            "solution_related": sum(d["solution_related"] for d in drops),
            "by_type": count(drops, lambda x: f"{x['kind']}:{x['type']}"),
            "by_subreason": count(drops, lambda x: "+".join(x["subreason"])),
            "solution_by_subreason": count(
                [d for d in drops if d["solution_related"]], lambda x: "+".join(x["subreason"])
            ),
        },
    }
    return {
        "summary": summary,
        "valid_from_regressions": vf,
        "valid_from_v2_unmatched": vf_unmatched,
        "missing_governs": mg,
        "solution_regressions": sol,
        "evidence_drops": drops,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--doc-gold", type=Path, default=DOC_GOLD)
    parser.add_argument("--gold-dir", type=Path, default=GOLD_DIR)
    parser.add_argument("--world", type=Path, default=WORLD)
    parser.add_argument("--v1-dir", type=Path, default=V1_DIR)
    parser.add_argument("--v2-dir", type=Path, default=V2_DIR)
    parser.add_argument("--chunks", type=Path, default=CHUNKS)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    report = diagnose(
        load_doc_gold(args.doc_gold),
        load_golds(args.gold_dir),
        load_extractions(args.v1_dir / "extractions.jsonl"),
        load_extractions(args.v2_dir / "extractions.jsonl"),
        load_chunk_text(args.chunks),
        World.load(args.world),
        EvidenceMatcher(kiwi_tokenizer()),
    )
    report = {
        "inputs": {"v1": args.v1_dir.as_posix(), "v2": args.v2_dir.as_posix()},
        **report,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / OUT_NAME
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"\n-> {out.as_posix()}")


if __name__ == "__main__":
    main()
