"""diagnose_extraction: 분할 여부별 관계 FN, 분할 비율, SUPERSEDES 끝점 상태, 근거 위치."""

from diagnose_extraction import (
    BOTH_DIFF_CHUNKS,
    BOTH_SAME_CHUNK,
    ENDPOINT_MISSING,
    diagnose,
    locate_evidence,
    pred_policy_status,
    split_ratio_by_scenario,
)
from eval_extraction import EvidenceMatcher, World

WORLD = World({"systems": [{"canonical_name": "VPN", "aliases": []}]})


def matcher() -> EvidenceMatcher:
    return EvidenceMatcher(lambda s: s.split())


def ent(type_, name, evidence="근거", **kw):
    return {"type": type_, "canonical_name": name, "aliases": [], "evidence": evidence, **kw}


def rel(st, sn, rt, tt, tn, evidence="근거"):
    return {
        "source_type": st,
        "source_name": sn,
        "relation_type": rt,
        "target_type": tt,
        "target_name": tn,
        "evidence": evidence,
    }


def pol(name, ug, effect, valid_from=None, evidence="근거"):
    return {
        "name": name,
        "subject_group": ug,
        "effect": effect,
        "valid_from": valid_from,
        "evidence": evidence,
    }


def chunk(cid, entities=(), relations=(), policies=()):
    return {
        "chunk_id": cid,
        "doc_id": cid.split("#")[0],
        "result": {
            "chunk_id": cid,
            "entities": list(entities),
            "relations": list(relations),
            "policies": list(policies),
        },
    }


def test_relation_fn_split_and_endpoint_location():
    golds = {
        "K1": {
            "id": "K1",
            "scenario_type": "official_procedure",
            "entities": [ent("Error", "E-1", code="E-1"), ent("System", "VPN")],
            "relations": [rel("Error", "E-1", "OCCURS_IN", "System", "VPN")],
        },
        "K2": {
            "id": "K2",
            "scenario_type": "tacit_fix",
            "entities": [ent("Error", "E-2", code="E-2"), ent("System", "VPN")],
            "relations": [rel("Error", "E-2", "OCCURS_IN", "System", "VPN")],
        },
    }
    doc_gold = {"GD-1": ["K1"], "SL-1": ["K2"]}
    extractions = {
        # 분할 문서: 양 끝이 서로 다른 청크에서만 추출되고 관계는 없음
        "GD-1": [
            chunk("GD-1#0", entities=[ent("Error", "E-1", code="E-1")]),
            chunk("GD-1#1", entities=[ent("System", "VPN")]),
        ],
        # 비분할 문서: Error 미추출
        "SL-1": [chunk("SL-1#0", entities=[ent("System", "VPN")])],
    }
    chunk_text = {
        "GD-1": [("GD-1#0", "본문0"), ("GD-1#1", "본문1")],
        "SL-1": [("SL-1#0", "본문")],
    }
    rep = diagnose(doc_gold, golds, extractions, chunk_text, WORLD, matcher())

    rel_fn = rep["relation_fn_by_split"]
    assert rel_fn["total"] == 2
    split = rel_fn["split_docs"]
    assert split["fn"] == 1
    assert split["by_cause"] == {"entities_matched_relation_missing": 1}
    assert split["endpoint_location"] == {
        BOTH_SAME_CHUNK: 0,
        BOTH_DIFF_CHUNKS: 1,
        ENDPOINT_MISSING: 0,
    }
    assert rel_fn["unsplit_docs"]["by_cause"] == {"endpoint_entity_missing": 1}

    assert rep["split_ratio_by_scenario"]["official_procedure"]["ratio"] == 1.0
    assert rep["split_ratio_by_scenario"]["tacit_fix"]["ratio"] == 0.0

    off = rep["official_procedure_entity_fn"]
    assert off["fn_total"] == 0  # GD-1의 엔티티는 모두 추출됨


def test_split_ratio_counts_doc_once_per_scenario():
    r = split_ratio_by_scenario(
        {"A": ["K1", "K2"], "B": ["K1"]},
        {"K1": "policy", "K2": "policy_revision"},
        {"A": 2, "B": 1},
    )
    assert r["policy"] == {
        "docs": 2,
        "split_docs": 1,
        "ratio": 0.5,
        "chunk_count_hist": {1: 1, 2: 1},
    }
    assert r["policy_revision"]["ratio"] == 1.0


def test_supersedes_fp_reports_target_policy_status():
    golds = {
        "K1": {
            "id": "K1",
            "scenario_type": "policy_revision",
            "entities": [ent("Policy", "신규"), ent("Policy", "기존")],
            "relations": [
                rel("Policy", "신규", "GOVERNS", "Permission", "P"),
                rel("Policy", "기존", "GOVERNS", "Permission", "P"),
                rel("Policy", "신규", "SUPERSEDES", "Policy", "기존"),
            ],
            "policies": [pol("신규", "외주", "ALLOW", "2026-01-01"), pol("기존", "외주", "DENY")],
        }
    }
    pred = chunk(
        "GD-1#0",
        entities=[ent("Policy", "신규"), ent("Policy", "옛 규정")],
        relations=[
            rel("Policy", "신규", "GOVERNS", "Permission", "P"),
            rel("Policy", "신규", "SUPERSEDES", "Policy", "옛 규정"),
        ],
        policies=[pol("신규", "외주", "ALLOW", "2026-01-01")],
    )
    rep = diagnose(
        {"GD-1": ["K1"]},
        golds,
        {"GD-1": [pred]},
        {"GD-1": [("GD-1#0", "본문")]},
        WORLD,
        matcher(),
    )
    sup = rep["supersedes"]
    assert (sup["fp_total"], sup["fn_total"]) == (1, 1)
    assert sup["fp_pred_endpoint_status"] == {
        "source_policy": {"policy_with_governs": 1},
        "target_policy": {"not_extracted_as_policy": 1},
    }
    fp = sup["fp_samples"][0]
    assert fp["gold_in_doc"][0]["target_policy"]["effect"] == "DENY"
    assert sup["fn_with_pred_supersedes_in_doc"] == 1


def test_pred_policy_status():
    assert pred_policy_status([]) == "not_extracted_as_policy"
    assert pred_policy_status([{"permission": None}]) == "policy_without_governs"
    assert pred_policy_status([{"permission": ["P"]}]) == "policy_with_governs"


def test_locate_evidence_exact_normalized_and_missing():
    texts = [("D#0", "앞 문장. 핵심 근거 문장입니다. 뒤 문장"), ("D#1", "다른 청크")]
    hit = locate_evidence("핵심 근거 문장입니다.", texts)
    assert hit["chunk_id"] == "D#0" and hit["evidence_found"] == "exact"
    assert "핵심 근거" in hit["snippet"]
    norm = locate_evidence("다른  청크", texts)
    assert norm["chunk_id"] == "D#1" and norm["evidence_found"] == "normalized"
    assert locate_evidence("없는 문장", texts)["evidence_found"] == "not_found"
    assert locate_evidence("x", [])["evidence_found"] == "no_chunk"
