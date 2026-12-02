"""eval_extraction: 매칭 규칙(alias·code·evidence·관계 치환·정책)과 SL-0003/K005 재현."""

import json

import pytest

from eval_extraction import (
    EvidenceMatcher,
    World,
    aggregate,
    evaluate_doc,
    kiwi_tokenizer,
    main,
    norm_name,
    token_f1,
)

WORLD = World(
    {
        "systems": [
            {"canonical_name": "VPN", "aliases": ["사내 VPN", "원격접속"]},
            {"canonical_name": "MFA", "aliases": ["다중 인증", "2차 인증"]},
            {"canonical_name": "운영DB", "aliases": ["운영 데이터베이스"]},
        ],
        "teams": [{"canonical_name": "보안운영팀", "aliases": ["보안팀"]}],
        "user_groups": [{"canonical_name": "외주", "aliases": ["외주 인력", "협력사 인력"]}],
        "permissions": [{"canonical_name": "운영DB WRITE", "aliases": ["운영DB 쓰기 권한"]}],
    }
)


def ws_matcher() -> EvidenceMatcher:
    """결정적인 테스트용: 공백 토큰화."""
    return EvidenceMatcher(lambda s: s.replace(".", "").split())


def ent(type_, name, evidence="근거", aliases=(), **kw):
    return {
        "type": type_,
        "canonical_name": name,
        "aliases": list(aliases),
        "evidence": evidence,
        **kw,
    }


def rel(st, sn, rt, tt, tn, evidence="근거"):
    return {
        "source_type": st,
        "source_name": sn,
        "relation_type": rt,
        "target_type": tt,
        "target_name": tn,
        "evidence": evidence,
    }


def gold(gid="K900", entities=(), relations=(), policies=(), scenario="tacit_fix"):
    return {
        "id": gid,
        "scenario_type": scenario,
        "entities": list(entities),
        "relations": list(relations),
        "policies": list(policies),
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


def counts(c):
    return (c.tp, c.fp, c.fn)


# ---------------------------------------------------------------------------
# 엔티티 매칭
# ---------------------------------------------------------------------------


def test_name_matches_gold_alias_and_world_alias_with_space_case_normalization():
    g = gold(
        entities=[
            ent("System", "VPN", aliases=["사내 VPN"]),
            ent("Team", "보안운영팀"),
            ent("Error", "MFA 인증 실패", aliases=["2차 인증 실패"], code=None),
        ]
    )
    pred = chunk(
        "SL-1#0",
        entities=[
            ent("System", "원격접속"),  # world alias → VPN
            ent("Team", "보안팀"),  # world alias → 보안운영팀
            ent("Error", "2차인증  실패", code=None),  # gold alias, 공백 차이
        ],
    )
    r = evaluate_doc("SL-1", [g], [pred], WORLD, ws_matcher())
    assert {t: counts(c) for t, c in r.entity_counts.items()} == {
        "System": (1, 0, 0),
        "Team": (1, 0, 0),
        "Error": (1, 0, 0),
    }


def test_norm_name_ignores_whitespace():
    assert norm_name("메일 외부발송") == norm_name("메일외부발송")
    assert norm_name(" 메일\t외부  발송 ") == norm_name("메일외부발송")


def test_world_mapping_ignores_whitespace_in_alias_lookup():
    world = World(
        {"permissions": [{"canonical_name": "메일 외부발송", "aliases": ["외부 메일 발송 권한"]}]}
    )
    assert world.canon("Permission", "메일외부발송") == "메일 외부발송"
    assert world.canon("Permission", "외부메일발송권한") == "메일 외부발송"
    assert world.key_name("Permission", "메일외부발송") == world.key_name(
        "Permission", "메일 외부발송"
    )


def test_error_matches_by_code_even_if_name_differs():
    g = gold(entities=[ent("Error", "E-102", code="E-102")])
    ok = chunk("SL-1#0", entities=[ent("Error", "VPN 연결 끊김", code="e102")])
    bad = chunk("SL-1#0", entities=[ent("Error", "E-102", code="E-103")])
    assert counts(evaluate_doc("SL-1", [g], [ok], WORLD, ws_matcher()).entity_counts["Error"]) == (
        1,
        0,
        0,
    )
    # 양쪽에 code가 있으면 이름이 같아도 code로 판정
    assert counts(evaluate_doc("SL-1", [g], [bad], WORLD, ws_matcher()).entity_counts["Error"]) == (
        0,
        1,
        1,
    )


def test_error_without_code_falls_back_to_name():
    g = gold(entities=[ent("Error", "E-102", code="E-102")])
    pred = chunk("SL-1#0", entities=[ent("Error", "E-102", code=None)])
    assert counts(
        evaluate_doc("SL-1", [g], [pred], WORLD, ws_matcher()).entity_counts["Error"]
    ) == (
        1,
        0,
        0,
    )


def _solution(name, evidence, kt="tacit"):
    return ent(
        "Solution", name, evidence, steps=["x"], knowledge_type=kt, valid_from=None, valid_to=None
    )


def test_solution_matches_by_evidence_containment():
    g = gold(
        entities=[_solution("PC 재부팅", "E-102가 뜨면 PC를 재부팅하고 다시 접속하면 됩니다.")]
    )
    pred = chunk("SL-1#0", entities=[_solution("재부팅 조치", "PC를  재부팅하고 다시 접속하면")])
    r = evaluate_doc("SL-1", [g], [pred], WORLD, ws_matcher())
    assert counts(r.entity_counts["Solution"]) == (1, 0, 0)
    assert r.borderlines == []


def test_solution_matches_via_resolved_by_relation_evidence():
    g = gold(
        entities=[
            ent("Error", "E-102", code="E-102"),
            _solution("PC 재부팅", "재부팅하면 대부분 바로 해결됩니다."),
        ],
        relations=[rel("Error", "E-102", "RESOLVED_BY", "Solution", "PC 재부팅")],
    )
    pred = chunk(
        "SL-1#0",
        entities=[
            ent("Error", "E-102", code="E-102"),
            _solution("재부팅", "전혀 다른 문장"),
        ],
        relations=[
            rel(
                "Error",
                "E-102",
                "RESOLVED_BY",
                "Solution",
                "재부팅",
                "재부팅하면 대부분 바로 해결됩니다.",
            )
        ],
    )
    r = evaluate_doc("SL-1", [g], [pred], WORLD, ws_matcher())
    assert counts(r.entity_counts["Solution"]) == (1, 0, 0)
    # 관계도 예측 이름(재부팅)이 gold canonical(PC 재부팅)으로 바뀌어 일치
    assert counts(r.relation_counts["RESOLVED_BY"]) == (1, 0, 0)


def test_solution_f1_threshold_and_borderline():
    gold_ev = "a b c d e f g h i j"
    g = gold(entities=[_solution("S", gold_ev)])
    # 7/10 겹침 → F1 0.7 (일치)
    hit = chunk("SL-1#0", entities=[_solution("P", "a b c d e f g x y z")])
    # 5/10 겹침 → F1 0.5 (불일치, 경계 사례)
    border = chunk("SL-1#0", entities=[_solution("P", "a b c d e v w x y z")])
    # 2/10 → 불일치, 경계 아님
    miss = chunk("SL-1#0", entities=[_solution("P", "a b s t u v w x y z")])
    r_hit = evaluate_doc("SL-1", [g], [hit], WORLD, ws_matcher())
    r_border = evaluate_doc("SL-1", [g], [border], WORLD, ws_matcher())
    r_miss = evaluate_doc("SL-1", [g], [miss], WORLD, ws_matcher())
    assert counts(r_hit.entity_counts["Solution"]) == (1, 0, 0)
    assert counts(r_border.entity_counts["Solution"]) == (0, 1, 1)
    assert [b.f1 for b in r_border.borderlines] == [0.5]
    assert counts(r_miss.entity_counts["Solution"]) == (0, 1, 1)
    assert r_miss.borderlines == []


def test_knowledge_type_agreement_on_matched_solutions():
    g = gold(entities=[_solution("S", "가이드 절차대로 처리합니다", kt="official")])
    pred = chunk("SL-1#0", entities=[_solution("P", "가이드 절차대로 처리합니다", kt="tacit")])
    r = evaluate_doc("SL-1", [g], [pred], WORLD, ws_matcher())
    assert [(k["gold"], k["pred"], k["agree"]) for k in r.knowledge_type] == [
        ("official", ["tacit"], False)
    ]
    report = aggregate([r], {"K900": "tacit_fix"})
    assert report["knowledge_type_agreement"] == {"agree": 0, "total": 1, "rate": 0.0}
    assert report["error_patterns"]["knowledge_type_mismatch"] == {"official->tacit": 1}


def test_token_f1_with_kiwi_morphemes():
    tok = kiwi_tokenizer()
    same = "MFA 시스템은 보안운영팀이 운영하고 있습니다."
    assert token_f1(tok(same), tok(same)) == pytest.approx(1.0)
    # 조사·어미 차이는 형태소 단위라 대부분 겹친다
    assert token_f1(tok(same), tok("MFA 시스템을 보안운영팀이 운영합니다")) >= 0.6


# ---------------------------------------------------------------------------
# 관계·정책
# ---------------------------------------------------------------------------


def test_relation_names_replaced_by_entity_matching_and_fn_classified():
    g = gold(
        entities=[ent("System", "VPN"), ent("System", "MFA"), ent("Team", "보안운영팀")],
        relations=[
            rel("System", "VPN", "DEPENDS_ON", "System", "MFA"),
            rel("System", "MFA", "OWNED_BY", "Team", "보안운영팀"),
        ],
    )
    pred = chunk(
        "SL-1#0",
        entities=[ent("System", "사내 VPN"), ent("System", "다중 인증"), ent("Team", "보안팀")],
        relations=[rel("System", "사내 VPN", "DEPENDS_ON", "System", "다중 인증")],
    )
    r = evaluate_doc("SL-1", [g], [pred], WORLD, ws_matcher())
    assert counts(r.relation_counts["DEPENDS_ON"]) == (1, 0, 0)
    assert counts(r.relation_counts["OWNED_BY"]) == (0, 0, 1)
    assert [p["cause"] for p in r.relation_fn_patterns] == ["entities_matched_relation_missing"]


def _policy(name, group, effect, valid_from=None):
    return {
        "name": name,
        "subject_group": group,
        "system_name": "운영DB",
        "level": "WRITE",
        "effect": effect,
        "conditions": None,
        "valid_from": valid_from,
        "valid_to": None,
        "evidence": "근거",
    }


def test_policy_matches_on_group_permission_effect_after_world_normalization():
    g = gold(
        entities=[
            ent("UserGroup", "외주", kind="employment"),
            ent("Permission", "운영DB WRITE", system_name="운영DB", level="WRITE"),
            ent("Policy", "외주 운영DB 쓰기 금지", valid_from=None, valid_to=None),
        ],
        relations=[rel("Policy", "외주 운영DB 쓰기 금지", "GOVERNS", "Permission", "운영DB WRITE")],
        policies=[_policy("외주 운영DB 쓰기 금지", "외주", "DENY", "2025-01-01")],
        scenario="policy",
    )
    pred = chunk(
        "GD-1#0",
        entities=[
            ent("UserGroup", "외주 인력", kind="employment"),
            ent("Permission", "운영DB 쓰기 권한", system_name="운영DB", level="WRITE"),
            ent("Policy", "협력사 운영DB 쓰기 제한", valid_from=None, valid_to=None),
        ],
        relations=[
            rel("Policy", "협력사 운영DB 쓰기 제한", "GOVERNS", "Permission", "운영DB 쓰기 권한")
        ],
        policies=[_policy("협력사 운영DB 쓰기 제한", "협력사 인력", "DENY", "2025-02-01")],
    )
    r = evaluate_doc("GD-1", [g], [pred], WORLD, ws_matcher())
    assert counts(r.policy_counts) == (1, 0, 0)
    assert r.valid_from == {"disagree": 1}
    assert r.policy_permission_path == {"governs": 1}

    wrong_effect = chunk(
        "GD-1#0",
        entities=pred["result"]["entities"],
        relations=pred["result"]["relations"],
        policies=[_policy("협력사 운영DB 쓰기 제한", "외주", "ALLOW")],
    )
    assert counts(evaluate_doc("GD-1", [g], [wrong_effect], WORLD, ws_matcher()).policy_counts) == (
        0,
        1,
        1,
    )


# ---------------------------------------------------------------------------
# 문서 합집합·SL-0003/K005 재현
# ---------------------------------------------------------------------------

K005 = gold(
    "K005",
    scenario="multihop",
    entities=[
        ent("System", "VPN", aliases=["사내 VPN", "원격접속"]),
        ent("System", "MFA", aliases=["다중 인증", "2차 인증", "OTP 인증"]),
        ent("Team", "보안운영팀", aliases=["보안운영", "보안팀"]),
        ent("Error", "MFA 인증 실패", aliases=["2차 인증 실패", "MFA 승인 실패"], code=None),
    ],
    relations=[
        rel("System", "VPN", "DEPENDS_ON", "System", "MFA"),
        rel("System", "MFA", "OWNED_BY", "Team", "보안운영팀"),
        rel("Error", "MFA 인증 실패", "OCCURS_IN", "System", "MFA"),
    ],
)

SL_0003 = chunk(
    "SL-0003#0",
    entities=[
        ent("System", "VPN", aliases=["원격접속"]),
        ent("System", "MFA"),
        ent("Error", "MFA 인증 실패", code=None),
        ent("Team", "보안운영팀"),
    ],
    relations=[
        rel("System", "VPN", "DEPENDS_ON", "System", "MFA"),
        rel("Error", "MFA 인증 실패", "OCCURS_IN", "System", "VPN"),
        rel("System", "MFA", "OWNED_BY", "Team", "보안운영팀"),
    ],
)


def test_sl0003_k005_entities_4_of_4_relations_2_of_3():
    r = evaluate_doc("SL-0003", [K005], [SL_0003], WORLD, ws_matcher())
    report = aggregate([r], {"K005": "multihop"})
    ents, rels = report["entities"]["overall"], report["relations"]["overall"]
    assert (ents["tp"], ents["fp"], ents["fn"]) == (4, 0, 0)
    assert (rels["tp"], rels["fp"], rels["fn"]) == (2, 1, 1)
    assert report["error_patterns"]["relation_fn_causes"] == {"target_wrong": 1}
    assert report["error_patterns"]["relation_target_wrong_by_type"] == {"OCCURS_IN": 1}
    assert report["recall_by_scenario"]["multihop"]["all"] == {
        "tp": 6,
        "total": 7,
        "recall": 0.8571,
    }


def test_doc_union_over_chunks_and_gold_ids():
    k1 = gold("K1", entities=[ent("System", "VPN")], scenario="tacit_fix")
    k2 = gold("K2", entities=[ent("System", "VPN"), ent("System", "MFA")], scenario="multihop")
    chunks = [
        chunk("MN-1#0", entities=[ent("System", "VPN")]),
        chunk("MN-1#1", entities=[ent("System", "사내 VPN"), ent("System", "MFA")]),
    ]
    r = evaluate_doc("MN-1", [k1, k2], chunks, WORLD, ws_matcher())
    assert counts(r.entity_counts["System"]) == (2, 0, 0)
    assert counts(r.scenario["K1"]["entities"]) == (1, 0, 0)
    assert counts(r.scenario["K2"]["entities"]) == (2, 0, 0)


def test_main_writes_versioned_results_and_fp_samples(tmp_path, monkeypatch):
    import eval_extraction

    monkeypatch.setattr(eval_extraction, "kiwi_tokenizer", lambda: str.split)
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    import yaml

    (gold_dir / "K005.yaml").write_text(yaml.safe_dump(K005, allow_unicode=True), encoding="utf-8")
    doc_gold = tmp_path / "doc_gold.jsonl"
    doc_gold.write_text(
        json.dumps({"doc_id": "SL-0003", "gold_ids": ["K005"]})
        + "\n"
        + json.dumps({"doc_id": "SL-0100", "gold_ids": []})
        + "\n",
        encoding="utf-8",
    )
    world = tmp_path / "world.yaml"
    world.write_text("systems: []\n", encoding="utf-8")
    ext = tmp_path / "extract"
    ext.mkdir()
    (ext / "extractions.jsonl").write_text(
        json.dumps(SL_0003, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    out = tmp_path / "results"

    main(
        [
            "--doc-gold", str(doc_gold),
            "--gold-dir", str(gold_dir),
            "--world", str(world),
            "--extract-dir", str(ext),
            "--out-dir", str(out),
        ]
    )  # fmt: skip

    from ingest.extract_prompt import EXTRACT_PROMPT_VERSION

    report = json.loads((out / f"extraction_{EXTRACT_PROMPT_VERSION}.json").read_text("utf-8"))
    samples = json.loads(
        (out / f"extraction_{EXTRACT_PROMPT_VERSION}_fp_samples.json").read_text("utf-8")
    )
    assert report["docs"]["evaluated"] == 1
    assert report["relations"]["overall"]["tp"] == 2
    assert "하한값" in report["note"]
    assert [s["kind"] for s in samples["samples"]] == ["relations"]


# ---------------------------------------------------------------------------
# Policy 엔티티: 정책 키 매칭
# ---------------------------------------------------------------------------


def _revision_gold():
    """같은 키 (외주, 운영DB WRITE, DENY)의 정책 2개를 valid_from으로 구분하는 개정 gold."""
    old, new = "외주 운영DB 쓰기 금지 (2025-01-01)", "외주 운영DB 쓰기 금지 (2026-01-01)"
    return gold(
        entities=[
            ent("UserGroup", "외주", kind="employment"),
            ent("Permission", "운영DB WRITE", system_name="운영DB", level="WRITE"),
            ent("Policy", old, valid_from="2025-01-01", valid_to="2025-12-31"),
            ent("Policy", new, valid_from="2026-01-01", valid_to=None),
        ],
        relations=[
            rel("Policy", old, "GOVERNS", "Permission", "운영DB WRITE"),
            rel("Policy", new, "GOVERNS", "Permission", "운영DB WRITE"),
            rel("Policy", new, "APPLIES_TO", "UserGroup", "외주"),
            rel("Policy", new, "SUPERSEDES", "Policy", old),
        ],
        policies=[
            _policy(old, "외주", "DENY", "2025-01-01"),
            _policy(new, "외주", "DENY", "2026-01-01"),
        ],
        scenario="policy_revision",
    )


def test_policy_entity_matched_by_policy_key_and_valid_from_with_relations_renamed():
    a, b = "협력사 쓰기 제한 구정책", "협력사 쓰기 제한 신정책"
    pred = chunk(
        "GD-1#0",
        entities=[
            ent("UserGroup", "외주 인력", kind="employment"),
            ent("Permission", "운영DB 쓰기 권한", system_name="운영DB", level="WRITE"),
            ent("Policy", a, valid_from="2025-01-01", valid_to=None),
            ent("Policy", b, valid_from="2026-01-01", valid_to=None),
        ],
        relations=[
            # 순서를 일부러 뒤집어도 valid_from으로 올바른 gold에 짝지어진다
            rel("Policy", b, "GOVERNS", "Permission", "운영DB 쓰기 권한"),
            rel("Policy", a, "GOVERNS", "Permission", "운영DB 쓰기 권한"),
            rel("Policy", b, "APPLIES_TO", "UserGroup", "외주 인력"),
            rel("Policy", b, "SUPERSEDES", "Policy", a),
        ],
        policies=[
            _policy(b, "외주 인력", "DENY", "2026-01-01"),
            _policy(a, "외주 인력", "DENY", "2025-01-01"),
        ],
    )
    r = evaluate_doc("GD-1", [_revision_gold()], [pred], WORLD, ws_matcher())
    assert counts(r.entity_counts["Policy"]) == (2, 0, 0)
    assert counts(r.policy_counts) == (2, 0, 0)
    assert r.valid_from == {"agree": 2}
    assert {t: counts(c) for t, c in r.relation_counts.items()} == {
        "GOVERNS": (2, 0, 0),
        "APPLIES_TO": (1, 0, 0),
        "SUPERSEDES": (1, 0, 0),
    }


def test_policy_entity_with_wrong_valid_from_still_matches_by_key_but_disagrees():
    g = _revision_gold()
    pred = chunk(
        "GD-1#0",
        entities=[
            ent("UserGroup", "외주", kind="employment"),
            ent("Permission", "운영DB WRITE", system_name="운영DB", level="WRITE"),
            ent("Policy", "쓰기 금지", valid_from=None, valid_to=None),
        ],
        relations=[rel("Policy", "쓰기 금지", "GOVERNS", "Permission", "운영DB WRITE")],
        policies=[_policy("쓰기 금지", "외주", "DENY", "2027-01-01")],
    )
    r = evaluate_doc("GD-1", [g], [pred], WORLD, ws_matcher())
    assert counts(r.policy_counts) == (1, 0, 1)
    assert r.valid_from == {"disagree": 1}
    assert counts(r.entity_counts["Policy"]) == (1, 0, 1)


def test_policy_without_governs_is_mismatch_and_counted_as_pattern():
    g = _revision_gold()
    pred = chunk(
        "GD-1#0",
        entities=[
            ent("UserGroup", "외주", kind="employment"),
            ent("Policy", "외주 운영DB 쓰기 금지 (2026-01-01)", valid_from=None, valid_to=None),
        ],
        relations=[],
        policies=[_policy("외주 운영DB 쓰기 금지 (2026-01-01)", "외주", "DENY", "2026-01-01")],
    )
    r = evaluate_doc("GD-1", [g], [pred], WORLD, ws_matcher())
    # system_name·level이 gold와 같아도 GOVERNS가 없으면 불일치, 이름이 같아도 Policy 엔티티 불일치
    assert counts(r.policy_counts) == (0, 1, 2)
    assert counts(r.entity_counts["Policy"]) == (0, 1, 2)
    assert r.policy_permission_path == {"missing_governs": 1}
    report = aggregate([r], {"K900": "policy_revision"})
    assert report["error_patterns"]["policy_missing_governs"] == 1
