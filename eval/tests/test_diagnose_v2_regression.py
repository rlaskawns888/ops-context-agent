"""diagnose_v2_regression: valid_from 회귀, missing_governs 원인, Solution 회귀, drop 사유."""

from diagnose_v2_regression import (
    MG_APPLIES_ONLY,
    MG_DROPPED,
    MG_NONE,
    SOL_DROPPED,
    SOL_OTHER_EVIDENCE,
    classify_valid_from,
    diagnose,
    drop_subreason,
    find_date_sentences,
    governs_cause,
    header_date,
    match_gold_policies,
    split_sentences,
    supersedes_roles,
)
from eval_extraction import EvidenceMatcher, World

WORLD = World({"user_groups": [{"canonical_name": "외주", "aliases": ["외주 인력"]}]})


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


def pol(name, ug, effect, valid_from=None, evidence="근거", **kw):
    return {
        "name": name,
        "subject_group": ug,
        "effect": effect,
        "valid_from": valid_from,
        "valid_to": None,
        "evidence": evidence,
        **kw,
    }


def chunk(cid, entities=(), relations=(), policies=(), dropped=()):
    return {
        "chunk_id": cid,
        "doc_id": cid.split("#")[0],
        "result": {
            "chunk_id": cid,
            "entities": list(entities),
            "relations": list(relations),
            "policies": list(policies),
        },
        "dropped": list(dropped),
    }


# ---------------------------------------------------------------------------
# 날짜
# ---------------------------------------------------------------------------


def test_split_sentences_skips_header_and_header_date():
    text = "[guide | 2026-11-11 | 제목]\n2026년 1월 1일부터 적용합니다. 문의는 보안팀.\n"
    assert header_date(text) == "2026-11-11"
    assert split_sentences(text) == ["2026년 1월 1일부터 적용합니다.", "문의는 보안팀."]


def test_find_date_sentences_forms():
    sents = [
        ("c#0", "2026년 1월 1일부터 승인이 필요합니다."),
        ("c#0", "본 문서는 2026-01-01부터 적용됩니다."),
        ("c#1", "2026년에는 승인제로 바뀝니다."),
        ("c#1", "11월 1일 회의"),  # 1월 1일이 아님
        ("c#1", "2026년 3월 1일 공지"),  # 연도만 표기가 아님
    ]
    found = find_date_sentences("2026-01-01", sents)
    assert [f["forms"] for f in found] == [["korean"], ["numeric"], ["korean_year_only"]]
    assert find_date_sentences(None, sents) == []


def test_classify_valid_from():
    kor = [{"forms": ["korean"]}]
    year = [{"forms": ["korean_year_only"]}]
    num = [{"forms": ["numeric"]}]
    assert classify_valid_from(None, kor) == "a_v2_null_korean_date_in_text"
    assert classify_valid_from(None, year) == "a_v2_null_korean_date_in_text"
    assert classify_valid_from("2026-11-11", kor) == "b_v2_other_date"
    assert classify_valid_from(None, []) == "c_no_date_in_text"
    assert classify_valid_from(None, num) == "d_v2_null_numeric_date_in_text"


# ---------------------------------------------------------------------------
# missing_governs
# ---------------------------------------------------------------------------


def test_governs_cause():
    none = chunk("A#0", policies=[pol("P", "외주", "DENY")])
    assert governs_cause(none, "P")[0] == MG_NONE

    applies = chunk("A#0", relations=[rel("Policy", "P", "APPLIES_TO", "UserGroup", "외주")])
    assert governs_cause(applies, "P")[0] == MG_APPLIES_ONLY

    dropped = chunk(
        "A#0",
        dropped=[
            {
                "kind": "entity",
                "reason": "evidence_not_in_chunk",
                "detail": "x",
                "item": ent("Policy", "P"),
            },
            {
                "kind": "relation",
                "reason": "relation_endpoint_missing",
                "detail": "y",
                "item": rel("Policy", "P", "GOVERNS", "Permission", "R"),
            },
        ],
    )
    cause, rel_drops, ent_drops = governs_cause(dropped, "P")
    assert cause == MG_DROPPED
    assert rel_drops[0]["reason"] == "relation_endpoint_missing"
    assert ent_drops[0]["reason"] == "evidence_not_in_chunk"


def test_supersedes_roles_and_gold_policy_match():
    rels = [rel("Policy", "새 정책", "SUPERSEDES", "Policy", "옛 정책")]
    assert supersedes_roles(rels, "새 정책") == ["new"]
    assert supersedes_roles(rels, "옛 정책") == ["old"]
    assert supersedes_roles(rels, "기타") == []

    gold_pols = [
        ({}, pol("G-old", "외주", "DENY", "2025-01-01")),
        ({}, pol("G-new", "외주", "DENY", "2026-01-01")),
        ({}, pol("G-allow", "외주", "ALLOW")),
    ]
    # UserGroup alias 정규화 + valid_from으로 좁힘
    got = match_gold_policies(WORLD, pol("p", "외주 인력", "DENY", "2026-01-01"), gold_pols)
    assert [gp["name"] for _, gp in got] == ["G-new"]
    # valid_from이 어느 것과도 안 맞으면 후보 전부
    got = match_gold_policies(WORLD, pol("p", "외주", "DENY"), gold_pols)
    assert [gp["name"] for _, gp in got] == ["G-old", "G-new"]


# ---------------------------------------------------------------------------
# drop 세부 사유
# ---------------------------------------------------------------------------


def test_drop_subreason():
    text = "사용자1: 안녕하세요. 그리고 EDR은 보안팀이 운영합니다.\n'차단'은 오류입니다."
    assert drop_subreason("사용자1: 그리고 EDR은 보안팀이 운영합니다.", text) == [
        "speaker_prefix_added"
    ]
    assert drop_subreason('"차단"은 오류입니다.', text) == ["punct_or_space_diff"]
    assert drop_subreason("EDR은 보안팀이 관리합니다.", text, closest_f1=0.9) == ["minor_word_edit"]
    assert drop_subreason("전혀 다른 문장.", text, closest_f1=0.1) == ["paraphrased"]


# ---------------------------------------------------------------------------
# 종합
# ---------------------------------------------------------------------------


def test_diagnose_end_to_end():
    golds = {
        "K1": {
            "id": "K1",
            "scenario_type": "policy_revision",
            "entities": [ent("Policy", "신규"), ent("Permission", "P"), ent("UserGroup", "외주")],
            "relations": [rel("Policy", "신규", "GOVERNS", "Permission", "P")],
            "policies": [pol("신규", "외주", "DENY", "2026-01-01")],
        },
        "K2": {
            "id": "K2",
            "scenario_type": "tacit_fix",
            "entities": [
                ent("Error", "E-1", code="E-1"),
                ent("Solution", "재부팅", evidence="E-1 나면 재부팅 하면 됩니다"),
            ],
            "relations": [rel("Error", "E-1", "RESOLVED_BY", "Solution", "재부팅")],
        },
        "K3": {
            "id": "K3",
            "scenario_type": "tacit_fix",
            "entities": [
                ent("Solution", "캐시 삭제", evidence="캐시 지우고 다시 로그인 하면 됩니다")
            ],
        },
    }
    doc_gold = {"GD-1": ["K1"], "SL-1": ["K2"], "SL-2": ["K3"]}
    governs = rel("Policy", "신규", "GOVERNS", "Permission", "P")
    v1 = {
        "GD-1": [
            chunk(
                "GD-1#0",
                [ent("Policy", "신규"), ent("Permission", "P"), ent("UserGroup", "외주")],
                [governs],
                [pol("신규", "외주", "DENY", "2026-01-01")],
            )
        ],
        "SL-1": [
            chunk("SL-1#0", [ent("Solution", "재부팅", evidence="E-1 나면 재부팅 하면 됩니다")])
        ],
        "SL-2": [
            chunk(
                "SL-2#0", [ent("Solution", "캐시", evidence="캐시 지우고 다시 로그인 하면 됩니다")]
            )
        ],
    }
    v2 = {
        # valid_from 누락 + GOVERNS 누락 정책 하나 더
        "GD-1": [
            chunk(
                "GD-1#0",
                [ent("Policy", "신규"), ent("Permission", "P"), ent("UserGroup", "외주")],
                [governs],
                [pol("신규", "외주", "DENY"), pol("이전", "외주", "ALLOW")],
            )
        ],
        # 같은 이름 Solution, 다른 근거 문장
        "SL-1": [chunk("SL-1#0", [ent("Solution", "재부팅", evidence="껐다 켜니 됨")])],
        # Solution이 evidence 불일치로 버려짐
        "SL-2": [
            chunk(
                "SL-2#0",
                dropped=[
                    {
                        "kind": "entity",
                        "reason": "evidence_not_in_chunk",
                        "detail": "x",
                        "item": ent(
                            "Solution",
                            "캐시",
                            evidence="사용자1: 캐시 지우고 다시 로그인 하면 됩니다",
                        ),
                    },
                ],
            )
        ],
    }
    texts = {
        "GD-1#0": "[guide | 2026-07-01 | 정책]\n2026년 1월 1일부터 외주는 금지합니다.",
        "SL-1#0": "[slack | 2026-07-01 | E-1]\n사용자1: E-1 나면 재부팅 하면 됩니다. 껐다 켜니 됨",
        "SL-2#0": "[slack | 2026-07-01 | 캐시]\n사용자2: 음. 캐시 지우고 다시 로그인 하면 됩니다",
    }
    rep = diagnose(doc_gold, golds, v1, v2, texts, WORLD, matcher())
    s = rep["summary"]

    assert s["valid_from"]["v1_agree_v2_disagree"] == 1
    assert s["valid_from"]["by_category"] == {"a_v2_null_korean_date_in_text": 1}
    assert s["valid_from"]["gold_policy_transitions_v1_to_v2"] == {"agree->disagree": 1}
    item = rep["valid_from_regressions"][0]
    assert item["gold_date_sentences"][0]["sentence"] == "2026년 1월 1일부터 외주는 금지합니다."

    assert s["missing_governs"]["total"] == 1
    mg = rep["missing_governs"][0]
    assert mg["policy_name"] == "이전"
    assert mg["cause"] == MG_NONE
    assert mg["in_v1"]["same_name"] is False

    assert s["solution"]["v1_tp_v2_fn"] == 2
    by_doc = {x["doc_id"]: x for x in rep["solution_regressions"]}
    assert by_doc["SL-1"]["cause"] == SOL_OTHER_EVIDENCE
    assert by_doc["SL-1"]["v2_candidates"][0]["name"] == "재부팅"
    assert by_doc["SL-2"]["cause"] == SOL_DROPPED

    assert s["evidence_drops"]["total"] == 1
    assert s["evidence_drops"]["solution_related"] == 1
    assert rep["evidence_drops"][0]["subreason"] == ["speaker_prefix_added"]
