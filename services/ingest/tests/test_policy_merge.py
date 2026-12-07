"""정책 병합·개정 처리(8-2) 테스트. LLM·DB를 호출하지 않는다."""

import json
from pathlib import Path
from typing import Any

import pytest

from ingest.config import IngestSettings
from ingest.policy_merge import (
    ChunkInfo,
    PolicyMergeError,
    base_name,
    date_supported,
    dates_in,
    merge_policies,
    policy_id,
)
from ingest.run import run_step

WORLD_PATH = Path(__file__).resolve().parents[3] / "data" / "world" / "world.yaml"


def pol(
    cid: str,
    name: str,
    group: str = "외주",
    effect: str = "DENY",
    valid_from: str | None = None,
    valid_to: str | None = None,
) -> dict[str, Any]:
    """8-1 policies.jsonl 레코드."""
    return {
        "chunk_id": cid,
        "doc_id": cid.split("#")[0],
        "name": name,
        "subject_group": group,
        "system_name": "운영DB",
        "level": "WRITE",
        "effect": effect,
        "conditions": None,
        "valid_from": valid_from,
        "valid_to": valid_to,
        "evidence": f"{name} 근거",
    }


def prel(cid: str, src: str, rtype: str, tgt: str) -> dict[str, Any]:
    """8-1 policy_relations.jsonl 행."""
    ttype = {"GOVERNS": "Permission", "APPLIES_TO": "UserGroup", "SUPERSEDES": "Policy"}[rtype]
    return {
        "chunk_id": cid,
        "doc_id": cid.split("#")[0],
        "source_type": "Policy",
        "source": src,
        "relation_type": rtype,
        "target_type": ttype,
        "target": tgt,
        "evidence": f"{src} {rtype} {tgt}",
    }


def gov(cid: str, name: str, perm: str = "운영DB 쓰기") -> dict[str, Any]:
    return prel(cid, name, "GOVERNS", perm)


def merge(policies, rels, chunks: dict[str, ChunkInfo] | None = None):
    """chunks를 안 주면 레코드 날짜가 모두 본문에 적힌 청크를 만든다."""
    if chunks is None:
        bodies: dict[str, list[str]] = {}
        for p in policies:
            bodies.setdefault(p["chunk_id"], []).extend(
                d for d in (p["valid_from"], p["valid_to"]) if d
            )
        chunks = {
            cid: ChunkInfo(f"[guide | 2020-01-01 | 제목]\n본문 {' '.join(ds)}", "2020-01-01")
            for cid, ds in bodies.items()
        }
    return merge_policies(policies, rels, chunks)


def by_name(policies: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {p["canonical_name"]: p for p in policies}


# ---------------------------------------------------------------------------
# 1. 권한 연결


def test_policy_without_governs_excluded_and_other_chunk_not_used():
    policies = [pol("GD-001#0", "외주 DB 금지"), pol("GD-002#0", "외주 DB 금지")]
    rels = [gov("GD-001#0", "외주 DB 금지")]  # GD-002#0에는 GOVERNS 없음
    out = merge(policies, rels)
    assert out.report["missing_governs"] == [{"chunk_id": "GD-002#0", "name": "외주 DB 금지"}]
    [p] = out.policies
    assert [o["chunk_id"] for o in p["occurrences"]] == ["GD-001#0"]
    assert out.report["merged_policies"] == 1


def test_multiple_governs_split_per_permission():
    policies = [
        pol("GD-001#0", "외주 DB 금지"),
        pol("GD-002#0", "외주 개발DB 금지"),
        pol("GD-003#0", "외주 개발DB 금지"),
    ]
    rels = [
        gov("GD-001#0", "외주 DB 금지", "운영DB 쓰기"),
        gov("GD-001#0", "외주 DB 금지", "개발DB 쓰기"),
        gov("GD-002#0", "외주 개발DB 금지", "개발DB 쓰기"),
        gov("GD-003#0", "외주 개발DB 금지", "개발DB 쓰기"),
    ]
    out = merge(policies, rels)
    ps = {p["permission"]: p for p in out.policies}
    assert sorted(ps) == ["개발DB 쓰기", "운영DB 쓰기"]
    assert ps["운영DB 쓰기"]["canonical_name"] == "외주 DB 금지"
    assert ps["개발DB 쓰기"]["canonical_name"] == "외주 개발DB 금지"
    assert [o["chunk_id"] for o in ps["개발DB 쓰기"]["occurrences"]] == [
        "GD-001#0",
        "GD-002#0",
        "GD-003#0",
    ]
    assert out.report["split_records"] == 1


def test_split_with_same_name_fails_on_duplicate():
    policies = [pol("GD-001#0", "외주 DB 금지")]
    rels = [
        gov("GD-001#0", "외주 DB 금지", "운영DB 쓰기"),
        gov("GD-001#0", "외주 DB 금지", "개발DB 쓰기"),
    ]
    with pytest.raises(PolicyMergeError):
        merge(policies, rels)


def test_subject_group_wins_over_applies_to_and_mismatch_logged():
    policies = [pol("GD-001#0", "외주 DB 금지", group="외주")]
    rels = [
        gov("GD-001#0", "외주 DB 금지"),
        prel("GD-001#0", "외주 DB 금지", "APPLIES_TO", "정규직"),
    ]
    out = merge(policies, rels)
    assert out.policies[0]["user_group"] == "외주"
    assert out.report["subject_group_mismatch"] == [
        {
            "chunk_id": "GD-001#0",
            "name": "외주 DB 금지",
            "subject_group": "외주",
            "applies_to": "정규직",
        }
    ]
    applies = [r for r in out.relations if r["relation_type"] == "APPLIES_TO"]
    assert [(r["target"], r["occurrences"]) for r in applies] == [("외주", [])]


# ---------------------------------------------------------------------------
# 2. 병합 키


def test_same_key_merges_keeping_all_occurrences_and_deterministic_id():
    policies = [
        pol("GD-001#0", "외주 DB 금지", valid_from="2025-01-01"),
        pol("SL-0001#0", "외주 운영DB 쓰기 금지", valid_from="2025-01-01"),
        pol("SL-0002#0", "외주 DB 금지", valid_from="2025-01-01"),
    ]
    rels = [gov(p["chunk_id"], p["name"]) for p in policies]
    [p] = merge(policies, rels).policies
    assert p["policy_id"] == policy_id(("외주", "운영DB 쓰기", "DENY", "2025-01-01"))
    assert len(p["policy_id"]) == 16
    assert p["canonical_name"] == "외주 DB 금지"  # 최빈 이름
    assert [(o["chunk_id"], o["name"]) for o in p["occurrences"]] == [
        ("GD-001#0", "외주 DB 금지"),
        ("SL-0001#0", "외주 운영DB 쓰기 금지"),
        ("SL-0002#0", "외주 DB 금지"),
    ]


def test_name_tie_takes_lexicographic_first():
    policies = [pol("GD-001#0", "나 정책"), pol("GD-002#0", "가 정책")]
    [p] = merge(policies, [gov(p["chunk_id"], p["name"]) for p in policies]).policies
    assert p["canonical_name"] == "가 정책"


def test_null_date_merges_into_single_dated_version():
    policies = [pol("GD-001#0", "A", valid_from="2025-03-01"), pol("SL-0001#0", "A")]
    out = merge(policies, [gov(p["chunk_id"], p["name"]) for p in policies])
    [p] = out.policies
    assert p["valid_from"] == "2025-03-01"
    assert len(p["occurrences"]) == 2
    assert out.report["ambiguous_null_date"] == []


def test_null_dates_merge_together_when_no_dated_version():
    policies = [pol("GD-001#0", "A"), pol("SL-0001#0", "A"), pol("SL-0002#0", "B", effect="ALLOW")]
    out = merge(policies, [gov(p["chunk_id"], p["name"]) for p in policies])
    keys = sorted((p["effect"], p["valid_from"], len(p["occurrences"])) for p in out.policies)
    assert keys == [("ALLOW", None, 1), ("DENY", None, 2)]


def test_null_date_with_multiple_dated_versions_is_ambiguous():
    policies = [
        pol("GD-001#0", "A", valid_from="2025-01-01"),
        pol("GD-002#0", "B", valid_from="2026-01-01"),
        pol("SL-0001#0", "C"),
    ]
    out = merge(policies, [gov(p["chunk_id"], p["name"]) for p in policies])
    assert [(a["chunk_id"], a["dated_versions"]) for a in out.report["ambiguous_null_date"]] == [
        ("SL-0001#0", ["2025-01-01", "2026-01-01"])
    ]
    assert sorted(len(p["occurrences"]) for p in out.policies) == [1, 1, 1]
    assert {p["valid_from"] for p in out.policies} == {"2025-01-01", "2026-01-01", None}


# ---------------------------------------------------------------------------
# 3. 이름


def test_versions_get_date_suffix():
    policies = [
        pol("GD-001#0", "외주 DB 승인", effect="REQUIRE_APPROVAL", valid_from="2026-01-01"),
        pol("GD-001#0", "외주 DB 허용 (2025-01-01)", effect="ALLOW", valid_from="2025-01-01"),
        pol("GD-002#0", "외주 DB 금지"),
        pol("GD-003#0", "정규직 DB 허용", group="정규직", effect="ALLOW"),
    ]
    out = merge(policies, [gov(p["chunk_id"], p["name"]) for p in policies])
    assert sorted(by_name(out.policies)) == [
        "외주 DB 금지 (시행일 미상)",
        "외주 DB 승인 (2026-01-01)",
        "외주 DB 허용 (2025-01-01)",  # 이미 같은 접미사가 있으면 다시 붙이지 않는다
        "정규직 DB 허용",  # 버전 1개면 그대로
    ]


def test_duplicate_canonical_name_fails():
    policies = [pol("GD-001#0", "같은 이름"), pol("GD-002#0", "같은 이름", group="정규직")]
    with pytest.raises(PolicyMergeError, match="같은 이름"):
        merge(policies, [gov(p["chunk_id"], p["name"]) for p in policies])


# ---------------------------------------------------------------------------
# 4·5. SUPERSEDES, valid_to


def _revision(old_valid_to: str | None = None, new_from: str | None = "2026-01-01"):
    policies = [
        pol("GD-003#0", "신규", effect="REQUIRE_APPROVAL", valid_from=new_from),
        pol("GD-003#0", "이전", effect="ALLOW", valid_from="2024-01-01", valid_to=old_valid_to),
    ]
    rels = [gov("GD-003#0", "신규"), gov("GD-003#0", "이전")]
    return policies, rels + [prel("GD-003#0", "신규", "SUPERSEDES", "이전")]


def test_valid_to_is_new_valid_from_minus_one_day():
    out = merge(*_revision())
    ps = {p["effect"]: p for p in out.policies}
    assert ps["ALLOW"]["valid_to"] == "2025-12-31"
    assert ps["REQUIRE_APPROVAL"]["valid_to"] is None
    [sup] = [r for r in out.relations if r["relation_type"] == "SUPERSEDES"]
    assert (sup["source"], sup["target"]) == (
        ps["REQUIRE_APPROVAL"]["policy_id"],
        ps["ALLOW"]["policy_id"],
    )
    assert out.report["supersedes"]["used"] == 1
    assert out.report["valid_to"]["llm_mismatch"] == []
    assert out.report["unlinked_versions"]["count"] == 0


def test_computed_valid_to_overrides_llm_value():
    out = merge(*_revision(old_valid_to="2025-06-30"))
    old = next(p for p in out.policies if p["effect"] == "ALLOW")
    assert old["valid_to"] == "2025-12-31"
    [diff] = out.report["valid_to"]["llm_mismatch"]
    assert (diff["llm"], diff["computed"]) == ("2025-06-30", "2025-12-31")
    assert [o["valid_to"] for o in old["occurrences"]] == ["2025-06-30"]  # 원래 값은 보존


def test_new_without_valid_from_not_computed():
    out = merge(*_revision(old_valid_to="2025-06-30", new_from=None))
    old = next(p for p in out.policies if p["effect"] == "ALLOW")
    assert old["valid_to"] == "2025-06-30"
    assert len(out.report["valid_to"]["new_valid_from_missing"]) == 1


def test_invalid_period_logged():
    policies, rels = _revision(new_from="2023-06-01")
    out = merge(policies, rels)
    [bad] = out.report["valid_to"]["invalid_period"]
    assert (bad["valid_from"], bad["valid_to"]) == ("2024-01-01", "2023-05-31")


def test_supersedes_bidirectional_conflict_dropped():
    policies, rels = _revision(new_from=None)  # null 버전은 추론으로 다시 잇지 않는다
    rels.append(prel("GD-003#0", "이전", "SUPERSEDES", "신규"))
    out = merge(policies, rels)
    assert [r for r in out.relations if r["relation_type"] == "SUPERSEDES"] == []
    assert out.report["supersedes"]["dropped"]["conflict"] == 2
    assert len(out.report["supersedes"]["conflicts"]) == 1
    assert next(p for p in out.policies if p["effect"] == "ALLOW")["valid_to"] is None
    assert out.report["unlinked_versions"]["count"] == 1


def test_conflicting_pair_with_dates_is_reinferred():
    policies, rels = _revision()
    rels.append(prel("GD-003#0", "이전", "SUPERSEDES", "신규"))
    out = merge(policies, rels)
    [sup] = [r for r in out.relations if r["relation_type"] == "SUPERSEDES"]
    assert sup["inferred"] is True
    assert out.report["supersedes"]["dropped"]["conflict"] == 2
    assert next(p for p in out.policies if p["effect"] == "ALLOW")["valid_to"] == "2025-12-31"


def test_supersedes_with_excluded_or_self_endpoint_dropped():
    policies, rels = _revision()
    policies.append(pol("GD-003#0", "GOVERNS 없음"))
    rels += [
        prel("GD-003#0", "신규", "SUPERSEDES", "GOVERNS 없음"),
        prel("GD-003#0", "신규", "SUPERSEDES", "없는 정책"),
        prel("GD-004#0", "신규", "SUPERSEDES", "이전"),  # 다른 청크 끝점은 쓰지 않는다
    ]
    out = merge(policies, rels)
    dropped = out.report["supersedes"]["dropped"]
    assert (dropped["excluded_endpoint"], dropped["unknown_endpoint"]) == (1, 2)
    assert out.report["supersedes"]["used"] == 1


def test_supersedes_self_reference_dropped():
    policies = [pol("GD-001#0", "A", valid_from="2025-01-01"), pol("SL-0001#0", "A2")]
    rels = [gov(p["chunk_id"], p["name"]) for p in policies]
    rels.append(prel("GD-001#0", "A", "SUPERSEDES", "A"))
    out = merge(policies, rels)
    assert out.report["supersedes"]["dropped"]["self_reference"] == 1
    assert [r for r in out.relations if r["relation_type"] == "SUPERSEDES"] == []


def test_inferred_supersedes_links_adjacent_dated_versions_only():
    policies = [
        pol("GD-001#0", "v1", effect="ALLOW", valid_from="2024-01-01"),
        pol("GD-002#0", "v2", effect="REQUIRE_APPROVAL", valid_from="2025-01-01"),
        pol("GD-003#0", "v3", effect="DENY", valid_from="2026-01-01"),
        pol("GD-004#0", "v0", effect="ALLOW"),  # null 날짜 (ALLOW 날짜 버전 1개 → v1에 병합)
        pol("GD-005#0", "vx", effect="DENY", valid_from="2023-03-01", group="정규직"),
    ]
    out = merge(policies, [gov(p["chunk_id"], p["name"]) for p in policies])
    ids = {p["valid_from"]: p["policy_id"] for p in out.policies if p["user_group"] == "외주"}
    sups = sorted(
        (r["source"], r["target"], r["inferred"])
        for r in out.relations
        if r["relation_type"] == "SUPERSEDES"
    )
    assert sups == sorted(
        [
            (ids["2025-01-01"], ids["2024-01-01"], True),
            (ids["2026-01-01"], ids["2025-01-01"], True),
        ]
    )  # v3→v1 같은 비인접 연결은 만들지 않는다
    valid_to = {p["valid_from"]: p["valid_to"] for p in out.policies if p["user_group"] == "외주"}
    assert valid_to == {"2024-01-01": "2024-12-31", "2025-01-01": "2025-12-31", "2026-01-01": None}
    assert out.report["supersedes"]["inferred"] == 2
    assert out.report["unlinked_versions"]["count"] == 0


def test_null_date_version_not_inferred():
    policies = [
        pol("GD-001#0", "날짜", effect="ALLOW", valid_from="2024-01-01"),
        pol("GD-002#0", "미상", effect="DENY"),
    ]
    out = merge(policies, [gov(p["chunk_id"], p["name"]) for p in policies])
    assert [r for r in out.relations if r["relation_type"] == "SUPERSEDES"] == []
    assert out.report["unlinked_versions"]["count"] == 1


def test_inference_does_not_duplicate_extracted_supersedes():
    out = merge(*_revision())
    [sup] = [r for r in out.relations if r["relation_type"] == "SUPERSEDES"]
    assert sup["inferred"] is False
    assert len(sup["occurrences"]) == 1
    assert (out.report["supersedes"]["extracted_used"], out.report["supersedes"]["inferred"]) == (
        1,
        0,
    )


def test_same_date_adjacent_versions_not_inferred():
    policies = [
        pol("GD-001#0", "허용", effect="ALLOW", valid_from="2025-01-01"),
        pol("GD-002#0", "금지", effect="DENY", valid_from="2025-01-01"),
    ]
    out = merge(policies, [gov(p["chunk_id"], p["name"]) for p in policies])
    assert [r for r in out.relations if r["relation_type"] == "SUPERSEDES"] == []
    assert len(out.report["supersedes"]["not_inferred_same_date"]) == 1


# ---------------------------------------------------------------------------
# 0. 날짜 원문 검증


@pytest.mark.parametrize(
    "body",
    [
        "2025-03-05부터",
        "2025.3.5부터",
        "2025 / 03 / 05",
        "2025년 3월 5일부터",
        "2025년 03월 05일",
        "2025 년 3 월 5 일",
    ],
)
def test_date_formats_accepted(body: str):
    assert "2025-03-05" in dates_in(body)


def test_date_mismatch_and_invalid_calendar_rejected():
    assert dates_in("2025-3/5, 2025-02-30, 12025-01-01") == set()
    assert not date_supported("2025-03-05", "valid_from", "2025년 3월 6일")


def test_year_only_rule_for_january_first_valid_from():
    assert date_supported("2026-01-01", "valid_from", "2026년부터 사전 승인제로 바뀝니다")
    assert not date_supported("2026-01-01", "valid_to", "2026년부터")
    assert not date_supported("2026-02-01", "valid_from", "2026년부터")
    assert not date_supported("2026-01-01", "valid_from", "2026년 6월 30일 이후")


def test_unsupported_date_becomes_null_and_logged():
    policies = [pol("GD-001#0", "A", valid_from="2025-06-25", valid_to="2025-12-31")]
    chunks = {
        "GD-001#0": ChunkInfo(
            "[guide | 2025-06-25 | 제목]\n규정은 2025년 12월 31일로 종료됩니다.", "2025-06-25"
        )
    }
    out = merge(policies, [gov("GD-001#0", "A")], chunks)
    [p] = out.policies
    assert (p["valid_from"], p["valid_to"]) == (None, "2025-12-31")
    assert out.report["unsupported_date"] == {
        "count": 1,
        "same_as_created_at": 1,
        "items": [
            {
                "chunk_id": "GD-001#0",
                "name": "A",
                "field": "valid_from",
                "value": "2025-06-25",
                "same_as_created_at": True,
            }
        ],
        "valid_to_unfilled": {"count": 0, "items": []},
    }


TICKET_TEXT = (
    "[ticket | 2025-06-19 | 권한 요청]\n"
    "SR-20250619-0015 | 분류: 권한신청 | 상태: RESOLVED | 생성일: 2025-06-19 | 해결일: 2025-06-20\n"
    "\n요청 내용: 2025년 7월 1일부터 허용됩니다."
)


def test_ticket_meta_line_excluded_from_date_check():
    info = ChunkInfo(TICKET_TEXT, "2025-06-19", "ticket")
    assert dates_in(info.body) == {"2025-07-01"}
    policies = [pol("TK-0015#0", "A", valid_from="2025-06-19", valid_to="2025-06-20")]
    out = merge(policies, [gov("TK-0015#0", "A")], {"TK-0015#0": info})
    assert [
        (u["field"], u["same_as_created_at"]) for u in out.report["unsupported_date"]["items"]
    ] == [
        ("valid_from", True),
        ("valid_to", False),
    ]


def test_meta_like_line_kept_for_non_ticket_and_later_ticket_chunks():
    assert "2025-06-19" in dates_in(ChunkInfo(TICKET_TEXT, "2025-06-19", "guide").body)
    later = "[ticket | 2025-06-19 | 권한 요청]\n담당자: 2025-06-19에 처리했습니다."
    assert dates_in(ChunkInfo(later, "2025-06-19", "ticket").body) == {"2025-06-19"}


def test_unfilled_valid_to_reported():
    policies, rels = _revision(old_valid_to="2025-12-31")
    policies.append(pol("GD-009#0", "단독", group="정규직", valid_to="2025-12-31"))
    rels.append(gov("GD-009#0", "단독"))
    chunks = {
        "GD-003#0": ChunkInfo("[h]\n2024-01-01, 2026-01-01 개정", "2026-01-05"),  # valid_to 없음
        "GD-009#0": ChunkInfo("[h]\n2025년 말까지", "2025-01-01"),
    }
    out = merge(policies, rels, chunks)
    unsupported = out.report["unsupported_date"]
    assert unsupported["count"] == 2
    # GD-003#0 이전 정책은 SUPERSEDES로 2025-12-31이 다시 채워진다
    assert [
        (u["chunk_id"], u["canonical_name"]) for u in unsupported["valid_to_unfilled"]["items"]
    ] == [("GD-009#0", "단독")]


def test_date_searched_in_whole_body_not_only_evidence():
    policies = [pol("GD-001#0", "A", valid_from="2025-07-01")]
    text = "[guide | 2025-01-01 | 제목]\n## 개요\n시행일: 2025.07.01\n\n## 본문\nA 근거"
    out = merge(policies, [gov("GD-001#0", "A")], {"GD-001#0": ChunkInfo(text, "2025-01-01")})
    assert out.policies[0]["valid_from"] == "2025-07-01"
    assert out.report["unsupported_date"]["count"] == 0


def test_missing_chunk_fails():
    with pytest.raises(PolicyMergeError, match="청크 본문 없음"):
        merge([pol("GD-001#0", "A")], [gov("GD-001#0", "A")], {})


# ---------------------------------------------------------------------------
# 이름 접미사


def test_base_name_strips_trailing_date_suffixes():
    assert base_name("임원 배포 허용 (2025-12-31)") == "임원 배포 허용"
    assert base_name("허용 (2025-12-31) (시행일 미상)") == "허용"
    assert base_name("허용 (이전)") == "허용"
    assert base_name("허용 (개정)") == "허용"
    assert base_name("허용 (신규) (2026-01-01)") == "허용"
    assert base_name("허용 (2026-01-01) (현행)") == "허용"
    assert (
        base_name("정규직 EDR 예외 등록 승인 필요 (이전) (2026-01-01)")
        == "정규직 EDR 예외 등록 승인 필요"
    )
    assert base_name("(이전) 허용") == "(이전) 허용"  # 끝이 아니면 유지
    assert base_name("(이전)") == "(이전)"  # 다 지우면 빈 이름 → 원래 이름


def test_version_marker_names_merge_and_get_date_suffix():
    policies = [
        pol("GD-001#0", "외주 DB 승인 필요 (이전)", effect="REQUIRE_APPROVAL",
            valid_from="2025-01-01"),
        pol("GD-002#0", "외주 DB 승인 필요 (개정) (2026-01-01)", effect="REQUIRE_APPROVAL",
            valid_from="2026-01-01"),
    ]  # fmt: skip
    out = merge(policies, [gov(p["chunk_id"], p["name"]) for p in policies])
    assert sorted(by_name(out.policies)) == [
        "외주 DB 승인 필요 (2025-01-01)",
        "외주 DB 승인 필요 (2026-01-01)",
    ]


def test_name_suffix_not_duplicated():
    policies = [
        pol("GD-001#0", "외주 DB 허용 (2025-12-31)", effect="ALLOW"),
        pol("GD-002#0", "외주 DB 승인 (2026-01-01)", effect="REQUIRE_APPROVAL",
            valid_from="2026-01-01"),
        pol("GD-003#0", "외주 DB 승인 필요", effect="REQUIRE_APPROVAL", valid_from="2026-01-01"),
    ]  # fmt: skip
    out = merge(policies, [gov(p["chunk_id"], p["name"]) for p in policies])
    assert sorted(by_name(out.policies)) == [
        "외주 DB 승인 (2026-01-01)",  # 동률 → 접미사 지운 이름 중 사전순
        "외주 DB 허용 (시행일 미상)",
    ]
    occ_names = sorted(o["name"] for p in out.policies for o in p["occurrences"])
    assert "외주 DB 허용 (2025-12-31)" in occ_names  # 원래 이름은 보존


def test_relations_deduplicated_by_policy_id():
    policies = [pol("GD-001#0", "A"), pol("SL-0001#0", "A")]
    rels = [gov(p["chunk_id"], p["name"]) for p in policies]
    out = merge(policies, rels)
    assert [(r["relation_type"], len(r["occurrences"])) for r in out.relations] == [
        ("APPLIES_TO", 0),
        ("GOVERNS", 2),
    ]


def test_input_order_does_not_change_output():
    policies, rels = _revision()
    a = merge(policies, rels)
    b = merge(policies[::-1], rels[::-1])
    assert (a.policies, a.relations, a.report) == (b.policies, b.relations, b.report)


# ---------------------------------------------------------------------------
# step 실행


def _extraction_row(cid: str, policies, relations) -> dict[str, Any]:
    return {
        "chunk_id": cid,
        "doc_id": cid.split("#")[0],
        "result": {"chunk_id": cid, "entities": [], "relations": relations, "policies": policies},
        "dropped": [],
    }


def test_step_writes_merged_outputs_byte_identical(tmp_path: Path):
    policies, rels = _revision(old_valid_to="2025-06-30")
    raw_policies = [
        {k: v for k, v in p.items() if k not in ("chunk_id", "doc_id")} for p in policies
    ]
    raw_rels = [
        {
            "source_type": r["source_type"],
            "source_name": r["source"],
            "relation_type": r["relation_type"],
            "target_type": r["target_type"],
            "target_name": r["target"],
            "evidence": r["evidence"],
        }
        for r in rels
    ]
    extract_dir = tmp_path / "out" / "05_extract"
    extract_dir.mkdir(parents=True)
    (extract_dir / "extractions.jsonl").write_text(
        json.dumps(_extraction_row("GD-003#0", raw_policies, raw_rels), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    chunk_dir = tmp_path / "out" / "03_chunk"
    chunk_dir.mkdir(parents=True)
    text = "[guide | 2026-01-05 | 개정 안내]\n2024년 1월 1일 시행, 2025-06-30 종료, 2026.01.01 개정"
    (chunk_dir / "chunks.jsonl").write_text(
        json.dumps({"chunk_id": "GD-003#0", "source_type": "guide", "text": text,
                    "created_at": "2026-01-05"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )  # fmt: skip
    env = IngestSettings(out_dir=tmp_path / "out", world_path=WORLD_PATH)
    out_dir = env.out_dir / "06_normalize"

    report = run_step("normalize", env)
    first = {p.name: p.read_bytes() for p in sorted(out_dir.iterdir())}
    run_step("normalize", env)
    assert {p.name: p.read_bytes() for p in sorted(out_dir.iterdir())} == first

    assert report["policy"]["input_records"] == 2
    assert report["policy"]["merged_policies"] == 2
    assert report["policy"]["supersedes"]["used"] == 1
    merged = [json.loads(line) for line in first["policies_merged.jsonl"].decode().splitlines()]
    assert {p["effect"]: p["valid_to"] for p in merged} == {
        "ALLOW": "2025-12-31",
        "REQUIRE_APPROVAL": None,
    }
