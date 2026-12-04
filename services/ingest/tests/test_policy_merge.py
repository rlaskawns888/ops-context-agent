"""정책 병합·개정 처리(8-2) 테스트. LLM·DB를 호출하지 않는다."""

import json
from pathlib import Path
from typing import Any

import pytest

from ingest.config import IngestSettings
from ingest.policy_merge import PolicyMergeError, merge_policies, policy_id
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


def by_name(policies: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {p["canonical_name"]: p for p in policies}


# ---------------------------------------------------------------------------
# 1. 권한 연결


def test_policy_without_governs_excluded_and_other_chunk_not_used():
    policies = [pol("GD-001#0", "외주 DB 금지"), pol("GD-002#0", "외주 DB 금지")]
    rels = [gov("GD-001#0", "외주 DB 금지")]  # GD-002#0에는 GOVERNS 없음
    out = merge_policies(policies, rels)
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
    out = merge_policies(policies, rels)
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
        merge_policies(policies, rels)


def test_subject_group_wins_over_applies_to_and_mismatch_logged():
    policies = [pol("GD-001#0", "외주 DB 금지", group="외주")]
    rels = [
        gov("GD-001#0", "외주 DB 금지"),
        prel("GD-001#0", "외주 DB 금지", "APPLIES_TO", "정규직"),
    ]
    out = merge_policies(policies, rels)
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
    [p] = merge_policies(policies, rels).policies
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
    [p] = merge_policies(policies, [gov(p["chunk_id"], p["name"]) for p in policies]).policies
    assert p["canonical_name"] == "가 정책"


def test_null_date_merges_into_single_dated_version():
    policies = [pol("GD-001#0", "A", valid_from="2025-03-01"), pol("SL-0001#0", "A")]
    out = merge_policies(policies, [gov(p["chunk_id"], p["name"]) for p in policies])
    [p] = out.policies
    assert p["valid_from"] == "2025-03-01"
    assert len(p["occurrences"]) == 2
    assert out.report["ambiguous_null_date"] == []


def test_null_dates_merge_together_when_no_dated_version():
    policies = [pol("GD-001#0", "A"), pol("SL-0001#0", "A"), pol("SL-0002#0", "B", effect="ALLOW")]
    out = merge_policies(policies, [gov(p["chunk_id"], p["name"]) for p in policies])
    keys = sorted((p["effect"], p["valid_from"], len(p["occurrences"])) for p in out.policies)
    assert keys == [("ALLOW", None, 1), ("DENY", None, 2)]


def test_null_date_with_multiple_dated_versions_is_ambiguous():
    policies = [
        pol("GD-001#0", "A", valid_from="2025-01-01"),
        pol("GD-002#0", "B", valid_from="2026-01-01"),
        pol("SL-0001#0", "C"),
    ]
    out = merge_policies(policies, [gov(p["chunk_id"], p["name"]) for p in policies])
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
    out = merge_policies(policies, [gov(p["chunk_id"], p["name"]) for p in policies])
    assert sorted(by_name(out.policies)) == [
        "외주 DB 금지 (시행일 미상)",
        "외주 DB 승인 (2026-01-01)",
        "외주 DB 허용 (2025-01-01)",  # 이미 같은 접미사가 있으면 다시 붙이지 않는다
        "정규직 DB 허용",  # 버전 1개면 그대로
    ]


def test_duplicate_canonical_name_fails():
    policies = [pol("GD-001#0", "같은 이름"), pol("GD-002#0", "같은 이름", group="정규직")]
    with pytest.raises(PolicyMergeError, match="같은 이름"):
        merge_policies(policies, [gov(p["chunk_id"], p["name"]) for p in policies])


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
    out = merge_policies(*_revision())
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
    out = merge_policies(*_revision(old_valid_to="2025-06-30"))
    old = next(p for p in out.policies if p["effect"] == "ALLOW")
    assert old["valid_to"] == "2025-12-31"
    [diff] = out.report["valid_to"]["llm_mismatch"]
    assert (diff["llm"], diff["computed"]) == ("2025-06-30", "2025-12-31")
    assert [o["valid_to"] for o in old["occurrences"]] == ["2025-06-30"]  # 원래 값은 보존


def test_new_without_valid_from_not_computed():
    out = merge_policies(*_revision(old_valid_to="2025-06-30", new_from=None))
    old = next(p for p in out.policies if p["effect"] == "ALLOW")
    assert old["valid_to"] == "2025-06-30"
    assert len(out.report["valid_to"]["new_valid_from_missing"]) == 1


def test_invalid_period_logged():
    policies, rels = _revision(new_from="2023-06-01")
    out = merge_policies(policies, rels)
    [bad] = out.report["valid_to"]["invalid_period"]
    assert (bad["valid_from"], bad["valid_to"]) == ("2024-01-01", "2023-05-31")


def test_supersedes_bidirectional_conflict_dropped():
    policies, rels = _revision()
    rels.append(prel("GD-003#0", "이전", "SUPERSEDES", "신규"))
    out = merge_policies(policies, rels)
    assert [r for r in out.relations if r["relation_type"] == "SUPERSEDES"] == []
    assert out.report["supersedes"]["dropped"]["conflict"] == 2
    assert len(out.report["supersedes"]["conflicts"]) == 1
    assert next(p for p in out.policies if p["effect"] == "ALLOW")["valid_to"] is None
    assert out.report["unlinked_versions"]["count"] == 1


def test_supersedes_with_excluded_or_self_endpoint_dropped():
    policies, rels = _revision()
    policies.append(pol("GD-003#0", "GOVERNS 없음"))
    rels += [
        prel("GD-003#0", "신규", "SUPERSEDES", "GOVERNS 없음"),
        prel("GD-003#0", "신규", "SUPERSEDES", "없는 정책"),
        prel("GD-004#0", "신규", "SUPERSEDES", "이전"),  # 다른 청크 끝점은 쓰지 않는다
    ]
    out = merge_policies(policies, rels)
    dropped = out.report["supersedes"]["dropped"]
    assert (dropped["excluded_endpoint"], dropped["unknown_endpoint"]) == (1, 2)
    assert out.report["supersedes"]["used"] == 1


def test_supersedes_self_reference_dropped():
    policies = [pol("GD-001#0", "A", valid_from="2025-01-01"), pol("SL-0001#0", "A2")]
    rels = [gov(p["chunk_id"], p["name"]) for p in policies]
    rels.append(prel("GD-001#0", "A", "SUPERSEDES", "A"))
    out = merge_policies(policies, rels)
    assert out.report["supersedes"]["dropped"]["self_reference"] == 1
    assert [r for r in out.relations if r["relation_type"] == "SUPERSEDES"] == []


def test_versions_without_supersedes_reported_not_guessed():
    policies = [
        pol("GD-001#0", "구", valid_from="2024-01-01"),
        pol("GD-002#0", "신", valid_from="2025-01-01"),
    ]
    out = merge_policies(policies, [gov(p["chunk_id"], p["name"]) for p in policies])
    assert [r for r in out.relations if r["relation_type"] == "SUPERSEDES"] == []
    assert all(p["valid_to"] is None for p in out.policies)
    [group] = out.report["unlinked_versions"]["groups"]
    assert [v["valid_from"] for v in group["versions"]] == ["2024-01-01", "2025-01-01"]


def test_relations_deduplicated_by_policy_id():
    policies = [pol("GD-001#0", "A"), pol("SL-0001#0", "A")]
    rels = [gov(p["chunk_id"], p["name"]) for p in policies]
    out = merge_policies(policies, rels)
    assert [(r["relation_type"], len(r["occurrences"])) for r in out.relations] == [
        ("APPLIES_TO", 0),
        ("GOVERNS", 2),
    ]


def test_input_order_does_not_change_output():
    policies, rels = _revision()
    a = merge_policies(policies, rels)
    b = merge_policies(policies[::-1], rels[::-1])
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
