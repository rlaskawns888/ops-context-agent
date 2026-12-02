"""compare_v1_v2: 문서 유형 분류, 누수 문서, 개정 문서 판정, SUPERSEDES 방향, 실행 합산, 출력."""

import json
from collections import Counter

from compare_v1_v2 import (
    doc_type,
    is_revision_doc,
    leak_docs,
    policy_counts_by,
    render,
    summarize_runs,
    supersedes_check,
)
from eval_extraction import Counts, DocResult, EvidenceMatcher, World

WORLD = World(
    {
        "systems": [{"canonical_name": "운영DB", "aliases": []}],
        "user_groups": [{"canonical_name": "외주", "aliases": ["외주 인력"]}],
        "permissions": [{"canonical_name": "운영DB WRITE", "aliases": ["운영DB 쓰기 권한"]}],
    }
)
OLD, NEW = "외주 쓰기 금지 (2025-01-01)", "외주 쓰기 승인 (2026-01-01)"


def matcher() -> EvidenceMatcher:
    return EvidenceMatcher(lambda s: s.split())


def ent(type_, name, **kw):
    return {"type": type_, "canonical_name": name, "aliases": [], "evidence": "근거", **kw}


def rel(sn, rt, tt, tn, st="Policy"):
    return {
        "source_type": st,
        "source_name": sn,
        "relation_type": rt,
        "target_type": tt,
        "target_name": tn,
        "evidence": "근거",
    }


def pol(name, effect, valid_from):
    return {
        "name": name,
        "subject_group": "외주",
        "system_name": "운영DB",
        "level": "WRITE",
        "effect": effect,
        "conditions": None,
        "valid_from": valid_from,
        "valid_to": None,
        "evidence": "근거",
    }


def policy_block(sup: tuple[str, str] | None):
    entities = [
        ent("UserGroup", "외주", kind="employment"),
        ent("Permission", "운영DB WRITE", system_name="운영DB", level="WRITE"),
        ent("Policy", OLD, valid_from="2025-01-01", valid_to=None),
        ent("Policy", NEW, valid_from="2026-01-01", valid_to=None),
    ]
    relations = [
        rel(OLD, "GOVERNS", "Permission", "운영DB WRITE"),
        rel(NEW, "GOVERNS", "Permission", "운영DB WRITE"),
    ]
    if sup:
        relations.append(rel(sup[0], "SUPERSEDES", "Policy", sup[1]))
    policies = [pol(OLD, "DENY", "2025-01-01"), pol(NEW, "REQUIRE_APPROVAL", "2026-01-01")]
    return entities, relations, policies


def gold(sup):
    e, r, p = policy_block(sup)
    return {"id": "K900", "scenario_type": "policy", "entities": e, "relations": r, "policies": p}


def chunk(sup):
    e, r, p = policy_block(sup)
    return {
        "chunk_id": "GD-1#0",
        "doc_id": "GD-1",
        "result": {"chunk_id": "GD-1#0", "entities": e, "relations": r, "policies": p},
    }


def test_doc_type_by_prefix():
    assert [doc_type(d) for d in ["GD-001", "MN-01", "SL-0003", "TK-9", "XX-1"]] == [
        "guide",
        "minutes",
        "slack",
        "ticket",
        "other",
    ]


def test_leak_docs_uses_gold_and_related_ids():
    rows = [
        {"doc_id": "A", "gold_ids": ["K001"], "related_gold_ids": []},
        {"doc_id": "B", "gold_ids": ["K002"], "related_gold_ids": ["K003"]},
        {"doc_id": "C", "gold_ids": ["K002"], "related_gold_ids": None},
    ]
    assert leak_docs(rows) == {"A", "B"}


def test_is_revision_doc():
    assert is_revision_doc([gold((NEW, OLD))])
    assert not is_revision_doc([gold(None)])


def test_supersedes_same_direction():
    c = supersedes_check([gold((NEW, OLD))], [chunk((NEW, OLD))], WORLD, matcher())
    assert c == Counter({"same": 1})


def test_supersedes_reversed_and_date_inverted():
    c = supersedes_check([gold((NEW, OLD))], [chunk((OLD, NEW))], WORLD, matcher())
    assert c == Counter({"reversed": 1, "date_inverted": 1})


def test_supersedes_in_non_revision_doc():
    c = supersedes_check([gold(None)], [chunk((NEW, OLD))], WORLD, matcher())
    assert c == Counter({"in_non_revision_doc": 1})


def _doc_result(doc_id, tp, fp, fn):
    return DocResult(
        doc_id=doc_id,
        gold_ids=[],
        entity_counts={},
        relation_counts={},
        policy_counts=Counts(tp, fp, fn),
        valid_from=Counter(),
        knowledge_type=[],
        policy_permission_path=Counter(),
        scenario={},
        fn={},
        fp={},
        relation_fn_patterns=[],
        borderlines=[],
    )


def test_policy_counts_by_doc_type():
    results = [
        _doc_result("GD-1", 1, 0, 1),
        _doc_result("GD-2", 1, 1, 0),
        _doc_result("TK-1", 0, 2, 0),
    ]
    out = policy_counts_by(results, doc_type)
    assert out["guide"] == Counts(2, 1, 1)
    assert out["ticket"] == Counts(0, 2, 0)


def test_summarize_runs_sums_all_summary_files(tmp_path):
    def summary(calls, failed, cost, dropped, version="v3"):
        return {
            "prompt_version": version,
            "model": "m",
            "chunks": {"llm_calls": calls, "failed": failed},
            "tokens": {"input": calls * 10, "output": calls},
            "cost_usd": cost,
            "dropped_total": dropped,
            "dropped_by_reason": {},
            "policies": 3,
            "relations_by_type": {},
        }

    (tmp_path / "summary_run1.json").write_text(json.dumps(summary(5, 2, 0.1, 9)), "utf-8")
    (tmp_path / "summary.json").write_text(json.dumps(summary(2, 0, 0.05, 4)), "utf-8")
    # 이전 버전 실행 잔여물은 합산하지 않는다
    (tmp_path / "summary_run0.json").write_text(json.dumps(summary(99, 9, 9.0, 0, "v2")), "utf-8")
    s = summarize_runs(tmp_path)
    assert s["llm_calls"] == 7
    assert s["failed_any_run"] == 2 and s["failed_final"] == 0
    assert s["tokens"] == {"input": 70, "output": 7}
    assert abs(s["cost_usd"] - 0.15) < 1e-9
    assert s["dropped_total"] == 4
    assert s["runs"] == ["summary.json", "summary_run1.json"]


def test_render_has_three_version_columns():
    prf = {"tp": 1, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    report = {
        "entities": {"overall": prf, "by_type": {"System": prf}},
        "relations": {"overall": prf, "by_type": {}},
        "policies": {
            **prf,
            "valid_from_agreement": {"agree": 1, "total": 2, "rate": 0.5},
            "permission_resolution": {"governs": 1, "missing_governs": 1},
        },
        "knowledge_type_agreement": {"agree": 0, "total": 0, "rate": None},
        "recall_by_scenario": {"policy": {"all": {"tp": 1, "total": 1, "recall": 1.0}}},
    }
    one = {
        "report": report,
        "report_excl": report,
        "policy_by_doc_type": {"guide": Counts(1, 0, 0)},
        "policy_by_revision": {"비개정 문서": Counts(0, 1, 0)},
        "supersedes": Counter({"same": 1}),
        "drops": Counter({"speaker_prefix_added": 2}),
        "drops_solution": Counter(),
        "runs": {
            "runs": ["summary.json"],
            "model": "m",
            "llm_calls": 1,
            "failed_any_run": 0,
            "failed_final": 0,
            "tokens": {},
            "cost_usd": 0.0,
            "dropped_total": 0,
            "dropped_by_reason": {},
            "policies": 1,
        },
    }
    md = render({"v1": one, "v2": one, "v3": one}, {"GD-002"})
    assert "| 항목 | v1 | v2 | v3 | ΔF1 (v3−v2) |" in md
    assert "| guide | 1.000 / 1.000 (tp1 fp0 fn0) |" in md
    assert "0.000 / n/a (tp0 fp1 fn0)" in md  # 비개정 문서: tp+fn=0이면 재현율 n/a
    assert "| valid_from 일치 | 1/2 (0.500) |" in md
    assert "| speaker_prefix_added | 2 | 2 | 2 |" in md


def test_versions_fixed_four_columns():
    """경로 혼동 방지: 버전 열과 디렉터리 매핑을 고정한다."""
    from compare_v1_v2 import VERSIONS

    assert {k: v.as_posix() for k, v in VERSIONS.items()} == {
        "v1": "data/ingest_out/05_extract_v1",
        "v2": "data/ingest_out/05_extract_v2",
        "v3": "data/ingest_out/05_extract_v3",
        "v3.1": "data/ingest_out/05_extract",
    }
