"""graph_load 단계 테스트. Neo4j에 연결하지 않는다 (순수 변환 + 가짜 드라이버)."""

from datetime import date
from pathlib import Path
from typing import Any

import pytest

from common.schema.world import load_world
from ingest.graph_load import (
    EXTRACTED_FROM,
    MASTER_LABELS,
    NODE_LABELS,
    ORIGIN,
    REL_TYPES,
    build_rows,
    ensure_ready,
    extracted_from_query,
    load_rows,
    master_names,
    missing_constraints,
    node_query,
    rel_query,
    reset_extracted,
    single_value,
)
from ingest.graph_world import GraphSetupError
from ingest.run import STEPS, main

WORLD = load_world(Path(__file__).resolve().parents[3] / "data" / "world" / "world.yaml")
MASTERS = master_names(WORLD)

DOCS = {
    "TK-1": {"doc_id": "TK-1", "source_type": "ticket", "created_at": "2026-06-01", "title": "t1"},
    "SL-1": {"doc_id": "SL-1", "source_type": "slack", "created_at": "2026-06-02", "title": None},
    "GD-1": {"doc_id": "GD-1", "source_type": "guide", "created_at": "2026-01-01", "title": "g"},
    "GD-2": {"doc_id": "GD-2", "source_type": "guide", "created_at": "2026-01-02", "title": "g2"},
}


def _occ(chunk_id: str, evidence: str = "ev", **attrs: Any) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "doc_id": chunk_id.split("#")[0],
        "name": "x",
        "evidence": evidence,
        "attrs": attrs,
    }


def _rel(st: str, s: str, t: str, tt: str, d: str, *chunks: str, **extra: Any) -> dict[str, Any]:
    return {
        "source_type": st,
        "source": s,
        "relation_type": t,
        "target_type": tt,
        "target": d,
        "occurrences": [
            {"chunk_id": c, "doc_id": c.split("#")[0], "evidence": "e"} for c in chunks
        ],
        **extra,
    }


ENTITIES = [
    {
        "type": "Error",
        "canonical_name": "E-102",
        "aliases": [],
        "unresolved": False,
        "code": "E-102",
        "occurrences": [_occ("TK-1#0", "VPN E-102"), _occ("SL-1#0", "E-102 끊김")],
    },
    {
        "type": "Solution",
        "canonical_name": "재부팅",
        "aliases": ["PC 재부팅"],
        "unresolved": False,
        "knowledge_type": "tacit",
        "occurrences": [
            _occ("TK-1#0", steps=["재부팅"], valid_from=None, valid_to="2026-12-31"),
            _occ("SL-1#0", steps=["재부팅"], valid_from=None, valid_to=None),
        ],
    },
    {
        "type": "Solution",
        "canonical_name": "쿠키 삭제",
        "aliases": [],
        "unresolved": False,
        "knowledge_type": "official",
        "occurrences": [
            _occ("TK-1#0", steps=["쿠키 삭제"], valid_from="2026-01-01", valid_to=None),
            _occ("SL-1#0", steps=["쿠키 삭제", "재로그인"], valid_from="2026-02-01", valid_to=None),
        ],
    },
    # 마스터 엔티티는 노드로 만들지 않는다 (world에서 적재)
    {
        "type": "System",
        "canonical_name": "VPN",
        "aliases": [],
        "unresolved": False,
        "occurrences": [_occ("TK-1#0")],
    },
    {
        "type": "System",
        "canonical_name": "관리 서버",
        "aliases": [],
        "unresolved": True,
        "occurrences": [_occ("TK-1#0")],
    },
]
RELATIONS = [
    _rel("Error", "E-102", "OCCURS_IN", "System", "VPN", "TK-1#0", "SL-1#0"),
    _rel("Error", "E-102", "OCCURS_IN", "System", "관리 서버", "TK-1#0"),  # unresolved
    _rel("Error", "E-102", "RESOLVED_BY", "Solution", "재부팅", "TK-1#0"),
]
POLICIES = [
    {
        "policy_id": "p-new",
        "canonical_name": "외주 운영DB 금지 (2026)",
        "user_group": "외주",
        "permission": "운영DB WRITE",
        "system_name": "운영DB",
        "effect": "DENY",
        "valid_from": "2026-01-01",
        "valid_to": None,
        "occurrences": [_occ("GD-1#0", "외주 금지"), _occ("GD-1#1", "적용 대상 외주")],
    },
    {
        "policy_id": "p-old",
        "canonical_name": "외주 운영DB 승인 (2025)",
        "user_group": "외주",
        "permission": "운영DB WRITE",
        "system_name": "운영DB",
        "effect": "REQUIRE_APPROVAL",
        "valid_from": "2025-01-01",
        "valid_to": "2025-12-31",
        "occurrences": [_occ("GD-1#0")],
    },
    # GOVERNS 끝점이 전부 unresolved → 노드·관계·EXTRACTED_FROM 모두 제외
    {
        "policy_id": "p-unres",
        "canonical_name": "외주 개발DB 금지 (시행일 미상)",
        "user_group": "외주",
        "permission": "개발DB",
        "system_name": "개발DB",
        "effect": "DENY",
        "valid_from": None,
        "valid_to": None,
        "occurrences": [_occ("GD-2#0", "개발DB 금지")],
    },
]
POLICY_RELATIONS = [
    _rel("Policy", "p-new", "APPLIES_TO", "UserGroup", "외주", "GD-1#1"),
    _rel("Policy", "p-new", "GOVERNS", "Permission", "운영DB WRITE", "GD-1#0"),
    _rel("Policy", "p-old", "GOVERNS", "Permission", "운영DB WRITE", "GD-1#0"),
    _rel("Policy", "p-old", "GOVERNS", "Permission", "개발DB", "GD-1#0"),  # 일부만 unresolved
    _rel("Policy", "p-new", "SUPERSEDES", "Policy", "p-old", inferred=True),
    _rel("Policy", "p-unres", "GOVERNS", "Permission", "개발DB", "GD-2#0"),
    _rel("Policy", "p-unres", "GOVERNS", "Permission", "형상관리 쓰기", "GD-2#0"),
    _rel("Policy", "p-unres", "APPLIES_TO", "UserGroup", "외주", "GD-2#0"),
    _rel("Policy", "p-new", "SUPERSEDES", "Policy", "p-unres", "GD-2#0"),
]


def _rows():
    return build_rows(ENTITIES, RELATIONS, POLICIES, POLICY_RELATIONS, DOCS, MASTERS)


# -- 변환 -------------------------------------------------------------------


def test_nodes_only_extracted_types_with_origin() -> None:
    rows = _rows()

    assert set(rows.nodes) == set(NODE_LABELS)
    assert [r["key"] for r in rows.nodes["Error"]] == ["E-102"]
    assert [r["key"] for r in rows.nodes["Solution"]] == ["재부팅", "쿠키 삭제"]
    assert [r["key"] for r in rows.nodes["Policy"]] == ["p-new", "p-old"]
    for label in NODE_LABELS:
        for r in rows.nodes[label]:
            assert r["props"]["origin"] == ORIGIN
    # 마스터(System 등) 노드는 만들지 않는다
    assert not set(MASTER_LABELS) & set(rows.nodes)


def test_node_props() -> None:
    rows = _rows()
    err = rows.nodes["Error"][0]["props"]
    pol = rows.nodes["Policy"][1]["props"]

    assert err == {"canonical_name": "E-102", "aliases": [], "code": "E-102", "origin": ORIGIN}
    assert pol == {
        "policy_id": "p-old",
        "canonical_name": "외주 운영DB 승인 (2025)",
        "effect": "REQUIRE_APPROVAL",
        "valid_from": date(2025, 1, 1),
        "valid_to": date(2025, 12, 31),
        "origin": ORIGIN,
    }


def test_solution_single_non_null_value_is_used() -> None:
    props = _rows().nodes["Solution"][0]["props"]

    assert props["knowledge_type"] == "tacit"
    assert props["aliases"] == ["PC 재부팅"]
    assert props["steps"] == ["재부팅"]
    assert props["valid_from"] is None  # 모두 null
    assert props["valid_to"] == date(2026, 12, 31)  # null 아닌 값 1종류


def test_solution_multiple_values_become_null_and_reported() -> None:
    rows = _rows()
    props = rows.nodes["Solution"][1]["props"]

    assert props["steps"] is None
    assert props["valid_from"] is None
    conflicts = rows.report["solution_attr_conflicts"]
    assert {(c["canonical_name"], c["attr"]) for c in conflicts} == {
        ("쿠키 삭제", "steps"),
        ("쿠키 삭제", "valid_from"),
    }
    steps = next(c for c in conflicts if c["attr"] == "steps")
    assert steps["values"] == [["쿠키 삭제"], ["쿠키 삭제", "재로그인"]]


def test_single_value() -> None:
    assert single_value([None, "a", "a"]) == ("a", ["a"])
    assert single_value([None, None]) == (None, [])
    assert single_value(["a", "b"]) == (None, ["a", "b"])
    assert single_value([["x"], ["x"]]) == (["x"], [["x"]])


def test_unresolved_master_endpoints_are_excluded_and_reported() -> None:
    rows = _rows()

    assert rows.rels["OCCURS_IN"] == [
        {"src": "E-102", "dst": "VPN", "chunk_ids": ["SL-1#0", "TK-1#0"], "props": {}}
    ]
    assert [(r["src"], r["dst"]) for r in rows.rels["GOVERNS"]] == [
        ("p-new", "운영DB WRITE"),
        ("p-old", "운영DB WRITE"),
    ]
    unresolved = [
        (x["relation_type"], x["source"], x["missing"]["name"])
        for x in rows.report["excluded_relations"]
        if x["reason"] == "unresolved_master"
    ]
    assert unresolved == [
        ("OCCURS_IN", "E-102", "관리 서버"),
        ("GOVERNS", "p-old", "개발DB"),
        ("GOVERNS", "p-unres", "개발DB"),
        ("GOVERNS", "p-unres", "형상관리 쓰기"),
    ]


def test_policy_with_only_unresolved_governs_is_excluded() -> None:
    rows = _rows()

    assert "p-unres" not in {r["key"] for r in rows.nodes["Policy"]}
    assert "p-old" in {r["key"] for r in rows.nodes["Policy"]}  # 일부만 unresolved면 유지
    for t in ("APPLIES_TO", "SUPERSEDES", "GOVERNS"):
        assert all("p-unres" not in (r["src"], r["dst"]) for r in rows.rels[t]), t
    assert all(r["key"] != "p-unres" for r in rows.extracted_from["Policy"])
    assert "GD-2" not in {s["source_id"] for s in rows.sources}  # 제외 정책만 나온 문서
    assert rows.report["excluded_policies"] == [
        {
            "policy_id": "p-unres",
            "canonical_name": "외주 개발DB 금지 (시행일 미상)",
            "unresolved_permissions": ["개발DB", "형상관리 쓰기"],
        }
    ]
    by_policy = {
        (x["relation_type"], x["source"], x["target"])
        for x in rows.report["excluded_relations"]
        if x["reason"] == "policy_permission_unresolved"
    }
    assert by_policy == {
        ("APPLIES_TO", "p-unres", "외주"),
        ("SUPERSEDES", "p-new", "p-unres"),
    }
    assert rows.report["excluded_by_type"] == {
        "OCCURS_IN": 1,
        "GOVERNS": 3,
        "APPLIES_TO": 1,
        "SUPERSEDES": 1,
    }


def test_policy_without_governs_is_kept() -> None:
    no_governs = [r for r in POLICY_RELATIONS if r["relation_type"] != "GOVERNS"]
    rows = build_rows(ENTITIES, RELATIONS, POLICIES, no_governs, DOCS, MASTERS)

    assert rows.report["excluded_policies"] == []
    assert len(rows.nodes["Policy"]) == 3


def test_relations_keep_chunk_ids_and_inferred() -> None:
    rows = _rows()

    assert rows.rels["SUPERSEDES"] == [
        {"src": "p-new", "dst": "p-old", "chunk_ids": [], "props": {"inferred": True}}
    ]
    assert rows.rels["APPLIES_TO"][0]["chunk_ids"] == ["GD-1#1"]
    assert rows.rels["RESOLVED_BY"][0]["props"] == {}


def test_sources_and_extracted_from() -> None:
    rows = _rows()

    assert [s["source_id"] for s in rows.sources] == ["GD-1", "SL-1", "TK-1"]
    sl = rows.sources[1]["props"]
    assert sl == {
        "source_id": "SL-1",
        "source_type": "slack",
        "created_at": date(2026, 6, 2),
        "title": None,
    }
    ef = rows.extracted_from
    assert {(r["key"], r["chunk_id"], r["evidence"]) for r in ef["Error"]} == {
        ("E-102", "TK-1#0", "VPN E-102"),
        ("E-102", "SL-1#0", "E-102 끊김"),
    }
    assert {(r["key"], r["source_id"], r["chunk_id"]) for r in ef["Policy"]} == {
        ("p-new", "GD-1", "GD-1#0"),
        ("p-new", "GD-1", "GD-1#1"),
        ("p-old", "GD-1", "GD-1#0"),
    }
    assert len(ef["Solution"]) == 4


def test_expected_counts_include_exclusions() -> None:
    table = {(r["kind"], r["type"]): r for r in _rows().expected()}

    assert table[("nodes", "Error")]["expected"] == 1
    assert table[("nodes", "Solution")]["expected"] == 2
    pol = table[("nodes", "Policy")]
    assert (pol["input"], pol["excluded"], pol["expected"]) == (3, 1, 2)
    src = table[("nodes", "Source")]
    assert (src["input"], src["excluded"], src["expected"]) == (4, 1, 3)
    occ = table[("rels", "OCCURS_IN")]
    assert (occ["input"], occ["excluded"], occ["expected"]) == (2, 1, 1)
    gov = table[("rels", "GOVERNS")]
    assert (gov["input"], gov["excluded"], gov["expected"]) == (5, 3, 2)
    app = table[("rels", "APPLIES_TO")]
    assert (app["input"], app["excluded"], app["expected"]) == (2, 1, 1)
    sup = table[("rels", "SUPERSEDES")]
    assert (sup["input"], sup["excluded"], sup["expected"]) == (2, 1, 1)
    ef = table[("rels", EXTRACTED_FROM)]
    assert (ef["input"], ef["excluded"], ef["expected"]) == (2 + 4 + 4, 1, 2 + 4 + 3)


def test_missing_document_is_an_error() -> None:
    with pytest.raises(ValueError, match="01_load"):
        build_rows(ENTITIES, [], [], [], {"TK-1": DOCS["TK-1"]}, MASTERS)


def test_build_rows_is_deterministic() -> None:
    assert _rows() == _rows()


# -- Cypher -----------------------------------------------------------------


def test_master_endpoints_are_matched_never_merged() -> None:
    for rel_type, (src, dst) in REL_TYPES.items():
        q = rel_query(rel_type)
        assert f"MATCH (a:{src} " in q
        assert f"MATCH (b:{dst} " in q
        assert f"MERGE (a)-[r:{rel_type} {{origin: $origin}}]->(b)" in q
        for label in MASTER_LABELS:
            assert f"MERGE (a:{label}" not in q
            assert f"MERGE (b:{label}" not in q
    for label in MASTER_LABELS:
        with pytest.raises(ValueError):
            node_query(label)
    assert "MERGE (n:Policy {policy_id: row.key})" in node_query("Policy")
    assert "MERGE (n)-[r:EXTRACTED_FROM {chunk_id: row.chunk_id}]->(s)" in extracted_from_query(
        "Error"
    )


# -- 실행 (가짜 드라이버) ---------------------------------------------------


def _constraint(label: str, prop: str, type_: str = "NODE_PROPERTY_UNIQUENESS"):
    return {"type": type_, "labelsOrTypes": [label], "properties": [prop]}


ALL_CONSTRAINTS = [
    _constraint("Error", "canonical_name"),
    _constraint("Solution", "canonical_name"),
    _constraint("Policy", "policy_id"),
    _constraint("Source", "source_id"),
]


class FakeDriver:
    def __init__(self, constraints=ALL_CONSTRAINTS, world_nodes: int = 48, linked=None) -> None:
        self.constraints = constraints
        self.world_nodes = world_nodes
        self.linked = linked
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def execute_query(self, query: str, parameters=None, **_kw):
        params = dict(parameters or {})
        self.calls.append((query, params))
        if query.startswith("SHOW CONSTRAINTS"):
            return self.constraints, None, None
        if "MATCH (n:System|Team|UserGroup|Permission)" in query:
            return [{"n": self.world_nodes}], None, None
        if "RETURN count(r)" in query and "rows" in params:
            n = len(params["rows"]) if self.linked is None else self.linked
            return [{"n": n}], None, None
        if "RETURN count(*)" in query:
            return [{"n": 0}], None, None
        return [], None, None


def test_missing_constraints() -> None:
    assert missing_constraints(ALL_CONSTRAINTS) == []
    assert missing_constraints([_constraint("Policy", "canonical_name")]) == [
        "Error.canonical_name",
        "Solution.canonical_name",
        "Policy.policy_id",
        "Source.source_id",
    ]


def test_ensure_ready_requires_world_nodes() -> None:
    with pytest.raises(GraphSetupError, match="graph_world 먼저 실행"):
        ensure_ready(FakeDriver(world_nodes=0))
    with pytest.raises(GraphSetupError, match="neo4j_init.py"):
        ensure_ready(FakeDriver(constraints=[]))
    ensure_ready(FakeDriver())


def test_load_rows_nodes_before_rels_with_origin() -> None:
    rows = _rows()
    driver = FakeDriver()

    load_rows(driver, rows)

    merges = [(q, p) for q, p in driver.calls if q.startswith("UNWIND")]
    first_rel = next(i for i, (q, _) in enumerate(merges) if "MATCH (a:" in q or "MATCH (n:" in q)
    assert all("MERGE (n:" in q or "MERGE (s:Source" in q for q, _ in merges[:first_rel])
    assert all("RETURN count(r)" in q for q, _ in merges[first_rel:])
    assert all(p["origin"] == ORIGIN for _, p in merges[first_rel:])
    sent = {r["type"]: r["expected"] for r in rows.expected()}  # 전송 행 수 = 기대값 (제외 반영)
    assert sum(len(p["rows"]) for _, p in merges[:first_rel]) == sum(
        sent[t] for t in [*NODE_LABELS, "Source"]
    )
    assert sum(len(p["rows"]) for _, p in merges[first_rel:]) == sum(
        sent[t] for t in [*REL_TYPES, EXTRACTED_FROM]
    )


def test_load_rows_fails_when_endpoint_missing() -> None:
    with pytest.raises(GraphSetupError, match="끝점 노드 누락"):
        load_rows(FakeDriver(linked=0), _rows())


def test_reset_only_touches_extracted_and_source() -> None:
    driver = FakeDriver()

    assert reset_extracted(driver) == {"relations": 0, "nodes": 0, "sources": 0}
    queries = [q for q, _ in driver.calls]
    assert all(p["origin"] == ORIGIN for _, p in driver.calls)
    assert sum("WHERE r.origin = $origin" in q for q in queries) == 1
    assert sum("WHERE n.origin = $origin" in q for q in queries) == 1
    assert sum(q.startswith("MATCH (s:Source)") for q in queries) == 1


def test_step_registered_after_graph_world() -> None:
    names = list(STEPS)

    assert names.index("graph_load") == names.index("graph_world") + 1
    assert STEPS["graph_load"].out_subdir == "08_graph_load"


def test_reset_flag_only_for_graph_load() -> None:
    with pytest.raises(SystemExit):
        main(["--step", "normalize", "--reset-extracted"])
