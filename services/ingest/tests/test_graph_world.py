"""graph_world 단계 테스트. Neo4j에 연결하지 않는다 (가짜 드라이버 사용)."""

from pathlib import Path
from typing import Any

import pytest

from common.schema.world import load_world
from ingest.graph_world import (
    NODE_LABELS,
    ORIGIN,
    REL_TYPES,
    GraphSetupError,
    compare_counts,
    ensure_constraints,
    load_rows,
    missing_constraints,
    node_query,
    rel_query,
    world_to_rows,
)
from ingest.run import STEPS

WORLD = load_world(Path(__file__).resolve().parents[3] / "data" / "world" / "world.yaml")


# -- 변환 -------------------------------------------------------------------


def test_node_counts_match_world() -> None:
    counts = world_to_rows(WORLD).counts()["nodes"]

    assert counts == {
        "System": len(WORLD.systems),
        "Team": len(WORLD.teams),
        "UserGroup": len(WORLD.user_groups),
        "Permission": len(WORLD.permissions),
    }


def test_rel_counts_match_world() -> None:
    counts = world_to_rows(WORLD).counts()["rels"]

    assert counts == {
        "OWNED_BY": len(WORLD.systems),
        "DEPENDS_ON": sum(len(s.depends_on) for s in WORLD.systems),
        "ON": len(WORLD.permissions),
    }


def test_node_props_carry_world_attributes_and_origin() -> None:
    rows = world_to_rows(WORLD)
    vpn = next(r for r in rows.nodes["System"] if r["canonical_name"] == "VPN")
    perm = next(r for r in rows.nodes["Permission"] if r["canonical_name"] == "VPN 해외접속")

    assert vpn["props"] == {
        "canonical_name": "VPN",
        "aliases": ["사내 VPN", "원격접속"],
        "description": "외부에서 사내망에 접속하기 위한 원격접속 시스템",
        "origin": ORIGIN,
    }
    assert perm["props"]["risk_level"] == "HIGH"
    assert perm["props"]["origin"] == ORIGIN
    # 참조 필드는 속성이 아니라 관계로만 표현
    for label in NODE_LABELS:
        for r in rows.nodes[label]:
            assert not {"owner_team", "depends_on", "on_system"} & r["props"].keys()


def test_rel_rows_follow_world_references() -> None:
    rows = world_to_rows(WORLD)

    assert {"src": "VPN", "dst": "MFA"} in rows.rels["DEPENDS_ON"]
    assert {"src": "VPN", "dst": "네트워크팀"} in rows.rels["OWNED_BY"]
    assert {"src": "운영DB WRITE", "dst": "운영DB"} in rows.rels["ON"]


def test_rel_endpoints_exist_as_nodes() -> None:
    rows = world_to_rows(WORLD)
    names = {label: {r["canonical_name"] for r in rows.nodes[label]} for label in NODE_LABELS}

    for rel_type, (src, dst) in REL_TYPES.items():
        for r in rows.rels[rel_type]:
            assert r["src"] in names[src], (rel_type, r)
            assert r["dst"] in names[dst], (rel_type, r)


def test_world_to_rows_is_deterministic() -> None:
    assert world_to_rows(WORLD) == world_to_rows(WORLD)


# -- Cypher -----------------------------------------------------------------


def test_queries_use_merge_and_reject_unknown_label() -> None:
    for label in NODE_LABELS:
        assert f"MERGE (n:{label} {{canonical_name: row.canonical_name}})" in node_query(label)
    for rel_type in REL_TYPES:
        q = rel_query(rel_type)
        assert "UNWIND $rows" in q
        assert f"MERGE (a)-[r:{rel_type} {{origin: $origin}}]->(b)" in q
    with pytest.raises(ValueError):
        node_query("Error")
    with pytest.raises(KeyError):
        rel_query("RESOLVED_BY")


# -- 제약조건 확인 ----------------------------------------------------------


def _constraint(label: str, prop: str = "canonical_name", type_: str = "NODE_PROPERTY_UNIQUENESS"):
    # SHOW CONSTRAINTS 실제 응답 형태 (Neo4j 5+ / AuraDB)
    return {"type": type_, "labelsOrTypes": [label], "properties": [prop]}


def test_missing_constraints_accepts_legacy_type_name() -> None:
    legacy = [_constraint(label, type_="UNIQUENESS") for label in NODE_LABELS]

    assert missing_constraints(legacy) == []


def test_missing_constraints_ignores_relationship_uniqueness() -> None:
    rel = [_constraint(label, type_="RELATIONSHIP_PROPERTY_UNIQUENESS") for label in NODE_LABELS]

    assert missing_constraints(rel) == list(NODE_LABELS)


def test_missing_constraints() -> None:
    all_ok = [_constraint(label) for label in NODE_LABELS] + [_constraint("Source", "source_id")]

    assert missing_constraints(all_ok) == []
    assert missing_constraints([]) == list(NODE_LABELS)
    assert missing_constraints([_constraint("System"), _constraint("Team", "name")]) == [
        "Team",
        "UserGroup",
        "Permission",
    ]
    assert missing_constraints([_constraint("Team", type_="NODE_KEY")]) == list(NODE_LABELS)


class FakeDriver:
    """execute_query 호출을 기록한다. 관계 쿼리는 행 수만큼 연결됐다고 답한다."""

    def __init__(self, constraints: list[dict[str, Any]], linked: int | None = None) -> None:
        self.constraints = constraints
        self.linked = linked
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def execute_query(self, query: str, parameters=None, **_kw):
        params = dict(parameters or {})
        self.calls.append((query, params))
        if query.startswith("SHOW CONSTRAINTS"):
            return self.constraints, None, None
        if "RETURN count(r)" in query:
            n = len(params["rows"]) if self.linked is None else self.linked
            return [{"n": n}], None, None
        return [], None, None


def test_ensure_constraints_aborts_with_guidance() -> None:
    driver = FakeDriver([_constraint("System")])

    with pytest.raises(GraphSetupError, match="neo4j_init.py"):
        ensure_constraints(driver)


def test_load_rows_sends_all_rows_nodes_before_rels() -> None:
    rows = world_to_rows(WORLD)
    driver = FakeDriver([])

    load_rows(driver, rows)

    merges = [(q, p) for q, p in driver.calls if q.startswith("UNWIND")]
    first_rel = next(i for i, (q, _) in enumerate(merges) if "MATCH (a:" in q)
    assert all("MERGE (n:" in q for q, _ in merges[:first_rel])
    assert all("MATCH (a:" in q for q, _ in merges[first_rel:])
    sent_nodes = sum(len(p["rows"]) for q, p in merges[:first_rel])
    sent_rels = sum(len(p["rows"]) for q, p in merges[first_rel:])
    counts = rows.counts()
    assert sent_nodes == sum(counts["nodes"].values())
    assert sent_rels == sum(counts["rels"].values())
    assert all(p["origin"] == ORIGIN for _, p in merges[first_rel:])


def test_load_rows_fails_when_rel_endpoint_missing() -> None:
    with pytest.raises(GraphSetupError, match="끝점 노드 누락"):
        load_rows(FakeDriver([], linked=0), world_to_rows(WORLD))


def test_compare_counts_side_by_side() -> None:
    expected = world_to_rows(WORLD).counts()
    actual = {
        "nodes": {**expected["nodes"], "Team": expected["nodes"]["Team"] + 1},
        "rels": expected["rels"],
    }

    table = compare_counts(expected, actual)

    assert len(table) == len(NODE_LABELS) + len(REL_TYPES)
    mismatched = [r for r in table if r["world"] != r["graph"]]
    assert mismatched == [
        {
            "kind": "nodes",
            "type": "Team",
            "world": len(WORLD.teams),
            "graph": len(WORLD.teams) + 1,
        }
    ]


def test_step_registered_after_normalize() -> None:
    names = list(STEPS)

    assert names.index("graph_world") == names.index("normalize") + 1
    assert STEPS["graph_world"].out_subdir == "07_graph_world"
