"""world 마스터 그래프 적재 (8-3).

data/world/world.yaml의 System·Team·UserGroup·Permission과 그 사이 관계를 Neo4j에 넣는다.
LLM 추출 결과는 쓰지 않는다. 모든 노드·관계에 origin="world"를 붙인다.

- 노드: canonical_name 기준 MERGE. 속성은 world 정의 그대로이되, 다른 노드를 가리키는
  참조 필드(owner_team, depends_on, on_system)는 속성이 아니라 관계로 표현한다.
- 관계: (a)-[:T {origin:"world"}]->(b) 패턴으로 MERGE. 나중에 LLM 추출로 같은 두 노드 사이에
  같은 타입 관계가 생겨도 origin이 다르면 별도 관계로 남는다.
- 모두 UNWIND 배치 + MERGE라 여러 번 실행해도 결과가 같다.

world에서 지운 항목의 노드는 지우지 않는다 (삭제 동기화는 범위 밖).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from common.schema.world import World

ORIGIN = "world"
NODE_LABELS: tuple[str, ...] = ("System", "Team", "UserGroup", "Permission")
# 관계 타입 -> (시작 라벨, 끝 라벨)
REL_TYPES: dict[str, tuple[str, str]] = {
    "OWNED_BY": ("System", "Team"),
    "DEPENDS_ON": ("System", "System"),
    "ON": ("Permission", "System"),
}
BATCH_SIZE = 500


class GraphSetupError(RuntimeError):
    """적재 전제 조건(제약조건 등)이 갖춰지지 않음."""


@dataclass(frozen=True)
class WorldGraphRows:
    """적재용 행. nodes[label] = [{canonical_name, props}], rels[type] = [{src, dst}]."""

    nodes: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    rels: dict[str, list[dict[str, str]]] = field(default_factory=dict)

    def counts(self) -> dict[str, dict[str, int]]:
        return {
            "nodes": {label: len(self.nodes.get(label, [])) for label in NODE_LABELS},
            "rels": {t: len(self.rels.get(t, [])) for t in REL_TYPES},
        }


def _node(canonical_name: str, **props: Any) -> dict[str, Any]:
    return {
        "canonical_name": canonical_name,
        "props": {"canonical_name": canonical_name, **props, "origin": ORIGIN},
    }


def world_to_rows(world: World) -> WorldGraphRows:
    """world → 적재용 행 (DB 없이 순수 변환)."""
    nodes = {
        "System": [
            _node(s.canonical_name, aliases=list(s.aliases), description=s.description)
            for s in world.systems
        ],
        "Team": [
            _node(t.canonical_name, aliases=list(t.aliases), description=t.description)
            for t in world.teams
        ],
        "UserGroup": [
            _node(g.canonical_name, aliases=list(g.aliases), description=g.description)
            for g in world.user_groups
        ],
        "Permission": [
            _node(p.canonical_name, aliases=list(p.aliases), risk_level=p.risk_level.value)
            for p in world.permissions
        ],
    }
    rels = {
        "OWNED_BY": [{"src": s.canonical_name, "dst": s.owner_team} for s in world.systems],
        "DEPENDS_ON": [
            {"src": s.canonical_name, "dst": dep} for s in world.systems for dep in s.depends_on
        ],
        "ON": [{"src": p.canonical_name, "dst": p.on_system} for p in world.permissions],
    }
    return WorldGraphRows(nodes=nodes, rels=rels)


# ---------------------------------------------------------------------------
# Cypher (라벨·관계 타입은 위 상수에서만 오므로 문자열 삽입이 안전하다)
# ---------------------------------------------------------------------------


def node_query(label: str) -> str:
    if label not in NODE_LABELS:
        raise ValueError(f"알 수 없는 라벨: {label}")
    return (
        "UNWIND $rows AS row "
        f"MERGE (n:{label} {{canonical_name: row.canonical_name}}) "
        "SET n += row.props"
    )


def rel_query(rel_type: str) -> str:
    src, dst = REL_TYPES[rel_type]
    return (
        "UNWIND $rows AS row "
        f"MATCH (a:{src} {{canonical_name: row.src}}) "
        f"MATCH (b:{dst} {{canonical_name: row.dst}}) "
        f"MERGE (a)-[r:{rel_type} {{origin: $origin}}]->(b) "
        "RETURN count(r) AS n"
    )


VPN_DEPENDENCY_QUERY = """
MATCH p = (:System {canonical_name: $system})-[:DEPENDS_ON*1..]->(s:System)
WHERE all(r IN relationships(p) WHERE r.origin = $origin)
OPTIONAL MATCH (s)-[o:OWNED_BY {origin: $origin}]->(t:Team)
RETURN s.canonical_name AS system, length(p) AS depth, t.canonical_name AS owner_team
ORDER BY depth, system
"""


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------


class Driver(Protocol):  # neo4j.Driver 중 쓰는 부분만 (테스트 대역용)
    def execute_query(self, query: str, parameters: Mapping[str, Any] | None = None, **kw): ...


def _records(driver: Driver, query: str, **params: Any) -> list[Mapping[str, Any]]:
    records, _, _ = driver.execute_query(query, params)
    return records


def missing_constraints(shown: Sequence[Mapping[str, Any]]) -> list[str]:
    """SHOW CONSTRAINTS 결과에서 NODE_LABELS별 canonical_name 유니크 제약이 없는 라벨."""
    # Neo4j 5+: NODE_PROPERTY_UNIQUENESS (구버전: UNIQUENESS). 관계 제약은 제외
    have = {
        label
        for c in shown
        if str(c.get("type", "")).upper() in ("NODE_PROPERTY_UNIQUENESS", "UNIQUENESS")
        and list(c.get("properties") or []) == ["canonical_name"]
        for label in c.get("labelsOrTypes") or []
    }
    return [label for label in NODE_LABELS if label not in have]


def ensure_constraints(driver: Driver) -> None:
    shown = _records(driver, "SHOW CONSTRAINTS YIELD type, labelsOrTypes, properties")
    missing = missing_constraints(shown)
    if missing:
        raise GraphSetupError(
            f"Neo4j 제약조건 없음: {', '.join(f'{m}.canonical_name UNIQUE' for m in missing)} "
            "— 먼저 `uv run python scripts/neo4j_init.py`를 실행하세요"
        )


def _batches(rows: list[Any], size: int = BATCH_SIZE):
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def load_rows(driver: Driver, rows: WorldGraphRows) -> None:
    """노드 먼저, 관계는 그다음. 관계 MATCH에 실패한 행이 있으면 에러."""
    for label in NODE_LABELS:
        for batch in _batches(rows.nodes.get(label, [])):
            driver.execute_query(node_query(label), {"rows": batch})
    for rel_type in REL_TYPES:
        for batch in _batches(rows.rels.get(rel_type, [])):
            got = _records(driver, rel_query(rel_type), rows=batch, origin=ORIGIN)
            n = got[0]["n"] if got else 0
            if n != len(batch):
                raise GraphSetupError(
                    f"{rel_type}: {len(batch)}건 중 {n}건만 연결됨 (끝점 노드 누락)"
                )


def graph_counts(driver: Driver) -> dict[str, dict[str, int]]:
    """origin=world인 노드·관계 수."""
    nodes = {
        label: _records(
            driver,
            f"MATCH (n:{label}) WHERE n.origin = $origin RETURN count(n) AS n",
            origin=ORIGIN,
        )[0]["n"]
        for label in NODE_LABELS
    }
    rels = {
        t: _records(
            driver,
            f"MATCH (:{s})-[r:{t}]->(:{d}) WHERE r.origin = $origin RETURN count(r) AS n",
            origin=ORIGIN,
        )[0]["n"]
        for t, (s, d) in REL_TYPES.items()
    }
    return {"nodes": nodes, "rels": rels}


def dependencies_with_owner(driver: Driver, system: str) -> list[dict[str, Any]]:
    return [
        {"system": r["system"], "depth": r["depth"], "owner_team": r["owner_team"]}
        for r in _records(driver, VPN_DEPENDENCY_QUERY, system=system, origin=ORIGIN)
    ]


def compare_counts(
    expected: dict[str, dict[str, int]], actual: dict[str, dict[str, int]]
) -> list[dict[str, Any]]:
    """타입별 world 개수와 그래프 개수를 나란히."""
    return [
        {"kind": kind, "type": name, "world": n, "graph": actual[kind][name]}
        for kind in ("nodes", "rels")
        for name, n in expected[kind].items()
    ]
