"""그래프 후보 문서: 링크된 엔티티에서 Neo4j를 따라가 출처 문서(Source.source_id) 집합을
홉별로 얻는다.

3단계 8-5 조회 b(오류 코드 → OCCURS_IN → DEPENDS_ON → 담당 팀, 해결법 → 출처)의 경로를 재사용한다.
모든 Cypher는 읽기 전용이고 이 파일 상수에만 둔다. 문서 순서는 정하지 않는다 (집합만).

오류 코드가 링크된 경우 (mode="error")
- hop0: 링크된 Error 노드의 EXTRACTED_FROM Source
- hop1: Error -RESOLVED_BY-> Solution의 Source
        + Error -OCCURS_IN-> System의 시스템 문서
- hop2: OCCURS_IN 시스템에서 DEPENDS_ON(1단계 이상, world 관계만)으로 닿는 시스템의 시스템 문서

시스템만 링크된 경우 (mode="system")
- hop0: 없음
- hop1: 링크된 System의 시스템 문서
- hop2: 링크된 System에서 DEPENDS_ON(1단계 이상)으로 닿는 시스템의 시스템 문서

시스템 문서 = 그 System에 OCCURS_IN하는 Error의 Source
             + 그 System 위 권한을 GOVERNS하는 Policy의 Source
               (Policy -GOVERNS-> Permission -ON-> System)

홉별 집합은 서로 겹칠 수 있다 (누적은 GraphCandidates.upto).
max_hop(기본 2)보다 큰 홉은 조회하지 않는다 (6-2 결합은 max_hop=1).

경로 수 (GraphCandidates.paths[hop][source_id]):
링크 엔티티에서 그 문서로 이어지는 서로 다른 경로 수.
- hop0: 서로 다른 Error 노드 수
- 해결법: 서로 다른 (Error, Solution) 쌍 수
- 시스템 문서: 서로 다른 (System, Error) 쌍 수 + 서로 다른 (System, Policy) 쌍 수
같은 홉 안에서 여러 쿼리에 나온 문서는 경로 수를 더한다.
공통 파라미터: $origin = "extracted" (추출 노드·관계), $world = "world" (world 마스터 관계).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from agent_api.search.entity_link import LinkedEntities

EXTRACTED = "extracted"
WORLD = "world"
HOPS: tuple[int, ...] = (0, 1, 2)

Mode = Literal["error", "system", "none"]

# 링크된 코드에 해당하는 Error 노드
ERROR_NODES_QUERY = """
MATCH (e:Error {origin: $origin})
WHERE e.code IN $codes
RETURN e.canonical_name AS error, e.code AS code
ORDER BY code, error
"""

# hop0: Error의 출처
ERROR_SOURCES_QUERY = """
MATCH (e:Error {origin: $origin})-[:EXTRACTED_FROM]->(src:Source)
WHERE e.code IN $codes
WITH DISTINCT e, src
RETURN src.source_id AS source_id, count(*) AS paths
"""

# hop1-a: Error → 해결법 → 출처 (8-5 b-2)
SOLUTION_SOURCES_QUERY = """
MATCH (e:Error {origin: $origin})-[:RESOLVED_BY {origin: $origin}]->(sol:Solution)
WHERE e.code IN $codes
MATCH (sol)-[:EXTRACTED_FROM]->(src:Source)
WITH DISTINCT e, sol, src
RETURN src.source_id AS source_id, count(*) AS paths
"""

# Error → OCCURS_IN 시스템 → DEPENDS_ON 경로(0단계 포함) (8-5 b-1). depth 0 = OCCURS_IN 시스템
ERROR_SYSTEMS_QUERY = """
MATCH (e:Error {origin: $origin})-[:OCCURS_IN {origin: $origin}]->(s:System)
WHERE e.code IN $codes
MATCH p = (s)-[:DEPENDS_ON*0..]->(d:System)
WHERE all(r IN relationships(p) WHERE r.origin = $world)
RETURN DISTINCT d.canonical_name AS system, length(p) AS depth
"""

# 시스템 → DEPENDS_ON 1단계 이상으로 닿는 시스템
SYSTEM_DEPENDENCIES_QUERY = """
MATCH p = (s:System)-[:DEPENDS_ON*1..]->(d:System)
WHERE s.canonical_name IN $systems
  AND all(r IN relationships(p) WHERE r.origin = $world)
RETURN DISTINCT d.canonical_name AS system
"""

# 시스템 문서 (1): 그 System에 OCCURS_IN하는 Error의 출처
SYSTEM_ERROR_SOURCES_QUERY = """
MATCH (e:Error {origin: $origin})-[:OCCURS_IN {origin: $origin}]->(s:System)
WHERE s.canonical_name IN $systems
MATCH (e)-[:EXTRACTED_FROM]->(src:Source)
WITH DISTINCT s, e, src
RETURN src.source_id AS source_id, count(*) AS paths
"""

# 시스템 문서 (2): 그 System 위 권한을 GOVERNS하는 Policy의 출처
SYSTEM_POLICY_SOURCES_QUERY = """
MATCH (p:Policy {origin: $origin})-[:GOVERNS {origin: $origin}]->(:Permission)
      -[:ON {origin: $world}]->(s:System)
WHERE s.canonical_name IN $systems
MATCH (p)-[:EXTRACTED_FROM]->(src:Source)
WITH DISTINCT s, p, src
RETURN src.source_id AS source_id, count(*) AS paths
"""


class Driver(Protocol):  # neo4j.Driver 중 쓰는 부분만 (테스트 대역용)
    def execute_query(self, query: str, parameters: Mapping[str, Any] | None = None, **kw): ...


@dataclass(frozen=True)
class GraphCandidates:
    mode: Mode
    errors: list[str] = field(default_factory=list)  # 그래프에서 찾은 Error canonical_name
    hop_systems: dict[int, list[str]] = field(default_factory=dict)  # 시스템 문서를 모은 시스템
    hops: dict[int, frozenset[str]] = field(default_factory=dict)  # 홉별 source_id 집합
    paths: dict[int, dict[str, int]] = field(default_factory=dict)  # 홉별 source_id → 경로 수

    def hop(self, n: int) -> frozenset[str]:
        return self.hops.get(n, frozenset())

    def path_count(self, hop: int, source_id: str) -> int:
        return self.paths.get(hop, {}).get(source_id, 0)

    def upto(self, n: int) -> frozenset[str]:
        """hop0 ~ hopN 합집합."""
        return frozenset().union(*(self.hop(h) for h in HOPS if h <= n))

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "errors": list(self.errors),
            "hop_systems": {str(h): list(s) for h, s in sorted(self.hop_systems.items())},
            "hops": {str(h): sorted(self.hop(h)) for h in HOPS},
        }


Paths = dict[str, int]


def _merge(*parts: Paths) -> Paths:
    out: Paths = {}
    for part in parts:
        for doc, n in part.items():
            out[doc] = out.get(doc, 0) + n
    return out


class GraphSearcher:
    def __init__(
        self,
        driver: Driver,
        *,
        origin: str = EXTRACTED,
        world: str = WORLD,
        max_hop: int = max(HOPS),
    ) -> None:
        if max_hop not in HOPS:
            raise ValueError(f"max_hop은 {HOPS} 중 하나: {max_hop}")
        self._driver = driver
        self._params = {"origin": origin, "world": world}
        self.max_hop = max_hop

    def _records(self, query: str, **params: Any) -> list[Mapping[str, Any]]:
        records, _, _ = self._driver.execute_query(query, {**self._params, **params})
        return records

    def _paths(self, query: str, **params: Any) -> Paths:
        return _merge(
            *(
                {r["source_id"]: int(r["paths"])}
                for r in self._records(query, **params)
                if r["source_id"]
            )
        )

    def system_paths(self, systems: Iterable[str]) -> Paths:
        names = sorted(set(systems))
        if not names:
            return {}
        return _merge(
            self._paths(SYSTEM_ERROR_SOURCES_QUERY, systems=names),
            self._paths(SYSTEM_POLICY_SOURCES_QUERY, systems=names),
        )

    def system_sources(self, systems: Iterable[str]) -> frozenset[str]:
        return frozenset(self.system_paths(systems))

    def candidates(self, linked: LinkedEntities) -> GraphCandidates:
        if linked.error_codes:
            return self._from_errors(list(linked.error_codes))
        if linked.systems:
            return self._from_systems(list(linked.systems))
        return GraphCandidates(mode="none", hops={h: frozenset() for h in HOPS})

    def _build(
        self,
        mode: Mode,
        errors: list[str],
        hop_systems: dict[int, list[str]],
        paths: dict[int, Paths],
    ) -> GraphCandidates:
        paths = {h: (paths.get(h, {}) if h <= self.max_hop else {}) for h in HOPS}
        return GraphCandidates(
            mode=mode,
            errors=errors,
            hop_systems={h: s for h, s in hop_systems.items() if h <= self.max_hop},
            hops={h: frozenset(p) for h, p in paths.items()},
            paths=paths,
        )

    def _from_errors(self, codes: list[str]) -> GraphCandidates:
        errors = [r["error"] for r in self._records(ERROR_NODES_QUERY, codes=codes)]
        by_depth: dict[int, set[str]] = {}
        for r in self._records(ERROR_SYSTEMS_QUERY, codes=codes):
            by_depth.setdefault(min(int(r["depth"]), 1), set()).add(r["system"])
        hop1_systems = sorted(by_depth.get(0, set()))
        hop2_systems = sorted(by_depth.get(1, set()))
        paths: dict[int, Paths] = {0: self._paths(ERROR_SOURCES_QUERY, codes=codes)}
        if self.max_hop >= 1:
            paths[1] = _merge(
                self._paths(SOLUTION_SOURCES_QUERY, codes=codes), self.system_paths(hop1_systems)
            )
        if self.max_hop >= 2:
            paths[2] = self.system_paths(hop2_systems)
        return self._build("error", errors, {1: hop1_systems, 2: hop2_systems}, paths)

    def _from_systems(self, systems: list[str]) -> GraphCandidates:
        hop1_systems = sorted(set(systems))
        deps: list[str] = []
        paths: dict[int, Paths] = {0: {}}
        if self.max_hop >= 1:
            paths[1] = self.system_paths(hop1_systems)
        if self.max_hop >= 2:
            deps = sorted(
                r["system"] for r in self._records(SYSTEM_DEPENDENCIES_QUERY, systems=systems)
            )
            paths[2] = self.system_paths(deps)
        return self._build("system", [], {1: hop1_systems, 2: deps}, paths)
