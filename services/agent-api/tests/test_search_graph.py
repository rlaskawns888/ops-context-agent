"""그래프 후보 문서 테스트. Neo4j에 연결하지 않는다 (쿼리별 응답을 돌려주는 가짜 드라이버)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from agent_api.search import graph_search as g
from agent_api.search.entity_link import LinkedEntities

ALL_QUERIES = [
    g.ERROR_NODES_QUERY,
    g.ERROR_SOURCES_QUERY,
    g.SOLUTION_SOURCES_QUERY,
    g.ERROR_SYSTEMS_QUERY,
    g.SYSTEM_DEPENDENCIES_QUERY,
    g.SYSTEM_ERROR_SOURCES_QUERY,
    g.SYSTEM_POLICY_SOURCES_QUERY,
]


class FakeDriver:
    """query → (params → records). 호출 기록을 남긴다."""

    def __init__(self, handlers: Mapping[str, Any]) -> None:
        self.handlers = handlers
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def execute_query(self, query: str, parameters: Mapping[str, Any] | None = None, **kw: Any):
        params = dict(parameters or {})
        self.calls.append((query, params))
        handler = self.handlers.get(query)
        records = handler(params) if callable(handler) else (handler or [])
        return records, None, None


def by_system(table: dict[str, list[str]]):
    """$systems에 든 시스템별 source_id를 합쳐 돌려주는 핸들러.

    경로 수 = 그 문서를 가진 시스템 수."""

    def handler(params: dict[str, Any]) -> list[dict[str, Any]]:
        counts: dict[str, int] = {}
        for name in params["systems"]:
            for s in table.get(name, []):
                counts[s] = counts.get(s, 0) + 1
        return [{"source_id": s, "paths": n} for s, n in sorted(counts.items())]

    return handler


def ids(*xs: str, paths: int = 1) -> list[dict[str, Any]]:
    return [{"source_id": x, "paths": paths} for x in xs]


SYSTEM_ERRORS = {"VPN": ["TK-1", "SL-1"], "MFA": ["TK-2"], "SSO": ["TK-3"]}
SYSTEM_POLICIES = {"VPN": ["PL-1"], "SSO": ["PL-3"]}


def error_driver() -> FakeDriver:
    return FakeDriver(
        {
            g.ERROR_NODES_QUERY: [{"error": "VPN 인증서 만료", "code": "E-101"}],
            g.ERROR_SOURCES_QUERY: ids("GD-008", "SL-1"),
            g.SOLUTION_SOURCES_QUERY: ids("GD-008", "SL-16"),
            g.ERROR_SYSTEMS_QUERY: [
                {"system": "VPN", "depth": 0},
                {"system": "MFA", "depth": 1},
                {"system": "SSO", "depth": 2},
            ],
            g.SYSTEM_ERROR_SOURCES_QUERY: by_system(SYSTEM_ERRORS),
            g.SYSTEM_POLICY_SOURCES_QUERY: by_system(SYSTEM_POLICIES),
        }
    )


def test_queries_are_read_only() -> None:
    write = ("CREATE", "MERGE", "DELETE", "SET ", "REMOVE", "DETACH", "LOAD CSV", "CALL {")
    for q in ALL_QUERIES:
        assert not any(w in q.upper() for w in write), q


def test_error_mode_hops() -> None:
    driver = error_driver()
    linked = LinkedEntities(error_codes=["E-101"], systems=["VPN"])

    c = g.GraphSearcher(driver).candidates(linked)

    assert c.mode == "error"
    assert c.errors == ["VPN 인증서 만료"]
    assert c.hop_systems == {1: ["VPN"], 2: ["MFA", "SSO"]}
    assert c.hop(0) == {"GD-008", "SL-1"}
    assert c.hop(1) == {"GD-008", "SL-16", "TK-1", "SL-1", "PL-1"}  # 해결법 + VPN 시스템 문서
    assert c.hop(2) == {"TK-2", "TK-3", "PL-3"}  # MFA·SSO 시스템 문서
    assert c.upto(0) == c.hop(0)
    assert c.upto(2) == c.hop(0) | c.hop(1) | c.hop(2)


def test_error_mode_passes_codes_and_origins() -> None:
    driver = error_driver()
    g.GraphSearcher(driver).candidates(LinkedEntities(error_codes=["E-101", "E-102"]))

    code_calls = [p for q, p in driver.calls if "codes" in p]
    assert code_calls and all(p["codes"] == ["E-101", "E-102"] for p in code_calls)
    assert all(p["origin"] == "extracted" and p["world"] == "world" for _, p in driver.calls)


def test_error_mode_ignores_linked_systems() -> None:
    # 오류 코드가 있으면 질문의 시스템 링크가 아니라 OCCURS_IN 시스템을 따른다
    driver = error_driver()
    c = g.GraphSearcher(driver).candidates(LinkedEntities(error_codes=["E-101"], systems=["SSO"]))
    assert c.hop_systems[1] == ["VPN"]
    assert not any(q == g.SYSTEM_DEPENDENCIES_QUERY for q, _ in driver.calls)


def test_error_not_in_graph_gives_empty_sets() -> None:
    driver = FakeDriver({})  # 모든 쿼리가 빈 결과
    c = g.GraphSearcher(driver).candidates(LinkedEntities(error_codes=["E-999"]))

    assert c.mode == "error"
    assert c.errors == []
    assert all(c.hop(h) == frozenset() for h in g.HOPS)
    # 시스템이 없으면 시스템 문서 쿼리는 부르지 않는다
    assert not any(q == g.SYSTEM_ERROR_SOURCES_QUERY for q, _ in driver.calls)


def test_system_mode_hops() -> None:
    driver = FakeDriver(
        {
            g.SYSTEM_DEPENDENCIES_QUERY: [{"system": "SSO"}, {"system": "MFA"}],
            g.SYSTEM_ERROR_SOURCES_QUERY: by_system(SYSTEM_ERRORS),
            g.SYSTEM_POLICY_SOURCES_QUERY: by_system(SYSTEM_POLICIES),
        }
    )
    c = g.GraphSearcher(driver).candidates(LinkedEntities(systems=["VPN"]))

    assert c.mode == "system"
    assert c.errors == []
    assert c.hop(0) == frozenset()
    assert c.hop_systems == {1: ["VPN"], 2: ["MFA", "SSO"]}
    assert c.hop(1) == {"TK-1", "SL-1", "PL-1"}
    assert c.hop(2) == {"TK-2", "TK-3", "PL-3"}
    assert not any(q == g.ERROR_NODES_QUERY for q, _ in driver.calls)


def test_no_link_makes_no_queries() -> None:
    driver = FakeDriver({})
    c = g.GraphSearcher(driver).candidates(LinkedEntities())

    assert c.mode == "none"
    assert driver.calls == []
    assert c.upto(2) == frozenset()


def test_null_source_ids_are_dropped() -> None:
    driver = FakeDriver(
        {g.ERROR_SOURCES_QUERY: [{"source_id": None, "paths": 1}, {"source_id": "A", "paths": 1}]}
    )
    c = g.GraphSearcher(driver).candidates(LinkedEntities(error_codes=["E-101"]))
    assert c.hop(0) == {"A"}


def test_to_dict_is_sorted_and_json_ready() -> None:
    c = g.GraphSearcher(error_driver()).candidates(LinkedEntities(error_codes=["E-101"]))
    d = c.to_dict()

    assert d["mode"] == "error"
    assert d["hops"]["0"] == ["GD-008", "SL-1"]
    assert d["hop_systems"] == {"1": ["VPN"], "2": ["MFA", "SSO"]}


@pytest.mark.parametrize("query", ALL_QUERIES)
def test_queries_use_origin_parameters_not_literals(query: str) -> None:
    assert "'extracted'" not in query and '"extracted"' not in query
    assert "'world'" not in query and '"world"' not in query


# -- 경로 수·max_hop (6-2) ------------------------------------------------------


def test_path_counts_merge_within_hop() -> None:
    driver = error_driver()
    driver.handlers = {
        **driver.handlers,
        g.ERROR_SOURCES_QUERY: ids("GD-008", paths=2) + ids("SL-1"),
        g.SOLUTION_SOURCES_QUERY: ids("GD-008", "SL-16"),
    }
    c = g.GraphSearcher(driver).candidates(LinkedEntities(error_codes=["E-101"]))

    assert c.path_count(0, "GD-008") == 2
    assert c.path_count(0, "SL-1") == 1
    # hop1: 해결법 1 + VPN 시스템 문서(TK-1, SL-1, PL-1)는 각 1. GD-008은 해결법만
    assert c.paths[1] == {"GD-008": 1, "SL-16": 1, "TK-1": 1, "SL-1": 1, "PL-1": 1}
    assert c.path_count(1, "없음") == 0


def test_system_paths_sum_error_and_policy_queries() -> None:
    driver = FakeDriver(
        {
            g.SYSTEM_ERROR_SOURCES_QUERY: ids("A", paths=2),
            g.SYSTEM_POLICY_SOURCES_QUERY: ids("A", "B"),
        }
    )
    assert g.GraphSearcher(driver).system_paths(["VPN"]) == {"A": 3, "B": 1}


def test_max_hop_1_skips_hop2_queries() -> None:
    driver = error_driver()
    c = g.GraphSearcher(driver, max_hop=1).candidates(LinkedEntities(error_codes=["E-101"]))

    assert c.hop(2) == frozenset()
    assert c.hop_systems == {1: ["VPN"]}
    system_calls = [p["systems"] for q, p in driver.calls if q == g.SYSTEM_ERROR_SOURCES_QUERY]
    assert system_calls == [["VPN"]]  # MFA·SSO는 조회하지 않는다


def test_max_hop_1_system_mode_skips_dependencies() -> None:
    driver = FakeDriver(
        {
            g.SYSTEM_DEPENDENCIES_QUERY: [{"system": "SSO"}],
            g.SYSTEM_ERROR_SOURCES_QUERY: by_system(SYSTEM_ERRORS),
            g.SYSTEM_POLICY_SOURCES_QUERY: by_system(SYSTEM_POLICIES),
        }
    )
    c = g.GraphSearcher(driver, max_hop=1).candidates(LinkedEntities(systems=["VPN"]))

    assert c.hop(1) == {"TK-1", "SL-1", "PL-1"}
    assert c.hop(2) == frozenset()
    assert not any(q == g.SYSTEM_DEPENDENCIES_QUERY for q, _ in driver.calls)


def test_max_hop_must_be_known() -> None:
    with pytest.raises(ValueError):
        g.GraphSearcher(FakeDriver({}), max_hop=3)
