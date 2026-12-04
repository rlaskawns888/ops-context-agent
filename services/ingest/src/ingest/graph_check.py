"""그래프 점검 (8-5). Neo4j는 읽기만 한다.

1. 수량: world 노드·관계 수 vs world.yaml, 추출 노드·관계 수 vs 06_normalize 기준 적재 기대값
   (graph_load.build_rows와 같은 계산 — 권한 미해결 정책 등 제외 반영). 다르면 FAIL.
2. 무결성: 0이어야 하는 항목. 0이 아니면 FAIL.
3. 참고 수치: 값만 기록.
4. 대표 조회: a(기준일·그룹 유효 정책), b(오류 코드 의존 경로·담당 팀·해결법·출처).

판정 함수(judge_counts, judge_integrity, overall_status)는 DB 없이 테스트한다.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Any

from ingest import graph_queries as q
from ingest.graph_load import ORIGIN, _plain
from ingest.graph_world import ORIGIN as WORLD_ORIGIN
from ingest.graph_world import Driver, _records

PASS = "PASS"
FAIL = "FAIL"

# 이름 → 쿼리. 순서가 출력 순서다.
INTEGRITY_QUERIES: dict[str, str] = {
    "policy_without_governs": q.POLICY_WITHOUT_GOVERNS,
    "policy_without_applies_to": q.POLICY_WITHOUT_APPLIES_TO,
    "extracted_node_without_source": q.EXTRACTED_WITHOUT_SOURCE,
    "supersedes_cycle_policies": q.SUPERSEDES_CYCLE,
    "node_without_origin": q.NODE_WITHOUT_ORIGIN,
    "rel_without_origin": q.REL_WITHOUT_ORIGIN,
}
REFERENCE_QUERIES: dict[str, str] = {
    "error_without_occurs_in": q.ERROR_WITHOUT_OCCURS_IN,
    "error_without_resolved_by": q.ERROR_WITHOUT_RESOLVED_BY,
    "solution_without_error": q.SOLUTION_WITHOUT_ERROR,
    "superseded_policy_without_valid_to": q.SUPERSEDED_WITHOUT_VALID_TO,
}


# ---------------------------------------------------------------------------
# 판정 (DB 없이)
# ---------------------------------------------------------------------------


def judge_counts(
    scope: str,
    expected: Mapping[str, Mapping[str, int]],
    actual: Mapping[str, Mapping[str, int]],
) -> list[dict[str, Any]]:
    """expected·actual = {"nodes": {type: n}, "rels": {type: n}}. 기대값 기준으로 행을 만든다."""
    rows = []
    for kind in ("nodes", "rels"):
        for name, n in expected.get(kind, {}).items():
            got = actual.get(kind, {}).get(name, 0)
            rows.append(
                {
                    "scope": scope,
                    "kind": kind,
                    "type": name,
                    "expected": n,
                    "graph": got,
                    "status": PASS if got == n else FAIL,
                }
            )
    return rows


def judge_integrity(results: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """results[name] = {"n": 건수, "samples": [...]}. n == 0이면 PASS."""
    return [
        {
            "check": name,
            "value": r["n"],
            "status": PASS if r["n"] == 0 else FAIL,
            "samples": list(r.get("samples") or []),
        }
        for name, r in results.items()
    ]


def overall_status(*tables: list[dict[str, Any]]) -> str:
    return FAIL if any(row["status"] == FAIL for t in tables for row in t) else PASS


# ---------------------------------------------------------------------------
# 조회
# ---------------------------------------------------------------------------


def _query(driver: Driver, query: str, **params: Any) -> list[dict[str, Any]]:
    return [
        {k: _plain(v) for k, v in dict(r).items()}
        for r in _records(driver, query, origin=ORIGIN, world=WORLD_ORIGIN, **params)
    ]


def _count_queries(driver: Driver, queries: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    return {name: _query(driver, cypher)[0] for name, cypher in queries.items()}


def integrity_results(driver: Driver) -> dict[str, dict[str, Any]]:
    return _count_queries(driver, INTEGRITY_QUERIES)


def reference_results(driver: Driver) -> dict[str, Any]:
    out: dict[str, Any] = _count_queries(driver, REFERENCE_QUERIES)
    kinds = _query(driver, q.SUPERSEDES_BY_KIND)[0]
    out["supersedes"] = {"extracted": kinds["extracted"] or 0, "inferred": kinds["inferred"] or 0}
    return out


def valid_policies(driver: Driver, group: str, on: date) -> list[dict[str, Any]]:
    return _query(driver, q.VALID_POLICIES_QUERY, group=group, on=on)


def error_trace(driver: Driver, code: str) -> dict[str, list[dict[str, Any]]]:
    return {
        "dependencies": _query(driver, q.ERROR_DEPENDENCY_QUERY, code=code),
        "solutions": _query(driver, q.ERROR_SOLUTION_QUERY, code=code),
    }
