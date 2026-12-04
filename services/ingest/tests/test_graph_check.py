"""graph_check 단계 테스트. Neo4j에 연결하지 않는다 (판정 함수 + 가짜 드라이버)."""

from datetime import date
from typing import Any

import pytest

from ingest import graph_queries as q
from ingest.graph_check import (
    FAIL,
    INTEGRITY_QUERIES,
    PASS,
    REFERENCE_QUERIES,
    integrity_results,
    judge_counts,
    judge_integrity,
    overall_status,
    reference_results,
    valid_policies,
)
from ingest.run import STEPS, main


def _ok(n: int = 0, samples: list[str] | None = None) -> dict[str, Any]:
    return {"n": n, "samples": samples or []}


# -- 무결성 판정 ---------------------------------------------------------------


def test_integrity_all_zero_pass() -> None:
    rows = judge_integrity({name: _ok() for name in INTEGRITY_QUERIES})

    assert [r["check"] for r in rows] == list(INTEGRITY_QUERIES)
    assert all(r["status"] == PASS for r in rows)
    assert overall_status(rows) == PASS


@pytest.mark.parametrize("bad", list(INTEGRITY_QUERIES))
def test_integrity_nonzero_fail(bad: str) -> None:
    results = {name: _ok() for name in INTEGRITY_QUERIES}
    results[bad] = _ok(2, ["Policy:외주 VPN 금지"])

    rows = judge_integrity(results)
    by = {r["check"]: r for r in rows}

    assert by[bad]["status"] == FAIL
    assert by[bad]["value"] == 2
    assert by[bad]["samples"] == ["Policy:외주 VPN 금지"]
    assert all(r["status"] == PASS for name, r in by.items() if name != bad)
    assert overall_status(rows) == FAIL


def test_integrity_missing_samples_ok() -> None:
    rows = judge_integrity({"x": {"n": 0, "samples": None}})

    assert rows == [{"check": "x", "value": 0, "status": PASS, "samples": []}]


# -- 수량 판정 ---------------------------------------------------------------


def test_counts_match_pass() -> None:
    exp = {"nodes": {"Error": 3, "Policy": 2}, "rels": {"GOVERNS": 2}}
    rows = judge_counts("extracted", exp, exp)

    assert [(r["kind"], r["type"], r["status"]) for r in rows] == [
        ("nodes", "Error", PASS),
        ("nodes", "Policy", PASS),
        ("rels", "GOVERNS", PASS),
    ]
    assert all(r["scope"] == "extracted" for r in rows)


def test_counts_mismatch_and_missing_fail() -> None:
    exp = {"nodes": {"Error": 3, "Policy": 2}, "rels": {"GOVERNS": 2}}
    actual = {"nodes": {"Error": 3, "Policy": 1}, "rels": {}}

    rows = judge_counts("extracted", exp, actual)
    by = {r["type"]: r for r in rows}

    assert by["Error"]["status"] == PASS
    assert (by["Policy"]["graph"], by["Policy"]["status"]) == (1, FAIL)
    assert (by["GOVERNS"]["graph"], by["GOVERNS"]["status"]) == (0, FAIL)


def test_overall_combines_tables() -> None:
    counts = judge_counts("world", {"nodes": {"System": 1}}, {"nodes": {"System": 2}})
    integrity = judge_integrity({"a": _ok()})

    assert overall_status(integrity) == PASS
    assert overall_status(counts, integrity) == FAIL


# -- 가짜 드라이버로 조회 ---------------------------------------------------------


class FakeDriver:
    def __init__(self, answers: dict[str, list[dict[str, Any]]]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def execute_query(self, query: str, parameters=None, **_kw):
        self.calls.append((query, dict(parameters or {})))
        return self.answers.get(query, [_ok()]), None, None


def test_integrity_results_reads_every_query() -> None:
    bad = {q.SUPERSEDES_CYCLE: [_ok(2, ["A", "B"])]}
    driver = FakeDriver(bad)

    rows = judge_integrity(integrity_results(driver))

    assert {r["check"]: r["status"] for r in rows}["supersedes_cycle_policies"] == FAIL
    assert [c[0] for c in driver.calls] == list(INTEGRITY_QUERIES.values())
    assert all(c[1]["origin"] == "extracted" and c[1]["world"] == "world" for c in driver.calls)


def test_reference_results_supersedes_split() -> None:
    driver = FakeDriver({q.SUPERSEDES_BY_KIND: [{"extracted": 11, "inferred": 3}]})

    out = reference_results(driver)

    assert set(out) == {*REFERENCE_QUERIES, "supersedes"}
    assert out["supersedes"] == {"extracted": 11, "inferred": 3}


def test_reference_results_empty_supersedes_is_zero() -> None:
    driver = FakeDriver({q.SUPERSEDES_BY_KIND: [{"extracted": None, "inferred": None}]})

    assert reference_results(driver)["supersedes"] == {"extracted": 0, "inferred": 0}


def test_valid_policies_passes_params() -> None:
    row = {"policy": "p", "valid_from": "2026-01-01"}
    driver = FakeDriver({q.VALID_POLICIES_QUERY: [row]})

    got = valid_policies(driver, "외주", date(2026, 12, 1))

    assert got == [row]
    assert driver.calls[0][1]["group"] == "외주"
    assert driver.calls[0][1]["on"] == date(2026, 12, 1)


def test_valid_policies_query_excludes_superseded() -> None:
    assert "NOT EXISTS { (:Policy)-[:SUPERSEDES]->(p) }" in q.VALID_POLICIES_QUERY


def test_queries_are_read_only() -> None:
    texts = [v for k, v in vars(q).items() if k.isupper() and isinstance(v, str)]
    for text in texts:
        upper = text.upper()
        assert not any(w in upper for w in ("MERGE", "CREATE", "DELETE", "SET ", "REMOVE"))


# -- step 등록·CLI -------------------------------------------------------------


def test_step_registered_after_graph_load() -> None:
    names = list(STEPS)

    assert names.index("graph_check") == names.index("graph_load") + 1
    assert STEPS["graph_check"].out_subdir == "09_graph_check"


@pytest.mark.parametrize("flag", ["--check-date", "--check-group", "--check-error"])
def test_check_flags_only_for_graph_check(flag: str) -> None:
    with pytest.raises(SystemExit):
        main(["--step", "graph_load", flag, "2026-12-01"])


def test_check_date_format() -> None:
    with pytest.raises(SystemExit):
        main(["--step", "graph_check", "--check-date", "2026/12/01"])
