"""추출 지식 그래프 적재 (8-4).

06_normalize 결과(Error·Solution·Policy와 그 관계)를 Neo4j에 넣고 8-3의 world 마스터 노드에
연결한다. 모든 추출 노드·관계에 origin="extracted"를 붙인다.

- 노드: Error·Solution은 canonical_name, Policy는 policy_id 기준 MERGE.
- 관계: OCCURS_IN·RESOLVED_BY(relations.jsonl), GOVERNS·APPLIES_TO·SUPERSEDES
  (policy_relations_merged.jsonl). (a)-[:T {origin:"extracted"}]->(b)로 MERGE하고 chunk_ids를 둔다.
  끝점이 마스터(System·Team·UserGroup·Permission)면 world 노드를 MATCH만 한다 (새로 만들지 않음).
  world에 없는 마스터 끝점(unresolved)의 관계는 적재하지 않고 report에 남긴다.
- Source: 추출 노드가 나온 문서 (01_load 기준 doc_id·source_type·created_at·title).
  (Error|Solution|Policy)-[:EXTRACTED_FROM {chunk_id, evidence}]->(Source).
- 모두 UNWIND 배치 + MERGE라 여러 번 실행해도 결과가 같다.
- reset: origin="extracted" 노드·관계와 Source만 지운다. world 노드·관계는 그대로 둔다.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from common.schema.world import World
from ingest.graph_world import ORIGIN as WORLD_ORIGIN
from ingest.graph_world import Driver, GraphSetupError, _batches, _records

ORIGIN = "extracted"
NODE_LABELS: tuple[str, ...] = ("Error", "Solution", "Policy")
MASTER_LABELS: tuple[str, ...] = ("System", "Team", "UserGroup", "Permission")
# 라벨별 MERGE/MATCH 키 속성
KEY: dict[str, str] = {
    "Error": "canonical_name",
    "Solution": "canonical_name",
    "Policy": "policy_id",
    **dict.fromkeys(MASTER_LABELS, "canonical_name"),
}
# 관계 타입 -> (시작 라벨, 끝 라벨)
REL_TYPES: dict[str, tuple[str, str]] = {
    "OCCURS_IN": ("Error", "System"),
    "RESOLVED_BY": ("Error", "Solution"),
    "GOVERNS": ("Policy", "Permission"),
    "APPLIES_TO": ("Policy", "UserGroup"),
    "SUPERSEDES": ("Policy", "Policy"),
}
EXTRACTED_FROM = "EXTRACTED_FROM"
# 적재에 필요한 유니크 제약 (라벨, 속성) — scripts/neo4j_init.cypher
REQUIRED_CONSTRAINTS: tuple[tuple[str, str], ...] = (
    ("Error", "canonical_name"),
    ("Solution", "canonical_name"),
    ("Policy", "policy_id"),
    ("Source", "source_id"),
)
# Solution 속성 중 occurrence attrs에서 대표값을 고르는 것
SOLUTION_ATTRS: tuple[str, ...] = ("valid_from", "valid_to", "steps")


@dataclass
class ExtractedGraphRows:
    """적재용 행과 제외 report.

    nodes[label] = [{key, props}], rels[type] = [{src, dst, props}],
    sources = [{source_id, props}], extracted_from[label] = [{key, source_id, chunk_id, evidence}].
    input_counts[type]는 06_normalize 기준 수 (제외 전). 기대값 = 적재 행 수, 제외 = 입력 - 기대.
    """

    nodes: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    rels: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    sources: list[dict[str, Any]] = field(default_factory=list)
    extracted_from: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    input_counts: dict[str, int] = field(default_factory=dict)
    report: dict[str, Any] = field(default_factory=dict)

    def loaded_counts(self) -> list[tuple[str, str, int]]:
        """(kind, type, 적재 행 수)."""
        return [
            *(("nodes", label, len(self.nodes.get(label, []))) for label in NODE_LABELS),
            ("nodes", "Source", len(self.sources)),
            *(("rels", t, len(self.rels.get(t, []))) for t in REL_TYPES),
            ("rels", EXTRACTED_FROM, sum(len(v) for v in self.extracted_from.values())),
        ]

    def expected(self) -> list[dict[str, Any]]:
        """타입별 (06_normalize 입력, 제외, 기대 적재) 수."""
        out = []
        for kind, name, n in self.loaded_counts():
            n_in = self.input_counts.get(name, n)
            out.append(
                {"kind": kind, "type": name, "input": n_in, "excluded": n_in - n, "expected": n}
            )
        return out


# ---------------------------------------------------------------------------
# 변환 (DB 없이)
# ---------------------------------------------------------------------------


def master_names(world: World) -> dict[str, set[str]]:
    """world 마스터의 라벨별 canonical_name."""
    return {
        "System": {s.canonical_name for s in world.systems},
        "Team": {t.canonical_name for t in world.teams},
        "UserGroup": {g.canonical_name for g in world.user_groups},
        "Permission": {p.canonical_name for p in world.permissions},
    }


def _to_date(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def single_value(values: Iterable[Any]) -> tuple[Any, list[Any]]:
    """null 아닌 값의 종류가 1개면 (그 값, [그 값]), 여러 개면 (None, 종류 목록).

    모두 null이면 (None, [])."""
    distinct: dict[str, Any] = {}
    for v in values:
        if v is not None:
            distinct.setdefault(json.dumps(v, ensure_ascii=False, sort_keys=True), v)
    kinds = list(distinct.values())
    return (kinds[0] if len(kinds) == 1 else None), kinds


def _node(key_prop: str, key: str, **props: Any) -> dict[str, Any]:
    return {"key": key, "props": {key_prop: key, **props, "origin": ORIGIN}}


def _error_row(e: Mapping[str, Any]) -> dict[str, Any]:
    return _node(
        "canonical_name", e["canonical_name"], aliases=list(e["aliases"]), code=e.get("code")
    )


def _solution_row(e: Mapping[str, Any], conflicts: list[dict[str, Any]]) -> dict[str, Any]:
    picked: dict[str, Any] = {}
    for attr in SOLUTION_ATTRS:
        value, kinds = single_value(o.get("attrs", {}).get(attr) for o in e["occurrences"])
        if len(kinds) > 1:
            conflicts.append({"canonical_name": e["canonical_name"], "attr": attr, "values": kinds})
        picked[attr] = value
    return _node(
        "canonical_name",
        e["canonical_name"],
        aliases=list(e["aliases"]),
        knowledge_type=e.get("knowledge_type"),
        valid_from=_to_date(picked["valid_from"]),
        valid_to=_to_date(picked["valid_to"]),
        steps=list(picked["steps"]) if picked["steps"] is not None else None,
    )


def _policy_row(p: Mapping[str, Any]) -> dict[str, Any]:
    return _node(
        "policy_id",
        p["policy_id"],
        canonical_name=p["canonical_name"],
        effect=p["effect"],
        valid_from=_to_date(p.get("valid_from")),
        valid_to=_to_date(p.get("valid_to")),
    )


def _chunk_ids(occurrences: Iterable[Mapping[str, Any]]) -> list[str]:
    return sorted({o["chunk_id"] for o in occurrences})


def unresolved_permission_policies(
    policies: list[Mapping[str, Any]],
    policy_relations: list[Mapping[str, Any]],
    permissions: set[str],
) -> dict[str, dict[str, Any]]:
    """GOVERNS가 1개 이상이고 그 끝점 권한이 전부 world에 없는 정책 (policy_id → report 행).

    권한을 모르는 정책은 판정에 쓸 수 없으므로 노드·관계·EXTRACTED_FROM을 모두 적재하지 않는다.
    """
    governs: dict[str, list[str]] = {}
    for r in policy_relations:
        if r["relation_type"] == "GOVERNS":
            governs.setdefault(r["source"], []).append(r["target"])
    names = {p["policy_id"]: p["canonical_name"] for p in policies}
    return {
        pid: {
            "policy_id": pid,
            "canonical_name": names.get(pid),
            "unresolved_permissions": sorted(set(targets)),
        }
        for pid, targets in governs.items()
        if targets and all(t not in permissions for t in targets)
    }


def build_rows(
    entities: list[Mapping[str, Any]],
    relations: list[Mapping[str, Any]],
    policies: list[Mapping[str, Any]],
    policy_relations: list[Mapping[str, Any]],
    documents: Mapping[str, Mapping[str, Any]],
    masters: Mapping[str, set[str]],
) -> ExtractedGraphRows:
    """06_normalize 산출물 → 적재용 행.

    documents는 doc_id → 01_load 문서(source_type·created_at·title), masters는 world 라벨별 이름.
    마스터 엔티티(entities.jsonl의 System 등)는 노드로 만들지 않는다 (world에서 적재).
    """
    sol_conflicts: list[dict[str, Any]] = []
    dropped = unresolved_permission_policies(policies, policy_relations, masters["Permission"])
    nodes: dict[str, list[dict[str, Any]]] = {
        "Error": [_error_row(e) for e in entities if e["type"] == "Error"],
        "Solution": [_solution_row(e, sol_conflicts) for e in entities if e["type"] == "Solution"],
        "Policy": [_policy_row(p) for p in policies if p["policy_id"] not in dropped],
    }
    occurrences: dict[str, list[tuple[str, list[Mapping[str, Any]]]]] = {
        "Error": [
            (e["canonical_name"], e["occurrences"]) for e in entities if e["type"] == "Error"
        ],
        "Solution": [
            (e["canonical_name"], e["occurrences"]) for e in entities if e["type"] == "Solution"
        ],
        "Policy": [(p["policy_id"], p["occurrences"]) for p in policies],
    }
    known: dict[str, set[str]] = {
        **{label: set(names) for label, names in masters.items()},
        **{label: {r["key"] for r in rows} for label, rows in nodes.items()},
    }

    # -- 관계 ---------------------------------------------------------------
    input_rels: Counter[str] = Counter()
    excluded: list[dict[str, Any]] = []
    merged: dict[tuple[str, str, str], dict[str, Any]] = {}  # (type, src, dst) → 행
    for r in [*relations, *policy_relations]:
        t = r["relation_type"]
        if t not in REL_TYPES:
            continue
        src_label, dst_label = REL_TYPES[t]
        if (r["source_type"], r["target_type"]) != (src_label, dst_label):
            raise ValueError(f"{t} 끝점 타입 불일치: {r['source_type']} -> {r['target_type']}")
        input_rels[t] += 1
        policy_ends = {
            name
            for label, name in ((src_label, r["source"]), (dst_label, r["target"]))
            if label == "Policy" and name in dropped
        }
        if policy_ends and t != "GOVERNS":  # GOVERNS는 아래 unresolved_master로 기록
            excluded.append(
                {
                    "relation_type": t,
                    "source": r["source"],
                    "target": r["target"],
                    "reason": "policy_permission_unresolved",
                    "missing": {"label": "Policy", "name": sorted(policy_ends)[0]},
                    "chunk_ids": _chunk_ids(r["occurrences"]),
                }
            )
            continue
        missing = [
            (label, name)
            for label, name in ((src_label, r["source"]), (dst_label, r["target"]))
            if name not in known[label]
        ]
        if missing:
            # 마스터 미해결이 원인이면 그것을 기록 (제외 정책의 GOVERNS 포함)
            label, name = min(missing, key=lambda m: m[0] not in MASTER_LABELS)
            excluded.append(
                {
                    "relation_type": t,
                    "source": r["source"],
                    "target": r["target"],
                    "reason": "unresolved_master" if label in MASTER_LABELS else "missing_node",
                    "missing": {"label": label, "name": name},
                    "chunk_ids": _chunk_ids(r["occurrences"]),
                }
            )
            continue
        row = merged.setdefault(
            (t, r["source"], r["target"]),
            {"src": r["source"], "dst": r["target"], "chunk_ids": [], "props": {}},
        )
        row["chunk_ids"] = sorted({*row["chunk_ids"], *_chunk_ids(r["occurrences"])})
        if "inferred" in r:
            row["props"]["inferred"] = bool(r["inferred"])
    rels: dict[str, list[dict[str, Any]]] = {t: [] for t in REL_TYPES}
    for (t, _, _), row in merged.items():
        rels[t].append(row)
    excluded_count = Counter(x["relation_type"] for x in excluded)
    # 같은 (type, src, dst)가 여러 행이면 MERGE로 하나가 되므로 기대값에서 빼고 report
    collapsed = {
        t: input_rels[t] - excluded_count[t] - len(rels[t])
        for t in REL_TYPES
        if input_rels[t] - excluded_count[t] != len(rels[t])
    }

    # -- Source·EXTRACTED_FROM --------------------------------------------
    extracted_from: dict[str, list[dict[str, Any]]] = {label: [] for label in NODE_LABELS}
    doc_ids: set[str] = set()
    input_doc_ids: set[str] = set()
    input_extracted_from = 0
    missing_docs: set[str] = set()
    dup_occurrences = 0
    for label, items in occurrences.items():
        for key, occs in items:
            seen: set[str] = set()
            for o in occs:
                if o["chunk_id"] in seen:  # 같은 청크 중복 → 첫 evidence만
                    dup_occurrences += 1
                    continue
                seen.add(o["chunk_id"])
                if o["doc_id"] not in documents:
                    missing_docs.add(o["doc_id"])
                    continue
                input_doc_ids.add(o["doc_id"])
                input_extracted_from += 1
                if label == "Policy" and key in dropped:
                    continue
                doc_ids.add(o["doc_id"])
                extracted_from[label].append(
                    {
                        "key": key,
                        "source_id": o["doc_id"],
                        "chunk_id": o["chunk_id"],
                        "evidence": o.get("evidence"),
                    }
                )
    if missing_docs:
        raise ValueError(f"01_load에 없는 doc_id: {sorted(missing_docs)[:10]}")
    sources = [
        {
            "source_id": doc_id,
            "props": {
                "source_id": doc_id,
                "source_type": documents[doc_id]["source_type"],
                "created_at": _to_date(str(documents[doc_id]["created_at"])),
                "title": documents[doc_id].get("title"),
            },
        }
        for doc_id in sorted(doc_ids)
    ]

    report = {
        "excluded_policies": [dropped[k] for k in sorted(dropped)],
        "excluded_relations": excluded,
        "excluded_by_type": dict(excluded_count),
        "collapsed_duplicate_relations": collapsed,
        "solution_attr_conflicts": sol_conflicts,
        "duplicate_chunk_occurrences": dup_occurrences,
    }
    return ExtractedGraphRows(
        nodes=nodes,
        rels=rels,
        sources=sources,
        extracted_from=extracted_from,
        input_counts={
            "Error": len(nodes["Error"]),
            "Solution": len(nodes["Solution"]),
            "Policy": len(policies),
            "Source": len(input_doc_ids),
            **{t: input_rels[t] for t in REL_TYPES},
            EXTRACTED_FROM: input_extracted_from,
        },
        report=report,
    )


# ---------------------------------------------------------------------------
# Cypher (라벨·관계 타입·키는 위 상수에서만 오므로 문자열 삽입이 안전하다)
# ---------------------------------------------------------------------------


def node_query(label: str) -> str:
    if label not in NODE_LABELS:
        raise ValueError(f"추출 노드 라벨이 아님: {label}")
    key = KEY[label]
    return f"UNWIND $rows AS row MERGE (n:{label} {{{key}: row.key}}) SET n += row.props"


SOURCE_QUERY = "UNWIND $rows AS row MERGE (s:Source {source_id: row.source_id}) SET s += row.props"


def rel_query(rel_type: str) -> str:
    """끝점은 MATCH만 한다 (마스터·추출 노드 모두 새로 만들지 않음)."""
    src, dst = REL_TYPES[rel_type]
    return (
        "UNWIND $rows AS row "
        f"MATCH (a:{src} {{{KEY[src]}: row.src}}) "
        f"MATCH (b:{dst} {{{KEY[dst]}: row.dst}}) "
        f"MERGE (a)-[r:{rel_type} {{origin: $origin}}]->(b) "
        "SET r.chunk_ids = row.chunk_ids, r += row.props "
        "RETURN count(r) AS n"
    )


def extracted_from_query(label: str) -> str:
    if label not in NODE_LABELS:
        raise ValueError(f"추출 노드 라벨이 아님: {label}")
    return (
        "UNWIND $rows AS row "
        f"MATCH (n:{label} {{{KEY[label]}: row.key}}) "
        "MATCH (s:Source {source_id: row.source_id}) "
        f"MERGE (n)-[r:{EXTRACTED_FROM} {{chunk_id: row.chunk_id}}]->(s) "
        "SET r.evidence = row.evidence, r.origin = $origin "
        "RETURN count(r) AS n"
    )


RESET_QUERIES: tuple[str, ...] = (
    "MATCH ()-[r]->() WHERE r.origin = $origin DELETE r RETURN count(*) AS n",
    "MATCH (n) WHERE n.origin = $origin DETACH DELETE n RETURN count(*) AS n",
    "MATCH (s:Source) DETACH DELETE s RETURN count(*) AS n",
)

# a. 기준일에 그룹에 유효한 정책과 그 권한·시스템
VALID_POLICIES_QUERY = """
MATCH (p:Policy {origin: $origin})-[:APPLIES_TO {origin: $origin}]->
      (:UserGroup {canonical_name: $group})
WHERE (p.valid_from IS NULL OR p.valid_from <= $on)
  AND (p.valid_to IS NULL OR p.valid_to >= $on)
OPTIONAL MATCH (p)-[:GOVERNS {origin: $origin}]->(perm:Permission)
OPTIONAL MATCH (perm)-[:ON {origin: $world}]->(s:System)
RETURN p.canonical_name AS policy, p.effect AS effect, perm.canonical_name AS permission,
       s.canonical_name AS system, p.valid_from AS valid_from, p.valid_to AS valid_to
ORDER BY system, permission, policy
"""

# b-1. 오류 → OCCURS_IN 시스템 → DEPENDS_ON 경로(0단계 포함) → 담당 팀
ERROR_DEPENDENCY_QUERY = """
MATCH (e:Error {code: $code, origin: $origin})-[:OCCURS_IN {origin: $origin}]->(s:System)
MATCH p = (s)-[:DEPENDS_ON*0..]->(d:System)
WHERE all(r IN relationships(p) WHERE r.origin = $world)
OPTIONAL MATCH (d)-[:OWNED_BY {origin: $world}]->(t:Team)
RETURN e.canonical_name AS error, [n IN nodes(p) | n.canonical_name] AS path,
       length(p) AS depth, d.canonical_name AS system, t.canonical_name AS owner_team
ORDER BY depth, system
"""

# b-2. 오류 → 해결법 → 출처 문서
ERROR_SOLUTION_QUERY = """
MATCH (e:Error {code: $code, origin: $origin})-[:RESOLVED_BY {origin: $origin}]->(sol:Solution)
OPTIONAL MATCH (sol)-[x:EXTRACTED_FROM]->(src:Source)
RETURN sol.canonical_name AS solution, sol.knowledge_type AS knowledge_type,
       src.source_id AS source_id, src.title AS title, x.chunk_id AS chunk_id
ORDER BY solution, source_id, chunk_id
"""


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------


def missing_constraints(shown: Iterable[Mapping[str, Any]]) -> list[str]:
    """SHOW CONSTRAINTS 결과에서 REQUIRED_CONSTRAINTS 중 없는 것 ("Label.prop")."""
    have = {
        (label, props[0])
        for c in shown
        if str(c.get("type", "")).upper() in ("NODE_PROPERTY_UNIQUENESS", "UNIQUENESS")
        and len(props := list(c.get("properties") or [])) == 1
        for label in c.get("labelsOrTypes") or []
    }
    return [f"{label}.{prop}" for label, prop in REQUIRED_CONSTRAINTS if (label, prop) not in have]


def ensure_ready(driver: Driver) -> None:
    """제약조건과 world 노드가 있어야 적재한다. 없으면 GraphSetupError."""
    shown = _records(driver, "SHOW CONSTRAINTS YIELD type, labelsOrTypes, properties")
    missing = missing_constraints(shown)
    if missing:
        raise GraphSetupError(
            f"Neo4j 제약조건 없음: {', '.join(f'{m} UNIQUE' for m in missing)} "
            "— 먼저 `uv run python scripts/neo4j_init.py`를 실행하세요"
        )
    got = _records(
        driver,
        "MATCH (n:System|Team|UserGroup|Permission) WHERE n.origin = $origin RETURN count(n) AS n",
        origin=WORLD_ORIGIN,
    )
    if not got or got[0]["n"] == 0:
        raise GraphSetupError(
            "world 노드 없음 — graph_world 먼저 실행: "
            "`uv run python -m ingest.run --step graph_world`"
        )


def reset_extracted(driver: Driver) -> dict[str, int]:
    """origin=extracted 관계·노드와 Source를 지운다. world는 건드리지 않는다."""
    names = ("relations", "nodes", "sources")
    return {
        name: _records(driver, q, origin=ORIGIN)[0]["n"]
        for name, q in zip(names, RESET_QUERIES, strict=True)
    }


def _run_linked(driver: Driver, query: str, rows: list[dict[str, Any]], what: str) -> None:
    for batch in _batches(rows):
        got = _records(driver, query, rows=batch, origin=ORIGIN)
        n = got[0]["n"] if got else 0
        if n != len(batch):
            raise GraphSetupError(f"{what}: {len(batch)}건 중 {n}건만 연결됨 (끝점 노드 누락)")


def load_rows(driver: Driver, rows: ExtractedGraphRows) -> None:
    """노드·Source 먼저, 관계·EXTRACTED_FROM은 그다음. MATCH 실패 행이 있으면 에러."""
    for label in NODE_LABELS:
        for batch in _batches(rows.nodes.get(label, [])):
            driver.execute_query(node_query(label), {"rows": batch})
    for batch in _batches(rows.sources):
        driver.execute_query(SOURCE_QUERY, {"rows": batch})
    for rel_type in REL_TYPES:
        _run_linked(driver, rel_query(rel_type), rows.rels.get(rel_type, []), rel_type)
    for label in NODE_LABELS:
        _run_linked(
            driver,
            extracted_from_query(label),
            rows.extracted_from.get(label, []),
            f"{EXTRACTED_FROM}({label})",
        )


def graph_counts(driver: Driver) -> dict[str, dict[str, int]]:
    """origin=extracted 노드·관계 수와 Source 수."""

    def one(query: str) -> int:
        return _records(driver, query, origin=ORIGIN)[0]["n"]

    nodes = {
        label: one(f"MATCH (n:{label}) WHERE n.origin = $origin RETURN count(n) AS n")
        for label in NODE_LABELS
    }
    nodes["Source"] = one("MATCH (n:Source) RETURN count(n) AS n")
    rels = {
        t: one(f"MATCH (:{s})-[r:{t}]->(:{d}) WHERE r.origin = $origin RETURN count(r) AS n")
        for t, (s, d) in REL_TYPES.items()
    }
    rels[EXTRACTED_FROM] = one(
        f"MATCH (:Error|Solution|Policy)-[r:{EXTRACTED_FROM}]->(:Source) "
        "WHERE r.origin = $origin RETURN count(r) AS n"
    )
    return {"nodes": nodes, "rels": rels}


def compare_counts(
    expected: list[dict[str, Any]], actual: dict[str, dict[str, int]]
) -> list[dict[str, Any]]:
    return [{**row, "graph": actual[row["kind"]].get(row["type"], 0)} for row in expected]


def _plain(value: Any) -> Any:
    """neo4j Date 등 → JSON 직렬화 가능한 값."""
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return str(value)


def _query(driver: Driver, query: str, **params: Any) -> list[dict[str, Any]]:
    return [
        {k: _plain(v) for k, v in dict(r).items()}
        for r in _records(driver, query, origin=ORIGIN, world=WORLD_ORIGIN, **params)
    ]


def valid_policies(driver: Driver, group: str, on: date) -> list[dict[str, Any]]:
    return _query(driver, VALID_POLICIES_QUERY, group=group, on=on)


def error_trace(driver: Driver, code: str) -> dict[str, list[dict[str, Any]]]:
    return {
        "dependencies": _query(driver, ERROR_DEPENDENCY_QUERY, code=code),
        "solutions": _query(driver, ERROR_SOLUTION_QUERY, code=code),
    }
