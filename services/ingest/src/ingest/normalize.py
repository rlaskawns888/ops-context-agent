"""이름 정규화 단계 (05_extract → 06_normalize).

청크별 추출 결과를 world 기준 canonical 이름으로 통일하고, 청크 간 같은 엔티티를 하나로 묶는다.
정책 병합·개정 처리는 다음 단계(8-2)에서 한다. 여기서는 정책이 참조하는 이름만 치환한다.

규칙
- norm_key: 공백 전부 제거 + casefold (world 중복 검사와 같은 규칙)
- 마스터(System·Team·UserGroup·Permission): world canonical/aliases와 norm_key가 같으면
  world canonical로 치환. 추출된 canonical_name을 먼저 보고, 없으면 추출된 aliases를 순서대로 본다.
  못 찾으면 원래 이름을 유지하고 unresolved=true. 속성은 LLM 출력을 대표값으로 쓰지 않는다
  (world 값으로 8-3에서 적재). occurrence의 attrs에 원래 값만 남긴다.
- Error: code가 있으면 norm_key(code)로, 없으면 norm_key(이름)으로 묶는다.
  canonical_name = 가장 많이 등장한 이름 (동률이면 사전순 첫 번째)
  aliases에서 world 마스터 이름(System·Team·UserGroup·Permission canonical·aliases)과
  norm_key가 같은 이름은 뺀다 (리포트 errors.aliases_dropped_master)
- Solution: norm_key(이름)가 같을 때만 묶는다. knowledge_type = 최빈값 (동률이면 official)
- Policy: 이름 앞뒤 공백만 정리. entities에 넣지 않고 청크 간 병합하지 않는다.
  Policy가 끝점인 관계는 policy_relations에 청크 단위로 남기고 Policy가 아닌 끝점만 치환한다.
  8-2에서 (chunk_id, policy 이름)으로 policies 레코드와 연결한다.
- OWNED_BY·DEPENDS_ON·ON 관계는 버린다 (world에서 생성)
- 그 밖의 관계는 끝점 치환 후 같은 (source, type, target)을 1개로 합친다

출력은 같은 입력에 대해 바이트 단위로 같도록 모든 목록을 정렬한다.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from common.schema.knowledge import EntityType, KnowledgeType, RelationType
from common.schema.world import World, normalize_name

MASTER_TYPES: tuple[EntityType, ...] = (
    EntityType.SYSTEM,
    EntityType.TEAM,
    EntityType.USER_GROUP,
    EntityType.PERMISSION,
)
DROPPED_RELATIONS: frozenset[RelationType] = frozenset(
    {RelationType.OWNED_BY, RelationType.DEPENDS_ON, RelationType.ON}
)
_ENTITY_BASE_FIELDS = {"type", "canonical_name", "aliases", "evidence"}


def norm_key(name: str) -> str:
    """이름 비교 키. 모든 공백을 제거하고 casefold한다."""
    return normalize_name(name)


class MasterIndex:
    """world 마스터의 타입별 norm_key → canonical_name."""

    def __init__(self, world: World):
        sections = {
            EntityType.SYSTEM: world.systems,
            EntityType.TEAM: world.teams,
            EntityType.USER_GROUP: world.user_groups,
            EntityType.PERMISSION: world.permissions,
        }
        self._table: dict[str, dict[str, str]] = {}
        self.error_codes: frozenset[str] = frozenset(norm_key(e.code) for e in world.error_codes)
        for etype, items in sections.items():
            table: dict[str, str] = {}
            for item in items:
                for n in (item.canonical_name, *item.aliases):
                    table[norm_key(n)] = item.canonical_name
            self._table[etype] = table

    def is_master_name(self, name: str) -> bool:
        """4개 마스터 타입 중 어느 하나의 canonical·aliases와 norm_key가 같은지."""
        key = norm_key(name)
        return any(key in table for table in self._table.values())

    def resolve(self, etype: str, names: Iterable[str]) -> str | None:
        """names를 순서대로 보고 처음 일치하는 world canonical. 없으면 None."""
        table = self._table[etype]
        for n in names:
            hit = table.get(norm_key(n))
            if hit is not None:
                return hit
        return None


def _most_common(counter: Counter[str]) -> str:
    """최빈값. 동률이면 사전순 첫 번째."""
    return min(counter, key=lambda v: (-counter[v], v))


@dataclass
class _Group:
    type: str
    key: str
    world_canonical: str | None = None  # 마스터 치환 성공 시
    unresolved: bool = False
    names: Counter[str] = field(default_factory=Counter)  # 추출된 canonical_name 등장 횟수
    surface: set[str] = field(default_factory=set)  # 추출된 canonical_name + aliases
    codes: Counter[str] = field(default_factory=Counter)
    knowledge_types: Counter[str] = field(default_factory=Counter)
    occurrences: list[dict[str, Any]] = field(default_factory=list)

    @property
    def canonical(self) -> str:
        return self.world_canonical or _most_common(self.names)

    def aliases_split(self, index: MasterIndex) -> tuple[list[str], list[str]]:
        """(남길 aliases, 마스터 이름이라 뺀 aliases). 마스터 제외는 Error만."""
        aliases = sorted(self.surface - {self.canonical})
        if self.type != EntityType.ERROR:
            return aliases, []
        dropped = [a for a in aliases if index.is_master_name(a)]
        return [a for a in aliases if a not in dropped], dropped

    def to_row(self, index: MasterIndex) -> dict[str, Any]:
        canonical = self.canonical
        row: dict[str, Any] = {
            "type": self.type,
            "canonical_name": canonical,
            "aliases": self.aliases_split(index)[0],
            "unresolved": self.unresolved,
        }
        if self.type == EntityType.SOLUTION:
            row["knowledge_type"] = min(
                self.knowledge_types,
                key=lambda v: (-self.knowledge_types[v], v != KnowledgeType.OFFICIAL, v),
            )
        if self.type == EntityType.ERROR:
            row["code"] = _most_common(self.codes) if self.codes else None
        row["occurrences"] = sorted(
            self.occurrences, key=lambda o: (o["chunk_id"], o["name"], o["evidence"])
        )
        return row


@dataclass
class NormalizeResult:
    entities: list[dict[str, Any]]
    relations: list[dict[str, Any]]
    policy_relations: list[dict[str, Any]]
    policies: list[dict[str, Any]]
    report: dict[str, Any]


def _group_key(index: MasterIndex, entity: dict[str, Any]) -> tuple[str, str, str | None]:
    """(type, 묶음 키, world canonical 또는 None)."""
    etype = entity["type"]
    name = entity["canonical_name"].strip()
    if etype in MASTER_TYPES:
        hit = index.resolve(etype, [name, *entity["aliases"]])
        return etype, norm_key(hit or name), hit
    if etype == EntityType.ERROR and entity.get("code"):
        return etype, "code:" + norm_key(entity["code"]), None
    return etype, norm_key(name), None


def _occurrence(row: dict[str, Any], name: str, evidence: str, attrs=None) -> dict[str, Any]:
    occ = {"chunk_id": row["chunk_id"], "doc_id": row["doc_id"], "name": name, "evidence": evidence}
    if attrs is not None:
        occ["attrs"] = attrs
    return occ


def normalize(rows: list[dict[str, Any]], world: World) -> NormalizeResult:
    """05_extract extractions 행 목록을 정규화한다. 입력 순서와 무관하게 같은 결과를 낸다."""
    index = MasterIndex(world)
    rows = sorted(rows, key=lambda r: r["chunk_id"])
    groups: dict[tuple[str, str], _Group] = {}
    # 청크 안 (type, 추출 이름) → 묶음 키. 관계 끝점 치환용
    local: dict[tuple[str, str, str], tuple[str, str]] = {}
    pre_counts: Counter[str] = Counter()
    policy_entities = 0

    for row in rows:
        cid = row["chunk_id"]
        for e in row["result"]["entities"]:
            etype = e["type"]
            pre_counts[etype] += 1
            if etype == EntityType.POLICY:
                policy_entities += 1
                continue
            _, key, hit = _group_key(index, e)
            g = groups.get((etype, key))
            if g is None:
                g = groups[(etype, key)] = _Group(
                    etype, key, hit, unresolved=(etype in MASTER_TYPES and hit is None)
                )
            name = e["canonical_name"].strip()
            g.names[name] += 1
            g.surface.update([name, *(a.strip() for a in e["aliases"])])
            if etype == EntityType.ERROR and e.get("code"):
                g.codes[e["code"].strip()] += 1
            if etype == EntityType.SOLUTION:
                g.knowledge_types[e["knowledge_type"]] += 1
            attrs = {k: v for k, v in e.items() if k not in _ENTITY_BASE_FIELDS}
            g.occurrences.append(_occurrence(row, name, e["evidence"], attrs))
            local.setdefault((cid, etype, e["canonical_name"]), (etype, key))

    def resolve_name(cid: str, etype: str, name: str) -> str:
        if etype == EntityType.POLICY:
            return name.strip()
        gk = local.get((cid, etype, name))
        if gk is not None:
            return groups[gk].canonical
        # 끝점 검증을 통과했으므로 보통 오지 않는다. 오면 타입 규칙만으로 치환한다
        if etype in MASTER_TYPES:
            return index.resolve(etype, [name]) or name.strip()
        return name.strip()

    merged: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    policy_relations: list[dict[str, Any]] = []
    rel_in: Counter[str] = Counter()
    rel_dropped: Counter[str] = Counter()
    policy_unresolved: Counter[tuple[str, str]] = Counter()
    policies: list[dict[str, Any]] = []

    for row in rows:
        cid = row["chunk_id"]
        for r in row["result"]["relations"]:
            rtype = r["relation_type"]
            rel_in[rtype] += 1
            if rtype in DROPPED_RELATIONS:
                rel_dropped[rtype] += 1
                continue
            src = resolve_name(cid, r["source_type"], r["source_name"])
            tgt = resolve_name(cid, r["target_type"], r["target_name"])
            if EntityType.POLICY in (r["source_type"], r["target_type"]):
                policy_relations.append(
                    {
                        "chunk_id": cid,
                        "doc_id": row["doc_id"],
                        "source_type": r["source_type"],
                        "source": src,
                        "relation_type": rtype,
                        "target_type": r["target_type"],
                        "target": tgt,
                        "evidence": r["evidence"],
                    }
                )
                continue
            key = (r["source_type"], src, rtype, r["target_type"], tgt)
            occ = _occurrence(row, f"{r['source_name']} -> {r['target_name']}", r["evidence"])
            merged[key].append(occ)

        for p in row["result"]["policies"]:
            rec = {"chunk_id": cid, "doc_id": row["doc_id"], **p, "name": p["name"].strip()}
            for fld, etype in (
                ("subject_group", EntityType.USER_GROUP),
                ("system_name", EntityType.SYSTEM),
            ):
                hit = index.resolve(etype, [p[fld]])
                rec[fld] = hit or p[fld].strip()
                rec[f"{fld}_raw"] = p[fld]
                rec[f"{fld}_unresolved"] = hit is None
                if hit is None:
                    policy_unresolved[(fld, p[fld].strip())] += 1
            policies.append(rec)

    entities = sorted(
        (g.to_row(index) for g in groups.values()), key=lambda e: (e["type"], e["canonical_name"])
    )
    relations = [
        {
            "source_type": k[0],
            "source": k[1],
            "relation_type": k[2],
            "target_type": k[3],
            "target": k[4],
            "occurrences": sorted(occs, key=lambda o: (o["chunk_id"], o["name"], o["evidence"])),
        }
        for k, occs in sorted(merged.items())
    ]
    policy_relations.sort(key=lambda r: tuple(r.values()))
    policies.sort(key=lambda p: (p["chunk_id"], p["name"], p["evidence"]))

    report = _report(
        rows, groups, entities, pre_counts, policy_entities, rel_in, rel_dropped,
        relations, policy_relations, policies, policy_unresolved,
    )  # fmt: skip
    report["errors"] = _error_report(groups, index)
    return NormalizeResult(entities, relations, policy_relations, policies, report)


def _report(
    rows, groups, entities, pre_counts, policy_entities, rel_in, rel_dropped,
    relations, policy_relations, policies, policy_unresolved,
) -> dict[str, Any]:  # fmt: skip
    post_counts = Counter(e["type"] for e in entities)
    types = [t.value for t in EntityType if t != EntityType.POLICY]
    unresolved = sorted(
        (
            {"type": g.type, "name": g.canonical, "count": len(g.occurrences)}
            for g in groups.values()
            if g.unresolved
        ),
        key=lambda u: (-u["count"], u["type"], u["name"]),
    )
    error_conflicts = sorted(
        (
            {"code": _most_common(g.codes), "names": dict(sorted(g.names.items()))}
            for g in groups.values()
            if g.type == EntityType.ERROR and g.codes and len(g.names) > 1
        ),
        key=lambda c: c["code"],
    )
    kt_conflicts = sorted(
        (
            {"name": g.canonical, "knowledge_types": dict(sorted(g.knowledge_types.items()))}
            for g in groups.values()
            if g.type == EntityType.SOLUTION and len(g.knowledge_types) > 1
        ),
        key=lambda c: c["name"],
    )
    return {
        "input_chunks": len(rows),
        "entities": {
            "before": {t: pre_counts.get(t, 0) for t in types},
            "after": {t: post_counts.get(t, 0) for t in types},
            "total_before": sum(pre_counts.get(t, 0) for t in types),
            "total_after": len(entities),
        },
        "policy_entities_kept_per_chunk": policy_entities,
        "relations": {
            "input_by_type": dict(sorted(rel_in.items())),
            "dropped_by_type": {t.value: rel_dropped.get(t, 0) for t in sorted(DROPPED_RELATIONS)},
            "merged_input": sum(len(r["occurrences"]) for r in relations),
            "merged_output": len(relations),
            "policy_relations": len(policy_relations),
        },
        "policies": len(policies),
        "unresolved": unresolved,
        "policy_unresolved": [
            {"field": f, "name": n, "count": c}
            for (f, n), c in sorted(policy_unresolved.items(), key=lambda x: (-x[1], x[0]))
        ],
        "error_name_conflicts": error_conflicts,
        "knowledge_type_conflicts": kt_conflicts,
    }


SAMPLE_CHUNK_IDS = 3


def _error_report(groups: dict[tuple[str, str], _Group], index: MasterIndex) -> dict[str, Any]:
    """Error 엔티티(병합 후) 점검: code 유무, world에 없는 code, 마스터 이름이라 뺀 aliases.

    count는 occurrence 수, sample_chunk_ids는 정렬한 chunk_id 앞 3개.
    """
    errors = sorted((g for g in groups.values() if g.type == EntityType.ERROR), key=lambda g: g.key)
    with_code = [g for g in errors if g.codes]
    without_code = [g for g in errors if not g.codes]
    not_in_world = sorted(
        (
            {
                "code": _most_common(g.codes),
                "count": len(g.occurrences),
                "sample_chunk_ids": sorted({o["chunk_id"] for o in g.occurrences})[
                    :SAMPLE_CHUNK_IDS
                ],
            }
            for g in with_code
            if not any(norm_key(c) in index.error_codes for c in g.codes)
        ),
        key=lambda x: (-x["count"], x["code"]),
    )
    dropped = sorted(
        ({"error": g.canonical, "alias": a} for g in errors for a in g.aliases_split(index)[1]),
        key=lambda x: (x["error"], x["alias"]),
    )
    return {
        "with_code": len(with_code),
        "without_code": len(without_code),
        "codes_not_in_world": not_in_world,
        "without_code_names": sorted(
            ({"name": g.canonical, "count": len(g.occurrences)} for g in without_code),
            key=lambda x: (-x["count"], x["name"]),
        ),
        "aliases_dropped_master": {"count": len(dropped), "items": dropped},
    }
