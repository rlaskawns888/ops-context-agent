"""정책 병합·개정 처리 (normalize step의 8-2 단계).

8-1이 남긴 청크 단위 정책 레코드(policies)와 Policy 끝점 관계(policy_relations)를
"실제 정책 1개 = 1레코드"로 병합하고, 개정 관계(SUPERSEDES)와 유효기간을 확정한다.

규칙
- 날짜 검증 (병합 전): 레코드 valid_from·valid_to가 해당 청크 본문(머리말 첫 줄 제외)에 적혀 있지
  않으면 null로 바꾸고 unsupported_date로 남긴다. 인정 형식은 YYYY-MM-DD, YYYY.MM.DD, YYYY/MM/DD,
  "YYYY년 M월 D일" (공백·0 패딩 차이 허용). ticket 청크는 본문 첫 줄의 메타 줄
  (티켓 번호 | 분류 | 상태 | 생성일 | 해결일)도 제외한다.
  valid_from이 YYYY-01-01이면 월이 뒤따르지 않는 "YYYY년"도 인정한다 (v3 프롬프트의 연도만 규칙).
- 권한 연결: 레코드마다 같은 (chunk_id, 정책 이름)의 GOVERNS 대상 Permission만 쓴다.
  없으면 missing_governs로 제외 (다른 청크 정보는 쓰지 않는다). 2개 이상이면 권한마다 나눈다.
  user_group은 레코드 subject_group을 쓰고, 같은 청크 APPLIES_TO 대상과 다르면 불일치로 남긴다.
- 병합 키: (UserGroup, Permission, effect, valid_from). policy_id = 키 sha256 앞 16자리.
  valid_from이 null인 레코드는 같은 (UserGroup, Permission, effect)의 날짜 있는 버전이
  정확히 1개면 그쪽에 병합, 0개면 null끼리 병합, 2개 이상이면 날짜 버전에 병합하지 않고
  null 버전으로 두며 ambiguous_null_date로 남긴다.
- 이름: 원래 이름 끝의 "(YYYY-MM-DD)"·"(시행일 미상)"·"(이전)"·"(개정)"·"(신규)"·"(현행)"을
  (여러 개 겹쳐 있어도) 지운 뒤 최빈값 (동률이면 사전순).
  같은 (UserGroup, Permission)에 버전이 2개 이상이면 " (YYYY-MM-DD)" 또는 " (시행일 미상)"을 붙인다.
  canonical_name이 중복되면 실패한다.
- SUPERSEDES: 끝점 (chunk_id, 이름)을 policy_id로 바꾼다. 끝점이 없거나 제외된 정책이면 버리고,
  자기 참조는 버리고, A→B와 B→A가 모두 있으면 둘 다 버린다 (inferred=false).
- 개정 연결 추론: 그 다음 같은 (UserGroup, Permission)의 valid_from 있는 버전을 날짜순으로 놓고,
  인접한 두 버전 사이에 SUPERSEDES가 없으면 새→이전으로 추가한다 (inferred=true).
  valid_from이 null인 버전은 잇지 않는다. 날짜가 같은 인접 버전, 이전→새 방향으로만 추출된 쌍은
  잇지 않고 리포트에 남긴다.
- valid_to: LLM 값(occurrence 최빈값)을 기본으로 두고, SUPERSEDES(새→이전)마다
  이전.valid_to = 새.valid_from - 1일로 덮어쓴다 (새 정책이 여러 개면 가장 이른 값).

출력은 같은 입력에 대해 바이트 단위로 같도록 모든 목록을 정렬한다.
"""

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from itertools import pairwise, product
from typing import Any

from common.schema.knowledge import EntityType, RelationType

UNKNOWN_DATE_SUFFIX = " (시행일 미상)"
_NUM_DATE = re.compile(r"(?<!\d)(\d{4})\s*([-./])\s*(\d{1,2})\s*\2\s*(\d{1,2})(?!\d)")
_KO_DATE = re.compile(r"(?<!\d)(\d{4})\s*년\s*(\d{1,2})\s*월\s*(\d{1,2})\s*일")
_KO_YEAR = re.compile(r"(?<!\d)(\d{4})\s*년(?!\s*\d{1,2}\s*월)")
_TICKET_META = re.compile(r"^\S+ \| 분류: .* \| 상태: .* \| 생성일: .* \| 해결일: .*$")
_NAME_SUFFIX = re.compile(r"(?:\s*\((?:\d{4}-\d{2}-\d{2}|시행일 미상|이전|개정|신규|현행)\))+\s*$")

type RecordKey = tuple[str, str]  # (chunk_id, 정책 이름)
type MergeKey = tuple[str, str, str, str | None]  # (UserGroup, Permission, effect, valid_from)


class PolicyMergeError(ValueError):
    """병합 결과가 규칙을 어길 때 (canonical_name 중복 등)."""


def policy_id(key: MergeKey) -> str:
    payload = json.dumps(list(key), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _most_common(counter: Counter[str]) -> str:
    return min(counter, key=lambda v: (-counter[v], v))


@dataclass
class _Merged:
    key: MergeKey
    names: Counter[str] = field(default_factory=Counter)
    systems: Counter[str] = field(default_factory=Counter)
    llm_valid_to: Counter[str] = field(default_factory=Counter)
    occurrences: list[dict[str, Any]] = field(default_factory=list)
    record_keys: set[RecordKey] = field(default_factory=set)

    @property
    def id(self) -> str:
        return policy_id(self.key)


@dataclass(frozen=True)
class ChunkInfo:
    """날짜 검증용 청크 정보. text는 03_chunk text 그대로 (머리말 첫 줄 포함)."""

    text: str
    created_at: str  # 문서 작성일 YYYY-MM-DD
    source_type: str | None = None

    @property
    def body(self) -> str:
        """머리말을 뺀 본문. ticket이면 본문 첫 줄의 메타 줄도 뺀다."""
        body = self.text.split("\n", 1)[1] if "\n" in self.text else ""
        if self.source_type == "ticket":
            first, _, rest = body.partition("\n")
            if _TICKET_META.match(first):
                return rest
        return body


def dates_in(text: str) -> set[str]:
    """본문에 적힌 날짜 (YYYY-MM-DD). 달력에 없는 날짜는 버린다."""
    found: set[str] = set()
    for y, m, d in [(g[0], g[2], g[3]) for g in _NUM_DATE.findall(text)] + _KO_DATE.findall(text):
        try:
            found.add(date(int(y), int(m), int(d)).isoformat())
        except ValueError:
            continue
    return found


def date_supported(value: str, field_name: str, body: str) -> bool:
    if value in dates_in(body):
        return True
    return (
        field_name == "valid_from"
        and value.endswith("-01-01")
        and value[:4] in set(_KO_YEAR.findall(body))
    )


def base_name(name: str) -> str:
    """이름 끝의 날짜·시행일 미상·버전 표시(이전·개정·신규·현행) 접미사를 지운다."""
    return _NAME_SUFFIX.sub("", name).strip() or name


@dataclass
class PolicyMergeResult:
    policies: list[dict[str, Any]]
    relations: list[dict[str, Any]]
    report: dict[str, Any]


def _rel_occ(r: dict[str, Any]) -> dict[str, Any]:
    return {"chunk_id": r["chunk_id"], "doc_id": r["doc_id"], "evidence": r["evidence"]}


def _find(parent: dict[str, str], x: str) -> str:
    while parent[x] != x:
        x = parent[x]
    return x


def _versioned_name(name: str, valid_from: str | None) -> str:
    return name + (f" ({valid_from})" if valid_from else UNKNOWN_DATE_SUFFIX)


def _validate_dates(
    policies: list[dict[str, Any]], chunks: Mapping[str, ChunkInfo]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    out: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []
    for p in policies:
        info = chunks.get(p["chunk_id"])
        if info is None:
            raise PolicyMergeError(f"청크 본문 없음: {p['chunk_id']} (03_chunk와 추출 결과 불일치)")
        p = dict(p)
        for fld in ("valid_from", "valid_to"):
            value = p[fld]
            if value is not None and not date_supported(value, fld, info.body):
                unsupported.append(
                    {
                        "chunk_id": p["chunk_id"],
                        "name": p["name"],
                        "field": fld,
                        "value": value,
                        "same_as_created_at": value == info.created_at,
                    }
                )
                p[fld] = None
        out.append(p)
    return out, unsupported


def merge_policies(
    policies: list[dict[str, Any]],
    policy_relations: list[dict[str, Any]],
    chunks: Mapping[str, ChunkInfo],
) -> PolicyMergeResult:
    """8-1 산출 정책 레코드·관계를 정책 단위로 병합한다. 입력 순서와 무관하게 같은 결과를 낸다."""
    policies = sorted(policies, key=lambda p: (p["chunk_id"], p["name"], p["evidence"]))
    # 0. 날짜 원문 검증
    policies, unsupported = _validate_dates(policies, chunks)
    by_type: dict[str, dict[RecordKey, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in sorted(policy_relations, key=lambda r: tuple(map(str, r.values()))):
        if r["source_type"] == EntityType.POLICY:
            by_type[r["relation_type"]][(r["chunk_id"], r["source"])].append(r)
    governs, applies = by_type[RelationType.GOVERNS], by_type[RelationType.APPLIES_TO]

    # 1. 권한 연결
    missing_governs: list[dict[str, Any]] = []
    group_mismatch: list[dict[str, Any]] = []
    split: list[tuple[dict[str, Any], str, list[dict[str, Any]]]] = []  # (레코드, 권한, GOVERNS)
    for p in policies:
        rk = (p["chunk_id"], p["name"])
        perms: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in governs.get(rk, []):
            if r["target_type"] == EntityType.PERMISSION:
                perms[r["target"]].append(r)
        if not perms:
            missing_governs.append({"chunk_id": p["chunk_id"], "name": p["name"]})
            continue
        for r in applies.get(rk, []):
            if r["target_type"] == EntityType.USER_GROUP and r["target"] != p["subject_group"]:
                group_mismatch.append(
                    {
                        "chunk_id": p["chunk_id"],
                        "name": p["name"],
                        "subject_group": p["subject_group"],
                        "applies_to": r["target"],
                    }
                )
        for perm in sorted(perms):
            split.append((p, perm, perms[perm]))

    # 2. 병합 키 (null 날짜 분기)
    dated: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for p, perm, _ in split:
        if p["valid_from"] is not None:
            dated[(p["subject_group"], perm, p["effect"])].add(p["valid_from"])
    ambiguous: list[dict[str, Any]] = []
    merged: dict[MergeKey, _Merged] = {}
    governs_occ: dict[MergeKey, list[dict[str, Any]]] = defaultdict(list)
    applies_occ: dict[MergeKey, list[dict[str, Any]]] = defaultdict(list)
    for p, perm, gov_rels in split:
        base = (p["subject_group"], perm, p["effect"])
        valid_from = p["valid_from"]
        if valid_from is None:
            versions = sorted(dated.get(base, ()))
            if len(versions) == 1:
                valid_from = versions[0]
            elif len(versions) > 1:
                ambiguous.append(
                    {
                        "chunk_id": p["chunk_id"],
                        "name": p["name"],
                        "user_group": base[0],
                        "permission": perm,
                        "effect": base[2],
                        "dated_versions": versions,
                    }
                )
        key: MergeKey = (*base, valid_from)
        m = merged.get(key)
        if m is None:
            m = merged[key] = _Merged(key)
        m.names[base_name(p["name"])] += 1
        m.systems[p["system_name"]] += 1
        if p["valid_to"] is not None:
            m.llm_valid_to[p["valid_to"]] += 1
        m.record_keys.add((p["chunk_id"], p["name"]))
        m.occurrences.append(
            {
                "chunk_id": p["chunk_id"],
                "doc_id": p["doc_id"],
                "name": p["name"],
                "evidence": p["evidence"],
                "level": p["level"],
                "conditions": p["conditions"],
                "valid_from": p["valid_from"],
                "valid_to": p["valid_to"],
            }
        )
        governs_occ[key].extend(_rel_occ(r) for r in gov_rels)
        applies_occ[key].extend(
            _rel_occ(r)
            for r in applies.get((p["chunk_id"], p["name"]), [])
            if r["target"] == p["subject_group"]
        )

    by_id = {m.id: m for m in merged.values()}
    record_ids: dict[RecordKey, list[str]] = defaultdict(list)
    for m in merged.values():
        for rk in m.record_keys:
            record_ids[rk].append(m.id)
    excluded = {(x["chunk_id"], x["name"]) for x in missing_governs}

    # 3. 이름
    versions_of: dict[tuple[str, str], list[_Merged]] = defaultdict(list)
    for m in merged.values():
        versions_of[(m.key[0], m.key[1])].append(m)
    names: dict[str, str] = {}
    for vs in versions_of.values():
        for m in vs:
            name = _most_common(m.names)
            names[m.id] = _versioned_name(name, m.key[3]) if len(vs) > 1 else name
    dup = sorted(n for n, c in Counter(names.values()).items() if c > 1)
    if dup:
        raise PolicyMergeError(f"canonical_name 중복: {dup}")

    # 4. SUPERSEDES
    sup_report: dict[str, Any] = {
        "input": 0,
        "dropped_excluded_endpoint": [],
        "dropped_unknown_endpoint": [],
        "dropped_self": 0,
        "dropped_ambiguous_split": [],
        "conflicts": [],
    }
    edges: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)  # (새, 이전)
    for r in by_type[RelationType.SUPERSEDES].values():
        for rel in r:
            if rel["target_type"] != EntityType.POLICY:
                continue
            sup_report["input"] += 1
            ends = [(rel["chunk_id"], rel["source"]), (rel["chunk_id"], rel["target"])]
            entry = {"chunk_id": rel["chunk_id"], "source": rel["source"], "target": rel["target"]}
            if any(e in excluded for e in ends):
                sup_report["dropped_excluded_endpoint"].append(entry)
                continue
            if any(e not in record_ids for e in ends):
                sup_report["dropped_unknown_endpoint"].append(entry)
                continue
            pairs = list(product(sorted(record_ids[ends[0]]), sorted(record_ids[ends[1]])))
            if len(pairs) > 1:  # GOVERNS로 나뉜 정책: 같은 권한끼리만 잇는다
                pairs = [(a, b) for a, b in pairs if by_id[a].key[1] == by_id[b].key[1]]
                if not pairs:
                    sup_report["dropped_ambiguous_split"].append(entry)
                    continue
            for new, old in pairs:
                if new == old:
                    sup_report["dropped_self"] += 1
                    continue
                edges[(new, old)].append(_rel_occ(rel))
    for new, old in sorted(edges):
        if (old, new) in edges and new < old:
            sup_report["conflicts"].append(sorted([names[new], names[old]]))
    conflicted = {e for e in edges if (e[1], e[0]) in edges}
    edges = {e: occ for e, occ in edges.items() if e not in conflicted}
    extracted_used = len(edges)

    # 4-1. 개정 연결 추론 (날짜 있는 인접 버전)
    inferred: set[tuple[str, str]] = set()
    inferred_list: list[dict[str, Any]] = []
    same_date: list[dict[str, Any]] = []
    reverse_only: list[dict[str, Any]] = []
    for (ug, perm), vs in sorted(versions_of.items()):
        dated_vs = sorted(
            (m for m in vs if m.key[3] is not None), key=lambda m: (m.key[3], m.key[2])
        )
        for prev, nxt in pairwise(dated_vs):
            entry = {"user_group": ug, "permission": perm, "new": names[nxt.id],
                     "old": names[prev.id]}  # fmt: skip
            if prev.key[3] == nxt.key[3]:
                same_date.append(entry)
            elif (prev.id, nxt.id) in edges:
                reverse_only.append(entry)
            elif (nxt.id, prev.id) not in edges:
                edges[(nxt.id, prev.id)] = []
                inferred.add((nxt.id, prev.id))
                inferred_list.append(entry)

    # 5. valid_to
    valid_to: dict[str, str | None] = {
        pid: (_most_common(m.llm_valid_to) if m.llm_valid_to else None) for pid, m in by_id.items()
    }
    computed: dict[str, list[tuple[str, str]]] = defaultdict(list)  # 이전 → [(값, 새)]
    no_new_date: list[dict[str, str]] = []
    for new, old in sorted(edges):
        new_from = by_id[new].key[3]
        if new_from is None:
            no_new_date.append({"new": names[new], "old": names[old]})
            continue
        value = (date.fromisoformat(new_from) - timedelta(days=1)).isoformat()
        computed[old].append((value, new))
    valid_to_calc: list[dict[str, Any]] = []
    valid_to_diff: list[dict[str, Any]] = []
    for old in sorted(computed, key=lambda pid: names[pid]):
        value, new = min(computed[old])
        llm = valid_to[old]
        valid_to_calc.append(
            {"policy": names[old], "superseded_by": names[new], "valid_to": value}
            | (
                {"other_candidates": sorted(v for v, _ in computed[old])}
                if len(computed[old]) > 1
                else {}
            )
        )
        if llm is not None and llm != value:
            valid_to_diff.append({"policy": names[old], "llm": llm, "computed": value})
        valid_to[old] = value
    invalid_period = sorted(
        (
            {"policy": names[pid], "valid_from": m.key[3], "valid_to": valid_to[pid]}
            for pid, m in by_id.items()
            if m.key[3] is not None and valid_to[pid] is not None and m.key[3] > valid_to[pid]
        ),
        key=lambda x: x["policy"],
    )

    # 6. 개정 관계 없는 다중 버전 (추론 후)
    unlinked: list[dict[str, Any]] = []
    multi_version_groups = sum(1 for vs in versions_of.values() if len(vs) > 1)
    for (ug, perm), vs in sorted(versions_of.items()):
        if len(vs) < 2:
            continue
        ids = {m.id for m in vs}
        parent = {pid: pid for pid in ids}

        for a, b in edges:
            if a in ids and b in ids:
                parent[_find(parent, a)] = _find(parent, b)
        if len({_find(parent, pid) for pid in ids}) > 1:
            unlinked.append(
                {
                    "user_group": ug,
                    "permission": perm,
                    "versions": sorted(
                        (
                            {"policy_id": m.id, "name": names[m.id], "effect": m.key[2],
                             "valid_from": m.key[3]}
                            for m in vs
                        ),
                        key=lambda v: (v["valid_from"] or "", v["name"]),
                    ),
                }
            )  # fmt: skip

    out_policies = sorted(
        (
            {
                "policy_id": pid,
                "canonical_name": names[pid],
                "user_group": m.key[0],
                "permission": m.key[1],
                "system_name": _most_common(m.systems),
                "effect": m.key[2],
                "valid_from": m.key[3],
                "valid_to": valid_to[pid],
                "occurrences": sorted(
                    m.occurrences, key=lambda o: (o["chunk_id"], o["name"], o["evidence"])
                ),
            }
            for pid, m in by_id.items()
        ),
        key=lambda p: p["canonical_name"],
    )

    def relation(src: str, rtype: str, ttype: str, tgt: str, occs: list[dict[str, Any]]):
        uniq = {json.dumps(o, ensure_ascii=False, sort_keys=True): o for o in occs}
        return {
            "source_type": EntityType.POLICY.value,
            "source": src,
            "relation_type": rtype,
            "target_type": ttype,
            "target": tgt,
            "occurrences": [uniq[k] for k in sorted(uniq)],
        }

    out_relations = [
        relation(m.id, RelationType.GOVERNS.value, EntityType.PERMISSION.value, m.key[1],
                 governs_occ[m.key])
        for m in merged.values()
    ] + [
        relation(m.id, RelationType.APPLIES_TO.value, EntityType.USER_GROUP.value, m.key[0],
                 applies_occ[m.key])
        for m in merged.values()
    ] + [
        relation(new, RelationType.SUPERSEDES.value, EntityType.POLICY.value, old, occ)
        | {"inferred": (new, old) in inferred}
        for (new, old), occ in edges.items()
    ]  # fmt: skip
    out_relations.sort(key=lambda r: (r["relation_type"], r["source"], r["target"]))

    # null이 된 valid_to 중 SUPERSEDES 계산 등으로도 채워지지 않은 것
    unfilled: list[dict[str, Any]] = []
    for u in unsupported:
        if u["field"] != "valid_to":
            continue
        pids = record_ids.get((u["chunk_id"], u["name"]), [])
        if not pids:  # missing_governs로 병합에서 제외된 레코드
            unfilled.append(u | {"policy_id": None, "canonical_name": None})
        for pid in sorted(pids):
            if valid_to[pid] is None:
                unfilled.append(u | {"policy_id": pid, "canonical_name": names[pid]})

    report = {
        "input_records": len(policies),
        "unsupported_date": {
            "count": len(unsupported),
            "same_as_created_at": sum(u["same_as_created_at"] for u in unsupported),
            "items": unsupported,
            "valid_to_unfilled": {"count": len(unfilled), "items": unfilled},
        },
        "missing_governs": missing_governs,
        "split_records": sum(
            1 for p in policies if len(record_ids.get((p["chunk_id"], p["name"]), ())) > 1
        ),
        "subject_group_mismatch": group_mismatch,
        "merged_policies": len(out_policies),
        "ambiguous_null_date": ambiguous,
        "supersedes": {
            "input": sup_report["input"],
            "extracted_used": extracted_used,
            "inferred": len(inferred),
            "used": len(edges),
            "inferred_list": inferred_list,
            "not_inferred_same_date": same_date,
            "not_inferred_reverse_extracted": reverse_only,
            "dropped": {
                "excluded_endpoint": len(sup_report["dropped_excluded_endpoint"]),
                "unknown_endpoint": len(sup_report["dropped_unknown_endpoint"]),
                "self_reference": sup_report["dropped_self"],
                "ambiguous_split": len(sup_report["dropped_ambiguous_split"]),
                "conflict": len(conflicted),
            },
            "conflicts": sup_report["conflicts"],
            "dropped_details": {
                k: sup_report[f"dropped_{k}"]
                for k in ("excluded_endpoint", "unknown_endpoint", "ambiguous_split")
            },
        },
        "valid_to": {
            "computed": valid_to_calc,
            "llm_mismatch": valid_to_diff,
            "new_valid_from_missing": no_new_date,
            "invalid_period": invalid_period,
        },
        "multi_version_groups": multi_version_groups,
        "unlinked_versions": {"count": len(unlinked), "groups": unlinked},
    }
    return PolicyMergeResult(out_policies, out_relations, report)
