"""지식 추출 평가 — 05_extract 추출 결과를 gold 지식과 비교한다.

실행 (레포 루트):
    uv run python -m ingest.run --step extract --doc-ids-file data/ingest_out/scope_gold_docs.txt
    uv run python eval/ingest/eval_extraction.py

입력
- 문서↔gold: data/labels/doc_gold.jsonl (gold_ids가 비어 있지 않은 문서만 평가)
- 정답: data/gold/knowledge/K*.yaml
- 세계관: data/world/world.yaml (System·Team·UserGroup·Permission alias → canonical)
- 예측: data/ingest_out/05_extract/extractions.jsonl (청크 단위)

비교 단위: 문서. 정답 = 문서 gold_ids 지식의 합집합, 예측 = 문서 모든 청크 추출 결과의 합집합.
지표는 전체 문서를 합산한 micro 평균.

매칭 규칙
- 이름 정규화: 공백 전부 제거 + casefold.
  System·Team·UserGroup·Permission은 world alias → canonical을 먼저 적용한다.
- 일반 엔티티: 예측 canonical_name이 gold의 canonical_name 또는 aliases와 같으면 일치.
- Error: 양쪽에 code가 있으면 code(영숫자만)로, 아니면 이름으로.
- Solution: 근거 문장 매칭. 예측 Solution의 evidence와 그 Solution을 가리키는 RESOLVED_BY
  관계의 evidence 중 하나가 gold Solution evidence와 겹치면 일치.
  겹침 = (영숫자·한글만 남긴) 정규화 후 포함 관계, 또는 kiwipiepy 형태소 F1 >= 0.6.
  일치하지 않았고 최고 F1이 0.4 이상이면 경계 사례로 따로 출력한다.
- 관계: 엔티티 매칭 결과로 끝점 이름을 gold canonical로 바꾼 뒤
  (source, relation_type, target) 일치.
- 정책: (UserGroup, Permission, effect) 일치. 예측 정책의 Permission은 같은 청크에서
  그 정책 이름의 Policy가 GOVERNS하는 Permission으로만 정한다. GOVERNS가 없으면 그 정책은
  불일치로 처리하고 오류 패턴 policy_missing_governs로 센다.
  같은 키의 gold가 여럿이면 valid_from이 같은 것을 우선 짝지어 valid_from 일치율을 따로 센다.
- Policy 엔티티: 이름이 아니라 정책 매칭 결과로 일치를 정한다. 예측 Policy 엔티티와 이름이 같은
  예측 정책이 gold 정책과 짝지어지면, 그 gold 정책 이름의 Policy 엔티티와 일치.
  Policy에서 출발·도착하는 관계(GOVERNS·APPLIES_TO·SUPERSEDES)도 이 결과로 이름을 바꾼다.

출력
- eval/results/extraction_<버전>.json: 지표, scenario_type별 재현율, 오류 패턴 집계, 경계 사례,
  문서별 FN·FP (근거 문장 포함)
- eval/results/extraction_<버전>_fp_samples.json: 사람 확인용 FP 샘플 20개
<버전>은 ingest.extract_prompt.EXTRACT_PROMPT_VERSION.

주의: gold에 없는 예측도 실제로는 맞는 사실일 수 있다. 정밀도는 하한값이다.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DOC_GOLD = Path("data/labels/doc_gold.jsonl")
GOLD_DIR = Path("data/gold/knowledge")
WORLD = Path("data/world/world.yaml")
EXTRACT_DIR = Path("data/ingest_out/05_extract")
RESULTS_DIR = Path("eval/results")

F1_MATCH = 0.6
F1_BORDERLINE = 0.4
FP_SAMPLE_SIZE = 20
SEED = 42

PRECISION_NOTE = (
    "gold에 없는 예측(FP)이 실제로는 원문에 맞는 사실일 수 있다. 정밀도는 하한값이다. "
    "fp_samples 파일의 샘플을 사람이 확인해 실제 오류 비율을 따로 기록한다."
)

ENTITY_TYPES = ("System", "Error", "Solution", "Permission", "UserGroup", "Policy", "Team")
WORLD_SECTIONS = {
    "System": "systems",
    "Team": "teams",
    "UserGroup": "user_groups",
    "Permission": "permissions",
}

Key = tuple[str, str]  # (entity type, 정규화 이름). 매칭 안 된 예측은 이름 앞에 "?"를 붙인다
RelKey = tuple[str, str, str, str, str]  # (src_type, src, relation_type, tgt_type, tgt)
PolicyKey = tuple[str, str, str]  # (UserGroup, Permission, effect)

# ---------------------------------------------------------------------------
# 정규화
# ---------------------------------------------------------------------------

_WS = re.compile(r"\s+")
_NON_WORD = re.compile(r"[\W_]+")


def norm_name(name: str) -> str:
    return _WS.sub("", name).casefold()


def norm_code(code: str) -> str:
    return _NON_WORD.sub("", code).casefold()


def norm_text(text: str) -> str:
    """근거 문장 포함 비교용: 영숫자·한글만 남긴다."""
    return _NON_WORD.sub("", text).casefold()


class World:
    """world.yaml의 alias → canonical 매핑."""

    def __init__(self, data: dict[str, Any]):
        self._alias: dict[str, dict[str, str]] = {}
        for etype, section in WORLD_SECTIONS.items():
            table: dict[str, str] = {}
            for item in data.get(section) or []:
                canonical = item["canonical_name"]
                for n in [canonical, *(item.get("aliases") or [])]:
                    table[norm_name(n)] = canonical
            self._alias[etype] = table

    @classmethod
    def load(cls, path: Path) -> World:
        return cls(yaml.safe_load(path.read_text(encoding="utf-8")))

    def canon(self, etype: str, name: str) -> str:
        return self._alias.get(etype, {}).get(norm_name(name), name)

    def key_name(self, etype: str, name: str) -> str:
        return norm_name(self.canon(etype, name))


# ---------------------------------------------------------------------------
# 근거 문장 매칭
# ---------------------------------------------------------------------------

Tokenizer = Callable[[str], list[str]]
_KEEP_SYMBOL_TAGS = {"SL", "SN", "SH"}  # 외국어·숫자·한자는 남기고 문장부호(S*)는 버린다


def kiwi_tokenizer() -> Tokenizer:
    from kiwipiepy import Kiwi

    kiwi = Kiwi()

    def tokenize(text: str) -> list[str]:
        return [
            t.form.casefold()
            for t in kiwi.tokenize(text)
            if not t.tag.startswith("S") or t.tag in _KEEP_SYMBOL_TAGS
        ]

    return tokenize


def token_f1(a: list[str], b: list[str]) -> float:
    if not a or not b:
        return 0.0
    overlap = sum((Counter(a) & Counter(b)).values())
    if overlap == 0:
        return 0.0
    p, r = overlap / len(a), overlap / len(b)
    return 2 * p * r / (p + r)


@dataclass(frozen=True)
class Overlap:
    contained: bool
    f1: float

    @property
    def matched(self) -> bool:
        return self.contained or self.f1 >= F1_MATCH

    @property
    def score(self) -> float:
        return 1.0 if self.contained else self.f1


class EvidenceMatcher:
    def __init__(self, tokenizer: Tokenizer):
        self._tokenize = tokenizer
        self._cache: dict[str, list[str]] = {}

    def tokens(self, text: str) -> list[str]:
        if text not in self._cache:
            self._cache[text] = self._tokenize(text)
        return self._cache[text]

    def overlap(self, a: str, b: str) -> Overlap:
        na, nb = norm_text(a), norm_text(b)
        contained = bool(na and nb) and (na in nb or nb in na)
        return Overlap(contained, token_f1(self.tokens(a), self.tokens(b)))


# ---------------------------------------------------------------------------
# gold
# ---------------------------------------------------------------------------


@dataclass
class GoldEntity:
    key: Key
    type: str
    canonical_name: str
    names: frozenset[str]
    code: str | None
    evidence: str
    knowledge_type: str | None
    gold_ids: set[str] = field(default_factory=set)


@dataclass
class GoldItem:
    """gold 관계·정책 1건."""

    key: Any
    evidence: str
    valid_from: str | None = None
    gold_ids: set[str] = field(default_factory=set)
    entity_key: Key | None = None  # 정책: 같은 이름의 Policy 엔티티 키


MISSING_GOVERNS = "?GOVERNS없음:"


def policy_permissions(
    relations: Iterable[dict[str, Any]], policy_name: str, to_name: Callable[[str], str]
) -> list[str]:
    """정책이 GOVERNS하는 Permission 이름들. 없으면 불일치 표시 1개."""
    perms = [to_name(n) for n in governed_permissions(relations, policy_name)]
    return perms or [MISSING_GOVERNS + norm_name(policy_name)]


def _date_str(v: Any) -> str | None:
    return None if v is None else str(v)


def gold_entity_key(world: World, etype: str, name: str) -> Key:
    return (etype, world.key_name(etype, name))


def build_gold_entity(world: World, gold_id: str, e: dict[str, Any]) -> GoldEntity:
    etype = e["type"]
    names = {world.key_name(etype, n) for n in [e["canonical_name"], *(e.get("aliases") or [])]}
    names |= {norm_name(n) for n in [e["canonical_name"], *(e.get("aliases") or [])]}
    return GoldEntity(
        key=gold_entity_key(world, etype, e["canonical_name"]),
        type=etype,
        canonical_name=e["canonical_name"],
        names=frozenset(names),
        code=e.get("code"),
        evidence=e.get("evidence") or "",
        knowledge_type=e.get("knowledge_type"),
        gold_ids={gold_id},
    )


def governed_permissions(relations: Iterable[dict[str, Any]], policy_name: str) -> list[str]:
    target = norm_name(policy_name)
    return [
        r["target_name"]
        for r in relations
        if r["relation_type"] == "GOVERNS" and norm_name(r["source_name"]) == target
    ]


@dataclass
class DocGold:
    entities: dict[Key, GoldEntity]
    relations: dict[RelKey, GoldItem]
    policies: list[GoldItem]  # 같은 키가 둘 이상일 수 있어 목록으로 둔다


def build_doc_gold(world: World, golds: list[dict[str, Any]]) -> DocGold:
    entities: dict[Key, GoldEntity] = {}
    relations: dict[RelKey, GoldItem] = {}
    policies: list[GoldItem] = []
    for g in golds:
        gid = g["id"]
        for e in g.get("entities") or []:
            ge = build_gold_entity(world, gid, e)
            if ge.key in entities:
                entities[ge.key].gold_ids.add(gid)
            else:
                entities[ge.key] = ge
        for r in g.get("relations") or []:
            key = (
                r["source_type"],
                world.key_name(r["source_type"], r["source_name"]),
                r["relation_type"],
                r["target_type"],
                world.key_name(r["target_type"], r["target_name"]),
            )
            relations.setdefault(key, GoldItem(key, r.get("evidence") or "")).gold_ids.add(gid)
        for p in g.get("policies") or []:
            perms = policy_permissions(
                g.get("relations") or [], p["name"], lambda n: world.key_name("Permission", n)
            )
            ug = world.key_name("UserGroup", p["subject_group"])
            for perm in perms:
                key = (ug, perm, p["effect"])
                item = GoldItem(
                    key,
                    p.get("evidence") or "",
                    _date_str(p.get("valid_from")),
                    entity_key=gold_entity_key(world, "Policy", p["name"]),
                )
                item.gold_ids.add(gid)
                policies.append(item)
    return DocGold(entities, relations, policies)


# ---------------------------------------------------------------------------
# 예측
# ---------------------------------------------------------------------------


@dataclass
class PredEntity:
    type: str
    name: str  # 첫 등장 canonical_name 원문
    name_key: str  # world 정규화 이름
    code: str | None
    evidences: list[str] = field(default_factory=list)  # Solution은 RESOLVED_BY 근거 포함
    knowledge_types: set[str] = field(default_factory=set)
    chunk_ids: set[str] = field(default_factory=set)


def collect_pred_entities(world: World, chunks: list[dict[str, Any]]) -> dict[Key, PredEntity]:
    out: dict[Key, PredEntity] = {}
    for ch in chunks:
        res = ch["result"]
        for e in res["entities"]:
            etype = e["type"]
            key = (etype, world.key_name(etype, e["canonical_name"]))
            pe = out.get(key)
            if pe is None:
                pe = out[key] = PredEntity(etype, e["canonical_name"], key[1], e.get("code"))
            if pe.code is None and e.get("code"):
                pe.code = e["code"]
            pe.evidences.append(e["evidence"])
            if e.get("knowledge_type"):
                pe.knowledge_types.add(e["knowledge_type"])
            pe.chunk_ids.add(ch["chunk_id"])
        for r in res["relations"]:
            if r["relation_type"] != "RESOLVED_BY":
                continue
            key = (r["target_type"], world.key_name(r["target_type"], r["target_name"]))
            if key in out:
                out[key].evidences.append(r["evidence"])
    for pe in out.values():
        pe.evidences = list(dict.fromkeys(pe.evidences))
    return out


# ---------------------------------------------------------------------------
# 엔티티 매칭
# ---------------------------------------------------------------------------


@dataclass
class Borderline:
    pred_name: str
    gold_name: str
    pred_evidence: str
    gold_evidence: str
    f1: float


def _name_match(pred: PredEntity, gold: GoldEntity) -> bool:
    if pred.type == "Error" and pred.code and gold.code:
        return norm_code(pred.code) == norm_code(gold.code)
    return pred.name_key in gold.names


def match_solution(
    pred: PredEntity, golds: list[GoldEntity], matcher: EvidenceMatcher
) -> tuple[GoldEntity | None, Borderline | None]:
    best: tuple[float, GoldEntity, str] | None = None
    border: Borderline | None = None
    for g in golds:
        for ev in pred.evidences:
            ov = matcher.overlap(ev, g.evidence)
            if ov.matched and (best is None or ov.score > best[0]):
                best = (ov.score, g, ev)
            elif (
                not ov.matched and ov.f1 >= F1_BORDERLINE and (border is None or ov.f1 > border.f1)
            ):
                border = Borderline(pred.name, g.canonical_name, ev, g.evidence, round(ov.f1, 4))
    if best is not None:
        return best[1], None
    return None, border


def match_entities(
    preds: dict[Key, PredEntity], gold: DocGold, matcher: EvidenceMatcher
) -> tuple[dict[Key, Key | None], list[Borderline]]:
    """예측 엔티티 키 → 매칭된 gold 엔티티 키 (없으면 None).

    Policy는 이름이 아니라 정책 키로 매칭하므로 여기서는 None으로 두고
    match_policies 결과로 채운다 (assign_policy_entities).
    """
    by_type: dict[str, list[GoldEntity]] = defaultdict(list)
    for g in gold.entities.values():
        by_type[g.type].append(g)
    mapping: dict[Key, Key | None] = {}
    borders: list[Borderline] = []
    for pkey, pe in preds.items():
        candidates = by_type.get(pe.type, [])
        if pe.type == "Policy":
            g = None
        elif pe.type == "Solution":
            g, border = match_solution(pe, candidates, matcher)
            if border is not None:
                borders.append(border)
        else:
            g = next((c for c in candidates if _name_match(pe, c)), None)
        mapping[pkey] = g.key if g else None
    return mapping, borders


def resolve(mapping: dict[Key, Key | None], world: World, etype: str, name: str) -> str:
    """예측 이름을 매칭된 gold 정규화 이름으로. 매칭이 없으면 '?'+정규화 이름."""
    key = (etype, world.key_name(etype, name))
    gkey = mapping.get(key)
    return gkey[1] if gkey else "?" + key[1]


# ---------------------------------------------------------------------------
# 정책 매칭
# ---------------------------------------------------------------------------

PredPolicyKey = tuple[PolicyKey, str | None]  # (정책 키, valid_from)


@dataclass
class PredPolicy:
    evidence: str
    entity_keys: set[Key] = field(default_factory=set)  # 같은 이름의 예측 Policy 엔티티 키


def collect_pred_policies(
    world: World, chunks: list[dict[str, Any]], mapping: dict[Key, Key | None]
) -> tuple[dict[PredPolicyKey, PredPolicy], Counter]:
    """예측 정책을 (UserGroup, Permission, effect)+valid_from으로 모은다.

    Permission은 같은 청크에서 그 정책 이름의 Policy가 GOVERNS하는 Permission으로만 정한다.
    GOVERNS가 없으면 gold와 맞을 수 없는 표시값을 넣어 불일치로 처리한다.
    """
    out: dict[PredPolicyKey, PredPolicy] = {}
    path: Counter = Counter()
    for ch in chunks:
        res = ch["result"]
        for p in res["policies"]:
            perms = policy_permissions(
                res["relations"], p["name"], lambda n: resolve(mapping, world, "Permission", n)
            )
            missing = perms[0].startswith(MISSING_GOVERNS)
            path["missing_governs" if missing else "governs"] += 1
            ug = resolve(mapping, world, "UserGroup", p["subject_group"])
            for perm in perms:
                pk = ((ug, perm, p["effect"]), _date_str(p.get("valid_from")))
                pp = out.setdefault(pk, PredPolicy(p["evidence"]))
                pp.entity_keys.add(("Policy", world.key_name("Policy", p["name"])))
    return out, path


def match_policies(
    preds: Iterable[PredPolicyKey], golds: list[GoldItem]
) -> dict[PredPolicyKey, int]:
    """예측 정책 → gold 정책 인덱스.

    같은 키의 gold가 여럿이면 valid_from이 같은 짝을 먼저 잇는다.
    """
    unused = list(preds)
    assigned: dict[PredPolicyKey, int] = {}
    for strict in (True, False):
        for i, g in enumerate(golds):
            if i in assigned.values():
                continue
            for pk in unused:
                if pk[0] == g.key and (not strict or pk[1] == g.valid_from):
                    unused.remove(pk)
                    assigned[pk] = i
                    break
    return assigned


def assign_policy_entities(
    mapping: dict[Key, Key | None],
    pred_policies: dict[PredPolicyKey, PredPolicy],
    assigned: dict[PredPolicyKey, int],
    gold: DocGold,
) -> None:
    """정책 매칭 결과로 예측 Policy 엔티티 → gold Policy 엔티티를 채운다."""
    for pk, i in sorted(assigned.items(), key=lambda x: x[1]):
        gkey = gold.policies[i].entity_key
        if gkey not in gold.entities:
            continue
        for ekey in pred_policies[pk].entity_keys:
            if ekey in mapping and mapping[ekey] is None:
                mapping[ekey] = gkey


# ---------------------------------------------------------------------------
# 문서 평가
# ---------------------------------------------------------------------------


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: Counts) -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn

    def report(self) -> dict[str, Any]:
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
        }


@dataclass
class DocResult:
    doc_id: str
    gold_ids: list[str]
    entity_counts: dict[str, Counts]
    relation_counts: dict[str, Counts]
    policy_counts: Counts
    valid_from: Counter
    knowledge_type: list[dict[str, Any]]
    policy_permission_path: Counter
    scenario: dict[str, dict[str, Counts]]  # gold_id -> 종류 -> Counts(tp, fn만 사용)
    fn: dict[str, list[dict[str, Any]]]
    fp: dict[str, list[dict[str, Any]]]
    relation_fn_patterns: list[dict[str, Any]]
    borderlines: list[Borderline]


def _rel_str(k: RelKey) -> str:
    return f"({k[0]}){k[1]} -{k[2]}-> ({k[3]}){k[4]}"


def classify_relation_fn(fn_key: RelKey, fp_keys: Iterable[RelKey], matched: set[Key]) -> str:
    """gold 관계 FN의 원인 분류."""
    fp_keys = list(fp_keys)
    if any(k[:4] == fn_key[:4] and k[4] != fn_key[4] for k in fp_keys):
        return "target_wrong"
    if any(k[2:] == fn_key[2:] and k[1] != fn_key[1] for k in fp_keys):
        return "source_wrong"
    if any((k[1], k[4]) == (fn_key[1], fn_key[4]) and k[2] != fn_key[2] for k in fp_keys):
        return "relation_type_wrong"
    if (fn_key[0], fn_key[1]) in matched and (fn_key[3], fn_key[4]) in matched:
        return "entities_matched_relation_missing"
    return "endpoint_entity_missing"


def evaluate_doc(
    doc_id: str,
    golds: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    world: World,
    matcher: EvidenceMatcher,
) -> DocResult:
    gold = build_doc_gold(world, golds)
    preds = collect_pred_entities(world, chunks)
    mapping, borders = match_entities(preds, gold, matcher)
    pred_pols, perm_path = collect_pred_policies(world, chunks, mapping)
    assigned = match_policies(pred_pols, gold.policies)
    assign_policy_entities(mapping, pred_pols, assigned, gold)
    matched_gold: set[Key] = {g for g in mapping.values() if g}

    fn: dict[str, list[dict[str, Any]]] = {"entities": [], "relations": [], "policies": []}
    fp: dict[str, list[dict[str, Any]]] = {"entities": [], "relations": [], "policies": []}

    # --- 엔티티
    entity_counts: dict[str, Counts] = defaultdict(Counts)
    for gkey in matched_gold:
        entity_counts[gkey[0]].tp += 1
    for gkey, ge in gold.entities.items():
        if gkey not in matched_gold:
            entity_counts[gkey[0]].fn += 1
            fn["entities"].append(
                {"type": ge.type, "name": ge.canonical_name, "evidence": ge.evidence}
            )
    for pkey, pe in preds.items():
        if mapping[pkey] is None:
            entity_counts[pe.type].fp += 1
            fp["entities"].append(
                {
                    "type": pe.type,
                    "name": pe.name,
                    "evidence": pe.evidences[0],
                    "chunk_ids": sorted(pe.chunk_ids),
                }
            )

    # --- knowledge_type (매칭된 예측 Solution ↔ gold Solution 쌍)
    knowledge_type: list[dict[str, Any]] = []
    for pkey, pe in preds.items():
        gkey = mapping[pkey]
        if pe.type != "Solution" or gkey is None:
            continue
        g = gold.entities[gkey]
        knowledge_type.append(
            {
                "pred_name": pe.name,
                "gold_name": g.canonical_name,
                "gold": g.knowledge_type,
                "pred": sorted(pe.knowledge_types),
                "agree": pe.knowledge_types == {g.knowledge_type},
            }
        )

    # --- 관계
    pred_rels: dict[RelKey, str] = {}
    for ch in chunks:
        for r in ch["result"]["relations"]:
            key = (
                r["source_type"],
                resolve(mapping, world, r["source_type"], r["source_name"]),
                r["relation_type"],
                r["target_type"],
                resolve(mapping, world, r["target_type"], r["target_name"]),
            )
            pred_rels.setdefault(key, r["evidence"])
    relation_counts: dict[str, Counts] = defaultdict(Counts)
    fp_rel_keys = [k for k in pred_rels if k not in gold.relations]
    for k, ev in pred_rels.items():
        if k in gold.relations:
            relation_counts[k[2]].tp += 1
        else:
            relation_counts[k[2]].fp += 1
            fp["relations"].append({"relation": _rel_str(k), "evidence": ev})
    patterns: list[dict[str, Any]] = []
    for k, item in gold.relations.items():
        if k in pred_rels:
            continue
        relation_counts[k[2]].fn += 1
        kind = classify_relation_fn(k, fp_rel_keys, matched_gold)
        fn["relations"].append({"relation": _rel_str(k), "evidence": item.evidence, "cause": kind})
        entry: dict[str, Any] = {"cause": kind, "relation_type": k[2], "gold": _rel_str(k)}
        if kind == "target_wrong":
            entry["pred_targets"] = sorted(f"({x[3]}){x[4]}" for x in fp_rel_keys if x[:4] == k[:4])
        patterns.append(entry)

    # --- 정책
    policy_counts = Counts(tp=len(assigned))
    valid_from: Counter = Counter(
        "agree" if pk[1] == gold.policies[i].valid_from else "disagree"
        for pk, i in assigned.items()
    )
    matched_policies = set(assigned.values())
    for i, g in enumerate(gold.policies):
        if i not in matched_policies:
            policy_counts.fn += 1
            fn["policies"].append(
                {"policy": list(g.key), "valid_from": g.valid_from, "evidence": g.evidence}
            )
    for pk, pp in pred_pols.items():
        if pk not in assigned:
            policy_counts.fp += 1
            fp["policies"].append(
                {"policy": list(pk[0]), "valid_from": pk[1], "evidence": pp.evidence}
            )

    # --- scenario 재현율 (gold 지식별)
    scenario: dict[str, dict[str, Counts]] = {}
    for g in golds:
        gid = g["id"]
        c = {"entities": Counts(), "relations": Counts(), "policies": Counts()}
        for ge in gold.entities.values():
            if gid in ge.gold_ids:
                if ge.key in matched_gold:
                    c["entities"].tp += 1
                else:
                    c["entities"].fn += 1
        for k, item in gold.relations.items():
            if gid in item.gold_ids:
                if k in pred_rels:
                    c["relations"].tp += 1
                else:
                    c["relations"].fn += 1
        for i, item in enumerate(gold.policies):
            if gid in item.gold_ids:
                if i in matched_policies:
                    c["policies"].tp += 1
                else:
                    c["policies"].fn += 1
        scenario[gid] = c

    return DocResult(
        doc_id=doc_id,
        gold_ids=[g["id"] for g in golds],
        entity_counts=dict(entity_counts),
        relation_counts=dict(relation_counts),
        policy_counts=policy_counts,
        valid_from=valid_from,
        knowledge_type=knowledge_type,
        policy_permission_path=perm_path,
        scenario=scenario,
        fn=fn,
        fp=fp,
        relation_fn_patterns=patterns,
        borderlines=borders,
    )


# ---------------------------------------------------------------------------
# 집계
# ---------------------------------------------------------------------------


def _by_type_report(per_type: dict[str, Counts]) -> dict[str, Any]:
    total = Counts()
    for c in per_type.values():
        total.add(c)
    return {
        "overall": total.report(),
        "by_type": {t: per_type[t].report() for t in sorted(per_type)},
    }


def _rate(agree: int, total: int) -> dict[str, Any]:
    return {"agree": agree, "total": total, "rate": round(agree / total, 4) if total else None}


def aggregate(results: list[DocResult], scenario_of: dict[str, str]) -> dict[str, Any]:
    ent: dict[str, Counts] = defaultdict(Counts)
    rel: dict[str, Counts] = defaultdict(Counts)
    pol = Counts()
    vf: Counter = Counter()
    perm_path: Counter = Counter()
    kt_pairs: list[dict[str, Any]] = []
    scen: dict[str, dict[str, Counts]] = defaultdict(lambda: defaultdict(Counts))
    rel_causes: Counter = Counter()
    target_wrong_by_type: Counter = Counter()
    for r in results:
        for t, c in r.entity_counts.items():
            ent[t].add(c)
        for t, c in r.relation_counts.items():
            rel[t].add(c)
        pol.add(r.policy_counts)
        vf.update(r.valid_from)
        perm_path.update(r.policy_permission_path)
        kt_pairs.extend(r.knowledge_type)
        for gid, kinds in r.scenario.items():
            st = scenario_of.get(gid, "unknown")
            for kind, c in kinds.items():
                scen[st][kind].add(c)
                scen[st]["all"].add(c)
        for p in r.relation_fn_patterns:
            rel_causes[p["cause"]] += 1
            if p["cause"] == "target_wrong":
                target_wrong_by_type[p["relation_type"]] += 1

    kt_mismatch = Counter(f"{p['gold']}->{'/'.join(p['pred'])}" for p in kt_pairs if not p["agree"])
    recall_by_scenario = {
        st: {
            kind: {"tp": c.tp, "total": c.tp + c.fn, "recall": c.report()["recall"]}
            for kind, c in sorted(kinds.items())
        }
        for st, kinds in sorted(scen.items())
    }
    return {
        "entities": _by_type_report(ent),
        "relations": _by_type_report(rel),
        "policies": {
            **pol.report(),
            "valid_from_agreement": _rate(vf["agree"], vf["agree"] + vf["disagree"]),
            "permission_resolution": dict(perm_path),
        },
        "knowledge_type_agreement": _rate(sum(p["agree"] for p in kt_pairs), len(kt_pairs)),
        "recall_by_scenario": recall_by_scenario,
        "error_patterns": {
            "relation_fn_causes": dict(rel_causes.most_common()),
            "relation_target_wrong_by_type": dict(target_wrong_by_type.most_common()),
            "knowledge_type_mismatch": dict(kt_mismatch.most_common()),
            "entity_fn_by_type": {t: c.fn for t, c in sorted(ent.items()) if c.fn},
            "policy_missing_governs": perm_path["missing_governs"],
        },
    }


def fp_samples(results: list[DocResult], n: int, seed: int) -> list[dict[str, Any]]:
    pool = [
        {"doc_id": r.doc_id, "kind": kind, **item}
        for r in results
        for kind, items in r.fp.items()
        for item in items
    ]
    rng = random.Random(seed)
    return sorted(rng.sample(pool, min(n, len(pool))), key=lambda x: (x["doc_id"], x["kind"]))


# ---------------------------------------------------------------------------
# 입출력
# ---------------------------------------------------------------------------


def load_doc_gold(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("gold_ids"):
                    out[row["doc_id"]] = row["gold_ids"]
    return out


def load_golds(gold_dir: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for p in sorted(gold_dir.glob("K*.yaml")):
        g = yaml.safe_load(p.read_text(encoding="utf-8"))
        out[g["id"]] = g
    return out


def load_extractions(path: Path) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("result") is not None:
                    out[row["doc_id"]].append(row)
    return out


def run(
    doc_gold: dict[str, list[str]],
    golds: dict[str, dict[str, Any]],
    extractions: dict[str, list[dict[str, Any]]],
    world: World,
    matcher: EvidenceMatcher,
) -> tuple[dict[str, Any], list[DocResult]]:
    results = [
        evaluate_doc(doc_id, [golds[g] for g in gids], extractions.get(doc_id, []), world, matcher)
        for doc_id, gids in sorted(doc_gold.items())
    ]
    scenario_of = {gid: g["scenario_type"] for gid, g in golds.items()}
    report = aggregate(results, scenario_of)
    borders = [{"doc_id": r.doc_id, **vars(b)} for r in results for b in r.borderlines]
    report["borderline_solutions"] = {"count": len(borders), "items": borders}
    report["docs"] = {
        "evaluated": len(results),
        "without_extraction": sorted(d for d in doc_gold if d not in extractions),
        "chunks": sum(len(extractions.get(d, [])) for d in doc_gold),
    }
    report["per_doc"] = [
        {"doc_id": r.doc_id, "gold_ids": r.gold_ids, "fn": r.fn, "fp": r.fp}
        for r in results
        if any(r.fn.values()) or any(r.fp.values())
    ]
    return report, results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--doc-gold", type=Path, default=DOC_GOLD)
    parser.add_argument("--gold-dir", type=Path, default=GOLD_DIR)
    parser.add_argument("--world", type=Path, default=WORLD)
    parser.add_argument("--extract-dir", type=Path, default=EXTRACT_DIR)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    from ingest.extract_prompt import EXTRACT_PROMPT_VERSION

    summary_path = args.extract_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    if summary.get("prompt_version") not in (None, EXTRACT_PROMPT_VERSION):
        raise SystemExit(
            f"추출 결과 prompt_version({summary['prompt_version']})이 "
            f"현재 EXTRACT_PROMPT_VERSION({EXTRACT_PROMPT_VERSION})과 다릅니다"
        )

    report, results = run(
        load_doc_gold(args.doc_gold),
        load_golds(args.gold_dir),
        load_extractions(args.extract_dir / "extractions.jsonl"),
        World.load(args.world),
        EvidenceMatcher(kiwi_tokenizer()),
    )
    report = {
        "prompt_version": EXTRACT_PROMPT_VERSION,
        "model": summary.get("model"),
        "note": PRECISION_NOTE,
        "match_rules": {"solution_f1_match": F1_MATCH, "solution_f1_borderline": F1_BORDERLINE},
        **report,
    }
    samples = fp_samples(results, FP_SAMPLE_SIZE, SEED)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"extraction_{EXTRACT_PROMPT_VERSION}.json"
    sample_out = args.out_dir / f"extraction_{EXTRACT_PROMPT_VERSION}_fp_samples.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sample_out.write_text(
        json.dumps(
            {"note": PRECISION_NOTE, "seed": SEED, "samples": samples},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print_summary(report)
    print(f"\n-> {out.as_posix()}\n-> {sample_out.as_posix()}")


def print_summary(report: dict[str, Any]) -> None:
    def line(name: str, m: dict[str, Any]) -> str:
        return (
            f"{name:<28} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
            f"(tp={m['tp']} fp={m['fp']} fn={m['fn']})"
        )

    print(f"문서 {report['docs']['evaluated']}건, 청크 {report['docs']['chunks']}개")
    print(line("엔티티 전체", report["entities"]["overall"]))
    for t, m in report["entities"]["by_type"].items():
        print(line(f"  {t}", m))
    print(line("관계 전체", report["relations"]["overall"]))
    for t, m in report["relations"]["by_type"].items():
        print(line(f"  {t}", m))
    print(line("정책", report["policies"]))
    print(f"  valid_from 일치율: {report['policies']['valid_from_agreement']}")
    print(f"  Permission 결정 경로: {report['policies']['permission_resolution']}")
    print(f"knowledge_type 일치율: {report['knowledge_type_agreement']}")
    print("scenario_type별 재현율:")
    for st, kinds in report["recall_by_scenario"].items():
        parts = " ".join(f"{k}={v['recall']:.3f}({v['tp']}/{v['total']})" for k, v in kinds.items())
        print(f"  {st:<20} {parts}")
    print(f"오류 패턴: {json.dumps(report['error_patterns'], ensure_ascii=False)}")
    print(f"Solution 경계 사례: {report['borderline_solutions']['count']}건")
    print(f"주의: {report['note']}")


if __name__ == "__main__":
    main()
