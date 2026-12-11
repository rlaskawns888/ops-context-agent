"""검색 평가셋 초안 생성 — 질문 → 정답 문서 목록 100문항 (Recall@5 측정용).

실행 (레포 루트):
    uv run python eval/search/make_eval_set.py --dry-run   # LLM 호출 없이 배분·호출 수만
    uv run python eval/search/make_eval_set.py

입력
- gold 지식: data/gold/knowledge/K*.yaml (프롬프트 입력은 이것뿐)
- 문서↔gold: data/labels/doc_gold.jsonl (정답 문서 계산)
- 세계관: data/world/world.yaml (no_answer 프롬프트의 '이미 있는 시스템' 목록·제외 검사)
- data/raw/*.jsonl: no_answer 핵심 명사의 등장 여부 확인에만 쓴다. 프롬프트에 넣지 않는다.
3단계 산출물(data/ingest_out, Neo4j, pgvector)은 읽지 않는다.

문항 구성 (총 100)
- base: 제외 후 gold 1개당 1문항
- variant: 90 - base. seed로 scenario_type별 고르게 뽑고, alias → colloquial → symptom을 돌아가며
  배정한다. symptom 차례인데 Error code가 없는 gold면 다음 방식으로 넘긴다.
- no_answer: 10 (general_affairs 5 + unknown_it 5). 핵심 명사가 data/raw에 등장하거나
  질문에 world 시스템 이름이 들어가면 후보에서 빼고 금지 명사를 넣어 다시 생성한다.

정답 필드
- answer_doc_ids: doc_gold에서 gold_ids 또는 related_gold_ids에 해당 gold가 있는 문서
- answer_doc_ids_strict: gold_ids에 있는 문서만
- no_answer는 둘 다 빈 목록

누수 검사 (표시만): kiwipiepy 내용어 형태소 기준 질문 vs gold evidence 문장 F1 최댓값 = leak_score,
0.6 이상이면 leak_flag.

캐시: data/generated/eval_cache/search_v1/<sha256>.json. 재실행 시 LLM 호출 없음.

출력: eval/datasets/search_v1_draft.jsonl, search_v1_review.csv (UTF-8 BOM),
search_v1_manifest.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from eval_set_prompt import (
    NO_ANSWER_CATEGORIES,
    PROMPT_VERSION,
    GeneratedQuestion,
    NoAnswerBatch,
    NoAnswerItem,
    QType,
    VariantStyle,
    build_no_answer_messages,
    build_question_messages,
    error_codes,
)

GOLD_DIR = Path("data/gold/knowledge")
DOC_GOLD = Path("data/labels/doc_gold.jsonl")
WORLD = Path("data/world/world.yaml")
RAW_DIR = Path("data/raw")
OUT_DIR = Path("eval/datasets")
CACHE_DIR = Path("data/generated/eval_cache/search_v1")
DATASET = "search_v1"

SEED = 42
TOTAL = 100
N_NO_ANSWER_PER_CATEGORY = 5
N_NO_ANSWER_CANDIDATES = 8
MAX_NO_ANSWER_ATTEMPTS = 3
STYLES: tuple[VariantStyle, ...] = ("alias", "colloquial", "symptom")
LEAK_THRESHOLD = 0.6
LANGFUSE_TAGS = ["eval_set"]

# 임원·배포시스템·운영계 배포 정책이 gold 사이에서 충돌 → 평가셋에서 제외
EXCLUDED_GOLD: dict[str, str] = {
    "K033": "임원 운영계 배포: 기간 제한 없는 REQUIRE_APPROVAL. K045의 2025년 ALLOW 구간과 충돌",
    "K045": "임원 운영계 배포: 2025 ALLOW → 2026 REQUIRE_APPROVAL. K033과 2025년 구간 충돌",
}

_META_RE = re.compile(r"K\d{3}|gold|GD-\d|MN-\d|SL-\d|TK-\d", re.IGNORECASE)
_YEAR_RE = re.compile(r"20\d\d\s*년|20\d\d-\d\d")

# ---------------------------------------------------------------------------
# 로딩
# ---------------------------------------------------------------------------


def load_golds(gold_dir: Path) -> dict[str, dict[str, Any]]:
    golds = {}
    for p in sorted(gold_dir.glob("K*.yaml")):
        g = yaml.safe_load(p.read_text(encoding="utf-8"))
        golds[g["id"]] = g
    return golds


def load_doc_gold(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def answer_fields(gold_id: str, doc_gold: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """(answer_doc_ids, answer_doc_ids_strict). strict = gold_ids만, 전체 = gold_ids ∪ related."""
    strict = sorted(d["doc_id"] for d in doc_gold if gold_id in d["gold_ids"])
    related = {d["doc_id"] for d in doc_gold if gold_id in (d.get("related_gold_ids") or [])}
    return sorted(set(strict) | related), strict


def world_system_names(world: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for s in world.get("systems") or []:
        names.append(s["canonical_name"])
        names.extend(s.get("aliases") or [])
    return names


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()


class RawIndex:
    """data/raw 문서 텍스트. 핵심 명사가 몇 개 문서에 등장하는지 세는 용도로만 쓴다."""

    def __init__(self, docs: dict[str, str]) -> None:
        self._docs = {doc_id: _squash(text) for doc_id, text in docs.items()}

    @classmethod
    def load(cls, raw_dir: Path) -> RawIndex:
        docs: dict[str, str] = {}
        for p in sorted(raw_dir.glob("*.jsonl")):
            with p.open(encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    doc_id = rec.get("doc_id") or f"{p.stem}:{i}"
                    docs[doc_id] = json.dumps(rec, ensure_ascii=False)
        return cls(docs)

    def __len__(self) -> int:
        return len(self._docs)

    def count(self, term: str) -> int:
        t = _squash(term)
        if not t:
            return 0
        return sum(t in text for text in self._docs.values())


# ---------------------------------------------------------------------------
# 문항 배분
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanItem:
    qtype: QType
    gold_id: str
    style: VariantStyle | None = None


def plan_questions(
    golds: dict[str, dict[str, Any]], seed: int, n_total: int = TOTAL, n_no_answer: int = 10
) -> list[PlanItem]:
    """base(gold 순) + variant(유형 교차 순). golds는 제외 후 목록."""
    base = [PlanItem("base", gid) for gid in sorted(golds)]
    n_variant = n_total - n_no_answer - len(base)
    if n_variant < 0:
        raise ValueError(f"gold {len(base)}개가 base 상한 {n_total - n_no_answer}를 넘습니다")
    rng = random.Random(seed)

    by_type: dict[str, list[str]] = {}
    for gid in sorted(golds):
        by_type.setdefault(golds[gid]["scenario_type"], []).append(gid)
    types = sorted(by_type)
    quota = dict.fromkeys(types, n_variant // len(types))
    for t in rng.sample(types, n_variant % len(types)):
        quota[t] += 1
    picked: dict[str, list[str]] = {}
    for t in types:
        if quota[t] > len(by_type[t]):
            raise ValueError(f"{t}: variant {quota[t]}개 > gold {len(by_type[t])}개")
        picked[t] = rng.sample(by_type[t], quota[t])

    order = types[:]
    rng.shuffle(order)
    interleaved: list[str] = []
    for i in range(max(quota.values(), default=0)):
        interleaved.extend(picked[t][i] for t in order if i < len(picked[t]))

    variants: list[PlanItem] = []
    ptr = 0
    for gid in interleaved:
        has_code = bool(error_codes(golds[gid]))
        while STYLES[ptr % len(STYLES)] == "symptom" and not has_code:
            ptr += 1
        variants.append(PlanItem("variant", gid, STYLES[ptr % len(STYLES)]))
        ptr += 1
    return base + variants


# ---------------------------------------------------------------------------
# LLM 호출 + 캐시
# ---------------------------------------------------------------------------


def _sha(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def question_cache_key(
    gold: dict[str, Any], qtype: str, style: str | None, prompt_version: str, model: str
) -> str:
    return _sha(
        {"gold": gold, "qtype": qtype, "style": style, "prompt": prompt_version, "model": model}
    )


def no_answer_cache_key(
    category: str,
    attempt: int,
    banned: Sequence[str],
    existing: Sequence[str],
    prompt_version: str,
    model: str,
) -> str:
    return _sha(
        {
            "qtype": "no_answer",
            "category": category,
            "attempt": attempt,
            "banned": list(banned),
            "existing": list(existing),
            "prompt": prompt_version,
            "model": model,
        }
    )


@dataclass
class UsageTally:
    """호출 수·토큰·비용 합계. 비용을 모르는 항목이 하나라도 있으면 cost_usd는 None."""

    calls: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = 0.0

    def add(self, usage: dict[str, Any], cost_usd: float | None) -> None:
        self.calls += 1
        self.input_tokens += usage.get("input_tokens", 0)
        self.cached_input_tokens += usage.get("cached_input_tokens", 0)
        self.output_tokens += usage.get("output_tokens", 0)
        if cost_usd is None or self.cost_usd is None:
            self.cost_usd = None
        else:
            self.cost_usd += cost_usd

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": None if self.cost_usd is None else round(self.cost_usd, 6),
        }


@dataclass
class Generator:
    """client.chat(...) 결과를 캐시한다. client는 common.llm.LLMClient 또는 테스트용 가짜.

    캐시 파일에 호출별 usage(토큰)와 cost_usd를 함께 저장한다.
    - this_run: 이번 실행에서 실제로 호출한 몫
    - total: 이번 평가셋에 쓰인 모든 응답(캐시 적중 + 새 호출)의 저장된 usage 합계
    """

    client: Any
    model: str
    cache_dir: Path
    cache_hits: int = 0
    this_run: UsageTally = field(default_factory=UsageTally)
    total: UsageTally = field(default_factory=UsageTally)

    @property
    def calls(self) -> int:
        return self.this_run.calls

    def get[T: BaseModel](
        self,
        key: str,
        messages: list[dict[str, str]],
        response_model: type[T],
        *,
        name: str,
        metadata: dict[str, Any],
    ) -> T:
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            self.cache_hits += 1
            cached = json.loads(path.read_text(encoding="utf-8"))
            self.total.add(cached.get("usage") or {}, cached.get("cost_usd"))
            return response_model.model_validate(cached["response"])
        result = self.client.chat(
            messages,
            response_model,
            name=name,
            reasoning_effort="low",
            tags=LANGFUSE_TAGS,
            metadata=metadata,
        )
        u = result.usage
        usage = {
            "input_tokens": u.input_tokens,
            "cached_input_tokens": u.cached_input_tokens,
            "output_tokens": u.output_tokens,
        }
        self.this_run.add(usage, result.cost_usd)
        self.total.add(usage, result.cost_usd)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "response": result.parsed.model_dump(),
                    "usage": usage,
                    "cost_usd": result.cost_usd,
                    "metadata": metadata,
                },
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        return result.parsed


# ---------------------------------------------------------------------------
# no_answer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NoAnswerCandidate:
    category: str
    question: str
    terms: list[str]
    hits: dict[str, int]
    world_hits: list[str]

    @property
    def accepted(self) -> bool:
        return bool(self.terms) and not self.world_hits and not any(self.hits.values())


def check_no_answer(
    category: str, item: NoAnswerItem, raw: RawIndex, world_names: Sequence[str]
) -> NoAnswerCandidate:
    terms = [t.strip() for t in item.key_terms if t.strip()]
    hits = {t: raw.count(t) for t in terms}
    q = _squash(item.question)
    world_hits = [n for n in world_names if len(_squash(n)) >= 2 and _squash(n) in q]
    return NoAnswerCandidate(category, item.question.strip(), terms, hits, world_hits)


def generate_no_answer(
    gen: Generator,
    raw: RawIndex,
    world_names: list[str],
    rng: random.Random,
    *,
    n_per_category: int = N_NO_ANSWER_PER_CATEGORY,
) -> tuple[list[NoAnswerCandidate], list[NoAnswerCandidate]]:
    """(선택된 후보, 버린 후보). 카테고리 순서대로 n_per_category개씩."""
    chosen: list[NoAnswerCandidate] = []
    rejected: list[NoAnswerCandidate] = []
    for category in NO_ANSWER_CATEGORIES:
        pool: list[NoAnswerCandidate] = []
        banned: list[str] = []
        for attempt in range(MAX_NO_ANSWER_ATTEMPTS):
            existing = [c.question for c in pool]
            messages = build_no_answer_messages(
                category, N_NO_ANSWER_CANDIDATES, world_names, banned, existing
            )
            key = no_answer_cache_key(
                category, attempt, banned, existing, PROMPT_VERSION, gen.model
            )
            batch = gen.get(
                key,
                messages,
                NoAnswerBatch,
                name="eval_set_no_answer",
                metadata={"dataset": DATASET, "category": category, "attempt": attempt},
            )
            for item in batch.items:
                cand = check_no_answer(category, item, raw, world_names)
                dup = any(_squash(c.question) == _squash(cand.question) for c in pool)
                if cand.accepted and not dup:
                    pool.append(cand)
                elif not cand.accepted:
                    rejected.append(cand)
                    for t in [t for t, n in cand.hits.items() if n] + cand.world_hits:
                        if t not in banned:
                            banned.append(t)
            if len(pool) >= n_per_category:
                break
        if len(pool) < n_per_category:
            raise RuntimeError(
                f"no_answer {category}: {MAX_NO_ANSWER_ATTEMPTS}회 시도 후 후보 {len(pool)}개"
            )
        idx = sorted(rng.sample(range(len(pool)), n_per_category))
        chosen.extend(pool[i] for i in idx)
    return chosen, rejected


# ---------------------------------------------------------------------------
# 누수 검사
# ---------------------------------------------------------------------------

Tokenizer = Callable[[str], list[str]]
_CONTENT_TAGS = ("NNG", "NNP", "VV", "VA", "XR", "SL", "SN")
# 내용어 태그지만 뜻이 거의 없는 형식 용언 (하다·되다·있다·어떻다 등)
_LIGHT_STEMS = frozenset({"하", "되", "있", "없", "않", "어떻", "이렇", "그렇"})


def kiwi_content_tokenizer() -> Tokenizer:
    """내용어 형태소만 (명사·동사·형용사 어간·어근·외국어·숫자).

    조사·어미·부호와 형식 용언(_LIGHT_STEMS)은 버린다.
    """
    from kiwipiepy import Kiwi

    kiwi = Kiwi()

    def tokenize(text: str) -> list[str]:
        return [
            t.form.casefold()
            for t in kiwi.tokenize(text)
            if t.tag.startswith(_CONTENT_TAGS) and t.form not in _LIGHT_STEMS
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


def evidence_sentences(gold: dict[str, Any]) -> list[str]:
    seen: list[str] = []
    for section in ("entities", "relations", "policies"):
        for item in gold.get(section) or []:
            ev = item.get("evidence")
            if ev and ev not in seen:
                seen.append(ev)
    return seen


def leak_score(question: str, gold: dict[str, Any], tokenize: Tokenizer) -> float:
    q = tokenize(question)
    return round(
        max((token_f1(q, tokenize(ev)) for ev in evidence_sentences(gold)), default=0.0), 3
    )


# ---------------------------------------------------------------------------
# 조립
# ---------------------------------------------------------------------------


def rule_violations(question: str, gold: dict[str, Any] | None) -> list[str]:
    out = []
    if _META_RE.search(question):
        out.append("meta")
    if (
        gold
        and gold["scenario_type"] in ("policy", "policy_revision")
        and _YEAR_RE.search(question)
    ):
        out.append("date_in_policy")
    if gold is None and re.search(r"E-?\d{3}", question):
        out.append("error_code_in_no_answer")
    return out


def gold_summary(gold: dict[str, Any], n: int = 4) -> str:
    names = [e["canonical_name"] for e in gold.get("entities") or []]
    return " / ".join(names[:n])


@dataclass
class BuildResult:
    records: list[dict[str, Any]]
    csv_rows: list[dict[str, Any]]
    manifest: dict[str, Any]


def build(
    *,
    gen: Generator,
    golds_all: dict[str, dict[str, Any]],
    doc_gold: list[dict[str, Any]],
    world: dict[str, Any],
    raw: RawIndex,
    tokenize: Tokenizer,
    seed: int = SEED,
) -> BuildResult:
    golds = {k: v for k, v in golds_all.items() if k not in EXCLUDED_GOLD}
    plan = plan_questions(golds, seed)
    n_no_answer = TOTAL - len(plan)

    records: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []

    def add(rec: dict[str, Any], summary: str, terms: str, hits: str) -> None:
        rec = {"qid": f"Q{len(records) + 1:03d}", **rec}
        records.append(rec)
        csv_rows.append(
            {
                "qid": rec["qid"],
                "qtype": rec["qtype"],
                "variant_style": rec["variant_style"] or "",
                "gold_id": rec["gold_id"] or "",
                "gold_type": rec["gold_type"] or "",
                "gold_summary": summary,
                "question": rec["question"],
                "leak_score": "" if rec["leak_score"] is None else rec["leak_score"],
                "leak_flag": rec["leak_flag"],
                "no_answer_terms": terms,
                "no_answer_hits": hits,
                "verdict": "",
                "fixed_question": "",
                "core30": "",
            }
        )

    for item in plan:
        gold = golds[item.gold_id]
        key = question_cache_key(gold, item.qtype, item.style, PROMPT_VERSION, gen.model)
        out = gen.get(
            key,
            build_question_messages(gold, item.qtype, item.style),
            GeneratedQuestion,
            name="eval_set_question",
            metadata={
                "dataset": DATASET,
                "gold_id": item.gold_id,
                "qtype": item.qtype,
                "variant_style": item.style,
            },
        )
        question = out.question.strip()
        answer, strict = answer_fields(item.gold_id, doc_gold)
        score = leak_score(question, gold, tokenize)
        add(
            {
                "question": question,
                "qtype": item.qtype,
                "variant_style": item.style,
                "gold_id": item.gold_id,
                "gold_type": gold["scenario_type"],
                "answer_doc_ids": answer,
                "answer_doc_ids_strict": strict,
                "leak_score": score,
                "leak_flag": score >= LEAK_THRESHOLD,
            },
            gold_summary(gold),
            "",
            "",
        )
        if v := rule_violations(question, gold):
            violations.append({"qid": records[-1]["qid"], "rules": v})

    rng = random.Random(seed)
    if n_no_answer != N_NO_ANSWER_PER_CATEGORY * len(NO_ANSWER_CATEGORIES):
        raise ValueError(f"no_answer 자리 {n_no_answer}개가 카테고리 배분과 맞지 않습니다")
    chosen, rejected = generate_no_answer(gen, raw, world_system_names(world), rng)
    for cand in chosen:
        add(
            {
                "question": cand.question,
                "qtype": "no_answer",
                "variant_style": None,
                "gold_id": None,
                "gold_type": None,
                "answer_doc_ids": [],
                "answer_doc_ids_strict": [],
                "leak_score": None,
                "leak_flag": False,
            },
            f"(no_answer: {cand.category})",
            ";".join(cand.terms),
            ";".join(f"{t}:{n}" for t, n in cand.hits.items()),
        )
        if v := rule_violations(cand.question, None):
            violations.append({"qid": records[-1]["qid"], "rules": v})

    qids = [r["qid"] for r in records]
    if len(records) != TOTAL or len(set(qids)) != len(qids):
        raise RuntimeError(f"문항 {len(records)}개, qid 고유 {len(set(qids))}개")

    manifest = {
        "dataset": DATASET,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_deployment": gen.model,
        "reasoning_effort": "low",
        "prompt_version": PROMPT_VERSION,
        "seed": seed,
        "llm": {
            "cache_hits": gen.cache_hits,
            "total": gen.total.as_dict(),
            "this_run": gen.this_run.as_dict(),
            "note": (
                "total: 평가셋에 쓰인 모든 응답의 캐시 저장 usage 합계 (재실행해도 유지). "
                "this_run: 이번 실행에서 실제로 호출한 몫. cost_usd는 LLM_PRICE_* 단가 기준"
            ),
        },
        "gold_total": len(golds_all),
        "gold_used": len(golds),
        "excluded_gold": [{"gold_id": k, "reason": v} for k, v in EXCLUDED_GOLD.items()],
        "counts": {
            "total": len(records),
            "qtype": dict(Counter(r["qtype"] for r in records)),
            "variant_style": dict(
                Counter(r["variant_style"] for r in records if r["qtype"] == "variant")
            ),
            "gold_type": dict(Counter(r["gold_type"] for r in records if r["gold_type"])),
            "leak_flag": sum(r["leak_flag"] for r in records),
        },
        "leak_threshold": LEAK_THRESHOLD,
        "raw_docs_searched": len(raw),
        "no_answer_rejected": [
            {
                "category": c.category,
                "question": c.question,
                "terms": c.terms,
                "hits": c.hits,
                "world_hits": c.world_hits,
            }
            for c in rejected
        ],
        "rule_violations": violations,
    }
    return BuildResult(records, csv_rows, manifest)


# ---------------------------------------------------------------------------
# 출력
# ---------------------------------------------------------------------------

CSV_COLUMNS = [
    "qid", "qtype", "variant_style", "gold_id", "gold_type", "gold_summary", "question",
    "leak_score", "leak_flag", "no_answer_terms", "no_answer_hits", "verdict",
    "fixed_question", "core30",
]  # fmt: skip


def write_outputs(result: BuildResult, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "draft": out_dir / f"{DATASET}_draft.jsonl",
        "review": out_dir / f"{DATASET}_review.csv",
        "manifest": out_dir / f"{DATASET}_manifest.json",
    }
    with paths["draft"].open("w", encoding="utf-8", newline="\n") as f:
        for r in result.records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with paths["review"].open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(result.csv_rows)
    paths["manifest"].write_text(
        json.dumps(result.manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return paths


def dry_run_report(
    golds_all: dict[str, dict[str, Any]], model: str, cache_dir: Path, seed: int = SEED
) -> dict[str, Any]:
    golds = {k: v for k, v in golds_all.items() if k not in EXCLUDED_GOLD}
    plan = plan_questions(golds, seed)
    keys = [
        question_cache_key(golds[p.gold_id], p.qtype, p.style, PROMPT_VERSION, model) for p in plan
    ]
    misses = sum(not (cache_dir / f"{k}.json").exists() for k in keys)
    variants = [p for p in plan if p.qtype == "variant"]
    n_cat = len(NO_ANSWER_CATEGORIES)
    return {
        "model_deployment": model,
        "excluded_gold": sorted(EXCLUDED_GOLD),
        "gold_used": len(golds),
        "base": len(plan) - len(variants),
        "variant": len(variants),
        "no_answer": TOTAL - len(plan),
        "variant_style": dict(Counter(p.style for p in variants)),
        "variant_gold_type": dict(Counter(golds[p.gold_id]["scenario_type"] for p in variants)),
        "question_calls": misses,
        "no_answer_calls": f"{n_cat}~{n_cat * MAX_NO_ANSWER_ATTEMPTS} (캐시 적중분 제외 전)",
    }


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="LLM 호출 없이 배분·호출 수만 출력")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    from common.settings import get_settings

    settings = get_settings()
    model = settings.azure_openai_chat_deployment
    if not model:
        print("AZURE_OPENAI_CHAT_DEPLOYMENT가 없습니다 (.env)", file=sys.stderr)
        return 2
    golds_all = load_golds(GOLD_DIR)

    if args.dry_run:
        report = dry_run_report(golds_all, model, args.cache_dir, args.seed)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    from common.llm import LLMClient

    gen = Generator(client=LLMClient(settings), model=model, cache_dir=args.cache_dir)
    result = build(
        gen=gen,
        golds_all=golds_all,
        doc_gold=load_doc_gold(DOC_GOLD),
        world=yaml.safe_load(WORLD.read_text(encoding="utf-8")),
        raw=RawIndex.load(RAW_DIR),
        tokenize=kiwi_content_tokenizer(),
        seed=args.seed,
    )
    paths = write_outputs(result, args.out_dir)
    m = result.manifest
    summary = {"counts": m["counts"], "llm": m["llm"], "rule_violations": m["rule_violations"]}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for p in paths.values():
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
