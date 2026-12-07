"""청크 → 지식 추출 (LLM 호출 · 항목 단위 검증 · 캐시).

흐름 (`extract_chunks`):
1. 청크마다 캐시 키 sha256(chunk_hash | 프롬프트 버전 | 모델 배포명)를 계산한다.
   캐시가 있으면 LLM을 부르지 않고 저장된 LLM 원응답을 쓴다.
2. 캐시가 없으면 `call`(LLM)을 동시 실행 N개로 호출하고, 성공한 원응답만 캐시에 저장한다.
3. 원응답을 항목 단위로 검증한다 (`validate_extraction`). 틀린 항목만 사유와 함께 버리고
   청크 결과는 살린다. API·파싱 실패 청크는 failed로 남긴다 (캐시하지 않음 → 재실행 시 재시도).

캐시에는 검증 전 원응답을 저장하므로, 검증 규칙을 바꿔도 LLM 재호출 없이 다시 검증된다.
chunk_id는 LLM이 아니라 코드가 채운다.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import tiktoken
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from common.llm import Usage
from common.schema.knowledge import (
    EntityType,
    ExtractedEntity,
    ExtractedPolicy,
    ExtractedRelation,
    ExtractionResult,
    strict_json_schema,
)
from ingest.models import Chunk

# ---------------------------------------------------------------------------
# LLM 응답 양식
# ---------------------------------------------------------------------------


class _LLMOutputSchema(BaseModel):
    """JSON 스키마 생성 전용. ExtractionResult에서 chunk_id만 뺀 구조."""

    model_config = ConfigDict(extra="forbid")

    entities: list[ExtractedEntity]
    relations: list[ExtractedRelation]
    policies: list[ExtractedPolicy]


class LLMExtraction(BaseModel):
    """LLM 구조화 출력 응답.

    LLM에 보내는 JSON 스키마는 `_LLMOutputSchema`(strict 호환)와 같다. 다만 파싱 시에는
    항목을 dict로만 받는다 — 항목 하나가 틀려도 청크 전체가 파싱 실패하지 않도록,
    항목 검증은 `validate_extraction`이 하나씩 한다.
    """

    model_config = ConfigDict(extra="forbid")

    entities: list[dict[str, Any]]
    relations: list[dict[str, Any]]
    policies: list[dict[str, Any]]

    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:  # type: ignore[override]
        return strict_json_schema(_LLMOutputSchema)


# ---------------------------------------------------------------------------
# 항목 단위 검증
# ---------------------------------------------------------------------------

ItemKind = Literal["entity", "relation", "policy"]
DropReason = Literal[
    "schema_invalid",  # 필수 값 누락·빈 값·enum 외 값 등
    "invalid_date",  # 날짜 형식 오류
    "invalid_period",  # valid_from > valid_to
    "relation_direction",  # 허용 목록에 없는 (source_type, relation, target_type)
    "evidence_not_in_chunk",  # evidence가 청크 원문에 없음 (공백 정규화 후)
    "relation_endpoint_missing",  # 관계 양 끝 (타입, 이름)이 entities에 없음
]
DROP_REASONS: tuple[DropReason, ...] = DropReason.__args__  # type: ignore[attr-defined]

_ENTITY = TypeAdapter(ExtractedEntity)


@dataclass(frozen=True)
class Dropped:
    kind: ItemKind
    index: int  # LLM 응답 목록 안의 위치
    reason: DropReason
    detail: str
    item: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_ws(text: str) -> str:
    """연속 공백(줄바꿈 포함)을 공백 1개로 바꾸고 앞뒤 공백을 제거한다."""
    return " ".join(text.split())


def _classify(exc: ValidationError) -> tuple[DropReason, str]:
    errors = exc.errors()
    first = errors[0]
    detail = f"{'.'.join(str(p) for p in first['loc'])}: {first['msg']}"
    if any(e["type"].startswith("date") for e in errors):
        return "invalid_date", detail
    messages = " ".join(str(e["msg"]) for e in errors)
    if "허용되지 않은 관계" in messages:
        return "relation_direction", detail
    if "valid_from" in messages:
        return "invalid_period", detail
    return "schema_invalid", detail


def validate_extraction(
    chunk_id: str, chunk_text: str, raw: LLMExtraction
) -> tuple[ExtractionResult, list[Dropped]]:
    """LLM 원응답을 항목 단위로 검증한다. 통과한 항목만 ExtractionResult에 담는다.

    순서: 엔티티 → 정책 → 관계. 관계의 참조 검사는 살아남은 엔티티 기준이다
    (evidence 불일치로 버려진 엔티티를 가리키는 관계도 함께 버려진다).
    """
    haystack = normalize_ws(chunk_text)
    dropped: list[Dropped] = []

    def check_evidence(kind: ItemKind, i: int, item: dict[str, Any], evidence: str) -> bool:
        if normalize_ws(evidence) in haystack:
            return True
        dropped.append(Dropped(kind, i, "evidence_not_in_chunk", evidence, item))
        return False

    def parse[M](kind: ItemKind, i: int, item: dict[str, Any], fn: Callable[[Any], M]) -> M | None:
        try:
            return fn(item)
        except ValidationError as exc:
            reason, detail = _classify(exc)
            dropped.append(Dropped(kind, i, reason, detail, item))
            return None

    entities = []
    for i, item in enumerate(raw.entities):
        e = parse("entity", i, item, _ENTITY.validate_python)
        if e is not None and check_evidence("entity", i, item, e.evidence):
            entities.append(e)

    policies = []
    for i, item in enumerate(raw.policies):
        p = parse("policy", i, item, ExtractedPolicy.model_validate)
        if p is not None and check_evidence("policy", i, item, p.evidence):
            policies.append(p)

    known = {(e.type, e.canonical_name) for e in entities}
    relations = []
    for i, item in enumerate(raw.relations):
        r = parse("relation", i, item, ExtractedRelation.model_validate)
        if r is None or not check_evidence("relation", i, item, r.evidence):
            continue
        missing = [
            f"{role} ({t}, {n!r})"
            for role, t, n in (
                ("source", r.source_type, r.source_name),
                ("target", r.target_type, r.target_name),
            )
            if (t, n) not in known
        ]
        if missing:
            detail = ", ".join(missing) + " 가 entities에 없음"
            dropped.append(Dropped("relation", i, "relation_endpoint_missing", detail, item))
            continue
        relations.append(r)

    result = ExtractionResult(
        chunk_id=chunk_id, entities=entities, relations=relations, policies=policies
    )
    return result, dropped


# ---------------------------------------------------------------------------
# 캐시
# ---------------------------------------------------------------------------


def cache_key(chunk_hash: str, prompt_version: str, model: str) -> str:
    return hashlib.sha256(f"{chunk_hash}|{prompt_version}|{model}".encode()).hexdigest()


@dataclass(frozen=True)
class ExtractCache:
    directory: Path
    prompt_version: str
    model: str

    def key(self, chunk: Chunk) -> str:
        return cache_key(chunk.chunk_hash, self.prompt_version, self.model)

    def path(self, chunk: Chunk) -> Path:
        return self.directory / f"{self.key(chunk)}.json"

    def has(self, chunk: Chunk) -> bool:
        return self.path(chunk).is_file()

    def get(self, chunk: Chunk) -> LLMExtraction | None:
        path = self.path(chunk)
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return LLMExtraction.model_validate(data["output"])

    def put(self, chunk: Chunk, output: LLMExtraction, usage: Usage) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "key": self.key(chunk),
            "chunk_id": chunk.chunk_id,
            "chunk_hash": chunk.chunk_hash,
            "prompt_version": self.prompt_version,
            "model": self.model,
            "usage": asdict(usage),
            "output": output.model_dump(mode="json"),
        }
        # 동시 실행 중 부분 기록을 막기 위해 임시 파일에 쓰고 교체한다
        fd, tmp = tempfile.mkstemp(dir=self.directory, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, self.path(chunk))


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------

# (chunk) -> (LLM 원응답, 사용량). API 오류·파싱 실패는 예외로 올린다.
CallFn = Callable[[Chunk], tuple[LLMExtraction, Usage]]


@dataclass
class ChunkOutcome:
    chunk: Chunk
    cached: bool = False
    result: ExtractionResult | None = None
    dropped: list[Dropped] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    error: str | None = None
    error_type: str | None = None

    @property
    def ok(self) -> bool:
        return self.result is not None

    def to_row(self) -> dict[str, Any]:
        assert self.result is not None
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "result": self.result.model_dump(mode="json"),
            "dropped": [d.to_dict() for d in self.dropped],
        }

    def to_rejected(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "error_type": self.error_type,
            "error": self.error,
        }


def _process(chunk: Chunk, call: CallFn, cache: ExtractCache) -> ChunkOutcome:
    outcome = ChunkOutcome(chunk)
    raw = cache.get(chunk)
    if raw is not None:
        outcome.cached = True
    else:
        try:
            raw, outcome.usage = call(chunk)
        except Exception as exc:  # API 오류(재시도 소진)·모델 거부·파싱 실패 → 청크 실패
            outcome.error_type = type(exc).__name__
            outcome.error = str(exc)[:2000]
            return outcome
        cache.put(chunk, raw, outcome.usage)
    outcome.result, outcome.dropped = validate_extraction(chunk.chunk_id, chunk.text, raw)
    return outcome


def extract_chunks(
    chunks: Sequence[Chunk],
    call: CallFn,
    cache: ExtractCache,
    *,
    concurrency: int,
    log: Callable[[str], None] = lambda _msg: None,
) -> list[ChunkOutcome]:
    """청크 순서대로 결과를 반환한다."""
    total = len(chunks)
    outcomes: list[ChunkOutcome] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [pool.submit(_process, c, call, cache) for c in chunks]
        for n, fut in enumerate(futures, 1):
            outcome = fut.result()
            outcomes.append(outcome)
            if not outcome.ok:
                log(f"추출 실패 {outcome.chunk.chunk_id}: {outcome.error_type}: {outcome.error}")
            if n % 20 == 0 or n == total:
                log(f"추출 진행 {n}/{total}")
    return outcomes


def summarize(
    outcomes: Sequence[ChunkOutcome], cost: Callable[[Usage], float | None]
) -> dict[str, Any]:
    ok = [o for o in outcomes if o.ok]
    entity_types: Counter[str] = Counter()
    relation_types: Counter[str] = Counter()
    knowledge_types: Counter[str] = Counter()
    drop_reasons: Counter[str] = Counter()
    policies = 0
    for o in ok:
        assert o.result is not None
        for e in o.result.entities:
            entity_types[e.type.value] += 1
            if e.type == EntityType.SOLUTION:
                knowledge_types[e.knowledge_type.value] += 1  # type: ignore[union-attr]
        relation_types.update(r.relation_type.value for r in o.result.relations)
        policies += len(o.result.policies)
        drop_reasons.update(d.reason for d in o.dropped)
    usage = sum((o.usage for o in outcomes), Usage())
    usd = cost(usage)
    return {
        "chunks": {
            "target": len(outcomes),
            "succeeded": len(ok),
            "failed": len(outcomes) - len(ok),
            "cache_hits": sum(1 for o in outcomes if o.cached),
            "llm_calls": sum(1 for o in outcomes if not o.cached),
        },
        "entities_by_type": {t.value: entity_types[t.value] for t in EntityType},
        "relations_by_type": dict(sorted(relation_types.items())),
        "policies": policies,
        "solutions_by_knowledge_type": dict(sorted(knowledge_types.items())),
        "dropped_by_reason": {r: drop_reasons[r] for r in DROP_REASONS if drop_reasons[r]},
        "dropped_total": sum(drop_reasons.values()),
        "tokens": {  # 이번 실행에서 실제 호출한 것만 (캐시 적중분 제외)
            "input": usage.input_tokens,
            "cached_input": usage.cached_input_tokens,
            "output": usage.output_tokens,
        },
        "cost_usd": None if usd is None else round(usd, 6),
    }


# ---------------------------------------------------------------------------
# dry-run 견적
# ---------------------------------------------------------------------------
#
# 입력 토큰 = system 프롬프트 + user 메시지(청크) + 구조화 출력 스키마 + 메시지 오버헤드
#             + 측정 잔차 보정. 전부 o200k_base(gpt-4o 이후 배포 모델 토크나이저)로 센다.
# 출력 토큰(추론 포함)·cached 입력 비율은 가정값이 아니라 같은 프롬프트 버전·모델의 캐시에
# 저장된 실제 usage에서 source_type별로 계산한다 (`observed_usage`).
# 보정 상태 확인: `uv run python scripts/calibrate_extract_estimate.py`

# 채팅 메시지 포맷 오버헤드. OpenAI cookbook "How to count tokens with tiktoken"의 계산식:
# 메시지당 3토큰(system·user 2개 = 6) + 응답 시작 프라이밍 3토큰 = 9.
_MESSAGE_OVERHEAD_TOKENS = 9
# 측정치 (계산식이 아님): 위 4개 항목 합과 실제 prompt_tokens의 잔차 평균.
# 2026-12-04, v3.1 · gpt-5.4-mini · gold 범위 122청크 실측. 잔차가 122건 모두 -750으로 같았다.
# 서버는 response_format 스키마를 json.dumps 그대로가 아니라 더 짧은 형식으로 렌더링하는 것으로
# 보인다 (json.dumps 3,054토큰 → 실제 기여 약 2,304토큰). 스키마·모델이 바뀌면 다시 측정한다.
MEASURED_RESIDUAL_TOKENS = -750


@lru_cache
def _o200k() -> tiktoken.Encoding:
    return tiktoken.get_encoding("o200k_base")


def count_tokens_o200k(text: str) -> int:
    """gpt-4o 이후 모델 토크나이저(o200k_base) 토큰 수."""
    return len(_o200k().encode(text))


def response_format_json() -> str:
    """chat()이 보내는 response_format을 SDK와 같은 빌더로 만들어 json.dumps한 문자열.

    LLMClient.chat()은 response_model 클래스를 `chat.completions.parse`에 넘기고,
    SDK는 `type_to_response_format_param`으로 이를 strict JSON schema 요청 본문으로 바꾼다.
    """
    from openai.lib._parsing._completions import type_to_response_format_param

    return json.dumps(type_to_response_format_param(LLMExtraction))


@lru_cache
def schema_tokens() -> int:
    return count_tokens_o200k(response_format_json())


def estimate_input_tokens(
    system_prompt: str, chunk_text: str, *, residual: int = MEASURED_RESIDUAL_TOKENS
) -> int:
    """청크 1개 호출의 입력(prompt) 토큰 견적. residual=0이면 보정 전 계산값."""
    return (
        count_tokens_o200k(system_prompt)
        + count_tokens_o200k(chunk_text)
        + schema_tokens()
        + _MESSAGE_OVERHEAD_TOKENS
        + residual
    )


ALL_SOURCES = "_all"


@dataclass(frozen=True)
class ObservedUsage:
    """실측 usage 요약 (호출당 평균 출력 토큰, 입력 중 cached 비율)."""

    calls: int
    output_tokens_per_call: float
    cached_input_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "output_tokens_per_call": round(self.output_tokens_per_call, 1),
            "cached_input_ratio": round(self.cached_input_ratio, 4),
        }


def observed_usage(cache: ExtractCache, source_of: dict[str, str]) -> dict[str, ObservedUsage]:
    """캐시에 저장된 실제 usage(같은 프롬프트 버전·모델)를 source_type별로 집계한다.

    `source_of`는 chunk_id → source_type. 키 `ALL_SOURCES`는 전체 합계다.
    usage가 없거나 입력 토큰이 0인 항목(예: usage 미기록)은 제외한다.
    """
    sums: dict[str, list[int]] = {}  # source → [calls, input, cached, output]
    if cache.directory.is_dir():
        for path in cache.directory.glob("*.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            if (
                data.get("prompt_version") != cache.prompt_version
                or data.get("model") != cache.model
            ):
                continue
            u = data.get("usage") or {}
            if not u.get("input_tokens"):
                continue
            source = source_of.get(data.get("chunk_id", ""))
            for key in (ALL_SOURCES, source):
                if key is None:
                    continue
                s = sums.setdefault(key, [0, 0, 0, 0])
                s[0] += 1
                s[1] += u["input_tokens"]
                s[2] += u.get("cached_input_tokens", 0)
                s[3] += u.get("output_tokens", 0)
    return {
        k: ObservedUsage(calls=n, output_tokens_per_call=out / n, cached_input_ratio=cached / inp)
        for k, (n, inp, cached, out) in sorted(sums.items())
    }


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def estimate(
    chunks: Sequence[Chunk],
    system_prompt: str,
    cache: ExtractCache,
    cost: Callable[[Usage], float | None],
    observed: dict[str, ObservedUsage],
) -> dict[str, Any]:
    """LLM 호출 없이 호출 수·토큰·예상 비용을 계산한다. 캐시 적중 청크는 호출·비용에서 뺀다.

    `chunks_detail`은 청크별 견적(입력·cached·출력 토큰, 캐시 적중 여부)이다. 파일럿 실행 뒤
    실제 usage와 비교하는 데 쓴다 (`scripts/calibrate_extract_estimate.py --estimate-json`).

    출력 토큰과 cached 입력은 `observed`(실측)의 source_type별 값을 쓰고, 해당 source_type
    실측이 없으면 전체 평균(`ALL_SOURCES`)을 쓴다. 실측이 전혀 없으면 ValueError.
    """
    if ALL_SOURCES not in observed:
        raise ValueError(
            "실측 usage 없음: 같은 프롬프트 버전·모델로 저장된 추출 캐시가 없다. "
            "먼저 --limit N으로 소량 실행해 usage를 쌓은 뒤 dry-run 한다."
        )
    rows: dict[str, dict[str, Any]] = {}
    detail: list[dict[str, Any]] = []
    for c in chunks:
        row = rows.setdefault(
            c.source_type,
            {
                "chunks": 0,
                "cache_hits": 0,
                "llm_calls": 0,
                "input_tokens": 0,
                "cached_input_tokens": 0,
                "output_tokens": 0,
            },
        )
        row["chunks"] += 1
        hit = cache.has(c)
        obs = observed.get(c.source_type, observed[ALL_SOURCES])
        n_in = estimate_input_tokens(system_prompt, c.text)
        n_cached = round(n_in * obs.cached_input_ratio)
        n_out = round(obs.output_tokens_per_call)
        # 캐시 적중 청크도 견적값은 기록한다 (합계·비용에는 넣지 않음)
        detail.append(
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "chunk_hash": c.chunk_hash,
                "source_type": c.source_type,
                "cache_hit": hit,
                "input_tokens": n_in,
                "cached_input_tokens": n_cached,
                "output_tokens": n_out,
            }
        )
        if hit:
            row["cache_hits"] += 1
            continue
        row["llm_calls"] += 1
        row["input_tokens"] += n_in
        row["cached_input_tokens"] += n_cached
        row["output_tokens"] += n_out

    def usage_of(r: dict[str, Any]) -> Usage:
        return Usage(r["input_tokens"], r["cached_input_tokens"], r["output_tokens"])

    total = sum((usage_of(r) for r in rows.values()), Usage())
    by_source = {
        s: {
            **r,
            "cost_usd": _round(cost(usage_of(r))),
            "observed_basis": (
                s if s in observed else f"{ALL_SOURCES} (해당 source_type 실측 없음)"
            ),
        }
        for s, r in sorted(rows.items())
    }
    no_cache = cost(Usage(total.input_tokens, 0, total.output_tokens))
    return {
        "target_chunks": len(chunks),
        "cache_hits": sum(r["cache_hits"] for r in rows.values()),
        "llm_calls": sum(r["llm_calls"] for r in rows.values()),
        "input_tokens": total.input_tokens,
        "cached_input_tokens": total.cached_input_tokens,
        "output_tokens": total.output_tokens,
        "estimated_cost_usd": _round(cost(total)),
        "estimated_cost_usd_if_no_prompt_cache": _round(no_cache),
        "by_source": by_source,
        "basis": {
            "tokenizer": "o200k_base",
            "system_prompt_tokens": count_tokens_o200k(system_prompt),
            "schema_tokens": schema_tokens(),
            "message_overhead_tokens": _MESSAGE_OVERHEAD_TOKENS,
            "measured_residual_tokens": MEASURED_RESIDUAL_TOKENS,
            "measured_residual_note": "측정치: v3.1·gpt-5.4-mini 122청크 실측 잔차 평균",
            "observed_usage": {k: v.to_dict() for k, v in observed.items()},
        },
        "chunks_detail": detail,
    }
