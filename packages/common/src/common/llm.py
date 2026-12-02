"""Azure OpenAI 공통 클라이언트 (채팅 구조화 출력 · 임베딩).

- 모든 호출은 Langfuse 래퍼(`langfuse.openai`)를 거쳐 자동 추적된다.
- 일시적 오류(연결 오류·타임아웃·429·5xx)는 지수 백오프로 재시도한다.
  SDK 자체 재시도는 `max_retries=0`으로 꺼서 이중 재시도를 막는다.
- 요청 자체 문제(429 외 4xx, 구조화 출력 검증 실패, 모델 거부)는 재시도하지 않는다.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Literal

import openai
from pydantic import BaseModel

from common.settings import Settings, get_settings

logger = logging.getLogger(__name__)

ReasoningEffort = Literal["minimal", "low", "medium", "high"]


class LLMError(Exception):
    """재시도 대상이 아닌, 응답 내용 자체의 문제 (모델 거부·파싱 결과 없음)."""


# ---------------------------------------------------------------------------
# 사용량 · 결과
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )

    def cost_usd(self, settings: Settings) -> float | None:
        """LLM_PRICE_* 단가로 계산한 비용. 입력·출력 단가가 없으면 None.

        캐시 입력 단가가 없으면 일반 입력 단가를 쓴다. 단가는 채팅 모델 기준이다.
        """
        p_in = settings.llm_price_input_usd_per_1m
        p_out = settings.llm_price_output_usd_per_1m
        if p_in is None or p_out is None:
            return None
        p_cached = settings.llm_price_cached_input_usd_per_1m
        p_cached = p_in if p_cached is None else p_cached
        uncached = self.input_tokens - self.cached_input_tokens
        return (
            uncached * p_in + self.cached_input_tokens * p_cached + self.output_tokens * p_out
        ) / 1e6


def _chat_usage(response: Any) -> Usage:
    u = getattr(response, "usage", None)
    if u is None:
        return Usage()
    details = getattr(u, "prompt_tokens_details", None)
    return Usage(
        input_tokens=u.prompt_tokens or 0,
        cached_input_tokens=getattr(details, "cached_tokens", 0) or 0,
        output_tokens=u.completion_tokens or 0,
    )


def _embedding_usage(response: Any) -> Usage:
    u = getattr(response, "usage", None)
    return Usage(input_tokens=(u.prompt_tokens or 0) if u is not None else 0)


@dataclass(frozen=True)
class ChatResult[T: BaseModel]:
    parsed: T
    usage: Usage
    cost_usd: float | None


@dataclass(frozen=True)
class EmbedResult:
    vectors: list[list[float]]  # 입력 순서와 동일
    usage: Usage
    # LLM_PRICE_*는 채팅 모델 단가라 여기서는 비용을 계산하지 않는다 (토큰만 기록).
    # 임베딩 비용은 호출 측이 EMBED_PRICE_USD_PER_1M로 계산한다.


# ---------------------------------------------------------------------------
# 재시도
# ---------------------------------------------------------------------------


def is_retryable(exc: BaseException) -> bool:
    """연결 오류·타임아웃·429·5xx만 재시도한다."""
    if isinstance(exc, openai.APIConnectionError):  # APITimeoutError 포함
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    return False


def _retry_after_seconds(exc: BaseException) -> float | None:
    """429 응답의 Retry-After 헤더(초 또는 HTTP-date)를 초로 변환. 없거나 해석 불가면 None."""
    if not isinstance(exc, openai.APIStatusError) or exc.status_code != 429:
        return None
    value = exc.response.headers.get("retry-after")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def _describe(exc: BaseException) -> str:
    if isinstance(exc, openai.APIStatusError):
        return f"{type(exc).__name__}(status={exc.status_code})"
    return type(exc).__name__


def call_with_retry[R](
    fn: Callable[[], R],
    *,
    op: str,
    max_retries: int,
    base_delay: float,
    sleep: Callable[[float], None] = time.sleep,
    jitter: Callable[[float], float] | None = None,
) -> R:
    """`fn`을 실행하고 재시도 대상 오류면 최대 `max_retries`회 재시도한다.

    대기: Retry-After(429) 우선, 없으면 base_delay * 2^n + jitter.
    재시도 대상이 아니거나 횟수를 다 쓰면 원래 예외를 그대로 올린다.
    """
    jitter = jitter or (lambda delay: random.uniform(0, delay * 0.25))
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if not is_retryable(exc) or attempt >= max_retries:
                raise
            retry_after = _retry_after_seconds(exc)
            if retry_after is not None:
                wait = retry_after
            else:
                backoff = base_delay * (2**attempt)
                wait = backoff + jitter(backoff)
            attempt += 1
            logger.warning(
                "LLM %s 재시도 %d/%d: %s, %.2fs 후 재시도%s",
                op,
                attempt,
                max_retries,
                _describe(exc),
                wait,
                " (Retry-After)" if retry_after is not None else "",
            )
            sleep(wait)


# ---------------------------------------------------------------------------
# 클라이언트
# ---------------------------------------------------------------------------


def _require(settings: Settings, *fields: str) -> None:
    missing = [f.upper() for f in fields if not getattr(settings, f)]
    if missing:
        raise RuntimeError(f".env 미설정: {', '.join(missing)}")


def make_azure_client(settings: Settings) -> Any:
    """Langfuse 래퍼 AzureOpenAI 클라이언트. 이 클라이언트의 호출은 Langfuse에 자동 기록된다."""
    _require(
        settings,
        "azure_openai_endpoint",
        "azure_openai_api_key",
        "azure_openai_api_version",
        "langfuse_host",
        "langfuse_public_key",
        "langfuse_secret_key",
    )
    from langfuse import Langfuse
    from langfuse.openai import AzureOpenAI

    # 전역 Langfuse 클라이언트를 등록한다. 래퍼는 이 클라이언트로 트레이스를 보낸다.
    Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_host,
    )
    return AzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key.get_secret_value(),
        api_version=settings.azure_openai_api_version,
        max_retries=0,  # 재시도는 call_with_retry가 담당
    )


class LLMClient:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Any = None,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[float], float] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client if client is not None else make_azure_client(self.settings)
        self._sleep = sleep
        self._jitter = jitter

    def _retry[R](self, fn: Callable[[], R], op: str) -> R:
        return call_with_retry(
            fn,
            op=op,
            max_retries=self.settings.llm_max_retries,
            base_delay=self.settings.llm_retry_base_delay_seconds,
            sleep=self._sleep,
            jitter=self._jitter,
        )

    def chat[T: BaseModel](
        self,
        messages: Sequence[dict[str, Any]],
        response_model: type[T],
        *,
        name: str,
        reasoning_effort: ReasoningEffort = "low",
        max_completion_tokens: int | None = None,
        tags: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ChatResult[T]:
        """구조화 출력(strict JSON schema) 채팅. 결과는 `response_model`로 파싱된 객체.

        `name`은 Langfuse observation 이름, `metadata`는 observation metadata,
        `tags`는 트레이스 태그다.

        langfuse 5.x OpenAI 래퍼는 `name`·`metadata`는 가로채지만 `tags`는 가로채지 않고
        OpenAI SDK로 그대로 넘긴다(→ TypeError). 그래서 태그는 kwargs가 아니라
        `langfuse.propagate_attributes(tags=...)` 컨텍스트로 전달한다.
        """
        from langfuse import propagate_attributes

        _require(self.settings, "azure_openai_chat_deployment")
        kwargs: dict[str, Any] = {
            "name": name,
            "model": self.settings.azure_openai_chat_deployment,
            "messages": list(messages),
            "response_format": response_model,
            "reasoning_effort": reasoning_effort,
        }
        if max_completion_tokens is not None:
            kwargs["max_completion_tokens"] = max_completion_tokens
        if metadata:
            kwargs["metadata"] = dict(metadata)

        with propagate_attributes(tags=list(tags) if tags else None):
            response = self._retry(lambda: self._client.chat.completions.parse(**kwargs), "chat")

        usage = _chat_usage(response)
        message = response.choices[0].message
        if getattr(message, "refusal", None):
            raise LLMError(f"모델 거부: {message.refusal}")
        if message.parsed is None:
            raise LLMError("구조화 출력 파싱 결과가 없습니다.")
        return ChatResult(
            parsed=message.parsed, usage=usage, cost_usd=usage.cost_usd(self.settings)
        )

    def embed(self, texts: Sequence[str], *, name: str) -> EmbedResult:
        """텍스트 목록을 `llm_embed_batch_size`개씩 나눠 임베딩. 벡터는 입력 순서대로 반환."""
        if not texts:
            return EmbedResult(vectors=[], usage=Usage())
        _require(self.settings, "azure_openai_embedding_deployment")
        model = self.settings.azure_openai_embedding_deployment
        size = self.settings.llm_embed_batch_size

        vectors: list[list[float]] = []
        usage = Usage()
        for start in range(0, len(texts), size):
            batch = list(texts[start : start + size])
            response = self._retry(
                lambda batch=batch: self._client.embeddings.create(
                    name=name, model=model, input=batch
                ),
                "embed",
            )
            data = sorted(response.data, key=lambda d: d.index)
            if len(data) != len(batch):
                raise LLMError(f"임베딩 개수 불일치: 요청 {len(batch)}건, 응답 {len(data)}건")
            vectors.extend(list(d.embedding) for d in data)
            usage += _embedding_usage(response)
        return EmbedResult(vectors=vectors, usage=usage)
