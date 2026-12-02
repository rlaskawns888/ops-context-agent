"""common.llm 테스트. 실제 API는 호출하지 않는다 (fake 클라이언트 · mock transport)."""

import json
import logging
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest
from pydantic import BaseModel, ValidationError

from common import llm
from common.llm import LLMClient, LLMError, Usage, call_with_retry
from common.settings import Settings

URL = "https://example.openai.azure.com/openai/deployments/x/chat/completions"


class Answer(BaseModel):
    answer: str


# ---------------------------------------------------------------------------
# 도우미
# ---------------------------------------------------------------------------


def status_error(status: int, headers: dict[str, str] | None = None) -> openai.APIStatusError:
    response = httpx2.Response(status, headers=headers, request=httpx2.Request("POST", URL))
    cls = {
        400: openai.BadRequestError,
        429: openai.RateLimitError,
        500: openai.InternalServerError,
        503: openai.InternalServerError,
    }[status]
    return cls(f"HTTP {status}", response=response, body=None)


def connection_error() -> openai.APIConnectionError:
    return openai.APIConnectionError(request=httpx2.Request("POST", URL))


def timeout_error() -> openai.APITimeoutError:
    return openai.APITimeoutError(request=httpx2.Request("POST", URL))


class Scripted:
    """정해진 순서대로 예외를 던지거나 값을 반환하는 호출 대역. 호출 인자를 기록한다."""

    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome(kwargs) if callable(outcome) else outcome


def chat_response(parsed: BaseModel | None, *, refusal: str | None = None) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed, refusal=refusal))],
        usage=SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=20,
            prompt_tokens_details=SimpleNamespace(cached_tokens=40),
        ),
    )


def embed_response(kwargs: dict[str, Any]) -> Any:
    """입력마다 [len(text)] 벡터를 index 역순으로 돌려준다 (정렬 검증용)."""
    data = [
        SimpleNamespace(index=i, embedding=[float(len(text))])
        for i, text in enumerate(kwargs["input"])
    ]
    return SimpleNamespace(
        data=list(reversed(data)),
        usage=SimpleNamespace(prompt_tokens=len(kwargs["input"])),
    )


def fake_client(*, parse: Scripted | None = None, embed: Scripted | None = None) -> Any:
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(parse=parse)),
        embeddings=SimpleNamespace(create=embed),
    )


def settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "azure_openai_chat_deployment": "chat-dep",
        "azure_openai_embedding_deployment": "embed-dep",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


class SleepRecorder:
    def __init__(self) -> None:
        self.waits: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


def make(client: Any, **overrides: Any) -> tuple[LLMClient, SleepRecorder]:
    sleep = SleepRecorder()
    return LLMClient(settings(**overrides), client=client, sleep=sleep, jitter=lambda d: 0.0), sleep


# ---------------------------------------------------------------------------
# 재시도 (채팅)
# ---------------------------------------------------------------------------


def test_429_twice_then_success_returns_result() -> None:
    parse = Scripted(status_error(429), status_error(429), chat_response(Answer(answer="ok")))
    client, sleep = make(fake_client(parse=parse))

    result = client.chat([{"role": "user", "content": "q"}], Answer, name="t")

    assert result.parsed == Answer(answer="ok")
    assert len(parse.calls) == 3
    assert sleep.waits == [1.0, 2.0]


def test_5xx_keeps_failing_calls_four_times_then_raises_original() -> None:
    last = status_error(500)
    parse = Scripted(status_error(503), status_error(500), status_error(503), last)
    client, sleep = make(fake_client(parse=parse))

    with pytest.raises(openai.InternalServerError) as excinfo:
        client.chat([{"role": "user", "content": "q"}], Answer, name="t")

    assert excinfo.value is last
    assert len(parse.calls) == 4
    assert sleep.waits == [1.0, 2.0, 4.0]


def test_400_raises_immediately_without_retry() -> None:
    parse = Scripted(status_error(400))
    client, sleep = make(fake_client(parse=parse))

    with pytest.raises(openai.BadRequestError):
        client.chat([{"role": "user", "content": "q"}], Answer, name="t")

    assert len(parse.calls) == 1
    assert sleep.waits == []


def test_validation_error_is_not_retried() -> None:
    try:
        Answer.model_validate({})
    except ValidationError as exc:
        invalid = exc
    parse = Scripted(invalid)
    client, sleep = make(fake_client(parse=parse))

    with pytest.raises(ValidationError):
        client.chat([{"role": "user", "content": "q"}], Answer, name="t")

    assert len(parse.calls) == 1
    assert sleep.waits == []


@pytest.mark.parametrize("error", [connection_error(), timeout_error()])
def test_connection_and_timeout_errors_are_retried(error: Exception) -> None:
    parse = Scripted(error, chat_response(Answer(answer="ok")))
    client, sleep = make(fake_client(parse=parse))

    client.chat([{"role": "user", "content": "q"}], Answer, name="t")

    assert len(parse.calls) == 2
    assert sleep.waits == [1.0]


def test_retry_after_header_takes_precedence() -> None:
    parse = Scripted(status_error(429, {"Retry-After": "7"}), chat_response(Answer(answer="ok")))
    client, sleep = make(fake_client(parse=parse))

    client.chat([{"role": "user", "content": "q"}], Answer, name="t")

    assert sleep.waits == [7.0]


def test_jitter_is_added_to_backoff() -> None:
    fn = Scripted(status_error(500), "ok")
    sleep = SleepRecorder()

    call_with_retry(
        fn, op="t", max_retries=3, base_delay=1.0, sleep=sleep, jitter=lambda d: d * 0.1
    )

    assert sleep.waits == [pytest.approx(1.1)]


def test_default_jitter_stays_within_quarter_of_backoff() -> None:
    fn = Scripted(status_error(500), status_error(500), "ok")
    sleep = SleepRecorder()

    call_with_retry(fn, op="t", max_retries=3, base_delay=1.0, sleep=sleep)

    assert 1.0 <= sleep.waits[0] <= 1.25
    assert 2.0 <= sleep.waits[1] <= 2.5


def test_retry_logs_warning(caplog: pytest.LogCaptureFixture) -> None:
    parse = Scripted(status_error(429), chat_response(Answer(answer="ok")))
    client, _ = make(fake_client(parse=parse))

    with caplog.at_level(logging.WARNING, logger="common.llm"):
        client.chat([{"role": "user", "content": "q"}], Answer, name="t")

    [record] = caplog.records
    assert record.levelno == logging.WARNING
    message = record.getMessage()
    assert "1/3" in message
    assert "RateLimitError(status=429)" in message
    assert "1.00s" in message


def test_retry_settings_overridable_by_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MAX_RETRIES", "1")
    monkeypatch.setenv("LLM_RETRY_BASE_DELAY_SECONDS", "0.5")
    monkeypatch.setenv("LLM_EMBED_BATCH_SIZE", "8")
    parse = Scripted(status_error(500))
    sleep = SleepRecorder()
    client = LLMClient(
        Settings(_env_file=None, azure_openai_chat_deployment="d"),
        client=fake_client(parse=parse),
        sleep=sleep,
        jitter=lambda d: 0.0,
    )

    with pytest.raises(openai.InternalServerError):
        client.chat([{"role": "user", "content": "q"}], Answer, name="t")

    assert len(parse.calls) == 2
    assert sleep.waits == [0.5]
    assert client.settings.llm_embed_batch_size == 8


def test_empty_env_values_fall_back_to_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MAX_RETRIES", "")
    assert Settings(_env_file=None).llm_max_retries == 3


# ---------------------------------------------------------------------------
# 채팅 결과
# ---------------------------------------------------------------------------


def test_chat_passes_structured_output_params_and_returns_usage() -> None:
    parse = Scripted(chat_response(Answer(answer="ok")))
    client, _ = make(
        fake_client(parse=parse),
        llm_price_input_usd_per_1m=2.0,
        llm_price_cached_input_usd_per_1m=0.5,
        llm_price_output_usd_per_1m=8.0,
    )

    result = client.chat([{"role": "user", "content": "q"}], Answer, name="ingest.extract")

    [call] = parse.calls
    assert call["name"] == "ingest.extract"
    assert call["model"] == "chat-dep"
    assert call["response_format"] is Answer
    assert call["reasoning_effort"] == "low"
    assert "max_completion_tokens" not in call
    assert result.usage == Usage(input_tokens=100, cached_input_tokens=40, output_tokens=20)
    # (60 * 2.0 + 40 * 0.5 + 20 * 8.0) / 1e6
    assert result.cost_usd == pytest.approx(300 / 1e6)


def test_chat_passes_metadata_only_when_given_and_never_tags_kwarg() -> None:
    parse = Scripted(chat_response(Answer(answer="ok")))
    client, _ = make(fake_client(parse=parse))

    client.chat([], Answer, name="t")
    client.chat([], Answer, name="t", tags=("a", "b"), metadata={"chunk_id": "X#0"})

    first, second = parse.calls
    assert "tags" not in first and "metadata" not in first
    # 태그는 kwargs가 아니라 propagate_attributes로 전달한다 (langfuse 래퍼가 tags를 OpenAI로 넘김)
    assert "tags" not in second
    assert second["metadata"] == {"chunk_id": "X#0"}


def test_chat_cost_is_none_without_prices() -> None:
    client, _ = make(fake_client(parse=Scripted(chat_response(Answer(answer="ok")))))
    assert client.chat([], Answer, name="t").cost_usd is None


def test_chat_refusal_raises_without_retry() -> None:
    parse = Scripted(chat_response(None, refusal="no"))
    client, sleep = make(fake_client(parse=parse))

    with pytest.raises(LLMError, match="거부"):
        client.chat([], Answer, name="t")

    assert len(parse.calls) == 1
    assert sleep.waits == []


# ---------------------------------------------------------------------------
# 임베딩
# ---------------------------------------------------------------------------


def test_embed_batches_and_preserves_input_order() -> None:
    embed = Scripted(embed_response)
    client, _ = make(fake_client(embed=embed), llm_embed_batch_size=2)
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]

    result = client.embed(texts, name="ingest.embed")

    assert [c["input"] for c in embed.calls] == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
    assert all(c["model"] == "embed-dep" and c["name"] == "ingest.embed" for c in embed.calls)
    assert result.vectors == [[1.0], [2.0], [3.0], [4.0], [5.0]]
    assert result.usage == Usage(input_tokens=5)


def test_embed_default_batch_size_is_64() -> None:
    embed = Scripted(embed_response)
    client, _ = make(fake_client(embed=embed))

    client.embed([f"t{i}" for i in range(65)], name="t")

    assert [len(c["input"]) for c in embed.calls] == [64, 1]


def test_embed_retries_only_failed_batch() -> None:
    embed = Scripted(embed_response, status_error(503), embed_response)
    client, sleep = make(fake_client(embed=embed), llm_embed_batch_size=1)

    result = client.embed(["a", "bb"], name="t")

    assert [c["input"] for c in embed.calls] == [["a"], ["bb"], ["bb"]]
    assert result.vectors == [[1.0], [2.0]]
    assert sleep.waits == [1.0]


def test_embed_400_raises_immediately() -> None:
    embed = Scripted(status_error(400))
    client, sleep = make(fake_client(embed=embed))

    with pytest.raises(openai.BadRequestError):
        client.embed(["a"], name="t")

    assert len(embed.calls) == 1
    assert sleep.waits == []


def test_embed_empty_input_makes_no_call() -> None:
    embed = Scripted(embed_response)
    client, _ = make(fake_client(embed=embed))

    result = client.embed([], name="t")

    assert result.vectors == []
    assert embed.calls == []


# ---------------------------------------------------------------------------
# 클라이언트 생성 · Langfuse 추적
# ---------------------------------------------------------------------------


def test_make_azure_client_disables_sdk_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    import langfuse

    registered: list[dict[str, Any]] = []
    monkeypatch.setattr(langfuse, "Langfuse", lambda **kw: registered.append(kw))
    s = settings(
        azure_openai_endpoint="https://example.openai.azure.com",
        azure_openai_api_key="k",
        azure_openai_api_version="2024-10-21",
        langfuse_host="http://localhost:3000",
        langfuse_public_key="pk",
        langfuse_secret_key="sk",
    )

    client = llm.make_azure_client(s)

    assert client.max_retries == 0
    assert registered[0]["public_key"] == "pk"


def test_make_azure_client_requires_langfuse_settings() -> None:
    s = settings(
        azure_openai_endpoint="https://example.openai.azure.com",
        azure_openai_api_key="k",
        azure_openai_api_version="2024-10-21",
    )
    with pytest.raises(RuntimeError, match="LANGFUSE_HOST"):
        llm.make_azure_client(s)


def test_langfuse_wrapper_records_chat_and_embedding_spans() -> None:
    """실제 Langfuse 래퍼 클라이언트 + mock HTTP transport로 span이 생성되는지 확인."""
    from langfuse import Langfuse
    from langfuse.openai import AzureOpenAI
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/embeddings"):
            body: dict[str, Any] = {
                "object": "list",
                "model": "embed-dep",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                "usage": {"prompt_tokens": 3, "total_tokens": 3},
            }
        else:
            body = {
                "id": "c1",
                "object": "chat.completion",
                "created": 0,
                "model": "chat-dep",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps({"answer": "ok"})},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            }
        return httpx2.Response(200, json=body)

    exporter = InMemorySpanExporter()
    langfuse = Langfuse(
        public_key="pk-lf-test-llm-trace",
        secret_key="sk-lf-test",
        base_url="http://localhost:1",
        span_exporter=exporter,
    )
    raw = AzureOpenAI(
        azure_endpoint="https://example.openai.azure.com",
        api_key="k",
        api_version="2024-10-21",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    client = LLMClient(settings(), client=raw)

    assert client.chat([{"role": "user", "content": "q"}], Answer, name="t.chat").parsed == Answer(
        answer="ok"
    )
    assert client.embed(["a"], name="t.embed").vectors == [[0.1, 0.2]]
    langfuse.flush()

    spans = {s.name: s.attributes for s in exporter.get_finished_spans()}
    assert spans["t.chat"]["langfuse.observation.type"] == "generation"
    assert spans["t.chat"]["langfuse.observation.model.name"] == "chat-dep"
    assert spans["t.embed"]["langfuse.observation.type"] == "embedding"
    assert spans["t.embed"]["langfuse.observation.model.name"] == "embed-dep"


def test_chat_with_tags_through_real_langfuse_wrapper_builds_clean_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """실제 Langfuse 래퍼 + mock HTTP transport로 tags·metadata를 준 구조화 출력 호출을 검증.

    회귀: langfuse 5.x 래퍼에 tags kwarg를 넘기면 OpenAI SDK의 parse()까지 전달돼
    TypeError("unexpected keyword argument 'tags'")가 났다.
    """
    from langfuse import Langfuse
    from langfuse.openai import AzureOpenAI
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "created": 0,
                "model": "chat-dep",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps({"answer": "ok"})},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
        )

    exporter = InMemorySpanExporter()
    langfuse = Langfuse(
        public_key="pk-lf-test-llm-tags",
        secret_key="sk-lf-test",
        base_url="http://localhost:1",
        span_exporter=exporter,
    )
    # 다른 테스트가 만든 Langfuse 클라이언트가 같은 프로세스에 있으면 래퍼가 추적을 건너뛴다.
    # 래퍼가 이 테스트의 클라이언트(in-memory exporter)를 쓰도록 고정한다.
    import langfuse.openai as lf_openai

    monkeypatch.setattr(lf_openai, "get_client", lambda **_kw: langfuse)
    raw = AzureOpenAI(
        azure_endpoint="https://example.openai.azure.com",
        api_key="k",
        api_version="2024-10-21",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    client = LLMClient(settings(), client=raw)

    result = client.chat(
        [{"role": "user", "content": "q"}],
        Answer,
        name="t.tags",
        tags=["ingest.extract", "extract_prompt:v1"],
        metadata={"chunk_id": "X#0"},
    )
    langfuse.flush()

    assert result.parsed == Answer(answer="ok")
    [body] = bodies
    # Langfuse 전용 값은 OpenAI 요청 본문에 실리지 않는다
    assert not {"tags", "name", "metadata"} & body.keys()
    assert body["model"] == "chat-dep"
    assert body["response_format"]["type"] == "json_schema"
    assert body["reasoning_effort"] == "low"

    [span] = [s for s in exporter.get_finished_spans() if s.name == "t.tags"]
    attrs = span.attributes
    assert attrs["langfuse.observation.type"] == "generation"
    assert tuple(attrs["langfuse.trace.tags"]) == ("ingest.extract", "extract_prompt:v1")
    assert json.loads(attrs["langfuse.observation.metadata.chunk_id"]) == "X#0"
