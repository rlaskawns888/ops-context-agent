"""extract 단계 테스트. 실제 LLM은 호출하지 않는다 (fake 호출 함수 · fake LLMClient)."""

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from openai.lib._pydantic import to_strict_json_schema

from common.llm import ChatResult, Usage
from common.schema.knowledge import EntityType, RelationType
from common.schema.world import load_world
from common.settings import Settings
from ingest.chunking import sha256
from ingest.config import IngestSettings
from ingest.extract_prompt import EXTRACT_PROMPT_VERSION, build_messages, build_system_prompt
from ingest.extraction import (
    ALL_SOURCES,
    MEASURED_RESIDUAL_TOKENS,
    ExtractCache,
    LLMExtraction,
    ObservedUsage,
    cache_key,
    count_tokens_o200k,
    estimate,
    estimate_input_tokens,
    extract_chunks,
    normalize_ws,
    observed_usage,
    response_format_json,
    schema_tokens,
    validate_extraction,
)
from ingest.models import Chunk
from ingest.run import RunOptions, main, run_step, select_chunks

WORLD = Path(__file__).resolve().parents[3] / "data" / "world" / "world.yaml"

TEXT = (
    "[slack | 2026-06-03 | VPN E-102 문의]\n"
    "사용자1: VPN에 접속하려고 하면 E-102 오류가 뜨면서   연결이 끊깁니다.\n"
    "사용자2: E-102가 뜨면 PC를 재부팅하고 다시 접속하면 대부분 바로 해결됩니다."
)
EV_ERROR = "VPN에 접속하려고 하면 E-102 오류가 뜨면서 연결이 끊깁니다."  # 공백 정규화 후 일치
EV_FIX = "E-102가 뜨면 PC를 재부팅하고 다시 접속하면 대부분 바로 해결됩니다."


def make_chunk(text: str = TEXT, doc_id: str = "SL-0001", seq: int = 0) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}#{seq}",
        doc_id=doc_id,
        source_type="slack",
        created_at=date(2026, 6, 3),
        title="VPN E-102 문의",
        section=None,
        seq=seq,
        text=text,
        token_count=10,
        chunk_hash=sha256(text),
        meta={},
    )


def system(evidence: str = EV_ERROR) -> dict[str, Any]:
    return {
        "type": "System",
        "canonical_name": "VPN",
        "aliases": [],
        "evidence": evidence,
        "description": None,
    }


def error(evidence: str = EV_ERROR) -> dict[str, Any]:
    return {
        "type": "Error",
        "canonical_name": "E-102",
        "aliases": [],
        "evidence": evidence,
        "code": "E-102",
        "symptom": "VPN 접속 실패",
    }


def solution(evidence: str = EV_FIX) -> dict[str, Any]:
    return {
        "type": "Solution",
        "canonical_name": "PC 재부팅",
        "aliases": ["재부팅"],
        "evidence": evidence,
        "steps": ["PC를 재부팅한다", "다시 접속한다"],
        "knowledge_type": "tacit",
        "valid_from": None,
        "valid_to": None,
    }


def rel(src_t, src, rt, dst_t, dst, evidence=EV_ERROR) -> dict[str, Any]:
    return {
        "source_type": src_t,
        "source_name": src,
        "relation_type": rt,
        "target_type": dst_t,
        "target_name": dst,
        "evidence": evidence,
    }


def good_output() -> dict[str, Any]:
    return {
        "entities": [system(), error(), solution()],
        "relations": [
            rel("Error", "E-102", "OCCURS_IN", "System", "VPN"),
            rel("Error", "E-102", "RESOLVED_BY", "Solution", "PC 재부팅", EV_FIX),
        ],
        "policies": [],
    }


class FakeCall:
    """extract_chunks용 fake LLM 호출. 호출된 청크를 기록한다."""

    def __init__(self, output: dict[str, Any] | Exception):
        self.output = output
        self.calls: list[str] = []

    def __call__(self, chunk: Chunk) -> tuple[LLMExtraction, Usage]:
        self.calls.append(chunk.chunk_id)
        if isinstance(self.output, Exception):
            raise self.output
        return LLMExtraction.model_validate(self.output), Usage(100, 40, 20)


def run(chunks, call, cache):
    return extract_chunks(chunks, call, cache, concurrency=2)


# ---------------------------------------------------------------------------
# 스키마·프롬프트
# ---------------------------------------------------------------------------


def test_llm_schema_is_strict_compatible_and_has_no_chunk_id():
    schema = to_strict_json_schema(LLMExtraction)
    text = json.dumps(schema)
    assert schema["required"] == ["entities", "relations", "policies"]
    assert "chunk_id" not in schema["properties"]
    assert "oneOf" not in text and "discriminator" not in text and '"const"' not in text


def test_lenient_parse_keeps_items_that_would_fail_strict_validation():
    out = good_output()
    out["relations"].append(rel("System", "VPN", "RESOLVED_BY", "Solution", "PC 재부팅"))
    parsed = LLMExtraction.model_validate_json(json.dumps(out))  # 파싱 자체는 실패하지 않음
    assert len(parsed.relations) == 3


def test_system_prompt_is_fixed_and_contains_master_list():
    world = load_world(WORLD)
    prompt = build_system_prompt(world)
    assert prompt == build_system_prompt(world)
    for s in world.systems:
        assert s.canonical_name in prompt
    for p in world.permissions:
        assert p.canonical_name in prompt
    # 오류 코드 목록은 주지 않는다
    assert world.error_codes[0].message not in prompt
    messages = build_messages(prompt, TEXT)
    assert messages == [
        {"role": "system", "content": prompt},
        {"role": "user", "content": TEXT},
    ]


# ---------------------------------------------------------------------------
# 항목 단위 검증
# ---------------------------------------------------------------------------


def test_valid_output_kept_and_chunk_id_filled_by_code():
    result, dropped = validate_extraction("SL-0001#0", TEXT, LLMExtraction(**good_output()))
    assert dropped == []
    assert result.chunk_id == "SL-0001#0"
    assert [e.type for e in result.entities] == [
        EntityType.SYSTEM,
        EntityType.ERROR,
        EntityType.SOLUTION,
    ]
    assert len(result.relations) == 2


def test_evidence_mismatch_drops_item_and_dependent_relation():
    out = good_output()
    out["entities"][2] = solution("PC를 껐다 켜면 된다고 합니다.")  # 원문에 없는 문장
    result, dropped = validate_extraction("c#0", TEXT, LLMExtraction(**out))

    reasons = [(d.kind, d.reason) for d in dropped]
    assert reasons == [
        ("entity", "evidence_not_in_chunk"),
        ("relation", "relation_endpoint_missing"),  # 버려진 Solution을 가리키는 관계
    ]
    assert [e.canonical_name for e in result.entities] == ["VPN", "E-102"]
    assert [r.relation_type for r in result.relations] == [RelationType.OCCURS_IN]


def test_wrong_relation_direction_dropped():
    out = good_output()
    out["relations"].append(rel("System", "VPN", "OCCURS_IN", "Error", "E-102"))
    result, dropped = validate_extraction("c#0", TEXT, LLMExtraction(**out))
    assert [(d.kind, d.index, d.reason) for d in dropped] == [("relation", 2, "relation_direction")]
    assert len(result.relations) == 2


def test_relation_with_unknown_endpoint_dropped():
    out = good_output()
    out["relations"].append(rel("System", "VPN", "DEPENDS_ON", "System", "MFA"))
    result, dropped = validate_extraction("c#0", TEXT, LLMExtraction(**out))
    [d] = dropped
    assert d.reason == "relation_endpoint_missing"
    assert "MFA" in d.detail
    assert len(result.relations) == 2


def test_relation_endpoint_type_must_match():
    out = good_output()
    out["relations"] = [rel("Error", "VPN", "OCCURS_IN", "System", "VPN")]  # VPN은 System
    _, dropped = validate_extraction("c#0", TEXT, LLMExtraction(**out))
    assert [d.reason for d in dropped] == ["relation_endpoint_missing"]


def _policy(**overrides: Any) -> dict[str, Any]:
    base = {
        "name": "외주 VPN 금지",
        "subject_group": "외주",
        "system_name": "VPN",
        "level": "READ",
        "effect": "DENY",
        "conditions": None,
        "valid_from": "2026-01-01",
        "valid_to": None,
        "evidence": EV_ERROR,
    }
    return base | overrides


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"valid_from": "2026-13-01"}, "invalid_date"),
        ({"valid_from": "2026-03-01", "valid_to": "2026-02-01"}, "invalid_period"),
        ({"effect": "MAYBE"}, "schema_invalid"),
        ({"subject_group": "  "}, "schema_invalid"),
        ({"evidence": "없는 문장"}, "evidence_not_in_chunk"),
    ],
)
def test_invalid_policy_dropped_with_reason(overrides, reason):
    out = good_output()
    out["policies"] = [_policy(), _policy(**overrides)]
    result, dropped = validate_extraction("c#0", TEXT, LLMExtraction(**out))
    assert [(d.kind, d.index, d.reason) for d in dropped] == [("policy", 1, reason)]
    assert len(result.policies) == 1
    assert result.policies[0].valid_from == date(2026, 1, 1)


def test_solution_with_reversed_period_dropped():
    out = good_output()
    out["entities"][2] |= {"valid_from": "2026-05-01", "valid_to": "2026-01-01"}
    _, dropped = validate_extraction("c#0", TEXT, LLMExtraction(**out))
    assert [d.reason for d in dropped] == ["invalid_period", "relation_endpoint_missing"]


def test_normalize_ws():
    assert normalize_ws("  a \n\t b  c ") == "a b c"


# ---------------------------------------------------------------------------
# 캐시·실행
# ---------------------------------------------------------------------------


def test_cache_key_depends_on_hash_version_and_model():
    k = cache_key("h", "v1", "m")
    assert k != cache_key("h2", "v1", "m")
    assert k != cache_key("h", "v2", "m")
    assert k != cache_key("h", "v1", "m2")


def test_cache_hit_skips_llm_and_version_change_recalls(tmp_path):
    chunk = make_chunk()
    call = FakeCall(good_output())

    [first] = run([chunk], call, ExtractCache(tmp_path, "v1", "dep"))
    [second] = run([chunk], call, ExtractCache(tmp_path, "v1", "dep"))
    assert call.calls == [chunk.chunk_id]
    assert not first.cached and second.cached
    assert second.result == first.result
    assert second.usage == Usage()  # 캐시 적중분은 이번 실행 사용량에 넣지 않는다

    [third] = run([chunk], call, ExtractCache(tmp_path, "v2", "dep"))
    assert call.calls == [chunk.chunk_id, chunk.chunk_id]
    assert not third.cached


def test_failed_chunk_not_cached_and_others_survive(tmp_path):
    cache = ExtractCache(tmp_path, "v1", "dep")
    ok_chunk, bad_chunk = make_chunk(seq=0), make_chunk(text=TEXT + " 추가", seq=1)

    def call(chunk):
        if chunk.seq == 1:
            raise RuntimeError("boom")
        return FakeCall(good_output())(chunk)

    ok, bad = run([ok_chunk, bad_chunk], call, cache)
    assert ok.ok and not bad.ok
    assert bad.error_type == "RuntimeError"
    assert cache.has(ok_chunk) and not cache.has(bad_chunk)


def test_select_chunks_by_doc_ids_and_limit(tmp_path):
    chunks = [make_chunk(doc_id=d, seq=s) for d in ("A", "B", "C") for s in (0, 1)]
    ids = tmp_path / "ids.txt"
    ids.write_text("C\n\nA\n", encoding="utf-8")
    picked = select_chunks(chunks, RunOptions(doc_ids_file=ids))
    assert [c.chunk_id for c in picked] == ["A#0", "A#1", "C#0", "C#1"]
    picked = select_chunks(chunks, RunOptions(doc_ids_file=ids, limit=3))
    assert [c.chunk_id for c in picked] == ["A#0", "A#1", "C#0"]


# ---------------------------------------------------------------------------
# run_step("extract")
# ---------------------------------------------------------------------------


class FakeLLMClient:
    instances: list["FakeLLMClient"] = []

    def __init__(self, settings: Settings, output: dict[str, Any]) -> None:
        self.output = output
        self.calls: list[dict[str, Any]] = []
        FakeLLMClient.instances.append(self)

    def chat(self, messages, response_model, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        parsed = response_model.model_validate(self.output)
        return ChatResult(parsed=parsed, usage=Usage(1000, 800, 200), cost_usd=None)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """chunks.jsonl을 만든 IngestSettings + fake LLMClient·Langfuse·공통 설정."""
    out = tmp_path / "out"
    chunk_dir = out / "03_chunk"
    chunk_dir.mkdir(parents=True)
    chunks = [make_chunk(doc_id="SL-0001"), make_chunk(text=TEXT + " 끝", doc_id="SL-0002")]
    (chunk_dir / "chunks.jsonl").write_text(
        "".join(c.model_dump_json() + "\n" for c in chunks), encoding="utf-8"
    )
    common = Settings(
        _env_file=None,
        azure_openai_chat_deployment="dep-A",
        llm_price_input_usd_per_1m=1.0,
        llm_price_cached_input_usd_per_1m=0.1,
        llm_price_output_usd_per_1m=4.0,
    )
    FakeLLMClient.instances = []
    output = good_output()
    monkeypatch.setattr("common.settings.get_settings", lambda: common)
    monkeypatch.setattr("common.llm.LLMClient", lambda s: FakeLLMClient(s, output))
    monkeypatch.setattr(
        "langfuse.get_client", lambda: type("C", (), {"flush": lambda self: None})()
    )
    settings = IngestSettings(_env_file=None, out_dir=out, world_path=WORLD, extract_concurrency=2)
    return settings, out / "05_extract", output


def _llm_calls() -> int:
    return sum(len(c.calls) for c in FakeLLMClient.instances)


def test_extract_saves_results_and_summary(env):
    settings, out_dir, _ = env
    summary = run_step("extract", settings)

    assert _llm_calls() == 2
    # extract_concurrency=2라 호출 순서는 비결정적 — 순서 무관하게 검사
    calls = [c for inst in FakeLLMClient.instances for c in inst.calls]
    assert {c["messages"][1]["content"] for c in calls} == {TEXT, TEXT + " 끝"}
    call = next(c for c in calls if c["messages"][1]["content"] == TEXT)
    assert call["name"] == "ingest.extract"
    assert call["reasoning_effort"] == "low"
    assert f"extract_prompt:{EXTRACT_PROMPT_VERSION}" in call["tags"]

    rows = [json.loads(x) for x in (out_dir / "extractions.jsonl").read_text("utf-8").splitlines()]
    assert [r["chunk_id"] for r in rows] == ["SL-0001#0", "SL-0002#0"]
    assert rows[0]["result"]["chunk_id"] == "SL-0001#0"
    assert rows[0]["dropped"] == []
    assert (out_dir / "_rejected.jsonl").read_text("utf-8") == ""
    assert summary["chunks"] == {
        "target": 2,
        "succeeded": 2,
        "failed": 0,
        "cache_hits": 0,
        "llm_calls": 2,
    }
    assert summary["entities_by_type"]["Solution"] == 2
    assert summary["relations_by_type"] == {"OCCURS_IN": 2, "RESOLVED_BY": 2}
    assert summary["solutions_by_knowledge_type"] == {"tacit": 2}
    assert summary["tokens"] == {"input": 2000, "cached_input": 1600, "output": 400}
    # (400 * 1.0 + 1600 * 0.1 + 400 * 4.0) / 1e6
    assert summary["cost_usd"] == pytest.approx(2160 / 1e6)
    assert json.loads((out_dir / "summary.json").read_text("utf-8"))["chunks"]["succeeded"] == 2

    again = run_step("extract", settings)
    assert _llm_calls() == 2  # 전부 캐시 적중
    assert again["chunks"]["cache_hits"] == 2
    assert again["tokens"]["input"] == 0


def test_extract_records_dropped_items(env):
    settings, out_dir, output = env
    output["relations"].append(rel("System", "VPN", "OCCURS_IN", "Error", "E-102"))
    summary = run_step("extract", settings)
    row = json.loads((out_dir / "extractions.jsonl").read_text("utf-8").splitlines()[0])
    assert [d["reason"] for d in row["dropped"]] == ["relation_direction"]
    assert row["dropped"][0]["item"]["source_type"] == "System"
    assert summary["dropped_by_reason"] == {"relation_direction": 2}


def test_prompt_version_change_triggers_recall(env, monkeypatch):
    settings, _, _ = env
    run_step("extract", settings)
    monkeypatch.setattr("ingest.extract_prompt.EXTRACT_PROMPT_VERSION", "v-test")
    summary = run_step("extract", settings)
    assert _llm_calls() == 4
    assert summary["prompt_version"] == "v-test"
    assert summary["chunks"]["cache_hits"] == 0


def test_dry_run_without_observed_usage_fails(env):
    settings, _, _ = env
    with pytest.raises(ValueError, match="실측 usage 없음"):
        run_step("extract", settings, RunOptions(dry_run=True))
    assert FakeLLMClient.instances == []


def test_dry_run_excludes_cached_chunks_and_uses_observed_usage(env):
    settings, out_dir, _ = env
    run_step("extract", settings, RunOptions(limit=1))  # SL-0001 캐시 + 실측 Usage(1000, 800, 200)
    summary = run_step("extract", settings, RunOptions(dry_run=True))
    assert _llm_calls() == 1  # dry-run은 LLM을 부르지 않는다
    assert summary["dry_run"] is True
    assert summary["target_chunks"] == 2
    assert summary["cache_hits"] == 1
    assert summary["llm_calls"] == 1
    assert summary["output_tokens"] == 200  # 실측 호출당 평균
    assert summary["cached_input_tokens"] == round(summary["input_tokens"] * 0.8)
    assert summary["input_tokens"] > summary["basis"]["schema_tokens"] > 0
    assert summary["by_source"]["slack"]["chunks"] == 2
    assert summary["by_source"]["slack"]["cache_hits"] == 1
    assert summary["basis"]["observed_usage"]["slack"]["calls"] == 1
    assert summary["estimated_cost_usd"] > 0


def test_dry_run_saves_json_with_chunk_detail_and_keeps_summary(env):
    settings, out_dir, _ = env
    run_step("extract", settings, RunOptions(limit=1))
    before = (out_dir / "summary.json").read_text("utf-8")
    summary = run_step("extract", settings, RunOptions(dry_run=True))

    assert (out_dir / "summary.json").read_text("utf-8") == before  # 실제 추출 결과 유지
    saved_files = list((out_dir / "_dryrun").glob("*.json"))
    assert len(saved_files) == 1
    assert re.fullmatch(r"\d{8}_\d{6}\.json", saved_files[0].name)
    assert summary["dryrun_json"] == saved_files[0].as_posix()
    assert "chunks_detail" not in summary  # 콘솔에는 청크별 목록을 찍지 않는다

    saved = json.loads(saved_files[0].read_text("utf-8"))
    console = {k: v for k, v in summary.items() if k not in ("dryrun_json", "elapsed_seconds")}
    assert {k: v for k, v in saved.items() if k != "chunks_detail"} == console
    detail = {d["chunk_id"]: d for d in saved["chunks_detail"]}
    assert set(detail) == {"SL-0001#0", "SL-0002#0"}
    hit, miss = detail["SL-0001#0"], detail["SL-0002#0"]
    assert hit["cache_hit"] is True and miss["cache_hit"] is False
    assert miss["source_type"] == "slack" and miss["doc_id"] == "SL-0002"
    assert miss["input_tokens"] == saved["input_tokens"]  # 합계는 미적중 청크만
    assert miss["cached_input_tokens"] == saved["cached_input_tokens"]
    assert miss["output_tokens"] == saved["output_tokens"] == 200
    assert miss["chunk_hash"]


# ---------------------------------------------------------------------------
# dry-run 견적 (estimate)
# ---------------------------------------------------------------------------

SYSTEM = "당신은 추출 도구다."
PRICE = Settings(
    _env_file=None,
    llm_price_input_usd_per_1m=1.0,
    llm_price_cached_input_usd_per_1m=0.1,
    llm_price_output_usd_per_1m=4.0,
)
OBSERVED = {
    ALL_SOURCES: ObservedUsage(calls=2, output_tokens_per_call=300, cached_input_ratio=0.5),
    "slack": ObservedUsage(calls=1, output_tokens_per_call=100, cached_input_ratio=0.25),
}


def cost(u: Usage) -> float | None:
    return u.cost_usd(PRICE)


def test_schema_json_is_what_chat_sends():
    body = json.loads(response_format_json())
    assert body["type"] == "json_schema"
    assert body["json_schema"]["strict"] is True
    assert body["json_schema"]["name"] == "LLMExtraction"
    assert body["json_schema"]["schema"] == to_strict_json_schema(LLMExtraction)


def test_estimate_input_includes_schema_tokens():
    assert schema_tokens() == count_tokens_o200k(response_format_json()) > 1000
    raw = estimate_input_tokens(SYSTEM, TEXT, residual=0)
    assert raw == count_tokens_o200k(SYSTEM) + count_tokens_o200k(TEXT) + schema_tokens() + 9
    assert estimate_input_tokens(SYSTEM, TEXT) == raw + MEASURED_RESIDUAL_TOKENS


def test_estimate_skips_cached_chunks_in_cost(tmp_path):
    cache = ExtractCache(tmp_path, "v1", "dep-A")
    a, b = make_chunk(doc_id="SL-0001"), make_chunk(text=TEXT + " 끝", doc_id="SL-0002")
    full = estimate([a, b], SYSTEM, cache, cost, OBSERVED)
    cache.put(a, LLMExtraction.model_validate(good_output()), Usage(1, 0, 1))
    part = estimate([a, b], SYSTEM, cache, cost, OBSERVED)

    assert (full["llm_calls"], part["llm_calls"]) == (2, 1)
    assert part["cache_hits"] == 1 and part["target_chunks"] == 2
    n_in = estimate_input_tokens(SYSTEM, b.text)
    assert part["input_tokens"] == n_in
    assert part["cached_input_tokens"] == round(n_in * 0.25)  # slack 실측 비율
    assert part["output_tokens"] == 100
    expected = cost(Usage(n_in, round(n_in * 0.25), 100))
    assert part["estimated_cost_usd"] == pytest.approx(expected, abs=1e-4)
    assert part["estimated_cost_usd"] < full["estimated_cost_usd"]
    assert part["by_source"]["slack"]["cost_usd"] == part["estimated_cost_usd"]
    # 청크별 견적: 캐시 적중 청크도 견적값은 기록, 합계에는 미적중만
    by_id = {d["chunk_id"]: d for d in part["chunks_detail"]}
    assert by_id[a.chunk_id]["cache_hit"] is True
    assert by_id[a.chunk_id]["input_tokens"] == estimate_input_tokens(SYSTEM, a.text)
    assert by_id[b.chunk_id] == {
        "chunk_id": b.chunk_id,
        "doc_id": "SL-0002",
        "chunk_hash": b.chunk_hash,
        "source_type": "slack",
        "cache_hit": False,
        "input_tokens": n_in,
        "cached_input_tokens": round(n_in * 0.25),
        "output_tokens": 100,
    }


def test_estimate_falls_back_to_overall_observed_for_unseen_source(tmp_path):
    cache = ExtractCache(tmp_path, "v1", "dep-A")
    guide = make_chunk(doc_id="GD-001").model_copy(update={"source_type": "guide"})
    out = estimate([guide], SYSTEM, cache, cost, OBSERVED)
    assert out["output_tokens"] == 300
    assert out["by_source"]["guide"]["observed_basis"].startswith(ALL_SOURCES)
    with pytest.raises(ValueError, match="실측 usage 없음"):
        estimate([guide], SYSTEM, cache, cost, {})


def test_observed_usage_groups_by_source_and_filters_version(tmp_path):
    a, b = make_chunk(doc_id="SL-0001"), make_chunk(text=TEXT + " 끝", doc_id="GD-001")
    out = LLMExtraction.model_validate(good_output())
    cache = ExtractCache(tmp_path, "v1", "dep-A")
    cache.put(a, out, Usage(1000, 800, 200))
    cache.put(b, out, Usage(3000, 1200, 600))
    ExtractCache(tmp_path, "v0", "dep-A").put(a, out, Usage(9999, 0, 9999))  # 다른 버전은 제외
    obs = observed_usage(cache, {a.chunk_id: "slack", b.chunk_id: "guide"})
    assert obs["slack"] == ObservedUsage(1, 200, 0.8)
    assert obs["guide"] == ObservedUsage(1, 600, 0.4)
    assert obs[ALL_SOURCES] == ObservedUsage(2, 400, 0.5)


def test_extract_only_options_rejected_for_other_steps():
    with pytest.raises(SystemExit):
        main(["--step", "chunk", "--dry-run"])
