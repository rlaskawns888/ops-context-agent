"""make_eval_set: 정답 필드·제외 gold·no_answer 필터·문항 수·프롬프트 격리·캐시."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from eval_set_prompt import (
    GeneratedQuestion,
    NoAnswerBatch,
    NoAnswerItem,
    build_question_messages,
)
from make_eval_set import (
    EXCLUDED_GOLD,
    Generator,
    RawIndex,
    answer_fields,
    build,
    kiwi_content_tokenizer,
    leak_score,
    plan_questions,
    token_f1,
    write_outputs,
)

TYPES = ["tacit_fix", "official_procedure", "multihop", "policy", "policy_revision"]
RAW_SENTINEL = "RAWSENTINEL가나다라"


def make_gold(i: int, stype: str) -> dict[str, Any]:
    gid = f"K{i:03d}"
    entities: list[dict[str, Any]] = [
        {
            "type": "System",
            "canonical_name": f"시스템{i}",
            "aliases": [f"시스{i}"],
            "evidence": f"시스템{i}은 사내 업무에 쓰는 시스템입니다.",
        }
    ]
    if stype in ("tacit_fix", "official_procedure", "multihop"):
        entities.append(
            {
                "type": "Error",
                "canonical_name": f"E-{100 + i}",
                "aliases": [],
                "code": f"E-{100 + i}",
                "symptom": "접속 실패",
                "evidence": f"시스템{i}에서 E-{100 + i} 오류가 납니다.",
            }
        )
    return {
        "id": gid,
        "title": f"시스템{i} 접속 문제",
        "scenario_type": stype,
        "render_as": ["slack"],
        "entities": entities,
        "relations": [],
        "policies": [],
    }


def make_golds(n: int = 60) -> dict[str, dict[str, Any]]:
    # K033·K045는 EXCLUDED_GOLD → 제외 후 58개
    return {f"K{i:03d}": make_gold(i, TYPES[(i - 1) % 5]) for i in range(1, n + 1)}


def make_doc_gold(golds: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for gid in golds:
        rows.append({"doc_id": f"GD-{gid}", "gold_ids": [gid], "related_gold_ids": []})
    rows.append({"doc_id": "SL-9001", "gold_ids": [], "related_gold_ids": ["K001"]})
    rows.append({"doc_id": "SL-9002", "gold_ids": ["K001", "K002"], "related_gold_ids": []})
    return rows


@dataclass
class _Usage:
    input_tokens: int = 10
    cached_input_tokens: int = 0
    output_tokens: int = 5


@dataclass
class _Result:
    parsed: Any
    usage: _Usage
    cost_usd: float | None


class FakeClient:
    """질문은 호출마다 고유 문장. no_answer는 첫 시도에 raw 등장 명사·world 이름 섞어 반환."""

    def __init__(self) -> None:
        self.n = 0
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages, response_model, *, name, reasoning_effort, tags, metadata):
        self.n += 1
        self.calls.append(
            {"messages": messages, "name": name, "effort": reasoning_effort, "tags": tags,
             "metadata": metadata}
        )  # fmt: skip
        if response_model is GeneratedQuestion:
            parsed = GeneratedQuestion(question=f"질문 번호 {self.n} 어떻게 하나요?")
        else:
            cat = metadata["category"]
            attempt = metadata["attempt"]
            items = [
                NoAnswerItem(
                    question=f"{cat} {attempt} 주제{k} 문의드려요",
                    key_terms=[f"{cat}주제{attempt}{k}"],
                )
                for k in range(3)
            ]
            if attempt == 0:
                items.append(NoAnswerItem(question="법인카드 한도 문의", key_terms=["법인카드"]))
                items.append(NoAnswerItem(question="원격접속 프린터 문의", key_terms=["프린터"]))
            parsed = NoAnswerBatch(items=items)
        return _Result(parsed, _Usage(), 0.001)


RAW_DOCS = {
    "SL-0001": f"법인카드 분실했어요 {RAW_SENTINEL}",
    "SL-0002": "법인 카드 재발급",
    "TK-0001": f"VPN 접속 오류 {RAW_SENTINEL}",
}
WORLD = {"systems": [{"canonical_name": "VPN", "aliases": ["사내 VPN", "원격접속"]}]}


def simple_tokenize(text: str) -> list[str]:
    return text.split()


@pytest.fixture
def env(tmp_path: Path):
    golds = make_golds()
    client = FakeClient()
    gen = Generator(client=client, model="test-model", cache_dir=tmp_path / "cache")
    return {
        "golds": golds,
        "doc_gold": make_doc_gold(golds),
        "client": client,
        "gen": gen,
        "tmp": tmp_path,
    }


def run_build(env, gen=None):
    return build(
        gen=gen or env["gen"],
        golds_all=env["golds"],
        doc_gold=env["doc_gold"],
        world=WORLD,
        raw=RawIndex(RAW_DOCS),
        tokenize=simple_tokenize,
    )


# ---------------------------------------------------------------------------


def test_answer_fields_split_strict_and_related(env):
    answer, strict = answer_fields("K001", env["doc_gold"])
    assert strict == ["GD-K001", "SL-9002"]
    assert answer == ["GD-K001", "SL-9001", "SL-9002"]
    answer, strict = answer_fields("K002", env["doc_gold"])
    assert strict == answer == ["GD-K002", "SL-9002"]


def test_excluded_gold_absent(env):
    result = run_build(env)
    used = {r["gold_id"] for r in result.records}
    assert not used & set(EXCLUDED_GOLD)
    assert {"K033", "K045"} <= set(EXCLUDED_GOLD)
    assert result.manifest["gold_used"] == 58
    # 제외 gold는 프롬프트에도 들어가지 않는다
    for call in env["client"].calls:
        for m in call["messages"]:
            assert "시스템33" not in m["content"] and "시스템45" not in m["content"]


def test_total_100_unique_qids_and_composition(env):
    result = run_build(env)
    qids = [r["qid"] for r in result.records]
    assert len(result.records) == 100 and len(set(qids)) == 100
    assert qids[0] == "Q001" and qids[-1] == "Q100"
    counts = result.manifest["counts"]["qtype"]
    assert counts == {"base": 58, "variant": 32, "no_answer": 10}


def test_no_answer_has_empty_answers(env):
    result = run_build(env)
    na = [r for r in result.records if r["qtype"] == "no_answer"]
    assert len(na) == 10
    for r in na:
        assert r["answer_doc_ids"] == [] and r["answer_doc_ids_strict"] == []
        assert r["gold_id"] is None and r["variant_style"] is None


def test_no_answer_term_in_raw_is_rejected(env):
    result = run_build(env)
    questions = [r["question"] for r in result.records]
    assert "법인카드 한도 문의" not in questions  # raw 2개 문서에 등장 (공백 무시)
    assert "원격접속 프린터 문의" not in questions  # world 시스템 alias
    rejected = {c["question"]: c for c in result.manifest["no_answer_rejected"]}
    assert rejected["법인카드 한도 문의"]["hits"] == {"법인카드": 2}
    assert rejected["원격접속 프린터 문의"]["world_hits"] == ["원격접속"]
    # 첫 시도 3개 < 5 → 금지 명사를 넣어 재시도
    retry = [c for c in env["client"].calls if c["name"] == "eval_set_no_answer"]
    assert len(retry) == 4
    assert "법인카드" in retry[1]["messages"][1]["content"]
    # CSV에 검색 명사·등장 문서 수 표시
    na_rows = [row for row in result.csv_rows if row["qtype"] == "no_answer"]
    assert all(row["no_answer_terms"] and row["no_answer_hits"].endswith(":0") for row in na_rows)


def test_raw_index_counts_docs_ignoring_spaces():
    raw = RawIndex(RAW_DOCS)
    assert raw.count("법인카드") == 2
    assert raw.count("주차 등록") == 0


def test_prompts_contain_no_raw_content(env):
    run_build(env)
    assert env["client"].calls
    for call in env["client"].calls:
        text = json.dumps(call["messages"], ensure_ascii=False)
        assert RAW_SENTINEL not in text
        assert "법인카드 분실했어요" not in text


def test_question_prompt_drops_meta_and_evidence():
    gold = make_gold(1, "tacit_fix")
    text = json.dumps(build_question_messages(gold, "base", None), ensure_ascii=False)
    assert "K001" not in text
    assert "사내 업무에 쓰는 시스템입니다" not in text  # evidence 문장
    assert "시스템1" in text


def test_llm_call_options(env):
    run_build(env)
    for call in env["client"].calls:
        assert call["effort"] == "low"
        assert call["tags"] == ["eval_set"]


def test_cache_rerun_makes_no_calls(env):
    first = run_build(env)
    client2 = FakeClient()
    gen2 = Generator(client=client2, model="test-model", cache_dir=env["tmp"] / "cache")
    second = run_build(env, gen2)
    assert client2.n == 0 and gen2.calls == 0
    assert [r["question"] for r in first.records] == [r["question"] for r in second.records]
    # 모델 배포명이 바뀌면 캐시 키가 달라진다
    gen3 = Generator(client=FakeClient(), model="other-model", cache_dir=env["tmp"] / "cache")
    run_build(env, gen3)
    assert gen3.calls > 0


def test_variant_plan_balanced_and_symptom_needs_error_code(env):
    golds = {k: v for k, v in env["golds"].items() if k not in EXCLUDED_GOLD}
    plan = plan_questions(golds, seed=42)
    variants = [p for p in plan if p.qtype == "variant"]
    assert len(variants) == 32
    assert len({p.gold_id for p in variants}) == 32
    per_type = {t: sum(golds[p.gold_id]["scenario_type"] == t for p in variants) for t in TYPES}
    assert sorted(per_type.values()) == [6, 6, 6, 7, 7]
    for p in variants:
        if p.style == "symptom":
            assert golds[p.gold_id]["scenario_type"] in (
                "tacit_fix",
                "official_procedure",
                "multihop",
            )
    assert plan == plan_questions(golds, seed=42)


def test_leak_score_and_flag():
    gold = make_gold(1, "tacit_fix")
    copied = "시스템1에서 E-101 오류가 납니다."
    assert leak_score(copied, gold, simple_tokenize) == 1.0
    assert leak_score("전혀 다른 문장", gold, simple_tokenize) == 0.0
    assert token_f1(["a", "b"], ["a", "c"]) == 0.5


def test_write_outputs_csv_bom(env):
    paths = write_outputs(run_build(env), env["tmp"] / "out")
    raw_bytes = paths["review"].read_bytes()
    assert raw_bytes.startswith(b"\xef\xbb\xbf")
    with paths["review"].open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 100
    assert rows[0]["verdict"] == rows[0]["fixed_question"] == rows[0]["core30"] == ""
    lines = paths["draft"].read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[0])
    assert set(rec) == {
        "qid", "question", "qtype", "variant_style", "gold_id", "gold_type",
        "answer_doc_ids", "answer_doc_ids_strict", "leak_score", "leak_flag",
    }  # fmt: skip
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert manifest["seed"] == 42 and manifest["prompt_version"] == "v1"
    assert manifest["model_deployment"] == "test-model"


def test_kiwi_content_tokenizer_drops_function_words():
    tok = kiwi_content_tokenizer()
    tokens = tok("VPN에 접속하려고 하면 오류가 뜹니다. 어떻게 해야 하나요?")
    assert "vpn" in tokens and "접속" in tokens and "오류" in tokens
    assert not {"에", "가", "하", "어떻", "요"} & set(tokens)


def test_manifest_usage_total_kept_on_rerun(env):
    first = run_build(env).manifest["llm"]
    assert first["this_run"] == first["total"]
    assert first["total"]["calls"] == 94  # 질문 90 + no_answer 2카테고리 × 2회
    assert first["total"]["input_tokens"] == 940 and first["total"]["output_tokens"] == 470
    assert first["total"]["cost_usd"] == pytest.approx(0.094)

    cached = json.loads(next((env["tmp"] / "cache").glob("*.json")).read_text(encoding="utf-8"))
    assert cached["usage"] == {"input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 5}
    assert cached["cost_usd"] == 0.001

    gen2 = Generator(client=FakeClient(), model="test-model", cache_dir=env["tmp"] / "cache")
    second = run_build(env, gen2).manifest["llm"]
    assert second["total"] == first["total"]
    assert second["this_run"] == {
        "calls": 0, "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0,
        "cost_usd": 0.0,
    }  # fmt: skip
    assert second["cache_hits"] == 94
