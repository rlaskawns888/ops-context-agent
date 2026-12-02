"""PII 스트레스셋 생성기·stress 평가 테스트."""

import json

import eval_masking
import make_pii_stress
from eval_masking import evaluate_stress, judge_label
from ingest.masking import TOKENS
from make_pii_stress import PII_TYPES, fill, generate, summarize, validate


def test_generate_is_deterministic():
    assert generate(42) == generate(42)
    assert generate(42) != generate(7)


def test_generated_cases_pass_validation_and_minimums():
    cases = generate()
    assert validate(cases) == []
    s = summarize(cases)
    for t in PII_TYPES:
        assert s["by_type"][t] >= 20
    assert s["negative"] >= 50
    for c in cases:
        for lb in c["labels"]:
            assert c["text"][lb["start"] : lb["end"]] == lb["value"]
        assert c["variant"].split("/")[0] in (*PII_TYPES, "negative")


def test_every_variant_has_cases_and_negatives_have_no_labels():
    cases = generate()
    variants = {c["variant"] for c in cases}
    for pii_type, renders in make_pii_stress.VARIANTS.items():
        for name in renders:
            assert f"{pii_type}/{name}" in variants
    assert all(c["labels"] == [] for c in cases if c["variant"].startswith("negative/"))


def test_wrapped_value_excludes_surrounding_chars():
    cases = generate()
    angle = next(c for c in cases if c["variant"] == "email/angle_brackets")
    lb = angle["labels"][0]
    assert angle["text"][lb["start"] - 1] == "<" and angle["text"][lb["end"]] == ">"
    prefixed = next(c for c in cases if c["variant"] == "employee_no/prefix_colon_tight")
    lb = prefixed["labels"][0]
    assert prefixed["text"][: lb["start"]].endswith("사번:")


def test_validate_catches_bad_offsets():
    cases = generate()
    bad = json.loads(json.dumps(cases))
    bad[0]["labels"][0]["start"] += 1
    assert any("text[" in e for e in validate(bad))


def test_fill_requires_single_slot():
    text, s, e = fill("번호 {v} 입니다", "(", "010", ")")
    assert text[s:e] == "010" and text == "번호 (010) 입니다"
    for bad in ("슬롯 없음", "{v} {v}"):
        try:
            fill(bad, "", "x", "")
        except ValueError:
            continue
        raise AssertionError(bad)


def _lb(t, s, e):
    return {"pii_type": t, "value": "x" * (e - s), "start": s, "end": e}


def test_judge_label_outcomes():
    lb = _lb("email", 5, 15)
    assert judge_label(lb, []) == "miss"
    assert judge_label(lb, [("email", 5, 15)]) == "hit"
    assert judge_label(lb, [("email", 3, 16)]) == "hit"
    assert judge_label(lb, [("email", 8, 15)]) == "partial"
    assert judge_label(lb, [("phone", 5, 15)]) == "wrong_type"
    assert judge_label(lb, [("phone", 5, 10), ("email", 10, 15)]) == "wrong_type"


def test_evaluate_stress_counts(monkeypatch):
    cases = [
        # hit
        {
            "case_id": "a",
            "variant": "phone/hyphen",
            "text": "번호 010-1234-5678 입니다",
            "labels": [_lb("phone", 3, 16)],
        },
        # partial: +태그 앞부분이 남는다
        {
            "case_id": "b",
            "variant": "email/plus_tag",
            "text": "메일 kim+it@opsctx.example 입니다",
            "labels": [_lb("email", 3, 24)],
        },
        # miss
        {
            "case_id": "c",
            "variant": "phone/dot",
            "text": "번호 010.1234.5678 입니다",
            "labels": [_lb("phone", 3, 16)],
        },
        # 오탐: 사번처럼 보이는 일련번호
        {
            "case_id": "d",
            "variant": "negative/serial",
            "text": "자산번호 2019001 반납합니다.",
            "labels": [],
        },
    ]
    # 마스킹 규칙 버전과 무관하게 판정 집계만 검사하도록 마스킹 구간을 고정한다 (v1 동작 기준)
    fixed = {
        "a": [("phone", 3, 16)],
        "b": [("email", 7, 24)],  # "it@opsctx.example"만 잡고 "kim+"는 남김
        "c": [],
        "d": [("employee_no", 5, 12)],
    }
    by_text = {case["text"]: fixed[case["case_id"]] for case in cases}

    def fake_mask_text(text):
        spans = by_text[text]
        out, pos = [], 0
        for t, s, e in spans:
            out += [text[pos:s], TOKENS[t]]
            pos = e
        return "".join(out) + text[pos:], spans

    monkeypatch.setattr(eval_masking, "find_pii", lambda text: by_text[text])
    monkeypatch.setattr(eval_masking, "mask_text", fake_mask_text)

    r = evaluate_stress(cases)
    c = r["counts"]
    assert (c["hit"], c["partial"], c["miss"], c["wrong_type"]) == (1, 1, 1, 0)
    assert r["recall"]["all"]["ok"] == 1 and r["recall"]["all"]["total"] == 3
    assert c["false_positives"] == 1 and c["fp_no_label"] == 1
    assert r["precision"]["all"] == {"value": round(2 / 3, 4), "ok": 2, "total": 3}
    assert r["by_variant"]["negative/serial"]["fp"] == 1
    assert r["by_variant"]["email/plus_tag"]["partial"] == 1
    assert [s["case_id"] for s in r["fn_samples"]] == ["b", "c"]
    assert r["fp_samples"][0]["pii_type"] == "employee_no"
    assert "[EMP_NO]" in r["fp_samples"][0]["masked"]


def test_main_stress_writes_result(tmp_path):
    src = tmp_path / "stress.jsonl"
    src.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in generate()[:5]) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "out.json"
    assert (
        eval_masking.main(["--dataset", "stress", "--stress-file", str(src), "--out", str(out)])
        == 0
    )
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["dataset"] == "stress" and saved["counts"]["cases"] == 5


def test_holdout_split_seed_and_disjoint_templates():
    from make_pii_stress import HOLDOUT, STRESS, all_templates

    assert HOLDOUT.seed == 43 and STRESS.seed == 42
    assert generate(split="holdout") == generate(43, "holdout")
    new = all_templates(HOLDOUT)
    assert len(new) >= 10
    assert new.isdisjoint(all_templates(STRESS))  # 기존 템플릿 재사용 금지
    assert set(HOLDOUT.names).isdisjoint(STRESS.names)
    for kind, values in HOLDOUT.neg_values.items():
        assert set(values).isdisjoint(STRESS.neg_values[kind])


def test_holdout_has_same_composition_as_stress():
    stress, holdout = generate(), generate(split="holdout")
    assert validate(holdout) == []
    s, h = summarize(stress), summarize(holdout)
    assert s["by_variant"] == h["by_variant"]
    assert s["by_type"] == h["by_type"] and s["negative"] == h["negative"]
    assert all(c["case_id"].startswith("ho-") for c in holdout)
    assert {c["text"] for c in stress}.isdisjoint(c["text"] for c in holdout)


def test_main_holdout_writes_default_split_path(tmp_path):
    out = tmp_path / "holdout.jsonl"
    assert make_pii_stress.main(["--split", "holdout", "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert rows == generate(split="holdout")


def test_main_holdout_dataset_records_version(tmp_path):
    src = tmp_path / "holdout.jsonl"
    src.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in generate(split="holdout")[:5]),
        encoding="utf-8",
    )
    out = tmp_path / "out.json"
    argv = ["--dataset", "holdout", "--stress-file", str(src), "--out", str(out)]
    assert eval_masking.main(argv) == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["dataset"] == "holdout" and saved["version"] == eval_masking.VERSION
    assert eval_masking.result_path("holdout", "v9").name == "masking_v9_holdout.json"
