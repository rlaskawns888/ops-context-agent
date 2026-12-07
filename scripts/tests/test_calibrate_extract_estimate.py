"""calibrate_extract_estimate.py: 오차 통계·견적 비교·판정."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "calibrate_extract_estimate.py"
_spec = importlib.util.spec_from_file_location("calibrate_extract_estimate", _SCRIPT)
cal = importlib.util.module_from_spec(_spec)
sys.modules["calibrate_extract_estimate"] = cal  # dataclass가 모듈을 조회하므로 등록 필요
_spec.loader.exec_module(cal)


def test_stats_total_mean_p95_and_worst():
    rows = [cal.Row(f"C{i}", "slack", 110, 100) for i in range(19)]
    rows.append(cal.Row("BAD", "guide", 150, 100))
    s = cal.stats(rows)
    assert s["estimated_total"] == 19 * 110 + 150
    assert s["actual_total"] == 2000
    assert s["total_error_pct"] == pytest.approx(100 * (2240 - 2000) / 2000)
    assert s["mean_error_per_call"] == 12.0
    assert s["abs_error_pct_p95"] == 10.0  # 20개 중 19번째 (nearest-rank)
    assert s["worst_chunks"][0]["chunk_id"] == "BAD"
    assert s["worst_chunks"][0]["error_pct"] == 50.0
    assert len(s["worst_chunks"]) == 5


def _d(chunk_id, doc_id, source, inp, cached, out, *, hit=False):
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "chunk_hash": f"h-{chunk_id}",
        "source_type": source,
        "cache_hit": hit,
        "input_tokens": inp,
        "cached_input_tokens": cached,
        "output_tokens": out,
    }


def _u(inp, cached, out):
    return {"input_tokens": inp, "cached_input_tokens": cached, "output_tokens": out}


DETAIL = [
    _d("S1", "SL-1", "slack", 1000, 500, 200),
    _d("S2", "SL-2", "slack", 1000, 500, 200),
    _d("G1", "GD-1", "guide", 2000, 0, 500),
    _d("HIT", "SL-3", "slack", 1000, 500, 200, hit=True),  # dry-run 시점 캐시 적중 → 제외
    _d("NORUN", "SL-4", "slack", 1000, 500, 200),  # 실제 usage 없음 → 제외
    _d("OUT", "XX-1", "slack", 1000, 500, 200),  # 범위 밖 → 제외
]
ACTUAL = {
    "h-S1": _u(1020, 512, 240),
    "h-S2": _u(1000, 488, 220),
    "h-G1": _u(1980, 0, 450),
    "h-HIT": _u(9999, 0, 9999),
    "h-OUT": _u(9999, 0, 9999),
}
SCOPE = {"SL-1", "SL-2", "GD-1", "SL-3", "SL-4"}


def test_compare_estimate_input_output_and_cached_by_source():
    r = cal.compare_estimate(DETAIL, ACTUAL, SCOPE)
    assert r["chunks"] == {
        "in_scope": 5,
        "cache_hit_at_dry_run": 1,
        "no_actual_usage": 1,
        "compared": 3,
    }
    assert r["input"] == {
        "estimated_total": 4000,
        "actual_total": 4000,
        "total_error_pct": 0.0,
    }
    slack = r["by_source"]["slack"]
    assert slack["calls"] == 2
    assert (slack["output_estimated"], slack["output_actual"]) == (400, 460)
    assert slack["output_error_pct"] == pytest.approx(100 * (400 - 460) / 460, abs=1e-3)
    assert slack["cached_ratio_estimated"] == 0.5
    assert slack["cached_ratio_actual"] == 0.495  # 1000 / 2020
    guide = r["by_source"]["guide"]
    assert guide["output_error_pct"] == pytest.approx(100 * 50 / 450, abs=1e-3)
    assert guide["cached_ratio_estimated"] == guide["cached_ratio_actual"] == 0.0
    assert r["all_sources"]["calls"] == 3
    assert (r["all_sources"]["output_estimated"], r["all_sources"]["output_actual"]) == (900, 910)


def test_compare_estimate_nothing_compared():
    r = cal.compare_estimate(DETAIL, {}, SCOPE)
    assert r["chunks"]["compared"] == 0
    assert r["input"]["total_error_pct"] is None
    assert r["by_source"] == {}


def test_judge_thresholds():
    assert cal.judge(5.0, {"slack": -20.0, "guide": 20.0}) == []
    fails = cal.judge(-5.1, {"slack": 20.1, "guide": None, "ticket": 3.0})
    assert len(fails) == 3
    assert fails[0].startswith("입력")
    assert any(f.startswith("slack") for f in fails)
    assert any(f.startswith("guide") for f in fails)  # 실제 출력 0 → 오차 계산 불가 → FAIL
    assert cal.judge(None, {}) != []


def test_run_estimate_json_reads_cache_of_estimate_version(tmp_path, capsys):
    from ingest.extraction import cache_key

    cache_dir = tmp_path / "05_extract" / "cache"
    cache_dir.mkdir(parents=True)
    for d in DETAIL:
        if d["chunk_hash"] in ACTUAL:
            entry = {"chunk_hash": d["chunk_hash"], "usage": ACTUAL[d["chunk_hash"]]}
            key = cache_key(d["chunk_hash"], "v-est", "dep-A")
            (cache_dir / f"{key}.json").write_text(json.dumps(entry), encoding="utf-8")
    # 다른 모델 캐시는 무시된다
    other = cache_key("h-NORUN", "v-est", "dep-B")
    (cache_dir / f"{other}.json").write_text(
        json.dumps({"usage": _u(1000, 0, 200)}), encoding="utf-8"
    )
    est = tmp_path / "est.json"
    est.write_text(
        json.dumps({"prompt_version": "v-est", "model": "dep-A", "chunks_detail": DETAIL}),
        encoding="utf-8",
    )
    # guide 출력 오차 +11.1%, slack -13.0% → 모두 ±20% 이내, 입력 0% → PASS
    assert cal.run_estimate_json(tmp_path, est, SCOPE) == 0
    out = capsys.readouterr().out
    assert '"compared": 3' in out
    assert "판정: PASS" in out

    tight = DETAIL[:2] + [_d("G1", "GD-1", "guide", 2000, 0, 900)]  # guide 출력 +100%
    est.write_text(
        json.dumps({"prompt_version": "v-est", "model": "dep-A", "chunks_detail": tight}),
        encoding="utf-8",
    )
    assert cal.run_estimate_json(tmp_path, est, SCOPE) == 1
    assert "판정: FAIL" in capsys.readouterr().out
