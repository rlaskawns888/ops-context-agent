"""compare_search: 가짜 결과 파일 2개로 표·latency·문항별 차이 목록 확인."""

import json
from pathlib import Path

from compare_search import diff_qids, hit_map, main, render


def _stats(n, hit, mrr, cov):
    return {"n": n, "hit@5": hit, "mrr@5": mrr, "coverage@5": cov}


def _summary(hit_all):
    crit = {
        "all": _stats(3, hit_all, 0.5, 0.4),
        "qtype": {"original": _stats(2, 1.0, 0.75, 0.5), "variant": _stats(1, 0.0, 0.0, 0.0)},
        "variant_style": {"alias": _stats(1, 0.0, 0.0, 0.0)},
        "gold_type": {"policy": _stats(3, hit_all, 0.5, 0.4)},
        "core30": _stats(2, 0.5, 0.25, 0.3),
    }
    return {"n_scored": 3, "n_no_answer": 1, "wide": crit, "strict": crit}


def _pq(qid, wide_hit, strict_hit):
    return {
        "qid": qid,
        "wide": {"hit": wide_hit, "mrr": 0, "coverage": 0, "first_rank": None},
        "strict": {"hit": strict_hit, "mrr": 0, "coverage": 0, "first_rank": None},
    }


def _write(path: Path, hits, *, sha="abc", p50=1.0):
    per_q = [_pq(q, w, s) for q, w, s in hits]
    per_q.append({"qid": "Q099", "wide": None, "strict": None})  # no_answer
    data = {
        "config": {"dataset_sha256": sha},
        "summary": _summary(round(sum(w for _, w, _ in hits) / len(hits), 4)),
        "per_question": per_q,
        "latency": {"n": 4, "p50_ms": p50, "p95_ms": p50 * 2, "max_ms": p50 * 3},
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def make_pair(tmp_path, sha_b="abc"):
    a = _write(tmp_path / "search_vec.json", [("Q001", 1, 1), ("Q002", 1, 0), ("Q003", 0, 0)])
    b = _write(
        tmp_path / "search_bm.json",
        [("Q001", 1, 0), ("Q002", 0, 1), ("Q003", 0, 0)],
        sha=sha_b,
        p50=0.5,
    )
    return a, b


def test_diff_qids():
    d = diff_qids({"Q1": 1, "Q2": 0, "Q3": 0, "Q4": 1}, {"Q1": 0, "Q2": 1, "Q3": 0, "Q4": 1})
    assert d == {"a_only": ["Q1"], "b_only": ["Q2"], "both_fail": ["Q3"]}


def test_hit_map_skips_no_answer(tmp_path):
    a, _ = make_pair(tmp_path)
    m = hit_map(json.loads(a.read_text(encoding="utf-8")), "wide")
    assert m == {"Q001": 1, "Q002": 1, "Q003": 0}


def test_render_tables_and_diffs(tmp_path):
    a, b = make_pair(tmp_path)
    out = render([a, b])

    assert "| slice | n | hit@5 vec | hit@5 bm | mrr@5 vec | mrr@5 bm |" in out
    assert "| all | 3 | 0.6667 | 0.3333 |" in out
    for row in ("qtype=original", "qtype=variant", "variant_style=alias", "gold_type=policy"):
        assert f"| {row} |" in out
    assert "| core30 | 2 |" in out
    assert out.count("## 넓은 기준 (wide)") == 1 and out.count("## 엄격 기준 (strict)") == 1

    assert "| vec | 4 | 1.0000 | 2.0000 |" in out
    assert "| bm | 4 | 0.5000 | 1.0000 |" in out

    wide = out.split("### 넓은 기준: A=vec vs B=bm")[1].split("###")[0]
    assert "- A만 (1): Q002" in wide
    assert "- B만 (0): -" in wide
    assert "- 둘 다 실패 (1): Q003" in wide
    strict = out.split("### 엄격 기준: A=vec vs B=bm")[1]
    assert "- A만 (1): Q001" in strict
    assert "- B만 (1): Q002" in strict
    assert "- 둘 다 실패 (1): Q003" in strict
    assert "경고" not in out


def test_warns_on_dataset_mismatch(tmp_path):
    a, b = make_pair(tmp_path, sha_b="zzz")
    assert "> 경고: dataset_sha256이 서로 다름" in render([a, b])


def test_main_writes_out(tmp_path, capsys):
    a, b = make_pair(tmp_path)
    out = tmp_path / "cmp.md"
    assert main([str(a), str(b), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == capsys.readouterr().out


def test_main_requires_two_files(tmp_path):
    a, _ = make_pair(tmp_path)
    assert main([str(a)]) == 2


def test_reads_existing_result_without_extra_next_to_one_with_extra(tmp_path):
    old = Path("eval/results/search_baseline_vector_te3l.json")  # extra 도입 전 실제 결과 파일
    data = json.loads(old.read_text(encoding="utf-8"))
    assert all("extra" not in h for q in data["per_question"] for h in q["hits"])
    for q in data["per_question"]:
        for h in q["hits"]:
            h["extra"] = {"vector_rank": h["rank"], "bm25_rank": None}
    new = tmp_path / "search_with_extra.json"
    new.write_text(json.dumps(data), encoding="utf-8")

    out = render([old, new])
    assert "hit@5 baseline_vector_te3l | hit@5 with_extra" in out
    assert "경고" not in out
    assert "- A만 (0): -" in out and "- B만 (0): -" in out
