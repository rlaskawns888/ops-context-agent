"""마스킹 버전 비교표 테스트."""

import json

import pytest

import compare_masking
from compare_masking import compare, find_result, render


def _result(rec: tuple[int, int], prec: tuple[int, int]) -> dict:
    def block(ok: int, total: int) -> dict:
        b = {"value": round(ok / total, 4) if total else None, "ok": ok, "total": total}
        return {t: b for t in compare_masking.ROWS}

    return {"recall": block(*rec), "precision": block(*prec)}


def test_compare_rows_and_delta():
    rows = compare(_result((1, 2), (1, 1)), _result((2, 2), (0, 0)))
    assert len(rows) == 2 * len(compare_masking.ROWS)
    rec_all = rows[0]
    assert rec_all == {
        "metric": "recall",
        "type": "all",
        "base": "0.5000 (1/2)",
        "new": "1.0000 (2/2)",
        "delta": "+0.5000",
    }
    prec_all = next(r for r in rows if r["metric"] == "precision" and r["type"] == "all")
    assert prec_all["new"] == "- (0/0)" and prec_all["delta"] == "-"
    table = render("stress", "v1", "v2", rows)
    assert table.startswith("### stress") and "| recall | all | 0.5000 (1/2) |" in table


def test_find_result_falls_back_to_legacy_corpus_name(tmp_path):
    (tmp_path / "masking_v1.json").write_text("{}", encoding="utf-8")
    assert find_result(tmp_path, "v1", "corpus").name == "masking_v1.json"
    with pytest.raises(FileNotFoundError):
        find_result(tmp_path, "v1", "stress")


def test_main_prints_table(tmp_path, capsys):
    for v, rec in (("v1", (1, 2)), ("v2", (2, 2))):
        path = tmp_path / f"masking_{v}_holdout.json"
        path.write_text(json.dumps(_result(rec, (1, 1))), encoding="utf-8")
    argv = ["--datasets", "holdout", "--results", str(tmp_path)]
    assert compare_masking.main(argv) == 0
    assert "| recall | all | 0.5000 (1/2) | 1.0000 (2/2) | +0.5000 |" in capsys.readouterr().out
