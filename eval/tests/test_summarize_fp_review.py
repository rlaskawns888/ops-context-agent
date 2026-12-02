"""summarize_fp_review: verdict·sampling 검증, kind별 집계, 보정 정밀도(partial=오답), 전수."""

import csv
import json

import pytest

from summarize_fp_review import ReviewIncomplete, format_table, main, summarize

REPORT = {
    "entities": {"overall": {"tp": 80, "fp": 20}},
    "relations": {"overall": {"tp": 60, "fp": 40}},
    "policies": {"tp": 10, "fp": 3},
}


def rows(*triples):
    """(kind, verdict[, sampling]). sampling 기본: policy는 census, 나머지는 sample."""
    out = []
    for i, t in enumerate(triples, start=1):
        kind, verdict = t[0], t[1]
        sampling = t[2] if len(t) > 2 else ("census" if kind == "policy" else "sample")
        out.append({"id": str(i), "kind": kind, "verdict": verdict, "sampling": sampling})
    return out


POLICY_CENSUS = [("policy", "correct"), ("policy", "partial"), ("policy", "Wrong ")]


def test_corrected_precision_sample_estimate_and_census_exact():
    r = rows(
        ("entity", "correct"),
        ("entity", "correct"),
        ("entity", "partial"),
        ("entity", "wrong"),
        ("relation", "correct"),
        ("relation", "wrong"),
        *POLICY_CENSUS,  # 대소문자·공백 무시
    )
    s = summarize(r, REPORT)

    e = s["entity"]
    assert (e["n"], e["sampling"]) == (4, "sample")
    assert e["verdicts"] == {"correct": 2, "partial": 1, "wrong": 1}
    assert e["partial_rate"] == 0.25
    assert e["correct_rate"] == 0.5
    assert e["precision"] == 0.8
    assert e["corrected_precision"] == pytest.approx((80 + 20 * 0.5) / 100)

    assert s["relation"]["corrected_precision"] == pytest.approx((60 + 40 * 0.5) / 100)

    p = s["policy"]
    assert (p["n"], p["sampling"]) == (3, "census")
    # 전수: FP 3개 중 correct 1개(partial은 오답) → (TP + 1) / (TP + FP)
    assert p["corrected_precision"] == pytest.approx((10 + 1) / 13)

    table = format_table(s)
    assert "census" in table and "3/3" in table and "(전수 확정)" in table
    assert "4/20" in table and "(추정)" in table


def test_kind_without_rows_has_no_corrected_value():
    s = summarize(rows(("entity", "correct")), REPORT)
    assert s["policy"]["n"] == 0
    assert s["policy"]["sampling"] is None
    assert s["policy"]["corrected_precision"] is None
    assert "policy" in format_table(s)


@pytest.mark.parametrize(
    "bad, msg",
    [
        (rows(("entity", "correct"), ("entity", "  ")), "빈칸: id 2"),
        (rows(("entity", "maybe")), "verdict 허용값"),
        (rows(("other", "correct")), "알 수 없는 kind"),
        (rows(("entity", "correct", "")), "sampling 허용값"),
        (rows(("entity", "correct", "sample"), ("entity", "wrong", "census")), "섞여"),
        (rows(("policy", "correct")), "census 행 수 1 != 평가 결과 FP 3"),
    ],
)
def test_invalid_review_stops(bad, msg):
    with pytest.raises(ReviewIncomplete, match=msg):
        summarize(bad, REPORT)


def test_main_reads_bom_csv_and_exits_on_blank(tmp_path, capsys):
    report = tmp_path / "r.json"
    report.write_text(json.dumps(REPORT), encoding="utf-8")
    review = tmp_path / "review.csv"

    def write(verdict):
        with review.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "kind", "sampling", "verdict", "note"])
            w.writeheader()
            w.writerow(
                {"id": "1", "kind": "entity", "sampling": "sample", "verdict": verdict, "note": ""}
            )

    write("correct")
    main(["--review", str(review), "--report", str(report)])
    assert "verdict 합계: correct 1, partial 0, wrong 0" in capsys.readouterr().out

    write("")
    with pytest.raises(SystemExit, match="중단: verdict 빈칸"):
        main(["--review", str(review), "--report", str(report)])
