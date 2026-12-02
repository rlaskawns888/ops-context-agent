"""export_fp_review: 샘플+전수 선택, 행 변환, 근거 발췌, gold_has_type, CSV 쓰기·덮어쓰기 방지."""

import csv
import json

import pytest

from export_fp_review import (
    COLUMNS,
    build_rows,
    excerpt,
    find_loose,
    main,
    relation_type,
    select_items,
)

GOLDS = {
    "K1": {
        "id": "K1",
        "entities": [{"type": "System", "canonical_name": "메일"}],
        "relations": [{"relation_type": "OCCURS_IN"}],
        "policies": [],
    }
}
DOC_GOLD = {"D1": ["K1"]}
CHUNKS = {
    "D1": [
        ("D1#0", "앞부분 문장입니다. " * 3),
        ("D1#1", "가" * 300 + "메일 외부발송 권한을 확인합니다." + "나" * 300),
    ]
}


def test_relation_type_parsed_from_key():
    assert relation_type("(Permission)?메일외부발송 -ON-> (System)메일") == "ON"
    assert relation_type("이상한 값") == ""


def test_excerpt_is_200_chars_around_evidence_with_chunk_id():
    ev = "메일 외부발송 권한을 확인합니다."
    out = excerpt(ev, CHUNKS["D1"])
    assert out == f"[D1#1] {'가' * 200}{ev}{'나' * 200}"


def test_excerpt_falls_back_to_loose_match_then_not_found():
    text = "가" * 10 + "메일  외부발송, 권한" + "나" * 10
    assert find_loose(text, "메일 외부발송 권한") == (10, 10 + len("메일  외부발송, 권한"))
    assert (
        excerpt("메일외부발송권한", [("C#0", text)], radius=3)
        == "[C#0] 가가가메일  외부발송, 권한나나나"
    )
    assert excerpt("없는 문장", [("C#0", "abc")]).startswith("[근거 미발견] [C#0] abc")
    assert excerpt("x", []) == "[근거 미발견] (청크 없음)"


def test_build_rows_kinds_types_and_gold_has_type():
    samples = [
        {
            "doc_id": "D1",
            "kind": "entities",
            "type": "System",
            "name": "메일",
            "evidence": "앞부분",
        },
        {"doc_id": "D1", "kind": "entities", "type": "Team", "name": "IT팀", "evidence": "앞부분"},
        {
            "doc_id": "D1",
            "kind": "relations",
            "relation": "(Permission)?메일외부발송 -ON-> (System)메일",
            "evidence": "메일 외부발송 권한을 확인합니다.",
        },
        {
            "doc_id": "D1",
            "kind": "policies",
            "policy": ["외주", "?GOVERNS없음:정책", "DENY"],
            "valid_from": "2026-01-01",
            "evidence": "앞부분",
        },
    ]
    items = [(x, "census" if x["kind"] == "policies" else "sample") for x in samples]
    rows = build_rows(items, CHUNKS, DOC_GOLD, GOLDS)
    assert [r["sampling"] for r in rows] == ["sample", "sample", "sample", "census"]
    assert [(r["id"], r["kind"], r["type"], r["gold_has_type"]) for r in rows] == [
        (1, "entity", "System", "Y"),
        (2, "entity", "Team", "N"),
        (3, "relation", "ON", "N"),
        (4, "policy", "Policy", "N"),
    ]
    assert rows[3]["prediction"] == "외주 | ?GOVERNS없음:정책 | DENY (valid_from=2026-01-01)"
    assert rows[2]["chunk_excerpt"].startswith("[D1#1] ")
    assert all(r["verdict"] == "" and r["note"] == "" for r in rows)


def test_entity_prefers_its_own_chunk_ids():
    chunks = {"D1": [("D1#0", "공통 문장 A"), ("D1#1", "공통 문장 B")]}
    s = {"doc_id": "D1", "kind": "entities", "type": "System", "name": "x", "evidence": "공통 문장"}
    s["chunk_ids"] = ["D1#1"]
    row = build_rows([(s, "sample")], chunks, DOC_GOLD, GOLDS)[0]
    assert row["chunk_excerpt"].startswith("[D1#1]")


def pol_fp(policy, evidence="근거"):
    return {"policy": policy, "valid_from": None, "evidence": evidence}


def test_select_items_replaces_sampled_policies_with_census_without_duplicates():
    shared = pol_fp(["외주", "운영db read", "DENY"])
    samples = [
        {"doc_id": "D2", "kind": "relations", "relation": "r", "evidence": "e"},
        {"doc_id": "D2", "kind": "policies", **shared},  # 전수에도 있음 → 중복 제거
        {"doc_id": "D1", "kind": "entities", "type": "System", "name": "x", "evidence": "e"},
    ]
    report = {
        "per_doc": [
            {
                "doc_id": "D1",
                "fp": {"entities": [{}], "relations": [], "policies": [pol_fp(["a"])]},
            },
            {"doc_id": "D2", "fp": {"entities": [], "relations": [{}], "policies": [shared]}},
        ]
    }
    items = select_items(samples, report)
    got = [(x["kind"], x["doc_id"], how) for x, how in items]
    assert got == [
        ("entities", "D1", "sample"),
        ("relations", "D2", "sample"),
        ("policies", "D1", "census"),
        ("policies", "D2", "census"),
    ]
    assert items[3][0]["policy"] == ["외주", "운영db read", "DENY"]


def test_main_writes_csv_and_refuses_overwrite(tmp_path):
    samples = tmp_path / "s.json"
    samples.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "doc_id": "D1",
                        "kind": "entities",
                        "type": "System",
                        "name": "메일",
                        "evidence": "앞부분",
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text(
        json.dumps(
            {"chunk_id": "D1#0", "doc_id": "D1", "seq": 0, "text": "앞부분 문장"},
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps(
            {
                "per_doc": [
                    {
                        "doc_id": "D1",
                        "fp": {
                            "entities": [],
                            "relations": [],
                            "policies": [pol_fp(["외주", "p", "DENY"], "앞부분")],
                        },
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    doc_gold = tmp_path / "doc_gold.jsonl"
    doc_gold.write_text(json.dumps({"doc_id": "D1", "gold_ids": ["K1"]}) + "\n", encoding="utf-8")
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    (gold_dir / "K1.yaml").write_text(
        "id: K1\nentities:\n- type: System\n  canonical_name: 메일\nrelations: []\npolicies: []\n",
        encoding="utf-8",
    )
    out = tmp_path / "review.csv"
    args = ["--samples", str(samples), "--report", str(report), "--chunks", str(chunks)]
    args += ["--doc-gold", str(doc_gold)]
    args += ["--gold-dir", str(gold_dir), "--out", str(out)]
    main(args)

    assert out.read_bytes().startswith(b"\xef\xbb\xbf")  # 엑셀용 BOM
    with out.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0].keys()) == COLUMNS
    assert [(r["kind"], r["sampling"]) for r in rows] == [
        ("entity", "sample"),
        ("policy", "census"),
    ]
    assert rows[0]["gold_has_type"] == "Y"

    with pytest.raises(SystemExit):
        main(args)
