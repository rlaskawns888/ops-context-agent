"""make_extract_scope: gold 원문 doc_id만, 정답 내용 없이 저장하는지."""

import json

from make_extract_scope import gold_doc_ids, main


def test_selects_only_docs_with_gold_ids_and_writes_ids_only(tmp_path):
    doc_gold = tmp_path / "doc_gold.jsonl"
    rows = [
        {"doc_id": "SL-0002", "gold_ids": ["K001"], "related_gold_ids": []},
        {"doc_id": "TK-0009", "gold_ids": [], "related_gold_ids": ["K001"]},
        {"doc_id": "GD-001", "gold_ids": ["K002", "K003"], "related_gold_ids": []},
        {"doc_id": "SL-0100", "gold_ids": [], "related_gold_ids": []},
    ]
    doc_gold.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = tmp_path / "out" / "scope.txt"

    assert gold_doc_ids(doc_gold) == ["GD-001", "SL-0002"]
    main(["--doc-gold", str(doc_gold), "--out", str(out)])

    text = out.read_text(encoding="utf-8")
    assert text == "GD-001\nSL-0002\n"
    assert "K0" not in text
