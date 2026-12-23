"""그래프 후보 측정 테스트 (Neo4j·DB·API 없음: 가짜 검색기·드라이버)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import measure_graph_candidates as mod
import pytest

from agent_api.search.entity_link import LinkedEntities
from agent_api.search.graph_search import GraphCandidates
from retriever import Hit


def row(qid: str, question: str = "q", **kw: Any) -> dict[str, Any]:
    return {
        "qid": qid,
        "question": question,
        "qtype": "base",
        "variant_style": None,
        "gold_type": "tacit_fix",
        "answer_doc_ids": ["A", "B", "W"],
        "answer_doc_ids_strict": ["A", "B"],
    } | kw


def cand(mode: str = "error", **hops: set[str]) -> GraphCandidates:
    return GraphCandidates(
        mode=mode,  # type: ignore[arg-type]
        errors=["err"] if mode == "error" else [],
        hop_systems={1: ["VPN"], 2: ["MFA"]},
        hops={int(k[1:]): frozenset(v) for k, v in hops.items()},
    )


def make_hits(*doc_ids: str) -> list[Hit]:
    return [Hit(f"{d}#{i}", d, 1.0 / i, i) for i, d in enumerate(doc_ids, 1)]


def linked(codes: list[str] | None = None, systems: list[str] | None = None) -> LinkedEntities:
    return LinkedEntities(error_codes=codes or [], systems=systems or [])


# -- 문항 기록 ---------------------------------------------------------------


def test_question_record_hops_and_new_strict() -> None:
    rec = mod.question_record(
        row("Q1"),
        linked(["E-101"]),
        cand(h0={"X"}, h1={"A", "W"}, h2={"B"}),
        hybrid_docs={"A", "Y"},
        hybrid_first_strict_rank=3,
    )

    assert rec["hops"]["0"] == {
        "n_docs": 1,
        "n_docs_upto": 1,
        "strict_docs": [],
        "wide_docs": [],
        "strict_docs_upto": [],
        "wide_docs_upto": [],
    }
    assert rec["hops"]["1"]["strict_docs"] == ["A"]
    assert rec["hops"]["1"]["wide_docs"] == ["A", "W"]
    assert rec["hops"]["2"]["n_docs_upto"] == 4
    assert rec["hops"]["2"]["strict_docs_upto"] == ["A", "B"]
    assert rec["graph_strict_docs"] == ["A", "B"]
    assert rec["hybrid40"] == {
        "n_docs": 2,
        "first_strict_rank": 3,
        "strict_docs": ["A"],
        "wide_docs": ["A"],
    }
    assert rec["new_strict_docs"] == ["B"]  # A는 하이브리드에도 있었다
    assert rec["union_strict_docs"] == ["A", "B"]
    assert rec["graph"]["hops_docs"] == {"0": ["X"], "1": ["A", "W"], "2": ["B"]}
    assert rec["link"]["linked"] is True


def test_question_record_no_link() -> None:
    rec = mod.question_record(row("Q1"), linked(), cand("none"), set(), None)

    assert rec["link"]["linked"] is False
    assert rec["graph_strict_docs"] == [] and rec["new_strict_docs"] == []
    assert all(rec["hops"][h]["n_docs"] == 0 for h in ("0", "1", "2"))


# -- 집계 -------------------------------------------------------------------


def _records() -> list[dict[str, Any]]:
    return [
        # 그래프 hop1에서 엄격 정답, 하이브리드에는 없음 → 새로 가져옴
        mod.question_record(
            row("Q1"), linked(["E-101"]), cand(h0={"X"}, h1={"A"}, h2=set()), {"Y"}, None
        ),
        # 하이브리드에만 엄격 정답
        mod.question_record(
            row("Q2", gold_type="policy", qtype="variant"),
            linked(systems=["VPN"]),
            cand("system", h0=set(), h1={"X", "Z"}, h2={"W"}),
            {"B"},
            2,
        ),
        # 링크 없음
        mod.question_record(row("Q3", gold_type="policy"), linked(), cand("none"), set(), None),
    ]


def test_summarize_link_and_ceilings() -> None:
    no_answer = [
        mod.no_answer_record(row("N1", qtype="no_answer"), linked(systems=["VPN"])),
        mod.no_answer_record(row("N2", qtype="no_answer"), linked()),
    ]
    s = mod.summarize(_records(), no_answer)

    assert s["link"]["all"] == {"count": 2, "n": 3, "rate": 0.6667}
    assert s["link"]["graph_mode"] == {"error": 1, "system": 1, "none": 1}
    assert s["link"]["gold_type"]["policy"] == {"count": 1, "n": 2, "rate": 0.5}
    assert s["no_answer"] == {"n": 2, "mislinked": 1, "mislinked_qids": ["N1"]}

    c = s["ceiling"]["all"]["strict"]
    assert c["hop"]["1"]["count"] == 1
    assert c["hop_upto"]["0"]["count"] == 0
    assert c["hop_upto"]["2"]["count"] == 1
    assert c["graph"]["count"] == 1
    assert c["hybrid40"]["count"] == 1
    assert c["union"] == {"count": 2, "n": 3, "rate": 0.6667}
    assert s["ceiling"]["all"]["wide"]["hop"]["2"]["count"] == 1  # Q2의 W
    assert s["ceiling"]["qtype"]["variant"]["n"] == 1

    assert s["new_strict"] == [
        {
            "qid": "Q1",
            "gold_type": "tacit_fix",
            "new_strict_docs": ["A"],
            "hybrid40_had_strict": False,
            "first_hop": 1,
        }
    ]


def test_doc_count_distribution_only_graph_queried_questions() -> None:
    s = mod.summarize(_records(), [])
    dc = s["doc_count"]

    assert dc["n_questions"] == 2  # 링크 없는 Q3 제외
    assert dc["hop"]["1"] == {"n": 2, "min": 1, "median": 1.5, "p95": 2, "max": 2}
    assert dc["hop_upto"]["2"]["max"] == 3


def test_distribution_empty() -> None:
    assert mod.distribution([]) == {"n": 0, "min": None, "median": None, "p95": None, "max": None}


# -- 특별 확인 ---------------------------------------------------------------


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


def _ingest_out(tmp_path: Path) -> Path:
    out = tmp_path / "ingest_out"
    _write_jsonl(
        out / "01_load" / "documents.jsonl",
        [
            {"doc_id": "GD-007", "title": "x", "raw": {"body": "E-101"}},
            {
                "doc_id": "GD-008",
                "title": "VPN 인증서",
                "raw": {"sections": [{"text": "e101 발생"}]},
            },
        ],
    )
    _write_jsonl(
        out / "03_chunk" / "chunks.jsonl",
        [
            {"doc_id": "GD-008", "chunk_id": "GD-008#1", "seq": 1, "text": "E-101 재발급"},
            {"doc_id": "GD-008", "chunk_id": "GD-008#0", "seq": 0, "text": "개요"},
        ],
    )
    return out


def test_doc_text_check_literal_and_normalized(tmp_path: Path) -> None:
    r = mod.doc_text_check(_ingest_out(tmp_path), "GD-008", "E-101")

    assert r["found_in_load"] and r["title"] == "VPN 인증서"
    assert r["raw_literal"] is False  # 원문은 e101
    assert r["raw_codes"] == ["E-101"]
    assert r["chunks"] == [
        {"chunk_id": "GD-008#0", "literal": False, "codes": []},
        {"chunk_id": "GD-008#1", "literal": True, "codes": ["E-101"]},
    ]


def test_doc_text_check_missing_files(tmp_path: Path) -> None:
    r = mod.doc_text_check(tmp_path, "GD-008", "E-101")
    assert r["found_in_load"] is False and r["chunks"] == []


class FakeDriver:
    def __init__(self, table: dict[str, list[dict[str, Any]]]) -> None:
        self.table = table
        self.calls: list[str] = []

    def execute_query(self, query: str, parameters: Any = None, **kw: Any):
        self.calls.append(query)
        return self.table.get(query, []), None, None


def test_special_checks(tmp_path: Path) -> None:
    rec = mod.question_record(
        row("Q021", answer_doc_ids_strict=["GD-008", "SL-0016"]),
        LinkedEntities(error_codes=["E-101"], systems=["VPN"]),
        cand(h0={"GD-008"}, h1={"GD-008", "SL-0016"}, h2=set()),
        {"SL-0016"},
        7,
    )
    symptom = mod.question_record(
        row("Q064", qtype="variant"), linked(systems=["VPN"]), cand("system"), set(), None
    )
    driver = FakeDriver(
        {
            mod.DOC_EXTRACTED_NODES_QUERY: [
                {"label": "Error", "name": "VPN 인증서 만료", "code": "E-101", "chunk_id": "c"},
                {"label": "Solution", "name": "재발급", "code": None, "chunk_id": "c"},
            ],
            mod.CODE_ERROR_NODES_QUERY: [
                {"error": "VPN 인증서 만료", "origin": "extracted", "sources": ["GD-008"]}
            ],
        }
    )

    sp = mod.special_checks([rec, symptom], [], driver, _ingest_out(tmp_path))

    q = sp["Q021"]
    assert q["code_linked"] is True
    assert q["doc_in_hops"] == [0, 1]
    assert q["hybrid40_first_strict_rank"] == 7
    assert sp["graph_edge_exists"] is True
    assert sp["doc_text"]["chunks"][1]["literal"] is True
    assert sp["symptom"][0]["qid"] == "Q064" and sp["symptom"][0]["graph_mode"] == "system"

    md = mod.render(mod.summarize([rec, symptom], []), sp)
    assert "Q021" in md and "GD-008가 나온 hop: [0, 1]" in md


def test_special_checks_edge_absent(tmp_path: Path) -> None:
    driver = FakeDriver(
        {
            mod.DOC_EXTRACTED_NODES_QUERY: [
                {"label": "Error", "name": "다른 오류", "code": "E-102", "chunk_id": "c"}
            ]
        }
    )
    sp = mod.special_checks([], [], driver, tmp_path)

    assert sp["Q021"] == {"qid": "Q021", "found": False}
    assert sp["graph_edge_exists"] is False
    assert "- 없음" in mod.render(mod.summarize([], []), sp)  # code Error 노드 없음


# -- measure ---------------------------------------------------------------


class FakeSearcher:
    def candidates(self, linked: LinkedEntities) -> GraphCandidates:
        if linked.error_codes:
            return cand(h0={"A"}, h1=set(), h2=set())
        return cand("none")


class FakeLinker:
    def link(self, question: str) -> LinkedEntities:
        return linked(["E-101"]) if "E-101" in question else linked()


def test_measure_splits_no_answer_and_does_not_search_for_it() -> None:
    asked: list[str] = []

    def retrieve(q: str) -> list[Hit]:
        asked.append(q)
        return make_hits("Y", "B")

    rows = [
        row("Q1", "E-101 오류"),
        row("N1", "E-101 휴가", qtype="no_answer", answer_doc_ids=[], answer_doc_ids_strict=[]),
    ]
    records, no_answer = mod.measure(rows, FakeLinker(), FakeSearcher(), retrieve)  # type: ignore[arg-type]

    assert asked == ["E-101 오류"]
    assert [r["qid"] for r in records] == ["Q1"]
    assert records[0]["hybrid40"]["first_strict_rank"] == 2
    assert records[0]["new_strict_docs"] == ["A"]
    assert no_answer == [
        {
            "qid": "N1",
            "qtype": "no_answer",
            "question": "E-101 휴가",
            "link": {
                "error_codes": ["E-101"],
                "systems": [],
                "matched_spans": [],
                "linked": True,
                "short_matches": [],
            },
        }
    ]


# -- CLI ---------------------------------------------------------------------


@pytest.mark.parametrize("ext", ["json", "md"])
def test_main_refuses_existing_output_without_overwrite(tmp_path: Path, ext: str) -> None:
    (tmp_path / f"{mod.OUT_STEM}.{ext}").write_text("x", encoding="utf-8")
    assert mod.main(["--out-dir", str(tmp_path)]) == 1
