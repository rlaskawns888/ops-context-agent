"""trace_doc.py: 단계별 문서 추적 출력 (읽기 전용)."""

import importlib.util
import json
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "trace_doc.py"
_spec = importlib.util.spec_from_file_location("trace_doc", _SCRIPT)
td = importlib.util.module_from_spec(_spec)
sys.modules["trace_doc"] = td
_spec.loader.exec_module(td)

DOC = "SL-0001"
LONG = "가" * 500


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")


def _raw(text: str) -> dict:
    return {
        "doc_id": DOC,
        "source_type": "slack",
        "created_at": "2026-06-03T09:12:00",
        "title": "VPN 문의",
        "author_user_ids": ["U0001"],
        "channel": "#it",
        "messages": [
            {"slack_user_id": "S1", "ts": "t0", "text": "VPN 접속 시 E-102 오류"},
            {"slack_user_id": "S2", "ts": "t1", "text": text},
        ],
    }


def _doc(raw: dict, doc_id: str = DOC) -> dict:
    return {
        "doc_id": doc_id,
        "source_type": "slack",
        "created_at": "2026-06-03",
        "title": "VPN 문의",
        "raw": {**raw, "doc_id": doc_id},
    }


def _fixture(root: Path) -> Path:
    out = root / "ingest_out"
    _write(
        out / "01_load" / "documents.jsonl",
        [_doc(_raw("PC명 PC-1234 " + LONG)), _doc(_raw("other"), "SL-0002")],
    )
    _write(out / "02_mask" / "documents.jsonl", [_doc(_raw("PC명 [PC] " + LONG))])
    _write(
        out / "02_mask" / "mask_log.jsonl",
        [{"doc_id": DOC, "field_path": "messages[1].text", "pii_type": "pc_name"}],
    )
    _write(
        out / "03_chunk" / "chunks.jsonl",
        [
            {"chunk_id": f"{DOC}#1", "doc_id": DOC, "seq": 1, "section": "B", "text": "두번째"},
            {"chunk_id": f"{DOC}#0", "doc_id": DOC, "seq": 0, "section": None, "text": LONG},
            {"chunk_id": "SL-0002#0", "doc_id": "SL-0002", "seq": 0, "text": "남의 청크"},
        ],
    )
    result = {
        "entities": [
            {
                "type": "System",
                "canonical_name": "사내 VPN",
                "aliases": ["원격접속"],
                "evidence": "VPN 접속",
                "description": None,
            },
            {
                "type": "Error",
                "canonical_name": "E-102",
                "aliases": [],
                "evidence": "E-102 오류",
                "code": "E-102",
            },
        ],
        "relations": [
            {
                "source_type": "Error",
                "source_name": "E-102",
                "relation_type": "OCCURS_IN",
                "target_type": "System",
                "target_name": "사내 VPN",
                "evidence": "E-102 오류",
            },
        ],
        "policies": [
            {
                "name": "외주 VPN 금지 (이전)",
                "subject_group": "외주",
                "system_name": "VPN",
                "level": "READ",
                "effect": "DENY",
                "conditions": "야간",
                "evidence": "금지",
            },
        ],
    }
    dropped = [
        {
            "kind": "entity",
            "index": 2,
            "reason": "evidence_not_in_chunk",
            "detail": "x",
            "item": {"canonical_name": "탈락 엔티티"},
        }
    ]
    _write(
        out / "05_extract" / "extractions.jsonl",
        [{"chunk_id": f"{DOC}#0", "doc_id": DOC, "result": result, "dropped": dropped}],
    )
    _write(
        out / "06_normalize" / "entities.jsonl",
        [
            {
                "type": "System",
                "canonical_name": "VPN",
                "occurrences": [
                    {"doc_id": DOC, "name": "사내 VPN"},
                    {"doc_id": "SL-0002", "name": "VPN"},
                ],
            },
            {
                "type": "System",
                "canonical_name": "메일",
                "occurrences": [{"doc_id": "SL-0002", "name": "메일"}],
            },
        ],
    )
    _write(
        out / "06_normalize" / "policies_merged.jsonl",
        [
            {
                "policy_id": "p1",
                "canonical_name": "<외주> <VPN> 금지",
                "user_group": "외주",
                "system_name": "VPN",
                "permission": "VPN",
                "effect": "DENY",
                "occurrences": [
                    {"doc_id": DOC, "chunk_id": f"{DOC}#0", "name": "외주 VPN 금지 (이전)"},
                    {"doc_id": "TK-0001", "chunk_id": "TK-0001#0", "name": "외주 VPN 금지"},
                ],
            }
        ],
    )
    return out


def _snapshot(root: Path) -> dict[str, bytes]:
    return {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_trace_shows_each_stage_in_order(tmp_path):
    out = _fixture(tmp_path)
    lines, found = td.trace(DOC, out, max_chars=50)
    text = "\n".join(lines)
    assert found
    order = ["01_load", "02_mask", "03_chunk", "05_extract", "06_normalize"]
    positions = [text.index(f"■ {s}") for s in order]
    assert positions == sorted(positions)
    # 원문 / 마스킹
    assert "PC-1234" in text and "messages[1].text [pc_name]: PC명 [PC]" in text
    assert "탐지 PII: pc_name 1건" in text
    # 청크: seq 순서, 다른 문서 청크 제외
    assert text.index(f"[{DOC}#0]") < text.index(f"[{DOC}#1]")
    assert "남의 청크" not in text
    # 추출: 엔티티·관계·정책·근거·탈락
    assert "[Error] E-102" in text and "(별칭: 원격접속)" in text
    assert "-[OCCURS_IN]->" in text
    assert "외주 / VPN / READ → DENY | 조건: 야간" in text
    assert "근거: E-102 오류" in text
    assert "탈락 엔티티 → evidence_not_in_chunk" in text
    # 병합 후 이름
    assert "[System] VPN ← 사내 VPN" in text and "메일" not in text
    assert "<외주> <VPN> 금지" in text and "← 외주 VPN 금지 (이전)" in text
    assert "함께 병합된 문서: TK-0001" in text


def test_long_text_truncated_and_no_json_dump(tmp_path):
    out = _fixture(tmp_path)
    lines, _ = td.trace(DOC, out, max_chars=50)
    assert all(len(line) < 200 for line in lines)
    assert any("… (+" in line for line in lines)
    assert not any(line.lstrip().startswith("{") for line in lines)


def test_noisy_message_meta_hidden(tmp_path):
    out = _fixture(tmp_path)
    text = "\n".join(td.trace(DOC, out)[0])
    assert "slack_user_id" not in text and ".ts:" not in text


def test_read_only(tmp_path):
    out = _fixture(tmp_path)
    before = _snapshot(tmp_path)
    td.trace(DOC, out)
    assert _snapshot(tmp_path) == before


def test_unknown_doc_and_missing_stage(tmp_path):
    out = _fixture(tmp_path)
    lines, found = td.trace("XX-9999", out)
    assert not found and "문서를 찾을 수 없음" in "\n".join(lines)

    lines, found = td.trace(DOC, out, extract_dir="05_extract_none")
    assert found and "파일 없음" in "\n".join(lines)


def test_main_exit_code(tmp_path, capsys):
    out = _fixture(tmp_path)
    assert td.main([DOC, "--out", str(out)]) == 0
    assert "■ 06_normalize" in capsys.readouterr().out
    assert td.main(["XX-9999", "--out", str(out)]) == 1
