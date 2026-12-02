import copy
import json
from datetime import date
from pathlib import Path

import pytest

from ingest.config import IngestSettings
from ingest.loader import DuplicateDocIdError, load_raw
from ingest.models import content_hash
from ingest.run import STEPS, main, run_step

SAMPLES = {
    "slack": {
        "doc_id": "SL-0001",
        "source_type": "slack",
        "created_at": "2026-06-03T09:12:00",
        "title": "VPN E-102 오류 안내",
        "author_user_ids": ["U0109", "U0076"],
        "channel": "#it-helpdesk",
        "messages": [
            {"slack_user_id": "SI04B7P47", "ts": "2026-06-03T09:12:00", "text": "VPN 안 돼요"},
            {"slack_user_id": "SI0AAAAAA", "ts": "2026-06-03T09:15:00", "text": "재설치 해보세요"},
        ],
    },
    "ticket": {
        "doc_id": "TK-0001",
        "source_type": "ticket",
        "created_at": "2025-12-09T09:50:00",
        "title": "VPN 접속 시 E-102 오류",
        "author_user_ids": ["U0154", "U0076"],
        "ticket_no": "SR-20251209-0001",
        "category": "네트워크",
        "status": "RESOLVED",
        "requester_user_id": "U0154",
        "assignee_user_id": "U0076",
        "resolved_at": "2025-12-09T10:15:00",
        "description": "VPN 접속 오류",
        "comments": [{"user_id": "U0076", "created_at": "2025-12-09T09:58:00", "text": "확인"}],
        "resolution": "클라이언트 재설치",
    },
    "guide": {
        "doc_id": "GD-001",
        "source_type": "guide",
        "created_at": "2026-01-13T09:30:00",
        "title": "AD 계정 잠금 해제 안내",
        "author_user_ids": ["U0118"],
        "version": "1.0",
        "updated_at": "2026-01-13",
        "body": "## 개요\nAD 계정 안내\n\n## 문의\n인프라운영팀",
    },
    "minutes": {
        "doc_id": "MN-001",
        "source_type": "minutes",
        "created_at": "2025-09-12T13:50:00",
        "title": "해외 VPN 접속 회의록",
        "author_user_ids": ["U0084"],
        "meeting_date": "2025-09-12",
        "attendees": ["U0084", "U0130"],
        "agenda": ["해외 VPN 접속 범위"],
        "discussion": "권현정: 정규직에 적용됩니다.",
        "decisions": ["해외 접속 정의 확정"],
        "action_items": [{"owner_user_id": "U0130", "task": "안내 메시지 수정", "due_date": None}],
    },
}
EXPECTED_DATES = {
    "slack": date(2026, 6, 3),
    "ticket": date(2025, 12, 9),
    "guide": date(2026, 1, 13),
    "minutes": date(2025, 9, 12),
}


def _write_raw(raw_dir: Path, records: dict[str, list]) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for source in SAMPLES:
        lines = [
            r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)
            for r in records.get(source, [])
        ]
        (raw_dir / f"{source}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return raw_dir


def _valid_records() -> dict[str, list]:
    return {s: [copy.deepcopy(r)] for s, r in SAMPLES.items()}


def test_each_source_converts_with_raw_preserved(tmp_path):
    result = load_raw(_write_raw(tmp_path / "raw", _valid_records()))

    assert result.rejected == []
    assert result.counts_by_source() == {"slack": 1, "ticket": 1, "guide": 1, "minutes": 1}
    by_source = {d.source_type: d for d in result.documents}
    for source, sample in SAMPLES.items():
        doc = by_source[source]
        assert doc.doc_id == sample["doc_id"]
        assert doc.created_at == EXPECTED_DATES[source]
        assert doc.title == sample["title"]
        assert doc.raw == sample  # 문자열 날짜 포함 원본 그대로
        assert doc.content_hash == content_hash(sample)
    # field_path 접근 가능해야 함 (마스킹 단계 전제)
    assert by_source["slack"].raw["messages"][1]["text"] == "재설치 해보세요"
    assert by_source["ticket"].raw["comments"][0]["text"] == "확인"


def test_content_hash_is_key_order_independent():
    sample = SAMPLES["guide"]
    reordered = dict(reversed(list(sample.items())))
    assert content_hash(sample) == content_hash(reordered)
    assert content_hash(sample) != content_hash({**sample, "body": "다름"})


def test_invalid_records_are_rejected_not_fatal(tmp_path):
    records = _valid_records()
    missing_messages = {k: v for k, v in SAMPLES["slack"].items() if k != "messages"}
    missing_messages["doc_id"] = "SL-0002"
    wrong_source = {**SAMPLES["slack"], "doc_id": "SL-0003", "source_type": "ticket"}
    bad_date = {**SAMPLES["guide"], "doc_id": "GD-002", "created_at": "어제"}
    records["slack"] += [missing_messages, wrong_source, "{not json"]
    records["guide"].append(bad_date)

    result = load_raw(_write_raw(tmp_path / "raw", records))

    assert result.counts_by_source() == {"slack": 1, "ticket": 1, "guide": 1, "minutes": 1}
    reasons = {(r.source_type, r.line_no): r for r in result.rejected}
    assert len(reasons) == 4
    assert "messages" in reasons[("slack", 2)].reason
    assert reasons[("slack", 2)].doc_id == "SL-0002"
    assert "source_type mismatch" in reasons[("slack", 3)].reason
    assert reasons[("slack", 4)].reason.startswith("json:")
    assert reasons[("slack", 4)].record == "{not json"
    assert "created_at" in reasons[("guide", 2)].reason


def test_duplicate_doc_id_raises(tmp_path):
    records = _valid_records()
    records["ticket"].append(copy.deepcopy(SAMPLES["ticket"]))
    with pytest.raises(DuplicateDocIdError, match="TK-0001"):
        load_raw(_write_raw(tmp_path / "raw", records))


def test_missing_source_file_raises(tmp_path):
    raw_dir = _write_raw(tmp_path / "raw", _valid_records())
    (raw_dir / "minutes.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="minutes"):
        load_raw(raw_dir)


def test_load_step_writes_documents_and_rejected(tmp_path):
    records = _valid_records()
    records["minutes"].append("{broken")
    settings = IngestSettings(
        raw_dir=_write_raw(tmp_path / "raw", records), out_dir=tmp_path / "out"
    )

    summary = run_step("load", settings)

    assert summary["total"] == 4 and summary["rejected"] == 1
    assert summary["by_source"]["minutes"] == 1
    assert "elapsed_seconds" in summary
    out = tmp_path / "out" / "01_load"
    docs = [json.loads(line) for line in (out / "documents.jsonl").read_text("utf-8").splitlines()]
    assert {d["doc_id"] for d in docs} == {s["doc_id"] for s in SAMPLES.values()}
    assert docs[0]["created_at"] == "2026-06-03"
    rejected = (out / "_rejected.jsonl").read_text("utf-8").splitlines()
    assert len(rejected) == 1 and json.loads(rejected[0])["source_type"] == "minutes"


def test_cli_step_registry():
    assert "load" in STEPS
    with pytest.raises(SystemExit):
        main(["--step", "nope"])
