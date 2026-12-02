import json
from datetime import date

import pytest

from ingest.chunking import (
    MAX_TOKENS,
    chunk_document,
    count_tokens,
    dedup,
    merge_guide_sections,
    render,
    split_guide_sections,
)
from ingest.config import IngestSettings
from ingest.models import Document, content_hash
from ingest.run import run_step


def _doc(raw: dict) -> Document:
    return Document(
        doc_id=raw["doc_id"],
        source_type=raw["source_type"],
        created_at=date.fromisoformat(raw["created_at"][:10]),
        title=raw["title"],
        raw=raw,
        content_hash=content_hash(raw),
    )


def _slack(doc_id="SL-1", created_at="2026-06-03T09:12:00", texts=None, users=None) -> Document:
    texts = texts or ["VPN이 안 돼요. 연락처는 [PHONE]입니다.", "재부팅해 보세요.", "됐습니다!"]
    users = users or ["SAAA", "SBBB", "SAAA"]
    return _doc(
        {
            "doc_id": doc_id,
            "source_type": "slack",
            "created_at": created_at,
            "title": "VPN 문의",
            "author_user_ids": ["U0001", "U0002"],
            "channel": "#it-helpdesk",
            "messages": [
                {"slack_user_id": u, "ts": created_at, "text": t}
                for u, t in zip(users, texts, strict=True)
            ],
        }
    )


def _ticket(
    doc_id="TK-1", created_at="2025-12-09T09:50:00", description="VPN E-102 오류"
) -> Document:
    return _doc(
        {
            "doc_id": doc_id,
            "source_type": "ticket",
            "created_at": created_at,
            "title": "VPN 오류",
            "author_user_ids": ["U0154", "U0076"],
            "ticket_no": "SR-20251209-0001",
            "category": "장애",
            "status": "RESOLVED",
            "requester_user_id": "U0154",
            "assignee_user_id": "U0076",
            "resolved_at": "2025-12-09T10:15:00",
            "description": description + " 자료는 [EMAIL]로 부탁드려요.",
            "comments": [
                {"user_id": "U0076", "created_at": created_at, "text": "재부팅해 보세요."},
                {"user_id": "U0154", "created_at": created_at, "text": "해결됐습니다."},
            ],
            "resolution": "PC 재부팅 후 정상 접속 확인.",
        }
    )


def _guide(body: str, doc_id="GD-1") -> Document:
    return _doc(
        {
            "doc_id": doc_id,
            "source_type": "guide",
            "created_at": "2025-03-01T00:00:00",
            "title": "AD 계정 잠금 해제 안내",
            "author_user_ids": ["U0010"],
            "version": "1.0",
            "updated_at": "2025-03-01",
            "body": body,
        }
    )


def _minutes() -> Document:
    return _doc(
        {
            "doc_id": "MN-1",
            "source_type": "minutes",
            "created_at": "2025-01-08T12:20:00",
            "title": "운영DB 권한 회의록",
            "author_user_ids": ["U0062", "U0127"],
            "meeting_date": "2025-01-08",
            "attendees": ["U0062", "U0127"],
            "agenda": ["접속 권한 절차 확인"],
            "discussion": "이지아: 권한 신청이 먼저입니다.\n\n박예지: 승인 흐름을 안내했다.",
            "decisions": ["DB운영팀 승인을 받기로 함"],
            "action_items": [
                {"owner_user_id": "U0062", "task": "신청서 작성", "due_date": "2025-01-10"}
            ],
        }
    )


def _section(heading: str, sentences: int) -> str:
    return f"## {heading}\n" + " ".join(
        ["계정 잠금 시 셀프서비스 포털에서 해제합니다."] * sentences
    )


# ---- 렌더링 ----


def test_slack_render_header_speakers_and_no_user_ids():
    [c] = chunk_document(render(_slack()))
    lines = c.text.split("\n")
    assert lines[0] == "[slack | 2026-06-03 | VPN 문의]"
    assert lines[1:] == [
        "사용자1: VPN이 안 돼요. 연락처는 [PHONE]입니다.",
        "사용자2: 재부팅해 보세요.",
        "사용자1: 됐습니다!",
    ]
    for uid in ["SAAA", "SBBB", "U0001", "U0002", "SL-1"]:
        assert uid not in c.text
    assert c.meta["speakers"] == {"사용자1": "SAAA", "사용자2": "SBBB"}
    assert c.meta["author_user_ids"] == ["U0001", "U0002"]
    assert c.section is None and c.chunk_id == "SL-1#0" and c.seq == 0


def test_ticket_render_order_and_no_user_ids():
    [c] = chunk_document(render(_ticket()))
    assert c.text.split("\n\n") == [
        "[ticket | 2025-12-09 | VPN 오류]\n"
        "SR-20251209-0001 | 분류: 장애 | 상태: RESOLVED | 생성일: 2025-12-09 | 해결일: 2025-12-09",
        "요청 내용: VPN E-102 오류 자료는 [EMAIL]로 부탁드려요.",
        "담당자: 재부팅해 보세요.",
        "요청자: 해결됐습니다.",
        "해결: PC 재부팅 후 정상 접속 확인.",
    ]
    for uid in ["U0154", "U0076", "TK-1"]:
        assert uid not in c.text
    assert c.meta["ticket_no"] == "SR-20251209-0001"
    assert c.meta["requester_user_id"] == "U0154"


def test_minutes_render_order_and_no_owner_ids():
    [c] = chunk_document(render(_minutes()))
    assert c.text == (
        "[minutes | 2025-01-08 | 운영DB 권한 회의록]\n"
        "안건:\n- 접속 권한 절차 확인\n\n"
        "논의:\n이지아: 권한 신청이 먼저입니다.\n\n"
        "박예지: 승인 흐름을 안내했다.\n\n"
        "결정사항:\n- DB운영팀 승인을 받기로 함\n\n"
        "액션아이템:\n- 신청서 작성 (기한: 2025-01-10)"
    )
    assert "U0062" not in c.text and "U0127" not in c.text
    assert c.meta["action_owner_user_ids"] == ["U0062"]
    assert c.meta["attendees"] == ["U0062", "U0127"]


def test_guide_header_has_section_heading_and_body_kept():
    body = _section("개요", 20) + "\n\n" + _section("처리 방법", 20)
    chunks = chunk_document(render(_guide(body)))
    assert [c.section for c in chunks] == ["개요", "처리 방법"]
    assert chunks[0].text.startswith(
        "[guide | 2025-03-01 | AD 계정 잠금 해제 안내] > 개요\n## 개요\n"
    )
    assert chunks[1].text.startswith("[guide | 2025-03-01 | AD 계정 잠금 해제 안내] > 처리 방법\n")


# ---- guide 분할·병합 ----


def test_guide_short_sections_merged_with_next():
    body = "\n\n".join(
        [_section("개요", 1), _section("증상", 1), _section("처리 방법", 20), _section("주의", 20)]
    )
    sections = split_guide_sections(body)
    assert [h for h, _ in sections] == ["개요", "증상", "처리 방법", "주의"]
    assert count_tokens(sections[0][1]) < 150
    groups = merge_guide_sections(sections)
    assert [heads for heads, _ in groups] == [["개요", "증상", "처리 방법"], ["주의"]]
    chunks = chunk_document(render(_guide(body)))
    assert [c.section for c in chunks] == ["개요 / 증상 / 처리 방법", "주의"]
    assert chunks[0].text.startswith(
        "[guide | 2025-03-01 | AD 계정 잠금 해제 안내] > 개요 / 증상 / 처리 방법\n## 개요\n"
    )
    assert "## 증상" in chunks[0].text and "## 처리 방법" in chunks[0].text


def test_guide_trailing_short_section_merged_into_previous():
    body = "\n\n".join([_section("개요", 20), _section("문의", 1)])
    chunks = chunk_document(render(_guide(body)))
    assert [c.section for c in chunks] == ["개요 / 문의"]
    assert "## 문의" in chunks[0].text


def test_guide_all_short_sections_become_one_chunk():
    body = "\n\n".join([_section("개요", 1), _section("문의", 1)])
    [c] = chunk_document(render(_guide(body)))
    assert c.section == "개요 / 문의"


# ---- 800토큰 분할 ----


def test_long_slack_thread_split_with_one_message_overlap_and_repeated_header():
    texts = [
        f"메시지 {i}번: " + "VPN 접속 오류 상황을 자세히 공유드립니다. " * 15 for i in range(12)
    ]
    users = ["SAAA", "SBBB"] * 6
    doc = _slack(texts=texts, users=users)
    chunks = chunk_document(render(doc))
    assert len(chunks) >= 2
    head = "[slack | 2026-06-03 | VPN 문의]"
    for i, c in enumerate(chunks):
        assert c.token_count <= MAX_TOKENS
        assert c.text.split("\n")[0] == head
        assert c.chunk_id == f"SL-1#{i}" and c.seq == i
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert prev.text.split("\n")[-1] == nxt.text.split("\n")[1]  # 마지막 메시지 1개 겹침
    # 겹침을 빼면 모든 메시지가 순서대로 정확히 한 번씩
    bodies = [c.text.split("\n")[1:] for c in chunks]
    flat = bodies[0] + [m for b in bodies[1:] for m in b[1:]]
    assert len(flat) == 12
    assert all(f"메시지 {i}번" in m for i, m in enumerate(flat))


def test_long_minutes_split_on_paragraphs_without_overlap():
    doc = _minutes()
    paras = [f"발언자{i}: " + "권한 신청 절차를 다시 확인했습니다. " * 20 for i in range(10)]
    raw = {**doc.raw, "discussion": "\n\n".join(paras)}
    chunks = chunk_document(render(_doc(raw)))
    assert len(chunks) >= 2
    assert all(c.token_count <= MAX_TOKENS for c in chunks)
    assert all(c.text.startswith("[minutes | 2025-01-08 | 운영DB 권한 회의록]\n") for c in chunks)
    joined = "\n\n".join(c.text.split("\n", 1)[1] for c in chunks)
    for i in range(10):
        assert joined.count(f"발언자{i}:") == 1  # 겹침 없음


def test_single_message_over_limit_split_by_sentences(caplog):
    long_text = "VPN 오류가 반복됩니다. " * 400
    doc = _slack(texts=[long_text, "확인했습니다."], users=["SAAA", "SBBB"])
    with caplog.at_level("WARNING", logger="ingest.chunking"):
        chunks = chunk_document(render(doc))
    assert len(chunks) >= 3
    assert all(c.token_count <= MAX_TOKENS for c in chunks)
    assert any("문장 분할" in r.message for r in caplog.records)


# ---- 중복 제거 ----


def test_exact_duplicate_keeps_earliest():
    later = _ticket("TK-2", "2025-12-10T09:00:00")
    earlier = _ticket("TK-1", "2025-12-09T09:50:00")
    # 생성일 줄은 본문에 포함되므로 같게 맞춘다 (created_at 외 문서가 완전히 같음)
    later = _doc({**later.raw, "created_at": "2025-12-09T11:00:00"})
    kept, removed = dedup([render(later), render(earlier)])
    assert [r.doc.doc_id for r in kept] == ["TK-1"]
    assert removed == [
        {
            "removed_doc_id": "TK-2",
            "kept_doc_id": "TK-1",
            "source_type": "ticket",
            "body_hash": removed[0]["body_hash"],
            "removed_created_at": "2025-12-09T11:00:00",
            "kept_created_at": "2025-12-09T09:50:00",
        }
    ]


def test_duplicate_ignores_whitespace_and_slack_user_ids():
    a = _slack("SL-1", "2026-06-03T09:00:00", texts=["VPN  안돼요", "재부팅", "됨"])
    b = _slack(
        "SL-2",
        "2026-06-04T09:00:00",
        texts=["VPN 안돼요", "재부팅", "됨"],
        users=["SXXX", "SYYY", "SXXX"],
    )
    kept, removed = dedup([render(b), render(a)])
    assert [r.doc.doc_id for r in kept] == ["SL-1"]
    assert removed[0]["removed_doc_id"] == "SL-2"


def test_one_char_difference_keeps_both():
    a = _ticket("TK-1", description="VPN E-102 오류")
    b = _ticket("TK-2", description="VPN E-103 오류")
    kept, removed = dedup([render(a), render(b)])
    assert {r.doc.doc_id for r in kept} == {"TK-1", "TK-2"}
    assert removed == []


# ---- 마스킹 토큰·결정성 ----


@pytest.mark.parametrize("token", ["[PHONE]", "[EMAIL]", "[EMP_NO]", "[IP]", "[PC]"])
def test_mask_tokens_preserved(token):
    doc = _slack(texts=[f"제 정보는 {token} 입니다.", "확인", "감사"])
    [c] = chunk_document(render(doc))
    assert f"제 정보는 {token} 입니다." in c.text


def _write_mask_output(tmp_path, docs: list[Document]) -> IngestSettings:
    d = tmp_path / "out" / "02_mask"
    d.mkdir(parents=True)
    rows = [{**json.loads(x.model_dump_json()), "masked_hash": x.content_hash} for x in docs]
    (d / "documents.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    return IngestSettings(_env_file=None, raw_dir=tmp_path / "raw", out_dir=tmp_path / "out")


def test_chunk_step_outputs_and_is_deterministic(tmp_path):
    body = "\n\n".join([_section("개요", 20), _section("문의", 1)])
    dup = _doc({**_ticket("TK-9").raw, "created_at": "2025-12-09T12:00:00"})
    docs = [_slack(), _ticket(), dup, _guide(body), _minutes()]
    settings = _write_mask_output(tmp_path, docs)

    summary = run_step("chunk", settings)
    out = tmp_path / "out" / "03_chunk"
    first = (out / "chunks.jsonl").read_text(encoding="utf-8")
    dedup_rows = [json.loads(x) for x in (out / "dedup.jsonl").read_text("utf-8").splitlines()]

    assert summary["input_documents"] == 5
    assert summary["dedup_removed"] == 1
    assert summary["chunks_by_source"] == {"slack": 1, "ticket": 1, "guide": 1, "minutes": 1}
    assert dedup_rows[0]["removed_doc_id"] == "TK-9" and dedup_rows[0]["kept_doc_id"] == "TK-1"

    run_step("chunk", settings)
    second = (out / "chunks.jsonl").read_text(encoding="utf-8")
    assert first == second
    ids = [(c["chunk_id"], c["chunk_hash"]) for c in map(json.loads, first.splitlines())]
    assert len(ids) == 4 and len({i for i, _ in ids}) == 4


def test_chunk_step_requires_mask_output(tmp_path):
    settings = IngestSettings(_env_file=None, raw_dir=tmp_path / "raw", out_dir=tmp_path / "out")
    with pytest.raises(FileNotFoundError):
        run_step("chunk", settings)
