"""ingest.embedding 단위 테스트. DB·임베딩 API 없이 메모리 fake로 검증한다."""

import hashlib
from collections.abc import Sequence
from datetime import date

import pytest

from common.llm import Usage
from ingest.embedding import chunks_to_embed, sync_and_embed, vector_literal
from ingest.models import Chunk

DIM = 4


def make_chunk(chunk_id: str, text: str = "본문") -> Chunk:
    doc_id, seq = chunk_id.split("#")
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        source_type="guide",
        created_at=date(2026, 6, 1),
        title="제목",
        section=None,
        seq=int(seq),
        text=text,
        token_count=len(text),
        chunk_hash=hashlib.sha256(text.encode()).hexdigest(),
        meta={},
    )


class FakeStore:
    """chunks·임베딩 테이블 대역. 삭제 시 임베딩도 함께 지운다 (ON DELETE CASCADE)."""

    def __init__(self) -> None:
        self.chunks: dict[str, Chunk] = {}
        self.emb: dict[str, tuple[list[float], str]] = {}
        self.deleted_calls: list[list[str]] = []
        self.save_calls = 0
        self.fail_on_save: int | None = None  # n번째 save에서 예외 (배치 커밋 검증용)

    def chunk_ids(self) -> set[str]:
        return set(self.chunks)

    def sync_chunks(self, chunks: Sequence[Chunk], delete_ids: Sequence[str]) -> tuple[int, int]:
        self.deleted_calls.append(list(delete_ids))
        for cid in delete_ids:
            self.chunks.pop(cid, None)
            self.emb.pop(cid, None)
        inserted = updated = 0
        for c in chunks:
            old = self.chunks.get(c.chunk_id)
            if old is None:
                inserted += 1
            elif old != c:
                updated += 1
            self.chunks[c.chunk_id] = c
        return inserted, updated

    def embedding_hashes(self) -> dict[str, str]:
        return {cid: h for cid, (_, h) in self.emb.items()}

    def save_embeddings(self, rows) -> None:
        self.save_calls += 1
        if self.fail_on_save == self.save_calls:
            raise RuntimeError("DB 장애")
        for cid, vec, h in rows:
            self.emb[cid] = (vec, h)


class FakeEmbed:
    def __init__(self, dim: int = DIM) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def __call__(self, texts: Sequence[str]) -> tuple[list[list[float]], Usage]:
        self.calls.append(list(texts))
        vectors = [[float(len(t))] * self.dim for t in texts]
        return vectors, Usage(input_tokens=10 * len(texts))

    @property
    def embedded_texts(self) -> list[str]:
        return [t for call in self.calls for t in call]


def run(chunks, store, embed, **kw):
    kw.setdefault("dimensions", DIM)
    kw.setdefault("batch_size", 2)
    return sync_and_embed(chunks, store, embed, **kw)


def test_first_run_embeds_all_in_batches():
    chunks = [make_chunk(f"D-1#{i}", f"t{i}") for i in range(5)]
    store, embed = FakeStore(), FakeEmbed()

    summary = run(chunks, store, embed, price_usd_per_1m=0.13)

    assert [len(c) for c in embed.calls] == [2, 2, 1]
    assert store.save_calls == 3  # 배치마다 커밋
    assert set(store.emb) == {c.chunk_id for c in chunks}
    assert summary["chunks_inserted"] == 5
    assert summary["chunks_deleted"] == 0
    assert summary["embedded_new"] == 5
    assert summary["skipped_cached"] == 0
    assert summary["input_tokens"] == 50
    assert summary["cost_usd"] == pytest.approx(50 * 0.13 / 1e6)


def test_second_run_embeds_nothing():
    chunks = [make_chunk(f"D-1#{i}", f"t{i}") for i in range(3)]
    store = FakeStore()
    run(chunks, store, FakeEmbed())

    embed = FakeEmbed()
    summary = run(chunks, store, embed)

    assert embed.calls == []
    assert summary["embedded_new"] == 0
    assert summary["skipped_cached"] == 3
    assert summary["chunks_unchanged"] == 3
    assert summary["input_tokens"] == 0


def test_only_changed_or_new_chunks_are_embedded():
    store = FakeStore()
    run([make_chunk("D-1#0", "a"), make_chunk("D-1#1", "b")], store, FakeEmbed())

    embed = FakeEmbed()
    new_input = [make_chunk("D-1#0", "a"), make_chunk("D-1#1", "b-수정"), make_chunk("D-2#0", "c")]
    summary = run(new_input, store, embed)

    assert embed.embedded_texts == ["b-수정", "c"]
    assert store.emb["D-1#1"][1] == new_input[1].chunk_hash
    assert summary["chunks_inserted"] == 1
    assert summary["chunks_updated"] == 1
    assert summary["chunks_unchanged"] == 1
    assert summary["embedded_new"] == 2
    assert summary["skipped_cached"] == 1


def test_missing_embedding_is_filled_even_if_chunk_unchanged():
    """chunks는 있는데 임베딩이 없는 경우 (이전 실행이 중간에 실패)."""
    chunks = [make_chunk("D-1#0", "a"), make_chunk("D-1#1", "b")]
    store = FakeStore()
    run(chunks, store, FakeEmbed())
    del store.emb["D-1#1"]

    embed = FakeEmbed()
    run(chunks, store, embed)
    assert embed.embedded_texts == ["b"]


def test_chunks_missing_from_input_are_deleted_with_embeddings():
    store = FakeStore()
    run(
        [make_chunk(f"D-1#{i}", f"t{i}") for i in range(3)] + [make_chunk("D-9#0")],
        store,
        FakeEmbed(),
    )

    embed = FakeEmbed()
    summary = run([make_chunk("D-1#0", "t0"), make_chunk("D-1#2", "t2")], store, embed)

    assert store.deleted_calls[-1] == ["D-1#1", "D-9#0"]
    assert set(store.chunks) == {"D-1#0", "D-1#2"}
    assert set(store.emb) == {"D-1#0", "D-1#2"}
    assert summary["chunks_deleted"] == 2
    assert embed.calls == []


def test_failure_mid_run_resumes_from_committed_batches():
    chunks = [make_chunk(f"D-1#{i}", f"t{i}") for i in range(5)]
    store = FakeStore()
    store.fail_on_save = 2
    with pytest.raises(RuntimeError):
        run(chunks, store, FakeEmbed())
    assert set(store.emb) == {"D-1#0", "D-1#1"}  # 첫 배치는 커밋됨

    store.fail_on_save = None
    embed = FakeEmbed()
    summary = run(chunks, store, embed)
    assert embed.embedded_texts == ["t2", "t3", "t4"]
    assert summary["skipped_cached"] == 2


def test_cost_is_none_without_price():
    summary = run([make_chunk("D-1#0")], FakeStore(), FakeEmbed())
    assert summary["cost_usd"] is None


def test_empty_input_is_rejected():
    store = FakeStore()
    run([make_chunk("D-1#0")], store, FakeEmbed())
    with pytest.raises(ValueError, match="0개"):
        run([], store, FakeEmbed())
    assert set(store.chunks) == {"D-1#0"}  # 전체 삭제되지 않음


def test_duplicate_chunk_ids_are_rejected():
    with pytest.raises(ValueError, match="중복"):
        run([make_chunk("D-1#0", "a"), make_chunk("D-1#0", "b")], FakeStore(), FakeEmbed())


def test_dimension_mismatch_is_rejected_before_saving():
    store = FakeStore()
    with pytest.raises(ValueError, match="차원"):
        run([make_chunk("D-1#0")], store, FakeEmbed(dim=DIM + 1))
    assert store.emb == {}


def test_chunks_to_embed_keeps_input_order():
    chunks = [make_chunk("D-1#0", "a"), make_chunk("D-1#1", "b"), make_chunk("D-1#2", "c")]
    hashes = {"D-1#1": chunks[1].chunk_hash, "D-1#2": "old"}
    assert [c.chunk_id for c in chunks_to_embed(chunks, hashes)] == ["D-1#0", "D-1#2"]


def test_vector_literal():
    assert vector_literal([1, 0.5, -2.25]) == "[1.0,0.5,-2.25]"
