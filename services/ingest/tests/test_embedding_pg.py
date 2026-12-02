"""PgKnowledgeStore 통합 테스트 (실제 Postgres + pgvector 필요, 연결 불가 시 skip).

운영 데이터(knowledge 스키마)를 건드리지 않도록 테스트마다 임시 스키마를 만들고 지운다.
임베딩 API는 호출하지 않는다 (fake 벡터).
"""

import hashlib
import uuid
from datetime import date

import pytest

from common.llm import Usage
from common.settings import Settings
from ingest.embedding import TE3L, PgKnowledgeStore, apply_schema, sync_and_embed
from ingest.models import Chunk

pytestmark = pytest.mark.integration

psycopg = pytest.importorskip("psycopg")


@pytest.fixture
def conn():
    url = Settings().database_url
    if url is None:
        pytest.skip("DATABASE_URL 미설정")
    try:
        c = psycopg.connect(url.get_secret_value(), connect_timeout=3)
    except psycopg.OperationalError as exc:
        pytest.skip(f"Postgres 연결 불가: {exc}")
    with c:
        yield c


@pytest.fixture
def schema(conn):
    name = f"knowledge_test_{uuid.uuid4().hex[:8]}"
    apply_schema(conn, name)
    yield name
    conn.rollback()
    conn.execute(f'DROP SCHEMA "{name}" CASCADE')
    conn.commit()


def make_chunk(chunk_id: str, text: str) -> Chunk:
    doc_id, seq = chunk_id.split("#")
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        source_type="ticket",
        created_at=date(2026, 6, 1),
        title="제목",
        section=None,
        seq=int(seq),
        text=text,
        token_count=len(text),
        chunk_hash=hashlib.sha256(text.encode()).hexdigest(),
        meta={},
    )


def fake_embed(texts):
    vectors = [[(i + 1) / 10] + [0.0] * (TE3L.dimensions - 1) for i, _ in enumerate(texts)]
    return vectors, Usage(input_tokens=len(texts))


def run(conn, schema, chunks):
    store = PgKnowledgeStore(conn, TE3L, schema=schema)
    return sync_and_embed(chunks, store, fake_embed, dimensions=TE3L.dimensions, batch_size=2)


def count(conn, schema, table):
    return conn.execute(f'SELECT count(*) FROM "{schema}"."{table}"').fetchone()[0]


def test_schema_is_idempotent(conn, schema):
    apply_schema(conn, schema)  # 두 번째 적용도 오류 없이 통과
    rows = conn.execute(
        "SELECT indexname FROM pg_indexes WHERE schemaname = %s ORDER BY indexname", (schema,)
    ).fetchall()
    names = {r[0] for r in rows}
    assert {
        "chunks_doc_id_idx",
        "chunks_source_type_idx",
        "chunks_created_at_idx",
        "chunk_emb_te3l_hnsw_idx",
    } <= names
    typ = conn.execute(
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
        "WHERE attrelid = %s::regclass AND attname = 'embedding'",
        (f'"{schema}".chunk_emb_te3l',),
    ).fetchone()[0]
    assert typ == "halfvec(3072)"


def test_sync_upsert_delete_cascade_and_cache(conn, schema):
    first = [make_chunk("D-1#0", "a"), make_chunk("D-1#1", "b"), make_chunk("D-2#0", "c")]
    s1 = run(conn, schema, first)
    assert (s1["chunks_inserted"], s1["embedded_new"]) == (3, 3)
    assert count(conn, schema, "chunk_emb_te3l") == 3

    s2 = run(conn, schema, first)
    assert (s2["chunks_inserted"], s2["chunks_updated"], s2["chunks_unchanged"]) == (0, 0, 3)
    assert (s2["embedded_new"], s2["skipped_cached"]) == (0, 3)

    second = [make_chunk("D-1#0", "a"), make_chunk("D-1#1", "b-수정")]
    s3 = run(conn, schema, second)
    assert (s3["chunks_updated"], s3["chunks_deleted"], s3["embedded_new"]) == (1, 1, 1)
    assert count(conn, schema, "chunks") == 2
    assert count(conn, schema, "chunk_emb_te3l") == 2  # D-2#0 임베딩은 CASCADE 삭제
    row = conn.execute(
        f'SELECT c.text, c.meta, e.chunk_hash FROM "{schema}".chunks c '
        f'JOIN "{schema}".chunk_emb_te3l e USING (chunk_id) WHERE chunk_id = %s',
        ("D-1#1",),
    ).fetchone()
    assert row == ("b-수정", {}, second[1].chunk_hash)


def test_cosine_search_returns_nearest(conn, schema):
    run(conn, schema, [make_chunk("D-1#0", "a"), make_chunk("D-1#1", "b")])
    q = "[" + ",".join(["0.2"] + ["0"] * (TE3L.dimensions - 1)) + "]"
    rows = conn.execute(
        f'SELECT chunk_id, 1 - (embedding <=> %s::halfvec) FROM "{schema}".chunk_emb_te3l '
        "ORDER BY embedding <=> %s::halfvec",
        (q, q),
    ).fetchall()
    # fake 벡터는 모두 첫 축 방향이라 코사인 유사도 1
    assert {r[0] for r in rows} == {"D-1#0", "D-1#1"}
    assert all(r[1] == pytest.approx(1.0, abs=1e-3) for r in rows)
