"""청크 → knowledge.chunks 동기화 + 모델별 임베딩 테이블 적재.

흐름 (`sync_and_embed`):
1. chunks 테이블을 입력과 동기화한다 (입력에 없는 chunk_id 삭제 + upsert, 한 트랜잭션).
   삭제는 FK ON DELETE CASCADE로 임베딩 테이블에도 전파된다.
2. 임베딩 테이블의 chunk_hash가 입력과 다르거나 없는 청크만 골라 배치로 embed()를 호출한다.
3. 배치마다 커밋한다. 중간에 실패해도 재실행하면 남은 청크만 이어서 처리된다.

DB 접근은 `KnowledgeStore` 프로토콜 뒤에 둔다 (단위 테스트는 메모리 fake 사용).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from psycopg import sql
from psycopg.types.json import Jsonb

from common.llm import Usage
from ingest.models import Chunk


@dataclass(frozen=True)
class EmbeddingSpec:
    """임베딩 모델 1개 = 테이블 1개. 비교 실험 모델은 여기에 하나씩 추가한다."""

    key: str
    table: str
    dimensions: int


TE3L = EmbeddingSpec(key="te3l", table="chunk_emb_te3l", dimensions=3072)

DEFAULT_SCHEMA = "knowledge"

# (texts) -> (입력 순서와 같은 벡터 목록, 사용량)
EmbedFn = Callable[[Sequence[str]], tuple[list[list[float]], Usage]]


# ---------------------------------------------------------------------------
# 스키마 DDL (scripts/pg_init_knowledge.py, 통합 테스트가 사용; 모두 멱등)
# ---------------------------------------------------------------------------


def schema_statements(
    schema: str = DEFAULT_SCHEMA, specs: Sequence[EmbeddingSpec] = (TE3L,)
) -> list[sql.Composable]:
    s = sql.Identifier(schema)
    chunks = sql.Identifier(schema, "chunks")
    stmts: list[sql.Composable] = [
        sql.SQL("CREATE EXTENSION IF NOT EXISTS vector"),
        sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(s),
        sql.SQL(
            """CREATE TABLE IF NOT EXISTS {} (
    chunk_id    text PRIMARY KEY,
    doc_id      text NOT NULL,
    source_type text NOT NULL,
    created_at  date NOT NULL,
    title       text,
    section     text,
    seq         int NOT NULL,
    text        text NOT NULL,
    token_count int NOT NULL,
    chunk_hash  text NOT NULL,
    meta        jsonb NOT NULL DEFAULT '{{}}'::jsonb,
    updated_at  timestamptz NOT NULL DEFAULT now()
)"""
        ).format(chunks),
    ]
    for col in ("doc_id", "source_type", "created_at"):
        stmts.append(
            sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} ({})").format(
                sql.Identifier(f"chunks_{col}_idx"), chunks, sql.Identifier(col)
            )
        )
    for spec in specs:
        stmts += [
            sql.SQL(
                """CREATE TABLE IF NOT EXISTS {} (
    chunk_id   text PRIMARY KEY REFERENCES {} (chunk_id) ON DELETE CASCADE,
    embedding  halfvec({}) NOT NULL,
    chunk_hash text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
)"""
            ).format(sql.Identifier(schema, spec.table), chunks, sql.Literal(spec.dimensions)),
            sql.SQL(
                "CREATE INDEX IF NOT EXISTS {} ON {} USING hnsw (embedding halfvec_cosine_ops)"
            ).format(sql.Identifier(f"{spec.table}_hnsw_idx"), sql.Identifier(schema, spec.table)),
        ]
    return stmts


def apply_schema(conn: Any, schema: str = DEFAULT_SCHEMA) -> None:
    with conn.transaction():
        for stmt in schema_statements(schema):
            conn.execute(stmt)


def vector_literal(vec: Sequence[float]) -> str:
    """pgvector 텍스트 표현 ('[0.1,0.2,...]'). halfvec 캐스팅 입력으로 쓴다."""
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


# ---------------------------------------------------------------------------
# 저장소
# ---------------------------------------------------------------------------


class KnowledgeStore(Protocol):
    def chunk_ids(self) -> set[str]:
        """chunks 테이블에 있는 chunk_id 전체."""

    def sync_chunks(self, chunks: Sequence[Chunk], delete_ids: Sequence[str]) -> tuple[int, int]:
        """chunks upsert + delete_ids 삭제(임베딩은 CASCADE)를 한 트랜잭션으로 커밋.

        반환: (신규 삽입 수, 값이 바뀌어 갱신된 수)
        """

    def embedding_hashes(self) -> dict[str, str]:
        """{chunk_id: 임베딩 당시 chunk_hash}"""

    def save_embeddings(self, rows: Sequence[tuple[str, list[float], str]]) -> None:
        """(chunk_id, vector, chunk_hash) upsert 후 커밋 (배치 1개 = 트랜잭션 1개)."""


_CHUNK_COLS = (
    "chunk_id",
    "doc_id",
    "source_type",
    "created_at",
    "title",
    "section",
    "seq",
    "text",
    "token_count",
    "chunk_hash",
    "meta",
)
_CHUNK_TYPES = (
    "text",
    "text",
    "text",
    "date",
    "text",
    "text",
    "int",
    "text",
    "int",
    "text",
    "jsonb",
)


class PgKnowledgeStore:
    def __init__(self, conn: Any, spec: EmbeddingSpec = TE3L, schema: str = DEFAULT_SCHEMA):
        self.conn = conn
        self.spec = spec
        self.chunks = sql.Identifier(schema, "chunks")
        self.emb = sql.Identifier(schema, spec.table)

    def chunk_ids(self) -> set[str]:
        with self.conn.cursor() as cur:
            cur.execute(sql.SQL("SELECT chunk_id FROM {}").format(self.chunks))
            rows = cur.fetchall()
        self.conn.commit()
        return {r[0] for r in rows}

    def sync_chunks(self, chunks: Sequence[Chunk], delete_ids: Sequence[str]) -> tuple[int, int]:
        cols = sql.SQL(", ").join(map(sql.Identifier, _CHUNK_COLS))
        rec = sql.SQL(", ").join(
            sql.SQL("{} {}").format(sql.Identifier(c), sql.SQL(t))
            for c, t in zip(_CHUNK_COLS, _CHUNK_TYPES, strict=True)
        )
        data_cols = [c for c in _CHUNK_COLS if c != "chunk_id"]
        sets = sql.SQL(", ").join(
            sql.SQL("{0} = EXCLUDED.{0}").format(sql.Identifier(c)) for c in data_cols
        )
        cur_row = sql.SQL(", ").join(sql.SQL("t.{}").format(sql.Identifier(c)) for c in data_cols)
        new_row = sql.SQL(", ").join(
            sql.SQL("EXCLUDED.{}").format(sql.Identifier(c)) for c in data_cols
        )
        # 값이 바뀐 행만 갱신·반환한다 (변경 없음은 RETURNING에 안 나옴). xmax=0이면 신규 삽입.
        upsert = sql.SQL(
            """INSERT INTO {tbl} AS t ({cols})
SELECT {cols} FROM jsonb_to_recordset(%s) AS r({rec})
ON CONFLICT (chunk_id) DO UPDATE SET {sets}, updated_at = now()
WHERE ({cur}) IS DISTINCT FROM ({new})
RETURNING (xmax = 0) AS inserted"""
        ).format(tbl=self.chunks, cols=cols, rec=rec, sets=sets, cur=cur_row, new=new_row)
        payload = Jsonb([c.model_dump(mode="json") for c in chunks])
        with self.conn.transaction(), self.conn.cursor() as cur:
            if delete_ids:
                cur.execute(
                    sql.SQL("DELETE FROM {} WHERE chunk_id = ANY(%s)").format(self.chunks),
                    (list(delete_ids),),
                )
            cur.execute(upsert, (payload,))
            flags = [row[0] for row in cur.fetchall()]
        inserted = sum(flags)
        return inserted, len(flags) - inserted

    def embedding_hashes(self) -> dict[str, str]:
        with self.conn.cursor() as cur:
            cur.execute(sql.SQL("SELECT chunk_id, chunk_hash FROM {}").format(self.emb))
            rows = cur.fetchall()
        self.conn.commit()
        return dict(rows)

    def save_embeddings(self, rows: Sequence[tuple[str, list[float], str]]) -> None:
        stmt = sql.SQL(
            """INSERT INTO {} (chunk_id, embedding, chunk_hash, created_at)
VALUES (%s, %s::halfvec, %s, now())
ON CONFLICT (chunk_id) DO UPDATE
SET embedding = EXCLUDED.embedding, chunk_hash = EXCLUDED.chunk_hash, created_at = now()"""
        ).format(self.emb)
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.executemany(stmt, [(cid, vector_literal(v), h) for cid, v, h in rows])


# ---------------------------------------------------------------------------
# 동기화 + 임베딩
# ---------------------------------------------------------------------------


def chunks_to_embed(chunks: Sequence[Chunk], emb_hashes: dict[str, str]) -> list[Chunk]:
    """임베딩이 없거나 chunk_hash가 달라진 청크 (입력 순서 유지)."""
    return [c for c in chunks if emb_hashes.get(c.chunk_id) != c.chunk_hash]


def sync_and_embed(
    chunks: Sequence[Chunk],
    store: KnowledgeStore,
    embed: EmbedFn,
    *,
    dimensions: int,
    batch_size: int,
    price_usd_per_1m: float | None = None,
    log: Callable[[str], None] = lambda _msg: None,
) -> dict[str, Any]:
    if not chunks:
        raise ValueError("입력 청크가 0개입니다 (전체 삭제 방지를 위해 중단)")
    ids = [c.chunk_id for c in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("입력에 중복 chunk_id가 있습니다")
    if batch_size < 1:
        raise ValueError("batch_size는 1 이상이어야 합니다")

    stale = sorted(store.chunk_ids() - set(ids))  # 입력에서 사라진 청크
    inserted, updated = store.sync_chunks(chunks, stale)
    todo = chunks_to_embed(chunks, store.embedding_hashes())

    usage = Usage()
    embedded = 0
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        vectors, batch_usage = embed([c.text for c in batch])
        if len(vectors) != len(batch):
            raise ValueError(f"임베딩 개수 불일치: 요청 {len(batch)}, 응답 {len(vectors)}")
        for v in vectors:
            if len(v) != dimensions:
                raise ValueError(f"임베딩 차원 불일치: 기대 {dimensions}, 실제 {len(v)}")
        store.save_embeddings(
            [(c.chunk_id, v, c.chunk_hash) for c, v in zip(batch, vectors, strict=True)]
        )
        usage += batch_usage
        embedded += len(batch)
        log(f"embed 배치 커밋 {embedded}/{len(todo)}")

    cost = None if price_usd_per_1m is None else usage.input_tokens * price_usd_per_1m / 1e6
    return {
        "input_chunks": len(chunks),
        "chunks_inserted": inserted,
        "chunks_updated": updated,
        "chunks_unchanged": len(chunks) - inserted - updated,
        "chunks_deleted": len(stale),
        "embedded_new": embedded,
        "skipped_cached": len(chunks) - len(todo),
        "input_tokens": usage.input_tokens,
        "cost_usd": None if cost is None else round(cost, 8),
    }
