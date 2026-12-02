"""knowledge 스키마 테이블·인덱스 생성 (chunks + 모델별 임베딩 테이블).

실행:
    uv sync --all-packages --group scripts
    uv run python scripts/pg_init_knowledge.py

DDL은 ingest.embedding.schema_statements에 있다 (통합 테스트도 같은 DDL을 쓴다).
모든 문장이 IF NOT EXISTS라 여러 번 실행해도 안전하다. 데이터는 적재·삭제하지 않는다.
접속 정보는 common.settings(.env)의 DATABASE_URL에서 읽는다.
"""

from __future__ import annotations

import sys

SCHEMA = "knowledge"


def main() -> int:
    from common.db import PostgresConnectionError, connect_postgres
    from ingest.embedding import schema_statements

    try:
        conn = connect_postgres()
    except PostgresConnectionError as exc:
        raise SystemExit(str(exc)) from exc

    statements = schema_statements(SCHEMA)
    with conn:
        with conn.transaction():
            for i, stmt in enumerate(statements, 1):
                text = stmt.as_string(conn)
                print(f"[{i}/{len(statements)}] {text.splitlines()[0]}")
                conn.execute(stmt)

        ext = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        print(f"\n== pgvector {ext.fetchone()[0]} ==")
        print(f"\n== {SCHEMA} 테이블 ==")
        for (name,) in conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = %s "
            "ORDER BY table_name",
            (SCHEMA,),
        ):
            print(name)
        print(f"\n== {SCHEMA} 인덱스 ==")
        for name, table, ddl in conn.execute(
            "SELECT indexname, tablename, indexdef FROM pg_indexes WHERE schemaname = %s "
            "ORDER BY tablename, indexname",
            (SCHEMA,),
        ):
            print(f"{table}.{name}: {ddl.split(' USING ', 1)[-1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
