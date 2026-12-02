"""임베딩 적재 동작 확인 (평가 아님): 질의 1건을 임베딩해 코사인 유사도 top-k 청크를 출력.

실행:
    uv run python scripts/search_smoke.py "VPN E-102 오류 해결 방법"
    uv run python scripts/search_smoke.py "외주 인력 운영DB 쓰기 권한" -k 10

임베딩 호출은 common.llm(Langfuse 추적)을 거친다. 질의 1건당 임베딩 API 1회 호출.
"""

from __future__ import annotations

import argparse
import sys

SCHEMA = "knowledge"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="pgvector 검색 스모크 테스트")
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args(argv)

    from langfuse import get_client
    from psycopg import sql

    from common.db import PostgresConnectionError, connect_postgres
    from common.llm import LLMClient
    from common.settings import get_settings
    from ingest.embedding import TE3L, vector_literal

    settings = get_settings()
    # 임베딩(유료 호출) 전에 DB부터 연결해, DB가 없으면 바로 종료한다
    try:
        conn = connect_postgres(settings)
    except PostgresConnectionError as exc:
        raise SystemExit(str(exc)) from exc
    try:
        [vec] = LLMClient(settings).embed([args.query], name="search_smoke").vectors
    finally:
        get_client().flush()

    query = sql.SQL(
        """SELECT c.chunk_id, 1 - (e.embedding <=> %(q)s::halfvec) AS sim,
       split_part(c.text, E'\\n', 1) AS head
FROM {emb} e JOIN {chunks} c USING (chunk_id)
ORDER BY e.embedding <=> %(q)s::halfvec
LIMIT %(k)s"""
    ).format(emb=sql.Identifier(SCHEMA, TE3L.table), chunks=sql.Identifier(SCHEMA, "chunks"))
    with conn:
        rows = conn.execute(query, {"q": vector_literal(vec), "k": args.k}).fetchall()

    print(f"query: {args.query}  (model={TE3L.key}, top {args.k})")
    for rank, (chunk_id, sim, head) in enumerate(rows, 1):
        print(f"{rank}. {chunk_id:<14} {sim:.4f}  {head}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
