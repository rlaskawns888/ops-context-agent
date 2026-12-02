"""PostgreSQL 공통 연결.

접속 정보는 DATABASE_URL(.env)에서만 읽는다. 연결은 `CONNECT_TIMEOUT_SECONDS` 안에 끝나지
않으면 실패로 보고, 실패하면 `PostgresConnectionError("Postgres 연결 실패(host:port)")`를
올린다. 메시지에는 비밀번호 등 접속 정보 전체를 넣지 않는다 (원인 예외는 __cause__에 보존).

CLI는 이 예외를 잡아 `SystemExit(str(exc))`로 바로 종료한다.
"""

from __future__ import annotations

import time
from typing import Any

import psycopg
from psycopg.conninfo import conninfo_attempts, conninfo_to_dict, make_conninfo

from common.settings import Settings, get_settings

CONNECT_TIMEOUT_SECONDS = 5  # 모든 주소 시도를 합친 전체 마감
MIN_ATTEMPT_TIMEOUT_SECONDS = 2
DEFAULT_HOST = "localhost"
DEFAULT_PORT = "5432"


class PostgresConnectionError(RuntimeError):
    """Postgres 연결 실패 (설정 누락 포함)."""


def host_port(conninfo: str) -> str:
    """접속 문자열(URL 또는 key=value)에서 'host:port'만 꺼낸다. 해석 불가면 '?:?'."""
    try:
        params = conninfo_to_dict(conninfo)
    except psycopg.ProgrammingError:
        return "?:?"
    host = params.get("host") or params.get("hostaddr") or DEFAULT_HOST
    port = params.get("port") or DEFAULT_PORT
    return f"{host}:{port}"


def connect_postgres(settings: Settings | None = None, **kwargs: Any) -> psycopg.Connection:
    """DATABASE_URL로 연결한다. 실패하면 PostgresConnectionError.

    `kwargs`(autocommit 등)는 psycopg.connect에 그대로 넘긴다. connect_timeout은 직접 관리한다.
    """
    settings = settings or get_settings()
    if settings.database_url is None or not settings.database_url.get_secret_value():
        raise PostgresConnectionError(".env 미설정: DATABASE_URL")
    conninfo = settings.database_url.get_secret_value()
    failed = PostgresConnectionError(f"Postgres 연결 실패({host_port(conninfo)})")

    # psycopg의 connect_timeout은 "주소 1개당" 적용된다. localhost처럼 ::1·127.0.0.1 두 주소로
    # 풀리면 최대 2배가 걸리므로, 주소별 시도를 직접 돌며 전체 마감(5초)을 지킨다.
    deadline = time.monotonic() + CONNECT_TIMEOUT_SECONDS
    last_exc: BaseException | None = None
    try:
        attempts = conninfo_attempts(conninfo_to_dict(conninfo))
    except psycopg.Error as exc:  # 접속 문자열 오류·DNS 해석 실패
        raise failed from exc
    for attempt in attempts:
        remaining = int(deadline - time.monotonic())
        if remaining < MIN_ATTEMPT_TIMEOUT_SECONDS:  # psycopg는 2초 미만을 2초로 올린다
            break
        try:
            return psycopg.connect(
                make_conninfo("", **{**attempt, "connect_timeout": remaining}), **kwargs
            )
        except psycopg.Error as exc:
            last_exc = exc
    raise failed from last_exc
