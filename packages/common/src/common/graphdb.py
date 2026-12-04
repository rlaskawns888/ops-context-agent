"""Neo4j 공통 연결.

접속 정보는 NEO4J_URI·NEO4J_USER·NEO4J_PASSWORD(·NEO4J_TRUSTED_CA)(.env)에서만 읽는다.
실패하면 `Neo4jConnectionError("Neo4j 연결 실패(host)")`를 올린다. 메시지에 비밀번호 등
접속 정보 전체를 넣지 않는다 (원인 예외는 __cause__에 보존).

CLI는 이 예외를 잡아 `SystemExit(str(exc))`로 바로 종료한다.
URI·TLS 처리 규칙은 scripts/check_connections.py의 neo4j_driver_config와 같다.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from common.settings import Settings, get_settings

if TYPE_CHECKING:
    from neo4j import Driver

CONNECTION_TIMEOUT_SECONDS = 10


class Neo4jConnectionError(RuntimeError):
    """Neo4j 연결 실패 (설정 누락 포함)."""


def neo4j_driver_config(settings: Settings) -> tuple[str, str | None]:
    """드라이버에 넘길 (URI, 신뢰할 CA 파일 경로)를 정한다.

    - NEO4J_TRUSTED_CA 없음: URI 그대로 (neo4j+s:// — OS 신뢰 저장소로 검증)
    - NEO4J_TRUSTED_CA 있음: '+s'를 뗀 스킴 + encrypted=True + TrustCustomCAs
      (neo4j+s:// 와 trusted_certificates는 함께 쓸 수 없다)
    - 검증을 끄는 '+ssc' 스킴은 허용하지 않는다.
    """
    uri = settings.neo4j_uri or ""
    scheme, sep, rest = uri.partition("://")
    if not sep:
        raise Neo4jConnectionError("NEO4J_URI 형식 오류 (scheme://host 형태여야 함)")
    if scheme.endswith("+ssc"):
        raise Neo4jConnectionError(
            "인증서 검증을 끄는 '+ssc' 스킴은 사용하지 않는다 (NEO4J_TRUSTED_CA 사용)"
        )
    ca = settings.neo4j_trusted_ca
    if not ca:
        return uri, None
    if not Path(ca).is_file():
        raise Neo4jConnectionError(f"NEO4J_TRUSTED_CA 파일 없음: {ca}")
    return f"{scheme.removesuffix('+s')}://{rest}", ca


def _host(uri: str) -> str:
    return uri.partition("://")[2].split("/", 1)[0].rpartition("@")[2] or "?"


def connect_neo4j(settings: Settings | None = None) -> Driver:
    """드라이버를 만들고 verify_connectivity까지 확인한다. 실패하면 Neo4jConnectionError.

    호출 측이 `with connect_neo4j() as driver:`로 닫는다.
    """
    settings = settings or get_settings()
    missing = [
        name.upper()
        for name in ("neo4j_uri", "neo4j_user", "neo4j_password")
        if not getattr(settings, name)
    ]
    if missing:
        raise Neo4jConnectionError(f".env 미설정: {', '.join(missing)}")
    uri, trusted_ca = neo4j_driver_config(settings)

    from neo4j import GraphDatabase, TrustCustomCAs
    from neo4j.exceptions import DriverError, Neo4jError

    tls = (
        {"encrypted": True, "trusted_certificates": TrustCustomCAs(trusted_ca)}
        if trusted_ca
        else {}
    )
    auth = (settings.neo4j_user, settings.neo4j_password.get_secret_value())
    driver = GraphDatabase.driver(
        uri, auth=auth, connection_timeout=CONNECTION_TIMEOUT_SECONDS, **tls
    )
    try:
        driver.verify_connectivity()  # 재시도 없이 즉시 실패 (execute_query는 ~30초 재시도)
    except (DriverError, Neo4jError, OSError) as exc:
        driver.close()
        raise Neo4jConnectionError(f"Neo4j 연결 실패({_host(uri)})") from exc
    return driver
