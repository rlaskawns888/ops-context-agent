"""common.graphdb 테스트. 실제 Neo4j에는 연결하지 않는다 (GraphDatabase.driver 대역)."""

import neo4j
import pytest
from neo4j.exceptions import AuthError, ServiceUnavailable

from common.graphdb import Neo4jConnectionError, connect_neo4j, neo4j_driver_config
from common.settings import Settings

URI = "neo4j+s://abcd1234.databases.neo4j.io"


def settings(**kw) -> Settings:
    base = {"neo4j_uri": URI, "neo4j_user": "neo4j", "neo4j_password": "s3cret"}
    return Settings(_env_file=None, **{**base, **kw})


class FakeDriver:
    def __init__(self, error: BaseException | None = None) -> None:
        self.error = error
        self.closed = False

    def verify_connectivity(self) -> None:
        if self.error:
            raise self.error

    def close(self) -> None:
        self.closed = True


def test_missing_settings() -> None:
    with pytest.raises(Neo4jConnectionError, match="NEO4J_PASSWORD"):
        connect_neo4j(settings(neo4j_password=None))


def test_ssc_scheme_rejected() -> None:
    with pytest.raises(Neo4jConnectionError, match=r"\+ssc"):
        neo4j_driver_config(settings(neo4j_uri="neo4j+ssc://host"))


def test_trusted_ca_strips_secure_scheme(tmp_path) -> None:
    ca = tmp_path / "ca.pem"
    ca.write_text("x", encoding="utf-8")

    assert neo4j_driver_config(settings()) == (URI, None)
    assert neo4j_driver_config(settings(neo4j_trusted_ca=str(ca))) == (
        "neo4j://abcd1234.databases.neo4j.io",
        str(ca),
    )


def test_connect_returns_verified_driver(monkeypatch) -> None:
    fake = FakeDriver()
    seen = {}

    def driver(uri, **kw):
        seen.update(uri=uri, **kw)
        return fake

    monkeypatch.setattr(neo4j.GraphDatabase, "driver", driver)

    assert connect_neo4j(settings()) is fake
    assert seen["uri"] == URI
    assert seen["auth"] == ("neo4j", "s3cret")


@pytest.mark.parametrize("error", [ServiceUnavailable("down"), AuthError("bad")])
def test_connect_failure_hides_secrets_and_closes(monkeypatch, error) -> None:
    fake = FakeDriver(error)
    monkeypatch.setattr(neo4j.GraphDatabase, "driver", lambda uri, **kw: fake)

    with pytest.raises(Neo4jConnectionError) as info:
        connect_neo4j(settings())

    assert str(info.value) == "Neo4j 연결 실패(abcd1234.databases.neo4j.io)"
    assert "s3cret" not in str(info.value)
    assert info.value.__cause__ is error
    assert fake.closed
