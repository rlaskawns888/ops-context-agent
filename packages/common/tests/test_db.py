"""common.db 테스트. 실제 DB에는 연결하지 않는다 (psycopg.connect·시계 대역).

호스트는 숫자 IP만 써서 DNS 조회가 일어나지 않게 한다.
"""

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict

from common import db
from common.db import PostgresConnectionError, connect_postgres, host_port
from common.settings import Settings

URL = "postgresql://user:s3cret@10.1.2.3:6543/app"
TWO_HOSTS = "postgresql://user:s3cret@10.0.0.1:5432,10.0.0.2:5432/app"


def settings(url: str | None) -> Settings:
    return Settings(_env_file=None, database_url=url)


class FakePg:
    """시도마다 정해진 결과를 내고, 걸린 시간만큼 가짜 시계를 진행시킨다."""

    def __init__(self, monkeypatch, *outcomes: tuple[float, object]) -> None:
        self.now = 1000.0
        self.outcomes = list(outcomes)
        self.attempts: list[tuple[dict, dict]] = []
        monkeypatch.setattr(db.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(db.psycopg, "connect", self.connect)

    def connect(self, conninfo: str, **kwargs):
        self.attempts.append((conninfo_to_dict(conninfo), kwargs))
        seconds, result = self.outcomes.pop(0)
        self.now += seconds
        if isinstance(result, BaseException):
            raise result
        return result

    def timeouts(self) -> list[int]:
        return [int(params["connect_timeout"]) for params, _ in self.attempts]


def timeout_error() -> psycopg.OperationalError:
    return psycopg.errors.ConnectionTimeout("connection timeout expired")


@pytest.mark.parametrize(
    ("conninfo", "expected"),
    [
        (URL, "10.1.2.3:6543"),
        ("postgresql://u:p@localhost/x", "localhost:5432"),
        ("postgresql:///x", "localhost:5432"),
        ("host=10.0.0.5 port=15432 dbname=x user=u password=p", "10.0.0.5:15432"),
        ("not a conninfo ===", "?:?"),
    ],
)
def test_host_port(conninfo, expected):
    assert host_port(conninfo) == expected


def test_connect_uses_5s_timeout_and_passes_kwargs(monkeypatch):
    conn = object()
    pg = FakePg(monkeypatch, (0.01, conn))
    assert connect_postgres(settings(URL), autocommit=True) is conn
    params, kwargs = pg.attempts[0]
    assert pg.timeouts() == [5]
    assert (params["host"], params["port"], params["dbname"]) == ("10.1.2.3", "6543", "app")
    assert kwargs == {"autocommit": True}


def test_failure_message_has_only_host_port(monkeypatch):
    cause = timeout_error()
    FakePg(monkeypatch, (5.0, cause))
    with pytest.raises(PostgresConnectionError) as info:
        connect_postgres(settings(URL))
    assert str(info.value) == "Postgres 연결 실패(10.1.2.3:6543)"
    assert "s3cret" not in str(info.value)
    assert info.value.__cause__ is cause


def test_total_deadline_skips_remaining_addresses_after_timeout(monkeypatch):
    """첫 주소가 5초를 다 쓰면 두 번째 주소는 시도하지 않는다 (전체 5초 이내)."""
    pg = FakePg(monkeypatch, (5.0, timeout_error()), (0.0, object()))
    with pytest.raises(PostgresConnectionError):
        connect_postgres(settings(TWO_HOSTS))
    assert pg.timeouts() == [5]


def test_fast_failure_tries_next_address_with_remaining_time(monkeypatch):
    conn = object()
    refused = psycopg.OperationalError("connection refused")
    pg = FakePg(monkeypatch, (0.5, refused), (0.01, conn))
    assert connect_postgres(settings(TWO_HOSTS)) is conn
    assert [p["hostaddr"] for p, _ in pg.attempts] == ["10.0.0.1", "10.0.0.2"]
    assert pg.timeouts() == [5, 4]


def test_stops_when_remaining_time_below_minimum(monkeypatch):
    """남은 시간이 2초 미만이면 psycopg가 2초로 올려 마감을 넘기므로 시도하지 않는다."""
    pg = FakePg(monkeypatch, (3.5, psycopg.OperationalError("refused")), (0.0, object()))
    with pytest.raises(PostgresConnectionError):
        connect_postgres(settings(TWO_HOSTS))
    assert len(pg.attempts) == 1


@pytest.mark.parametrize("url", [None, ""])
def test_missing_database_url(monkeypatch, url):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(db.psycopg, "connect", pytest.fail)
    with pytest.raises(PostgresConnectionError, match="DATABASE_URL"):
        connect_postgres(settings(url))
