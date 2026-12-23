"""질문 엔티티 링크 테스트 (DB·LLM 없음, world는 테스트용 최소 정의)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from agent_api.search.entity_link import (
    EntityLinker,
    find_error_codes,
    normalize_error_code,
)
from common.schema.world import World


def _system(name: str, aliases: list[str], depends_on: list[str] | None = None) -> dict[str, Any]:
    return {
        "canonical_name": name,
        "aliases": aliases,
        "owner_team": "인프라운영팀",
        "depends_on": depends_on or [],
        "description": name,
    }


def _world_dict() -> dict[str, Any]:
    return {
        "teams": [{"canonical_name": "인프라운영팀", "aliases": [], "description": "인프라"}],
        "user_groups": [{"canonical_name": "외주", "aliases": [], "description": "외주"}],
        "systems": [
            _system("AD 계정", ["AD", "사내 계정"]),
            _system("SSO", ["통합 로그인"], ["AD 계정"]),
            _system("VPN", ["사내 VPN", "원격접속"], ["SSO"]),
            _system("사내 포털", ["포털", "EP"], ["SSO"]),
            _system("형상관리", ["Git", "깃"], ["SSO"]),
        ],
        "permissions": [],
        "error_codes": [
            {"code": "E-101", "system": "VPN", "message": "만료", "description": "인증서 만료"}
        ],
    }


@pytest.fixture
def linker() -> EntityLinker:
    return EntityLinker(World.model_validate(_world_dict()))


# -- 오류 코드 정규화 -------------------------------------------------------


@pytest.mark.parametrize("text", ["E-101", "E101", "e-101", "E 101", "e 101", " E - 101 "])
def test_normalize_error_code_variants(text: str) -> None:
    assert normalize_error_code(text) == "E-101"


@pytest.mark.parametrize("text", ["E-10", "E-1011", "X-101", "E-10a", "", "101"])
def test_normalize_error_code_rejects(text: str) -> None:
    assert normalize_error_code(text) is None


def test_find_error_codes_in_sentence_keeps_original_span() -> None:
    q = "VPN에서 e101 오류, 이어서 E - 202도 떴어요"
    spans = find_error_codes(q)

    assert [s.canonical for s in spans] == ["E-101", "E-202"]
    assert [q[s.start : s.end] for s in spans] == ["e101", "E - 202"]


def test_find_error_codes_ignores_codes_inside_words_or_longer_numbers() -> None:
    assert find_error_codes("TE-101 모델, E-1011 시리얼, E-10 버전") == []


def test_error_code_right_after_korean_is_linked(linker: EntityLinker) -> None:
    assert linker.link("오류코드E-101입니다").error_codes == ["E-101"]


def test_error_codes_are_deduplicated_in_first_seen_order(linker: EntityLinker) -> None:
    linked = linker.link("E-202 다음에 E101, 다시 e-202")
    assert linked.error_codes == ["E-202", "E-101"]


# -- 시스템 별칭 매칭 ---------------------------------------------------------


def test_alias_match_ignores_spaces_and_case(linker: EntityLinker) -> None:
    linked = linker.link("사내vpn 접속이 안 돼요")

    assert linked.systems == ["VPN"]
    span = next(s for s in linked.matched_spans if s.name == "사내 VPN")
    assert span.is_alias
    assert "사내vpn 접속이 안 돼요"[span.start : span.end] == "사내vpn"


def test_name_with_space_matches_question_without_space(linker: EntityLinker) -> None:
    assert linker.link("통합로그인이 안 됩니다").systems == ["SSO"]
    assert linker.link("AD계정 잠김").systems == ["AD 계정"]


def test_question_with_extra_spaces_matches(linker: EntityLinker) -> None:
    q = "원격 접속 설정"
    linked = linker.link(q)
    span = next(s for s in linked.matched_spans if s.kind == "system")

    assert linked.systems == ["VPN"]
    assert q[span.start : span.end] == "원격 접속"


def test_canonical_and_alias_both_match_once_per_system(linker: EntityLinker) -> None:
    linked = linker.link("사내 VPN 접속 시 VPN 오류")

    assert linked.systems == ["VPN"]
    names = sorted(s.name for s in linked.matched_spans)
    assert names == ["VPN", "VPN", "사내 VPN"]  # VPN은 두 번 등장


def test_multiple_systems_in_order(linker: EntityLinker) -> None:
    linked = linker.link("포털 들어가려면 통합 로그인이 필요한가요")
    assert linked.systems == ["사내 포털", "SSO"]


def test_short_alias_is_flagged_not_excluded(linker: EntityLinker) -> None:
    linked = linker.link("깃발 디자인 문의")  # '깃'이 오탐으로 걸린다

    assert linked.systems == ["형상관리"]
    (span,) = linked.matched_spans
    assert span.short and span.name == "깃"


def test_long_name_is_not_short(linker: EntityLinker) -> None:
    linked = linker.link("사내 계정 잠김")
    by_name = {s.name: s for s in linked.matched_spans}

    assert not by_name["사내 계정"].short


def test_short_flag_on_two_letter_ascii_alias(linker: EntityLinker) -> None:
    linked = linker.link("ad 비밀번호")
    (span,) = linked.matched_spans
    assert span.canonical == "AD 계정" and span.short


# -- 링크 없음 ---------------------------------------------------------------


def test_no_link(linker: EntityLinker) -> None:
    linked = linker.link("회의실 예약은 어디서 하나요?")

    assert linked.is_empty
    assert linked.error_codes == [] and linked.systems == []
    assert linked.matched_spans == []


def test_code_and_system_together(linker: EntityLinker) -> None:
    linked = linker.link("사내 VPN에 접속하려고 하면 E-101 오류가 뜹니다")

    assert linked.error_codes == ["E-101"]
    assert linked.systems == ["VPN"]
    assert not linked.is_empty
    d = linked.to_dict()
    assert d["error_codes"] == ["E-101"] and {s["kind"] for s in d["matched_spans"]} == {
        "error_code",
        "system",
    }


def test_from_path_loads_injected_world(tmp_path: Path) -> None:
    path = tmp_path / "world.yaml"
    path.write_text(yaml.safe_dump(_world_dict(), allow_unicode=True), encoding="utf-8")

    assert EntityLinker.from_path(path).link("SSO 장애").systems == ["SSO"]
