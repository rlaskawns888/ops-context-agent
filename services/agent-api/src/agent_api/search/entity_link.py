"""질문 엔티티 링크: 질문의 오류 코드·시스템 이름을 world 기준 이름으로 연결한다 (LLM 호출 없음).

- 오류 코드: E-101 / E101 / e-101 / E 101 → "E-101" (그래프 Error.code 형식).
  world에 없는 코드도 형식만 맞으면 링크한다 (그래프 조회에서 걸러진다).
- 시스템: world System의 canonical_name + aliases. 질문과 이름을 모두 공백 제거 + casefold한 뒤
  부분 문자열로 찾는다. 정규화 후 SHORT_ALIAS_MAX_LEN 이하인 이름은 오탐 가능성이 있어
  matched_spans에 short=True로 표시만 하고 결과에서 빼지 않는다.
- world 경로·객체는 호출 측이 주입한다 (이 모듈은 데이터 경로를 모른다).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from common.schema.world import World, load_world, normalize_name

SHORT_ALIAS_MAX_LEN = 2

# 앞뒤가 영숫자면 코드가 아니다 (예: "TE-101", "E-1011"). 공백·하이픈은 0개 이상 허용
ERROR_CODE_RE = re.compile(r"(?<![A-Za-z0-9])[Ee][\s\-]*(\d{3})(?![0-9])")


@dataclass(frozen=True)
class MatchedSpan:
    kind: Literal["error_code", "system"]
    canonical: str  # 오류 코드는 정규화된 코드, 시스템은 canonical_name
    name: str  # 매칭에 쓰인 이름 (오류 코드는 질문 원문 그대로)
    start: int  # 질문 원문 기준 [start, end)
    end: int
    is_alias: bool = False
    short: bool = False  # 정규화 후 SHORT_ALIAS_MAX_LEN 이하 (오탐 주의)


@dataclass(frozen=True)
class LinkedEntities:
    error_codes: list[str] = field(default_factory=list)  # 첫 등장 순, 중복 없음
    systems: list[str] = field(default_factory=list)  # 첫 등장 순, 중복 없음
    matched_spans: list[MatchedSpan] = field(default_factory=list)  # 시작 위치 순

    @property
    def is_empty(self) -> bool:
        return not self.error_codes and not self.systems

    def to_dict(self) -> dict:
        return {
            "error_codes": list(self.error_codes),
            "systems": list(self.systems),
            "matched_spans": [vars(s).copy() for s in self.matched_spans],
        }


def normalize_error_code(text: str) -> str | None:
    """문자열 전체가 오류 코드 하나면 "E-101" 형식으로, 아니면 None."""
    m = ERROR_CODE_RE.fullmatch(text.strip())
    return f"E-{m.group(1)}" if m else None


def find_error_codes(question: str) -> list[MatchedSpan]:
    return [
        MatchedSpan("error_code", f"E-{m.group(1)}", m.group(0), m.start(), m.end())
        for m in ERROR_CODE_RE.finditer(question)
    ]


def _compact(text: str) -> tuple[str, list[int]]:
    """공백 제거 + casefold 문자열과, 그 각 글자의 원문 위치."""
    chars: list[str] = []
    pos: list[int] = []
    for i, ch in enumerate(text):
        if ch.isspace():
            continue
        folded = ch.casefold()
        chars.append(folded)
        pos.extend([i] * len(folded))  # casefold로 글자 수가 늘어나도 위치를 맞춘다
    return "".join(chars), pos


class EntityLinker:
    def __init__(self, world: World) -> None:
        # (정규화 이름, 원래 이름, canonical_name, is_alias). 긴 이름 먼저 (보기 좋은 순서용)
        names = [
            (normalize_name(n), n, s.canonical_name, n != s.canonical_name)
            for s in world.systems
            for n in (s.canonical_name, *s.aliases)
        ]
        self._system_names = sorted(names, key=lambda x: (-len(x[0]), x[0]))

    @classmethod
    def from_path(cls, world_path: str | Path) -> EntityLinker:
        return cls(load_world(world_path))

    def find_systems(self, question: str) -> list[MatchedSpan]:
        compact, pos = _compact(question)
        spans: list[MatchedSpan] = []
        for key, name, canonical, is_alias in self._system_names:
            if not key:
                continue
            start = compact.find(key)
            while start != -1:
                end = start + len(key)
                spans.append(
                    MatchedSpan(
                        "system",
                        canonical,
                        name,
                        pos[start],
                        pos[end - 1] + 1,
                        is_alias=is_alias,
                        short=len(key) <= SHORT_ALIAS_MAX_LEN,
                    )
                )
                start = compact.find(key, start + 1)
        return spans

    def link(self, question: str) -> LinkedEntities:
        spans = sorted(
            [*find_error_codes(question), *self.find_systems(question)],
            key=lambda s: (s.start, -(s.end - s.start), s.kind, s.canonical, s.name),
        )
        return LinkedEntities(
            error_codes=list(dict.fromkeys(s.canonical for s in spans if s.kind == "error_code")),
            systems=list(dict.fromkeys(s.canonical for s in spans if s.kind == "system")),
            matched_spans=spans,
        )
