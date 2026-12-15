"""BM25용 한국어 토크나이저 (kiwipiepy 형태소).

- 조사(J*)·어미(E*)·문장부호(SF, SP, SS*, SE, SO, SW)는 버린다.
- 남은 형태소 표면형을 소문자화한다.
- 오류 코드는 별도 처리하지 않는다: "E-102" → ["e", "102"] (붙임표 '-'가 SO라 빠짐).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import kiwipiepy

DROP_TAG_PREFIXES = ("J", "E")
PUNCT_TAGS = frozenset({"SF", "SP", "SS", "SSO", "SSC", "SE", "SO", "SW"})


@lru_cache(maxsize=1)
def _kiwi() -> kiwipiepy.Kiwi:
    return kiwipiepy.Kiwi()


def keep_tag(tag: str) -> bool:
    if tag in PUNCT_TAGS:
        return False
    # 'E'로 시작하는 태그는 어미(EP, EF, EC, ETN, ETM)뿐이다.
    return not tag.startswith(DROP_TAG_PREFIXES)


def tokenize(text: str) -> list[str]:
    return [t.form.lower() for t in _kiwi().tokenize(text) if keep_tag(t.tag)]


def tokenizer_config() -> dict[str, Any]:
    return {
        "name": "kiwipiepy",
        "version": kiwipiepy.__version__,
        "drop_tag_prefixes": list(DROP_TAG_PREFIXES),
        "drop_punct_tags": sorted(PUNCT_TAGS),
        "lowercase": True,
        "error_code_handling": "none",
    }
