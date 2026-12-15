"""BM25 토크나이저: 조사·어미·문장부호 제거, 소문자화, 오류 코드 토큰화 결과 고정."""

import pytest

from agent_api.search.tokenizer import keep_tag, tokenize


def test_drops_josa_and_eomi():
    # 가(JKS)·ᆸ니다(EF) 제거, 용언 어간(뜨)은 남는다
    assert tokenize("VPN 접속 시 E-102 오류가 뜹니다") == [
        "vpn",
        "접속",
        "시",
        "e",
        "102",
        "오류",
        "뜨",
    ]


def test_drops_eomi_and_prefinal_eomi():
    # 이(JKS), 어서(EC), 었(EP), 는데(EC) 제거
    assert tokenize("비번 5번 틀려서 사내 AD 계정이 잠겼는데") == [
        "비번",
        "5",
        "번",
        "틀리",
        "사내",
        "ad",
        "계정",
        "잠기",
    ]


# 오류 코드는 별도 처리하지 않는다 (결정: 기준선은 지시 그대로).
# 붙임표 '-'는 SO(문장부호)로 빠지고, 영문 접두어와 숫자가 분리된다.
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("E-102", ["e", "102"]),
        ("E102", ["e", "102"]),
        ("e-102", ["e", "102"]),
        ("E-961 뜨는데", ["e", "961", "뜨"]),
        ("SR-20251209-0001 | 분류: 장애", ["sr", "20251209-0001", "분류", "장애"]),
    ],
)
def test_error_code_tokenization_is_fixed(text, expected):
    assert tokenize(text) == expected


def test_drops_punctuation_and_header_brackets():
    # 머리말 괄호·구분자는 빠지고 날짜는 W_SERIAL 한 토큰으로 남는다.
    # 이 문맥에서 kiwipiepy는 '재택'을 '재'/'택'으로 나눈다 (문장 안에서는 '재택' 한 토큰).
    assert tokenize("[slack | 2026-06-03 | 재택 VPN 오류]") == [
        "slack",
        "2026-06-03",
        "재",
        "택",
        "vpn",
        "오류",
    ]
    assert tokenize("재택 근무자는 사내 VPN") == ["재택", "근무자", "사내", "vpn"]


@pytest.mark.parametrize(
    ("tag", "keep"),
    [
        ("NNG", True),
        ("SL", True),
        ("SN", True),
        ("VV", True),
        ("W_SERIAL", True),
        ("JKS", False),
        ("JX", False),
        ("EF", False),
        ("EC", False),
        ("EP", False),
        ("ETM", False),
        ("SF", False),
        ("SO", False),
        ("SW", False),
        ("SSO", False),
    ],
)
def test_keep_tag(tag, keep):
    assert keep_tag(tag) is keep
