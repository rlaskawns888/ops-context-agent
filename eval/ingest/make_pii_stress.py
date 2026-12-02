"""PII 마스킹 스트레스셋 생성 — 코퍼스와 다른 형식 변형으로 마스킹 견고성을 본다.

실행 (레포 루트):
    uv run python eval/ingest/make_pii_stress.py                  # → pii_stress.jsonl
    uv run python eval/ingest/make_pii_stress.py --split holdout  # → pii_stress_holdout.jsonl
    uv run python eval/ingest/make_pii_stress.py --check          # 저장하지 않고 검증·요약만
(출력 위치: eval/ingest/)

LLM 호출 없음. split별 seed 고정(stress=42, holdout=43)이라 결과가 항상 같다.
data/raw·data/labels는 읽지도 쓰지도 않는다.

split
- stress: 마스킹 v1 실패 분석에 쓴 셋 (EXP-001)
- holdout: v2 과적합 검증용. 변형 종류·케이스 수는 stress와 같고, 문장 템플릿·오탐 유도 값·
  이메일 로컬파트·서브도메인·+태그·지역번호·포트·CIDR·따옴표 같은 값 풀은 전부 새로 작성했다
  (stress와 겹치는 템플릿이 없어야 하며 테스트가 검사한다). 마스킹 v2 구현 전에 작성했다.

출력 레코드: {case_id, text, variant, labels: [{pii_type, value, start, end}]}
- PII 케이스: 헬프데스크 문의체 문장 1개에 PII 1개. variant = "<유형>/<변형>"
- 오탐 유도 케이스: PII와 비슷한 숫자·코드만 넣는다. labels = [], variant = "negative/<종류>"
- value는 PII 자체만 담는다. 꺾쇠·따옴표·포트·CIDR 접미·"사번:" 접두 같은 주변 문자는
  value 밖에 두고, 그 구간만 같은 유형 토큰으로 바뀌면 탐지 성공으로 본다.
- 각 변형의 canonical은 코퍼스 삽입 형식 그대로인 대조군이다.

검증 (저장 전, 실패하면 저장하지 않는다): text[start:end] == value, 유형당 20케이스 이상,
오탐 유도 50케이스 이상, case_id 중복 없음.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PII_TYPES = ("phone", "email", "employee_no", "internal_ip", "pc_name")
MIN_CASES_PER_TYPE = 20
MIN_NEGATIVE_CASES = 50


@dataclass(frozen=True)
class Split:
    """split 하나의 문장 템플릿·값 풀. 변형 종류(VARIANTS)와 케이스 수는 모든 split이 같다."""

    name: str
    seed: int
    out: Path
    case_prefix: str
    # 헬프데스크 문의체 문장. {v} 앞뒤는 공백·문장부호만 둔다 (조사 변형은 josa_templates)
    templates: dict[str, tuple[str, ...]]
    # 값 바로 뒤에 조사가 붙는 문장
    josa_templates: dict[str, tuple[str, ...]]
    neg_templates: dict[str, tuple[str, ...]]
    # 오탐 유도 값 — PII 정규식이 잡을 법한 모양을 일부러 섞는다 (10.x 버전, 20xxxxx 일련번호 등)
    neg_values: dict[str, tuple[str, ...]]
    names: tuple[str, ...]  # 이메일 로컬파트
    subdomains: tuple[str, ...]
    plus_tags: tuple[str, ...]
    area_codes: tuple[str, ...]  # 괄호 지역번호 변형
    intl_formats: tuple[str, ...]  # +82 변형, {a}·{b} = 휴대폰 가운데·끝 4자리
    ports: tuple[int, ...]
    cidrs: tuple[int, ...]
    quotes: tuple[tuple[str, str], ...]


STRESS = Split(
    name="stress",
    seed=42,
    out=ROOT / "eval" / "ingest" / "pii_stress.jsonl",
    case_prefix="",
    templates={
        "phone": (
            "VPN 접속이 계속 끊깁니다. 연락처 {v} 로 전화 주세요.",
            "안녕하세요, 비밀번호 초기화 요청드립니다. 제 번호는 {v} 입니다.",
            "자리 비울 때가 많아서요. 급하면 {v} 로 문자 부탁드립니다.",
            "프린터 드라이버 설치 문의입니다. 회신은 {v} 번호로 부탁드려요.",
            "메일 용량 초과 건으로 연락드립니다. 휴대폰: {v}",
        ),
        "email": (
            "공유 폴더 권한 신청합니다. 승인 결과는 {v} 로 회신 부탁드립니다.",
            "Outlook 동기화가 안 돼요. 제 계정은 {v} 입니다.",
            "회의실 예약 시스템 접속 오류 있습니다. 담당자 메일: {v}",
            "계정 잠김 해제 요청드립니다. 대상 메일 주소는 {v} 이고 오늘 오전부터 잠겼어요.",
            "결재 문서가 안 열립니다. 스크린샷은 {v} 에서 보낸 메일에 첨부했습니다.",
        ),
        "employee_no": (
            "신규 입사자 계정 생성 요청드립니다. 사번 {v} 입니다.",
            "ERP 권한 추가 부탁드려요. 본인 확인용 번호 {v} 남깁니다.",
            "퇴사자 계정 정리 건입니다. 대상자 {v} 확인 부탁드립니다.",
            "출입카드 재발급 신청합니다. 제 직원번호는 {v} 입니다.",
            "인사 시스템에서 조회가 안 됩니다. 조회 번호: {v}",
        ),
        "internal_ip": (
            "사내망 접속이 안 됩니다. ipconfig로 보니 {v} 로 잡혀 있어요.",
            "원격 데스크톱 연결 요청드립니다. 대상 PC 주소 {v} 입니다.",
            "방화벽 예외 등록 부탁드립니다. 출발지 {v} 기준입니다.",
            "네트워크 드라이브가 끊깁니다. 현재 할당된 주소는 {v} 입니다.",
            "공유 프린터 연결이 안 돼요. 프린터 쪽 주소: {v}",
        ),
        "pc_name": (
            "윈도우 업데이트 후 부팅이 안 됩니다. 장비 이름 {v} 입니다.",
            "소프트웨어 설치 승인 요청드립니다. 설치 대상 {v} 기준입니다.",
            "백신 검사에서 경고가 떴어요. 해당 장비: {v}",
            "자산 반납 처리 부탁드립니다. 반납 장비는 {v} 이고 3층 창고에 두었습니다.",
            "원격 지원 요청합니다. 제 컴퓨터 이름은 {v} 입니다.",
        ),
    },
    josa_templates={
        "email": (
            "처리 결과는 {v}으로 보내주세요.",
            "로그 파일은 {v}로 회신 부탁드려요.",
            "권한 승인 메일이 {v}에 안 들어옵니다.",
            "알림은 {v}에서 받고 있어요.",
        ),
        "internal_ip": (
            "원격 접속은 {v}에서 시도했습니다.",
            "라우팅을 {v}으로 바꿔주세요.",
            "{v}에 핑이 안 갑니다.",
            "서버 {v}로 접속하면 타임아웃 나요.",
        ),
        "pc_name": (
            "{v}에서 블루스크린이 납니다.",
            "라이선스는 {v}으로 등록해 주세요.",
            "프로그램을 {v}에 설치해 주세요.",
            "{v}로 원격 연결 부탁드려요.",
        ),
    },
    neg_templates={
        "error_code": (
            "로그인할 때 오류코드 {v} 가 뜹니다.",
            "인쇄하려고 하면 {v} 에러가 나요.",
            "업데이트가 {v} 코드로 실패했습니다.",
        ),
        "ticket_no": (
            "지난주에 올린 {v} 건 진행 상황 궁금합니다.",
            "{v} 티켓과 같은 증상입니다.",
            "참고로 이전 요청 번호는 {v} 입니다.",
        ),
        "datetime": (
            "증상은 {v} 부터 시작됐어요.",
            "작업 예정 시각이 {v} 맞나요?",
            "마지막 정상 접속은 {v} 였습니다.",
        ),
        "version": (
            "클라이언트 버전 {v} 에서만 발생합니다.",
            "VPN 에이전트를 {v} 로 올린 뒤부터 안 됩니다.",
            "현재 설치된 버전은 {v} 입니다.",
        ),
        "public_ip": (
            "DNS를 {v} 로 바꾸면 접속이 됩니다.",
            "외부 사이트 {v} 에 연결이 안 돼요.",
            "고객사 서버 주소 {v} 방화벽 오픈 부탁드립니다.",
        ),
        "amount": (
            "모니터 구매 비용 {v} 결재 올렸습니다.",
            "라이선스 갱신 금액이 {v} 맞는지 확인 부탁드려요.",
            "지난달 통신비가 {v} 나왔습니다.",
        ),
        "serial": (
            "노트북 자산번호 {v} 반납합니다.",
            "주문번호 {v} 장비가 아직 안 왔어요.",
            "모니터 시리얼 {v} 교체 요청드립니다.",
        ),
    },
    neg_values={
        "error_code": (
            "E-102",
            "E-4031",
            "ERR-2019",
            "AUTH-1001",
            "0x80070005",
            "E-2023001",
            "NET-0420",
            "0x800704CF",
        ),
        "ticket_no": (
            "SR-2026-01234",
            "SR-20261126-0042",
            "SR-2024117",
            "INC2023045",
            "REQ-000981",
            "SR-1029384",
            "CHG-2025-0007",
            "SR-2019-0815",
        ),
        "datetime": (
            "2026-11-26 14:30",
            "2026.11.26",
            "11/26 09:00",
            "20261126",
            "2026년 11월 26일 오후 3시",
            "14:30:05",
            "2025-01-02T08:15:00",
            "2026/11/25 23:59",
        ),
        "version": (
            "1.2.3.4",
            "10.0.19045.3693",
            "10.4.2.1",
            "3.12.7",
            "2.0.1.15",
            "10.12.0.8",
            "6.5.1",
            "4.18.2311.2",
        ),
        "public_ip": (
            "8.8.8.8",
            "1.1.1.1",
            "168.126.63.1",
            "203.248.252.2",
            "172.15.0.1",
            "192.169.1.1",
            "11.0.0.1",
            "172.32.0.5",
        ),
        "amount": (
            "1,234,567원",
            "2,019,500원",
            "₩3,500,000",
            "20,230,000원",
            "2050000원",
            "45,000원",
            "1,999,000",
            "2,026,000원",
        ),
        "serial": (
            "2019001",
            "20231105",
            "2024117",
            "000123",
            "1234567",
            "2025013",
            "SN2023045",
            "19980712",
        ),
    },
    names=(
        "minsu.kim",
        "jiyoung_lee",
        "hyunwoo",
        "seoyeon.park",
        "dohyun-choi",
        "yuna.jung",
        "taehoon90",
        "eunji.kang",
    ),
    subdomains=("mail", "it", "corp", "hq"),
    plus_tags=("it", "helpdesk", "noti", "vpn"),
    area_codes=("02", "031", "032", "051"),
    intl_formats=("+82-10-{a}-{b}", "+82 10 {a} {b}"),
    ports=(8080, 3389, 443, 22, 5432),
    cidrs=(24, 16, 32, 28, 8),
    quotes=(('"', '"'), ("'", "'"), ("“", "”"), ("`", "`")),
)

HOLDOUT = Split(
    name="holdout",
    seed=43,
    out=ROOT / "eval" / "ingest" / "pii_stress_holdout.jsonl",
    case_prefix="ho-",
    templates={
        "phone": (
            "노트북 지급 일정 문의드립니다. 연락은 {v} 로 주시면 됩니다.",
            "재택 근무용 보안 토큰이 아직 안 왔어요. 담당자 번호 {v} 입니다.",
            "모니터가 계속 깜빡거립니다. 외근 중이라 {v} 로 연락 바랍니다.",
            "보안 USB 등록 요청합니다. 통화 가능한 번호: {v}",
            "그룹웨어 알림 설정 문의예요. 제 연락처는 {v} 이고 오후엔 회의가 있습니다.",
        ),
        "email": (
            "외부 메일 수신이 차단됩니다. 확인할 주소는 {v} 입니다.",
            "메일링 리스트 추가 부탁드립니다. 추가할 주소: {v}",
            "팀즈 초대가 안 갑니다. 초대 대상 {v} 확인 부탁드려요.",
            "비밀번호 재설정 링크를 {v} 로 보내주세요.",
            "스팸으로 분류된 메일이 있어요. 발신자는 {v} 이고 내부 직원입니다.",
        ),
        "employee_no": (
            "법인카드 사용자 등록 요청드립니다. 임직원번호 {v} 입니다.",
            "급여 명세서 조회 권한이 없어요. 요청자 {v} 확인 부탁드립니다.",
            "휴직자 계정 일시 정지 부탁드립니다. 대상 사원번호는 {v} 입니다.",
            "교육 이수 내역이 누락됐습니다. 수강자 {v} 기준으로 봐주세요.",
            "{v} 명의로 발급된 인증서를 폐기해 주세요.",
        ),
        "internal_ip": (
            "사내 위키가 안 열립니다. 제 컴퓨터 주소가 {v} 로 나옵니다.",
            "DHCP 할당이 이상해요. 고정으로 {v} 쓰고 싶습니다.",
            "NAS 접속 권한 요청합니다. NAS 주소는 {v} 입니다.",
            "서버실 장비 점검 요청드립니다. 문제 장비 IP: {v}",
            "보안 관제에서 {v} 쪽 이상 트래픽 알림이 왔어요.",
        ),
        "pc_name": (
            "모니터 해상도가 이상합니다. 사용 중인 장비 {v} 입니다.",
            "오피스 정품 인증이 풀렸어요. 대상 컴퓨터: {v}",
            "드라이브 암호화 해제 요청합니다. 장비명은 {v} 이고 재무팀 소속입니다.",
            "프린터 기본값 설정 부탁드립니다. 제 자리 장비는 {v} 입니다.",
            "{v} 장비의 디스크 용량이 부족합니다.",
        ),
    },
    josa_templates={
        "email": (
            "계정 생성 안내는 {v}으로 부탁합니다.",
            "견적서는 {v}로 전달했습니다.",
            "공지 메일이 {v}에는 왜 안 오죠?",
            "보안 교육 안내를 {v}에서 못 받았어요.",
        ),
        "internal_ip": (
            "{v}으로 원격 접속하면 끊겨요.",
            "프록시 설정을 {v}로 바꿨습니다.",
            "백업 서버 {v}에서 응답이 없어요.",
            "로그를 보니 {v}이 계속 재시도합니다.",
        ),
        "pc_name": (
            "{v}에 보안 패치가 안 깔립니다.",
            "{v}으로 자산 이관 부탁합니다.",
            "프린터를 {v}에 연결해 주세요.",
            "{v}의 키보드가 고장났습니다.",
        ),
    },
    neg_templates={
        "error_code": (
            "프로그램 실행 시 {v} 오류가 표시됩니다.",
            "결재 상신하면 {v} 메시지가 떠요.",
            "설치 로그에 {v} 가 찍혀 있습니다.",
        ),
        "ticket_no": (
            "{v} 요청 건은 언제 처리되나요?",
            "이전에 접수한 {v} 와 동일한 문제입니다.",
            "참조 티켓: {v}",
        ),
        "datetime": (
            "{v} 이후로 접속이 안 됩니다.",
            "점검 시간이 {v} 로 공지됐던데 맞나요?",
            "오류는 {v} 쯤 처음 봤어요.",
        ),
        "version": (
            "패치 버전 {v} 적용 후 재부팅이 반복됩니다.",
            "메신저 {v} 에서 파일 전송이 안 돼요.",
            "드라이버를 {v} 로 롤백해 주세요.",
        ),
        "public_ip": (
            "외부 DNS {v} 로 질의하면 응답이 옵니다.",
            "협력사 게이트웨이 {v} 연결이 안 됩니다.",
            "공인 IP {v} 화이트리스트 등록 요청드립니다.",
        ),
        "amount": (
            "프로젝터 수리비 {v} 청구됐습니다.",
            "소프트웨어 구독료 {v} 품의 올렸어요.",
            "출장 중 로밍 요금이 {v} 나왔어요.",
        ),
        "serial": (
            "장비 관리번호 {v} 라벨이 떨어졌어요.",
            "송장번호 {v} 배송 조회가 안 됩니다.",
            "재고번호 {v} 품목 입고 확인 부탁드립니다.",
        ),
    },
    neg_values={
        "error_code": (
            "E-7710",
            "0xC0000005",
            "ERR-2021",
            "SVC-3002",
            "E-2024015",
            "AUTH-0403",
            "0x8024402C",
            "DRV-1188",
        ),
        "ticket_no": (
            "SR-2025-00417",
            "INC2024117",
            "REQ-2020-0310",
            "SR-20251201-0007",
            "CHG-0001123",
            "PRB-2022-019",
            "SR-3345120",
            "TASK-2023-0451",
        ),
        "datetime": (
            "2025-12-03 10:05",
            "2025.12.03",
            "12/03 18:30",
            "20251203",
            "2025년 12월 3일 오전 10시",
            "09:45:12",
            "2024-07-15T22:40:00",
            "2025/12/31 00:00",
        ),
        "version": (
            "10.3.1.2",
            "10.0.22631.2861",
            "5.4.3.2",
            "2.7.18",
            "11.2.0.4",
            "10.20.30.1",
            "8.0.36",
            "1.10.4.7",
        ),
        "public_ip": (
            "9.9.9.9",
            "208.67.222.222",
            "121.134.50.10",
            "172.33.1.1",
            "192.167.10.10",
            "100.64.0.1",
            "11.22.33.44",
            "164.124.101.2",
        ),
        "amount": (
            "3,300,000원",
            "2019000원",
            "₩1,250,000",
            "2,024,100원",
            "880,000원",
            "2,000,500",
            "1,980,000원",
            "2031500원",
        ),
        "serial": (
            "2020118",
            "20240612",
            "1998004",
            "SN2022087",
            "0012345",
            "2011450",
            "AS-2019077",
            "2026-0042",
        ),
    },
    names=(
        "jaehyun.oh",
        "sora_han",
        "minji-yoon",
        "kyungho.lim",
        "haneul",
        "jisoo.bae",
        "woojin77",
        "dahye.song",
    ),
    subdomains=("dev", "sales", "seoul", "vpn"),
    plus_tags=("hr", "alert", "ticket", "backup"),
    area_codes=("053", "062", "042", "064"),
    intl_formats=("+82 10-{a}-{b}", "+8210{a}{b}"),
    ports=(1433, 8443, 3306, 53, 9000),
    cidrs=(25, 20, 30, 12, 26),
    quotes=(("[", "]"), ("‘", "’"), ("「", "」"), ("(", ")")),
)

SPLITS: dict[str, Split] = {s.name: s for s in (STRESS, HOLDOUT)}

# 변형 렌더러: (rng, i, split) → (값 앞 문자, value, 값 뒤 문자). 앞뒤 문자는 라벨 구간 밖이다.
Render = Callable[[random.Random, int, Split], tuple[str, str, str]]


def _digits(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789") for _ in range(n))


def _phone_parts(rng: random.Random) -> tuple[str, str]:
    return _digits(rng, 4), _digits(rng, 4)


def _private_ip(rng: random.Random) -> str:
    r = rng.randrange(3)
    if r == 0:
        return f"10.{rng.randrange(256)}.{rng.randrange(256)}.{rng.randrange(1, 255)}"
    if r == 1:
        return f"172.{rng.randrange(16, 32)}.{rng.randrange(256)}.{rng.randrange(1, 255)}"
    return f"192.168.{rng.randrange(256)}.{rng.randrange(1, 255)}"


def _local(rng: random.Random, sp: Split) -> str:
    return rng.choice(sp.names)


def _emp(rng: random.Random) -> tuple[str, str]:
    return str(rng.randrange(1995, 2027)), f"{rng.randrange(1, 1000):03d}"


def _upper_email(rng: random.Random, i: int, sp: Split) -> str:
    local = _local(rng, sp)
    forms = (
        f"{local.upper()}@OPSCTX.EXAMPLE",
        f"{local.title()}@opsctx.example",
        f"{local}@OpsCtx.Example",
        f"{local.upper()}@opsctx.example",
    )
    return forms[i % len(forms)]


def _paren_area(rng: random.Random, i: int, sp: Split) -> str:
    area = sp.area_codes[i % len(sp.area_codes)]
    mid = _digits(rng, 3 if i % 2 else 4)
    sep = " " if i % 2 == 0 else ""
    return f"({area}){sep}{mid}-{_digits(rng, 4)}"


def _intl(rng: random.Random, i: int, sp: Split) -> str:
    a, b = _phone_parts(rng)
    return sp.intl_formats[i % len(sp.intl_formats)].format(a=a, b=b)


def _pick(pool: tuple[Any, ...], i: int) -> Any:
    return pool[i % len(pool)]


VARIANTS: dict[str, dict[str, Render]] = {
    "phone": {
        "hyphen": lambda r, i, sp: ("", "010-{}-{}".format(*_phone_parts(r)), ""),
        "space": lambda r, i, sp: ("", "010 {} {}".format(*_phone_parts(r)), ""),
        "dot": lambda r, i, sp: ("", "010.{}.{}".format(*_phone_parts(r)), ""),
        "no_separator": lambda r, i, sp: ("", "010{}{}".format(*_phone_parts(r)), ""),
        "intl_plus82": lambda r, i, sp: ("", _intl(r, i, sp), ""),
        "paren_area_code": lambda r, i, sp: ("", _paren_area(r, i, sp), ""),
    },
    "email": {
        "canonical": lambda r, i, sp: ("", f"{_local(r, sp)}@opsctx.example", ""),
        "uppercase": lambda r, i, sp: ("", _upper_email(r, i, sp), ""),
        "subdomain": lambda r, i, sp: (
            "",
            f"{_local(r, sp)}@{_pick(sp.subdomains, i)}.opsctx.example",
            "",
        ),
        "plus_tag": lambda r, i, sp: (
            "",
            f"{_local(r, sp)}+{_pick(sp.plus_tags, i)}@opsctx.example",
            "",
        ),
        "angle_brackets": lambda r, i, sp: ("<", f"{_local(r, sp)}@opsctx.example", ">"),
        "josa_suffix": lambda r, i, sp: ("", f"{_local(r, sp)}@opsctx.example", ""),
    },
    "employee_no": {
        "canonical": lambda r, i, sp: ("", "".join(_emp(r)), ""),
        "prefix_colon_space": lambda r, i, sp: ("사번: ", "".join(_emp(r)), ""),
        "prefix_colon_tight": lambda r, i, sp: ("사번:", "".join(_emp(r)), ""),
        "sep_hyphen": lambda r, i, sp: ("", "-".join(_emp(r)), ""),
        "sep_space": lambda r, i, sp: ("", " ".join(_emp(r)), ""),
    },
    "internal_ip": {
        "canonical": lambda r, i, sp: ("", _private_ip(r), ""),
        "with_port": lambda r, i, sp: ("", _private_ip(r), f":{_pick(sp.ports, i)}"),
        "cidr": lambda r, i, sp: ("", _private_ip(r), f"/{_pick(sp.cidrs, i)}"),
        "parentheses": lambda r, i, sp: ("(", _private_ip(r), ")"),
        "josa_suffix": lambda r, i, sp: ("", _private_ip(r), ""),
    },
    "pc_name": {
        "canonical": lambda r, i, sp: ("", f"PC-{_digits(r, 7)}", ""),
        "lowercase": lambda r, i, sp: ("", f"pc-{_digits(r, 7)}", ""),
        "josa_suffix": lambda r, i, sp: ("", f"PC-{_digits(r, 7)}", ""),
        "quoted": lambda r, i, sp: (
            _pick(sp.quotes, i)[0],
            f"PC-{_digits(r, 7)}",
            _pick(sp.quotes, i)[1],
        ),
    },
}

CASES_PER_VARIANT: dict[str, int] = {
    "phone": 4,
    "email": 4,
    "employee_no": 5,
    "internal_ip": 5,
    "pc_name": 6,
}


def fill(template: str, pre: str, value: str, post: str) -> tuple[str, int, int]:
    """템플릿의 {v} 자리에 pre+value+post를 넣고 (text, value start, value end)를 돌려준다."""
    head, sep, tail = template.partition("{v}")
    if not sep or "{v}" in tail:
        raise ValueError(f"템플릿에 {{v}}가 정확히 1개 있어야 합니다: {template!r}")
    start = len(head) + len(pre)
    return head + pre + value + post + tail, start, start + len(value)


def all_templates(sp: Split) -> set[str]:
    pools = (sp.templates, sp.josa_templates, sp.neg_templates)
    return {t for pool in pools for group in pool.values() for t in group}


def generate(seed: int | None = None, split: str = "stress") -> list[dict[str, Any]]:
    sp = SPLITS[split]
    rng = random.Random(sp.seed if seed is None else seed)
    cases: list[dict[str, Any]] = []
    for pii_type in PII_TYPES:
        n = 0
        for variant, render in VARIANTS[pii_type].items():
            pool = (
                sp.josa_templates[pii_type] if variant == "josa_suffix" else sp.templates[pii_type]
            )
            for i in range(CASES_PER_VARIANT[pii_type]):
                pre, value, post = render(rng, i, sp)
                text, s, e = fill(rng.choice(pool), pre, value, post)
                n += 1
                cases.append(
                    {
                        "case_id": f"{sp.case_prefix}{pii_type}-{n:03d}",
                        "text": text,
                        "variant": f"{pii_type}/{variant}",
                        "labels": [{"pii_type": pii_type, "value": value, "start": s, "end": e}],
                    }
                )
    for kind, values in sp.neg_values.items():
        for i, value in enumerate(values, 1):
            text, _, _ = fill(rng.choice(sp.neg_templates[kind]), "", value, "")
            cases.append(
                {
                    "case_id": f"{sp.case_prefix}neg-{kind}-{i:02d}",
                    "text": text,
                    "variant": f"negative/{kind}",
                    "labels": [],
                }
            )
    return cases


def validate(cases: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    ids = Counter(c["case_id"] for c in cases)
    errors += [f"case_id 중복: {cid}" for cid, n in ids.items() if n > 1]
    for c in cases:
        for lb in c["labels"]:
            got = c["text"][lb["start"] : lb["end"]]
            if got != lb["value"]:
                errors.append(
                    f"{c['case_id']}: text[{lb['start']}:{lb['end']}]={got!r} != {lb['value']!r}"
                )
            if lb["pii_type"] not in PII_TYPES:
                errors.append(f"{c['case_id']}: 알 수 없는 pii_type {lb['pii_type']!r}")
    counts = summarize(cases)
    for t in PII_TYPES:
        if counts["by_type"].get(t, 0) < MIN_CASES_PER_TYPE:
            errors.append(f"{t} 케이스 {counts['by_type'].get(t, 0)}개 < {MIN_CASES_PER_TYPE}")
    if counts["negative"] < MIN_NEGATIVE_CASES:
        errors.append(f"오탐 유도 케이스 {counts['negative']}개 < {MIN_NEGATIVE_CASES}")
    return errors


def summarize(cases: list[dict[str, Any]]) -> dict[str, Any]:
    by_type: Counter[str] = Counter()
    by_variant: Counter[str] = Counter()
    negative = 0
    for c in cases:
        by_variant[c["variant"]] += 1
        if c["labels"]:
            by_type.update(lb["pii_type"] for lb in c["labels"])
        else:
            negative += 1
    return {
        "total": len(cases),
        "by_type": dict(by_type),
        "negative": negative,
        "by_variant": dict(by_variant),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PII 마스킹 스트레스셋 생성")
    parser.add_argument("--split", choices=tuple(SPLITS), default="stress")
    parser.add_argument("--out", type=Path, default=None, help="기본: split별 경로")
    parser.add_argument("--seed", type=int, default=None, help="기본: split별 seed")
    parser.add_argument("--check", action="store_true", help="저장하지 않고 검증만")
    args = parser.parse_args(argv)
    out = args.out or SPLITS[args.split].out

    cases = generate(args.seed, args.split)
    errors = validate(cases)
    if errors:
        print("검증 실패:", *errors, sep="\n  ", file=sys.stderr)
        return 1
    summary = summarize(cases)
    print(json.dumps({k: summary[k] for k in ("total", "by_type", "negative")}, ensure_ascii=False))
    for variant, n in summary["by_variant"].items():
        print(f"  {variant:<32} {n}")
    if args.check:
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"저장: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
