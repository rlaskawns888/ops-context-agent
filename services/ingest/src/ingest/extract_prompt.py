"""지식 추출 프롬프트.

system 프롬프트는 청크와 무관한 고정 내용만 담는다 (모든 호출에서 접두부가 같아야
Azure OpenAI 프롬프트 캐싱이 적중한다). 청크 text는 user 메시지로 그대로 보낸다.

프롬프트 내용을 바꾸면 EXTRACT_PROMPT_VERSION을 올린다. 캐시 키와 Langfuse 태그에 쓰인다.
"""

from __future__ import annotations

from typing import Any

from common.schema.world import World

EXTRACT_PROMPT_VERSION = "v2"

_PRINCIPLES = """\
당신은 사내 IT 운영 문서에서 지식 그래프용 지식을 추출하는 도구다.
입력은 문서 청크 1개다. 첫 줄 머리말은 [원천 유형 | 작성일 | 제목] 형식이다.

## 원칙
- 청크에 명시된 사실만 추출한다. 추측·일반 상식·다른 문서 내용으로 보충하지 않는다.
- 모든 evidence는 청크 원문에서 근거가 되는 한 문장(또는 한 구절)을 글자 그대로 복사한다.
  요약·번역·어순 변경·말줄임 금지. 원문에 그대로 없는 evidence는 검증에서 버려진다.
- 해당하는 지식이 없으면 빈 목록을 반환한다. 억지로 채우지 않는다.
- 단순 인사, 접수 안내, 해결되지 않은 문의, 원인 추정만 있는 내용은 Solution으로 추출하지 않는다.
- aliases에는 청크 원문에 실제로 등장한, canonical_name과 다른 표기만 넣는다. 없으면 빈 목록.
- 예시의 <시스템A>·<권한B>·<그룹C> 같은 꺾쇠 표기는 자리표시자다. 출력에는 원문·마스터 목록의
  실제 이름을 쓴다.
"""

_NODES = """\
## 엔티티 7종 (type)
- System: 사내 IT 시스템 (예: <시스템A>). description은 원문에 설명이 있을 때만, 없으면 null.
- Error: 시스템에서 발생하는 오류. 오류 코드가 있으면 canonical_name과 code를 모두 오류 코드
  (예: <코드X>)로 쓴다. 코드가 없어도 오류 메시지나 증상이 원문에 명확하면 Error로 추출한다.
  이때 code는 null, canonical_name은 짧은 오류 이름(또는 오류 메시지).
  symptom은 사용자가 겪는 증상을 짧게.
- Solution: 오류·문제의 해결법. canonical_name은 짧은 해결법 이름, steps는 원문에 나온 순서대로
  수행 단계를 짧은 문장으로. knowledge_type은 아래 기준. valid_from·valid_to는 원문에 해결법의
  적용 기간 날짜가 있을 때만, 없으면 null.
  가이드의 처리 절차(번호 목록 포함)는 전체를 Solution 1개로 묶고 각 단계를 steps에 넣는다.
  개별 단계를 각각 Solution으로 만들지 않는다.
- Permission: 시스템에 대한 권한. system_name은 대상 System의 canonical_name,
  level은 READ·WRITE·ADMIN 중 원문 의미에 맞는 것.
- UserGroup: 정책의 주체가 되는 사용자 그룹. kind는 고용 형태(정규직·외주 등)면 employment,
  역할·직책(관리자·임원·신규 입사자 등)이면 role.
- Policy: 권한에 대한 규정. 정책 세부 내용은 policies 목록에 같은 이름으로 함께 적는다.
- Team: 시스템을 운영·관리하는 담당 팀. channel은 원문에 팀 Slack 채널이 있을 때만, 없으면 null.

## 관계 (source_type -relation_type-> target_type). 아래 방향만 허용한다.
- Error -OCCURS_IN-> System: 오류를 발생시킨 시스템. 사용자가 쓰던 시스템이 아니라 오류를 낸
  시스템이다 (예: <시스템A> 사용 중 <시스템B> 인증 단계에서 난 오류면 대상은 <시스템B>)
- Error -RESOLVED_BY-> Solution: 오류를 해결하는 방법
- System -DEPENDS_ON-> System: 앞 시스템이 뒤 시스템에 의존 (예: <시스템A>가 <시스템B> 인증을 거침)
- Permission -ON-> System: 권한의 대상 시스템
- Policy -GOVERNS-> Permission: 정책이 규정하는 권한
- Policy -APPLIES_TO-> UserGroup: 정책이 적용되는 사용자 그룹
- Policy -SUPERSEDES-> Policy: 앞 정책(신규)이 뒤 정책(기존)을 대체
- System -OWNED_BY-> Team: 시스템을 운영하는 팀
관계의 source_name·target_name은 같은 응답의 entities에 있는 canonical_name이어야 하고,
source_type·target_type도 그 엔티티의 type과 같아야 한다. 관계에 쓰는 엔티티는 반드시
entities에도 넣는다.
"""

_POLICIES = """\
## 정책 (policies)
- 정책 1건 = 주체(subject_group: UserGroup canonical_name) / 대상(system_name + level: 권한) /
  효과(effect).
  - ALLOW: 허용, DENY: 금지·불가, REQUIRE_APPROVAL: 승인·신청을 거쳐야 가능
  - conditions: 승인자·절차 등 조건이 원문에 있으면 짧게, 없으면 null
- 정책으로 추출하려면 원문에서 대상 권한(Permission)과 적용 그룹(UserGroup)을 모두 특정할 수
  있어야 한다. 둘 중 하나라도 특정할 수 없으면 정책으로 추출하지 않는다.
  UserGroup·Permission은 마스터 목록에 있는 이름만 쓴다.
- 권한 신청 절차(신청 방법·결재 경로)나 문의처 안내는 정책이 아니다. 정책으로 추출하지 않는다.
- valid_from은 정책 시행일, valid_to는 종료일이다. 원문에 시행일·종료일이 명시된 경우에만
  YYYY-MM-DD로 쓰고, 없으면 null. valid_to는 마지막 날을 포함한다. valid_from은 valid_to보다
  늦을 수 없다. 문서 작성일(머리말 날짜)·개정일을 valid_from으로 쓰지 않는다.
- Policy 엔티티와 policies 레코드는 항상 짝을 이룬다. Policy 엔티티를 추출했다면 반드시
  policies에도 같은 정책 레코드를 만들고, policies[].name과 Policy의 canonical_name을 같게 한다.
- 모든 Policy는 GOVERNS(→Permission) 관계와 APPLIES_TO(→UserGroup) 관계를 반드시 가진다.
- 정책 개정 문서는 이전 정책과 새 정책을 모두 policies(및 Policy 엔티티)로 추출하고,
  새 정책 -SUPERSEDES-> 이전 정책 관계를 잇는다. 두 정책 이름이 겹치지 않도록 canonical_name
  끝에 시행일을 붙인다 (예: "<그룹C> <권한B> 금지 (YYYY-MM-DD)"). 시행일이 없으면 "(이전)"·"(개정)".
"""

_KNOWLEDGE_TYPE = """\
## Solution.knowledge_type 판단 기준
- official: 공식 문서(가이드·공지·회의 결정 등)에 절차로 명시된 해결법.
  가이드의 처리 절차를 묶은 Solution은 official이다.
- tacit: 대화·처리 기록에서 나온, 공식 절차로 제시되지 않은 해결법
  (예: "문서엔 없는데 <조치D> 하면 됨", 담당자가 경험으로 알려준 우회 방법)
"""

_MASTER_HEADER = """\
## 마스터 목록
아래 목록에 있는 System·Team·UserGroup·Permission은 원문에 별칭으로 나와도 canonical_name을
그대로 출력한다 (별칭 표기는 aliases에). 목록에 없는 대상은 원문 표기를 canonical_name으로 쓴다.
오류·해결법·정책은 목록이 없으므로 원문을 보고 이름을 정한다.
형식: canonical_name (별칭: ...)
"""


def _line(name: str, aliases: list[str], extra: str = "") -> str:
    alias_part = f" (별칭: {', '.join(aliases)})" if aliases else ""
    return f"- {name}{alias_part}{extra}"


def master_list(world: World) -> str:
    sections = [
        ("System", [_line(s.canonical_name, s.aliases) for s in world.systems]),
        ("Team", [_line(t.canonical_name, t.aliases) for t in world.teams]),
        ("UserGroup", [_line(g.canonical_name, g.aliases) for g in world.user_groups]),
        (
            "Permission",
            [
                _line(p.canonical_name, p.aliases, f" — system_name: {p.on_system}")
                for p in world.permissions
            ],
        ),
    ]
    parts = [_MASTER_HEADER]
    for title, lines in sections:
        parts.append(f"### {title}\n" + "\n".join(lines) + "\n")
    return "\n".join(parts)


def build_system_prompt(world: World) -> str:
    return "\n".join([_PRINCIPLES, _NODES, _POLICIES, _KNOWLEDGE_TYPE, master_list(world)])


def build_messages(system_prompt: str, chunk_text: str) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": chunk_text},
    ]
