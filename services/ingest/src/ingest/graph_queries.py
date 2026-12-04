"""그래프 점검·조회 Cypher 상수 (8-5).

graph_check step이 쓰고, VALID_POLICIES_QUERY는 5단계 Guardrail에서 재사용한다.
모든 쿼리는 읽기 전용이다.

공통 파라미터: $origin = "extracted" (graph_load.ORIGIN), $world = "world" (graph_world.ORIGIN).
무결성·참고 쿼리는 `n`(건수)과 `samples`(최대 10개 식별자)를 반환한다.
"""

# ---------------------------------------------------------------------------
# 무결성 (0이 아니면 FAIL)
# ---------------------------------------------------------------------------

POLICY_WITHOUT_GOVERNS = """
MATCH (p:Policy {origin: $origin})
WHERE NOT EXISTS { (p)-[:GOVERNS]->(:Permission) }
RETURN count(p) AS n, collect(p.canonical_name)[..10] AS samples
"""

POLICY_WITHOUT_APPLIES_TO = """
MATCH (p:Policy {origin: $origin})
WHERE NOT EXISTS { (p)-[:APPLIES_TO]->(:UserGroup) }
RETURN count(p) AS n, collect(p.canonical_name)[..10] AS samples
"""

EXTRACTED_WITHOUT_SOURCE = """
MATCH (n:Error|Solution|Policy {origin: $origin})
WHERE NOT EXISTS { (n)-[:EXTRACTED_FROM]->(:Source) }
RETURN count(n) AS n,
       collect(labels(n)[0] + ':' + coalesce(n.canonical_name, n.policy_id))[..10] AS samples
"""

# 순환에 속한 정책 수 (A→B→A면 2)
SUPERSEDES_CYCLE = """
MATCH (p:Policy)
WHERE EXISTS { MATCH (p)-[:SUPERSEDES*1..]->(p) }
RETURN count(p) AS n, collect(p.canonical_name)[..10] AS samples
"""

# Source는 출처 문서 노드라 origin을 두지 않는다 (graph_load 설계)
NODE_WITHOUT_ORIGIN = """
MATCH (n)
WHERE n.origin IS NULL AND NOT n:Source
RETURN count(n) AS n,
       collect(labels(n)[0] + ':' + coalesce(n.canonical_name, n.policy_id, ''))[..10] AS samples
"""

REL_WITHOUT_ORIGIN = """
MATCH (a)-[r]->(b)
WHERE r.origin IS NULL
RETURN count(r) AS n, collect(type(r))[..10] AS samples
"""

# ---------------------------------------------------------------------------
# 참고 수치 (FAIL 아님)
# ---------------------------------------------------------------------------

ERROR_WITHOUT_OCCURS_IN = """
MATCH (e:Error {origin: $origin})
WHERE NOT EXISTS { (e)-[:OCCURS_IN]->(:System) }
RETURN count(e) AS n, collect(e.canonical_name)[..10] AS samples
"""

ERROR_WITHOUT_RESOLVED_BY = """
MATCH (e:Error {origin: $origin})
WHERE NOT EXISTS { (e)-[:RESOLVED_BY]->(:Solution) }
RETURN count(e) AS n, collect(e.canonical_name)[..10] AS samples
"""

SOLUTION_WITHOUT_ERROR = """
MATCH (s:Solution {origin: $origin})
WHERE NOT EXISTS { (:Error)-[:RESOLVED_BY]->(s) }
RETURN count(s) AS n, collect(s.canonical_name)[..10] AS samples
"""

SUPERSEDED_WITHOUT_VALID_TO = """
MATCH (p:Policy {origin: $origin})
WHERE p.valid_to IS NULL AND EXISTS { (:Policy)-[:SUPERSEDES]->(p) }
RETURN count(p) AS n, collect(p.canonical_name)[..10] AS samples
"""

# inferred 속성이 없거나 false면 추출, true면 추론
SUPERSEDES_BY_KIND = """
MATCH (:Policy)-[r:SUPERSEDES {origin: $origin}]->(:Policy)
RETURN sum(CASE WHEN r.inferred = true THEN 0 ELSE 1 END) AS extracted,
       sum(CASE WHEN r.inferred = true THEN 1 ELSE 0 END) AS inferred
"""

# ---------------------------------------------------------------------------
# 대표 조회
# ---------------------------------------------------------------------------

# a. 기준일($on: date)에 그룹($group)에 유효한 정책 (design.md 정책 유효 판정 규칙)
#    - valid_from <= 기준일 <= valid_to (null은 열린 끝)
#    - 이 정책을 SUPERSEDES하는 정책이 없음 (개정 정책 시행일이 없어도 이전 정책은 무효)
VALID_POLICIES_QUERY = """
MATCH (p:Policy {origin: $origin})-[:APPLIES_TO {origin: $origin}]->
      (:UserGroup {canonical_name: $group})
WHERE (p.valid_from IS NULL OR p.valid_from <= $on)
  AND (p.valid_to IS NULL OR p.valid_to >= $on)
  AND NOT EXISTS { (:Policy)-[:SUPERSEDES]->(p) }
OPTIONAL MATCH (p)-[:GOVERNS {origin: $origin}]->(perm:Permission)
OPTIONAL MATCH (perm)-[:ON {origin: $world}]->(s:System)
RETURN p.policy_id AS policy_id, p.canonical_name AS policy, p.effect AS effect,
       perm.canonical_name AS permission, s.canonical_name AS system,
       p.valid_from AS valid_from, p.valid_to AS valid_to
ORDER BY system, permission, policy
"""

# b-1. 오류 코드 → OCCURS_IN 시스템 → DEPENDS_ON 경로(0단계 포함) → 담당 팀
ERROR_DEPENDENCY_QUERY = """
MATCH (e:Error {code: $code, origin: $origin})-[:OCCURS_IN {origin: $origin}]->(s:System)
MATCH p = (s)-[:DEPENDS_ON*0..]->(d:System)
WHERE all(r IN relationships(p) WHERE r.origin = $world)
OPTIONAL MATCH (d)-[:OWNED_BY {origin: $world}]->(t:Team)
RETURN e.canonical_name AS error, [n IN nodes(p) | n.canonical_name] AS path,
       length(p) AS depth, d.canonical_name AS system, t.canonical_name AS owner_team
ORDER BY error, depth, system
"""

# b-2. 오류 코드 → 해결법 → 출처 문서·청크
ERROR_SOLUTION_QUERY = """
MATCH (e:Error {code: $code, origin: $origin})-[:RESOLVED_BY {origin: $origin}]->(sol:Solution)
OPTIONAL MATCH (sol)-[x:EXTRACTED_FROM]->(src:Source)
RETURN e.canonical_name AS error, sol.canonical_name AS solution,
       sol.knowledge_type AS knowledge_type, src.source_id AS source_id,
       src.title AS title, x.chunk_id AS chunk_id
ORDER BY error, solution, source_id, chunk_id
"""
