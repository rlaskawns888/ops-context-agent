"""normalize 단계 테스트. LLM·DB를 호출하지 않는다."""

import json
from pathlib import Path
from typing import Any

import pytest

from common.schema.world import load_world
from ingest.config import IngestSettings
from ingest.normalize import norm_key, normalize
from ingest.run import RunOptions, main, run_step

WORLD = load_world(Path(__file__).resolve().parents[3] / "data" / "world" / "world.yaml")


def ent(etype: str, name: str, aliases: list[str] | None = None, **attrs: Any) -> dict[str, Any]:
    return {
        "type": etype,
        "canonical_name": name,
        "aliases": aliases or [],
        "evidence": f"{name} 근거",
        **attrs,
    }


def error(name: str, code: str | None) -> dict[str, Any]:
    return ent("Error", name, code=code, symptom="증상")


def solution(name: str, kt: str = "tacit") -> dict[str, Any]:
    return ent("Solution", name, steps=["하기"], knowledge_type=kt, valid_from=None, valid_to=None)


def rel(st: str, s: str, rt: str, tt: str, t: str, ev: str = "관계 근거") -> dict[str, Any]:
    return {
        "source_type": st,
        "source_name": s,
        "relation_type": rt,
        "target_type": tt,
        "target_name": t,
        "evidence": ev,
    }


def policy(name: str, group: str, system: str) -> dict[str, Any]:
    return {
        "name": name,
        "subject_group": group,
        "system_name": system,
        "level": "WRITE",
        "effect": "DENY",
        "conditions": None,
        "valid_from": None,
        "valid_to": None,
        "evidence": f"{name} 근거",
    }


def row(chunk_id: str, entities=(), relations=(), policies=()) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "doc_id": chunk_id.split("#")[0],
        "result": {
            "chunk_id": chunk_id,
            "entities": list(entities),
            "relations": list(relations),
            "policies": list(policies),
        },
        "dropped": [],
    }


def by_name(entities: list[dict[str, Any]], etype: str) -> dict[str, dict[str, Any]]:
    return {e["canonical_name"]: e for e in entities if e["type"] == etype}


# ---------------------------------------------------------------------------


def test_norm_key_ignores_whitespace_and_case():
    assert norm_key(" 운영 DB ") == norm_key("운영db") == "운영db"
    assert norm_key("VPN\t접속") == "vpn접속"
    assert norm_key("E-102") != norm_key("E102")


def test_master_alias_resolves_to_world_canonical():
    rows = [
        row("SL-0001#0", [ent("System", "사내 VPN", ["VPN"]), ent("Team", "망 팀")]),
        row("SL-0002#0", [ent("System", "vpn"), ent("UserGroup", "협력사 인력")]),
    ]
    out = normalize(rows, WORLD)
    systems = by_name(out.entities, "System")
    assert set(systems) == {"VPN"}  # 추출 canonical 불일치 → 추출 aliases로 치환
    assert systems["VPN"]["unresolved"] is False
    assert systems["VPN"]["aliases"] == ["vpn", "사내 VPN"]
    assert len(systems["VPN"]["occurrences"]) == 2
    assert set(by_name(out.entities, "Team")) == {"네트워크팀"}
    assert set(by_name(out.entities, "UserGroup")) == {"외주"}


def test_unknown_master_name_is_unresolved():
    rows = [
        row("SL-0001#0", [ent("System", "관리 서버")]),
        row("SL-0002#0", [ent("System", "관리서버")]),
    ]
    out = normalize(rows, WORLD)
    [e] = out.entities
    assert e["unresolved"] is True
    assert e["canonical_name"] == "관리 서버"  # 동률이면 사전순 첫 번째 ("관리 서버" < "관리서버")
    assert out.report["unresolved"] == [{"type": "System", "name": "관리 서버", "count": 2}]


def test_master_attrs_kept_only_in_occurrences():
    perm = ent("Permission", "VPN 사용 권한", system_name="VPN", level="ADMIN")
    out = normalize([row("SL-0001#0", [perm])], WORLD)
    [e] = out.entities
    assert e["canonical_name"] == "VPN 접속"
    assert "level" not in e and "system_name" not in e
    assert e["occurrences"][0]["attrs"] == {"system_name": "VPN", "level": "ADMIN"}


def test_errors_with_same_code_merge_with_aliases():
    rows = [
        row("SL-0001#0", [error("E-102", "E-102")]),
        row("SL-0002#0", [error("VPN 연결 끊김", "e-102")]),
        row("SL-0003#0", [error("E-102", "E-102")]),
        row("SL-0004#0", [error("계정 잠금", None), error("계정잠금", None)]),
    ]
    out = normalize(rows, WORLD)
    errors = by_name(out.entities, "Error")
    assert set(errors) == {"E-102", "계정 잠금"}
    assert errors["E-102"]["code"] == "E-102"
    assert errors["E-102"]["aliases"] == ["VPN 연결 끊김"]
    assert len(errors["E-102"]["occurrences"]) == 3
    assert errors["계정 잠금"]["code"] is None
    assert errors["계정 잠금"]["aliases"] == ["계정잠금"]
    assert out.report["error_name_conflicts"] == [
        {"code": "E-102", "names": {"E-102": 2, "VPN 연결 끊김": 1}}
    ]
    assert out.report["entities"]["before"]["Error"] == 5
    assert out.report["entities"]["after"]["Error"] == 2


def test_solution_merges_only_on_exact_norm_key():
    rows = [
        row("SL-0001#0", [solution("PC 재부팅 후 다시 접속", "tacit")]),
        row("SL-0002#0", [solution("PC 재부팅 후 다시접속", "official")]),
        row("SL-0003#0", [solution("PC 재부팅 후 재접속", "tacit")]),
    ]
    out = normalize(rows, WORLD)
    sols = by_name(out.entities, "Solution")
    assert set(sols) == {"PC 재부팅 후 다시 접속", "PC 재부팅 후 재접속"}
    merged = sols["PC 재부팅 후 다시 접속"]
    assert len(merged["occurrences"]) == 2
    assert merged["knowledge_type"] == "official"  # 동률이면 official
    assert out.report["knowledge_type_conflicts"] == [
        {"name": "PC 재부팅 후 다시 접속", "knowledge_types": {"official": 1, "tacit": 1}}
    ]


def test_world_relations_dropped_and_duplicates_merged():
    c1 = row(
        "SL-0001#0",
        [
            ent("System", "사내 VPN"),
            ent("System", "MFA"),
            ent("Team", "망팀"),
            error("E-102", "E-102"),
        ],
        [
            rel("System", "사내 VPN", "DEPENDS_ON", "System", "MFA"),
            rel("System", "사내 VPN", "OWNED_BY", "Team", "망팀"),
            rel("Error", "E-102", "OCCURS_IN", "System", "사내 VPN", "근거1"),
        ],
    )
    c2 = row(
        "SL-0002#0",
        [ent("System", "VPN"), error("VPN 끊김", "E-102")],
        [rel("Error", "VPN 끊김", "OCCURS_IN", "System", "VPN", "근거2")],
    )
    out = normalize([c1, c2], WORLD)
    assert out.report["relations"]["dropped_by_type"] == {"DEPENDS_ON": 1, "ON": 0, "OWNED_BY": 1}
    [r] = out.relations
    assert (r["source"], r["relation_type"], r["target"]) == ("E-102", "OCCURS_IN", "VPN")
    assert [(o["chunk_id"], o["evidence"]) for o in r["occurrences"]] == [
        ("SL-0001#0", "근거1"),
        ("SL-0002#0", "근거2"),
    ]


def test_policy_relations_stay_per_chunk_and_policy_names_unchanged():
    def chunk(cid: str) -> dict[str, Any]:
        pol = ent("Policy", " 외주 형상관리 WRITE 금지 ", valid_from=None, valid_to=None)
        return row(
            cid,
            [pol, ent("UserGroup", "협력사 인력")],
            [rel("Policy", " 외주 형상관리 WRITE 금지 ", "APPLIES_TO", "UserGroup", "협력사 인력")],
            [policy(" 외주 형상관리 WRITE 금지 ", "외주 인력", "Git")],
        )

    out = normalize([chunk("GD-001#0"), chunk("GD-002#0")], WORLD)
    assert all(e["type"] != "Policy" for e in out.entities)
    assert out.relations == []
    assert [(r["chunk_id"], r["source"], r["target"]) for r in out.policy_relations] == [
        ("GD-001#0", "외주 형상관리 WRITE 금지", "외주"),
        ("GD-002#0", "외주 형상관리 WRITE 금지", "외주"),
    ]
    p = out.policies[0]
    assert (p["chunk_id"], p["doc_id"], p["name"]) == (
        "GD-001#0",
        "GD-001",
        "외주 형상관리 WRITE 금지",
    )
    assert (p["subject_group"], p["subject_group_raw"]) == ("외주", "외주 인력")
    assert p["subject_group_unresolved"] is False
    assert p["system_name_unresolved"] is (WORLD.lookup("Git") is None)


def test_error_aliases_drop_world_master_names():
    e1 = error("VPN 끊김", "E-102")
    e1["aliases"] = ["사내 VPN", "vpn", "VPN 연결 끊김", "협력사 인력", "망 팀"]
    rows = [
        row("SL-0001#0", [e1]),
        row("SL-0002#0", [error("VPN", "E-102")]),  # canonical 후보는 마스터 이름이어도 그대로
    ]
    out = normalize(rows, WORLD)
    [e] = out.entities
    assert e["canonical_name"] == "VPN"
    # "VPN"(System alias)·"사내 VPN"·"vpn"·"협력사 인력"(UserGroup)·"망 팀"(Team)은 빠진다
    assert e["aliases"] == ["VPN 끊김", "VPN 연결 끊김"]
    assert out.report["errors"]["aliases_dropped_master"] == {
        "count": 4,
        "items": [
            {"error": "VPN", "alias": a} for a in ["vpn", "망 팀", "사내 VPN", "협력사 인력"]
        ],
    }


def test_master_entities_keep_aliases():
    # 마스터 aliases 제외는 Error에만 적용한다
    [e] = normalize([row("SL-0001#0", [ent("System", "사내 VPN", ["vpn"])])], WORLD).entities
    assert e["aliases"] == ["vpn", "사내 VPN"]


def test_error_report_counts_codes():
    rows = [
        row("SL-0001#0", [error("E-102", "E-102")]),
        row("SL-0002#0", [error("이상 오류", "Z-999"), error("계정 잠금", None)]),
        row("SL-0003#0", [error("이상 오류", "z-999"), error("계정잠금", None)]),
        row("SL-0004#0", [error("이상 오류", "Z-999"), error("메일 안 감", None)]),
        row("SL-0005#0", [error("이상 오류", "Z-999")]),
    ]
    report = normalize(rows, WORLD).report["errors"]
    assert (report["with_code"], report["without_code"]) == (2, 2)
    assert report["codes_not_in_world"] == [
        {"code": "Z-999", "count": 4, "sample_chunk_ids": ["SL-0002#0", "SL-0003#0", "SL-0004#0"]}
    ]
    assert report["without_code_names"] == [
        {"name": "계정 잠금", "count": 2},
        {"name": "메일 안 감", "count": 1},
    ]
    assert report["aliases_dropped_master"] == {"count": 0, "items": []}


def test_occurrences_keep_all_chunk_sources():
    rows = [row(f"SL-000{i}#0", [ent("System", "VPN")]) for i in range(1, 4)]
    [e] = normalize(rows, WORLD).entities
    assert [(o["chunk_id"], o["doc_id"], o["evidence"]) for o in e["occurrences"]] == [
        (f"SL-000{i}#0", f"SL-000{i}", "VPN 근거") for i in range(1, 4)
    ]


# ---------------------------------------------------------------------------
# step 실행


@pytest.fixture
def env(tmp_path: Path) -> IngestSettings:
    extract_dir = tmp_path / "out" / "05_extract"
    extract_dir.mkdir(parents=True)
    rows = [
        row("SL-0001#0", [ent("System", "사내 VPN"), error("E-102", "E-102"), solution("재부팅")],
            [rel("Error", "E-102", "OCCURS_IN", "System", "사내 VPN"),
             rel("Error", "E-102", "RESOLVED_BY", "Solution", "재부팅")]),
        row("SL-0002#0", [ent("System", "VPN"), error("연결 끊김", "E-102")],
            [rel("Error", "연결 끊김", "OCCURS_IN", "System", "VPN")]),
        row("SL-0003#0", [ent("System", "관리 서버")]),
    ]  # fmt: skip
    (extract_dir / "extractions.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    (extract_dir / "_rejected.jsonl").write_text(
        json.dumps({"chunk_id": "SL-0004#0", "doc_id": "SL-0004", "error": "x"}) + "\n",
        encoding="utf-8",
    )
    chunk_dir = tmp_path / "out" / "03_chunk"
    chunk_dir.mkdir(parents=True)
    (chunk_dir / "chunks.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "chunk_id": r["chunk_id"],
                    "source_type": "slack",
                    "text": "[h]\n본문",
                    "created_at": "2025-01-01",
                }
            )
            + "\n"
            for r in rows
        ),
        encoding="utf-8",
    )
    return IngestSettings(
        out_dir=tmp_path / "out",
        world_path=Path(__file__).resolve().parents[3] / "data" / "world" / "world.yaml",
    )


def _outputs(out_dir: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(out_dir.iterdir())}


def test_step_writes_outputs_and_is_deterministic(env: IngestSettings):
    out_dir = env.out_dir / "06_normalize"
    run_step("normalize", env)
    first = _outputs(out_dir)
    assert set(first) == {
        "entities.jsonl",
        "relations.jsonl",
        "policy_relations.jsonl",
        "policies.jsonl",
        "policies_merged.jsonl",
        "policy_relations_merged.jsonl",
        "report.json",
    }
    run_step("normalize", env)
    assert _outputs(out_dir) == first
    report = json.loads(first["report.json"])
    assert report["input_chunks"] == 3
    assert report["rejected_chunks"] == 1
    assert report["entities"]["before"]["System"] == 3
    assert report["entities"]["after"]["System"] == 2


def test_step_respects_doc_ids_file(env: IngestSettings, tmp_path: Path):
    ids = tmp_path / "ids.txt"
    ids.write_text("# scope\nSL-0002\nSL-0009\n", encoding="utf-8")
    report = run_step("normalize", env, RunOptions(doc_ids_file=ids))
    assert report["input_chunks"] == 1
    assert report["rejected_chunks"] == 0
    assert report["doc_ids_without_extraction"] == ["SL-0009"]


def test_cli_allows_doc_ids_only_for_extract_and_normalize(tmp_path: Path):
    ids = tmp_path / "ids.txt"
    ids.write_text("SL-0001\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["--step", "chunk", "--doc-ids-file", str(ids)])
    with pytest.raises(SystemExit):
        main(["--step", "normalize", "--limit", "1"])
