"""review_policies_vs_gold: gold 일치 판정, valid_from만 다름, 완전 불일치, CSV·덮어쓰기 방지."""

import csv
import json

import pytest
import yaml

from eval_extraction import World
from review_policies_vs_gold import COLUMNS, main, review

WORLD = World(
    {
        "user_groups": [{"canonical_name": "외주", "aliases": ["협력사 인력"]}],
        "permissions": [{"canonical_name": "운영DB 쓰기", "aliases": ["운영 DB WRITE"]}],
    }
)


def gold(gid: str, name: str, effect: str, valid_from: str | None, perm: str = "운영DB 쓰기"):
    return {
        "id": gid,
        "policies": [
            {
                "name": name,
                "subject_group": "외주",
                "effect": effect,
                "valid_from": valid_from,
                "evidence": f"{name} 근거",
            }
        ],
        "relations": [
            {
                "source_type": "Policy",
                "source_name": name,
                "relation_type": "GOVERNS",
                "target_type": "Permission",
                "target_name": perm,
            }
        ],
    }


def merged(pid: str, name: str, effect: str, valid_from: str | None, **kw) -> dict:
    return {
        "policy_id": pid,
        "canonical_name": name,
        "user_group": kw.get("user_group", "외주"),
        "permission": kw.get("permission", "운영DB 쓰기"),
        "effect": effect,
        "valid_from": valid_from,
        "occurrences": kw.get(
            "occurrences",
            [{"chunk_id": "GD-002#0", "evidence": "근거 B"},
             {"chunk_id": "GD-001#0", "evidence": "근거 A"},
             {"chunk_id": "GD-001#0", "evidence": "근거 A"}],
        ),
    }  # fmt: skip


GOLDS = [
    gold("K1", "외주 운영DB 쓰기 금지", "DENY", None),
    gold("K2", "외주 운영DB 쓰기 승인 (2026-01-01)", "REQUIRE_APPROVAL", "2026-01-01"),
    gold("K3", "외주 운영DB 쓰기 허용 (2025-01-01)", "ALLOW", "2025-01-01"),
]


def test_review_classifies_policies():
    policies = [
        # alias가 남아 있어도 world canonical로 비교 → 일치
        merged("p1", "금지", "DENY", None, user_group="협력사 인력", permission="운영 DB WRITE"),
        merged("p2", "승인", "REQUIRE_APPROVAL", "2026-01-01"),
        merged("p3", "허용", "ALLOW", None),  # valid_from만 다름
        merged("p4", "금지 (2025-06-01)", "DENY", "2025-06-01"),  # valid_from만 다름
        merged("p5", "허용 외 권한", "ALLOW", None, permission="개발DB READ"),  # 완전 불일치
    ]
    counts, rows = review(WORLD, policies, GOLDS)
    assert dict(counts) == {"match": 2, "valid_from": 2, "all": 1}
    assert [(r["policy_id"], r["mismatch"], r["gold_valid_from"]) for r in rows] == [
        ("p4", "valid_from", "null"),
        ("p3", "valid_from", "2025-01-01"),
        ("p5", "all", ""),
    ]
    r = rows[0]
    assert list(r) == COLUMNS
    assert r["chunk_ids"] == "GD-001#0;GD-002#0"
    assert r["evidence"] == "근거 B\n근거 A"  # 중복 제거, occurrence 순서
    assert (r["valid_from"], r["verdict"]) == ("2025-06-01", "")
    assert rows[1]["valid_from"] == ""


def test_effect_difference_is_full_mismatch():
    counts, rows = review(WORLD, [merged("p1", "허용", "ALLOW", None)], GOLDS[:1])
    assert counts["all"] == 1 and rows[0]["mismatch"] == "all"


@pytest.fixture
def files(tmp_path):
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    for g in GOLDS:
        (gold_dir / f"{g['id']}.yaml").write_text(
            yaml.safe_dump(g, allow_unicode=True), encoding="utf-8"
        )
    world = tmp_path / "world.yaml"
    world.write_text(
        yaml.safe_dump(
            {
                "user_groups": [{"canonical_name": "외주", "aliases": []}],
                "permissions": [{"canonical_name": "운영DB 쓰기", "aliases": []}],
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    pols = tmp_path / "policies_merged.jsonl"
    pols.write_text(
        "\n".join(
            json.dumps(p, ensure_ascii=False)
            for p in [merged("p1", "금지", "DENY", None), merged("p2", "X", "ALLOW", None)]
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "out" / "review.csv"
    args = ["--policies", str(pols), "--gold-dir", str(gold_dir), "--world", str(world),
            "--out", str(out)]  # fmt: skip
    return args, out


def test_main_writes_csv_and_prints_counts(files, capsys):
    args, out = files
    main(args)
    printed = capsys.readouterr().out
    assert "전체 정책: 2" in printed
    assert "gold 일치: 1" in printed
    assert "valid_from만 다름: 1" in printed
    assert "완전 불일치: 0" in printed
    with out.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["policy_id"] for r in rows] == ["p2"]
    assert list(rows[0]) == COLUMNS


def test_main_refuses_to_overwrite(files):
    args, out = files
    main(args)
    with pytest.raises(SystemExit):
        main(args)
    main([*args, "--force"])
