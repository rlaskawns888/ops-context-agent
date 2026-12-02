# ruff: noqa: E501
"""v1 vs v2 추출 비교표 (마크다운 출력). LLM 호출 없음.

eval_extraction의 함수를 그대로 써서 K001·K003 관련 문서 제외 행을 계산한다.

실행 (레포 루트):
    uv run python eval/ingest/compare_v1_v2.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, "eval/ingest")
import eval_extraction as ev  # noqa: E402

World = ev.World

LEAK = {"K001", "K003"}
V1 = json.loads(Path("eval/results/extraction_v1.json").read_text(encoding="utf-8"))
V2 = json.loads(Path("eval/results/extraction_v2.json").read_text(encoding="utf-8"))
S1 = json.loads(Path("data/ingest_out/05_extract_v1/summary.json").read_text(encoding="utf-8"))
S2a = json.loads(Path("data/ingest_out/05_extract/summary_run1.json").read_text(encoding="utf-8"))
S2b = json.loads(Path("data/ingest_out/05_extract/summary.json").read_text(encoding="utf-8"))

# 제외 문서: doc_gold의 gold_ids 또는 related_gold_ids에 K001·K003이 있는 문서
excluded = set()
for line in ev.DOC_GOLD.read_text(encoding="utf-8").splitlines():
    if line.strip():
        row = json.loads(line)
        if LEAK & set(row.get("gold_ids") or []) | LEAK & set(row.get("related_gold_ids") or []):
            excluded.add(row["doc_id"])
doc_gold = {d: g for d, g in ev.load_doc_gold(ev.DOC_GOLD).items() if d not in excluded}
golds = ev.load_golds(ev.GOLD_DIR)
world = World.load(ev.WORLD)
matcher = ev.EvidenceMatcher(ev.kiwi_tokenizer())


def run_excl(extract_dir: str):
    rep, _ = ev.run(
        doc_gold,
        golds,
        ev.load_extractions(Path(extract_dir) / "extractions.jsonl"),
        world,
        matcher,
    )
    return rep


X1, X2 = run_excl("data/ingest_out/05_extract_v1"), run_excl("data/ingest_out/05_extract")
print(
    f"제외 문서 {len(excluded)}개: {sorted(excluded)}  / 평가 문서 v1={X1['docs']['evaluated']} v2={X2['docs']['evaluated']}"
)


def f(x):
    return f"{x:.3f}"


def prf(a, b, label):
    d = b["f1"] - a["f1"]
    print(
        f"| {label} | {f(a['precision'])} / {f(a['recall'])} / {f(a['f1'])} | "
        f"{f(b['precision'])} / {f(b['recall'])} / {f(b['f1'])} | {d:+.3f} |"
    )


print("\n### 전체 P / R / F1")
print("| 항목 | v1 | v2 | ΔF1 |\n|---|---|---|---|")
for k in ["entities", "relations"]:
    prf(V1[k]["overall"], V2[k]["overall"], k)
prf(V1["policies"], V2["policies"], "policies")
print("| **K001·K003 관련 문서 제외** | | | |")
for k in ["entities", "relations"]:
    prf(X1[k]["overall"], X2[k]["overall"], f"{k} (제외)")
prf(X1["policies"], X2["policies"], "policies (제외)")

for k, title in [("entities", "엔티티 타입별"), ("relations", "관계 타입별")]:
    print(f"\n### {title} P / R / F1")
    print("| 타입 | v1 | v2 | ΔF1 |\n|---|---|---|---|")
    for t in V1[k]["by_type"]:
        prf(V1[k]["by_type"][t], V2[k]["by_type"][t], t)

print("\n### 정책 세부 / knowledge_type")
print("| 지표 | v1 | v2 | v1 (제외) | v2 (제외) |\n|---|---|---|---|---|")
for lbl, get in [
    ("missing_governs", lambda r: r["policies"]["permission_resolution"]["missing_governs"]),
    ("governs 해석", lambda r: r["policies"]["permission_resolution"]["governs"]),
    (
        "valid_from 일치",
        lambda r: "{agree}/{total} ({rate:.3f})".format(**r["policies"]["valid_from_agreement"]),
    ),
    (
        "knowledge_type 일치",
        lambda r: "{agree}/{total} ({rate:.3f})".format(**r["knowledge_type_agreement"]),
    ),
]:
    print(f"| {lbl} | {get(V1)} | {get(V2)} | {get(X1)} | {get(X2)} |")

print("\n### scenario_type별 재현율 (all = 엔티티+관계+정책)")
print("| scenario | v1 | v2 | Δ | 비고 |\n|---|---|---|---|---|")
for s in V1["recall_by_scenario"]:
    a, b = V1["recall_by_scenario"][s]["all"], V2["recall_by_scenario"][s]["all"]
    d = b["recall"] - a["recall"]
    note = "⚠ 하락" if d < 0 and s in ("tacit_fix", "policy") else ("하락" if d < 0 else "")
    print(
        f"| {s} | {a['tp']}/{a['total']} ({f(a['recall'])}) | {b['tp']}/{b['total']} ({f(b['recall'])}) | {d:+.3f} | {note} |"
    )

print("\n### scenario별 세부 재현율 (entities / relations / policies)")
for s in V1["recall_by_scenario"]:
    parts = []
    for c in ["entities", "relations", "policies"]:
        a, b = V1["recall_by_scenario"][s][c], V2["recall_by_scenario"][s][c]
        if a["total"]:
            parts.append(f"{c} {f(a['recall'])}→{f(b['recall'])}")
    print(f"- {s}: " + ", ".join(parts))

print("\n### 비용·토큰·reject")
t2 = {k: S2a["tokens"][k] + S2b["tokens"][k] for k in S2a["tokens"]}
print(
    f"v1: calls={S1['chunks']['llm_calls']} cache_hits={S1['chunks']['cache_hits']} failed={S1['chunks']['failed']} "
    f"tokens={S1['tokens']} cost={S1['cost_usd']} dropped={S1['dropped_total']} {S1['dropped_by_reason']}"
)
print(
    f"v2 run1: calls={S2a['chunks']['llm_calls']} failed={S2a['chunks']['failed']} tokens={S2a['tokens']} cost={S2a['cost_usd']}"
)
print(
    f"v2 run2: calls={S2b['chunks']['llm_calls']} failed={S2b['chunks']['failed']} tokens={S2b['tokens']} cost={S2b['cost_usd']}"
)
print(
    f"v2 합계: tokens={t2} cost={round(S2a['cost_usd'] + S2b['cost_usd'], 6)} "
    f"dropped(최종)={S2b['dropped_total']} {S2b['dropped_by_reason']}"
)
print(
    "summary v1 entities",
    S1["entities_by_type"],
    "policies",
    S1["policies"],
    S1["solutions_by_knowledge_type"],
)
print(
    "summary v2 entities",
    S2b["entities_by_type"],
    "policies",
    S2b["policies"],
    S2b["solutions_by_knowledge_type"],
)
print(
    "error_patterns v1",
    V1["error_patterns"]["relation_fn_causes"],
    "v2",
    V2["error_patterns"]["relation_fn_causes"],
)
