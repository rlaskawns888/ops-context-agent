"""PII 마스킹 평가 — ingest mask 단계 산출물을 정답 라벨과 비교한다.

실행 (레포 루트):
    uv run python -m ingest.run --step mask
    uv run python eval/ingest/eval_masking.py

입력
- 정답: data/labels/pii.jsonl  {doc_id, field_path, pii_type, value}
- 마스킹 결과: data/ingest_out/02_mask/documents.jsonl, mask_log.jsonl
- 원문(오탐 문맥용): data/ingest_out/01_load/documents.jsonl

지표
- 재현율: 라벨 값이 해당 field_path의 마스킹 후 텍스트에 더 이상 없으면 탐지 성공.
  전체 + 유형별(라벨 유형)
- 유형 일치율: 탐지된 라벨 중, (doc_id, field_path, value_hmac)이 같은 mask_log 항목의
  pii_type이 라벨과 같은 비율
- 정밀도: mask_log 항목 중 (doc_id, field_path, value_hmac)이 라벨에 없는 것 = 오탐.
  전체 + 유형별(mask_log 유형)

HMAC 키: 마스킹과 같은 PII_HASH_KEY (환경변수 또는 .env). 라벨 값을 같은 키로 HMAC해 비교한다.

출력: eval/results/masking_<버전>_corpus.json (수치 + 유형별 FN·FP 샘플 최대 10개, 앞뒤 20자 문맥)
<버전>은 ingest.masking.VERSION. (v1 코퍼스 결과는 이 규칙 전에 만든 masking_v1.json)

--dataset stress | holdout (형식 변형 스트레스셋, eval/ingest/make_pii_stress.py로 생성)
    uv run python eval/ingest/eval_masking.py --dataset stress
    uv run python eval/ingest/eval_masking.py --dataset holdout
- 입력: eval/ingest/pii_stress.jsonl / pii_stress_holdout.jsonl (make_pii_stress.py 출력 형식)
- ingest.masking.find_pii를 text에 직접 적용한다 (mask 단계 산출물·HMAC 키 불필요)
- 라벨 판정
  - hit: 라벨 구간 전체가 같은 유형 마스킹 구간 하나에 덮임 (= 같은 유형 토큰으로 완전히 대체)
  - partial: 라벨 구간 일부만 마스킹 구간과 겹침
  - wrong_type: 라벨 구간이 다 덮였지만 다른 유형 토큰으로 대체됨
  - miss: 라벨 구간과 겹치는 마스킹 구간 없음
  재현율 = hit / 라벨 수. partial·wrong_type·miss는 모두 FN으로 센다
- 예측 판정: 마스킹 구간이 같은 유형 라벨과 겹치면 TP, 아니면 FP
  (라벨 없는 곳 = no_label, 다른 유형 라벨과만 겹침 = wrong_type). 정밀도 = TP / 마스킹 구간 수
- 지표: 재현율·정밀도 전체 / 유형별 / variant별, 판정별 개수. FN·FP 샘플은 전부 출력
- 출력: eval/results/masking_<버전>_<dataset>.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from ingest.config import IngestSettings
from ingest.masking import VERSION, find_pii, mask_text, value_hmac

ROOT = Path(__file__).resolve().parents[2]
LABELS = ROOT / "data" / "labels" / "pii.jsonl"
MASK_DIR = ROOT / "data" / "ingest_out" / "02_mask"
LOAD_DOCS = ROOT / "data" / "ingest_out" / "01_load" / "documents.jsonl"
RESULTS = ROOT / "eval" / "results"
STRESS_FILES = {
    "stress": ROOT / "eval" / "ingest" / "pii_stress.jsonl",
    "holdout": ROOT / "eval" / "ingest" / "pii_stress_holdout.jsonl",
}

PII_TYPES = ("phone", "email", "employee_no", "internal_ip", "pc_name")
MAX_SAMPLES = 10
CONTEXT = 20

_PATH_PART = re.compile(r"([A-Za-z_]+)(?:\[(\d+)\])?")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_field(raw: dict[str, Any], path: str) -> Any:
    node: Any = raw
    for part in path.split("."):
        m = _PATH_PART.fullmatch(part)
        if m is None:
            raise ValueError(f"잘못된 field_path: {path!r}")
        node = node[m.group(1)]
        if m.group(2) is not None:
            node = node[int(m.group(2))]
    return node


def context(text: str, start: int, end: int) -> str:
    return text[max(0, start - CONTEXT) : end + CONTEXT]


def ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def evaluate(
    labels: list[dict[str, Any]],
    masked_docs: dict[str, dict[str, Any]],
    mask_log: list[dict[str, Any]],
    original_docs: dict[str, dict[str, Any]],
    key: bytes,
) -> dict[str, Any]:
    log_by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for h in mask_log:
        log_by_key[(h["doc_id"], h["field_path"], h["value_hmac"])].append(h)
    label_keys = {(lb["doc_id"], lb["field_path"], value_hmac(key, lb["value"])) for lb in labels}

    # 재현율·유형 일치율 (라벨 기준)
    rec_total: dict[str, int] = defaultdict(int)
    rec_hit: dict[str, int] = defaultdict(int)
    type_checked: dict[str, int] = defaultdict(int)
    type_match: dict[str, int] = defaultdict(int)
    fn_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    type_mismatch: list[dict[str, Any]] = []
    for lb in labels:
        t = lb["pii_type"]
        rec_total[t] += 1
        text = get_field(masked_docs[lb["doc_id"]]["raw"], lb["field_path"])
        if lb["value"] in text:
            if len(fn_samples[t]) < MAX_SAMPLES:
                i = text.index(lb["value"])
                fn_samples[t].append(
                    {
                        "doc_id": lb["doc_id"],
                        "field_path": lb["field_path"],
                        "value": lb["value"],
                        "context": context(text, i, i + len(lb["value"])),
                    }
                )
            continue
        rec_hit[t] += 1
        hits = log_by_key.get((lb["doc_id"], lb["field_path"], value_hmac(key, lb["value"])), [])
        if hits:
            type_checked[t] += 1
            if any(h["pii_type"] == t for h in hits):
                type_match[t] += 1
            else:
                type_mismatch.append(
                    {
                        "doc_id": lb["doc_id"],
                        "field_path": lb["field_path"],
                        "label_type": t,
                        "mask_types": sorted({h["pii_type"] for h in hits}),
                    }
                )

    # 정밀도 (mask_log 기준)
    pred_total: dict[str, int] = defaultdict(int)
    pred_tp: dict[str, int] = defaultdict(int)
    fp_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for h in mask_log:
        t = h["pii_type"]
        pred_total[t] += 1
        if (h["doc_id"], h["field_path"], h["value_hmac"]) in label_keys:
            pred_tp[t] += 1
        elif len(fp_samples[t]) < MAX_SAMPLES:
            text = get_field(original_docs[h["doc_id"]]["raw"], h["field_path"])
            fp_samples[t].append(
                {
                    "doc_id": h["doc_id"],
                    "field_path": h["field_path"],
                    "value": text[h["start"] : h["end"]],
                    "context": context(text, h["start"], h["end"]),
                }
            )

    def block(total: dict[str, int], ok: dict[str, int]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "all": {
                "value": ratio(sum(ok.values()), sum(total.values())),
                "ok": sum(ok.values()),
                "total": sum(total.values()),
            }
        }
        for t in PII_TYPES:
            out[t] = {"value": ratio(ok[t], total[t]), "ok": ok[t], "total": total[t]}
        return out

    return {
        "recall": block(rec_total, rec_hit),
        "type_agreement": block(type_checked, type_match),
        "precision": block(pred_total, pred_tp),
        "counts": {
            "labels": len(labels),
            "mask_log": len(mask_log),
            "false_negatives": sum(rec_total.values()) - sum(rec_hit.values()),
            "false_positives": sum(pred_total.values()) - sum(pred_tp.values()),
        },
        "fn_samples": {t: fn_samples[t] for t in PII_TYPES if fn_samples[t]},
        "fp_samples": {t: fp_samples[t] for t in PII_TYPES if fp_samples[t]},
        "type_mismatch_samples": type_mismatch[:MAX_SAMPLES],
    }


def _overlaps(s1: int, e1: int, s2: int, e2: int) -> bool:
    return s1 < e2 and s2 < e1


def judge_label(lb: dict[str, Any], spans: list[tuple[str, int, int]]) -> str:
    """hit / partial / wrong_type / miss (모듈 docstring 참고)."""
    s, e = lb["start"], lb["end"]
    over = [(t, ps, pe) for t, ps, pe in spans if _overlaps(s, e, ps, pe)]
    if not over:
        return "miss"
    if any(t == lb["pii_type"] and ps <= s and pe >= e for t, ps, pe in over):
        return "hit"
    # find_pii 구간끼리는 겹치지 않으므로 겹친 길이의 합 = 덮인 길이
    covered = sum(min(e, pe) - max(s, ps) for _, ps, pe in over)
    return "wrong_type" if covered >= e - s else "partial"


def _block(total: dict[str, int], ok: dict[str, int]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "all": {
            "value": ratio(sum(ok.values()), sum(total.values())),
            "ok": sum(ok.values()),
            "total": sum(total.values()),
        }
    }
    for t in PII_TYPES:
        out[t] = {"value": ratio(ok[t], total[t]), "ok": ok[t], "total": total[t]}
    return out


def evaluate_stress(cases: list[dict[str, Any]]) -> dict[str, Any]:
    rec_total: dict[str, int] = defaultdict(int)
    rec_hit: dict[str, int] = defaultdict(int)
    pred_total: dict[str, int] = defaultdict(int)
    pred_tp: dict[str, int] = defaultdict(int)
    outcomes: dict[str, int] = defaultdict(int)
    fp_kinds: dict[str, int] = defaultdict(int)
    variants: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    fn_samples: list[dict[str, Any]] = []
    fp_samples: list[dict[str, Any]] = []

    for c in cases:
        text, labels, variant = c["text"], c["labels"], c["variant"]
        spans = find_pii(text)
        masked, _ = mask_text(text)
        v = variants[variant]
        v["cases"] += 1
        for lb in labels:
            t = lb["pii_type"]
            outcome = judge_label(lb, spans)
            outcomes[outcome] += 1
            rec_total[t] += 1
            v["labels"] += 1
            v[outcome] += 1
            if outcome == "hit":
                rec_hit[t] += 1
                continue
            fn_samples.append(
                {
                    "case_id": c["case_id"],
                    "variant": variant,
                    "pii_type": t,
                    "outcome": outcome,
                    "value": lb["value"],
                    "text": text,
                    "masked": masked,
                }
            )
        for t, s, e in spans:
            pred_total[t] += 1
            v["pred"] += 1
            touched = [lb for lb in labels if _overlaps(s, e, lb["start"], lb["end"])]
            if any(lb["pii_type"] == t for lb in touched):
                pred_tp[t] += 1
                v["pred_tp"] += 1
                continue
            kind = "wrong_type" if touched else "no_label"
            fp_kinds[kind] += 1
            v["fp"] += 1
            fp_samples.append(
                {
                    "case_id": c["case_id"],
                    "variant": variant,
                    "pii_type": t,
                    "kind": kind,
                    "value": text[s:e],
                    "text": text,
                    "masked": masked,
                }
            )

    by_variant: dict[str, Any] = {}
    for name in sorted(variants):
        v = variants[name]
        by_variant[name] = {
            "cases": v["cases"],
            "recall": ratio(v["hit"], v["labels"]),
            "hit": v["hit"],
            "partial": v["partial"],
            "wrong_type": v["wrong_type"],
            "miss": v["miss"],
            "labels": v["labels"],
            "precision": ratio(v["pred_tp"], v["pred"]),
            "pred": v["pred"],
            "fp": v["fp"],
        }

    return {
        "recall": _block(rec_total, rec_hit),
        "precision": _block(pred_total, pred_tp),
        "by_variant": by_variant,
        "counts": {
            "cases": len(cases),
            "pii_cases": sum(1 for c in cases if c["labels"]),
            "negative_cases": sum(1 for c in cases if not c["labels"]),
            "labels": sum(rec_total.values()),
            "predicted_spans": sum(pred_total.values()),
            "hit": outcomes["hit"],
            "partial": outcomes["partial"],
            "wrong_type": outcomes["wrong_type"],
            "miss": outcomes["miss"],
            "false_positives": sum(fp_kinds.values()),
            "fp_no_label": fp_kinds["no_label"],
            "fp_wrong_type": fp_kinds["wrong_type"],
        },
        "fn_samples": fn_samples,
        "fp_samples": fp_samples,
    }


def _print_block(name: str, b: dict[str, Any]) -> None:
    print(f"\n[{name}]")
    for k, v in b.items():
        val = "-" if v["value"] is None else f"{v['value']:.4f}"
        print(f"  {k:<12} {val}  ({v['ok']}/{v['total']})")


def result_path(dataset: str, version: str = VERSION) -> Path:
    return RESULTS / f"masking_{version}_{dataset}.json"


def main_stress(dataset: str, stress_file: Path, out: Path) -> int:
    result = {
        "version": VERSION,
        "dataset": dataset,
        "inputs": {
            dataset: stress_file.relative_to(ROOT).as_posix()
            if stress_file.is_relative_to(ROOT)
            else str(stress_file)
        },
        **evaluate_stress(read_jsonl(stress_file)),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    print(f"counts: {json.dumps(result['counts'], ensure_ascii=False)}")
    _print_block("recall", result["recall"])
    _print_block("precision", result["precision"])
    print("\n[by_variant]  recall (hit/partial/wrong_type/miss)  precision (fp)")
    for name, v in result["by_variant"].items():
        rec = "-" if v["recall"] is None else f"{v['recall']:.4f}"
        prec = "-" if v["precision"] is None else f"{v['precision']:.4f}"
        outcome = f"{v['hit']}/{v['partial']}/{v['wrong_type']}/{v['miss']}"
        print(f"  {name:<30} {rec:>6} ({outcome:<9}) {prec:>6} (fp {v['fp']})")
    print(f"\n[fn_samples] {len(result['fn_samples'])}")
    for r in result["fn_samples"]:
        print(f"  {r['case_id']} {r['variant']} {r['outcome']}: {r['value']!r}")
        print(f"    text:   {r['text']}")
        print(f"    masked: {r['masked']}")
    print(f"\n[fp_samples] {len(result['fp_samples'])}")
    for r in result["fp_samples"]:
        print(f"  {r['case_id']} {r['variant']} {r['kind']}->{r['pii_type']}: {r['value']!r}")
        print(f"    text:   {r['text']}")
        print(f"    masked: {r['masked']}")
    print(f"\n저장: {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PII 마스킹 평가")
    parser.add_argument("--dataset", choices=("corpus", *STRESS_FILES), default="corpus")
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--mask-dir", type=Path, default=MASK_DIR)
    parser.add_argument("--load-docs", type=Path, default=LOAD_DOCS)
    parser.add_argument("--stress-file", type=Path, default=None, help="기본: dataset별 경로")
    parser.add_argument("--out", type=Path, default=None, help="기본: dataset별 결과 경로")
    args = parser.parse_args(argv)

    if args.dataset in STRESS_FILES:
        src = args.stress_file or STRESS_FILES[args.dataset]
        return main_stress(args.dataset, src, args.out or result_path(args.dataset))
    args.out = args.out or result_path("corpus")

    key = IngestSettings().require_pii_hash_key()
    labels = read_jsonl(args.labels)
    masked = {d["doc_id"]: d for d in read_jsonl(args.mask_dir / "documents.jsonl")}
    mask_log = read_jsonl(args.mask_dir / "mask_log.jsonl")
    original = {d["doc_id"]: d for d in read_jsonl(args.load_docs)}

    result = {
        "version": VERSION,
        "dataset": "corpus",
        "inputs": {
            "labels": args.labels.relative_to(ROOT).as_posix()
            if args.labels.is_relative_to(ROOT)
            else str(args.labels),
            "mask_dir": args.mask_dir.relative_to(ROOT).as_posix()
            if args.mask_dir.is_relative_to(ROOT)
            else str(args.mask_dir),
        },
        **evaluate(labels, masked, mask_log, original, key),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    print(f"counts: {json.dumps(result['counts'], ensure_ascii=False)}")
    _print_block("recall", result["recall"])
    _print_block("type_agreement", result["type_agreement"])
    _print_block("precision", result["precision"])
    for kind in ("fn_samples", "fp_samples"):
        print(f"\n[{kind}]")
        if not result[kind]:
            print("  (없음)")
        for t, rows in result[kind].items():
            for r in rows:
                print(
                    f"  {t:<12} {r['doc_id']} {r['field_path']}: {r['value']!r} | {r['context']!r}"
                )
    if result["type_mismatch_samples"]:
        print(f"\n[type_mismatch] {result['type_mismatch_samples']}")
    print(f"\n저장: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
