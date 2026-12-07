"""적재 파이프라인 CLI.

    uv run python -m ingest.run --step load
    uv run python -m ingest.run --step mask
    uv run python -m ingest.run --step chunk
    uv run python -m ingest.run --step embed   # knowledge 테이블 필요: scripts/pg_init_knowledge.py
    uv run python -m ingest.run --step extract [--doc-ids-file PATH] [--dry-run] [--limit N]
        # --dry-run 결과는 05_extract/_dryrun/{YYYYMMDD_HHMMSS}.json에도 저장 (청크별 견적 포함)
    uv run python -m ingest.run --step normalize [--doc-ids-file PATH]
    uv run python -m ingest.run --step graph_world   # Neo4j 제약 필요: scripts/neo4j_init.py
    uv run python -m ingest.run --step graph_load [--reset-extracted]   # graph_world 이후
    uv run python -m ingest.run --step graph_check [--check-date D --check-group G --check-error C]
    uv run python -m ingest.run --step all

단계는 `@step(name, out_subdir)`으로 등록한다. 등록 순서가 `all`의 실행 순서다.
--doc-ids-file은 extract·normalize, --dry-run·--limit은 extract,
--reset-extracted는 graph_load, --check-*는 graph_check 전용 옵션이다.
"""

import argparse
import json
import logging
import statistics
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from common.db import PostgresConnectionError
from common.graphdb import Neo4jConnectionError
from ingest.chunking import chunk_document, dedup, render
from ingest.config import IngestSettings, get_ingest_settings
from ingest.graph_world import GraphSetupError
from ingest.loader import load_raw
from ingest.masking import PII_TYPES, mask_document
from ingest.models import SOURCE_TYPES, Chunk, Document

log = logging.getLogger("ingest")


@dataclass(frozen=True)
class RunOptions:
    """CLI 옵션 (extract·normalize·graph_load·graph_check 단계에서 사용)."""

    doc_ids_file: Path | None = None
    dry_run: bool = False
    limit: int | None = None
    reset_extracted: bool = False
    check_date: str | None = None  # graph_check 조회 a 기준일 (기본 CHECK_DATE)
    check_group: str | None = None  # graph_check 조회 a UserGroup (기본 CHECK_GROUP)
    check_error: str | None = None  # graph_check 조회 b 오류 코드 (기본 CHECK_ERROR_CODE)


StepFn = Callable[[IngestSettings, Path, RunOptions], dict[str, Any]]


@dataclass(frozen=True)
class Step:
    name: str
    out_subdir: str
    fn: StepFn  # (settings, out_dir, options) -> 요약


STEPS: dict[str, Step] = {}


def step(name: str, out_subdir: str):
    def register(fn: StepFn):
        if name in STEPS or name == "all":
            raise ValueError(f"step 이름 중복/예약어: {name}")
        STEPS[name] = Step(name, out_subdir, fn)
        return fn

    return register


def write_jsonl(path: Path, rows: Iterable[dict[str, Any] | str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(row if isinstance(row, str) else json.dumps(row, ensure_ascii=False))
            f.write("\n")
            n += 1
    return n


@step("load", "01_load")
def run_load(settings: IngestSettings, out_dir: Path, _opts: RunOptions) -> dict[str, Any]:
    result = load_raw(settings.raw_dir)
    write_jsonl(out_dir / "documents.jsonl", (d.model_dump_json() for d in result.documents))
    write_jsonl(out_dir / "_rejected.jsonl", (r.to_dict() for r in result.rejected))
    for r in result.rejected:
        log.warning("rejected %s line %d (%s): %s", r.source_type, r.line_no, r.doc_id, r.reason)
    return {
        "by_source": result.counts_by_source(),
        "total": len(result.documents),
        "rejected": len(result.rejected),
    }


@step("mask", "02_mask")
def run_mask(settings: IngestSettings, out_dir: Path, _opts: RunOptions) -> dict[str, Any]:
    key = settings.require_pii_hash_key()  # 키가 없으면 산출물을 쓰기 전에 중단
    src = settings.out_dir / STEPS["load"].out_subdir / "documents.jsonl"
    if not src.is_file():
        raise FileNotFoundError(f"load 산출물 없음: {src} (먼저 --step load 실행)")
    masked_docs: list[str] = []
    log_rows: list[dict[str, Any]] = []
    masked_doc_ids: set[str] = set()
    with src.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            masked, hits = mask_document(Document.model_validate_json(line), key)
            masked_docs.append(masked.model_dump_json())
            log_rows += [h.to_dict() for h in hits]
            if hits:
                masked_doc_ids.add(masked.doc_id)
    write_jsonl(out_dir / "documents.jsonl", masked_docs)
    write_jsonl(out_dir / "mask_log.jsonl", log_rows)
    by_type = {t: sum(1 for r in log_rows if r["pii_type"] == t) for t in PII_TYPES}
    return {
        "documents": len(masked_docs),
        "masked_documents": len(masked_doc_ids),
        "masked_total": len(log_rows),
        "by_type": by_type,
    }


def _percentile(values: list[int], q: float) -> int:
    xs = sorted(values)
    return xs[min(len(xs) - 1, round(q * (len(xs) - 1)))]


def _read_documents(path: Path) -> list[Document]:
    with path.open(encoding="utf-8") as f:
        return [Document.model_validate_json(line) for line in f if line.strip()]


@step("chunk", "03_chunk")
def run_chunk(settings: IngestSettings, out_dir: Path, _opts: RunOptions) -> dict[str, Any]:
    src = settings.out_dir / STEPS["mask"].out_subdir / "documents.jsonl"
    if not src.is_file():
        raise FileNotFoundError(f"mask 산출물 없음: {src} (먼저 --step mask 실행)")
    docs = _read_documents(src)
    kept, removed = dedup(render(d) for d in docs)
    chunks = []
    split_docs = 0
    for r in kept:
        doc_chunks = chunk_document(r)
        if len(doc_chunks) > len(r.sections):  # 800토큰 초과로 섹션이 나뉜 문서
            split_docs += 1
        chunks += doc_chunks
    write_jsonl(out_dir / "chunks.jsonl", (c.model_dump_json() for c in chunks))
    write_jsonl(out_dir / "dedup.jsonl", removed)
    tokens = [c.token_count for c in chunks]
    return {
        "input_documents": len(docs),
        "dedup_removed": len(removed),
        "chunks_by_source": {t: sum(1 for c in chunks if c.source_type == t) for t in SOURCE_TYPES},
        "chunks_total": len(chunks),
        "split_documents": split_docs,
        "chunk_tokens": {
            "min": min(tokens, default=0),
            "median": statistics.median(tokens) if tokens else 0,
            "p95": _percentile(tokens, 0.95) if tokens else 0,
            "max": max(tokens, default=0),
        },
    }


def _read_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk.model_validate_json(line) for line in f if line.strip()]


@step("embed", "04_embed")
def run_embed(settings: IngestSettings, out_dir: Path, _opts: RunOptions) -> dict[str, Any]:
    """chunks 테이블 동기화 + 변경된 청크만 임베딩 (knowledge 스키마)."""
    from langfuse import get_client

    from common.db import connect_postgres
    from common.llm import LLMClient
    from common.settings import get_settings
    from ingest.embedding import TE3L, PgKnowledgeStore, sync_and_embed

    src = settings.out_dir / STEPS["chunk"].out_subdir / "chunks.jsonl"
    if not src.is_file():
        raise FileNotFoundError(f"chunk 산출물 없음: {src} (먼저 --step chunk 실행)")
    chunks = _read_chunks(src)

    common = get_settings()
    conn = connect_postgres(common)  # 실패 시 PostgresConnectionError → main에서 종료
    client = LLMClient(common)

    def embed(texts):
        result = client.embed(texts, name="ingest.embed")
        return result.vectors, result.usage

    try:
        with conn:
            summary = sync_and_embed(
                chunks,
                PgKnowledgeStore(conn, TE3L),
                embed,
                dimensions=TE3L.dimensions,
                batch_size=common.llm_embed_batch_size,
                price_usd_per_1m=common.embed_price_usd_per_1m,
                log=log.info,
            )
    finally:
        get_client().flush()  # 짧게 끝나는 CLI라 Langfuse 트레이스를 명시적으로 전송
    summary = {"model": TE3L.key, "table": f"knowledge.{TE3L.table}", **summary}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _read_doc_ids(path: Path) -> set[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and not line.startswith("#")}


def select_chunks(chunks: list[Chunk], opts: RunOptions) -> list[Chunk]:
    if opts.doc_ids_file is not None:
        doc_ids = _read_doc_ids(opts.doc_ids_file)
        chunks = [c for c in chunks if c.doc_id in doc_ids]
    if opts.limit is not None:
        chunks = chunks[: opts.limit]
    return chunks


DRYRUN_SUBDIR = "_dryrun"  # extract --dry-run 결과 저장 위치 (05_extract/_dryrun/)


@step("extract", "05_extract")
def run_extract(settings: IngestSettings, out_dir: Path, opts: RunOptions) -> dict[str, Any]:
    """청크별 LLM 지식 추출 + 항목 단위 검증 + 캐시. --dry-run은 견적만 낸다."""
    from common.schema.world import load_world
    from common.settings import get_settings
    from ingest.extract_prompt import EXTRACT_PROMPT_VERSION, build_system_prompt
    from ingest.extraction import (
        ExtractCache,
        estimate,
        extract_chunks,
        observed_usage,
        summarize,
    )

    src = settings.out_dir / STEPS["chunk"].out_subdir / "chunks.jsonl"
    if not src.is_file():
        raise FileNotFoundError(f"chunk 산출물 없음: {src} (먼저 --step chunk 실행)")
    all_chunks = _read_chunks(src)
    chunks = select_chunks(all_chunks, opts)

    common = get_settings()
    model = common.azure_openai_chat_deployment
    if not model:
        raise ValueError("AZURE_OPENAI_CHAT_DEPLOYMENT가 설정되지 않았습니다 (.env에 추가)")
    system_prompt = build_system_prompt(load_world(settings.world_path))
    cache = ExtractCache(out_dir / "cache", EXTRACT_PROMPT_VERSION, model)
    scope = {
        "prompt_version": EXTRACT_PROMPT_VERSION,
        "model": model,
        "doc_ids_file": opts.doc_ids_file.as_posix() if opts.doc_ids_file else None,
        "limit": opts.limit,
    }

    def cost(usage):
        return usage.cost_usd(common)

    if opts.dry_run:
        # 실측 usage는 선택 범위와 무관하게 캐시 전체(같은 버전·모델)에서 집계한다
        observed = observed_usage(cache, {c.chunk_id: c.source_type for c in all_chunks})
        result = estimate(chunks, system_prompt, cache, cost, observed)
        detail = result.pop("chunks_detail")
        summary = {"dry_run": True, **scope, **result}
        # 콘솔 출력 항목 + 청크별 견적을 저장한다. summary.json(실제 추출 결과)은 건드리지 않는다
        path = out_dir / DRYRUN_SUBDIR / f"{datetime.now():%Y%m%d_%H%M%S}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({**summary, "chunks_detail": detail}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return {**summary, "dryrun_json": path.as_posix()}

    from langfuse import get_client

    from common.llm import LLMClient
    from ingest.extract_prompt import build_messages
    from ingest.extraction import LLMExtraction

    client = LLMClient(common)
    tags = ["ingest.extract", f"extract_prompt:{EXTRACT_PROMPT_VERSION}"]

    def call(chunk: Chunk):
        result = client.chat(
            build_messages(system_prompt, chunk.text),
            LLMExtraction,
            name="ingest.extract",
            reasoning_effort="low",
            tags=tags,
            metadata={"chunk_id": chunk.chunk_id, "prompt_version": EXTRACT_PROMPT_VERSION},
        )
        return result.parsed, result.usage

    try:
        outcomes = extract_chunks(
            chunks, call, cache, concurrency=settings.extract_concurrency, log=log.info
        )
    finally:
        get_client().flush()  # 짧게 끝나는 CLI라 Langfuse 트레이스를 명시적으로 전송
    write_jsonl(out_dir / "extractions.jsonl", (o.to_row() for o in outcomes if o.ok))
    write_jsonl(out_dir / "_rejected.jsonl", (o.to_rejected() for o in outcomes if not o.ok))
    summary = {**scope, **summarize(outcomes, cost)}
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@step("normalize", "06_normalize")
def run_normalize(settings: IngestSettings, out_dir: Path, opts: RunOptions) -> dict[str, Any]:
    """추출 결과의 이름을 world canonical로 치환하고 청크 간 같은 엔티티를 묶는다 (8-1).
    이어서 청크 단위 정책을 정책 단위로 병합하고 개정 관계·유효기간을 확정한다 (8-2)."""
    from common.schema.world import load_world
    from ingest.normalize import normalize
    from ingest.policy_merge import ChunkInfo, merge_policies

    src_dir = settings.out_dir / STEPS["extract"].out_subdir
    src = src_dir / "extractions.jsonl"
    if not src.is_file():
        raise FileNotFoundError(f"extract 산출물 없음: {src} (먼저 --step extract 실행)")
    rows = _read_jsonl(src)
    rejected_path = src_dir / "_rejected.jsonl"
    rejected = _read_jsonl(rejected_path) if rejected_path.is_file() else []
    scope: dict[str, Any] = {"doc_ids_file": None}
    if opts.doc_ids_file is not None:
        doc_ids = _read_doc_ids(opts.doc_ids_file)
        rows = [r for r in rows if r["doc_id"] in doc_ids]
        rejected = [r for r in rejected if r["doc_id"] in doc_ids]
        found = {r["doc_id"] for r in rows} | {r["doc_id"] for r in rejected}
        scope = {
            "doc_ids_file": opts.doc_ids_file.as_posix(),
            "scope_doc_ids": len(doc_ids),
            "doc_ids_without_extraction": sorted(doc_ids - found),
        }

    result = normalize(rows, load_world(settings.world_path))
    write_jsonl(out_dir / "entities.jsonl", result.entities)
    write_jsonl(out_dir / "relations.jsonl", result.relations)
    write_jsonl(out_dir / "policy_relations.jsonl", result.policy_relations)
    write_jsonl(out_dir / "policies.jsonl", result.policies)
    chunks_path = settings.out_dir / STEPS["chunk"].out_subdir / "chunks.jsonl"
    if not chunks_path.is_file():
        raise FileNotFoundError(f"chunk 산출물 없음: {chunks_path} (정책 날짜 검증에 필요)")
    chunks = {
        c["chunk_id"]: ChunkInfo(c["text"], c["created_at"], c["source_type"])
        for c in _read_jsonl(chunks_path)
    }
    merged = merge_policies(result.policies, result.policy_relations, chunks)
    write_jsonl(out_dir / "policies_merged.jsonl", merged.policies)
    write_jsonl(out_dir / "policy_relations_merged.jsonl", merged.relations)
    report = {**scope, "rejected_chunks": len(rejected), **result.report, "policy": merged.report}
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return report


@step("graph_world", "07_graph_world")
def run_graph_world(settings: IngestSettings, out_dir: Path, _opts: RunOptions) -> dict[str, Any]:
    """world.yaml 마스터(System·Team·UserGroup·Permission)와 관계를 Neo4j에 MERGE (8-3)."""
    from common.graphdb import connect_neo4j
    from common.schema.world import load_world
    from ingest.graph_world import (
        compare_counts,
        dependencies_with_owner,
        ensure_constraints,
        graph_counts,
        load_rows,
        world_to_rows,
    )

    rows = world_to_rows(load_world(settings.world_path))
    expected = rows.counts()
    with connect_neo4j() as driver:  # 실패 시 Neo4jConnectionError → main에서 종료
        ensure_constraints(driver)  # 없으면 GraphSetupError (적재 전에 중단)
        load_rows(driver, rows)
        actual = graph_counts(driver)
        vpn = dependencies_with_owner(driver, "VPN")
    table = compare_counts(expected, actual)
    summary = {
        "counts": table,
        "counts_match": all(r["world"] == r["graph"] for r in table),
        "check_vpn_dependencies": vpn,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    for r in table:
        log.info("  %-5s %-10s world=%3d graph=%3d", r["kind"], r["type"], r["world"], r["graph"])
    for r in vpn:
        log.info("  VPN -[DEPENDS_ON*%d]-> %s (담당: %s)", r["depth"], r["system"], r["owner_team"])
    return summary


@step("graph_load", "08_graph_load")
def run_graph_load(settings: IngestSettings, out_dir: Path, opts: RunOptions) -> dict[str, Any]:
    """06_normalize 추출 지식(Error·Solution·Policy·Source)을 Neo4j에 MERGE하고
    world 마스터 노드에 연결한다 (8-4)."""
    from datetime import date

    from common.graphdb import connect_neo4j
    from common.schema.world import load_world
    from ingest import graph_load as gl
    from ingest import graph_world as gw

    norm_dir = settings.out_dir / STEPS["normalize"].out_subdir
    docs_path = settings.out_dir / STEPS["load"].out_subdir / "documents.jsonl"
    names = (
        "entities.jsonl",
        "relations.jsonl",
        "policies_merged.jsonl",
        "policy_relations_merged.jsonl",
    )
    for path in [*(norm_dir / n for n in names), docs_path]:
        if not path.is_file():
            raise FileNotFoundError(f"입력 없음: {path} (먼저 load·normalize 실행)")
    entities, relations, policies, policy_relations = (_read_jsonl(norm_dir / n) for n in names)
    documents = {d["doc_id"]: d for d in _read_jsonl(docs_path)}
    rows = gl.build_rows(
        entities,
        relations,
        policies,
        policy_relations,
        documents,
        gl.master_names(load_world(settings.world_path)),
    )
    expected = rows.expected()

    with connect_neo4j() as driver:  # 실패 시 Neo4jConnectionError → main에서 종료
        gl.ensure_ready(driver)  # 제약·world 노드 없으면 GraphSetupError (적재 전에 중단)
        world_before = gw.graph_counts(driver)
        reset = gl.reset_extracted(driver) if opts.reset_extracted else None
        gl.load_rows(driver, rows)
        actual = gl.graph_counts(driver)
        world_after = gw.graph_counts(driver)
        policies_check = gl.valid_policies(driver, CHECK_GROUP, date.fromisoformat(CHECK_DATE))
        error_check = gl.error_trace(driver, CHECK_ERROR_CODE)

    table = gl.compare_counts(expected, actual)
    summary = {
        "reset_extracted": reset,
        "counts": table,
        "counts_match": all(r["expected"] == r["graph"] for r in table),
        "world_unchanged": world_before == world_after,
        "world_counts": world_after,
        "check_valid_policies": {
            "group": CHECK_GROUP,
            "date": CHECK_DATE,
            "rows": policies_check,
        },
        "check_error_trace": {"code": CHECK_ERROR_CODE, **error_check},
        "report": rows.report,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    log.info("  %-5s %-14s %5s %5s %5s %5s", "kind", "type", "input", "excl", "exp", "graph")
    for r in table:
        log.info(
            "  %-5s %-14s %5d %5d %5d %5d",
            r["kind"],
            r["type"],
            r["input"],
            r["excluded"],
            r["expected"],
            r["graph"],
        )
    log.info("  world 노드·관계 변화 없음: %s", summary["world_unchanged"])
    for x in rows.report["excluded_policies"]:
        log.info(
            "  권한 미해결로 제외된 정책: %s (%s) 권한=%s",
            x["canonical_name"],
            x["policy_id"],
            x["unresolved_permissions"],
        )
    log.info("  [a] %s 기준 '%s' 유효 정책", CHECK_DATE, CHECK_GROUP)
    for r in policies_check:
        log.info(
            "    %s | %s | %s @ %s (%s ~ %s)",
            r["policy"],
            r["effect"],
            r["permission"],
            r["system"],
            r["valid_from"],
            r["valid_to"],
        )
    log.info("  [b] %s 의존 경로·담당 팀", CHECK_ERROR_CODE)
    for r in error_check["dependencies"]:
        log.info("    %s (담당: %s)", " -> ".join(r["path"]), r["owner_team"])
    log.info("  [b] %s 해결법·출처", CHECK_ERROR_CODE)
    for r in error_check["solutions"]:
        log.info("    %s [%s] <- %s %s", r["solution"], r["chunk_id"], r["source_id"], r["title"])
    return {k: summary[k] for k in ("reset_extracted", "counts_match", "world_unchanged")}


# graph_load 확인 Cypher 입력 (완료 기준 a·b)
CHECK_GROUP = "외주"
CHECK_DATE = "2026-12-01"
CHECK_ERROR_CODE = "E-102"


@step("graph_check", "09_graph_check")
def run_graph_check(settings: IngestSettings, out_dir: Path, opts: RunOptions) -> dict[str, Any]:
    """적재된 그래프의 수량·무결성·참고 수치·대표 조회를 점검한다 (8-5). Neo4j 쓰기 없음."""
    from common.graphdb import connect_neo4j
    from common.schema.world import load_world
    from ingest import graph_check as gc
    from ingest import graph_load as gl
    from ingest import graph_world as gw

    on_str = opts.check_date or CHECK_DATE
    on = date.fromisoformat(on_str)
    group = opts.check_group or CHECK_GROUP
    code = opts.check_error or CHECK_ERROR_CODE

    # 기대값: world.yaml, 06_normalize 산출물 (graph_load와 같은 계산)
    world = load_world(settings.world_path)
    world_expected = gw.world_to_rows(world).counts()
    norm_dir = settings.out_dir / STEPS["normalize"].out_subdir
    docs_path = settings.out_dir / STEPS["load"].out_subdir / "documents.jsonl"
    names = (
        "entities.jsonl",
        "relations.jsonl",
        "policies_merged.jsonl",
        "policy_relations_merged.jsonl",
        "report.json",
    )
    for path in [*(norm_dir / n for n in names), docs_path]:
        if not path.is_file():
            raise FileNotFoundError(f"입력 없음: {path} (먼저 load·normalize 실행)")
    entities, relations, policies, policy_relations = (_read_jsonl(norm_dir / n) for n in names[:4])
    norm_report = json.loads((norm_dir / "report.json").read_text(encoding="utf-8"))
    rows = gl.build_rows(
        entities,
        relations,
        policies,
        policy_relations,
        {d["doc_id"]: d for d in _read_jsonl(docs_path)},
        gl.master_names(world),
    )
    extracted_expected: dict[str, dict[str, int]] = {"nodes": {}, "rels": {}}
    for kind, name, n in rows.loaded_counts():
        extracted_expected[kind][name] = n

    with connect_neo4j() as driver:  # 실패 시 Neo4jConnectionError → main에서 종료
        world_actual = gw.graph_counts(driver)
        extracted_actual = gl.graph_counts(driver)
        integrity_raw = gc.integrity_results(driver)
        reference = gc.reference_results(driver)
        policies_a = gc.valid_policies(driver, group, on)
        trace_b = gc.error_trace(driver, code)

    counts = [
        *gc.judge_counts("world", world_expected, world_actual),
        *gc.judge_counts("extracted", extracted_expected, extracted_actual),
    ]
    integrity = gc.judge_integrity(integrity_raw)
    status = gc.overall_status(counts, integrity)
    check = {
        "status": status,
        "scope": {
            "doc_ids_file": norm_report.get("doc_ids_file"),
            "scope_doc_ids": norm_report.get("scope_doc_ids"),
        },
        "counts": counts,
        "integrity": integrity,
        "reference": reference,
        "query_a_valid_policies": {
            "date": on_str,
            "group": group,
            "row_count": len(policies_a),
            "rows": policies_a,
        },
        "query_b_error_trace": {
            "code": code,
            "dependency_row_count": len(trace_b["dependencies"]),
            "solution_row_count": len(trace_b["solutions"]),
            **trace_b,
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "check.json").write_text(
        json.dumps(check, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    log.info("  [수량] %-9s %-5s %-14s %5s %5s  %s", "scope", "kind", "type", "exp", "graph", "")
    for r in counts:
        log.info(
            "  [수량] %-9s %-5s %-14s %5d %5d  %s",
            r["scope"],
            r["kind"],
            r["type"],
            r["expected"],
            r["graph"],
            r["status"],
        )
    for r in integrity:
        log.info("  [무결성] %-32s %4d  %s %s", r["check"], r["value"], r["status"], r["samples"])
    for name, r in reference.items():
        if name == "supersedes":
            log.info("  [참고] SUPERSEDES 추출=%d 추론=%d", r["extracted"], r["inferred"])
        else:
            log.info("  [참고] %-32s %4d  %s", name, r["n"], r["samples"])
    log.info("  [a] %s 기준 '%s' 유효 정책 %d건", on_str, group, len(policies_a))
    for r in policies_a:
        log.info(
            "    %s | %s | %s @ %s (%s ~ %s)",
            r["policy"],
            r["effect"],
            r["permission"],
            r["system"],
            r["valid_from"],
            r["valid_to"],
        )
    log.info("  [b] %s 의존 경로·담당 팀 %d건", code, len(trace_b["dependencies"]))
    for r in trace_b["dependencies"]:
        log.info("    %s (담당: %s)", " -> ".join(r["path"]), r["owner_team"])
    log.info("  [b] %s 해결법·출처 %d건", code, len(trace_b["solutions"]))
    for r in trace_b["solutions"]:
        log.info("    %s [%s] <- %s %s", r["solution"], r["chunk_id"], r["source_id"], r["title"])
    log.info("  [결과] %s", status)
    return {
        "status": status,
        "count_fail": sum(r["status"] == gc.FAIL for r in counts),
        "integrity_fail": sum(r["status"] == gc.FAIL for r in integrity),
    }


def run_step(name: str, settings: IngestSettings, opts: RunOptions | None = None) -> dict[str, Any]:
    s = STEPS[name]
    out_dir = settings.out_dir / s.out_subdir
    started = time.perf_counter()
    summary = s.fn(settings, out_dir, opts or RunOptions())
    summary["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    log.info("[%s] %s -> %s", name, json.dumps(summary, ensure_ascii=False), out_dir.as_posix())
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ingest.run", description="지식 적재 파이프라인")
    parser.add_argument("--step", required=True, choices=[*STEPS, "all"])
    parser.add_argument(
        "--doc-ids-file", type=Path, help="extract·normalize: 대상 doc_id 목록 (줄당 1개)"
    )
    parser.add_argument("--dry-run", action="store_true", help="extract: LLM 호출 없이 견적만")
    parser.add_argument("--limit", type=int, help="extract: 앞에서 N개 청크만")
    parser.add_argument(
        "--reset-extracted",
        action="store_true",
        help="graph_load: origin=extracted 노드·관계와 Source를 지운 뒤 적재 (world 유지)",
    )
    parser.add_argument("--check-date", help=f"graph_check: 조회 a 기준일 (기본 {CHECK_DATE})")
    parser.add_argument("--check-group", help=f"graph_check: 조회 a UserGroup (기본 {CHECK_GROUP})")
    parser.add_argument(
        "--check-error", help=f"graph_check: 조회 b 오류 코드 (기본 {CHECK_ERROR_CODE})"
    )
    args = parser.parse_args(argv)
    opts = RunOptions(
        doc_ids_file=args.doc_ids_file,
        dry_run=args.dry_run,
        limit=args.limit,
        reset_extracted=args.reset_extracted,
        check_date=args.check_date,
        check_group=args.check_group,
        check_error=args.check_error,
    )
    if (opts.dry_run or opts.limit is not None) and args.step != "extract":
        parser.error("--dry-run, --limit은 --step extract에서만 쓸 수 있습니다")
    if opts.doc_ids_file is not None and args.step not in ("extract", "normalize"):
        parser.error("--doc-ids-file은 --step extract·normalize에서만 쓸 수 있습니다")
    if opts.reset_extracted and args.step != "graph_load":
        parser.error("--reset-extracted는 --step graph_load에서만 쓸 수 있습니다")
    checks = (opts.check_date, opts.check_group, opts.check_error)
    if any(c is not None for c in checks) and args.step != "graph_check":
        parser.error(
            "--check-date, --check-group, --check-error는 --step graph_check에서만 쓸 수 있습니다"
        )
    if opts.check_date is not None:
        try:
            date.fromisoformat(opts.check_date)
        except ValueError:
            parser.error(f"--check-date는 YYYY-MM-DD 형식이어야 합니다: {opts.check_date}")
    if opts.limit is not None and opts.limit < 1:
        parser.error("--limit은 1 이상이어야 합니다")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_ingest_settings()
    names = list(STEPS) if args.step == "all" else [args.step]
    try:
        for name in names:
            run_step(name, settings, opts)
    except (PostgresConnectionError, Neo4jConnectionError, GraphSetupError) as exc:
        raise SystemExit(str(exc)) from exc  # 트레이스백 없이 메시지만 출력, exit 1


if __name__ == "__main__":
    main()
