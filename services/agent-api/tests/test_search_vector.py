"""VectorSearcher: DB·임베딩 가짜 주입, 캐시 적중 시 임베딩 호출 없음, ef_search 기록."""

import hashlib

from agent_api.search.embed_cache import FileEmbeddingCache, cache_key
from agent_api.search.vector import PgVectorStore, VectorSearcher, vector_literal

DEPLOY = "te3l-deploy"


class FakeEmbed:
    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return [[float(len(t)), 1.0] for t in texts]

    @property
    def n_texts(self):
        return sum(len(c) for c in self.calls)


class FakeQuery:
    def __init__(self, rows):
        self.rows = rows
        self.seen: list[tuple[list[float], int]] = []

    def __call__(self, vector, k):
        self.seen.append((vector, k))
        return self.rows[:k]


ROWS = [("A#0", "A", 0.10), ("B#0", "B", 0.25), ("A#1", "A", 0.30)]


def make(tmp_path, rows=ROWS):
    embed, query = FakeEmbed(), FakeQuery(rows)
    s = VectorSearcher(
        embed=embed,
        query=query,
        cache=FileEmbeddingCache(tmp_path / "cache"),
        deployment=DEPLOY,
        ef_search=40,
    )
    return s, embed, query


def test_cache_key_is_sha256_of_question_and_deployment():
    expected = hashlib.sha256(f"질문\n{DEPLOY}".encode()).hexdigest()
    assert cache_key("질문", DEPLOY) == expected
    assert cache_key("질문", "other") != expected


def test_search_converts_distance_to_score_and_ranks(tmp_path):
    s, _, query = make(tmp_path)
    hits = s.search("VPN 오류", k=2)
    assert [(h.chunk_id, h.doc_id, h.rank) for h in hits] == [("A#0", "A", 1), ("B#0", "B", 2)]
    assert abs(hits[0].score - 0.90) < 1e-9
    assert query.seen[0][1] == 2


def test_cache_hit_makes_no_embedding_call(tmp_path):
    s, embed, _ = make(tmp_path)
    s.search("VPN 오류", k=3)
    assert embed.n_texts == 1
    s.search("VPN 오류", k=3)
    assert embed.n_texts == 1

    # 새 인스턴스도 같은 캐시 디렉터리면 호출 없음
    s2, embed2, _ = make(tmp_path)
    s2.search("VPN 오류", k=3)
    assert embed2.n_texts == 0


def test_prepare_batches_only_missing(tmp_path):
    s, embed, _ = make(tmp_path)
    s.search("q1", k=1)
    assert s.missing(["q1", "q2", "q3", "q2"]) == ["q2", "q3"]
    assert s.prepare(["q1", "q2", "q3", "q2"]) == 2
    assert embed.calls[-1] == ["q2", "q3"]
    n = embed.n_texts
    for q in ("q1", "q2", "q3"):
        s.search(q, k=1)
    assert embed.n_texts == n
    assert s.embed_calls == 3


def test_cached_vector_is_used_for_query(tmp_path):
    s, _, query = make(tmp_path)
    s.prepare(["abc"])
    s.search("abc", k=1)
    assert query.seen[0][0] == [3.0, 1.0]


def test_config_records_ef_search_and_model(tmp_path):
    s, _, _ = make(tmp_path)
    cfg = s.config()
    assert cfg["hnsw_ef_search"] == 40
    assert cfg["embedding_deployment"] == DEPLOY
    assert cfg["dimensions"] == 3072 and cfg["distance"] == "cosine"


class FakeCursor:
    def __init__(self, rows):
        self._rows = rows

    def fetchone(self):
        return self._rows[0]

    def fetchall(self):
        return self._rows


class FakeConn:
    def __init__(self):
        self.executed: list[tuple[str, object]] = []
        self.ef = "40"

    def execute(self, query, params=None):
        text = query if isinstance(query, str) else query.as_string(None)
        self.executed.append((text, params))
        if text.startswith("SET hnsw.ef_search"):
            self.ef = text.rsplit("=", 1)[1].strip()
            return FakeCursor([])
        if text == "SHOW hnsw.ef_search":
            return FakeCursor([(self.ef,)])
        return FakeCursor([("A#0", "A", 0.1)])


def test_pg_store_sets_ef_search_and_queries_halfvec():
    conn = FakeConn()
    store = PgVectorStore(conn, ef_search=64)
    assert store.ef_search == 64
    assert conn.executed[0][0] == "SET hnsw.ef_search = 64"
    assert store.query([0.5, 0.25], 5) == [("A#0", "A", 0.1)]
    sql_text, params = conn.executed[-1]
    assert '"knowledge"."chunk_emb_te3l"' in sql_text and "::halfvec" in sql_text
    assert params == {"q": "[0.5,0.25]", "k": 5}


def test_vector_literal():
    assert vector_literal([1, 0.5]) == "[1.0,0.5]"
