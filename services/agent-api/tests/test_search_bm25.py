"""BM25Searcher: 작은 가짜 코퍼스로 순위, 점수 0 제외, 인덱스 재사용 확인."""

from agent_api.search.bm25 import BM25Searcher
from agent_api.search.types import CorpusChunk

CORPUS = [
    CorpusChunk("D1#0", "D1", "VPN 접속 시 E-102 오류가 뜨면 PC를 재부팅합니다"),
    CorpusChunk("D2#0", "D2", "AD 계정이 잠기면 셀프서비스 포털에서 잠금 해제를 신청합니다"),
    CorpusChunk("D3#0", "D3", "메일 대용량 첨부는 부서장 승인이 필요합니다"),
    CorpusChunk("D3#1", "D3", "메일 용량 초과 시 오래된 메일을 정리합니다"),
    CorpusChunk("D4#0", "D4", "프린터 드라이버를 재설치합니다"),
    CorpusChunk("D5#0", "D5", "DRM 문서 열람 권한은 문서 소유자에게 요청합니다"),
]


def make(corpus=CORPUS):
    calls = []

    def load():
        calls.append(1)
        return corpus

    return BM25Searcher(load), calls


def test_ranks_matching_chunk_first():
    s, _ = make()
    hits = s.search("VPN E-102 오류", k=3)
    assert hits[0].chunk_id == "D1#0" and hits[0].doc_id == "D1"
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_account_lock_query():
    s, _ = make()
    hits = s.search("계정 잠금 해제", k=5)
    assert hits[0].chunk_id == "D2#0"


def test_more_term_overlap_ranks_higher():
    s, _ = make()
    hits = s.search("메일 대용량 첨부 승인", k=5)
    assert [h.chunk_id for h in hits][:2] == ["D3#0", "D3#1"]
    assert hits[0].score > hits[1].score


def test_zero_score_chunks_are_dropped():
    s, _ = make()
    hits = s.search("프린터", k=5)
    assert [h.chunk_id for h in hits] == ["D4#0"]
    assert s.search("전혀없는단어", k=5) == []


def test_empty_query_tokens_return_empty():
    s, _ = make()
    assert s.search("?? !!", k=5) == []


def test_index_built_once_and_reused():
    s, calls = make()
    s.search("VPN", k=1)
    s.search("메일", k=1)
    assert len(calls) == 1


def test_k_limits_results():
    s, _ = make()
    assert len(s.search("메일 문서 VPN 계정 프린터", k=2)) == 2


def test_config_records_params_and_tokenizer():
    s, _ = make()
    cfg = s.config()
    assert cfg["k1"] == 1.5 and cfg["b"] == 0.75 and cfg["corpus_size"] == len(CORPUS)
    assert cfg["tokenizer"]["name"] == "kiwipiepy"
    assert cfg["tokenizer"]["lowercase"] is True
