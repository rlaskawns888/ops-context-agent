# 검색 비교 (k=5)

파일: eval/results/search_hybrid_rrf_k60_n40.json, eval/results/search_hybrid_rrf_graph_k60_n40.json

## 넓은 기준 (wide)

| slice | n | hit@5 hybrid_rrf_k60_n40 | hit@5 hybrid_rrf_graph_k60_n40 | mrr@5 hybrid_rrf_k60_n40 | mrr@5 hybrid_rrf_graph_k60_n40 | coverage@5 hybrid_rrf_k60_n40 | coverage@5 hybrid_rrf_graph_k60_n40 |
|---|---|---|---|---|---|---|---|
| all | 90 | 0.9667 | 0.9889 | 0.9093 | 0.8926 | 0.8444 | 0.8276 |
| qtype=base | 58 | 0.9655 | 0.9828 | 0.9310 | 0.9009 | 0.8661 | 0.8529 |
| qtype=variant | 32 | 0.9688 | 1.0000 | 0.8698 | 0.8776 | 0.8052 | 0.7818 |
| variant_style=alias | 13 | 1.0000 | 1.0000 | 0.9038 | 0.9615 | 0.8333 | 0.8590 |
| variant_style=colloquial | 12 | 1.0000 | 1.0000 | 0.8958 | 0.8750 | 0.8153 | 0.8028 |
| variant_style=symptom | 7 | 0.8571 | 1.0000 | 0.7619 | 0.7262 | 0.7357 | 0.6024 |
| gold_type=multihop | 19 | 0.9474 | 1.0000 | 0.9474 | 0.8553 | 0.8570 | 0.8465 |
| gold_type=official_procedure | 18 | 0.9444 | 0.9444 | 0.9167 | 0.8611 | 0.7963 | 0.7694 |
| gold_type=policy | 17 | 1.0000 | 1.0000 | 0.9559 | 0.9118 | 0.9020 | 0.8039 |
| gold_type=policy_revision | 17 | 1.0000 | 1.0000 | 0.8676 | 1.0000 | 0.8382 | 0.9069 |
| gold_type=tacit_fix | 19 | 0.9474 | 1.0000 | 0.8596 | 0.8465 | 0.8316 | 0.8140 |
| core30 | 30 | 1.0000 | 1.0000 | 0.9667 | 0.9500 | 0.8928 | 0.8467 |

## 엄격 기준 (strict)

| slice | n | hit@5 hybrid_rrf_k60_n40 | hit@5 hybrid_rrf_graph_k60_n40 | mrr@5 hybrid_rrf_k60_n40 | mrr@5 hybrid_rrf_graph_k60_n40 | coverage@5 hybrid_rrf_k60_n40 | coverage@5 hybrid_rrf_graph_k60_n40 |
|---|---|---|---|---|---|---|---|
| all | 90 | 0.9556 | 0.9444 | 0.7430 | 0.7865 | 0.8333 | 0.8611 |
| qtype=base | 58 | 0.9483 | 0.9310 | 0.7807 | 0.8032 | 0.8707 | 0.8793 |
| qtype=variant | 32 | 0.9688 | 0.9688 | 0.6745 | 0.7562 | 0.7656 | 0.8281 |
| variant_style=alias | 13 | 1.0000 | 1.0000 | 0.7115 | 0.8718 | 0.8077 | 0.8462 |
| variant_style=colloquial | 12 | 1.0000 | 1.0000 | 0.6806 | 0.7111 | 0.7917 | 0.9167 |
| variant_style=symptom | 7 | 0.8571 | 0.8571 | 0.5952 | 0.6190 | 0.6429 | 0.6429 |
| gold_type=multihop | 19 | 0.9474 | 1.0000 | 0.7035 | 0.7325 | 0.7368 | 0.8158 |
| gold_type=official_procedure | 18 | 0.8889 | 0.7778 | 0.7222 | 0.6500 | 0.8056 | 0.7500 |
| gold_type=policy | 17 | 1.0000 | 1.0000 | 0.9265 | 0.8824 | 0.9706 | 0.8529 |
| gold_type=policy_revision | 17 | 1.0000 | 1.0000 | 0.6912 | 0.9608 | 0.8235 | 1.0000 |
| gold_type=tacit_fix | 19 | 0.9474 | 0.9474 | 0.6842 | 0.7281 | 0.8421 | 0.8947 |
| core30 | 30 | 0.9667 | 0.9667 | 0.7833 | 0.8667 | 0.8167 | 0.8667 |

## latency

| exp | n | p50_ms | p95_ms |
|---|---|---|---|
| hybrid_rrf_k60_n40 | 100 | 56.6970 | 63.3850 |
| hybrid_rrf_graph_k60_n40 | 100 | 801.3890 | 2234.1210 |

## 문항별 차이 (hit@5)

### 넓은 기준: A=hybrid_rrf_k60_n40 vs B=hybrid_rrf_graph_k60_n40

- A만 (1): Q027
- B만 (3): Q021, Q055, Q064
- 둘 다 실패 (0): -

### 엄격 기준: A=hybrid_rrf_k60_n40 vs B=hybrid_rrf_graph_k60_n40

- A만 (3): Q024, Q025, Q027
- B만 (2): Q002, Q055
- 둘 다 실패 (2): Q021, Q064
