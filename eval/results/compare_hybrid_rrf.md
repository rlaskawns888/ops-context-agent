# 검색 비교 (k=5)

파일: eval/results/search_baseline_vector_te3l.json, eval/results/search_baseline_bm25.json, eval/results/search_hybrid_rrf_k60_n40.json

## 넓은 기준 (wide)

| slice | n | hit@5 baseline_vector_te3l | hit@5 baseline_bm25 | hit@5 hybrid_rrf_k60_n40 | mrr@5 baseline_vector_te3l | mrr@5 baseline_bm25 | mrr@5 hybrid_rrf_k60_n40 | coverage@5 baseline_vector_te3l | coverage@5 baseline_bm25 | coverage@5 hybrid_rrf_k60_n40 |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 90 | 0.9556 | 0.9778 | 0.9667 | 0.8800 | 0.8948 | 0.9093 | 0.7661 | 0.8491 | 0.8444 |
| qtype=base | 58 | 0.9655 | 0.9828 | 0.9655 | 0.8986 | 0.9172 | 0.9310 | 0.7882 | 0.8871 | 0.8661 |
| qtype=variant | 32 | 0.9375 | 0.9688 | 0.9688 | 0.8464 | 0.8542 | 0.8698 | 0.7260 | 0.7802 | 0.8052 |
| variant_style=alias | 13 | 1.0000 | 1.0000 | 1.0000 | 0.9231 | 0.9103 | 0.9038 | 0.8026 | 0.7795 | 0.8333 |
| variant_style=colloquial | 12 | 0.9167 | 1.0000 | 1.0000 | 0.8194 | 0.8472 | 0.8958 | 0.7431 | 0.8194 | 0.8153 |
| variant_style=symptom | 7 | 0.8571 | 0.8571 | 0.8571 | 0.7500 | 0.7619 | 0.7619 | 0.5548 | 0.7143 | 0.7357 |
| gold_type=multihop | 19 | 0.9474 | 1.0000 | 0.9474 | 0.8596 | 0.9211 | 0.9474 | 0.7395 | 0.8667 | 0.8570 |
| gold_type=official_procedure | 18 | 0.9444 | 1.0000 | 0.9444 | 0.9444 | 0.9185 | 0.9167 | 0.8009 | 0.8287 | 0.7963 |
| gold_type=policy | 17 | 1.0000 | 1.0000 | 1.0000 | 0.9265 | 0.9412 | 0.9559 | 0.8627 | 0.8333 | 0.9020 |
| gold_type=policy_revision | 17 | 0.9412 | 1.0000 | 1.0000 | 0.7961 | 0.8627 | 0.8676 | 0.7108 | 0.9216 | 0.8382 |
| gold_type=tacit_fix | 19 | 0.9474 | 0.8947 | 0.9474 | 0.8728 | 0.8333 | 0.8596 | 0.7228 | 0.8000 | 0.8316 |
| core30 | 30 | 1.0000 | 1.0000 | 1.0000 | 0.9611 | 0.9611 | 0.9667 | 0.8444 | 0.8872 | 0.8928 |

## 엄격 기준 (strict)

| slice | n | hit@5 baseline_vector_te3l | hit@5 baseline_bm25 | hit@5 hybrid_rrf_k60_n40 | mrr@5 baseline_vector_te3l | mrr@5 baseline_bm25 | mrr@5 hybrid_rrf_k60_n40 | coverage@5 baseline_vector_te3l | coverage@5 baseline_bm25 | coverage@5 hybrid_rrf_k60_n40 |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 90 | 0.9000 | 0.8778 | 0.9556 | 0.7239 | 0.6591 | 0.7430 | 0.7389 | 0.8167 | 0.8333 |
| qtype=base | 58 | 0.9138 | 0.9138 | 0.9483 | 0.7425 | 0.7305 | 0.7807 | 0.7672 | 0.8793 | 0.8707 |
| qtype=variant | 32 | 0.8750 | 0.8125 | 0.9688 | 0.6901 | 0.5297 | 0.6745 | 0.6875 | 0.7031 | 0.7656 |
| variant_style=alias | 13 | 0.9231 | 0.9231 | 1.0000 | 0.6795 | 0.5897 | 0.7115 | 0.7308 | 0.7692 | 0.8077 |
| variant_style=colloquial | 12 | 0.8333 | 0.8333 | 1.0000 | 0.7083 | 0.5028 | 0.6806 | 0.7500 | 0.7083 | 0.7917 |
| variant_style=symptom | 7 | 0.8571 | 0.5714 | 0.8571 | 0.6786 | 0.4643 | 0.5952 | 0.5000 | 0.5714 | 0.6429 |
| gold_type=multihop | 19 | 0.8421 | 1.0000 | 0.9474 | 0.7018 | 0.5912 | 0.7035 | 0.5526 | 0.8684 | 0.7368 |
| gold_type=official_procedure | 18 | 0.9444 | 0.6667 | 0.8889 | 0.8889 | 0.5417 | 0.7222 | 0.8889 | 0.6111 | 0.8056 |
| gold_type=policy | 17 | 0.9412 | 0.9412 | 1.0000 | 0.8676 | 0.9118 | 0.9265 | 0.8824 | 0.9118 | 0.9706 |
| gold_type=policy_revision | 17 | 0.8824 | 1.0000 | 1.0000 | 0.5088 | 0.6422 | 0.6912 | 0.6765 | 0.9412 | 0.8235 |
| gold_type=tacit_fix | 19 | 0.8947 | 0.7895 | 0.9474 | 0.6535 | 0.6272 | 0.6842 | 0.7105 | 0.7632 | 0.8421 |
| core30 | 30 | 0.9667 | 0.9000 | 0.9667 | 0.8583 | 0.7111 | 0.7833 | 0.7667 | 0.8333 | 0.8167 |

## latency

| exp | n | p50_ms | p95_ms |
|---|---|---|---|
| baseline_vector_te3l | 100 | 53.0740 | 61.1660 |
| baseline_bm25 | 100 | 7.1950 | 12.5290 |
| hybrid_rrf_k60_n40 | 100 | 56.6970 | 63.3850 |

## 문항별 차이 (hit@5)

### 넓은 기준: A=baseline_vector_te3l vs B=baseline_bm25

- A만 (1): Q008
- B만 (3): Q021, Q055, Q060
- 둘 다 실패 (1): Q064

### 넓은 기준: A=baseline_vector_te3l vs B=hybrid_rrf_k60_n40

- A만 (0): -
- B만 (1): Q060
- 둘 다 실패 (3): Q021, Q055, Q064

### 엄격 기준: A=baseline_vector_te3l vs B=baseline_bm25

- A만 (9): Q002, Q008, Q022, Q027, Q063, Q069, Q072, Q078, Q089
- B만 (7): Q001, Q029, Q051, Q055, Q060, Q066, Q075
- 둘 다 실패 (2): Q021, Q064

### 엄격 기준: A=baseline_vector_te3l vs B=hybrid_rrf_k60_n40

- A만 (1): Q002
- B만 (6): Q001, Q029, Q051, Q060, Q066, Q075
- 둘 다 실패 (3): Q021, Q055, Q064
