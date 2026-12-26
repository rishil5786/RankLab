# RankLab experiment report — BEIR SciFact

Corpus: 5183 documents. System selected on the tuning split: **Hybrid weighted a=0.5 (BM25+Dense)**.

## Test split results (touched once, after selection)

| System | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | MAP | p95 latency (ms) |
|---|---|---|---|---|---|---|
| BM25 (k1=1.5, b=0.75) | 0.6700 | 0.6389 | 0.7889 | 0.8859 | 0.6313 | 5.9 |
| BM25 (k1=1.2, b=0.75) | 0.6706 | 0.6401 | 0.7889 | 0.8826 | 0.6319 | 6.1 |
| BM25 (k1=1.5, b=0.40) | 0.6602 | 0.6276 | 0.7822 | 0.8859 | 0.6211 | 6.5 |
| TF-IDF unigram | 0.6325 | 0.5920 | 0.7835 | 0.8882 | 0.5846 | 4.5 |
| TF-IDF 1-2gram | 0.6452 | 0.6062 | 0.7864 | 0.8909 | 0.6008 | 5.2 |
| Hybrid RRF (BM25+TF-IDF) | 0.6659 | 0.6306 | 0.7979 | 0.8849 | 0.6226 | 10.6 |
| Hybrid weighted a=0.5 | 0.6627 | 0.6271 | 0.7963 | 0.8849 | 0.6191 | 11.6 |
| Hybrid weighted a=0.7 | 0.6718 | 0.6374 | 0.8029 | 0.8882 | 0.6286 | 11.9 |
| Dense (MiniLM-L6-v2) | 0.6484 | 0.6068 | 0.7883 | 0.9250 | 0.6055 | 18.4 |
| Hybrid RRF (BM25+Dense) | 0.6902 | 0.6565 | 0.8146 | 0.9617 | 0.6519 | 26.5 |
| Hybrid weighted a=0.5 (BM25+Dense) | 0.7116 | 0.6769 | 0.8360 | 0.9617 | 0.6733 | 26.0 |

## How to read this

- nDCG@10 is the headline: it rewards putting the most relevant result first,
  which is what a user of search / Copilot grounding actually experiences.
- Recall@100 is the ceiling for any downstream reranker: a document the first
  stage misses can never be recovered by re-ranking.
- Latency is reported next to quality because a ranking gain that doubles p95
  is a product decision, not a free win.
- `error_analysis.csv` lists the failures of the selected system; the next
  experiment should be motivated by a pattern in that file, not by guessing.
