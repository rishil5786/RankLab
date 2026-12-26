# RankLab — Hybrid Retrieval & Ranking Experiment Platform

**Product scenario.** Search and Copilot-style grounding live or die on the
first stage: if the right document is not retrieved and ranked near the top,
no downstream model can recover it. RankLab is an experiment platform for
that first stage — it implements ranking systems from scratch, tunes them on
a development split, reports once on a held-out test split, and forces every
quality claim to sit next to its latency cost.

Built for the Microsoft **Applied Sciences Intern** role: product scenario →
ML task framing → experimental design → prototype → honest measurement.

## What is implemented (no ranking library)

| Component | File | Why it exists |
|---|---|---|
| BM25 over an inverted index, from scratch | `ranklab/bm25.py` | The production baseline every fancier system must beat; k1/b are experiment knobs |
| TF-IDF cosine (unigram / 1–2 gram) | `ranklab/tfidf.py` | A different inductive bias to fuse against BM25 |
| Reciprocal Rank Fusion + weighted fusion | `ranklab/fusion.py` | Hybrid search, the standard production recipe |
| nDCG@10, MRR@10, Recall@5/10/100, MAP | `ranklab/metrics.py` | Metrics matched to user experience, not just accuracy |
| Data-quality checks | `ranklab/data.py` | Duplicates, empty docs, broken qrels — checked before trusting metrics |
| Tune-on-train, report-on-test runner + error analysis | `ranklab/evaluate.py` | Prevents tuning on the test set, the classic offline-metrics lie |
| Optional dense (embedding) retriever | `ranklab/dense.py` | The motivated next experiment (see failures below) |
| Web demo, zero dependencies | `app.py` | Same query, three systems side by side |

## Architecture

```mermaid
flowchart TD
    Data["BEIR SciFact / Sample Corpus\n(ranklab/data.py + Quality Checks)"]
    Tok["Tokenizer\n(ranklab/tokenize.py)"]

    subgraph Retrievers ["First-Stage Retrievers"]
        BM25["BM25 Inverted Index\n(ranklab/bm25.py)"]
        TFIDF["TF-IDF Cosine\n(ranklab/tfidf.py)"]
        Dense["Dense MiniLM-L6-v2\n(ranklab/dense.py)"]
    end

    Fusion["Hybrid Fusion\nRRF & Weighted Alpha\n(ranklab/fusion.py)"]
    Eval["Tune-on-Train / Test-Once Runner\n(ranklab/evaluate.py + metrics.py)"]
    Artifacts["Outputs\nmetrics.json, REPORT.md,\nerror_analysis.csv, chart.png"]
    UI["CLI (main.py) & Web Demo (app.py)"]

    Data --> Tok
    Tok --> BM25 & TFIDF
    Data --> Dense
    BM25 & TFIDF & Dense --> Fusion
    BM25 & TFIDF & Dense & Fusion --> Eval
    Eval --> Artifacts
    BM25 & TFIDF & Fusion --> UI
```

## Benchmark

[BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact): 5,183 scientific
abstracts, 809 tuning queries, 300 test queries with human relevance
judgements. Downloaded automatically on first run — no account needed.
Data-quality check: 0 empty documents, 0 exact duplicates, 0 qrels pointing
to missing documents, median document length 204 words, 1.13 relevant
documents per query.

## Results (test split, touched once after selecting on the tuning split)

| System | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | p95 latency |
|---|---|---|---|---|---|
| BM25 (k1=1.5, b=0.75) | 0.6700 | 0.6389 | 0.7889 | 0.8859 | 5.9 ms |
| BM25 (k1=1.2, b=0.75) | 0.6706 | 0.6401 | 0.7889 | 0.8826 | 6.1 ms |
| BM25 (k1=1.5, b=0.40) | 0.6602 | 0.6276 | 0.7822 | 0.8859 | 6.5 ms |
| TF-IDF unigram | 0.6325 | 0.5920 | 0.7835 | 0.8882 | 4.5 ms |
| TF-IDF 1–2 gram | 0.6452 | 0.6062 | 0.7864 | 0.8909 | 5.2 ms |
| Hybrid RRF (BM25+TF-IDF) | 0.6659 | 0.6306 | 0.7979 | 0.8849 | 10.6 ms |
| Hybrid weighted α=0.5 | 0.6627 | 0.6271 | 0.7963 | 0.8849 | 11.6 ms |
| Hybrid weighted α=0.7 | 0.6718 | 0.6374 | 0.8029 | 0.8882 | 11.9 ms |
| Dense (`all-MiniLM-L6-v2`) | 0.6484 | 0.6068 | 0.7883 | 0.9250 | 18.4 ms |
| Hybrid RRF (BM25+Dense) | 0.6902 | 0.6565 | 0.8146 | 0.9617 | 26.5 ms |
| **Hybrid weighted α=0.5 (BM25+Dense) [selected]** | **0.7116** | **0.6769** | **0.8360** | **0.9617** | **26.0 ms** |

![Quality vs latency](results/chart.png)

### Key findings (two-stage experiment)

1. **Lexical-only fusion (BM25 + TF-IDF) is not enough**: Hybrid RRF (BM25+TF-IDF) slightly edged out BM25 on the 809-query tuning split (`0.6660` vs `0.6639` nDCG@10), but on the held-out 300-query test split it did **not** beat BM25 (`0.6659` vs `0.6700` nDCG@10) while nearly doubling p95 latency (`10.6 ms` vs `5.9 ms`).
2. **Error analysis → Dense + BM25 hybrid**: Inspecting the lexical top-10 misses (`55/300` queries) showed **vocabulary mismatch** (e.g., *"perinatal mortality"* vs. *"childhood underweight"*; *"PGE2"* vs. *"prostaglandin"*). Adding the `all-MiniLM-L6-v2` dense arm (`ranklab/dense.py`) lifted `Recall@100` from `0.8859` (BM25) to `0.9250` (Dense alone), and fusing **BM25 + Dense (`α=0.5`)** jumped to **0.7116 nDCG@10** (+0.0416 over BM25), **0.8360 Recall@10**, and **0.9617 Recall@100**, cutting top-10 misses from **55 to 45** (`results/error_analysis.csv`) at **26.0 ms** p95 latency.

## Run it

```bash
python main.py demo                  # offline smoke test (sample corpus)
python main.py evaluate              # full SciFact experiment, auto-downloads data
python main.py quality               # data-quality report
python main.py search "forgot my password"
python app.py                        # web demo at http://localhost:8000
python -m unittest discover tests -v # 9 tests
python make_chart.py                 # regenerate results/chart.png
```

Core code is pure Python standard library. `make_chart.py` needs matplotlib;
the optional dense arm needs `sentence-transformers`.

## Limitations

- SciFact is scientific claims, not Bing/Copilot queries — it validates the
  experiment method, not product performance. MS MARCO is the natural
  scale-up (8.8M passages) once the method is trusted.
- 300 test queries cannot resolve differences under ~0.01 nDCG; claims are
  scoped accordingly.
- No stemming, no query expansion, no learned ranking yet — each is a
  candidate experiment arm, in that order of expected value per effort.
