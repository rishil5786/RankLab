# RankLab — resume bullets, pitch, and interview prep

> Rule before using any of this: run `python main.py evaluate` yourself and be
> able to explain BM25, RRF, and nDCG@10 out loud. A project you cannot defend
> in the interview hurts more than no project.

## Resume bullets (pick 3)

**RankLab — Hybrid Retrieval & Ranking Experiment Platform** (Python)
- Implemented BM25 (inverted index) and TF-IDF retrievers from scratch and
  benchmarked 8 ranking configurations (BM25 variants, TF-IDF uni/bi-gram,
  RRF and weighted hybrid fusion) on BEIR SciFact — 5,183 documents, 809
  tuning / 300 held-out test queries.
- Selected the system on the tuning split and reported once on test
  (nDCG@10, MRR@10, Recall@100, p95 latency); found the hybrid's tuning-split
  gain did not generalise (test nDCG@10 0.666 vs BM25 0.670) and recommended
  against shipping the added complexity at 2x latency.
- Error analysis of 55 failing queries identified vocabulary mismatch as the
  dominant failure mode, motivating a dense-retrieval arm with a pre-stated
  hypothesis; built data-quality checks (duplicates, broken qrels) and a
  zero-dependency web demo comparing systems side by side.

## 2-minute pitch

"Search quality is decided in the first stage — if the right document isn't
retrieved, nothing downstream can fix it. I built RankLab to study that stage
properly. I implemented BM25 and TF-IDF from scratch so every parameter was
an experiment knob, added hybrid fusion, and benchmarked eight configurations
on BEIR SciFact with a strict tune-on-train, report-on-test protocol. The
interesting result was negative: the hybrid won on the tuning split but not
on held-out test, so the right product call was to keep the simpler system.
Then I read the 55 failing queries, found vocabulary mismatch was the main
cause, and that tells me the next experiment is dense retrieval — with the
hypothesis written down before running it."

That last part is the Applied Scientist signal: hypothesis → experiment →
decision, including a decision *not* to ship.

## How this maps to the job description

| JD line | Evidence in RankLab |
|---|---|
| "Analyze and improve performance of advanced algorithms on large-scale datasets" | 8 systems benchmarked on 5,183 docs / 1,109 judged queries; latency measured with quality |
| "Think through product scenarios… fit into ML tasks, design experimental process" | Search/Copilot grounding framed as ranking; tune/report split discipline |
| "Implement prototypes of scalable systems in AI applications" | Inverted-index retrievers, CLI + web demo, optional dense arm |
| "Prepare data… describe actions taken to address data quality problems" | `quality` command: duplicates, empty docs, missing qrel targets |
| "basic knowledge of industry trends" | Hybrid lexical+dense retrieval is the current production recipe; you can discuss where it helps and where it doesn't |

## Likely interview questions — know these cold

1. **How does BM25 work?** Term frequency with saturation (k1), document-length
   normalisation (b), IDF. Why saturation matters vs raw TF-IDF.
2. **Why nDCG@10 and not accuracy?** Ranking is graded and position-sensitive;
   users rarely go past the first screen.
3. **Why tune on train and report on test?** Tuning on test overfits the
   benchmark; your hybrid result is the concrete example.
4. **When does hybrid search help?** When systems fail differently (lexical
   exact-match vs semantic paraphrase). BM25+TF-IDF fail *similarly*, which is
   why your fusion gain was small — BM25+dense should differ more.
5. **How would you scale to 8.8M passages (MS MARCO)?** Inverted index already
   scales lexically; dense side needs ANN (HNSW/FAISS), sharding, and
   candidate generation + reranking instead of scoring everything.
6. **Offline metric improves but users don't click more — what now?**
   Position bias, metric/product mismatch, segment analysis, then an online
   A/B test with guardrail metrics (latency, abandonment).
7. **What would you do next?** Dense arm on the vocabulary-mismatch slice,
   then a cross-encoder reranker over top-100, measuring Recall@100 ceiling
   first.

## 5-day extension plan (only after applying — the posting is already open)

- Day 1: Run everything yourself; push to GitHub with the README + chart.
- Day 2: Dense arm (`pip install sentence-transformers`), BM25+dense RRF,
  compare on the full test set *and* the 55-query failure slice.
- Day 3: Cross-encoder reranking of top-100; report quality vs latency curve.
- Day 4: Query expansion / stemming arm; check if it beats dense on cost.
- Day 5: Write up what changed your mind. Update resume bullets with the
  new numbers only if they are real runs.
