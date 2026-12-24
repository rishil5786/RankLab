"""Experiment runner: build systems, tune on the train split, report on test.

The discipline that matters for this role: hyperparameters are chosen on the
train/dev qrels, then the test split is touched once for the final number.
Tuning on test is how offline metrics lie.
"""
import csv
import json
import statistics
import time
from pathlib import Path

from .bm25 import BM25
from .fusion import HybridRetriever
from .metrics import evaluate_rankings
from .tfidf import TfidfRetriever

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def build_systems(doc_ids, doc_texts, include_dense: bool = True) -> dict:
    bm25_default = BM25(k1=1.5, b=0.75).fit(doc_ids, doc_texts)
    bm25_lucene = BM25(k1=1.2, b=0.75).fit(doc_ids, doc_texts)
    bm25_low_b = BM25(k1=1.5, b=0.4).fit(doc_ids, doc_texts)
    tfidf_uni = TfidfRetriever(ngram_max=1).fit(doc_ids, doc_texts)
    tfidf_bi = TfidfRetriever(ngram_max=2).fit(doc_ids, doc_texts)
    systems = {
        "BM25 (k1=1.5, b=0.75)": bm25_default,
        "BM25 (k1=1.2, b=0.75)": bm25_lucene,
        "BM25 (k1=1.5, b=0.40)": bm25_low_b,
        "TF-IDF unigram": tfidf_uni,
        "TF-IDF 1-2gram": tfidf_bi,
        "Hybrid RRF (BM25+TF-IDF)": HybridRetriever(bm25_default, tfidf_uni, "rrf"),
        "Hybrid weighted a=0.5": HybridRetriever(bm25_default, tfidf_uni, "weighted", 0.5),
        "Hybrid weighted a=0.7": HybridRetriever(bm25_default, tfidf_uni, "weighted", 0.7),
    }
    if include_dense:
        try:
            from .dense import DenseRetriever

            dense = DenseRetriever().fit(doc_ids, doc_texts)
            systems["Dense (MiniLM-L6-v2)"] = dense
            systems["Hybrid RRF (BM25+Dense)"] = HybridRetriever(bm25_default, dense, "rrf")
            systems["Hybrid weighted a=0.5 (BM25+Dense)"] = HybridRetriever(
                bm25_default, dense, "weighted", 0.5
            )
        except ImportError:
            pass
    return systems


def run_system(system, queries, qrels, top_k: int = 100):
    rankings, latencies_ms = {}, []
    for qid, text in queries.items():
        start = time.perf_counter()
        results = system.search(text, top_k=top_k)
        latencies_ms.append((time.perf_counter() - start) * 1000)
        rankings[qid] = [doc_id for doc_id, _ in results]
    metrics = evaluate_rankings(rankings, qrels)
    metrics["latency_ms_mean"] = statistics.mean(latencies_ms) if latencies_ms else 0
    metrics["latency_ms_p95"] = (
        sorted(latencies_ms)[int(0.95 * len(latencies_ms))] if latencies_ms else 0
    )
    return metrics, rankings


def run_experiment(load_fn, dataset_name: str) -> dict:
    """load_fn(split) -> (doc_ids, texts, titles, queries, qrels)"""
    doc_ids, texts, titles, train_q, train_qrels = load_fn("train")
    _, _, _, test_q, test_qrels = load_fn("test")
    systems = build_systems(doc_ids, texts)

    print(f"\n== Tuning split (train qrels, {len(train_q)} queries) ==")
    tune_results = {}
    for name, system in systems.items():
        metrics, _ = run_system(system, train_q, train_qrels)
        tune_results[name] = metrics
        print(f"{name:32s} nDCG@10={metrics['ndcg@10']:.4f}  MRR@10={metrics['mrr@10']:.4f}  "
              f"R@100={metrics['recall@100']:.4f}  p95={metrics['latency_ms_p95']:.1f}ms")

    best_name = max(tune_results, key=lambda n: tune_results[n]["ndcg@10"])
    print(f"\nBest on tuning split by nDCG@10: {best_name}")

    print(f"\n== Test split ({len(test_q)} queries) — reported once ==")
    test_results, test_rankings = {}, {}
    for name, system in systems.items():
        metrics, rankings = run_system(system, test_q, test_qrels)
        test_results[name] = metrics
        test_rankings[name] = rankings
        marker = " <- selected on train" if name == best_name else ""
        print(f"{name:32s} nDCG@10={metrics['ndcg@10']:.4f}  MRR@10={metrics['mrr@10']:.4f}  "
              f"R@10={metrics['recall@10']:.4f}  R@100={metrics['recall@100']:.4f}  "
              f"p95={metrics['latency_ms_p95']:.1f}ms{marker}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": dataset_name,
        "documents": len(doc_ids),
        "selected_system": best_name,
        "tuning_split": tune_results,
        "test_split": test_results,
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(payload, indent=2))
    _write_error_analysis(best_name, test_rankings[best_name], test_q, test_qrels, titles)
    _write_report(payload)
    print(f"\nWrote {RESULTS_DIR / 'metrics.json'}, REPORT.md, error_analysis.csv")
    return payload


def _write_error_analysis(system_name, rankings, queries, qrels, titles):
    """Queries where no relevant doc reaches the top 10 — read these before
    proposing the next model change."""
    rows = []
    for qid, grades in qrels.items():
        ranked = rankings.get(qid, [])
        relevant = [d for d, g in grades.items() if g > 0]
        best_rank = min(
            (ranked.index(d) + 1 for d in relevant if d in ranked), default=None
        )
        if best_rank is None or best_rank > 10:
            rows.append(
                {
                    "query_id": qid,
                    "query": queries.get(qid, ""),
                    "best_relevant_rank": best_rank or "not in top-100",
                    "relevant_doc_title": titles.get(relevant[0], "") if relevant else "",
                    "top1_returned_title": titles.get(ranked[0], "") if ranked else "",
                }
            )
    with open(RESULTS_DIR / "error_analysis.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["query_id", "query", "best_relevant_rank",
                        "relevant_doc_title", "top1_returned_title"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Error analysis ({system_name}): {len(rows)} queries with no relevant doc in top 10")


def _write_report(payload: dict):
    lines = [
        f"# RankLab experiment report — {payload['dataset']}",
        "",
        f"Corpus: {payload['documents']} documents. "
        f"System selected on the tuning split: **{payload['selected_system']}**.",
        "",
        "## Test split results (touched once, after selection)",
        "",
        "| System | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | MAP | p95 latency (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in payload["test_split"].items():
        lines.append(
            f"| {name} | {m['ndcg@10']:.4f} | {m['mrr@10']:.4f} | {m['recall@10']:.4f} "
            f"| {m['recall@100']:.4f} | {m['map']:.4f} | {m['latency_ms_p95']:.1f} |"
        )
    lines += [
        "",
        "## How to read this",
        "",
        "- nDCG@10 is the headline: it rewards putting the most relevant result first,",
        "  which is what a user of search / Copilot grounding actually experiences.",
        "- Recall@100 is the ceiling for any downstream reranker: a document the first",
        "  stage misses can never be recovered by re-ranking.",
        "- Latency is reported next to quality because a ranking gain that doubles p95",
        "  is a product decision, not a free win.",
        "- `error_analysis.csv` lists the failures of the selected system; the next",
        "  experiment should be motivated by a pattern in that file, not by guessing.",
    ]
    (RESULTS_DIR / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
