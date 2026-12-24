#!/usr/bin/env python3
"""RankLab CLI.

  python main.py demo                 # offline smoke test on the sample corpus
  python main.py evaluate             # full BEIR SciFact experiment (auto-downloads)
  python main.py search "your query"  # search the sample corpus
  python main.py search --scifact "vitamin D deficiency and bone density"
  python main.py quality              # data-quality report for SciFact test split
"""
import argparse
import json

from ranklab.bm25 import BM25
from ranklab.data import load_beir, load_sample, quality_report
from ranklab.evaluate import build_systems, run_experiment, run_system
from ranklab.fusion import HybridRetriever
from ranklab.tfidf import TfidfRetriever


def cmd_demo(_args):
    doc_ids, texts, _titles, queries, qrels = load_sample()
    print("Sample corpus (smoke test only — not a benchmark result)\n")
    for name, system in build_systems(doc_ids, texts, include_dense=False).items():
        metrics, _ = run_system(system, queries, qrels)
        print(f"{name:32s} nDCG@10={metrics['ndcg@10']:.4f}  MRR@10={metrics['mrr@10']:.4f}")


def cmd_evaluate(_args):
    run_experiment(lambda split: load_beir("scifact", split), "BEIR SciFact")


def cmd_quality(_args):
    doc_ids, texts, _titles, queries, qrels = load_beir("scifact", "test")
    print(json.dumps(quality_report(doc_ids, texts, queries, qrels), indent=2))


def cmd_search(args):
    if args.scifact:
        doc_ids, texts, titles, _q, _qr = load_beir("scifact", "test")
    else:
        doc_ids, texts, titles, _q, _qr = load_sample()
    bm25 = BM25().fit(doc_ids, texts)
    tfidf = TfidfRetriever().fit(doc_ids, texts)
    systems = {
        "bm25": bm25,
        "tfidf": tfidf,
        "hybrid": HybridRetriever(bm25, tfidf, "rrf"),
    }
    for rank, (doc_id, score) in enumerate(
        systems[args.system].search(args.query, top_k=args.top_k), start=1
    ):
        print(f"{rank:2d}. [{score:.4f}] {titles.get(doc_id, doc_id)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RankLab")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo").set_defaults(fn=cmd_demo)
    sub.add_parser("evaluate").set_defaults(fn=cmd_evaluate)
    sub.add_parser("quality").set_defaults(fn=cmd_quality)
    p = sub.add_parser("search")
    p.add_argument("query")
    p.add_argument("--system", choices=["bm25", "tfidf", "hybrid"], default="hybrid")
    p.add_argument("--scifact", action="store_true", help="search SciFact instead of sample")
    p.add_argument("--top-k", type=int, default=5)
    p.set_defaults(fn=cmd_search)
    args = parser.parse_args()
    args.fn(args)
