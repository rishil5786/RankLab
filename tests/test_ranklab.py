"""Run: python -m unittest discover tests -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ranklab.bm25 import BM25
from ranklab.data import load_sample, quality_report
from ranklab.fusion import reciprocal_rank_fusion, weighted_fusion
from ranklab.metrics import evaluate_rankings, ndcg_at_k, reciprocal_rank
from ranklab.tfidf import TfidfRetriever

DOCS = ["d1", "d2", "d3"]
TEXTS = [
    "reset your password with a verification code",
    "teams microphone device settings and permissions",
    "password policy requires a strong password and two factor authentication",
]


class TestRetrievers(unittest.TestCase):
    def test_bm25_finds_password_docs(self):
        results = BM25().fit(DOCS, TEXTS).search("forgot password", top_k=2)
        self.assertEqual({d for d, _ in results}, {"d1", "d3"})

    def test_tfidf_finds_microphone_doc(self):
        results = TfidfRetriever().fit(DOCS, TEXTS).search("microphone not working")
        self.assertEqual(results[0][0], "d2")

    def test_unknown_query_returns_empty(self):
        self.assertEqual(BM25().fit(DOCS, TEXTS).search("zebra quantum"), [])


class TestFusion(unittest.TestCase):
    def test_rrf_rewards_agreement(self):
        fused = reciprocal_rank_fusion(
            [[("a", 9), ("b", 8)], [("b", 5), ("a", 4), ("c", 1)]]
        )
        self.assertEqual({d for d, _ in fused[:2]}, {"a", "b"})

    def test_weighted_fusion_alpha(self):
        fused = weighted_fusion([("a", 10), ("b", 0)], [("b", 10), ("a", 0)], alpha=1.0)
        self.assertEqual(fused[0][0], "a")


class TestMetrics(unittest.TestCase):
    def test_reciprocal_rank(self):
        self.assertEqual(reciprocal_rank(["x", "y", "z"], {"y"}), 0.5)

    def test_ndcg_perfect_ranking_is_one(self):
        self.assertAlmostEqual(ndcg_at_k(["a", "b"], {"a": 2, "b": 1}, 10), 1.0)

    def test_evaluate_rankings(self):
        out = evaluate_rankings({"q": ["a", "b"]}, {"q": {"a": 1}})
        self.assertEqual(out["mrr@10"], 1.0)
        self.assertEqual(out["queries"], 1)


class TestSampleData(unittest.TestCase):
    def test_quality_report_clean(self):
        doc_ids, texts, _t, queries, qrels = load_sample()
        report = quality_report(doc_ids, texts, queries, qrels)
        self.assertEqual(report["empty_documents"], 0)
        self.assertEqual(report["qrels_pointing_to_missing_docs"], 0)


if __name__ == "__main__":
    unittest.main()
