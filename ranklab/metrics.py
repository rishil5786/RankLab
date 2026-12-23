"""Ranking metrics. qrels: {query_id: {doc_id: relevance_grade}}."""
import math


def reciprocal_rank(ranked_ids: list[str], relevant: set[str]) -> float:
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def recall_at_k(ranked_ids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def ndcg_at_k(ranked_ids: list[str], grades: dict[str, int], k: int) -> float:
    dcg = sum(
        grades.get(doc_id, 0) / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranked_ids[:k], start=1)
    )
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(rank + 1) for rank, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0


def average_precision(ranked_ids: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def evaluate_rankings(
    rankings: dict[str, list[str]], qrels: dict[str, dict[str, int]]
) -> dict[str, float]:
    """Mean metrics over queries that have at least one relevant document."""
    rows = []
    for qid, grades in qrels.items():
        relevant = {d for d, g in grades.items() if g > 0}
        if not relevant or qid not in rankings:
            continue
        ranked = rankings[qid]
        rows.append(
            {
                "mrr@10": reciprocal_rank(ranked[:10], relevant),
                "recall@5": recall_at_k(ranked, relevant, 5),
                "recall@10": recall_at_k(ranked, relevant, 10),
                "recall@100": recall_at_k(ranked, relevant, 100),
                "ndcg@10": ndcg_at_k(ranked, grades, 10),
                "map": average_precision(ranked, relevant),
            }
        )
    if not rows:
        return {}
    out = {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]}
    out["queries"] = len(rows)
    return out
