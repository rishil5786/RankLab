"""Hybrid fusion of ranked lists: Reciprocal Rank Fusion and weighted scores."""


def reciprocal_rank_fusion(
    rankings: list[list[tuple[str, float]]], k: int = 60, top_k: int = 100
) -> list[tuple[str, float]]:
    """RRF needs no score calibration between systems, which is why it is the
    default hybrid in production search stacks."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, (doc_id, _score) in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]


def weighted_fusion(
    ranking_a: list[tuple[str, float]],
    ranking_b: list[tuple[str, float]],
    alpha: float = 0.5,
    top_k: int = 100,
) -> list[tuple[str, float]]:
    """Min-max normalise each system's scores, then blend with weight alpha.
    Included as an experiment arm: it can beat RRF, but only after tuning alpha
    on a dev split, and it breaks when score distributions drift."""

    def normalised(ranking):
        if not ranking:
            return {}
        vals = [s for _, s in ranking]
        lo, hi = min(vals), max(vals)
        span = (hi - lo) or 1.0
        return {d: (s - lo) / span for d, s in ranking}

    a, b = normalised(ranking_a), normalised(ranking_b)
    docs = set(a) | set(b)
    blended = {d: alpha * a.get(d, 0.0) + (1 - alpha) * b.get(d, 0.0) for d in docs}
    return sorted(blended.items(), key=lambda kv: kv[1], reverse=True)[:top_k]


class HybridRetriever:
    """Wraps two retrievers so the evaluator treats a hybrid like any system."""

    def __init__(self, retriever_a, retriever_b, method: str = "rrf", alpha: float = 0.5):
        self.a, self.b, self.method, self.alpha = retriever_a, retriever_b, method, alpha

    def search(self, query: str, top_k: int = 100) -> list[tuple[str, float]]:
        ra = self.a.search(query, top_k=top_k)
        rb = self.b.search(query, top_k=top_k)
        if self.method == "rrf":
            return reciprocal_rank_fusion([ra, rb], top_k=top_k)
        return weighted_fusion(ra, rb, alpha=self.alpha, top_k=top_k)
