"""Optional dense retrieval arm (semantic embeddings).

Not required for the core experiment. Install with:
    pip install sentence-transformers
Then add it as another system in evaluate.build_systems and fuse it with BM25
via HybridRetriever — that BM25 + dense hybrid is the standard production
recipe, and measuring whether it actually beats BM25 alone on your corpus is
exactly the kind of question this project is built to answer.
"""


class DenseRetriever:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "DenseRetriever needs: pip install sentence-transformers"
            ) from exc
        self.model = SentenceTransformer(model_name)
        self.doc_ids: list[str] = []
        self.embeddings = None

    def fit(self, doc_ids, texts):
        self.doc_ids = list(doc_ids)
        self.embeddings = self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=True
        )
        return self

    def search(self, query: str, top_k: int = 100):
        q = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.embeddings @ q
        order = scores.argsort()[::-1][:top_k]
        return [(self.doc_ids[i], float(scores[i])) for i in order]
