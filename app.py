#!/usr/bin/env python3
"""Zero-dependency web demo:  python app.py  ->  http://localhost:8000

Searches the built-in product-support sample corpus with BM25 / TF-IDF /
hybrid side by side, so the difference between systems is visible, not just
a number in a table.
"""
import html
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from ranklab.bm25 import BM25
from ranklab.data import load_sample
from ranklab.fusion import HybridRetriever
from ranklab.tfidf import TfidfRetriever

DOC_IDS, TEXTS, TITLES, _Q, _QR = load_sample()
_BM25 = BM25().fit(DOC_IDS, TEXTS)
_TFIDF = TfidfRetriever().fit(DOC_IDS, TEXTS)
SYSTEMS = {
    "BM25": _BM25,
    "TF-IDF": _TFIDF,
    "Hybrid (RRF)": HybridRetriever(_BM25, _TFIDF, "rrf"),
}
SNIPPETS = dict(zip(DOC_IDS, TEXTS))

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<title>RankLab demo</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem}}
.cols{{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem}}
.card{{border:1px solid #ddd;border-radius:10px;padding:1rem}}
input{{width:70%;padding:.6rem;font-size:1rem}}button{{padding:.6rem 1.2rem;font-size:1rem}}
small{{color:#666}}</style></head><body>
<h1>RankLab</h1><p>Same query, three ranking systems. Which list would you ship?</p>
<form><input name="q" value="{q}" placeholder="e.g. forgot my password">
<button>Search</button></form>{results}</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        query = parse_qs(urlparse(self.path).query).get("q", [""])[0]
        results = ""
        if query:
            cols = []
            for name, system in SYSTEMS.items():
                items = "".join(
                    f"<li><b>{html.escape(TITLES.get(d, d))}</b> "
                    f"<small>{score:.3f}</small><br>"
                    f"<small>{html.escape(SNIPPETS[d][:140])}...</small></li>"
                    for d, score in system.search(query, top_k=5)
                )
                cols.append(f"<div class='card'><h3>{name}</h3><ol>{items}</ol></div>")
            results = f"<div class='cols'>{''.join(cols)}</div>"
        body = PAGE.format(q=html.escape(query, quote=True), results=results)
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *_args):
        pass


if __name__ == "__main__":
    print("RankLab demo at http://localhost:8000")
    HTTPServer(("localhost", 8000), Handler).serve_forever()
