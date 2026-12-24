#!/usr/bin/env python3
"""Chart from results/metrics.json -> results/chart.png (needs matplotlib)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
data = json.loads((root / "results" / "metrics.json").read_text())
test = data["test_split"]
names = list(test)
ndcg = [test[n]["ndcg@10"] for n in names]
latency = [test[n]["latency_ms_p95"] for n in names]

fig, ax1 = plt.subplots(figsize=(10.5, 5.5))
bars = ax1.barh(names, ndcg, color="#2563eb", alpha=0.85)
ax1.set_xlabel("nDCG@10 (SciFact test, 300 queries)")
ax1.set_xlim(0.55, 0.76)
for bar, value in zip(bars, ndcg):
    ax1.text(value + 0.002, bar.get_y() + bar.get_height() / 2, f"{value:.4f}", va="center")
ax2 = ax1.twiny()
ax2.scatter(latency, names, color="#dc2626", zorder=5, label="p95 latency (ms)")
ax2.set_xlabel("p95 latency per query (ms, red dots)")
ax1.set_title("RankLab: ranking quality vs latency (BEIR SciFact test)")
fig.tight_layout()
fig.savefig(root / "results" / "chart.png", dpi=160)
print("Wrote results/chart.png")
