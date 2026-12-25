"""H108: средняя сделка по годам, срок 60 дней, без стопа и со стопом 8 %. argv[1] — папка."""
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
t = pd.read_csv("docs/results/h108/h108_trades.csv"); t = t[(t["h"] == 60) & t["ret"].notna()]
t = t[t["status"] == "закрыта"] if "status" in t else t
a = t[t["stop_name"] == "без стопа"].groupby("year")["ret"].agg(["mean", "size"]); b = t[t["stop_name"] == "8%"].groupby("year")["ret"].mean()
print(a, b)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9aa3b2"})
fig, x = plt.subplots(figsize=(7.4, 5)); k = range(len(a))
for d, v, c, n in ((-.2, a["mean"] * 100, "#2563eb", "без стопа"), (.2, b.reindex(a.index) * 100, "#ea8a1a", "стоп 8 %")):
    q = x.bar([i + d for i in k], v, .38, color=c, label=n); x.bar_label(q, [f"{i:+.1f}" for i in v], padding=3, fontsize=13)
x.axhline(0, color="#64748b", lw=1); x.set_xticks(list(k), [f"{y}\n{n} идей" for y, n in a["size"].items()]); x.margins(y=.13); x.set_ylabel("средняя сделка, %"); x.legend(frameon=False); x.grid(axis="y", color="#eef1f5"); x.set_axisbelow(True)
fig.tight_layout(); fig.savefig(sys.argv[1] + "/h108_years.png", dpi=150)
