"""H106: графики для отчёта из docs/results/h106 (grid.csv, control_24.json) и data/derived/h106/trades.pkl. argv[1] — папка."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
O = Path(sys.argv[1]); C = json.load(open("docs/results/h106/control_24.json"))["сильный ход +фон"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9aa3b2"})
G = pd.read_csv("docs/results/h106/grid.csv"); G = G[G["часов"] == 24].set_index(["волатильность", "направление"])
V = "сильный ход +фон"
r = [("любой час", ("любая", "любое")), ("только сильный ход", (V, "любое")), ("сильный ход + тренд", (V, "тренд")), ("сильный ход + смесь", (V, "смесь трёх >80%"))]
v = [(n, G.loc[k, "PF выбор"], G.loc[k, "PF проверка"]) for n, k in r]
for n, k in (("+ тренд + случайные метки", "перемешанные метки"), ("+ тренд + смесь моделей", "смесь"), ("+ тренд + линейная модель", "линейная")): v.append((n, C[k]["2021–2023"]["PF"], C[k]["2024–2026"]["PF"]))
fig, x = plt.subplots(figsize=(8.2, 4.35)); n = len(v)
for i, (_, a, b) in enumerate(v):
    y = n - 1 - i
    x.barh(y + .19, a, .34, color="#cbd5e1"); x.barh(y - .19, b, .34, color="#2563eb" if i >= n - 2 else "#7c8aa0")
    x.text(a + .015, y + .19, f"{a:.2f}", va="center", fontsize=11, color="#64748b"); x.text(b + .015, y - .19, f"{b:.2f}", va="center", fontsize=12, fontweight="bold")
x.axvline(1, color="#dc2626", lw=1.4, ls="--"); x.text(1.005, n - .42, "ноль", color="#dc2626", fontsize=11)
x.set_yticks(range(n), [k[0] for k in v][::-1]); x.set_xlim(0, 1.9); x.set_xlabel("PF: сверху 2021–2023 (выбор), снизу 2024–2026 (проверка)", fontsize=12)
fig.tight_layout(); fig.savefig(O / "h106_pf.png", dpi=150); plt.close(fig)
q = json.load(open("docs/results/h106/control_24.json"))["сильный ход +фон"]["контроль: линейная"]["по годам, %"]
yrs = ["2021", "2022", "2023", "2024", "2025", "2026"]; val = [q.get(k, [0, 0, 0]) for k in yrs]
fig, x = plt.subplots(figsize=(5.4, 4.45)); b = x.bar(yrs, [k[1] for k in val], .66, color=["#cbd5e1"] * 3 + ["#2563eb"] * 3)
x.bar_label(b, [f"{k[1]:+.0f} %\n{k[0]} сд." if k[0] else "нет\nсделок" for k in val], padding=3, fontsize=11.5); x.margins(y=.17); x.set_ylabel("сумма результатов сделок, %"); x.grid(axis="y", color="#eef1f5"); x.set_axisbelow(True)
fig.tight_layout(); fig.savefig(O / "h106_years.png", dpi=150)
