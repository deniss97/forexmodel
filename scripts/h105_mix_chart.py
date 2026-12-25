"""H105, добавки к фильтру: PF отобранных сделок и итог счёта по наборам. argv: журнал запуска h105_mix.py, папка."""
import json, re, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
N = {"сейчас (X без ЦБ)": "сейчас", "+ объём и минуты": "+ объём и минуты", "+ только объём 5 мин": "+ объём 5 минут", "+ фон (RVI, ОФЗ, юань…)": "+ фон рынка", "+ прогнозы моделей H106": "+ прогнозы H106", "+ всё": "+ всё сразу", "объём ≥ 11.1 и модель": "модель и всплеск объёма"}
R = {}
for l in open(sys.argv[1], encoding="utf-8"):
    m = re.match(r"^(.*?) (\{\".*\})$", l.strip())
    if m and m[1] in N: R[N[m[1]]] = json.loads(m[2])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9aa3b2"})
k = list(R)[::-1]; fig, ax = plt.subplots(1, 2, figsize=(12.4, 3.75), sharey=True)
for x, c, ttl, f in ((ax[0], "PF взятых", "PF сделок, которые отобрал фильтр", "{:.2f}"), (ax[1], "счёт: итог, ₽", "Итог счёта за 2024–2026, ₽", "{:,.0f}")):
    v = [R[i][c] for i in k]; b = x.barh(k, v, .62, color=["#2563eb" if i == "сейчас" else "#a9b4c4" for i in k])
    x.bar_label(b, [f.format(i).replace(",", " ") for i in v], padding=4, fontsize=12.5); x.axvline(R["сейчас"][c], color="#2563eb", ls="--", lw=1.2)
    x.set_title(ttl, loc="left", fontsize=13.5, fontweight="bold"); x.margins(x=.12); x.set_xticks([]); x.spines["bottom"].set_visible(False); x.tick_params(axis="y", length=0)
fig.tight_layout(w_pad=3); fig.savefig(Path(sys.argv[2]) / "h105_mix.png", dpi=150)
