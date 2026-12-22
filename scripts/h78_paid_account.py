"""H78, платный канал: рост публичного счёта автора (снимки брокера) против того, что дают опубликованные сделки.
Вход: reports/h78_paid/rub.csv. Выход: reports/h78_paid/account.json и три графика (папка из argv[1])."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as md
import pandas as pd

R = Path("reports/h78_paid"); O = Path(sys.argv[1]); O.mkdir(parents=True, exist_ok=True)
t = pd.read_csv(R / "rub.csv", parse_dates=["open", "close"])
A1 = [("2026-02-23", 5293170), ("2026-03-10", 5162830), ("2026-04-23", 6307502), ("2026-05-14", 6638743), ("2026-06-03", 7141770), ("2026-06-22", 6079107), ("2026-06-30", 6472174)]
A2 = [("2026-07-13", 3000000), ("2026-07-15", 2742495), ("2026-07-24", 3120661), ("2026-07-30", 3307687), ("2026-08-06", 3351137), ("2026-08-13", 3415120), ("2026-11-23", 4751946)]
rows = []
for nm, A in (("счёт 2-го года", A1), ("счёт 3-го года", A2)):
    for (a, va), (b, vb) in zip(A, A[1:]):
        q = (t["close"] > a + " 20:00") & (t["close"] <= b + " 20:00")
        rows.append({"счёт": nm, "с": a, "по": b, "счёт, тыс.": round((vb - va) / 1e3), "сделок": int(q.sum()), "журнал автор, тыс.": round(t.loc[q, "rub_author"].sum() / 1e3), "журнал +5 мин, тыс.": round(t.loc[q, "rub_5m"].sum() / 1e3)})
W = pd.DataFrame(rows); print(W.to_string()); S = W.groupby("счёт")[["счёт, тыс.", "сделок", "журнал автор, тыс.", "журнал +5 мин, тыс."]].sum(); print(S)
(R / "account.json").write_text(json.dumps({"окна": rows, "сумма": S.to_dict("index")}, ensure_ascii=False, indent=1))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9aa3b2", "figure.facecolor": "white"})
B, OR, G = "#2563eb", "#ea8a1a", "#94a3b8"
# 1. счёт и накопленный журнал от той же точки
fig, ax = plt.subplots(1, 2, figsize=(12.4, 4.7), gridspec_kw={"width_ratios": [1, 1]})
for x, A, ttl in ((ax[0], A1, "Счёт 2-го года, 23.02–30.06"), (ax[1], A2, "Счёт 3-го года, 13.07–23.11")):
    d = pd.to_datetime([a for a, _ in A]); v = [(k - A[0][1]) / 1e3 for _, k in A]
    x.axhline(0, color="#cbd5e1", lw=1)
    x.plot(d, v, "-o", color=B, lw=2.6, ms=6)
    q = t[(t["close"] > d[0]) & (t["close"] <= d[-1] + pd.Timedelta(days=1))].sort_values("close")
    ends = [(v[-1], B, "счёт автора")]
    for c, col, nm in (("rub_author", G, "сделки из постов"), ("rub_5m", OR, "те же, вход +5 мин")):
        y = q[c].cumsum() / 1e3; x.step(q["close"], y, where="post", color=col, lw=2.2); ends.append((y.iloc[-1], col, nm))
    ends.sort(key=lambda e: -e[0]); lo, hi = x.get_ylim(); gap = (hi - lo) * .15; last = 1e9
    for yv, col, nm in ends:
        yy = min(yv, last - gap); last = yy
        x.annotate(nm + "\n" + f"{yv:+,.0f}".replace(",", " "), (d[-1], yy), xytext=(8, 0), textcoords="offset points", color=col if col != G else "#64748b", va="center", fontsize=11.5, fontweight="bold", annotation_clip=False)
    x.set_title(ttl, loc="left", fontsize=13.5, fontweight="bold"); x.set_ylabel("тыс. ₽ от начала отрезка"); x.grid(axis="y", color="#eef1f5")
    x.set_xlim(d[0] - pd.Timedelta(days=4), d[-1] + (d[-1] - d[0]) * .42)
    mm = pd.date_range(d[0], d[-1] + pd.Timedelta(days=2), freq="MS"); x.set_xticks(mm, [["янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"][k.month - 1] for k in mm])
fig.tight_layout(w_pad=2.5); fig.savefig(O / "channel_account.png", dpi=150); plt.close(fig)
# 2. по месяцам
g = t.groupby("m")[["rub_author", "rub_5m"]].sum() / 1e3
fig, x = plt.subplots(figsize=(7.4, 4.4)); k = range(len(g))
x.bar([i - .2 for i in k], g["rub_author"], .38, color=B, label="автор"); x.bar([i + .2 for i in k], g["rub_5m"], .38, color=OR, label="подписчик, +5 мин")
x.axhline(0, color="#64748b", lw=1); x.set_xticks(list(k), ["янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"][:len(g)])
x.set_ylabel("тыс. ₽ за месяц"); x.grid(axis="y", color="#eef1f5"); x.set_axisbelow(True); x.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(O / "channel_months.png", dpi=150); plt.close(fig)
# 3. лонги и шорты
fig, x = plt.subplots(figsize=(5.2, 4.4)); s = t.groupby("side")[["rub_author", "rub_5m"]].sum().loc[["short", "long"]] / 1e3
for j, (c, col) in enumerate((("rub_author", B), ("rub_5m", OR))):
    b = x.bar([i + (j - .5) * .4 for i in range(2)], s[c], .37, color=col); x.bar_label(b, [f"{v:+,.0f}".replace(",", " ") for v in s[c]], padding=3, fontsize=12)
x.axhline(0, color="#64748b", lw=1); n = t["side"].value_counts(); x.set_xticks([0, 1], [f"шорты ({n['short']})", f"лонги ({n['long']})"]); x.set_ylabel("тыс. ₽ за год"); x.margins(y=.14); x.grid(axis="y", color="#eef1f5"); x.set_axisbelow(True)
fig.tight_layout(); fig.savefig(O / "channel_sides.png", dpi=150)
