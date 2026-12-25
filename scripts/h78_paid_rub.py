"""H78, платный канал: «есть ли прирост» — те же сделки, но в рублях по размеру позиции автора.

Равные проценты по сделкам (h78_paid.py) дают минус, а публичный счёт автора растёт. Здесь каждая сделка весит столько,
сколько денег автор в неё вложил (количество × цена входа): итог в ₽ как у автора и как у подписчика через 5 минут,
по месяцам и сторонам; отдельно — вклад нескольких крупнейших сделок и случайный контроль (те же размеры, бумаги,
стороны и сроки, случайное время).

    scripts/h78_paid_rub.py      # → reports/h78_paid/rub.csv, rub_summary.json (частное, не в git)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import h78_paid as H  # noqa: E402

FUT = {"MX": 1.0, "CR": 1000.0}

t = pd.read_csv(H.OUT / "trades.csv", parse_dates=["open", "close"])
L = pd.read_csv(H.OUT / "legs.csv", dtype=str)
L["t"] = pd.to_datetime(L["dt"], errors="coerce"); L["q"] = L["qty"].map(H.num)
rows = []
for r in t.itertuples():
    g = L[L["trade_id"] == r.trade_id].sort_values("t", kind="stable")
    g = g[g["action"].isin(["open", "add"])]
    d = H.bars(r.ticker)
    fut = next((v for k, v in FUT.items() if r.ticker.startswith(k) and r.ticker[-1].isdigit()), None)
    val = 0.0; ok = True
    for x in g.itertuples():
        p = H.px_author(d, x.t)
        if x.q is None or not np.isfinite(x.q) or x.q <= 0 or p is None: ok = False; break
        mult = fut if fut else (H.LOT.get(r.ticker, 1) if x.qty_unit == "lots" else 1)
        val += x.q * mult * p[0]
    rows.append(val if ok else np.nan)
t["val"] = rows
t["rub_author"] = t["val"] * t["ret_author"] / 100
t["rub_5m"] = t["val"] * t["ret_5m"] / 100
t["m"] = t["close"].dt.to_period("M").astype(str)
t.to_csv(H.OUT / "rub.csv", index=False)
u = t[t["val"].notna()]
print("сделок с размером", len(u), "из", len(t), "| размер, млн ₽: медиана", round(u.val.median() / 1e6, 2), "макс", round(u.val.max() / 1e6, 1))
def s(x, c):
    a, b = x.loc[x[c] > 0, c].sum(), -x.loc[x[c] < 0, c].sum()
    return {"сделок": len(x), "тыс. ₽": round(x[c].sum() / 1e3), "PF": round(a / b, 2) if b else None, "без 2 лучших": round(x[c].sort_values().iloc[:-2].sum() / 1e3)}
res = {}
P = {"весь год": u.open.notna(), "янв–май": u.open < "2026-06-01", "июнь": (u.open >= "2026-06-01") & (u.open < "2026-07-01"),
     "июл–авг": (u.open >= "2026-07-01") & (u.open < "2026-09-01"), "сен–дек": u.open >= "2026-09-01", "с 13.07 (новый счёт)": u.open >= "2026-07-13",
     "шорты": u.side == "short", "лонги": u.side == "long", "фьючерс на индекс": u.ticker.str.startswith("MX")}
for k, m in P.items():
    res[k] = {"автор": s(u[m], "rub_author"), "+5 мин": s(u[m], "rub_5m")}
    print(k, res[k])
g = u.groupby("m")[["rub_author", "rub_5m"]].sum().div(1e3).round(); print(g.to_string())
print(u.nlargest(8, "rub_author")[["trade_id", "ticker", "side", "open", "close", "val", "ret_author", "rub_author", "rub_5m"]].to_string())
print(u.nsmallest(8, "rub_author")[["trade_id", "ticker", "side", "open", "close", "val", "ret_author", "rub_author", "rub_5m"]].to_string())
print("размер ↔ итог: корреляция", round(u.val.corr(u.ret_author, method="spearman"), 3))
q = pd.qcut(u.val, 4, labels=["мелкие", "2", "3", "крупные"])
print(u.groupby(q, observed=True)[["ret_author", "ret_5m"]].agg(["count", "mean"]).round(3).to_string())
rng = np.random.default_rng(78)
for nm, m in (("весь год", u.open.notna()), ("с 13.07", u.open >= "2026-07-13"), ("шорты", u.side == "short")):
    tot = np.zeros(2000); x = u[m]
    for r in x.itertuples():
        d = H.bars(r.ticker); hold = int(r.i1 - r.i0)
        lo, hi = max(0, r.i0 - 12000), min(len(d) - 1 - hold, r.i0 + 12000)
        if hi <= lo: continue
        i = rng.integers(lo, hi, 2000)
        tot += r.val * (r.sgn * (d["close"].to_numpy()[i + hold] / d["open"].to_numpy()[i] - 1) - 2 * H.COST / 100)
    res.setdefault("случайные", {})[nm] = {"автор, тыс. ₽": round(x.rub_author.sum() / 1e3), "медиана случайных": round(float(np.median(tot)) / 1e3), "случайные не хуже, %": round(float((tot >= x.rub_author.sum()).mean() * 100), 1), "не хуже +5 мин, %": round(float((tot >= x.rub_5m.sum()).mean() * 100), 1)}
print(res["случайные"])
(H.OUT / "rub_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
