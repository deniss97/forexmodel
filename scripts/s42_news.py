"""Обогащение стратегии новостями (план недели 07.12, п. 3; разведка): меняется ли итог входов S42 (SBER, GAZP, LKOH,
лонг, журнал docs/experiments/S42/trades.csv.gz), если перед входом в ленте MarketTwits был пост про бумагу.
Окна — 150 минут (как в H96) и 24 часа. Ничего не подбирается; лента 12.2020 → 27.11.2026 (время UTC → МСК).

    scripts/s42_news.py   → docs/results/s42_news.md
"""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RE = {"sber": r"сбер(?!еж)|sber\b", "gazp": r"газпром(?!\s*нефт|банк)|\bgazp\b", "lkoh": r"лукойл|\blkoh\b"}


def st(r):
    r = r.dropna()
    w, l = r[r > 0].sum(), -r[r < 0].sum()
    return {"сделок": len(r), "итог, %": round(r.sum(), 1), "выигрышей, %": round((r > 0).mean() * 100),
            "ожидание, %": round(r.mean(), 2), "PF": round(w / l, 2) if l else float("inf"),
            "без 2 лучших, %": round(r.sort_values().iloc[:-2].sum(), 1)}


def main():
    t = pd.read_csv(ROOT / "docs/experiments/S42/trades.csv.gz", parse_dates=["open_dt"])
    t = t[t["run"].str.endswith("_lo__impulse_6_3_long")].copy()
    t["tk"] = t["run"].str[:4]
    times, texts = [], []
    for line in open(ROOT / "data/raw/news/tg_markettwits_full.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r.get("text"):
            times.append(r["dt"]); texts.append(r["text"].lower())
    nt = (pd.to_datetime(pd.Series(times)) + pd.Timedelta(hours=3)).to_numpy()
    o = np.argsort(nt); nt = nt[o]; texts = [texts[i] for i in o]
    t = t[(t["open_dt"] >= pd.Timestamp(nt[0]) + pd.Timedelta(days=1)) & (t["open_dt"] <= pd.Timestamp(nt[-1]))].copy()
    for name, mins in (("n150", 150), ("n24h", 1440)):
        flags = []
        for _, r in t.iterrows():
            a = np.searchsorted(nt, np.datetime64(r["open_dt"] - pd.Timedelta(minutes=mins)))
            b = np.searchsorted(nt, np.datetime64(r["open_dt"]), side="right")
            rx = re.compile(RE[r["tk"]])
            flags.append(any(rx.search(texts[i]) for i in range(a, b)))
        t[name] = flags
    rows = {}
    for per, m in (("2021–2023", t["open_dt"] < "2024-01-01"), ("2024 → 27.11.2026", t["open_dt"] >= "2024-01-01")):
        for col, nm in (("n150", "150 мин"), ("n24h", "24 ч")):
            rows[f"{per}, пост за {nm}: да"] = st(t.loc[m & t[col], "profit_pct"])
            rows[f"{per}, пост за {nm}: нет"] = st(t.loc[m & ~t[col], "profit_pct"])
    tab = pd.DataFrame(rows).T
    lines = ["| | " + " | ".join(tab.columns) + " |", "|" + "---|" * (len(tab.columns) + 1)]
    lines += ["| " + k + " | " + " | ".join(str(v) for v in r) + " |" for k, r in tab.iterrows()]
    (ROOT / "docs/results/s42_news.md").write_text(
        "# S42 и новости перед входом (разведка 07.12)\n\nS42 — SBER, GAZP, LKOH, лонг, сделки журнала "
        "(издержки B01). Пост про бумагу в ленте MarketTwits за 150 минут / 24 часа до входа. Скрипт `scripts/s42_news.py`.\n\n"
        + "\n".join(lines) + "\n", encoding="utf-8")
    print(tab.to_string())


if __name__ == "__main__":
    main()
