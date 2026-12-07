"""H96 + новости (план недели 07.12, п. 6; разведка к H97): работает ли «покупка после обвала» одинаково на новостных
и неновостных обвалах.

Сделки — главный вариант H96 на свежих данных (docs/results/h96_final/trades_main.csv, scripts/h96_final.py).
Новости — лента MarketTwits (data/raw/news/tg_markettwits_full.jsonl, 12.2020 → 27.11.2026; источник, который в H100
объяснял резкие ходы лучше РБК). Обвал «новостной», если за 150 минут до сигнала (окно падения 120 минут + 30 минут
запаса) в ленте есть пост про саму бумагу — по тикеру или названию компании. Сделки после конца ленты не считаются.

Это разведка, а не проверка H97 по плану (план H97 ждёт ответов автора): правило одно, ничего не подбирается.

    scripts/h96_news.py   → docs/results/h96_news.md, docs/results/h96_final/news.png
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TR = ROOT / "docs" / "results" / "h96_final" / "trades_main.csv"
NEWS = ROOT / "data" / "raw" / "news" / "tg_markettwits_full.jsonl"
OUT = ROOT / "docs" / "results" / "h96_final"
DOC = ROOT / "docs" / "results" / "h96_news.md"
WIN = 150
RE = {"SBER": r"сбер(?!еж)|sber\b", "GAZP": r"газпром(?!\s*нефт|банк)|\bgazp\b", "LKOH": r"лукойл|\blkoh\b",
      "TATN": r"татнефт|\btatn", "NVTK": r"новатэк|\bnvtk\b", "GMKN": r"норникел|норильск|\bgmkn\b",
      "ROSN": r"роснефт|\brosn\b", "VTBR": r"\bвтб\b|\bvtbr\b", "PLZL": r"полюс|\bplzl\b",
      "SNGSP": r"сургут|\bsngs", "IRAO": r"интер\s*рао|\birao\b", "CHMF": r"северстал|\bchmf\b",
      "NLMK": r"нлмк|\bnlmk\b", "MAGN": r"\bммк\b|магнитогорск|\bmagn\b", "RTKM": r"ростелеком|\brtkm",
      "TRNFP": r"транснефт|\btrnf", "AFLT": r"аэрофлот|\baflt\b", "ALRS": r"алроса|\balrs\b",
      "AFKS": r"афк\s*систем|\bafks\b"}
SURF, INK2, GRID, C1, C2 = "#fcfcfb", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"


def md(df: pd.DataFrame, index: bool = True) -> str:
    """Таблица markdown без tabulate."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join("" if (isinstance(v, float) and v != v) else str(v) for v in r) + " |"
             for r in d.itertuples(index=False)]
    return "\n".join(rows)


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    if not len(r):
        return {"сделок": 0}
    win, loss = r[r > 0].sum(), -r[r < 0].sum()
    return {"сделок": len(r), "итог, %": round(r.sum(), 1), "выигрышей, %": round((r > 0).mean() * 100),
            "ожидание, %": round(r.mean(), 2), "PF": round(win / loss, 2) if loss > 0 else float("inf"),
            "без 2 лучших, %": round(r.sort_values().iloc[:-2].sum(), 1) if len(r) > 2 else float("nan")}


def main() -> int:
    t = pd.read_csv(TR, parse_dates=["t_sig", "t_in", "t_out"])
    t = t[t["t_sig"] >= "2021-01-01"].copy()
    times, texts = [], []
    with open(NEWS, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("dt", "") >= "2020-12-01" and r.get("text"):
                times.append(r["dt"]); texts.append(r["text"].lower())
    nt = pd.to_datetime(pd.Series(times)) + pd.Timedelta(hours=3)   # в выгрузке t.me/s время UTC (как в H100) → МСК
    last = nt.max()
    t = t[t["t_sig"] <= last].copy()
    order = np.argsort(nt.to_numpy())
    ntv = nt.to_numpy()[order]
    texts = [texts[i] for i in order]
    hit, first_dt = [], []
    rx = {k: re.compile(v) for k, v in RE.items()}
    for _, r in t.iterrows():
        a = np.searchsorted(ntv, np.datetime64(r["t_sig"] - pd.Timedelta(minutes=WIN)))
        b = np.searchsorted(ntv, np.datetime64(r["t_sig"]), side="right")
        found = [i for i in range(a, b) if rx[r["tk"]].search(texts[i])]
        hit.append(bool(found))
        first_dt.append((r["t_sig"] - pd.Timestamp(ntv[found[0]])).total_seconds() / 60 if found else np.nan)
    t["news"] = hit
    t["news_lead_min"] = first_dt
    P = {"2021–2023": (t["t_sig"] < "2024-01-01"), "2024 → конец ленты": (t["t_sig"] >= "2024-01-01")}
    rows = {}
    for pn, pm in P.items():
        for nn, nm in (("новостной", t["news"]), ("без новости", ~t["news"])):
            rows[f"{pn}, {nn}"] = stats(t.loc[pm & nm, "ret"])
    share = t.groupby(t["t_sig"].dt.year)["news"].mean().mul(100).round(0)
    tab = pd.DataFrame(rows).T
    t.to_csv(OUT / "trades_news.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.5, 4), facecolor=SURF)
    ax.set_facecolor(SURF); ax.grid(True, color=GRID, lw=0.6, axis="y")
    [ax.spines[s].set_visible(False) for s in ("top", "right")]
    labels = list(rows)
    vals = [rows[k].get("ожидание, %", 0) for k in labels]
    ax.bar(range(len(labels)), vals, color=[C2 if "новостной" in k else C1 for k in labels])
    for i, k in enumerate(labels):
        ax.text(i, vals[i], f"n={rows[k].get('сделок', 0)}\nPF {rows[k].get('PF', '')}", ha="center",
                va="bottom" if vals[i] >= 0 else "top", fontsize=8, color=INK2)
    ax.set_xticks(range(len(labels)), [k.replace(", ", "\n") for k in labels], fontsize=8)
    ax.set_ylim(min(0, min(vals)) * 1.2, max(vals) * 1.2)
    ax.set_ylabel("ожидание на сделку, %")
    ax.set_title("H96: обвалы на новости о бумаге (оранжевые) и без неё (синие)", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "news.png", dpi=120, facecolor=SURF); plt.close(fig)

    DOC.write_text(f"""# H96 и новости: новостные и неновостные обвалы (разведка, 07.12)

Сделки — главный вариант H96 на свежих данных (`scripts/h96_final.py`), 19 акций, сигналы с 2021 года до конца
ленты MarketTwits ({last:%d.%m.%Y}). Обвал «новостной», если за {WIN} минут до сигнала в ленте есть пост про саму
бумагу (тикер или название). Ничего не подбиралось. Скрипт: `scripts/h96_news.py`.

{md(tab)}

Доля новостных обвалов по годам, %: {share.to_dict()}.

Пост приходит в среднем за {np.nanmedian(t['news_lead_min']):.0f} минут до сигнала (медиана; сигнал — минута,
когда падение достигло 1.5 ATR).

![новости](h96_final/news.png)
""", encoding="utf-8")
    print(tab.to_string()); print("доля новостных по годам:", share.to_dict(), "| конец ленты", last)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
