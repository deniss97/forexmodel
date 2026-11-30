"""H64 (итерация Дениса 28.11): итоговые таблицы, выбор порога по плану и графики по готовым расчётам h64_vol.py.

Выбор правила (а) по плану: доля оставляемых сделок и сторона порога выбираются на 2021–2023 по сети (лучший «итог без
2 лучших»), та же доля применяется к ATR и CatBoost — число сделок в год у трёх источников одинаковое по построению.
2024–2026 — только проверка.

    python scripts/h64_report.py
Пишет docs/results/h64/*.png, reports/h64/summary.json, печатает таблицы для отчёта.
"""
from __future__ import annotations

import json
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DER = ROOT / "data" / "derived" / "h64"
OUT = ROOT / "docs" / "results" / "h64"
REP = ROOT / "reports" / "h64"
SPLIT = pd.Timestamp("2024-01-01")
RUNS = {"_s42": "без новостей, зерно 42", "_news_s42": "с новостями, зерно 42",
        "_news_s7": "с новостями, зерно 7", "_news_s11": "с новостями, зерно 11"}
NAME = {"atr": "ATR", "cb": "CatBoost", "nn": "сеть", "—": "—"}
COL = {"atr": "#8a8f98", "cb": "#2f6fb0", "nn": "#d0632b", "base": "#222222"}


def quality(tag: str) -> pd.DataFrame:
    import h64_vol
    fc = pd.read_parquet(DER / f"forecast{tag}.parquet")
    return h64_vol.quality_table(fc)


def pick(tag: str) -> dict:
    R = pd.read_csv(DER / f"s42_filter{tag}.csv")
    f = R[R["правило"].str.startswith("фильтр")]
    sel = f[(f["источник"] == "nn") & f["период"].str.startswith("выбор")]
    best = sel.loc[sel["без 2 лучших %"].idxmax()]
    rule, keep = best["правило"], best["оставить"]
    rows = R[(R["правило"] == "S42 как есть") | ((R["правило"] == rule) & (R["оставить"] == keep))].copy()
    return {"rule": rule, "keep": float(keep), "table": rows}


def filter_profit(t: pd.DataFrame, src: str, rule: str, keep: float) -> pd.Series:
    """Тот же фильтр, что в h64_vol.cmd_s42: порог — квантиль rel-прогноза на выборе."""
    x = t[f"{src}_rel"]
    sel = t["half"].str.startswith("выбор")
    if "выше" in rule:
        m = x >= x[sel].quantile(1 - keep)
    else:
        m = x <= x[sel].quantile(keep)
    return m


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    summary = {}

    # ── качество прогноза
    Q = []
    for tag, lab in (("_s42", "без новостей"), ("_news_s42", "с новостями")):
        q = quality(tag)
        q["признаки"] = lab
        Q.append(q)
    Q = pd.concat(Q)
    Q["прогноз"] = Q["прогноз"].map(NAME)
    print(Q.round(3).to_string(index=False))
    Q.round(4).to_csv(REP / "quality.csv", index=False)
    summary["quality"] = Q.round(4).to_dict("records")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, lab in zip(axes, ("без новостей", "с новостями")):
        g = Q[Q["признаки"] == lab]
        halves = ["2021–2023", "2024–2026"]
        for j, src in enumerate(("ATR", "CatBoost", "сеть")):
            v = [g[(g["период"] == h) & (g["прогноз"] == src)]["сверх часа суток"].iloc[0] for h in halves]
            bars = ax.bar(np.arange(2) + (j - 1) * 0.26, v, 0.25, label=src,
                          color=[COL["atr"], COL["cb"], COL["nn"]][j])
            ax.bar_label(bars, fmt="%.2f", fontsize=8)
        ax.set_xticks(range(2), halves)
        ax.set_title(f"Признаки {lab}" + (" (обучение с 2021)" if lab == "с новостями" else ""), fontsize=10)
        ax.set_ylim(0.4, 0.9)
        ax.grid(axis="y", alpha=.3)
    axes[0].set_ylabel("корреляция прогноза с фактом\nсверх профиля часа суток")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("H64. Прогноз волатильности LKOH на 8 часов: сеть не лучше CatBoost ни в одной половине", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "quality.png", dpi=130)
    plt.close(fig)

    # ── правило (а): фильтр, выбор по сети на 2021–2023
    picks = {}
    for tag, lab in RUNS.items():
        p = pick(tag)
        picks[tag] = p
        tb = p["table"].copy()
        tb["источник"] = tb["источник"].map(NAME)
        print(f"\n== фильтр, {lab}: выбрано «{p['rule']}», оставить {p['keep']:.0%}")
        print(tb.drop(columns=["правило"]).round(2).to_string(index=False))
        summary.setdefault("filter", {})[tag] = {"rule": p["rule"], "keep": p["keep"],
                                                  "table": tb.round(3).to_dict("records")}

    # ── правило (б): стоп и выход в прогнозных ATR, по прогонам
    S = []
    for tag, lab in RUNS.items():
        s = pd.read_csv(DER / f"s42_stops{tag}.csv")
        s["прогон"] = lab
        S.append(s)
    S = pd.concat(S)
    S["источник"] = S["источник"].map(NAME)
    print("\n== стоп по прогнозу")
    print(S.round(2).to_string(index=False))
    summary["stops"] = S.round(3).to_dict("records")

    # ── капитал на проверке: S42 как есть vs фильтр трёх источников (без новостей) vs стоп по сети
    t = pd.read_csv(DER / "s42_trades_s42.csv", parse_dates=["open_dt", "close_dt", "signal_dt"])
    p = picks["_s42"]
    test = t["half"].str.startswith("проверка")
    fig, ax = plt.subplots(figsize=(11, 4.6))
    tt = t[test].sort_values("close_dt")
    ax.step(tt["close_dt"], tt["profit_pct"].cumsum(), where="post", color=COL["base"], lw=2,
            label=f"S42 как есть ({len(tt)} сд.)")
    for src in ("atr", "cb", "nn"):
        m = filter_profit(t, src, p["rule"], p["keep"])
        g = t[test & m].sort_values("close_dt")
        ax.step(g["close_dt"], g["profit_pct"].cumsum(), where="post", color=COL[src], lw=1.6,
                label=f"фильтр по {NAME[src]} ({len(g)} сд.)")
    for src, ls in (("nn", "--"), ("cb", ":")):
        g = t[test].sort_values("close_dt")
        ax.step(g["close_dt"], g[f"profit_stop_{src}"].cumsum(), where="post", color=COL[src], lw=1.3, ls=ls,
                label=f"стоп в прогнозных ATR, {NAME[src]}")
    ax.axhline(0, color="k", lw=.6)
    ax.set_ylabel("накопленный итог, % на сделку")
    ax.set_title(f"H64. S42 на LKOH, проверка 2024–2026. Фильтр «{p['rule'].split(': ')[1]}», "
                 f"оставить {p['keep']:.0%} (выбрано по сети на 2021–2023)", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "equity_test.png", dpi=130)
    plt.close(fig)

    # ── разброс по зёрнам: стоп по прогнозу сети на проверке
    fig, ax = plt.subplots(figsize=(9, 3.8))
    lab_rows = []
    base = S[(S["правило"] == "S42 как есть")] if (S["правило"] == "S42 как есть").any() else None
    s42_test = t[test]["profit_pct"]
    lab_rows.append(("S42 как есть", s42_test.sum(), s42_test.sum() - s42_test.nlargest(2).sum(), COL["base"]))
    a = S[(S["источник"] == "ATR") & S["период"].str.startswith("проверка")].iloc[0]
    lab_rows.append(("стоп по ATR (пересчёт)", a["итог %"], a["без 2 лучших %"], COL["atr"]))
    for tag, lab in RUNS.items():
        for src in ("CatBoost", "сеть"):
            r = S[(S["прогон"] == lab) & (S["источник"] == src) & S["период"].str.startswith("проверка")].iloc[0]
            lab_rows.append((f"{src}: {lab}", r["итог %"], r["без 2 лучших %"], COL["cb" if src == "CatBoost" else "nn"]))
    y = np.arange(len(lab_rows))[::-1]
    ax.barh(y + .18, [r[1] for r in lab_rows], .36, color=[r[3] for r in lab_rows], label="итог %")
    ax.barh(y - .18, [r[2] for r in lab_rows], .36, color=[r[3] for r in lab_rows], alpha=.45, label="без 2 лучших %")
    ax.set_yticks(y, [r[0] for r in lab_rows], fontsize=8)
    ax.axvline(0, color="k", lw=.6)
    ax.set_xlabel("% на проверке 2024–2026 (тёмный — итог, светлый — без 2 лучших)")
    ax.set_title("H64. Стоп и выход S42 в прогнозных ATR: результат прыгает от зерна сети", fontsize=10)
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "stops_by_seed.png", dpi=130)
    plt.close(fig)

    # ── сделки S42 LKOH 2024–2026 на часовых свечах + прогноз сети
    import h64_vol
    h = h64_vol.hourly()
    h = h[h["time"] >= SPLIT]
    fc = pd.read_parquet(DER / "forecast_s42.parquet")
    fc = fc[fc["time"] >= SPLIT]
    m_nn = filter_profit(t, "nn", p["rule"], p["keep"])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    a1.plot(h["time"], h["close"], color="#555", lw=.6)
    tt = t[test]
    for _, r in tt.iterrows():
        kept = bool(m_nn.loc[_])
        c = "#1a9850" if r["profit_pct"] > 0 else "#d73027"
        a1.scatter(r["open_dt"], r["open_price"] if False else h.set_index("time")["close"].asof(r["open_dt"]),
                   marker="^", s=40 if kept else 22, color=c, edgecolor="k" if kept else "none", zorder=3,
                   alpha=1 if kept else .5)
    a1.set_ylabel("LKOH, ₽ (час)")
    a1.set_title("H64. Сделки S42 на LKOH 2024–2026: зелёный — в плюс, красный — в минус; "
                 "с обводкой — оставлены фильтром по прогнозу сети", fontsize=10)
    a1.grid(alpha=.3)
    a2.plot(fc["time"], np.exp(fc["y"]), color="#999", lw=.4, label="факт: средний TR 8 ч, %")
    a2.plot(fc["time"], np.exp(fc["nn"]), color=COL["nn"], lw=.6, label="прогноз сети")
    a2.set_ylim(0, np.nanquantile(np.exp(fc["y"]), .995))
    a2.legend(fontsize=8, loc="upper left")
    a2.set_ylabel("% цены")
    a2.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "trades_2024_2026.png", dpi=120)
    plt.close(fig)

    REP.mkdir(parents=True, exist_ok=True)
    (REP / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\nграфики:", sorted(x.name for x in OUT.glob("*.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
