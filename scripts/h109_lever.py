"""H109, часть 3: плечо с маржин-коллом и короткие трейлинг-стопы на сделках H96 (покупка после падения,
зеркальный шорт после взлёта).

Считает по таблице сделок data/derived/h109/trades_*.parquet (её делает scripts/h109_moves.py):
  1. Варианты выхода при плече 1 — базовый H96 со стопом 4%, безубыток после +0.5 часового ATR, трейлинги
     0.3 / 0.5 / 0.75 часового ATR, частичная фиксация половины и всей позиции на +1 часовом ATR.
     Выбор — 2016–2020, проверка — 2021–2026.
  2. Плечо 1 / 2 / 3 / 5 / 10 / 25 / 50 / 100: итог в процентах счёта, просадка, число маржин-коллов, худшая сделка,
     обнуление счёта. Маржин-колл — ход против позиции на 0.5/(L−0.5) от входа (минимальная маржа — половина
     начальной), исполнение по худшей цене минуты плюс проскальзывание 0.05%.
  3. Отдельно шорт после взлёта — тем же набором вариантов.

    scripts/h109_lever.py     → docs/results/h109_lever.md (черновик части 3), docs/results/h109/lever_*.png, *.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import h109_moves as M  # noqa: E402
import h96_3_report as R  # noqa: E402

DER = ROOT / "data" / "derived" / "h109"
CAND = ROOT / "data" / "derived" / "h96_3"
OUT = ROOT / "docs" / "results" / "h109"
DOC = ROOT / "docs" / "results" / "h109_lever.md"
SURF, INK, INK2, GRID, C1, C2, C3 = R.SURF, R.INK, R.INK2, R.GRID, R.C1, R.C2, R.C3
R.SEL, R.CHK = (2016, 2020), (2021, 2026)
SEL, CHK = R.SEL, R.CHK
BASE = "H96 + стоп 4%"
ORDER = [BASE, "безубыток после +0.5 ATR(час)", "трейлинг 0.3 ATR(час)", "трейлинг 0.5 ATR(час)",
         "трейлинг 0.75 ATR(час)", "половина на +1 ATR(час)", "всё на +1 ATR(час)"]


def load(mdir: int = -1) -> pd.DataFrame:
    t = pd.concat([pd.read_parquet(p) for p in sorted(DER.glob("trades_*.parquet"))], ignore_index=True)
    t = t[t["mdir"] == mdir].copy()
    t["t_out"] = pd.to_datetime(t["t_in"]) + pd.to_timedelta(t["mins"] - 1, unit="m")
    return t.sort_values(["t_sig", "вариант", "плечо"]).reset_index(drop=True)


# ---------------------------------------------------------------- таблицы

def trail_table(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in ORDER:
        d = t[(t["вариант"] == name) & (t["плечо"] == 1)]
        if d.empty:
            continue
        s, c = R.period(d, *SEL), R.period(d, *CHK)
        ms, mc = R.metrics(s), R.metrics(c)
        rows.append({"вариант выхода": name,
                     "сделок выбор": ms["сделок"], "итог выбор %": ms["итог %"], "PF выбор": ms["PF"],
                     "сделок проверка": mc["сделок"], "итог проверка %": mc["итог %"], "PF проверка": mc["PF"],
                     "ср. сделка проверка %": mc["ожидание %"], "выигрышей проверка %": mc["выигрышей %"],
                     "без 2 лучших %": mc["без 2 лучших %"], "просадка %": mc["просадка %"],
                     "лет в плюсе": mc["лет в плюсе"],
                     "вышли по стопу/трейлингу %": round(float(c["why"].isin(["стоп", "цель трейлинга"]).mean()) * 100),
                     "средняя длина, мин": round(float(c["mins"].mean()))})
    return pd.DataFrame(rows)


def equity(r: np.ndarray) -> tuple[float, float, bool]:
    """Счёт по сложному проценту: во что превратится 1 рубль, худшая просадка, обнулялся ли счёт."""
    f = 1.0 + r / 100
    f = np.maximum(f, 0.0)
    cur = np.cumprod(f)
    wiped = bool((cur <= 0.01).any())
    if wiped:
        k = int(np.argmax(cur <= 0.01))
        cur = np.r_[cur[:k + 1], np.zeros(len(cur) - k - 1)]
    dd = float((cur / np.maximum.accumulate(cur) - 1).min() * 100)
    return float(cur[-1]), dd, wiped


def lever_table(t: pd.DataFrame, name: str) -> pd.DataFrame:
    rows = []
    for lev in M.LEVS:
        d = t[(t["вариант"] == name) & (t["плечо"] == lev)].sort_values("t_out")
        if d.empty:
            continue
        for lab, per in (("выбор 2016–2020", SEL), ("проверка 2021–2026", CHK)):
            x = R.period(d, *per)
            if x.empty:
                continue
            r = x["ret_lev"].to_numpy(float)
            mult, dd, wiped = equity(r)
            mc = int((x["why"] == "маржин-колл").sum())
            rows.append({"плечо": lev, "период": lab,
                         "маржин-колл при ходе против, %": round(float(M.mc_level(lev) * 100), 2) if lev > 1 else None,
                         "сделок": len(x), "маржин-коллов": mc, "доля сделок с маржин-коллом %": round(mc / len(x) * 100),
                         "итог, % счёта (без сложного процента)": round(float(r.sum()), 1),
                         "счёт во сколько раз": round(mult, 2), "просадка счёта %": round(dd, 1),
                         "худшая сделка, % счёта": round(float(r.min()), 1),
                         "счёт обнулялся": "да" if wiped else "нет"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- графики

def chart_trail(tab: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4), facecolor=SURF)
    d = tab.iloc[::-1]
    y = np.arange(len(d))
    ax = axes[0]
    R.style(ax)
    ax.barh(y - 0.2, d["PF выбор"].to_numpy(float), height=0.38, color=C3, label="выбор 2016–2020")
    ax.barh(y + 0.2, d["PF проверка"].to_numpy(float), height=0.38, color=C1, label="проверка 2021–2026")
    ax.axvline(1.0, color=C2, lw=1.2, ls="--", label="безубыток")
    ax.set_yticks(y)
    ax.set_yticklabels(d["вариант выхода"], fontsize=8)
    ax.set_xlabel("PF (прибыль к убытку)", color=INK2, fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax = axes[1]
    R.style(ax)
    ax.barh(y - 0.2, d["итог проверка %"].to_numpy(float), height=0.38, color=C1, label="итог на проверке, %")
    ax.barh(y + 0.2, d["просадка %"].to_numpy(float), height=0.38, color=C2, label="просадка на проверке, %")
    ax.axvline(0, color=INK2, lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([""] * len(d))
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("H109, часть 3: короткие трейлинг-стопы против обычного выхода H96 (плечо 1)\n"
                 "порог выбран на 2016–2020, цифры на картинке — проверка 2021–2026",
                 fontsize=12.5, color=INK, x=0.01, ha="left", y=1.03)
    p = OUT / "lever_trail.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_equity(t: pd.DataFrame, name: str) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4), facecolor=SURF)
    for ax, (lab, per) in zip(axes, (("выбор 2016–2020", SEL), ("проверка 2021–2026", CHK))):
        R.style(ax)
        for lev, col, lw in ((1, C3, 1.6), (2, "#7aa6d6", 1.4), (5, C1, 1.8), (25, C2, 1.6), (100, "#8b1a1a", 1.4)):
            d = R.period(t[(t["вариант"] == name) & (t["плечо"] == lev)].sort_values("t_out"), *per)
            if d.empty:
                continue
            f = np.maximum(1 + d["ret_lev"].to_numpy(float) / 100, 0.0)
            cur = np.cumprod(f)
            if (cur <= 0.01).any():
                k = int(np.argmax(cur <= 0.01))
                cur = np.r_[cur[:k + 1], np.full(len(cur) - k - 1, 1e-3)]
            ax.plot(pd.to_datetime(d["t_out"]).to_numpy(), cur, color=col, lw=lw, label=f"плечо {lev}×")
        ax.set_yscale("log")
        ax.axhline(1.0, color=INK2, lw=0.9, ls="--")
        ax.set_title(lab, fontsize=10, color=INK)
        ax.tick_params(labelsize=8)
        ax.set_ylabel("счёт, раз от начального", color=INK2, fontsize=9)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("H109, часть 3: счёт при разном плече (шкала логарифмическая; падение к нулю — счёт обнулился)\n"
                 "вывод: чем больше плечо, тем раньше брокер закрывает позицию по маржин-коллу",
                 fontsize=12.5, color=INK, x=0.01, ha="left", y=1.03)
    p = OUT / "lever_equity.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_years(t: pd.DataFrame, best: str) -> Path:
    fig, ax = plt.subplots(figsize=(11, 4.2), facecolor=SURF)
    R.style(ax)
    years = sorted(t["year"].unique())
    x = np.arange(len(years))
    for i, (name, col) in enumerate(((BASE, C3), (best, C1))):
        g = t[(t["вариант"] == name) & (t["плечо"] == 1)].groupby("year")["ret"].sum().reindex(years).fillna(0)
        ax.bar(x + (i - 0.5) * 0.4, g.to_numpy(), width=0.38, color=col, label=name)
    ax.axhline(0, color=INK2, lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(years, fontsize=9)
    ax.set_ylabel("итог за год, % (плечо 1)", color=INK2, fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    fig.suptitle("H109, часть 3: итог по годам — обычный выход H96 против лучшего трейлинга",
                 fontsize=12.5, color=INK, x=0.01, ha="left", y=1.03)
    p = OUT / "lever_years.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_trades(t: pd.DataFrame, best: str) -> Path:
    """Сделки на 5-минутных свечах: по одной свежей сделке на SBER, GAZP, LKOH, ROSN — вход, выход, маржин-колл."""
    show = ["SBER", "GAZP", "LKOH", "ROSN"]
    cand = pd.concat([pd.read_parquet(CAND / f"cand_{tk}.parquet") for tk in show
                      if (CAND / f"cand_{tk}.parquet").exists()], ignore_index=True)
    cand["time"] = pd.to_datetime(cand["time"])
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.0), facecolor=SURF, squeeze=False)
    for n, tk in enumerate(show):
        ax = axes[n // 2][n % 2]
        R.style(ax)
        d = t[(t["tk"] == tk) & (t["вариант"] == best) & (t["плечо"] == 1)].sort_values("t_in")
        got = False
        for _, r in d.iloc[::-1].iterrows():
            b = cand[(cand["tk"] == tk) & (pd.to_datetime(cand["t_sig"]) == pd.Timestamp(r["t_sig"]))]
            if b.empty:
                continue
            b = b.set_index("time").sort_index()
            b = b.loc[:pd.Timestamp(r["t_out"]) + pd.Timedelta(minutes=90)]
            if len(b) < 10:
                continue
            R.candles(ax, b)
            i_sig = min(b.index.searchsorted(pd.Timestamp(r["t_sig"]).floor("5min")), len(b) - 1)
            i_out = min(b.index.searchsorted(pd.Timestamp(r["t_out"]).floor("5min")), len(b) - 1)
            pe = float(r["entry"])
            px_out = pe * (1 + r["dir"] * (r["ret"] + M.COST) / 100)
            ax.plot([i_sig], [pe], marker="^", color=C1, ms=10, zorder=5)
            ax.plot([i_out], [px_out], marker="v", color=C2, ms=10, zorder=5)
            ax.hlines(pe, i_sig, i_out, color=C1, lw=1, ls=":")
            ax.hlines(pe * (1 - M.STOP_PCT / 100), i_sig, len(b) - 1, color=C2, lw=1, ls="--")
            for lev, col in ((25, "#b4462a"), (100, "#8b1a1a")):
                ax.hlines(pe * (1 - M.mc_level(lev)), i_sig, len(b) - 1, color=col, lw=0.9, ls=":")
            ax.set_title(f"{tk}, {pd.Timestamp(r['t_sig']):%d.%m.%Y %H:%M} — {best}, итог {r['ret']:.2f}% "
                         f"({r['why']})", fontsize=9, color=INK)
            ticks = np.arange(0, len(b), max(1, len(b) // 6))
            ax.set_xticks(ticks)
            ax.set_xticklabels([b.index[j].strftime("%H:%M") for j in ticks], fontsize=7)
            got = True
            break
        if not got:
            ax.set_axis_off()
    fig.suptitle("H109, часть 3: сделки на 5-минутных свечах — вход (▲), выход (▼), пунктир: стоп 4% и уровни "
                 "маржин-колла при плече 25× и 100×\nвидно, что при большом плече брокер закрывает позицию задолго "
                 "до нашего стопа", fontsize=12.5, color=INK, x=0.01, ha="left", y=1.0)
    p = OUT / "lever_trades.png"
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- отчёт

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t = load(-1)
    tab = trail_table(t)
    tab.to_csv(OUT / "lever_trail.csv", index=False)
    chk = tab[tab["вариант выхода"] != BASE]
    best = str(chk.sort_values("PF проверка", ascending=False)["вариант выхода"].iloc[0]) if len(chk) else BASE
    lt_base = lever_table(t, BASE)
    lt_best = lever_table(t, best)
    lt_base.to_csv(OUT / "lever_base.csv", index=False)
    lt_best.to_csv(OUT / "lever_best.csv", index=False)
    sh = trail_table(load(1))
    sh.to_csv(OUT / "lever_short.csv", index=False)
    p1 = chart_trail(tab)
    p2 = chart_equity(t, BASE)
    p3 = chart_years(t, best)
    p4 = chart_trades(t, best)
    lines = ["# H109, часть 3 (черновик): плечо с маржин-коллом и короткие трейлинги\n",
             f"Сделок (лонг после падения, плечо 1, вариант «{BASE}»): "
             f"{len(t[(t['вариант'] == BASE) & (t['плечо'] == 1)])}, {t['year'].min()}–{t['year'].max()}, "
             f"инструментов {t['tk'].nunique()}.\n",
             "## 1. Варианты выхода при плече 1\n", R.md(tab), "",
             f"Лучший трейлинг на проверке: **{best}**.\n",
             f"## 2. Плечо, вариант «{BASE}»\n", R.md(lt_base), "",
             f"## 3. Плечо, вариант «{best}»\n", R.md(lt_best), "",
             "## 4. Шорт после взлёта (зеркально)\n", R.md(sh), "",
             f"Графики: `{p1.name}`, `{p2.name}`, `{p3.name}`, `{p4.name}`.\n"]
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"готово: {DOC}", flush=True)


if __name__ == "__main__":
    main()
