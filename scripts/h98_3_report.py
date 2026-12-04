"""H98.3: отчёт по итерации 3 — пробои уровней, размеченных по правилам H99, против уровней по объёму (H40).

Сделки считает scripts/h98_3_levels.py. Здесь — единый протокол журнала (инструменты поровну) на тех же двух
периодах, что в итерации 1 (выбор 2021–2023, проверка 2024–2026), сравнение двух способов разметки уровней,
случайные входы, ответ на первый вопрос автора (какие уровни были в итерациях 1–2 и почему они такие) и графики.

    scripts/h98_3_report.py
    scripts/h98_3_report.py --reps 100 --no-charts
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from h98_levels import (DISTS, EXITS, INSTRUMENTS, MAIN_EXIT, NAMES, PERIODS, WAIT, bars,  # noqa: E402
                        day_levels, period_metrics, price_of, profile, random_trades)
from h98_report import C1, C2, GRID, INK, INK2, SURF, candles, daily, fmt, metrics_all, style, table  # noqa: E402
from h98_3_levels import LOOKBACKS, MAIN_LB, levels_by_day, levels_file  # noqa: E402
import h98_3_levels as it3  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "h98_3"
REP1 = ROOT / "reports" / "h98"
VIZ = ROOT / "docs" / "results" / "h98_3"
DOC = ROOT / "docs" / "results" / "h98_3_levels.md"
MARK = ("<!-- вывод -->", "<!-- /вывод -->")
COLS = ["сделок", "итог", "PF", "без_2_лучших", "просадка", "лет_в_плюсе"]
Q1 = ("LKOH", "SBER")                       # бумаги из вопроса автора
Q1_WIN = ("2025-03-01", "2025-05-01")       # окно для картинки «какие уровни откуда» (месяц истории страницы H98.2)


# ---------------------------------------------------------------- таблицы

def rows_for(t: pd.DataFrame, exits_name: str, sel: str, chk: str) -> list[dict]:
    """Отступ × период на заданном наборе выходов (инструменты поровну)."""
    rows = []
    for name, _, _ in DISTS:
        g = t[(t["dist"] == name) & (t["exits"] == exits_name)]
        r = {"отступ": name}
        for per, tag in ((sel, "выбор"), (chk, "проверка")):
            m = period_metrics(g, per, INSTRUMENTS)
            for c in COLS:
                r[f"{c} {tag}"] = m.get(c, "—")
        rows.append(r)
    return rows


def grid_of(t: pd.DataFrame, sel: str, chk: str) -> list[dict]:
    out = []
    for ename in EXITS:
        for name, _, _ in DISTS:
            g = t[(t["dist"] == name) & (t["exits"] == ename)]
            m1, m2 = period_metrics(g, sel, INSTRUMENTS), period_metrics(g, chk, INSTRUMENTS)
            out.append({"выходы": ename, "отступ": name, "сделок": m1.get("сделок", 0) + m2.get("сделок", 0),
                        "PF выбор": m1.get("PF", np.nan), "итог выбор": m1.get("итог", np.nan),
                        "PF проверка": m2.get("PF", np.nan), "итог проверка": m2.get("итог", np.nan)})
    return out


def pick_best(grid: list[dict]) -> dict:
    return max(grid, key=lambda r: (r["PF выбор"] if np.isfinite(r["PF выбор"]) else -1))


def inst_table(bt: pd.DataFrame, sel: str, chk: str) -> tuple[list[dict], int, int]:
    """По инструментам: критерий плана (на проверке PF > 1 и без 2 лучших > 0) и строгий вариант (оба периода)."""
    rows, passed_chk, passed_both = [], 0, 0
    for tk in INSTRUMENTS:
        g = bt[bt["instrument"] == tk]
        m1, m2 = period_metrics(g, sel, [tk]), period_metrics(g, chk, [tk])
        ok_chk = (m2.get("сделок", 0) >= 10 and np.isfinite(m2.get("PF", np.nan)) and m2.get("PF", 0) > 1
                  and m2.get("без_2_лучших", -1) > 0)
        ok_both = ok_chk and (m1.get("сделок", 0) >= 10 and np.isfinite(m1.get("PF", np.nan))
                              and m1.get("PF", 0) > 1 and m1.get("без_2_лучших", -1) > 0)
        passed_chk += ok_chk
        passed_both += ok_both
        rows.append({"инструмент": NAMES[tk], "сделок выбор": m1.get("сделок", 0), "PF выбор": m1.get("PF", np.nan),
                     "итог выбор": m1.get("итог", np.nan), "сделок проверка": m2.get("сделок", 0),
                     "PF проверка": m2.get("PF", np.nan), "итог проверка": m2.get("итог", np.nan),
                     "без 2 лучших проверка": m2.get("без_2_лучших", np.nan),
                     "прошёл проверку": "да" if ok_chk else "нет", "оба периода": "да" if ok_both else "нет"})
    return rows, passed_chk, passed_both


def sides_table(bt: pd.DataFrame, sel: str, chk: str) -> list[dict]:
    out = []
    for lab, s in (("обе стороны", 0), ("лонг", 1), ("шорт", -1)):
        g = bt if s == 0 else bt[bt["side"] == s]
        m1, m2 = period_metrics(g, sel, INSTRUMENTS), period_metrics(g, chk, INSTRUMENTS)
        out.append({"сторона": lab, "сделок выбор": m1.get("сделок", 0), "PF выбор": m1.get("PF", np.nan),
                    "итог выбор": m1.get("итог", np.nan), "сделок проверка": m2.get("сделок", 0),
                    "PF проверка": m2.get("PF", np.nan), "итог проверка": m2.get("итог", np.nan),
                    "без 2 лучших проверка": m2.get("без_2_лучших", np.nan)})
    return out


def compare_levels(t3: pd.DataFrame, t1: pd.DataFrame, dist: str, exits: str, sel: str, chk: str) -> list[dict]:
    """Главная таблица итерации: один и тот же вход на двух разметках уровней."""
    out = []
    for lab, t in (("уровни H40 (объём) — итерация 1", t1), ("уровни H99 (касания) — итерация 3", t3)):
        g = t[(t["dist"] == dist) & (t["exits"] == exits)]
        for per, tag in ((sel, "выбор"), (chk, "проверка")):
            m = period_metrics(g, per, INSTRUMENTS)
            out.append({"уровни": lab, "период": per, "сделок": m.get("сделок", 0), "итог": m.get("итог", np.nan),
                        "PF": m.get("PF", np.nan), "без_2_лучших": m.get("без_2_лучших", np.nan),
                        "просадка": m.get("просадка", np.nan), "лет_в_плюсе": m.get("лет_в_плюсе", "—")})
    return out


def cut_table(bl: pd.DataFrame) -> list[dict]:
    """Что отсекает отступ: сколько пробоев доходит до отступа и сколько из них всё равно возвращается."""
    out = []
    for name, dist, kind in DISTS:
        reached = np.ones(len(bl), bool) if dist == 0 else \
            ((bl["ушла_pct"] >= dist) if kind == "pct" else (bl["ушла_atr"] >= dist))
        out.append({"отступ": name, "пробоев": len(bl), "дошло до отступа": int(reached.sum()),
                    "доля дошедших, %": float(reached.mean() * 100),
                    "из них вернулись потом за уровень, %": float(bl.loc[reached, "вернулась"].mean() * 100)})
    return out


def years_table(t: pd.DataFrame, dist: str, exits: str) -> list[dict]:
    """Итог по годам (инструменты поровну) — держится ли результат во времени."""
    g = t[(t["dist"] == dist) & (t["exits"] == exits)]
    g = g[(g["open_dt"] >= PERIODS[list(PERIODS)[0]][0])]
    w = 1.0 / max(g["instrument"].nunique(), 1)
    out = []
    for y, gy in g.groupby(g["open_dt"].dt.year):
        p = gy["profit_pct"]
        gain, loss = p[p > 0].sum(), -p[p < 0].sum()
        out.append({"год": int(y), "сделок": len(gy), "итог": float(p.sum() * w),
                    "PF": float(gain / loss) if loss > 0 else np.nan,
                    "доля выигрышей, %": float((p > 0).mean() * 100)})
    return out


def lookback_table(sel: str, chk: str) -> list[dict]:
    """Устойчивость к длине скользящего окна разметки (1 / 2 / 3 месяца)."""
    out = []
    for name, months in LOOKBACKS.items():
        f = REP / ("trades.csv.gz" if name == MAIN_LB else f"trades_{months}m.csv.gz")
        if not f.exists():
            continue
        t = pd.read_csv(f, parse_dates=["open_dt", "close_dt"])
        for dname, _, _ in DISTS:
            g = t[(t["dist"] == dname) & (t["exits"] == MAIN_EXIT)]
            m1, m2 = period_metrics(g, sel, INSTRUMENTS), period_metrics(g, chk, INSTRUMENTS)
            out.append({"окно разметки": name, "отступ": dname, "сделок": m1.get("сделок", 0) + m2.get("сделок", 0),
                        "PF выбор": m1.get("PF", np.nan), "итог выбор": m1.get("итог", np.nan),
                        "PF проверка": m2.get("PF", np.nan), "итог проверка": m2.get("итог", np.nan)})
        del t
    return out


# ---------------------------------------------------------------- ответ на первый вопрос автора

def vol_mult(prof_day: pd.DataFrame, b: int, w: int = 20) -> float:
    near = prof_day[(prof_day["b"] >= b - w) & (prof_day["b"] <= b + w)]
    if near.empty:
        return float("nan")
    inside = float(near[near["b"] == b]["vol"].sum())
    mean_near = float(near["vol"].sum()) / (2 * w + 1)
    return inside / mean_near if mean_near > 0 else float("nan")


def q1_table(t1: pd.DataFrame, t3: pd.DataFrame, dist: str, exits: str) -> list[dict]:
    """Какие уровни были в итерациях 1–2 и сколько их: по годам для LKOH и SBER (ответ на вопрос автора)."""
    rows = []
    for tk in Q1:
        d = bars(tk)
        pr = profile(tk)
        lv40 = day_levels(d, pr)
        lv99 = pd.read_parquet(levels_file(tk, LOOKBACKS[MAIN_LB]))
        e1 = t1[(t1["instrument"] == tk) & (t1["dist"] == dist) & (t1["exits"] == exits)]
        e3 = t3[(t3["instrument"] == tk) & (t3["dist"] == dist) & (t3["exits"] == exits)]
        for year in range(2021, 2027):
            days = [k for k in lv40 if k.year == year]
            if not days:
                continue
            n40 = [len(lv40[k]) for k in days]
            prices = {int(b) for k in days for b in lv40[k]}
            g99 = lv99[pd.to_datetime(lv99["date"]).dt.year == year]
            rows.append({"бумага": tk, "год": year, "торговых дней": len(days),
                         "уровней H40 в день": round(float(np.mean(n40)), 1),
                         "разных цен H40 за год": len({b // 4 for b in prices}),   # корзины по 0.4% цены
                         "входов H40": int((e1["open_dt"].dt.year == year).sum()),
                         "уровней H99 в день": round(len(g99) / max(g99["date"].nunique(), 1), 1),
                         "разных полос H99 за год": int(np.unique(np.floor(np.log(g99["price"].to_numpy())
                                                                           / np.log(1.004))).size) if len(g99) else 0,
                         "входов H99": int((e3["open_dt"].dt.year == year).sum())})
        del d, pr, lv40, lv99
    return rows


def q1_levels_list(tk: str, lo: str, hi: str) -> list[dict]:
    """Уровни H40 и H99 в окне: цена, объём к соседям, касания — «откуда взят каждый уровень»."""
    d = bars(tk)
    pr = profile(tk)
    lv40 = day_levels(d, pr)
    rows = []
    days = [k for k in lv40 if pd.Timestamp(lo) <= k < pd.Timestamp(hi)]
    seen: dict[int, dict] = {}
    for k in sorted(days):
        pday = pr[(pr["date"] > k - pd.Timedelta(days=40)) & (pr["date"] <= k)]
        for b in lv40[k]:
            b = int(b)
            r = seen.setdefault(b, {"дней в наборе": 0, "объём ×": vol_mult(pday.groupby("b", as_index=False)
                                                                           ["vol"].sum(), b)})
            r["дней в наборе"] += 1
    for b, r in sorted(seen.items(), key=lambda kv: -kv[0]):
        rows.append({"уровень": "H40 (объём)", "цена": float(price_of(b)), "дней в наборе": r["дней в наборе"],
                     "объём × к соседям ±2%": r["объём ×"], "касаний": "—", "ширина, ATR": "—"})
    lv99 = pd.read_parquet(levels_file(tk, LOOKBACKS[MAIN_LB]))
    lv99 = lv99[(pd.to_datetime(lv99["date"]) >= lo) & (pd.to_datetime(lv99["date"]) < hi)]
    if len(lv99):
        lv99 = lv99.assign(key=np.floor(np.log(lv99["price"].to_numpy()) / np.log(1.004)))  # корзина 0.4% цены
        for _, g in lv99.groupby("key"):
            rows.append({"уровень": "H99 (касания)", "цена": float(g["price"].median()),
                         "дней в наборе": int(g["date"].nunique()),
                         "объём × к соседям ±2%": float("nan"),
                         "касаний": round(float(g["touches"].median()), 1),
                         "ширина, ATR": round(float(g["width_atr"].median()), 2)})
    del d, pr, lv40
    return sorted(rows, key=lambda r: (r["уровень"], -r["цена"]))


# ---------------------------------------------------------------- графики

def chart_cmp(rows3: list[dict], rows1: list[dict], exits_name: str, out: Path) -> None:
    """Итог и PF по величине отступа: уровни H40 против уровней H99, выбор и проверка."""
    names = [r["отступ"] for r in rows3]
    x = np.arange(len(names))
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), facecolor=SURF)
    for row, (key, lab) in enumerate((("итог", "итог за период, % (портфель)"), ("PF", "профит-фактор"))):
        for col, (tag, per) in enumerate((("выбор", "выбор 2021–2023"), ("проверка", "проверка 2024–2026"))):
            ax = axes[row, col]
            style(ax)
            for i, (src, rows, c) in enumerate((("уровни H40 (объём)", rows1, INK2),
                                                ("уровни H99 (касания)", rows3, C1))):
                v = [rows[j].get(f"{key} {tag}", np.nan) for j in range(len(names))]
                v = [np.nan if isinstance(q, str) else q for q in v]
                ax.bar(x + (i - 0.5) * 0.38, v, width=0.36, color=c, label=src, linewidth=0)
            ax.axhline(1.0 if key == "PF" else 0.0, color=INK, lw=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(names, fontsize=9)
            ax.set_ylabel(lab, color=INK2, fontsize=9)
            ax.set_title(per, color=INK, fontsize=10, loc="left")
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=9)
    fig.suptitle(f"Уровни по касаниям (H99) не спасают пробой: минус остаётся · выходы «{exits_name}»",
                 color=INK, fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=135, facecolor=SURF)
    plt.close(fig)


def chart_trades(t: pd.DataFrame, lo: str, hi: str, title: str, out: Path) -> None:
    """Сделки выбранного варианта на дневных свечах по всем 8 инструментам (вход, выход, полоса уровня)."""
    fig, axes = plt.subplots(4, 2, figsize=(14, 15), facecolor=SURF)
    for ax, tk in zip(axes.ravel(), INSTRUMENTS):
        d = bars(tk)
        dd = daily(d[(d.index >= lo) & (d.index < hi)])
        pos = pd.Series(np.arange(len(dd)), index=dd.index)
        style(ax)
        candles(ax, dd)
        g = t[(t["instrument"] == tk) & (t["open_dt"] >= lo) & (t["open_dt"] < hi)]
        for r in g.itertuples():
            x0 = pos.get(pd.Timestamp(r.open_dt).normalize())
            x1 = pos.get(pd.Timestamp(r.close_dt).normalize())
            if x0 is None or (isinstance(x0, float) and np.isnan(x0)):
                continue
            col = C1 if r.side > 0 else C2
            ax.plot([x0], [r.open_price], "^" if r.side > 0 else "v", color=col, ms=5, mew=0)
            ax.fill_between([x0 - 6, x0 + 6], r.level_lo, r.level_hi, color=col, alpha=0.18, linewidth=0)
            if x1 is not None and not (isinstance(x1, float) and np.isnan(x1)):
                ax.plot([x1], [r.exit_price], "x", color=col, ms=4, mew=1.0)
                ax.plot([x0, x1], [r.open_price, r.exit_price], color=col, lw=0.6, alpha=0.35)
        itog = g["profit_pct"].sum()
        ax.set_title(f"{NAMES[tk]} · сделок {len(g)}, итог {itog:+.0f}%", color=INK, fontsize=10, loc="left")
        step = max(len(dd) // 6, 1)
        ax.set_xticks(np.arange(len(dd))[::step])
        ax.set_xticklabels([f"{x:%m.%y}" for x in dd.index[::step]])
        del d, dd
    fig.suptitle(title, color=INK, fontsize=13, x=0.01, ha="left")
    fig.text(0.01, 0.005, "синее — лонг, оранжевое — шорт; ▲▼ вход, × выход, полоса — пробитый уровень H99",
             color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0.015, 1, 0.975))
    fig.savefig(out, dpi=135, facecolor=SURF)
    plt.close(fig)


def chart_levels_cmp(out: Path) -> None:
    """Ответ на вопрос автора: где уровни по объёму (H40) и где по касаниям (H99) — на одном и том же окне."""
    lo, hi = Q1_WIN
    fig, axes = plt.subplots(len(Q1), 1, figsize=(13, 4.2 * len(Q1)), facecolor=SURF)
    for ax, tk in zip(np.ravel(axes), Q1):
        d = bars(tk)
        w = d[(d.index >= lo) & (d.index < hi)]
        style(ax)
        x = candles(ax, w, w=0.7)
        days = pd.DatetimeIndex(sorted(w.index.normalize().unique()))
        spans = {dd: (int(np.flatnonzero(w.index.normalize() == dd)[0]),
                      int(np.flatnonzero(w.index.normalize() == dd)[-1])) for dd in days}
        lv40 = day_levels(d, profile(tk))
        p40 = set()
        for k, v in lv40.items():                       # уровень по объёму — только на тех днях, когда он в наборе
            if k not in spans:
                continue
            a, b = spans[k]
            for p in price_of(v):
                ax.hlines(float(p), a - 0.5, b + 0.5, color=INK2, lw=1.2, ls="--", alpha=0.85)
                p40.add(round(float(p), 2))
        lv99 = pd.read_parquet(levels_file(tk, LOOKBACKS[MAIN_LB]))
        lv99 = lv99[(pd.to_datetime(lv99["date"]) >= lo) & (pd.to_datetime(lv99["date"]) < hi)]
        for _, r in lv99.iterrows():
            sp = spans.get(pd.Timestamp(r["date"]))
            if sp is None:
                continue
            ax.fill_between([sp[0] - 0.5, sp[1] + 0.5], r["lo"], r["hi"], color=C1, alpha=0.3, linewidth=0)
        ax.set_title(f"{NAMES[tk]} · пунктир — {len(p40)} уровней по объёму (H40), синие полосы — уровни по "
                     f"касаниям (H99); каждый нарисован только на тех днях, когда он в наборе",
                     color=INK, fontsize=10, loc="left")
        step = max(len(w) // 8, 1)
        ax.set_xticks(x[::step])
        ax.set_xticklabels([f"{t:%d.%m}" for t in w.index[::step]], fontsize=8)
        del d, lv40
    fig.suptitle("Откуда брались уровни: объёмные пики (итерации 1–2) и касания цены (итерация 3) — это разные цены",
                 color=INK, fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=135, facecolor=SURF)
    plt.close(fig)


def chart_years(t3: pd.DataFrame, t1: pd.DataFrame, dist: str, exits: str, out: Path) -> None:
    """Итог по годам на двух разметках уровней — держится ли результат во времени."""
    y3, y1 = years_table(t3, dist, exits), years_table(t1, dist, exits)
    years = sorted({r["год"] for r in y3} | {r["год"] for r in y1})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), facecolor=SURF)
    for ax, (key, lab) in zip(axes, (("итог", "итог за год, % (портфель)"), ("PF", "профит-фактор года"))):
        style(ax)
        for i, (srcname, rows, c) in enumerate((("уровни H40 (объём)", y1, INK2),
                                                ("уровни H99 (касания)", y3, C1))):
            m = {r["год"]: r[key] for r in rows}
            ax.bar(np.arange(len(years)) + (i - 0.5) * 0.38, [m.get(y, np.nan) for y in years], width=0.36,
                   color=c, label=srcname, linewidth=0)
        ax.axhline(1.0 if key == "PF" else 0.0, color=INK, lw=0.8)
        ax.set_xticks(np.arange(len(years)))
        ax.set_xticklabels(years)
        ax.set_ylabel(lab, color=INK2, fontsize=9)
        if key == "итог":
            ax.legend(frameon=False, fontsize=9)
    fig.suptitle(f"По годам: ни одна разметка уровней не выводит пробой в плюс (отступ {dist}, «{exits}»)",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=135, facecolor=SURF)
    plt.close(fig)


def chart_cut(cut3: list[dict], cut1: list[dict], out: Path) -> None:
    """Сколько пробоев доходит до отступа и сколько из них всё равно возвращается за уровень."""
    names = [r["отступ"] for r in cut3]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), facecolor=SURF)
    for ax, (key, lab) in zip(axes, (("доля дошедших, %", "доля пробоев, дошедших до отступа, %"),
                                     ("из них вернулись потом за уровень, %",
                                      "из дошедших вернулись за уровень, %"))):
        style(ax)
        for i, (srcname, rows, c) in enumerate((("уровни H40 (объём)", cut1, INK2),
                                                ("уровни H99 (касания)", cut3, C1))):
            m = {r["отступ"]: r[key] for r in rows}
            ax.bar(x + (i - 0.5) * 0.38, [m.get(n, np.nan) for n in names], width=0.36, color=c, label=srcname,
                   linewidth=0)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=9)
        ax.set_ylabel(lab, color=INK2, fontsize=9)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Ложные пробои: отступ отсекает часть, но у уровней по касаниям возвратов не меньше",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=135, facecolor=SURF)
    plt.close(fig)


# ---------------------------------------------------------------- отчёт

def verdict(o: dict) -> list[str]:
    best, cmp_rows = o["best"], o["cmp"]
    chk3 = [r for r in cmp_rows if r["уровни"].startswith("уровни H99") and "проверка" in r["период"]][0]
    sel3 = [r for r in cmp_rows if r["уровни"].startswith("уровни H99") and "выбор" in r["период"]][0]
    chk1 = [r for r in cmp_rows if r["уровни"].startswith("уровни H40") and "проверка" in r["период"]][0]
    sel1 = [r for r in cmp_rows if r["уровни"].startswith("уровни H40") and "выбор" in r["период"]][0]
    sides = {r["сторона"]: r for r in o["sides"]}
    rnd = o["rnd"]
    out = [f"**Итерация 3 не меняет вывода H98: на уровнях, размеченных по правилам H99, вход после пробоя тоже в "
           f"минусе. Лучший вариант на выборе — отступ {best['отступ']}, выходы «{best['выходы']}»: "
           f"PF {fmt(sel3['PF'])} и итог {fmt(sel3['итог'], 1)}% на 2021–2023, PF {fmt(chk3['PF'])} и "
           f"{fmt(chk3['итог'], 1)}% на 2024–2026. Критерий плана (на проверке PF > 1 и итог без 2 лучших сделок "
           f"больше нуля) прошли {o['passed_chk']} инструментов из 8 при нужных 4.**", "",
           f"* **Ответ на первый вопрос.** Уровни в итерациях 1–2 я не выбирал глазами: их ставил код по правилам "
           f"H40 — профиль объёма по ценам за прошлые 20 торговых дней (корзина 0.1% цены), «большой уровень» — пик "
           f"профиля, где объём вдвое выше среднего по соседним ±2% цены; набор пересчитывался каждый торговый день "
           f"и только по закрытым дням. Таких уровней выходит мало — "
           f"{o['n40']:.1f} на день, поэтому на графиках они и выглядят выборочными. Уровни по правилам H99 "
           f"(касания) — это **другие цены**: их {o['n99']:.1f} на день, и в H99 уже было показано, что объём в них "
           f"не выше, чем по соседним ценам (медиана ×0.89).",
           f"* **Разметка меняет число сделок, но не знак итога.** Один и тот же вход на двух разметках: по уровням "
           f"H40 — {sel1['сделок']} сделок и {fmt(sel1['итог'], 1)}% на выборе, {chk1['сделок']} и "
           f"{fmt(chk1['итог'], 1)}% на проверке; по уровням H99 — {sel3['сделок']} и {fmt(sel3['итог'], 1)}%, "
           f"{chk3['сделок']} и {fmt(chk3['итог'], 1)}%. Сделок стало втрое больше (уровней в день больше), итог "
           f"остался отрицательным в оба периода.",
           f"* **Ложные пробои не исчезли.** Из {o['n_brk']} пробоев уровней H99 за 2021–2026 "
           f"{o['back_all']:.0f}% возвращаются за уровень в течение {WAIT} часов; до отступа 0.5% доходит "
           f"{o['reached_05']:.0f}% пробоев, и {o['back_05']:.0f}% из них потом всё равно возвращаются — это те же "
           f"числа, что на уровнях H40 ({o['back_all_1']:.0f}% и {o['back_05_1']:.0f}%).",
           f"* **Против случайных входов преимущество пропадает.** На выборе правило даёт "
           f"{fmt(rnd[0]['итог стратегии'], 1)}% против {fmt(rnd[0]['итог случайных (среднее)'], 1)}% у случайных "
           f"входов с теми же выходами (лучше правила {rnd[0]['доля случайных лучше'] * 100:.0f}% наборов), а на "
           f"проверке — {fmt(rnd[1]['итог стратегии'], 1)}% против {fmt(rnd[1]['итог случайных (среднее)'], 1)}%, и "
           f"лучше правила уже {rnd[1]['доля случайных лучше'] * 100:.0f}% наборов: на новых данных вход по пробою "
           f"уровня H99 почти не отличим от входа в случайный час. У уровней H40 на проверке было 7%.",
           f"* **Спасительной половины нет.** В итерации 1 весь минус сидел в шортах, а лонги были в плюсе; здесь в "
           f"минусе обе стороны — лонг PF {fmt(sides['лонг']['PF выбор'])} / {fmt(sides['лонг']['PF проверка'])} "
           f"({fmt(sides['лонг']['итог выбор'], 1)}% и {fmt(sides['лонг']['итог проверка'], 1)}%), шорт "
           f"{fmt(sides['шорт']['PF выбор'])} / {fmt(sides['шорт']['PF проверка'])} "
           f"({fmt(sides['шорт']['итог выбор'], 1)}% и {fmt(sides['шорт']['итог проверка'], 1)}%). «Только лонг» "
           f"прошло критерий у {o['long_passed_chk']} бумаг из 8.",
           f"* **Не вопрос настроек разметки.** Длина скользящего окна 1 / 2 / 3 месяца и 5 отступов — "
           f"{o['n_lb']} сочетаний: PF на проверке {o['lb_pf_lo']:.2f}–{o['lb_pf_hi']:.2f}, выше единицы ни одно."]
    return out


def write_doc(o: dict) -> None:
    sel, chk = list(PERIODS)
    cov = pd.read_csv(REP / "coverage.csv")
    lines = ["# Пробои уровней по разметке H99 (H98, итерация 3)", "",
             "Уточнение автора (банк гипотез, Тимур): (1) на основе каких выводов размечались уровни для Лукойла и",
             "Сбера в итерациях 1–2; (2) разметить уровни из тех же предпосылок, что в H99, пересчитать по ним",
             "торговлю на пробоях и собрать HTML-страницу, где кроме сделок обозначены сами уровни.",
             "",
             "**Что проверяли.** Меняется ли итог стратегии «вход после пробоя уровня с отступом», если уровни брать",
             "не из профиля объёма (правила H40 — так считались итерации 1 и 2), а по разметке H99 (зигзаг +",
             "плотность вершин и впадин). Вход, выходы, издержки и периоды — те же, что в итерации 1.",
             "",
             "**Уровни H99 на всей истории.** Та же функция, что размечала отрезки H99 (`h99_levels.levels`): зигзаг",
             "с порогами 2.5 и 5 ATR, вес точки по размаху колена, плотность с допуском 0.4 ATR (но не меньше 1.5%",
             "размаха окна), полоса уровня от нижней до верхней опорной точки, уровень живёт при двух касаниях,",
             "разнесённых не меньше чем на 48 часов, с отходом цены между ними не меньше 1.5 ATR, не больше 5",
             "уровней на окно. Отличие от H99 — вместо фиксированных отрезков **скользящее окно**: на каждый",
             "торговый день уровни считаются заново по последним 1 / 2 / 3 месяцам закрытых часов (ответ автора:",
             "«ориентируйся на контекст конкретной ситуации — тренд, рыночный канал»). Основной вариант — окно",
             f"{MAIN_LB}. Будущего код не видит: окно заканчивается последним часом предыдущего дня.",
             "",
             "**Вход.** Уровень теперь полоса: пробой — закрытие часа за дальней границей полосы (верхней для лонга,",
             f"нижней для шорта), дальше ждём отступа не дольше {WAIT} часов, вход по рынку на открытии следующего",
             "часа; вернулась цена за уровень — вход отменяется. Отступы 0 / 0.25% / 0.5% / 0.5 ATR / 1 ATR,",
             "выходы — три набора из итерации 1, издержки 0.2% за круг по акциям (0.18% по фьючерсу) и 0.05% за",
             "ночь в шорте. Выбор 2021–2023, проверка 2024–2026.",
             "",
             "Расчёт: `scripts/h98_3_levels.py`, отчёт — `scripts/h98_3_report.py`, страница —",
             "`scripts/h98_3_page.py`; таблицы — `reports/h98_3/`.",
             ""]
    lines += [MARK[0], "## Вывод", ""] + verdict(o) + [MARK[1], ""]
    lines += ["## Главное сравнение: уровни H40 против уровней H99", "",
              f"Один и тот же вход (отступ {o['best']['отступ']}, выходы «{o['best']['выходы']}»), 8 инструментов",
              "поровну:", "",
              table(o["cmp"], ["уровни", "период", "сделок", "итог", "PF", "без_2_лучших", "просадка",
                               "лет_в_плюсе"]),
              "", "![уровни H40 против H99](h98_3/cmp.png)", "",
              f"Отступ × период на уровнях H99, набор выходов «{MAIN_EXIT}»:", "",
              table(o["rows3"], ["отступ", "сделок выбор", "итог выбор", "PF выбор", "без_2_лучших выбор",
                                 "сделок проверка", "итог проверка", "PF проверка", "без_2_лучших проверка"]),
              "", "Устойчивость к набору выходов:", "",
              table(o["grid"], ["выходы", "отступ", "сделок", "PF выбор", "итог выбор", "PF проверка",
                                "итог проверка"]),
              "", "Устойчивость к длине скользящего окна разметки:", "",
              table(o["lb"], ["окно разметки", "отступ", "сделок", "PF выбор", "итог выбор", "PF проверка",
                              "итог проверка"]),
              "", "## По инструментам, сторонам и годам", "",
              table(o["inst_rows"], ["инструмент", "сделок выбор", "PF выбор", "итог выбор", "сделок проверка",
                                     "PF проверка", "итог проверка", "без 2 лучших проверка", "прошёл проверку",
                                     "оба периода"]),
              "", "Лонг и шорт отдельно:", "",
              table(o["sides"], ["сторона", "сделок выбор", "PF выбор", "итог выбор", "сделок проверка",
                                 "PF проверка", "итог проверка", "без 2 лучших проверка"]),
              "", "Только лонг по инструментам:", "",
              table(o["long_rows"], ["инструмент", "сделок выбор", "PF выбор", "итог выбор", "сделок проверка",
                                     "PF проверка", "итог проверка", "без 2 лучших проверка", "прошёл проверку"]),
              "", "По годам (уровни H99, выбранный вариант):", "",
              table(o["years"], ["год", "сделок", "итог", "PF", "доля выигрышей, %"]),
              "", "![по годам](h98_3/years.png)", "",
              "Случайные входы (столько же сделок в тот же период, те же выходы):", "",
              table(o["rnd"], ["период", "итог стратегии", "итог случайных (среднее)", "p05", "p95",
                               "доля случайных лучше"]),
              "", "## Ложные пробои", "",
              "Уровни H99 — что отсекает отступ (все пробои 2021–2026):", "",
              table(o["cut3"], ["отступ", "пробоев", "дошло до отступа", "доля дошедших, %",
                                "из них вернулись потом за уровень, %"]),
              "", "То же на уровнях H40 (итерация 1) — для сравнения:", "",
              table(o["cut1"], ["отступ", "пробоев", "дошло до отступа", "доля дошедших, %",
                                "из них вернулись потом за уровень, %"]),
              "", "![ложные пробои](h98_3/cut.png)", "",
              "## Ответ на первый вопрос: какие уровни были в итерациях 1–2", "",
              "Уровни не выбирались вручную. В итерациях 1–2 их ставил код по правилам H40 (профиль объёма), и таких",
              "уровней мало — 1–2 на день; в итерации 3 уровни ставятся по правилам H99 (касания), их 4–5 на день.",
              "Это разные цены: объём копится там, где цена стоит, а касания — там, где она разворачивается.", "",
              table(o["q1"], ["бумага", "год", "торговых дней", "уровней H40 в день", "разных цен H40 за год",
                              "входов H40", "уровней H99 в день", "разных полос H99 за год", "входов H99"]),
              "", "![уровни H40 и H99 на одном окне](h98_3/levels_cmp.png)", "",
              f"Уровни в окне {Q1_WIN[0]} — {Q1_WIN[1]} по Лукойлу (каждый уровень — откуда он взят):", "",
              table(o["q1_lkoh"], ["уровень", "цена", "дней в наборе", "объём × к соседям ±2%", "касаний",
                                   "ширина, ATR"]),
              "", "## Сделки на свечах", "",
              "![сделки, проверка](h98_3/trades_check.png)", "",
              "![сделки, выбор](h98_3/trades_select.png)", "",
              "## Страница со сделками и уровнями", "",
              "`docs/results/h98_3_page/breakout_levels.html` — самодостаточный файл (открывается двойным щелчком,",
              "без интернета и без входа на claude.ai): часовые свечи, сделки правила и полосы уровней H99, пробои",
              "которых стали входами; каждый уровень подписан (касания, ширина, объём к соседям) и нарисован только",
              "на тех днях, когда он действует.", "",
              "## Покрытие данных и разметки", "",
              table(cov.to_dict("records"), list(cov.columns)), ""]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--no-charts", action="store_true")
    a = ap.parse_args(argv)
    VIZ.mkdir(parents=True, exist_ok=True)
    sel, chk = list(PERIODS)
    t3 = pd.read_csv(REP / "trades.csv.gz", parse_dates=["open_dt", "close_dt"])
    t1 = pd.read_csv(REP1 / "trades.csv.gz", parse_dates=["open_dt", "close_dt"])

    grid = grid_of(t3, sel, chk)
    pd.DataFrame(grid).to_csv(REP / "grid_exits.csv", index=False)
    best = pick_best(grid)
    bt = t3[(t3["dist"] == best["отступ"]) & (t3["exits"] == best["выходы"])]
    rows3 = rows_for(t3, MAIN_EXIT, sel, chk)
    pd.DataFrame(rows3).to_csv(REP / "by_dist.csv", index=False)
    rows1 = rows_for(t1, MAIN_EXIT, sel, chk)

    cmp_rows = compare_levels(t3, t1, best["отступ"], best["выходы"], sel, chk)
    pd.DataFrame(cmp_rows).to_csv(REP / "cmp_levels.csv", index=False)
    inst_rows, passed_chk, passed_both = inst_table(bt, sel, chk)
    pd.DataFrame(inst_rows).to_csv(REP / "by_instrument.csv", index=False)
    sides = sides_table(bt, sel, chk)
    lt = bt[bt["side"] > 0]
    long_rows, long_passed_chk, _ = inst_table(lt, sel, chk)
    pd.DataFrame(long_rows).to_csv(REP / "long_by_instrument.csv", index=False)
    years = years_table(t3, best["отступ"], best["выходы"])
    pd.DataFrame(years).to_csv(REP / "years.csv", index=False)
    lb = lookback_table(sel, chk)
    pd.DataFrame(lb).to_csv(REP / "lookbacks.csv", index=False)

    # ---- случайные входы
    cache = {tk: bars(tk) for tk in INSTRUMENTS}
    rng = np.random.default_rng(42)
    rnd = []
    for per in (sel, chk):
        lo, hi = PERIODS[per]
        act = period_metrics(bt, per, INSTRUMENTS)
        plan = {}
        for tk in INSTRUMENTS:
            g = bt[(bt["instrument"] == tk) & (bt["open_dt"] >= lo) & (bt["open_dt"] < hi)]
            plan[tk] = (len(g), float((g["side"] > 0).mean()) if len(g) else 0.5)
        tot, pf = [], []
        for _ in range(a.reps):
            parts = [random_trades(cache[tk], tk, plan[tk][0], plan[tk][1], EXITS[best["выходы"]], rng, lo, hi)
                     for tk in INSTRUMENTS]
            parts = [p for p in parts if len(p)]
            if not parts:
                continue
            m = metrics_all(pd.concat(parts, ignore_index=True))
            tot.append(m["итог"])
            pf.append(m["PF"])
        rnd.append({"период": per, "итог стратегии": act.get("итог", np.nan), "PF стратегии": act.get("PF", np.nan),
                    "итог случайных (среднее)": float(np.mean(tot)), "p05": float(np.percentile(tot, 5)),
                    "p95": float(np.percentile(tot, 95)), "PF случайных (среднее)": float(np.nanmean(pf)),
                    "доля случайных лучше": float(np.mean(np.array(tot) >= act.get("итог", -1e9)))})
    pd.DataFrame(rnd).to_csv(REP / "random.csv", index=False)
    del cache

    # ---- ложные пробои на двух разметках
    bl3 = pd.read_csv(REP / "breakouts.csv.gz", parse_dates=["hour"])
    bl1 = pd.read_csv(REP1 / "breakouts.csv.gz", parse_dates=["hour"])
    cut3, cut1 = cut_table(bl3), cut_table(bl1)
    pd.DataFrame(cut3).to_csv(REP / "cut.csv", index=False)

    # ---- ответ на первый вопрос
    q1 = q1_table(t1, t3, best["отступ"], best["выходы"])
    pd.DataFrame(q1).to_csv(REP / "q1_levels.csv", index=False)
    q1_lkoh = q1_levels_list("LKOH", *Q1_WIN)
    pd.DataFrame(q1_lkoh).to_csv(REP / "q1_lkoh_window.csv", index=False)

    cov = pd.read_csv(REP / "coverage.csv")
    cov1 = pd.read_csv(REP1 / "coverage.csv")
    row05 = [r for r in cut3 if r["отступ"] == "0.5%"][0]
    row05_1 = [r for r in cut1 if r["отступ"] == "0.5%"][0]
    o = {"best": best, "cmp": cmp_rows, "rows3": rows3, "grid": grid, "lb": lb, "inst_rows": inst_rows,
         "sides": sides, "long_rows": long_rows, "years": years, "rnd": rnd, "cut3": cut3, "cut1": cut1,
         "q1": q1, "q1_lkoh": q1_lkoh, "passed_chk": passed_chk, "passed_both": passed_both,
         "long_passed_chk": long_passed_chk,
         "n40": float(cov1["уровней в день"].mean()),
         "n99": float(cov[cov["окно"] == MAIN_LB]["уровней в день"].mean()),
         "n_brk": len(bl3), "back_all": float(bl3["вернулась"].mean() * 100),
         "back_all_1": float(bl1["вернулась"].mean() * 100),
         "reached_05": row05["доля дошедших, %"], "back_05": row05["из них вернулись потом за уровень, %"],
         "back_05_1": row05_1["из них вернулись потом за уровень, %"],
         "n_lb": len(lb),
         "lb_pf_lo": float(np.nanmin([r["PF проверка"] for r in lb])) if lb else float("nan"),
         "lb_pf_hi": float(np.nanmax([r["PF проверка"] for r in lb])) if lb else float("nan")}
    write_doc(o)
    if not a.no_charts:
        chart_cmp(rows_for(t3, best["выходы"], sel, chk), rows_for(t1, best["выходы"], sel, chk),
                  best["выходы"], VIZ / "cmp.png")
        chart_years(t3, t1, best["отступ"], best["выходы"], VIZ / "years.png")
        chart_cut(cut3, cut1, VIZ / "cut.png")
        chart_levels_cmp(VIZ / "levels_cmp.png")
        lo, hi = PERIODS[chk]
        chart_trades(bt, lo, hi, f"H98.3: сделки на пробое уровня H99 с отступом {best['отступ']} "
                                 f"({best['выходы']}), проверка 2024–2026", VIZ / "trades_check.png")
        lo2, hi2 = PERIODS[sel]
        chart_trades(bt, lo2, hi2, f"H98.3: те же правила на выборе 2021–2023 (отступ {best['отступ']})",
                     VIZ / "trades_select.png")
    print(f"готово: {DOC.relative_to(ROOT)}, вариант {best['отступ']} / {best['выходы']}, "
          f"прошло проверку {passed_chk}/8 (оба периода {passed_both}/8)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
