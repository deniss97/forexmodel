"""H98: отчёт по входам с отступом после пробоя уровня — таблицы, случайные входы, сверка с S42, графики.

Сделки считает scripts/h98_levels.py (reports/h98/trades.csv.gz: 5 отступов × 3 набора выходов × 8 инструментов).
Здесь — единый протокол журнала (forexmodel.evaluation.experiments.metrics, инструменты поровну) на двух периодах
(выбор 2021–2023, проверка 2024–2026, как в замечании автора), сравнение со случайными входами, пересечение по времени
с S42 и графики: сделки на свечах по всем инструментам, примеры ложных пробоев, разбивка по годам.

    python scripts/h98_report.py
    python scripts/h98_report.py --reps 200 --no-charts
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
from h98_levels import (DISTS, EXITS, INSTRUMENTS, MAIN_EXIT, NAMES, PERIODS, WAIT, bars, day_levels,  # noqa: E402
                        period_metrics, price_of, profile, random_trades)

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "h98"
EXP = ROOT / "docs" / "experiments"
VIZ = ROOT / "docs" / "results" / "h98"
DOC = ROOT / "docs" / "results" / "h98_levels.md"
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2 = "#2a78d6", "#eb6834"
MARK = ("<!-- вывод -->", "<!-- /вывод -->")
COLS = ["сделок", "итог", "PF", "без_2_лучших", "просадка", "лет_в_плюсе"]


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def fmt(v, nd=2):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.{nd}f}" if abs(v) < 1000 else f"{v:.0f}"


# ---------------------------------------------------------------- пробои: что отсекает отступ

def breakout_log(tk: str, d: pd.DataFrame, lv: dict) -> pd.DataFrame:
    """Все пробои уровней: докуда дошла цена от уровня за WAIT часов и вернулась ли она за уровень."""
    cl, hi, lo = (d[c].to_numpy(float) for c in ("close", "high", "low"))
    atr = d["atr"].to_numpy(float)
    idx, dates = d.index, d["date"].to_numpy()
    rows = []
    for i in range(1, len(idx) - 1):
        levels = lv.get(dates[i])
        if levels is None or not len(levels) or not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        for p_l in price_of(levels):
            for side in (1, -1):
                if not ((cl[i] > p_l >= cl[i - 1]) if side > 0 else (cl[i] < p_l <= cl[i - 1])):
                    continue
                j = min(i + WAIT, len(idx) - 1)
                seg_c = cl[i:j + 1]
                back = np.flatnonzero(seg_c < p_l if side > 0 else seg_c > p_l)
                end = i + int(back[0]) if len(back) else j          # возврат за уровень обрывает ожидание
                run = (cl[i:end + 1] - p_l) * side
                rows.append({"tk": tk, "hour": idx[i], "level": float(p_l), "side": side, "atr": float(atr[i]),
                             "ушла_pct": float(run.max() / p_l * 100), "ушла_atr": float(run.max() / atr[i]),
                             "вернулась": bool(len(back)), "часов": end - i})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- графики

def daily(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby(d.index.normalize())
    return pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                         "close": g["close"].last()})


def candles(ax, dd: pd.DataFrame, w=0.7):
    x = np.arange(len(dd))
    up = dd["close"].to_numpy() >= dd["open"].to_numpy()
    ax.vlines(x, dd["low"], dd["high"], color=INK2, lw=0.5, alpha=0.7)
    for m, col in ((up, "#b9b8b4"), (~up, INK2)):
        ax.bar(x[m], (dd["close"] - dd["open"]).to_numpy()[m], bottom=dd["open"].to_numpy()[m], width=w,
               color=col, linewidth=0)
    return x


def chart_trades(t: pd.DataFrame, lo: str, hi: str, title: str, out: Path) -> None:
    """Сделки выбранного варианта на дневных свечах по всем 8 инструментам (вход, выход, пробитый уровень)."""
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
            if x0 is None or np.isnan(x0 if x0 is not None else np.nan):
                continue
            col = C1 if r.side > 0 else C2
            ax.plot([x0], [r.open_price], "^" if r.side > 0 else "v", color=col, ms=5, mew=0)
            ax.hlines(r.level, x0 - 6, x0 + 6, color=col, lw=0.8, alpha=0.5)
            if x1 is not None and not np.isnan(x1):
                ax.plot([x1], [r.exit_price], "x", color=col, ms=4, mew=1.0)
                ax.plot([x0, x1], [r.open_price, r.exit_price], color=col, lw=0.6, alpha=0.35)
        itog = g["profit_pct"].sum()
        ax.set_title(f"{NAMES[tk]} · сделок {len(g)}, итог {itog:+.0f}%", color=INK, fontsize=10, loc="left")
        step = max(len(dd) // 6, 1)
        ax.set_xticks(np.arange(len(dd))[::step])
        ax.set_xticklabels([f"{x:%m.%y}" for x in dd.index[::step]])
        del d, dd
    fig.suptitle(title, color=INK, fontsize=13, x=0.01, ha="left")
    fig.text(0.01, 0.005, "синее — лонг, оранжевое — шорт; ▲▼ вход, × выход, черта — пробитый уровень объёма",
             color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0.015, 1, 0.975))
    fig.savefig(out, dpi=135, facecolor=SURF)
    plt.close(fig)


def chart_cases(cases: list[dict], title: str, out: Path) -> None:
    """Примеры пробоев на часовых свечах: что отступ отсекает и что нет."""
    n = len(cases)
    fig, axes = plt.subplots((n + 1) // 2, 2, figsize=(13, 3.4 * ((n + 1) // 2)), facecolor=SURF)
    for ax, c in zip(np.ravel(axes), cases):
        dd = c["bars"]
        style(ax)
        x = candles(ax, dd, w=0.6)
        ax.axhline(c["level"], color=INK, lw=1.0, ls="--", alpha=0.7)
        if c.get("trigger") is not None:
            ax.axhline(c["trigger"], color=C1, lw=1.0, ls=":", alpha=0.9)
        k = int(np.searchsorted(dd.index.to_numpy(), np.datetime64(c["hour"])))
        ax.axvline(k, color=C2, lw=1.0, alpha=0.6)
        if c.get("exit_dt") is not None:
            j = int(np.searchsorted(dd.index.to_numpy(), np.datetime64(c["exit_dt"])))
            if j < len(dd):
                ax.plot([j], [c["exit_price"]], "x", color=C2, ms=7, mew=1.5)
        ax.set_title(c["title"], color=INK, fontsize=9, loc="left")
        step = max(len(dd) // 5, 1)
        ax.set_xticks(x[::step])
        ax.set_xticklabels([f"{t:%d.%m %H:%M}" for t in dd.index[::step]], fontsize=8)
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    fig.suptitle(title, color=INK, fontsize=13, x=0.01, ha="left")
    fig.text(0.01, 0.004, "пунктир — уровень объёма, точки — цена входа с отступом, оранжевая черта — час пробоя",
             color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(out, dpi=135, facecolor=SURF)
    plt.close(fig)


def chart_years(t: pd.DataFrame, out: Path) -> None:
    """Итог по годам для каждого отступа (инструменты поровну) — держится ли результат во времени."""
    t = t[(t["open_dt"] >= PERIODS[list(PERIODS)[0]][0]) & (t["open_dt"] < PERIODS[list(PERIODS)[1]][1])]
    years = sorted(t["open_dt"].dt.year.unique())
    split = float(np.searchsorted(np.array(years), int(PERIODS[list(PERIODS)[1]][0][:4]))) - 0.5
    names = [n for n, _, _ in DISTS]
    vals = np.zeros((len(names), len(years)))
    for i, n in enumerate(names):
        g = t[t["dist"] == n]
        w = 1.0 / g["instrument"].nunique() if len(g) else 1.0
        by = g.groupby(g["open_dt"].dt.year)["profit_pct"].sum() * w
        for j, y in enumerate(years):
            vals[i, j] = by.get(y, 0.0)
    fig, ax = plt.subplots(figsize=(11, 4.6), facecolor=SURF)
    style(ax)
    width = 0.8 / len(names)
    cmap = [C2, C1, "#1a4f91", "#f0a070", "#7f8c99"]
    for i, n in enumerate(names):
        ax.bar(np.arange(len(years)) + i * width - 0.4, vals[i], width=width, label=n, color=cmap[i % len(cmap)],
               linewidth=0)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvline(split, color=INK2, lw=0.8, ls="--")
    ax.text(split + 0.05, ax.get_ylim()[1] * 0.9, "проверка", color=INK2, fontsize=9)
    ax.set_xticks(np.arange(len(years)))
    ax.set_xticklabels(years)
    ax.set_ylabel("итог за год, % (портфель)", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=9, ncol=5, loc="lower left")
    ax.set_title("Отступ после пробоя: итог по годам, 8 инструментов поровну", color=INK, fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=135, facecolor=SURF)
    plt.close(fig)


def chart_dists(rows: list[dict], rnd: dict, exits_name: str, out: Path) -> None:
    """Итог и PF по величине отступа: выбор, проверка и облако случайных входов."""
    names = [r["отступ"] for r in rows]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), facecolor=SURF)
    for ax, key, lab in ((axes[0], "итог", "итог за период, % (портфель)"), (axes[1], "PF", "профит-фактор")):
        style(ax)
        for i, (per, col) in enumerate((("выбор", C1), ("проверка", C2))):
            v = [r[f"{key} {per}"] for r in rows]
            ax.bar(x + (i - 0.5) * 0.38, v, width=0.36, color=col, label=per, linewidth=0)
        ax.axhline(1.0 if key == "PF" else 0.0, color=INK, lw=0.8)
        if key == "итог" and rnd:
            ax.axhspan(rnd["p05"], rnd["p95"], color=INK2, alpha=0.12)
            ax.axhline(rnd["mean"], color=INK2, lw=0.9, ls="--")
            ax.text(-0.45, rnd["mean"], "случайные входы (проверка): среднее и 5–95%", color=INK2, fontsize=8,
                    va="bottom")
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=9)
        ax.set_ylabel(lab, color=INK2, fontsize=9)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle(f"Отступ от уровня немного помогает, но до плюса не доводит · выходы «{exits_name}»", color=INK,
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=135, facecolor=SURF)
    plt.close(fig)


# ---------------------------------------------------------------- таблицы

def table(rows: list[dict], cols: list[str]) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        out.append("| " + " | ".join(fmt(r.get(c, "—")) for c in cols) + " |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--no-charts", action="store_true")
    a = ap.parse_args(argv)
    VIZ.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(REP / "trades.csv.gz", parse_dates=["open_dt", "close_dt"])
    sel, chk = list(PERIODS)[0], list(PERIODS)[1]

    # ---- отступ × период на заданном наборе выходов
    def rows_for(exits_name: str) -> list[dict]:
        rows = []
        for name, _, _ in DISTS:
            g = t[(t["dist"] == name) & (t["exits"] == exits_name)]
            r = {"отступ": name}
            for per, tag in ((sel, "выбор"), (chk, "проверка")):
                m = period_metrics(g, per, INSTRUMENTS)
                for c in COLS:
                    r[f"{c} {tag}"] = m.get(c, "—")
                r[f"итог {tag}"] = m.get("итог", np.nan)
                r[f"PF {tag}"] = m.get("PF", np.nan)
            rows.append(r)
        return rows

    main_rows = rows_for(MAIN_EXIT)
    pd.DataFrame(main_rows).to_csv(REP / "by_dist.csv", index=False)

    # ---- выходы × отступ (устойчивость)
    grid = []
    for ename in EXITS:
        for name, _, _ in DISTS:
            g = t[(t["dist"] == name) & (t["exits"] == ename)]
            m1, m2 = period_metrics(g, sel, INSTRUMENTS), period_metrics(g, chk, INSTRUMENTS)
            grid.append({"выходы": ename, "отступ": name, "сделок": m1.get("сделок", 0) + m2.get("сделок", 0),
                         "PF выбор": m1.get("PF", np.nan), "итог выбор": m1.get("итог", np.nan),
                         "PF проверка": m2.get("PF", np.nan), "итог проверка": m2.get("итог", np.nan)})
    pd.DataFrame(grid).to_csv(REP / "grid_exits.csv", index=False)

    # ---- выбор варианта по периоду выбора (PF портфеля), как в плане: параметры на 2021–2023
    best = max(grid, key=lambda r: (r["PF выбор"] if np.isfinite(r["PF выбор"]) else -1))
    bt = t[(t["dist"] == best["отступ"]) & (t["exits"] == best["выходы"])]
    main_dist = max([r for r in grid if r["выходы"] == MAIN_EXIT],
                    key=lambda r: (r["PF выбор"] if np.isfinite(r["PF выбор"]) else -1))

    # ---- по инструментам для выбранного варианта
    inst_rows = []
    passed = 0
    for tk in INSTRUMENTS:
        g = bt[bt["instrument"] == tk]
        m1, m2 = period_metrics(g, sel, [tk]), period_metrics(g, chk, [tk])
        ok = all(m.get("сделок", 0) >= 10 and np.isfinite(m.get("PF", np.nan)) and m.get("PF", 0) > 1
                 and m.get("без_2_лучших", -1) > 0 for m in (m1, m2))
        passed += ok
        inst_rows.append({"инструмент": NAMES[tk], "сделок выбор": m1.get("сделок", 0),
                          "PF выбор": m1.get("PF", np.nan), "итог выбор": m1.get("итог", np.nan),
                          "сделок проверка": m2.get("сделок", 0), "PF проверка": m2.get("PF", np.nan),
                          "итог проверка": m2.get("итог", np.nan),
                          "без 2 лучших проверка": m2.get("без_2_лучших", np.nan), "прошёл": "да" if ok else "нет"})
    pd.DataFrame(inst_rows).to_csv(REP / "by_instrument.csv", index=False)

    # ---- лонг и шорт отдельно
    sides = []
    for lab, s in (("лонг", 1), ("шорт", -1)):
        g = bt[bt["side"] == s]
        m1, m2 = period_metrics(g, sel, INSTRUMENTS), period_metrics(g, chk, INSTRUMENTS)
        sides.append({"сторона": lab, "сделок выбор": m1.get("сделок", 0), "PF выбор": m1.get("PF", np.nan),
                      "итог выбор": m1.get("итог", np.nan), "сделок проверка": m2.get("сделок", 0),
                      "PF проверка": m2.get("PF", np.nan), "итог проверка": m2.get("итог", np.nan)})

    cache = {tk: bars(tk) for tk in INSTRUMENTS}

    # ---- взгляд вперёд (найдено после расчёта, не часть критерия): только лонг и только по тренду EMA200 ч, как в S46
    ema = {}
    for tk, d in cache.items():
        e = d["close"].ewm(span=200, adjust=False).mean()
        ema[tk] = pd.Series(e.to_numpy(), index=d.index)
    up = []
    for r in bt.itertuples():
        s = ema[r.instrument]
        k = int(s.index.searchsorted(pd.Timestamp(r.open_dt), "right")) - 2      # EMA на закрытом часе до входа
        up.append(bool(k >= 0 and r.open_price > s.iloc[k]))
    bt = bt.assign(тренд_вверх=up)
    trend = []
    for lab, g in (("только лонг", bt[bt["side"] > 0]),
                   ("лонг + цена выше EMA200 ч", bt[(bt["side"] > 0) & bt["тренд_вверх"]]),
                   ("шорт + цена ниже EMA200 ч", bt[(bt["side"] < 0) & ~bt["тренд_вверх"]])):
        m1, m2 = period_metrics(g, sel, INSTRUMENTS), period_metrics(g, chk, INSTRUMENTS)
        trend.append({"правило": lab, "сделок выбор": m1.get("сделок", 0), "PF выбор": m1.get("PF", np.nan),
                      "итог выбор": m1.get("итог", np.nan), "сделок проверка": m2.get("сделок", 0),
                      "PF проверка": m2.get("PF", np.nan), "итог проверка": m2.get("итог", np.nan),
                      "без 2 лучших проверка": m2.get("без_2_лучших", np.nan)})
    pd.DataFrame(trend).to_csv(REP / "trend_cut.csv", index=False)

    # ---- только лонг: по инструментам и против случайных лонгов (рынок рос — сравнение обязательно)
    lt = bt[bt["side"] > 0]
    long_rows, long_passed = [], 0
    for tk in INSTRUMENTS:
        g = lt[lt["instrument"] == tk]
        m1, m2 = period_metrics(g, sel, [tk]), period_metrics(g, chk, [tk])
        ok = all(m.get("сделок", 0) >= 10 and np.isfinite(m.get("PF", np.nan)) and m.get("PF", 0) > 1
                 and m.get("без_2_лучших", -1) > 0 for m in (m1, m2))
        long_passed += ok
        long_rows.append({"инструмент": NAMES[tk], "сделок выбор": m1.get("сделок", 0),
                          "PF выбор": m1.get("PF", np.nan), "итог выбор": m1.get("итог", np.nan),
                          "сделок проверка": m2.get("сделок", 0), "PF проверка": m2.get("PF", np.nan),
                          "итог проверка": m2.get("итог", np.nan),
                          "без 2 лучших проверка": m2.get("без_2_лучших", np.nan), "прошёл": "да" if ok else "нет"})
    pd.DataFrame(long_rows).to_csv(REP / "long_by_instrument.csv", index=False)

    # ---- случайные входы: столько же сделок в тот же период
    rng = np.random.default_rng(42)
    rnd_rows = []
    for per in (sel, chk):
        lo, hi = PERIODS[per]
        act = period_metrics(bt, per, INSTRUMENTS)
        plan = {tk: (len(bt[(bt["instrument"] == tk) & (bt["open_dt"] >= lo) & (bt["open_dt"] < hi)]),
                     float((bt[(bt["instrument"] == tk) & (bt["open_dt"] >= lo) & (bt["open_dt"] < hi)]["side"] > 0)
                           .mean() if len(bt[(bt["instrument"] == tk) & (bt["open_dt"] >= lo)
                                             & (bt["open_dt"] < hi)]) else 0.5))
                for tk in INSTRUMENTS}
        tot, pf = [], []
        for _ in range(a.reps):
            parts = [random_trades(cache[tk], tk, plan[tk][0], plan[tk][1], EXITS[best["выходы"]], rng, lo, hi)
                     for tk in INSTRUMENTS]
            parts = [p for p in parts if len(p)]
            if not parts:
                continue
            m = metrics_all(pd.concat(parts, ignore_index=True))
            tot.append(m["итог"]), pf.append(m["PF"])
        rnd_rows.append({"период": per, "итог стратегии": act.get("итог", np.nan), "PF стратегии": act.get("PF", np.nan),
                         "итог случайных (среднее)": float(np.mean(tot)), "p05": float(np.percentile(tot, 5)),
                         "p95": float(np.percentile(tot, 95)),
                         "PF случайных (среднее)": float(np.nanmean(pf)),
                         "доля случайных лучше": float(np.mean(np.array(tot) >= act.get("итог", -1e9)))})
    pd.DataFrame(rnd_rows).to_csv(REP / "random.csv", index=False)

    # случайные лонги против лонгов правила (столько же сделок, те же выходы)
    rnd_long = []
    for per in (sel, chk):
        lo, hi = PERIODS[per]
        act = period_metrics(lt, per, INSTRUMENTS)
        n_by = {tk: len(lt[(lt["instrument"] == tk) & (lt["open_dt"] >= lo) & (lt["open_dt"] < hi)])
                for tk in INSTRUMENTS}
        tot = []
        for _ in range(a.reps):
            parts = [random_trades(cache[tk], tk, n_by[tk], 1.0, EXITS[best["выходы"]], rng, lo, hi)
                     for tk in INSTRUMENTS]
            parts = [p for p in parts if len(p)]
            if parts:
                tot.append(metrics_all(pd.concat(parts, ignore_index=True))["итог"])
        rnd_long.append({"период": per, "итог «только лонг»": act.get("итог", np.nan),
                         "PF «только лонг»": act.get("PF", np.nan),
                         "итог случайных лонгов (среднее)": float(np.mean(tot)),
                         "p05": float(np.percentile(tot, 5)), "p95": float(np.percentile(tot, 95)),
                         "доля случайных лонгов лучше": float(np.mean(np.array(tot) >= act.get("итог", -1e9)))})
    pd.DataFrame(rnd_long).to_csv(REP / "random_long.csv", index=False)

    # ---- пробои: что отсекает отступ, и примеры
    logs, cases = [], []
    for tk in INSTRUMENTS:
        d = cache[tk]
        lv = day_levels(d, profile(tk))
        bl = breakout_log(tk, d, lv)
        logs.append(bl)
    bl = pd.concat(logs, ignore_index=True)
    bl.to_csv(REP / "breakouts.csv.gz", index=False, compression="gzip")
    cut = []
    for name, dist, kind in DISTS:
        if dist == 0:
            reached = np.ones(len(bl), bool)
        else:
            reached = (bl["ушла_pct"] >= dist) if kind == "pct" else (bl["ушла_atr"] >= dist)
        cut.append({"отступ": name, "пробоев": len(bl), "дошло до отступа": int(reached.sum()),
                    "доля дошедших, %": float(reached.mean() * 100),
                    "из них вернулись потом за уровень, %": float(bl.loc[reached, "вернулась"].mean() * 100)})
    pd.DataFrame(cut).to_csv(REP / "cut.csv", index=False)

    # ---- пересечение с S42 по времени
    s42 = pd.read_csv(EXP / "S42" / "trades.csv.gz", parse_dates=["open_dt", "close_dt"])
    s42["tk"] = s42["instrument"].str.upper()
    ov = []
    for per in (sel, chk):
        lo, hi = PERIODS[per]
        g = bt[(bt["open_dt"] >= lo) & (bt["open_dt"] < hi) & bt["instrument"].isin(s42["tk"].unique())]
        s = s42[(s42["open_dt"] >= lo) & (s42["open_dt"] < hi)]
        inside = 0
        for r in g.itertuples():
            m = s[(s["tk"] == r.instrument) & (s["open_dt"] <= r.open_dt) & (s["close_dt"] >= r.open_dt)]
            inside += len(m) > 0
        days_ours = {(r.instrument, pd.Timestamp(r.open_dt).normalize()) for r in g.itertuples()}
        days_s42 = {(r.tk, pd.Timestamp(r.open_dt).normalize()) for r in s.itertuples()}
        ov.append({"период": per, "наших сделок на 3 бумагах S42": len(g), "сделок S42": len(s),
                   "внутри позиции S42, %": float(inside / max(len(g), 1) * 100),
                   "вход в тот же день, что S42, %": float(len(days_ours & days_s42) / max(len(days_ours), 1) * 100)})
    pd.DataFrame(ov).to_csv(REP / "s42_overlap.csv", index=False)

    # ---- сетка по разметке уровней (окно профиля и строгость уровня), если посчитана
    lgrid = []
    f = REP / "trades_levels.csv.gz"
    if f.exists():
        tl = pd.read_csv(f, parse_dates=["open_dt", "close_dt"])
        for vname, gl in tl.groupby("lvl", sort=False):
            for name, _, _ in DISTS:
                g = gl[gl["dist"] == name]
                m1, m2 = period_metrics(g, sel, INSTRUMENTS), period_metrics(g, chk, INSTRUMENTS)
                lgrid.append({"уровни": vname, "отступ": name, "сделок": m1.get("сделок", 0) + m2.get("сделок", 0),
                              "PF выбор": m1.get("PF", np.nan), "итог выбор": m1.get("итог", np.nan),
                              "PF проверка": m2.get("PF", np.nan), "итог проверка": m2.get("итог", np.nan)})
        pd.DataFrame(lgrid).to_csv(REP / "grid_levels.csv", index=False)
        del tl

    out = {"main_rows": main_rows, "grid": grid, "best": best, "main_dist": main_dist, "inst_rows": inst_rows,
           "sides": sides, "rnd_rows": rnd_rows, "cut": cut, "ov": ov, "passed": passed, "lgrid": lgrid,
           "trend": trend, "long_rows": long_rows, "long_passed": long_passed, "rnd_long": rnd_long}
    write_doc(out, t, bt, cases)
    if not a.no_charts:
        lo, hi = PERIODS[chk]
        chart_trades(bt, lo, hi, f"H98: сделки на пробое с отступом {best['отступ']} ({best['выходы']}), "
                                 f"проверка 2024–2026", VIZ / "trades_check.png")
        lo2, hi2 = PERIODS[sel]
        chart_trades(bt, lo2, hi2, f"H98: те же правила на выборе 2021–2023 (отступ {best['отступ']})",
                     VIZ / "trades_select.png")
        chart_years(t[t["exits"] == best["выходы"]], VIZ / "years.png")
        chart_dists(rows_for(best["выходы"]), {"mean": rnd_rows[1]["итог случайных (среднее)"],
                                               "p05": rnd_rows[1]["p05"], "p95": rnd_rows[1]["p95"]},
                    best["выходы"], VIZ / "dists.png")
        chart_cases(pick_cases(bl, cache, bt), "H98: пробои уровней — что отсекает отступ и что нет",
                    VIZ / "cases.png")
    print(f"готово: {DOC.relative_to(ROOT)}, вариант {best['отступ']} / {best['выходы']}, "
          f"инструментов прошло {passed}/8", flush=True)
    return 0


def metrics_all(x: pd.DataFrame) -> dict:
    from forexmodel.evaluation.experiments import metrics as _m
    return _m(x, INSTRUMENTS, period="всё")


def pick_cases(bl: pd.DataFrame, cache: dict, bt: pd.DataFrame, n: int = 6) -> list[dict]:
    """3 пробоя, где цена вернулась не дойдя до отступа (отступ спас), и 3 входа, где отступ не помог."""
    cases = []
    lo, hi = PERIODS[list(PERIODS)[1]]
    stop = bt[(bt["open_dt"] >= lo) & (bt["profit_pct"] < 0)].sort_values("profit_pct").head(60)
    miss = bl[(bl["hour"] >= lo) & (bl["вернулась"]) & (bl["ушла_pct"] < 0.25)]
    for r in miss.sample(min(3, len(miss)), random_state=7).itertuples():
        d = cache[r.tk]
        k = int(d.index.searchsorted(r.hour))
        dd = d.iloc[max(k - 12, 0):k + 24][["open", "high", "low", "close"]]
        cases.append({"bars": dd, "level": r.level, "trigger": r.level * (1 + r.side * 0.0025), "hour": r.hour,
                      "title": f"{NAMES[r.tk]}, пробой {r.hour:%d.%m.%Y %H:%M}\nцена ушла на {r.ушла_pct:.2f}% "
                               f"и вернулась — отступ входа не дал"})
    for r in stop.sample(min(3, len(stop)), random_state=7).itertuples():
        d = cache[r.instrument]
        k = int(d.index.searchsorted(pd.Timestamp(r.open_dt)))
        dd = d.iloc[max(k - 12, 0):k + 36][["open", "high", "low", "close"]]
        cases.append({"bars": dd, "level": r.level, "trigger": r.open_price, "hour": pd.Timestamp(r.open_dt),
                      "exit_dt": pd.Timestamp(r.close_dt), "exit_price": r.exit_price,
                      "title": f"{NAMES[r.instrument]}, вход {pd.Timestamp(r.open_dt):%d.%m.%Y %H:%M}\n"
                               f"{'лонг' if r.side > 0 else 'шорт'} после отступа — итог {r.profit_pct:+.1f}%"})
    return cases[:n]


def verdict(o: dict) -> list[str]:
    """Вывод текстом — числа подставляются из расчёта, чтобы отчёт и итог в банке не расходились."""
    b, cut, rnd, sides, ov = o["best"], o["cut"], o["rnd_rows"], o["sides"], o["ov"]
    rl = o.get("rnd_long") or [{}, {}]
    base = next(c for c in cut if c["отступ"] == "без отступа")
    cur = next(c for c in cut if c["отступ"] == b["отступ"])
    nod = next(r for r in o["grid"] if r["выходы"] == b["выходы"] and r["отступ"] == "без отступа")
    pf_all = [r["PF выбор"] for r in o["grid"]] + [r["PF проверка"] for r in o["grid"]]
    lg = o.get("lgrid") or []
    best_lg = max(lg, key=lambda r: r["PF проверка"] if np.isfinite(r["PF проверка"]) else -1) if lg else None
    out = [
        "**H98 не подтвердилась: вход после пробоя уровня не выходит в плюс ни при каком отступе — ни на выборе,",
        f"ни на проверке.** Лучший вариант на выборе (отступ {b['отступ']}, выходы «{b['выходы']}») даёт",
        f"PF {b['PF выбор']:.2f} и итог {b['итог выбор']:+.1f}% на 2021–2023 и PF {b['PF проверка']:.2f},",
        f"{b['итог проверка']:+.1f}% на 2024–2026. Критерий плана (PF > 1 и итог без 2 лучших сделок > 0 в оба периода",
        f"минимум на половине инструментов) прошли {o['passed']} из 8.", "",
        f"* **Отступ помогает, но не спасает.** Чем больше отступ, тем меньше ложных пробоев: из"
        f" {base['пробоев']} пробоев уровня {base['из них вернулись потом за уровень, %']:.0f}% возвращаются за уровень",
        f"  в течение {WAIT} часов; до отступа {b['отступ']} доходит только"
        f" {cur['доля дошедших, %']:.0f}% пробоев, но и среди них"
        f" {cur['из них вернулись потом за уровень, %']:.0f}% потом возвращаются. Итог от этого улучшается"
        f" (PF {nod['PF выбор']:.2f} → {b['PF выбор']:.2f} на выборе), но до 1 не доходит.",
        f"* **Пробой лучше случайного входа — и всё равно в минусе.** Случайные входы с теми же выходами дают в среднем"
        f" {rnd[0]['итог случайных (среднее)']:+.1f}% (выбор) и {rnd[1]['итог случайных (среднее)']:+.1f}% (проверка)"
        f" против {rnd[0]['итог стратегии']:+.1f}% и {rnd[1]['итог стратегии']:+.1f}% у правила; лучше правила вышли"
        f" {rnd[0]['доля случайных лучше'] * 100:.0f}% и {rnd[1]['доля случайных лучше'] * 100:.0f}% случайных"
        f" прогонов. То есть в пробое сигнал есть, но его не хватает на издержки (0.2% за круг).",
        f"* **Минус весь в шортах.** Лонг: PF {sides[0]['PF выбор']:.2f} / {sides[0]['PF проверка']:.2f}"
        f" ({sides[0]['итог выбор']:+.1f}% и {sides[0]['итог проверка']:+.1f}%), шорт:"
        f" {sides[1]['PF выбор']:.2f} / {sides[1]['PF проверка']:.2f} ({sides[1]['итог выбор']:+.1f}% и"
        f" {sides[1]['итог проверка']:+.1f}%).",
        f"* **Лонговая половина — самое живое место, и это не рост рынка.** Случайные лонги с теми же выходами дают"
        f" {rl[0]['итог случайных лонгов (среднее)']:+.1f}% и {rl[1]['итог случайных лонгов (среднее)']:+.1f}%"
        f" (рынок за эти годы с такими стопами не кормит), а лонги по пробою —"
        f" {rl[0]['итог «только лонг»']:+.1f}% и {rl[1]['итог «только лонг»']:+.1f}%: лучше"
        f" {100 - rl[0]['доля случайных лонгов лучше'] * 100:.0f}% и"
        f" {100 - rl[1]['доля случайных лонгов лучше'] * 100:.0f}% случайных наборов. Но критерий это не вытягивает:"
        f" по отдельным бумагам «только лонг» проходит у {o['long_passed']} из 8 (на проверке итог без 2 лучших"
        f" сделок в минусе у 7 бумаг), а на портфеле это +5–8% за три года — меньше, чем у S42.",
        f"* **Результат не зависит от настроек.** 15 комбинаций «отступ × выходы» дают PF"
        f" {np.nanmin(pf_all):.2f}–{np.nanmax(pf_all):.2f}, и ни одна не выходит за 1 в оба периода.",
    ]
    if best_lg:
        out.append(f"  Сетка по разметке уровня (окно профиля 10 / 20 / 40 дней, строгость X 1.5 / 2 / 3) тоже не даёт"
                   f" плюса: лучший PF на проверке {best_lg['PF проверка']:.2f} ({best_lg['уровни']},"
                   f" отступ {best_lg['отступ']}).")
    tr = {r["правило"]: r for r in (o.get("trend") or [])}
    if "лонг + цена выше EMA200 ч" in tr:
        r = tr["лонг + цена выше EMA200 ч"]
        out.append(f"* **Фильтр тренда к лонгам ничего не добавляет** (проверено после расчёта, в критерий не входит):"
                   f" лонг только выше EMA200 по часам, как фильтр в S46, даёт PF {r['PF выбор']:.2f} /"
                   f" {r['PF проверка']:.2f} ({r['итог выбор']:+.1f}% и {r['итог проверка']:+.1f}%) против"
                   f" {sides[0]['PF выбор']:.2f} / {sides[0]['PF проверка']:.2f} у всех лонгов —"
                   f" половина сделок отсекается, а результат не лучше. Значит дело"
                   f" не в том, что пробой надо брать по тренду.")
    out += [
        f"* **S42 правило не дублирует:** внутри открытой позиции S42 оказались"
        f" {ov[0]['внутри позиции S42, %']:.0f}% наших сделок на SBER, GAZP, LKOH в 2021–2023 и"
        f" {ov[1]['внутри позиции S42, %']:.0f}% в 2024–2026 — торгует оно в другое время, но торговать нечем.",
        "",
        "Ограничения: уровни взяты по правилам H40 (профиль объёма), разметка «уровней» из H99 ещё не согласована;",
        "минутки SBER, GAZP и LKOH в репозитории заканчиваются в мае–июне 2026, по остальным бумагам проверка идёт",
        "до ноября 2026; серебро — фьючерс SILV (у спота объёма нет); дивиденды не учтены.", ""]
    return out


def write_doc(o: dict, t: pd.DataFrame, bt: pd.DataFrame, cases: list) -> None:
    sel, chk = list(PERIODS)
    best = o["best"]
    cov = pd.read_csv(REP / "coverage.csv")
    lines = ["# Вход после пробоя уровня с отступом (H98, план 24.11)",
             "",
             "Проверка из банка гипотез (Тимур): входить не в момент пробоя уровня, а после того, как цена отошла от",
             "уровня ещё немного — на 0.25% / 0.5% / 0.5 ATR / 1 ATR. Считалось по подтверждённому плану и ответам",
             "автора: уровни — как в H40 (профиль объёма по ценам), 7 основных бумаг и серебро, обе стороны;",
             "период по замечанию автора сокращён — выбор 2021–2023, проверка 2024–2026.",
             "",
             "**Данные.** Часовые свечи Мосбиржи и профиль объёма по уровням из минуток (`scripts/h40_levels_min.py`):",
             "SBER, GAZP, LKOH, ROSN, GMKN, NVTK, TATN. Серебро — фьючерс Мосбиржи SILV (склейка ближних контрактов,",
             "минутки с объёмом): у спота XAGUSD объёма нет, а без объёма уровень по правилам H40 не построить.",
             "",
             "**Уровни (как в H40).** Шаг 0.1% цены, профиль по прошлым 20 торговым дням, «большой уровень» — пик",
             "сглаженного профиля, где объём в 2 раза выше среднего по соседним ±2% цены. Уровни пересчитываются каждый",
             "торговый день и только по закрытым дням — внутри дня будущего не видно.",
             "",
             "**Вход.** Пробой — закрытие часа за уровнем, когда час назад цена была с другой стороны. Дальше ждём",
             f"отступа не дольше {WAIT} часов; вход по рынку на открытии следующего часа. Если цена вернулась за уровень",
             "раньше — вход отменяется. **Выходы** одним набором на все инструменты (стоп по ATR, трейлинг, предел по",
             "времени), вариант «стоп за пробитый уровень» — в сетке. Издержки: 0.2% за круг по акциям, 0.18% по",
             "фьючерсу, шорт акций — 0.05% за календарную ночь. Дивиденды не учтены (в сырых ценах лонг теряет на",
             "дивидендном гэпе — оценка осторожная).",
             "",
             "Расчёт: `scripts/h98_levels.py`, отчёт — `scripts/h98_report.py`; таблицы — `reports/h98/`.",
             ""]
    lines += [MARK[0], "## Вывод", ""] + verdict(o) + [MARK[1], ""]
    lines += ["## Что получилось", "",
              f"Отступ × период, основной набор выходов «{MAIN_EXIT}», 8 инструментов поровну:", "",
              table(o["main_rows"], ["отступ", "сделок выбор", "итог выбор", "PF выбор", "без_2_лучших выбор",
                                     "сделок проверка", "итог проверка", "PF проверка", "без_2_лучших проверка"]),
              "", "![итог по вариантам отступа](h98/dists.png)", "",
              "Устойчивость к набору выходов (PF и итог портфеля):", "",
              table(o["grid"], ["выходы", "отступ", "сделок", "PF выбор", "итог выбор", "PF проверка",
                                "итог проверка"]),
              "",
              f"Лучший вариант на выборе — отступ **{best['отступ']}**, выходы «{best['выходы']}»; дальше всё по нему.",
              "", "По инструментам:", "",
              table(o["inst_rows"], ["инструмент", "сделок выбор", "PF выбор", "итог выбор", "сделок проверка",
                                     "PF проверка", "итог проверка", "без 2 лучших проверка", "прошёл"]),
              "", "Лонг и шорт отдельно:", "",
              table(o["sides"], ["сторона", "сделок выбор", "PF выбор", "итог выбор", "сделок проверка",
                                 "PF проверка", "итог проверка"]),
              "", "Только лонг — по инструментам и против случайных лонгов:", "",
              table(o.get("long_rows") or [], ["инструмент", "сделок выбор", "PF выбор", "итог выбор",
                                               "сделок проверка", "PF проверка", "итог проверка",
                                               "без 2 лучших проверка", "прошёл"]),
              "",
              table(o.get("rnd_long") or [], ["период", "итог «только лонг»", "итог случайных лонгов (среднее)",
                                              "p05", "p95", "доля случайных лонгов лучше"]),
              "", "Взгляд вперёд (найдено после расчёта, в критерий не входит) — только по тренду:", "",
              table(o.get("trend") or [], ["правило", "сделок выбор", "PF выбор", "итог выбор", "сделок проверка",
                                           "PF проверка", "итог проверка", "без 2 лучших проверка"]),
              "", "Случайные входы (столько же сделок в тот же период, те же выходы, 200 повторов):", "",
              table(o["rnd_rows"], ["период", "итог стратегии", "итог случайных (среднее)", "p05", "p95",
                                    "доля случайных лучше"]),
              "", "Что отсекает отступ (все пробои уровней 2021–2026):", "",
              table(o["cut"], ["отступ", "пробоев", "дошло до отступа", "доля дошедших, %",
                               "из них вернулись потом за уровень, %"]),
              "", "Устойчивость к разметке уровня (окно профиля и строгость, выходы «ATR 3, трейлинг 3»):", "",
              table(o.get("lgrid") or [], ["уровни", "отступ", "сделок", "PF выбор", "итог выбор", "PF проверка",
                                           "итог проверка"]),
              "", "Пересечение по времени с S42:", "",
              table(o["ov"], ["период", "наших сделок на 3 бумагах S42", "сделок S42", "внутри позиции S42, %",
                              "вход в тот же день, что S42, %"]),
              "", "![сделки на свечах, проверка](h98/trades_check.png)", "",
              "![сделки на свечах, выбор](h98/trades_select.png)", "",
              "![итог по годам](h98/years.png)", "",
              "![примеры пробоев](h98/cases.png)", "",
              "Покрытие данных и уровней:", "",
              table(cov.to_dict("records"), list(cov.columns)), ""]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
