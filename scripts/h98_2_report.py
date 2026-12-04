"""H98.2 (итерация 2): отчёт к странице со сделками и расчёт «обратной» идеи (вход на возврате цены за уровень).

Считает scripts/h98_2_trades.py (--page, --rev), страницу собирает scripts/h98_2_page.py. Здесь:
  * что видно по сделкам правила пробоя на LKOH и SBER 2025–2026: ложные пробои против остальных, по полугодиям;
  * обратная идея на 8 инструментах по единому протоколу журнала: 3 глубины возврата × 3 набора выходов,
    выбор 2021–2023 / проверка 2024–2026, критерий как в итерации 1 (PF > 1 и итог без 2 лучших сделок > 0 в оба
    периода хотя бы у 4 инструментов из 8), сравнение со случайными входами;
  * графики docs/results/h98_2/*.png и отчёт docs/results/h98_2_breakouts.md.

Запуск: scripts/h98_2_report.py [--reps 50] [--no-charts]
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
from h98_levels import (INSTRUMENTS, NAMES, PERIODS, bars, period_metrics, random_trades)  # noqa: E402
from h98_report import candles, chart_trades, style  # noqa: E402
from h98_2_trades import REV_DISTS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "h98_2"
VIZ = ROOT / "docs" / "results" / "h98_2"
DOC = ROOT / "docs" / "results" / "h98_2_breakouts.md"
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2 = "#2a78d6", "#eb6834"
EXITS_ORDER = ["ATR 2, трейлинг 2", "ATR 3, трейлинг 3", "стоп за уровень"]
TICKERS = {"LKOH": "Лукойл", "SBER": "Сбер"}
HALVES = [("1-я пол. 2025", "2025-01-01", "2025-07-01"), ("2-я пол. 2025", "2025-07-01", "2026-01-01"),
          ("2026 (до июня)", "2026-01-01", "2027-01-01")]
COLS = ["сделок", "итог", "PF", "без_2_лучших", "просадка", "лет_в_плюсе"]


def pf(x: pd.Series) -> float:
    g, l = x[x > 0].sum(), -x[x < 0].sum()
    return float(g / l) if l > 0 else float("nan")


def fmt(v, nd: int = 2) -> str:
    """Числа в таблицах: целые — без хвоста, дробные — с двумя знаками."""
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    if isinstance(v, (int, np.integer)) or float(v).is_integer():
        return f"{int(v)}"
    return f"{v:.{nd}f}" if abs(v) < 1000 else f"{v:.0f}"


def table(rows: list[dict], cols: list[str]) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        out.append("| " + " | ".join(fmt(r.get(c, "—")) for c in cols) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------- графики

def chart_hours(t: pd.DataFrame, out: Path) -> None:
    """Сделки правила пробоя на часовых свечах LKOH и SBER — месяц с наибольшим числом сделок (как на странице)."""
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), facecolor=SURF)
    for ax, tk in zip(axes, TICKERS):
        b = pd.read_parquet(REP / f"bars_{tk}.parquet").sort_index()
        g = t[(t["instrument"] == tk) & (t["dist"] == "0.5%")]
        month = g["open_dt"].dt.to_period("M").value_counts().idxmax()
        g = g[g["open_dt"].dt.to_period("M") == month]
        lo = month.to_timestamp()
        hi = max(g["close_dt"].max(), lo + pd.offsets.MonthEnd(1))
        w = b[(b.index >= lo) & (b.index <= hi)]
        pos = pd.Series(np.arange(len(w)), index=w.index)
        style(ax)
        candles(ax, w.rename_axis("t"), w=0.65)
        for r in g.itertuples():
            x0, x1 = pos.get(r.open_dt), pos.get(r.close_dt)
            if x0 is None or x1 is None:
                continue
            col = C1 if r.profit_pct >= 0 else "#cc3b3b"
            xb = pos.get(r.brk_dt, x0)
            ax.hlines(r.level, xb - 1, x1 + 1, color="#8a8575", lw=0.8, ls="--", alpha=0.9)
            ax.plot([x0], [r.open_price], "^" if r.side > 0 else "v", color=col, ms=7, mew=0)
            ax.plot([x1], [r.exit_price], "x", color=col, ms=6, mew=1.4)
            ax.plot([x0, x1], [r.open_price, r.exit_price], color=col, lw=1.0, alpha=0.7)
            if r.вернулась:
                ax.plot([x0], [r.open_price], "o", mfc="none", mec="#c88a1e", ms=13, mew=1.2)
        days = pd.Series(w.index.normalize(), index=w.index).drop_duplicates()
        step = max(len(days) // 10, 1)
        ax.set_xticks([pos[i] for i in days.index[::step]])
        ax.set_xticklabels([f"{d:%d.%m}" for d in days.iloc[::step]], fontsize=9, rotation=30, ha="right")
        ax.set_ylabel("цена, ₽", color=INK2, fontsize=9)
        ax.set_title(f"{TICKERS[tk]} · {month} · сделок {len(g)}, итог {g['profit_pct'].sum():+.1f}%, "
                     f"ложных пробоев {int(g['вернулась'].sum())}", color=INK, fontsize=11, loc="left")
    g = t[t["dist"] == "0.5%"]
    fig.suptitle(f"Правило «пробой уровня + отступ 0.5%» на часовых свечах: {len(g)} сделки 2025–2026, итог "
                 f"{g['profit_pct'].sum():+.1f}%", color=INK, fontsize=13, x=0.01, ha="left")
    fig.text(0.01, 0.005, "▲ вход в лонг, ▼ вход в шорт, ✕ выход; синее — плюс, красное — минус; пунктир — пробитый "
                          "уровень; жёлтый кружок — цена вернулась за уровень (ложный пробой)",
             color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.965))
    fig.savefig(out, dpi=135, facecolor=SURF)
    plt.close(fig)


def chart_false(t: pd.DataFrame, out: Path) -> None:
    """Куда уходит минус: ложные пробои против остальных сделок, по бумагам и полугодиям."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor=SURF)
    g = t[t["dist"] == "0.5%"]
    ax = axes[0]
    style(ax)
    labs, a, b = [], [], []
    for tk in TICKERS:
        x = g[g["instrument"] == tk]
        labs.append(TICKERS[tk])
        a.append(x[x["вернулась"]]["profit_pct"].sum())
        b.append(x[~x["вернулась"]]["profit_pct"].sum())
    xx = np.arange(len(labs))
    ax.bar(xx - 0.19, a, width=0.36, color=C2, label="ложные пробои", linewidth=0)
    ax.bar(xx + 0.19, b, width=0.36, color=C1, label="остальные сделки", linewidth=0)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(xx)
    ax.set_xticklabels(labs)
    ax.set_ylabel("итог за 2025–2026, %", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"Ложные пробои дают {sum(a):+.0f}%, остальные сделки {sum(b):+.0f}%", color=INK, fontsize=11,
                 loc="left")

    ax = axes[1]
    style(ax)
    labs = [h[0] for h in HALVES]
    xx = np.arange(len(labs))
    for i, (tk, col) in enumerate(zip(TICKERS, (C1, C2))):
        v = [g[(g["instrument"] == tk) & (g["open_dt"] >= a0) & (g["open_dt"] < b0)]["profit_pct"].sum()
             for _, a0, b0 in HALVES]
        ax.bar(xx + (i - 0.5) * 0.36, v, width=0.34, color=col, label=TICKERS[tk], linewidth=0)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(xx)
    ax.set_xticklabels(labs)
    ax.set_ylabel("итог за полугодие, %", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("По полугодиям результат не держится", color=INK, fontsize=11, loc="left")
    share = ", ".join(f"{TICKERS[tk]} {g[g['instrument'] == tk]['вернулась'].mean() * 100:.0f}%" for tk in TICKERS)
    fig.suptitle(f"Правило пробоя на LKOH и Сбере, 2025–2026: доля ложных пробоев — {share}", color=INK,
                 fontsize=12.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=135, facecolor=SURF)
    plt.close(fig)


def chart_rev_years(r: pd.DataFrame, exits_name: str, out: Path) -> None:
    """Обратная идея: итог по годам для каждой глубины возврата (инструменты поровну)."""
    x = r[(r["exits"] == exits_name) & (r["open_dt"] >= PERIODS[list(PERIODS)[0]][0])]
    years = sorted(x["open_dt"].dt.year.unique())
    names = [n for n, _, _ in REV_DISTS]
    vals = np.zeros((len(names), len(years)))
    for i, n in enumerate(names):
        g = x[x["dist"] == n]
        w = 1.0 / max(g["instrument"].nunique(), 1)
        by = g.groupby(g["open_dt"].dt.year)["profit_pct"].sum() * w
        for j, y in enumerate(years):
            vals[i, j] = by.get(y, 0.0)
    fig, ax = plt.subplots(figsize=(11, 4.6), facecolor=SURF)
    style(ax)
    width = 0.8 / len(names)
    for i, (n, col) in enumerate(zip(names, (C2, C1, "#1a4f91"))):
        ax.bar(np.arange(len(years)) + i * width - 0.4, vals[i], width=width, label=n, color=col, linewidth=0)
    ax.axhline(0, color=INK, lw=0.8)
    split = float(np.searchsorted(np.array(years), int(PERIODS[list(PERIODS)[1]][0][:4]))) - 0.5
    ax.axvline(split, color=INK2, lw=0.8, ls="--")
    ax.text(split + 0.05, ax.get_ylim()[0] * 0.95, "проверка", color=INK2, fontsize=9, va="bottom")
    ax.set_xticks(np.arange(len(years)))
    ax.set_xticklabels(years)
    ax.set_ylabel("итог за год, % (портфель)", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="lower left")
    ax.set_title(f"Вход на возврате за уровень: минус в каждом году · выходы «{exits_name}»", color=INK,
                 fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=135, facecolor=SURF)
    plt.close(fig)


# ---------------------------------------------------------------- расчёт

def rev_tables(r: pd.DataFrame) -> dict:
    sel, chk = list(PERIODS)
    grid = []
    for ename in EXITS_ORDER:
        for dname, _, _ in REV_DISTS:
            g = r[(r["dist"] == dname) & (r["exits"] == ename)]
            if g.empty:
                continue
            m1, m2 = period_metrics(g, sel, INSTRUMENTS), period_metrics(g, chk, INSTRUMENTS)
            grid.append({"выходы": ename, "возврат": dname, "сделок выбор": m1.get("сделок", 0),
                         "итог выбор": m1.get("итог", np.nan), "PF выбор": m1.get("PF", np.nan),
                         "сделок проверка": m2.get("сделок", 0), "итог проверка": m2.get("итог", np.nan),
                         "PF проверка": m2.get("PF", np.nan),
                         "без 2 лучших проверка": m2.get("без_2_лучших", np.nan)})
    best = max(grid, key=lambda x: (x["PF выбор"] if np.isfinite(x["PF выбор"]) else -1))
    bt = r[(r["dist"] == best["возврат"]) & (r["exits"] == best["выходы"])]
    inst, passed = [], 0
    for tk in INSTRUMENTS:
        g = bt[bt["instrument"] == tk]
        m1, m2 = period_metrics(g, sel, [tk]), period_metrics(g, chk, [tk])
        ok = all(m.get("сделок", 0) >= 10 and np.isfinite(m.get("PF", np.nan)) and m.get("PF", 0) > 1
                 and m.get("без_2_лучших", -1) > 0 for m in (m1, m2))
        passed += ok
        inst.append({"инструмент": NAMES[tk], "сделок выбор": m1.get("сделок", 0), "PF выбор": m1.get("PF", np.nan),
                     "итог выбор": m1.get("итог", np.nan), "сделок проверка": m2.get("сделок", 0),
                     "PF проверка": m2.get("PF", np.nan), "итог проверка": m2.get("итог", np.nan),
                     "без 2 лучших проверка": m2.get("без_2_лучших", np.nan), "прошёл": "да" if ok else "нет"})
    sides = []
    for lab, s in (("лонг", 1), ("шорт", -1)):
        g = bt[bt["side"] == s]
        m1, m2 = period_metrics(g, sel, INSTRUMENTS), period_metrics(g, chk, INSTRUMENTS)
        sides.append({"сторона": lab, "сделок выбор": m1.get("сделок", 0), "PF выбор": m1.get("PF", np.nan),
                      "итог выбор": m1.get("итог", np.nan), "сделок проверка": m2.get("сделок", 0),
                      "PF проверка": m2.get("PF", np.nan), "итог проверка": m2.get("итог", np.nan)})
    return {"grid": grid, "best": best, "bt": bt, "inst": inst, "passed": passed, "sides": sides}


def random_cmp(bt: pd.DataFrame, exits_cfg: dict, reps: int) -> list[dict]:
    """Столько же сделок в тот же период, но входы в случайные часы — как в итерации 1."""
    sel, chk = list(PERIODS)
    rng = np.random.default_rng(42)
    rows = []
    cache = {tk: bars(tk) for tk in INSTRUMENTS}
    for per in (sel, chk):
        a, b = PERIODS[per]
        tot = []
        for _ in range(reps):
            parts = []
            for tk in INSTRUMENTS:
                g = bt[(bt["instrument"] == tk) & (bt["open_dt"] >= a) & (bt["open_dt"] < b)]
                if g.empty:
                    continue
                share = float((g["side"] > 0).mean())
                parts.append(random_trades(cache[tk], tk, len(g), share, exits_cfg, rng, a, b))
            if parts:
                x = pd.concat(parts, ignore_index=True)
                tot.append(period_metrics(x, per, INSTRUMENTS).get("итог", np.nan))
        real = period_metrics(bt, per, INSTRUMENTS).get("итог", np.nan)
        tot = np.array(tot, float)
        rows.append({"период": per, "итог правила": real, "случайные: среднее": float(np.nanmean(tot)),
                     "случайные: 5%": float(np.nanpercentile(tot, 5)),
                     "случайные: 95%": float(np.nanpercentile(tot, 95)),
                     "доля случайных лучше": float(np.nanmean(tot > real))})
    del cache
    return rows


def page_facts(t: pd.DataFrame) -> dict:
    """Числа по сделкам страницы: ложные пробои, полугодия, что отсекает отступ."""
    out = {"инструменты": []}
    for tk in TICKERS:
        g = t[(t["instrument"] == tk) & (t["dist"] == "0.5%")]
        b = t[(t["instrument"] == tk) & (t["dist"] == "без отступа")]
        f, c = g[g["вернулась"]], g[~g["вернулась"]]
        out["инструменты"].append({
            "бумага": TICKERS[tk], "сделок": len(g), "итог": g["profit_pct"].sum(), "PF": pf(g["profit_pct"]),
            "ложных": len(f), "итог ложных": f["profit_pct"].sum(), "итог остальных": c["profit_pct"].sum(),
            "сделок без отступа": len(b), "итог без отступа": b["profit_pct"].sum(),
            "ложных без отступа": int(b["вернулась"].sum())})
    g = t[t["dist"] == "0.5%"]
    out["halves"] = [{"период": lab, "сделок": len(x), "итог": x["profit_pct"].sum(), "PF": pf(x["profit_pct"]),
                      "ложных, %": float(x["вернулась"].mean() * 100)}
                     for lab, a, b in HALVES
                     for x in [g[(g["open_dt"] >= a) & (g["open_dt"] < b)]]]
    out["всего"] = {"сделок": len(g), "итог": g["profit_pct"].sum(), "ложных, %": float(g["вернулась"].mean() * 100),
                    "итог ложных": g[g["вернулась"]]["profit_pct"].sum(),
                    "итог остальных": g[~g["вернулась"]]["profit_pct"].sum(),
                    "медиана часов": float(g["hours_held"].median()),
                    "возврат через, ч (медиана)": float(g[g["вернулась"]]["возврат_ч"].median())}
    return out


def early_exit(t: pd.DataFrame) -> dict:
    """Если ложный пробой закрывать сразу на возврате за уровень — лучше это или хуже (проверка зерна)."""
    g = t[t["dist"] == "0.5%"]
    rows = []
    for tk in TICKERS:
        b = pd.read_parquet(REP / f"bars_{tk}.parquet").sort_index()["close"]
        for r in g[g["instrument"] == tk].itertuples():
            if not r.вернулась:
                continue
            seg = b.loc[r.open_dt:r.close_dt]
            back = seg[(seg < r.level) if r.brk_side > 0 else (seg > r.level)]
            rows.append({"факт": r.profit_pct, "ранний выход": r.side * (float(back.iloc[0]) / r.open_price - 1) * 100
                         - 0.2})
    d = pd.DataFrame(rows)
    clean = g[~g["вернулась"]]["profit_pct"].sum()
    return {"сделок": len(d), "факт": float(d["факт"].sum()), "ранний выход": float(d["ранний выход"].sum()),
            "итог правила": float(g["profit_pct"].sum()), "итог с ранним выходом": float(clean + d["ранний выход"].sum())}


def write_doc(o: dict) -> None:
    f, b, rnd = o["facts"], o["rev"], o["rnd"]
    v = f["всего"]
    sel, chk = list(PERIODS)
    lines = [
        "# Пробои уровней: страница со сделками и проверка обратной идеи (H98, итерация 2)",
        "",
        "Уточнение автора (Тимур, 26.11): «Составь HTML-файл, аналогичный файлу по Лукойлу, в котором на часовом "
        "графике будут размечены входы по инструменту в рамках проверки стратегии ложных пробоев. Для анализа "
        "подойдёт несколько инструментов, например Лукойл и Сбер. Достаточно истории за 2025–2026 годы».",
        "",
        "Ответы автора в плане: нужны обе стороны; на графике показать только лучший вариант (отступ 0.5%); "
        "обратную идею (вход на возврате за уровень) проверить отдельно и отдельными HTML-файлами.",
        "",
        "## Коротко",
        "",
        f"* Страницы собраны: {v['сделок']} сделок правила по двум бумагам за 2025–2026 видно на часовых свечах, "
        f"каждую можно сопоставить со строкой таблицы под графиком.",
        f"* Главное на глаз: {v['ложных, %']:.0f}% сделок — ложные пробои (цена во время сделки закрылась обратно за "
        f"уровнем), они дают {v['итог ложных']:+.1f}% при итоге правила {v['итог']:+.1f}%; остальные сделки "
        f"{v['итог остальных']:+.1f}%.",
        f"* Обратная идея (вход на возврате за уровень) не работает: лучший по выбору вариант — PF "
        f"{b['best']['PF выбор']:.2f} на 2021–2023 и {b['best']['PF проверка']:.2f} на 2024–2026, критерий прошли "
        f"{b['passed']} инструмента из 8 при нужных 4, на проверке правило хуже "
        f"{rnd[1]['доля случайных лучше'] * 100:.0f}% наборов случайных входов.",
        "",
        "## Страницы",
        "",
        "* `docs/results/h98_2_page/breakout_trades.html` — сделки правила пробоя (отступ 0.5%, выходы «ATR 3, "
        "трейлинг 3»), LKOH и Сбер, январь 2025 — июнь 2026;",
        "* `docs/results/h98_2_page/reverse_trades.html` — то же для обратной идеи (вход на возврате за уровень);",
        "* рядом лежат `*_index.html` — те же страницы, но Plotly подгружается из сети (файл в пять раз легче).",
        "",
        "Файлы самодостаточные: данные и библиотека графиков внутри, открываются двойным щелчком без интернета и без "
        "входа на claude.ai (как страница H84 для Тагира). Переключатели: бумага, месяц (стрелки ← →), лонг и шорт, "
        "уровни дня, слой для сравнения. Под графиком — таблица сделок окна и сводка по полугодиям.",
        "",
        "## Что видно на сделках правила пробоя (LKOH и Сбер, 2025–2026)",
        "",
        f"Всего {v['сделок']} сделок, итог {v['итог']:+.1f}%; ложных пробоев (во время сделки цена закрылась обратно "
        f"за уровнем) — {v['ложных, %']:.0f}%, их итог {v['итог ложных']:+.1f}%, у остальных сделок "
        f"{v['итог остальных']:+.1f}%. Медианная сделка живёт {v['медиана часов']:.0f} часов, возврат за уровень "
        f"случается в среднем через {v['возврат через, ч (медиана)']:.0f} часов после входа.",
        "",
        table(f["инструменты"], ["бумага", "сделок", "итог", "PF", "ложных", "итог ложных", "итог остальных",
                                 "сделок без отступа", "итог без отступа", "ложных без отступа"]),
        "",
        table(f["halves"], ["период", "сделок", "итог", "PF", "ложных, %"]),
        "",
        f"Проверил напрашивающийся вывод «увидели возврат за уровень — выходим сразу»: он делает хуже. У "
        f"{o['early']['сделок']} сделок с возвратом фактический итог {o['early']['факт']:+.1f}%, а выход по закрытию "
        f"того часа, когда цена вернулась за уровень, дал бы {o['early']['ранний выход']:+.1f}% (итог правила "
        f"{o['early']['итог правила']:+.1f}% → {o['early']['итог с ранним выходом']:+.1f}%). То есть после захода "
        "обратно за уровень цена часто ещё возвращается в сторону сделки, и обычный стоп закрывает лучше.",
        "",
        "![сделки на часовых свечах](h98_2/page_hours.png)",
        "",
        "![ложные пробои](h98_2/false_breakouts.png)",
        "",
        "## Обратная идея: вход на возврате цены за уровень",
        "",
        "Отдельный расчёт по просьбе автора. Правило: уровень пробит (час закрылся за уровнем), дальше ждём до 12 "
        "часов; если цена закрылась обратно за уровнем — входим в сторону возврата на открытии следующего часа. "
        "Глубина возврата 0 / 0.25% / 0.5% за уровень, выходы — три набора итерации 1, 7 бумаг и фьючерс серебра, "
        "обе стороны, издержки те же (0.2% за круг, 0.05% за ночь в шорте), два периода как в итерации 1: "
        f"{sel} и {chk}.",
        "",
        table(b["grid"], ["выходы", "возврат", "сделок выбор", "итог выбор", "PF выбор", "сделок проверка",
                          "итог проверка", "PF проверка", "без 2 лучших проверка"]),
        "",
        f"Лучший по периоду выбора вариант — возврат «{b['best']['возврат']}», выходы «{b['best']['выходы']}». "
        f"По инструментам (критерий итерации 1: PF > 1 и итог без двух лучших сделок > 0 в оба периода; нужно 4 "
        f"инструмента из 8) прошли {b['passed']}:",
        "",
        table(b["inst"], ["инструмент", "сделок выбор", "PF выбор", "итог выбор", "сделок проверка", "PF проверка",
                          "итог проверка", "без 2 лучших проверка", "прошёл"]),
        "",
        table(b["sides"], ["сторона", "сделок выбор", "PF выбор", "итог выбор", "сделок проверка", "PF проверка",
                           "итог проверка"]),
        "",
        "Сравнение со случайными входами (столько же сделок в тот же период, те же выходы, "
        f"{o['reps']} наборов):",
        "",
        table(rnd, ["период", "итог правила", "случайные: среднее", "случайные: 5%", "случайные: 95%",
                    "доля случайных лучше"]),
        "",
        "![обратная идея по годам](h98_2/rev_years.png)",
        "",
        "![сделки обратной идеи](h98_2/rev_trades_check.png)",
        "",
        "## Как повторить",
        "",
        "```",
        "python scripts/h98_2_trades.py --page      # сделки, свечи и уровни для страницы (LKOH, SBER)",
        "python scripts/h98_2_trades.py --rev       # обратная идея на 8 инструментах",
        "python scripts/h98_2_page.py               # обе HTML-страницы",
        "python scripts/h98_2_report.py             # этот отчёт и графики",
        "```",
        "",
    ]
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"→ {DOC.relative_to(ROOT)}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reps", type=int, default=50, help="наборов случайных входов")
    ap.add_argument("--no-charts", action="store_true")
    a = ap.parse_args(argv)
    VIZ.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(REP / "page_trades.csv.gz", parse_dates=["open_dt", "close_dt", "brk_dt"])
    r = pd.read_csv(REP / "rev_trades.csv.gz", parse_dates=["open_dt", "close_dt", "brk_dt"])
    facts = page_facts(t)
    b = rev_tables(r)
    pd.DataFrame(b["grid"]).to_csv(REP / "rev_grid.csv", index=False)
    pd.DataFrame(b["inst"]).to_csv(REP / "rev_by_instrument.csv", index=False)
    print(f"обратная идея: лучший по выбору — «{b['best']['возврат']}» / «{b['best']['выходы']}», "
          f"PF {b['best']['PF выбор']:.2f} и {b['best']['PF проверка']:.2f}, прошли критерий {b['passed']} из 8",
          flush=True)
    from h98_levels import EXITS
    rnd = random_cmp(b["bt"], EXITS[b["best"]["выходы"]], a.reps)
    pd.DataFrame(rnd).to_csv(REP / "rev_random.csv", index=False)
    print("случайные входы: " + "; ".join(f"{x['период']}: правило {x['итог правила']:+.1f}% против "
                                          f"{x['случайные: среднее']:+.1f}% (лучше правила "
                                          f"{x['доля случайных лучше'] * 100:.0f}%)" for x in rnd), flush=True)
    if not a.no_charts:
        chart_hours(t, VIZ / "page_hours.png")
        chart_false(t, VIZ / "false_breakouts.png")
        chart_rev_years(r, b["best"]["выходы"], VIZ / "rev_years.png")
        chart_trades(b["bt"], *PERIODS[list(PERIODS)[1]],
                     "Вход на возврате за уровень: сделки на проверке 2024–2026", VIZ / "rev_trades_check.png")
        print("графики: docs/results/h98_2/*.png", flush=True)
    write_doc({"facts": facts, "rev": b, "rnd": rnd, "reps": a.reps, "early": early_exit(t)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
