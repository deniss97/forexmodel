"""H101 — тренд-фильтр (лонг) по отдельным акциям: честный отбор бумаг и проверка на случайность.

Созвон 23.11: лонг по трёхслойному фильтру (H60) в плюсе и на выборе, и на проверке не на всех бумагах, а на семи
(SBER, GAZP из S50 и PLZL, TATN, NLMK, MAGN, CHMF из S56). Подводный камень: бумаги названы уже после того, как
посмотрели обе половины истории. Здесь отбор честный — только по первому периоду, и есть базовая линия случайных входов.

Периоды — по замечанию автора плана: выбор 2021–2023, проверка 2024–2026.
Правило — как в S50/S56 без изменений: лонг, пока трёхслойный фильтр не покажет вниз, нейтраль позицию не закрывает;
вход и выход по открытию следующего часа; только лонг; издержки биржи (0.1% комиссия + 0.05% проскальзывания на
сторону = 0.2% за круг); цены с поправкой на дивиденды.
Два варианта (ответ автора на вопрос плана «пробовать ли настройки под бумагу»):
  A — фильтр один для всех (как в журнале: режим по дневной EMA200);
  B — для каждой бумаги лучшая из 15 настроек трёхслойного фильтра, выбранная только по 2021–2023.
Базовая линия: у каждой сделки случайный вход в лонг на той же бумаге в том же периоде с той же длительностью
(500 повторов) — сколько бумаг из 19 случайно проходят оба периода (для B — с тем же перебором 15 настроек).

    scripts/memrun.sh --cap=1500 -- .venv/bin/python scripts/h101_trend_stocks.py prep [БУМАГИ]
    scripts/memrun.sh --cap=1500 -- .venv/bin/python scripts/h101_trend_stocks.py report
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import sys

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import trend_grid as tg  # noqa: E402
from experiments import NEW_STOCKS, ROOT  # noqa: E402

OUT = ROOT / "reports" / "h101"
DOCDIR = ROOT / "docs" / "results" / "h101"
DOC = ROOT / "docs" / "results" / "h101_trend_stocks.md"
FEAT = ROOT / "reports" / "new_stocks" / "feat"
EXCHANGE = ROOT / "configs" / "costs" / "exchange.yaml"
OLD = ["sber", "gazp", "lkoh"]                       # бумаги, на которых стратегии выбирались
STOCKS = OLD + [t.lower() for t in NEW_STOCKS]       # 19 бумаг журнала (S50 + S56)
SEL = ("2021-01-01", "2024-01-01")                   # период выбора бумаг (замечание автора плана)
VAL = ("2024-01-01", None)                           # период проверки
PERIODS = {"выбор 2021–2023": SEL, "проверка 2024–2026": VAL}
SEL2, VAL2 = ("2016-01-01", "2021-01-01"), ("2021-01-01", None)   # деление из текста плана — для сравнения
BASE = "режим по дневной EMA200"                     # настройка фильтра журнала (S50/S56) = вариант A
COST = 0.2                                           # издержки за круг, % (exchange.yaml: 0.1 + 2 × 0.05)
DRAWS = 500
SEL_PF, SEL_TOP2 = 1.15, 0.0                         # правило отбора по первому периоду (план)
VAL_PF, VAL_TOP2 = 1.10, 0.0                         # что считаем «в плюсе» на проверке (план)
MARK = ("<!-- вывод -->", "<!-- /вывод -->")

# палитра образцов (scripts/viz_examples.py)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2, C3 = "#2a78d6", "#eb6834", "#9aa0a6"


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- данные


def bars_of(inst: str) -> pd.DataFrame:
    """Часовые свечи с поправкой на дивиденды: новые бумаги — из reports/new_stocks/feat, бумаги выбора — из
    reports/trend_grid/candidates.pkl (их готовил перебор фильтров)."""
    f = OUT / f"bars_{inst}.pkl"
    if f.exists():
        return pd.read_pickle(f)
    OUT.mkdir(parents=True, exist_ok=True)
    if inst in OLD:
        data = pd.read_pickle(tg.CAND)
        for i in OLD:
            pd.to_pickle(data[i]["bars"].reset_index(drop=True), OUT / f"bars_{i}.pkl")
        del data
    else:
        d = pd.read_pickle(FEAT / f"{inst}.pkl")
        pd.to_pickle(d["bars"].reset_index(drop=True), f)
        del d
    return pd.read_pickle(f)


def variants() -> dict[str, dict]:
    return {k: {"mode": "score", **v} for k, v in tg.SCORE_VARIANTS.items()}


def prep(only: list[str] | None) -> int:
    """Сделки всех 15 настроек фильтра по каждой бумаге → reports/h101/trades_<бумага>.pkl."""
    from trend_filter_lab import base_config
    from forexmodel.simulation.costs import profile_entry, recost
    from trend_follow import follow

    logging.disable(logging.WARNING)
    tg._W["base"] = dataclasses.replace(base_config(), **tg.GATE_C)
    for inst in only or STOCKS:
        f = OUT / f"trades_{inst}.pkl"
        if f.exists():
            print(f"[{inst}] уже есть", flush=True)
            continue
        b = bars_of(inst)
        tt = b["time"].to_numpy()
        prof = profile_entry(EXCHANGE, inst)
        res = {}
        for name, params in variants().items():
            t = follow(b, tg.gate_values(b, params), long_only=True, hold=True)
            t = recost(t, prof)
            e = np.searchsorted(tt, t["open_dt"].dt.floor("h").to_numpy(), "left")
            x = np.searchsorted(tt, t["close_dt"].dt.floor("h").to_numpy(), "left")
            res[name] = pd.DataFrame({"open_dt": t["open_dt"], "close_dt": t["close_dt"],
                                      "profit_pct": t["profit_pct"].astype(float),
                                      "span": np.maximum(x - e, 1)})
        pd.to_pickle(res, f)
        n = {k: len(v) for k, v in res.items()}
        print(f"[{inst}] {len(b)} часов {b['time'].iloc[0]:%Y-%m} — {b['time'].iloc[-1]:%Y-%m}, "
              f"сделок базового фильтра {n[BASE]}, всего по 15 настройкам {sum(n.values())}", flush=True)
    return 0


# ---------------------------------------------------------------- метрики


def pf_of(v: np.ndarray, axis=None):
    gain = np.where(v > 0, v, 0).sum(axis=axis)
    loss = -np.where(v < 0, v, 0).sum(axis=axis)
    return np.where(loss > 0, gain / np.where(loss > 0, loss, 1.0), np.inf)


def no_top2(v: np.ndarray, axis=None):
    if axis is None:
        return float(v.sum() - np.sort(v)[-2:].sum()) if len(v) > 2 else float(v.sum())
    s = np.sort(v, axis=axis)
    return v.sum(axis=axis) - s[:, -2:].sum(axis=axis)


def cut(t: pd.DataFrame, per: tuple) -> pd.DataFrame:
    a, b = per
    m = t["open_dt"] >= a
    if b:
        m &= t["open_dt"] < b
    return t[m]


def stats(t: pd.DataFrame) -> dict:
    v = t["profit_pct"].to_numpy(float)
    if not len(v):
        return {"сделок": 0, "итог": 0.0, "PF": np.nan, "без 2 лучших": 0.0}
    return {"сделок": len(v), "итог": float(v.sum()), "PF": float(pf_of(v)), "без 2 лучших": no_top2(v)}


def ok_sel(s: dict) -> bool:
    return s["сделок"] > 0 and s["PF"] > SEL_PF and s["без 2 лучших"] > SEL_TOP2


def ok_val(s: dict) -> bool:
    return s["сделок"] > 0 and s["PF"] > VAL_PF and s["без 2 лучших"] > VAL_TOP2


def buy_hold(b: pd.DataFrame, per: tuple) -> float:
    w = cut(b.rename(columns={"time": "open_dt"}), per)
    return float((w["close"].iloc[-1] / w["open"].iloc[0] - 1) * 100) if len(w) > 1 else np.nan


# ---------------------------------------------------------------- случайные входы


def draws(b: pd.DataFrame, t: pd.DataFrame, per: tuple, rng) -> np.ndarray:
    """Матрица DRAWS × сделок периода: результат случайного входа в лонг той же длительности, минус издержки."""
    s = cut(t, per)["span"].to_numpy()
    if not len(s):
        return np.zeros((DRAWS, 0), np.float32)
    tt, o = b["time"].to_numpy(), b["open"].to_numpy(float)
    lo = int(np.searchsorted(tt, np.datetime64(per[0])))
    hi = int(np.searchsorted(tt, np.datetime64(per[1]))) if per[1] else len(tt)
    r = lo + (rng.random((DRAWS, len(s))) * np.maximum(hi - lo - s - 1, 1)).astype(np.int64)
    j = np.minimum(r + s, len(o) - 1)
    return ((o[j] / o[r] - 1) * 100 - COST).astype(np.float32)


def pass_rows(m: np.ndarray, pf_min: float, top2_min: float) -> np.ndarray:
    """Какие повторы проходят правило (PF и итог без двух лучших сделок)."""
    if m.shape[1] == 0:
        return np.zeros(m.shape[0], bool)
    return (pf_of(m, axis=1) > pf_min) & (no_top2(m, axis=1) > top2_min)


def random_stock(b: pd.DataFrame, res: dict, rng, per=(SEL, VAL)) -> tuple[np.ndarray, np.ndarray]:
    """(прошла оба периода у варианта A, прошла у варианта B — лучшая из 15 настроек по первому периоду): по повторам."""
    sel_pf, sel_ok, val_ok = {}, {}, {}
    for name, t in res.items():
        a, v = draws(b, t, per[0], rng), draws(b, t, per[1], rng)
        sel_pf[name] = np.where(a.shape[1] > 0, pf_of(a, axis=1), 0.0) if a.shape[1] else np.zeros(DRAWS)
        sel_ok[name] = pass_rows(a, SEL_PF, SEL_TOP2)
        val_ok[name] = pass_rows(v, VAL_PF, VAL_TOP2)
    names = list(res)
    P = np.array([np.where(sel_ok[n], np.nan_to_num(sel_pf[n], posinf=99.0), -np.inf) for n in names])  # 15 × DRAWS
    best = np.argmax(P, axis=0)
    any_sel = np.isfinite(P).any(axis=0)
    b_val = np.array([val_ok[names[k]][i] for i, k in enumerate(best)])
    return sel_ok[BASE] & val_ok[BASE], any_sel & b_val


# ---------------------------------------------------------------- графики


def daily(b: pd.DataFrame) -> pd.DataFrame:
    d = b.set_index("time").resample("1D").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                               close=("close", "last")).dropna()
    return d.reset_index()


def chart_trades(sel: list[str], bars: dict, trades: dict, title: str, passed: list[str] = ()) -> str:
    """Сделки на свечах: дневные свечи 2021–2026, входы и выходы помечены, вертикаль — начало проверки."""
    if not sel:
        return ""
    n = len(sel)
    rows = int(np.ceil(n / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(14, 3.1 * rows), facecolor=SURF, squeeze=False)
    for ax, inst in zip(axes.ravel(), sel):
        d = daily(cut(bars[inst].rename(columns={"time": "open_dt"}), ("2021-01-01", None)).rename(columns={"open_dt": "time"}))
        x = np.arange(len(d))
        up = d["close"].to_numpy() >= d["open"].to_numpy()
        ax.vlines(x, d["low"], d["high"], color=np.where(up, C3, C3), lw=0.5, alpha=0.75)
        ax.vlines(x[up], d["open"].to_numpy()[up], d["close"].to_numpy()[up], color="#b9bec2", lw=1.6)
        ax.vlines(x[~up], d["open"].to_numpy()[~up], d["close"].to_numpy()[~up], color=INK2, lw=1.6)
        t = cut(trades[inst], ("2021-01-01", None))
        day = d["time"].to_numpy().astype("datetime64[D]")
        ei = np.searchsorted(day, t["open_dt"].to_numpy().astype("datetime64[D]"))
        xi = np.searchsorted(day, t["close_dt"].to_numpy().astype("datetime64[D]"))
        ei, xi = np.clip(ei, 0, len(d) - 1), np.clip(xi, 0, len(d) - 1)
        ax.scatter(ei, d["low"].to_numpy()[ei] * 0.985, marker="^", s=18, color=C1, zorder=3, label="вход")
        ax.scatter(xi, d["high"].to_numpy()[xi] * 1.015, marker="v", s=18, color=C2, zorder=3, label="выход")
        k = int(np.searchsorted(day, np.datetime64("2024-01-01")))
        ax.axvline(k, color=INK, lw=1.0, ls="--")
        ax.text(k + 5, ax.get_ylim()[1], " проверка →", color=INK2, fontsize=8, va="top")
        tick = [i for i in range(len(d)) if d["time"].iloc[i].month == 1 and (i == 0 or d["time"].iloc[i - 1].year != d["time"].iloc[i].year)]
        ax.set_xticks(tick)
        ax.set_xticklabels([f"{d['time'].iloc[i]:%Y}" for i in tick])
        mark = "✔ прошла проверку" if inst in passed else "✘ на проверке не удержалась"
        ax.set_title(f"{inst.upper()} — сделок с 2021 года: {len(t)}; {mark}", color=INK, fontsize=10, loc="left")
        style(ax)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    axes[0][0].legend(loc="upper left", fontsize=8, frameon=False, labelcolor=INK2)
    fig.suptitle(title, color=INK, fontsize=13, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = DOCDIR / "trades.png"
    fig.savefig(p, dpi=130, facecolor=SURF)
    plt.close(fig)
    return str(p)


def chart_random(real_a: int, rnd_a: np.ndarray, real_b: int, rnd_b: np.ndarray, p_a: float, p_b: float) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), facecolor=SURF)
    for ax, (ttl, real, rnd, p) in zip(axes, [("A: фильтр один для всех", real_a, rnd_a, p_a),
                                              ("B: своя настройка под бумагу (15 вариантов)", real_b, rnd_b, p_b)]):
        hi = max(int(rnd.max()), real) + 1
        ax.hist(rnd, bins=np.arange(-0.5, hi + 1.5, 1), color=C3, alpha=0.75, label="случайные входы, 500 повторов")
        ax.axvline(real, color=C2, lw=2.2, label=f"правило фильтра: {real}")
        ax.axvline(float(rnd.mean()), color=C1, lw=1.6, ls="--", label=f"случайно в среднем: {rnd.mean():.1f}")
        ax.set_title(f"{ttl}\nбумаг прошло оба периода; p = {p:.3f}", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("бумаг из 19 прошло и выбор, и проверку", color=INK2, fontsize=9)
        ax.set_ylabel("повторов", color=INK2, fontsize=9)
        ax.legend(fontsize=8, frameon=False, labelcolor=INK2)
        style(ax)
    fig.suptitle("Сколько бумаг проходят оба периода случайно", color=INK, fontsize=13, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = DOCDIR / "random.png"
    fig.savefig(p, dpi=130, facecolor=SURF)
    plt.close(fig)
    return str(p)


def chart_years(years: pd.DataFrame, title: str) -> str:
    fig, ax = plt.subplots(figsize=(11, 4.4), facecolor=SURF)
    x = np.arange(len(years))
    ax.bar(x - 0.2, years["выбранные"], width=0.4, color=C1, label="выбранные по 2021–2023 бумаги")
    ax.bar(x + 0.2, years["остальные"], width=0.4, color=C2, label="остальные бумаги")
    ax.axhline(0, color=INK2, lw=0.9)
    ax.axvspan(-0.5, len(years) - 0.5, color=SURF, alpha=0)
    for i, y in enumerate(years.index):
        if y >= 2024:
            ax.axvspan(i - 0.5, i + 0.5, color=GRID, alpha=0.5, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(years.index)
    ax.set_ylabel("средний итог на бумагу за год, %", color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=12, loc="left")
    ax.legend(fontsize=9, frameon=False, labelcolor=INK2)
    style(ax)
    ax.text(len(years) - 0.5, ax.get_ylim()[0], "серое — период проверки  ", color=INK2, fontsize=8, ha="right")
    fig.tight_layout()
    p = DOCDIR / "years.png"
    fig.savefig(p, dpi=130, facecolor=SURF)
    plt.close(fig)
    return str(p)


# ---------------------------------------------------------------- итог


def fmt(v, d=2, plus=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:+.{d}f}" if plus else f"{v:.{d}f}"


def report() -> int:
    logging.disable(logging.WARNING)
    DOCDIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(101)
    bars, base_tr, rows, rnd_a, rnd_b, best_name = {}, {}, [], [], [], {}
    rnd_a2 = []
    for inst in STOCKS:
        bars[inst] = bars_of(inst)
        res = pd.read_pickle(OUT / f"trades_{inst}.pkl")
        base_tr[inst] = res[BASE]
        s = {k: stats(cut(res[BASE], p)) for k, p in PERIODS.items()}
        # вариант B: лучшая по первому периоду настройка из 15 (из прошедших отбор)
        cand = {n: stats(cut(t, SEL)) for n, t in res.items()}
        passed = {n: v for n, v in cand.items() if ok_sel(v)}
        bn = max(passed, key=lambda n: passed[n]["PF"]) if passed else None
        best_name[inst] = bn
        sb = {k: stats(cut(res[bn], p)) for k, p in PERIODS.items()} if bn else None
        rows.append({
            "бумага": inst.upper(), "группа": "выбор стратегий" if inst in OLD else "новая",
            **{f"{k}: {m}": s[k][m] for k in PERIODS for m in ("сделок", "итог", "PF", "без 2 лучших")},
            "выбор: держать, %": buy_hold(bars[inst], SEL), "проверка: держать, %": buy_hold(bars[inst], VAL),
            "отобрана": ok_sel(s["выбор 2021–2023"]), "прошла проверку": ok_val(s["проверка 2024–2026"]),
            "B: настройка": bn or "—",
            "B: проверка PF": sb["проверка 2024–2026"]["PF"] if sb else np.nan,
            "B: проверка итог": sb["проверка 2024–2026"]["итог"] if sb else np.nan,
            "B: проверка без 2": sb["проверка 2024–2026"]["без 2 лучших"] if sb else np.nan,
            "B: прошла проверку": bool(sb and ok_val(sb["проверка 2024–2026"])),
            "данные до": f"{bars[inst]['time'].iloc[-1]:%d.%m.%Y}",
        })
        # то же, но с делением из текста плана (выбор 2016–2020, проверка 2021–2026): так бумаги называли на созвоне
        s2 = stats(cut(res[BASE], SEL2)), stats(cut(res[BASE], VAL2))
        rows[-1].update({"S2: выбор PF": s2[0]["PF"], "S2: проверка PF": s2[1]["PF"],
                         "S2: отобрана": ok_sel(s2[0]), "S2: прошла проверку": ok_val(s2[1])})
        a, bb = random_stock(bars[inst], res, rng)
        rnd_a.append(a)
        rnd_b.append(bb)
        rnd_a2.append(random_stock(bars[inst], res, rng, (SEL2, VAL2))[0])
        print(f"[{inst}] отобрана {rows[-1]['отобрана']}, проверка PF {fmt(s['проверка 2024–2026']['PF'])}, "
              f"B: {bn}", flush=True)
        del res
    R = pd.DataFrame(rows)
    rnd_a = np.sum(rnd_a, axis=0)
    rnd_b = np.sum(rnd_b, axis=0)

    sel = R[R["отобрана"]]["бумага"].str.lower().tolist()
    passA = R[R["отобрана"] & R["прошла проверку"]]["бумага"].str.lower().tolist()
    selB = R[R["B: настройка"] != "—"]["бумага"].str.lower().tolist()
    passB = R[(R["B: настройка"] != "—") & R["B: прошла проверку"]]["бумага"].str.lower().tolist()
    p_a = float(np.mean(rnd_a >= len(passA)))
    p_b = float(np.mean(rnd_b >= len(passB)))
    share = len(passA) / len(sel) if sel else 0.0
    verdict_ok = sel and share >= 2 / 3 and p_a < 0.05

    rnd_a2 = np.sum(rnd_a2, axis=0)
    sel2 = R[R["S2: отобрана"]]["бумага"].str.lower().tolist()
    pass2 = R[R["S2: отобрана"] & R["S2: прошла проверку"]]["бумага"].str.lower().tolist()
    p_a2 = float(np.mean(rnd_a2 >= len(pass2)))
    bh_better = int((R["проверка 2024–2026: итог"] > R["проверка: держать, %"]).sum())
    rho = {"2021–2023 → 2024–2026": float(R["выбор 2021–2023: PF"].corr(R["проверка 2024–2026: PF"], method="spearman")),
           "2016–2020 → 2021–2026": float(R["S2: выбор PF"].corr(R["S2: проверка PF"], method="spearman"))}

    years = {}
    for name, ins in (("выбранные", sel), ("остальные", [i for i in STOCKS if i not in sel])):
        v = pd.concat([base_tr[i].assign(i=i) for i in ins]) if ins else pd.DataFrame(columns=["open_dt", "profit_pct", "i"])
        if len(v):
            g = v.assign(y=v["open_dt"].dt.year).groupby("y")["profit_pct"].sum() / max(len(ins), 1)
            years[name] = g
    Y = pd.DataFrame(years).reindex(range(2016, 2027)).fillna(0.0).round(2)

    png = [chart_trades(sel, bars, base_tr,
                        f"Сделки фильтра на отобранных по 2021–2023 бумагах: проверку прошла {len(passA)} из {len(sel)}",
                        passA),
           chart_random(len(passA), rnd_a, len(passB), rnd_b, p_a, p_b),
           chart_years(Y, "Результат фильтра по годам: выбранные по 2021–2023 бумаги против остальных")]
    R.to_csv(DOCDIR / "stocks.csv", index=False)
    Y.to_csv(DOCDIR / "years.csv")

    old = DOC.read_text(encoding="utf-8") if DOC.exists() else ""
    i, j = old.find(MARK[0]), old.find(MARK[1])
    verdict = old[i:j + len(MARK[1])] if i >= 0 and j > i else f"{MARK[0]}\n{MARK[1]}"
    md = [
        "# H101: тренд-фильтр (лонг) по отдельным акциям — честный отбор и проверка на случайность", "",
        "Созвон 23.11: лонг по трёхслойному фильтру (H60) был в плюсе и на выборе, и на проверке не на всех бумагах, а на "
        "семи (SBER, GAZP из S50 и PLZL, TATN, NLMK, MAGN, CHMF из S56) — перепроверить, нет ли подводных камней. "
        "Главный камень: бумаги названы уже после того, как посмотрели обе половины истории. Здесь отбор честный — только "
        "по первому периоду (замечание автора плана: выбор 2021–2023, проверка 2024–2026), и есть базовая линия случайных "
        "входов. Правило — как в S50/S56 без изменений, только лонг, издержки биржи 0.2% за круг, цены с поправкой на "
        "дивиденды. Расчёт — `scripts/h101_trend_stocks.py`.", "",
        verdict, "",
        "## Коротко", "",
        f"* отобрано только по 2021–2023 (PF > {SEL_PF}, итог без двух лучших сделок > 0): **{len(sel)} из 19** — "
        f"{', '.join(i.upper() for i in sel) if sel else '—'};",
        f"* из них на проверке 2024–2026 в плюсе (PF > {VAL_PF}, без двух лучших > 0): **{len(passA)}** "
        f"({share:.0%}, нужно ≥ 67%) — {', '.join(i.upper() for i in passA) if passA else '—'};",
        f"* случайные входы той же длительности проходят оба периода у {rnd_a.mean():.1f} бумаг в среднем "
        f"(медиана {np.median(rnd_a):.0f}, 95-я доля {np.quantile(rnd_a, 0.95):.0f}); p = {p_a:.3f};",
        f"* вариант B (своя настройка из 15 под каждую бумагу, выбор только по 2021–2023): отобрано {len(selB)}, "
        f"прошло проверку {len(passB)}; случайно {rnd_b.mean():.1f} в среднем, p = {p_b:.3f};",
        f"* при этом на проверке 2024–2026 фильтр обогнал «купить и держать» на {bh_better} бумагах из 19: в среднем "
        f"{R['проверка 2024–2026: итог'].mean():+.1f}% против {R['проверка: держать, %'].mean():+.1f}% у держания "
        f"(на выборе 2021–2023 — {R['выбор 2021–2023: итог'].mean():+.1f}% против "
        f"{R['выбор: держать, %'].mean():+.1f}%).", "",
        "## По бумагам", "",
        "| бумага | группа | выбор: сделок | выбор: итог % | выбор: PF | выбор: без 2 лучших | держать % | "
        "проверка: сделок | проверка: итог % | проверка: PF | проверка: без 2 лучших | держать % | отобрана | "
        "прошла проверку | данные до |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in R.iterrows():
        md.append(
            f"| {r['бумага']} | {r['группа']} | {r['выбор 2021–2023: сделок']} | {fmt(r['выбор 2021–2023: итог'], 1, True)} | "
            f"{fmt(r['выбор 2021–2023: PF'])} | {fmt(r['выбор 2021–2023: без 2 лучших'], 1, True)} | "
            f"{fmt(r['выбор: держать, %'], 1, True)} | {r['проверка 2024–2026: сделок']} | "
            f"{fmt(r['проверка 2024–2026: итог'], 1, True)} | {fmt(r['проверка 2024–2026: PF'])} | "
            f"{fmt(r['проверка 2024–2026: без 2 лучших'], 1, True)} | {fmt(r['проверка: держать, %'], 1, True)} | "
            f"{'да' if r['отобрана'] else '—'} | {'да' if r['прошла проверку'] else '—'} | {r['данные до']} |")
    md += ["", "«Держать» — купить и держать ту же бумагу за тот же период, для сравнения. «Без 2 лучших» — итог периода "
           "без двух самых удачных сделок (правило журнала).", "",
           "## Вариант B: своя настройка фильтра под бумагу", "",
           "| бумага | лучшая настройка по 2021–2023 | проверка: PF | проверка: итог % | проверка: без 2 лучших | прошла |",
           "|---|---|---|---|---|---|"]
    for _, r in R.iterrows():
        md.append(f"| {r['бумага']} | {r['B: настройка']} | {fmt(r['B: проверка PF'])} | {fmt(r['B: проверка итог'], 1, True)} | "
                  f"{fmt(r['B: проверка без 2'], 1, True)} | {'да' if r['B: прошла проверку'] else '—'} |")
    md += ["", "## Если делить историю пополам, как в тексте плана (выбор 2016–2020, проверка 2021–2026)", "",
           f"Так бумаги и называли на созвоне. Честный отбор по 2016–2020 даёт **{len(sel2)} бумаг** "
           f"({', '.join(i.upper() for i in sel2) if sel2 else '—'}), из них на 2021–2026 проходят "
           f"**{len(pass2)}** ({', '.join(i.upper() for i in pass2) if pass2 else '—'}); случайные входы дают "
           f"{rnd_a2.mean():.1f} в среднем, p = {p_a2:.3f}. Это {len(pass2)}/{len(sel2)} = "
           f"{len(pass2) / max(len(sel2), 1):.0%} — меньше нужных 2/3, но случайность это объясняет плохо: на том "
           "делении фильтр действительно был лучше случайных входов. Разница между двумя делениями и есть главный ответ "
           "по H101: на старой половине истории (в неё попадает обвал 2022 года, где фильтр уводил из рынка) "
           "преимущество видно, на свежей (2024–2026) — нет.", "",
           "Связь между периодами (ранговая корреляция PF по 19 бумагам): "
           + "; ".join(f"{k} — {v:+.2f}" for k, v in rho.items())
           + ". Близко к нулю: по тому, как фильтр шёл на бумаге в первом периоде, нельзя угадать второй.", "",
           "## По годам", "",
           "| год | выбранные бумаги, средний итог % | остальные, % |", "|---|---|---|"]
    for y, r in Y.iterrows():
        md.append(f"| {y} | {fmt(r['выбранные'], 1, True)} | {fmt(r['остальные'], 1, True)} |")
    md += ["", "## Графики", "",
           "![Сделки на свечах](h101/trades.png)", "",
           "![Случайные входы](h101/random.png)", "",
           "![По годам](h101/years.png)", "",
           f"Критерий гипотезы: прошедших проверку ≥ 2/3 отобранных и больше, чем у 95% случайных повторов — "
           f"{'выполнен' if verdict_ok else 'не выполнен'} ({share:.0%}, p = {p_a:.3f})."]
    DOC.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\nотобрано:", len(sel), "прошло:", len(passA), f"({share:.0%})", "p =", round(p_a, 3))
    print("B: отобрано", len(selB), "прошло", len(passB), "p =", round(p_b, 3))
    print("критерий:", "выполнен" if verdict_ok else "не выполнен")
    print("→", DOC.relative_to(ROOT), *[p for p in png if p])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["prep", "report"])
    ap.add_argument("insts", nargs="*")
    a = ap.parse_args(argv)
    return prep(a.insts or None) if a.step == "prep" else report()


if __name__ == "__main__":
    sys.exit(main())
