"""H104: таблицы, графики и отчёт по расчётам scripts/h104_vol_rules.py.

    scripts/memrun.sh --cap=1400 -- .venv/bin/python scripts/h104_report.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import _bootstrap  # noqa: F401,E402
import h104_vol_rules as H  # noqa: E402

ROOT, DER, OUT = H.ROOT, H.DER, H.OUT
DOCDIR, DOC = H.DOCDIR, H.DOC
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2, C3 = "#2a78d6", "#eb6834", "#9aa3ae"
SEL, VAL = list(H.HALVES)
CASES = ROOT / "data" / "derived" / "h94_cases.parquet"
TK = {"silver": "SILV", "gold": "GOLD", "lkoh": "LKOH", "gazp": "GAZP", "sber": "SBER"}
MARK = ("<!-- вывод -->", "<!-- /вывод -->")


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def md(d: pd.DataFrame) -> str:
    cols = list(d.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in d.iterrows():
        out.append("| " + " | ".join("—" if (isinstance(v, float) and not np.isfinite(v)) else str(v) for v in r) + " |")
    return "\n".join(out)


def candles(ax, b: pd.DataFrame) -> None:
    x = np.arange(len(b))
    up = b["close"].to_numpy() >= b["open"].to_numpy()
    col = np.where(up, "#1d7a55", "#b4462a")
    ax.vlines(x, b["low"], b["high"], color=col, lw=0.8)
    ax.bar(x, (b["close"] - b["open"]).abs().clip(lower=1e-9), bottom=np.minimum(b["open"], b["close"]),
           color=col, width=0.7)


# ─────────────────────────────── данные ───────────────────────────────
def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    T = pd.read_pickle(OUT / "trades.pkl")
    S = pd.read_pickle(OUT / "stop_trades.pkl")
    ab = pd.read_csv(OUT / "rules_ab.csv")
    c = pd.read_csv(OUT / "rules_c.csv")
    return T, S, ab, c


def norm(T: pd.DataFrame) -> pd.DataFrame:
    """Прогноз и факт в долях «обычного уровня» рынка — чтобы складывать рынки с разной волатильностью."""
    t = T.copy()
    t["отн. прогноз"] = t["pred"] / t["ref_model"]
    t["отн. ATR"] = t["naive"] / t["ref_atr"]
    t["отн. факт"] = t["fact"] / t["ref_model"]
    t["недооценка"] = t["fact"] / t["pred"]
    return t


def tables(ab: pd.DataFrame, c: pd.DataFrame) -> pd.DataFrame:
    """Все варианты в одной таблице: правило × источник волатильности × половина."""
    a = ab.copy()
    a["правило"] = np.where(a["вариант"] == "исходная", "—", a["вариант"].str.split(" · ").str[0])
    a["источник"] = np.where(a["вариант"] == "исходная", "—", a["вариант"].str.split(" · ").str[-1])
    d = c[c["вариант"] != "исходная"].copy()
    d["правило"] = "стоп"
    d["источник"] = np.where(d["вариант"] == "стоп · модель", "модель", "прошлый ATR (движок)")
    return pd.concat([a, d], ignore_index=True)


def criterion(ab: pd.DataFrame, c: pd.DataFrame) -> pd.DataFrame:
    """Критерий банка: правило на прогнозе лучше и исходной стратегии, и того же правила на ATR — в обеих половинах."""
    rows = []
    key = "без_2_лучших"
    for code in H.STRATS:
        for rule in ("фильтр", "размер", "стоп"):
            src = c if rule == "стоп" else ab
            base_name = "движок: прошлый ATR" if rule == "стоп" else "исходная"
            g = src[src["стратегия"] == code].set_index(["вариант", "половина"])[key]
            try:
                r = {"стратегия": code, "правило": rule}
                for half, tag in ((SEL, "выбор"), (VAL, "проверка")):
                    mod = g[(f"{rule} · модель", half)]
                    base = g[(base_name, half)]
                    atr = g[(f"{rule} · ATR", half)] if rule != "стоп" else base
                    r[f"{tag}: модель"] = round(mod, 2)
                    r[f"{tag}: ATR"] = round(atr, 2)
                    r[f"{tag}: исходная"] = round(g[("исходная", half)] if rule != "стоп" else base, 2)
                    r[f"{tag}: лучше обоих"] = "да" if (mod > base and mod > atr) else "нет"
                r["критерий"] = "да" if r["выбор: лучше обоих"] == "да" and r["проверка: лучше обоих"] == "да" else "нет"
                rows.append(r)
            except KeyError:
                continue
    return pd.DataFrame(rows)


# ─────────────────────────────── графики ───────────────────────────────
def chart_quality() -> Path:
    """«Признак»: 10 корзин прогноза — какой размах на самом деле был дальше (модель против наивного ATR)."""
    parts = []
    for inst in H.INSTS:
        v = pd.read_parquet(DER / f"vol_{inst}_h{H.H}.parquet")
        v = v[np.isfinite(v["fact"]) & (v["fact"] > 0) & (v["naive"] > 0) & (v["pred"] > 0)]
        for half, g in v.groupby("half", sort=False):
            parts.append(pd.DataFrame({"half": half, "инструмент": inst,
                                       "модель": g["pred"] / g["pred"].median(),
                                       "ATR": g["naive"] / g["naive"].median(),
                                       "факт": g["fact"] / g["fact"].median()}))
    d = pd.concat(parts, ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1), sharey=True, facecolor=SURF)
    for ax, half in zip(axes, (SEL, VAL), strict=False):
        g = d[d["half"] == half]
        for nm, col in (("модель", C1), ("ATR", C2)):
            q = pd.qcut(g[nm], 10, labels=False) + 1
            m = g.groupby(q)["факт"].mean()
            ax.plot(m.index, m.to_numpy(), marker="o", ms=4, color=col, lw=2, label=f"прогноз: {nm}")
        ax.plot([1, 10], [d["факт"].median()] * 2, color=INK2, lw=0.8, ls=(0, (3, 3)))
        style(ax)
        ax.set_xticks(range(1, 11))
        ax.set_title(half, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("корзина прогноза: 1 — самый тихий, 10 — самый бурный", color=INK2, fontsize=9)
    axes[0].set_ylabel("настоящий размах следующих 96 ч\n(доли обычного уровня рынка)", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("Размах колебаний предсказуем: чем выше прогноз, тем больше настоящий размах — и у модели, и у ATR",
                 color=INK, fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout()
    p = DOCDIR / "quality.png"
    fig.savefig(p, dpi=110, facecolor=SURF)
    plt.close(fig)
    return p


def chart_deciles(T: pd.DataFrame) -> Path:
    """«Признак» для сделок: 10 корзин прогноза на входе — средний результат сделки в каждой."""
    t = norm(T)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1), sharey=True, facecolor=SURF)
    for ax, half in zip(axes, (SEL, VAL), strict=False):
        g = t[t["half"] == half]
        for nm, col, off in (("отн. прогноз", C1, -0.18), ("отн. ATR", C2, 0.18)):
            q = pd.qcut(g[nm], 10, labels=False) + 1
            m = g.groupby(q)["profit_pct"].agg(["mean", "sem"])
            ax.bar(m.index + off, m["mean"], width=0.36, color=col,
                   label="прогноз модели" if nm == "отн. прогноз" else "обычный ATR")
            ax.errorbar(m.index + off, m["mean"], yerr=m["sem"], fmt="none", ecolor=INK2, lw=0.9)
        ax.axhline(0, color=INK2, lw=0.9)
        style(ax)
        ax.set_xticks(range(1, 11))
        ax.set_title(f"{half} ({len(g)} сделок S42 + S46 + S48)", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("корзина ожидаемого размаха на входе", color=INK2, fontsize=9)
    axes[0].set_ylabel("средний результат сделки, %", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("Главное: связь «ожидаемый размах → результат сделки» в двух половинах противоположная",
                 color=INK, fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout()
    p = DOCDIR / "deciles_trades.png"
    fig.savefig(p, dpi=110, facecolor=SURF)
    plt.close(fig)
    return p


def equity(x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    g = x.sort_values("close_dt")
    w = 1.0 / len(H.INSTS)
    return g["close_dt"].to_numpy(), np.cumsum(g["profit_pct"].to_numpy(dtype=float) * w)


def chart_equity(T: pd.DataFrame, S: pd.DataFrame) -> Path:
    """Кривые капитала: стратегия × правило, прогноз модели против обычного ATR."""
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 9.5), facecolor=SURF, sharex=True)
    for row, code in enumerate(H.STRATS):
        t = T[T["стратегия"] == code]
        parts = H.variants(t)
        st = S[S["стратегия"] == code]
        for col, rule in enumerate(("фильтр", "размер", "стоп")):
            ax = axes[row][col]
            if rule == "стоп":
                series = [("исходная (движок)", st[st["вариант"] == "движок: прошлый ATR"], C3, 1.6),
                          ("стоп по прогнозу модели", st[st["вариант"] == "стоп · модель"], C1, 2.0)]
            else:
                series = [("исходная", parts["исходная"], C3, 1.6),
                          (f"{rule} по прогнозу модели", parts[f"{rule} · модель"], C1, 2.0),
                          (f"{rule} по обычному ATR", parts[f"{rule} · ATR"], C2, 2.0)]
            for nm, x, c, lw in series:
                tt, eq = equity(x)
                ax.plot(tt, eq, color=c, lw=lw, label=nm)
            ax.axvline(pd.Timestamp("2024-01-01"), color=INK2, lw=0.9, ls=(0, (3, 3)))
            style(ax)
            ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
            ax.set_title(f"{code} · правило «{rule}»", color=INK, fontsize=10, loc="left")
            if col == 0:
                ax.set_ylabel("итог, % капитала", color=INK2, fontsize=9)
    fig.suptitle("Синяя линия (прогноз модели) нигде не выше обеих остальных в обеих половинах",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    p = DOCDIR / "equity.png"
    fig.savefig(p, dpi=105, facecolor=SURF)
    plt.close(fig)
    return p


def chart_years(T: pd.DataFrame, S: pd.DataFrame) -> Path:
    """Разбивка по годам: держится ли правило во времени."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=True, facecolor=SURF)
    years = list(range(2021, 2027))
    for ax, code in zip(axes, H.STRATS, strict=False):
        t = T[T["стратегия"] == code]
        parts = H.variants(t)
        st = S[S["стратегия"] == code]
        sets = [("исходная", parts["исходная"], C3), ("фильтр · модель", parts["фильтр · модель"], C1),
                ("размер · модель", parts["размер · модель"], C2),
                ("стоп · модель", st[st["вариант"] == "стоп · модель"], "#1d7a55")]
        wd = 0.2
        for k, (nm, x, c) in enumerate(sets):
            y = x.assign(год=x["open_dt"].dt.year, w=x["profit_pct"] / len(H.INSTS)).groupby("год")["w"].sum()
            ax.bar(np.arange(len(years)) + (k - 1.5) * wd, [y.get(v, 0.0) for v in years], width=wd, color=c, label=nm)
        ax.axhline(0, color=INK2, lw=0.9)
        ax.axvline(2.5, color=INK2, lw=0.9, ls=(0, (3, 3)))
        style(ax)
        ax.set_xticks(np.arange(len(years)), [str(v) for v in years])
        ax.set_title(code, color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("итог года, % капитала", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("По годам: правила выигрывают в одной половине и проигрывают в другой (2026 — неполный год)",
                 color=INK, fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout()
    p = DOCDIR / "years.png"
    fig.savefig(p, dpi=110, facecolor=SURF)
    plt.close(fig)
    return p


def chart_trades(T: pd.DataFrame) -> Path:
    """Сделки на свечах по всем рынкам: где прогноз модели сильнее всего расходится с обычным ATR."""
    t = T[(T["стратегия"] == "S42") & (T["half"] == VAL)].copy()
    fig, axes = plt.subplots(1, 5, figsize=(17.5, 4.2), facecolor=SURF)
    for ax, inst in zip(axes, H.INSTS, strict=False):
        d = pd.read_pickle(H.FEAT / f"{inst}.pkl")
        b, atr = d["bars"], d["f"]["atr14"].astype(float)
        pa = H.pred_atr(inst, 14, b["time"].to_numpy(), b["close"].to_numpy(dtype=float), atr)
        g = t[t["instrument"] == inst].copy()
        bar = (g["open_dt"] - pd.Timedelta(minutes=61)).to_numpy()
        i = np.searchsorted(b["time"].to_numpy(), bar, side="right") - 1
        g["i"], g["atr"], g["pred_atr"] = i, atr[i], pa[i]
        g = g[np.isfinite(g["pred_atr"])]
        g["разница"] = (g["pred_atr"] / g["atr"] - 1).abs()
        r = g.sort_values("разница").iloc[-1]
        i0 = int(r["i"])
        j1 = int(np.searchsorted(b["time"].to_numpy(), np.datetime64(r["close_dt"]), side="right"))
        w = b.iloc[max(i0 - 24, 0):min(j1 + 12, len(b))].reset_index(drop=True)
        candles(ax, w)
        xs = i0 - max(i0 - 24, 0)
        xe = min(j1, len(b) - 1) - max(i0 - 24, 0)
        side = 1 if r["side"] > 0 else -1
        ax.plot([xs + 1], [r["open_price"]], marker="^" if side > 0 else "v", color=C1, ms=9, zorder=5)
        ax.plot([xe], [r["exit_price"]], marker="x", color=INK, ms=8, mew=2, zorder=5)
        for nm, a, c in (("стоп 6 ATR", r["atr"], C2), ("стоп 6 прогнозных", r["pred_atr"], C1)):
            ax.hlines(r["open_price"] - side * 6 * a, xs + 1, xe, color=c, lw=1.4, ls=(0, (4, 2)), label=nm)
        style(ax)
        tk = np.arange(0, len(w), max(1, len(w) // 4))
        ax.set_xticks(tk, [pd.Timestamp(w["time"].iloc[j]).strftime("%d.%m") for j in tk], fontsize=8)
        ax.legend(frameon=False, fontsize=7.5, labelcolor=INK, loc="lower left")
        ax.set_title(f"{H.NAMES[inst]} · {pd.Timestamp(r['open_dt']):%d.%m.%Y}\n"
                     f"прогноз {r['pred']:.2f}% · факт {r['fact']:.2f}% · ATR {r['naive']:.2f}%\n"
                     f"результат {r['profit_pct']:+.2f}%, {r['exit_reason']}", color=INK, fontsize=8.5)
    fig.suptitle("Сделки S42 (2024–2026), по одной на рынок — где прогноз сильнее расходится с ATR: "
                 "▲/▼ вход, ✕ выход, пунктир — два стопа", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    p = DOCDIR / "trades.png"
    fig.savefig(p, dpi=105, facecolor=SURF)
    plt.close(fig)
    return p


def cases_near(T: pd.DataFrame, kind: str, k: float) -> np.ndarray:
    """Был ли резкий ход H94 (случай w = 60 мин) в течение горизонта прогноза после входа."""
    c = pd.read_parquet(CASES, columns=["tk", "w", "kind", "k", "t"])
    c = c[(c["w"] == 60) & (c["kind"] == kind) & (c["k"] == k)]
    out = np.zeros(len(T), bool)
    inst = T["instrument"].to_numpy()
    a = T["open_dt"].to_numpy()
    b = (T["open_dt"] + pd.Timedelta(hours=H.H)).to_numpy()
    for i, tk in TK.items():
        tt = np.sort(c[c["tk"] == tk]["t"].to_numpy())
        m = inst == i
        if not m.any():
            continue
        out[m] = np.searchsorted(tt, b[m], "right") > np.searchsorted(tt, a[m], "left")
    return out


def errors(T: pd.DataFrame) -> tuple[pd.DataFrame, Path]:
    """Где модель ошибается: сделки с недооценкой размаха и резкие ходы H94."""
    t = norm(T)
    t = t[np.isfinite(t["недооценка"])].copy()
    t["резкий ход (день, 1.5)"] = cases_near(t, "день", 1.5)
    t["резкий ход (час, 3)"] = cases_near(t, "час", 3.0)
    t["корзина"] = t.groupby("half")["недооценка"].transform(lambda s: pd.qcut(s, 10, labels=False) + 1)
    t["группа"] = np.where(t["корзина"] == 10, "10-я корзина (факт ≫ прогноза)", "остальные 9 корзин")
    rows = []
    for half in (SEL, VAL):
        for grp, g in t[t["half"] == half].groupby("группа"):
            rows.append({"половина": half, "группа": grp, "сделок": len(g),
                         "факт / прогноз (медиана)": round(float(g["недооценка"].median()), 2),
                         "с резким ходом H94 (день 1.5), %": round(100 * g["резкий ход (день, 1.5)"].mean(), 1),
                         "с резким ходом H94 (час 3), %": round(100 * g["резкий ход (час, 3)"].mean(), 1),
                         "средний результат, %": round(float(g["profit_pct"].mean()), 2)})
    tab = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1), sharey=False, facecolor=SURF)
    for ax, half in zip(axes, (SEL, VAL), strict=False):
        g = t[t["half"] == half]
        m = g.groupby("корзина").agg(ход=("резкий ход (час, 3)", "mean"), рез=("profit_pct", "mean"))
        ax.bar(m.index, 100 * m["ход"], color=C1, width=0.7, label="доля сделок с резким ходом H94, %")
        ax2 = ax.twinx()
        ax2.plot(m.index, m["рез"], color=C2, lw=2, marker="o", ms=4, label="средний результат сделки, %")
        ax2.axhline(0, color=INK2, lw=0.8)
        ax2.tick_params(colors=C2, labelsize=9)
        ax2.spines["top"].set_visible(False)
        style(ax)
        ax.set_xticks(range(1, 11))
        ax.set_title(half, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("корзина недооценки: 10 — настоящий размах сильнее всего выше прогноза", color=INK2, fontsize=9)
        if half == SEL:
            ax.set_ylabel("доля сделок с резким ходом H94, %", color=C1, fontsize=9)
            ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
        else:
            ax2.set_ylabel("средний результат сделки, %", color=C2, fontsize=9)
            ax2.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    fig.suptitle("Где модель недооценивает размах — там чаще резкие ходы H94, а результат сделок не хуже",
                 color=INK, fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout()
    p = DOCDIR / "errors.png"
    fig.savefig(p, dpi=110, facecolor=SURF)
    plt.close(fig)
    return tab, p


def by_group(T: pd.DataFrame, S: pd.DataFrame) -> pd.DataFrame:
    """Отдельно металлы (где прогноз модели заметно лучше ATR) и акции."""
    from forexmodel.evaluation.experiments import metrics

    groups = {"металлы (серебро, золото)": ["silver", "gold"], "акции (LKOH, GAZP, SBER)": ["lkoh", "gazp", "sber"]}
    rows = []
    for code in H.STRATS:
        t = T[T["стратегия"] == code]
        parts = H.variants(t)
        st = S[S["стратегия"] == code]
        parts["стоп · модель"] = st[st["вариант"] == "стоп · модель"]
        parts["движок: прошлый ATR"] = st[st["вариант"] == "движок: прошлый ATR"]
        for gname, insts in groups.items():
            for name, x in parts.items():
                for half in (SEL, VAL):
                    m = metrics(x[(x["half"] == half) & (x["instrument"].isin(insts))], insts, period="всё")
                    rows.append({"стратегия": code, "рынки": gname, "вариант": name, "половина": half,
                                 "сделок": m.get("сделок"), "итог": round(m.get("итог", np.nan), 2),
                                 "PF": round(m.get("PF", np.nan), 2),
                                 "без_2_лучших": round(m.get("без_2_лучших", np.nan), 2)})
    return pd.DataFrame(rows)


def quality_table() -> pd.DataFrame:
    """Качество прогноза: средняя корреляция log прогноза с log факта по группам рынков."""
    q = pd.read_csv(DER / "quality.csv")
    q["рынки"] = np.where(q["инструмент"].isin(["серебро", "золото"]), "металлы", "акции")
    g = q.groupby(["горизонт", "половина", "рынки"])[["корр. log, модель", "корр. log, ATR"]].mean().round(2)
    return g.reset_index().pivot_table(index=["горизонт", "половина"], columns="рынки",
                                       values=["корр. log, модель", "корр. log, ATR"]).round(2).reset_index()


def doc(crit: pd.DataFrame, er: pd.DataFrame, gr: pd.DataFrame) -> Path:
    """Отчёт гипотезы: таблицы, графики и выводы простыми словами."""
    tab = pd.read_csv(OUT / "all_variants.csv")
    main_cols = ["стратегия", "вариант", "половина", "сделок", "итог", "PF", "без_2_лучших", "просадка", "t",
                 "лет_в_плюсе"]
    t_all = tab[main_cols].copy()
    for c in ("итог", "PF", "без_2_лучших", "просадка", "t"):
        t_all[c] = t_all[c].astype(float).round(2)
    qt = quality_table()
    qt.columns = [" ".join([str(x) for x in c if str(x) != ""]).strip() if isinstance(c, tuple) else c
                  for c in qt.columns]
    order = ["горизонт", "половина", "корр. log, модель металлы", "корр. log, ATR металлы",
             "корр. log, модель акции", "корр. log, ATR акции"]
    qt = qt[[c for c in order if c in qt.columns]]
    qt.columns = ["горизонт, ч", "половина", "модель, металлы", "ATR, металлы", "модель, акции", "ATR, акции"]
    for c in qt.columns[2:]:
        qt[c] = qt[c].map(lambda v: f"{v:.2f}")
    g = gr[gr["вариант"].isin(["исходная", "фильтр · модель", "фильтр · ATR", "размер · модель", "размер · ATR"])]
    gp = g.pivot_table(index=["рынки", "стратегия", "вариант"], columns="половина", values="без_2_лучших").round(2)
    gp = gp.reset_index()
    text = f"""# H104. Сочетание модели и стратегий: прогноз волатильности как фильтр, размер и стоп

Дата: 2026-11-28. План подтверждён автором 27.11 (банк гипотез). Скрипты: `scripts/h104_vol_rules.py`,
`scripts/h104_report.py`. Периоды — как в H96/H98: **выбор 2021–2023, проверка 2024–2026**.

{MARK[0]}
**Вывод: нет.** Ни одно из трёх правил на прогнозе модели не оказалось лучше и исходной стратегии, и того же
правила на обычном ATR сразу в обеих половинах — ни у одной из трёх стратегий (0 из 9 сочетаний «стратегия ×
правило», критерий требовал 2 из 3). Прогноз размаха колебаний сам по себе хороший, но для сделок S42/S46/S48
он не несёт ничего, чего не было бы в обычном ATR, а связь «ожидаемый размах → результат сделки» в двух
половинах истории **противоположная**: в 2021–2023 сделки лучше в тихое время, в 2024–2026 — в бурное.
Польза есть в одном: стоп по прогнозу заметно уменьшает просадку (S42 на проверке −10.4 → −6.8 % капитала,
S48 −8.4 → −5.1), но вместе с ней уменьшает и итог.
{MARK[1]}

## Что проверялось

Модель направление не угадывает, а размах колебаний предсказывает хорошо (`docs/results/model_review.md`).
До сих пор это проверяли только на сделках самой модели (M10–M12). Здесь — на действующих стратегиях набора
для запуска (S42, S46, S48; пять рынков: серебро, золото, LKOH, GAZP, SBER), тремя способами из плана:

| правило | что делает | чем сравниваем |
|---|---|---|
| фильтр | не входить, когда ожидаемый размах ниже медианы обучающего куска | то же на обычном ATR; исходная стратегия |
| размер | размер = медиана / ожидаемый размах, в пределах 0.5–2 (одинаковый риск на сделку, как в S44) | то же на обычном ATR; исходная стратегия |
| стоп | та же ширина стопа, но в «прогнозных ATR» вместо прошлого ATR | стоп по прошлому ATR = исходная стратегия |

**Критерий (из банка):** правило на прогнозе модели лучше исходной стратегии и того же правила на ATR — по
итогу без двух лучших сделок, в обеих половинах, минимум у двух стратегий из трёх.

## Как считали

1. **Модель волатильности** — та же постановка, что в конвейере (`forexmodel/models/volatility.py`): CatBoost
   на логарифм цели, цель — средний истинный размах следующих **96 часов** в % цены (медиана длины сделки
   S42/S46/S48 — 81–122 часа). Признаки — только прошлое: ATR 10/14/20/22/100, ходы в ATR, ADX, RSI,
   расстояния до уровней дня/20/55 дней в ATR, реализованный размах за 6/24/72 ч, час суток и день недели
   (часовые свечи с поправкой на дивиденды, `reports/night_search/feat`).
   Чтобы прогноз нигде не знал будущего: для половины «выбор 2021–2023» модель учится на 2015–2020, для
   половины «проверка 2024–2026» — на 2021–2023; последние 96 баров обучающего куска выбрасываются, их цель
   заглядывает за границу. Опора правил (медиана) тоже берётся только с обучающего куска.
2. **Сделки** — готовые сделки журнала экспериментов (S42, S46, S48), издержки и веса рынков по протоколу
   журнала. К каждой сделке прогноз и ATR приклеены на баре сигнала (вход = бар сигнала + 61 мин; бар найден
   один в один у 95–99 % сделок, остальные отброшены). Всего с прогнозом: S42 — 884 сделки, S46 — 213,
   S48 — 360.
3. **Правила «фильтр» и «размер»** считаются прямо на этих сделках (путь сделки от них не зависит).
   **Правило «стоп»** меняет путь, поэтому сделки пересчитаны часовым движком перебора
   (`scripts/strategy_search.py`) на тех же входах журнала. Сверка движка с журналом на прошлом ATR:
   S42 — итог 29.6 против 29.7 на выборе и 16.2 против 17.3 на проверке, S46 — 22.3 против 22.2,
   S48 — 8.1 против 7.8, то есть движок повторяет журнал.
   Размер в этом правиле считается по настоящему ATR, чтобы правило меняло только стоп.

## Качество прогноза

Корреляция логарифма прогноза с логарифмом факта (чем ближе к 1, тем лучше):

{md(qt)}

Модель лучше наивного ATR там, где много значит час суток, — на металлах с коротким горизонтом (8 часов:
0.78 против 0.13 на выборе). На горизонте сделки (96 часов) и на акциях её преимущество почти исчезает:
медленный уровень волатильности одинаково хорошо виден и обычному ATR. График `h104/quality.png`: по корзинам
прогноза настоящий размах растёт монотонно у обоих прогнозов.

## Правила на сделках

{md(t_all)}

Проверка критерия (итог без двух лучших сделок):

{md(crit)}

Графики: `h104/equity.png` — кривые капитала «стратегия × правило», `h104/years.png` — по годам,
`h104/deciles_trades.png` — результат сделки по корзинам ожидаемого размаха, `h104/trades.png` — сделки на
свечах по всем рынкам с двумя вариантами стопа.

## Отдельно металлы и акции (итог без двух лучших)

{md(gp)}

Разбивка не спасает: на металлах фильтр по прогнозу очень хорош на проверке (20.5 против 5.5 у исходной), но
на выборе хуже исходной; на акциях — наоборот.

## Где модель ошибается

Десятая корзина недооценки — сделки, где настоящий размах сильнее всего превысил прогноз:

{md(er)}

В этой корзине резкие ходы H94 (ход на 1.5 дневных ATR за час) случаются в 5–6 раз чаще, чем в остальных
(36–47 % сделок против 5–8 %), а результат сделок там **выше** среднего. То есть ошибки модели — это те самые
внезапные ходы из H94, которые заранее не видны (H94: ни в объёме, ни в ленте заранее ничего нет), и они
стратегиям скорее на пользу. График — `h104/errors.png`.

## Что это значит для нас

* Прогноз волатильности как фильтр входа, размер позиции и ширина стопа для S42/S46/S48 **не рекомендуется** —
  устойчивого преимущества над обычным ATR нет, а у фильтра знак эффекта меняется от половины к половине.
  Это согласуется с прошлым результатом S44 («размер по волатильности не помог») и M12 («размер по прогнозу
  модели хуже ATR»).
* Единственное, что держится по смыслу (но не по критерию): стоп в прогнозных ATR уменьшает просадку —
  на проверке S42 −10.4 → −6.8 % капитала (итог 16.2 → 14.2, годов в плюсе 2/3 → 3/3), S48 −8.4 → −5.1
  (итог −0.9 → +2.2). Если когда-нибудь понадобится «тише ехать», это рычаг; как способ заработать — нет.
* Решений по контуру не принимаем (ответ автора: «ничего не делай, сформируй рекомендации»).

**Зерно.** Ошибки прогноза волатильности — это резкие ходы H94: там, где настоящий размах сильнее всего
превысил прогноз, резкие ходы встречаются в 5–6 раз чаще обычного, и сделки стратегий в таких местах
зарабатывают больше среднего. Значит, искать надо не «как отфильтровать бурное время», а наоборот —
как не пропустить сделку перед резким ходом; и прогноз волатильности для этого бесполезен по построению.

## Про журнал экспериментов

Отдельной записи в `docs/experiments/catalog.yaml` по H104 нет намеренно: журнал считает все эксперименты на
одном протоколе (выбор до 2021 года, проверка с 2021-го), а прогноз модели здесь существует только с 2021 года
(на период выбора журнала модель учить не на чем — остаётся 2015–2016). Карточка с пустой половиной вводила бы
в заблуждение. Идея «размер по волатильности» в журнале уже есть в чистом виде — **S44** (размер по ATR,
вердикт «не помогло»); H104 добавляет к ней, что замена ATR на прогноз модели ничего не меняет.

## Как повторить

```
scripts/memrun.sh --cap=1400 -- .venv/bin/python scripts/h104_vol_rules.py vol       # модели волатильности
scripts/memrun.sh --cap=1400 -- .venv/bin/python scripts/h104_vol_rules.py rules     # фильтр и размер
scripts/memrun.sh --cap=1400 -- .venv/bin/python scripts/h104_vol_rules.py stops     # стоп (движок)
scripts/memrun.sh --cap=1400 -- .venv/bin/python scripts/h104_report.py              # таблицы, графики, отчёт
```

Данные: `data/derived/h104/vol_<рынок>_h<горизонт>.parquet` (прогнозы), `reports/h104/*.csv` (таблицы),
`docs/results/h104/*.png` (графики).
"""
    DOC.write_text(text, encoding="utf-8")
    return DOC


def main() -> int:
    import logging

    logging.disable(logging.WARNING)
    DOCDIR.mkdir(parents=True, exist_ok=True)
    T, S, ab, c = load()
    tab = tables(ab, c)
    tab.round(2).to_csv(OUT / "all_variants.csv", index=False)
    crit = criterion(ab, c)
    crit.to_csv(OUT / "criterion.csv", index=False)
    print(crit.to_string(index=False), flush=True)
    gr = by_group(T, S)
    gr.to_csv(OUT / "by_group.csv", index=False)
    er, p_er = errors(T)
    er.to_csv(OUT / "errors.csv", index=False)
    print(er.to_string(index=False), flush=True)
    for f in (chart_quality(), chart_deciles(T), chart_equity(T, S), chart_years(T, S), chart_trades(T), p_er):
        print(f, flush=True)
    print(doc(crit, er, gr), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
