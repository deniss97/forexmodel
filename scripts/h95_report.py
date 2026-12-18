"""H95: таблицы, графики и документ по сделкам на фигурах (считает scripts/h95_patterns.py).

Протокол из плана (ответ Тимура): вариант выхода и набор фигур выбираются на 2021–2023, проверяются на 2024–2026.
Метрики — единые, из forexmodel.evaluation.experiments (инструменты поровну).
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
import h95_patterns as hp  # noqa: E402

from forexmodel.evaluation.experiments import metrics, standardize  # noqa: E402

ROOT = hp.ROOT
DER, OUT, DOC = hp.DER, hp.OUT, hp.DOC
WF = ROOT / "reports" / "walk_forward"
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2, C3 = "#2a78d6", "#eb6834", "#9aa3ae"
PERIODS = {"выбор 2021–2023": hp.SEL, "проверка 2024–2026": hp.TEST}
KEYS = ("сделок", "итог", "PF", "без_2_лучших", "просадка", "t")
MARK = ("<!-- вывод -->", "<!-- /вывод -->")


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(f, path: Path) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    f.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURF)
    plt.close(f)
    print(f"  {path.relative_to(ROOT)}", flush=True)
    return path


# ─────────────────────────────── данные ───────────────────────────────

def load() -> pd.DataFrame:
    parts = []
    for inst in hp.INSTRUMENTS:
        f = DER / f"{inst}_trades.parquet"
        if f.exists():
            parts.append(pd.read_parquet(f))
    t = pd.concat(parts, ignore_index=True)
    t["год"] = t["open_dt"].dt.year
    return t


def std(x: pd.DataFrame) -> pd.DataFrame:
    """Сделки → стандартные колонки протокола (инструменты поровну, один прогон на инструмент)."""
    out = [standardize(g, inst, "h95") for inst, g in x.groupby("инструмент")]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def mt(x: pd.DataFrame, period: str, insts=None) -> dict:
    a, b = PERIODS[period]
    y = x[x["open_dt"] >= a] if a is not None else x
    y = y[y["open_dt"] < b] if b is not None else y
    if y.empty:
        return {"сделок": 0}
    s = std(y)
    return metrics(s, insts if insts is not None else sorted(s["instrument"].unique()), period="всё")


def table(x: pd.DataFrame, by: list[str], insts=None) -> pd.DataFrame:
    rows = []
    for key, g in x.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        for p in PERIODS:
            m = mt(g, p, insts)
            rows.append({**dict(zip(by, key)), "период": p, **{k: m.get(k, np.nan) for k in KEYS}})
    return pd.DataFrame(rows)


def md_table(d: pd.DataFrame, fl: dict | None = None) -> str:
    fl = fl or {"итог": 1, "PF": 2, "без_2_лучших": 1, "просадка": 1, "t": 2}
    d = d.copy()
    for c, n in fl.items():
        if c in d:
            d[c] = d[c].map(lambda v, n=n: "—" if pd.isna(v) else f"{v:.{n}f}")
    head = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns)
    body = "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False))
    return head + "\n" + body


# ─────────────────────────────── графики ───────────────────────────────

def bars_chart(d: pd.DataFrame, idx: str, val: str, title: str, path: Path, ylab: str, ref: float | None = 1.0) -> Path:
    p = d.pivot_table(index=idx, columns="период", values=val, sort=False)
    p = p.reindex(columns=[c for c in PERIODS if c in p.columns])
    f, ax = plt.subplots(figsize=(max(7, 0.9 * len(p) + 3), 4.0), facecolor=SURF)
    style(ax)
    w, pos = 0.38, np.arange(len(p))
    for k, (col, color) in enumerate(zip(p.columns, (C1, C2))):
        ax.bar(pos + (k - 0.5) * w, p[col].to_numpy(float), w, color=color, label=col)
    if ref is not None:
        ax.axhline(ref, color=INK2, lw=1.0, ls="--")
    ax.set_xticks(pos)
    ax.set_xticklabels(p.index, rotation=20, ha="right", color=INK2, fontsize=9)
    ax.set_ylabel(ylab, color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=12, loc="left", pad=12)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
    return save(f, path)


def equity(x: pd.DataFrame, s42: pd.DataFrame | None, title: str, path: Path) -> Path:
    f, ax = plt.subplots(figsize=(9, 3.8), facecolor=SURF)
    style(ax)
    for d, lab, color, lw in ((s42, "S42 (наша стратегия)", C3, 1.8), (x, "H95 — фигуры", C1, 2.2)):
        if d is None or d.empty:
            continue
        s = d.sort_values("close_dt")
        w = 1.0 / s["instrument"].nunique()
        ax.plot(s["close_dt"].to_numpy(), np.cumsum(s["profit_pct"].to_numpy(float) * w), color=color, lw=lw, label=lab)
    ax.axhline(0, color=INK2, lw=1.0)
    ax.set_ylabel("накопленный итог, % капитала", color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=12, loc="left", pad=12)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
    return save(f, path)


def by_year(x: pd.DataFrame, title: str, path: Path) -> Path:
    s = std(x)
    w = 1.0 / s["instrument"].nunique()
    g = s.assign(год=s["open_dt"].dt.year, wp=s["profit_pct"] * w).groupby("год")["wp"].sum()
    n = s.assign(год=s["open_dt"].dt.year).groupby("год").size()
    f, ax = plt.subplots(figsize=(8, 3.8), facecolor=SURF)
    style(ax)
    ax.bar(g.index, g.to_numpy(), color=[C1 if v > 0 else C2 for v in g], width=0.7)
    for yr, v in g.items():
        ax.annotate(f"{n[yr]}", (yr, v), textcoords="offset points", xytext=(0, 4 if v > 0 else -12),
                    ha="center", color=INK2, fontsize=8)
    ax.axhline(0, color=INK2, lw=1.0)
    ax.set_ylabel("итог года, % капитала", color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=12, loc="left", pad=12)
    return save(f, path)


def candles(ax, b: pd.DataFrame):
    up = b["close"] >= b["open"]
    x = np.arange(len(b))
    ax.vlines(x, b["low"], b["high"], color=np.where(up, C1, C2), lw=0.7)
    ax.bar(x, (b["close"] - b["open"]).abs().clip(lower=1e-9), bottom=b[["open", "close"]].min(axis=1),
           color=np.where(up, C1, C2), width=0.7, linewidth=0)


def trades_png(inst: str, x: pd.DataFrame, path: Path, n: int = 8) -> Path | None:
    """Сделки на часовых свечах: сама фигура (ломаная по её вершинам и впадинам), вход и выход."""
    q = x[x["инструмент"] == inst].sort_values("open_dt")
    if q.empty or not (DER / f"{inst}.parquet").exists():
        return None
    a = pd.read_parquet(DER / f"{inst}.parquet")
    b = hp.bars(inst)
    q = q.iloc[np.linspace(0, len(q) - 1, min(n, len(q))).astype(int)]
    rows = int(np.ceil(len(q) / 2))
    f, axes = plt.subplots(rows, 2, figsize=(12, 2.6 * rows), facecolor=SURF)
    for ax, tr in zip(np.atleast_1d(axes).ravel(), q.itertuples()):
        style(ax)
        cand = a[(a["name_ru"] == tr.фигура) & (a["status"] == "confirmed")]
        sig = np.maximum(cand["breakout_idx"], cand["known_at"])
        p = cand[sig == int(tr.signal_idx)]
        p = p.iloc[0] if len(p) else None
        i0 = int(p["start_idx"]) if p is not None else int(tr.signal_idx) - 60
        xe = int(np.searchsorted(b["time"].to_numpy(), np.datetime64(tr.close_dt)))
        lo, hi = max(0, i0 - 15), min(len(b) - 1, xe + 15)
        w = b.iloc[lo:hi + 1].reset_index(drop=True)
        candles(ax, w)
        if p is not None:
            pi = [int(v) - lo for v in str(p["pivot_idx"]).split(";") if v != ""]
            pp = [float(v) for v in str(p["pivot_price"]).split(";") if v != ""]
            ax.plot(pi, pp, color=INK, lw=1.4, marker="o", ms=3.5)
        ie, ix = int(tr.signal_idx) + 1 - lo, xe - lo
        ax.plot([ie], [tr.open_price], marker="^" if tr.side == "buy" else "v", color=INK, ms=9)
        ax.plot([ix], [tr.exit_price], marker="s", color=INK2, ms=7)
        ax.plot([ie, ix], [tr.open_price, tr.exit_price], color=INK2, lw=1.0, ls=":")
        ax.set_xticks([])
        ax.set_title(f"{tr.фигура}, {tr.open_dt:%d.%m.%Y}: {tr.profit_pct:+.1f}%", color=INK, fontsize=9, loc="left")
    for ax in np.atleast_1d(axes).ravel()[len(q):]:
        ax.set_visible(False)
    f.suptitle(f"{inst.upper()}: сделки по фигурам на часовых свечах (чёрная ломаная — сама фигура, ▲ вход, ■ выход)",
               color=INK, fontsize=12, x=0.01, ha="left")
    f.tight_layout(rect=(0, 0, 1, 0.97))
    return save(f, path)


# ─────────────────────────────── S42 для сравнения ───────────────────────────────

def s42_trades() -> pd.DataFrame | None:
    try:
        from experiments import load_catalog, load_trades
        _, exps = load_catalog()
        return load_trades(exps["S42"])
    except Exception as e:                                    # noqa: BLE001 — сравнение не критично для вывода
        print(f"  S42 не загрузился: {e}", flush=True)
        return None


def counts() -> pd.DataFrame:
    """Сколько фигур нашла разметка и сколько из них доходит до честного входа."""
    rows = []
    for inst in hp.INSTRUMENTS:
        f = DER / f"{inst}.parquet"
        if not f.exists():
            continue
        a = pd.read_parquet(f)
        c = a[(a["status"] == "confirmed") & (a["breakout_idx"] >= 0)]
        peek = c[(c["known_at"] >= 0) & (c["breakout_idx"] < c["known_at"])]
        pk = DER / f"{inst}_picks.parquet"
        h = pd.read_parquet(pk) if pk.exists() else hp.pick(a, "честно")
        rows.append(a.groupby("name_ru").size().rename("кандидатов")
                    .to_frame()
                    .join(c.groupby("name_ru").size().rename("с пробоем"))
                    .join(peek.groupby("name_ru").size().rename("пробой раньше known_at"))
                    .join(h.groupby("name_ru").size().rename("входов после dedup")))
    t = pd.concat(rows).groupby(level=0).sum().fillna(0).astype(int)
    t["заглядывание, %"] = (100 * t["пробой раньше known_at"] / t["с пробоем"].clip(lower=1)).round(0)
    return t.sort_values("входов после dedup", ascending=False).reset_index(names="фигура")


def cells(honest: pd.DataFrame) -> pd.DataFrame:
    """Все клетки «направление × выход × фигура» и то, какие из них формально проходят критерий плана
    (PF > 1.2 на проверке, PF > 1 на выборе, итог без двух лучших в плюсе, 30+ сделок на проверке)."""
    rows = []
    for (d, e, f), g in honest.groupby(["направление", "выход", "фигура"]):
        s, v = mt(g, "выбор 2021–2023"), mt(g, "проверка 2024–2026")
        rows.append({"направление": d, "выход": e, "фигура": f,
                     "сделок, выбор": s.get("сделок", 0), "PF, выбор": s.get("PF", np.nan),
                     "сделок, проверка": v.get("сделок", 0), "PF, проверка": v.get("PF", np.nan),
                     "итог, проверка": v.get("итог", np.nan), "без 2 лучших": v.get("без_2_лучших", np.nan),
                     "t, проверка": v.get("t", np.nan)})
    a = pd.DataFrame(rows)
    a["критерий"] = np.where((a["PF, проверка"] > 1.2) & (a["PF, выбор"] > 1) & (a["без 2 лучших"] > 0)
                             & (a["сделок, проверка"] >= 30), "прошла", "")
    return a.sort_values(["критерий", "PF, проверка"], ascending=[False, False])


def coincide(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """Доля сделок a, у которых в b есть сделка в ту же сторону на том же инструменте не дальше суток."""
    if a.empty or b.empty:
        return float("nan")
    hits, tot = 0, 0
    for (inst, side), g in a.groupby(["instrument", "side"]):
        y = np.sort(b[(b["instrument"] == inst) & (b["side"] == side)]["open_dt"].to_numpy())
        tot += len(g)
        if not len(y):
            continue
        x = g["open_dt"].to_numpy()
        j = np.clip(np.searchsorted(y, x), 1, len(y) - 1)
        hits += int((np.minimum(np.abs(x - y[j - 1]), np.abs(y[j] - x)) <= np.timedelta64(1, "D")).sum())
    return hits / max(tot, 1)


def report() -> int:
    t = load()
    print(f"сделок всего: {len(t)}, инструментов: {t['инструмент'].nunique()}", flush=True)
    cnt = counts()
    honest = t[t["вход"] == "честно"]

    # 1. выбор варианта выхода — на 2021–2023
    ex = table(honest, ["направление", "выход"])
    sel = ex[ex["период"] == "выбор 2021–2023"].set_index(["направление", "выход"])
    best = {d: sel.loc[d].sort_values("PF", ascending=False).index[0] for d in ("все", "только лонг")}
    print("лучший выход на выборе:", best, flush=True)

    # 2. по фигурам для выбранного варианта
    pat = {d: table(honest[(honest["направление"] == d) & (honest["выход"] == best[d])], ["фигура"]) for d in best}

    # 3. честный вход против заглядывания — для выбранного варианта «только лонг»
    peek = table(t[(t["направление"] == "только лонг") & (t["выход"] == best["только лонг"])], ["вход"])

    # 4. набор фигур, отобранный на выборе (PF > 1 и не меньше 20 сделок), — на проверке
    H74_BEST = ["Перевёрнутая Г-и-П", "Двойное дно", "Симметричный треугольник", "Восходящий треугольник",
                "Нисходящий треугольник"]
    chosen: dict[str, list[str]] = {}
    setres = []
    for d in best:
        s = pat[d][pat[d]["период"] == "выбор 2021–2023"]
        chosen[d] = sorted(s[(s["PF"] > 1) & (s["сделок"] >= 20)]["фигура"])
        for label, names in (("PF > 1 на выборе", chosen[d]), ("лучшие по H74", H74_BEST)):
            x = honest[(honest["направление"] == d) & (honest["выход"] == best[d]) & honest["фигура"].isin(names)]
            for p in PERIODS:
                m = mt(x, p)
                setres.append({"направление": d, "набор": label, "фигуры": ", ".join(names) or "пусто", "период": p,
                               **{k: m.get(k, np.nan) for k in KEYS}})
    setres = pd.DataFrame(setres)

    # 5. портфель: совпадение по времени с S42 и что даёт вместе
    main = honest[(honest["направление"] == "только лонг") & (honest["выход"] == best["только лонг"])]
    s42 = s42_trades()
    port = []
    if s42 is not None:
        a = hp.TEST[0]
        hs = std(main[main["open_dt"] >= a])
        bs = s42[s42["open_dt"] >= a]
        port.append({"что": "H95 — фигуры", **{k: metrics(hs, period="всё").get(k, np.nan) for k in KEYS}})
        port.append({"что": "S42", **{k: metrics(bs, period="всё").get(k, np.nan) for k in KEYS}})
        both = pd.concat([hs.assign(instrument="H95:" + hs["instrument"]), bs.assign(instrument="S42:" + bs["instrument"])],
                         ignore_index=True)
        port.append({"что": "вместе (поровну)", **{k: metrics(both, period="всё").get(k, np.nan) for k in KEYS}})
        print(f"совпадение входов H95 с S42 (те же сутки, та же сторона): {coincide(hs, bs):.1%}", flush=True)
    port = pd.DataFrame(port)
    insts = table(main, ["инструмент"]).sort_values(["инструмент", "период"])
    cl = cells(honest)
    print(f"клеток «фигура × направление × выход»: {len(cl)}, формально прошли критерий: {(cl['критерий'] == 'прошла').sum()}",
          flush=True)
    coin = coincide(std(main[main['open_dt'] >= hp.TEST[0]]), s42[s42['open_dt'] >= hp.TEST[0]]) if s42 is not None else np.nan

    # журнал экспериментов: сделки выбранного варианта (только лонг, честный вход) — чтобы их было видно на свечах
    WF.mkdir(parents=True, exist_ok=True)
    for inst, g in main.groupby("инструмент"):
        g.drop(columns=["инструмент", "вход", "направление", "выход", "год"]).to_csv(
            WF / f"{inst}_h95__fig_trades.csv", index=False)
    print("sources для catalog.yaml:\n" + "\n".join(f"      {i}: [{i}_h95__fig]" for i in sorted(main['инструмент'].unique())),
          flush=True)

    # ─────────────── графики ───────────────
    print("графики:", flush=True)
    bars_chart(ex[ex["направление"] == "только лонг"], "выход", "PF",
               "Только лонг: ни один из четырёх вариантов выхода не держит PF выше 1 на проверке",
               OUT / "exits_long.png", "PF")
    bars_chart(ex[ex["направление"] == "все"], "выход", "PF",
               "Все фигуры, вверх и вниз: PF ниже 1 в обоих периодах при любом выходе",
               OUT / "exits_all.png", "PF")
    bars_chart(pat["только лонг"], "фигура", "PF",
               f"Ни одна фигура по отдельности не повторяет выбор на проверке (только лонг, выход «{best['только лонг'][1]}»)",
               OUT / "patterns_long.png", "PF")
    equity(std(main[main["open_dt"] >= hp.TEST[0]]),
           s42[s42["open_dt"] >= hp.TEST[0]] if s42 is not None else None,
           "На проверке 2024–2026 фигуры теряют капитал, S42 за тот же срок его прибавляет", OUT / "equity_test.png")
    by_year(main, "По годам устойчивости нет: плюс только в отдельные годы (число над столбцом — сделок)", OUT / "years.png")
    for inst in ("sber", "lkoh", "silvfut"):
        trades_png(inst, main, OUT / f"trades_{inst}.png")

    # ─────────────── документ ───────────────
    OUT.mkdir(parents=True, exist_ok=True)
    cnt.to_csv(OUT / "counts.csv", index=False)
    ex.to_csv(OUT / "exits.csv", index=False)
    pd.concat([v.assign(направление=k) for k, v in pat.items()]).to_csv(OUT / "patterns.csv", index=False)
    peek.to_csv(OUT / "peek.csv", index=False)
    setres.to_csv(OUT / "sets.csv", index=False)
    port.to_csv(OUT / "portfolio.csv", index=False)
    insts.to_csv(OUT / "instruments.csv", index=False)
    cl.to_csv(OUT / "cells.csv", index=False)
    txt = [f"совпадение с S42: {coin:.1%}", f"лучший выход: {best}"]
    (OUT / "summary.txt").write_text("\n".join(txt), encoding="utf-8")
    blocks = []
    for name, d in (("counts", cnt), ("exits", ex), ("patterns_long", pat["только лонг"]), ("patterns_all", pat["все"]),
                    ("peek", peek), ("sets", setres), ("portfolio", port), ("instruments", insts),
                    ("cells", cl[cl["критерий"] == "прошла"])):
        print(f"\n=== {name}\n{d.to_string(index=False)}", flush=True)
        blocks.append(f"### {name}\n\n{md_table(d)}\n")
    (OUT / "tables.md").write_text("\n".join(blocks), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(report())
