"""H103 «Зоны без объёма: цена проходит их быстро» — отчёт, таблицы и графики по расчёту scripts/h103_voids.py.

Выход: docs/results/h103_voids.md, docs/results/h103/*.png, reports/h103/*.csv.

    python scripts/h103_report.py                 # всё
    python scripts/h103_report.py --no-cases      # без примеров отрезков (не читать минутки)
"""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
import h103_voids as V  # noqa: E402
from h96_report import C1, C2, C3, GRID, INK, INK2, SURF, candles, md, style  # noqa: E402

DER = V.DER
OUT = ROOT / "docs" / "results" / "h103"
REP = ROOT / "reports" / "h103"
DOC = ROOT / "docs" / "results" / "h103_voids.md"
TK = V.TICKERS
SEL, CHK = ("2016-01-01", "2021-01-01"), ("2021-01-01", "2027-01-01")
HALVES = ("2016–2020", "2021–2026")
MAIN_WIN = 20
PLAN_STOP = "край"              # буквально по плану
CASES = {"LKOH": 2, "SBER": 2, "TATN": 2}


# ---------------------------------------------------------------- данные и метрики

def load(kind: str) -> pd.DataFrame:
    parts = [pd.read_parquet(DER / f"{t}_{kind}.parquet") for t in TK if (DER / f"{t}_{kind}.parquet").exists()]
    d = pd.concat(parts, ignore_index=True)
    for col in ("t", "day", "open_dt"):                      # 2015 год — только разгон профиля, в счёт не идёт
        if col in d:
            d = d[d[col] >= np.datetime64(SEL[0])].reset_index(drop=True)
    if "t" in d:
        d["half"] = np.where(d["t"] < np.datetime64(SEL[1]), *HALVES)
    if "open_dt" in d:
        d["period"] = np.where(d["open_dt"] < np.datetime64(SEL[1]), "выбор", "проверка")
        d["year"] = pd.DatetimeIndex(d["open_dt"]).year
    return d


def pf(s: pd.Series | np.ndarray) -> float:
    s = np.asarray(s, float)
    g, l = s[s > 0].sum(), -s[s < 0].sum()
    return float(g / l) if l > 0 else np.inf


def box(x: pd.DataFrame) -> dict:
    p = x["profit_pct"].to_numpy(float)
    if not len(p):
        return {"сделок": 0}
    top2 = np.sort(p)[-2:].sum() if len(p) > 2 else 0.0
    return {"сделок": len(p), "итог %": round(p.sum(), 1), "PF": round(pf(p), 2),
            "без 2 лучших %": round(p.sum() - top2, 1), "выигрышей %": round((p > 0).mean() * 100),
            "ожидание %": round(p.mean(), 3), "медиана минут": int(np.median(x["mins_held"]))}


def ratio_table(x: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Медиана «минут на 0.1% цены» для пустых и плотных зон и отношение (во сколько раз пустые быстрее)."""
    p = x.pivot_table(index=by, columns="kind", values="per_lvl", aggfunc="median", observed=True)
    p["во сколько раз быстрее"] = (p["dense"] / p["empty"]).round(2)
    p["проходов пустых"] = x[x["kind"] == "empty"].groupby(by, observed=True).size()
    p["проходов плотных"] = x[x["kind"] == "dense"].groupby(by, observed=True).size()
    return p.rename(columns={"empty": "пустая", "dense": "плотная"}).round(2)


# ---------------------------------------------------------------- графики

def fig(w: float, h: float, n: int = 1, m: int = 1):
    f, ax = plt.subplots(n, m, figsize=(w, h), facecolor=SURF)
    for a in (np.atleast_1d(ax).ravel() if n * m > 1 else [ax]):
        style(a)
    return f, ax


def save(f, name: str, title: str) -> Path:
    f.suptitle(title, color=INK, fontsize=12, y=0.99)
    f.tight_layout(rect=(0, 0, 1, 0.95))
    p = OUT / name
    f.savefig(p, dpi=130, facecolor=SURF)
    plt.close(f)
    return p


def chart_speed(cr: pd.DataFrame) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
    x = cr[cr["done"]]
    by_win = ratio_table(x, ["win"])
    by_half = ratio_table(x, ["win", "half"])
    share = cr.groupby(["half", "kind"])["done"].mean().unstack() * 100
    f, ax = fig(13.5, 4.2, 1, 3)
    a = ax[0]
    w = np.arange(len(V.WINDOWS))
    a.bar(w - 0.2, by_win["пустая"], 0.38, color=C1, label="пустая зона")
    a.bar(w + 0.2, by_win["плотная"], 0.38, color=C2, label="плотная зона")
    top = float(by_win[["пустая", "плотная"]].to_numpy().max())
    for i, (_, r) in enumerate(by_win.iterrows()):
        a.text(i, max(r["пустая"], r["плотная"]) + 0.15 * top, f"×{r['во сколько раз быстрее']:.2f}",
               ha="center", color=INK, fontsize=9)
    a.set_ylim(0, top * 1.45)
    a.set_xticks(w, [f"{v} дн." for v in V.WINDOWS])
    a.set_xlabel("окно профиля")
    a.set_ylabel("минут на 0.1% цены (медиана)")
    a.set_title("Сколько минут уходит на проход зоны", color=INK2, fontsize=10)
    a.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower center", ncol=2)

    a = ax[1]
    for k, (h, c) in enumerate(zip(HALVES, (C1, C2))):
        v = [by_half.loc[(wn, h), "во сколько раз быстрее"] if (wn, h) in by_half.index else np.nan
             for wn in V.WINDOWS]
        a.bar(w + (k - 0.5) * 0.38, v, 0.36, color=c, label=h)
    a.axhline(1.5, color=INK, lw=1.2, ls="--")
    a.text(-0.45, 1.56, "порог плана ×1.5", ha="left", color=INK2, fontsize=9)
    a.set_ylim(0, float(np.nanmax(by_half["во сколько раз быстрее"])) * 1.3)
    a.set_xticks(w, [f"{v} дн." for v in V.WINDOWS])
    a.set_xlabel("окно профиля")
    a.set_ylabel("во сколько раз пустая быстрее")
    a.set_title("Держится ли в обеих половинах истории", color=INK2, fontsize=10)
    a.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper right", ncol=2)

    a = ax[2]
    hw = np.arange(len(HALVES))
    a.bar(hw - 0.2, share["empty"], 0.38, color=C1, label="пустая зона")
    a.bar(hw + 0.2, share["dense"], 0.38, color=C2, label="плотная зона")
    a.set_xticks(hw, list(HALVES))
    a.set_ylim(0, float(share.to_numpy().max()) * 1.45)
    a.set_ylabel("% эпизодов")
    a.set_title("Как часто цена вообще проходит зону насквозь", color=INK2, fontsize=10)
    a.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper center", ncol=2)
    r = by_half["во сколько раз быстрее"]
    p = save(f, "speed.png", f"Пустые зоны проходятся в {r.min():.1f}–{r.max():.1f} раза быстрее плотных, "
                             f"но насквозь цена проходит зону лишь в {share['empty'].mean():.0f}% случаев")
    return p, by_win, by_half


def chart_deciles(lm: pd.DataFrame) -> tuple[Path, pd.DataFrame]:
    lm = lm.copy()
    lm["dec"] = lm.groupby("tk")["rel"].transform(lambda s: pd.qcut(s, 10, labels=False, duplicates="drop"))
    lm["half"] = np.where(lm["year"] < 2021, *HALVES)
    ctl = lm[(lm["dist_atr"].abs() >= 0.25) & (lm["dist_atr"].abs() <= 1.0)]
    tab = lm.pivot_table(index="dec", columns="half", values="mins", aggfunc="median")
    tab.columns = [f"минут, {c}" for c in tab.columns]
    tab["объём уровня / медиана профиля"] = lm.groupby("dec")["rel"].median().round(2)
    tab["уровней"] = lm.groupby("dec").size()
    f, ax = fig(13.0, 4.2, 1, 2)
    for a, src, ttl in ((ax[0], lm, "все посещённые уровни"),
                        (ax[1], ctl, "только уровни в 0.25–1 ATR от цены (контроль на близость)")):
        g = src.pivot_table(index="dec", columns="half", values="mins", aggfunc="median")
        x = np.arange(len(g))
        for k, (h, c) in enumerate(zip(HALVES, (C1, C2))):
            if h in g:
                a.bar(x + (k - 0.5) * 0.38, g[h], 0.36, color=c, label=h)
        a.set_xticks(x, [str(i + 1) for i in x])
        a.set_xlabel("корзина объёма уровня в профиле (1 — меньше всего объёма)")
        a.set_ylabel("минут на уровне за день (медиана)")
        a.set_title(ttl, color=INK2, fontsize=10)
        a.legend(frameon=False, fontsize=9, labelcolor=INK2)
    p = save(f, "deciles.png", "Чем больше объёма стояло на уровне, тем дольше цена там задерживается, "
                               "но разница между краями всего ×1.2–1.4")
    return p, tab.round(2)


def chart_years(t: pd.DataFrame, key: dict, nm: str) -> tuple[Path, pd.DataFrame]:
    x = t[(t["win"] == key["win"]) & (t["stop_mode"] == key["stop_mode"])]
    by_year = x.groupby("year")["profit_pct"].sum()
    inst = pd.DataFrame({p: x[x["period"] == p].groupby("instrument")["profit_pct"].sum() for p in ("выбор", "проверка")})
    inst["PF выбор"] = x[x["period"] == "выбор"].groupby("instrument")["profit_pct"].apply(pf)
    inst["PF проверка"] = x[x["period"] == "проверка"].groupby("instrument")["profit_pct"].apply(pf)
    f, ax = fig(11.5, 4.2, 1, 2)
    a = ax[0]
    a.bar(by_year.index, by_year.to_numpy(), color=np.where(by_year.to_numpy() >= 0, C1, C2))
    a.axhline(0, color=INK2, lw=0.8)
    a.axvline(2020.5, color=INK, lw=1.0, ls="--")
    a.text(2020.6, by_year.max(), "проверка →", color=INK2, fontsize=9)
    a.set_ylabel("итог за год, %")
    a.set_title("Итог по годам", color=INK2, fontsize=10)
    a = ax[1]
    y = np.arange(len(inst))
    a.barh(y - 0.2, inst["выбор"], 0.38, color=C1, label="выбор 2016–2020")
    a.barh(y + 0.2, inst["проверка"], 0.38, color=C2, label="проверка 2021–2026")
    a.axvline(0, color=INK2, lw=0.8)
    a.set_yticks(y, list(inst.index))
    a.set_xlabel("итог, %")
    a.set_title("Итог по бумагам", color=INK2, fontsize=10)
    a.legend(frameon=False, fontsize=9, labelcolor=INK2)
    a.grid(axis="x", color=GRID, lw=0.7)
    neg = int((inst["проверка"] < 0).sum())
    p = save(f, "years.png", f"{nm}: в минусе {neg} бумаг из {len(inst)} на проверке и "
                             f"{int((inst['выбор'] < 0).sum())} из {len(inst)} на выборе")
    return p, inst.round(2)


def random_grid(t: pd.DataFrame, r: pd.DataFrame) -> pd.DataFrame:
    """Правило против случайных входов во всех сочетаниях «окно × стоп», по периодам."""
    rows = []
    for (w, sm, per), rr in r.groupby(["win", "stop_mode", "period"]):
        tot = rr.groupby(["tk", rr.groupby("tk").cumcount()])["total"].sum().groupby(level=1).sum()
        v = t[(t["win"] == w) & (t["stop_mode"] == sm) & (t["period"] == per)]["profit_pct"].sum()
        rows.append({"окно": w, "стоп": sm, "период": per, "правило %": round(v, 1),
                     "случайно медиана %": round(float(tot.median()), 1),
                     "лучше случайных, %": round(float((tot < v).mean() * 100))})
    return pd.DataFrame(rows).pivot(index=["окно", "стоп"], columns="период",
                                    values=["правило %", "случайно медиана %", "лучше случайных, %"])


def chart_random(t: pd.DataFrame, r: pd.DataFrame, key: dict, nm: str) -> tuple[Path, pd.DataFrame]:
    rows = []
    f, ax = fig(10.5, 4.0, 1, 2)
    for a, per in zip(ax, ("выбор", "проверка")):
        rr = r[(r["win"] == key["win"]) & (r["stop_mode"] == key["stop_mode"]) & (r["period"] == per)]
        real = t[(t["win"] == key["win"]) & (t["stop_mode"] == key["stop_mode"]) & (t["period"] == per)]
        tot = rr.groupby(["tk", rr.groupby(["tk", "period"]).cumcount()])["total"].sum().groupby(level=1).sum()
        a.hist(tot, bins=30, color=C3, edgecolor=SURF)
        v = real["profit_pct"].sum()
        a.axvline(v, color=C2, lw=2.0)
        worse = float((tot < v).mean() * 100)
        a.text(v, a.get_ylim()[1] * 0.92, f"  правило {v:.1f}%", color=C2, fontsize=9)
        a.set_xlabel("итог набора, %")
        a.set_ylabel("наборов")
        a.set_title(f"{per}: правило лучше {worse:.0f}% случайных наборов", color=INK2, fontsize=10)
        rows.append({"период": per, "правило %": round(v, 1), "случайно медиана %": round(float(tot.median()), 1),
                     "лучше случайных, %": round(worse)})
    tb = pd.DataFrame(rows)
    p = save(f, "random.png", f"{nm} против случайных входов такой же длительности "
                              f"(итог лучше {tb['лучше случайных, %'].min()}–{tb['лучше случайных, %'].max()}% наборов)")
    return p, tb


# ---------------------------------------------------------------- примеры на свечах

def day_table(tk: str) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Часовые свечи (как в H98/H99), торговые дни, ATR(14) и закрытие прошлого дня — вместо минуток: памяти мало."""
    hb = pd.read_parquet(ROOT / "data" / "derived" / "hourly" / f"{tk}.parquet").sort_index()
    hb = hb[hb.index >= V.START]
    g = hb.resample("1D").agg(h=("high", "max"), l=("low", "min"), c=("close", "last")).dropna()
    pc = g["c"].shift()
    tr = pd.concat([g["h"] - g["l"], (g["h"] - pc).abs(), (g["l"] - pc).abs()], axis=1).max(axis=1)
    tab = pd.DataFrame({"atr": tr.rolling(14).mean().shift(), "prev_close": pc}, index=g.index)
    return hb, g.index.to_numpy(), tab


def prof_vec(pg: pd.DataFrame, udays: np.ndarray, k: int, win: int, prev_close: float) -> tuple[np.ndarray, int]:
    """Профиль прошлых `win` закрытых дней в полосе ±SPAN уровней вокруг цены."""
    x = pg[(pg["day"] >= udays[k - win]) & (pg["day"] <= udays[k - 1])]
    b_lo = int(np.floor(np.log(prev_close) / V.STEP)) - V.SPAN
    arr = np.zeros(2 * V.SPAN + 1)
    b = x["b"].to_numpy(np.int64) - b_lo
    m = (b >= 0) & (b < len(arr))
    np.add.at(arr, b[m], x["vol"].to_numpy(float)[m])
    return arr, b_lo


def panels_for(tk: str, trades: pd.DataFrame, cases: pd.DataFrame, n_cases: int) -> list[dict]:
    """Куски свечей с зонами: самая свежая сделка бумаги и примеры эпизодов (быстрый проход / возврат)."""
    hb, udays, tab = day_table(tk)
    pg = pd.read_parquet(V.LVL / f"{tk}.parquet", columns=["hour", "b", "vol"])
    pg["day"] = pd.to_datetime(pg["hour"]).dt.normalize()
    pg = pg[pg["day"] >= pd.Timestamp(V.START)][["day", "b", "vol"]]
    out = []
    want = []
    tr = trades[trades["instrument"] == tk]
    if not tr.empty:
        r = tr.sort_values("open_dt").iloc[-1]
        want.append(("trade", pd.Timestamp(r["open_dt"]), r))
    cs = cases[cases["tk"] == tk]
    fast = cs[cs["done"]].sort_values("per_lvl").head(max(n_cases - 1, 0))
    back = cs[~cs["done"]].sort_values("mins", ascending=False).head(1)
    for _, r in pd.concat([fast, back]).iterrows():
        want.append(("case", pd.Timestamp(r["t"]), r))
    atr_a, pcl_a = tab["atr"].to_numpy(), tab["prev_close"].to_numpy()
    for kind, ts, r in want:
        k = int(np.searchsorted(udays, np.datetime64(ts.normalize())))
        k = min(max(k, MAIN_WIN), len(udays) - 1)
        if not np.isfinite(pcl_a[k]):
            continue
        arr, b_lo = prof_vec(pg, udays, k, MAIN_WIN, float(pcl_a[k]))
        z = V.zones_from_profile(arr, b_lo, float(pcl_a[k]), float(atr_a[k]))
        if z is None:
            continue
        lo = udays[max(k - 4, 0)]
        hi = udays[min(k + 6, len(udays) - 1)] + np.timedelta64(23, "h")
        if kind == "trade":                                   # окно должно захватывать и выход из сделки
            hi = max(hi, np.datetime64(pd.Timestamp(r["close_dt"]).normalize()) + np.timedelta64(47, "h"))
        b = hb.loc[lo:hi].rename(columns=str.lower)
        if len(b) < 10:
            continue
        out.append({"tk": tk, "kind": kind, "t": ts, "bars": b, "z": z, "row": r})
    del hb, pg
    gc.collect()
    return out


def chart_cases(panels: list[dict], name: str, title: str) -> Path:
    cols = min(3, len(panels))
    rows = int(np.ceil(len(panels) / cols))
    f = plt.figure(figsize=(5.2 * cols, 3.6 * rows), facecolor=SURF)
    gs = f.add_gridspec(rows, cols * 2, width_ratios=[4, 1] * cols, wspace=0.05, hspace=0.45)
    for n, pn in enumerate(panels):
        a = f.add_subplot(gs[n // cols, (n % cols) * 2])
        ap = f.add_subplot(gs[n // cols, (n % cols) * 2 + 1], sharey=a)
        style(a)
        style(ap)
        b, z = pn["bars"], pn["z"]
        candles(a, b)
        for blo, bhi in z["empty"]:
            a.axhspan(V.price_of(blo), V.price_of(bhi + 1), color=C1, alpha=0.16, lw=0)
        for blo, bhi in z["dense"]:
            a.axhspan(V.price_of(blo), V.price_of(bhi + 1), color=C2, alpha=0.18, lw=0)
        j = int(b.index.searchsorted(pn["t"]))
        a.axvline(min(j, len(b) - 1), color=INK, lw=1.0, ls="--")
        if pn["kind"] == "trade":
            r = pn["row"]
            je = int(b.index.searchsorted(pd.Timestamp(r["close_dt"])))
            a.plot([min(j, len(b) - 1)], [r["open_price"]], marker="^" if r["side"] > 0 else "v", color=INK,
                   ms=8, zorder=5)
            a.plot([min(je, len(b) - 1)], [r["exit_price"]], marker="o", color=C2, ms=7, zorder=5)
            ttl = (f"{pn['tk']}: сделка {pd.Timestamp(r['open_dt']):%d.%m.%Y %H:%M}, "
                   f"{'лонг' if r['side'] > 0 else 'шорт'}, {r['exit_reason']}, {r['profit_pct']:+.2f}%")
        else:
            r = pn["row"]
            ttl = (f"{pn['tk']}: вход в пустую зону {pd.Timestamp(r['t']):%d.%m.%Y %H:%M}, "
                   + (f"проход за {int(r['mins'])} мин" if r["done"] else f"возврат, {int(r['mins'])} мин в зоне"))
        a.set_title(ttl, color=INK2, fontsize=8, loc="left")
        step = max(len(b) // 5, 1)
        a.set_xticks(np.arange(0, len(b), step), [f"{t:%d.%m}" for t in b.index[::step]], fontsize=8)
        pr = z["prof"]
        y = V.price_of(np.arange(z["base"], z["base"] + len(pr)))
        ap.barh(y, pr / max(pr.max(), 1e-9), height=np.diff(np.r_[y, y[-1] * 1.001]), color=C3, lw=0)
        ap.axvline(V.EMPTY_K * z["med"] / max(pr.max(), 1e-9), color=C1, lw=1.0)
        ap.axvline(z["q80"] / max(pr.max(), 1e-9), color=C2, lw=1.0)
        ap.set_xticks([])
        ap.tick_params(labelleft=False)
        ap.set_xlabel("профиль", color=INK2, fontsize=8)
        a.set_ylim(min(b["low"].min(), y.min()) * 0.995, max(b["high"].max(), y.max()) * 1.005)
    f.suptitle(title, color=INK, fontsize=12, y=0.995)
    f.tight_layout(rect=(0, 0, 1, 0.96))
    p = OUT / name
    f.savefig(p, dpi=130, facecolor=SURF)
    plt.close(f)
    return p


# ---------------------------------------------------------------- отчёт

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-cases", action="store_true", help="без примеров на свечах (не читать минутки)")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)

    cr, zn, t, rnd, lm = (load(k) for k in ("cross", "zones", "trades", "random", "levels"))
    cov = pd.DataFrame([{"бумага": tk, "эпизодов": int((cr["tk"] == tk).sum()),
                         "дней с зонами": int(zn[(zn["tk"] == tk) & (zn["win"] == MAIN_WIN)].shape[0]),
                         "с": str(zn[zn["tk"] == tk]["day"].min())[:10],
                         "по": str(zn[zn["tk"] == tk]["day"].max())[:10]} for tk in TK])
    zones = (zn.groupby("win")[["empty", "dense", "empty_all", "dense_all", "minw", "levels"]].mean()
             .rename(columns={"empty": "пустых зон в день", "dense": "плотных зон в день",
                              "empty_all": "пустых участков всего", "dense_all": "плотных участков всего",
                              "minw": "мин. ширина, уровней", "levels": "уровней в профиле"}).round(2))

    p_speed, by_win, by_half = chart_speed(cr)
    x = cr[cr["done"]]
    by_tk = ratio_table(x[x["win"] == MAIN_WIN], ["tk"])
    xx = x[x["win"] == MAIN_WIN].copy()
    xx["db"] = pd.cut(xx["dist_atr"].abs(), [0, 0.25, 0.5, 1.0, 2.0, 99],
                      labels=["до 0.25 ATR", "0.25–0.5", "0.5–1", "1–2", "больше 2"])
    xx["wb"] = pd.cut(xx["w"], [0, 7, 9, 12, 99], labels=["до 7 уровней", "8–9", "10–12", "13 и больше"])
    by_dist, by_w = ratio_table(xx, ["db"]), ratio_table(xx, ["wb"])
    share = (cr.groupby(["half", "kind"])["done"].mean().unstack() * 100).round(2)
    share.columns = ["плотная %", "пустая %"] if list(share.columns) == ["dense", "empty"] else share.columns
    share.index.name = "половина"
    p_dec, dec = chart_deciles(lm)
    del lm, zn                                   # таблицы по уровням большие, дальше нужны только сделки
    gc.collect()

    grid = (t.groupby(["win", "stop_mode", "period"]).apply(lambda z: pd.Series(box(z)), include_groups=False)
            .unstack("period").round(2))
    longs = (t[t["side"] > 0].groupby(["win", "stop_mode", "period"])
             .apply(lambda z: pd.Series(box(z)), include_groups=False).unstack("period").round(2))
    ok_rows = []
    for (w, sm), z in t.groupby(["win", "stop_mode"]):
        n_ok = 0
        for _, y in z.groupby("instrument"):
            s_, c_ = y[y["period"] == "выбор"]["profit_pct"], y[y["period"] == "проверка"]["profit_pct"]
            if len(s_) >= 5 and len(c_) >= 5 and pf(s_) > 1 and pf(c_) > 1:
                n_ok += 1
        ok_rows.append({"окно": w, "стоп": sm, "бумаг с PF>1 в оба периода": n_ok})
    ok = pd.DataFrame(ok_rows).pivot(index="окно", columns="стоп", values="бумаг с PF>1 в оба периода")

    # лучший вариант по периоду выбора (PF), и отдельно буквальный вариант плана
    sel = t[t["period"] == "выбор"].groupby(["win", "stop_mode"])["profit_pct"].apply(pf)
    best = sel.idxmax()
    key = {"win": int(best[0]), "stop_mode": best[1]}
    nm = f"окно {key['win']} дн., стоп «{key['stop_mode']}»"
    plan_key = {"win": MAIN_WIN, "stop_mode": PLAN_STOP}
    p_years, inst = chart_years(t, key, nm)
    p_rnd, rnd_tab = chart_random(t, rnd, key, nm)
    rnd_all = random_grid(t, rnd)
    worse = {p: int((rnd_all[("лучше случайных, %", p)] < 50).sum()) for p in ("выбор", "проверка")}

    pics = [p_speed, p_dec, p_years, p_rnd]
    if not a.no_cases:
        panels = []
        trades_main = t[(t["win"] == key["win"]) & (t["stop_mode"] == key["stop_mode"])]
        cases_src = cr[(cr["win"] == MAIN_WIN) & (cr["kind"] == "empty")]
        for tk, k in CASES.items():
            panels += panels_for(tk, trades_main, cases_src, k)
        if panels:
            pics.append(chart_cases(panels, "cases.png",
                                    "Пустые зоны (синим) и плотные (оранжевым) по профилю прошлых 20 дней: "
                                    "быстрый проход, возврат и сделка правила"))
        rest = [tk for tk in TK if tk not in CASES]
        panels2 = []
        for tk in rest:
            panels2 += panels_for(tk, trades_main, cases_src.iloc[:0], 0)
        if panels2:
            pics.append(chart_cases(panels2, "trades.png",
                                    f"Сделки правила на остальных бумагах ({nm}): вход у края пустой зоны, "
                                    "цель — ближняя граница плотной"))

    for n, dd in (("random_grid", rnd_all), ("coverage", cov), ("zones", zones), ("speed_win", by_win), ("speed_half", by_half),
                  ("speed_tk", by_tk), ("speed_dist", by_dist), ("speed_width", by_w), ("deciles", dec),
                  ("grid", grid), ("longs", longs), ("instruments", inst), ("random", rnd_tab)):
        dd.to_csv(REP / f"{n}.csv")

    r = by_half["во сколько раз быстрее"]
    g_best = grid.loc[(key["win"], key["stop_mode"])]
    g_plan = grid.loc[(plan_key["win"], plan_key["stop_mode"])]
    head = (f"# H103 — зоны без объёма: цена проходит их быстро\n\n"
            f"Идея Тимура (созвон 23.11), план подтверждён 27.11. Расчёт — `scripts/h103_voids.py`, "
            f"отчёт — `scripts/h103_report.py`. Данные: минутки {len(TK)} бумаг "
            f"({', '.join(TK)}), {cov['с'].min()} — {cov['по'].max()}; профиль объёма по уровням цены из минуток "
            f"(шаг 0.1%, `data/derived/h40_levels_min`).\n\n"
            f"<!-- вывод -->\n**Итог: не подтвердилась — верна только первая половина утверждения.**\n\n"
            f"* Скорость — да. Если цена действительно проходит зону насквозь, пустую она проходит в "
            f"{r.min():.2f}–{r.max():.2f} раза быстрее плотной (медиана минут на 0.1% цены), и это держится в обеих "
            f"половинах истории на окнах профиля 10, 20 и 60 дней и на всех {len(TK)} бумагах "
            f"({by_tk['во сколько раз быстрее'].min():.2f}–{by_tk['во сколько раз быстрее'].max():.2f} при окне 20). "
            f"Порог плана ×1.5 пройден везде, кроме окна 5 дней в первой половине ("
            f"{by_half.loc[(5, HALVES[0]), 'во сколько раз быстрее']:.2f}).\n"
            f"* Но проход насквозь — редкость: цена уходит обратно той же стороной в "
            f"{100 - share['пустая %'].mean():.0f}% входов в пустую зону, и у плотных зон доля проходов почти такая "
            f"же ({share['плотная %'].mean():.1f}% против {share['пустая %'].mean():.1f}%).\n"
            f"* Деньги — нет. Ни одно из {len(grid)} сочетаний (4 окна профиля × 5 видов стопа) не даёт PF > 1 ни на "
            f"выборе, ни на проверке; лучший по выбору — {nm}: PF {g_best[('PF', 'выбор')]:.2f} и "
            f"{g_best[('PF', 'проверка')]:.2f}. Бумаг с PF > 1 в оба периода — максимум {int(ok.max().max())} из "
            f"{len(TK)} при нужных 4. Буквальный стоп плана («обратно за край зоны») стоит в 0.03% от входа и "
            f"выбивает 95–99% сделок: PF {g_plan[('PF', 'выбор')]:.2f} и {g_plan[('PF', 'проверка')]:.2f}.\n"
            f"* Правило **хуже** случайных входов такой же длительности в {worse['выбор']} сочетаниях из "
            f"{len(rnd_all)} на выборе и в {worse['проверка']} из {len(rnd_all)} на проверке.\n"
            f"<!-- /вывод -->\n")
    secs = [
        ("## Что считали", "Зоны строятся на каждый торговый день только по закрытым прошлым дням: профиль объёма за "
         "прошлые 5 / 10 / 20 / 60 дней (ответ автора) в полосе ±10% от закрытия прошлого дня, обрезанный по "
         "пройденным ценам. «Пустая» зона — подряд идущие уровни с объёмом ниже 20% медианного по профилю, "
         "«плотная» — выше 80-го процентиля; в зачёт идут зоны шириной не меньше 0.3 дневного ATR.\n\n"
         "Скорость: эпизод — цена (закрытие минуты) вошла в зону снаружи; дальше первая минута за краем зоны. "
         "Проход — выход с противоположной стороны. Время считается в торговых минутах (ночи и выходные не входят) и "
         "делится на ширину зоны в уровнях — получаются «минуты на 0.1% цены», так зоны разной толщины сравнимы.\n\n"
         "Сделки: вход — цена вошла в пустую зону, по открытию следующей минуты в сторону входа; цель — ближняя "
         "граница следующей плотной зоны; стоп — пять вариантов, первый буквально по плану; предел 10 торговых дней; "
         "издержки 0.2% за круг и 0.05% за ночь в шорте. Выбор 2016–2020, проверка 2021–2026."),
        ("### Покрытие", md(cov)),
        ("### Сколько зон получается", md(zones.reset_index().rename(columns={"win": "окно, дней"}))),
        ("## Скорость прохода", md(by_win.reset_index().rename(columns={"win": "окно, дней"}))
         + "\n\n" + md(by_half.reset_index().rename(columns={"win": "окно, дней", "half": "половина"}))
         + f"\n\n![скорость]({p_speed.relative_to(DOC.parent)})"),
        ("### По бумагам (окно 20 дней)", md(by_tk.reset_index().rename(columns={"tk": "бумага"}))),
        ("### Проверки на подвох", "Пустые зоны дальше от цены и шире плотных — вдруг дело в этом? Нет: отношение "
         "держится и внутри полос расстояния, и внутри полос ширины.\n\n"
         + md(by_dist.reset_index().rename(columns={"db": "расстояние от цены"})) + "\n\n"
         + md(by_w.reset_index().rename(columns={"wb": "ширина зоны"})) + "\n\n"
         + "Доля эпизодов, закончившихся проходом насквозь:\n\n" + md(share.reset_index())),
        ("## Признак для модели: минуты на уровне и объём уровня",
         md(dec.reset_index().rename(columns={"dec": "корзина"})) + f"\n\n![признак]({p_dec.relative_to(DOC.parent)})"),
        ("## Сделки", md(grid.reset_index().rename(columns={"win": "окно", "stop_mode": "стоп"}))),
        ("### Только лонг", md(longs.reset_index().rename(columns={"win": "окно", "stop_mode": "стоп"}))),
        ("### Сколько бумаг проходит критерий", md(ok.reset_index())),
        (f"### Лучший по выбору вариант — {nm}",
         md(inst.reset_index().rename(columns={"index": "бумага"}))
         + f"\n\n![годы]({p_years.relative_to(DOC.parent)})"),
        ("### Против случайных входов", md(rnd_tab) + f"\n\n![случайные]({p_rnd.relative_to(DOC.parent)})"),
        ("### То же по всем сочетаниям", f"Правило хуже медианы случайных наборов в {worse['выбор']} сочетаниях из "
         f"{len(rnd_all)} на выборе и в {worse['проверка']} из {len(rnd_all)} на проверке.\n\n"
         + md(rnd_all.round(1).reset_index())),
    ]
    for p in pics[4:]:
        secs.append(("## Примеры на свечах" if p.name == "cases.png" else "### Сделки на остальных бумагах",
                     f"![{p.stem}]({p.relative_to(DOC.parent)})"))
    DOC.write_text(head + "\n" + "\n\n".join(f"{h}\n\n{b}" for h, b in secs) + "\n", encoding="utf-8")
    print(f"отчёт: {DOC}")
    print(f"картинки: {', '.join(p.name for p in pics)}")
    print(f"лучший по выбору: {nm}; PF {g_best[('PF', 'выбор')]:.2f} / {g_best[('PF', 'проверка')]:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
