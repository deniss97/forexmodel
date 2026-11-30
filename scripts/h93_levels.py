"""H93 «Таблица поводырей»: можно ли восстановить уровни трейдера задним числом и держат ли они цену.

План банка (подтверждён 27.11) + уточнение автора: «сначала собери таблицу поводырей задним числом, чтобы её можно
было использовать ретроспективно, например, как признаки модели; возьми за прошлые периоды, начиная с 2023 года;
проверь все 5 активов».

Что делает скрипт:
  1. --sources  — разбирает выгрузку таблицы (data/raw/h93/povodyr_*.csv) и котировки пяти активов (JSON Yahoo:
     ^GSPC, CL=F, GC=F, DX-Y.NYB, ZN=F), сверяет масштаб цен и покрытие истории;
  2. --calib    — проверяет смысл подписей («отмена позитива» = уровень под ценой и т. д.) и пытается воспроизвести
     числа уровней ближайшими значимыми вершинами/впадинами (фракталы разного размера) на своём таймфрейме;
  3. --touch    — считает по уровням таблицы касания, отскоки и ход после пробоя против контроля из случайных
     уровней на том же расстоянии (пока это 4 дня — проверка механики, не вывод).

    python scripts/h93_levels.py --sources --calib --touch
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "h93"
OUT = ROOT / "reports" / "h93"

# палитра как в scripts/viz_examples.py
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2 = "#2a78d6", "#eb6834"

# колонки таблицы → наш код актива и символ источника
ASSETS = {"10-Year": ("US10Y", "ZN=F", "фьючерс на 10-летние облигации США"),
          "SP500": ("SP500", "^GSPC", "индекс S&P 500"),
          "WTI FUT": ("WTI", "CL=F", "фьючерс на нефть WTI"),
          "XAU FUT": ("XAU", "GC=F", "фьючерс на золото"),
          "DX": ("DX", "DX-Y.NYB", "индекс доллара")}
# подпись уровня → где он должен лежать относительно цены: +1 выше (сопротивление), -1 ниже (поддержка)
SIDE = {"отмена позитива": -1, "станет негативом": -1, "отмена негатива": +1, "станет позитивом": +1}
TFS = ("Д1", "H4", "H1")


def load_prices(code: str, tf: str) -> pd.DataFrame:
    """Свечи актива: Д1 — дневки с 2022 года, H1 — часовые за максимум источника, H4 — склейка часовых по 4."""
    src = RAW / f"{code}_{'1d' if tf == 'Д1' else '1h'}.json"
    j = json.loads(src.read_text())["chart"]["result"][0]
    q = j["indicators"]["quote"][0]
    d = pd.DataFrame({"open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"]},
                     index=pd.to_datetime(j["timestamp"], unit="s", utc=True))
    d = d.dropna()
    d = d[~d.index.duplicated(keep="last")].sort_index()
    if tf == "H4":
        d = d.resample("4h", origin="start_day").agg(open=("open", "first"), high=("high", "max"),
                                                     low=("low", "min"), close=("close", "last")).dropna()
    return d


def read_table() -> pd.DataFrame:
    """Выгрузка Google-таблицы → строки (дата, актив, таймфрейм, уровень, подпись)."""
    rows, cur_date, cols = [], None, None
    for f in sorted(RAW.glob("povodyr_*.csv")):
        for raw in f.read_text(encoding="utf-8").splitlines():
            cells = next(iter(pd.read_csv(pd.io.common.StringIO(raw), header=None, dtype=str).fillna("").values),
                         None) if raw.strip(",") else None
            if cells is None:
                continue
            head = str(cells[0]).strip()
            if re.fullmatch(r"\d{2}\.\d{2}\.\d{4}", head):
                cur_date, cols = pd.Timestamp(head, tz="UTC"), [str(c).strip() for c in cells]
                continue
            if head in TFS and cur_date is not None:
                for i, name in enumerate(cols):
                    if name not in ASSETS or i >= len(cells):
                        continue
                    txt = str(cells[i]).strip()
                    m = re.match(r"^([\d ]+(?:[.,]\d+)?)\s+(.+)$", txt)
                    if not m:
                        continue
                    label = m.group(2).strip().lower()
                    if label not in SIDE:
                        continue
                    rows.append({"date": cur_date, "asset": ASSETS[name][0], "tf": head,
                                 "level": float(m.group(1).replace(" ", "").replace(",", ".")), "label": label,
                                 "side": SIDE[label], "file": f.name})
    d = pd.DataFrame(rows)
    return d.drop_duplicates(subset=["date", "asset", "tf", "level", "label"]).reset_index(drop=True)


def swings(d: pd.DataFrame, k: int) -> tuple[pd.Series, pd.Series]:
    """Значимые вершины и впадины: бар выше (ниже) k соседей слева и справа."""
    hi = d["high"][(d["high"] == d["high"].rolling(2 * k + 1, center=True).max())]
    lo = d["low"][(d["low"] == d["low"].rolling(2 * k + 1, center=True).min())]
    return hi, lo


def sources_report() -> str:
    lines = ["## 1. Источник цен по пяти активам", "",
             "| актив таблицы | что это | символ | дневки | часовые | цена сейчас |",
             "|---|---|---|---|---|---|"]
    for name, (code, sym, what) in ASSETS.items():
        d1, h1 = load_prices(code, "Д1"), load_prices(code, "H1")
        lines.append(f"| {name} | {what} | `{sym}` | {d1.index[0]:%d.%m.%Y}–{d1.index[-1]:%d.%m.%Y}, {len(d1)} дней "
                     f"| {h1.index[0]:%d.%m.%Y}–{h1.index[-1]:%d.%m.%Y}, {len(h1)} часов "
                     f"| {d1['close'].iloc[-1]:.2f} |")
    return "\n".join(lines)


def calib(tab: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Сверка подписей с положением уровня и подбор правила «уровень = ближайшая вершина/впадина»."""
    ks = [1, 2, 3, 5, 8]
    recs = []
    for _, r in tab.iterrows():
        d = load_prices(r["asset"], r["tf"])
        past = d[d.index < r["date"]]                      # уровень выставлен утром: берём только закрытые бары
        if len(past) < 60:
            continue
        price = past["close"].iloc[-1]
        rec = {**r.to_dict(), "price": price, "rel": (r["level"] - price) / price * 100,
               "side_ok": int(np.sign(r["level"] - price) == r["side"])}
        for k in ks:
            hi, lo = swings(past.tail(400), k)
            cand = hi if r["side"] > 0 else lo
            cand = cand[cand.index >= past.index[-1] - pd.Timedelta(days=400)]
            if cand.empty:
                rec[f"d{k}"] = np.nan
                continue
            rec[f"d{k}"] = float(np.min(np.abs(cand.to_numpy() - r["level"])) / price * 100)
        # контроль: насколько близко к уровню оказался бы ЛЮБОЙ бар (не обязательно значимая вершина)
        allc = past["high"].tail(400) if r["side"] > 0 else past["low"].tail(400)
        rec["d_any"] = float(np.min(np.abs(allc.to_numpy() - r["level"])) / price * 100)
        recs.append(rec)
    c = pd.DataFrame(recs)
    lines = ["## 2. Что значат подписи и воспроизводится ли уровень", "",
             f"Уровней в выгрузке: **{len(tab)}** (дни {tab['date'].min():%d.%m}–{tab['date'].max():%d.%m.%Y}), "
             f"из них с ценой для сверки: **{len(c)}**.", "",
             "**Проверка смысла подписи.** «Отмена позитива» и «станет негативом» должны лежать ниже цены "
             "(поддержка), «отмена негатива» и «станет позитивом» — выше (сопротивление).", "",
             "| подпись | уровней | лежит с нужной стороны |", "|---|---|---|"]
    for label, g in c.groupby("label"):
        lines.append(f"| {label} | {len(g)} | {g['side_ok'].sum()} из {len(g)} |")
    lines += ["", f"Итого сторона совпала у **{c['side_ok'].sum()} из {len(c)}** уровней.", "",
              "**Попытка воспроизвести число.** Для каждого уровня ищем ближайшую значимую вершину (для уровней "
              "сверху) или впадину (снизу) на том же таймфрейме; «значимая» = бар выше/ниже k соседей с каждой "
              "стороны. В таблице — медиана и доля точных попаданий (ближе 0.1 % цены).", "",
              "| правило | медиана промаха, % | точных (<0.1 %) | ближе 0.3 % |", "|---|---|---|---|"]
    for k in ks:
        col = c[f"d{k}"].dropna()
        lines.append(f"| вершина/впадина по {k} соседям | {col.median():.2f} | {(col < 0.1).sum()} из {len(col)} "
                     f"| {(col < 0.3).sum()} из {len(col)} |")
    col = c["d_any"].dropna()
    lines.append(f"| контроль: любой бар | {col.median():.2f} | {(col < 0.1).sum()} из {len(col)} "
                 f"| {(col < 0.3).sum()} из {len(col)} |")
    return c, "\n".join(lines)


def atr(d: pd.DataFrame, n: int = 14) -> pd.Series:
    tr = pd.concat([d["high"] - d["low"], (d["high"] - d["close"].shift()).abs(),
                    (d["low"] - d["close"].shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def one_level(h1: pd.DataFrame, start: pd.Timestamp, level: float, side: int, a: float) -> dict | None:
    """Судьба уровня после выставления: касание (±0.2 ATR), отскок или пробой и ход после пробоя."""
    fut = h1[h1.index >= start]
    if fut.empty or not np.isfinite(a) or a <= 0:
        return None
    near = (fut["low"] - 0.2 * a <= level) & (fut["high"] + 0.2 * a >= level)
    if not near.any():
        return {"touch": 0}
    k = int(np.argmax(near.to_numpy()))
    after = fut.iloc[k:]
    res = {"touch": 1, "touch_at": after.index[0]}
    # пробой — заход за уровень на 0.3 ATR, отскок — уход от уровня на 0.5 ATR в «уважающую» сторону
    bnc = (after["low"] <= level - 0.5 * a) if side > 0 else (after["high"] >= level + 0.5 * a)
    brk = (after["high"] >= level + 0.3 * a) if side > 0 else (after["low"] <= level - 0.3 * a)
    i_b = int(np.argmax(brk.to_numpy())) if brk.any() else 10**9
    i_r = int(np.argmax(bnc.to_numpy())) if bnc.any() else 10**9
    res["bounce"] = int(i_r < i_b)
    res["break"] = int(i_b < i_r)
    if i_b < len(after) and i_b < 10**9:
        p0 = after["close"].iloc[i_b]
        for hrs in (1, 4, 24):
            j = min(i_b + hrs, len(after) - 1)
            res[f"m{hrs}"] = (after["close"].iloc[j] - p0) / p0 * 100 * side      # ход в сторону пробоя, %
    return res


def touches(tab: pd.DataFrame, seed: int = 7) -> tuple[pd.DataFrame, str]:
    """Касания и отскоки: уровни трейдера против контроля — случайных уровней на тех же расстояниях."""
    rng = np.random.default_rng(seed)
    rows = []
    rel_pool = []
    for _, r in tab.iterrows():
        d1 = load_prices(r["asset"], "Д1")
        past = d1[d1.index < r["date"]]
        if len(past) < 30:
            continue
        rel_pool.append(((r["level"] - past["close"].iloc[-1]) / past["close"].iloc[-1], r["side"]))
    for _, r in tab.iterrows():
        d1, h1 = load_prices(r["asset"], "Д1"), load_prices(r["asset"], "H1")
        past = d1[d1.index < r["date"]]
        if len(past) < 30:
            continue
        price, a = past["close"].iloc[-1], float(atr(past).iloc[-1])
        side = int(np.sign(r["level"] - price)) or r["side"]      # фактическая сторона уровня
        base = one_level(h1, r["date"], r["level"], side, a)
        if base is None:
            continue
        rows.append({**{k: r[k] for k in ("date", "asset", "tf", "label")}, "kind": "уровень трейдера",
                     "level": r["level"], **base})
        for _ in range(20):                                       # контроль: то же расстояние, но чужое
            rel, s = rel_pool[rng.integers(len(rel_pool))]
            lv = price * (1 + abs(rel) * side)
            ctl = one_level(h1, r["date"], lv, side, a)
            if ctl:
                rows.append({**{k: r[k] for k in ("date", "asset", "tf", "label")}, "kind": "случайный уровень",
                             "level": lv, **ctl})
    t = pd.DataFrame(rows)
    lines = ["## 3. Что было с уровнями за эти четыре дня (мало данных — только как проверка механики)", "",
             "Для каждого уровня смотрим часовые свечи после дня выставления: подошла ли цена на 0.2 дневного ATR "
             "(«касание»), ушла ли потом от уровня на 0.5 ATR, не пробив его («отскок»), или зашла за уровень на "
             "0.3 ATR («пробой»). Контроль — 20 случайных уровней на таком же расстоянии от цены, взятых из "
             "расстояний других строк таблицы.", "",
             "| уровни | штук | касаний | отскоков от коснувшихся | пробоев |", "|---|---|---|---|---|"]
    for kind, g in t.groupby("kind"):
        tt = g[g["touch"] == 1]
        lines.append(f"| {kind} | {len(g)} | {len(tt)} ({len(tt) / max(len(g), 1) * 100:.0f} %) | "
                     f"{int(tt['bounce'].sum())} ({tt['bounce'].mean() * 100 if len(tt) else 0:.0f} %) | "
                     f"{int(tt['break'].sum())} ({tt['break'].mean() * 100 if len(tt) else 0:.0f} %) |")
    br = t[(t["break"] == 1)]
    if len(br):
        lines += ["", "**Ход после пробоя (в сторону пробоя, % цены):**", "",
                  "| уровни | через 1 ч | через 4 ч | через 24 ч |", "|---|---|---|---|"]
        for kind, g in br.groupby("kind"):
            lines.append(f"| {kind} | {g['m1'].mean():+.2f} | {g['m4'].mean():+.2f} | {g['m24'].mean():+.2f} |")
    return t, "\n".join(lines)


def fig_touch(t: pd.DataFrame) -> Path:
    """Доля отскоков и касаний: уровни трейдера против случайных (данных за 4 дня — только для механики)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURF)
    kinds = ["уровень трейдера", "случайный уровень"]
    tt = t[t["touch"] == 1]
    vals = [[t[t["kind"] == k]["touch"].mean() * 100 for k in kinds],
            [tt[tt["kind"] == k]["bounce"].mean() * 100 if len(tt[tt["kind"] == k]) else 0 for k in kinds]]
    for ax, v, ttl in zip(axes, vals, ("доля уровней, которых цена коснулась, %",
                                       "доля отскоков среди коснувшихся, %"), strict=False):
        ax.bar(kinds, v, color=[C1, C2])
        ax.set_ylabel(ttl, color=INK2, fontsize=9)
        ax.set_facecolor(SURF)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    n = (t["kind"] == "уровень трейдера").sum()
    fig.suptitle(f"H93: за 24–27.11 уровни трейдера ведут себя как случайные уровни на том же расстоянии "
                 f"(всего {n} уровней — для вывода мало)", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "touches.png"
    fig.savefig(p, dpi=150, facecolor=SURF)
    plt.close(fig)
    return p


def fig_levels(tab: pd.DataFrame, c: pd.DataFrame) -> Path:
    """Цена пяти активов и выставленные уровни: видно, где они относительно цены."""
    fig, axes = plt.subplots(1, 5, figsize=(16, 4.2), facecolor=SURF)
    for ax, (name, (code, _, what)) in zip(axes, ASSETS.items(), strict=False):
        d = load_prices(code, "H1")
        d = d[d.index >= d.index[-1] - pd.Timedelta(days=30)]
        ax.plot(d.index, d["close"], color=C1, lw=1.2, zorder=3)
        g = c[c["asset"] == code] if len(c) else tab[tab["asset"] == code]
        for _, r in g.iterrows():
            ax.axhline(r["level"], color=C2, lw=1.1, ls=(0, (4, 3)), zorder=2)
            ax.annotate(f"{r['level']:g} {r['tf']}", xy=(d.index[0], r["level"]), fontsize=7, color=C2,
                        va="bottom", ha="left")
        ax.set_title(f"{name}\n{what}", color=INK, fontsize=9.5)
        ax.set_facecolor(SURF)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for lab in ax.get_xticklabels():
            lab.set_rotation(30)
            lab.set_ha("right")
    fig.suptitle("H93: уровни трейдера за 24–27.11.2026 на часовых свечах пяти «поводырей» "
                 "(синее — цена, оранжевое — уровни из таблицы)", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "levels_now.png"
    fig.savefig(p, dpi=150, facecolor=SURF)
    plt.close(fig)
    return p


def fig_calib(c: pd.DataFrame) -> Path:
    """Насколько близко значимые вершины/впадины подходят к числам трейдера — против контроля «любой бар»."""
    ks = [1, 2, 3, 5, 8]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURF)
    med = [c[f"d{k}"].median() for k in ks] + [c["d_any"].median()]
    names = [f"по {k}" for k in ks] + ["любой бар"]
    axes[0].bar(names, med, color=[C1] * len(ks) + [C2])
    axes[0].set_ylabel("медиана промаха до уровня трейдера, % цены", color=INK2, fontsize=9)
    axes[0].set_xlabel("какую вершину/впадину считаем значимой (соседей с каждой стороны)", color=INK2, fontsize=9)
    hit = [(c[f"d{k}"] < 0.1).mean() * 100 for k in ks] + [(c["d_any"] < 0.1).mean() * 100]
    axes[1].bar(names, hit, color=[C1] * len(ks) + [C2])
    axes[1].set_ylabel("доля точных совпадений (ближе 0.1 %), %", color=INK2, fontsize=9)
    axes[1].set_xlabel("то же правило", color=INK2, fontsize=9)
    for ax in axes:
        ax.set_facecolor(SURF)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.suptitle(f"H93: простое правило «уровень = ближайшая значимая вершина/впадина» числа трейдера не "
                 f"воспроизводит ({len(c)} уровней за 4 дня)", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "calibration.png"
    fig.savefig(p, dpi=150, facecolor=SURF)
    plt.close(fig)
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sources", action="store_true")
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--touch", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "docs" / "results" / "h93_levels.md"))
    a = ap.parse_args(argv)
    tab = read_table()
    parts = []
    if a.sources:
        parts.append(sources_report())
    c = pd.DataFrame()
    if a.calib:
        c, txt = calib(tab)
        parts.append(txt)
        OUT.mkdir(parents=True, exist_ok=True)
        c.to_csv(OUT / "calib.csv", index=False)
        tab.to_csv(OUT / "levels_table.csv", index=False)
        print(fig_levels(tab, c), fig_calib(c))
    if a.touch:
        t, txt = touches(tab)
        parts.append(txt)
        OUT.mkdir(parents=True, exist_ok=True)
        t.to_csv(OUT / "touches.csv", index=False)
        print(fig_touch(t))
    print("\n\n".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
