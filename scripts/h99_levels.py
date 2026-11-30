"""H99 (план 24.11): общее понимание «уровня» — подборка отрезков с моей разметкой уровней на оценку автору.

Идея Тимура: прежде чем строить на уровнях стратегии (H98) и признаки (H40), надо убедиться, что уровнем мы называем
одно и то же. Поэтому здесь не прибыль, а разметка: код размечает уровни, автор смотрит те же графики и говорит
«согласен / не согласен», а где видит уровень сам — ставит свой.

Ответы автора в плане (банк, 24.11):
  * 40 отрезков по 1–2 месяца часовых свечей, на каждом разметить **все** уровни;
  * уровень может быть и линией, и зоной — пока допускаются оба варианта;
  * бумаги те же, что в H98: SBER, GAZP, LKOH, ROSN, GMKN, NVTK, TATN + серебро (фьючерс SILV);
  * вертикальный объём в первом прогоне можно не показывать (считается как подтверждение, рисуется только в подписи).

Главное правило: уровень определяется на момент **последней свечи отрезка** — внутри отрезка будущего не видно ни у
кода, ни у смотрящего. Отрезки длинные (200–900 часовых свечей), чтобы решение опиралось на достаточную историю.

Как размечается уровень (определение, которое и сравниваем с определением автора):
  1. опорные вершины и впадины — зигзаг с порогом 2.5 и 5 ATR (два масштаба), включая незавершённый экстремум у
     правого края: он тоже уже виден;
  2. каждая точка весит тем больше, чем крупнее меньшее из двух соседних колен зигзага (потолок 6 ATR);
  3. точки размазываются по цене колоколом шириной bw = max(0.4 ATR, 1.5% размаха отрезка), уровни — вершины
     получившейся плотности, разнесённые друг от друга не меньше чем на max(1.5 ATR, 7% размаха), не больше 5 на
     отрезок;
  4. полоса уровня — от нижней до верхней опорной точки в пределах ±bw от вершины; узкая полоса — линия, широкая —
     зона;
  5. уровень остаётся, если опорных точек не меньше двух, они разнесены не меньше чем на 48 часов, между ними цена
     уходила от полосы не меньше чем на max(1.5 ATR, 10% размаха), а касаний полосы (эпизодов, разделённых паузой
     не меньше 24 часов) не меньше двух;
  6. объём из профиля H40 (× к соседним ±2% цены) считается как подтверждение и пишется в подписи.

Данные: часовые свечи data/derived/hourly/<БУМАГА>.parquet и data/derived/h98/SILVF_hourly.parquet (H98), профиль
объёма по ценам data/derived/h40_levels_min/<БУМАГА>.parquet и data/derived/h98/SILVF_levels.parquet.

Выход:
  * docs/results/h99/levels.html — самодостаточная страница разметки для автора (оценки + свои уровни + выгрузка);
  * docs/results/h99/segments.json — моя разметка машинно (её же читает scripts/h99_compare.py);
  * docs/results/h99/*.png — примеры отрезков, числа по годам, проверка уровней вперёд;
  * reports/h99/*.csv — таблицы; docs/results/h99_levels.md — отчёт.

    python scripts/h99_levels.py                 # вся сборка
    python scripts/h99_levels.py --no-charts     # без картинок
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HOURLY = ROOT / "data" / "derived" / "hourly"
LVL_MIN = ROOT / "data" / "derived" / "h40_levels_min"
H98 = ROOT / "data" / "derived" / "h98"
REP = ROOT / "reports" / "h99"
VIZ = ROOT / "docs" / "results" / "h99"
DOC = ROOT / "docs" / "results" / "h99_levels.md"
MARK = ("<!-- вывод -->", "<!-- /вывод -->")

STOCKS = ["SBER", "GAZP", "LKOH", "ROSN", "GMKN", "NVTK", "TATN"]
SILVER = "SILVF"
INSTRUMENTS = STOCKS + [SILVER]
NAMES = {**{t: t for t in STOCKS}, SILVER: "серебро (фьючерс SILV)"}
STEP = np.log(1.001)                 # сетка уровней профиля объёма — шаг 0.1% цены (как в H40/H98)

START = "2016-01-01"                 # с этого года берём отрезки (у LKOH часовые с 04.2016)
LENGTHS = (1, 2)                     # длина отрезка в месяцах (ответ автора: 1–2 месяца)
MIN_BARS = {1: 200, 2: 400}          # меньше — в отрезке дыра (праздники, остановка торгов 2022)
MAX_GAP = 5                          # дней подряд без свечей внутри отрезка — такой отрезок не берём
N_SEG, PER_INST = 40, 5              # 40 отрезков, по 5 на инструмент

TH = (2.5, 5.0)                      # пороги зигзага в ATR (мелкий и крупный масштаб)
TOL = 0.4                            # допуск «это одна и та же цена»: ATR
TOL_RNG = 0.015                      # и не меньше этой доли размаха цен отрезка (как это видит глаз)
PAD = 0.10                           # допуск на касание полосы, ATR
LINE_W = 0.15                        # уже этого (ATR) — рисуем линией, шире — зоной
SEP = 24                             # пауза между эпизодами касаний, часов (≈ 2–3 торговых дня)
GAP_H = 48                           # минимальный разнос касаний уровня по времени, часов
MIN_EP = 2                           # минимум эпизодов касаний
MIN_SWING = 1.5                      # ATR: насколько цена уходила от уровня между касаниями («уровень виден»)
SWING_RNG = 0.10                     # и не меньше этой доли размаха цен отрезка
APART = 1.5                          # ATR: минимальный зазор между соседними уровнями
APART_RNG = 0.07                     # и не меньше этой доли размаха цен отрезка — уровни должны быть различимы
MAX_LEVELS = 5                       # сколько уровней максимум кладём на отрезок
REACT = 24                           # на сколько часов смотрим отход цены после касания
FWD_DAYS = 30                        # проверка вперёд: календарный месяц после конца отрезка
FWD_OUT = 0.5                        # ATR: насколько цена должна уйти, чтобы считать отскок/пробой

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2 = "#2a78d6", "#eb6834"


# ---------------------------------------------------------------- данные

def bars(tk: str) -> pd.DataFrame:
    """Часовые свечи + ATR(14 ч)."""
    f = (H98 / f"{SILVER}_hourly.parquet") if tk == SILVER else (HOURLY / f"{tk}.parquet")
    d = pd.read_parquet(f).sort_index()
    c = d["close"]
    tr = pd.concat([d["high"] - d["low"], (d["high"] - c.shift()).abs(), (d["low"] - c.shift()).abs()], axis=1).max(1)
    d["atr"] = tr.rolling(14, min_periods=7).mean()
    return d[d.index >= pd.Timestamp(START) - pd.Timedelta(days=30)].dropna(subset=["atr"])


def profile(tk: str) -> pd.DataFrame:
    """Профиль объёма по ценам: (час, уровень 0.1%, объём) — для подтверждения уровня (определение H40)."""
    f = (H98 / f"{SILVER}_levels.parquet") if tk == SILVER else (LVL_MIN / f"{tk}.parquet")
    d = pd.read_parquet(f, columns=["hour", "b", "vol"])
    d["hour"] = pd.to_datetime(d["hour"])
    return d[d["hour"] >= pd.Timestamp(START) - pd.Timedelta(days=30)]


# ---------------------------------------------------------------- разметка уровней

def pivots(hi: np.ndarray, lo: np.ndarray, atr: np.ndarray, th: float) -> list[tuple[int, float, int]]:
    """Зигзаг с порогом th·ATR: чередующиеся вершины (+1) и впадины (−1). Только данные отрезка, без заглядывания."""
    out: list[tuple[int, float, int]] = []
    dirn = 0
    hi_i, hi_p, lo_i, lo_p = 0, float(hi[0]), 0, float(lo[0])
    for i in range(1, len(hi)):
        if dirn >= 0 and hi[i] > hi_p:
            hi_i, hi_p = i, float(hi[i])
        if dirn <= 0 and lo[i] < lo_p:
            lo_i, lo_p = i, float(lo[i])
        if dirn != -1 and lo[i] < hi_p - th * atr[hi_i]:
            out.append((hi_i, hi_p, 1))
            dirn, lo_i, lo_p = -1, i, float(lo[i])
        elif dirn != 1 and hi[i] > lo_p + th * atr[lo_i]:
            out.append((lo_i, lo_p, -1))
            dirn, hi_i, hi_p = 1, i, float(hi[i])
    if dirn >= 0:                                   # незавершённый экстремум у правого края — он тоже уже виден
        out.append((hi_i, hi_p, 1))
    if dirn <= 0:
        out.append((lo_i, lo_p, -1))
    return out


def episodes(hi: np.ndarray, lo: np.ndarray, blo: float, bhi: float, pad: float) -> list[tuple[int, int]]:
    """Эпизоды касаний полосы [blo, bhi] (±pad): свечи, задевшие полосу, склеенные с паузой меньше SEP часов."""
    touch = np.flatnonzero((hi >= blo - pad) & (lo <= bhi + pad))
    if not len(touch):
        return []
    eps, a, prev = [], int(touch[0]), int(touch[0])
    for i in touch[1:]:
        if i - prev > SEP:
            eps.append((a, prev))
            a = int(i)
        prev = int(i)
    eps.append((a, prev))
    return eps


def reaction(hi: np.ndarray, lo: np.ndarray, eps: list[tuple[int, int]], blo: float, bhi: float, a0: float) -> float:
    """Медианный отход цены от полосы за REACT часов после касания, в ATR — «цена от уровня отходила»."""
    out = []
    for _, z in eps:
        w = slice(z + 1, min(len(hi), z + 1 + REACT))
        if w.start >= len(hi):
            continue
        up = (hi[w].max() - bhi) / a0 if len(hi[w]) else 0.0
        dn = (blo - lo[w].min()) / a0 if len(lo[w]) else 0.0
        out.append(max(up, dn, 0.0))
    return float(np.median(out)) if out else 0.0


def vol_x(prof: pd.DataFrame, blo: float, bhi: float) -> float:
    """Во сколько раз объём в полосе уровня выше среднего по соседним ±20 корзинам (0.1% цены) — подтверждение H40."""
    if prof is None or prof.empty:
        return float("nan")
    b_lo, b_hi = int(np.floor(np.log(blo) / STEP)), int(np.floor(np.log(bhi) / STEP))
    near = prof[(prof["b"] >= b_lo - 20) & (prof["b"] <= b_hi + 20)]
    if near.empty:
        return float("nan")
    inside = near[(near["b"] >= b_lo) & (near["b"] <= b_hi)]["vol"].sum() / (b_hi - b_lo + 1)
    mean_near = near["vol"].sum() / (b_hi - b_lo + 41)
    return float(inside / mean_near) if mean_near > 0 else float("nan")


def turns(w: pd.DataFrame, a0: float) -> list[tuple[int, float, int, float]]:
    """Опорные вершины и впадины обоих масштабов с весом — размахом меньшего из соседних колен, в ATR."""
    hi, lo, atr = (w[c].to_numpy(float) for c in ("high", "low", "atr"))
    pv: dict[tuple[int, int], float] = {}
    for th in TH:
        pts = pivots(hi, lo, atr, th)
        for n, (i, p, kind) in enumerate(pts):
            legs = [abs(p - pts[m][1]) / a0 for m in (n - 1, n + 1) if 0 <= m < len(pts)]
            wgt = min(legs) if legs else 0.0
            pv[(i, kind)] = max(pv.get((i, kind), 0.0), wgt)
    return [(i, float(hi[i] if kind > 0 else lo[i]), kind, wgt) for (i, kind), wgt in pv.items()]


def levels(w: pd.DataFrame, prof: pd.DataFrame | None = None) -> list[dict]:
    """Все уровни отрезка: цены, где вершины и впадины встречаются чаще всего. Считается только по данным отрезка.

    Глаз видит уровень там, где опорных точек много и они заметные, а не там, где две свечи случайно совпали. Поэтому
    точки размазываются по цене колоколом шириной bw (доля ATR и размаха отрезка) с весом по размаху колена, и уровни —
    это вершины получившейся плотности, разнесённые друг от друга не меньше чем на `gap`.
    """
    hi, lo = w["high"].to_numpy(float), w["low"].to_numpy(float)
    a0 = float(np.median(w["atr"].to_numpy(float)))
    rng = float(hi.max() - lo.min())
    if not np.isfinite(a0) or a0 <= 0 or rng <= 0:
        return []
    pts = turns(w, a0)
    if len(pts) < 2:
        return []
    bw = max(TOL * a0, TOL_RNG * rng)                       # ширина «колокола» — допуск «это одна и та же цена»
    gap = max(APART * a0, APART_RNG * rng)                  # минимальный зазор между уровнями
    grid = np.linspace(lo.min(), hi.max(), 800)
    p = np.array([q[1] for q in pts])
    g = np.array([min(q[3], 6.0) + 1.0 for q in pts])       # вес точки: размах колена (с потолком) + единица
    dens = (g[None, :] * np.exp(-0.5 * ((grid[:, None] - p[None, :]) / bw) ** 2)).sum(1)
    peak = np.flatnonzero(np.r_[False, (dens[1:-1] >= dens[:-2]) & (dens[1:-1] > dens[2:]), False])
    order = peak[np.argsort(-dens[peak])]
    kept: list[dict] = []
    for k in order:
        price = float(grid[k])
        if any(abs(price - c["price"]) < gap for c in kept):
            continue
        c = cand([q for q in pts if abs(q[1] - price) <= bw], price, hi, lo, a0, rng, prof)
        if c:
            c["dens"] = round(float(dens[k] / dens.max()), 2)
            kept.append(c)
        if len(kept) == MAX_LEVELS:
            break
    kept.sort(key=lambda c: -c["price"])
    return kept


def cand(group: list[tuple[int, float, int, float]], price: float, hi: np.ndarray, lo: np.ndarray, a0: float,
         rng: float, prof: pd.DataFrame | None) -> dict | None:
    """Уровень из пучка вершин/впадин вокруг цены: полоса, касания, сила. None — если уровень не состоялся."""
    if len(group) < 2:
        return None
    prices = [q[1] for q in group]
    blo, bhi = float(min(prices)), float(max(prices))
    idx = sorted(q[0] for q in group)
    if idx[-1] - idx[0] < GAP_H:                    # касания в один день — это не уровень, а одна остановка цены
        return None
    swing = []                                      # насколько цена уходила от полосы между касаниями
    for a, z in zip(idx, idx[1:]):
        if z - a < 2:
            continue
        seg_hi, seg_lo = hi[a:z + 1].max(), lo[a:z + 1].min()
        swing.append(max(seg_hi - bhi, blo - seg_lo, 0.0))
    if not swing or float(np.median(swing)) < max(MIN_SWING * a0, SWING_RNG * rng):
        return None
    eps = episodes(hi, lo, blo, bhi, PAD * a0)
    if len(eps) < MIN_EP:
        return None
    react = reaction(hi, lo, eps, blo, bhi, a0)
    kinds = {q[2] for q in group}
    width = (bhi - blo) / a0
    return {
        "swing_atr": round(float(np.median(swing)) / a0, 2),
        "lo": round(blo, 4), "hi": round(bhi, 4), "price": round((blo + bhi) / 2, 4),
        "kind": "line" if (bhi - blo) <= max(LINE_W * a0, 0.3 * max(TOL * a0, TOL_RNG * rng)) else "zone",
        "width_atr": round(width, 2), "pivots": len(group), "touches": len(eps),
        "react_atr": round(react, 2), "side": "оба" if len(kinds) == 2 else ("сверху" if 1 in kinds else "снизу"),
        "last_touch": int(max(z for _, z in eps)), "first_touch": int(min(a for a, _ in eps)),
        "vol_x": round(vol_x(prof, blo, bhi), 2) if prof is not None else None,
        "score": round(len(eps) + min(react, 3.0) / 3.0, 3), "atr": round(a0, 4),
    }


# ---------------------------------------------------------------- отрезки

def windows(tk: str, d: pd.DataFrame) -> list[dict]:
    """Все отрезки-кандидаты: начало — первое число месяца, длина 1 и 2 месяца, без дыр."""
    out = []
    months = pd.date_range(START, d.index[-1], freq="MS")
    for m in months:
        for L in LENGTHS:
            z = m + pd.DateOffset(months=L)
            w = d[(d.index >= m) & (d.index < z)]
            if len(w) < MIN_BARS[L]:
                continue
            gap = w.index.to_series().diff().max()
            if pd.notna(gap) and gap > pd.Timedelta(days=MAX_GAP):
                continue
            out.append({"tk": tk, "start": m, "end": w.index[-1], "months": L, "n": len(w),
                        "i0": int(d.index.searchsorted(m))})
    return out


def pick(cands: list[dict], inst_idx: int, taken: dict[int, int]) -> list[dict]:
    """5 отрезков на инструмент: по годам ровно, поровну очевидных и спорных (по силе лучшего уровня).

    `taken` — сколько отрезков уже взято по каждому году: при равных правах берём год, которого в подборке меньше.
    """
    ok = [c for c in cands if c["levels"]]
    if len(ok) <= PER_INST:
        return ok
    bins = np.array_split(np.arange(len(ok)), PER_INST)        # кандидаты уже по времени
    out = []
    for j, b in enumerate(bins):
        part = [ok[i] for i in b]
        clear = (j + inst_idx) % 2 == 0                        # половина отрезков — очевидные, половина — спорные
        c = sorted(part, key=lambda c: (taken.get(c["start"].year, 0), -c["clarity"] if clear else c["clarity"]))[0]
        taken[c["start"].year] = taken.get(c["start"].year, 0) + 1
        out.append(c)
    return out


# ---------------------------------------------------------------- проверка уровней вперёд

def forward(d: pd.DataFrame, seg: dict, rng: np.random.Generator) -> list[dict]:
    """Что было с уровнем в месяц после конца отрезка: трогали ли снова, отскок или пробой.

    Двойник для сравнения — та же полоса, сдвинутая по цене на 1.5–4 ATR (место в ходе цены похожее, но цена «не та»):
    так видно, важна ли именно цена уровня или достаточно любой полосы поблизости.
    """
    i_end = int(d.index.searchsorted(seg["end"]))
    fw = d[(d.index > seg["end"]) & (d.index <= seg["end"] + pd.Timedelta(days=FWD_DAYS))]
    if len(fw) < 50:
        return []
    hi, lo, cl = (fw[c].to_numpy(float) for c in ("high", "low", "close"))
    w = d.iloc[seg["i0"]: i_end + 1]
    a0 = float(np.median(w["atr"].to_numpy(float)))
    rows = []
    for lv in seg["levels"]:
        for sort in ("уровень", "сдвинутая полоса"):
            blo, bhi = lv["lo"], lv["hi"]
            if sort != "уровень":
                off = rng.uniform(1.5, 4.0) * a0 * rng.choice([-1.0, 1.0])
                blo, bhi = blo + off, bhi + off
            t = np.flatnonzero((hi >= blo - PAD * a0) & (lo <= bhi + PAD * a0))
            rec = {"tk": seg["tk"], "year": seg["start"].year, "seg": seg["id"], "sort": sort,
                   "kind": lv["kind"], "touches": lv["touches"], "touched": bool(len(t)), "outcome": "не трогали"}
            if len(t):
                j = int(t[0])
                prev = cl[j - 1] if j else float(w["close"].iloc[-1])
                side = 1 if prev > bhi else (-1 if prev < blo else 0)
                k = slice(j + 1, min(len(cl), j + 1 + REACT))
                if side == 0:
                    rec["outcome"] = "подошли изнутри"
                else:                               # что случилось раньше: отскок назад или уход за полосу
                    if side > 0:                    # подошли сверху
                        back = np.flatnonzero(cl[k] >= bhi + FWD_OUT * a0)
                        thru = np.flatnonzero(cl[k] <= blo - FWD_OUT * a0)
                    else:
                        back = np.flatnonzero(cl[k] <= blo - FWD_OUT * a0)
                        thru = np.flatnonzero(cl[k] >= bhi + FWD_OUT * a0)
                    b = int(back[0]) if len(back) else 10 ** 9
                    r = int(thru[0]) if len(thru) else 10 ** 9
                    rec["outcome"] = "без реакции" if b == r else ("отскок" if b < r else "пробой")
                rec["hours_to_touch"] = j
            rows.append(rec)
    return rows


# ---------------------------------------------------------------- сборка

def build() -> tuple[list[dict], pd.DataFrame, pd.DataFrame]:
    segs, lv_rows, fw_rows = [], [], []
    taken: dict[int, int] = {}                      # сколько отрезков уже взято по годам — чтобы годы шли ровно
    rng = np.random.default_rng(99)
    for ii, tk in enumerate(INSTRUMENTS):
        d, prof = bars(tk), profile(tk)
        cands = windows(tk, d)
        for c in cands:
            w = d.iloc[c["i0"]: int(d.index.searchsorted(c["end"])) + 1]
            pr = prof[(prof["hour"] >= c["start"]) & (prof["hour"] <= c["end"])]
            c["levels"] = levels(w, pr)
            c["clarity"] = max((x["score"] for x in c["levels"]), default=0.0)
        print(f"{tk}: кандидатов {len(cands)}, с уровнями {sum(1 for c in cands if c['levels'])}, "
              f"уровней в среднем {np.mean([len(c['levels']) for c in cands if c['levels']]):.1f}", flush=True)
        chosen = pick(cands, ii, taken)
        for c in cands:                             # проверка вперёд — по всем кандидатам, не только выбранным
            c["id"] = f"{tk}-{c['start']:%Y%m}-{c['months']}m"
            if c["levels"]:
                fw_rows += forward(d, c, rng)
        for c in chosen:
            w = d.iloc[c["i0"]: int(d.index.searchsorted(c["end"])) + 1]
            segs.append({
                "id": c["id"], "tk": tk, "name": NAMES[tk], "months": c["months"],
                "start": f"{w.index[0]:%d.%m.%Y}", "end": f"{w.index[-1]:%d.%m.%Y}", "n": len(w),
                "atr": round(float(np.median(w["atr"].to_numpy(float))), 4),
                "clarity": round(c["clarity"], 2),
                "t": [f"{t:%d.%m.%y %H}" for t in w.index],
                "o": [round(v, 4) for v in w["open"]], "h": [round(v, 4) for v in w["high"]],
                "l": [round(v, 4) for v in w["low"]], "c": [round(v, 4) for v in w["close"]],
                "levels": [{k: v for k, v in lv.items() if k != "score"} for lv in c["levels"]],
            })
            for n, lv in enumerate(c["levels"], 1):
                lv_rows.append({"seg": c["id"], "tk": tk, "year": c["start"].year, "months": c["months"],
                                "no": n, **{k: lv[k] for k in ("kind", "price", "lo", "hi", "width_atr", "pivots",
                                                               "touches", "react_atr", "swing_atr", "side", "vol_x",
                                                               "dens", "score")}})
        del d, prof, cands
    segs.sort(key=lambda s: (INSTRUMENTS.index(s["tk"]), s["start"][6:], s["start"][3:5]))
    return segs, pd.DataFrame(lv_rows), pd.DataFrame(fw_rows)


# ---------------------------------------------------------------- картинки

def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, lw=0.6, axis="y")
    ax.set_axisbelow(True)


def candles(ax, s: dict):
    o, h, l, c = (np.array(s[k], float) for k in ("o", "h", "l", "c"))
    x = np.arange(len(c))
    up = c >= o
    ax.vlines(x[up], l[up], h[up], color=C1, lw=0.5)
    ax.vlines(x[~up], l[~up], h[~up], color=C2, lw=0.5)
    ax.vlines(x[up], np.minimum(o, c)[up], np.maximum(o, c)[up], color=C1, lw=1.4)
    ax.vlines(x[~up], np.minimum(o, c)[~up], np.maximum(o, c)[~up], color=C2, lw=1.4)
    for lv in s["levels"]:
        if lv["kind"] == "zone":
            ax.axhspan(lv["lo"], lv["hi"], color=INK, alpha=0.18, lw=0)
        else:
            ax.axhline(lv["price"], color=INK, lw=1.0, ls="--")
    k = max(1, len(c) // 5)
    ax.set_xticks(x[::k])
    ax.set_xticklabels([s["t"][i][:8] for i in x[::k]], fontsize=8)
    ax.set_xlim(-2, len(c) + 1)


def viz_examples(segs: list[dict]):
    """По одному отрезку на инструмент: свечи и мои уровни."""
    show = []
    for tk in INSTRUMENTS:
        part = [s for s in segs if s["tk"] == tk]
        show.append(sorted(part, key=lambda s: -len(s["levels"]))[0])
    fig, axes = plt.subplots(4, 2, figsize=(14.5, 15), facecolor=SURF)
    for ax, s in zip(axes.ravel(), show):
        style(ax)
        candles(ax, s)
        lines = sum(1 for lv in s["levels"] if lv["kind"] == "line")
        ax.set_title(f"{s['name']} · {s['start']} — {s['end']} · уровней {len(s['levels'])} "
                     f"(линий {lines}, зон {len(s['levels']) - lines})", color=INK, fontsize=11, loc="left")
    fig.suptitle("Мои уровни на отрезках по 1–2 месяца часовых свечей — это и оценивает автор\n"
                 "пунктир — линия уровня, серая полоса — зона; уровни посчитаны по данным отрезка, будущего не видно",
                 color=INK, fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(VIZ / "examples.png", dpi=130, facecolor=SURF)
    plt.close(fig)


def viz_years(lv: pd.DataFrame, segs: list[dict]):
    """Разбивка по годам: сколько уровней на отрезок, какой ширины, сколько касаний и сколько в них объёма."""
    g = lv.groupby("year")
    per_seg = g["seg"].nunique()
    vals = [(g.size() / per_seg, "уровней на отрезок"), (g["width_atr"].median(), "ширина уровня, ATR"),
            (g["touches"].median(), "касаний у уровня (медиана)"),
            (g["vol_x"].median(), "объём в полосе, × к соседям")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), facecolor=SURF)
    for ax, (v, ttl) in zip(axes, vals):
        style(ax)
        ax.bar([str(y) for y in v.index], v.to_numpy(), color=C1, width=0.65)
        ax.set_title(ttl, color=INK, fontsize=11, loc="left")
        ax.tick_params(axis="x", labelrotation=60)
    axes[3].axhline(1.0, color=C2, lw=1.2, ls="--")
    axes[3].set_ylim(0, 1.3)
    axes[3].text(0.03, 0.82, "×1 — объём как у соседних цен", color=C2, fontsize=9, transform=axes[3].transAxes)
    fig.suptitle("Разметка ровная по годам: 1.5–5 уровней на отрезок, ширина около половины ATR, 2–5 касаний.\n"
                 "Объёма в полосе уровня не больше, чем у соседних цен, — это не объёмный уровень H40",
                 color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(VIZ / "years.png", dpi=130, facecolor=SURF)
    plt.close(fig)


def viz_forward(fw: pd.DataFrame):
    """Проверка вперёд: трогают ли уровень снова и что дальше — против сдвинутой полосы той же ширины, по половинам."""
    fw = fw.copy()
    half = fw["year"].median()
    fw["part"] = np.where(fw["year"] <= half, f"1-я половина (≤{int(half)})", f"2-я половина (>{int(half)})")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), facecolor=SURF)
    parts = sorted(fw["part"].unique())
    # 1. доля уровней, которых цена снова коснулась за 20 торговых дней
    ax = axes[0]; style(ax)
    for n, (sort, col) in enumerate([("уровень", C1), ("сдвинутая полоса", C2)]):
        v = [fw[(fw["part"] == p) & (fw["sort"] == sort)]["touched"].mean() * 100 for p in parts]
        ax.bar(np.arange(len(parts)) + (n - 0.5) * 0.35, v, width=0.33, color=col, label=sort)
    ax.set_xticks(range(len(parts))); ax.set_xticklabels(parts, fontsize=9)
    ax.set_ylim(0, 80); ax.set_title("снова коснулись за месяц, %", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper right")
    # 2. исход первого касания
    ax = axes[1]; style(ax)
    t = fw[fw["touched"]]
    kinds = ["отскок", "пробой", "без реакции"]
    for n, (sort, col) in enumerate([("уровень", C1), ("сдвинутая полоса", C2)]):
        s = t[t["sort"] == sort]["outcome"].value_counts(normalize=True) * 100
        ax.bar(np.arange(len(kinds)) + (n - 0.5) * 0.35, [s.get(k, 0) for k in kinds], width=0.33, color=col,
               label=sort)
    ax.set_xticks(range(len(kinds))); ax.set_xticklabels(kinds, fontsize=9)
    ax.set_ylim(0, 80); ax.set_title("исход первого касания, %", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper right")
    # 3. отскок против пробоя по половинам (только уровни)
    ax = axes[2]; style(ax)
    for n, (k, col) in enumerate([("отскок", C1), ("пробой", C2)]):
        v = []
        for p in parts:
            s = t[(t["part"] == p) & (t["sort"] == "уровень")]["outcome"].value_counts(normalize=True) * 100
            v.append(s.get(k, 0))
        ax.bar(np.arange(len(parts)) + (n - 0.5) * 0.35, v, width=0.33, color=col, label=k)
    ax.set_xticks(range(len(parts))); ax.set_xticklabels(parts, fontsize=9)
    ax.set_ylim(0, 80); ax.set_title("уровни: отскок и пробой по половинам, %", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper right")
    fig.suptitle("К уровню цена возвращается чуть чаще, чем к полосе, сдвинутой на 1.5–4 ATR, "
                 "но исход касания одинаковый:\nотскок примерно в 59% случаев и там, и там",
                 color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(VIZ / "forward.png", dpi=130, facecolor=SURF)
    plt.close(fig)


# ---------------------------------------------------------------- страница разметки

PAGE_HEAD = """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Разметка уровней — на оценку (H99)</title>
<style>
:root { --paper:#f6f4ef; --panel:#fffefb; --ink:#15233b; --ink2:#4a5568; --ink3:#7a8391; --rule:#e2ddd2;
        --up:#2a78d6; --down:#eb6834; --ok:#2f8f5b; --no:#d1433d;
        --f:"IBM Plex Sans","Segoe UI",system-ui,-apple-system,sans-serif; }
* { box-sizing:border-box; }
body { margin:0; background:var(--paper); color:var(--ink); font-family:var(--f); font-size:15px; line-height:1.5; }
header, main, footer { max-width:1240px; margin:0 auto; padding:0 20px; }
header { padding-top:22px; }
h1 { font-size:21px; margin:0 0 6px; }
p { margin:6px 0; color:var(--ink2); max-width:88ch; }
ol, ul { color:var(--ink2); max-width:88ch; }
main { padding-bottom:60px; }
.bar { position:sticky; top:0; z-index:5; background:var(--paper); border-bottom:1px solid var(--rule);
       padding:10px 0; display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
select, button { font:inherit; color:var(--ink); background:var(--panel); border:1px solid var(--rule);
                 border-radius:7px; padding:6px 10px; cursor:pointer; }
button:hover, select:hover { border-color:var(--ink3); }
button.ok { border-color:var(--ok); color:var(--ok); background:#eef7f1; }
button.no { border-color:var(--no); color:var(--no); background:#fdf0ef; }
button.hm { border-color:var(--ink3); color:var(--ink2); }
button.sm { padding:3px 8px; font-size:13px; }
.count { color:var(--ink3); margin-left:auto; font-size:14px; }
.card { background:var(--panel); border:1px solid var(--rule); border-radius:12px; padding:14px; margin:16px 0; }
.head { display:flex; gap:12px; flex-wrap:wrap; align-items:baseline; margin-bottom:8px; }
.head b { font-size:16px; }
.tag { font-size:13px; color:var(--ink3); }
canvas { width:100%; height:430px; display:block; cursor:crosshair; }
.lv { display:flex; gap:8px; align-items:center; flex-wrap:wrap; padding:5px 0; border-top:1px dashed var(--rule); }
.lv .txt { font-size:14px; }
.lv .num { display:inline-block; min-width:22px; text-align:center; border:1px solid var(--rule); border-radius:6px;
           padding:1px 4px; font-size:13px; color:var(--ink2); }
.mine { margin-top:8px; font-size:14px; color:var(--ink2); }
.mine .row { display:flex; gap:8px; align-items:center; padding:3px 0; }
textarea { width:100%; min-height:48px; font:inherit; font-size:14px; color:var(--ink); background:var(--panel);
           border:1px solid var(--rule); border-radius:8px; padding:7px 9px; margin-top:8px; resize:vertical; }
footer { padding-bottom:50px; color:var(--ink3); font-size:13px; }
.warn { background:#fff8e8; border:1px solid #e8d9ae; border-radius:10px; padding:10px 12px; margin:12px 0; }
</style>
</head>
<body>
<header>
<h1>Разметка уровней — на оценку (гипотеза H99)</h1>
<p>Задача — понять, насколько одинаково мы называем уровнем одно и то же. Ниже 40 отрезков по 1–2 месяца
<b>часовых</b> свечей по 7 основным бумагам и серебру (фьючерс SILV). На каждом отрезке отмечены <b>все</b> уровни,
которые нашёл мой код: <b>пунктирная линия</b> — узкий уровень, <b>серая полоса</b> — зона. Оценка уровня делается
на момент <b>последней свечи отрезка</b>: ни код, ни вы будущего здесь не видите — поэтому отрезки длинные.</p>
<p><b>Что нужно сделать.</b> По каждому отмеченному уровню нажать «согласен / не согласен / не уверен».
И там, где уровень видите вы, а я его не отметил, — поставить свой: <b>щелчок по графику</b> ставит линию,
<b>протяжка мышью вверх-вниз</b> ставит зону. Свои уровни можно удалять. Если хочется что-то дописать словами —
есть поле «замечание» под графиком.</p>
<p><b>Как уровень размечает код</b> (это и есть предмет сравнения): опорные вершины и впадины ищутся зигзагом с
порогом 2.5 и 5 ATR (два масштаба), и каждая точка весит тем больше, чем крупнее соседние колена зигзага. Дальше
точки размазываются по цене колоколом шириной «допуска» (0.4 ATR, но не меньше 1.5% размаха цен на отрезке), и
уровни — это вершины получившейся плотности: цены, около которых вершин и впадин больше всего. Соседние уровни
разнесены не меньше чем на 1.5 ATR, на отрезок берётся не больше пяти. Уровень остаётся, только если опорных точек
не меньше двух, они разнесены не меньше чем на двое суток, между ними цена уходила от уровня не меньше чем на
1.5 ATR, а касаний полосы не меньше двух. В подписи к уровню: сколько касаний, на сколько ATR цена отходила после
касания и во сколько раз в полосе уровня больше объёма, чем по соседним ±2% цены (определение объёмного уровня из
H40). Сам вертикальный объём в этом прогоне не рисуется — как вы и ответили в плане.</p>
<div class="warn">Оценки сохраняются в браузере (можно закрыть и вернуться). Когда закончите — кнопка
<b>«скачать разметку»</b> сохранит один файл; его нужно прислать в группу, дальше я посчитаю совпадение
автоматически (скрипт готов).</div>
</header>
<main>
<div class="bar">
  <select id="tk"></select>
  <select id="todo"><option value="">все отрезки</option><option value="1">только незаполненные</option></select>
  <select id="agg"><option value="1">часовые свечи</option><option value="4">по 4 часа</option></select>
  <button id="dl">скачать разметку</button>
  <span class="count" id="cnt"></span>
</div>
<div id="list"></div>
</main>
<footer id="foot"></footer>
<script>
const DATA = /*DATA*/;
</script>
<script>
"""

PAGE_JS = r"""
const KEY = "h99-marks";
const st = JSON.parse(localStorage.getItem(KEY) || '{"v":{},"own":{},"note":{}}');
st.v = st.v || {}; st.own = st.own || {}; st.note = st.note || {};
const save = () => localStorage.setItem(KEY, JSON.stringify(st));
const up = "#2a78d6", down = "#eb6834", ink = "#15233b", grid = "#ebe7de", mine = "#2a78d6";
const fmt = v => v >= 500 ? v.toFixed(0) : (v >= 20 ? v.toFixed(2) : v.toFixed(3));

function agg(s, k) {
  if (k === 1) return {t: s.t, o: s.o, h: s.h, l: s.l, c: s.c};
  const t = [], o = [], h = [], l = [], c = [];
  for (let i = 0; i < s.c.length; i += k) {
    const j = Math.min(i + k, s.c.length);
    t.push(s.t[i]); o.push(s.o[i]); c.push(s.c[j - 1]);
    h.push(Math.max(...s.h.slice(i, j))); l.push(Math.min(...s.l.slice(i, j)));
  }
  return {t, o, h, l, c};
}

function geom(cv, b, s) {
  const w = cv.clientWidth, ht = cv.clientHeight, L = 58, R = 72, T = 14, B = 26, n = b.c.length;
  let lo = Math.min(...b.l), hi = Math.max(...b.h);
  for (const v of s.levels) { lo = Math.min(lo, v.lo); hi = Math.max(hi, v.hi); }
  for (const v of (st.own[s.id] || [])) { lo = Math.min(lo, v.lo); hi = Math.max(hi, v.hi); }
  const pad = (hi - lo) * 0.05; lo -= pad; hi += pad;
  return {w, ht, L, R, T, B, n, lo, hi,
          px: i => L + (i + 0.5) * (w - L - R) / n,
          py: v => T + (hi - v) * (ht - T - B) / (hi - lo),
          val: y => hi - (y - T) * (hi - lo) / (ht - T - B)};
}

function draw(cv, s, k, prev) {
  const b = agg(s, k), g = geom(cv, b, s);
  const dpr = window.devicePixelRatio || 1;
  cv.width = g.w * dpr; cv.height = g.ht * dpr;
  const x = cv.getContext("2d"); x.scale(dpr, dpr); x.clearRect(0, 0, g.w, g.ht);
  x.strokeStyle = grid; x.fillStyle = "#7a8391"; x.font = "11px system-ui"; x.lineWidth = 1;
  for (let i = 0; i <= 5; i++) {
    const v = g.lo + (g.hi - g.lo) * i / 5, y = Math.round(g.py(v)) + 0.5;
    x.beginPath(); x.moveTo(g.L, y); x.lineTo(g.w - g.R, y); x.stroke();
    x.fillText(fmt(v), 6, y + 4);
  }
  const step = Math.max(1, Math.round(g.n / 9));
  for (let i = 0; i < g.n; i += step) x.fillText(b.t[i].slice(0, 8), g.px(i) - 20, g.ht - 7);
  const bw = Math.max(1.1, (g.w - g.L - g.R) / g.n * 0.68);
  for (let i = 0; i < g.n; i++) {
    const col = b.c[i] >= b.o[i] ? up : down;
    x.strokeStyle = col; x.fillStyle = col;
    x.beginPath(); x.moveTo(g.px(i), g.py(b.h[i])); x.lineTo(g.px(i), g.py(b.l[i])); x.stroke();
    const y0 = g.py(Math.max(b.o[i], b.c[i])), y1 = g.py(Math.min(b.o[i], b.c[i]));
    x.fillRect(g.px(i) - bw / 2, y0, bw, Math.max(1, y1 - y0));
  }
  s.levels.forEach((v, n) => {
    const y = g.py(v.price), v0 = g.py(v.hi), v1 = g.py(v.lo);
    const col = st.v[s.id + "#" + n] === "1" ? "#2f8f5b" : st.v[s.id + "#" + n] === "0" ? "#d1433d" : ink;
    if (v.kind === "zone") {
      x.fillStyle = col + "22"; x.fillRect(g.L, v0, g.w - g.L - g.R, Math.max(2, v1 - v0));
      x.strokeStyle = col; x.setLineDash([2, 3]); x.lineWidth = 1;
      x.beginPath(); x.moveTo(g.L, v0); x.lineTo(g.w - g.R, v0); x.moveTo(g.L, v1); x.lineTo(g.w - g.R, v1); x.stroke();
    } else {
      x.strokeStyle = col; x.setLineDash([6, 4]); x.lineWidth = 1.3;
      x.beginPath(); x.moveTo(g.L, y); x.lineTo(g.w - g.R, y); x.stroke();
    }
    x.setLineDash([]); x.fillStyle = col; x.font = "12px system-ui";
    x.fillText(`${n + 1} · ${fmt(v.price)}`, g.w - g.R + 6, y + 4);
  });
  (st.own[s.id] || []).forEach((v, n) => {
    const y0 = g.py(v.hi), y1 = g.py(v.lo);
    x.strokeStyle = mine; x.lineWidth = 1.6;
    if (v.kind === "zone") {
      x.fillStyle = mine + "26"; x.fillRect(g.L, y0, g.w - g.L - g.R, Math.max(2, y1 - y0));
      x.beginPath(); x.moveTo(g.L, y0); x.lineTo(g.w - g.R, y0); x.moveTo(g.L, y1); x.lineTo(g.w - g.R, y1); x.stroke();
    } else {
      x.beginPath(); x.moveTo(g.L, y0); x.lineTo(g.w - g.R, y0); x.stroke();
    }
    x.fillStyle = mine; x.font = "bold 12px system-ui";
    x.fillText(`мой ${n + 1}`, g.w - g.R + 6, g.py((v.lo + v.hi) / 2) + 4);
  });
  if (prev) {
    const y0 = g.py(prev.hi), y1 = g.py(prev.lo);
    x.strokeStyle = mine; x.setLineDash([3, 3]); x.lineWidth = 1;
    x.beginPath(); x.moveTo(g.L, y0); x.lineTo(g.w - g.R, y0); x.moveTo(g.L, y1); x.lineTo(g.w - g.R, y1); x.stroke();
    x.setLineDash([]);
  }
  return g;
}

function lvText(v, s) {
  const kind = v.kind === "zone" ? `зона ${fmt(v.lo)} – ${fmt(v.hi)} (${v.width_atr} ATR)` : `линия ${fmt(v.price)}`;
  const vol = (v.vol_x === null || v.vol_x === undefined || isNaN(v.vol_x)) ? "" : ` · объём ×${v.vol_x}`;
  return `${kind} · касаний ${v.touches} · отход ${v.react_atr} ATR · подход ${v.side}${vol}`;
}

function card(s) {
  const d = document.createElement("div"); d.className = "card";
  d.innerHTML = `<div class="head"><b>${s.name}</b>
    <span class="tag">${s.start} — ${s.end} · ${s.months} мес. · ${s.n} часовых свечей · ATR ${fmt(s.atr)}</span>
    <span class="tag">уровней найдено: ${s.levels.length}</span></div><canvas></canvas>
    <div class="lvs"></div><div class="mine"></div>
    <textarea placeholder="замечание по этому отрезку (не обязательно)"></textarea>`;
  const cv = d.querySelector("canvas"), lvs = d.querySelector(".lvs"), my = d.querySelector(".mine");
  const k = () => +document.getElementById("agg").value;
  let geo = null, prev = null;
  const redraw = () => { geo = draw(cv, s, k(), prev); };

  s.levels.forEach((v, n) => {
    const id = s.id + "#" + n;
    const row = document.createElement("div"); row.className = "lv";
    row.innerHTML = `<span class="num">${n + 1}</span><span class="txt">${lvText(v, s)}</span>
      <button class="sm" data-v="1">согласен</button><button class="sm" data-v="0">не согласен</button>
      <button class="sm" data-v="?">не уверен</button>`;
    const show = () => row.querySelectorAll("button").forEach(b => {
      b.className = "sm" + (st.v[id] === b.dataset.v ? (b.dataset.v === "1" ? " ok" : b.dataset.v === "0" ? " no" : " hm") : "");
    });
    row.querySelectorAll("button").forEach(b => b.onclick = () => {
      st.v[id] = st.v[id] === b.dataset.v ? undefined : b.dataset.v;
      if (st.v[id] === undefined) delete st.v[id];
      save(); show(); redraw(); counter();
    });
    show(); lvs.appendChild(row);
  });

  const showMine = () => {
    const own = st.own[s.id] || [];
    my.innerHTML = own.length ? "<b>мои уровни:</b>" : `<span class="tag">своих уровней нет — щелчок по графику
      ставит линию, протяжка мышью вверх-вниз ставит зону</span>`;
    own.forEach((v, n) => {
      const r = document.createElement("div"); r.className = "row";
      r.innerHTML = `<span class="num">мой ${n + 1}</span>
        <span>${v.kind === "zone" ? `зона ${fmt(v.lo)} – ${fmt(v.hi)}` : `линия ${fmt(v.price)}`}</span>
        <button class="sm">убрать</button>`;
      r.querySelector("button").onclick = () => {
        st.own[s.id].splice(n, 1); save(); showMine(); redraw(); counter();
      };
      my.appendChild(r);
    });
  };
  showMine();

  let y0 = null;
  cv.onmousedown = e => { y0 = e.offsetY; };
  cv.onmousemove = e => {
    if (y0 === null || !geo) return;
    const a = geo.val(y0), b = geo.val(e.offsetY);
    prev = {lo: Math.min(a, b), hi: Math.max(a, b)}; redraw();
  };
  cv.onmouseleave = () => { if (y0 !== null) { y0 = null; prev = null; redraw(); } };
  cv.onmouseup = e => {
    if (y0 === null || !geo) return;
    const a = geo.val(y0), b = geo.val(e.offsetY);
    const lo = Math.min(a, b), hi = Math.max(a, b);
    const zone = Math.abs(e.offsetY - y0) > 4;
    const r = p => +p.toPrecision(7);
    (st.own[s.id] = st.own[s.id] || []).push(zone
      ? {kind: "zone", lo: r(lo), hi: r(hi), price: r((lo + hi) / 2)}
      : {kind: "line", lo: r(lo), hi: r(lo), price: r(lo)});
    y0 = null; prev = null; save(); showMine(); redraw(); counter();
  };

  const ta = d.querySelector("textarea");
  ta.value = st.note[s.id] || "";
  ta.oninput = () => { st.note[s.id] = ta.value; save(); };

  requestAnimationFrame(redraw);
  new ResizeObserver(() => redraw()).observe(cv);
  return d;
}

function done(s) {
  const all = s.levels.every((v, n) => st.v[s.id + "#" + n] !== undefined);
  return s.levels.length ? all : true;
}

function counter() {
  const segs = DATA.segs;
  const d = segs.filter(done).length;
  const n = segs.reduce((a, s) => a + s.levels.length, 0);
  const got = Object.keys(st.v).length;
  const own = Object.values(st.own).reduce((a, v) => a + v.length, 0);
  document.getElementById("cnt").textContent =
    `отрезков заполнено ${d} из ${segs.length} · уровней оценено ${got} из ${n} · своих уровней ${own}`;
}

function render() {
  const tk = document.getElementById("tk").value, todo = document.getElementById("todo").value;
  const list = document.getElementById("list"); list.innerHTML = "";
  DATA.segs.filter(s => (!tk || s.tk === tk) && (!todo || !done(s))).forEach(s => list.appendChild(card(s)));
  counter();
}

const sel = document.getElementById("tk");
sel.innerHTML = `<option value="">все инструменты</option>` +
  [...new Set(DATA.segs.map(s => s.tk))].map(t => `<option value="${t}">${
    DATA.segs.find(s => s.tk === t).name}</option>`).join("");
["tk", "todo", "agg"].forEach(id => document.getElementById(id).onchange = render);
document.getElementById("dl").onclick = () => {
  const out = {code: "H99", kind: "разметка уровней", by: "Тимур", at: new Date().toISOString(),
               verdicts: st.v, own: st.own, notes: st.note, segments: DATA.segs.length};
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: "application/json"}));
  a.download = "h99_levels_timur.json"; a.click();
};
document.getElementById("foot").textContent = DATA.foot;
render();
</script>
</body>
</html>
"""


def page(segs: list[dict]):
    foot = (f"H99, сборка {pd.Timestamp.utcnow():%d.%m.%Y}: отрезков {len(segs)}, "
            f"уровней {sum(len(s['levels']) for s in segs)}, инструментов {len({s['tk'] for s in segs})}. "
            "Разметка кода — scripts/h99_levels.py, сравнение — scripts/h99_compare.py.")
    data = json.dumps({"segs": segs, "foot": foot}, ensure_ascii=False, separators=(",", ":"))
    (VIZ / "levels.html").write_text(PAGE_HEAD.replace("/*DATA*/", data) + PAGE_JS, encoding="utf-8")
    (VIZ / "segments.json").write_text(json.dumps(
        {"code": "H99", "segs": [{k: v for k, v in s.items() if k not in ("t", "o", "h", "l", "c")} for s in segs]},
        ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- отчёт

def report(segs: list[dict], lv: pd.DataFrame, fw: pd.DataFrame) -> str:
    t = fw[fw["touched"]]
    def sh(sort, k):
        s = t[t["sort"] == sort]["outcome"].value_counts(normalize=True) * 100
        return s.get(k, 0.0)
    touched = fw.groupby("sort")["touched"].mean() * 100
    half = fw["year"].median()
    out = [
        f"| инструмент | отрезков | уровней | линий | зон | ширина, ATR | касаний |",
        "|---|---|---|---|---|---|---|",
    ]
    for tk in INSTRUMENTS:
        p = lv[lv["tk"] == tk]
        out.append(f"| {NAMES[tk]} | {p['seg'].nunique()} | {len(p)} | {(p['kind'] == 'line').sum()} | "
                   f"{(p['kind'] == 'zone').sum()} | {p['width_atr'].median():.2f} | {p['touches'].median():.0f} |")
    tbl = "\n".join(out)
    yr = lv.groupby("year").agg(отрезков=("seg", "nunique"), уровней=("no", "size"),
                                ширина=("width_atr", "median"), касаний=("touches", "median"))
    yr["на отрезок"] = (yr["уровней"] / yr["отрезков"]).round(1)
    yrs = "\n".join([f"| {y} | {r['отрезков']:.0f} | {r['уровней']:.0f} | {r['на отрезок']} | {r['ширина']:.2f} | "
                     f"{r['касаний']:.0f} |" for y, r in yr.iterrows()])
    fwd = []
    for p, name in [(fw["year"] <= half, f"1-я половина (≤{int(half)})"), (fw["year"] > half, f"2-я половина (>{int(half)})")]:
        a, b = fw[p & (fw["sort"] == "уровень")], fw[p & (fw["sort"] == "сдвинутая полоса")]
        ta, tb = a[a["touched"]], b[b["touched"]]
        f = lambda s, k: (s["outcome"] == k).mean() * 100 if len(s) else 0.0
        fwd.append(f"| {name} | {len(a)} | {a['touched'].mean() * 100:.0f} | {b['touched'].mean() * 100:.0f} | "
                   f"{f(ta, 'отскок'):.0f} | {f(tb, 'отскок'):.0f} | {f(ta, 'пробой'):.0f} | {f(tb, 'пробой'):.0f} |")
    stats = {
        "segs": len(segs), "levels": len(lv), "lines": int((lv["kind"] == "line").sum()),
        "zones": int((lv["kind"] == "zone").sum()), "per_seg": len(lv) / len(segs),
        "width": lv["width_atr"].median(), "touches": lv["touches"].median(),
        "vol_x": lv["vol_x"].median(), "vol_hi15": (lv["vol_x"] >= 1.5).mean() * 100,
        "vol_lo": (lv["vol_x"] < 1).mean() * 100, "max_lv": int(lv.groupby("seg").size().max()),
        "swing": lv["swing_atr"].median(),
        "bounce_h1": (t[(t["sort"] == "уровень") & (t["year"] <= half)]["outcome"] == "отскок").mean() * 100,
        "bounce_h2": (t[(t["sort"] == "уровень") & (t["year"] > half)]["outcome"] == "отскок").mean() * 100,
        "cand": int(fw["seg"].nunique()), "fw_lv": int((fw["sort"] == "уровень").sum()),
        "touch_lv": touched.get("уровень", 0), "touch_rnd": touched.get("сдвинутая полоса", 0),
        "bounce_lv": sh("уровень", "отскок"), "bounce_rnd": sh("сдвинутая полоса", "отскок"),
        "break_lv": sh("уровень", "пробой"), "break_rnd": sh("сдвинутая полоса", "пробой"),
        "months1": int((lv.drop_duplicates("seg")["months"] == 1).sum()),
    }
    text = f"""# Общее понимание «уровня»: подборка отрезков с разметкой на оценку (H99, план 24.11)

Проверка из банка гипотез (Тимур): «чтобы на основе разметки графика я мог оценить, насколько одинаково мы
определяем уровень». Здесь не прибыль, а **разметка**: код размечает уровни на отрезках, автор на тех же
графиках говорит «согласен / не согласен» и ставит свои уровни там, где видит их сам.

Считалось по подтверждённому плану и ответам автора (24.11): **40 отрезков по 1–2 месяца часовых свечей**, на
каждом размечены **все** найденные уровни; уровень может быть и линией, и зоной; бумаги — те же, что в H98
(SBER, GAZP, LKOH, ROSN, GMKN, NVTK, TATN) и серебро (фьючерс SILV); вертикальный объём в первом прогоне не
рисуется (считается как подтверждение и пишется в подписи к уровню).

**Правило отрезка.** Уровень определяется на момент последней свечи отрезка — внутри отрезка будущего не видно ни
коду, ни смотрящему. Поэтому отрезки длинные: {stats['months1']} отрезков по месяцу и {stats['segs'] - stats['months1']}
по два месяца, от {min(s['n'] for s in segs)} до {max(s['n'] for s in segs)} часовых свечей каждый.

**Определение уровня в коде** (предмет сравнения): опорные вершины и впадины — зигзаг с порогом 2.5 и 5 ATR (два
масштаба); каждая точка весит тем больше, чем крупнее меньшее из соседних колен зигзага. Точки размазываются по цене
колоколом шириной «допуска» (0.4 ATR, но не меньше 1.5% размаха цен отрезка), и уровни — это вершины получившейся
плотности: цены, около которых вершин и впадин больше всего. Уровни разносятся друг от друга не меньше чем на 1.5 ATR
(и не меньше 7% размаха), на отрезок берётся не больше пяти. Полоса уровня — от нижней до верхней опорной точки
пучка: узкая — линия, широкая — зона. Уровень остаётся, только если опорных точек не меньше двух, они разнесены не
меньше чем на 48 часов, между ними цена уходила от полосы не меньше чем на 1.5 ATR (и 10% размаха), а касаний полосы
(эпизодов, разделённых паузой не меньше 24 часов) не меньше двух. В подписи к уровню: число касаний, отход цены после
касания в ATR и во сколько раз в полосе уровня больше объёма, чем по соседним ±2% цены (объёмное определение из H40).
Отрезки подобраны ровно по годам (3–4 на год) и поровну очевидных и спорных — по силе лучшего уровня.

Расчёт: `scripts/h99_levels.py`; сравнение с разметкой автора — `scripts/h99_compare.py` (ждёт присланного файла).

{MARK[0]}
## Вывод

**Страница разметки готова: {stats['segs']} отрезков (по 5 на инструмент, 3–4 на каждый год с 2016 по 2026),
уровней {stats['levels']} — {stats['lines']} линий и {stats['zones']} зон, в среднем {stats['per_seg']:.1f} на отрезок.
Итог гипотезы — «ждёт разметки автора»: критерий плана (согласие ≥ 70% или медианное расхождение ≤ 0.5 ATR)
считается только по присланному файлу.**

* **Страница** — [h99/levels.html](h99/levels.html): открывается двойным щелчком, без интернета и входа куда-либо;
  по каждому уровню — «согласен / не согласен / не уверен», щелчок по графику ставит свою линию, протяжка мышью —
  свою зону, есть поле для замечаний и переключатель «часовые свечи / по 4 часа»; кнопка «скачать разметку» отдаёт
  один файл.
* **Сколько уровней выходит.** {stats['per_seg']:.1f} уровня на отрезок (от 1 до {stats['max_lv']}), медианная ширина
  {stats['width']:.2f} ATR, медианное число касаний {stats['touches']:.0f}, между касаниями цена уходила от уровня в
  среднем на {stats['swing']:.1f} ATR. Зон заметно больше, чем линий ({stats['zones']} против {stats['lines']}): на
  часовых свечах точного совпадения цены почти не бывает.
* **Мой уровень — это не объёмный уровень H40, и это главное на сегодня.** Объём в полосе уровня — медиана
  ×{stats['vol_x']:.2f} к соседним ±2% цены, то есть **как у соседних цен или меньше**: ниже единицы у
  {stats['vol_lo']:.0f}% уровней, выше ×1.5 только у {stats['vol_hi15']:.0f}%. Причина простая: цена разворачивается
  там, где она проводит мало времени, а объём копится там, где она стоит. Значит «уровень по касаниям» (эта разметка)
  и «уровень по объёму» (H40, на нём считалась H98) — **разные цены**, и спорить о «правильном уровне» без этого
  различения бессмысленно. Это первое, что стоит обсудить с автором.
* **Проверка вперёд: разметка почти ничего не обещает.** На всех {stats['cand']} отрезках-кандидатах
  ({stats['fw_lv']} уровней) за месяц после конца отрезка цена возвращалась к уровню в {stats['touch_lv']:.0f}%
  случаев против {stats['touch_rnd']:.0f}% у той же полосы, сдвинутой по цене на 1.5–4 ATR. Но **исход касания
  одинаковый**: отскок {stats['bounce_lv']:.0f}% против {stats['bounce_rnd']:.0f}%, уход за полосу
  {stats['break_lv']:.0f}% против {stats['break_rnd']:.0f}%. То есть уровень указывает место, где цена чаще бывает,
  но не говорит, что она там развернётся, — это согласуется с H98 (вход по пробою уровня не окупается).
* **Держится во времени.** По годам число уровней на отрезок 1.5–5, ширина 0.34–0.72 ATR, касаний 2–5; по половинам
  истории доля отскоков при касании {stats['bounce_h1']:.0f}% и {stats['bounce_h2']:.0f}% — резких перепадов нет.
{MARK[1]}

## Что дальше

1. Тимур заполняет страницу и присылает файл `h99_levels_timur.json` в группу.
2. `python scripts/h99_compare.py reports/h99/h99_levels_timur.json` — доля согласия по инструментам, годам и видам
   уровня; для каждого его уровня — расстояние до ближайшего моего в ATR; проверка критерия плана.
3. По расхождениям уточняем определение уровня и переносим его в H98 (вход после пробоя) и H40 (признак модели).

## Разметка по инструментам

{tbl}

## По годам

| год | отрезков | уровней | на отрезок | ширина, ATR | касаний |
|---|---|---|---|---|---|
{yrs}

## Проверка уровней вперёд (месяц после конца отрезка, все 1800+ отрезков-кандидатов)

| половина истории | уровней | снова коснулись, % | то же у сдвинутой полосы | отскок, % | то же у сдвинутой | пробой, % | то же у сдвинутой |
|---|---|---|---|---|---|---|---|
{fwd[0]}
{fwd[1]}

## Графики и файлы

* `h99/examples.png` — по одному отрезку на инструмент: свечи и мои уровни;
* `h99/years.png` — уровней на отрезок, ширина, касания и объём в полосе по годам;
* `h99/forward.png` — возвраты к уровню, отскоки и пробои против сдвинутой полосы, по половинам истории;
* `h99/levels.html` — страница разметки для автора; `h99/segments.json` — моя разметка машинно;
* `reports/h99/levels.csv` — все уровни выбранных отрезков; `reports/h99/forward.csv` — проверка вперёд;
  `reports/h99/segments.csv` — отрезки.
"""
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-charts", action="store_true")
    a = ap.parse_args(argv)
    REP.mkdir(parents=True, exist_ok=True)
    VIZ.mkdir(parents=True, exist_ok=True)
    segs, lv, fw = build()
    print(f"отрезков {len(segs)}, уровней {len(lv)}, проверка вперёд: строк {len(fw)}", flush=True)
    lv.to_csv(REP / "levels.csv", index=False)
    fw.to_csv(REP / "forward.csv", index=False)
    pd.DataFrame([{k: s[k] for k in ("id", "tk", "months", "start", "end", "n", "atr", "clarity")}
                  | {"levels": len(s["levels"])} for s in segs]).to_csv(REP / "segments.csv", index=False)
    page(segs)
    if not a.no_charts:
        viz_examples(segs)
        viz_years(lv, segs)
        viz_forward(fw)
    DOC.write_text(report(segs, lv, fw), encoding="utf-8")
    print(f"готово: {DOC.relative_to(ROOT)}, страница {(VIZ / 'levels.html').relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
