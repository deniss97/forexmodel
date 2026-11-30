"""H98 (план 24.11): вход после пробоя уровня, когда цена прошла от уровня ещё немного (0.25% / 0.5% / 0.5 / 1 ATR).

Идея Тимура: входить не в момент пробоя, а после того, как цена отошла от уровня, — чтобы не брать ложные пробои,
где цена выглянула за уровень и сразу вернулась.

Данные:
  * 7 основных бумаг (SBER, GAZP, LKOH, ROSN, GMKN, NVTK, TATN) — часовые свечи data/derived/hourly/<БУМАГА>.parquet,
    профиль объёма по уровням цены из минуток data/derived/h40_levels_min/<БУМАГА>.parquet (scripts/h40_levels_min.py);
  * серебро — фьючерс Мосбиржи SILV (склейка ближних контрактов, data/raw/moex/SILV_1m_fut.csv): у спота XAGUSD
    объёма нет, а без объёма уровень по H40 не построить. Часовые свечи и профиль собирает `--prep`
    (data/derived/h98/SILVF_hourly.parquet, SILVF_levels.parquet) — минутки читаются потоком, чанками.

Уровни — как в H40 (ответ автора в плане): шаг 0.1% цены (номер = floor(log(цена) / log(1.001))), профиль по прошлым
N = 20 торговым дням, «большой уровень» — локальный максимум сглаженного профиля, где объём в X = 2 раза выше среднего
по соседним ±W = 20 уровням (±2% цены). Профиль пересчитывается на каждый торговый день и только по закрытым дням:
внутри дня будущего не видно.

Вход: на закрытии часа цена оказалась за уровнем (час назад была с другой стороны) — «пробой»; дальше ждём отступа
(0 / 0.25% / 0.5% / 0.5 ATR / 1 ATR от уровня) не дольше 12 часов, вход по рынку на открытии следующего часа.
Если цена вернулась за уровень раньше отступа — вход отменяется. Обе стороны по всем инструментам (ответ автора).

Выходы — одним набором на все инструменты, без подгонки: стоп sl·ATR, трейлинг trail·ATR от лучшей цены после хода
act·ATR, ограничение по времени; вариант «стоп за пробитый уровень» — в сетке устойчивости.

Период (замечание автора к плану): выбор 2021–2023, проверка 2024–2026. Издержки — профиль exchange
(0.2% за круг по акциям, 0.18% по фьючерсу, плата за шорт акций 0.05% за календарную ночь).

Выход: docs/results/h98_levels.md, графики docs/results/h98/*.png, таблицы reports/h98/*.csv.

    python scripts/h98_levels.py --prep          # часовые свечи и профиль серебра из минуток
    python scripts/h98_levels.py                 # расчёт, отчёт и графики
    python scripts/h98_levels.py --no-charts
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from forexmodel.evaluation.experiments import metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
HOURLY = ROOT / "data" / "derived" / "hourly"
LVL_MIN = ROOT / "data" / "derived" / "h40_levels_min"
H98 = ROOT / "data" / "derived" / "h98"
EXP = ROOT / "docs" / "experiments"
REP = ROOT / "reports" / "h98"
DOC = ROOT / "docs" / "results" / "h98_levels.md"
VIZ = ROOT / "docs" / "results" / "h98"
MARK = ("<!-- вывод -->", "<!-- /вывод -->")

STEP = np.log(1.001)
STOCKS = ["SBER", "GAZP", "LKOH", "ROSN", "GMKN", "NVTK", "TATN"]   # 7 основных бумаг (ответ автора)
SILVER = "SILVF"                                                     # фьючерс SILV, склейка ближних контрактов
INSTRUMENTS = STOCKS + [SILVER]
NAMES = {**{t: t for t in STOCKS}, SILVER: "серебро (фьючерс SILV)"}
# издержки за круг (configs/costs/exchange.yaml: комиссия + 2 × проскальзывание) и плата за шорт за ночь
COST = {**{t: 0.20 for t in STOCKS}, SILVER: 0.18}
SHORT_NIGHT = {**{t: 0.05 for t in STOCKS}, SILVER: 0.0}

# уровни как в H40 (scripts/h40_trades.py: --days 20 --x 2 --w 20)
DAYS, X, W, HVN, SPAN = 20, 2.0, 20, 0.0, 60
WAIT = 12                                   # сколько часов ждём отступа после пробоя
# отступ от уровня: (подпись, величина, вид)
DISTS = [("без отступа", 0.0, "pct"), ("0.25%", 0.25, "pct"), ("0.5%", 0.5, "pct"),
         ("0.5 ATR", 0.5, "atr"), ("1 ATR", 1.0, "atr")]
# выходы: основной набор и варианты устойчивости (sl/trail/act в ATR, hours — предел по времени)
EXITS = {
    "ATR 2, трейлинг 2": dict(sl=2.0, trail=2.0, act=1.0, hours=120, at_level=False),
    "ATR 3, трейлинг 3": dict(sl=3.0, trail=3.0, act=1.0, hours=240, at_level=False),
    "стоп за уровень": dict(sl=3.0, trail=2.0, act=1.0, hours=120, at_level=True),
}
MAIN_EXIT = "ATR 2, трейлинг 2"
PERIODS = {"выбор (2021–2023)": ("2021-01-01", "2024-01-01"), "проверка (2024–2026)": ("2024-01-01", "2027-01-01")}
START = "2020-10-01"                        # запас на 20 торговых дней профиля до 2021 года

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2 = "#2a78d6", "#eb6834"


# ---------------------------------------------------------------- данные

def prep_silver() -> None:
    """Часовые свечи и профиль объёма серебра (фьючерс SILV) из минуток — потоком, чанками."""
    H98.mkdir(parents=True, exist_ok=True)
    fh, fl = H98 / f"{SILVER}_hourly.parquet", H98 / f"{SILVER}_levels.parquet"
    if fh.exists() and fl.exists():
        print(f"{SILVER}: уже есть", flush=True)
        return
    src = RAW / "moex" / "SILV_1m_fut.csv"
    bars, prof, rolls = [], [], []
    for ch in pd.read_csv(src, usecols=["time", "open", "high", "low", "close", "volume", "contract"],
                          chunksize=400_000):
        ch = ch[ch["volume"] > 0]
        t = pd.to_datetime(ch["time"])
        h = t.dt.floor("h")
        bars.append(pd.DataFrame({"h": h.to_numpy(), "open": ch["open"].to_numpy(), "high": ch["high"].to_numpy(),
                                  "low": ch["low"].to_numpy(), "close": ch["close"].to_numpy(),
                                  "volume": ch["volume"].to_numpy()})
                    .groupby("h").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                      close=("close", "last"), volume=("volume", "sum")))
        px = (ch["high"] + ch["low"] + ch["close"]).to_numpy() / 3.0   # средняя цена минуты (у фьючерса нет value)
        prof.append(pd.DataFrame({"hour": h.to_numpy(), "b": np.floor(np.log(px) / STEP).astype("int32"),
                                  "vol": ch["volume"].to_numpy()})
                    .groupby(["hour", "b"], sort=False).agg(vol=("vol", "sum"), n=("vol", "size")))
        rolls.append(pd.DataFrame({"date": t.dt.normalize().to_numpy(), "contract": ch["contract"].to_numpy()})
                     .drop_duplicates())
    d = pd.concat(bars)
    d = d.groupby(level=0).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                               close=("close", "last"), volume=("volume", "sum"))
    d.index.name = "h"
    d.to_parquet(fh)
    p = pd.concat(prof).groupby(level=[0, 1]).sum().reset_index().sort_values(["hour", "b"])
    p["vol"] = p["vol"].astype("int64")
    p.to_parquet(fl, index=False)
    r = pd.concat(rolls).drop_duplicates().sort_values("date")
    r.to_csv(H98 / f"{SILVER}_contracts.csv", index=False)
    print(f"{SILVER}: часов {len(d)}, {d.index.min():%Y-%m-%d} — {d.index.max():%Y-%m-%d}, "
          f"строк профиля {len(p)}, контрактов {r['contract'].nunique()}", flush=True)


def bars(tk: str) -> pd.DataFrame:
    """Часовые свечи (сырые цены) + ATR(14 ч), с START."""
    f = (H98 / f"{SILVER}_hourly.parquet") if tk == SILVER else (HOURLY / f"{tk}.parquet")
    d = pd.read_parquet(f).sort_index()
    d = d[d.index >= START]
    c = d["close"]
    tr = pd.concat([d["high"] - d["low"], (d["high"] - c.shift()).abs(), (d["low"] - c.shift()).abs()], axis=1).max(1)
    d["atr"] = tr.rolling(14, min_periods=7).mean()
    d["date"] = d.index.normalize()
    return d


def profile(tk: str) -> pd.DataFrame:
    """Профиль объёма по уровням цены, свёрнутый по дням: (день, уровень, объём)."""
    f = (H98 / f"{SILVER}_levels.parquet") if tk == SILVER else (LVL_MIN / f"{tk}.parquet")
    d = pd.read_parquet(f, columns=["hour", "b", "vol"])
    d = d[d["hour"] >= pd.Timestamp(START) - pd.Timedelta(days=90)]
    d["date"] = pd.to_datetime(d["hour"]).dt.normalize()
    return d.groupby(["date", "b"], as_index=False)["vol"].sum()


# ---------------------------------------------------------------- уровни

def big_levels(prof: np.ndarray, x: float, w: int, hvn: float) -> np.ndarray:
    """Локальные максимумы сглаженного профиля, которые в x раз выше среднего по соседним ±w уровням (как в H40)."""
    s = np.convolve(prof, np.ones(3) / 3, mode="same")
    if s.max() <= 0:
        return np.zeros(len(s), bool)
    k = np.ones(2 * w + 1)
    near = np.convolve(s, k, mode="same") / np.convolve(np.ones(len(s)), k, mode="same")
    peak = np.r_[False, (s[1:-1] >= s[:-2]) & (s[1:-1] >= s[2:]), False]
    return peak & (s >= x * np.maximum(near, 1e-9)) & (s >= hvn * s.max())


def day_levels(d: pd.DataFrame, prof: pd.DataFrame, days: int = DAYS, x: float = X, w: int = W,
               hvn: float = HVN, span: int = SPAN) -> dict[pd.Timestamp, np.ndarray]:
    """На каждый торговый день — уровни (номера корзин) по профилю прошлых `days` закрытых дней вокруг закрытия."""
    dates = pd.DatetimeIndex(np.unique(d["date"].to_numpy()))
    close_by_day = d.groupby("date")["close"].last()
    pdays = pd.DatetimeIndex(np.unique(prof["date"].to_numpy()))
    pi = pd.Series(np.arange(len(pdays)), index=pdays)
    pr = prof.sort_values("date")
    di = pi.loc[pr["date"]].to_numpy()
    pb, pv = pr["b"].to_numpy(np.int64), pr["vol"].to_numpy(np.float64)
    start = np.searchsorted(di, np.arange(len(pdays) + 1))
    out = {}
    for day in dates:
        k = int(pdays.searchsorted(day, "left"))          # первый день профиля, который уже >= текущего
        if k < days:
            continue
        prev = close_by_day.loc[:day - pd.Timedelta(seconds=1)]
        if prev.empty:
            continue
        b_c = int(np.floor(np.log(float(prev.iloc[-1])) / STEP))
        b_lo, b_hi = b_c - span, b_c + span
        a, z = start[k - days], start[k]
        b, v = pb[a:z], pv[a:z]
        keep = (b >= b_lo) & (b <= b_hi)
        arr = np.zeros(2 * span + 1)
        np.add.at(arr, b[keep] - b_lo, v[keep])
        big = big_levels(arr, x, w, hvn)
        out[day] = (np.flatnonzero(big) + b_lo).astype(np.int64)
    return out


def price_of(b: np.ndarray | int):
    return np.exp((np.asarray(b) + 0.5) * STEP)


# ---------------------------------------------------------------- сделки

def simulate(d: pd.DataFrame, lv: dict, tk: str, dist: float, kind: str, exit_cfg: dict,
             wait: int = WAIT) -> pd.DataFrame:
    """Пробой уровня + отступ dist (в % или ATR) → вход на следующем часе; выход одним набором правил."""
    op, hi, lo, cl = (d[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    atr = d["atr"].to_numpy(float)
    idx = d.index
    dates = d["date"].to_numpy()
    sl, trail, act, hours, at_level = (exit_cfg[k] for k in ("sl", "trail", "act", "hours", "at_level"))
    cost, night = COST[tk], SHORT_NIGHT[tk]
    armed: dict[tuple[int, int], tuple[int, float, float]] = {}      # (уровень, сторона) -> (час, цена уровня, ATR)
    trades, pos = [], None
    for i in range(1, len(idx)):
        if not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        # ---- выход из позиции по текущей свече
        if pos is not None:
            side, e_i, e_p, a0, stop, best, lvl = pos
            reason, x_p = None, None
            if side > 0:
                if lo[i] <= stop:
                    reason, x_p = "стоп", min(op[i], stop)
                else:
                    best = max(best, hi[i])
                    if best - e_p >= act * a0:
                        stop = max(stop, best - trail * a0)
            else:
                if hi[i] >= stop:
                    reason, x_p = "стоп", max(op[i], stop)
                else:
                    best = min(best, lo[i])
                    if e_p - best >= act * a0:
                        stop = min(stop, best + trail * a0)
            if reason is None and i - e_i >= hours:
                reason, x_p = "время", cl[i]
            if reason is None and i == len(idx) - 1:
                reason, x_p = "конец данных", cl[i]
            if reason is not None:
                gross = side * (x_p / e_p - 1) * 100
                nights = max((idx[i].normalize() - idx[e_i].normalize()).days, 0)
                swap = -night * nights if side < 0 else 0.0
                trades.append({"instrument": tk, "run": "h98", "side": side, "open_dt": idx[e_i],
                               "close_dt": idx[i], "open_price": e_p, "exit_price": x_p, "gross_pct": gross,
                               "profit_pct": gross - cost + swap, "exit_reason": reason, "atr_at_entry": a0,
                               "level": lvl, "hours_held": i - e_i})
                pos = None
            else:
                pos = (side, e_i, e_p, a0, stop, best, lvl)
        # ---- пробои уровней дня: взведение и отмена
        levels = lv.get(dates[i])
        if levels is None or not len(levels):
            armed.clear()
            continue
        lp = price_of(levels)
        for b, p_l in zip(levels, lp):
            for side in (1, -1):
                key = (int(b), side)
                crossed = (cl[i] > p_l >= cl[i - 1]) if side > 0 else (cl[i] < p_l <= cl[i - 1])
                if crossed and key not in armed:
                    armed[key] = (i, float(p_l), float(atr[i]))
        for key in list(armed):
            b, side = key
            i0, p_l, a0 = armed[key]
            if i - i0 > wait or (cl[i] < p_l if side > 0 else cl[i] > p_l):
                del armed[key]                                       # цена вернулась или ждали слишком долго
                continue
            trig = p_l * (1 + side * dist / 100) if kind == "pct" else p_l + side * dist * a0
            if (cl[i] >= trig if side > 0 else cl[i] <= trig):
                del armed[key]
                if pos is None and i + 1 < len(idx):
                    e_p = float(op[i + 1])
                    a_e = float(atr[i])
                    stop = (max(p_l, e_p - sl * a_e) if side > 0 else min(p_l, e_p + sl * a_e)) if at_level else \
                        e_p - side * sl * a_e
                    pos = (side, i + 1, e_p, a_e, stop, e_p, float(p_l))
        # уровни, которых в наборе дня больше нет, снимаем с ожидания
        live = {(int(b), s) for b in levels for s in (1, -1)}
        for key in list(armed):
            if key not in live:
                del armed[key]
    return pd.DataFrame(trades)


# ---------------------------------------------------------------- метрики

def period_metrics(t: pd.DataFrame, period: str, instruments=None) -> dict:
    a, b = PERIODS[period]
    x = t[(t["open_dt"] >= a) & (t["open_dt"] < b)]
    if x.empty:
        return {"сделок": 0}
    return metrics(x, instruments if instruments is not None else sorted(x["instrument"].unique()), period="всё")


def random_trades(d: pd.DataFrame, tk: str, n: int, side_share: float, exit_cfg: dict, rng: np.random.Generator,
                  lo_dt: str, hi_dt: str) -> pd.DataFrame:
    """Столько же сделок в тот же период, но входы в случайные часы (сравнение из плана, шаг 5)."""
    op, hi, lo, cl = (d[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    atr = d["atr"].to_numpy(float)
    idx = d.index
    ok = np.flatnonzero(np.isfinite(atr) & (atr > 0) & (idx >= lo_dt) & (idx < hi_dt))
    ok = ok[ok < len(idx) - 2]
    if not len(ok) or n == 0:
        return pd.DataFrame()
    sl, trail, act, hours = (exit_cfg[k] for k in ("sl", "trail", "act", "hours"))
    cost, night = COST[tk], SHORT_NIGHT[tk]
    starts = rng.choice(ok, size=n, replace=True)
    sides = np.where(rng.random(n) < side_share, 1, -1)
    rows = []
    for i0, side in zip(starts, sides):
        e_p, a0 = float(op[i0 + 1]), float(atr[i0])
        stop, best, e_i = e_p - side * sl * a0, e_p, i0 + 1
        for i in range(e_i + 1, min(e_i + hours + 1, len(idx))):
            if side > 0:
                if lo[i] <= stop:
                    x_p, reason = min(op[i], stop), "стоп"
                    break
                best = max(best, hi[i])
                if best - e_p >= act * a0:
                    stop = max(stop, best - trail * a0)
            else:
                if hi[i] >= stop:
                    x_p, reason = max(op[i], stop), "стоп"
                    break
                best = min(best, lo[i])
                if e_p - best >= act * a0:
                    stop = min(stop, best + trail * a0)
        else:
            i = min(e_i + hours, len(idx) - 1)
            x_p, reason = cl[i], "время"
        gross = side * (x_p / e_p - 1) * 100
        nights = max((idx[i].normalize() - idx[e_i].normalize()).days, 0)
        rows.append({"instrument": tk, "run": "rnd", "side": side, "open_dt": idx[e_i], "close_dt": idx[i],
                     "open_price": e_p, "exit_price": x_p, "gross_pct": gross,
                     "profit_pct": gross - cost + (-night * nights if side < 0 else 0.0), "exit_reason": reason})
    return pd.DataFrame(rows)


def levels_grid(insts: list[str], exits_name: str = "ATR 3, трейлинг 3") -> pd.DataFrame:
    """Сетка устойчивости к разметке уровней: окно профиля и строгость уровня (как в H40)."""
    variants = [("20 дней, X2 (как в H40)", DAYS, X), ("10 дней, X2", 10, X), ("40 дней, X2", 40, X),
                ("20 дней, X1.5", DAYS, 1.5), ("20 дней, X3", DAYS, 3.0)]
    cfg, parts = EXITS[exits_name], []
    for tk in insts:
        d = bars(tk)
        pr = profile(tk)
        for vname, days, x in variants:
            lv = day_levels(d, pr, days=days, x=x)
            for dname, dist, kind in DISTS:
                t = simulate(d, lv, tk, dist, kind, cfg)
                if t.empty:
                    continue
                t["dist"], t["exits"], t["lvl"] = dname, exits_name, vname
                parts.append(t)
            print(f"{tk} · {vname}: уровней в день {np.mean([len(v) for v in lv.values()]):.1f}", flush=True)
        del d, pr
    return pd.concat(parts, ignore_index=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prep", action="store_true", help="собрать часовые свечи и профиль серебра из минуток")
    ap.add_argument("--levels-grid", action="store_true", help="сетка по разметке уровней (окно, строгость)")
    ap.add_argument("--reps", type=int, default=200, help="повторов случайных входов")
    ap.add_argument("--no-charts", action="store_true")
    ap.add_argument("--only", nargs="*", help="считать только эти инструменты (отладка)")
    a = ap.parse_args(argv)
    if a.prep:
        prep_silver()
        return 0
    if a.levels_grid:
        REP.mkdir(parents=True, exist_ok=True)
        g = levels_grid(a.only or INSTRUMENTS)
        g.to_csv(REP / "trades_levels.csv.gz", index=False, compression="gzip")
        print(f"сетка уровней: сделок {len(g)}", flush=True)
        return 0
    REP.mkdir(parents=True, exist_ok=True)
    VIZ.mkdir(parents=True, exist_ok=True)
    insts = a.only or INSTRUMENTS
    parts, counts = [], []
    for tk in insts:
        d = bars(tk)
        lv = day_levels(d, profile(tk))
        nlev = np.mean([len(v) for v in lv.values()]) if lv else 0
        for dname, dist, kind in DISTS:
            for ename, cfg in EXITS.items():
                t = simulate(d, lv, tk, dist, kind, cfg)
                if t.empty:
                    continue
                t["dist"], t["exits"] = dname, ename
                parts.append(t)
        counts.append({"tk": tk, "дней": len(lv), "уровней в день": round(float(nlev), 1),
                       "с": str(d.index.min())[:10], "по": str(d.index.max())[:10]})
        print(f"{tk}: дней {len(lv)}, уровней в день {nlev:.1f}, сделок "
              f"{sum(len(p) for p in parts if p['instrument'].iat[0] == tk)}", flush=True)
        del d, lv
    t = pd.concat(parts, ignore_index=True)
    t.to_csv(REP / "trades.csv.gz", index=False, compression="gzip")
    pd.DataFrame(counts).to_csv(REP / "coverage.csv", index=False)
    json.dump({"reps": a.reps}, open(REP / "run.json", "w"))
    print(f"всего сделок {len(t)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
