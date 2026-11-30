"""H103 «Зоны без объёма: цена проходит их быстро» (идея Тимура, созвон 23.11; план подтверждён 27.11).

Утверждение автора: на профиле объёма есть «пустые» зоны (объёма почти нет) и «плотные» (цена там раньше
задерживалась). При возврате в пустую зону цена «пролетает с неимоверной скоростью», а в плотной снова встаёт.
Отсюда вход: цена вошла в пустую зону — ждём быстрого прохода до следующей плотной зоны.

Ответы автора в плане: окна профиля 5 / 10 / 20 / 60 торговых дней (при волатильном рынке пустые зоны могут
появляться чаще, чем за 20–60 дней); торговать обе стороны, лонг смотреть отдельно; проверять отдельно от H99.

Данные: минутные свечи 7 основных бумаг (SBER, GAZP, LKOH, ROSN, GMKN, NVTK, TATN), 2016–2026; профиль объёма по
уровням цены из минуток — data/derived/h40_levels_min/<бумага>.parquet (scripts/h40_levels_min.py: объём минуты в
уровень её средневзвешенной цены, уровень = шаг 0.1% цены, номер = floor(log(цена) / log(1.001))). Цены сырые, без
поправки на дивиденды: зоны — это реальные цены, на которых стояли сделки, и профиль считается по тем же ценам.

Зоны на каждый торговый день (только по закрытым прошлым дням — внутри дня будущего не видно):
  * профиль за прошлые N дней в полосе ±100 уровней (±10%) от закрытия прошлого дня, обрезанный по пройденным ценам;
  * «пустая» зона — подряд идущие уровни с объёмом ниже 20% медианного по профилю, «плотная» — выше 80-го процентиля;
  * зона идёт в зачёт, если её ширина не меньше 0.3 дневного ATR(14).

Скорость (шаг 3 плана): эпизод — цена (закрытие минуты) вошла в зону снаружи; дальше первая минута, когда цена
оказалась за краем зоны. Проход — выход с противоположной стороны, возврат — с той же. Время — торговые минуты
(ночи и выходные не считаются), не дольше 20 торговых дней; делится на ширину зоны в уровнях, чтобы сравнивать зоны
разной толщины («минут на 0.1% цены»).

Сделки (шаг 4 плана): вход — цена вошла в пустую зону, по открытию следующей минуты, в сторону входа; цель — ближняя
граница следующей плотной зоны по ходу движения; стоп — обратно за тот край пустой зоны, через который вошли; предел
10 торговых дней. Издержки 0.2% за круг, шорт — ещё 0.05% за календарную ночь. В журнале хранится и ход без издержек.

Выход — data/derived/h103/<бумага>_{cross,zones,trades,levels}.parquet; отчёт и графики — scripts/h103_report.py.

    python scripts/h103_voids.py --tk LKOH        # одна бумага
    python scripts/h103_voids.py                  # все семь подряд
"""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RAW = ROOT / "data" / "raw"
LVL = ROOT / "data" / "derived" / "h40_levels_min"
DER = ROOT / "data" / "derived" / "h103"

STEP = np.log(1.001)
TICKERS = ["SBER", "GAZP", "LKOH", "ROSN", "GMKN", "NVTK", "TATN"]
SRC = {"SBER": RAW / "SBER_1m_15-26.csv", "GAZP": RAW / "GAZP_1m_15-26_upd.csv", "LKOH": RAW / "LKOH_1m_15-26.csv"}
WINDOWS = (5, 10, 20, 60)            # окна профиля в торговых днях (ответ автора)
MAIN_WIN = 20                        # окно для таблицы «минуты на уровень» (как в H40/H98)
EMPTY_K = 0.2                        # пустой уровень — ниже 20% медианы профиля
DENSE_Q = 80                         # плотный уровень — выше 80-го процентиля
MINW_ATR = 0.3                       # ширина зоны — не меньше 0.3 дневного ATR
SPAN = 100                           # полоса профиля вокруг цены, уровней (±10%)
MAX_EPI_D = 20                       # эпизод прохода — не дольше 20 торговых дней
HOLD_D = 10                          # сделка — не дольше 10 торговых дней
COST = 0.20                          # % за круг (биржа + проскальзывание, профиль exchange)
SHORT_NIGHT = 0.05                   # плата за шорт за календарную ночь, %
START = "2015-07-01"                 # запас на 60 дней профиля до 2016 года
# Стоп. «край» — буквально по плану: обратно за тот край пустой зоны, через который вошли; вход случается прямо у
# края, поэтому такой стоп стоит в 0.03% от входа и выбивает почти всё — остальные варианты дают правилу шанс.
STOPS = ("край", "край 0.25 ATR", "0.5 ATR", "1 ATR", "без стопа")


def stop_price(e_p: float, edge: float, atr: float, side: int, mode: str) -> float | None:
    if mode == "без стопа":
        return None
    if mode == "край":
        return edge
    if mode == "край 0.25 ATR":
        return edge - side * 0.25 * atr
    return e_p - side * float(mode.split()[0]) * atr


# ---------------------------------------------------------------- данные

def minutes(tk: str) -> pd.DataFrame:
    """Минутки бумаги (сырые цены), кусками по 400 тыс. строк — памяти на машине мало."""
    src = SRC.get(tk, RAW / "moex" / f"{tk}_1m.csv")
    tcol = "begin" if "begin" in pd.read_csv(src, nrows=1).columns else "time"
    parts = []
    for ch in pd.read_csv(src, usecols=[tcol, "open", "high", "low", "close", "volume"], chunksize=400_000):
        ch = ch[ch["volume"] > 0]
        t = pd.to_datetime(ch[tcol])
        m = (t >= START).to_numpy()
        parts.append(pd.DataFrame({"t": t.to_numpy()[m],
                                   "o": ch["open"].to_numpy("float32")[m], "h": ch["high"].to_numpy("float32")[m],
                                   "l": ch["low"].to_numpy("float32")[m], "c": ch["close"].to_numpy("float32")[m]}))
    d = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()
    return d.drop_duplicates("t").sort_values("t").reset_index(drop=True)


def days_of(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Границы торговых дней в минутном массиве и дневная таблица: ATR(14) и закрытие прошлого дня."""
    day = d["t"].dt.normalize().to_numpy()
    uniq, first = np.unique(day, return_index=True)
    bounds = np.r_[first, len(d)]                                   # день i — минуты [bounds[i], bounds[i+1])
    g = pd.DataFrame({"day": day, "h": d["h"].to_numpy(float), "l": d["l"].to_numpy(float),
                      "c": d["c"].to_numpy(float)}).groupby("day").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"))
    pc = g["c"].shift()
    tr = pd.concat([g["h"] - g["l"], (g["h"] - pc).abs(), (g["l"] - pc).abs()], axis=1).max(axis=1)
    tab = pd.DataFrame({"atr": tr.rolling(14).mean().shift().to_numpy(), "prev_close": pc.to_numpy()}, index=g.index)
    return uniq, bounds, tab


def profile_cum(tk: str, udays: np.ndarray) -> tuple[np.ndarray, int]:
    """Накопленный профиль: C[k] — объём каждого уровня за дни 0…k−1. Возвращает (матрица, номер первого уровня)."""
    p = pd.read_parquet(LVL / f"{tk}.parquet", columns=["hour", "b", "vol"])
    day = pd.to_datetime(p["hour"]).dt.normalize().to_numpy()
    keep = day >= np.datetime64(pd.Timestamp(START))
    day, b, v = day[keep], p["b"].to_numpy(np.int64)[keep], p["vol"].to_numpy(np.float64)[keep]
    del p
    gc.collect()
    pos = np.searchsorted(udays, day)                               # день профиля → его номер в торговых днях
    ok = (pos < len(udays)) & (udays[np.clip(pos, 0, len(udays) - 1)] == day)
    pos, b, v = pos[ok], b[ok], v[ok]
    b0, b1 = int(b.min()), int(b.max())
    M = np.zeros((len(udays), b1 - b0 + 1), dtype=np.float64)
    np.add.at(M, (pos, b - b0), v)
    C = np.zeros((len(udays) + 1, M.shape[1]), dtype=np.float64)
    np.cumsum(M, axis=0, out=C[1:])
    del M
    gc.collect()
    return C, b0


# ---------------------------------------------------------------- зоны

def runs(mask: np.ndarray, minw: int) -> tuple[np.ndarray, np.ndarray]:
    """Подряд идущие True длиной не меньше minw: (начала, концы включительно)."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    k = (e - s + 1) >= minw
    return s[k], e[k]


def zones_from_profile(prof: np.ndarray, b_lo: int, prev_close: float, atr: float) -> dict | None:
    """Зоны по готовому профилю: prof — объём уровней b_lo … b_lo+len(prof)−1 вокруг цены."""
    if not np.isfinite(prev_close) or not np.isfinite(atr) or atr <= 0 or len(prof) < 20:
        return None
    nz = np.flatnonzero(prof > 0)
    if len(nz) < 20:
        return None
    base = b_lo + int(nz[0])
    v = prof[nz[0]:nz[-1] + 1]
    med, q = float(np.median(v)), float(np.percentile(v, DENSE_Q))
    minw = max(2, int(np.ceil(MINW_ATR * atr / prev_close / STEP)))
    out = {"base": base, "prof": v, "n_levels": len(v), "minw": minw, "med": med, "q80": q}
    for name, mask in (("empty", v < EMPTY_K * med), ("dense", v > q)):
        s, e = runs(mask, minw)
        out[name] = np.c_[s + base, e + base].astype(np.int64) if len(s) else np.zeros((0, 2), np.int64)
        out[f"{name}_all"] = len(runs(mask, 1)[0])
    return out


def zones_of_day(C: np.ndarray, b0: int, k: int, win: int, prev_close: float, atr: float) -> dict | None:
    """Пустые и плотные зоны на день k по профилю прошлых `win` закрытых дней; номера уровней — абсолютные."""
    if k < win or not np.isfinite(prev_close):
        return None
    prof = C[k] - C[k - win]
    bc = int(np.floor(np.log(prev_close) / STEP)) - b0
    lo_i, hi_i = max(0, bc - SPAN), min(len(prof) - 1, bc + SPAN)
    if hi_i - lo_i < 20:
        return None
    return zones_from_profile(prof[lo_i:hi_i + 1], b0 + lo_i, prev_close, atr)


def price_of(b) -> np.ndarray | float:
    """Нижняя цена уровня b."""
    return np.exp(np.asarray(b, float) * STEP)


# ---------------------------------------------------------------- проход зон (шаг 3)

def crossings(tk: str, tn: np.ndarray, bc: np.ndarray, bounds: np.ndarray, udays: np.ndarray, tab: pd.DataFrame,
              C: np.ndarray, b0: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Эпизоды входа в зоны (все окна профиля) и статистика зон по дням."""
    atr_a, pcl_a = tab["atr"].to_numpy(), tab["prev_close"].to_numpy()
    rows, stat = [], []
    for win in WINDOWS:
        for k in range(len(udays)):
            z = zones_of_day(C, b0, k, win, pcl_a[k], atr_a[k])
            if z is None:
                continue
            stat.append({"tk": tk, "win": win, "day": udays[k], "empty": len(z["empty"]), "dense": len(z["dense"]),
                         "empty_all": z["empty_all"], "dense_all": z["dense_all"], "minw": z["minw"],
                         "levels": z["n_levels"]})
            i0, i1 = int(bounds[k]), int(bounds[k + 1])
            jmax = int(bounds[min(k + 1 + MAX_EPI_D, len(bounds) - 1)])
            a0 = max(i0 - 1, 0)
            for kind in ("empty", "dense"):
                for blo, bhi in z[kind]:
                    blo, bhi = int(blo), int(bhi)
                    seg = bc[a0:i1]
                    ins = (seg >= blo) & (seg <= bhi)
                    for i in np.flatnonzero(ins[1:] & ~ins[:-1]) + a0 + 1:
                        i = int(i)
                        up = bool(bc[i - 1] < blo)                  # вошли снизу — идём вверх
                        m = (bc[i + 1:jmax] > bhi) | (bc[i + 1:jmax] < blo)
                        done, out_up, mins = False, False, jmax - i
                        if m.any():
                            j = i + 1 + int(m.argmax())
                            out_up = bool(bc[j] > bhi)
                            done, mins = out_up == up, j - i
                        rows.append({"tk": tk, "win": win, "kind": kind, "t": tn[i], "w": bhi - blo + 1,
                                     "mins": mins, "done": done, "up": up, "out_up": out_up, "cut": not m.any(),
                                     "dist_atr": float((price_of((blo + bhi) / 2) - pcl_a[k]) / atr_a[k])})
    cr = pd.DataFrame(rows)
    if not cr.empty:
        cr["per_lvl"] = cr["mins"] / cr["w"]
        cr["year"] = pd.DatetimeIndex(cr["t"]).year
    return cr, pd.DataFrame(stat)


# ---------------------------------------------------------------- минуты на уровень (признак)

def level_minutes(tk: str, bc: np.ndarray, bounds: np.ndarray, udays: np.ndarray, tab: pd.DataFrame,
                  C: np.ndarray, b0: int, win: int = MAIN_WIN) -> pd.DataFrame:
    """На каждый день: сколько минут цена провела в каждом посещённом уровне и какой у уровня объём в профиле."""
    atr_a, pcl_a = tab["atr"].to_numpy(), tab["prev_close"].to_numpy()
    rows = []
    for k in range(len(udays)):
        z = zones_of_day(C, b0, k, win, pcl_a[k], atr_a[k])
        if z is None:
            continue
        i0, i1 = int(bounds[k]), int(bounds[k + 1])
        seg = bc[i0:i1] - z["base"]
        seg = seg[(seg >= 0) & (seg < z["n_levels"])]
        if not len(seg):
            continue
        lv, cnt = np.unique(seg, return_counts=True)
        v = z["prof"][lv]
        rows.append(pd.DataFrame({"day": udays[k], "lvl": lv, "mins": cnt, "vol": v,
                                  "rel": v / max(z["med"], 1e-9),
                                  "dist_atr": (price_of(lv + z["base"]) - pcl_a[k]) / atr_a[k]}))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not out.empty:
        out["tk"] = tk
        out["year"] = pd.DatetimeIndex(out["day"]).year
    return out


# ---------------------------------------------------------------- сделки (шаг 4)

def candidates(bc: np.ndarray, bounds: np.ndarray, udays: np.ndarray, tab: pd.DataFrame, C: np.ndarray, b0: int,
               win: int) -> list[tuple]:
    """Входы правила: цена вошла в пустую зону, впереди есть плотная. (минута входа, сторона, край, цель, …)."""
    atr_a, pcl_a = tab["atr"].to_numpy(), tab["prev_close"].to_numpy()
    n = len(bc)
    out = []
    for k in range(len(udays)):
        z = zones_of_day(C, b0, k, win, pcl_a[k], atr_a[k])
        if z is None or not len(z["empty"]) or not len(z["dense"]):
            continue
        i0, i1 = int(bounds[k]), int(bounds[k + 1])
        jend = int(bounds[min(k + 1 + HOLD_D, len(bounds) - 1)]) - 1
        a0 = max(i0 - 1, 0)
        d_lo, d_hi = z["dense"][:, 0], z["dense"][:, 1]
        for blo, bhi in z["empty"]:
            blo, bhi = int(blo), int(bhi)
            seg = bc[a0:i1]
            ins = (seg >= blo) & (seg <= bhi)
            for i in np.flatnonzero(ins[1:] & ~ins[:-1]) + a0 + 1:
                i = int(i)
                if i + 1 >= i1 or i + 1 >= n:
                    continue                                        # вход по открытию следующей минуты того же дня
                side = 1 if bc[i - 1] < blo else -1
                if side > 0:
                    ahead = d_lo[d_lo > bhi]
                    if not len(ahead):
                        continue
                    target, edge = float(price_of(ahead.min())), float(price_of(blo))
                else:
                    ahead = d_hi[d_hi < blo]
                    if not len(ahead):
                        continue
                    target, edge = float(price_of(ahead.max() + 1)), float(price_of(bhi + 1))
                out.append((i + 1, side, edge, target, bhi - blo + 1, jend, float(atr_a[k])))
    out.sort()
    return out


def simulate(tk: str, d: pd.DataFrame, dord: np.ndarray, cands: list[tuple], win: int, stop_mode: str) -> pd.DataFrame:
    """Сделки по входам правила с данным видом стопа. Цель и предел по времени — всегда по плану."""
    o, h, l, c = (d[x].to_numpy(np.float64) for x in ("o", "h", "l", "c"))
    tn = d["t"].to_numpy()
    trades, busy = [], -1
    for e_i, side, edge, target, w, jend, atr in cands:
        if e_i <= busy or jend <= e_i:
            continue
        e_p = o[e_i]
        if side > 0 and not e_p < target or side < 0 and not e_p > target:
            continue
        stop = stop_price(e_p, edge, atr, side, stop_mode)
        if stop is not None and (side > 0 and stop >= e_p or side < 0 and stop <= e_p):
            continue
        hs, ls = h[e_i:jend + 1], l[e_i:jend + 1]
        t_hit = np.flatnonzero(hs >= target) if side > 0 else np.flatnonzero(ls <= target)
        jt = int(t_hit[0]) if len(t_hit) else 10 ** 9
        js = 10 ** 9
        if stop is not None:
            s_hit = np.flatnonzero(ls <= stop) if side > 0 else np.flatnonzero(hs >= stop)
            js = int(s_hit[0]) if len(s_hit) else 10 ** 9
        if js <= jt and js < 10 ** 9:                               # в одну минуту оба — считаем, что стоп первым
            j, reason = e_i + js, "стоп"
            x_p = min(o[j], stop) if side > 0 else max(o[j], stop)
        elif jt < 10 ** 9:
            j, reason, x_p = e_i + jt, "цель", target
        else:
            j, reason, x_p = jend, "время", c[jend]
        gross = side * (x_p / e_p - 1) * 100
        swap = -SHORT_NIGHT * max(int(dord[j] - dord[e_i]), 0) if side < 0 else 0.0
        trades.append({"instrument": tk, "run": f"h103_w{win}_{stop_mode}", "win": win, "stop_mode": stop_mode,
                       "side": side, "open_dt": tn[e_i], "close_dt": tn[j], "open_price": e_p, "exit_price": x_p,
                       "gross_pct": gross, "profit_pct": gross - COST + swap, "exit_reason": reason, "zone_w": w,
                       "target_pct": abs(target / e_p - 1) * 100,
                       "stop_pct": abs(stop / e_p - 1) * 100 if stop is not None else np.nan,
                       "mins_held": j - e_i, "atr_at_entry": atr})
        busy = j
    return pd.DataFrame(trades)


def random_sets(d: pd.DataFrame, dord: np.ndarray, t: pd.DataFrame, reps: int, seed: int, lo: str,
                hi: str) -> np.ndarray:
    """Случайные входы той же длительности и с той же долей лонгов: итог каждого из reps наборов, %."""
    o, c = d["o"].to_numpy(np.float64), d["c"].to_numpy(np.float64)
    tn = d["t"].to_numpy()
    x = t[(t["open_dt"] >= np.datetime64(lo)) & (t["open_dt"] < np.datetime64(hi))]
    ok = np.flatnonzero((tn >= np.datetime64(lo)) & (tn < np.datetime64(hi)))
    if x.empty or len(ok) < 10:
        return np.zeros(0)
    dur, sides = x["mins_held"].to_numpy(), x["side"].to_numpy()
    rng = np.random.default_rng(seed)
    n, out = len(x), np.zeros(reps)
    for r in range(reps):
        st = rng.choice(ok, size=n, replace=True)
        dd, ss = rng.permutation(dur), rng.permutation(sides)
        en = np.clip(st + dd, 0, len(c) - 1)
        g = ss * (c[en] / o[st] - 1) * 100 - COST
        g = g + np.where(ss < 0, -SHORT_NIGHT * np.maximum(dord[en] - dord[st], 0), 0.0)
        out[r] = g.sum()
    return out


# ---------------------------------------------------------------- прогон

def run_tk(tk: str, reps: int = 200) -> None:
    DER.mkdir(parents=True, exist_ok=True)
    d = minutes(tk)
    udays, bounds, tab = days_of(d)
    bc = np.floor(np.log(d["c"].to_numpy(np.float64)) / STEP).astype(np.int64)
    C, b0 = profile_cum(tk, udays)
    print(f"{tk}: минут {len(d)}, дней {len(udays)}, {str(udays[0])[:10]} — {str(udays[-1])[:10]}, "
          f"уровней {C.shape[1]}", flush=True)
    cr, st = crossings(tk, d["t"].to_numpy(), bc, bounds, udays, tab, C, b0)
    cr.to_parquet(DER / f"{tk}_cross.parquet", index=False)
    st.to_parquet(DER / f"{tk}_zones.parquet", index=False)
    print(f"{tk}: эпизодов {len(cr)} (пустых {int((cr['kind'] == 'empty').sum())}, "
          f"плотных {int((cr['kind'] == 'dense').sum())})", flush=True)
    lm = level_minutes(tk, bc, bounds, udays, tab, C, b0)
    lm.to_parquet(DER / f"{tk}_levels.parquet", index=False)
    dord = d["t"].to_numpy().astype("datetime64[D]").astype(np.int64)
    parts, rnd = [], []
    for win in WINDOWS:
        cands = candidates(bc, bounds, udays, tab, C, b0, win)
        for sm in STOPS:
            t = simulate(tk, d, dord, cands, win, sm)
            if t.empty:
                continue
            parts.append(t)
            for name, lo, hi in (("выбор", "2016-01-01", "2021-01-01"), ("проверка", "2021-01-01", "2027-01-01")):
                s = random_sets(d, dord, t, reps, 7 + win, lo, hi)
                if len(s):
                    rnd.append(pd.DataFrame({"tk": tk, "win": win, "stop_mode": sm, "period": name, "total": s}))
            print(f"{tk} · окно {win} · стоп «{sm}»: сделок {len(t)}, итог {t['profit_pct'].sum():.1f}%", flush=True)
    if parts:
        pd.concat(parts, ignore_index=True).to_parquet(DER / f"{tk}_trades.parquet", index=False)
    if rnd:
        pd.concat(rnd, ignore_index=True).to_parquet(DER / f"{tk}_random.parquet", index=False)
    del d, C, bc, cr, st, lm, parts, rnd
    gc.collect()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tk", nargs="*", help="бумаги (по умолчанию все семь)")
    ap.add_argument("--reps", type=int, default=200, help="повторов случайных входов")
    a = ap.parse_args(argv)
    for tk in (a.tk or TICKERS):
        run_tk(tk, a.reps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
