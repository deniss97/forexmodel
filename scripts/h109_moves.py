"""H109 «Торговля на откате импульса», итерация 1: один проход по минуткам — сделки с трейлингом и плечом (часть 3)
и поминутные признаки резкого движения с меткой «продолжилось» (часть 2).

Определения (план подтверждён 16.12, ответы автора):
  * резкое движение — ход цены на 1.5 дневных ATR за 120 минут и меньше (наименьшее из наших определений; окно не
    задевает прошлый день, минута не в первые 30 минут дня, следующее движение в ту же сторону — не раньше чем через
    120 минут). Направления оба: падение и взлёт;
  * сделка (часть 3) — как в H96: вход на открытии следующей минуты ПРОТИВ движения (лонг после падения, зеркальный
    шорт после взлёта), цель «середина хода», иначе закрытие дня, аварийный стоп 4% от входа, издержки 0.1%;
  * короткие трейлинги (уточнение автора) — безубыток после +0.5 часового ATR; трейлинг 0.3 / 0.5 / 0.75 часового
    ATR; половина позиции на +1 часовом ATR, остаток по правилам H96; вся позиция на +1 часовом ATR;
  * маржин-колл — брокер закрывает позицию, когда собственные средства опускаются ниже минимальной маржи (половина
    начальной, то есть 0.5/L от позиции): это ход против позиции на 0.5/(L−0.5) от цены входа. Считается как
    дополнительный стоп для плеч 2 / 3 / 5 / 10 / 25 / 50 / 100, исполнение — по худшей цене минуты плюс
    проскальзывание 0.05%;
  * продолжение движения (часть 2) — от закрытия текущей минуты цена проходит ещё 0.5 дневного ATR в сторону движения
    раньше, чем откатывает на 0.5 дневного ATR, в пределах 60 минут (и до закрытия дня). Нерешённые минуты не берём.

Выход — data/derived/h109/: trades_<бумага>.parquet (сделки по вариантам выхода и плечам) и
mins_<бумага>.parquet (строка на минуту движения: признаки по свечам, рынок и метка).

Память: минутки читаются куском по 400 тыс. строк, по одной бумаге за процесс.

    scripts/h109_moves.py --tk SBER      # одна бумага
    scripts/h109_moves.py                # все 21 инструмент по очереди
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import h96_2_crash_buy as H2  # noqa: E402  (минутки с поправкой на дивиденды, набор инструментов)
import h96_crash_buy as H1  # noqa: E402   (дневной ATR)

DER = ROOT / "data" / "derived" / "h109"
MARKET = ROOT / "data" / "derived" / "h96_3" / "market.parquet"
TICKERS = H2.UNIVERSE                     # 19 акций набора S42/H40 + фьючерсы золота и серебра
K, WIN = 1.5, 120                         # резкое движение: 1.5 дневных ATR за 120 минут
COST = 0.10                               # издержки на сделку, % (0.05 на сторону)
SLIP = 0.05                               # проскальзывание при принудительном закрытии, %
STOP_PCT = 4.0                            # аварийный стоп основной стратегии, % от входа
LEVS = (1, 2, 3, 5, 10, 25, 50, 100)
BARRIER = 0.5                             # продолжение / откат — 0.5 дневного ATR
HORIZON = 60                              # в пределах скольких минут решается продолжение
MINUTES = 30                              # сколько минут движения размечаем, начиная с минуты сигнала


def mc_level(lev: int) -> float:
    """Ход против позиции, при котором брокер закрывает по маржин-коллу, доля от цены входа."""
    return np.inf if lev <= 1 else 0.5 / (lev - 0.5)


def atr_hourly(d: pd.DataFrame) -> np.ndarray:
    """Средний истинный размах 14 прошлых часов, на каждую минуту (только закрытые прошлые часы)."""
    s = d.set_index("time")
    b = s.resample("1h").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    pc = b["close"].shift()
    tr = pd.concat([b["high"] - b["low"], (b["high"] - pc).abs(), (b["low"] - pc).abs()], axis=1).max(axis=1)
    a = tr.rolling(14).mean().shift()
    return a.reindex(s.index.floor("h")).to_numpy()


def moves(d: pd.DataFrame, ad: np.ndarray) -> list[dict]:
    """Минуты, когда ход за окно достиг K дневных ATR, оба направления (определение H96/H94)."""
    tn = d["time"].to_numpy()
    c = d["close"].to_numpy()
    day = d["time"].dt.normalize().to_numpy()
    first = pd.Series(np.arange(len(d))).groupby(day).transform("min").to_numpy()
    pos = np.searchsorted(tn, tn - np.timedelta64(WIN, "m"), side="right") - 1
    ok = pos >= 0
    pos = np.clip(pos, 0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where((ad > 0) & ok, (c - c[pos]) / ad, np.nan)
    cross = (day[pos] != day) | ((tn - tn[first]) < np.timedelta64(30, "m"))
    out = []
    for sgn in (1, -1):                                    # sgn: +1 взлёт, -1 падение
        hit = np.flatnonzero(np.nan_to_num(r * sgn, nan=-1e9) >= K)
        hit = hit[~cross[hit]]
        if not len(hit):
            continue
        gap = np.diff(tn[hit]).astype("timedelta64[m]").astype(np.int64)
        for i in hit[np.r_[True, gap >= WIN]]:
            out.append({"mdir": sgn, "i": int(i), "i0": int(pos[i])})
    return sorted(out, key=lambda e: e["i"])


# ---------------------------------------------------------------- часть 3: сделка с трейлингом и плечом

def first_touch(px: np.ndarray, level: np.ndarray, dr: int) -> int:
    """Первая минута окна, где цена дошла до уровня (dr>0 — уровень снизу), иначе len(px)."""
    hit = (px <= level) if dr > 0 else (px >= level)
    j = int(np.argmax(hit)) if hit.any() else len(px)
    return j


def exit_by(o, hi, lo, cl, dr: int, level: np.ndarray, target: float | None, worst: bool):
    """Выход по уровню (стоп/трейлинг/маржин-колл) или по цели; возвращает (индекс, цена, причина)."""
    adv = lo if dr > 0 else hi                              # куда цена идёт против нас
    js = first_touch(adv, level, dr)
    jt = len(cl)
    if target is not None:
        fav = hi if dr > 0 else lo
        jt = first_touch(fav, np.full(len(cl), target), -dr)
    if js <= jt and js < len(cl):                           # стоп раньше цели (при равенстве — стоп первым)
        if worst:
            px = float(adv[js]) * (1 - dr * SLIP / 100)     # принудительное закрытие по худшей цене минуты
        else:
            gap = (o[js] < level[js]) if dr > 0 else (o[js] > level[js])
            px = float(o[js]) if gap else float(level[js])
        return js, px, "маржин-колл" if worst else "стоп"
    if jt < len(cl):
        gap = (o[jt] > target) if dr > 0 else (o[jt] < target)
        return jt, float(o[jt]) if gap else float(target), "цель"
    return len(cl) - 1, float(cl[-1]), "закрытие дня"


def trade_rows(base: dict, o, hi, lo, cl, dr: int, pe: float, atr_h: float, target: float) -> list[dict]:
    """Все варианты выхода и все плечи для одной сделки. Окна o/hi/lo/cl — минуты от входа до конца дня."""
    n = len(cl)
    hard = pe * (1 - dr * STOP_PCT / 100)
    hard_arr = np.full(n, hard)
    runfav = np.maximum.accumulate(hi) if dr > 0 else np.minimum.accumulate(lo)
    prev = np.r_[pe, runfav[:-1]]                           # лучшая цена к началу минуты (без заглядывания внутрь)
    rows = []
    variants = {"H96 + стоп 4%": hard_arr}
    if np.isfinite(atr_h) and atr_h > 0:
        be = np.where(dr * (prev - pe) >= 0.5 * atr_h, pe, hard)
        variants["безубыток после +0.5 ATR(час)"] = dr * np.maximum(dr * be, dr * hard)
        for f in (0.3, 0.5, 0.75):
            tr = prev - dr * f * atr_h
            variants[f"трейлинг {f} ATR(час)"] = np.where(dr * (tr - hard) > 0, tr, hard)
    for name, lvl in variants.items():
        for lev in LEVS:
            mc = pe * (1 - dr * mc_level(lev) ) if np.isfinite(mc_level(lev)) else None
            j, px, why = exit_by(o, hi, lo, cl, dr, lvl, target, worst=False)
            if mc is not None:
                jm, pxm, _ = exit_by(o, hi, lo, cl, dr, np.full(n, mc), None, worst=True)
                if (jm < j) or (jm == j and dr * (pxm - px) < 0):
                    j, px, why = jm, pxm, "маржин-колл"
            ret = dr * (px / pe - 1) * 100 - COST
            rows.append({**base, "вариант": name, "плечо": lev, "ret": ret, "ret_lev": ret * lev,
                         "why": why, "mins": j + 1, "mc_pct": np.nan if mc is None else mc_level(lev) * 100})
    # частичная фиксация: половина (и «всё сразу») на +1 часовом ATR, остаток по правилам H96 со стопом 4%
    if np.isfinite(atr_h) and atr_h > 0:
        tp = pe + dr * atr_h
        jtp = first_touch(hi if dr > 0 else lo, np.full(n, tp), -dr)
        jb, pxb, whyb = exit_by(o, hi, lo, cl, dr, hard_arr, target, worst=False)
        for name, part in (("половина на +1 ATR(час)", 0.5), ("всё на +1 ATR(час)", 1.0)):
            for lev in LEVS:
                mc = pe * (1 - dr * mc_level(lev)) if np.isfinite(mc_level(lev)) else None
                jm = n
                if mc is not None:
                    jm, pxm, _ = exit_by(o, hi, lo, cl, dr, np.full(n, mc), None, worst=True)
                    jm = jm if _ == "маржин-колл" else n
                if jm < min(jtp, jb):                        # маржин-колл раньше всего
                    ret, why, j = dr * (pxm / pe - 1) * 100 - COST, "маржин-колл", jm
                elif jtp <= jb:
                    r1 = dr * (tp / pe - 1) * 100 - COST
                    r2 = dr * (pxb / pe - 1) * 100 - COST
                    ret, why, j = part * r1 + (1 - part) * r2, "цель трейлинга", jtp if part == 1.0 else jb
                else:
                    ret, why, j = dr * (pxb / pe - 1) * 100 - COST, whyb, jb
                rows.append({**base, "вариант": name, "плечо": lev, "ret": ret, "ret_lev": ret * lev,
                             "why": why, "mins": j + 1, "mc_pct": np.nan if mc is None else mc_level(lev) * 100})
    return rows


# ---------------------------------------------------------------- часть 2: поминутные признаки и метка

def label_minutes(cl, hi, lo, m: int, end: int, atr: float, mdir: int, tn) -> float:
    """1 — цена прошла ещё 0.5 ATR в сторону движения раньше отката на 0.5 ATR, 0 — наоборот, nan — не решилось."""
    stop_at = min(end, m + HORIZON)
    if stop_at <= m:
        return np.nan
    s = slice(m + 1, stop_at + 1)
    up, dn = cl[m] + BARRIER * atr, cl[m] - BARRIER * atr
    ju = np.flatnonzero(hi[s] >= up)
    jd = np.flatnonzero(lo[s] <= dn)
    fu = ju[0] if len(ju) else 10 ** 9
    fd = jd[0] if len(jd) else 10 ** 9
    if fu == 10 ** 9 and fd == 10 ** 9:
        return np.nan
    go, back = (fu, fd) if mdir > 0 else (fd, fu)
    if go == back:
        return 0.0                                          # в одну минуту оба — считаем против нас
    return 1.0 if go < back else 0.0


def minute_feats(d, ad, ah, mk, ev, end: int) -> list[dict]:
    """Признаки по свечам и рынку на каждой минуте движения (только то, что уже закрылось)."""
    tn, o, hi, lo, cl, vol = (d[x].to_numpy() for x in ("time", "open", "high", "low", "close", "volume"))
    i, i0, mdir = ev["i"], ev["i0"], ev["mdir"]
    atr = float(ad[i])
    rows = []
    for m in range(i, min(i + MINUTES, end) + 1):
        if m - 30 < 0:
            continue
        y = label_minutes(cl, hi, lo, m, end, atr, mdir, tn)
        if not np.isfinite(y):
            continue
        r5 = (cl[m] - cl[m - 5]) / atr
        r15 = (cl[m] - cl[m - 15]) / atr
        r30 = (cl[m] - cl[m - 30]) / atr
        prev5 = (cl[m - 5] - cl[m - 10]) / atr
        day_s = ev["day_start"]
        dl, dh = float(lo[day_s:m + 1].min()), float(hi[day_s:m + 1].max())
        v5 = float(vol[m - 4:m + 1].sum())
        rows.append({
            "tk": ev["tk"], "mdir": mdir, "t": pd.Timestamp(tn[m]), "t_sig": pd.Timestamp(tn[i]),
            "year": int(pd.Timestamp(tn[m]).year), "month": f"{pd.Timestamp(tn[m]):%Y-%m}",
            "hour": int(pd.Timestamp(tn[m]).hour), "y": y,
            "ход 5 мин, ATR": mdir * r5, "ход 15 мин, ATR": mdir * r15, "ход 30 мин, ATR": mdir * r30,
            "ускорение, ATR": mdir * (r5 - prev5),
            "пройдено от начала хода, ATR": mdir * (cl[m] - cl[i0]) / atr,
            "минут от начала хода": int(m - i0), "минут от сигнала": int(m - i),
            "до края дня, ATR": (float(cl[m]) - dl) / atr if mdir < 0 else (dh - float(cl[m])) / atr,
            "от края дня, ATR": (dh - float(cl[m])) / atr if mdir < 0 else (float(cl[m]) - dl) / atr,
            "место в диапазоне дня": (float(cl[m]) - dl) / (dh - dl) if dh > dl else 0.5,
            "объём 5 мин к обычному": v5 / ev["vol_norm"] if ev["vol_norm"] > 0 else np.nan,
            "минут подряд в сторону хода": int(ev["run"][m - i]) if m - i < len(ev["run"]) else 0,
            "размах 5 мин, ATR": (float(hi[m - 4:m + 1].max()) - float(lo[m - 4:m + 1].min())) / atr,
            "ATR часовой к дневному": float(ah[m]) / atr if np.isfinite(ah[m]) else np.nan,
            "дневной ATR, % цены": atr / float(cl[m]) * 100,
            "минут до конца дня": int(end - m),
            "ход рынка 30 мин, %": mdir * float(mk[m]) if mk is not None else np.nan,
            "бумага минус рынок, п.п.": mdir * (r30 * atr / float(cl[m]) * 100 - (float(mk[m]) if mk is not None else 0.0)),
        })
    return rows


# ---------------------------------------------------------------- проход по бумаге

def market_30(times: pd.Series) -> np.ndarray | None:
    """Ход равновзвешенного индекса 19 акций за последние 30 минут, % — на каждую минуту бумаги."""
    if not MARKET.exists():
        return None
    mk = pd.read_parquet(MARKET)
    mk = mk.set_index("time")["lr"].astype("float64")
    cum = mk.cumsum()
    c_now = cum.reindex(times, method="ffill").to_numpy()
    c_old = cum.reindex(times - pd.Timedelta(minutes=30), method="ffill").to_numpy()
    return (np.exp(c_now - c_old) - 1) * 100


def run_ticker(tk: str) -> None:
    d = H2.load(tk, volume=True)
    ad = H1.atr_daily(d)
    ah = atr_hourly(d)
    mk = market_30(d["time"])
    tn = d["time"].to_numpy()
    o, hi, lo, cl, vol = (d[x].to_numpy(float) for x in ("open", "high", "low", "close", "volume"))
    day = d["time"].dt.normalize().to_numpy()
    idx = np.arange(len(d))
    last_idx = pd.Series(idx).groupby(day).transform("max").to_numpy()
    first_idx = pd.Series(idx).groupby(day).transform("min").to_numpy()
    # обычный объём минуты: среднее по бумаге за 20 прошлых сессий (считаем по дням, сдвигаем на день вперёд)
    vd = pd.Series(vol, index=pd.DatetimeIndex(day)).groupby(level=0).mean()
    vnorm = vd.rolling(20).mean().shift().reindex(pd.DatetimeIndex(day)).to_numpy() * 5
    ev_all = moves(d, ad)
    trows, mrows = [], []
    for e in ev_all:
        i, i0, mdir = e["i"], e["i0"], e["mdir"]
        atr = float(ad[i])
        if not np.isfinite(atr) or atr <= 0:
            continue
        end = int(last_idx[i])
        j0 = i + 1
        if j0 > end or day[j0] != day[i]:
            continue
        year = int(pd.Timestamp(tn[i]).year)
        if year < 2016:
            continue
        # --- часть 3: сделка против движения (лонг после падения)
        dr = -mdir
        pe = float(o[j0])
        p0 = float(cl[i0])
        target = (p0 + float(cl[i])) / 2
        base = {"tk": tk, "mdir": mdir, "dir": dr, "t_sig": pd.Timestamp(tn[i]), "t_in": pd.Timestamp(tn[j0]),
                "year": year, "month": f"{pd.Timestamp(tn[i]):%Y-%m}", "hour": int(pd.Timestamp(tn[i]).hour),
                "move_pct": (float(cl[i]) / p0 - 1) * 100, "atr_pct": atr / float(cl[i]) * 100,
                "entry": pe, "atr": atr, "atr_h": float(ah[j0]) if np.isfinite(ah[j0]) else np.nan}
        sl = slice(j0, end + 1)
        trows += trade_rows(base, o[sl], hi[sl], lo[sl], cl[sl], dr, pe, base["atr_h"], target)
        # --- часть 2: поминутные признаки движения
        run = np.zeros(MINUTES + 1, dtype=int)
        k = 0
        for q in range(i, min(i + MINUTES, end) + 1):
            k = k + 1 if mdir * (cl[q] - cl[q - 1]) > 0 else 0
            run[q - i] = k
        e |= {"tk": tk, "day_start": int(first_idx[i]), "run": run,
              "vol_norm": float(vnorm[i]) if np.isfinite(vnorm[i]) else 0.0}
        mrows += minute_feats(d, ad, ah, mk, e, end)
    DER.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(trows)
    m = pd.DataFrame(mrows)
    t.to_parquet(DER / f"trades_{tk}.parquet", index=False)
    m.to_parquet(DER / f"mins_{tk}.parquet", index=False)
    nd = t[t["mdir"] == -1]["t_sig"].nunique() if len(t) else 0
    print(f"{tk}: движений {len(ev_all)}, сделок после падения {nd}, строк сделок {len(t)}, минут размечено {len(m)}, "
          f"доля продолжений {m['y'].mean():.3f}" if len(m) else f"{tk}: пусто", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tk")
    a = ap.parse_args()
    for tk in ([a.tk] if a.tk else TICKERS):
        run_ticker(tk)


if __name__ == "__main__":
    main()
