"""H96.3 «Покупка после обвала», итерация 3 (уточнение автора 02.12): отбор инструментов, стопы, признаки разворота, плечо.

Вход и выход берём готовыми из итерации 2 (главный вариант: падение на 1.5 дневных ATR за 120 минут, не на открытии
сессии; вход на открытии следующей минуты; цель — середина падения, иначе закрытие дня). Меняется три вещи:

* **стопы.** К «нет» и «1 ATR» добавлены 2 и 3 дневных ATR, «за минимум падения» (минимум окна известен в момент
  входа — в будущее не смотрим) и стопы в процентах от входа 20 / 10 / 4 / 2 / 1% — они нужны для расчёта плеча
  (ответ автора: потеря на сделку 10 тыс. руб. при плечах 5 / 10 / 25 / 50 / 100);
* **признаки разворота на входе** (всё известно к закрытию минуты сигнала, заглядывания вперёд нет):
  5-минутки — ход последних 5 минут, доля последних 5 минут в падении, зелёная ли последняя 5-минутная свеча, где
  закрылась минута в диапазоне окна, на сколько цена отошла от минимума, объём последних 5 минут против обычного,
  сколько минут подряд падало; уровни — сколько крупных уровней H40 пробито падением и далеко ли до ближайших
  крупных уровней сверху и снизу; рынок — ход равновзвешенного индекса 19 акций за то же окно и насколько бумага
  падала сильнее рынка. Признак по ленте считает scripts/h96_3_tape.py (с 2022 года, только акции);
* **инструменты.** Расчёт идёт по всем 21 инструментам, отбор («в среднем ≥ 0.3% на сделку») делает отчёт — и по
  проверке 2024–2026, как просил автор, и честно по выбору 2021–2023.

Память: минутки читаются куском по 400 тыс. строк, по одной бумаге за процесс.

    scripts/h96_3_crash_buy.py --tk SBER     # сделки и признаки одной бумаги → data/derived/h96_3/<бумага>.parquet
    scripts/h96_3_crash_buy.py               # все 21 инструмент по очереди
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
import h96_crash_buy as H1  # noqa: E402
import h96_2_crash_buy as H2  # noqa: E402
from forexmodel.data.dividends import adjustment_factors, load_dividends  # noqa: E402

RAW = ROOT / "data" / "raw"
DER = ROOT / "data" / "derived" / "h96_3"
LVL = ROOT / "data" / "derived" / "h40_levels_min"
HOURLY = ROOT / "data" / "derived" / "hourly"
STEP = np.log(1.001)

STOCKS = H2.STOCKS                                  # 19 акций набора S42/H40
TICKERS = H2.UNIVERSE                               # 19 акций + фьючерсы золота и серебра
K, WIN = 1.5, 120                                   # главный вариант итерации 2
COST = H1.COST
# стопы: доля дневного ATR от входа, «за минимум падения» и проценты от входа (для плеча)
STOPS_ATR = {"1 ATR": 1.0, "2 ATR": 2.0, "3 ATR": 3.0}
STOPS_PCT = {"20%": 20.0, "10%": 10.0, "4%": 4.0, "2%": 2.0, "1%": 1.0}
EXITS = ("середина падения", "закрытие дня")
# крупные уровни — настройки H40 по умолчанию (scripts/h40_trades.py)
LV_DAYS, LV_X, LV_W, LV_HVN, LV_SPAN = 20, 2.0, 20, 0.0, 120


def load(tk: str) -> pd.DataFrame:
    """Минутки бумаги с 2015-09: цены с поправкой на дивиденды плюс множитель поправки (чтобы вернуться к сырым)."""
    src = H2.SRC[tk]
    tcol = "begin" if "begin" in pd.read_csv(src, nrows=1).columns else "time"
    parts = []
    for ch in pd.read_csv(src, usecols=[tcol, "open", "high", "low", "close", "volume"], chunksize=400_000):
        ch = ch.rename(columns={tcol: "time"})
        ch["time"] = pd.to_datetime(ch["time"])
        parts.append(ch[ch["time"] >= "2015-09-01"])
    d = pd.concat(parts, ignore_index=True)
    del parts
    d = d.drop_duplicates("time").sort_values("time").reset_index(drop=True)
    if tk in H2.SHARES:
        f = adjustment_factors(d, load_dividends(ROOT / "data" / "dividends" / "moex_dividends.csv", tk),
                               time_col="time")
        for col in ("open", "high", "low", "close"):
            d[col] = d[col].to_numpy(float) * f
        d["adj"] = f
    else:
        d["adj"] = 1.0
    return d


# ---------------------------------------------------------------- признаки разворота

def market_window() -> pd.DataFrame | None:
    f = DER / "market.parquet"
    if not f.exists():
        return None
    m = pd.read_parquet(f)
    m["cum"] = m["lr"].cumsum()
    return m


def level_tools(tk: str):
    """Часовые свечи (сырые цены) и профиль объёма по уровням — для признака «пробит крупный уровень»."""
    import h40_trades as H40
    fl, fh = LVL / f"{tk}.parquet", HOURLY / f"{tk}.parquet"
    if not fl.exists() or not fh.exists():
        return None
    d = H40.bars(tk)
    st = H40.Store(pd.read_parquet(fl), d.index)
    return H40, d, st


def level_feats(tools, t_sig: pd.Timestamp, p_raw: float, p0_raw: float, atr_raw: float) -> dict:
    """Пробит ли падением крупный уровень и далеко ли до ближайших крупных уровней (в дневных ATR)."""
    nan = {"lvl_cross": np.nan, "lvl_dn": np.nan, "lvl_up": np.nan}
    if tools is None or not np.isfinite(atr_raw) or atr_raw <= 0:
        return nan
    H40, d, st = tools
    idx = d.index
    i_e = int(idx.searchsorted(pd.Timestamp(t_sig).floor("h"), "left"))
    if i_e < 2 or i_e >= len(idx):
        return nan
    dates = np.unique(d["date"].to_numpy())
    k = dates.searchsorted(np.datetime64(pd.Timestamp(t_sig).normalize()))
    if k < LV_DAYS:
        return nan
    i_f = int(idx.searchsorted(dates[k - LV_DAYS], "left"))
    if i_e - i_f < 20:
        return nan
    b_e = int(np.floor(np.log(p_raw) / STEP))
    price_of = lambda bb: np.exp((bb + 0.5) * STEP)  # noqa: E731
    prof = H40.profile_for(st, d, i_e, i_f, b_e - LV_SPAN, b_e + LV_SPAN, 0.0, atr_raw, price_of)
    big = H40.big_levels(prof, LV_X, LV_W, LV_HVN)
    pb = price_of(np.arange(b_e - LV_SPAN, b_e + LV_SPAN + 1))
    cross = int(((pb > p_raw) & (pb < p0_raw) & big).sum())          # уровни, пройденные падением
    dn = np.flatnonzero(big & (pb < p_raw * 0.9995))
    up = np.flatnonzero(big & (pb > p_raw * 1.0005))
    return {"lvl_cross": cross,
            "lvl_dn": (p_raw - pb[dn[-1]]) / atr_raw if len(dn) else np.nan,
            "lvl_up": (pb[up[0]] - p_raw) / atr_raw if len(up) else np.nan}


def minute_feats(d: pd.DataFrame, i: int, i0: int, vol20: np.ndarray) -> dict:
    """Признаки по 5-минуткам и объёму, всё — к закрытию минуты сигнала i."""
    o, h, l, c, v = (d[x].to_numpy() for x in ("open", "high", "low", "close", "volume"))
    seg_l, seg_h = l[i0:i + 1], h[i0:i + 1]
    lo, hi = float(seg_l.min()), float(seg_h.max())
    p0, pc = float(c[i0]), float(c[i])
    i5 = max(i - 4, i0)
    r5 = (pc / float(c[i5 - 1]) - 1) * 100 if i5 - 1 >= 0 else np.nan
    fall = p0 - pc
    down = 0
    while down < 60 and i - down - 1 >= 0 and c[i - down] <= c[i - down - 1]:
        down += 1
    v5 = float(v[i5:i + 1].sum())
    base = float(vol20[i]) if np.isfinite(vol20[i]) and vol20[i] > 0 else np.nan
    return {"r5": r5,
            "share5": (float(c[i5 - 1]) - pc) / fall if (fall > 0 and i5 - 1 >= 0) else np.nan,
            "green5": bool(pc > float(o[i5])),
            "pos_range": (pc - lo) / (hi - lo) if hi > lo else np.nan,
            "off_low": (pc / lo - 1) * 100 if lo > 0 else np.nan,
            "vol5": v5 / base if np.isfinite(base) else np.nan,
            "down_run": down}


def vol5_base(d: pd.DataFrame) -> np.ndarray:
    """Обычный объём 5 минут: средний объём минуты за 20 прошлых торговых дней × 5 (на каждую минуту)."""
    day = d["time"].dt.normalize()
    per_day = d.groupby(day)["volume"].mean()
    base = per_day.rolling(20, min_periods=5).mean().shift()
    return (day.map(base).to_numpy(float)) * 5


# ---------------------------------------------------------------- свечи для картинок (в том же проходе по минуткам)

def bars_for(tk: str, d: pd.DataFrame, t: pd.DataFrame) -> None:
    """Часовые свечи с 2023-07 (для HTML) и 5-минутные куски вокруг сделок проверки (для картинки со сделками)."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    s = d.set_index("time")
    s.loc["2023-07-01":][["open", "high", "low", "close", "volume"]].resample("1h").agg(agg) \
        .dropna(subset=["close"]).reset_index().to_parquet(DER / f"bars1h_{tk}.parquet", index=False)
    parts = []
    for tsig in sorted(t.loc[t["year"] >= 2024, "t_sig"].unique()):
        a = pd.Timestamp(tsig) - pd.Timedelta(hours=4)
        b = pd.Timestamp(tsig) + pd.Timedelta(hours=10)
        w = s.loc[a:b][["open", "high", "low", "close", "volume"]].resample("5min").agg(agg).dropna(subset=["close"])
        parts.append(w.reset_index().assign(tk=tk, t_sig=pd.Timestamp(tsig)))
    if parts:
        pd.concat(parts, ignore_index=True).to_parquet(DER / f"cand_{tk}.parquet", index=False)


# ---------------------------------------------------------------- сделки

def trades_for(tk: str, mkt: pd.DataFrame | None) -> pd.DataFrame:
    d = load(tk)
    ad = H1.atr_daily(d)
    tn = d["time"].to_numpy()
    o, h, l, c = (d[x].to_numpy() for x in ("open", "high", "low", "close"))
    adj = d["adj"].to_numpy()
    day = d["time"].dt.normalize().to_numpy()
    last_idx = pd.Series(np.arange(len(d))).groupby(day).transform("max").to_numpy()
    vol20 = vol5_base(d)
    tools = level_tools(tk)
    if mkt is not None:
        mt = mkt["time"].to_numpy()
        mc = mkt["cum"].to_numpy()
    rows = []
    ev = H2.events(d, ad, K, WIN)
    for e in ev:
        i, i0 = e["i"], e["i0"]
        j0 = i + 1
        if j0 >= len(d) or day[j0] != day[i]:
            continue
        last = int(last_idx[i])
        if j0 > last:
            continue
        pe, atr, p0 = float(o[j0]), float(ad[i]), float(c[i0])
        if not np.isfinite(atr) or atr <= 0:
            continue
        mid = (p0 + float(c[i])) / 2
        lowest = float(l[i0:i + 1].min())
        own = (float(c[i]) / p0 - 1) * 100
        mk = np.nan
        if mkt is not None:
            a = int(np.searchsorted(mt, tn[i0], side="right")) - 1
            b = int(np.searchsorted(mt, tn[i], side="right")) - 1
            if a >= 0 and b > a and (tn[i] - mt[b]) <= np.timedelta64(10, "m"):
                mk = (np.exp(mc[b] - mc[a]) - 1) * 100
        base = {"tk": tk, "t_sig": pd.Timestamp(tn[i]), "t_in": pd.Timestamp(tn[j0]),
                "year": int(pd.Timestamp(tn[i]).year), "hour": int(pd.Timestamp(tn[i]).hour),
                "move_pct": own, "atr_pct": atr / float(c[i]) * 100, "entry": pe, "p0": p0, "mid": mid,
                "low_win": lowest, "atr": atr, "adj": float(adj[j0]),
                "mkt_pct": mk, "alone": own - mk if np.isfinite(mk) else np.nan,
                **minute_feats(d, i, i0, vol20),
                **level_feats(tools, pd.Timestamp(tn[i]), float(c[i]) / adj[i], p0 / adj[i0], atr / adj[i])}
        variants = [("нет", None)] + [(name, pe - m * atr) for name, m in STOPS_ATR.items()] \
            + [("за минимум падения", lowest)] + [(name, pe * (1 - x / 100)) for name, x in STOPS_PCT.items()]
        for st, stop in variants:
            if stop is not None and stop >= pe:
                stop = None                             # стоп задет уже на входе — считаем без стопа
            for ex in EXITS:
                target = mid if ex == "середина падения" else None
                j, px, why = H1.walk(o, h, l, c, j0, last, pe, 1, stop, target)
                if why == "время":
                    why = "закрытие дня"
                rows.append({**base, "stop": st, "exit": ex, "t_out": pd.Timestamp(tn[j]), "px_out": float(px),
                             "ret": (px / pe - 1) * 100 - COST, "why": why,
                             "stop_px": np.nan if stop is None else float(stop),
                             "mins": int((tn[j] - tn[j0]).astype("timedelta64[m]").astype(np.int64))})
    t = pd.DataFrame(rows)
    t = t[t["year"] >= 2016].reset_index(drop=True)
    DER.mkdir(parents=True, exist_ok=True)
    t.to_parquet(DER / f"{tk}.parquet", index=False)
    bars_for(tk, d, t)
    print(f"{tk}: случаев {len(ev)}, строк {len(t)}, минут {len(d)}, "
          f"{d['time'].min():%d.%m.%Y}–{d['time'].max():%d.%m.%Y}", flush=True)
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tk")
    a = ap.parse_args()
    mkt = market_window()
    if mkt is None:
        print("индекса рынка нет (scripts/h96_3_market.py) — признак «весь рынок» будет пустым", flush=True)
    for tk in ([a.tk] if a.tk else TICKERS):
        trades_for(tk, mkt)


if __name__ == "__main__":
    main()
