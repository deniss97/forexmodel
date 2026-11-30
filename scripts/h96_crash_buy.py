"""H96 «Покупка после обвала»: лонг после падения на 1.5–2 дневных ATR за час (из зерна H94; план подтверждён 24.11).

Уточнение автора к плану: период выбора — 2021–2023, проверка — 2024–2026. Ответы на вопросы плана:
направления считать все, но лонг выделять отдельно; бумаги — те же 7, что в H94 (5 акций + фьючерсы золота и
серебра); выход — оба варианта (до закрытия дня и с переносом на следующий день); ориентир частоты — от 15 сделок
на бумагу в год.

Правило. Случай — первая минута, когда цена за 60 минут ушла на k дневных ATR (k = 1.5 или 2), не на открытии
сессии (окно не задевает прошлый день и случай не в первые 30 минут дня); следующий случай в ту же сторону — не
раньше чем через 60 минут. Определение случая — ровно как в H94 (scripts/h94_analysis.py), совпадение числа
случаев проверяется в отчёте по data/derived/h94_cases.parquet.

Сделка. Вход на открытии следующей минуты (лонг после падения, зеркальный шорт после взлёта — отдельно).
Издержки 0.05% на сторону (0.1% на сделку), как у базы B01/S42. Варианты:
  стоп:  нет · 1 дневной ATR от входа · за минимум (максимум) падения (взлёта);
  выход: закрытие дня · через 2 часа · середина падения (цель — половина пройденного за час хода) ·
         следующий день (если к закрытию дня сделка не в плюсе — держим до закрытия следующего дня).
Если в одну минуту задеты и стоп, и цель — считаем, что первым сработал стоп. Гэп хуже стопа — исполнение по
открытию минуты.

    python scripts/h96_crash_buy.py --tk SBER     # сделки одной бумаги → data/derived/h96/<бумага>.parquet
    python scripts/h96_crash_buy.py --report      # таблицы, графики, docs/results/h96.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from forexmodel.data.dividends import adjust_for_dividends, load_dividends  # noqa: E402

RAW = ROOT / "data" / "raw"
DER = ROOT / "data" / "derived" / "h96"
OUT = ROOT / "docs" / "results" / "h96"
SRC = {"SBER": RAW / "SBER_1m_15-26.csv", "GAZP": RAW / "GAZP_1m_15-26_upd.csv", "LKOH": RAW / "LKOH_1m_15-26.csv",
       "ROSN": RAW / "moex" / "ROSN_1m.csv", "MOEX": RAW / "MOEX_1m_15-26.csv",
       "GOLD": RAW / "moex" / "GOLD_1m_fut.csv", "SILV": RAW / "moex" / "SILV_1m_fut.csv"}
SHARES = {"SBER", "GAZP", "LKOH", "ROSN", "MOEX"}
TICKERS = list(SRC)
KS = (1.5, 2.0)
WIN = 60                      # окно хода, минуты
COST = 0.10                   # издержки на сделку, % (0.05 на сторону)
STOPS = ("нет", "1 ATR", "за минимум")
EXITS = ("закрытие дня", "через 2 часа", "середина падения", "следующий день")
HOURS = range(-6, 7)          # путь цены вокруг случая, часы


def load(tk: str, volume: bool = False) -> pd.DataFrame:
    """Минутки бумаги. Читаются куском по 400 тыс. строк (памяти на машине мало), объём — только для картинок."""
    src = SRC[tk]
    tcol = "begin" if "begin" in pd.read_csv(src, nrows=1).columns else "time"
    cols = [tcol, "open", "high", "low", "close"] + (["volume"] if volume else [])
    parts = []
    for ch in pd.read_csv(src, usecols=cols, chunksize=400_000):
        ch = ch.rename(columns={tcol: "time"})
        ch["time"] = pd.to_datetime(ch["time"])
        parts.append(ch[ch["time"] >= "2015-09-01"])
    d = pd.concat(parts, ignore_index=True)
    del parts
    d = d.drop_duplicates("time").sort_values("time").reset_index(drop=True)
    if tk in SHARES:
        d = adjust_for_dividends(d, load_dividends(ROOT / "data" / "dividends" / "moex_dividends.csv", tk), time_col="time")
    return d


def atr_daily(d: pd.DataFrame) -> np.ndarray:
    """Средний истинный размах 14 прошлых дней, на каждую минуту (только закрытые прошлые дни)."""
    s = d.set_index("time")
    b = s.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    pc = b["close"].shift()
    tr = pd.concat([b["high"] - b["low"], (b["high"] - pc).abs(), (b["low"] - pc).abs()], axis=1).max(axis=1)
    a = tr.rolling(14).mean().shift()
    return a.reindex(s.index.normalize()).to_numpy()


# ---------------------------------------------------------------- случаи и сделки

def events(d: pd.DataFrame, ad: np.ndarray) -> list[dict]:
    tn = d["time"].to_numpy()
    c = d["close"].to_numpy()
    day = d["time"].dt.normalize().to_numpy()
    first_min = pd.Series(np.arange(len(d))).groupby(day).transform("min").to_numpy()
    pos = np.searchsorted(tn, tn - np.timedelta64(WIN, "m"), side="right") - 1
    ok = pos >= 0
    pos = np.clip(pos, 0, None)
    p0 = np.where(ok, c[pos], np.nan)
    move = c - p0
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(ad > 0, move / ad, np.nan)
    cross = day[pos] != day
    out = []
    for k in KS:
        for sgn in (-1, 1):
            hit = np.flatnonzero(np.nan_to_num(r * sgn, nan=-1) >= k)
            if not len(hit):
                continue
            gap = np.diff(tn[hit]).astype("timedelta64[m]").astype(np.int64)
            keep = hit[np.r_[True, gap >= WIN]]
            for i in keep:
                if cross[i] or (tn[i] - tn[first_min[i]]) < np.timedelta64(30, "m"):
                    continue                              # открытие сессии — не наш случай
                out.append({"k": k, "dir": -sgn, "i": int(i), "i0": int(pos[i])})
    return out


def path_around(tn, c, i: int) -> dict:
    """Путь цены по часам вокруг случая, % от цены случая (для картинки «событие»)."""
    base = c[i]
    res = {}
    for h in HOURS:
        j = np.searchsorted(tn, tn[i] + np.timedelta64(60 * h, "m"), side="right") - 1
        j = min(max(j, 0), len(c) - 1)
        gap = abs((tn[j] - (tn[i] + np.timedelta64(60 * h, "m"))).astype("timedelta64[m]").astype(np.int64))
        res[f"p{h:+d}"] = (c[j] / base - 1) * 100 if gap <= 180 else np.nan
    return res


def walk(o, h, l, c, j0: int, jend: int, pe: float, dr: int, stop: float | None, target: float | None):
    """Проход по минутам: стоп (первым), затем цель; иначе закрытие минуты jend."""
    for j in range(j0, jend + 1):
        if stop is not None:
            if (dr > 0 and l[j] <= stop) or (dr < 0 and h[j] >= stop):
                px = stop if ((dr > 0 and o[j] > stop) or (dr < 0 and o[j] < stop)) else o[j]
                return j, float(px), "стоп"
        if target is not None:
            if (dr > 0 and h[j] >= target) or (dr < 0 and l[j] <= target):
                px = target if ((dr > 0 and o[j] < target) or (dr < 0 and o[j] > target)) else o[j]
                return j, float(px), "цель"
    return jend, float(c[jend]), "время"


def trades_for(tk: str) -> pd.DataFrame:
    d = load(tk, volume=True)
    ad = atr_daily(d)
    tn = d["time"].to_numpy()
    o, h, l, c = (d[x].to_numpy() for x in ("open", "high", "low", "close"))
    day = d["time"].dt.normalize().to_numpy()
    last_idx = pd.Series(np.arange(len(d))).groupby(day).transform("max").to_numpy()
    days = np.unique(day)
    day_last = pd.Series(last_idx, index=day).groupby(level=0).last()
    nxt_last = pd.Series(np.r_[day_last.to_numpy()[1:], -1], index=day_last.index)
    ev = events(d, ad)
    rows = []
    for e in ev:
        i, i0, dr = e["i"], e["i0"], e["dir"]
        j0 = i + 1
        if j0 >= len(d) or day[j0] != day[i]:
            continue                                      # случай в последнюю минуту дня — входить некуда
        last = int(last_idx[i])
        if j0 > last:
            continue
        pe = float(o[j0])
        atr = float(ad[i])
        p0 = float(c[i0])
        wlow, whigh = float(l[i0:i + 1].min()), float(h[i0:i + 1].max())
        mid = (p0 + float(c[i])) / 2                       # середина хода за час
        j2h = int(min(np.searchsorted(tn, tn[i] + np.timedelta64(120, "m"), side="right") - 1, last))
        j2h = max(j2h, j0)
        nl = int(nxt_last.get(pd.Timestamp(day[i]), -1))
        base = {"tk": tk, "k": e["k"], "dir": dr, "t_sig": pd.Timestamp(tn[i]), "t_in": pd.Timestamp(tn[j0]),
                "year": int(pd.Timestamp(tn[i]).year), "hour": int(pd.Timestamp(tn[i]).hour),
                "move_pct": (float(c[i]) / p0 - 1) * 100, "atr_pct": atr / float(c[i]) * 100,
                "entry": pe, **path_around(tn, c, i)}
        for st in STOPS:
            stop = None if st == "нет" else (pe - dr * atr if st == "1 ATR" else (wlow if dr > 0 else whigh))
            if stop is not None and ((dr > 0 and stop >= pe) or (dr < 0 and stop <= pe)):
                stop = None                               # стоп уже задет на входе — считаем без стопа
            for ex in EXITS:
                if ex == "закрытие дня":
                    j, px, why = walk(o, h, l, c, j0, last, pe, dr, stop, None)
                    if why == "время":
                        why = "закрытие дня"
                elif ex == "через 2 часа":
                    j, px, why = walk(o, h, l, c, j0, j2h, pe, dr, stop, None)
                elif ex == "середина падения":
                    j, px, why = walk(o, h, l, c, j0, last, pe, dr, stop, mid)
                    if why == "время":
                        why = "закрытие дня"
                else:
                    j, px, why = walk(o, h, l, c, j0, last, pe, dr, stop, None)
                    if why == "время" and nl > 0 and dr * (px / pe - 1) <= 0:
                        j, px, why = walk(o, h, l, c, last + 1, nl, pe, dr, stop, None)
                        why = "закрытие сл. дня" if why == "время" else why
                    elif why == "время":
                        why = "закрытие дня"
                ret = dr * (px / pe - 1) * 100 - COST
                rows.append({**base, "stop": st, "exit": ex, "t_out": pd.Timestamp(tn[j]), "px_out": float(px),
                             "ret": ret, "why": why, "mins": int((tn[j] - tn[j0]).astype("timedelta64[m]").astype(np.int64))})
    t = pd.DataFrame(rows)
    t = t[t["year"] >= 2016].reset_index(drop=True)
    DER.mkdir(parents=True, exist_ok=True)
    t.to_parquet(DER / f"{tk}.parquet", index=False)
    # 5-минутные свечи вокруг каждого случая — чтобы отчёт рисовал сделки, не загружая минутки целиком
    s = d.set_index("time")
    cand = []
    for ts in sorted({r["t_sig"] for r in rows}):
        w = s.loc[ts - pd.Timedelta(minutes=120): ts.normalize() + pd.Timedelta(days=2)]
        b = w.resample("5min").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                    "volume": "sum"}).dropna().reset_index()
        cand.append(b.assign(t_sig=ts, tk=tk))
    if cand:
        pd.concat(cand, ignore_index=True).to_parquet(DER / f"cand_{tk}.parquet", index=False)
    print(tk, "случаев", len(ev), "строк сделок", len(t), flush=True)
    return t


# ------------------------------------------------- скептик: случайные входы с той же геометрией

def random_for(tk: str, k: float = 1.5, reps: int = 200, seed: int = 7) -> pd.DataFrame:
    """Те же сделки, но вход — в случайную минуту того же года и того же часа суток.

    Цель (в % от входа) и выход (до закрытия дня) берём у настоящей сделки — так проверяем, не даёт ли такой же
    итог простой вход «в это время года» с такой же геометрией, без обвала.
    """
    d = load(tk)
    ad = atr_daily(d)
    tn = d["time"].to_numpy()
    o, h, l, c = (d[x].to_numpy() for x in ("open", "high", "low", "close"))
    day = d["time"].dt.normalize().to_numpy()
    last_idx = pd.Series(np.arange(len(d))).groupby(day).transform("max").to_numpy()
    yy = d["time"].dt.year.to_numpy()
    hh = d["time"].dt.hour.to_numpy()
    pool: dict[tuple[int, int], np.ndarray] = {}
    for key in set(zip(yy.tolist(), hh.tolist())):
        m = np.flatnonzero((yy == key[0]) & (hh == key[1]) & (np.arange(len(d)) < last_idx))
        if len(m):
            pool[key] = m
    real = []
    for e in events(d, ad):
        if e["k"] != k or e["dir"] != 1:
            continue
        i, i0 = e["i"], e["i0"]
        j0 = i + 1
        if j0 >= len(d) or day[j0] != day[i] or j0 > last_idx[i]:
            continue
        pe = float(o[j0])
        mid = (float(c[i0]) + float(c[i])) / 2
        real.append({"year": int(yy[i]), "hour": int(hh[i]), "tgt": mid / pe - 1})
    rng = np.random.default_rng(seed)
    rows = []
    for rep in range(reps):
        for r in real:
            idx = pool.get((r["year"], r["hour"]))
            if idx is None or not len(idx):
                continue
            j0 = int(rng.choice(idx))
            pe = float(o[j0])
            j, px, why = walk(o, h, l, c, j0, int(last_idx[j0]), pe, 1, None, pe * (1 + r["tgt"]))
            rows.append({"rep": rep, "year": r["year"], "ret": (px / pe - 1) * 100 - COST})
    t = pd.DataFrame(rows)
    DER.mkdir(parents=True, exist_ok=True)
    t.to_parquet(DER / f"rnd_{tk}.parquet", index=False)
    print(tk, "случайных сделок", len(t), "в", reps, "наборах", flush=True)
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tk")
    ap.add_argument("--rnd")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.rnd:
        random_for(a.rnd)
    elif a.tk:
        trades_for(a.tk)
    elif a.report:
        import h96_report
        h96_report.main()
    else:
        for tk in TICKERS:
            trades_for(tk)


if __name__ == "__main__":
    main()
