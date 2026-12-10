"""H96.2 «Покупка после обвала», итерация 2 (уточнение автора 27.11): ослабить вход, чтобы сделок стало больше.

Что меняется против итерации 1 (scripts/h96_crash_buy.py, docs/results/h96.md):
* сетка входа — порог падения 1.0 / 1.25 / 1.5 дневных ATR × окно детекции 60 / 120 / 180 минут (в итерации 1 было
  1.5 / 2 ATR за 60 минут). Падение считается от закрытия минуты в начале окна до закрытия минуты, когда планка
  достигнута (ответ автора на вопрос 3 плана);
* инструменты — 19 акций первого эшелона (набор S42/H40) и фьючерсы золота и серебра (в итерации 1 было 5 акций и
  два фьючерса). MOEX считается дополнительно — только чтобы сравнить с набором из 7 инструментов итерации 1;
* только лонг: в итерации 1 шорт после взлёта на проверке был в минусе во всех вариантах;
* стоп и выход — как в итерации 1, плюс запасной выход: стоп нет / 1 дневной ATR от входа, выход «середина падения»
  (цель — половина пройденного за окно падения, иначе закрытие дня) / «закрытие дня».

Определение случая, вход, издержки и проход по минутам — те же, что в итерации 1 (h96_crash_buy.atr_daily и .walk),
поэтому вариант «1.5 ATR x 60 минут» сравним с итерацией 1 напрямую.

Память: минутки читаются куском по 400 тыс. строк, по одной бумаге за процесс (на машине свободно 1–2 ГБ).

    scripts/h96_2_crash_buy.py --tk SBER     # сделки одной бумаги → data/derived/h96_2/<бумага>.parquet
    scripts/h96_2_crash_buy.py --rnd SBER    # случайные входы скептика (после выбора варианта)
    scripts/h96_2_crash_buy.py --report      # таблицы, графики, docs/results/h96_2.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import h96_crash_buy as H1  # noqa: E402
from forexmodel.data.dividends import adjust_for_dividends, load_dividends  # noqa: E402

RAW = ROOT / "data" / "raw"
DER = ROOT / "data" / "derived" / "h96_2"
OUT = ROOT / "docs" / "results" / "h96_2"

NEW16 = ["TATN", "NVTK", "GMKN", "ROSN", "VTBR", "PLZL", "SNGSP", "IRAO", "CHMF", "NLMK", "MAGN", "RTKM", "TRNFP",
         "AFLT", "ALRS", "AFKS"]                       # 16 бумаг H66 (цены ISS уже с поправкой на сплиты)
STOCKS = ["SBER", "GAZP", "LKOH"] + NEW16              # 19 акций набора S42/H40
FUT = ["GOLD", "SILV"]
EXTRA = ["MOEX"]                                       # только для сравнения с набором итерации 1
TICKERS = STOCKS + FUT + EXTRA
UNIVERSE = STOCKS + FUT                                # основной набор гипотезы: 19 акций + 2 фьючерса
ITER1 = ["SBER", "GAZP", "LKOH", "ROSN", "MOEX", "GOLD", "SILV"]   # набор итерации 1
SRC = {"SBER": RAW / "SBER_1m_15-26.csv", "GAZP": RAW / "GAZP_1m_15-26_upd.csv", "LKOH": RAW / "LKOH_1m_15-26.csv",
       "MOEX": RAW / "MOEX_1m_15-26.csv",
       **{t: RAW / "moex" / f"{t}_1m.csv" for t in NEW16},
       "GOLD": RAW / "moex" / "GOLD_1m_fut.csv", "SILV": RAW / "moex" / "SILV_1m_fut.csv"}
SHARES = set(STOCKS) | set(EXTRA)                      # поправка на дивиденды — только акциям

KS = (1.0, 1.25, 1.5)
WINS = (60, 120, 180)
STOPS = ("нет", "1 ATR")
EXITS = ("середина падения", "закрытие дня")
COST = H1.COST                                        # 0.1% на сделку (0.05 на сторону), как у B01/S42


def load(tk: str, volume: bool = False) -> pd.DataFrame:
    """Минутки бумаги с 2015-09 (запас на ATR): чтение куском, поправка на дивиденды — как в итерации 1."""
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
        d = adjust_for_dividends(d, load_dividends(ROOT / "data" / "dividends" / "moex_dividends.csv", tk),
                                 time_col="time")
    return d


def events(d: pd.DataFrame, ad: np.ndarray, k: float, win: int) -> list[dict]:
    """Случаи падения на k дневных ATR за win минут — только лонг, дедупликация как в итерации 1.

    Падение — от закрытия последней минуты не позже чем win минут назад до закрытия текущей минуты (ответ автора на
    вопрос 3 плана). Не берём ходы через ночь (окно задевает прошлый день) и первые 30 минут дня — это открытие
    сессии, а не обвал. Из подряд идущих минут с падением оставляем первую (следующая — не раньше чем через win минут).
    """
    tn = d["time"].to_numpy()
    c = d["close"].to_numpy()
    day = d["time"].dt.normalize().to_numpy()
    first_min = pd.Series(np.arange(len(d))).groupby(day).transform("min").to_numpy()
    pos = np.searchsorted(tn, tn - np.timedelta64(win, "m"), side="right") - 1
    ok = pos >= 0
    pos = np.clip(pos, 0, None)
    p0 = np.where(ok, c[pos], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(ad > 0, (c - p0) / ad, np.nan)
    cross = day[pos] != day
    hit = np.flatnonzero(np.nan_to_num(-r, nan=-1) >= k)
    if not len(hit):
        return []
    gap = np.diff(tn[hit]).astype("timedelta64[m]").astype(np.int64)
    keep = hit[np.r_[True, gap >= win]]
    out = []
    for i in keep:
        if cross[i] or (tn[i] - tn[first_min[i]]) < np.timedelta64(30, "m"):
            continue
        out.append({"k": k, "win": win, "i": int(i), "i0": int(pos[i])})
    return out


def bars_for(tk: str) -> None:
    """Часовые свечи (для HTML) и 5-минутные с 09.2023 (для картинки со сделками) — только по нужным бумагам."""
    d = load(tk, volume=True)
    s = d.set_index("time")
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    DER.mkdir(parents=True, exist_ok=True)
    s.resample("1h").agg(agg).dropna(subset=["close"]).reset_index().to_parquet(DER / f"bars1h_{tk}.parquet",
                                                                                index=False)
    s.loc["2023-09-01":].resample("5min").agg(agg).dropna(subset=["close"]).reset_index() \
        .to_parquet(DER / f"bars5m_{tk}.parquet", index=False)
    print(f"{tk}: свечи готовы, минут {len(d)}, {d['time'].min():%d.%m.%Y}–{d['time'].max():%d.%m.%Y}", flush=True)


def trades_for(tk: str) -> pd.DataFrame:
    """Сделки всех вариантов сетки по одной бумаге (без объёма — памяти на машине мало)."""
    d = load(tk)
    ad = H1.atr_daily(d)
    tn = d["time"].to_numpy()
    o, h, l, c = (d[x].to_numpy() for x in ("open", "high", "low", "close"))
    day = d["time"].dt.normalize().to_numpy()
    last_idx = pd.Series(np.arange(len(d))).groupby(day).transform("max").to_numpy()
    rows, n_ev = [], 0
    for k in KS:
        for win in WINS:
            ev = events(d, ad, k, win)
            n_ev += len(ev)
            for e in ev:
                i, i0 = e["i"], e["i0"]
                j0 = i + 1
                if j0 >= len(d) or day[j0] != day[i]:
                    continue                                    # случай в последнюю минуту дня — входить некуда
                last = int(last_idx[i])
                if j0 > last:
                    continue
                pe = float(o[j0])
                atr = float(ad[i])
                p0 = float(c[i0])
                mid = (p0 + float(c[i])) / 2                    # середина падения за окно
                base = {"tk": tk, "k": k, "win": win, "t_sig": pd.Timestamp(tn[i]), "t_in": pd.Timestamp(tn[j0]),
                        "year": int(pd.Timestamp(tn[i]).year), "hour": int(pd.Timestamp(tn[i]).hour),
                        "move_pct": (float(c[i]) / p0 - 1) * 100, "atr_pct": atr / float(c[i]) * 100,
                        "entry": pe, "p0": p0, "mid": mid}
                for st in STOPS:
                    stop = (None if st == "нет" else pe * (1 - float(st[:-1]) / 100) if st.endswith("%")
                            else pe - atr)                  # «3%» — процентный стоп от цены входа (H105, 10.12)
                    if stop is not None and stop >= pe:
                        stop = None                             # стоп уже задет на входе — считаем без стопа
                    for ex in EXITS:
                        target = mid if ex == "середина падения" else None
                        j, px, why = H1.walk(o, h, l, c, j0, last, pe, 1, stop, target)
                        if why == "время":
                            why = "закрытие дня"
                        rows.append({**base, "stop": st, "exit": ex, "t_out": pd.Timestamp(tn[j]),
                                     "px_out": float(px), "ret": (px / pe - 1) * 100 - COST, "why": why,
                                     "mins": int((tn[j] - tn[j0]).astype("timedelta64[m]").astype(np.int64))})
    t = pd.DataFrame(rows)
    t = t[t["year"] >= 2016].reset_index(drop=True)
    DER.mkdir(parents=True, exist_ok=True)
    t.to_parquet(DER / f"{tk}.parquet", index=False)
    print(f"{tk}: случаев {n_ev}, строк сделок {len(t)}, минут {len(d)}, "
          f"{d['time'].min():%d.%m.%Y}–{d['time'].max():%d.%m.%Y}", flush=True)
    return t


# ------------------------------------------------- скептик: случайные входы с той же геометрией

def random_for(tk: str, tag: str = "main", reps: int = 200, seed: int = 7,
               years: tuple[int, int] = (2021, 2026)) -> pd.DataFrame:
    """Те же сделки, но вход — в случайную минуту того же года и того же часа суток, без обвала перед входом.

    Цель и стоп берутся у настоящей сделки в процентах от входа, выход — тот же (до закрытия дня). Вариант сетки
    (tag: main — главный ослабленный, strict — вход итерации 1) читается из data/derived/h96_2/pick.json, его пишет
    h96_2_report после выбора вариантов на 2021–2023.
    """
    pick = json.loads((DER / "pick.json").read_text(encoding="utf-8"))[tag]
    k, win, st, ex = float(pick["k"]), int(pick["win"]), pick["stop"], pick["exit"]
    d = load(tk)
    ad = H1.atr_daily(d)
    o, h, l, c = (d[x].to_numpy() for x in ("open", "high", "low", "close"))
    day = d["time"].dt.normalize().to_numpy()
    last_idx = pd.Series(np.arange(len(d))).groupby(day).transform("max").to_numpy()
    yy = d["time"].dt.year.to_numpy()
    hh = d["time"].dt.hour.to_numpy()
    pool: dict[tuple[int, int], np.ndarray] = {}
    for key in set(zip(yy.tolist(), hh.tolist())):
        if not (years[0] <= key[0] <= years[1]):
            continue
        m = np.flatnonzero((yy == key[0]) & (hh == key[1]) & (np.arange(len(d)) < last_idx))
        if len(m):
            pool[key] = m
    real = []
    for e in events(d, ad, k, win):
        i, i0 = e["i"], e["i0"]
        j0 = i + 1
        if j0 >= len(d) or day[j0] != day[i] or j0 > last_idx[i] or not (years[0] <= yy[i] <= years[1]):
            continue
        pe = float(o[j0])
        mid = (float(c[i0]) + float(c[i])) / 2
        atr = float(ad[i])
        real.append({"year": int(yy[i]), "hour": int(hh[i]),
                     "tgt": (mid / pe - 1) if ex == "середина падения" else None,
                     "stp": (-atr / pe) if (st == "1 ATR" and atr < pe) else None})
    rng = np.random.default_rng(seed)
    rows = []
    for rep in range(reps):
        for r in real:
            idx = pool.get((r["year"], r["hour"]))
            if idx is None or not len(idx):
                continue
            j0 = int(rng.choice(idx))
            pe = float(o[j0])
            tgt = pe * (1 + r["tgt"]) if r["tgt"] is not None else None
            stp = pe * (1 + r["stp"]) if r["stp"] is not None else None
            j, px, why = H1.walk(o, h, l, c, j0, int(last_idx[j0]), pe, 1, stp, tgt)
            rows.append({"rep": rep, "year": r["year"], "ret": (px / pe - 1) * 100 - COST})
    t = pd.DataFrame(rows)
    DER.mkdir(parents=True, exist_ok=True)
    t.to_parquet(DER / f"rnd_{tag}_{tk}.parquet", index=False)
    print(f"{tk}: случайных сделок {len(t)} в {reps} наборах (настоящих {len(real)}), вариант {tag}", flush=True)
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tk")
    ap.add_argument("--bars")
    ap.add_argument("--rnd")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.rnd:
        random_for(a.rnd, tag=a.tag, reps=a.reps)
    elif a.bars:
        bars_for(a.bars)
    elif a.tk:
        trades_for(a.tk)
    elif a.report:
        import h96_2_report
        h96_2_report.main()
    else:
        for tk in TICKERS:
            trades_for(tk)


if __name__ == "__main__":
    main()
