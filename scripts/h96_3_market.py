"""H96.3, признак разворота «падала бумага или весь рынок»: минутный индекс из 19 акций первого эшелона.

Индекс — равновзвешенный: на каждую минуту берём средний логарифмический прирост закрытий тех бумаг, по которым
минута есть (у разных бумаг разная история и разные пропуски). Накопленная сумма этих средних и есть индекс; движение
рынка за окно падения считается как разница индекса между началом и концом окна.

Память: минутки читаются по одной бумаге куском по 400 тыс. строк, в накопителе только две колонки (сумма приростов и
счётчик бумаг) по минутам — около 2 млн строк.

Выход — data/derived/h96_3/market.parquet: time, lr (средний прирост за минуту), n (сколько бумаг посчитано).

    scripts/h96_3_market.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "derived" / "h96_3"
STOCKS = ["SBER", "GAZP", "LKOH", "TATN", "NVTK", "GMKN", "ROSN", "VTBR", "PLZL", "SNGSP", "IRAO", "CHMF", "NLMK",
          "MAGN", "RTKM", "TRNFP", "AFLT", "ALRS", "AFKS"]
SRC = {"SBER": RAW / "SBER_1m_15-26.csv", "GAZP": RAW / "GAZP_1m_15-26_upd.csv", "LKOH": RAW / "LKOH_1m_15-26.csv"}


def minutes(tk: str) -> pd.Series:
    """Логарифмический прирост закрытия за минуту (только подряд идущие минуты одного дня)."""
    src = SRC.get(tk, RAW / "moex" / f"{tk}_1m.csv")
    tcol = "begin" if "begin" in pd.read_csv(src, nrows=1).columns else "time"
    parts = []
    for ch in pd.read_csv(src, usecols=[tcol, "close"], chunksize=400_000):
        ch = ch.rename(columns={tcol: "time"})
        ch["time"] = pd.to_datetime(ch["time"])
        parts.append(ch[ch["time"] >= "2015-12-01"])
    d = pd.concat(parts, ignore_index=True).drop_duplicates("time").sort_values("time")
    t = d["time"].to_numpy()
    c = d["close"].to_numpy(float)
    lr = np.r_[np.nan, np.log(c[1:] / c[:-1])]
    # прирост через ночь и через длинный перерыв в данных не берём: это не минутное движение рынка
    gap = np.r_[np.timedelta64(10 ** 9, "m"), np.diff(t).astype("timedelta64[m]")]
    ok = np.isfinite(lr) & (gap <= np.timedelta64(5, "m")) & (np.abs(lr) < 0.2)
    return pd.Series(lr[ok], index=pd.DatetimeIndex(t[ok]), dtype="float32")


def main() -> None:
    tot = pd.Series(dtype="float64")
    cnt = pd.Series(dtype="float64")
    for tk in STOCKS:
        s = minutes(tk)
        tot = tot.add(s.astype("float64"), fill_value=0.0)
        cnt = cnt.add(pd.Series(1.0, index=s.index), fill_value=0.0)
        print(f"{tk}: минут {len(s)}, в индексе всего минут {len(tot)}", flush=True)
        del s
    d = pd.DataFrame({"time": tot.index, "lr": (tot / cnt).to_numpy(), "n": cnt.to_numpy().astype("int16")})
    d = d.sort_values("time").reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_parquet(OUT / "market.parquet", index=False)
    print(f"индекс: минут {len(d)}, {d['time'].min():%d.%m.%Y}–{d['time'].max():%d.%m.%Y}, "
          f"бумаг в минуте в среднем {d['n'].mean():.1f}")


if __name__ == "__main__":
    main()
