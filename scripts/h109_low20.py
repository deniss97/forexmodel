"""H109, часть 1: дневные минимумы для признака «цена у минимума за 20 сессий».

Минутки читаются из готового кэша reports/_cache/*_1m.pkl (он же используется в журнале экспериментов) — это в
десятки раз быстрее, чем перечитывать CSV. Поправка на дивиденды — та же, что в H96, иначе минимум прошлых сессий
нельзя сравнивать с ценой сигнала.

Выход — data/derived/h109/low20.parquet: бумага, день, минимум 20 прошлых сессий (без текущей).

    scripts/h109_low20.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import h96_2_crash_buy as H2  # noqa: E402
from forexmodel.data.dividends import adjust_for_dividends, load_dividends  # noqa: E402

CACHE = ROOT / "reports" / "_cache"
DER = ROOT / "data" / "derived" / "h109"
DIV = ROOT / "data" / "dividends" / "moex_dividends.csv"


def main() -> None:
    rows = []
    for tk in H2.UNIVERSE:
        f = CACHE / f"{H2.SRC[tk].stem}_1m.pkl"
        if not f.exists():
            print(f"{tk}: кэша нет ({f.name})", flush=True)
            continue
        d = pd.read_pickle(f)[["time", "low", "close"]]
        d["time"] = pd.to_datetime(d["time"])
        if tk in H2.SHARES:
            d = adjust_for_dividends(d, load_dividends(DIV, tk), time_col="time")
        g = d.set_index("time")["low"].resample("1D").min().dropna()
        prev = g.rolling(20).min().shift()                 # минимум 20 прошлых сессий, без текущей
        rows.append(pd.DataFrame({"tk": tk, "day": prev.index, "low20": prev.to_numpy()}).dropna())
        print(f"{tk}: дней {len(g)}, {g.index.min():%d.%m.%Y}–{g.index.max():%d.%m.%Y}", flush=True)
        del d, g, prev
    if rows:
        out = pd.concat(rows, ignore_index=True)
        DER.mkdir(parents=True, exist_ok=True)
        out.to_parquet(DER / "low20.parquet", index=False)
        print(f"готово: {len(out)} строк → {DER / 'low20.parquet'}", flush=True)


if __name__ == "__main__":
    main()
