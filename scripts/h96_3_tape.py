"""H96.3, признак разворота по ленте: минутная дельта покупок и продаж в дни сделок «покупки после обвала».

Лента обезличенных сделок лежит на Яндекс Диске: yadisk:обезличенные сделки/<год>/<дата>.csv.gz (вся биржа,
50–90 МБ за день, колонки TRADE_TS (UTC), TICKER_CC, DIRECTION — сторона инициатора, PRICE, QUANTITY, TRADE_SOURCE).
Читаем потоком (`rclone cat | gzip -dc | grep`), на сервер ничего не копируем; на выходе по дню — маленький parquet
data/derived/h96_3/tape/<дата>.parquet: строка на бумагу и минуту МСК (объём и число сделок по инициатору). Готовые
дни пропускаются, поэтому прерванный прогон продолжается с места.

Берём только дни, в которые была сделка главного варианта итерации 2 (1.5 ATR за 120 минут) с 2022 года — раньше
ленты нет. Фьючерсы золота и серебра в ленту не идут: там одна серия торгуется несколькими контрактами сразу, и
смешивать их в один поток нельзя — признак по ленте считается только по 19 акциям.

    scripts/h96_3_tape.py --days            # какие дни нужны и сколько уже готово
    scripts/h96_3_tape.py --jobs 2          # читать ленту (долго: ~1.5 минуты на день)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

DER2 = ROOT / "data" / "derived" / "h96_2"
OUT = ROOT / "data" / "derived" / "h96_3" / "tape"
RCLONE = Path.home() / "bin" / "rclone"
SRC = "yadisk:обезличенные сделки"
STOCKS = ["SBER", "GAZP", "LKOH", "TATN", "NVTK", "GMKN", "ROSN", "VTBR", "PLZL", "SNGSP", "IRAO", "CHMF", "NLMK",
          "MAGN", "RTKM", "TRNFP", "AFLT", "ALRS", "AFKS"]
MAIN = dict(k=1.5, win=120, stop="нет", exit="середина падения")


def trade_days() -> list[pd.Timestamp]:
    """Дни сделок главного варианта итерации 2 по 19 акциям, с 2022 года (раньше ленты нет)."""
    days = set()
    for tk in STOCKS:
        f = DER2 / f"{tk}.parquet"
        if not f.exists():
            continue
        t = pd.read_parquet(f, columns=["k", "win", "stop", "exit", "t_sig"])
        t = t[(t["k"] == MAIN["k"]) & (t["win"] == MAIN["win"]) & (t["stop"] == MAIN["stop"])
              & (t["exit"] == MAIN["exit"])]
        t = t[pd.to_datetime(t["t_sig"]) >= "2022-01-01"]
        days |= set(pd.to_datetime(t["t_sig"]).dt.normalize())
    return sorted(days)


def remote_rel(day: pd.Timestamp) -> str:
    return f"{day:%Y}/{day:%Y-%m-%d}.csv.gz"


def on_disk(days: list[pd.Timestamp]) -> set[str]:
    """Какие из нужных дней вообще выгружены на Диск (у свежих дней ленты может ещё не быть)."""
    have = set()
    for y in sorted({d.year for d in days}):
        r = subprocess.run([str(RCLONE), "lsf", f"{SRC}/{y}/"], capture_output=True, text=True, check=False)
        have |= {f[:-7] for f in r.stdout.split() if f.endswith(".csv.gz")}
    return have


def read_minutes(rel: str) -> pd.DataFrame:
    """Минутные свёртки ленты за день: объём и число сделок по инициатору, по бумаге и минуте МСК."""
    pat = r"^[^,]*,(" + "|".join(STOCKS) + r")_TQBR,"
    cmd = f"{RCLONE} cat '{SRC}/{rel}' | gzip -dc | grep -E '{pat}'"
    p = subprocess.Popen(["bash", "-o", "pipefail", "-c", cmd], stdout=subprocess.PIPE)
    acc = []
    reader = pd.read_csv(p.stdout, header=None, usecols=[0, 1, 2, 3, 4, 5], chunksize=200_000,
                         names=["ts", "tk", "dir", "price", "qty", "src", "uid"],
                         dtype={"tk": "category", "dir": "category", "src": "category", "price": "float64",
                                "qty": "int64"})
    for ch in reader:
        ch = ch[(ch["src"] == "EXCHANGE") & ch["dir"].isin(["BUY", "SELL"]) & (ch["qty"] > 0)]
        if ch.empty:
            continue
        # метка времени в ленте — UTC, свечи у нас по Москве
        t = pd.to_datetime(ch["ts"].str.slice(0, 19), format="%Y-%m-%dT%H:%M:%S") + pd.Timedelta(hours=3)
        g = pd.DataFrame({"tk": ch["tk"].astype(str).str.split("_").str[0], "min": t.dt.floor("1min"),
                          "dir": ch["dir"].astype(str), "qty": ch["qty"].to_numpy(),
                          "rub": ch["price"].to_numpy() * ch["qty"].to_numpy()})
        a = g.groupby(["tk", "min", "dir"], observed=True).agg(qty=("qty", "sum"), rub=("rub", "sum"),
                                                               n=("qty", "size")).reset_index()
        acc.append(a)
    rc = p.wait()
    if rc not in (0, 1):                 # grep без совпадений — 1, это не ошибка
        raise RuntimeError(f"{rel}: конвейер вернул {rc}")
    if not acc:
        return pd.DataFrame(columns=["tk", "min", "buy", "sell", "rub_buy", "rub_sell", "n_buy", "n_sell"])
    a = pd.concat(acc, ignore_index=True)
    a = a.groupby(["tk", "min", "dir"], observed=True).sum().reset_index()
    w = a.pivot_table(index=["tk", "min"], columns="dir", values=["qty", "rub", "n"], fill_value=0)
    w.columns = [f"{x}_{y.lower()}" for x, y in w.columns]
    w = w.reset_index().rename(columns={"qty_buy": "buy", "qty_sell": "sell"})
    for c in ("buy", "sell", "rub_buy", "rub_sell", "n_buy", "n_sell"):
        if c not in w:
            w[c] = 0
    return w[["tk", "min", "buy", "sell", "rub_buy", "rub_sell", "n_buy", "n_sell"]]


def one_day(day: pd.Timestamp) -> str:
    f = OUT / f"{day:%Y-%m-%d}.parquet"
    if f.exists():
        return f"{day:%Y-%m-%d}: уже есть"
    try:
        w = read_minutes(remote_rel(day))
    except Exception as e:                                 # noqa: BLE001 — день мог не выгрузиться на Диск
        return f"{day:%Y-%m-%d}: ОШИБКА {e}"
    OUT.mkdir(parents=True, exist_ok=True)
    w.to_parquet(f, index=False)
    return f"{day:%Y-%m-%d}: минут {len(w)}, бумаг {w['tk'].nunique() if len(w) else 0}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", action="store_true", help="только показать, сколько дней нужно и сколько готово")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="сколько дней читать за прогон (0 — все)")
    a = ap.parse_args()
    days = trade_days()
    done = {p.stem for p in OUT.glob("*.parquet")} if OUT.exists() else set()
    todo = [d for d in days if f"{d:%Y-%m-%d}" not in done]
    # сначала дни проверки 2024–2026, потом выбора 2021–2023: если лента не успеет дочитаться, у признака всё равно
    # будет полный период проверки
    todo = [d for d in todo if d.year >= 2024] + [d for d in todo if d.year < 2024]
    have = on_disk(days)
    miss = [d for d in todo if f"{d:%Y-%m-%d}" not in have]
    todo = [d for d in todo if f"{d:%Y-%m-%d}" in have]
    print(f"дней со сделками с 2022: {len(days)}, готово {len(days) - len(todo) - len(miss)}, осталось {len(todo)}, "
          f"нет на Диске {len(miss)}"
          + (f" (с {min(miss):%d.%m.%Y})" if miss else ""), flush=True)
    if a.days:
        return
    if a.limit:
        todo = todo[:a.limit]
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for msg in ex.map(one_day, todo):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
