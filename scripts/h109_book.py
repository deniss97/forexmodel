"""H109, часть 2 — надстройка по стакану: добавляет ли наш стакан (глубина 20, снимок раз в 15 секунд, запись с
13.11.2026) что-нибудь к оценке продолжения резкого движения.

Снимки лежат на Яндекс Диске: yadisk:forexmodel/стакан/<год>/<дата>/<ЧЧ>.jsonl.gz (час по МСК, все бумаги в одном
файле). Читаем потоком только те часы, в которые у нас есть размеченные минуты движения (data/derived/h109/mins_*),
на сервер ничего не кладём. На каждую минуту берём последний снимок: перекос объёма между покупкой и продажей
(5 ближних уровней и все 20), толщина ближнего уровня и спред.

Случаев за месяц мало по определению, поэтому вывод предварительный — число минут печатается прямо в отчёте.

    scripts/h109_book.py      → docs/results/h109/book.csv, строки для черновика части 2
"""
from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
DER = ROOT / "data" / "derived" / "h109"
OUT = ROOT / "docs" / "results" / "h109"
RCLONE = Path.home() / "bin" / "rclone"
REMOTE = "yadisk:forexmodel/стакан"
START = "2026-11-13"


def hours_needed(d: pd.DataFrame) -> list[tuple[str, str]]:
    t = pd.to_datetime(d["t"])
    return sorted({(f"{x:%Y-%m-%d}", f"{x:%H}") for x in t})


def read_hour(day: str, hour: str, tks: set[str]) -> pd.DataFrame:
    """Минутные срезы стакана из одного часового файла: последний снимок каждой минуты по каждой бумаге."""
    rel = f"{day[:4]}/{day}/{hour}.jsonl.gz"
    r = subprocess.run([str(RCLONE), "cat", f"{REMOTE}/{rel}"], capture_output=True, check=False)
    if r.returncode != 0 or not r.stdout:
        return pd.DataFrame()
    rows = []
    for line in gzip.decompress(r.stdout).splitlines():
        try:
            o = json.loads(line)
        except Exception:                                   # noqa: BLE001 — битая строка в конце часа
            continue
        if o.get("s") not in tks:
            continue
        b, a = o.get("b") or [], o.get("a") or []
        if not b or not a:
            continue
        bv5, av5 = sum(x[1] for x in b[:5]), sum(x[1] for x in a[:5])
        bv, av = sum(x[1] for x in b), sum(x[1] for x in a)
        rows.append({"tk": o["s"], "t": pd.Timestamp(o["t"]).tz_convert("Europe/Moscow").tz_localize(None).floor("min"),
                     "перекос 5 уровней": (bv5 - av5) / (bv5 + av5) if bv5 + av5 else np.nan,
                     "перекос 20 уровней": (bv - av) / (bv + av) if bv + av else np.nan,
                     "толщина ближней покупки, лотов": b[0][1], "толщина ближней продажи, лотов": a[0][1],
                     "спред, %": (a[0][0] - b[0][0]) / b[0][0] * 100 if b[0][0] else np.nan})
    if not rows:
        return pd.DataFrame()
    w = pd.DataFrame(rows).sort_values("t")
    return w.groupby(["tk", "t"], as_index=False).last()


def main() -> None:
    d = pd.concat([pd.read_parquet(p) for p in sorted(DER.glob("mins_*.parquet"))], ignore_index=True)
    d["t"] = pd.to_datetime(d["t"])
    d = d[d["t"] >= START]
    print(f"размеченных минут движения в окне записи стакана: {len(d)}, "
          f"событий {d['t_sig'].nunique() if len(d) else 0}", flush=True)
    if d.empty:
        return
    tks = set(d["tk"])
    parts = []
    for day, hour in hours_needed(d):
        w = read_hour(day, hour, tks)
        print(f"{day} {hour}: строк стакана {len(w)}", flush=True)
        if len(w):
            parts.append(w)
    if not parts:
        print("снимков стакана за эти часы нет", flush=True)
        return
    book = pd.concat(parts, ignore_index=True)
    m = d.merge(book, on=["tk", "t"], how="inner")
    cols = ["перекос 5 уровней", "перекос 20 уровней", "спред, %"]
    rows = []
    for c in cols:
        x = m[np.isfinite(m[c])]
        if len(x) < 20:
            continue
        rows.append({"признак стакана": c, "минут": len(x),
                     "среднее, когда продолжилось": round(float(x[x["y"] == 1][c].mean()), 4),
                     "среднее, когда откатило": round(float(x[x["y"] == 0][c].mean()), 4),
                     "доля продолжений": round(float(x["y"].mean()), 3)})
    r = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    if len(r):
        r.to_csv(OUT / "book.csv", index=False)
        print(r.to_string(index=False), flush=True)
    print(f"минут со стаканом: {len(m)}, событий {m['t_sig'].nunique()}, "
          f"бумаг {m['tk'].nunique()}", flush=True)


if __name__ == "__main__":
    main()
