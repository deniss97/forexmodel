"""H96: спред и глубина стакана в минуту входа «покупки после обвала» против обычных минут того же дня (снимки стакана
Т-Инвестиций раз в 15 с, есть с 14.11.2026; часы с Диска: yadisk:forexmodel/стакан/<год>/<дата>/<ЧЧ>.jsonl.gz).

    scripts/h96_spread.py <папка со скачанными часами>   (файлы <дата>_<ЧЧ>.jsonl.gz, час — МСК)
"""
import gzip, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SLOT = 5000.0


def book_cost(asks, rub):
    """Сколько выше лучшей цены придётся заплатить, чтобы купить на rub рублей по стакану (лоты не учитываются)."""
    left, paid, qty = rub, 0.0, 0.0
    for p, n in asks:
        v = min(left, p * n * 1.0)
        paid += v; qty += v / p; left -= v
        if left <= 0:
            break
    return paid / qty if qty else np.nan


def main(folder):
    rows = []
    for f in sorted(Path(folder).glob("*.jsonl.gz")):
        for line in gzip.open(f, "rt"):
            r = json.loads(line)
            if not r.get("a") or not r.get("b"):
                continue
            a, b = r["a"][0][0], r["b"][0][0]
            mid = (a + b) / 2
            rows.append({"s": r["s"], "t": pd.Timestamp(r["t"]).tz_convert("Europe/Moscow").tz_localize(None),
                         "spread_bp": (a - b) / mid * 1e4, "cost_bp": (book_cost(r["a"], SLOT * 20) / mid - 1) * 1e4})
    ob = pd.DataFrame(rows)
    tr = pd.read_csv(ROOT / "docs/results/h96_final/trades_main.csv", parse_dates=["t_in"])
    tr = tr[tr["t_in"] >= ob["t"].min()]
    out = []
    for _, x in tr.iterrows():
        s = ob[ob["s"] == x["tk"]]
        at = s[(s["t"] >= x["t_in"] - pd.Timedelta(minutes=1)) & (s["t"] <= x["t_in"] + pd.Timedelta(minutes=1))]
        norm = s[(s["t"].dt.date == x["t_in"].date()) & ((s["t"] - x["t_in"]).abs() > pd.Timedelta(minutes=30))]
        out.append({"бумага": x["tk"], "вход": x["t_in"], "спред на входе, б.п.": round(at["spread_bp"].median(), 1),
                    "спред обычно, б.п.": round(norm["spread_bp"].median(), 1),
                    "доплата за 100 тыс. по стакану, б.п.": round(at["cost_bp"].median(), 1),
                    "снимков": len(at), "итог сделки, %": round(x["ret"], 2)})
    o = pd.DataFrame(out)
    print(o.to_string(index=False))
    o.to_csv(ROOT / "docs/results/h96_final/spread_at_entry.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
