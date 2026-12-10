"""H78, платный канал: разрез итогов h78_paid.py по месяцам и по периодам записи (дополнение 10.12.2026 — полный журнал
09.01–01.06.2026). Читает reports/h78_paid/trades.csv (после h78_paid.py), пишет reports/h78_paid/periods.md
(журнал и отчёт — частные, в git не входят).

    scripts/h78_paid_periods.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "h78_paid"


def st(r: pd.Series) -> dict:
    r = r.dropna()
    if not len(r):
        return {"сделок": 0}
    loss = -r[r < 0].sum()
    return {"сделок": len(r), "средняя, %": round(r.mean(), 2), "итог, %": round(r.sum(), 1),
            "в плюсе, %": round((r > 0).mean() * 100), "PF": round(r[r > 0].sum() / loss, 2) if loss > 0 else np.inf}


def md(df: pd.DataFrame) -> str:
    d = df.reset_index()
    rows = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    rows += ["| " + " | ".join("" if (isinstance(v, float) and v != v) else str(v) for v in x) + " |"
             for x in d.itertuples(index=False)]
    return "\n".join(rows)


def main() -> None:
    t = pd.read_csv(OUT / "trades.csv", parse_dates=["open", "close"])
    t["месяц"] = t["open"].dt.to_period("M").astype(str)
    parts = []
    for col, name in (("ret_author", "как автор"), ("ret_5m", "+5 мин"), ("ret_60m", "+60 мин")):
        g = t.groupby("месяц")[col].apply(lambda s: pd.Series(st(s))).unstack()
        g.columns = [f"{name}: {c}" for c in g.columns]
        parts.append(g)
    by_m = pd.concat(parts, axis=1)
    keep = [c for c in by_m.columns if c.startswith("как автор") or c.endswith("средняя, %") or c.endswith("PF")]
    by_m = by_m[keep]
    side = pd.DataFrame({f"{s} {p}": st(t.loc[(t["side"] == s) & m, "ret_5m"])
                         for s in ("long", "short")
                         for p, m in (("янв–май", t["open"] < "2026-06-01"), ("июн–авг", t["open"] >= "2026-06-01"))}).T
    (OUT / "periods.md").write_text(f"""# Канал: итоги по месяцам (журнал 09.01–01.09.2026)

## По месяцам входа

{md(by_m)}

## Лонг и шорт, подписчик +5 мин, янв–май против июн–авг

{md(side)}
""", encoding="utf-8")
    print(by_m.to_string()); print(side.to_string())


if __name__ == "__main__":
    main()
