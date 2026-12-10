"""H78, Газпромбанк Инвестиции: полный список сделок подписчика с датами (просьба Тимура на созвоне 07.12 —
«посмотреть, какие сделки и когда были открыты»). Берёт уже посчитанные сделки h78_gpb.py
(data/derived/h78_gpb/trades.csv, вариант «следующий день»): вход по открытию дня после поста, выход через 20 / 60 /
120 торговых дней, издержки 0.1 %. Цены входа/выхода — из дневных свечей кеша.

    scripts/h78_gpb_list.py      # → docs/results/h78/h78_gpb_trades.md и .csv
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DER = ROOT / "data" / "derived" / "h78_gpb"
OUT = ROOT / "docs" / "results" / "h78"


def px(tk: str, day: str, col: str) -> float | None:
    f = DER / f"{tk}_1d.csv"
    if not f.exists() or not isinstance(day, str):
        return None
    d = pd.read_csv(f)
    tcol = "begin" if "begin" in d else d.columns[0]
    r = d[d[tcol].astype(str).str[:10] == day[:10]]
    return round(float(r[col].iloc[0]), 2) if len(r) else None


def main() -> None:
    t = pd.read_csv(DER / "trades.csv")
    t = t[t["variant"] == "следующий день"]
    w = t.pivot_table(index=["id", "dt", "name", "ticker", "entry"], columns="h",
                      values=["exit", "ret", "idx", "exc"], aggfunc="first")
    rows = []
    for (pid, dt, name, tk, entry), r in w.iterrows():
        row = {"пост": f"{dt[:16]}", "бумага": name, "тикер": tk, "вход (открытие)": entry,
               "цена входа": px(tk, entry, "open")}
        for h in (20, 60, 120):
            ex = r.get(("exit", h))
            if isinstance(ex, str):
                row[f"выход {h}д"] = ex
                row[f"цена {h}д"] = px(tk, ex, "close")
                row[f"итог {h}д, %"] = round(float(r[("ret", h)]) * 100, 1)
                row[f"IMOEX {h}д, %"] = round(float(r[("idx", h)]) * 100, 1)
            else:
                row[f"выход {h}д"] = "ещё открыта"
        rows.append(row)
    L = pd.DataFrame(rows).sort_values("пост").reset_index(drop=True)
    L.index += 1
    L.to_csv(OUT / "h78_gpb_trades.csv", encoding="utf-8")
    yr = L.assign(год=L["пост"].str[:4]).groupby("год").agg(
        идей=("тикер", "size"),
        **{f"в плюсе за 60д, %": ("итог 60д, %", lambda s: round((s.dropna() > 0).mean() * 100))},
        **{"средняя 60д, %": ("итог 60д, %", lambda s: round(s.mean(), 1))},
        **{"IMOEX 60д, %": ("IMOEX 60д, %", lambda s: round(s.mean(), 1))})
    cols = ["пост", "бумага", "тикер", "вход (открытие)", "цена входа", "выход 60д", "цена 60д", "итог 60д, %",
            "IMOEX 60д, %", "итог 20д, %", "итог 120д, %"]

    def md(df: pd.DataFrame) -> str:
        d = df.reset_index()
        out = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
        out += ["| " + " | ".join("" if (isinstance(v, float) and v != v) else str(v) for v in x) + " |"
                for x in d.itertuples(index=False)]
        return "\n".join(out)

    (OUT / "h78_gpb_trades.md").write_text(f"""# Газпромбанк Инвестиции: все сделки подписчика по датам

Все {len(L)} лонг-идей по акциям с 01.2023 (посты «Инвестидея»). Вход — открытие следующего торгового дня после поста;
выход — закрытие через 20 / 60 / 120 торговых дней (в посте срока нет, он в приложении). Издержки 0.1 %, цена без
дивидендов. IMOEX — ход индекса за те же дни. Полная таблица с датами выхода для всех сроков —
`h78_gpb_trades.csv`; расчёт и сравнение со случайными входами — `h78_gpb.md` (`scripts/h78_gpb_list.py`).

## По годам (срок 60 торговых дней)

{md(yr)}

## Сделки

{md(L[cols])}
""", encoding="utf-8")
    print(yr.to_string())
    print(len(L), "сделок")


if __name__ == "__main__":
    main()
