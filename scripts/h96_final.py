"""H96, окончательная проверка перед запуском (план недели 07.12, п. 1): «покупка после обвала» на свежих данных.

Правило — главный вариант итерации 2 (docs/results/h96_2.md), без единой подстройки: падение на 1.5 дневных ATR за
120 минут (не через ночь и не в первые 30 минут дня), вход по открытию следующей минуты, без стопа, цель — середина
пройденного падения, иначе выход на закрытии дня; издержки 0.05% на сторону. Только лонг, только 19 акций (наш счёт —
акции Т-Инвестиций; фьючерсы золота и серебра на нём не торгуем).

Что нового против итерации 2:
  1. Данные до сегодняшнего дня (живые минутки контура), то есть кусок после 20.11.2026, которого расчёт не видел.
  2. 2026 год по месяцам и последние 3 месяца — работает ли правило сейчас, а не в среднем.
  3. Можно ли это купить на нашем счёте: лот × цена против слота 5 тыс. ₽ (ТЗ инференса: 15 тыс., до 3 позиций).
  4. Сколько сигналов в месяц ждать и сколько из них одновременно.
  5. Насколько итог чувствителен к проскальзыванию на входе (входим в минуту после обвала, где спред шире).

    scripts/h96_final.py --tk SBER      # сделки одной бумаги → data/derived/h96_final/<бумага>.parquet
    scripts/h96_final.py --report       # таблицы и графики → docs/results/h96_final.md, docs/results/h96_final/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import h96_2_crash_buy as H2  # noqa: E402

DER = ROOT / "data" / "derived" / "h96_final"
OUT = ROOT / "docs" / "results" / "h96_final"
DOC = ROOT / "docs" / "results" / "h96_final.md"
LIVE = ROOT / "data" / "raw" / "live"
H2.DER = DER
for tk in ("SBER", "GAZP", "LKOH"):                       # полная история + живые минутки до сегодня
    H2.SRC[tk] = LIVE / f"{tk}_1m_live.csv"
STOCKS = H2.STOCKS
MAIN = {"k": 1.5, "win": 120, "stop": "нет", "exit": "середина падения"}
CUT = pd.Timestamp("2026-11-21")                          # итерация 2 считалась на данных до 20.11.2026
SLOT = 5000.0
SURF, INK, INK2, GRID, C1, C2 = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"


def md(df: pd.DataFrame, index: bool = True) -> str:
    """Таблица markdown без tabulate."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join("" if (isinstance(v, float) and v != v) else str(v) for v in r) + " |"
             for r in d.itertuples(index=False)]
    return "\n".join(rows)


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    if not len(r):
        return {"сделок": 0}
    eq = r.cumsum()
    win, loss = r[r > 0].sum(), -r[r < 0].sum()
    return {"сделок": len(r), "итог, %": round(r.sum(), 1), "выигрышей, %": round((r > 0).mean() * 100),
            "ожидание, %": round(r.mean(), 2), "PF": round(win / loss, 2) if loss > 0 else float("inf"),
            "без 2 лучших, %": round(r.sort_values().iloc[:-2].sum(), 1) if len(r) > 2 else float("nan"),
            "просадка, %": round(float((eq - eq.cummax()).min()), 1)}


def lots() -> pd.DataFrame:
    """Лот и цена сейчас — ISS, один запрос на весь режим TQBR."""
    import moex_data as md
    j = md.get_json("engines/stock/markets/shares/boards/TQBR/securities",
                    **{"securities.columns": "SECID,LOTSIZE,PREVPRICE", "marketdata.columns": "SECID,LAST"})
    s = pd.DataFrame(j["securities"]["data"], columns=j["securities"]["columns"]).set_index("SECID")
    m = pd.DataFrame(j["marketdata"]["data"], columns=j["marketdata"]["columns"]).set_index("SECID")
    s["price"] = m["LAST"].fillna(s["PREVPRICE"]) if "LAST" in m else s["PREVPRICE"]
    s = s.loc[s.index.intersection(STOCKS)].copy()
    s["lot_rub"] = s["LOTSIZE"] * s["price"].astype(float)
    s["fits_slot"] = s["lot_rub"] <= SLOT
    return s


def report() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = pd.concat([pd.read_parquet(DER / f"{tk}.parquet") for tk in STOCKS if (DER / f"{tk}.parquet").exists()])
    m = t[(t["k"] == MAIN["k"]) & (t["win"] == MAIN["win"]) & (t["stop"] == MAIN["stop"]) & (t["exit"] == MAIN["exit"])]
    m = m.sort_values("t_in").reset_index(drop=True)
    with open(LIVE / "SBER_1m_live.csv", "rb") as f:          # конец данных — последняя минута живого файла
        f.seek(-300, 2)
        last_day = pd.Timestamp(f.read().decode().strip().splitlines()[-1].split(",")[6])
    OUT.mkdir(parents=True, exist_ok=True)
    m.to_csv(OUT / "trades_main.csv", index=False)
    P = {"выбор 2021–2023": (m["t_in"] >= "2021-01-01") & (m["t_in"] < "2024-01-01"),
         "проверка 2024 – 20.11.2026 (итерация 2)": (m["t_in"] >= "2024-01-01") & (m["t_in"] < CUT),
         f"новое: 21.11 – {last_day:%d.%m.%Y}": m["t_in"] >= CUT,
         "последние 3 месяца": m["t_in"] >= last_day - pd.Timedelta(days=92),
         "2026 год целиком": m["t_in"] >= "2026-01-01"}
    per = {k: stats(m.loc[v, "ret"]) for k, v in P.items()}
    m26 = m[m["t_in"] >= "2026-01-01"]
    by_month = m26.groupby(m26["t_in"].dt.to_period("M"))["ret"].agg(["count", "sum", "mean"]).round(2)
    by_year = m.groupby(m["t_in"].dt.year)["ret"].agg(["count", "sum"]).round(1)
    by_tk26 = m26.groupby("tk")["ret"].agg(["count", "sum", "mean"]).round(2).sort_values("sum")
    # проскальзывание на входе: каждые +0.05 п.п. к издержкам сделки
    chk = m[m["t_in"] >= "2024-01-01"]["ret"]
    slip = {f"+{x:.2f} п.п.": stats(chk - x) for x in (0.0, 0.05, 0.1, 0.2, 0.3)}
    # одновременные позиции (по 19 бумагам) и сигналов в месяц
    ev = pd.concat([pd.DataFrame({"t": m["t_in"], "d": 1}), pd.DataFrame({"t": m["t_out"], "d": -1})]).sort_values(["t", "d"])
    conc = int(ev["d"].cumsum().max())
    rec = m[m["t_in"] >= "2024-01-01"]
    per_month = float(rec.groupby(rec["t_in"].dt.to_period("M")).size().reindex(
        pd.period_range("2024-01", last_day.to_period("M"), freq="M"), fill_value=0).mean())
    try:
        lt = lots()
        fit = lt[lt["fits_slot"]].index.tolist()
        lots_tab = lt[["LOTSIZE", "price", "lot_rub", "fits_slot"]].sort_values("lot_rub")
    except Exception as e:                                   # сеть — не повод валить отчёт
        lt, fit, lots_tab = None, [], pd.DataFrame({"ошибка": [str(e)]})
    fitm = m[m["tk"].isin(fit)] if fit else m.iloc[0:0]
    per_fit = {k: stats(fitm.loc[v.loc[fitm.index] if len(fitm) else v, "ret"]) for k, v in P.items()} if fit else {}

    # графики
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.4), facecolor=SURF)
    for a in ax:
        a.set_facecolor(SURF); a.grid(True, color=GRID, lw=0.6); [a.spines[s].set_visible(False) for s in ("top", "right")]
    r24 = m[m["t_in"] >= "2021-01-01"]
    ax[0].plot(r24["t_in"], r24["ret"].cumsum(), color=C1, lw=1.4)
    ax[0].axvline(pd.Timestamp("2024-01-01"), color=INK2, ls=":", lw=1)
    ax[0].axvline(CUT, color=C2, ls="--", lw=1.2)
    ax[0].text(CUT, ax[0].get_ylim()[1] * 0.95, " новое", color=C2, fontsize=9)
    ax[0].set_title("накопленный итог на слот, % (19 акций, 2021 → сегодня)", loc="left", fontsize=11)
    bm = by_month["sum"]
    ax[1].bar([str(p) for p in bm.index], bm.values, color=[C1 if v >= 0 else C2 for v in bm.values])
    for i, (p, n) in enumerate(by_month["count"].items()):
        ax[1].text(i, bm.iloc[i], f" {n}", ha="center", va="bottom" if bm.iloc[i] >= 0 else "top", fontsize=8, color=INK2)
    ax[1].tick_params(axis="x", labelrotation=60)
    ax[1].set_title("2026 по месяцам: итог %, над столбиком — число сделок", loc="left", fontsize=11)
    new = per[f"новое: 21.11 – {last_day:%d.%m.%Y}"]
    fig.suptitle(f"H96, окончательная проверка: правило итерации 2 без изменений; новых сделок после 20.11 — "
                 f"{new.get('сделок', 0)}, итог {new.get('итог, %', 0)}%", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(OUT / "final.png", dpi=120, facecolor=SURF); plt.close(fig)

    def tab(d: dict) -> str:
        df = pd.DataFrame(d).T
        return md(df)
    res = {"last_day": str(last_day), "periods": per, "per_fit": per_fit, "slip": slip, "max_concurrent": conc,
           "signals_per_month_2024plus": round(per_month, 1), "fit": fit}
    (OUT / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    newt = m[m["t_in"] >= CUT][["tk", "t_sig", "t_in", "move_pct", "entry", "t_out", "px_out", "ret", "why"]]
    DOC.write_text(f"""# H96: окончательная проверка «покупки после обвала» перед запуском (07.12)

Правило — главный вариант итерации 2 без изменений: падение на 1.5 дневных ATR за 120 минут, вход по открытию
следующей минуты, без стопа, цель — середина падения, иначе закрытие дня; издержки 0.05% на сторону; 19 акций.
Данные — минутки до {last_day:%d.%m.%Y} (живой контур), то есть с куском после 20.11.2026, которого прошлые расчёты
не видели. Скрипт: `scripts/h96_final.py`.

## Итог по периодам

{tab(per)}

## Если покупать только то, что влезает в слот 5 тыс. ₽ ({len(fit)} бумаг: {', '.join(fit)})

{tab(per_fit) if per_fit else '(нет данных о лотах)'}

## Лоты и цены сейчас (ISS)

{md(lots_tab)}

## 2026 по месяцам

{md(by_month.rename(columns={'count': 'сделок', 'sum': 'итог, %', 'mean': 'ожидание, %'}))}

## По годам

{md(by_year.rename(columns={'count': 'сделок', 'sum': 'итог, %'}))}

## 2026 по бумагам

{md(by_tk26.rename(columns={'count': 'сделок', 'sum': 'итог, %', 'mean': 'ожидание, %'}))}

## Проскальзывание на входе (проверка 2024 → сегодня, добавка к издержкам сделки)

{tab(slip)}

## Спред в минуту входа (снимки стакана с 14.11.2026, `scripts/h96_spread.py`)

{md(pd.read_csv(OUT / "spread_at_entry.csv"), index=False) if (OUT / "spread_at_entry.csv").exists() else "(нет)"}

## Нагрузка на счёт

* Сигналов в месяц (2024 → сегодня, 19 бумаг): {per_month:.1f}.
* Больше всего одновременно открытых сделок: {conc}.

## Новые сделки после 20.11.2026

{md(newt.round(3), index=False) if len(newt) else '(сигналов не было)'}

![итог](h96_final/final.png)
""", encoding="utf-8")
    print(json.dumps({"last_day": str(last_day), "new": new, "fit": fit, "per_month": round(per_month, 1), "conc": conc},
                     ensure_ascii=False))
    for k, v in per.items():
        print(k, v)
    print("слот:", per_fit)
    print("проскальзывание:", {k: (v.get("PF"), v.get("итог, %")) for k, v in slip.items()})
    print(by_month)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tk")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.tk:
        H2.trades_for(a.tk)
    if a.report:
        report()


if __name__ == "__main__":
    main()
