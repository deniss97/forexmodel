"""H105, стопы для связки «H96 1.5 всегда + 1.0 по модели» (созвон 07.12: Тимур — нужен далёкий стоп −3…−5 %,
в H96 бывали сделки −19…−20 %; стоп как ограничение риска, а не ради PF).

Сделки H96 пересчитываются тем же кодом (h96_2_crash_buy через h96_final: живые минутки, вход по открытию следующей
минуты, цель — середина падения, иначе закрытие дня, издержки 0.05 % на сторону) с вариантами стопа: нет / 3 % / 4 % /
5 % / 1 ATR. Стоп проверяется первым в каждой минуте; если минута открылась ниже стопа — выход по открытию.
Решения модели («беру / пропускаю» для 1.0 ATR) — те же, что в h105_more account (h96_ml_monthly.parquet, переобучение
раз в месяц): стоп меняет только выход, не отбор. Счёт — 3 слота × 5 тыс. ₽, не больше одной позиции на бумагу.

    scripts/h105_stops.py --tk SBER     # сделки одной бумаги → data/derived/h105_stops/<бумага>.parquet
    scripts/h105_stops.py --report      # → docs/results/h105_stops.md, docs/results/h105_stops/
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
import h96_final  # noqa: E402,F401  — живые минутки SBER/GAZP/LKOH
import h96_2_crash_buy as H2  # noqa: E402

DER = ROOT / "data" / "derived" / "h105_stops"
OUT = ROOT / "docs" / "results" / "h105_stops"
DOC = ROOT / "docs" / "results" / "h105_stops.md"
ML = ROOT / "data" / "derived" / "ml_study" / "h96_ml_monthly.parquet"
STOPS = ["нет", "5%", "4%", "3%", "1 ATR"]
SLOT, LIMIT = 5000.0, 3
FROM = pd.Timestamp("2024-01-01")


def pf(r) -> float:
    r = np.asarray(r, float)
    l = -r[r < 0].sum()
    return round(float(r[r > 0].sum() / l), 2) if l > 0 else float("inf")


def st(r: pd.Series) -> dict:
    r = pd.Series(r, dtype=float).dropna()
    if not len(r):
        return {"сделок": 0}
    eq = r.cumsum()
    return {"сделок": len(r), "PF": pf(r), "ожидание, %": round(float(r.mean()), 3), "итог, %": round(float(r.sum()), 1),
            "худшая, %": round(float(r.min()), 1), "просадка, %": round(float((eq - eq.cummax()).min()), 1),
            "стопов": None}


def load() -> pd.DataFrame:
    t = pd.concat([pd.read_parquet(f) for f in sorted(DER.glob("*.parquet"))])
    return t[(t["win"] == 120) & (t["exit"] == "середина падения")]


def account(A: pd.DataFrame, B: pd.DataFrame) -> tuple[pd.Series, dict]:
    t = pd.concat([A, B]).sort_values("t_in").reset_index(drop=True)
    open_, rows = [], []
    for r in t.itertuples():
        open_ = [o for o in open_ if o[0] > r.t_in]
        if len(open_) < LIMIT and all(o[1] != r.tk for o in open_):
            open_.append((r.t_out, r.tk)); rows.append((r.t_out, SLOT * r.ret / 100, r.src, r.why))
    s = pd.Series([v for _, v, _, _ in rows], index=[d for d, _, _, _ in rows]).sort_index()
    eq = s.cumsum(); mth = s.groupby(s.index.to_period("M")).sum()
    return eq, {"сделок": len(s), "стопов": sum(w == "стоп" for *_, w in rows), "итог, ₽": round(float(s.sum())),
                "PF": pf(s), "худшая, ₽": round(float(s.min())), "просадка, ₽": round(float((eq - eq.cummax()).min())),
                "худший месяц, ₽": round(float(mth.min())), "месяцев в плюсе": f"{int((mth > 0).sum())}/{len(mth)}"}


def md(df: pd.DataFrame) -> str:
    d = df.reset_index()
    rows = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    rows += ["| " + " | ".join("" if (isinstance(v, float) and v != v) else str(v) for v in r) + " |"
             for r in d.itertuples(index=False)]
    return "\n".join(rows)


def report() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    t = load()
    M = pd.read_parquet(ML)
    M["take"] = M["p"] >= M["thr_all"]
    res, curves, single = {}, {}, {}
    for s in STOPS:
        a = t[(t["k"] == 1.5) & (t["stop"] == s)]
        b = t[(t["k"] == 1.0) & (t["stop"] == s)]
        # все сделки 1.5 ATR с 2016 — где стоп срабатывает и что срезает
        x = st(a["ret"]); x["стопов"] = int((a["why"] == "стоп").sum()); single[f"1.5 ATR 2016→, стоп {s}"] = x
        A = a[a["t_in"] >= FROM].assign(src="1.5")
        mb = b.merge(M[["tk", "t_ev", "take"]], left_on=["tk", "t_sig"], right_on=["tk", "t_ev"])
        B = mb[mb["take"]].assign(src="1.0+модель")
        cols = ["tk", "t_in", "t_out", "ret", "src", "why"]
        curves[s], res[f"стоп {s}"] = account(A[cols], B[cols])
        x = st(pd.concat([A, B])["ret"]); x["стопов"] = int((pd.concat([A, B])["why"] == "стоп").sum())
        single[f"связка 2024→ (все сделки), стоп {s}"] = x
    acc = pd.DataFrame(res).T
    one = pd.DataFrame(single).T
    # худшие сделки связки без стопа и что с ними при стопах
    base = t[(t["stop"] == "нет") & (t["t_in"] >= "2016-01-01") & (t["k"] == 1.5)].nsmallest(8, "ret")
    worst = []
    for r in base.itertuples():
        row = {"бумага": r.tk, "вход": f"{r.t_in:%d.%m.%Y %H:%M}", "без стопа, %": round(r.ret, 1)}
        for s in STOPS[1:]:
            v = t[(t["tk"] == r.tk) & (t["t_sig"] == r.t_sig) & (t["k"] == 1.5) & (t["stop"] == s)]["ret"]
            row[f"стоп {s}, %"] = round(float(v.iloc[0]), 1) if len(v) else None
        worst.append(row)
    worst = pd.DataFrame(worst).set_index("бумага")
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=130)
    for s, eq in curves.items():
        ax.plot(eq.index, eq.values, lw=1.6 if s in ("нет", "5%") else 1.1, label=f"стоп {s}")
    ax.axhline(0, color="#999", lw=0.6)
    ax.set_title("Связка «H96 1.5 всегда + 1.0 по модели», счёт 3 × 5 тыс. ₽, 2024 → сегодня", fontsize=11)
    ax.set_ylabel("₽"); ax.legend(frameon=False, fontsize=9); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(OUT / "stops_account.png"); plt.close(fig)
    last = t["t_in"].max()
    DOC.write_text(f"""# H105: стопы для связки «H96 1.5 всегда + 1.0 по модели» (10.12.2026)

Просьба Тимура на созвоне 07.12: далёкий стоп −3…−5 % как ограничение риска (в H96 бывали сделки −19…−20 %).
Сделки H96 пересчитаны тем же кодом с вариантами стопа (`scripts/h105_stops.py`, данные до {last:%d.%m.%Y}); решения
модели те же, что в H105 (переобучение раз в месяц), стоп меняет только выход. Стоп проверяется первым в каждой
минуте; минута, открывшаяся ниже стопа, — выход по открытию (проскальзывание учтено).

## Счёт 3 × 5 тыс. ₽, 2024 → сегодня

{md(acc)}

## Сделки без ограничения счёта

{md(one)}

## Худшие сделки H96 1.5 ATR и что с ними делает стоп

{md(worst)}

![счёт](h105_stops/stops_account.png)
""", encoding="utf-8")
    print(acc.to_string()); print(one.to_string()); print(worst.to_string())
    (OUT / "summary.json").write_text(json.dumps({"account": res, "trades": single}, ensure_ascii=False, indent=1,
                                                 default=str), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tk")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.tk:
        H2.DER = DER
        H2.STOPS = tuple(STOPS)
        H2.trades_for(a.tk)
    if a.report:
        report()


if __name__ == "__main__":
    main()
