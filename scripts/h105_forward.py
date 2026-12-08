"""Две проверки 07.12 (поздно вечером), разведка:

1. H105 «почти вперёд»: модель, обученная на сигналах до 22.10.2026, ничего не знала про ноябрь–декабрь. Её решения
   на 01.11 → 07.12.2026 — как бумажный режим задним числом: связка «H96 1.5 всегда + 1.0 по модели» против H96 1.5
   и всех сигналов 1.0 (прогнозы — data/derived/ml_study/h96_ml_monthly.parquet, переобучение раз в месяц).
2. H39/H95 (разведка, планы ждут ответов): фигуры кода Тимура (H74, вход на дату known_at) как сигнал, модель-фильтр
   (те же признаки, CatBoost) решает — брать ли фигуру. Таргет — ход за 72 ч в ATR > 0. По годам 2019–2026, обучение
   только на прошлом, 3 запуска + перемешанные метки.

    scripts/h105_forward.py fwd | figs
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ml_study as S  # noqa: E402
import h105_more as H  # noqa: E402


def fwd() -> None:
    M = pd.read_parquet(S.DER / "h96_ml_monthly.parquet")
    M = M[M["t_ev"] >= "2026-11-01"].copy()
    M["take"] = M["p"] >= M["thr_all"]
    t10 = H.trades(1.0); t10 = t10[(t10["stop"] == "нет") & (t10["exit"] == "середина падения")]
    t15 = H.trades(1.5); t15 = t15[(t15["stop"] == "нет") & (t15["exit"] == "середина падения") & (t15["t_in"] >= "2026-11-01")]
    m10 = t10.merge(M[["tk", "t_ev", "p", "take"]], left_on=["tk", "t_sig"], right_on=["tk", "t_ev"])
    out = {"сигналов 1.0": len(m10), "модель взяла": int(m10["take"].sum()), "сигналов 1.5": len(t15),
           "все 1.0": H.st(m10["ret"]), "1.0 взятые моделью": H.st(m10.loc[m10["take"], "ret"]),
           "1.0 пропущенные моделью": H.st(m10.loc[~m10["take"], "ret"]), "1.5": H.st(t15["ret"])}
    m10[["tk", "t_sig", "p", "take", "ret"]].sort_values("t_sig").to_csv(S.DER / "fwd_nov.csv", index=False)
    H.save("fwd", out)


def figs() -> None:
    f = pd.read_csv(ROOT / "docs/results/h74_timur/forward.csv")
    f = f[f["pat"].isin(S.BULL) & f["h72"].notna()]
    E = pd.DataFrame({"tk": f["ticker"], "t_ev": pd.to_datetime(f["date"]) + pd.Timedelta(hours=10, minutes=1),
                      "ret": f["h72"], "move_pct": np.nan, "atr_pct": np.nan})
    E = E[E["tk"].isin(S.TK)]
    Pf = pd.read_parquet(S.DER / "panel.parquet")
    yrs = list(range(2019, 2027))
    res = {}
    for lab, sh in (("настоящие метки", False), ("перемешанные", True)):
        runs = []
        for sd in (0, 1, 2):
            d = S.meta(Pf, E, H.FEATS, "cb", yrs, shuffle=sh, seed=sd, tag=f"figs:{lab}:{sd}")
            a, k = d["все"], d["модель берёт"]
            runs.append({"все": H.st(a), "взято": H.st(k),
                         "2024–2026 все / взято, ожид. ATR": [round(float(a[a.index >= "2024"].mean()), 3),
                                                              round(float(k[k.index >= "2024"].mean()), 3)]})
        res[lab] = runs
    H.save("figs", {"фигур (бычьи, 19 бумаг)": len(E), "ход в ATR за 72 ч; PF — в единицах ATR": res})


if __name__ == "__main__":
    {"fwd": fwd, "figs": figs}[sys.argv[1]]()
