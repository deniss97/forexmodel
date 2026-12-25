"""H105 + новые данные: помогает ли фильтру сигналов 1.0 ATR (сейчас 5 CatBoost на признаках X без ЦБ) то, чего он не видел:
  V — признаки последних минут (объём 5 минут к обычному — единственный выживший признак H109; ход и отскок 5 минут);
  E — внешний фон накануне (RVI, RGBI, IMOEX, юань, золото — h106_vol_dir.ext);
  W — прогноз модели волатильности H106 на 24 часа (сделан вне обучения) и смесь направления оттуда же.
Критерий (записан до расчёта): набор берём в живой контур, только если на 2024–2026 PF и итог связки выше нынешнего фильтра,
не хуже минимум в 2 годах из 3 и преимущество больше, чем у 95 % наборов с тем же числом случайных признаков.
Обучение — по годам на сигналах с 2021 г., ансамбль 5 запусков, порог — медиана прогнозов на обучении (как в контуре).
Сделки — со стопом 4 % (data/derived/h105_stops), цель середина падения.

    scripts/h105_mix.py feats SBER      # признаки последних минут → data/derived/h105_mix/<бумага>.parquet
    scripts/h105_mix.py run             # → docs/results/h105_mix/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
DER = ROOT / "data" / "derived" / "h105_mix"
OUT = ROOT / "docs" / "results" / "h105_mix"
V = ["vol5", "r5", "share5", "pos_range", "off_low", "down_run"]
YEARS = [2023, 2024, 2025, 2026]


def feats(tk: str) -> None:
    import h96_final  # noqa: F401 — живые минутки SBER/GAZP/LKOH
    import h96_3_crash_buy as H3
    DER.mkdir(parents=True, exist_ok=True)
    t = pd.read_parquet(ROOT / "data/derived/h105_stops" / f"{tk}.parquet")
    ev = t.loc[(t["win"] == 120) & (t["k"] == 1.0) & (t["t_sig"] >= "2021-01-01"), "t_sig"].drop_duplicates().sort_values()
    d = H3.load(tk)
    base = H3.vol5_base(d)
    tn = d["time"].to_numpy()
    rows = []
    for ts in ev:
        i = int(np.searchsorted(tn, np.datetime64(ts)))
        if i >= len(tn) or tn[i] != np.datetime64(ts):
            continue
        i0 = int(np.searchsorted(tn, tn[i] - np.timedelta64(120, "m"), side="right")) - 1
        a = max(i0 - 100, 0)
        w = d.iloc[a:i + 1].reset_index(drop=True)
        rows.append({"tk": tk, "t_sig": ts, **H3.minute_feats(w, i - a, i0 - a, base[a:i + 1])})
    pd.DataFrame(rows).to_parquet(DER / f"{tk}.parquet", index=False)
    print(tk, len(ev), len(rows), flush=True)


def run() -> None:
    import h105_stops as ST
    import h106_vol_dir as D
    import h96_ml_filter as F
    import ml_study as S
    OUT.mkdir(parents=True, exist_ok=True)
    t = ST.load(); t = t[t["stop"] == "4%"]
    b = t[(t["k"] == 1.0) & (t["t_sig"] >= "2021-01-08")]
    E = b.rename(columns={"t_sig": "t_ev"})[["tk", "t_ev", "move_pct", "atr_pct", "ret", "t_in", "t_out", "why"]]
    X = F.features(E, S.SETS["N"])
    X = X.merge(pd.concat([pd.read_parquet(f) for f in DER.glob("*.parquet")]).rename(columns={"t_sig": "t_ev"}), on=["tk", "t_ev"], how="left")
    ex = D.ext(); ex = ex.reindex(pd.date_range(ex.index.min(), "2026-12-31")).ffill(limit=5)
    X = X.join(ex, on=X["t_ev"].dt.normalize())
    P = pd.read_parquet(D.DER / "D_24.parquet", columns=["time", "tk", "r_vE", "r_mix"])
    P["t_close"] = P["time"] + pd.Timedelta(hours=1)
    X = pd.merge_asof(X.sort_values("t_ev"), P.drop(columns="time").sort_values("t_close"), left_on="t_ev", right_on="t_close", by="tk",
                      direction="backward", tolerance=pd.Timedelta(days=4), suffixes=("", "_p"))
    print("заполнено:", X[V + ["rvi", "r_vE", "r_mix"]].notna().mean().round(2).to_dict())
    base = F.FS["X без ЦБ"]
    W = ["r_vE", "r_mix"]
    rng = np.random.default_rng(105)
    for i in range(12): X[f"z{i}"] = rng.normal(size=len(X))
    sets = {"сейчас (X без ЦБ)": base, "+ объём и минуты": base + V, "+ только объём 5 мин": base + ["vol5"], "+ фон (RVI, ОФЗ, юань…)": base + D.E,
            "+ прогнозы моделей H106": base + W, "+ всё": base + V + D.E + W}
    A = t[(t["k"] == 1.5) & (t["t_in"] >= "2024-01-01")].assign(src="1.5")
    cols = ["tk", "t_in", "t_out", "ret", "src", "why"]

    def score(ff, seeds=range(5)):
        ps = []
        for s in seeds:
            q = F.predict(X, ff, "2021-01-08", s); q["seed"] = s; ps.append(q)
        q = pd.concat(ps).groupby(["tk", "t_ev"]).agg(ret=("ret", "first"), year=("year", "first"), p=("p", "mean"), thr=("thr50", "mean")).reset_index()
        q["take"] = q["p"] >= q["thr"]
        return q.merge(E[["tk", "t_ev", "t_in", "t_out", "why"]], on=["tk", "t_ev"])

    from sklearn.metrics import roc_auc_score
    res, curves, dec = {}, {}, {}
    for k, ff in sets.items():
        q = score(ff); u = q[q["year"] >= 2024]
        tk_ = u[u["take"]]
        eq, acc = ST.account(A[cols], tk_.assign(src="1.0+модель")[cols])
        yr = {int(y): ST.pf(g["ret"]) for y, g in tk_.groupby("year")}
        res[k] = {"AUC": round(roc_auc_score(u["ret"] > 0, u["p"]), 3), "взято": len(tk_), "PF взятых": ST.pf(tk_["ret"]), "средняя, %": round(tk_["ret"].mean(), 3),
                  "PF по годам": yr, "PF 2023": ST.pf(q[(q["year"] == 2023) & q["take"]]["ret"]), **{"счёт: " + a: v for a, v in acc.items()}}
        curves[k] = eq; dec[k] = q
        print(k, json.dumps(res[k], ensure_ascii=False), flush=True)
    u = dec["сейчас (X без ЦБ)"]; u = u[u["year"] >= 2024]
    res["без модели (все 1.0)"] = {"взято": len(u), "PF взятых": ST.pf(u["ret"]), "средняя, %": round(u["ret"].mean(), 3)}
    v = u.merge(X[["tk", "t_ev", "vol5"]], on=["tk", "t_ev"])
    for nm, m in (("объём ≥ 11.1", v["vol5"] >= 11.1), ("объём ≥ 11.1 и модель", (v["vol5"] >= 11.1) & v["take"]), ("объём ≥ 11.1 или модель", (v["vol5"] >= 11.1) | v["take"])):
        x = v[m]; eq, acc = ST.account(A[cols], x.assign(src="1.0")[cols])
        res["правило: " + nm] = {"взято": len(x), "PF взятых": ST.pf(x["ret"]), "средняя, %": round(x["ret"].mean(), 3), "PF по годам": {int(y): ST.pf(g["ret"]) for y, g in x.groupby("year")}, **{"счёт: " + a: b_ for a, b_ in acc.items()}}
        print(nm, json.dumps(res["правило: " + nm], ensure_ascii=False))
    noise = []
    for r in range(20):
        for i in range(12): X[f"z{i}"] = rng.normal(size=len(X))
        q = score(base + [f"z{i}" for i in range(6)], seeds=range(2)); x = q[(q["year"] >= 2024) & q["take"]]
        noise.append((ST.pf(x["ret"]), round(float(x["ret"].sum()), 1)))
    res["шум: PF с 6 случайными признаками"] = {"медиана": float(np.median([a for a, _ in noise])), "95 %": float(np.percentile([a for a, _ in noise], 95)), "макс": max(a for a, _ in noise)}
    print(res["шум: PF с 6 случайными признаками"])
    pd.to_pickle({"curves": curves, "dec": dec}, DER / "run.pkl")
    (OUT / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    feats(sys.argv[2]) if sys.argv[1] == "feats" else run()
