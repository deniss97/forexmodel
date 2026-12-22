"""H106 «Волатильность × направление» + новые данные: вход в лонг, когда модель ждёт сильного хода И направление вверх.

План — карточка H106 (банк), критерий записан там до расчёта: на проверке 2024–2026 PF > 1.3 после издержек, итог без
2 лучших в плюсе, лучше каждой модели по отдельности и лучше случайных входов в те же часы (не больше 5 % наборов
лучше); на выборе 2021–2023 тоже в плюсе. Вопросы карточки (ответа Тимура нет) закрыты «считаем оба варианта»:
направление — модель, тренд-фильтр и смесь; горизонт — 24 и 72 часа торгов; инструменты — 19 акций, только лонг.

Модели учатся по годам на всём, что раньше (разрыв 10 дней); пороги для года берутся из прогнозов ПРЕДЫДУЩЕГО года,
сделанных тоже вне обучения. Признаки: X — панель ml_study (цена, рынок, ЦБ, дивиденды, уровни, фигуры, FUTOI, идеи);
E — внешний фон с биржи, известный накануне: RVI (волатильность из опционов), RGBI, IMOEX, юань, золото; N — новости.
Смесь — среднее рангов CatBoost, логистической регрессии и нейросети.

    scripts/h106_vol_dir.py data            # выборка и пути цены → data/derived/h106/base.parquet
    scripts/h106_vol_dir.py fit 24|72 vol|cb|lr|mlp|shuf
    scripts/h106_vol_dir.py report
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

DER = ROOT / "data" / "derived" / "h106"
OUT = ROOT / "docs" / "results" / "h106"
YEARS = range(2020, 2027)
STOP, COST = 4.0, 0.1
E = ["rvi", "rvi_d5", "rvi_z60", "rvi_rv", "rgbi5", "rgbi20", "imoex5", "imoex20", "cny1", "cny5", "gold5"]
NEWS = ["n150", "n24h", "n7d", "h_since_news", "all_news_1h"]


def ext() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "data/derived/ml_study/ext_daily.csv", parse_dates=["date"]).set_index("date").sort_index().ffill()
    l = np.log(d)
    rv = l["imoex"].diff().rolling(20).std() * np.sqrt(252) * 100
    f = pd.DataFrame({"rvi": d["rvi"], "rvi_d5": l["rvi"].diff(5), "rvi_z60": (d["rvi"] - d["rvi"].rolling(60).mean()) / d["rvi"].rolling(60).std(),
                      "rvi_rv": d["rvi"] / rv, "rgbi5": l["rgbi"].diff(5) * 100, "rgbi20": l["rgbi"].diff(20) * 100,
                      "imoex5": l["imoex"].diff(5) * 100, "imoex20": l["imoex"].diff(20) * 100, "cny1": l["cny"].diff() * 100,
                      "cny5": l["cny"].diff(5) * 100, "gold5": l["gold"].diff(5) * 100})
    f.index = f.index + pd.Timedelta(days=1)                       # известно только со следующего дня
    return f


def data() -> None:
    DER.mkdir(parents=True, exist_ok=True)
    P = pd.read_parquet(S.DER / "panel.parquet")
    ex = ext()
    out = []
    for tk in S.TK:
        h = pd.read_parquet(S.DER / f"h_{tk}.parquet"); h = h[h["volume"] > 0]
        o, hi, lo, c = (h[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        n = len(h)
        pc = np.r_[c[0], c[:-1]]
        tr = (np.maximum(hi, pc) - np.minimum(lo, pc)) / pc * 100
        cs = np.r_[0, np.cumsum(tr)]
        f = {"time": h.index}
        ent = np.r_[o[1:], np.nan]                                 # вход — открытие следующего часа
        for H in (24, 72):
            idx = np.arange(n); ok = idx + H < n
            v = np.full(n, np.nan); v[ok] = np.log((cs[idx[ok] + H + 1] - cs[idx[ok] + 1]) / H)
            r, why_t = np.full(n, np.nan), np.full(n, np.nan)
            for i in idx[ok]:
                e = ent[i]; s = e * (1 - STOP / 100)
                hit = np.flatnonzero(lo[i + 1:i + H + 1] <= s)
                if len(hit):
                    j = i + 1 + hit[0]; px = min(o[j], s)
                else:
                    j = i + H; px = c[j]
                r[i] = (px / e - 1) * 100 - COST; why_t[i] = j - i
            f[f"v{H}"], f[f"ret{H}"], f[f"len{H}"] = v, r, why_t
        b = pd.DataFrame(f)
        b["i"] = np.arange(n); b["tk"] = tk
        out.append(b)
    B = P.merge(pd.concat(out), on=["time", "tk"], how="inner")
    B = B[B["i"] % S.STRIDE == 0]
    B = B.merge(ex, left_on=B["time"].dt.normalize(), right_index=True, how="left") if False else B
    d = ex.reindex(pd.date_range(ex.index.min(), "2026-12-31")).ffill(limit=5)
    B = B.join(d, on=B["time"].dt.normalize())
    if "key_0" in B: B = B.drop(columns="key_0")
    for c_ in B.select_dtypes("float64"): B[c_] = B[c_].astype(np.float32)
    B = B.sort_values(["time", "tk"]).reset_index(drop=True)
    B.to_parquet(DER / "base.parquet", index=False)
    print(B.shape, B["time"].min(), B["time"].max(), B[E].notna().mean().round(2).to_dict())


def fit(H: int, what: str) -> None:
    B = pd.read_parquet(DER / "base.parquet")
    X, XE = S.SETS["X"], S.SETS["X"] + E
    jobs = {"vol": [("vX", S.SETS["M"]), ("vE", S.SETS["M"] + E)], "cb": [("cbX", X), ("cbE", XE), ("cbN", XE + NEWS)],
            "lr": [("lrE", XE)], "mlp": [("mlpE", XE)], "shuf": [("shE", XE)]}[what]
    rng = np.random.default_rng(1)
    res, imps = [], {}
    for name, ff in jobs:
        for y in YEARS:
            y0 = pd.Timestamp(f"{y}-01-01")
            tr = B[(B["time"] < y0 - pd.Timedelta(days=10)) & B[f"v{H}"].notna()]
            te = B[(B["time"] >= y0) & (B["time"] < pd.Timestamp(f"{y + 1}-01-01"))]
            A, T = tr[ff].to_numpy(np.float32), te[ff].to_numpy(np.float32)
            if what == "vol":
                from catboost import CatBoostRegressor
                m = CatBoostRegressor(iterations=300, depth=5, learning_rate=0.05, verbose=0, thread_count=2, random_seed=0,
                                      allow_writing_files=False).fit(A, tr[f"v{H}"].to_numpy())
                p, im = m.predict(T), m.get_feature_importance()
            else:
                yy = (tr[f"y{H}"] > 0).astype(int).to_numpy()
                if what == "shuf": yy = rng.permutation(yy)
                p, im = S.fit_predict("cb" if what == "shuf" else what, A, yy, T)
            if im is not None: imps.setdefault(name, []).append(np.asarray(im) / np.sum(im))
            res.append(pd.DataFrame({"time": te["time"], "tk": te["tk"], "m": name, "p": np.asarray(p, float)}))
            print(H, name, y, len(tr), len(te), flush=True)
    pd.concat(res).to_parquet(DER / f"p_{H}_{what}.parquet", index=False)
    (DER / f"imp_{H}_{what}.json").write_text(json.dumps({k: dict(zip(dict(jobs)[k], np.mean(v, axis=0).round(4).tolist())) for k, v in imps.items()}))


def st(r) -> dict:
    r = pd.Series(r, dtype=float).dropna()
    if len(r) < 3: return {"сделок": len(r)}
    w, l = r[r > 0].sum(), -r[r < 0].sum()
    eq = r.cumsum()
    return {"сделок": len(r), "итог, %": round(float(r.sum()), 1), "средняя, %": round(float(r.mean()), 3), "PF": round(float(w / l), 2),
            "без 2 лучших, %": round(float(r.sort_values().iloc[:-2].sum()), 1), "выигрышей, %": round(float((r > 0).mean() * 100)),
            "просадка, %": round(float((eq - eq.cummax()).min()), 1)}


def pick(D: pd.DataFrame, mask: np.ndarray, H: int) -> pd.DataFrame:
    """Сделки по сигналам: по бумаге не больше одной позиции (следующая — после выхода прошлой)."""
    d = D[mask & D[f"ret{H}"].notna().to_numpy()].sort_values(["tk", "i"])
    keep, last = [], {}
    for k, tk, i, ln in zip(d.index, d["tk"], d["i"], d[f"len{H}"]):
        if i >= last.get(tk, -1):
            keep.append(k); last[tk] = i + ln
    return D.loc[keep].sort_values("time")


def table(H: int) -> tuple[pd.DataFrame, dict]:
    B = pd.read_parquet(DER / "base.parquet", columns=["time", "tk", "i", "ema24_72", "ema72_240", f"v{H}", f"y{H}", f"ret{H}", f"len{H}"])
    p = pd.concat([pd.read_parquet(DER / f"p_{H}_{w}.parquet") for w in ("vol", "cb", "lr", "mlp", "shuf")])
    D = B.merge(p.pivot_table(index=["time", "tk"], columns="m", values="p").reset_index(), on=["time", "tk"])
    D["yr"] = D["time"].dt.year
    # пороги и ранги — по прогнозам прошлого года
    for m in ("cbX", "cbE", "cbN", "lrE", "mlpE", "shE"):
        D["r_" + m] = np.nan
        for y in range(2021, 2027):
            ref = np.sort(D.loc[D["yr"] == y - 1, m].to_numpy()); q = D["yr"] == y
            D.loc[q, "r_" + m] = np.searchsorted(ref, D.loc[q, m]) / len(ref)
    D["mix"] = D[["r_cbE", "r_lrE", "r_mlpE"]].mean(axis=1); D["r_mix"] = np.nan
    for y in range(2021, 2027):
        q = D["yr"] == y
        ref = np.sort(D.loc[D["yr"] == y - 1, "mix"].dropna().to_numpy())
        D.loc[q, "r_mix"] = np.searchsorted(ref, D.loc[q, "mix"]) / len(ref) if len(ref) else D.loc[q, "mix"]
    for m in ("vX", "vE"):
        D["r_" + m] = np.nan
        for (tk, y), g in D.groupby(["tk", "yr"]):
            ref = np.sort(D.loc[(D["tk"] == tk) & (D["yr"] == y - 1), m].to_numpy())
            if len(ref): D.loc[g.index, "r_" + m] = np.searchsorted(ref, g[m]) / len(ref)
    D = D[D["yr"] >= 2021].reset_index(drop=True)
    return D, {}


def report() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score
    OUT.mkdir(parents=True, exist_ok=True)
    rows, keepT, qual = [], {}, []
    for H in (24, 72):
        D, _ = table(H)
        for m in ("cbX", "cbE", "cbN", "lrE", "mlpE", "r_mix", "shE"):
            for nm, q in (("выбор", D["yr"] <= 2023), ("проверка", D["yr"] >= 2024)):
                d = D[q & D[f"y{H}"].notna() & D[m].notna()]
                a = [roc_auc_score(g[f"y{H}"] > 0, g[m]) for _, g in d.groupby(d["time"].dt.to_period("M")) if (g[f"y{H}"] > 0).nunique() == 2]
                qual.append({"горизонт": H, "модель": m, "период": nm, "AUC": round(roc_auc_score(d[f"y{H}"] > 0, d[m]), 4), "AUC среднее по месяцам": round(float(np.mean(a)), 4)})
        for m in ("vX", "vE"):
            for nm, q in (("выбор", D["yr"] <= 2023), ("проверка", D["yr"] >= 2024)):
                d = D[q & D[f"v{H}"].notna()]
                qual.append({"горизонт": H, "модель": m, "период": nm, "R²": round(1 - float(((d[f"v{H}"] - d[m]) ** 2).sum() / ((d[f"v{H}"] - d[f"v{H}"].mean()) ** 2).sum()), 3)})
        tr = ((D["ema24_72"] > 0) & (D["ema72_240"] > 0)).to_numpy()
        al = np.ones(len(D), bool)
        vol = {"любая": al, "сильный ход X": (D["r_vX"] >= 0.8).to_numpy(), "сильный ход +фон": (D["r_vE"] >= 0.8).to_numpy()}
        dr = {"любое": al, "тренд": tr}
        for m, nm in (("cbX", "модель"), ("cbE", "модель+фон"), ("cbN", "модель+фон+новости"), ("mix", "смесь трёх"), ("shE", "перемешанные метки")):
            dr[nm + " >50%"] = (D["r_" + m] >= 0.5).to_numpy(); dr[nm + " >80%"] = (D["r_" + m] >= 0.8).to_numpy()
        dr["смесь >50% и тренд"] = dr["смесь трёх >50%"] & tr
        dr["смесь >80% и тренд"] = dr["смесь трёх >80%"] & tr
        for vn, vm in vol.items():
            for dn, dm in dr.items():
                t = pick(D, vm & dm, H)
                keepT[(H, vn, dn)] = t[["time", "tk", f"ret{H}", "yr"]].rename(columns={f"ret{H}": "ret"})
                a, b = t[t["yr"] <= 2023], t[t["yr"] >= 2024]
                rows.append({"часов": H, "волатильность": vn, "направление": dn, **{k + " выбор": v for k, v in st(a[f"ret{H}"]).items()},
                             **{k + " проверка": v for k, v in st(b[f"ret{H}"]).items()},
                             "лет в плюсе": f"{int((t.groupby('yr')[f'ret{H}'].sum() > 0).sum())}/6"})
        D[["time", "tk", "i", "yr", f"ret{H}", f"len{H}", "r_vX", "r_vE", "r_mix", "r_cbE"]].to_parquet(DER / f"D_{H}.parquet", index=False)
    T = pd.DataFrame(rows); Q = pd.DataFrame(qual)
    T.to_csv(OUT / "grid.csv", index=False); Q.to_csv(OUT / "quality.csv", index=False)
    pd.to_pickle(keepT, DER / "trades.pkl")
    pd.set_option("display.width", 260, "display.max_rows", 300, "display.max_columns", 30)
    print(Q.to_string())
    print(T[["часов", "волатильность", "направление", "сделок выбор", "PF выбор", "итог, % выбор", "сделок проверка", "PF проверка", "средняя, % проверка", "итог, % проверка", "без 2 лучших, % проверка", "лет в плюсе"]].to_string())


if __name__ == "__main__":
    {"data": data, "report": report, "fit": lambda: fit(int(sys.argv[2]), sys.argv[3])}[sys.argv[1]]()
