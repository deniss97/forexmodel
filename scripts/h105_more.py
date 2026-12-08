"""H105, дальнейшие эксперименты с моделью-фильтром (07.12, вечер). Вариант модели — тот, что предложен для прода:
H96 широкий (1.0 ATR за 120 мин) + CatBoost на признаках X без календаря ЦБ, обучение на сигналах с 2021 года.

Части (каждая — отдельный запуск, результат в data/derived/ml_study/more_<часть>.json):
  parity  — репетиция прода на ноябре 2026: признаки цены и рынка пересчитаны так, как их посчитал бы живой контур
            (сырые минутки без поправки на дивиденды, только закрытые часы до сигнала), FUTOI — как в живом контуре
            (дневной файл не обновляется с 23.10 → пусто), фигуры и идеи — на дату сигнала; сравнение признаков и
            решений «беру / пропускаю» с историческими.
  account — счёт 3 слота × 5 тыс. ₽: H96 1.5 всегда; 1.0 + модель; связка «1.5 всегда + 1.0 по модели»; то же с
            очерёдностью по прогнозу внутри 15 минут; не больше одной позиции на бумагу.
  window  — длина окна обучения: расширяющееся с 2016 / 2019 / 2021, скользящие 2 и 3 года.
  hp      — настройки CatBoost: перебор на 2021–2022 → 2023, выбранные один раз на 2024–2026.
  size    — размер по уверенности: полный слот, если прогноз выше медианы прогнозов прошлых взятых сигналов, иначе половина.
  exit    — выход для отобранных моделью: середина падения / закрытие дня, без стопа / стоп 1 ATR.
  s4648   — тот же фильтр на S46 и S48 (SBER, GAZP, LKOH; 3 запуска, перемешанные метки для контроля).

    scripts/h105_more.py <часть>      затем  scripts/h105_more.py report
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
import h96_ml_filter as F  # noqa: E402

DER = S.DER
OUT = ROOT / "docs" / "results" / "h105_more"
DOC = ROOT / "docs" / "results" / "h105_more.md"
FEATS = F.FS["X без ЦБ"]
FF = FEATS + ["move_pct", "atr_pct", "ev_hour"]
SLOT, LIMIT = 5000.0, 3


def pf(r) -> float:
    r = np.asarray(r, float)
    l = -r[r < 0].sum()
    return round(float(r[r > 0].sum() / l), 2) if l > 0 else float("inf")


def st(r) -> dict:
    r = pd.Series(r, dtype=float).dropna()
    if len(r) < 3:
        return {"сделок": len(r)}
    return {"сделок": len(r), "PF": pf(r), "ожидание, %": round(float(r.mean()), 3), "итог, %": round(float(r.sum()), 1),
            "без 2 лучших, %": round(float(r.sort_values().iloc[:-2].sum()), 1)}


def cb(params: dict | None = None, seed: int = 0):
    from catboost import CatBoostClassifier
    p = dict(iterations=300, depth=5, learning_rate=0.05, verbose=0, thread_count=2, random_seed=seed,
             allow_writing_files=False)
    p.update(params or {})
    return CatBoostClassifier(**p)


def events() -> pd.DataFrame:
    return F.features(S.events_h96(1.0), S.SETS["N"])


def trades(k: float) -> pd.DataFrame:
    t = pd.concat([pd.read_parquet(ROOT / "data/derived/h96_final" / f"{tk}.parquet") for tk in S.TK])
    return t[(t["k"] == k) & (t["win"] == 120)]


def save(name: str, obj) -> None:
    (DER / f"more_{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(obj, ensure_ascii=False, indent=1, default=str))


# ------------------------------------------------------------------------------------------- parity
def raw_hourly(tk: str) -> pd.DataFrame:
    import h96_final  # noqa: F401
    import h96_2_crash_buy as H2
    src = H2.SRC[tk]
    parts = []
    for ch in pd.read_csv(src, usecols=lambda c: c in ("begin", "time", "open", "high", "low", "close", "volume"),
                          chunksize=400_000):
        tcol = "begin" if "begin" in ch else "time"
        ch = ch.rename(columns={tcol: "time"})
        ch = ch[ch["time"].astype(str) >= "2026-03-01"]
        if len(ch):
            ch["time"] = pd.to_datetime(ch["time"]); parts.append(ch)
    d = pd.concat(parts).drop_duplicates("time").set_index("time").sort_index()
    h = d.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    return h.dropna(subset=["close"])


def parity() -> None:
    X = events()
    nov = X[(X["t_ev"] >= "2026-11-01") & (X["t_ev"] < "2026-12-01")].copy()
    H = {tk: raw_hourly(tk) for tk in S.TK}
    S.log("сырые часы готовы")
    rows = []
    for _, e in nov.iterrows():
        t = e["t_ev"]
        r_all = {}
        for tk, h in H.items():
            hc = h[h.index + pd.Timedelta(hours=1) <= t]
            if len(hc) < 600:
                continue
            f = S.price_feats(hc.iloc[-1500:]).iloc[-1]
            r_all[tk] = f
        own = r_all[e["tk"]].copy()
        mk = pd.DataFrame(r_all).T
        own["mkt_r1"], own["mkt_r24"], own["mkt_r72"] = mk["r1"].mean(), mk["r24"].mean(), mk["r72"].mean()
        own["breadth24"], own["disp24"] = (mk["r24"] < 0).mean(), mk["r24"].std()
        own["mkt_crash"] = float((mk["crash"] > 0).sum())
        own["rel24"], own["rel72"] = own["r24"] - own["mkt_r24"], own["r72"] - own["mkt_r72"]
        live = e.copy()
        for c in own.index:
            if c in live.index:
                live[c] = own[c]
        live["futoi5"] = np.nan                                      # дневной FUTOI в контуре не обновляется с 23.10
        rows.append(live)
    L = pd.DataFrame(rows)
    # модель — как в проде на 01.11.2026 (обучение на сигналах с 2021 до 22.10)
    tr = X[(X["t_ev"] >= "2021-01-08") & (X["t_ev"] < pd.Timestamp("2026-11-01") - pd.Timedelta(days=10))]
    ps_h, ps_l, ptr = [], [], []
    for sd in (0, 1, 2):
        m = cb(seed=sd); m.fit(tr[FF].to_numpy(np.float32), (tr["ret"] > 0).astype(int))
        ps_h.append(m.predict_proba(nov[FF].to_numpy(np.float32))[:, 1])
        ps_l.append(m.predict_proba(L[FF].to_numpy(np.float32))[:, 1])
        ptr.append(m.predict_proba(tr[FF].to_numpy(np.float32))[:, 1])
    ph, pl, thr = np.mean(ps_h, 0), np.mean(ps_l, 0), float(np.median(np.mean(ptr, 0)))
    diff = {}
    for c in FEATS:
        a, b = nov[c].to_numpy(float), L[c].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum():
            scale = np.nanstd(X[c].to_numpy(float)) or 1
            diff[c] = round(float(np.median(np.abs(a[ok] - b[ok])) / scale), 3)
    th, tl = ph >= thr, pl >= thr
    save("parity", {"сигналов в ноябре": len(nov), "решение совпало, %": round(float((th == tl).mean() * 100), 1),
                    "история берёт": int(th.sum()), "контур взял бы": int(tl.sum()),
                    "корреляция прогнозов": round(float(np.corrcoef(ph, pl)[0, 1]), 3),
                    "средний |разница прогнозов|": round(float(np.mean(np.abs(ph - pl))), 4),
                    "итог взятых: история / контур, %": [round(float(nov.loc[th, 'ret'].sum()), 2), round(float(nov.loc[tl, 'ret'].sum()), 2)],
                    "расхождение признаков (медиана |Δ| в σ), худшие": dict(sorted(diff.items(), key=lambda x: -x[1])[:8])})


# ------------------------------------------------------------------------------------------- account
def account() -> None:
    M = pd.read_parquet(DER / "h96_ml_monthly.parquet")
    M["take"] = M["p"] >= M["thr_all"]
    t10 = trades(1.0); t10 = t10[(t10["stop"] == "нет") & (t10["exit"] == "середина падения")]
    t15 = trades(1.5); t15 = t15[(t15["stop"] == "нет") & (t15["exit"] == "середина падения") & (t15["t_in"] >= "2024-01-01")]
    m10 = t10.merge(M[["tk", "t_ev", "p", "take"]], left_on=["tk", "t_sig"], right_on=["tk", "t_ev"])
    A = t15.assign(p=np.inf, src="1.5")[["tk", "t_in", "t_out", "ret", "p", "src"]]
    B = m10[m10["take"]].assign(src="1.0+модель")[["tk", "t_in", "t_out", "ret", "p", "src"]]

    def run(t: pd.DataFrame, priority: bool = False) -> tuple[pd.Series, dict]:
        t = t.sort_values("t_in").reset_index(drop=True)
        if priority:                                         # внутри окна 15 минут — сначала самые уверенные
            t["blk"] = t["t_in"].dt.floor("15min")
            t = t.sort_values(["blk", "p"], ascending=[True, False]).reset_index(drop=True)
        open_, rows = [], []
        for r in t.itertuples():
            open_ = [o for o in open_ if o[0] > r.t_in]
            if len(open_) < LIMIT and all(o[1] != r.tk for o in open_):
                open_.append((r.t_out, r.tk)); rows.append((r.t_out, SLOT * r.ret / 100, r.src))
        s = pd.Series([v for _, v, _ in rows], index=[d for d, _, _ in rows]).sort_index()
        eq = s.cumsum(); mth = s.groupby(s.index.to_period("M")).sum()
        src = pd.Series([x for _, _, x in rows]).value_counts().to_dict()
        return eq, {"сделок": len(s), "из них": src, "итог, ₽": round(float(s.sum())), "PF": pf(s),
                    "просадка, ₽": round(float((eq - eq.cummax()).min())), "худший месяц, ₽": round(float(mth.min())),
                    "месяцев в плюсе": f"{int((mth > 0).sum())}/{len(mth)}"}
    # «уверенные» 1.0: прогноз выше медианы прогнозов последних 100 взятых раньше сигналов (только прошлое)
    Bs = B.sort_values("t_in").reset_index(drop=True)
    conf = [len(Bs.loc[:i - 1]) < 20 or r.p >= Bs.loc[:i - 1, "p"].tail(100).median() for i, r in enumerate(Bs.itertuples())]
    Bc = Bs[np.array(conf)]
    V = {"H96 1.5 всегда": (A, False), "H96 1.0 + модель": (B, False),
         "связка: 1.5 + только уверенные 1.0": (pd.concat([A, Bc]), True),
         "связка: 1.5 всегда + 1.0 по модели": (pd.concat([A, B]), False),
         "связка + очерёдность по прогнозу": (pd.concat([A, B]), True)}
    out, curves = {}, {}
    for k, (t, pr) in V.items():
        curves[k], out[k] = run(t, pr)
    pd.concat({k: v for k, v in curves.items()}, names=["вариант", "дата"]).rename("₽").to_csv(DER / "more_account_curves.csv")
    save("account", out)


# ------------------------------------------------------------------------------------------- window
def window() -> None:
    X = events()
    W = {"с 2016 (вся история)": ("exp", "2016-01-01"), "с 2019": ("exp", "2019-01-01"), "с 2021": ("exp", "2021-01-08"),
         "последние 3 года": ("roll", 3), "последние 2 года": ("roll", 2)}
    out = {}
    for name, (kind, v) in W.items():
        tk_all, all_ = [], []
        per = {}
        for y in (2024, 2025, 2026):
            y0 = pd.Timestamp(f"{y}-01-01")
            start = pd.Timestamp(v) if kind == "exp" else y0 - pd.DateOffset(years=v)
            tr = X[(X["t_ev"] >= start) & (X["t_ev"] < y0 - pd.Timedelta(days=10))]
            te = X[(X["t_ev"] >= y0) & (X["t_ev"] < pd.Timestamp(f"{y + 1}-01-01"))]
            ps, ptr = [], []
            for sd in (0, 1, 2):
                m = cb(seed=sd); m.fit(tr[FF].to_numpy(np.float32), (tr["ret"] > 0).astype(int))
                ps.append(m.predict_proba(te[FF].to_numpy(np.float32))[:, 1])
                ptr.append(m.predict_proba(tr[FF].to_numpy(np.float32))[:, 1])
            take = np.mean(ps, 0) >= np.median(np.mean(ptr, 0))
            tk_all.append(te.loc[take, "ret"]); all_.append(te["ret"])
            per[y] = f"{pf(te['ret'])} → {pf(te.loc[take, 'ret'])} ({int(take.sum())})"
            S.log("window", name, y, len(tr), per[y])
        out[name] = {"сигналов в обучении (2024)": None, **st(pd.concat(tk_all)), "по годам": per}
    save("window", out)


# ------------------------------------------------------------------------------------------- hp
def hp() -> None:
    X = events()
    tr = X[(X["t_ev"] >= "2021-01-08") & (X["t_ev"] < "2022-12-22")]
    va = X[(X["t_ev"] >= "2023-01-01") & (X["t_ev"] < "2024-01-01")]
    grid = []
    for depth in (3, 5, 7):
        for it in (150, 300, 600):
            for w in (None, "Balanced"):
                prm = {"depth": depth, "iterations": it, **({"auto_class_weights": w} if w else {})}
                m = cb(prm); m.fit(tr[FF].to_numpy(np.float32), (tr["ret"] > 0).astype(int))
                p = m.predict_proba(va[FF].to_numpy(np.float32))[:, 1]
                thr = np.median(m.predict_proba(tr[FF].to_numpy(np.float32))[:, 1])
                r = va.loc[p >= thr, "ret"]
                grid.append({"depth": depth, "iterations": it, "weights": w or "нет", "PF 2023": pf(r), "сделок": len(r),
                             "ожидание 2023": round(float(r.mean()), 3) if len(r) else None})
                S.log("hp", prm, grid[-1]["PF 2023"])
    G = pd.DataFrame(grid)
    best = G[G["сделок"] >= 20].sort_values("PF 2023", ascending=False).iloc[0]
    prm = {"depth": int(best["depth"]), "iterations": int(best["iterations"]),
           **({"auto_class_weights": best["weights"]} if best["weights"] != "нет" else {})}
    res = {}
    for name, pp in (("по умолчанию (300 деревьев, глубина 5)", {}), (f"подобранные на 2023: {prm}", prm)):
        tk_all, per = [], {}
        for y in (2024, 2025, 2026):
            y0 = pd.Timestamp(f"{y}-01-01")
            trn = X[(X["t_ev"] >= "2021-01-08") & (X["t_ev"] < y0 - pd.Timedelta(days=10))]
            te = X[(X["t_ev"] >= y0) & (X["t_ev"] < pd.Timestamp(f"{y + 1}-01-01"))]
            ps, ptr = [], []
            for sd in (0, 1, 2):
                m = cb(pp, sd); m.fit(trn[FF].to_numpy(np.float32), (trn["ret"] > 0).astype(int))
                ps.append(m.predict_proba(te[FF].to_numpy(np.float32))[:, 1])
                ptr.append(m.predict_proba(trn[FF].to_numpy(np.float32))[:, 1])
            take = np.mean(ps, 0) >= np.median(np.mean(ptr, 0))
            tk_all.append(te.loc[take, "ret"]); per[y] = f"{pf(te.loc[take, 'ret'])} ({int(take.sum())})"
        res[name] = {**st(pd.concat(tk_all)), "по годам": per}
    save("hp", {"перебор (выбор на 2023)": G.sort_values("PF 2023", ascending=False).head(6).to_dict("records"),
                "проверка 2024–2026": res})


# ------------------------------------------------------------------------------------------- size
def size() -> None:
    M = pd.read_parquet(DER / "h96_ml_monthly.parquet").sort_values("t_ev").reset_index(drop=True)
    M["take"] = M["p"] >= M["thr_all"]
    T = M[M["take"]].reset_index(drop=True)
    w = []
    for i, r in T.iterrows():
        prev = T.loc[:i - 1, "p"].tail(100)
        w.append(1.0 if len(prev) < 20 or r["p"] >= prev.median() else 0.5)
    T["w"] = w
    full, var = T["ret"], T["ret"] * T["w"]
    hi, lo = T[T["w"] == 1.0]["ret"], T[T["w"] == 0.5]["ret"]
    save("size", {"равный слот": {**st(full), "итог в слотах": round(float(full.sum()), 1)},
                  "полслота при меньшей уверенности": {**st(var), "итог в слотах": round(float(var.sum()), 1),
                                                       "средний размер": round(float(T["w"].mean()), 2)},
                  "уверенные (полный слот)": st(hi), "менее уверенные (полслота)": st(lo)})


# ------------------------------------------------------------------------------------------- exit
def exit_() -> None:
    M = pd.read_parquet(DER / "h96_ml_monthly.parquet")
    M = M[M["p"] >= M["thr_all"]][["tk", "t_ev"]]
    t = trades(1.0).merge(M, left_on=["tk", "t_sig"], right_on=["tk", "t_ev"])
    out = {}
    for (stp, ex), g in t.groupby(["stop", "exit"]):
        out[f"стоп {stp}, выход: {ex}"] = st(g["ret"])
    allt = trades(1.0); allt = allt[allt["t_in"] >= "2024-01-01"]
    out["без модели, стоп нет, середина"] = st(allt[(allt["stop"] == "нет") & (allt["exit"] == "середина падения")]["ret"])
    save("exit", out)


# ------------------------------------------------------------------------------------------- s4648
def s4648() -> None:
    Pf = pd.read_parquet(DER / "panel.parquet")
    out = {}
    for s in ("S46", "S48"):
        t = pd.read_csv(ROOT / f"docs/experiments/{s}/trades.csv.gz", parse_dates=["open_dt"])
        t = t[t["instrument"].isin(["sber", "gazp", "lkoh"])]
        E = pd.DataFrame({"tk": t["instrument"].str.upper(), "t_ev": t["open_dt"], "ret": t["profit_pct"],
                          "move_pct": np.nan, "atr_pct": np.nan})
        E = E[E["t_ev"] >= "2021-01-08"]
        for lab, sh in (("настоящие", False), ("перемешанные", True)):
            pfs = []
            for sd in (0, 1, 2):
                d = S.meta(Pf, E, FEATS, "cb", [2023, 2024, 2025, 2026], shuffle=sh, seed=sd, tag=f"{s}:{lab}")
                a, k = d["все"], d["модель берёт"]
                pfs.append((pf(a), pf(k), len(a), len(k)))
            out[f"{s}, метки {lab}"] = {"PF всех": pfs[0][0], "PF взятых (3 запуска)": [p[1] for p in pfs],
                                        "сделок / взято": f"{pfs[0][2]} / {pfs[0][3]}"}
    save("s4648", out)


PARTS = {"parity": parity, "account": account, "window": window, "hp": hp, "size": size, "exit": exit_, "s4648": s4648}



# ------------------------------------------------------------------------------------------- union_rand
def union_rand(reps: int = 200) -> None:
    """Контроль к связке: «1.5 всегда + столько же случайных сигналов 1.0 в каждом году», что берёт модель."""
    M = pd.read_parquet(DER / "h96_ml_monthly.parquet")
    M["take"] = M["p"] >= M["thr_all"]
    t10 = trades(1.0); t10 = t10[(t10["stop"] == "нет") & (t10["exit"] == "середина падения")]
    t15 = trades(1.5); t15 = t15[(t15["stop"] == "нет") & (t15["exit"] == "середина падения") & (t15["t_in"] >= "2024-01-01")]
    m10 = t10.merge(M[["tk", "t_ev", "p", "take"]], left_on=["tk", "t_sig"], right_on=["tk", "t_ev"]).reset_index(drop=True)
    A = t15.assign(p=np.inf)[["tk", "t_in", "t_out", "ret", "p"]]

    def run(t):
        t = t.sort_values("t_in")
        open_, out = [], []
        for r in t.itertuples():
            open_ = [o for o in open_ if o[0] > r.t_in]
            if len(open_) < LIMIT and all(o[1] != r.tk for o in open_):
                open_.append((r.t_out, r.tk)); out.append(SLOT * r.ret / 100)
        return float(np.sum(out)), pf(out)
    real = run(pd.concat([A, m10[m10["take"]][["tk", "t_in", "t_out", "ret", "p"]]]))
    rng = np.random.default_rng(5)
    sums, pfs = [], []
    n_by_year = m10[m10["take"]].groupby(m10["t_in"].dt.year).size()
    for _ in range(reps):
        parts = [g.sample(n=int(n_by_year.get(y, 0)), random_state=int(rng.integers(1e9)))
                 for y, g in m10.groupby(m10["t_in"].dt.year) if n_by_year.get(y, 0)]
        s, p_ = run(pd.concat([A] + [x[["tk", "t_in", "t_out", "ret", "p"]] for x in parts]))
        sums.append(s); pfs.append(p_)
    sums, pfs = np.array(sums), np.array(pfs)
    save("union_rand", {"связка с моделью, ₽ / PF": [round(real[0]), real[1]],
                        "связка со случайными 1.0: медиана ₽ / PF": [round(float(np.median(sums))), round(float(np.median(pfs)), 2)],
                        "5–95% случайных, ₽": [round(float(np.percentile(sums, 5))), round(float(np.percentile(sums, 95)))],
                        "случайных не хуже модели, %": round(float((sums >= real[0]).mean() * 100), 1)})


PARTS["union_rand"] = union_rand


def report() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURF, GRID, INK2, C1, C2, C3 = "#fcfcfb", "#e4e3df", "#52514e", "#2a78d6", "#eb6834", "#9a9893"
    R = {k: json.loads((DER / f"more_{k}.json").read_text()) for k in ("account", "size", "exit", "window", "hp", "parity",
                                                                      "union_rand", "s4648") if (DER / f"more_{k}.json").exists()}
    C = pd.read_csv(DER / "more_account_curves.csv", parse_dates=["дата"])
    fig, a_ = plt.subplots(figsize=(13, 4.6), facecolor=SURF); a_.set_facecolor(SURF)
    a_.grid(True, color=GRID, lw=0.6); [a_.spines[q].set_visible(False) for q in ("top", "right")]
    sty = {"H96 1.5 всегда": (C2, 1.6, "-"), "H96 1.0 + модель": (C1, 1.4, ":"),
           "связка: 1.5 всегда + 1.0 по модели": (C1, 1.6, "--"), "связка + очерёдность по прогнозу": (C1, 2.6, "-")}
    for k, (c, w, ls) in sty.items():
        g = C[C["вариант"] == k].sort_values("дата")
        a = R["account"][k]
        a_.plot(g["дата"], g["₽"], color=c, lw=w, ls=ls, label=f"{k}: {a['итог, ₽']:+,} ₽, PF {a['PF']}".replace(",", " "))
    u = R.get("union_rand", {})
    if u:
        a_.axhline(u["связка со случайными 1.0: медиана ₽ / PF"][0], color=C3, ls="--", lw=1)
        a_.text(C["дата"].min(), u["связка со случайными 1.0: медиана ₽ / PF"][0] + 60,
                f"связка со случайными сигналами 1.0 вместо модели — медиана {u['связка со случайными 1.0: медиана ₽ / PF'][0]:+} ₽",
                color=INK2, fontsize=8)
    a_.axhline(0, color=INK2, lw=0.8); a_.legend(frameon=False, fontsize=9, loc="upper left")
    a_.set_title("Наш счёт 3 × 5 000 ₽, 2024 → 07.12.2026: связка «1.5 всегда + 1.0 по модели» лучше каждого варианта отдельно",
                 loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "account.png", dpi=125, facecolor=SURF); plt.close(fig)
    # окна обучения и уверенность
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), facecolor=SURF)
    for a_ in ax:
        a_.set_facecolor(SURF); a_.grid(True, color=GRID, lw=0.6, axis="y"); [a_.spines[q].set_visible(False) for q in ("top", "right")]
    w = R["window"]
    ax[0].bar(list(w), [w[k]["PF"] for k in w], color=[C1 if k in ("последние 3 года", "с 2021") else C3 for k in w])
    for i, k in enumerate(w):
        ax[0].text(i, w[k]["PF"], f"{w[k]['PF']}", ha="center", va="bottom", fontsize=9)
    ax[0].tick_params(axis="x", labelsize=8); ax[0].axhline(1.16, color=C2, ls="--", lw=1)
    ax[0].set_title("Окно обучения модели: PF отобранных, 2024–2026 (пунктир — без модели)", loc="left", fontsize=10)
    s_ = R["size"]
    labs = ["уверенные (полный слот)", "менее уверенные (полслота)"]
    ax[1].bar(["уверенные", "менее уверенные"], [s_[k]["ожидание, %"] for k in labs], color=[C1, C3])
    for i, k in enumerate(labs):
        ax[1].text(i, s_[k]["ожидание, %"], f"PF {s_[k]['PF']}, {s_[k]['сделок']} сд.", ha="center", va="bottom", fontsize=9)
    ax[1].set_title("Внутри отобранных: средняя сделка, % — уверенная половина почти всё и даёт", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "window_size.png", dpi=125, facecolor=SURF); plt.close(fig)
    DOC.write_text(f"""# H105: дальнейшие эксперименты с моделью-фильтром (07.12)

{__doc__.split(chr(10), 1)[1]}

```
{json.dumps(R, ensure_ascii=False, indent=1, default=str)}
```

![счёт](h105_more/account.png)

![окна и уверенность](h105_more/window_size.png)
""", encoding="utf-8")
    print("ok")


PARTS["report"] = report

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    PARTS[sys.argv[1]]()
