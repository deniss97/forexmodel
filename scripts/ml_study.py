"""Модель на новых данных (план недели 07.12, п. 3; просьба Дениса и Тимура): обогатить модель всем, что нашли за
последние месяцы, сменить таргет и проверить честно — перебором признаков, таргетов и моделей, вместе со стратегиями.

Данные — часовые свечи 19 акций 2016 → 07.12.2026 (data/derived/ml_study/h_*.parquet, scripts/ml_hourly.py: минутки с
поправкой на дивиденды). Все признаки — только по данным до закрытия часа; события (новости, фигуры, FUTOI, идеи) — со
своей задержкой публикации.

Наборы признаков (каждый следующий добавляется к предыдущим):
  P  цена: доходности 1–168 ч, ATR часа и дня, место в диапазоне 20 дней, наклоны EMA, объём, час, день недели,
     ход с начала дня, ночной гэп;
  M  рынок: равновзвешенный индекс 19 бумаг (1/24/72 ч), доля падающих бумаг, бумага минус рынок, разброс;
  C  календарь: часы до и после решения ЦБ (H79), дни до дивидендной отсечки и её размер;
  L  уровни и события: плотность цены у текущей (уровень по касаниям, H99), расстояние до экстремумов 5 и 20 дней,
     падение за 2 часа в дневных ATR (событие H96), фигуры из кода Тимура (H74; вход на дату known_at, бычьи/медвежьи
     за 3 дня);
  X  внешние: FUTOI — изменение чистой позиции юрлиц за 5 дней (H80, с задержкой на день), идея Газпромбанка за
     20 дней (H78);
  N  новости MarketTwits (H100): посты про бумагу за 150 мин / 24 ч / 7 дней, часы с последнего поста, активность
     ленты — только с 2021 года, поэтому сравнивается отдельно на 2021+.

Таргеты: направление через 24 и 72 часа; «ход больше издержек» (> 0.2% за 24 ч); для событий стратегий — «сделка в
плюсе» (мета-разметка: брать / не брать сигнал H96 и S42).

Модели: логистическая регрессия, CatBoost, нейросеть (MLP). Проверка — по годам: модель учится на всех годах раньше
проверяемого (с 2016; разрыв 10 дней), проверяемый год видит один раз. Метрики: AUC по годам; лонг по верхним 20%
прогнозов (держим 24 ч, издержки 0.1%, не больше одной позиции на бумагу) — PF, итог, без 2 лучших; скептик —
та же модель на перемешанных метках.

    scripts/ml_study.py --build      # признаки и таргеты → data/derived/ml_study/panel.parquet
    scripts/ml_study.py --run A      # A — направление, B — таргеты/модели, C — стратегии, N — новости
    scripts/ml_study.py --report     # docs/results/ml_study.md + графики docs/results/ml_study/
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DER = ROOT / "data" / "derived" / "ml_study"
OUT = ROOT / "docs" / "results" / "ml_study"
DOC = ROOT / "docs" / "results" / "ml_study.md"
TK = ["SBER", "GAZP", "LKOH", "TATN", "NVTK", "GMKN", "ROSN", "VTBR", "PLZL", "SNGSP", "IRAO", "CHMF", "NLMK", "MAGN",
      "RTKM", "TRNFP", "AFLT", "ALRS", "AFKS"]
NEWS_RE = {"SBER": r"сбер(?!еж)|sber\b", "GAZP": r"газпром(?!\s*нефт|банк)|\bgazp\b", "LKOH": r"лукойл|\blkoh\b",
           "TATN": r"татнефт|\btatn", "NVTK": r"новатэк|\bnvtk\b", "GMKN": r"норникел|норильск|\bgmkn\b",
           "ROSN": r"роснефт|\brosn\b", "VTBR": r"\bвтб\b|\bvtbr\b", "PLZL": r"полюс|\bplzl\b",
           "SNGSP": r"сургут|\bsngs", "IRAO": r"интер\s*рао|\birao\b", "CHMF": r"северстал|\bchmf\b",
           "NLMK": r"нлмк|\bnlmk\b", "MAGN": r"\bммк\b|магнитогорск|\bmagn\b", "RTKM": r"ростелеком|\brtkm",
           "TRNFP": r"транснефт|\btrnf", "AFLT": r"аэрофлот|\baflt\b", "ALRS": r"алроса|\balrs\b",
           "AFKS": r"афк\s*систем|\bafks\b"}
FUTOI = {"SBER": "sr", "GAZP": "gz", "LKOH": "lk", "ROSN": "rn", "TATN": "tt", "VTBR": "vb", "AFLT": "af",
         "ALRS": "al", "GMKN": "gk", "NLMK": "nm", "NVTK": "nk"}
BULL = {"inv_head_shoulders", "double_bottom", "triple_bottom", "asc_triangle", "bull_flag", "high_tight_flag"}
BEAR = {"head_shoulders", "double_top", "triple_top", "desc_triangle", "bear_flag"}
STRIDE = 4
COST = 0.1
SETS = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------ признаки
def price_feats(h: pd.DataFrame) -> pd.DataFrame:
    c, hi, lo, v = h["close"], h["high"], h["low"], h["volume"]
    lr = np.log(c)
    f = pd.DataFrame(index=h.index)
    for n in (1, 4, 8, 24, 72, 168):
        f[f"r{n}"] = lr - lr.shift(n)
    tr = pd.concat([hi - lo, (hi - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    f["atr24"] = tr.rolling(24).mean() / c
    day = h.index.normalize()
    d = h.groupby(day).agg(o=("open", "first"), h=("high", "max"), l=("low", "min"), c=("close", "last"))
    dtr = pd.concat([d["h"] - d["l"], (d["h"] - d["c"].shift()).abs(), (d["l"] - d["c"].shift()).abs()], axis=1).max(axis=1)
    atrd = (dtr.rolling(14).mean() / d["c"]).shift(1)                       # вчерашний дневной ATR
    f["atrd"] = atrd.reindex(day).to_numpy()
    f["gap"] = (d["o"] / d["c"].shift() - 1).reindex(day).to_numpy()
    f["day_ret"] = c / pd.Series(d["o"].reindex(day).to_numpy(), index=h.index) - 1
    hi20, lo20 = hi.rolling(280).max(), lo.rolling(280).min()
    f["pos20"] = (c - lo20) / (hi20 - lo20)
    f["dhi20"] = (hi20 - c) / (f["atr24"] * c)
    f["dlo20"] = (c - lo20) / (f["atr24"] * c)
    hi5, lo5 = hi.rolling(70).max(), lo.rolling(70).min()
    f["dhi5"] = (hi5 - c) / (f["atr24"] * c)
    f["dlo5"] = (c - lo5) / (f["atr24"] * c)
    e24, e72, e240 = (c.ewm(span=s, adjust=False).mean() for s in (24, 72, 240))
    f["ema24_72"] = e24 / e72 - 1
    f["ema72_240"] = e72 / e240 - 1
    f["volz"] = np.log((v + 1) / (v.rolling(280).mean() + 1))
    f["hour"] = h.index.hour
    f["wday"] = h.index.weekday
    # уровень по касаниям: доля закрытий последних ~480 часов в полосе ±0.5 ATR часа от текущей цены
    cc = c.to_numpy(np.float64)
    band = (0.5 * f["atr24"] * c).to_numpy()
    dens = np.full(len(cc), np.nan)
    W = 480
    for s in range(W, len(cc), 2000):
        e = min(len(cc), s + 2000)
        win = np.lib.stride_tricks.sliding_window_view(cc[s - W:e], W + 1)[:, :-1]      # прошлые W закрытий
        dens[s:e] = (np.abs(win - cc[s:e, None]) <= band[s:e, None]).mean(axis=1)
    f["dens480"] = dens
    f["drop2"] = (lr - lr.shift(2)) / f["atrd"]                               # падение за ~120 минут в дневных ATR
    f["crash"] = (f["drop2"] <= -1.5).astype(float)
    return f


def news_times() -> tuple[np.ndarray, list[str]]:
    times, texts = [], []
    with open(ROOT / "data/raw/news/tg_markettwits_full.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("text"):
                times.append(r["dt"]); texts.append(r["text"].lower())
    nt = (pd.to_datetime(pd.Series(times)) + pd.Timedelta(hours=3)).to_numpy()       # UTC → МСК
    o = np.argsort(nt)
    return nt[o], [texts[i] for i in o]


def build() -> None:
    nt, ntext = news_times()
    n0, n1 = nt[0] + np.timedelta64(7, "D"), nt[-1]
    cbr = pd.read_csv(ROOT / "data/calendar/cbr_key_rate_meetings.csv", comment="#")
    cbr_t = np.sort((pd.to_datetime(cbr.iloc[:, 0]) + pd.Timedelta(hours=13, minutes=30)).to_numpy())
    div = pd.read_csv(ROOT / "data/dividends/moex_dividends.csv", usecols=["ticker", "ex_date", "dividend_pct"])
    fig = pd.read_csv(ROOT / "docs/results/h74_timur/forward.csv", usecols=["ticker", "pat", "date"])
    fig["date"] = pd.to_datetime(fig["date"]) + pd.Timedelta(days=1)          # фигура видна с начала следующего дня
    gpb_f = ROOT / "data/derived/h78_gpb/trades.csv"
    gpb = pd.read_csv(gpb_f) if gpb_f.exists() else pd.DataFrame()
    frames = []
    for tk in TK:
        h = pd.read_parquet(DER / f"h_{tk}.parquet")
        h = h[h["volume"] > 0]
        f = price_feats(h)
        t_close = (h.index + pd.Timedelta(hours=1)).to_numpy()                # момент, когда час закрыт
        # календарь
        k = np.searchsorted(cbr_t, t_close)
        nxt = np.where(k < len(cbr_t), cbr_t[np.minimum(k, len(cbr_t) - 1)], np.datetime64("NaT"))
        prv = np.where(k > 0, cbr_t[np.maximum(k - 1, 0)], np.datetime64("NaT"))
        f["h_to_cbr"] = (nxt - t_close) / np.timedelta64(1, "h")
        f["h_from_cbr"] = (t_close - prv) / np.timedelta64(1, "h")
        dv = div[div["ticker"] == tk].dropna(subset=["ex_date"])
        ex = np.sort(pd.to_datetime(dv["ex_date"]).to_numpy())
        pct = dv.set_index(pd.to_datetime(dv["ex_date"]))["dividend_pct"].sort_index().to_numpy()
        j = np.searchsorted(ex, t_close)
        f["d_to_div"] = np.where(j < len(ex), (ex[np.minimum(j, len(ex) - 1)] - t_close) / np.timedelta64(1, "D"), np.nan)
        f["div_pct"] = np.where(j < len(ex), pct[np.minimum(j, max(len(pct) - 1, 0))] if len(pct) else np.nan, np.nan)
        f.loc[f["d_to_div"] > 120, ["d_to_div", "div_pct"]] = np.nan
        # фигуры Тимура
        fg = fig[fig["ticker"] == tk]
        for nm, s in (("fig_bull", BULL), ("fig_bear", BEAR)):
            ft = np.sort(fg.loc[fg["pat"].isin(s), "date"].to_numpy())
            a = np.searchsorted(ft, t_close - np.timedelta64(3, "D"))
            b = np.searchsorted(ft, t_close, side="right")
            f[nm] = (b - a).astype(float)
        # FUTOI: чистая позиция юрлиц, изменение за 5 дней в стандартных отклонениях; известна после 23:50 → со след. дня
        if tk in FUTOI and (ROOT / f"data/raw/moex/futoi_daily_{FUTOI[tk]}.csv").exists():
            fo = pd.read_csv(ROOT / f"data/raw/moex/futoi_daily_{FUTOI[tk]}.csv")
            fo = fo[fo["clgroup"] == "YUR"].copy()
            fo["d"] = pd.to_datetime(fo["tradedate"])
            s = fo.set_index("d")["pos"].sort_index()
            ch = s.diff(5) / s.diff().rolling(60).std()
            ch.index = ch.index + pd.Timedelta(days=1)
            f["futoi5"] = ch.reindex(h.index.normalize(), method="ffill", limit=4).to_numpy()
        else:
            f["futoi5"] = np.nan
        # идея Газпромбанка за последние 20 торговых дней (~28 календарных)
        if len(gpb) and "ticker" in gpb:
            col = next((c for c in ("t_post", "post_dt", "dt", "date", "entry_date") if c in gpb), None)
            if col:
                gt = np.sort(pd.to_datetime(pd.Series(gpb.loc[gpb["ticker"] == tk, col].unique())).to_numpy())
                a = np.searchsorted(gt, t_close - np.timedelta64(28, "D"))
                b = np.searchsorted(gt, t_close, side="right")
                f["gpb_idea"] = (b - a).astype(float)
        if "gpb_idea" not in f:
            f["gpb_idea"] = 0.0
        # новости
        rx = re.compile(NEWS_RE[tk])
        own = nt[[bool(rx.search(x)) for x in ntext]]
        for nm, mins in (("n150", 150), ("n24h", 1440), ("n7d", 10080)):
            a = np.searchsorted(own, t_close - np.timedelta64(mins, "m"))
            b = np.searchsorted(own, t_close, side="right")
            f[nm] = (b - a).astype(float)
        b = np.searchsorted(own, t_close, side="right")
        last = np.where(b > 0, own[np.maximum(b - 1, 0)], np.datetime64("NaT"))
        f["h_since_news"] = np.minimum((t_close - last) / np.timedelta64(1, "h"), 336)
        a = np.searchsorted(nt, t_close - np.timedelta64(60, "m")); b = np.searchsorted(nt, t_close, side="right")
        f["all_news_1h"] = (b - a).astype(float)
        ok = (t_close >= n0) & (t_close <= n1)
        for c_ in ("n150", "n24h", "n7d", "h_since_news", "all_news_1h"):
            f.loc[~ok, c_] = np.nan
        # таргеты
        lr = np.log(h["close"])
        f["y24"] = (lr.shift(-24) - lr) * 100
        f["y72"] = (lr.shift(-72) - lr) * 100
        f["tk"] = tk
        frames.append(f)
        log(tk, len(f))
    P = pd.concat(frames)
    P.index.name = "time"
    P = P.reset_index()
    # рынок
    w1 = P.pivot_table(index="time", columns="tk", values="r1")
    w24 = P.pivot_table(index="time", columns="tk", values="r24")
    w72 = P.pivot_table(index="time", columns="tk", values="r72")
    mk = pd.DataFrame({"mkt_r1": w1.mean(axis=1), "mkt_r24": w24.mean(axis=1), "mkt_r72": w72.mean(axis=1),
                       "breadth24": (w24 < 0).mean(axis=1), "disp24": w24.std(axis=1),
                       "mkt_crash": (P.pivot_table(index="time", columns="tk", values="crash") > 0).sum(axis=1)})
    P = P.merge(mk, left_on="time", right_index=True, how="left")
    P["rel24"] = P["r24"] - P["mkt_r24"]
    P["rel72"] = P["r72"] - P["mkt_r72"]
    P = P[P["time"] >= "2016-01-01"]
    for c_ in P.columns:
        if P[c_].dtype == np.float64:
            P[c_] = P[c_].astype(np.float32)
    P.to_parquet(DER / "panel.parquet", index=False)
    log("panel", P.shape)


SETS["P"] = ["r1", "r4", "r8", "r24", "r72", "r168", "atr24", "atrd", "gap", "day_ret", "pos20", "dhi20", "dlo20",
             "ema24_72", "ema72_240", "volz", "hour", "wday"]
SETS["M"] = SETS["P"] + ["mkt_r1", "mkt_r24", "mkt_r72", "breadth24", "disp24", "rel24", "rel72"]
SETS["C"] = SETS["M"] + ["h_to_cbr", "h_from_cbr", "d_to_div", "div_pct"]
SETS["L"] = SETS["C"] + ["dens480", "dhi5", "dlo5", "drop2", "crash", "mkt_crash", "fig_bull", "fig_bear"]
SETS["X"] = SETS["L"] + ["futoi5", "gpb_idea"]
SETS["N"] = SETS["X"] + ["n150", "n24h", "n7d", "h_since_news", "all_news_1h"]


# ------------------------------------------------------------------------------------------------ модели
def fit_predict(model: str, Xtr, ytr, Xte, seed: int = 0):
    if model == "cb":
        from catboost import CatBoostClassifier
        m = CatBoostClassifier(iterations=300, depth=5, learning_rate=0.05, verbose=0, thread_count=2,
                               random_seed=seed, allow_writing_files=False)
        m.fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1], m.get_feature_importance()
    from sklearn.preprocessing import StandardScaler
    Xtr = np.where(np.isfinite(Xtr), Xtr, np.nan); Xte = np.where(np.isfinite(Xte), Xte, np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mu = np.nan_to_num(np.nanmedian(Xtr, axis=0))                    # колонка целиком пустая (FUTOI до 2020) → 0
    Xtr = np.where(np.isnan(Xtr), mu, Xtr); Xte = np.where(np.isnan(Xte), mu, Xte)
    lo, hi = np.percentile(Xtr, 1, axis=0), np.percentile(Xtr, 99, axis=0)
    Xtr, Xte = np.clip(Xtr, lo, hi), np.clip(Xte, lo, hi)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if model == "lr":
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(C=0.1, max_iter=300).fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1], np.abs(m.coef_[0])
    if model == "mlp":
        import torch
        torch.manual_seed(seed); torch.set_num_threads(2)
        net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 64), torch.nn.ReLU(), torch.nn.Dropout(0.2),
                                  torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
        X = torch.tensor(Xtr, dtype=torch.float32); y = torch.tensor(ytr, dtype=torch.float32)
        n = len(X); nv = n // 10                                          # последние 10% — ранняя остановка
        Xa, ya, Xv, yv = X[:-nv], y[:-nv], X[-nv:], y[-nv:]
        lossf = torch.nn.BCEWithLogitsLoss()
        best, best_state, bad = 1e9, None, 0
        for ep in range(30):
            net.train()
            perm = torch.randperm(len(Xa))
            for i in range(0, len(Xa), 1024):
                b = perm[i:i + 1024]
                opt.zero_grad(); l_ = lossf(net(Xa[b]).squeeze(1), ya[b]); l_.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                vl = float(lossf(net(Xv).squeeze(1), yv))
            if vl < best - 1e-4:
                best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 3:
                    break
        net.load_state_dict(best_state)
        with torch.no_grad():
            return torch.sigmoid(net(torch.tensor(Xte, dtype=torch.float32)).squeeze(1)).numpy(), None
    raise ValueError(model)


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan


def trade_sim(te: pd.DataFrame, p: np.ndarray, thr: float, hold: int = 24, ycol: str = "y24") -> pd.Series:
    """Лонг, когда прогноз выше порога; держим hold часов торгов; по бумаге не больше одной позиции (без перекрытия:
    следующая сделка — не раньше чем через hold часов, строки выборки идут через STRIDE часов)."""
    d = te.assign(p=p)
    out = []
    step = max(1, hold // STRIDE)
    for tk, g in d.groupby("tk"):
        g = g.sort_values("time")
        nxt = 0
        for i, (t, pp, y) in enumerate(zip(g["time"], g["p"], g[ycol])):
            if i >= nxt and pp >= thr and np.isfinite(y):
                out.append((t, y - COST)); nxt = i + step
    s = pd.Series([r for _, r in out], index=[t for t, _ in out]).sort_index() if out else pd.Series(dtype=float)
    return s


def tstats(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 3:
        return {"сделок": len(r)}
    w, l = r[r > 0].sum(), -r[r < 0].sum()
    return {"сделок": len(r), "итог, %": round(float(r.sum()), 1), "ожидание, %": round(float(r.mean()), 3),
            "PF": round(float(w / l), 2) if l > 0 else np.inf, "без 2 лучших, %": round(float(r.sort_values().iloc[:-2].sum()), 1),
            "выигрышей, %": round(float((r > 0).mean() * 100))}


def walk(P: pd.DataFrame, feats: list[str], target: str, model: str, years, start: str = "2016-01-01",
         shuffle: bool = False, hold: int = 24, tag: str = "") -> dict:
    """По годам: учимся на всём до (год − 10 дней), проверяем год. Возвращает AUC по годам и сделки верхних 20%."""
    ycol = "y24" if target in ("d24", "bet24") else "y72"
    res, trades, imp = {}, [], np.zeros(len(feats))
    rng = np.random.default_rng(1)
    for y in years:
        y0 = pd.Timestamp(f"{y}-01-01")
        tr = P[(P["time"] >= start) & (P["time"] < y0 - pd.Timedelta(days=10))]
        te = P[(P["time"] >= y0) & (P["time"] < pd.Timestamp(f"{y + 1}-01-01"))]
        tr = tr[tr[ycol].notna()]; te = te[te[ycol].notna()]
        if len(tr) < 5000 or len(te) < 500:
            continue
        lab = (lambda d: (d[ycol] > 0.2).astype(int)) if target == "bet24" else (lambda d: (d[ycol] > 0).astype(int))
        ytr = lab(tr).to_numpy()
        if shuffle:
            ytr = rng.permutation(ytr)
        Xte = te[feats].to_numpy(np.float32)
        Xref = tr[feats].to_numpy(np.float32)[-20000:]               # последние 20 тыс. строк обучения — для порога
        pc, im = fit_predict(model, tr[feats].to_numpy(np.float32), ytr, np.vstack([Xte, Xref]))
        p, pref = pc[:len(Xte)], pc[len(Xte):]
        thr = float(np.quantile(pref, 0.8))              # верхние 20% — порог по прогнозам на прошлом, не на проверке
        res[y] = auc((te[ycol] > 0).astype(int).to_numpy(), p)
        s = trade_sim(te, p, thr, hold=hold if ycol == "y24" else 72, ycol=ycol)
        trades.append(s)
        if im is not None:
            imp += np.asarray(im) / max(np.sum(im), 1e-9)
        log(tag, model, target, y, f"AUC {res[y]:.4f}", f"сделок {len(s)}", f"сумма {s.sum():.1f}")
    allt = pd.concat(trades) if trades else pd.Series(dtype=float)
    return {"auc": res, "trades": allt, "imp": dict(zip(feats, (imp / max(len(res), 1)).round(4)))}


def base_long(P: pd.DataFrame, years, ycol="y24", hold=24) -> pd.Series:
    """Тот же лонг без модели — входы в случайные 20% часов (контроль)."""
    rng = np.random.default_rng(7)
    out = []
    for y in years:
        te = P[(P["time"] >= f"{y}-01-01") & (P["time"] < f"{y + 1}-01-01") & P[ycol].notna()]
        p = rng.random(len(te))
        out.append(trade_sim(te, p, 0.8, hold=hold, ycol=ycol))
    return pd.concat(out)


def events_h96(k: float) -> pd.DataFrame:
    rows = []
    for tk in TK:
        f = ROOT / "data/derived/h96_final" / f"{tk}.parquet"
        t = pd.read_parquet(f)
        t = t[(t["k"] == k) & (t["win"] == 120) & (t["stop"] == "нет") & (t["exit"] == "середина падения")]
        rows.append(t[["tk", "t_sig", "move_pct", "atr_pct", "ret"]])
    e = pd.concat(rows).rename(columns={"t_sig": "t_ev"})
    e["src"] = f"H96 k={k}"
    return e


def events_s42() -> pd.DataFrame:
    t = pd.read_csv(ROOT / "docs/experiments/S42/trades.csv.gz", parse_dates=["open_dt"])
    t = t[t["run"].str.endswith("_lo__impulse_6_3_long")]
    e = pd.DataFrame({"tk": t["run"].str[:4].str.upper(), "t_ev": t["open_dt"], "ret": t["profit_pct"],
                      "move_pct": np.nan, "atr_pct": np.nan})
    e["src"] = "S42"
    return e


def meta(P: pd.DataFrame, E: pd.DataFrame, feats: list[str], model: str, years, shuffle=False, tag="",
         seed: int = 0) -> dict:
    """Мета-разметка: по признакам на момент сигнала решить, брать ли сделку стратегии (таргет — сделка в плюсе)."""
    P = P.assign(t_close=P["time"] + pd.Timedelta(hours=1)).sort_values("t_close")
    E = E.sort_values("t_ev")
    X = pd.merge_asof(E, P[["tk", "t_close"] + feats], left_on="t_ev", right_on="t_close", by="tk",
                      direction="backward", tolerance=pd.Timedelta(days=4))
    X["ev_hour"] = X["t_ev"].dt.hour
    ff = feats + ["move_pct", "atr_pct", "ev_hour"]
    rng = np.random.default_rng(3 + seed)
    took, allr, news = [], [], []
    for y in years:
        y0 = pd.Timestamp(f"{y}-01-01")
        tr = X[X["t_ev"] < y0 - pd.Timedelta(days=10)]
        te = X[(X["t_ev"] >= y0) & (X["t_ev"] < pd.Timestamp(f"{y + 1}-01-01"))]
        if len(tr) < 150 or len(te) < 5:
            continue
        ytr = (tr["ret"] > 0).astype(int).to_numpy()
        if shuffle:
            ytr = rng.permutation(ytr)
        pc, _ = fit_predict(model, tr[ff].to_numpy(np.float32), ytr, np.vstack([te[ff].to_numpy(np.float32),
                                                                                  tr[ff].to_numpy(np.float32)]), seed=seed)
        p, ptr = pc[:len(te)], pc[len(te):]
        thr = float(np.median(ptr))
        took.append(te.loc[p >= thr, ["t_ev", "ret"]]); allr.append(te[["t_ev", "ret"]])
        if "n150" in te:
            news.append(te.loc[~(te["n150"] > 0), ["t_ev", "ret"]])
    cat = lambda L: (pd.concat(L).set_index("t_ev")["ret"].sort_index() if L else pd.Series(dtype=float))
    out = {"все": cat(allr), "модель берёт": cat(took)}
    if news:
        out["без новости 150 мин"] = cat(news)
    log(tag, model, {k: (len(v), round(float(v.sum()), 1)) for k, v in out.items()})
    return out


def run(part: str) -> None:
    P = pd.read_parquet(DER / "panel.parquet")
    P = P.sort_values(["tk", "time"])
    P = P[P.groupby("tk").cumcount() % STRIDE == 0].reset_index(drop=True)     # каждый 4-й час — меньше автокорреляции
    years = list(range(2019, 2027))
    R = {}
    if part == "A":                                                            # наборы признаков, CatBoost, направление 24 ч
        for s in ("P", "M", "C", "L", "X"):
            R[s] = walk(P, SETS[s], "d24", "cb", years, tag=f"A:{s}")
        R["X_shuffle"] = walk(P, SETS["X"], "d24", "cb", years, shuffle=True, tag="A:shuffle")
        R["base"] = {"trades": base_long(P, years)}
    if part == "B":                                                            # модели и таргеты на наборе X
        for m in ("lr", "mlp"):
            R[f"X_{m}"] = walk(P, SETS["X"], "d24", m, years, tag=f"B:{m}")
        R["X_cb_d72"] = walk(P, SETS["X"], "d72", "cb", years, tag="B:d72")
        R["X_cb_bet24"] = walk(P, SETS["X"], "bet24", "cb", years, tag="B:bet")
        R["base72"] = {"trades": base_long(P, years, "y72", 72)}
    if part == "N":                                                            # новости — только 2021+
        yrs = list(range(2023, 2027))
        R["X21"] = walk(P, SETS["X"], "d24", "cb", yrs, start="2021-01-08", tag="N:X")
        R["N21"] = walk(P, SETS["N"], "d24", "cb", yrs, start="2021-01-08", tag="N:N")
        R["N21_shuffle"] = walk(P, SETS["N"], "d24", "cb", yrs, start="2021-01-08", shuffle=True, tag="N:shuffle")
        R["base21"] = {"trades": base_long(P, yrs)}
    if part == "C":                                                            # модель как фильтр сигналов стратегий
        Pf = pd.read_parquet(DER / "panel.parquet")                            # все часы, без прореживания
        yrs = list(range(2019, 2027))
        RC = {}
        for name, E in (("H96 k1.0", events_h96(1.0)), ("H96 k1.5", events_h96(1.5)), ("S42", events_s42())):
            for m in ("cb", "lr"):
                RC[f"{name} {m}"] = meta(Pf, E, SETS["X"], m, yrs, tag=f"C:{name}")
            RC[f"{name} cb shuffle"] = meta(Pf, E, SETS["X"], "cb", yrs, shuffle=True, tag=f"C:{name}:shuf")
            En = E[E["t_ev"] >= "2021-01-08"]
            RC[f"{name} cb +новости (2023+)"] = meta(Pf, En, SETS["N"], "cb", list(range(2023, 2027)), tag=f"C:{name}:N")
        out = {}
        for k, d in RC.items():
            out[k] = {kk: {"all": tstats(v), "2019–2023": tstats(v[v.index < "2024-01-01"]),
                           "2024–2026": tstats(v[v.index >= "2024-01-01"])} for kk, v in d.items()}
            for kk, v in d.items():
                v.to_csv(DER / f"meta_{k.replace(' ', '_')}_{kk.replace(' ', '_')}.csv")
        (DER / "res_C.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        log("готово C")
        return
    if part == "D":                                                            # контроль перспективных клеток C
        Pf = pd.read_parquet(DER / "panel.parquet")
        yrs = list(range(2023, 2027))
        cells = [("H96 k1.0", events_h96(1.0)), ("S42", events_s42()), ("H96 k1.5", events_h96(1.5))]
        rows = []
        for name, E in cells:
            En = E[E["t_ev"] >= "2021-01-08"]
            for fs in ("X", "N"):
                for shuffle in (False, True):
                    for seed in range(5):
                        d = meta(Pf, En, SETS[fs], "cb", yrs, shuffle=shuffle, seed=seed,
                                 tag=f"D:{name}:{fs}:{'shuf' if shuffle else 'real'}:{seed}")
                        a, t = d["все"], d["модель берёт"]
                        a = a[a.index >= "2024-01-01"]; t = t[t.index >= "2024-01-01"]
                        st, sa = tstats(t), tstats(a)
                        rows.append({"стратегия": name, "признаки": fs, "метки": "перемешаны" if shuffle else "настоящие",
                                     "seed": seed, "сделок всего": sa.get("сделок"), "PF всех": sa.get("PF"),
                                     "ож. всех": sa.get("ожидание, %"), "взято": st.get("сделок"), "PF взятых": st.get("PF"),
                                     "ож. взятых": st.get("ожидание, %"), "без 2 лучших взятых": st.get("без 2 лучших, %")})
        D = pd.DataFrame(rows)
        D.to_csv(DER / "res_D.csv", index=False)
        print(D.groupby(["стратегия", "признаки", "метки"])[["взято", "PF взятых", "ож. взятых", "без 2 лучших взятых"]]
              .agg(["mean", "min", "max"]).round(3).to_string())
        log("готово D")
        return
    out = {}
    for k, v in R.items():
        out[k] = {"auc": v.get("auc", {}), "imp": v.get("imp", {}), "stats": tstats(v["trades"]),
                  "by_year": {int(y): tstats(g) for y, g in v["trades"].groupby(v["trades"].index.year)}}
        v["trades"].to_csv(DER / f"trades_{part}_{k}.csv")
    (DER / f"res_{part}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log("готово", part)


NAMES = {"P": "P цена", "M": "+ рынок", "C": "+ календарь ЦБ и дивиденды", "L": "+ уровни, обвалы, фигуры",
         "X": "+ FUTOI и идеи Газпромбанка", "X_shuffle": "скептик: X на перемешанных метках", "base": "случайные 20% часов",
         "X_lr": "логистическая регрессия (X)", "X_mlp": "нейросеть MLP (X)", "X_cb_d72": "CatBoost, направление 72 ч",
         "X_cb_bet24": "CatBoost, «ход > 0.2% за 24 ч»", "base72": "случайные 20% часов, держим 72 ч",
         "X21": "X, обучение с 2021", "N21": "X + новости, обучение с 2021", "N21_shuffle": "скептик: N на перемешанных",
         "base21": "случайные 20% часов (2023+)"}


def md(df: pd.DataFrame) -> str:
    d = df.reset_index()
    rows = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    rows += ["| " + " | ".join("" if (isinstance(v, float) and v != v) else str(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(rows)


def report() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURF, GRID, INK2, C1, C2, C3 = "#fcfcfb", "#e4e3df", "#52514e", "#2a78d6", "#eb6834", "#9a9893"
    R = {}
    for part in ("A", "B", "N"):
        f = DER / f"res_{part}.json"
        if f.exists():
            R.update(json.loads(f.read_text()))
    rows = {}
    for k, v in R.items():
        a = {int(y): x for y, x in v["auc"].items()} if v.get("auc") else {}
        st = v["stats"]
        rows[NAMES.get(k, k)] = {"AUC средн.": round(np.nanmean(list(a.values())), 4) if a else np.nan,
                                 "AUC > 0.5, лет": f"{sum(x > 0.5 for x in a.values())}/{len(a)}" if a else "",
                                 "сделок": st.get("сделок"), "ожидание, %": st.get("ожидание, %"), "PF": st.get("PF"),
                                 "без 2 лучших, %": st.get("без 2 лучших, %"),
                                 "лет в плюсе": f"{sum(1 for y in v['by_year'].values() if y.get('итог, %', 0) > 0)}/{len(v['by_year'])}"}
    T = pd.DataFrame(rows).T
    # график AUC по годам
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), facecolor=SURF)
    for a_ in ax:
        a_.set_facecolor(SURF); a_.grid(True, color=GRID, lw=0.6); [a_.spines[q].set_visible(False) for q in ("top", "right")]
    cols = {"P": "#b9c7dd", "M": "#8fa9d1", "C": "#5f88c6", "L": "#2a78d6", "X": "#14468f", "X_shuffle": C3}
    for k, c in cols.items():
        if k in R and R[k].get("auc"):
            a = {int(y): x for y, x in R[k]["auc"].items()}
            ax[0].plot(list(a), list(a.values()), "-o", color=c, lw=2 if k != "X_shuffle" else 1.2,
                       ls="--" if k == "X_shuffle" else "-", label=NAMES[k], ms=4)
    ax[0].axhline(0.5, color=INK2, lw=0.8)
    ax[0].set_title("Направление через 24 ч: AUC по годам (CatBoost, учится только на прошлых годах)", loc="left", fontsize=10)
    ax[0].legend(frameon=False, fontsize=8)
    lab, ev, cl = [], [], []
    for k in ("base", "P", "M", "C", "L", "X", "X_lr", "X_mlp", "X_shuffle", "X_cb_bet24", "X_cb_d72", "base72"):
        if k in R:
            lab.append(NAMES[k]); ev.append(R[k]["stats"].get("ожидание, %", 0) or 0)
            cl.append(C3 if "base" in k or "shuffle" in k else (C2 if k in ("X_lr", "X_mlp", "X_cb_bet24", "X_cb_d72") else C1))
    ax[1].barh(lab[::-1], ev[::-1], color=cl[::-1])
    ax[1].axvline(0, color=INK2, lw=0.8)
    ax[1].set_title("Лонг по верхним 20% прогнозов, 2019–2026:\nсредняя сделка после издержек, %", loc="left", fontsize=10)
    ax[1].tick_params(axis="y", labelsize=8)
    fig.tight_layout(); fig.savefig(OUT / "direction.png", dpi=125, facecolor=SURF); plt.close(fig)
    # важность признаков (набор X, CatBoost)
    if "X" in R and R["X"].get("imp"):
        im = pd.Series(R["X"]["imp"]).sort_values().tail(15)
        fig, a_ = plt.subplots(figsize=(7, 4.6), facecolor=SURF); a_.set_facecolor(SURF)
        a_.barh(im.index, im.values, color=C1); [a_.spines[q].set_visible(False) for q in ("top", "right")]
        a_.set_title("Что модель использует (CatBoost, набор X, средняя доля важности)", loc="left", fontsize=10)
        fig.tight_layout(); fig.savefig(OUT / "importance.png", dpi=125, facecolor=SURF); plt.close(fig)
    # стратегии
    C = json.loads((DER / "res_C.json").read_text()) if (DER / "res_C.json").exists() else {}
    crow = {}
    for k, d in C.items():
        for kk, v in d.items():
            for per in ("2019–2023", "2024–2026"):
                x = v[per]
                crow[(k, kk, per)] = {"сделок": x.get("сделок"), "итог, %": x.get("итог, %"), "PF": x.get("PF"),
                                     "ожидание, %": x.get("ожидание, %"), "без 2 лучших, %": x.get("без 2 лучших, %")}
    CT = pd.DataFrame(crow).T if crow else pd.DataFrame()
    if len(CT):
        CT.index = [" · ".join(i) for i in CT.index]
        fig, a_ = plt.subplots(figsize=(14, 4.8), facecolor=SURF); a_.set_facecolor(SURF)
        [a_.spines[q].set_visible(False) for q in ("top", "right")]; a_.grid(True, color=GRID, lw=0.6, axis="y")
        groups = [k for k in C if not k.endswith("shuffle")]
        xs, lbl = 0, []
        for g in groups:
            for kk, colr in (("все", C3), ("модель берёт", C1), ("без новости 150 мин", C2)):
                if kk in C[g]:
                    pf = C[g][kk]["2024–2026"].get("PF")
                    if pf is not None and np.isfinite(pf):
                        a_.bar(xs, pf, color=colr, width=0.8)
                        a_.text(xs, pf, f"{pf:.2f}", ha="center", va="bottom", fontsize=7)
                    xs += 1
            lbl.append((xs - 1.5, g)); xs += 1
        for x_, g in lbl:
            a_.text(x_, -0.12, g, ha="center", va="top", fontsize=8, transform=a_.get_xaxis_transform())
        a_.set_xticks([]); a_.axhline(1, color=INK2, lw=0.8)
        a_.set_title("Модель как фильтр сигналов стратегий, проверка 2024–2026: PF всех сделок (серый), отобранных моделью (синий) и правилом «без новости» (оранжевый)", loc="left", fontsize=10)
        fig.tight_layout(); fig.savefig(OUT / "strategies.png", dpi=125, facecolor=SURF); plt.close(fig)
    Dt = ""
    if (DER / "res_D.csv").exists():
        D = pd.read_csv(DER / "res_D.csv")
        g = D.groupby(["стратегия", "признаки", "метки"]).agg(
            взято=("взято", "mean"), PF_ср=("PF взятых", "mean"), PF_мин=("PF взятых", "min"),
            PF_макс=("PF взятых", "max"), ож_ср=("ож. взятых", "mean"), PF_всех=("PF всех", "first"),
            ож_всех=("ож. всех", "first")).round(3)
        Dt = md(g)
        fig, a_ = plt.subplots(figsize=(11, 4.2), facecolor=SURF); a_.set_facecolor(SURF)
        [a_.spines[q].set_visible(False) for q in ("top", "right")]; a_.grid(True, color=GRID, lw=0.6, axis="y")
        x, ticks = 0, []
        for (st, fs), gg in D.groupby(["стратегия", "признаки"]):
            allpf = gg["PF всех"].iloc[0]
            a_.bar(x, allpf, color=C3, width=0.8)
            for j, (lab_, colr) in enumerate((("настоящие", C1), ("перемешаны", C2))):
                v = gg[gg["метки"] == lab_]["PF взятых"].clip(upper=6)
                a_.bar(x + 1 + j, v.mean(), color=colr, width=0.8)
                a_.vlines(x + 1 + j, v.min(), v.max(), color="#0b0b0b", lw=1)
            ticks.append((x + 1, f"{st}\n{fs}")); x += 4
        a_.set_xticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=8)
        a_.axhline(1, color=INK2, lw=0.8)
        a_.set_title("Модель как фильтр, проверка 2024–2026 (обучение с 2021, 5 запусков)\nPF: все сделки (серый), "
                     "отобранные моделью (синий), модель на перемешанных метках (оранжевый); чёрное — разброс", loc="left", fontsize=9)
        fig.tight_layout(); fig.savefig(OUT / "filter_control.png", dpi=125, facecolor=SURF); plt.close(fig)
    DOC.write_text(f"""# Модель на новых данных: таргеты, признаки, модели и стратегии (план недели 07.12, п. 3)

{__doc__.split(chr(10), 1)[1]}

## Направление и сделки по прогнозу (2019–2026, по годам)

{md(T)}

![направление](ml_study/direction.png)

![важность](ml_study/importance.png)

## Модель как фильтр сигналов стратегий

{md(CT) if len(CT) else '(нет)'}

![стратегии](ml_study/strategies.png)

## Контроль фильтра: 5 запусков и перемешанные метки (обучение с 2021, проверка 2024–2026)

{Dt}

![контроль](ml_study/filter_control.png)
""", encoding="utf-8")
    print(T.to_string()); print(CT.to_string() if len(CT) else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--run")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.build:
        build()
    if a.run:
        run(a.run)
    if a.report:
        report()


if __name__ == "__main__":
    main()
