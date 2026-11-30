"""H64, итерация Дениса 28.11: нейросеть для прогноза волатильности LKOH (а не направления) + S42 на LKOH.

Часть 1 (этот скрипт, `forecast`): часовые свечи LKOH 2016–2026 из минуток контура; цель — средний истинный размах
следующих 8 часов в % цены (как у модели волатильности конвейера, forexmodel/models/volatility.py). Три прогноза на одних
и тех же признаках прошлого: наивный ATR(14), CatBoost, сеть CNN-BiLSTM (окно 20 часов). Обучение по годам: на всём,
что было до 1 января года (последние 8 часов перед границей без цели — не заглядывают в год проверки), прогноз на год.
С флагом --news — те же модели с признаками новостей MarketTwits (H100, полная выгрузка), обучение с 2021 года.

    python scripts/h64_vol.py forecast [--news] [--seed 42]
    python scripts/h64_vol.py quality

Пишет data/derived/h64/forecast[_news]_s<seed>.parquet: time, hour, y (факт, log), atr, cb, nn (log-прогнозы).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MIN = ROOT / "data" / "raw" / "live" / "LKOH_1m_live.csv"
NEWS = ROOT / "data" / "raw" / "news" / "tg_markettwits_full.jsonl"
DER = ROOT / "data" / "derived" / "h64"
H = 8            # горизонт цели, часов
SEQ = 20         # окно сети, часов
YEARS = range(2021, 2027)
LK = r"лукойл|lukoil|\blkoh\b"


# ─────────────────────────────── данные ───────────────────────────────
def hourly() -> pd.DataFrame:
    m = pd.read_csv(MIN, usecols=["open", "close", "high", "low", "volume", "begin"],
                    dtype={"open": "float32", "close": "float32", "high": "float32", "low": "float32",
                           "volume": "float64"})
    m["begin"] = pd.to_datetime(m["begin"])
    m = m.drop_duplicates("begin").sort_values("begin")
    m["hour"] = m["begin"].dt.floor("h")
    h = m.groupby("hour").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                              close=("close", "last"), volume=("volume", "sum"), n=("close", "size"))
    h = h[h["n"] >= 10].drop(columns="n").reset_index().rename(columns={"hour": "time"})   # неполные часы — вон
    return h


def news_hourly(times: pd.Series) -> pd.DataFrame:
    """Признаки новостей на час (время МСК, бар с меткой T знает посты до T+1ч): всего постов, про ЛУКОЙЛ, просмотры."""
    import re
    rows = []
    with NEWS.open(encoding="utf-8") as f:
        for line in f:
            try:
                p = json.loads(line)
            except ValueError:
                continue
            txt = (p.get("text") or "").lower()
            rows.append((p["dt"], bool(re.search(LK, txt)), p.get("views") or 0))
    d = pd.DataFrame(rows, columns=["dt", "lk", "views"])
    d["t"] = (pd.to_datetime(d["dt"]) + pd.Timedelta(hours=3)).dt.floor("h")          # UTC → МСК, час поста
    g = d.groupby("t").agg(posts=("lk", "size"), lk=("lk", "sum"), lk_views=("views", lambda v: 0))
    g["lk_views"] = d[d["lk"]].groupby("t")["views"].sum()
    g = g.fillna(0)
    # непрерывная сетка часов: посты ночью и в выходные копятся к ближайшему торговому часу
    grid = pd.date_range(g.index.min(), max(g.index.max(), times.max()), freq="h")
    g = g.reindex(grid, fill_value=0)
    out = pd.DataFrame(index=grid)
    out["posts_1h"] = g["posts"]
    out["posts_ratio"] = g["posts"].rolling(24).sum() / g["posts"].rolling(24 * 28).sum().div(28).replace(0, np.nan)
    for k in (1, 4, 24, 72):
        out[f"lk_{k}h"] = g["lk"].rolling(k).sum()
    out["lk_views_24h"] = np.log1p(g["lk_views"].rolling(24).sum())
    out["since_lk_h"] = np.minimum(_since(g["lk"].to_numpy() > 0), 24 * 14)
    return out.reindex(times.to_numpy()).reset_index(drop=True).astype("float32")


def _since(flag: np.ndarray) -> np.ndarray:
    out = np.empty(len(flag), dtype="float32")
    last = -10 ** 6
    for i, f in enumerate(flag):
        if f:
            last = i
        out[i] = i - last
    return out


def features(h: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    c, hi, lo = h["close"].astype(float), h["high"].astype(float), h["low"].astype(float)
    prev = c.shift(1)
    tr = pd.concat([hi - lo, (hi - prev).abs(), (lo - prev).abs()], axis=1).max(axis=1)
    trp = tr / c * 100
    ret = np.log(c / prev) * 100
    f = pd.DataFrame({"time": h["time"]})
    f["hour"] = h["time"].dt.hour
    f["dow"] = h["time"].dt.dayofweek
    f["hs"], f["hc"] = np.sin(2 * np.pi * f["hour"] / 24), np.cos(2 * np.pi * f["hour"] / 24)
    f["atr14"] = trp.ewm(alpha=1 / 14, adjust=False).mean()
    for k in (1, 2, 3, 5):
        f[f"trp_l{k}"] = trp.shift(k - 1)
    for k in (5, 10, 20, 50, 100, 250):
        f[f"trp_m{k}"] = trp.rolling(k).mean()
        f[f"absret_m{k}"] = ret.abs().rolling(k).mean()
    f["ret_sd20"], f["ret_sd100"] = ret.rolling(20).std(), ret.rolling(100).std()
    f["ret_5"], f["ret_20"] = ret.rolling(5).sum(), ret.rolling(20).sum()
    lv = np.log1p(h["volume"].astype(float))
    f["vol_r20"], f["vol_r100"] = lv - lv.rolling(20).mean(), lv - lv.rolling(100).mean()
    # профиль часа суток — только прошлое: среднее log TR% этого часа за предыдущие 250 его появлений
    f["hour_prof"] = np.log(trp).groupby(f["hour"]).transform(lambda s: s.shift(1).rolling(250, min_periods=50).mean())
    f["gap_h"] = (h["time"].diff().dt.total_seconds() / 3600).clip(upper=72)        # ночь / выходные перед баром
    # цель: средний TR% следующих H баров (бар i известен на закрытии i, цель — i+1…i+H)
    fut = trp[::-1].rolling(H).mean()[::-1].shift(-1)
    f["y"] = np.log(fut)
    seq_cols = ["ret", "trp", "lv"]
    seq = np.stack([ret.fillna(0).clip(-5, 5), np.log(trp.clip(lower=1e-3)).fillna(0), (lv - lv.rolling(100).mean()).fillna(0)],
                   axis=1).astype("float32")
    cols = [x for x in f.columns if x not in ("time", "y", "hour")]
    return f, seq, cols


# ─────────────────────────────── модели ───────────────────────────────
def fit_cb(X, y, seed):
    from catboost import CatBoostRegressor
    n = len(X)
    k = int(n * 0.9)
    m = CatBoostRegressor(iterations=1500, depth=6, learning_rate=0.03, loss_function="RMSE", random_seed=seed,
                          verbose=False, thread_count=2, od_type="Iter", od_wait=100)
    m.fit(X[:k], y[:k], eval_set=(X[k:], y[k:]))
    best = max(100, m.get_best_iteration() + 1)
    m2 = CatBoostRegressor(iterations=best, depth=6, learning_rate=0.03, loss_function="RMSE", random_seed=seed,
                           verbose=False, thread_count=2)
    m2.fit(X, y)
    return m2


def windows(seq: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return np.stack([seq[i - SEQ + 1:i + 1] for i in idx]).astype("float32")


def fit_predict_nn(seq, stat, y, tr_idx, te_idx, seed, epochs=25):
    """CNN-BiLSTM-регрессор: окно 20 часов (доходность, log TR%, объём) + признаки текущего часа → log цели."""
    import torch
    from torch import nn
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)
    mu_s, sd_s = seq[tr_idx].mean(0), seq[tr_idx].std(0) + 1e-6
    mu_x, sd_x = np.nanmean(stat[tr_idx], 0), np.nanstd(stat[tr_idx], 0) + 1e-6
    mu_y, sd_y = y[tr_idx].mean(), y[tr_idx].std()
    S = ((seq - mu_s) / sd_s).astype("float32")
    X = np.nan_to_num((stat - mu_x) / sd_x).astype("float32")

    class Net(nn.Module):
        def __init__(self, cs, cx):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv1d(cs, 32, 3, padding=1), nn.ReLU())
            self.lstm = nn.LSTM(32, 32, batch_first=True, bidirectional=True)
            self.head = nn.Sequential(nn.Linear(64 + cx, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))

        def forward(self, s, x):
            z = self.conv(s.transpose(1, 2)).transpose(1, 2)
            z, _ = self.lstm(z)
            return self.head(torch.cat([z[:, -1], x], 1)).squeeze(1)

    net = Net(S.shape[1], X.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    k = int(len(tr_idx) * 0.9)
    fit_i, val_i = tr_idx[:k], tr_idx[k:]
    yt = ((y - mu_y) / sd_y).astype("float32")

    def batch(ii):
        return torch.from_numpy(windows(S, ii)), torch.from_numpy(X[ii])

    best, best_state, bad = 1e9, None, 0
    vs, vx = batch(val_i)
    vy = torch.from_numpy(yt[val_i])
    for ep in range(epochs):
        net.train()
        perm = np.random.permutation(fit_i)
        for j in range(0, len(perm), 256):
            ii = perm[j:j + 256]
            s, x = batch(ii)
            loss = ((net(s, x) - torch.from_numpy(yt[ii])) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(((net(vs, vx) - vy) ** 2).mean())
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {kk: vv.clone() for kk, vv in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
                break
    net.load_state_dict(best_state)
    net.eval()
    out = []
    with torch.no_grad():
        for j in range(0, len(te_idx), 1024):
            s, x = batch(te_idx[j:j + 1024])
            out.append(net(s, x).numpy())
    return np.concatenate(out) * sd_y + mu_y, ep + 1, best


def cmd_forecast(news: bool, seed: int) -> None:
    DER.mkdir(parents=True, exist_ok=True)
    h = hourly()
    f, seq, cols = features(h)
    if news:
        nf = news_hourly(f["time"])
        for c in nf.columns:
            f[c] = nf[c].to_numpy()
        cols = cols + list(nf.columns)
    ok = f[cols].notna().all(axis=1).to_numpy() & (np.arange(len(f)) >= SEQ + 250)
    if news:
        ok &= (f["time"] >= pd.Timestamp("2021-02-01")).to_numpy()        # новости есть с 01.2021 (+месяц на нормировку)
    y = f["y"].to_numpy()
    X = f[cols].to_numpy(dtype="float32")
    print(f"часов {len(f)}, признаков {len(cols)}{' (с новостями)' if news else ''}", flush=True)
    parts = []
    for yr in YEARS:
        t0, t1 = pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(f"{yr + 1}-01-01")
        tm = f["time"]
        tr = np.where(ok & (tm < t0).to_numpy() & np.isfinite(y))[0]
        tr = tr[tr < (np.searchsorted(tm.to_numpy(), t0.to_datetime64()) - H)]          # цель не заходит в год
        te = np.where(ok & (tm >= t0).to_numpy() & (tm < t1).to_numpy())[0]
        if len(te) == 0 or len(tr) < 2000:
            continue
        cb =fit_cb(X[tr], y[tr], seed).predict(X[te])
        nnp, ep, vl = fit_predict_nn(seq, X, y, tr, te, seed)
        parts.append(pd.DataFrame({"time": tm.iloc[te].to_numpy(), "hour": f["hour"].iloc[te].to_numpy(), "y": y[te],
                                   "atr": np.log(f["atr14"].iloc[te].to_numpy()), "cb": cb, "nn": nnp}))
        d = parts[-1].dropna()
        print(f"{yr}: обучение {len(tr)} ч, проверка {len(te)} ч, сеть {ep} эпох; корреляция с фактом "
              f"ATR {d['y'].corr(d['atr']):.3f}, CatBoost {d['y'].corr(d['cb']):.3f}, сеть {d['y'].corr(d['nn']):.3f}",
              flush=True)
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(DER / f"forecast{'_news' if news else ''}_s{seed}.parquet", index=False)


def quality_table(fc: pd.DataFrame) -> pd.DataFrame:
    """Корреляция log прогноза с log фактом: всего и сверх профиля часа суток (минус среднее этого часа за период)."""
    rows = []
    d = fc[np.isfinite(fc["y"])].copy()          # без часов с нулевым размахом впереди (выходные торги, log 0)
    d["half"] = np.where(d["time"] < pd.Timestamp("2024-01-01"), "2021–2023", "2024–2026")
    for half, g in d.groupby("half"):
        for src in ("atr", "cb", "nn"):
            dm = g[[src, "y"]] - g.groupby("hour")[[src, "y"]].transform("mean")
            rows.append({"период": half, "прогноз": src, "корреляция": g["y"].corr(g[src]),
                         "сверх часа суток": dm["y"].corr(dm[src]),
                         "ошибка (RMSE log)": float(np.sqrt(((g["y"] - (g[src] - g[src].mean() + g["y"].mean())) ** 2).mean()))})
    return pd.DataFrame(rows)


# ─────────────────────────────── S42 на LKOH ───────────────────────────────
S42 = ROOT / "reports" / "walk_forward" / "lkoh_lo__impulse_6_3_long_trades.csv"
SPLIT = pd.Timestamp("2024-01-01")
SEL0 = pd.Timestamp("2021-01-01")
KEEP = (0.5, 0.6, 0.7, 0.8)
SL, TRAIL, ACT, HORIZON = 6.0, 6.0, 3.0, 14400        # S42: стоп и трейлинг 6 ATR, активация 3 ATR, 240 часов


def s42_trades(fc: pd.DataFrame) -> pd.DataFrame:
    """Сделки S42 LKOH 2021–2026 + прогноз на закрытии сигнального часа и его уровень к прошлым 500 часам."""
    t = pd.read_csv(S42, parse_dates=["signal_dt", "open_dt", "close_dt"])
    t = t[t["open_dt"] >= SEL0].copy()
    f = fc.sort_values("time").copy()
    for s in ("atr", "cb", "nn"):
        f[f"{s}_rel"] = f[s] - f[s].rolling(500, min_periods=200).median().shift(1)
    t = t.merge(f[["time", "atr", "cb", "nn", "atr_rel", "cb_rel", "nn_rel", "y"]], left_on="signal_dt", right_on="time",
                how="left")
    t["half"] = np.where(t["open_dt"] < SPLIT, "выбор 2021–2023", "проверка 2024–2026")
    return t


def stats(p: pd.Series, dt: pd.Series) -> dict:
    p = p.dropna()
    if not len(p):
        return {"сделок": 0}
    eq = p.cumsum()
    wins, losses = p[p > 0].sum(), -p[p < 0].sum()
    yrs = pd.Series(p.to_numpy(), index=dt.loc[p.index].dt.year).groupby(level=0).sum()
    return {"сделок": len(p), "сделок в год": round(len(p) / max(1, dt.loc[p.index].dt.year.nunique()), 1),
            "итог %": p.sum(), "PF": wins / losses if losses else np.inf,
            "без 2 лучших %": p.sum() - p.nlargest(2).sum(), "просадка %": float((eq - eq.cummax()).min()),
            "годы в плюсе": f"{int((yrs > 0).sum())}/{len(yrs)}"}


def minutes_path():
    m = pd.read_csv(MIN, usecols=["open", "close", "high", "low", "begin"],
                    dtype={"open": "float32", "close": "float32", "high": "float32", "low": "float32"})
    m["begin"] = pd.to_datetime(m["begin"])
    m = m.drop_duplicates("begin").sort_values("begin").reset_index(drop=True)
    return m


def resim(t: pd.DataFrame, m: pd.DataFrame, atr_pct: pd.Series) -> pd.DataFrame:
    """Выход S42 той же функцией симулятора (trailing_exit), но с другим ATR (в % цены входа). Путь цены — минутки
    контура, делённые на цену входа (в журнале цены скорректированы на дивиденды, проценты те же)."""
    from forexmodel.simulation.exits import trailing_exit
    tm = m["begin"].to_numpy()
    o, h, lo, c = (m[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))
    rows = []
    for i, r in t.iterrows():
        a = np.searchsorted(tm, r["open_dt"].to_datetime64())
        b = np.searchsorted(tm, (r["open_dt"] + pd.Timedelta(minutes=HORIZON)).to_datetime64(), side="right") - 1
        if a >= len(tm) or b <= a or not np.isfinite(atr_pct[i]):
            rows.append((np.nan, None, pd.NaT))
            continue
        e = o[a]
        k, px, why = trailing_exit(h[a:b + 1] / e, lo[a:b + 1] / e, c[a:b + 1] / e, "buy", 1.0, atr_pct[i] / 100,
                                   SL, TRAIL, ACT)
        if why in ("stop_loss", "trailing_stop") and o[a + k] / e < px:      # гэп за стоп — по открытию минуты
            px = o[a + k] / e
        rows.append(((px - 1) * 100 - r["commission_pct"] + r.get("swap_pct", 0.0), why, pd.Timestamp(tm[a + k])))
    return pd.DataFrame(rows, index=t.index, columns=["profit", "why", "close_dt"])


def cmd_s42(tag: str) -> None:
    fc = pd.read_parquet(DER / f"forecast{tag}.parquet")
    t = s42_trades(fc)
    out = {}
    rows = [{"правило": "S42 как есть", "источник": "—", "оставить": 1.0, "период": hf, **stats(g["profit_pct"], g["open_dt"])}
            for hf, g in t.groupby("half")]
    # (а) фильтр: оставить долю сделок с прогнозом выше (или ниже) порога; порог — квантиль на выборе
    sel = t["half"].str.startswith("выбор")
    for src in ("atr", "cb", "nn"):
        x = t[f"{src}_rel"]
        for side in ("выше", "ниже"):
            for k in KEEP:
                thr = x[sel].quantile(1 - k) if side == "выше" else x[sel].quantile(k)
                keep = (x >= thr) if side == "выше" else (x <= thr)
                for hf, g in t[keep].groupby("half"):
                    rows.append({"правило": f"фильтр: прогноз {side} порога", "источник": src, "оставить": k, "период": hf,
                                 **stats(g["profit_pct"], g["open_dt"])})
    R = pd.DataFrame(rows)
    # (б) стоп и трейлинг в прогнозных ATR: ширина — прогноз TR% × коэффициент, при котором средняя ширина на выборе
    # равна ATR S42 (иначе сравнивали бы ширину стопа, а не источник)
    m = minutes_path()
    atr_pct = t["atr_at_entry"] / t["open_price"] * 100
    base = resim(t, m, atr_pct)
    same = (base["why"] == t["exit_reason"]) & ((base["profit"] - t["profit_pct"]).abs() < 0.25)
    print(f"сверка пересчёта с журналом: совпало {same.mean():.0%} сделок ({int(same.sum())} из {len(t)})", flush=True)
    st = [{"правило": "стоп по ATR S42 (пересчёт)", "источник": "atr", "период": hf, **stats(g["profit"], t.loc[g.index, "open_dt"])}
          for hf, g in base.groupby(t["half"])]
    for src in ("cb", "nn"):
        f = np.exp(t[src])
        k = float((atr_pct[sel] / f[sel]).median())
        r = resim(t, m, f * k)
        out[src] = r
        st += [{"правило": "стоп по прогнозу", "источник": src, "период": hf, **stats(g["profit"], t.loc[g.index, "open_dt"])}
               for hf, g in r.groupby(t["half"])]
    S = pd.DataFrame(st)
    DER.mkdir(parents=True, exist_ok=True)
    R.to_csv(DER / f"s42_filter{tag}.csv", index=False)
    S.to_csv(DER / f"s42_stops{tag}.csv", index=False)
    t.assign(**{f"profit_stop_{s}": out[s]["profit"] for s in out}).to_csv(DER / f"s42_trades{tag}.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.round(2).to_string(index=False))
    print(S.round(2).to_string(index=False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["forecast", "quality", "s42"])
    ap.add_argument("--tag", default="_s42", help="суффикс файла прогноза: _s42, _news_s42 …")
    ap.add_argument("--news", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.cmd == "forecast":
        cmd_forecast(a.news, a.seed)
    elif a.cmd == "s42":
        cmd_s42(a.tag)
    else:
        for p in sorted(DER.glob("forecast*.parquet")):
            print(p.name)
            print(quality_table(pd.read_parquet(p)).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
