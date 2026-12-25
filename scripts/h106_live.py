"""H106 на бумаге (решение Дениса 22.12.2026): «сильный ход + тренд + линейная модель», 24 часа, стоп 4 %. БЕЗ ДЕНЕГ.

Скрипт не умеет торговать: счёта, live_bot и заявок здесь нет, только расчёт, журнал и сообщения в исследовательский чат.

Правило — то же, что проверено в scripts/h106_vol_dir.py (docs/results/h106.md):
  * момент решения — закрытие каждого 4-го торгового часа бумаги (сетка исследования, S.STRIDE);
  * сильный ход — прогноз модели волатильности vE в верхних 20 % прогнозов этой бумаги за прошлый год;
  * тренд — EMA24 > EMA72 > EMA240 по часам;
  * направление — прогноз линейной модели lrE в верхних 20 % прогнозов всех бумаг за прошлый год;
  * вход — открытие следующего торгового часа; стоп 4 % (открылись ниже — выход по открытию); иначе выход по закрытию
    24-го торгового часа; по бумаге не больше одной позиции; издержки 0.1 % на круг.
Модели и пороги записаны заранее (train) на 2026 и на 2027 год и по ходу бумаги не меняются.

Отличие от исследования: FUTOI в контуре нет (пусто → медиана обучения). Насколько это меняет сигналы — команда parity.

    h106_live.py train     # модели и пороги 2026 и 2027 → data/derived/h106_live/model/<год>/
    h106_live.py parity    # живые данные против исследования + сигналы после конца исследования
    h106_live.py run       # раз в час (cron): выходы, входы, журнал, чат
    h106_live.py status

Журнал — reports/live/h106_paper.csv, состояние — reports/live/h106_state.json, лог — reports/live/logs/h106-<месяц>.log.
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import h105_live as L  # noqa: E402  — только чтение данных: src_files, file_tail, api_today, hourly, now_msk
import ml_study as S  # noqa: E402

DER = ROOT / "data" / "derived" / "h106_live"
MODEL = DER / "model"
EXT = DER / "ext_daily.csv"
STATE = ROOT / "reports" / "live" / "h106_state.json"
JOURNAL = ROOT / "reports" / "live" / "h106_paper.csv"
LOGF = ROOT / "reports" / "live" / "logs"
HOLD, STOP, COST, TOP, SLOT = 24, 4.0, 0.1, 0.8, 5000.0
HOUR = pd.Timedelta(hours=1)
# заседания ЦБ 2027 (cbr.ru/dkp/cal_mp, снято 22.12.2026; октябрь сверить — в выдаче месяц был с опиской). В общем
# календаре проекта только состоявшиеся, последнее — 18.12.2026.
CBR_2027 = ["2027-02-12", "2027-03-19", "2027-04-30", "2027-06-11", "2027-07-30", "2027-09-10", "2027-10-22", "2027-12-17"]


def log(*a) -> None:
    LOGF.mkdir(parents=True, exist_ok=True)
    line = f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S} " + " ".join(map(str, a))
    with open(LOGF / f"h106-{pd.Timestamp.now():%Y-%m}.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    print(line, flush=True)


# ------------------------------------------------------------------------------------------- модель
def train() -> None:
    """Год y: учимся на всём до 22 декабря y−1 (разрыв 10 дней, как в исследовании), пороги — прогнозы года y−1."""
    import h106_vol_dir as R
    from catboost import CatBoostRegressor
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    B = pd.read_parquet(R.DER / "base.parquet")
    p = pd.concat([pd.read_parquet(R.DER / f"p_24_{w}.parquet") for w in ("vol", "lr")])
    vf, lf = S.SETS["M"] + R.E, S.SETS["X"] + R.E
    for y in (2026, 2027):
        y0 = pd.Timestamp(f"{y}-01-01")
        tr = B[(B["time"] < y0 - pd.Timedelta(days=10)) & B["v24"].notna()]
        out = MODEL / str(y); out.mkdir(parents=True, exist_ok=True)
        m = CatBoostRegressor(iterations=300, depth=5, learning_rate=0.05, verbose=0, thread_count=2, random_seed=0,
                              allow_writing_files=False).fit(tr[vf].to_numpy(np.float32), tr["v24"].to_numpy())
        m.save_model(str(out / "vol.cbm"))
        # линейная — шаг в шаг ml_study.fit_predict("lr"), только с сохранением подготовки признаков
        A = tr[lf].to_numpy(np.float32); A = np.where(np.isfinite(A), A, np.nan)
        mu = np.nan_to_num(np.nanmedian(A, axis=0)); A = np.where(np.isnan(A), mu, A)
        lo, hi = np.percentile(A, 1, axis=0), np.percentile(A, 99, axis=0)
        A = np.clip(A, lo, hi); sc = StandardScaler().fit(A)
        lr = LogisticRegression(C=0.1, max_iter=300).fit(sc.transform(A), (tr["y24"] > 0).astype(int).to_numpy())
        np.savez(out / "lr.npz", mu=mu, lo=lo, hi=hi, mean=sc.mean_, scale=sc.scale_, coef=lr.coef_[0], b=lr.intercept_)
        ref = p[p["time"].dt.year == y - 1]
        np.savez(out / "ref.npz", lrE=np.sort(ref.loc[ref["m"] == "lrE", "p"].to_numpy()),
                 **{f"v_{tk}": np.sort(g["p"].to_numpy()) for tk, g in ref[ref["m"] == "vE"].groupby("tk")})
        meta = {"год": y, "vol_features": vf, "lr_features": lf, "train_to": str(tr["time"].max()), "rows": len(tr),
                "ref_from": str(ref["time"].min()), "ref_to": str(ref["time"].max()), "built": str(L.now_msk())}
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        log("обучено", {k: v for k, v in meta.items() if "features" not in k})
    # сетка «каждый 4-й час»: номер последнего часа исследования по каждой бумаге
    anc = {}
    for tk in S.TK:
        h = pd.read_parquet(S.DER / f"h_{tk}.parquet", columns=["volume"]); h = h[h["volume"] > 0]
        anc[tk] = {"time": str(h.index[-1]), "i": len(h) - 1}
    (MODEL / "anchor.json").write_text(json.dumps(anc, indent=1))


def predict(F: pd.DataFrame, y: int) -> pd.DataFrame:
    """Прогнозы и ранги моделей года y для строк F."""
    from catboost import CatBoostRegressor
    d = MODEL / str(y)
    meta = json.loads((d / "meta.json").read_text())
    m = CatBoostRegressor(); m.load_model(str(d / "vol.cbm"))
    z, ref = np.load(d / "lr.npz"), np.load(d / "ref.npz")
    o = F[["time", "tk"]].copy()
    o["vE"] = m.predict(F[meta["vol_features"]].to_numpy(np.float32))
    X = F[meta["lr_features"]].to_numpy(np.float32); X = np.where(np.isfinite(X), X, np.nan)
    X = (np.clip(np.where(np.isnan(X), z["mu"], X), z["lo"], z["hi"]) - z["mean"]) / z["scale"]
    o["lrE"] = 1 / (1 + np.exp(-(X @ z["coef"] + z["b"][0])))
    o["r_lrE"] = np.searchsorted(ref["lrE"], o["lrE"]) / len(ref["lrE"])
    o["r_vE"] = [np.searchsorted(ref[f"v_{tk}"], v) / len(ref[f"v_{tk}"]) for tk, v in zip(o["tk"], o["vE"])]
    o["тренд"] = ((F["ema24_72"] > 0) & (F["ema72_240"] > 0)).to_numpy()
    o["сигнал"] = o["тренд"] & (o["r_vE"] >= TOP) & (o["r_lrE"] >= TOP)
    return o


# ------------------------------------------------------------------------------------------- данные
ISS = {"rvi": "engines/stock/markets/index/securities/RVI", "rgbi": "engines/stock/markets/index/securities/RGBI",
       "imoex": "engines/stock/markets/index/securities/IMOEX",
       "cny": "engines/currency/markets/selt/boards/CETS/securities/CNYRUB_TOM",
       "gold": "engines/currency/markets/selt/boards/CETS/securities/GLDRUB_TOM"}


def update_ext(nm: pd.Timestamp) -> None:
    """Дневной фон с биржи: дописать последние дни. Сбой не страшен — берём последнее известное (не старше 5 дней)."""
    import iss_tls
    if not EXT.exists():
        DER.mkdir(parents=True, exist_ok=True)
        EXT.write_text((S.DER / "ext_daily.csv").read_text())
    D = pd.read_csv(EXT, parse_dates=["date"]).set_index("date").sort_index()
    if D.index[-1] >= nm.normalize() - pd.Timedelta(days=1) and D.iloc[-1].notna().all():
        return
    frm = (D.index[-1] - pd.Timedelta(days=7)).date()
    for name, url in ISS.items():
        try:
            u = f"https://iss.moex.com/iss/history/{url}.json?iss.meta=off&from={frm}&limit=100"
            j = json.load(urllib.request.urlopen(u, timeout=15, context=iss_tls.CONTEXT))["history"]
            c = j["columns"]
            for r in j["data"]:
                t, v = pd.Timestamp(r[c.index("TRADEDATE")]), r[c.index("CLOSE")]
                if v is not None and t < nm.normalize():             # сегодняшний день ещё не закрыт
                    D.loc[t, name] = v
        except Exception as e:  # noqa: BLE001
            log("фон", name, e)
    tmp = EXT.with_suffix(".tmp"); D.sort_index().to_csv(tmp); tmp.replace(EXT)


def ext_feats(day: pd.Timestamp) -> pd.DataFrame:
    """Те же признаки фона, что h106_vol_dir.ext (известны со следующего дня), протянутые до сегодняшнего дня."""
    d = pd.read_csv(EXT, parse_dates=["date"]).set_index("date").sort_index().ffill()
    l = np.log(d)
    rv = l["imoex"].diff().rolling(20).std() * np.sqrt(252) * 100
    f = pd.DataFrame({"rvi": d["rvi"], "rvi_d5": l["rvi"].diff(5),
                      "rvi_z60": (d["rvi"] - d["rvi"].rolling(60).mean()) / d["rvi"].rolling(60).std(), "rvi_rv": d["rvi"] / rv,
                      "rgbi5": l["rgbi"].diff(5) * 100, "rgbi20": l["rgbi"].diff(20) * 100, "imoex5": l["imoex"].diff(5) * 100,
                      "imoex20": l["imoex"].diff(20) * 100, "cny1": l["cny"].diff() * 100, "cny5": l["cny"].diff(5) * 100,
                      "gold5": l["gold"].diff(5) * 100})
    f.index = f.index + pd.Timedelta(days=1)
    return f.reindex(pd.date_range(f.index.min(), day)).ffill(limit=5)


def dividends(api, nm: pd.Timestamp) -> pd.DataFrame:
    """Отсечки: общая таблица + последние и объявленные у брокера (раз в день). 22.12.2026 в общей таблице не было
    отсечки ЛУКОЙЛа 09.12 (9.3 %): без неё разрыв выглядит как падение, и бумага показала бы ложный стоп."""
    f = DER / "dividends_broker.csv"
    if not f.exists() or pd.Timestamp(f.stat().st_mtime, unit="s") + L.MSK < nm.normalize():
        q = lambda v: float(v.get("units", 0)) + v.get("nano", 0) / 1e9  # noqa: E731
        rows = []
        for tk in S.TK:
            try:
                L.api_today(api, tk, nm - pd.Timedelta(minutes=2)) if tk not in L._shares else None
                for d in api.dividends(L._shares[tk]["uid"], nm - pd.Timedelta(days=200), nm + pd.Timedelta(days=130)):
                    if d.get("lastBuyDate") and q(d.get("dividendNet", {})) > 0:
                        ex = pd.Timestamp(d["lastBuyDate"][:10]) + pd.Timedelta(days=1)
                        rows.append({"ticker": tk, "ex_time": ex, "amount": q(d["dividendNet"]), "dividend_pct": q(d.get("yieldValue", {}))})
            except Exception as e:  # noqa: BLE001
                log("дивиденды брокера", tk, e)
        if rows:
            pd.DataFrame(rows).to_csv(f, index=False)
    D = pd.read_csv(ROOT / "data/dividends/moex_dividends.csv", usecols=["ticker", "ex_time", "ex_date", "amount", "dividend_pct"],
                    parse_dates=["ex_time", "ex_date"]).dropna(subset=["ex_date"])
    if f.exists():
        B = pd.read_csv(f, parse_dates=["ex_time"]); B["ex_date"] = B["ex_time"].dt.normalize()
        new = [not ((D["ticker"] == r.ticker) & ((D["ex_date"] - r.ex_date).abs() <= pd.Timedelta(days=5))).any() for r in B.itertuples()]
        D = pd.concat([D, B[new]])
    return D.sort_values(["ticker", "ex_date"]).reset_index(drop=True)


def load_hours(nm: pd.Timestamp) -> tuple[dict[str, pd.DataFrame], dict[str, float], pd.DataFrame]:
    """Часовые свечи 19 бумаг: файлы контура (их дописывает live_hourly) + минутки брокера с того дня, где файл кончился. Текущий час — неполный."""
    from concurrent.futures import ThreadPoolExecutor
    from forexmodel.broker.tinvest import TInvest
    api = TInvest(sandbox=False)
    files = L.src_files()
    old = {tk: L.file_tail(f) for tk, f in files.items()}

    def fetch(tk):
        for k in range(2):
            try:
                return tk, L.api_today(api, tk, old[tk]["time"].iat[-1].normalize())
            except Exception as e:  # noqa: BLE001
                err = e
        log(tk, "минутки API:", err)
        return tk, None
    fetch(next(iter(files)))                                 # справочник бумаг читается один раз до потоков
    with ThreadPoolExecutor(6) as ex:
        new = dict(ex.map(fetch, files))
    div = dividends(api, nm)
    from forexmodel.data.dividends import adjust_for_dividends
    H, last = {}, {}
    for tk in files:
        d = old.pop(tk)
        if new.get(tk) is not None and len(new[tk]):
            d = pd.concat([d, new[tk]])
        d = d.drop_duplicates("time", keep="last").sort_values("time").reset_index(drop=True)
        last[tk] = float(d["close"].iat[-1])
        h = L.hourly(adjust_for_dividends(d, div[div["ticker"] == tk]))
        H[tk] = h[h["volume"] > 0]
    return H, last, div


def panel(H: dict[str, pd.DataFrame], nm: pd.Timestamp, div: pd.DataFrame) -> pd.DataFrame:
    """Признаки по закрытым часам — те же формулы, что в ml_study.build (без новостей и FUTOI)."""
    cbr = pd.concat([pd.read_csv(ROOT / "data/calendar/cbr_key_rate_meetings.csv", comment="#")["date"], pd.Series(CBR_2027)])
    cbr_t = np.sort((pd.to_datetime(cbr.drop_duplicates()) + pd.Timedelta(hours=13, minutes=30)).to_numpy())
    fig = pd.read_csv(ROOT / "docs/results/h74_timur/forward.csv", usecols=["ticker", "pat", "date"])
    fig["date"] = pd.to_datetime(fig["date"]) + pd.Timedelta(days=1)
    gpb_f = ROOT / "data/derived/h78_gpb/trades.csv"
    gpb = pd.read_csv(gpb_f, usecols=["ticker", "dt"]) if gpb_f.exists() else pd.DataFrame({"ticker": [], "dt": []})
    out = []
    for tk, h in H.items():
        h = h[h.index + HOUR <= nm]
        if len(h) < 600:
            log(tk, "мало истории:", len(h)); continue
        f = S.price_feats(h)
        tc = (h.index + HOUR).to_numpy()
        k = np.searchsorted(cbr_t, tc)
        nxt = np.where(k < len(cbr_t), cbr_t[np.minimum(k, len(cbr_t) - 1)], np.datetime64("NaT"))
        prv = np.where(k > 0, cbr_t[np.maximum(k - 1, 0)], np.datetime64("NaT"))
        f["h_to_cbr"], f["h_from_cbr"] = (nxt - tc) / np.timedelta64(1, "h"), (tc - prv) / np.timedelta64(1, "h")
        dv = div[div["ticker"] == tk]
        ex, pct = dv["ex_date"].to_numpy(), dv["dividend_pct"].to_numpy(float)
        j = np.searchsorted(ex, tc); ok = j < len(ex); jj = np.minimum(j, max(len(ex) - 1, 0))
        f["d_to_div"] = np.where(ok, (ex[jj] - tc) / np.timedelta64(1, "D"), np.nan) if len(ex) else np.nan
        f["div_pct"] = np.where(ok, pct[jj], np.nan) if len(ex) else np.nan
        f.loc[f["d_to_div"] > 120, ["d_to_div", "div_pct"]] = np.nan
        fg = fig[fig["ticker"] == tk]
        for nm_, s in (("fig_bull", S.BULL), ("fig_bear", S.BEAR)):
            ft = np.sort(fg.loc[fg["pat"].isin(s), "date"].to_numpy())
            f[nm_] = (np.searchsorted(ft, tc, side="right") - np.searchsorted(ft, tc - np.timedelta64(3, "D"))).astype(float)
        gt = np.sort(pd.to_datetime(pd.Series(gpb.loc[gpb["ticker"] == tk, "dt"].unique())).to_numpy().astype("datetime64[ns]"))
        f["gpb_idea"] = (np.searchsorted(gt, tc, side="right") - np.searchsorted(gt, tc - np.timedelta64(28, "D"))).astype(float)
        f["futoi5"] = np.nan
        f["tk"] = tk
        out.append(f)
    P = pd.concat(out); P.index.name = "time"; P = P.reset_index()
    w1, w24, w72, cr = (P.pivot_table(index="time", columns="tk", values=v) for v in ("r1", "r24", "r72", "crash"))
    mk = pd.DataFrame({"mkt_r1": w1.mean(axis=1), "mkt_r24": w24.mean(axis=1), "mkt_r72": w72.mean(axis=1),
                       "breadth24": (w24 < 0).mean(axis=1), "disp24": w24.std(axis=1), "mkt_crash": (cr > 0).sum(axis=1)})
    P = P.merge(mk, left_on="time", right_index=True, how="left")
    P["rel24"], P["rel72"] = P["r24"] - P["mkt_r24"], P["r72"] - P["mkt_r72"]
    return P.join(ext_feats(nm.normalize()), on=P["time"].dt.normalize()).drop(columns="key_0", errors="ignore")


def on_grid(h: pd.DataFrame, anc: dict) -> pd.Series:
    """Номер часа в сетке исследования: anchor — известный номер одного из часов."""
    k = h.index.searchsorted(pd.Timestamp(anc["time"]))
    return pd.Series((anc["i"] + np.arange(len(h)) - k) % S.STRIDE == 0, index=h.index)


def sim(h: pd.DataFrame, t_sig: pd.Timestamp, nm: pd.Timestamp) -> dict:
    """Сделка по часам после сигнала. Без «why» — ещё открыта; без entry — следующий торговый час не начался."""
    b = h[h.index > t_sig].iloc[:HOLD]
    if not len(b):
        return {}
    e = float(b["open"].iat[0]); s = e * (1 - STOP / 100)
    r = {"t_in": str(b.index[0]), "entry": e, "stop": round(s, 4), "часов": len(b)}
    hit = np.flatnonzero(b["low"].to_numpy() <= s)
    if len(hit):
        k = hit[0]; px, why, t = min(float(b["open"].iat[k]), s), "стоп 4%", b.index[k]
    elif len(b) == HOLD and b.index[-1] + HOUR <= nm:
        px, why, t = float(b["close"].iat[-1]), "24 часа", b.index[-1]
    else:
        return r
    return {**r, "t_out": str(t), "px_out": round(px, 4), "why": why, "ret_pct": round((px / e - 1) * 100 - COST, 3)}


# ------------------------------------------------------------------------------------------- сверка
def parity() -> None:
    nm = L.now_msk()
    update_ext(nm)
    H, _, div = load_hours(nm)
    P = panel(H, nm, div)
    anc = json.loads((MODEL / "anchor.json").read_text())
    P["grid"] = False
    for tk, h in H.items():
        g = on_grid(h, anc[tk]); q = P["tk"] == tk
        P.loc[q, "grid"] = g.reindex(P.loc[q, "time"]).to_numpy()
    first = P.groupby("tk")["time"].min().max() + pd.Timedelta(days=60)      # разгон EMA и окон
    P = P[P["time"] >= first]
    N = predict(P, nm.year)
    N["grid"] = P["grid"].to_numpy()
    import h106_vol_dir as R
    B = pd.read_parquet(R.DER / "base.parquet", columns=["time", "tk", "ema24_72", "ema72_240"])
    p = pd.concat([pd.read_parquet(R.DER / f"p_24_{w}.parquet") for w in ("vol", "lr")]).pivot_table(index=["time", "tk"], columns="m", values="p")
    O = B.merge(p.reset_index(), on=["time", "tk"])
    ref = {tk: np.sort(g["vE"].to_numpy()) for tk, g in O[O["time"].dt.year == nm.year - 1].groupby("tk")}
    rl = np.sort(O.loc[O["time"].dt.year == nm.year - 1, "lrE"].to_numpy())
    O = O[O["time"] >= first]
    O["old"] = (O["ema24_72"] > 0) & (O["ema72_240"] > 0) & (np.searchsorted(rl, O["lrE"]) / len(rl) >= TOP) & \
        np.array([np.searchsorted(ref[tk], v) / len(ref[tk]) >= TOP for tk, v in zip(O["tk"], O["vE"])])
    M = O.merge(N, on=["time", "tk"], suffixes=("_old", ""))
    print(f"сверка с {first:%d.%m.%Y}: строк исследования {len(O)}, нашлись в живых {len(M)}, из них на сетке {M['grid'].mean():.1%}")
    for c in ("vE", "lrE"):
        print(f"  {c}: корреляция {M[c].corr(M[c + '_old']):.4f}, средняя разница {(M[c] - M[c + '_old']).abs().mean():.4f}")
    print(f"  сигналов: исследование {int(M['old'].sum())}, живые {int(M['сигнал'].sum())}, общих {int((M['old'] & M['сигнал']).sum())}")
    end = O["time"].max()
    G = N[N["grid"] & N["сигнал"]].sort_values("time")
    for name, q in (("до конца исследования", G["time"] <= end), ("после", G["time"] > end)):
        rows, busy = [], {}
        for r in G[q].itertuples():
            if r.tk in busy and (busy[r.tk] is None or r.time < busy[r.tk]):
                continue
            t = sim(H[r.tk], r.time, nm)
            busy[r.tk] = pd.Timestamp(t["t_out"]) if "why" in t else None
            rows.append({"tk": r.tk, "сигнал": r.time, **{k: t.get(k) for k in ("entry", "why", "ret_pct")}})
        T = pd.DataFrame(rows)
        print(f"--- сделки {name} {end:%d.%m.%Y %H:%M}: {len(T)}", "" if not len(T) else f"закрыто {T['ret_pct'].notna().sum()}, сумма {T['ret_pct'].sum():+.2f}%")
        if len(T): print(T.tail(15).to_string(index=False))
    x = N[N["time"] == N["time"].max()]
    print("последний час", x["time"].max(), "— тренд", int(x["тренд"].sum()), "сильный ход", int((x["r_vE"] >= TOP).sum()), "линейная", int((x["r_lrE"] >= TOP).sum()), "из", len(x))


# ------------------------------------------------------------------------------------------- состояние, журнал, чат
COLS = ["tk", "t_sig", "r_vol", "r_lin", "px_msg", "t_in", "entry", "stop", "часов", "t_out", "px_out", "why", "ret_pct", "rub"]


def save_state(s: dict) -> None:
    tmp = STATE.with_name(STATE.name + ".tmp")
    tmp.write_text(json.dumps(s, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.replace(STATE)


def journal(row: dict) -> None:
    pd.DataFrame([row]).reindex(columns=COLS).to_csv(JOURNAL, mode="a", header=not JOURNAL.exists(), index=False)


def say(text: str) -> None:
    import notify
    if not notify.send(text, channel="research"):
        log("чат: не доставлено")


def run() -> None:
    nm = L.now_msk()
    st = json.loads(STATE.read_text()) if STATE.exists() else {
        "open": [], "done": {}, "anchor": json.loads((MODEL / "anchor.json").read_text()), "started": str(nm)}
    update_ext(nm)
    H, last, div = load_hours(nm)
    # 1) открытые позиции
    still = []
    for p in st["open"]:
        t = sim(H[p["tk"]], pd.Timestamp(p["t_sig"]), nm) if p["tk"] in H else {}
        if "why" not in t:
            still.append({**p, **t}); continue
        rub = round(SLOT * t["ret_pct"] / 100, 1)
        journal({**p, **t, "rub": rub})
        say(f"📝 H106 (бумага, без денег) — ВЫХОД {p['tk']}: {t['why']}, {t['px_out']:g} (вход {t['entry']:g}) → "
            f"{t['ret_pct']:+.2f}% ≈ {rub:+.0f} ₽ на 5 тыс.")
        log("выход", p["tk"], t["why"], t["ret_pct"])
    st["open"] = still
    save_state(st)
    # 2) новые сигналы: только что закрытый час на сетке, не старше часа
    P = panel(H, nm, div)
    lastbar = P.loc[P.groupby("tk")["time"].idxmax()]
    todo = []
    for r in lastbar.itertuples():
        h = H[r.tk]; t = pd.Timestamp(r.time)
        if st["done"].get(r.tk) == str(t):
            continue
        prev = st["done"].get(r.tk); st["done"][r.tk] = str(t)
        a = st["anchor"][r.tk]
        if not on_grid(h, a).loc[t]:
            continue
        if nm - (t + HOUR) > pd.Timedelta(minutes=60):
            if prev: log("пропущен час", r.tk, t)            # контур не работал — не догоняем
            continue
        todo.append(r.Index)
    checked = 0
    if todo:
        F = P.loc[todo]
        N = pd.concat([predict(g, int(y)) for y, g in F.groupby(F["time"].dt.year)])
        checked = len(N)
        for r in N[N["сигнал"]].itertuples():
            if any(p["tk"] == r.tk for p in st["open"]):
                log("сигнал, но позиция уже открыта:", r.tk, r.time); continue
            pos = {"tk": r.tk, "t_sig": str(r.time), "r_vol": round(r.r_vE, 3), "r_lin": round(r.r_lrE, 3), "px_msg": last[r.tk]}
            pos.update(sim(H[r.tk], pd.Timestamp(r.time), nm))
            if "why" in pos:                                 # не должно быть: вход минуту назад
                log("сделка закрылась в час входа", pos)
                for k in ("t_out", "px_out", "why", "ret_pct"): pos.pop(k)
            st["open"].append(pos)
            save_state(st)
            where = f"вход {pos['entry']:g}, стоп {pos['stop']:g} (−4%)" if "entry" in pos else "вход — по открытию следующего торгового часа, стоп −4%"
            say(f"📈 H106 (бумага, без денег) — ВХОД {r.tk}: ждём сильного хода (выше {r.r_vE:.0%} прошлогодних прогнозов), тренд вверх, "
                f"линейная модель за рост (выше {r.r_lrE:.0%}). {where}, выход через 24 торговых часа.")
            log("вход", pos)
    # опорный час сетки держим в пределах хвоста файлов
    for tk, h in H.items():
        a = st["anchor"][tk]
        if nm - pd.Timestamp(a["time"]) > pd.Timedelta(days=40):
            k, j = h.index.searchsorted(pd.Timestamp(a["time"])), h.index.searchsorted(nm - pd.Timedelta(days=20))
            st["anchor"][tk] = {"time": str(h.index[j]), "i": int(a["i"] + j - k)}
    st["last_run"] = str(nm)
    save_state(st)
    log(f"ок: бумаг {len(H)}, решений {checked}, открыто {len(st['open'])}, фон до {pd.read_csv(EXT)['date'].iat[-1]}")


def status() -> None:
    st = json.loads(STATE.read_text()) if STATE.exists() else {"open": []}
    print("последний запуск:", st.get("last_run"), "| открыто:", json.dumps(st["open"], ensure_ascii=False, indent=1))
    if JOURNAL.exists():
        j = pd.read_csv(JOURNAL); w, l = j.loc[j["ret_pct"] > 0, "ret_pct"].sum(), -j.loc[j["ret_pct"] < 0, "ret_pct"].sum()
        print(f"закрыто {len(j)}, итог {j['ret_pct'].sum():+.2f}% ≈ {j['rub'].sum():+.0f} ₽, PF {w / l if l else float('nan'):.2f}")


if __name__ == "__main__":
    {"train": train, "parity": parity, "run": run, "status": status}[sys.argv[1]]()
