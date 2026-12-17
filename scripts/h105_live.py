"""H105 на бумаге (решение Дениса 10.12.2026): «H96 1.5 ATR всегда + 1.0 ATR по модели», стоп 4 %, без заявок.

Правило — то же, что в исследовании (scripts/h96_2_crash_buy.py, h105_more.py, h105_stops.py):
  * обвал — падение на ≥ 1.0 дневного ATR (14 прошлых дней, минутки с поправкой на дивиденды) за 120 минут: от закрытия
    последней минуты не позже чем 120 минут назад до закрытия текущей; не через ночь, не в первые 30 минут дня; из подряд
    идущих минут — первая (следующий сигнал бумаги не раньше чем через 120 минут);
  * падение ≥ 1.5 ATR — берём всегда; 1.0–1.5 ATR — только если модель «за»: среднее 5 CatBoost (признаки «X без ЦБ» +
    move_pct, atr_pct, ev_hour) не ниже порога — медианы прогнозов на обучающих сигналах;
  * вход — по открытию следующей минуты; цель — середина пройденного падения; стоп — 4 % ниже входа (проверяется первым
    в каждой минуте; минута открылась ниже — выход по открытию); иначе выход по закрытию последней минуты дня;
  * счёт — 3 слота × 5 тыс. ₽, не больше одной позиции на бумагу; издержки 0.05 % на сторону.

Данные: минутки 19 бумаг — Т-Инвестиции без задержки (сегодня, каждый запуск) + хвост файлов контура (прошлые дни, их
раз в час дописывает live_hourly). Признаки модели — как в репетиции прода (h105_more parity): часовые свечи только по
закрытым часам до сигнала, рынок по 19 бумагам, дивиденды, фигуры, идеи Газпромбанка; FUTOI в контуре нет (пусто).

    h105_live.py train     # 5 моделей + порог → data/derived/h105_live/model/ (раз в месяц)
    h105_live.py run       # каждую минуту (cron): детектор, решения, бумажные сделки, сообщения в чат
    h105_live.py status    # что открыто и итог бумаги

Журнал — reports/live/h105_paper.csv, состояние — reports/live/h105_state.json, лог — reports/live/logs/h105-<месяц>.log.
"""
from __future__ import annotations

import json
import subprocess
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

DER = ROOT / "data" / "derived" / "h105_live"
MODEL = DER / "model"
STATE = ROOT / "reports" / "live" / "h105_state.json"
JOURNAL = ROOT / "reports" / "live" / "h105_paper.csv"
LOGF = ROOT / "reports" / "live" / "logs"
K_MODEL, K_ALWAYS, WIN, STOP_PCT, COST = 1.0, 1.5, 120, 4.0, 0.05
SLOT, LIMIT = 5000.0, 3
SEEDS = (0, 1, 2, 3, 4)
START = pd.Timestamp("2021-01-08")
TAIL_LINES = 160_000                     # ~ 4–5 месяцев минуток: ≥ 1500 часов для признаков и 14 дней для ATR
MSK = pd.Timedelta(hours=3)


def log(*a) -> None:
    LOGF.mkdir(parents=True, exist_ok=True)
    line = f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S} " + " ".join(map(str, a))
    with open(LOGF / f"h105-{pd.Timestamp.now():%Y-%m}.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    print(line, flush=True)


def now_msk() -> pd.Timestamp:
    return pd.Timestamp.now("UTC").tz_localize(None) + MSK


# ------------------------------------------------------------------------------------------- модель
def train() -> None:
    import ml_study as S
    import h96_ml_filter as F
    from catboost import CatBoostClassifier
    feats = F.FS["X без ЦБ"]
    ff = feats + ["move_pct", "atr_pct", "ev_hour"]
    X = F.features(S.events_h96(K_MODEL), S.SETS["N"])
    cut = now_msk().normalize() - pd.Timedelta(days=10)
    tr = X[(X["t_ev"] >= START) & (X["t_ev"] < cut)]
    out = MODEL / f"{now_msk():%Y-%m}"
    out.mkdir(parents=True, exist_ok=True)
    ptr = []
    for sd in SEEDS:
        m = CatBoostClassifier(iterations=300, depth=5, learning_rate=0.05, verbose=0, thread_count=2,
                               random_seed=sd, allow_writing_files=False)
        m.fit(tr[ff].to_numpy(np.float32), (tr["ret"] > 0).astype(int).to_numpy())
        m.save_model(str(out / f"seed{sd}.cbm"))
        ptr.append(m.predict_proba(tr[ff].to_numpy(np.float32))[:, 1])
    meta = {"features": ff, "thr": float(np.median(np.mean(ptr, 0))), "train_from": str(START.date()),
            "train_to": str(tr["t_ev"].max()), "signals": len(tr), "built": str(now_msk())}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log("модель обучена:", out, meta)


def load_models():
    from catboost import CatBoostClassifier
    d = sorted(p for p in MODEL.glob("*") if (p / "meta.json").exists())[-1]
    meta = json.loads((d / "meta.json").read_text())
    ms = []
    for sd in SEEDS:
        m = CatBoostClassifier(); m.load_model(str(d / f"seed{sd}.cbm")); ms.append(m)
    return ms, meta, d.name


# ------------------------------------------------------------------------------------------- данные
def src_files() -> dict[str, Path]:
    import h96_final  # noqa: F401  — подменяет SBER/GAZP/LKOH на живые файлы контура
    import h96_2_crash_buy as H2
    return {tk: H2.SRC[tk] for tk in H2.STOCKS}


def file_tail(path: Path) -> pd.DataFrame:
    head = pd.read_csv(path, nrows=0).columns.tolist()
    txt = subprocess.run(["tail", "-n", str(TAIL_LINES), str(path)], capture_output=True, text=True, check=True).stdout
    d = pd.read_csv(StringIO(txt), names=head, header=None)
    tcol = "begin" if "begin" in d else "time"
    d = d.rename(columns={tcol: "time"})[["time", "open", "high", "low", "close", "volume"]]
    d["time"] = pd.to_datetime(d["time"], errors="coerce")
    return d.dropna(subset=["time"])


_shares: dict = {}
SHARES = DER / "shares.json"


def api_today(api, tk: str, day0: pd.Timestamp) -> pd.DataFrame:
    if not _shares and SHARES.exists():
        _shares.update(json.loads(SHARES.read_text()))
    if tk not in _shares:
        sh = api.share(tk)
        _shares[tk] = {"uid": sh.uid, "lot": sh.lot}
        DER.mkdir(parents=True, exist_ok=True)
        SHARES.write_text(json.dumps(_shares))
    sh = _shares[tk]
    c = api.candles_1m(sh["uid"], day0 - MSK, pd.Timestamp.now("UTC").tz_localize(None))
    if not len(c):
        return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])
    return pd.DataFrame({"time": c["time"] + MSK, "open": c["open"], "high": c["high"], "low": c["low"],
                         "close": c["close"], "volume": c["volume_lots"] * sh["lot"]})


def past_days(tk: str, f: Path, day: pd.Timestamp) -> pd.DataFrame:
    """Минутки до сегодняшнего дня — из хвоста файла контура, один раз в день (кеш data/derived/h105_live/past)."""
    c = DER / "past" / f"{day:%Y-%m-%d}_{tk}.parquet"
    if c.exists():
        return pd.read_parquet(c)
    d = file_tail(f)
    d = d[d["time"] < day].reset_index(drop=True)
    c.parent.mkdir(parents=True, exist_ok=True)
    for old in c.parent.glob(f"*_{tk}.parquet"):
        old.unlink()
    d.to_parquet(c, index=False)
    return d


def adjust(tk: str, d: pd.DataFrame) -> pd.DataFrame:
    from forexmodel.data.dividends import adjust_for_dividends, load_dividends
    return adjust_for_dividends(d, load_dividends(ROOT / "data" / "dividends" / "moex_dividends.csv", tk), time_col="time")


def atr_daily_last(d: pd.DataFrame, day: pd.Timestamp) -> float:
    b = d[d["time"] < day].set_index("time").resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    pc = b["close"].shift()
    tr = pd.concat([b["high"] - b["low"], (b["high"] - pc).abs(), (b["low"] - pc).abs()], axis=1).max(axis=1)
    return float(tr.tail(14).mean())


def features_at(H: dict[str, pd.DataFrame], tk: str, t: pd.Timestamp) -> pd.Series:
    """Признаки по закрытым часам до момента t (как parity в h105_more) + события из тех же файлов, что в панели."""
    import ml_study as S
    r_all = {}
    for k, h in H.items():
        hc = h[h.index + pd.Timedelta(hours=1) <= t]
        hc = hc[hc["volume"] > 0]
        if len(hc) >= 600:
            r_all[k] = S.price_feats(hc.iloc[-1500:]).iloc[-1]
    own = r_all[tk].copy()
    mk = pd.DataFrame(r_all).T
    own["mkt_r1"], own["mkt_r24"], own["mkt_r72"] = mk["r1"].mean(), mk["r24"].mean(), mk["r72"].mean()
    own["breadth24"], own["disp24"] = (mk["r24"] < 0).mean(), mk["r24"].std()
    own["mkt_crash"] = float((mk["crash"] > 0).sum())
    own["rel24"], own["rel72"] = own["r24"] - own["mkt_r24"], own["r72"] - own["mkt_r72"]
    # дивиденды (≤ 120 дней вперёд)
    div = pd.read_csv(ROOT / "data/dividends/moex_dividends.csv", usecols=["ticker", "ex_date", "dividend_pct"])
    dv = div[(div["ticker"] == tk)].dropna(subset=["ex_date"]).copy()
    dv["ex"] = pd.to_datetime(dv["ex_date"])
    nx = dv[dv["ex"] > t].sort_values("ex").head(1)
    if len(nx) and (nx["ex"].iat[0] - t).days <= 120:
        own["d_to_div"] = (nx["ex"].iat[0] - t) / pd.Timedelta(days=1); own["div_pct"] = float(nx["dividend_pct"].iat[0])
    else:
        own["d_to_div"] = own["div_pct"] = np.nan
    # фигуры Тимура за 3 дня (видны со следующего дня), идеи Газпромбанка за 28 дней
    fig = pd.read_csv(ROOT / "docs/results/h74_timur/forward.csv", usecols=["ticker", "pat", "date"])
    fig = fig[fig["ticker"] == tk]
    fig_d = pd.to_datetime(fig["date"]) + pd.Timedelta(days=1)
    rec = (fig_d > t - pd.Timedelta(days=3)) & (fig_d <= t)
    own["fig_bull"] = float(fig.loc[rec, "pat"].isin(S.BULL).sum())
    own["fig_bear"] = float(fig.loc[rec, "pat"].isin(S.BEAR).sum())
    gpb_f = ROOT / "data/derived/h78_gpb/trades.csv"
    if gpb_f.exists():
        g = pd.read_csv(gpb_f, usecols=["ticker", "dt"])
        gt = pd.to_datetime(g.loc[g["ticker"] == tk, "dt"].unique())
        own["gpb_idea"] = float(((gt > t - pd.Timedelta(days=28)) & (gt <= t)).sum())
    else:
        own["gpb_idea"] = 0.0
    own["futoi5"] = np.nan
    return own


def hourly(d: pd.DataFrame) -> pd.DataFrame:
    return d.set_index("time").resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                                    "volume": "sum"}).dropna(subset=["close"])


# ------------------------------------------------------------------------------------------- состояние и чат
def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"open": [], "last_sig": {}, "seen": [], "started": str(now_msk())}


def save_state(s: dict) -> None:
    tmp = STATE.with_name(STATE.name + ".tmp")   # атомарно: полный диск 11.12 оставил файл пустым
    tmp.write_text(json.dumps(s, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.replace(STATE)


JOURNAL_COLS = ["tk", "t_sig", "k_atr", "src", "p_model", "thr", "t_in", "entry", "target", "stop", "t_out", "px_out",
                "why", "ret_pct", "rub"]


def journal(row: dict) -> None:
    """Строка журнала всегда в полной шапке: пропуск без цен и закрытая сделка — одни колонки (17.12 шапка взялась
    с первой строки-пропуска, и строка сделки вышла длиннее шапки)."""
    new = not JOURNAL.exists()
    pd.DataFrame([row]).reindex(columns=JOURNAL_COLS).to_csv(JOURNAL, mode="a", header=new, index=False)


def say(text: str) -> None:
    import notify
    if not notify.send(text, channel="trade"):  # основной чат (решение Дениса 17.12; до этого — исследовательский)
        log("чат: не доставлено")


# ------------------------------------------------------------------------------------------- шаг
def detect(d: pd.DataFrame, atr: float, day: pd.Timestamp) -> list[dict]:
    """Сигналы сегодняшнего дня (те же условия, что h96_2 events, с k = 1.0); i — индекс минуты сигнала."""
    # как h96_2 events: касания считаются и через ночь (окно задевает прошлый день); правило «следующее не раньше чем
    # через 120 минут» — по всем касаниям, потом отбрасываем ночные и первые 30 минут дня
    t = d[d["time"] >= day - pd.Timedelta(days=5)].reset_index(drop=True)
    if len(t) < 2 or not atr > 0:
        return []
    tn, c = t["time"].to_numpy(), t["close"].to_numpy()
    dd = t["time"].dt.normalize().to_numpy()
    first = pd.Series(np.arange(len(t))).groupby(dd).transform("min").to_numpy()
    pos = np.searchsorted(tn, tn - np.timedelta64(WIN, "m"), side="right") - 1
    today = dd == np.datetime64(day)
    out, last = [], None
    for i in range(len(t)):
        if pos[i] < 0 or not today[i]:
            continue
        k = (c[pos[i]] - c[i]) / atr
        if k < K_MODEL:
            continue
        gap_ok = last is None or tn[i] - tn[last] >= np.timedelta64(WIN, "m")
        last = i                                             # пауза считается от любого касания, не от сигнала
        if not gap_ok:
            continue
        if dd[pos[i]] != dd[i] or (tn[i] - tn[first[i]]) < np.timedelta64(30, "m"):
            continue
        out.append({"i": i, "t": pd.Timestamp(tn[i]), "p0": float(c[pos[i]]), "c": float(c[i]), "k": float(k)})
    return out


def run() -> None:
    from forexmodel.broker.tinvest import TInvest
    nm = now_msk()
    if not (pd.Timestamp("06:55").time() <= nm.time() <= pd.Timestamp("23:58").time()):
        return
    day = nm.normalize()
    st = load_state()
    api = TInvest(sandbox=False)
    files = src_files()
    D, H, ATR = {}, {}, {}
    from concurrent.futures import ThreadPoolExecutor

    def fetch(tk):
        try:
            return tk, api_today(api, tk, day)
        except Exception as e:  # noqa: BLE001
            log(tk, "минутки API:", e)
            return tk, None
    for tk in files:                                         # uid один раз (кеш в shares.json), дальше — параллельно
        if tk not in _shares:
            api_today(api, tk, day)
    with ThreadPoolExecutor(8) as ex:
        TODAY = dict(ex.map(fetch, files))
    for tk, f in files.items():
        today = TODAY.get(tk)
        if today is None or not len(today):   # до открытия сессии (утро выходных) минуток ещё нет — пустая таблица ломала тип времени
            continue
        past = past_days(tk, f, day)
        d = pd.concat([past, today]).drop_duplicates("time", keep="last").sort_values("time").reset_index(drop=True)
        d = adjust(tk, d)
        D[tk], ATR[tk] = d, atr_daily_last(d, day)
    if not D:
        return
    models = None
    # 1) выходы открытых бумажных позиций
    still = []
    for p in st["open"]:
        d = D.get(p["tk"])
        if d is None:
            still.append(p); continue
        m = d[d["time"] > pd.Timestamp(p["t_in"]) - pd.Timedelta(minutes=1)]
        m = m[m["time"] >= pd.Timestamp(p["t_in"])]
        why, px, tout = None, None, None
        for r in m.itertuples():
            if r.low <= p["stop"]:
                why, px, tout = "стоп 4%", (p["stop"] if r.open > p["stop"] else r.open), r.time; break
            if r.high >= p["target"]:
                why, px, tout = "цель", (p["target"] if r.open < p["target"] else r.open), r.time; break
        if why is None and len(m) and (nm.time() >= pd.Timestamp("23:50").time() or m["time"].iat[-1].normalize() < day):
            last = d[d["time"].dt.normalize() == pd.Timestamp(p["t_in"]).normalize()].iloc[-1]
            why, px, tout = "закрытие дня", float(last["close"]), last["time"]
        if why is None:
            still.append(p); continue
        ret = (px / p["entry"] - 1) * 100 - 2 * COST
        rub = SLOT * ret / 100
        journal({**p, "t_out": str(tout), "px_out": round(px, 4), "why": why, "ret_pct": round(ret, 3), "rub": round(rub, 1)})
        say(f"📝 H105 бумага — ВЫХОД {p['tk']}: {why}, {px:g} (вход {p['entry']:g}) → {ret:+.2f}% ≈ {rub:+.0f} ₽ на 5 тыс.")
        log("выход", p["tk"], why, round(ret, 3))
    st["open"] = still
    # 2) новые сигналы
    for tk, d in D.items():
        for s in detect(d, ATR[tk], day):
            key = f"{tk} {s['t']:%Y-%m-%d %H:%M}"
            if key in st["seen"]:
                continue
            st["seen"].append(key)
            t_dec = s["t"] + pd.Timedelta(minutes=1)                 # минута сигнала закрыта
            if t_dec < nm - pd.Timedelta(minutes=10):
                log("пропущен старый сигнал", key); continue          # контур не работал в тот момент — не догоняем
            src, p_model, thr = ("1.5 всегда" if s["k"] >= K_ALWAYS else "1.0 + модель"), None, None
            take = s["k"] >= K_ALWAYS
            if not take:
                if models is None:
                    models = load_models()
                    for k2, d2 in D.items():
                        H[k2] = hourly(d2)
                ms, meta, mname = models
                f = features_at(H, tk, s["t"] + pd.Timedelta(minutes=1))
                f["move_pct"] = (s["c"] / s["p0"] - 1) * 100
                f["atr_pct"] = ATR[tk] / s["c"] * 100
                f["ev_hour"] = s["t"].hour
                x = np.array([[float(f.get(c, np.nan)) for c in meta["features"]]], np.float32)
                p_model = float(np.mean([m.predict_proba(x)[:, 1][0] for m in ms]))
                thr = meta["thr"]
                take = p_model >= thr
            busy = [p["tk"] for p in st["open"]]
            reason = None
            if take and tk in busy:
                take, reason = False, "уже есть позиция по бумаге"
            elif take and len(st["open"]) >= LIMIT:
                take, reason = False, "заняты все 3 слота"
            nxt = d[d["time"] > s["t"]]
            entry = float(nxt["open"].iat[0]) if len(nxt) else s["c"]
            t_in = nxt["time"].iat[0] if len(nxt) else t_dec
            base = {"tk": tk, "t_sig": str(s["t"]), "k_atr": round(s["k"], 2), "src": src,
                    "p_model": None if p_model is None else round(p_model, 3), "thr": None if thr is None else round(thr, 3)}
            ptxt = "" if p_model is None else f", модель {p_model:.2f} (порог {thr:.2f})"
            if take:
                pos = {**base, "t_in": str(t_in), "entry": entry, "target": round((s["p0"] + s["c"]) / 2, 4),
                       "stop": round(entry * (1 - STOP_PCT / 100), 4)}
                st["open"].append(pos)
                say(f"📝 H105 бумага — ВХОД {tk}: обвал {s['k']:.2f} ATR за 120 мин ({s['p0']:g} → {s['c']:g}), {src}{ptxt}. "
                    f"Покупка ≈ {entry:g}, цель {pos['target']:g}, стоп {pos['stop']:g} (−4%), иначе выход на закрытии дня.")
                log("вход", key, src, p_model)
            else:
                journal({**base, "t_in": None, "why": reason or "модель против"})
                say(f"📝 H105 бумага — ПРОПУСК {tk}: обвал {s['k']:.2f} ATR{ptxt} — {reason or 'модель против'}.")
                log("пропуск", key, reason or "модель против", p_model)
    st["seen"] = st["seen"][-500:]
    st["last_run"] = str(nm)
    save_state(st)


def status() -> None:
    st = load_state()
    print("открыто:", json.dumps(st["open"], ensure_ascii=False, indent=1))
    if JOURNAL.exists():
        j = pd.read_csv(JOURNAL)
        c = j.dropna(subset=["ret_pct"]) if "ret_pct" in j else j.iloc[:0]
        print(f"закрыто {len(c)}, итог {c['ret_pct'].sum() if len(c) else 0:+.2f}% ≈ {c['rub'].sum() if len(c) else 0:+.0f} ₽; "
              f"пропусков {int(j['ret_pct'].isna().sum()) if 'ret_pct' in j else len(j)}")


if __name__ == "__main__":
    {"train": train, "run": run, "status": status}[sys.argv[1]]()
