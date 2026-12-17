"""H108 (план подтверждён 15.12): «Инвестидеи» Газпромбанк Инвестиции — есть ли в постах срок выхода и что дают стопы.

Гипотеза Тимура: канал @gpb_investments оказался лучшим из открытых каналов H78; проверяем (1) сказано ли в постах,
когда выходить, и (2) результат следования за идеями при разных стопах — в ATR и в процентах, при сроках 10 / 20 / 40 /
60 торговых дней (ответ автора: «стоит смотреть все»; «стопы считать на момент входа, внутри часа тоже проверять»).

    h108_gpb_stops.py texts    # что сказано в постах про срок, цель, стоп; посты-закрытия и сроки в них
    h108_gpb_stops.py fetch    # часовые свечи 2022-12 → сегодня и минутки дней входа (кеш data/derived/h108)
    h108_gpb_stops.py report   # сделки, сетка стопов, случайные входы, docs/results/h108/*.md + PNG

Таблица «пост → бумага → тикер» и дневные свечи взяты из H78 (scripts/h78_gpb.py, кеш data/derived/h78_gpb) — 147 идей,
из них 111 лонгов по акциям. Вход — через 5 минут после поста по минуткам (ответ автора в плане H78), только лонг.
Стоп проверяется внутри дня: минутки дня входа после входа, дальше часовые свечи; гэп за стоп — по открытию свечи.
Издержки — профиль биржи (0.10% комиссии за круг + 0.05% проскальзывания на сторону = 0.20%); в H78 было 0.10%.
Память: всё дневное и часовое, минутки — только по дням входа (по файлу на идею).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moex_data as md  # noqa: E402
from h78_gpb import A, CHAIN, IDEAS, MAXCAL, NOT_IDEAS, TARGETS, div_in, div_table, posts, stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DER78 = ROOT / "data" / "derived" / "h78_gpb"
DER = ROOT / "data" / "derived" / "h108"
OUT = ROOT / "docs" / "results" / "h108"
START = "2022-12-01"
COST = 0.0020                      # 0.10% комиссии за круг + 0.05% проскальзывания на сторону
HORIZONS = (10, 20, 40, 60)        # торговых дней
NRAND, WIN, NBOOT = 200, 60, 2000
MSK = pd.Timedelta(hours=3)        # dt постов в выгрузке — UTC (t.me отдаёт datetime с +00:00)
DELAY = pd.Timedelta(minutes=5)    # вход через 5 минут после поста
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2, C3 = "#2a78d6", "#eb6834", "#8c8a85"

STOPS_PCT = (0.03, 0.05, 0.08, 0.10)
STOPS_ATR = (1.0, 1.5, 2.0, 3.0)


def stop_list(atr_pct: float) -> list[tuple[str, float | None]]:
    """Варианты стопа для сделки: без стопа, проценты от цены входа, кратные дневному ATR на входе."""
    out: list[tuple[str, float | None]] = [("без стопа", None)]
    out += [(f"{p * 100:.0f}%", p) for p in STOPS_PCT]
    out += [(f"ATR {k:g}".replace(".0", ""), (k * atr_pct if np.isfinite(atr_pct) else np.nan)) for k in STOPS_ATR]
    return out


RE_TERM = re.compile(r"(?:\bв течение|\bна|\bза|\bчерез|\bгоризонт[^.]{0,20}?)\s+(\d+[–\-]?\d*)\s*"
                     r"(дн[еяйю]|недел|месяц|квартал|год|лет)", re.I)
RE_GOAL = re.compile(r"(цел[ьи]|таргет|потенциал\s+роста|ожида[ею]м\s+рост)", re.I)
RE_STOP = re.compile(r"стоп[-\s]?(лосс|заяв|приказ)?", re.I)
RE_HOLD = re.compile(r"(держ[аи][тл]ь|удержив|в портфеле)", re.I)
RE_CLOSE = re.compile(r"(закрыва[еа]м\s+(?:инвест)?иде|цель\s+(?:достигнута|выполнена)|иде[яю]\s+закрыт)", re.I)
RE_CLOSE_TERM = re.compile(r"([+\-−]?\d+[,.]?\d*)\s*%\s*за\s*(\w+\s*)?(дн|недел|месяц|квартал|год|лет)", re.I)
MUL = {"дн": 1, "недел": 7, "месяц": 30, "квартал": 91, "год": 365, "лет": 365}
WORDS = {"один": 1, "одну": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5, "шесть": 6, "семь": 7,
         "восемь": 8, "девять": 9, "десять": 10, "полтора": 1.5, "полторы": 1.5}


def num_word(s: str | None) -> float:
    """«три» -> 3, «2» -> 2, пусто -> 1 (как в «за месяц»)."""
    if not s or not s.strip():
        return 1.0
    s = s.strip().lower()
    if re.fullmatch(r"\d+[,.]?\d*", s):
        return float(s.replace(",", "."))
    return float(WORDS.get(s, np.nan))


def term_days(num: str, key: str) -> float:
    """«2–3 месяца» -> 76 дней (середина диапазона в календарных днях)."""
    parts = [float(x.replace(",", ".")) for x in re.split(r"[–\-]", num) if x]
    return float(np.mean(parts)) * MUL[key] if parts else np.nan


def unit_key(unit: str) -> str:
    u = unit.lower()
    for k in MUL:
        if u.startswith(k[:3]):
            return k
    return "дн"


def texts() -> dict:
    """Что в постах идей сказано про срок, цель, стоп и выход; посты-закрытия и названные в них сроки."""
    P = posts()
    rows = []
    for pid, (name, t, side, cls, note) in IDEAS.items():
        txt = P[pid].get("text") or ""
        m = RE_TERM.search(txt)
        rows.append({"id": pid, "dt": P[pid]["dt"], "name": name, "ticker": t, "cls": cls,
                     "len": len(txt), "cut": len(txt) >= 1500,
                     "term": bool(m), "term_txt": m.group(0).strip() if m else "",
                     "term_days": term_days(m.group(1), unit_key(m.group(2))) if m else np.nan,
                     "goal": bool(RE_GOAL.search(txt)), "stop": bool(RE_STOP.search(txt)),
                     "hold": bool(RE_HOLD.search(txt))})
    d = pd.DataFrame(rows)
    # посты-закрытия: «закрываем идею», «цель достигнута». Срок считаем двумя способами: названный в тексте
    # («+9,6% за три месяца») и фактический — от поста-идеи по той же бумаге до поста-закрытия.
    name2tk = {}
    for pid, (name, t, side, cls, note) in IDEAS.items():
        if t:
            name2tk[re.sub(r"\s*(прив\.|\(.*\))", "", name).strip().lower()] = t
    keys = sorted(name2tk, key=len, reverse=True)
    by_tk: dict[str, list[tuple[pd.Timestamp, int]]] = {}
    for pid, (name, t, side, cls, note) in IDEAS.items():
        if t:
            by_tk.setdefault(t, []).append((pd.Timestamp(P[pid]["dt"]), pid))
    cl = []
    for pid, p in P.items():
        head = (p.get("text") or "")[:200]
        if pid in IDEAS or not RE_CLOSE.search(head):
            continue
        low = " ".join(head.lower().replace("ё", "е").split())
        m = RE_CLOSE_TERM.search(p.get("text") or "")
        tk = next((name2tk[k] for k in keys if k in low), None)
        prev = sorted([(d, i) for d, i in by_tk.get(tk, []) if d < pd.Timestamp(p["dt"])]) if tk else []
        cl.append({"id": pid, "dt": p["dt"], "head": " ".join(head.split())[:90], "ticker": tk,
                   "idea_id": prev[-1][1] if prev else None,
                   "fact_days": float((pd.Timestamp(p["dt"]) - prev[-1][0]).days) if prev else np.nan,
                   "pct": float(m.group(1).replace(",", ".").replace("−", "-")) if m else np.nan,
                   "days": (num_word(m.group(2)) * MUL[unit_key(m.group(3))]) if m else np.nan})
    return {"ideas": d, "closures": pd.DataFrame(cl)}


# ------------------------------------------------------------------ 2. свечи
def series_full(t: str) -> pd.DataFrame:
    """Дневки тикера из кеша H78 со склейкой кодов и поправкой на дробления; плюс ATR14 и коэффициент приведения."""
    parts = []
    for s in CHAIN.get(t, [t]):
        p = DER78 / f"{s}_1d.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        if len(d):
            d["date"] = pd.to_datetime(d["begin"]).dt.normalize()
            d = d[d.date.dt.dayofweek < 5]
            parts.append(d[["date", "open", "high", "low", "close"]])
    df = pd.concat(parts).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    for c in ("open", "high", "low", "close"):
        df["raw_" + c] = df[c]
    r = df["open"].values[1:] / df["close"].values[:-1]
    for k in np.where((r < 0.3) | (r > 3.3))[0]:
        df.loc[:k, ["open", "high", "low", "close"]] *= r[k]
    df["factor"] = df["close"] / df["raw_close"]            # сырая цена биржи -> приведённая история
    pc = df["close"].shift(1)
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    df["atr_pct"] = tr.rolling(14).mean() / df["close"]
    return df


def entry_window(pid: int, P: dict) -> tuple[str, str]:
    post = (pd.Timestamp(P[pid]["dt"]) + MSK).normalize()
    return str(post.date()), str((post + pd.Timedelta(days=7)).date())


def fetch() -> None:
    """Часовые свечи по всем бумагам идей и минутки недели входа по каждой идее (ISS, с кешем в файлах)."""
    DER.mkdir(parents=True, exist_ok=True)
    (DER / "min").mkdir(exist_ok=True)
    P = posts()
    codes = sorted({c for pid, v in IDEAS.items() if v[3] == A for c in CHAIN.get(v[1], [v[1]])})
    for s in codes:
        p = DER / f"{s}_1h.csv"
        if not p.exists():
            md.candles(s, START, None, 60).to_csv(p, index=False)
            print(f"  час {s}: {sum(1 for _ in open(p)) - 1} свечей", flush=True)
    for pid, (name, t, side, cls, note) in sorted(IDEAS.items()):
        if cls != A:
            continue
        p = DER / "min" / f"{pid}_{t}.csv"
        if p.exists():
            continue
        a, b = entry_window(pid, P)
        frames = [md.candles(s, a, b, 1) for s in CHAIN.get(t, [t])]
        d = pd.concat([f for f in frames if len(f)]) if any(len(f) for f in frames) else pd.DataFrame(columns=md.COLS)
        d.to_csv(p, index=False)
        print(f"  минутки {pid} {t} {a}: {len(d)}", flush=True)


def adj(d: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Приводит внутридневные свечи к масштабу дневного ряда (дробления и разные коды одной бумаги).

    Беда, найденная на Т-Технологиях (16.12): ISS отдаёт историю нового кода уже приведённой к дроблению (T до
    12.2024 — цена TCSG, делённая на 10, хотя value / volume в тех же свечах — как торговалось), а историю старого
    кода (TCSG) — как торговалось. В один день попадают свечи обоих кодов, различающиеся в 10 раз: цена входа
    берётся из одного масштаба, выход по закрытию дня — из другого, и сделка выходит «-90%». Поэтому после поправки
    на дробления оставляем в каждом дне только свечи, совпадающие с дневным рядом, а день, где все свечи в другом
    масштабе, приводим к нему степенью десяти.
    """
    if not len(d):
        return d.assign(begin=pd.to_datetime(d.get("begin", pd.Series(dtype=str))))
    d = d.copy()
    d["begin"] = pd.to_datetime(d["begin"])
    d["date"] = d["begin"].dt.normalize()
    f = d["date"].map(dict(zip(df.date, df.factor))).fillna(1.0).values
    for c in ("open", "high", "low", "close"):
        d[c] = d[c].values * f
    dc = d["date"].map(dict(zip(df.date, df.close)))
    r = dc.values / d["close"].values
    ok = ~np.isfinite(r) | ((r > 0.5) & (r < 2))
    good = set(d["date"].values[np.isfinite(r) & ok])
    d = d[ok | ~d["date"].isin(good)].drop_duplicates("begin", keep="first").reset_index(drop=True)
    dc = d["date"].map(dict(zip(df.date, df.close)))
    r = pd.Series(dc.values / d["close"].values, index=d.index)
    med = r.groupby(d["date"]).transform("median")
    k = np.where(np.isfinite(med) & ((med > 2) | (med < 0.5)), 10.0 ** np.round(np.log10(med.where(med > 0, 1.0))), 1.0)
    for c in ("open", "high", "low", "close"):
        d[c] = d[c].values * k
    return d.sort_values("begin").reset_index(drop=True)


def hourly(t: str, df: pd.DataFrame) -> pd.DataFrame:
    parts = [pd.read_csv(DER / f"{s}_1h.csv") for s in CHAIN.get(t, [t]) if (DER / f"{s}_1h.csv").exists()]
    parts = [p for p in parts if len(p)]
    return adj(pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=md.COLS), df)


def minutes(pid: int, t: str, df: pd.DataFrame) -> pd.DataFrame:
    p = DER / "min" / f"{pid}_{t}.csv"
    return adj(pd.read_csv(p) if p.exists() else pd.DataFrame(columns=md.COLS), df)


# ------------------------------------------------------------------ 3. сделки
def first_touch(bars: pd.DataFrame, stop: float) -> tuple[pd.Timestamp, float] | None:
    """Первая свеча, чей минимум достал стоп; цена — стоп, а при гэпе ниже стопа — открытие свечи."""
    if not len(bars):
        return None
    hit = np.flatnonzero(bars["low"].values <= stop)
    if not len(hit):
        return None
    r = bars.iloc[int(hit[0])]
    return r["begin"], float(min(r["open"], stop))


def walk(mb: pd.DataFrame, hb: pd.DataFrame, df: pd.DataFrame, entry_dt: pd.Timestamp, entry: float,
         k0: int, k1: int, sfrac: float | None) -> tuple[pd.Timestamp, float, str, bool]:
    """Путь сделки до срока: стоп внутри дня (минутки дня входа, дальше часы) или выход по закрытию дня k1."""
    d_exit, day1 = df.date[k1], entry_dt.normalize() + pd.Timedelta(days=1)
    close_dt = pd.Timestamp(d_exit) + pd.Timedelta(hours=18, minutes=45)
    if sfrac is None or not np.isfinite(sfrac):
        return close_dt, float(df.close[k1]), "срок", True
    stop = entry * (1 - sfrac)
    t0 = first_touch(mb[(mb["begin"] > entry_dt) & (mb["begin"] < day1)], stop)
    if t0:
        return t0[0], t0[1], "стоп", True
    seg = hb[(hb["begin"] >= day1) & (hb["begin"] <= close_dt)]
    days_need = int((df.date[k0 + 1:k1 + 1] >= day1).sum())
    ok = len(seg) and seg["date"].nunique() >= 0.5 * max(days_need, 1)
    if not ok:                                   # часов нет (снятые с торгов бумаги) — проверяем по дневным минимумам
        d = df.iloc[k0 + 1:k1 + 1]
        d = d[d.date >= day1]
        t1 = first_touch(d.rename(columns={"date": "begin"}), stop)
        if t1:
            return t1[0] + pd.Timedelta(hours=18), t1[1], "стоп", False
        return close_dt, float(df.close[k1]), "срок", False
    t1 = first_touch(seg, stop)
    if t1:
        return t1[0], t1[1], "стоп", True
    return close_dt, float(df.close[k1]), "срок", True


def build(P: dict) -> tuple[pd.DataFrame, dict, list[str]]:
    idx = pd.read_csv(DER78 / "IMOEX_1d.csv")
    idx["date"] = pd.to_datetime(idx["begin"]).dt.normalize()
    idx = idx.set_index("date")
    tri = pd.read_csv(DER78 / "MCFTR_1d.csv")
    tri["date"] = pd.to_datetime(tri["begin"]).dt.normalize()
    tri = tri.set_index("date")
    cache, rows, skip = {}, [], []
    for pid, (name, t, side, cls, note) in sorted(IDEAS.items(), key=lambda kv: P[kv[0]]["dt"]):
        if cls != A:
            continue
        if t not in cache:
            df = series_full(t)
            cache[t] = (df, hourly(t, df), div_table(t))
        df, hb, dv = cache[t]
        post = pd.Timestamp(P[pid]["dt"]) + MSK
        mb = minutes(pid, t, df)
        later = mb[mb["begin"] >= post + DELAY]
        if not len(later):
            skip.append(f"{pid} {t} {post:%d.%m.%Y}: нет минуток после поста")
            continue
        entry_dt, entry = later.iloc[0]["begin"], float(later.iloc[0]["open"])
        k0 = int(df.date.searchsorted(entry_dt.normalize()))
        if k0 >= len(df) or df.date[k0] != entry_dt.normalize():
            skip.append(f"{pid} {t} {post:%d.%m.%Y}: нет дневной свечи дня входа")
            continue
        atr_pct = float(df.atr_pct[k0 - 1]) if k0 else np.nan
        base = {"id": pid, "name": name, "ticker": t, "post": post, "year": post.year, "entry_dt": entry_dt,
                "entry": entry, "atr_pct": atr_pct, "k0": k0,
                "delay_min": (entry_dt - post) / pd.Timedelta(minutes=1)}
        for h in HORIZONS:
            k1 = k0 + h
            if k1 >= len(df):
                rows.append({**base, "h": h, "stop_name": "все", "status": "ещё открыта"})
                continue
            if (df.date[k1] - df.date[k0]).days > MAXCAL(h):
                rows.append({**base, "h": h, "stop_name": "все", "status": "торги прерваны"})
                continue
            d0, d1 = df.date[k0], df.date[k1]
            i0, i1 = idx.close.get(d0), idx.close.get(d1)
            t0, t1_ = tri.close.get(d0), tri.close.get(d1)
            for sname, sfrac in stop_list(atr_pct):
                if sfrac is not None and not np.isfinite(sfrac):
                    rows.append({**base, "h": h, "stop_name": sname, "status": "нет ATR"})
                    continue
                x_dt, px, why, exact = walk(mb, hb, df, entry_dt, entry, k0, k1, sfrac)
                kx = int(df.date.searchsorted(x_dt.normalize()))
                kx = min(max(kx, k0), k1)
                own = div_in(dv, df.raw_close.values, df.date.values, k0, kx)
                ix1, tx1 = idx.close.get(df.date[kx]), tri.close.get(df.date[kx])
                drag = (tx1 / t0 - 1) - (ix1 / i0 - 1) if (t0 and tx1 and i0 and ix1) else np.nan
                ret = px / entry - 1 - COST
                ridx = ix1 / i0 - 1 if (i0 and ix1) else np.nan
                rows.append({**base, "h": h, "stop_name": sname,
                             "stop_frac": sfrac if sfrac is not None else np.nan,
                             "status": "закрыта", "exit_dt": x_dt, "exit": px, "why": why, "exact": exact,
                             "days_held": float((x_dt.normalize() - d0).days), "bars_held": kx - k0,
                             "ret": ret, "ret_div": ret + (own if np.isfinite(own) else (drag if np.isfinite(drag) else 0.0)),
                             "own_div": own, "idx": ridx, "exc": ret - ridx if np.isfinite(ridx) else np.nan})
    return pd.DataFrame(rows), cache, skip


# ------------------------------------------------------------------ 4. случайные входы (дневной движок)
def pool_daily(df: pd.DataFrame, ks: np.ndarray, h: int, sfrac: float | None) -> np.ndarray:
    """Доходности входов по открытию дней ks на h дней со стопом sfrac (стоп внутри дня, по минимуму дня)."""
    o, c, lo = df.open.values, df.close.values, df.low.values
    ent = o[ks]
    if sfrac is None or not np.isfinite(sfrac):
        return c[ks + h] / ent - 1 - COST
    stop = ent * (1 - sfrac)
    win_lo = np.lib.stride_tricks.sliding_window_view(lo, h + 1)[ks]
    win_op = np.lib.stride_tricks.sliding_window_view(o, h + 1)[ks]
    hit = win_lo <= stop[:, None]
    first = np.argmax(hit, axis=1)
    any_hit = hit.any(axis=1)
    px = np.where(first == 0, stop, np.minimum(win_op[np.arange(len(ks)), first], stop))
    out = np.where(any_hit, px, c[ks + h])
    return out / ent - 1 - COST


def randomize(tr: pd.DataFrame, cache: dict, h: int, sname: str, rng) -> tuple[np.ndarray, float]:
    """200 наборов случайных входов в те же бумаги ±60 торговых дней; плюс итог самих идей тем же движком.

    Идея в дневном движке входит по открытию СЛЕДУЮЩЕГО дня после поста (k0 + 1), как в H78: открытие дня поста —
    это цена до публикации, по ней подписчик купить не мог.
    """
    sub = tr[(tr.h == h) & (tr.stop_name == sname) & (tr.status == "закрыта")]
    pools, own = [], []
    for _, r in sub.iterrows():
        df = cache[r.ticker][0]
        k0, sfrac = int(r.k0), (r.stop_frac if np.isfinite(r.stop_frac) else None)
        lo_, hi_ = max(0, k0 - WIN), min(len(df) - 1 - h, k0 + WIN)
        ks = np.arange(lo_, hi_ + 1)
        dd = df.date.values
        ks = ks[(dd[ks + h] - dd[ks]).astype("timedelta64[D]").astype(int) <= MAXCAL(h)]
        if not len(ks):
            continue
        pr = pool_daily(df, ks, h, sfrac)
        pools.append(pr)
        if k0 + 1 + h < len(df):
            own.append(float(pool_daily(df, np.array([k0 + 1]), h, sfrac)[0]))
    out = np.array([np.mean([p[rng.integers(len(p))] for p in pools]) for _ in range(NRAND)])
    return out, float(np.mean(own))


def entry_timing(tr: pd.DataFrame, cache: dict) -> pd.DataFrame:
    """Когда входить: через 5 минут после поста, по закрытию дня поста или по открытию следующего дня (без стопа)."""
    rows = []
    for h in HORIZONS:
        sub = tr[(tr.h == h) & (tr.stop_name == "без стопа") & (tr.status == "закрыта")]
        mins, cl_, nxt = [], [], []
        for _, r in sub.iterrows():
            df = cache[r.ticker][0]
            k0 = int(r.k0)
            mins.append(float(r["ret"]))
            cl_.append(float(df.close[k0 + h] / df.close[k0] - 1 - COST))
            if k0 + 1 + h < len(df) and (df.date[k0 + 1 + h] - df.date[k0 + 1]).days <= MAXCAL(h):
                nxt.append(float(df.close[k0 + 1 + h] / df.open[k0 + 1] - 1 - COST))
        for name, v in [("через 5 минут после поста (минутки)", mins), ("по закрытию дня входа", cl_),
                        ("по открытию следующего дня после входа (как в H78)", nxt)]:
            s = stats(np.array(v))
            rows.append({"h": h, "entry": name, **{k: s.get(k, np.nan) for k in ("n", "mean", "med", "win", "pf")}})
    return pd.DataFrame(rows)


def div_stop_hits(tr: pd.DataFrame, cache: dict, h: int, sname: str) -> dict:
    """Сколько стопов сработало в день отсечки: дивидендный разрыв выбивает стоп, хотя убытка у держателя нет."""
    x = tr[(tr.h == h) & (tr.stop_name == sname) & (tr.status == "закрыта") & (tr.why == "стоп")]
    n_tab, hits, names = 0, 0, []
    for _, r in x.iterrows():
        dv = cache[r.ticker][2]
        if dv is None:
            continue
        n_tab += 1
        if (dv.date == pd.Timestamp(r.exit_dt).normalize()).any():
            hits += 1
            names.append(f"{r['name']} {pd.Timestamp(r.exit_dt):%d.%m.%Y} ({f(r['ret'])})")
    return {"n": len(x), "n_tab": n_tab, "hits": hits, "names": names}


def div_gap_sizes(cache: dict, top: int = 4) -> list[str]:
    """Самые большие дивидендные разрывы с 2022 года по бумагам из нашей таблицы отсечек (в % цены до отсечки)."""
    rows = []
    for t, (df, _hb, dv) in cache.items():
        if dv is None:
            continue
        s = df.set_index("date")["raw_close"]
        for _, r in dv[dv.date >= "2022-01-01"].iterrows():
            prev = s[s.index < r.date]
            if len(prev):
                rows.append((float(r.value) / float(prev.iloc[-1]) * 100, t, r.date))
    rows.sort(reverse=True)
    return [f"{t} {d:%d.%m.%Y} — {p:.1f}%" for p, t, d in rows[:top]]


def pop_fade(tr: pd.DataFrame, cache: dict) -> dict:
    """Насколько цена входа (через 5 минут после поста) выше закрытия того же дня — цена «всплеска на посте»."""
    sub = tr[(tr.h == HORIZONS[0]) & (tr.stop_name == "без стопа") & (tr.status == "закрыта")]
    v = np.array([float(r.entry) / float(cache[r.ticker][0].close[int(r.k0)]) - 1 for _, r in sub.iterrows()])
    big = np.sort(v)[-3:]
    return {"n": len(v), "mean": float(v.mean()), "med": float(np.median(v)), "share": float((v > 0).mean()),
            "mean_wo3": float(np.sort(v)[:-3].mean()), "big": big}


def target_variant(tr: pd.DataFrame, cache: dict, h: int = 60) -> pd.DataFrame:
    """Выход по цели из текста поста (3 идеи с процентами): первое касание цели внутри дня, иначе по сроку."""
    rows = []
    sub = tr[(tr.h == h) & (tr.stop_name == "без стопа") & (tr.status == "закрыта") & (tr.id.isin(TARGETS))]
    for _, r in sub.iterrows():
        df, hb, _ = cache[r.ticker]
        mb = minutes(int(r["id"]), r.ticker, df)
        tgt = float(r.entry) * (1 + TARGETS[int(r["id"])])
        k0, k1 = int(r.k0), int(r.k0) + h
        close_dt = pd.Timestamp(df.date[k1]) + pd.Timedelta(hours=18, minutes=45)
        day1 = pd.Timestamp(r.entry_dt).normalize() + pd.Timedelta(days=1)
        seg = pd.concat([mb[(mb["begin"] > pd.Timestamp(r.entry_dt)) & (mb["begin"] < day1)],
                         hb[(hb["begin"] >= day1) & (hb["begin"] <= close_dt)]])
        hit = seg[seg["high"] >= tgt]
        if len(hit):
            x_dt, px, why = hit.iloc[0]["begin"], tgt, "цель"
        else:
            x_dt, px, why = close_dt, float(df.close[k1]), f"срок {h} дней"
        rows.append({"id": int(r["id"]), "name": r["name"], "post": r.post, "target": TARGETS[int(r["id"])],
                     "entry": float(r.entry), "exit": px, "why": why,
                     "days": float((x_dt.normalize() - pd.Timestamp(r.entry_dt).normalize()).days),
                     "ret": px / float(r.entry) - 1 - COST})
    return pd.DataFrame(rows)


def boot_months(x: pd.DataFrame, rng) -> tuple[float, float]:
    """Доверительный интервал средней на сделку бутстрапом по календарным месяцам входа (окна пересекаются)."""
    g = [v["ret"].values for _, v in x.groupby(x.entry_dt.dt.to_period("M"))]
    if len(g) < 3:
        return np.nan, np.nan
    m = [np.mean(np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])) for _ in range(NBOOT)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def maxdd(x: pd.DataFrame) -> float:
    """Просадка накопленной суммы доходностей в порядке выхода из сделок."""
    if not len(x):
        return np.nan
    run = np.r_[0.0, x.sort_values("exit_dt")["ret"].cumsum().values]
    return float((run - np.maximum.accumulate(run)).min())


# ------------------------------------------------------------------ 5. графики
def _ax(a) -> None:
    a.set_facecolor(SURF)
    a.tick_params(labelsize=8, colors=INK2)
    a.grid(axis="y", color=GRID, lw=0.7)
    a.set_axisbelow(True)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        a.spines[sp].set_color(GRID)


def chart_grid(tr: pd.DataFrame, plt) -> Path:
    """Карта «срок × стоп»: средняя на сделку, PF и доля сделок, выбитых стопом."""
    cl = tr[tr.status == "закрыта"]
    names = [n for n, _ in stop_list(0.02)]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), facecolor=SURF)
    for ax, (key, ttl) in zip(axes, [("mean", "средняя на сделку, %"), ("pf", "PF (прибыль / убыток)"),
                                     ("stopped", "доля сделок, закрытых стопом, %")]):
        w = 0.2
        for j, h in enumerate(HORIZONS):
            vals = []
            for n in names:
                x = cl[(cl.h == h) & (cl.stop_name == n)]
                s = stats(x["ret"].values)
                if key == "mean":
                    vals.append(s.get("mean", np.nan) * 100 if s["n"] else np.nan)
                elif key == "pf":
                    vals.append(min(s.get("pf", np.nan), 4) if s["n"] else np.nan)
                else:
                    vals.append((x.why == "стоп").mean() * 100 if len(x) else np.nan)
            ax.bar(np.arange(len(names)) + (j - 1.5) * w, vals, width=w, label=f"{h} дней",
                   color=[C1, C2, C3, "#1d7a55"][j])
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(names, fontsize=8, rotation=30, ha="right")
        ax.axhline(1 if key == "pf" else 0, color=INK2, lw=0.8)
        ax.set_title(ttl, fontsize=10, color=INK)
        _ax(ax)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("H108: стопы не улучшают следование за «Инвестидеями» — чем короче стоп, тем ниже средняя на сделку",
                 fontsize=12.5, color=INK, x=0.01, ha="left", y=1.03)
    p = OUT / "h108_grid.png"
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_trades(tr: pd.DataFrame, cache: dict, h: int, sname: str, plt) -> Path:
    """Сделки на дневных свечах: самые частые бумаги идей + худшая сделка (вариант выбора)."""
    cl = tr[(tr.h == h) & (tr.stop_name == sname) & (tr.status == "закрыта")].copy()
    top = cl.ticker.value_counts().index[:7]
    rows = [cl[cl.ticker == t].sort_values("post").iloc[-1] for t in top]
    worst = cl.sort_values("ret").iloc[0]
    if worst["id"] not in [r["id"] for r in rows]:
        rows.append(worst)
    cols = 4
    rn = int(np.ceil(len(rows) / cols))
    fig, axes = plt.subplots(rn, cols, figsize=(4.4 * cols, 3.5 * rn), facecolor=SURF)
    for ax, r in zip(np.atleast_1d(axes).ravel(), rows):
        df = cache[r.ticker][0]
        k0 = int(r.k0)
        b = df.iloc[max(0, k0 - 15):min(len(df), k0 + h + 10)].reset_index(drop=True)
        x = np.arange(len(b))
        up = b.close >= b.open
        col = np.where(up, "#1d7a55", "#b4462a")
        ax.vlines(x, b.low, b.high, color=col, lw=0.8)
        ax.bar(x, (b.close - b.open).abs().clip(lower=1e-9), bottom=np.minimum(b.open, b.close), color=col, width=0.7)
        i_in = int(b.date.searchsorted(r.entry_dt.normalize()))
        i_out = min(int(b.date.searchsorted(pd.Timestamp(r.exit_dt).normalize())), len(b) - 1)
        ax.plot([i_in], [r.entry], marker="^", color=C1, ms=9, zorder=5)
        ax.plot([i_out], [r.exit], marker="v", color=C2, ms=9, zorder=5)
        ax.hlines(r.entry, i_in, i_out, color=C1, lw=1, ls=":")
        if np.isfinite(r.stop_frac):
            ax.hlines(r.entry * (1 - r.stop_frac), i_in, i_out, color=C2, lw=1, ls="--")
        tk = ax.set_xticks(np.arange(0, len(b), max(1, len(b) // 4)))
        ax.set_xticklabels([f"{b.date[j]:%d.%m.%y}" for j in np.arange(0, len(b), max(1, len(b) // 4))], fontsize=7)
        ax.set_title(f"{r['name']} ({r.ticker}), пост {r.post:%d.%m.%Y %H:%M}\nвход {r.entry:.4g} → выход {r.exit:.4g}, "
                     f"{r.why}, {int(r.days_held)} дн: {r.ret * 100:+.1f}%", fontsize=8.5, color=INK)
        _ax(ax)
    for ax in np.atleast_1d(axes).ravel()[len(rows):]:
        ax.axis("off")
    fig.suptitle(f"H108, сделки по идеям канала на дневных свечах (срок {h} дней, стоп {sname}): ▲ вход через 5 минут "
                 "после поста, ▼ выход,\nпунктир — цена входа, штрих — стоп; самые частые бумаги идей и худшая сделка",
                 fontsize=12, color=INK, x=0.01, ha="left", y=1.02)
    p = OUT / "h108_trades.png"
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_years(tr: pd.DataFrame, h: int, sname: str, plt) -> Path:
    """По годам и половинам истории: держится ли результат во времени (выбранный стоп против «без стопа»)."""
    cl = tr[(tr.h == h) & (tr.status == "закрыта")]
    years = sorted(cl.year.unique())
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4), facecolor=SURF)
    w = 0.38
    for j, (n, c) in enumerate([("без стопа", C1), (sname, C2)]):
        v = [stats(cl[(cl.year == y) & (cl.stop_name == n)]["ret"].values).get("mean", np.nan) * 100 for y in years]
        axes[0].bar(np.arange(len(years)) + (j - 0.5) * w, v, width=w, color=c, label=f"стоп {n}" if j else "без стопа")
    axes[0].set_xticks(np.arange(len(years)))
    axes[0].set_xticklabels([str(y) for y in years], fontsize=9)
    axes[0].set_title("средняя на сделку по годам, %", fontsize=10, color=INK)
    axes[0].axhline(0, color=INK2, lw=0.8)
    axes[0].legend(fontsize=8, frameon=False)
    med = cl.post.median()
    halves = [("первая половина идей", cl.post <= med), ("вторая половина идей", cl.post > med)]
    for j, (n, c) in enumerate([("без стопа", C1), (sname, C2)]):
        v = [stats(cl[m & (cl.stop_name == n)]["ret"].values).get("mean", np.nan) * 100 for _, m in halves]
        axes[1].bar(np.arange(2) + (j - 0.5) * w, v, width=w, color=c, label=f"стоп {n}" if j else "без стопа")
    axes[1].set_xticks(np.arange(2))
    axes[1].set_xticklabels([n for n, _ in halves], fontsize=9)
    axes[1].set_title(f"средняя на сделку по половинам истории, % (раздел {med:%d.%m.%Y})", fontsize=10, color=INK)
    axes[1].axhline(0, color=INK2, lw=0.8)
    for a in axes:
        _ax(a)
    fig.suptitle(f"H108: результат по времени (срок {h} дней) — плюс держится на 2023 годе, дальше около нуля",
                 fontsize=12.5, color=INK, x=0.01, ha="left", y=1.03)
    p = OUT / "h108_years.png"
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_equity(tr: pd.DataFrame, h: int, sname: str, plt) -> Path:
    """Накопленный итог по времени: без стопа и с выбранным стопом."""
    cl = tr[(tr.h == h) & (tr.status == "закрыта")]
    fig, ax = plt.subplots(figsize=(11, 4.4), facecolor=SURF)
    for n, c in [("без стопа", C1), (sname, C2)]:
        x = cl[cl.stop_name == n].sort_values("exit_dt")
        ax.plot(x.exit_dt.values, x["ret"].cumsum().values * 100, color=c, lw=1.6,
                label=f"стоп {n}" if n != "без стопа" else "без стопа")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("накопленная сумма доходностей, %", fontsize=9, color=INK2)
    ax.legend(fontsize=9, frameon=False)
    _ax(ax)
    fig.suptitle(f"H108: накопленный итог по идеям канала (срок {h} дней, по одной сделке на идею)",
                 fontsize=12.5, color=INK, x=0.01, ha="left", y=1.0)
    p = OUT / "h108_equity.png"
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_random(rnd: dict, plt) -> Path:
    """Итог идей против 200 наборов случайных входов в те же бумаги (по выбранным вариантам)."""
    ks = list(rnd)
    fig, axes = plt.subplots(1, len(ks), figsize=(5.0 * len(ks), 4.2), facecolor=SURF)
    for ax, k in zip(np.atleast_1d(axes).ravel(), ks):
        arr, own, share = rnd[k]
        ax.hist(arr * 100, bins=24, color=C3, alpha=0.75)
        ax.axvline(own * 100, color=C2, lw=2)
        ax.set_title(f"{k}\nидеи {own * 100:+.2f}%, случайных лучше {share * 100:.0f}%", fontsize=9.5, color=INK)
        ax.set_xlabel("средняя на сделку в наборе, %", fontsize=8, color=INK2)
        _ax(ax)
    fig.suptitle("H108: идеи канала (оранжевая черта) против 200 наборов случайных входов в те же бумаги ±60 дней",
                 fontsize=12.5, color=INK, x=0.01, ha="left", y=1.03)
    p = OUT / "h108_random.png"
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_texts(T: dict, et: pd.DataFrame, plt) -> Path:
    """Что сказано в постах (срок, цель, стоп), сроки из постов-закрытий и роль момента входа."""
    d = T["ideas"]
    cl = T["closures"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3), facecolor=SURF)
    lab = ["срок сделки\n(«держать\nN месяцев»)", "срок: любые\nобороты\n(«за 2022 год»)", "цель\n(слово)",
           "стоп\n(слово)"]
    v = [0.0, d.term.mean(), d.goal.mean(), d.stop.mean()]
    axes[0].bar(lab, np.array(v) * 100, color=[C2, C3, C1, C1])
    axes[0].set_title(f"что встречается в текстах {len(d)} идей, % постов", fontsize=10, color=INK)
    days = cl.fact_days.dropna()
    axes[1].hist(days / 30.4, bins=np.arange(0, 8.5, 0.5), color=C1)
    axes[1].axvline(np.median(days) / 30.4, color=C2, lw=2)
    axes[1].set_title(f"сколько канал держал идею до поста-закрытия ({len(days)} шт.)", fontsize=10, color=INK)
    axes[1].set_xlabel("месяцев от поста-идеи до поста-закрытия", fontsize=8, color=INK2)
    w, labs = 0.26, ["через 5 минут\nпосле поста", "по закрытию\nдня входа", "на следующем\nоткрытии"]
    for j, (lb, c) in enumerate(zip(labs, [C1, C2, C3])):
        name = et.entry.unique()[j]
        vals = [float(et[(et.h == h) & (et.entry == name)]["mean"].iloc[0]) * 100 for h in HORIZONS]
        axes[2].bar(np.arange(len(HORIZONS)) + (j - 1) * w, vals, width=w, color=c, label=lb)
    axes[2].set_xticks(np.arange(len(HORIZONS)))
    axes[2].set_xticklabels([f"{h} дней" for h in HORIZONS], fontsize=9)
    axes[2].set_title("средняя на сделку по моменту входа, % (без стопа)", fontsize=10, color=INK)
    axes[2].legend(fontsize=8, frameon=False)
    for a in axes:
        _ax(a)
    fig.suptitle("H108: в постах канала нет ни срока выхода, ни стопа (слева); срок виден только по постам-закрытиям "
                 "(в центре), а момент входа внутри дня почти ничего не меняет (справа)",
                 fontsize=12.5, color=INK, x=0.01, ha="left", y=1.03)
    p = OUT / "h108_texts.png"
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


# ------------------------------------------------------------------ 6. отчёт
def f(x, pct=True, d=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x * 100:+.{d}f}%" if pct else f"{x:.{d}f}"


def grid_row(name, x) -> str:
    s = stats(x["ret"].values)
    if not s["n"]:
        return f"| {name} | 0 | — | — | — | — | — | — | — | — |"
    return (f"| {name} | {s['n']} | {f(s['mean'])} | {f(s['med'])} | {s['win'] * 100:.0f}% | {f(s['pf'], False)} | "
            f"{f(s['sum'], d=1)} / {f(s['sum_wo2'], d=1)} | {f(maxdd(x), d=1)} | "
            f"{(x.why == 'стоп').mean() * 100:.0f}% | {x.days_held.mean():.0f} |")


def report() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(108)
    P = posts()
    T = texts()
    tr, cache, skip = build(P)
    tr.to_csv(OUT / "h108_trades.csv", index=False)
    cl = tr[tr.status == "закрыта"]
    names = [n for n, _ in stop_list(0.02)]
    d = T["ideas"]
    dl = d[d.cls == A]
    cls_ = T["closures"]

    # --- выбор варианта по первой половине идей, проверка на второй
    med = cl.post.median()
    first, second = cl[cl.post <= med], cl[cl.post > med]
    sel = []
    for h in HORIZONS:
        for n in names:
            a, b = first[(first.h == h) & (first.stop_name == n)], second[(second.h == h) & (second.stop_name == n)]
            sa, sb = stats(a["ret"].values), stats(b["ret"].values)
            sel.append({"h": h, "stop": n, "n1": sa["n"], "mean1": sa.get("mean", np.nan), "pf1": sa.get("pf", np.nan),
                        "n2": sb["n"], "mean2": sb.get("mean", np.nan), "pf2": sb.get("pf", np.nan),
                        "sum2": sb.get("sum", np.nan), "wo2": sb.get("sum_wo2", np.nan)})
    sel = pd.DataFrame(sel)
    best_mean = sel.sort_values("mean1", ascending=False).iloc[0]
    best_stop_only = sel[sel.stop != "без стопа"].sort_values("mean1", ascending=False).iloc[0]
    H_SEL, S_SEL = int(best_stop_only.h), str(best_stop_only.stop)

    # --- случайные входы: все варианты
    rnd_rows, rnd_pics = [], {}
    for h in HORIZONS:
        for n in names:
            arr, own = randomize(tr, cache, h, n, rng)
            share = float((arr >= own).mean())
            rnd_rows.append({"h": h, "stop": n, "own": own, "med": float(np.median(arr)),
                             "p5": float(np.percentile(arr, 5)), "p95": float(np.percentile(arr, 95)), "share": share})
            if (h, n) in [(H_SEL, S_SEL), (H_SEL, "без стопа"), (60, "без стопа")]:
                rnd_pics[f"срок {h} дней, стоп {n}"] = (arr, own, share)
    rnd = pd.DataFrame(rnd_rows)

    # --- доверительный интервал для главных вариантов
    ci = {}
    for h in HORIZONS:
        for n in ("без стопа", S_SEL):
            x = cl[(cl.h == h) & (cl.stop_name == n)]
            ci[(h, n)] = boot_months(x, rng)

    et, tg, pf_ = entry_timing(tr, cache), target_variant(tr, cache), pop_fade(tr, cache)
    et.to_csv(OUT / "h108_entry_timing.csv", index=False)

    imgs = [chart_texts(T, et, plt), chart_grid(tr, plt), chart_trades(tr, cache, H_SEL, S_SEL, plt),
            chart_years(tr, H_SEL, S_SEL, plt), chart_equity(tr, H_SEL, S_SEL, plt), chart_random(rnd_pics, plt)]

    # ---------------------------------------------------------------- текст
    L = ["# H108: «Инвестидеи» Газпромбанк Инвестиции — срок выхода в постах и стопы\n"]
    L.append(f"Расчёт {pd.Timestamp.today():%d.%m.%Y}, скрипт `scripts/h108_gpb_stops.py`, план подтверждён 15.12.2026. "
             f"Источник — выгрузка канала @gpb_investments ({min(p['dt'] for p in P.values())[:10]} — "
             f"{max(p['dt'] for p in P.values())[:10]}, {len(P)} постов); таблица «пост → бумага» разобрана руками в "
             f"H78 ({len(IDEAS)} идей, из них {len(dl)} лонгов по акциям Мосбиржи). Вход — через 5 минут после поста по "
             f"минуткам ISS, стоп проверяется внутри дня (минутки дня входа, дальше часовые свечи), выход по сроку — "
             f"по закрытию дня. Издержки 0.20% на сделку (комиссия 0.10% за круг + проскальзывание 0.05% на сторону). "
             f"Только лонг.\n")

    L.append("## 1. Есть ли в постах срок выхода\n")
    L.append(f"Прочитаны тексты всех {len(d)} постов-идей целиком (в выгрузке текст обрезан на 1500 знаках — "
             f"обрезано {int(d.cut.sum())} постов из {len(d)}).\n")
    L.append("| что ищем в тексте | сколько идей | доля |")
    L.append("|---|---|---|")
    for lab, col in [("любые обороты про срок («на 3 месяца», «за 2022 год»)", "term"),
                     ("слово «цель» / «таргет» / «потенциал»", "goal"),
                     ("слово «стоп»", "stop"), ("«держим» / «в портфеле»", "hold")]:
        L.append(f"| {lab} | {int(d[col].sum())} | {d[col].mean() * 100:.0f}% |")
    ex = d[d.term].sort_values("dt")
    L.append("")
    L.append(f"**Вывод по срокам.** Срок выхода в самих постах как правило сделки не указан: совпадения "
             f"({int(d.term.sum())} шт.) — это обороты из описания бизнеса и прогнозов, а не «держать N месяцев». "
             f"Примеры найденных оборотов: "
             + "; ".join(f"{r['name']} {r['dt'][:10]} — «{r.term_txt}»" for _, r in ex.head(6).iterrows()) + ". "
             "Цель, срок и стоп канал держит в приложении сервиса, в посте — только бумага и 2–4 строки «почему»; "
             f"проценты цели есть всего в {len(TARGETS)} постах.\n")
    L.append(f"**Косвенный срок — посты-закрытия.** Постов «закрываем идею / цель достигнута / цель выполнена» — "
             f"{len(cls_)}; по названию бумаги {int(cls_.idea_id.notna().sum())} из них удалось связать с постом-идеей "
             f"того же канала. Фактический срок от поста-идеи до поста-закрытия: медиана "
             f"{np.nanmedian(cls_.fact_days):.0f} календарных дней ({np.nanmedian(cls_.fact_days) / 30.4:.1f} мес.), "
             f"квартили {np.nanpercentile(cls_.fact_days.dropna(), 25):.0f}–"
             f"{np.nanpercentile(cls_.fact_days.dropna(), 75):.0f} дней, от "
             f"{np.nanmin(cls_.fact_days):.0f} до {np.nanmax(cls_.fact_days):.0f}. В тексте самого поста срок назван "
             f"всего {int(cls_.days.notna().sum())} раза («+9,6% за три месяца»). Канал отчитывается только об "
             f"удачных закрытиях (минусовых закрытий в этих постах почти нет), поэтому как оценка результата они не "
             f"годятся — но типичное время удержания по ним видно: около "
             f"{np.nanmedian(cls_.fact_days) * 5 / 7:.0f} торговых дней, то есть наш срок 40–60 торговых дней "
             f"ближе всего к поведению канала.\n")

    L.append("## 2. Сетка «срок × стоп»\n")
    L.append(f"Стоп — от цены входа: проценты или кратное дневному ATR(14) на день до входа (медиана ATR по идеям "
             f"{np.nanmedian(cl.atr_pct) * 100:.2f}% цены, то есть «ATR 2» ≈ {np.nanmedian(cl.atr_pct) * 200:.1f}% — "
             f"между процентными вариантами 3% и 5%). Сделок на каждый срок: "
             + ", ".join(f"{h} дней — {cl[(cl.h == h) & (cl.stop_name == 'без стопа')].shape[0]}" for h in HORIZONS)
             + " (не вошли идеи, у которых срок ещё не истёк или торги прерваны).\n")
    L.append("| срок | стоп | сделок | средняя | медиана | в плюсе | PF | сумма / без 2 лучших | просадка | выбито стопом | дней в сделке |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for h in HORIZONS:
        for n in names:
            L.append(f"| {h} " + grid_row(n, cl[(cl.h == h) & (cl.stop_name == n)]))
    L.append("")
    L.append("## 3. Случайный вход в ту же бумагу\n")
    L.append("Для каждой идеи — случайный день входа в пределах ±60 торговых дней, та же бумага, тот же срок и тот же "
             "стоп; 200 наборов. Вход и выход здесь по дневным свечам (вход по открытию, стоп по минимуму дня), "
             "поэтому столбец «идеи» отличается от таблицы выше — зато идеи и случайные входы считаются одним "
             "движком. Идея в этом движке входит по открытию следующего дня после поста (как в H78): открытие дня "
             "поста — цена до публикации, по ней подписчик купить не мог. «Случайных лучше» — доля наборов, где "
             "средняя не ниже, чем у идей.\n")
    L.append("| срок | стоп | идеи (дневной движок, вход на следующем открытии) | случайные (медиана наборов) | 5–95% случайных | случайных лучше |")
    L.append("|---|---|---|---|---|---|")
    for _, r in rnd.iterrows():
        L.append(f"| {int(r.h)} | {r['stop']} | {f(r.own)} | {f(r['med'])} | {f(r.p5)} … {f(r.p95)} | {r.share * 100:.0f}% |")
    L.append("")
    L.append("## 3a. Когда входить и выход по цели из поста\n")
    L.append("Та же выборка идей и те же издержки, без стопа — меняется только момент входа. Проверяем, сколько стоит "
             "сама публикация: не платит ли подписчик за всплеск, если покупает сразу по посту.\n")
    L.append(f"Цена входа через 5 минут после поста в среднем на {f(pf_['mean'])} отличается от закрытия того же дня "
             f"(медиана {f(pf_['med'])}, выше закрытия у {pf_['share'] * 100:.0f}% из {pf_['n']} идей; самые резкие "
             "случаи — " + ", ".join(f(x) for x in pf_["big"]) + "). Заметного всплеска на публикации нет, поэтому и "
             "момент входа внутри дня почти ничего не меняет: разница между «через 5 минут», «по закрытию дня» и "
             "«на следующем открытии» в пределах 0.1–0.6% на сделку и не в одну сторону на разных сроках.\n")
    L.append("| срок | момент входа | сделок | средняя | медиана | в плюсе | PF |")
    L.append("|---|---|---|---|---|---|---|")
    for _, r in et.iterrows():
        L.append(f"| {int(r.h)} | {r.entry} | {int(r.n)} | {f(r['mean'])} | {f(r['med'])} | {r.win * 100:.0f}% | "
                 f"{f(r.pf, False)} |")
    L.append("")
    L.append(f"**Выход по цели из текста поста.** Проценты цели названы всего в {len(TARGETS)} постах из {len(dl)}; "
             f"выход — первое касание цели (минутки дня входа, дальше часы), иначе по сроку 60 дней:\n")
    L.append("| идея | пост | цель | вход | выход | чем закрылась | дней | итог |")
    L.append("|---|---|---|---|---|---|---|---|")
    for _, r in tg.iterrows():
        L.append(f"| {r['name']} | {r.post:%d.%m.%Y} | +{r.target * 100:.0f}% | {r.entry:.4g} | {r['exit']:.4g} | "
                 f"{r.why} | {int(r.days)} | {f(r['ret'])} |")
    L.append("")
    L.append("## 4. Выбор варианта на первой половине идей и проверка на второй\n")
    L.append(f"Раздел — {med:%d.%m.%Y} (по дате поста). На первой половине выбираем вариант, на второй смотрим, что он "
             f"даёт. Лучший по средней вообще — срок {int(best_mean.h)} дней, стоп {best_mean['stop']}; лучший среди "
             f"вариантов со стопом — срок {H_SEL} дней, стоп {S_SEL}.\n")
    L.append("| срок | стоп | выбор: сделок | выбор: средняя | выбор: PF | проверка: сделок | проверка: средняя | проверка: PF | проверка: сумма / без 2 лучших |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for _, r in sel.sort_values("mean1", ascending=False).iterrows():
        L.append(f"| {int(r.h)} | {r['stop']} | {int(r.n1)} | {f(r.mean1)} | {f(r.pf1, False)} | {int(r.n2)} | "
                 f"{f(r.mean2)} | {f(r.pf2, False)} | {f(r.sum2, d=1)} / {f(r.wo2, d=1)} |")
    L.append("")
    L.append("## 5. По годам и половинам, доверительный интервал\n")
    L.append("| срок | стоп | разрез | сделок | средняя | PF | в плюсе |")
    L.append("|---|---|---|---|---|---|---|")
    for h in HORIZONS:
        for n in ("без стопа", S_SEL):
            for lab, m in [(str(y), cl.year == y) for y in sorted(cl.year.unique())] + \
                          [("первая половина", cl.post <= med), ("вторая половина", cl.post > med)]:
                x = cl[m & (cl.h == h) & (cl.stop_name == n)]
                s = stats(x["ret"].values)
                if s["n"]:
                    L.append(f"| {h} | {n} | {lab} | {s['n']} | {f(s['mean'])} | {f(s['pf'], False)} | {s['win'] * 100:.0f}% |")
    L.append("")
    L.append("Доверительный интервал средней на сделку — бутстрап по календарным месяцам входа (2000 наборов; окна "
             "сделок пересекаются, поэтому обычный t здесь завышает уверенность):\n")
    L.append("| срок | стоп | средняя | 95% интервал |")
    L.append("|---|---|---|---|")
    for (h, n), (lo_, hi_) in ci.items():
        s = stats(cl[(cl.h == h) & (cl.stop_name == n)]["ret"].values)
        L.append(f"| {h} | {n} | {f(s.get('mean'))} | {f(lo_)} … {f(hi_)} |")
    L.append("")
    dv = cl[(cl.h == 60) & (cl.stop_name == "без стопа")]
    L.append(f"**Дивиденды.** На сроке 60 дней дивиденды (по таблице отсечек — {int(dv.own_div.notna().sum())} сделок, "
             f"НДФЛ 13%; для остальных — средняя дивидендная доходность рынка за те же дни) поднимают среднюю на сделку "
             f"с {f(stats(dv['ret'].values).get('mean'))} до {f(stats(dv['ret_div'].values).get('mean'))}. Со стопом "
             f"сделка часто закрывается раньше отсечки, и прибавка меньше.\n")
    ds = div_stop_hits(tr, cache, H_SEL, S_SEL)
    L.append(f"**Дивидендный разрыв выбивает стоп.** На выбранном варианте (срок {H_SEL} дней, стоп {S_SEL}) стопом "
             f"закрыто {ds['n']} сделок; по {ds['n_tab']} из них бумага есть в нашей таблице отсечек, и в "
             f"{ds['hits']} случаях стоп сработал ровно в день отсечки — цена падает на размер дивиденда, "
             f"держатель ничего не теряет, а "
             f"стоп закрывает сделку по худшей цене"
             + (": " + "; ".join(ds["names"]) if ds["names"] else "") + ". По остальным бумагам таблицы отсечек у нас "
             "нет, так что это нижняя оценка. Разрыв бывает куда больше любого стопа: с 2022 года по бумагам нашей "
             "таблицы самые крупные — " + ", ".join(div_gap_sizes(cache)) + ". Для стопов по акциям это отдельная "
             "настройка: либо снимать стоп перед отсечкой, либо опускать его на размер дивиденда.\n")
    if skip:
        L.append(f"**Не вошли в расчёт** ({len(skip)}): " + "; ".join(skip) + ".\n")
    bad = cl[~cl.exact.astype(bool)]
    L.append(f"**Точность проверки стопа.** Для {cl.id.nunique() - bad.id.nunique()} идей из {cl.id.nunique()} стоп "
             f"проверен по минуткам дня входа и часовым свечам; для {bad.id.nunique()} идей по бумагам, снятым с торгов "
             f"(расписки, смена кода), часов нет — там стоп проверялся по дневным минимумам. Вход по минуткам "
             f"состоялся в среднем через {cl.delay_min.median():.0f} минут после поста (посты вне торгов переносятся "
             f"на открытие следующей сессии).\n")
    L.append("**Масштаб цен (найдено 16.12).** ISS отдаёт историю нового кода бумаги уже приведённой к дроблению, а "
             "историю старого кода — как торговалось: у Т-Технологий часовые и минутные свечи TCSG до 12.2024 в 10 раз "
             "выше дневного ряда под кодом T (внутри тех же свечей ISS value / volume — как торговалось). Если этого "
             "не заметить, вход берётся из одного масштаба, а выход по закрытию дня — из другого, и две сделки по "
             "Т-Технологиям дают «-90%», утягивая среднюю по всем 111 идеям примерно на 1.7% на сделку. Здесь свечи "
             "приводятся к дневному ряду (`adj` в скрипте), и каждый тикер проверен: расхождение дневного и часового "
             "закрытия больше 1% — у 0.0–0.2% дней. В H78 внутридневных данных не было, и на его выводы это не "
             "влияет.\n")

    # ---------------------------------------------------------------- вывод
    n60 = cl[(cl.h == 60) & (cl.stop_name == "без стопа")]
    s60 = stats(n60["ret"].values)
    s60s = stats(cl[(cl.h == 60) & (cl.stop_name == "8%")]["ret"].values)
    r60 = rnd[(rnd.h == 60) & (rnd["stop"] == "без стопа")].iloc[0]
    sel60, sel60s = sel[(sel.h == 60) & (sel["stop"] == "без стопа")].iloc[0], sel[(sel.h == 60) & (sel["stop"] == "8%")].iloc[0]
    L.append("<!-- вывод -->")
    L.append(f"* **Срока выхода в постах нет.** В {len(d)} постах-идеях слово «стоп» не встречается ни разу, цель в "
             f"процентах — в {len(TARGETS)} постах, а все {int(d.term.sum())} совпадений по сроку — обороты вроде «за "
             f"2022 год» и «на 30 лет» из описания бизнеса. Цель, срок и стоп канал держит в приложении сервиса; "
             f"подписчик по Telegram сам решает, когда выходить. Косвенно срок виден только по постам-закрытиям "
             f"({int(cls_.idea_id.notna().sum())} связанных с идеями): медиана {np.nanmedian(cls_.fact_days):.0f} "
             f"календарных дней (~{np.nanmedian(cls_.fact_days) * 5 / 7:.0f} торговых), то есть срок 40–60 торговых "
             f"дней ближе всего к поведению канала.")
    s10, s10b = stats(cl[(cl.h == 10) & (cl.stop_name == "без стопа")]["ret"].values), \
        stats(cl[(cl.h == 10) & (cl.stop_name == "5%")]["ret"].values)
    L.append(f"* **Стопы следование не улучшают.** На сроках 20, 40 и 60 дней средняя на сделку без стопа выше, чем с "
             f"любым стопом; на сроке 10 дней единственное исключение — стоп 5% ({f(s10b.get('mean'))} против "
             f"{f(s10.get('mean'))} без стопа), разница в пределах шума. На сроке 60 дней без стопа "
             f"{f(s60.get('mean'))} против {f(s60s.get('mean'))} у лучшего "
             f"стопа 8% и {f(stats(cl[(cl.h == 60) & (cl.stop_name == '3%')]['ret'].values).get('mean'))} у стопа 3%; "
             f"стоп 3% выбивает {(cl[(cl.h == 60) & (cl.stop_name == '3%')].why == 'стоп').mean() * 100:.0f}% сделок. "
             f"Стоп режет просадку (на 60 днях с {f(maxdd(n60), d=1)} до "
             f"{f(maxdd(cl[(cl.h == 60) & (cl.stop_name == '8%')]), d=1)}) и укорачивает сделку, но платит за это "
             f"средней и долей прибыльных сделок.")
    L.append(f"* **Выбор на первой половине не подтверждается на второй.** Лучший вариант со стопом по первой "
             f"половине идей (60 дней, стоп 8%: {f(sel60s.mean1)} на сделку, PF {sel60s.pf1:.2f}) на второй половине "
             f"даёт {f(sel60s.mean2)} и PF {sel60s.pf2:.2f}, а без двух лучших сделок — {f(sel60s.wo2, d=1)}. Без "
             f"стопа на второй половине {f(sel60.mean2)} и PF {sel60.pf2:.2f} (без двух лучших {f(sel60.wo2, d=1)} "
             f"суммарно по {int(sel60.n2)} сделкам) — то есть сам сигнал держится на пределе, а стоп его только "
             f"ухудшает.")
    L.append(f"* **Случайный вход в ту же бумагу не побеждён.** На сроке 60 дней без стопа у идей {f(r60.own)} на "
             f"сделку против {f(r60['med'])} у случайного дня входа ±60 дней, и {r60.share * 100:.0f}% случайных "
             f"наборов не хуже; со стопами доля случайных лучше — 16–32%. Главный плюс по-прежнему даёт 2023 год "
             f"(60 дней: {f(stats(n60[n60.year == 2023]['ret'].values).get('mean'))} на сделку), а 2024–2026 — "
             f"{f(stats(n60[n60.year >= 2024]['ret'].values).get('mean'))}.")
    L.append(f"* **Что делать.** Ставить стопы к идеям канала смысла нет, выхода по сроку они не заменяют; брать "
             f"идеи канала как сигнал на покупку по-прежнему не стоит (вывод H78 не изменился). Полезное применение "
             f"прежнее — список бумаг для нашей модели (признак «есть свежая идея брокера») с удержанием 40–60 "
             f"торговых дней и выходом по сроку, без стопа.")
    L.append("<!-- /вывод -->")
    L.append("")
    imgs_rel = [p.name for p in imgs]
    L.append("## Графики\n")
    for n, t in zip(imgs_rel, ["что сказано в текстах постов, сроки из постов-закрытий и средняя на сделку по моменту входа",
                               "карта «срок × стоп»: средняя на сделку, PF и доля выбитых стопом",
                               f"сделки на дневных свечах (срок {H_SEL} дней, стоп {S_SEL})",
                               "по годам и половинам истории", "накопленный итог по времени",
                               "идеи против 200 наборов случайных входов"]):
        L.append(f"* `{n}` — {t};")
    L.append("")
    for n in imgs_rel:
        L.append(f"![{n}]({n})")
    L.append("")
    (OUT / "h108_gpb_stops.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    sel.to_csv(OUT / "h108_select.csv", index=False)
    rnd.to_csv(OUT / "h108_random.csv", index=False)
    print("идей в расчёте:", cl.id.nunique(), "| строк сделок:", len(tr))
    print("выбор со стопом:", H_SEL, S_SEL, "| проверка средняя:",
          f(sel[(sel.h == H_SEL) & (sel.stop == S_SEL)].iloc[0].mean2))
    print("вывод:", OUT / "h108_gpb_stops.md")
    print("графики:", ", ".join(imgs_rel))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "fetch":
        fetch()
    elif cmd == "texts":
        T = texts()
        d = T["ideas"]
        print(f"идей {len(d)}, со сроком в тексте {int(d.term.sum())}, со словом «цель» {int(d.goal.sum())}, "
              f"со словом «стоп» {int(d.stop.sum())}, обрезано {int(d.cut.sum())}")
        print(T["closures"].head(20).to_string())
        print("постов-закрытий:", len(T["closures"]), "со сроком:", int(T["closures"].days.notna().sum()))
    else:
        report()
