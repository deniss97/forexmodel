"""H94.2 «Следование за резким изменением цены» (итерация 2 гипотезы H94 Тимура; план подтверждён 26.11).

Уточнение автора: сузить рамки. Смотреть ЛУКОЙЛ, случаи хода больше 2%; разобрать первые 5–10 минут хода — были ли
они «отличительно резкими, каких не бывает в другие периоды»; проверить правило «после 5 / 10 минут резкого хода
входить в сторону пробоя» (вход по цене начала 6-й и 11-й минуты), перебрать стопы — есть гипотеза, что после рывка
можно заходить с коротким стопом. Период выбора 2021–2023, проверка 2024–2026 (ответ на вопрос 2). Направления оба,
лонг отдельно (вопрос 3). Замечание к плану: попробовать плечи вплоть до 100 — считается в отчёте.

Правило (всё считается только по минутам, которые к моменту входа уже закрылись):
  * рывок — ход цены за окно 5 или 10 минут не меньше порога: 0.2 / 0.35 / 0.5 дневного ATR либо 0.5% / 1% / 2%;
  * окно не задевает прошлый день, и минута рывка — не в первые 30 минут дня (открытие сессии считается отдельно,
    как в первой итерации); следующий рывок в ту же сторону — не раньше чем через 60 минут;
  * вход — открытие следующей минуты (цена начала 6-й минуты для окна 5 и 11-й для окна 10);
  * стоп: нет · 0.1 / 0.25 / 0.5 / 1 дневной ATR от входа · за начало рывка (цена, с которой начался ход);
  * выход: через 30 минут · через 60 минут · закрытие дня · откат на половину рывка от максимума хода ·
    цель в два стопа; если в одну минуту задеты и стоп, и цель — считаем, что первым сработал стоп, гэп хуже стопа
    исполняется по открытию минуты;
  * в таблице сделок хранится ход без издержек (gross); издержки вычитает отчёт — 0.04% за круг (тариф биржи, как у
    S42 на акциях) и 0.10% с запасом на проскальзывание.

    python scripts/h94_2_follow.py --shape         # форма крупных ходов ЛУКОЙЛа (первые 5 и 10 минут) → shape_LKOH
    python scripts/h94_2_follow.py --tk LKOH       # сделки одной бумаги → data/derived/h94_2/<бумага>.parquet
    python scripts/h94_2_follow.py --rnd LKOH --win 5 --thr "0.35 ATR"   # скептик: случайные входы
    python scripts/h94_2_follow.py                 # все бумаги подряд
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
import h96_crash_buy as H96  # noqa: E402  (минутки с поправкой на дивиденды и дневной ATR — те же, что в H96)

DER = ROOT / "data" / "derived" / "h94_2"
OUT = ROOT / "docs" / "results" / "h94_2"
TICKERS = list(H96.SRC)                      # SBER GAZP LKOH ROSN MOEX GOLD SILV
MAIN = "LKOH"                                # бумага автора
WINS = (5, 10)
THRS = (("0.2 ATR", "atr", 0.2), ("0.35 ATR", "atr", 0.35), ("0.5 ATR", "atr", 0.5),
        ("0.5%", "pct", 0.5), ("1%", "pct", 1.0), ("2%", "pct", 2.0))
COOL = 60                                    # следующий рывок в ту же сторону — не раньше, минуты
OPEN_SKIP = 30                               # минут от начала дня: открытие сессии не наш случай
STOPS = ("нет", "0.1 ATR", "0.25 ATR", "0.5 ATR", "1 ATR", "за начало рывка")
STOP_ATR = {"0.1 ATR": 0.1, "0.25 ATR": 0.25, "0.5 ATR": 0.5, "1 ATR": 1.0}
EXITS = ("30 минут", "60 минут", "закрытие дня", "откат 50%", "цель 2 стопа")
COST = 0.04                                  # % за круг (биржа); отчёт считает и 0.10
BIG = 2.0                                    # «крупный ход» для разбора формы, %


# ---------------------------------------------------------------- рывки

def rushes(d: pd.DataFrame, ad: np.ndarray, opening: bool = False) -> list[dict]:
    """Минуты, когда ход за окно достиг порога. opening=True — наоборот, только открытие сессии (для справки)."""
    tn = d["time"].to_numpy()
    c = d["close"].to_numpy()
    day = d["time"].dt.normalize().to_numpy()
    first = pd.Series(np.arange(len(d))).groupby(day).transform("min").to_numpy()
    out = []
    for win in WINS:
        pos = np.searchsorted(tn, tn - np.timedelta64(win, "m"), side="right") - 1
        ok = pos >= 0
        pos = np.clip(pos, 0, None)
        same_day = day[pos] == day
        late = (tn - tn[first]) >= np.timedelta64(OPEN_SKIP, "m")
        good = ok & ((same_day & late) if not opening else (~same_day | ~late))
        p0 = c[pos]
        with np.errstate(divide="ignore", invalid="ignore"):
            r_atr = np.where(ad > 0, (c - p0) / ad, np.nan)
            r_pct = (c / p0 - 1) * 100
        for name, kind, thr in THRS:
            v = r_atr if kind == "atr" else r_pct
            for sgn in (1, -1):
                hit = np.flatnonzero(good & (np.nan_to_num(v * sgn, nan=-1e9) >= thr))
                if not len(hit):
                    continue
                gap = np.diff(tn[hit]).astype("timedelta64[m]").astype(np.int64)
                keep = hit[np.r_[True, gap >= COOL]]
                out.extend({"win": win, "thr": name, "dir": sgn, "i": int(i), "i0": int(pos[i])} for i in keep)
    return out


# ---------------------------------------------------------------- одна сделка

def first_le(runmin: np.ndarray, level: float) -> int:
    """Первая минута, где минимум дошёл до уровня (runmin не растёт), иначе len."""
    return int(np.searchsorted(-runmin, -level, side="left"))


def first_ge(runmax: np.ndarray, level: float) -> int:
    """Первая минута, где максимум дошёл до уровня (runmax не убывает), иначе len."""
    return int(np.searchsorted(runmax, level, side="left"))


def touch(dr: int, runmin, runmax, level: float) -> int:
    return first_le(runmin, level) if dr > 0 else first_ge(runmax, level)


def fill(dr: int, o: np.ndarray, j: int, level: float) -> float:
    """Исполнение: по уровню, а если открытие минуты уже хуже уровня (гэп) — по открытию."""
    return float(level) if (o[j] - level) * dr > 0 else float(o[j])


def simulate(o, h, l, c, dr: int, pe: float, stop_px: float | None, kind: str,
             j_t30: int, j_t60: int, runmin, runmax, back: float) -> tuple[int, float, str]:
    """Проход одной сделки: (минута выхода в срезе, цена, причина). back — откат от максимума хода, в цене."""
    n = len(c)
    j_stop = touch(dr, runmin, runmax, stop_px) if stop_px is not None else n
    if kind == "30 минут":
        j_time = j_t30
    elif kind == "60 минут":
        j_time = j_t60
    else:
        j_time = n - 1
    j_tgt = n
    if kind == "цель 2 стопа" and stop_px is not None:
        tgt = pe + 2 * (pe - stop_px)
        j_tgt = first_ge(runmax, tgt) if dr > 0 else first_le(runmin, tgt)
    if kind == "откат 50%":
        edge = (runmax - back) if dr > 0 else (runmin + back)
        cond = (l <= edge) if dr > 0 else (h >= edge)
        j_tgt = int(np.argmax(cond)) if bool(cond.any()) else n
        if j_tgt < n:                                       # откат — это тоже выход «по цене», уровень знаем
            tgt_px = float(edge[j_tgt])
    if j_stop <= min(j_time, j_tgt):                        # стоп первым (при равенстве — тоже стоп)
        return j_stop, fill(dr, o, j_stop, stop_px), "стоп"
    if j_tgt < min(j_time, j_stop):
        if kind == "откат 50%":
            return j_tgt, fill(dr, o, j_tgt, tgt_px), "откат"
        tgt = pe + 2 * (pe - stop_px)
        return j_tgt, fill(dr, o, j_tgt, tgt), "цель"
    return j_time, float(c[j_time]), "время" if kind in ("30 минут", "60 минут") else "закрытие дня"


# ---------------------------------------------------------------- сделки одной бумаги

def trades_for(tk: str, opening: bool = False) -> pd.DataFrame:
    d = H96.load(tk)
    ad = H96.atr_daily(d)
    tn = d["time"].to_numpy()
    o, h, l, c = (d[x].to_numpy() for x in ("open", "high", "low", "close"))
    day = d["time"].dt.normalize().to_numpy()
    last_idx = pd.Series(np.arange(len(d))).groupby(day).transform("max").to_numpy()
    ev = rushes(d, ad, opening=opening)
    groups: dict[tuple, list] = {}
    for e in ev:                                            # по порогам: чтобы таблица собиралась частями (память)
        groups.setdefault((e["win"], e["thr"]), []).append(e)
    frames, rows = [], []
    for evs in groups.values():
        rows = []
        _trades_group(evs, tk, tn, o, h, l, c, day, last_idx, ad, rows)
        if rows:
            frames.append(pd.DataFrame(rows))
    t = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(t):
        t = t[t["year"] >= 2016].reset_index(drop=True)
        for col in ("thr", "stop", "exit", "why", "tk"):
            t[col] = t[col].astype("category")
    DER.mkdir(parents=True, exist_ok=True)
    name = f"{tk}.parquet" if not opening else f"open_{tk}.parquet"
    t.to_parquet(DER / name, index=False)
    print(tk, "рывков", len(ev), "строк сделок", len(t), flush=True)
    return t


def _trades_group(evs: list[dict], tk: str, tn, o, h, l, c, day, last_idx, ad, rows: list) -> None:
    """Сделки по одному порогу: все варианты стопа и выхода на каждый рывок."""
    for e in evs:
        i, i0, dr = e["i"], e["i0"], e["dir"]
        j0 = i + 1
        last = int(last_idx[i])
        if j0 > last or j0 >= len(c) or day[j0] != day[i] or not (ad[i] > 0):
            continue                                        # входить некуда: рывок в последнюю минуту дня
        pe = float(o[j0])
        atr = float(ad[i])
        move = float(c[i]) - float(c[i0])                    # сам рывок, в цене
        sl, sh, so, sc = l[j0:last + 1], h[j0:last + 1], o[j0:last + 1], c[j0:last + 1]
        st = tn[j0:last + 1]
        runmin, runmax = np.minimum.accumulate(sl), np.maximum.accumulate(sh)
        n = len(sc)
        j30 = min(max(int(np.searchsorted(st, st[0] + np.timedelta64(30, "m"), side="right")) - 1, 0), n - 1)
        j60 = min(max(int(np.searchsorted(st, st[0] + np.timedelta64(60, "m"), side="right")) - 1, 0), n - 1)
        mfe = (float(runmax[-1]) / pe - 1) * 100 * dr if dr > 0 else (1 - float(runmin[-1]) / pe) * 100
        mae = (float(runmin[-1]) / pe - 1) * 100 * dr if dr > 0 else (1 - float(runmax[-1]) / pe) * 100
        base = {"tk": tk, "win": e["win"], "thr": e["thr"], "dir": dr, "t_sig": pd.Timestamp(tn[i]),
                "t_in": pd.Timestamp(tn[j0]), "year": int(pd.Timestamp(tn[i]).year),
                "hour": int(pd.Timestamp(tn[i]).hour), "move_pct": move / float(c[i0]) * 100,
                "atr_pct": atr / float(c[i]) * 100, "entry": pe, "mfe": mfe, "mae": mae}
        for sname in STOPS:
            if sname == "нет":
                stop_px = None
            elif sname == "за начало рывка":
                stop_px = float(c[i0])
            else:
                stop_px = pe - dr * STOP_ATR[sname] * atr
            if stop_px is not None and (pe - stop_px) * dr <= 0:
                continue                                     # стоп уже задет на входе — вариант не считаем
            for ex in EXITS:
                if ex == "цель 2 стопа" and stop_px is None:
                    continue
                j, px, why = simulate(so, sh, sl, sc, dr, pe, stop_px, ex, j30, j60, runmin, runmax, abs(move) * 0.5)
                rows.append({**base, "stop": sname, "exit": ex, "t_out": pd.Timestamp(st[j]), "px_out": px,
                             "gross": dr * (px / pe - 1) * 100, "why": why,
                             "mins": int((st[j] - st[0]).astype("timedelta64[m]").astype(np.int64)),
                             "stop_pct": np.nan if stop_px is None else abs(pe - stop_px) / pe * 100})


# ---------------------------------------------------------------- форма крупных ходов (вопрос автора)

def shape(tk: str = MAIN) -> pd.DataFrame:
    """Крупные ходы (зигзаг 2% по минутным закрытиям) и их первые 5 и 10 минут против всех таких отрезков.

    Зигзаг: нога закончилась, когда цена отошла от крайней точки на BIG% в обратную сторону. Для каждой ноги
    размером не меньше BIG% берём начало ноги и измеряем ход за 5 и 10 минут от него (если они в том же дне).
    """
    d = H96.load(tk)
    ad = H96.atr_daily(d)
    tn = d["time"].to_numpy()
    c = d["close"].to_numpy()
    day = d["time"].dt.normalize().to_numpy()
    thr = BIG / 100

    piv, i_hi, i_lo, i_ext, dirn = [], 0, 0, 0, 0             # зигзаг: точки разворота по минутным закрытиям
    for i in range(1, len(c)):
        if dirn == 0:                                         # направление первой ноги ещё не известно
            if c[i] >= c[i_lo] * (1 + thr):
                piv.append(i_lo); dirn, i_ext = 1, i
            elif c[i] <= c[i_hi] * (1 - thr):
                piv.append(i_hi); dirn, i_ext = -1, i
            else:
                i_hi = i if c[i] > c[i_hi] else i_hi
                i_lo = i if c[i] < c[i_lo] else i_lo
        elif dirn > 0:
            if c[i] > c[i_ext]:
                i_ext = i
            elif c[i] <= c[i_ext] * (1 - thr):
                piv.append(i_ext); dirn, i_ext = -1, i
        else:
            if c[i] < c[i_ext]:
                i_ext = i
            elif c[i] >= c[i_ext] * (1 + thr):
                piv.append(i_ext); dirn, i_ext = 1, i
    piv.append(i_ext)

    rows = []
    for a, b in zip(piv[:-1], piv[1:]):
        leg = (c[b] / c[a] - 1) * 100
        if abs(leg) < BIG:
            continue
        dr = 1 if leg > 0 else -1
        rec = {"tk": tk, "t0": pd.Timestamp(tn[a]), "year": int(pd.Timestamp(tn[a]).year), "dir": dr,
               "leg_pct": leg, "mins": int((tn[b] - tn[a]).astype("timedelta64[m]").astype(np.int64)),
               "atr_pct": float(ad[a]) / float(c[a]) * 100 if ad[a] > 0 else np.nan}
        for m in WINS:
            j = int(np.searchsorted(tn, tn[a] + np.timedelta64(m, "m"), side="right")) - 1
            ok = j < len(c) and day[j] == day[a] and (tn[j] - tn[a]) <= np.timedelta64(m + 2, "m")
            rec[f"m{m}"] = dr * (c[j] / c[a] - 1) * 100 if ok else np.nan
            rec[f"m{m}_atr"] = (dr * (c[j] - c[a]) / float(ad[a])) if ok and ad[a] > 0 else np.nan
        rows.append(rec)
    legs = pd.DataFrame(rows)

    # фон: все отрезки по 5 и 10 минут (в том же дне, не на открытии) — распределение «обычного» хода
    bg = {}
    first = pd.Series(np.arange(len(d))).groupby(day).transform("min").to_numpy()
    for m in WINS:
        pos = np.searchsorted(tn, tn - np.timedelta64(m, "m"), side="right") - 1
        ok = (pos >= 0) & (day[np.clip(pos, 0, None)] == day) & ((tn - tn[first]) >= np.timedelta64(OPEN_SKIP, "m"))
        pos = np.clip(pos, 0, None)
        v = np.where(ok, np.abs(c / c[pos] - 1) * 100, np.nan)
        va = np.where(ok & (ad > 0), np.abs(c - c[pos]) / np.where(ad > 0, ad, np.nan), np.nan)
        bg[f"m{m}"] = v[~np.isnan(v)]
        bg[f"m{m}_atr"] = va[~np.isnan(va)]
    DER.mkdir(parents=True, exist_ok=True)
    legs.to_parquet(DER / f"shape_{tk}.parquet", index=False)
    np.savez_compressed(DER / f"bg_{tk}.npz", **{k: v.astype("float32") for k, v in bg.items()})
    print(tk, "крупных ходов от", BIG, "%:", len(legs), "· фоновых отрезков 5 мин:", len(bg["m5"]), flush=True)
    return legs


# ---------------------------------------------------------------- признак: сила рывка и доходность вперёд

def feature(tk: str = MAIN) -> pd.DataFrame:
    """«Признак»: 10 корзин силы рывка (ход за 5 / 10 минут в долях дневного ATR) и ход цены вперёд по периодам.

    Считается по всем минутам (а не только по рывкам) — видно, есть ли связь на всём размахе признака, и держится
    ли она во времени. Хвосты (1% и 0.1% самых сильных рывков) — отдельными строками.
    """
    d = H96.load(tk)
    ad = H96.atr_daily(d)
    tn = d["time"].to_numpy()
    c = d["close"].to_numpy()
    day = d["time"].dt.normalize().to_numpy()
    first = pd.Series(np.arange(len(d))).groupby(day).transform("min").to_numpy()
    last_idx = pd.Series(np.arange(len(d))).groupby(day).transform("max").to_numpy()
    j30 = np.minimum(np.searchsorted(tn, tn + np.timedelta64(30, "m"), side="right") - 1, last_idx)
    j60 = np.minimum(np.searchsorted(tn, tn + np.timedelta64(60, "m"), side="right") - 1, last_idx)
    fwd = {"30 минут": (c[j30] / c - 1) * 100, "60 минут": (c[j60] / c - 1) * 100,
           "закрытие дня": (c[last_idx] / c - 1) * 100}
    year = d["time"].dt.year.to_numpy()
    per = np.where(year <= 2020, "2016–2020", np.where(year <= 2023, "2021–2023", "2024–2026"))
    rows = []
    for win in WINS:
        pos = np.searchsorted(tn, tn - np.timedelta64(win, "m"), side="right") - 1
        ok = (pos >= 0) & (day[np.clip(pos, 0, None)] == day) & ((tn - tn[first]) >= np.timedelta64(OPEN_SKIP, "m"))
        pos = np.clip(pos, 0, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(ok & (ad > 0) & (year >= 2016), (c - c[pos]) / ad, np.nan)
        good = ~np.isnan(x)
        f = pd.DataFrame({"x": x[good], "per": per[good], **{k: v[good] for k, v in fwd.items()}})
        f["корзина"] = f.groupby("per", observed=True)["x"].transform(lambda s: pd.qcut(s, 10, labels=False) + 1)
        for (p, b), g in f.groupby(["per", "корзина"], observed=True):
            rows.append({"tk": tk, "win": win, "период": p, "корзина": str(int(b)), "минут": len(g),
                         "рывок ATR": g["x"].mean(), "от": g["x"].min(), "до": g["x"].max(),
                         **{f"вперёд {k} %": g[k].mean() for k in fwd}})
        for name, q in (("верхний 1%", 0.99), ("верхний 0.1%", 0.999), ("нижний 1%", 0.01), ("нижний 0.1%", 0.001)):
            for p, g0 in f.groupby("per", observed=True):
                lim = g0["x"].quantile(q)
                g = g0[g0["x"] >= lim] if "верхний" in name else g0[g0["x"] <= lim]
                rows.append({"tk": tk, "win": win, "период": p, "корзина": name, "минут": len(g),
                             "рывок ATR": g["x"].mean(), "от": g["x"].min(), "до": g["x"].max(),
                             **{f"вперёд {k} %": g[k].mean() for k in fwd}})
    t = pd.DataFrame(rows)
    DER.mkdir(parents=True, exist_ok=True)
    t.to_parquet(DER / f"feat_{tk}.parquet", index=False)
    print(tk, "корзины признака посчитаны:", len(t), "строк", flush=True)
    return t


# ------------------------------------------------- скептик: случайные входы той же геометрии

def random_for(tk: str, win: int, thr: str, stop: str, ex: str, reps: int = 200, seed: int = 7,
               tag: str = "") -> pd.DataFrame:
    """Те же сделки, но вход — в случайную минуту того же года и того же часа суток, без рывка.

    Стоп и выход считаются по тем же правилам; «откат 50%» и «за начало рывка» берут размер рывка у настоящей
    сделки того же года и часа (у случайной минуты своего рывка нет).
    """
    d = H96.load(tk)
    ad = H96.atr_daily(d)
    tn = d["time"].to_numpy()
    o, h, l, c = (d[x].to_numpy() for x in ("open", "high", "low", "close"))
    day = d["time"].dt.normalize().to_numpy()
    last_idx = pd.Series(np.arange(len(d))).groupby(day).transform("max").to_numpy()
    yy, hh = d["time"].dt.year.to_numpy(), d["time"].dt.hour.to_numpy()
    pool = {}
    idx_all = np.arange(len(d))
    for key in set(zip(yy.tolist(), hh.tolist())):
        m = np.flatnonzero((yy == key[0]) & (hh == key[1]) & (idx_all < last_idx) & (ad > 0))
        if len(m):
            pool[key] = m
    real = [e for e in rushes(d, ad) if e["win"] == win and e["thr"] == thr]
    rng = np.random.default_rng(seed)
    rows = []
    for e in real:
        i, i0, dr = e["i"], e["i0"], e["dir"]
        if i + 1 > last_idx[i] or day[i + 1] != day[i] or not (ad[i] > 0):
            continue
        move = abs(float(c[i]) - float(c[i0]))
        key = (int(yy[i]), int(hh[i]))
        idx = pool.get(key)
        if idx is None:
            continue
        for rep in range(reps):
            j0 = int(rng.choice(idx))
            last = int(last_idx[j0])
            if j0 > last:
                continue
            pe = float(o[j0])
            atr = float(ad[j0])
            stop_px = None if stop == "нет" else (pe - dr * STOP_ATR[stop] * atr if stop in STOP_ATR
                                                  else pe - dr * move)
            if stop_px is not None and (pe - stop_px) * dr <= 0:
                stop_px = None
            sl, sh, so, sc = l[j0:last + 1], h[j0:last + 1], o[j0:last + 1], c[j0:last + 1]
            st = tn[j0:last + 1]
            runmin, runmax = np.minimum.accumulate(sl), np.maximum.accumulate(sh)
            n = len(sc)
            j30 = min(max(int(np.searchsorted(st, st[0] + np.timedelta64(30, "m"), side="right")) - 1, 0), n - 1)
            j60 = min(max(int(np.searchsorted(st, st[0] + np.timedelta64(60, "m"), side="right")) - 1, 0), n - 1)
            j, px, why = simulate(so, sh, sl, sc, dr, pe, stop_px, ex, j30, j60, runmin, runmax, move * 0.5)
            rows.append({"rep": rep, "year": int(yy[j0]), "dir": dr, "gross": dr * (px / pe - 1) * 100, "why": why})
    t = pd.DataFrame(rows)
    DER.mkdir(parents=True, exist_ok=True)
    f = DER / (f"rnd_{tk}_{tag}.parquet" if tag else f"rnd_{tk}.parquet")
    t.to_parquet(f, index=False)
    print(tk, "случайных сделок", len(t), "в", reps, "наборах →", f.name, flush=True)
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tk")
    ap.add_argument("--opening", action="store_true", help="рывки на открытии сессии — отдельно, для справки")
    ap.add_argument("--shape", action="store_true")
    ap.add_argument("--feature", action="store_true")
    ap.add_argument("--rnd")
    ap.add_argument("--win", type=int, default=5)
    ap.add_argument("--thr", default="0.35 ATR")
    ap.add_argument("--stop", default="нет")
    ap.add_argument("--exit", dest="ex", default="закрытие дня")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.shape:
        shape(a.tk or MAIN)
    elif a.feature:
        feature(a.tk or MAIN)
    elif a.rnd:
        random_for(a.rnd, a.win, a.thr, a.stop, a.ex, a.reps, tag=a.tag)
    elif a.tk:
        trades_for(a.tk, opening=a.opening)
    else:
        for tk in TICKERS:
            trades_for(tk)


if __name__ == "__main__":
    main()
