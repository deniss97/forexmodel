"""H98.3 (итерация 3, уточнение Тимура): пробои уровней, размеченных по правилам H99, а не по профилю объёма.

Автор спросил, на основе каких выводов размечались уровни в итерациях 1–2 (ответ: по правилам H40 — профиль объёма
за 20 торговых дней, «большой уровень» = пик профиля с объёмом вдвое выше соседних ±2% цены; руками не выбирались),
и попросил пересчитать торговлю на пробоях по уровням из тех же предпосылок, что в H99 (зигзаг + плотность вершин и
впадин), с HTML-страницей, где кроме сделок размечены сами уровни.

Разметка уровней — та же функция, что в H99 (`h99_levels.levels`): зигзаг с порогами 2.5 и 5 ATR, плотность опорных
точек с допуском 0.4 ATR, уровень живёт при двух разнесённых касаниях и отходе цены между ними. Отличие от H99 —
не фиксированные отрезки, а **скользящее окно**: на каждый торговый день уровни считаются по последним 1/2/3 месяцам
закрытых часов (ответ автора: «ориентируйся на контекст конкретной ситуации»), будущего код не видит.

Вход и выход — как в итерации 1 (`h98_levels.simulate`), только уровень теперь полоса: пробой — закрытие часа за
дальней границей полосы, отступ (0 / 0.25% / 0.5% / 0.5 ATR / 1 ATR) считается от этой границы.

    scripts/h98_3_levels.py --levels          # скользящая разметка уровней (data/derived/h98_3)
    scripts/h98_3_levels.py                   # сделки по уровням H99 (reports/h98_3/trades.csv.gz)
    scripts/h98_3_levels.py --lookbacks       # то же для окон 1 и 3 месяца (устойчивость)
    scripts/h98_3_levels.py --breakouts       # журнал пробоев: сколько возвращается за уровень
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import h99_levels as h99  # noqa: E402
from h98_levels import COST, DISTS, EXITS, INSTRUMENTS, SHORT_NIGHT, STEP, WAIT, bars  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DER = ROOT / "data" / "derived" / "h98_3"
REP = ROOT / "reports" / "h98_3"

LOOKBACKS = {"1 месяц": 1, "2 месяца": 2, "3 месяца": 3}   # длина скользящего окна разметки (в H99 отрезки 1–2 месяца)
MAIN_LB = "2 месяца"
MIN_BARS = 150                                             # меньше часов в окне — уровни не размечаем


# ---------------------------------------------------------------- скользящая разметка уровней (правила H99)

def rolling_levels(tk: str, d: pd.DataFrame, months: int) -> pd.DataFrame:
    """На каждый торговый день — уровни по правилам H99 по окну последних `months` месяцев закрытых часов."""
    dates = pd.DatetimeIndex(np.unique(d["date"].to_numpy()))
    rows = []
    for day in dates:
        w = d[(d.index >= day - pd.DateOffset(months=months)) & (d.index < day)]
        if len(w) < MIN_BARS:
            continue
        for c in h99.levels(w, None):
            rows.append({"date": day, "lo": c["lo"], "hi": c["hi"], "price": c["price"], "kind": c["kind"],
                         "width_atr": c["width_atr"], "pivots": c["pivots"], "touches": c["touches"],
                         "react_atr": c["react_atr"], "swing_atr": c["swing_atr"], "side": c["side"],
                         "score": c["score"], "dens": c["dens"], "atr": c["atr"],
                         "first_touch": w.index[c["first_touch"]], "last_touch": w.index[c["last_touch"]]})
    out = pd.DataFrame(rows)
    out["tk"] = tk
    return out


def levels_by_day(lv: pd.DataFrame) -> dict:
    """Таблица уровней → {день: массив полос (lo, hi)} для симуляции."""
    out = {}
    for day, g in lv.groupby("date", sort=False):
        out[np.datetime64(pd.Timestamp(day))] = g[["lo", "hi"]].to_numpy(float)
    return out


def bucket(p: float) -> int:
    """Номер корзины цены (шаг 0.1%) — чтобы опознать «тот же уровень» в соседние дни."""
    return int(np.floor(np.log(p) / STEP))


# ---------------------------------------------------------------- сделки

def simulate(d: pd.DataFrame, lv: dict, tk: str, dist: float, kind: str, exit_cfg: dict,
             wait: int = WAIT) -> pd.DataFrame:
    """Пробой полосы уровня + отступ dist → вход на следующем часе; выходы — как в итерации 1.

    Отличие от `h98_levels.simulate` — уровень не одна цена, а полоса [lo, hi]: пробоем считается закрытие часа за
    дальней границей (hi для лонга, lo для шорта), от неё же отсчитывается отступ.
    """
    op, hi, lo, cl = (d[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    atr = d["atr"].to_numpy(float)
    idx, dates = d.index, d["date"].to_numpy()
    sl, trail, act, hours, at_level = (exit_cfg[k] for k in ("sl", "trail", "act", "hours", "at_level"))
    cost, night = COST[tk], SHORT_NIGHT[tk]
    armed: dict[tuple[int, int], tuple[int, float, float, float, float]] = {}
    trades, pos = [], None
    for i in range(1, len(idx)):
        if not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        # ---- выход из позиции по текущей свече
        if pos is not None:
            side, e_i, e_p, a0, stop, best, lvl, b_lo, b_hi, b_i = pos
            reason, x_p = None, None
            if side > 0:
                if lo[i] <= stop:
                    reason, x_p = "стоп", min(op[i], stop)
                else:
                    best = max(best, hi[i])
                    if best - e_p >= act * a0:
                        stop = max(stop, best - trail * a0)
            else:
                if hi[i] >= stop:
                    reason, x_p = "стоп", max(op[i], stop)
                else:
                    best = min(best, lo[i])
                    if e_p - best >= act * a0:
                        stop = min(stop, best + trail * a0)
            if reason is None and i - e_i >= hours:
                reason, x_p = "время", cl[i]
            if reason is None and i == len(idx) - 1:
                reason, x_p = "конец данных", cl[i]
            if reason is not None:
                gross = side * (x_p / e_p - 1) * 100
                nights = max((idx[i].normalize() - idx[e_i].normalize()).days, 0)
                swap = -night * nights if side < 0 else 0.0
                trades.append({"instrument": tk, "run": "h98_3", "side": side, "open_dt": idx[e_i],
                               "close_dt": idx[i], "open_price": e_p, "exit_price": x_p, "gross_pct": gross,
                               "profit_pct": gross - cost + swap, "exit_reason": reason, "atr_at_entry": a0,
                               "level": lvl, "level_lo": b_lo, "level_hi": b_hi, "hours_held": i - e_i,
                               "brk_dt": idx[b_i]})
                pos = None
            else:
                pos = (side, e_i, e_p, a0, stop, best, lvl, b_lo, b_hi, b_i)
        # ---- пробои полос дня: взведение и отмена
        bands = lv.get(dates[i])
        if bands is None or not len(bands):
            armed.clear()
            continue
        for b_lo, b_hi in bands:
            for side in (1, -1):
                edge = b_hi if side > 0 else b_lo
                key = (bucket(edge), side)
                crossed = (cl[i] > edge >= cl[i - 1]) if side > 0 else (cl[i] < edge <= cl[i - 1])
                if crossed and key not in armed:
                    armed[key] = (i, float(edge), float(atr[i]), float(b_lo), float(b_hi))
        for key in list(armed):
            side = key[1]
            i0, p_l, a0, b_lo, b_hi = armed[key]
            if i - i0 > wait or (cl[i] < p_l if side > 0 else cl[i] > p_l):
                del armed[key]                              # цена вернулась за уровень или ждали слишком долго
                continue
            trig = p_l * (1 + side * dist / 100) if kind == "pct" else p_l + side * dist * a0
            if (cl[i] >= trig if side > 0 else cl[i] <= trig):
                del armed[key]
                if pos is None and i + 1 < len(idx):
                    e_p, a_e = float(op[i + 1]), float(atr[i])
                    stop = (max(p_l, e_p - sl * a_e) if side > 0 else min(p_l, e_p + sl * a_e)) if at_level else \
                        e_p - side * sl * a_e
                    pos = (side, i + 1, e_p, a_e, stop, e_p, float(p_l), float(b_lo), float(b_hi), i0)
        live = {(bucket(b_hi if s > 0 else b_lo), s) for b_lo, b_hi in bands for s in (1, -1)}
        for key in list(armed):
            if key not in live:
                del armed[key]
    return pd.DataFrame(trades)


def breakout_log(tk: str, d: pd.DataFrame, lv: dict) -> pd.DataFrame:
    """Все пробои полос: докуда дошла цена от границы за WAIT часов и вернулась ли она за уровень."""
    cl, hi, lo = (d[c].to_numpy(float) for c in ("close", "high", "low"))
    atr = d["atr"].to_numpy(float)
    idx, dates = d.index, d["date"].to_numpy()
    rows = []
    for i in range(1, len(idx) - 1):
        bands = lv.get(dates[i])
        if bands is None or not len(bands) or not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        for b_lo, b_hi in bands:
            for side in (1, -1):
                edge = b_hi if side > 0 else b_lo
                if not ((cl[i] > edge >= cl[i - 1]) if side > 0 else (cl[i] < edge <= cl[i - 1])):
                    continue
                j = min(i + WAIT, len(idx) - 1)
                seg_c = cl[i:j + 1]
                back = np.flatnonzero(seg_c < edge if side > 0 else seg_c > edge)
                end = i + int(back[0]) if len(back) else j
                run = (cl[i:end + 1] - edge) * side
                rows.append({"tk": tk, "hour": idx[i], "level": float(edge), "side": side, "atr": float(atr[i]),
                             "ушла_pct": float(run.max() / edge * 100), "ушла_atr": float(run.max() / atr[i]),
                             "вернулась": bool(len(back)), "часов": end - i})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- прогоны

def levels_file(tk: str, months: int) -> Path:
    return DER / f"{tk}_{months}m.parquet"


def build_levels(insts: list[str], lbs: dict) -> None:
    DER.mkdir(parents=True, exist_ok=True)
    rows = []
    for tk in insts:
        d = bars(tk)
        for name, months in lbs.items():
            f = levels_file(tk, months)
            if f.exists():
                lv = pd.read_parquet(f)
            else:
                lv = rolling_levels(tk, d, months)
                lv.to_parquet(f, index=False)
            nd = max(int(lv["date"].nunique()), 1)
            rows.append({"tk": tk, "окно": name, "дней": int(lv["date"].nunique()), "уровней": len(lv),
                         "уровней в день": round(len(lv) / nd, 1),
                         "зон, %": round(float((lv["kind"] == "zone").mean()) * 100),
                         "ширина, ATR": round(float(lv["width_atr"].median()), 2),
                         "касаний": round(float(lv["touches"].median()), 1)})
            print(f"{tk} · {name}: дней {lv['date'].nunique()}, уровней в день {len(lv) / nd:.1f}", flush=True)
        del d
    REP.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(REP / "coverage.csv", index=False)


def run_trades(insts: list[str], lb_name: str, out: Path) -> None:
    months = LOOKBACKS[lb_name]
    parts = []
    for tk in insts:
        d = bars(tk)
        lv = levels_by_day(pd.read_parquet(levels_file(tk, months)))
        for dname, dist, kind in DISTS:
            for ename, cfg in EXITS.items():
                t = simulate(d, lv, tk, dist, kind, cfg)
                if t.empty:
                    continue
                t["dist"], t["exits"], t["lookback"] = dname, ename, lb_name
                parts.append(t)
        print(f"{tk} · окно {lb_name}: сделок {sum(len(p) for p in parts if p['instrument'].iat[0] == tk)}",
              flush=True)
        del d, lv
    t = pd.concat(parts, ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False, compression="gzip")
    print(f"всего сделок {len(t)} → {out.name}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--levels", action="store_true", help="только скользящая разметка уровней")
    ap.add_argument("--lookbacks", action="store_true", help="сделки для окон 1 и 3 месяца (устойчивость)")
    ap.add_argument("--breakouts", action="store_true", help="журнал пробоев уровней")
    ap.add_argument("--only", nargs="*", help="только эти инструменты")
    a = ap.parse_args(argv)
    insts = a.only or INSTRUMENTS
    REP.mkdir(parents=True, exist_ok=True)
    if a.levels:
        build_levels(insts, LOOKBACKS)
        return 0
    if a.breakouts:
        parts = []
        for tk in insts:
            d = bars(tk)
            lv = levels_by_day(pd.read_parquet(levels_file(tk, LOOKBACKS[MAIN_LB])))
            b = breakout_log(tk, d, lv)
            parts.append(b)
            print(f"{tk}: пробоев {len(b)}, вернулось {b['вернулась'].mean():.0%}", flush=True)
            del d, lv
        pd.concat(parts, ignore_index=True).to_csv(REP / "breakouts.csv.gz", index=False, compression="gzip")
        return 0
    if a.lookbacks:
        for name in ("1 месяц", "3 месяца"):
            run_trades(insts, name, REP / f"trades_{LOOKBACKS[name]}m.csv.gz")
        return 0
    build_levels(insts, {MAIN_LB: LOOKBACKS[MAIN_LB]})
    run_trades(insts, MAIN_LB, REP / "trades.csv.gz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
