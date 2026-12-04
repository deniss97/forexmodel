"""H98.2 (итерация 2): сделки правила «пробой уровня + отступ» с отметкой пробоя — для страницы со свечами,
и отдельный расчёт «обратной» идеи, одобренной автором: вход не по пробою, а на возврате цены за уровень.

Правила уровней и издержки — как в итерации 1 (scripts/h98_levels.py, docs/results/h98_levels.md): профиль объёма по
уровням цены (шаг 0.1%), окно 20 закрытых дней, «большой уровень» — пик профиля в 2 раза выше соседних ±2% цены;
пересчёт на каждый торговый день и только по закрытым дням.

Два прогона:
  * ``--page`` — LKOH и SBER, лучший вариант итерации 1 (отступ 0.5%, выходы «ATR 3, трейлинг 3») и для сравнения вход
    сразу на пробое; к каждой сделке — час пробоя уровня и вернулась ли цена за уровень во время сделки (ложный
    пробой). Плюс часовые свечи и уровни дня для страницы → reports/h98_2/page_trades.csv.gz, bars_*.parquet,
    levels_*.parquet;
  * ``--rev`` — обратная идея на всех 8 инструментах (7 бумаг + фьючерс серебра SILV): пробой, затем возврат цены за
    уровень в течение 12 часов → вход в сторону возврата. Глубина возврата 0 / 0.25% / 0.5% за уровень, три набора
    выходов итерации 1 → reports/h98_2/rev_trades.csv.gz.

Запуск: scripts/h98_2_trades.py --page ; scripts/h98_2_trades.py --rev
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h98_levels as h98  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "h98_2"
PAGE_TICKERS = ["LKOH", "SBER"]
PAGE_EXIT = "ATR 3, трейлинг 3"                 # лучший набор выходов итерации 1
PAGE_FROM = "2025-01-01"                        # история для страницы (уточнение автора)
# глубина возврата за уровень для обратной идеи
REV_DISTS = [("сразу за уровнем", 0.0, "pct"), ("0.25% за уровень", 0.25, "pct"), ("0.5% за уровень", 0.5, "pct")]


def simulate(d: pd.DataFrame, lv: dict, tk: str, dist: float, kind: str, exit_cfg: dict, mode: str = "brk",
             wait: int = h98.WAIT) -> pd.DataFrame:
    """Как h98_levels.simulate, но с двумя режимами и отметкой пробоя у каждой сделки.

    mode="brk" — вход по пробою, когда цена отошла от уровня на dist (идея итерации 1);
    mode="rev" — вход на возврате: цена вернулась за уровень и прошла за него ещё dist (обратная идея).
    """
    op, hi, lo, cl = (d[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    atr = d["atr"].to_numpy(float)
    idx = d.index
    dates = d["date"].to_numpy()
    sl, trail, act, hours, at_level = (exit_cfg[k] for k in ("sl", "trail", "act", "hours", "at_level"))
    cost, night = h98.COST[tk], h98.SHORT_NIGHT[tk]
    armed: dict[tuple[int, int], tuple[int, float, float]] = {}   # (уровень, сторона пробоя) -> (час, цена, ATR)
    trades, pos = [], None
    for i in range(1, len(idx)):
        if not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        # ---- выход из позиции по текущей свече (правила итерации 1)
        if pos is not None:
            side, e_i, e_p, a0, stop, best, lvl, b_i = pos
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
                trades.append({"instrument": tk, "run": "h98", "side": side, "open_dt": idx[e_i],
                               "close_dt": idx[i], "open_price": e_p, "exit_price": x_p, "gross_pct": gross,
                               "profit_pct": gross - cost + swap, "exit_reason": reason, "atr_at_entry": a0,
                               "level": lvl, "hours_held": i - e_i, "brk_dt": idx[b_i]})
                pos = None
            else:
                pos = (side, e_i, e_p, a0, stop, best, lvl, b_i)
        # ---- пробои уровней дня: взведение и отмена
        levels = lv.get(dates[i])
        if levels is None or not len(levels):
            armed.clear()
            continue
        for b, p_l in zip(levels, h98.price_of(levels)):
            for side in (1, -1):
                key = (int(b), side)
                crossed = (cl[i] > p_l >= cl[i - 1]) if side > 0 else (cl[i] < p_l <= cl[i - 1])
                if crossed and key not in armed:
                    armed[key] = (i, float(p_l), float(atr[i]))
        for key in list(armed):
            b, bside = key
            i0, p_l, a0 = armed[key]
            if i - i0 > wait:
                del armed[key]                                   # ждали слишком долго
                continue
            back = (cl[i] < p_l) if bside > 0 else (cl[i] > p_l)
            if mode == "brk":
                if back:
                    del armed[key]                               # цена вернулась за уровень — вход отменён
                    continue
                side = bside
            else:
                if not back:
                    continue                                     # ждём возврата за уровень
                side = -bside                                    # вход в сторону возврата
            trig = p_l * (1 + side * dist / 100) if kind == "pct" else p_l + side * dist * a0
            if (cl[i] >= trig) if side > 0 else (cl[i] <= trig):
                del armed[key]
                if pos is None and i + 1 < len(idx):
                    e_p, a_e = float(op[i + 1]), float(atr[i])
                    stop = (max(p_l, e_p - sl * a_e) if side > 0 else min(p_l, e_p + sl * a_e)) if at_level else \
                        e_p - side * sl * a_e
                    pos = (side, i + 1, e_p, a_e, stop, e_p, float(p_l), i0)
        live = {(int(b), s) for b in levels for s in (1, -1)}
        for key in list(armed):
            if key not in live:                                  # уровня в наборе дня больше нет
                del armed[key]
    t = pd.DataFrame(trades)
    if not t.empty:
        t["brk_side"] = t["side"] if mode == "brk" else -t["side"]
        t["mode"] = mode
    return t


def returns_behind(d: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """К каждой сделке: вернулась ли цена за пробитый уровень за время сделки (ложный пробой) и через сколько часов."""
    cl = d["close"]
    out = []
    for r in t.itertuples():
        seg = cl.loc[r.open_dt:r.close_dt]
        back = seg[(seg < r.level) if r.brk_side > 0 else (seg > r.level)]
        out.append({"вернулась": bool(len(back)),
                    "возврат_ч": int((back.index[0] - r.open_dt).total_seconds() // 3600) if len(back) else -1})
    return pd.concat([t.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def page() -> None:
    """Сделки для страницы: LKOH и SBER, отступ 0.5% (основной слой) и вход сразу на пробое (сравнение)."""
    REP.mkdir(parents=True, exist_ok=True)
    cfg = h98.EXITS[PAGE_EXIT]
    parts = []
    for tk in PAGE_TICKERS:
        d = h98.bars(tk)
        lv = h98.day_levels(d, h98.profile(tk))
        for dname, dist, kind in [("0.5%", 0.5, "pct"), ("без отступа", 0.0, "pct")]:
            t = simulate(d, lv, tk, dist, kind, cfg, mode="brk")
            t = t[t["open_dt"] >= PAGE_FROM].copy()
            if t.empty:
                continue
            t = returns_behind(d, t)
            t["dist"], t["exits"] = dname, PAGE_EXIT
            parts.append(t)
            print(f"{tk} · отступ {dname}: сделок с {PAGE_FROM} {len(t)}, итог {t['profit_pct'].sum():+.1f}%, "
                  f"ложных пробоев {t['вернулась'].mean() * 100:.0f}%", flush=True)
        # часовые свечи и уровни дня для страницы — только нужный период
        d[d.index >= PAGE_FROM][["open", "high", "low", "close", "volume"]].to_parquet(REP / f"bars_{tk}.parquet")
        rows = [{"date": day, "level": float(p)} for day, bs in sorted(lv.items())
                if day >= pd.Timestamp(PAGE_FROM) for p in h98.price_of(bs)]
        pd.DataFrame(rows).to_parquet(REP / f"levels_{tk}.parquet", index=False)
        del d, lv
    pd.concat(parts, ignore_index=True).to_csv(REP / "page_trades.csv.gz", index=False, compression="gzip")
    print("→ reports/h98_2/page_trades.csv.gz", flush=True)


def rev(only=None) -> None:
    """Обратная идея на всех инструментах: вход на возврате цены за уровень."""
    REP.mkdir(parents=True, exist_ok=True)
    parts = []
    for tk in (only or h98.INSTRUMENTS):
        d = h98.bars(tk)
        lv = h98.day_levels(d, h98.profile(tk))
        n = 0
        for dname, dist, kind in REV_DISTS:
            for ename, cfg in h98.EXITS.items():
                t = simulate(d, lv, tk, dist, kind, cfg, mode="rev")
                if t.empty:
                    continue
                t["dist"], t["exits"] = dname, ename
                parts.append(t)
                n += len(t)
        print(f"{tk}: сделок {n}", flush=True)
        del d, lv
    t = pd.concat(parts, ignore_index=True)
    t.to_csv(REP / "rev_trades.csv.gz", index=False, compression="gzip")
    print(f"→ reports/h98_2/rev_trades.csv.gz, всего сделок {len(t)}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--page", action="store_true", help="сделки и свечи для HTML-страницы (LKOH, SBER)")
    ap.add_argument("--rev", action="store_true", help="обратная идея: вход на возврате за уровень")
    ap.add_argument("--only", nargs="*", help="считать только эти инструменты")
    a = ap.parse_args(argv)
    if not (a.page or a.rev):
        ap.error("нужен --page или --rev")
    if a.page:
        page()
    if a.rev:
        rev(a.only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
