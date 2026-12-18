"""H95, проверка скептика: формально критерий плана прошла одна клетка из ~100 — «двойная вершина» в шорт.

Критерий плана: хотя бы одна фигура с PF > 1.2 на проверке 2024–2026, PF > 1 на выборе 2021–2023, итогом без двух
лучших сделок в плюсе и 30+ сделками. При выбранном выходе таких клеток (фигура × направление) перебирается 24, а
со всеми вариантами выхода — около сотни, поэтому одна выжившая ещё ничего не значит. Здесь два обычных для нас
контроля:

  * случайный вход — та же бумага, та же сторона, то же число часов в сделке, момент входа случайный внутри периода
    (500 розыгрышей всего набора сделок): отделяет умение выбрать момент от общего хода цен;
  * месяцы — результат по месяцам и t по месяцам, плюс месячный бутстрап (память проекта: на перекрывающихся окнах
    «лучше 95% шума» завышает, поэтому считаем по месяцам).

    python scripts/h95_skeptic.py ["Двойная вершина"] [все|только лонг] [цель|ATR 6/6|время 24 ч|время 72 ч]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import h95_patterns as hp  # noqa: E402

DRAWS = 500
RNG = np.random.default_rng(42)


def random_control(x: pd.DataFrame, a: pd.Timestamp, b: pd.Timestamp | None) -> tuple[float, np.ndarray]:
    """Итог набора сделок и распределение итогов такого же набора случайных входов (инструменты поровну)."""
    insts = sorted(x["инструмент"].unique())
    w = 1.0 / len(insts)
    real, draws = 0.0, np.zeros(DRAWS)
    for inst in insts:
        q = x[x["инструмент"] == inst]
        bars = hp.bars(inst)
        t = bars["time"].to_numpy()
        o, c = bars["open"].to_numpy(float), bars["close"].to_numpy(float)
        lo = int(np.searchsorted(t, np.datetime64(a)))
        hi = int(np.searchsorted(t, np.datetime64(b))) if b is not None else len(t) - 1
        cost = float((q["gross_unit_pct"] - q["profit_pct"]).mean())        # комиссия, проскальзывание и перенос
        ie = q["signal_idx"].to_numpy(int) + 1
        ix = np.searchsorted(t, q["close_dt"].to_numpy())
        dur = np.clip(ix - ie, 1, hi - lo - 2)
        side = np.where(q["side"].to_numpy() == "buy", 1, -1)
        real += w * q["profit_pct"].sum()
        for k in range(DRAWS):
            j = RNG.integers(lo, np.maximum(hi - dur, lo + 1))
            g = side * (c[np.minimum(j + dur, len(c) - 1)] / o[j] - 1) * 100
            draws[k] += w * (g - cost).sum()
    return real, draws


def main(argv: list[str]) -> int:
    name = argv[0] if argv else "Двойная вершина"
    direction = argv[1] if len(argv) > 1 else "все"
    exit_ = argv[2] if len(argv) > 2 else "цель"
    parts = [pd.read_parquet(hp.DER / f"{i}_trades.parquet") for i in hp.INSTRUMENTS
             if (hp.DER / f"{i}_trades.parquet").exists()]
    t = pd.concat(parts, ignore_index=True)
    x = t[(t["вход"] == "честно") & (t["направление"] == direction) & (t["выход"] == exit_) & (t["фигура"] == name)]
    print(f"{name} · {direction} · выход «{exit_}»: всего {len(x)} сделок", flush=True)
    for label, (a, b) in (("выбор 2021–2023", hp.SEL), ("проверка 2024–2026", hp.TEST)):
        y = x[x["open_dt"] >= a]
        y = y[y["open_dt"] < b] if b is not None else y
        if y.empty:
            continue
        w = 1.0 / y["инструмент"].nunique()
        m = y.assign(m=y["open_dt"].dt.to_period("M")).groupby("m")["profit_pct"].sum() * w
        tm = m.mean() / (m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 1 else np.nan
        boot = np.array([RNG.choice(m.to_numpy(), len(m), replace=True).sum() for _ in range(2000)])
        real, draws = random_control(y, a, b if b is not None else pd.Timestamp("2027-01-01"))
        print(f"\n{label}: итог {real:+.2f}%, месяцев {len(m)} (в плюсе {(m > 0).sum()}), t по месяцам {tm:.2f}", flush=True)
        print(f"  месячный бутстрап: доля розыгрышей в минусе {100 * (boot < 0).mean():.0f}%, "
              f"5-й и 95-й процентили {np.percentile(boot, 5):+.1f}% … {np.percentile(boot, 95):+.1f}%", flush=True)
        print(f"  случайный вход (та же бумага, сторона, срок): среднее {draws.mean():+.2f}%, "
              f"доля розыгрышей не хуже настоящих сделок {100 * (draws >= real).mean():.0f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
