"""H96.4 «Покупка после обвала», итерация 4 (уточнение автора 10.12): защитный стоп и «бумага перестала работать».

Вход и выход — рабочий вариант итерации 2 без изменений: падение на 1.5 дневных ATR за 120 минут (не на открытии
сессии), вход на открытии следующей минуты, цель «середина падения» (половина пройденного за окно падения), иначе
закрытие дня, издержки 0.1% на сделку. Меняется только то, что нужно уточнению:

* **сетка аварийных стопов** — «нет», 1 / 2 / 3 / 4 / 5 дневных ATR от входа и 3 / 5 / 8 % от входа (в итерации 3 были
  1–3 ATR и проценты под плечо: 20 / 10 / 4 / 2 / 1%). Отметку 1 ATR и 4% оставляем, чтобы сверяться с итерацией 3;
* **худшая точка внутри сделки** — насколько глубоко цена уходила против нас от входа. Считается два раза:
  `mae_exit` — до выхода сделки без стопа (столько риска сделка несёт на деле) и `mae_day` — до конца дня (сколько
  она несла бы, если бы цель не сработала). В дневных ATR и в процентах от входа — чтобы ответить, на какой отметке
  стоп вообще может что-то срезать;
* **лучшая точка внутри сделки** (`mfe_day`) — чтобы видеть, что стоп отрезает: сделки, которые после провала всё
  равно доходили до цели.

Признаки, уровни, лента и свечи для картинок не пересчитываются — они есть в data/derived/h96_3 с итерации 3.

Память: минутки читаются куском по 400 тыс. строк, по одной бумаге за процесс (на машине свободно 1–2 ГБ).

    scripts/h96_4_crash_buy.py --tk SBER     # сделки одной бумаги → data/derived/h96_4/<бумага>.parquet
    scripts/h96_4_crash_buy.py               # все 21 инструмент по очереди
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import h96_crash_buy as H1  # noqa: E402
import h96_2_crash_buy as H2  # noqa: E402

DER = ROOT / "data" / "derived" / "h96_4"

TICKERS = H2.UNIVERSE                       # 19 акций набора S42/H40 + фьючерсы золота и серебра
K, WIN = 1.5, 120                           # рабочий вариант итерации 2
COST = H1.COST
STOPS_ATR = {"1 ATR": 1.0, "2 ATR": 2.0, "3 ATR": 3.0, "4 ATR": 4.0, "5 ATR": 5.0}
STOPS_PCT = {"3%": 3.0, "4%": 4.0, "5%": 5.0, "8%": 8.0}
EXITS = ("середина падения", "закрытие дня")


def trades_for(tk: str) -> pd.DataFrame:
    d = H2.load(tk)
    ad = H1.atr_daily(d)
    tn = d["time"].to_numpy()
    o, h, l, c = (d[x].to_numpy() for x in ("open", "high", "low", "close"))
    day = d["time"].dt.normalize().to_numpy()
    last_idx = pd.Series(np.arange(len(d))).groupby(day).transform("max").to_numpy()
    rows = []
    ev = H2.events(d, ad, K, WIN)
    for e in ev:
        i, i0 = e["i"], e["i0"]
        j0 = i + 1
        if j0 >= len(d) or day[j0] != day[i]:
            continue
        last = int(last_idx[i])
        if j0 > last:
            continue
        pe, atr, p0 = float(o[j0]), float(ad[i]), float(c[i0])
        if not np.isfinite(atr) or atr <= 0:
            continue
        mid = (p0 + float(c[i])) / 2
        base = {"tk": tk, "t_sig": pd.Timestamp(tn[i]), "t_in": pd.Timestamp(tn[j0]),
                "year": int(pd.Timestamp(tn[i]).year), "hour": int(pd.Timestamp(tn[i]).hour),
                "move_pct": (float(c[i]) / p0 - 1) * 100, "atr_pct": atr / float(c[i]) * 100,
                "entry": pe, "p0": p0, "mid": mid, "atr": atr,
                "low_win": float(l[i0:i + 1].min())}
        # худшая и лучшая точка внутри дня — общие для всех вариантов стопа
        lo_day, hi_day = float(l[j0:last + 1].min()), float(h[j0:last + 1].max())
        base["mae_day_pct"] = (pe - lo_day) / pe * 100
        base["mae_day_atr"] = (pe - lo_day) / atr
        base["mfe_day_pct"] = (hi_day - pe) / pe * 100
        variants = [("нет", None)] + [(name, pe - m * atr) for name, m in STOPS_ATR.items()] \
            + [(name, pe * (1 - x / 100)) for name, x in STOPS_PCT.items()]
        for ex in EXITS:
            target = mid if ex == "середина падения" else None
            # сначала сделка без стопа — по ней считаем худшую точку внутри сделки
            j_free, px_free, why_free = H1.walk(o, h, l, c, j0, last, pe, 1, None, target)
            lo_exit = float(l[j0:j_free + 1].min())
            mae_exit_pct = (pe - lo_exit) / pe * 100
            mae_exit_atr = (pe - lo_exit) / atr
            for st, stop in variants:
                if stop is not None and stop >= pe:
                    stop = None                 # стоп задет уже на входе — считаем без стопа
                j, px, why = H1.walk(o, h, l, c, j0, last, pe, 1, stop, target)
                if why == "время":
                    why = "закрытие дня"
                rows.append({**base, "stop": st, "exit": ex, "t_out": pd.Timestamp(tn[j]), "px_out": float(px),
                             "ret": (px / pe - 1) * 100 - COST, "why": why,
                             "stop_px": np.nan if stop is None else float(stop),
                             "mae_exit_pct": mae_exit_pct, "mae_exit_atr": mae_exit_atr,
                             "ret_free": (px_free / pe - 1) * 100 - COST, "why_free": why_free,
                             "mins": int((tn[j] - tn[j0]).astype("timedelta64[m]").astype(np.int64))})
    t = pd.DataFrame(rows)
    t = t[t["year"] >= 2016].reset_index(drop=True)
    DER.mkdir(parents=True, exist_ok=True)
    t.to_parquet(DER / f"{tk}.parquet", index=False)
    n = t[(t["stop"] == "нет") & (t["exit"] == "середина падения")].shape[0]
    print(f"{tk}: случаев {len(ev)}, сделок {n}, строк {len(t)}, минут {len(d)}, "
          f"{d['time'].min():%d.%m.%Y}–{d['time'].max():%d.%m.%Y}", flush=True)
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tk")
    a = ap.parse_args()
    for tk in ([a.tk] if a.tk else TICKERS):
        trades_for(tk)


if __name__ == "__main__":
    main()
