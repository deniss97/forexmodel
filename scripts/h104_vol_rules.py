"""H104 «Сочетание модели и стратегий»: прогноз волатильности как фильтр, размер позиции и ширина стопа для S42/S46/S48.

План подтверждён 27.11. Ответы автора: стратегии — S42, S46, S48 (кандидатов H101 не добавлять); периоды — как в
H96/H98 (выбор 2021–2023, проверка 2024–2026); решений по контуру не принимать, только рекомендации.

Что считается.
1. `vol` — модель волатильности на каждый рынок набора для запуска (серебро, золото, LKOH, GAZP, SBER). Цель та же,
   что в конвейере (forexmodel/models/volatility.py): средний истинный размах следующих H = 24 часов в % цены.
   Признаки — только прошлое (часовые индикаторы reports/night_search/feat + час суток и день недели).
   Чтобы прогноз не знал будущего ни в одной половине: на период выбора (2021–2023) модель учится на 2015–2020,
   на период проверки (2024–2026) — на 2021–2023; последние H баров обучающего куска выбрасываются (их цель
   заглядывает за границу). Наивный прогноз для сравнения — текущий ATR(14) в % цены.
2. `rules` — три правила из плана на готовых сделках журнала (S42, S46, S48; издержки и веса рынков — протокол
   журнала), каждое в двух вариантах: прогноз модели / наивный ATR:
     а) фильтр: не входить, когда ожидаемая волатильность ниже медианы обучающего куска;
     б) размер: size = медиана / ожидаемая волатильность в пределах 0.5–2 (одинаковый риск на сделку, как в S44);
     в) стоп: та же ширина стопа в прогнозных «ATR» вместо прошлого — пересчёт сделок часовым движком перебора
        (scripts/strategy_search.py) на тех же входах журнала.
3. `report` — таблицы, графики и docs/results/h104_model_strategies.md.

    scripts/memrun.sh --cap=1400 -- .venv/bin/python scripts/h104_vol_rules.py vol [--inst silver ...]
    scripts/memrun.sh --cap=1400 -- .venv/bin/python scripts/h104_vol_rules.py rules
    scripts/memrun.sh --cap=1400 -- .venv/bin/python scripts/h104_vol_rules.py report
"""
from __future__ import annotations

import argparse
import gc
import logging

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from experiments import ROOT  # noqa: E402

FEAT = ROOT / "reports" / "night_search" / "feat"
DER = ROOT / "data" / "derived" / "h104"
OUT = ROOT / "reports" / "h104"
DOCDIR = ROOT / "docs" / "results" / "h104"
DOC = ROOT / "docs" / "results" / "h104_model_strategies.md"

INSTS = ["silver", "gold", "lkoh", "gazp", "sber"]
NAMES = {"silver": "серебро", "gold": "золото", "lkoh": "LKOH", "gazp": "GAZP", "sber": "SBER"}
HORIZONS = (8, 24, 96)                            # горизонты цели, часов: 8 — как в конвейере (M12), 24 — день
H = 96                                            # рабочий горизонт: медиана длины сделки S42/S46/S48 — 81–122 ч
# куски истории: (обучение) → (прогноз); обе половины гипотезы считаются вне обучающих данных
HALVES = {"выбор 2021–2023": (("2015-01-01", "2021-01-01"), ("2021-01-01", "2024-01-01")),
          "проверка 2024–2026": (("2021-01-01", "2024-01-01"), ("2024-01-01", None))}
SEED = 42


# ─────────────────────────────── признаки и цель ───────────────────────────────
def frame(inst: str) -> tuple[pd.DataFrame, list[str]]:
    """Часовые свечи рынка и признаки для прогноза волатильности (только прошлое)."""
    d = pd.read_pickle(FEAT / f"{inst}.pkl")
    b, f = d["bars"], d["f"]
    c = b["close"].to_numpy(dtype=float)
    a14 = f["atr14"].astype(float)
    x = pd.DataFrame({"time": b["time"], "high": b["high"].astype(float), "low": b["low"].astype(float),
                      "close": c, "atr14_raw": a14})
    names: list[str] = []

    def add(name: str, v) -> None:
        x[name] = np.asarray(v, dtype=float)
        names.append(name)

    for p in (10, 14, 20, 22, 100):
        add(f"atr{p}_pct", f[f"atr{p}"] / c * 100)
    for p in (10, 14, 20):
        for w in (4, 6, 8):
            add(f"mv{p}_{w}", f[f"mv{p}_{w}"])
    for k in ("adx1h", "adx4h", "rsi14", "rsi2", "vr", "atrpct", "since_hi", "since_lo", "nr7", "nr4", "ib"):
        add(k, f[k])
    for lv in ("hi1", "lo1", "hi20", "lo20", "hi55", "lo55", "frac_hi", "frac_lo"):
        add(f"d_{lv}", (c - f[lv]) / a14)          # расстояние до уровня в ATR: не зависит от масштаба цены
    # истинный размах прошлого: средний TR за 6 / 24 / 72 часа в % цены — «наивный прогноз на разных окнах»
    high, low, close = x["high"], x["low"], x["close"]
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    for w in (6, 24, 72):
        add(f"rv{w}", tr.rolling(w).mean() / c * 100)
    add("rv24_72", x["rv24"] / x["rv72"])
    add("hour", b["time"].dt.hour)
    add("dow", b["time"].dt.dayofweek)
    return x, names


def train_predict(inst: str, hor: int) -> pd.DataFrame:
    """Прогноз волатильности на каждый бар обеих половин: модель (обучена строго на прошлом) и наивный ATR."""
    from forexmodel.config import VolatilityConfig
    from forexmodel.models.volatility import predict_volatility, train_volatility_model, volatility_target

    x, names = frame(inst)
    x["_vol_target"] = volatility_target(x, hor)   # цель считается на непрерывном ряде
    t = x["time"]
    out, q = [], []
    for half, ((ta, tb), (pa, pb)) in HALVES.items():
        tr = x[(t >= ta) & (t < tb)].reset_index(drop=True)
        # последние H баров обучения заглядывают за границу — цель убирается (как embargo в конвейере)
        tr.loc[tr.index[-hor:], "_vol_target"] = np.nan
        pr = x[(t >= pa) & ((t < pb) if pb else True)].reset_index(drop=True)
        cfg = VolatilityConfig(enabled=True, source="model", random_seed=SEED)
        vm = train_volatility_model(tr, names, cfg, hor, "atr14_raw")
        pred = predict_volatility(vm, pr, "atr14_raw")
        naive = (pr["atr14_raw"] / pr["close"] * 100).to_numpy(dtype=float)
        # опора правил: медиана величины на обучающем куске — известна в момент торговли
        tr_pred = predict_volatility(vm, tr, "atr14_raw")
        ref_m = float(np.nanmedian(tr_pred))
        ref_a = float(np.nanmedian(tr["atr14_raw"] / tr["close"] * 100))
        out.append(pd.DataFrame({"time": pr["time"], "half": half, "pred": pred, "naive": naive,
                                 "fact": pr["_vol_target"].to_numpy(dtype=float), "close": pr["close"],
                                 "atr14_raw": pr["atr14_raw"], "ref_model": ref_m, "ref_atr": ref_a}))
        row = {"инструмент": NAMES[inst], "горизонт": hor, "половина": half, "обучение": f"{ta[:4]}–{tb[:4]}",
               "баров обучения": int(tr["_vol_target"].notna().sum()), "баров прогноза": len(pr),
               "деревьев": vm.metrics.get("trees"), "опора модели, %": ref_m, "опора ATR, %": ref_a}
        fin = np.isfinite(pred) & np.isfinite(pr["_vol_target"].to_numpy(dtype=float)) & np.isfinite(naive)
        y = pr["_vol_target"].to_numpy(dtype=float)
        for nm, p in (("модель", pred), ("ATR", naive)):
            row[f"корр. log, {nm}"] = float(np.corrcoef(np.log(p[fin]), np.log(y[fin]))[0, 1])
            row[f"ошибка, {nm}"] = float(np.mean(np.abs(p[fin] - y[fin]) / y[fin]))
        q.append(row)
    DER.mkdir(parents=True, exist_ok=True)
    v = pd.concat(out, ignore_index=True)
    v.to_parquet(DER / f"vol_{inst}_h{hor}.parquet", index=False)
    print(pd.DataFrame(q)[["горизонт", "половина", "корр. log, модель", "корр. log, ATR"]].to_string(index=False), flush=True)
    return pd.DataFrame(q)


def cmd_vol(insts: list[str], horizons: list[int]) -> int:
    logging.disable(logging.WARNING)
    rows = []
    for inst in insts:
        for hor in horizons:
            print(f"[{inst}] модель волатильности, горизонт {hor} ч", flush=True)
            rows.append(train_predict(inst, hor))
            gc.collect()
    q = pd.concat(rows, ignore_index=True)
    DER.mkdir(parents=True, exist_ok=True)
    p = DER / "quality.csv"
    if p.exists():                                  # горизонты и рынки считаются по частям — память
        q = pd.concat([pd.read_csv(p), q], ignore_index=True)
    q = q.drop_duplicates(["инструмент", "горизонт", "половина"], keep="last")
    q.sort_values(["горизонт", "инструмент", "половина"]).to_csv(p, index=False)
    return 0


# ─────────────────────────────── правила на сделках ───────────────────────────────
STRATS = ["S42", "S46", "S48"]
SRC = {"модель": ("pred", "ref_model"), "ATR": ("naive", "ref_atr")}
LO, HI = 0.5, 2.0                                  # пределы размера, как в S44 (scripts/vol_sizing.py)
METRIC_COLS = ["сделок", "итог", "PF", "без_2_лучших", "просадка", "t", "лет_в_плюсе", "ожидание"]


def journal_trades(code: str) -> pd.DataFrame:
    """Сделки стратегии по протоколу журнала (издержки и веса рынков — как в docs/experiments)."""
    from experiments import load_catalog, load_trades

    _, exps = load_catalog()
    t = load_trades(exps[code])
    if "size" not in t:
        t["size"] = 1.0
    return t


def attach(t: pd.DataFrame, hor: int = H) -> pd.DataFrame:
    """К каждой сделке — прогноз волатильности и наивный ATR на баре сигнала (вход = бар сигнала + 61 мин)."""
    parts = []
    for inst, g in t.groupby("instrument", sort=False):
        v = pd.read_parquet(DER / f"vol_{inst}_h{hor}.parquet").sort_values("time")
        v = v[["time", "half", "pred", "naive", "fact", "ref_model", "ref_atr"]]
        g = g.sort_values("open_dt").copy()
        g["bar"] = g["open_dt"] - pd.Timedelta(minutes=61)
        m = pd.merge_asof(g, v, left_on="bar", right_on="time", direction="backward",
                          tolerance=pd.Timedelta(hours=72))
        parts.append(m)
    out = pd.concat(parts, ignore_index=True)
    out["точный бар"] = out["bar"] == out["time"]
    return out


def variants(t: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Исходная стратегия и шесть вариантов правил: фильтр и размер, каждый на прогнозе модели и на ATR."""
    out = {"исходная": t}
    for src, (col, ref) in SRC.items():
        v, r = t[col].to_numpy(dtype=float), t[ref].to_numpy(dtype=float)
        out[f"фильтр · {src}"] = t[v >= r].copy()
        size = np.clip(r / v, LO, HI)
        x = t.copy()
        x["profit_pct"] = x["profit_pct"] / x["size"].to_numpy(dtype=float) * size
        x["size"] = size
        out[f"размер · {src}"] = x
    return out


def table(parts: dict[str, pd.DataFrame], code: str, rule: str = "") -> pd.DataFrame:
    """Метрики журнала по каждой половине гипотезы."""
    from forexmodel.evaluation.experiments import metrics

    rows = []
    for name, x in parts.items():
        for half in HALVES:
            m = metrics(x[x["half"] == half], INSTS, period="всё")
            rows.append({"стратегия": code, "вариант": name, "половина": half,
                         **{k: m.get(k) for k in METRIC_COLS}, "ср. размер": float(x[x["half"] == half]["size"].mean())})
    d = pd.DataFrame(rows)
    return d if not rule else d.assign(правило=rule)


def cmd_rules() -> int:
    logging.disable(logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    tabs, keep = [], []
    for code in STRATS:
        t = attach(journal_trades(code))
        n0 = len(t)
        t = t[t["half"].notna() & t["pred"].notna() & (t["pred"] > 0) & (t["naive"] > 0)].copy()
        print(f"[{code}] сделок всего {n0}, с прогнозом (2021+) {len(t)}; бар сигнала найден точно: "
              f"{t['точный бар'].mean():.0%}", flush=True)
        print(t.groupby("half").size().to_string(), flush=True)
        t["стратегия"] = code
        keep.append(t)
        tabs.append(table(variants(t), code))
    T = pd.concat(keep, ignore_index=True)
    T.to_pickle(OUT / "trades.pkl")
    tab = pd.concat(tabs, ignore_index=True)
    tab.to_csv(OUT / "rules_ab.csv", index=False)
    pd.set_option("display.width", 250)
    print(tab.round(2).to_string(index=False), flush=True)
    return 0


# ─────────────────────────────── правило «стоп в прогнозных ATR» ───────────────────────────────
# Правило меняет только ширину стопа, поэтому путь сделки пересчитывается часовым движком перебора
# (scripts/strategy_search.py, сверен с минутным симулятором) на тех же входах, что в журнале.
PRM = {"S42": {"exit": "трейлинг 6", "atr": 14, "size": "1"},            # стоп и трейлинг 6 ATR14, активация 3
       "S46": {"exit": "Supertrend 4ч · стоп 3", "atr": 20, "size": "по риску"},
       "S48": {"exit": "Дончиан 20 дней · стоп 3", "atr": 10, "size": "1"}}
KIND = {0: "stop_loss", 1: "take_profit", 2: "timeout", 3: "signal"}


def engine_trades(ins, prm: dict, i: np.ndarray, s: np.ndarray, atr_over=None) -> pd.DataFrame:
    """Сделки движка на заданных входах; atr_over — чем мерить стоп вместо прошлого ATR (размер — всегда по настоящему)."""
    import strategy_search as ss

    p = ss.EXITS[prm["exit"]].get("atr", prm["atr"])
    saved = ins.atr[p]
    try:
        if atr_over is not None:
            ins.atr[p] = atr_over
        r = ss.simulate(ins, prm, i, s)
        k = ss.chain(r["i"], r["x"])
        r = {key: v[k] for key, v in r.items()}
    finally:
        ins.atr[p] = saved
    gross, entry = r["gross"], r["entry_px"]
    size = np.ones(len(gross))
    if prm["size"] == "по риску":                   # размер по настоящему ATR: правило меняет только стоп
        size = np.clip(ins.stop_med[p] / (saved[r["i"]] / entry), 0.25, 4.0)
    return pd.DataFrame({
        "signal_dt": pd.to_datetime(ins.t[r["i"]]), "open_dt": pd.to_datetime(r["t_entry"]),
        "close_dt": pd.to_datetime(r["t_exit"]), "side": np.where(r["s"] > 0, "buy", "sell"),
        "open_price": entry, "exit_price": r["exit_px"], "size": size, "gross_unit_pct": gross,
        "gross_pct": gross * size, "profit_pct": size * gross, "atr_at_entry": saved[r["i"]],
        "atr_stop": r["atr"], "exit_reason": [KIND[int(x)] for x in r["kind"]], "rollovers": r["nroll"]})


def pred_atr(inst: str, p: int, times: np.ndarray, close: np.ndarray, atr: np.ndarray) -> np.ndarray:
    """Прогноз волатильности в единицах ATR периода p: та же средняя ширина стопа, другая изменчивость во времени.

    Нормировка k — медиана ATR на обучающем куске, делённая на медиану прогноза там же (опора модели): обе
    величины известны в момент торговли, в прогнозном куске ничего не подсматривается.
    """
    idx = pd.to_datetime(times)
    a_pct = pd.Series(atr / close * 100, index=idx)
    pos = pd.Series(np.arange(len(times)), index=idx)
    out = np.full(len(times), np.nan)
    v = pd.read_parquet(DER / f"vol_{inst}_h{H}.parquet")
    for half, ((ta, tb), _) in HALVES.items():
        w = v[v["half"] == half]
        k = float(a_pct[(a_pct.index >= ta) & (a_pct.index < tb)].median()) / float(w["ref_model"].iloc[0])
        j = pos.reindex(pd.to_datetime(w["time"])).to_numpy().astype(int)
        out[j] = w["pred"].to_numpy() * k / 100 * close[j]
    return out


def stop_rule(code: str, t: pd.DataFrame) -> pd.DataFrame:
    """Сделки стратегии со стопом по прошлому ATR (движок) и со стопом в прогнозных ATR — по всем рынкам."""
    import strategy_search as ss

    from forexmodel.evaluation.experiments import standardize
    from forexmodel.simulation.costs import profile_entry, recost

    prm, out = PRM[code], []
    p = ss.EXITS[prm["exit"]].get("atr", prm["atr"])
    for inst in INSTS:
        g = t[t["instrument"] == inst]
        ins = ss.Inst(inst)
        tt = ins.t
        bar = (g["open_dt"] - pd.Timedelta(minutes=61)).to_numpy()
        idx = np.searchsorted(tt, bar, side="right") - 1
        ok = (idx >= 0) & (tt[np.clip(idx, 0, ins.n - 1)] == bar)        # только входы, попавшие в бар один в один
        i, sd = idx[ok], np.where(g["side"].to_numpy()[ok] > 0, 1, -1)
        pred = pred_atr(inst, p, tt, ins.c, ins.atr[p])
        e = profile_entry(ROOT / "configs" / "costs" / "exchange.yaml", inst)
        for name, over in (("движок: прошлый ATR", None), ("стоп · модель", pred)):
            tr = engine_trades(ins, prm, i, sd, over)
            tr = recost(tr, e)
            x = standardize(tr, inst, f"{code}_{name}")
            x["вариант"], x["стратегия"] = name, code
            out.append(x)
        del ins
        gc.collect()
    r = pd.concat(out, ignore_index=True)
    r["half"] = np.where(r["open_dt"] < HALVES["проверка 2024–2026"][1][0], list(HALVES)[0], list(HALVES)[1])
    return r


def cmd_stops() -> int:
    logging.disable(logging.WARNING)
    T = pd.read_pickle(OUT / "trades.pkl")
    rows, keep = [], []
    for code in STRATS:
        t = T[T["стратегия"] == code]
        r = stop_rule(code, t)
        keep.append(r)
        parts = {"исходная": t}
        for name, g in r.groupby("вариант", sort=False):
            parts[name] = g
        tab = table(parts, code)
        rows.append(tab)
        print(tab.round(2).to_string(index=False), flush=True)
    pd.concat(keep, ignore_index=True).to_pickle(OUT / "stop_trades.pkl")
    pd.concat(rows, ignore_index=True).to_csv(OUT / "rules_c.csv", index=False)
    return 0


# ─────────────────────────────── качество прогноза ───────────────────────────────
def quality() -> pd.DataFrame:
    """Корреляция log прогноза с log факта и средняя относительная ошибка — по сохранённым прогнозам."""
    rows = []
    for inst in INSTS:
        for hor in HORIZONS:
            f = DER / f"vol_{inst}_h{hor}.parquet"
            if not f.exists():
                continue
            v = pd.read_parquet(f)
            for half, g in v.groupby("half", sort=False):
                y, pm, pa = (g[k].to_numpy(dtype=float) for k in ("fact", "pred", "naive"))
                row = {"инструмент": NAMES[inst], "горизонт": hor, "половина": half, "баров": len(g)}
                ok0 = np.isfinite(y) & (y > 0)
                row["баров с ATR = 0"] = int((ok0 & ~(pa > 0)).sum())
                for nm, pv in (("модель", pm), ("ATR", pa)):
                    ok = ok0 & np.isfinite(pv) & (pv > 0)
                    row[f"корр. log, {nm}"] = float(np.corrcoef(np.log(pv[ok]), np.log(y[ok]))[0, 1])
                    row[f"ошибка, {nm}"] = float(np.mean(np.abs(pv[ok] - y[ok]) / y[ok]))
                rows.append(row)
    q = pd.DataFrame(rows).sort_values(["горизонт", "инструмент", "половина"])
    q.to_csv(DER / "quality.csv", index=False)
    return q


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["vol", "quality", "rules", "stops", "report"])
    ap.add_argument("--inst", nargs="*", default=INSTS)
    ap.add_argument("--hor", nargs="*", type=int, default=list(HORIZONS))
    a = ap.parse_args(argv)
    if a.cmd == "vol":
        return cmd_vol(a.inst, a.hor)
    if a.cmd == "rules":
        return cmd_rules()
    if a.cmd == "stops":
        return cmd_stops()
    if a.cmd == "quality":
        q = quality()
        pd.set_option("display.width", 200)
        print(q.round(3).to_string(index=False))
        return 0
    print("ещё не готово")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
