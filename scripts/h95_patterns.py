"""H95: торговля фигур из разметки Тимура как сигнала (план подтверждён в банке 13.12).

Разметка — код автора `docs/timur/2026-11-15/chart_patterns.py` как есть, настройки по умолчанию, часовые свечи
2015–2026 (созвон 23.11: на дневках по фигуре ~50 примеров, фигуры размечаются и на часе). Инструменты — 19 акций
Мосбиржи, как в H74, плюс золото и серебро на фьючерсах Мосбиржи (ответ Тимура в плане).

Что здесь сделано против H74, где у кода нашлось заглядывание вперёд:
  * вход — не раньше, чем фигура видна: бар max(пробой, known_at), сделка по открытию следующего часа;
  * дубли перекрывающихся фигур убираются причинно: из группы остаётся та, чей вход случился раньше (у автора
    dedup оставляет лучшую по оценке, глядя на всю историю);
  * для контроля считается «нечестный» вариант — вход на баре пробоя и dedup автора.

Выходы — три варианта из плана (ответ Тимура «посчитай все три»):
  цель    — классическая цель на высоту фигуры, стоп за противоположный край (цель и стоп даёт сам код автора);
  ATR     — стоп и трейлинг 6 ATR с активацией после 3 ATR, не дольше 240 ч (как у S42);
  время   — выход через 24 ч и через 72 ч (в H74 эффект у треугольников держался 24 ч, у перевёрнутой Г-и-П — 72 ч).
Выбор варианта и набора фигур — на 2021–2023, проверка — на 2024–2026 (ответ Тимура).

Сделки считает движок перебора (scripts/strategy_search.simulate), которым посчитаны S45–S48: те же часовые свечи
с поправкой на дивиденды, издержки биржи, стоп по гэпу, перенос позиции. Вариант «цель» движок не умеет (у него
стоп и цель в ATR, одинаковые для всех сделок), поэтому для него здесь свой векторный расчёт по тем же правилам.

    python scripts/h95_patterns.py detect [инструменты]   # разметка → data/derived/h95/<инструмент>.parquet
    python scripts/h95_patterns.py trades [инструменты]   # сделки всех вариантов → data/derived/h95/<инстр>_trades.parquet
    python scripts/h95_patterns.py report                 # таблицы, графики, docs/results/h95_patterns.md
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "docs" / "timur" / "2026-11-15"))

import chart_patterns as cp  # noqa: E402

DER = ROOT / "data" / "derived" / "h95"
OUT = ROOT / "docs" / "results" / "h95_patterns"
DOC = ROOT / "docs" / "results" / "h95_patterns.md"

STOCKS = ["sber", "gazp", "lkoh", "tatn", "nvtk", "gmkn", "rosn", "vtbr", "plzl", "sngsp", "irao", "chmf", "nlmk",
          "magn", "rtkm", "trnfp", "aflt", "alrs", "afks"]
METALS = ["goldfut", "silvfut"]
INSTRUMENTS = STOCKS + METALS
FEATS = {**{i: "night_search" for i in ("sber", "gazp", "lkoh")},
         **{i: "new_stocks" for i in STOCKS[3:]}, **{i: "metals_futures" for i in METALS}}

# периоды протокола — по ответу автора в плане
SEL = (pd.Timestamp("2021-01-01"), pd.Timestamp("2024-01-01"))
TEST = (pd.Timestamp("2024-01-01"), None)
MAX_HOLD = 240                       # потолок удержания, как у всех наших стратегий
PAT_COLS = ["name", "name_ru", "direction", "score", "scale", "status", "start_idx", "end_idx", "known_at",
            "breakout_idx", "target", "stop", "pivot_idx", "pivot_price"]

EXITS = {"цель": None,                                                   # считается отдельно
         "ATR 6/6": dict(sl=6.0, trail=6.0, act=3.0, H=MAX_HOLD),
         "время 24 ч": dict(sl=100.0, H=24),
         "время 72 ч": dict(sl=100.0, H=72)}


# ─────────────────────────────────── разметка ───────────────────────────────────

def bars(inst: str) -> pd.DataFrame:
    """Часовые свечи инструмента из кеша движка перебора (те же, по которым считаются S42, S45–S48)."""
    d = pd.read_pickle(ROOT / "reports" / FEATS[inst] / "feat" / f"{inst}.pkl")["bars"]
    return d[["time", "open", "high", "low", "close"]].reset_index(drop=True)


def detect(inst: str) -> pd.DataFrame:
    """Все фигуры-кандидаты кодом автора без его dedup (dedup_iou=1.01 ничего не выбрасывает): дубли убираются
    позже причинно, по времени появления, а не по лучшей оценке на всей истории."""
    b = bars(inst)
    df = b.set_index("time")[["open", "high", "low", "close"]]
    pats = cp.detect_patterns(df, cp.Config(dedup_iou=1.01))
    rows = [{"name": p.name, "name_ru": p.name_ru, "direction": p.direction, "score": p.score, "scale": p.scale,
             "status": p.status, "start_idx": p.start_idx, "end_idx": p.end_idx,
             "known_at": -1 if p.known_at is None else p.known_at,
             "breakout_idx": -1 if p.breakout_idx is None else p.breakout_idx,
             "target": np.nan if p.target is None else p.target, "stop": np.nan if p.stop is None else p.stop,
             "pivot_idx": ";".join(str(i) for i in p.pivot_idx),
             "pivot_price": ";".join(f"{v:.6g}" for v in p.pivot_price)} for p in pats]
    a = pd.DataFrame(rows, columns=PAT_COLS)
    DER.mkdir(parents=True, exist_ok=True)
    a.to_parquet(DER / f"{inst}.parquet", index=False)
    conf = int((a["status"] == "confirmed").sum())
    print(f"[{inst}] {len(df)} часов, {len(a)} фигур-кандидатов, {conf} с пробоем", flush=True)
    return a


# ─────────────────────────────── отбор входов ───────────────────────────────

def _iou(s1, e1, s2, e2) -> float:
    inter = min(e1, e2) - max(s1, s2)
    return inter / max(max(e1, e2) - min(s1, s2), 1) if inter > 0 else 0.0


MODES = ("честно", "видна до пробоя", "с заглядыванием")


def pick(a: pd.DataFrame, mode: str, iou: float = 0.4) -> pd.DataFrame:
    """Фигуры, по которым открывается сделка, и бар сигнала.

    «честно»          — вход max(пробой, known_at), дубли убираются по времени появления (ничего из будущего);
    «видна до пробоя» — то же, но только фигуры, которые были видны уже к пробою (known_at ≤ пробой): вход на пробое,
                        без опоздания на подтверждение последнего экстремума;
    «с заглядыванием» — вход на баре пробоя у всех фигур и dedup автора (лучшая по оценке на всей истории) — контроль.
    """
    c = a[(a["status"] == "confirmed") & (a["breakout_idx"] >= 0) & (a["direction"] != 0)].copy()
    if mode == "честно":
        c = c[c["known_at"] >= 0]
        c["signal_idx"] = np.maximum(c["breakout_idx"], c["known_at"])
        c = c.sort_values(["signal_idx", "score"], ascending=[True, False])
    elif mode == "видна до пробоя":
        c = c[(c["known_at"] >= 0) & (c["known_at"] <= c["breakout_idx"])]
        c["signal_idx"] = c["breakout_idx"]
        c = c.sort_values(["signal_idx", "score"], ascending=[True, False])
    else:
        c["signal_idx"] = c["breakout_idx"]
        c = c.sort_values("score", ascending=False)
    kept, seen = [], {}
    for r in c.itertuples():
        g = cp.GROUP[r.name]
        if all(_iou(r.start_idx, r.end_idx, s, e) < iou for s, e in seen.get(g, ())):
            kept.append(r.Index)
            seen.setdefault(g, []).append((r.start_idx, r.end_idx))
    return c.loc[kept].sort_values("signal_idx")


# ──────────────────────────────── сделки ────────────────────────────────

def sim_target(ins, i: np.ndarray, s: np.ndarray, tgt: np.ndarray, stp: np.ndarray, width: np.ndarray) -> dict:
    """Вариант «цель»: у каждой сделки свои цель и стоп (их даёт код автора), горизонт — 2 ширины фигуры, но не
    дольше 240 ч. Правила те же, что у движка перебора: вход по открытию следующего часа, стоп по гэпу (хуже из
    открытия и уровня), при стопе и цели в одном часе — стоп, выход по сроку — по открытию следующего часа."""
    e = i + 1
    A = ins.atr[14][i]
    H = np.minimum(np.maximum(width, 5) * int(cp.Config().eval_horizon_mult), MAX_HOLD).astype(int)
    keep = np.isfinite(A) & (A > 0) & np.isfinite(tgt) & np.isfinite(stp) & (e + 1 < ins.n)
    i, s, tgt, stp, A, H, e = (v[keep] for v in (i, s, tgt, stp, A, H, e))
    if not len(i):
        return {k: np.zeros(0) for k in ("i", "s", "x", "net", "gross", "size", "kind", "t_entry", "t_exit",
                                         "entry_px", "exit_px", "atr", "nroll")}
    last = np.minimum(e + H, ins.n - 1) - e                     # последний бар сделки
    W = int(last.max()) + 1
    idx = np.minimum(e[:, None] + np.arange(W)[None, :], ins.n - 1)
    valid = (np.arange(W)[None, :] <= last[:, None])
    sg = s[:, None].astype(float)
    Hh = np.where(sg > 0, ins.h[idx], -ins.l[idx])
    Ll = np.where(sg > 0, ins.l[idx], -ins.h[idx])
    O, C = sg * ins.o[idx], sg * ins.c[idx]
    entry = O[:, 0]
    stop, target = s * stp, s * tgt                              # зеркало для шорта, как в движке
    jS = np.where((Ll <= stop[:, None]) & valid, 1, 0)
    jT = np.where((Hh >= target[:, None]) & valid, 1, 0)
    jS = np.where(jS.any(axis=1), jS.argmax(axis=1), 10 ** 9)
    jT = np.where(jT.any(axis=1), jT.argmax(axis=1), 10 ** 9)
    kind = np.argmin(np.stack([jS + 0.5, jT + 0.5 + 1e-3, last + 1.0]), axis=0)   # 0 стоп, 1 цель, 2 срок
    rows = np.arange(len(i))
    jS_, jT_ = np.minimum(jS, W - 1), np.minimum(jT, W - 1)
    px = np.choose(kind, [np.minimum(O[rows, jS_], stop), np.maximum(O[rows, jT_], target), C[rows, last]])
    xbar = np.minimum(np.choose(kind, [e + jS_, e + jT_, e + last]), ins.n - 1)
    t_entry = ins.t[e] + np.timedelta64(1, "m")
    t_exit = np.choose(kind, [ins.t[np.minimum(e + jS_, ins.n - 1)] + np.timedelta64(59, "m"),
                              ins.t[np.minimum(e + jT_, ins.n - 1)] + np.timedelta64(59, "m"),
                              ins.t[np.minimum(e + last, ins.n - 1)] + np.timedelta64(60, "m")])
    gross = (px - entry) / np.abs(entry) * 100
    nroll = ins.rollovers(t_entry, t_exit)
    swap = np.where(s > 0, ins.swap[1], ins.swap[-1]) * nroll
    size = np.ones(len(i))
    return {"i": i, "s": s, "x": xbar, "net": size * (gross - ins.spread + swap), "gross": gross, "size": size,
            "kind": kind, "t_entry": t_entry, "t_exit": t_exit, "entry_px": np.abs(entry), "exit_px": np.abs(px),
            "atr": A, "nroll": nroll}


KIND_T = {0: "stop_loss", 1: "take_profit", 2: "timeout"}
KIND_E = {0: "stop_loss", 1: "take_profit", 2: "timeout", 3: "signal"}


def frame(ins, r: dict, pat: pd.DataFrame, kinds: dict) -> pd.DataFrame:
    import strategy_search as ss

    k = ss.chain(r["i"], r["x"])
    r = {key: np.asarray(v)[k] for key, v in r.items()}
    g = r["gross"]
    out = pd.DataFrame({
        "signal_dt": pd.to_datetime(ins.t[r["i"]]), "open_dt": pd.to_datetime(r["t_entry"]),
        "close_dt": pd.to_datetime(r["t_exit"]), "side": np.where(r["s"] > 0, "buy", "sell"),
        "open_price": r["entry_px"], "exit_price": r["exit_px"], "size": r["size"],
        "gross_unit_pct": g, "gross_pct": g * r["size"], "profit_pct": r["net"],
        "exit_reason": [kinds[int(x)] for x in r["kind"]], "atr_at_entry": r["atr"], "rollovers": r["nroll"]})
    out["signal_idx"] = r["i"]
    m = pat.set_index("signal_idx")[["name_ru", "score"]]
    m = m[~m.index.duplicated()]
    out["фигура"] = m["name_ru"].reindex(r["i"]).to_numpy()
    out["оценка"] = m["score"].reindex(r["i"]).to_numpy()
    return out


def setup() -> None:
    """Новые бумаги и фьючерсы — в словари движка перебора (как в new_stocks и metals_futures): издержки биржи,
    акции только в лонг там, где это решает load_inst. Сами модули движка не меняются."""
    import metals_futures as mf
    import new_stocks as ns

    ns.register()
    mf.register()


def trades(inst: str) -> pd.DataFrame:
    import iterator_walkthrough as iw
    import strategy_search as ss

    setup()
    ss.FEAT = ROOT / "reports" / FEATS[inst] / "feat"
    ins = iw.load_inst(inst)
    a = pd.read_parquet(DER / f"{inst}.parquet")
    parts = []
    for dedup in MODES:
        p = pick(a, dedup)
        if dedup == "честно":
            p.assign(инструмент=inst).to_parquet(DER / f"{inst}_picks.parquet", index=False)
        for side_mode in ("все", "только лонг"):
            q = p if side_mode == "все" else p[p["direction"] > 0]
            i = q["signal_idx"].to_numpy(int)
            s = q["direction"].to_numpy(int)
            ok = ins.ok[i] & (i + 2 < ins.n)
            i, s, q = i[ok], s[ok], q[ok]
            if not len(i):
                continue
            for ex in EXITS:
                if ex == "цель":
                    r = sim_target(ins, i, s, q["target"].to_numpy(float), q["stop"].to_numpy(float),
                                   (q["end_idx"] - q["start_idx"]).to_numpy(int))
                    t = frame(ins, r, q, KIND_T) if len(r["i"]) else pd.DataFrame()
                else:
                    ss.EXITS[f"H95 {ex}"] = EXITS[ex]
                    r = ss.simulate(ins, {"exit": f"H95 {ex}", "atr": 14, "size": "1"}, i, s)
                    t = frame(ins, r, q, KIND_E) if len(r["i"]) else pd.DataFrame()
                if t.empty:
                    continue
                t.insert(0, "инструмент", inst)
                t.insert(1, "вход", dedup)
                t.insert(2, "направление", side_mode)
                t.insert(3, "выход", ex)
                parts.append(t)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    out.to_parquet(DER / f"{inst}_trades.parquet", index=False)
    n = out.groupby(["вход", "направление", "выход"]).size() if len(out) else []
    print(f"[{inst}] сделок: {len(out)}\n{n}", flush=True)
    del ins
    gc.collect()
    return out


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else ""
    which = [x for x in argv[1:] if x in INSTRUMENTS] or INSTRUMENTS
    if cmd == "detect":
        for inst in which:
            detect(inst)
            gc.collect()
        return 0
    if cmd == "trades":
        for inst in which:
            trades(inst)
        return 0
    if cmd == "report":
        from h95_report import report
        return report()
    print(__doc__)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
