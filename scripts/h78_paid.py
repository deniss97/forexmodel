"""H78, разведка по платному каналу (материалы Тимура 07.12): сделки автора по реальным минуткам Мосбиржи.

Вход — журнал действий автора `legs.csv` (собран вручную из расшифровки скриншотов и записи экрана канала; содержимое
канала частное — журнал и подробный отчёт лежат в reports/h78_paid/, в git не попадают) и минутки ISS за 12.2025–04.2026
в data/raw/moex_vadya/<ТИКЕР>_1m.csv (scripts/moex_data.py candles).

Что считается:
  1. Часовой пояс постов: совпадают ли названные автором цены с диапазоном минуток около времени поста (сдвиги −4…+4 ч).
  2. Каждая сделка по реальным ценам: «как автор» — закрытие минуты поста; «как подписчик» — открытие минуты через
     1 / 5 / 15 / 60 минут после поста. Позиция — по долям: добавления по количеству, «половину» — доля остатка.
     Издержки 0.05% на сторону. Сделки без закрытия — отдельно, в итог не входят.
  3. Итог, выигрышей, PF — всего, лонг и шорт отдельно; сверка знака с тем, что пишет сам автор («+1,5%», «−61к»).
  4. Скептик: 2000 наборов случайных входов — та же бумага, та же сторона, тот же срок удержания (в минутах торгов),
     вход в случайную минуту ±20 торговых дней от настоящего; и для шортов — итог за вычетом хода индекса (IMOEX).

    python scripts/h78_paid.py reports/h78_paid/legs.csv
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BARS = ROOT / "data" / "raw" / "moex_vadya"
BARS2 = ROOT / "data" / "raw" / "moex_vadya_2"         # с 15.09.2026 (докачка 18.12: сентябрь–декабрь)
OUT = ROOT / "reports" / "h78_paid"
COST = 0.05                                   # % на сторону
DELAYS = [1, 5, 15, 60]
LOT = {"GAZP": 10, "SBER": 1, "GMKN": 10, "AFLT": 10, "NLMK": 10, "MAGN": 10, "SGZH": 100, "VTBR": 1, "RTKMP": 10,
       "MTLR": 10, "CHMF": 1, "SMLT": 1, "T": 1, "LKOH": 1, "ROSN": 1, "YDEX": 1, "TATN": 1, "PIKK": 1, "NVTK": 1,
       "TRNFP": 1, "RNFT": 1, "MGNT": 1, "SIBN": 1, "VKCO": 1, "RAGR": 1, "EUTR": 1, "FESH": 1, "MXH6": 1, "VKH6": 1}
_cache: dict[str, pd.DataFrame] = {}


def bars(tk: str) -> pd.DataFrame | None:
    """Минутки бумаги: до 15.09.2026 — BARS, с 15.09 — BARS2 (докачка 18.12, обе папки — архив на Яндекс Диске)."""
    if tk not in _cache:
        fs = [f for f in (BARS / f"{tk}_1m.csv", BARS2 / f"{tk}_1m.csv") if f.exists()]
        if not fs:
            _cache[tk] = None
        else:
            d = pd.concat([pd.read_csv(f, usecols=["open", "close", "high", "low", "begin"]) for f in fs], ignore_index=True)
            d["begin"] = pd.to_datetime(d["begin"])
            _cache[tk] = d.drop_duplicates("begin", keep="last").sort_values("begin").reset_index(drop=True)
    return _cache[tk]


def num(s) -> float | None:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return None
    m = re.search(r"-?\d[\d\s]*[.,]?\d*", str(s).replace(" ", " "))
    return float(m.group(0).replace(" ", "").replace(",", ".")) if m else None


def px_author(d: pd.DataFrame, t: pd.Timestamp) -> tuple[float, int] | None:
    """Цена «как автор»: закрытие последней минуты не позже времени поста (пост пишут после сделки)."""
    i = int(d["begin"].searchsorted(t + pd.Timedelta(minutes=1))) - 1
    if i < 0 or (t - d["begin"].iat[i]) > pd.Timedelta(hours=16):
        return None
    return float(d["close"].iat[i]), i


def px_follow(d: pd.DataFrame, t: pd.Timestamp, delay: int) -> tuple[float, int] | None:
    """Цена «как подписчик»: открытие первой минуты не раньше, чем через delay минут после поста."""
    i = int(d["begin"].searchsorted(t + pd.Timedelta(minutes=delay)))
    if i >= len(d) or (d["begin"].iat[i] - t) > pd.Timedelta(days=4):
        return None
    return float(d["open"].iat[i]), i


def tz_check(legs: pd.DataFrame) -> pd.DataFrame:
    """Названные автором цены против минуток: для сдвига h — доля, где цена в диапазоне ±10 минут от поста (±0.2%)."""
    rows = []
    # названные цены и текущие цены со скриншотов (на скрине — цена в момент поста); «средняя» и расчётные — нет
    named = legs[legs["px"].notna() & legs["t"].notna() & ~legs["note"].fillna("").str.contains("средняя|расч")]
    for h in range(-4, 5):
        ok = n = 0
        for _, r in named.iterrows():
            d = bars(r["ticker"])
            if d is None:
                continue
            t = r["t"] + pd.Timedelta(hours=h)
            w = d[(d["begin"] >= t - pd.Timedelta(minutes=10)) & (d["begin"] <= t + pd.Timedelta(minutes=10))]
            if not len(w):
                continue
            n += 1
            ok += int(w["low"].min() * 0.998 <= r["px"] <= w["high"].max() * 1.002)
        rows.append({"сдвиг, ч": h, "цен сверено": n, "совпало": ok, "доля, %": round(ok / n * 100) if n else np.nan})
    return pd.DataFrame(rows)


def trade_return(g: pd.DataFrame, price) -> dict | None:
    """Доходность сделки по долям позиции. price(row) → (цена, индекс минуты) или None."""
    side = 1 if g["side"].iat[0] == "long" else -1
    pos = 0.0; cost_in = 0.0; got = 0.0; out_qty = 0.0; i0 = i1 = None
    unit_open = g["qty_unit"].iat[0]
    for _, r in g.iterrows():
        p = price(r)
        if p is None:
            return None
        px, i = p
        q = r["qty"]
        if r["action"] in ("open", "add"):
            if r["action"] == "add" and r["qty_unit"] != unit_open:
                q = q * (LOT.get(r["ticker"], 1) if r["qty_unit"] == "lots" else 1 / LOT.get(r["ticker"], 1))
            pos += q; cost_in += q * px
            i0 = i if i0 is None else i0
        else:
            if r["qty_unit"] == "all":
                q = pos
            elif r["qty_unit"] == "frac" or (q is not None and q <= 1):
                q = pos * (q or 0.5)
            elif r["qty_unit"] != unit_open:
                q = q * (LOT.get(r["ticker"], 1) if r["qty_unit"] == "lots" else 1 / LOT.get(r["ticker"], 1))
            q = min(q, pos)
            avg = cost_in / (pos + out_qty) if False else None
            got += q * px; out_qty += q; pos -= q
            i1 = i
    if out_qty <= 0 or pos > 1e-6 * max(out_qty, 1):
        return None
    entry = cost_in / out_qty
    ret = side * (got / out_qty / entry - 1) * 100 - 2 * COST
    return {"ret": ret, "i0": i0, "i1": i1}


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    if not len(r):
        return {"сделок": 0}
    win, loss = r[r > 0].sum(), -r[r < 0].sum()
    return {"сделок": len(r), "итог, %": round(r.sum(), 1), "выигрышей, %": round((r > 0).mean() * 100),
            "средняя, %": round(r.mean(), 2), "медиана, %": round(r.median(), 2),
            "PF": round(win / loss, 2) if loss > 0 else np.inf,
            "без 2 лучших, %": round(r.sort_values().iloc[:-2].sum(), 1) if len(r) > 2 else np.nan}


def random_sets(tr: pd.DataFrame, n: int = 2000, seed: int = 78) -> np.ndarray:
    """Средняя доходность сделки у n наборов случайных входов (та же бумага, сторона, срок в минутах торгов)."""
    rng = np.random.default_rng(seed)
    out = np.zeros(n)
    per = []
    for _, r in tr.iterrows():
        d = bars(r["ticker"])
        hold = int(r["i1"] - r["i0"])
        lo, hi = max(0, r["i0"] - 20 * 600), min(len(d) - 1 - hold, r["i0"] + 20 * 600)
        if hi <= lo:
            per.append(None); continue
        i = rng.integers(lo, hi, n)
        o, c = d["open"].to_numpy(), d["close"].to_numpy()
        per.append(r["sgn"] * (c[i + hold] / o[i] - 1) * 100 - 2 * COST)
    per = [p for p in per if p is not None]
    return np.mean(np.vstack(per), axis=0) if per else out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("legs")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    legs = pd.read_csv(a.legs, dtype=str)
    legs["t"] = pd.to_datetime(legs["dt"], errors="coerce")
    legs["qty"] = legs["qty"].map(num)
    legs["px"] = legs["px_stated"].map(num)
    missing = sorted({tk for tk in legs["ticker"] if bars(tk) is None})

    tz = tz_check(legs)
    best = tz.loc[tz["доля, %"].idxmax()] if tz["доля, %"].notna().any() else None
    zero = float(tz.loc[tz["сдвиг, ч"] == 0, "доля, %"].iat[0])
    shift = int(best["сдвиг, ч"]) if best is not None and best["доля, %"] > zero + 10 else 0   # сдвиг — только если явно лучше
    legs["t"] = legs["t"] + pd.Timedelta(hours=shift)

    rows, skipped = [], []
    for tid, g in legs.groupby("trade_id", sort=True):
        g = g.sort_values("t", kind="stable")
        tk, side = g["ticker"].iat[0], g["side"].iat[0]
        d = bars(tk)
        why = None
        if d is None:
            why = "нет минуток"
        elif g["t"].isna().any():
            why = "нет времени у части действий"
        elif g["action"].iat[-1] != "close":
            why = "нет закрытия"
        if why:
            skipped.append({"trade_id": tid, "ticker": tk, "side": side, "почему": why}); continue
        rec = {"trade_id": tid, "ticker": tk, "side": side, "sgn": 1 if side == "long" else -1,
               "open": g["t"].iat[0], "close": g["t"].iat[-1],
               "hold_h": (g["t"].iat[-1] - g["t"].iat[0]).total_seconds() / 3600,
               "low_conf": bool((g["conf"] == "low").any()),
               "stated": "; ".join(x for x in g["stated_pnl"].dropna().astype(str) if x.strip())}
        au = trade_return(g, lambda r: px_author(d, r["t"]))
        if au is None:
            skipped.append({"trade_id": tid, "ticker": tk, "side": side, "почему": "нет цен в минутках"}); continue
        rec.update({"ret_author": au["ret"], "i0": au["i0"], "i1": max(au["i1"], au["i0"] + 1)})
        for dl in DELAYS:
            fo = trade_return(g, lambda r, dl=dl: px_follow(d, r["t"], dl))
            rec[f"ret_{dl}m"] = fo["ret"] if fo else np.nan
        ix = bars("IMOEX")
        if ix is not None:
            p0, p1 = px_author(ix, rec["open"]), px_author(ix, rec["close"])
            rec["imoex"] = (p1[0] / p0[0] - 1) * 100 if p0 and p1 else np.nan
        rows.append(rec)
    tr = pd.DataFrame(rows)
    tr.to_csv(OUT / "trades.csv", index=False)
    pd.DataFrame(skipped).to_csv(OUT / "skipped.csv", index=False)

    res = {"shift_h": shift, "tz": tz.to_dict("records"), "missing_bars": missing, "skipped": skipped}
    tabs = {}
    for name, m in [("все", tr.index == tr.index), ("лонг", tr["side"] == "long"), ("шорт", tr["side"] == "short"),
                    ("без сомнительных (conf low)", ~tr["low_conf"])]:
        t = tr[m]
        tabs[name] = {"как автор (минута поста)": stats(t["ret_author"]),
                      **{f"подписчик +{dl} мин": stats(t[f"ret_{dl}m"]) for dl in DELAYS}}
    res["tables"] = tabs
    # сверка знака с тем, что пишет автор
    chk = []
    for _, r in tr.iterrows():
        s = r["stated"].lower()
        if not s:
            continue
        v = num(s.replace("−", "-").replace("–", "-"))
        sg = 0 if ("в 0" in s or "в ноль" in s or "копейк" in s) else (np.sign(v) if v else None)
        if sg is None:
            continue
        chk.append({"trade_id": r["trade_id"], "stated": r["stated"], "наш, %": round(r["ret_author"], 2),
                    "сошлось": (sg == 0 and abs(r["ret_author"]) < 0.6) or (sg != 0 and np.sign(r["ret_author"]) == sg)})
    res["stated_check"] = chk
    # скептик
    for name, m in [("все", tr.index == tr.index), ("лонг", tr["side"] == "long"), ("шорт", tr["side"] == "short")]:
        t = tr[m]
        if len(t) < 3:
            continue
        rnd = random_sets(t)
        res.setdefault("random", {})[name] = {"наша средняя, %": round(t["ret_author"].mean(), 3),
                                               "медиана случайных, %": round(float(np.median(rnd)), 3),
                                               "случайных лучше, %": round(float((rnd >= t["ret_author"].mean()).mean() * 100), 1)}
    if "imoex" in tr:
        ex = tr["ret_author"] - tr["sgn"] * tr["imoex"]
        res["vs_index"] = {k: stats(ex[tr["side"] == k]) for k in ("long", "short")}
        res["index_during"] = {k: round(float(tr.loc[tr["side"] == k, "imoex"].mean()), 3) for k in ("long", "short")}
    (OUT / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("shift_h", "missing_bars")}, ensure_ascii=False))
    print(tz.to_string(index=False))
    for k, v in tabs.items():
        print("\n==", k); print(pd.DataFrame(v).T.to_string())
    print("\nскептик:", json.dumps(res.get("random"), ensure_ascii=False))
    print("к индексу:", json.dumps(res.get("vs_index"), ensure_ascii=False), res.get("index_during"))
    print("сверка с автором:", sum(c["сошлось"] for c in chk), "из", len(chk))
    print("пропущено:", len(skipped), pd.DataFrame(skipped)["почему"].value_counts().to_dict() if skipped else {})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
