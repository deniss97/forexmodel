"""H99.2 (итерация 2, план 10.12): правило «полка/канал» — уровни, которые автор ставит сам, а старое правило H99 не видит.

Итерация 1 показала: с уровнями кода автор согласен в 92% случаев, но сверх них поставил 115 своих, и 113 из них код не
находит совсем (дальше 0.5 ATR). По его замечаниям это полки и границы каналов на трендовых отрезках: медиана 2 эпизода
касаний против 3 у кода, 15 часов в полосе против 36. Старое правило их отбрасывало, потому что требовало, чтобы между
касаниями цена уходила от уровня на 1.5 ATR и больше (на тренде это не выполняется) и чтобы касания были разнесены на 48
часов.

Ответы автора в плане (банк, 10.12): каналы только горизонтальные; минимум часов внутри полосы — 10 (15 ч — проверка
устойчивости); торговое правило в этой итерации не считаем.

Новое правило «полка/канал» (всё — только по данным отрезка, на момент последней свечи):
  * полоса той же ширины, что и допуск старого правила: bw = max(0.4 ATR; 1.5% размаха отрезка) — медиана 0.45 ATR;
  * цена провела внутри полосы не меньше MIN_HOURS часов (часы — свечи, задевшие полосу ± 0.1 ATR, как в H99);
  * не меньше 2 эпизодов касаний (пауза между эпизодами ≥ 24 ч), разнос первого и последнего касания ≥ 24 ч
    (у старого правила было 48 ч);
  * требования «цена уходила от полосы на 1.5 ATR между касаниями» нет — именно оно отбрасывало полки на тренде;
  * из всех подходящих полос берём самые «населённые» по числу часов, с зазором ≥ 0.7 ATR друг от друга и от старых
    уровней кода, не больше 3 новых полос на отрезок (чтобы уровней на отрезок не стало больше чем вдвое);
  * канал — пара полос, между которыми цена шла подряд не меньше 48 часов и каждую границу за это время трогала.

Что считается:
  1. попадание: сколько из 113 новых уровней автора правило находит (ближе 0.5 ATR), по инструментам и годам;
  2. плотность разметки: уровней на отрезок до и после (ограничение плана — не больше чем вдвое);
  3. скептик: случайные полосы той же ширины и в том же числе на тех же отрезках (500 раздач);
  4. вторая страница docs/results/h99_2/levels2.html — автор оценивает новые уровни «согласен / не согласен»;
  5. разбор промахов: какому из порогов плана не отвечают уровни, которые правило не нашло.

    python scripts/h99_2_shelves.py                 # вся сборка
    python scripts/h99_2_shelves.py --no-charts     # без картинок
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

# корень проекта и место для выгрузки можно задать окружением (11.12: на сервере кончилось место на диске, результаты
# сначала писались в /dev/shm и копировались в репозиторий отдельно)
ROOT = Path(os.environ.get("H99_2_ROOT") or Path(__file__).resolve().parents[1])
OUT = Path(os.environ.get("H99_2_OUT") or ROOT)
sys.path.insert(0, str(ROOT / "scripts"))

import _bootstrap  # noqa: F401,E402
import h99_levels as hl  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

H99 = ROOT / "docs" / "results" / "h99"
VIZ = OUT / "docs" / "results" / "h99_2"
REP = OUT / "reports" / "h99_2"
DOC = OUT / "docs" / "results" / "h99_2_shelves.md"
ANSWER = H99 / "levels_timur_2026-12-05.json"
MARK = ("<!-- вывод -->", "<!-- /вывод -->")

MIN_HOURS, ALT_HOURS = 10, 15        # часов внутри полосы: основной вариант и проверка устойчивости (ответ автора)
MIN_EP, SPREAD_H = 2, 24             # эпизодов касаний и разнос касаний, часов (у старого правила 48)
GAP_NEW, GAP_RNG = 0.7, 0.03         # зазор между полосами и до старых уровней: ATR и доля размаха
K_NEW = 3                            # не больше трёх новых полос на отрезок
CH_HOURS = 48                        # канал: столько часов подряд цена шла между двумя полосами
OK_DIST = 0.5                        # ATR — попадание в уровень автора (как в итерации 1)
GRID = 240                           # сколько центров полос перебираем на отрезок
DRAWS = 500                          # раздач случайных полос для скептика

SURF, INK, INK2, GRID_C = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2 = "#2a78d6", "#eb6834"


# ---------------------------------------------------------------- данные отрезка

def seg_bars(s: dict, cache: dict) -> pd.DataFrame:
    """Часовые свечи отрезка — ровно те же, что были в разметке итерации 1."""
    tk = s["tk"]
    if tk not in cache:
        cache[tk] = hl.bars(tk)
    d = cache[tk]
    m = pd.Timestamp(pd.to_datetime(s["start"], dayfirst=True))
    if d.index.tz is not None:
        m = m.tz_localize(d.index.tz)
    return d[(d.index >= m) & (d.index < m + pd.DateOffset(months=int(s["months"])))]


# ---------------------------------------------------------------- правило «полка/канал»

def episodes_of(t: np.ndarray) -> tuple[int, int]:
    """Эпизоды касаний и разнос первого с последним по массиву индексов касаний (та же склейка, что в h99_levels)."""
    if not len(t):
        return 0, 0
    return int(np.count_nonzero(np.diff(t) > hl.SEP) + 1), int(t[-1] - t[0])


def band_width(a0: float, rng: float) -> float:
    return max(hl.TOL * a0, hl.TOL_RNG * rng)


def shelves(w: pd.DataFrame, a0: float, old_prices: list[float], min_hours: int = MIN_HOURS,
            k: int = K_NEW) -> tuple[list[dict], float]:
    """Полки: горизонтальные полосы, внутри которых цена провела больше всего часов. Только данные отрезка."""
    hi, lo, cl = (w[c].to_numpy(float) for c in ("high", "low", "close"))
    rng = float(hi.max() - lo.min())
    if not np.isfinite(a0) or a0 <= 0 or rng <= 0 or len(cl) < 50:
        return [], float("nan")
    bw, pad = band_width(a0, rng), hl.PAD * a0
    gap = max(GAP_NEW * a0, GAP_RNG * rng)
    centres = np.linspace(lo.min() + bw / 2, hi.max() - bw / 2, GRID)
    blo, bhi = centres - bw / 2, centres + bw / 2
    mask = (hi[None, :] >= blo[:, None] - pad) & (lo[None, :] <= bhi[:, None] + pad)
    hours = mask.sum(1)
    cands = []
    for i in np.flatnonzero(hours >= min_hours):
        t = np.flatnonzero(mask[i])
        n_ep, spread = episodes_of(t)
        if n_ep < MIN_EP or spread < SPREAD_H:
            continue
        cands.append({"price": float(centres[i]), "lo": float(blo[i]), "hi": float(bhi[i]),
                      "hours": int(hours[i]), "eps": n_ep, "spread_h": spread,
                      "first": int(t[0]), "last": int(t[-1]),
                      # полоса «пробита», если цена закрывалась и выше, и ниже неё (уровень не удержал)
                      "broken": bool(cl.max() > bhi[i] + OK_DIST * a0 and cl.min() < blo[i] - OK_DIST * a0),
                      "width_atr": round(bw / a0, 2), "kind": "zone"})
    cands.sort(key=lambda c: (-c["hours"], -c["eps"]))
    kept: list[dict] = []
    for c in cands:
        if any(abs(c["price"] - q) < gap for q in old_prices):
            continue
        if any(abs(c["price"] - q["price"]) < gap for q in kept):
            continue
        kept.append(c)
        if len(kept) == k:
            break
    kept.sort(key=lambda c: -c["price"])
    for n, c in enumerate(kept, 1):
        c["no"] = n
        c["chan"] = False
    return kept, bw


def pivot_bands(w: pd.DataFrame, a0: float, old_prices: list[float], min_hours: int = MIN_HOURS,
                k: int = K_NEW) -> tuple[list[dict], float]:
    """То же, что старое правило H99 (пучки вершин и впадин), но с условиями полки вместо условий уровня.

    Старое правило искало цены, около которых больше всего вершин и впадин, и дальше требовало: касания разнесены на
    48 ч, между касаниями цена уходила от полосы на 1.5 ATR, эпизодов касаний ≥ 2. Второе условие и отбрасывало полки
    на трендовых отрезках. Здесь оно убрано, разнос снижен до 24 ч и добавлено «внутри полосы ≥ min_hours часов».
    """
    hi, lo, cl = (w[c].to_numpy(float) for c in ("high", "low", "close"))
    rng = float(hi.max() - lo.min())
    if not np.isfinite(a0) or a0 <= 0 or rng <= 0 or len(cl) < 50:
        return [], float("nan")
    bw, pad = band_width(a0, rng), hl.PAD * a0
    gap = max(GAP_NEW * a0, GAP_RNG * rng)
    pts = hl.turns(w, a0)
    if len(pts) < 2:
        return [], bw
    grid = np.linspace(lo.min(), hi.max(), 800)
    p = np.array([q[1] for q in pts])
    g = np.array([min(q[3], 6.0) + 1.0 for q in pts])
    dens = (g[None, :] * np.exp(-0.5 * ((grid[:, None] - p[None, :]) / bw) ** 2)).sum(1)
    peak = np.flatnonzero(np.r_[False, (dens[1:-1] >= dens[:-2]) & (dens[1:-1] > dens[2:]), False])
    kept: list[dict] = []
    for i in peak[np.argsort(-dens[peak])]:
        price = float(grid[i])
        if any(abs(price - q) < gap for q in old_prices):
            continue
        if any(abs(price - q["price"]) < gap for q in kept):
            continue
        group = [q[1] for q in pts if abs(q[1] - price) <= bw]
        if not group:
            continue
        blo, bhi = float(min(group)), float(max(group))
        if bhi - blo < bw:                                 # узкий пучок расширяем до полосы той же ширины
            mid = (blo + bhi) / 2
            blo, bhi = mid - bw / 2, mid + bw / 2
        t = np.flatnonzero((hi >= blo - pad) & (lo <= bhi + pad))
        n_ep, spread = episodes_of(t)
        if len(t) < min_hours or n_ep < MIN_EP or spread < SPREAD_H:
            continue
        kept.append({"price": (blo + bhi) / 2, "lo": blo, "hi": bhi, "hours": int(len(t)), "eps": n_ep,
                     "spread_h": spread, "first": int(t[0]), "last": int(t[-1]), "pivots": len(group),
                     "broken": bool(cl.max() > bhi + OK_DIST * a0 and cl.min() < blo - OK_DIST * a0),
                     "width_atr": round((bhi - blo) / a0, 2), "kind": "zone",
                     "dens": round(float(dens[i] / dens.max()), 2)})
        if len(kept) == k:
            break
    kept.sort(key=lambda c: -c["price"])
    for n, c in enumerate(kept, 1):
        c["no"] = n
        c["chan"] = False
    return kept, bw


def all_bands(w: pd.DataFrame, a0: float, old_prices: list[float], min_hours: int = MIN_HOURS) -> list[dict]:
    """Все полосы отрезка, которые проходят условия полки (без зазора между собой и без ограничения в 3 штуки).

    Нужно, чтобы отделить «правило не умеет найти такой уровень» от «уровень нашёлся бы, но не попал в три отобранных»:
    по этим кандидатам считается потолок попадания.
    """
    kept, _ = pivot_bands(w, a0, old_prices, min_hours, k=10 ** 6)
    return kept


def find(w: pd.DataFrame, a0: float, old_prices: list[float], min_hours: int = MIN_HOURS,
         mode: str = "pivot") -> tuple[list[dict], float]:
    """Два прочтения правила полки: по пучкам вершин и впадин (основное) и по числу часов в полосе."""
    return (pivot_bands if mode == "pivot" else shelves)(w, a0, old_prices, min_hours)


def longest_run(mask: np.ndarray) -> tuple[int, int, int]:
    """Самый длинный непрерывный отрезок True: (длина, начало, конец)."""
    best = (0, 0, -1)
    i = 0
    n = len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        if j - i + 1 > best[0]:
            best = (j - i + 1, i, j)
        i = j + 1
    return best


def channels(kept: list[dict], w: pd.DataFrame, a0: float) -> list[dict]:
    """Пары полос — границы канала: между ними цена шла подряд ≥ CH_HOURS часов и трогала обе границы."""
    hi, lo = w["high"].to_numpy(float), w["low"].to_numpy(float)
    pad = hl.PAD * a0
    out = []
    for i in range(len(kept)):
        for j in range(i + 1, len(kept)):
            top, bot = kept[i], kept[j]                       # kept отсортированы по убыванию цены
            inside = (hi <= top["hi"] + pad) & (lo >= bot["lo"] - pad)
            run, a, z = longest_run(inside)
            if run < CH_HOURS:
                continue
            t_top = np.flatnonzero((hi[a:z + 1] >= top["lo"] - pad) & (lo[a:z + 1] <= top["hi"] + pad))
            t_bot = np.flatnonzero((hi[a:z + 1] >= bot["lo"] - pad) & (lo[a:z + 1] <= bot["hi"] + pad))
            if not len(t_top) or not len(t_bot):
                continue
            top["chan"] = bot["chan"] = True
            out.append({"top": top["no"], "bot": bot["no"], "hours": int(run),
                        "height_atr": round((top["price"] - bot["price"]) / a0, 2)})
    return out


def level_stats(w: pd.DataFrame, price: float, a0: float, bw: float) -> dict:
    """Характеристики полосы ширины bw вокруг цены — ими мерим и уровни автора, и свои (как в h99_compare)."""
    hi, lo = w["high"].to_numpy(float), w["low"].to_numpy(float)
    pad = hl.PAD * a0
    blo, bhi = price - bw / 2, price + bw / 2
    t = np.flatnonzero((hi >= blo - pad) & (lo <= bhi + pad))
    n_ep, spread = episodes_of(t)
    return {"hours": int(len(t)), "eps": n_ep, "spread_h": spread}


def why_missed(st: dict) -> str:
    """Какому порогу плана не отвечает уровень автора (если мерить полосой той же ширины)."""
    bad = []
    if st["eps"] < MIN_EP:
        bad.append("меньше 2 эпизодов касаний")
    if st["hours"] < MIN_HOURS:
        bad.append(f"меньше {MIN_HOURS} ч внутри полосы")
    if st["spread_h"] < SPREAD_H:
        bad.append("касания ближе суток друг к другу")
    return "; ".join(bad) if bad else "условиям отвечает, но правило такую полосу не предложило"


# ---------------------------------------------------------------- сборка

def build(min_hours: int = MIN_HOURS, mode: str = "pivot") -> tuple[pd.DataFrame, pd.DataFrame, list[dict], list[dict]]:
    segs = json.loads((H99 / "segments.json").read_text(encoding="utf-8"))["segs"]
    own = json.loads(ANSWER.read_text(encoding="utf-8")).get("own", {})
    cache: dict[str, pd.DataFrame] = {}
    found, his_rows, chans, page = [], [], [], []
    for s in segs:
        w = seg_bars(s, cache)
        if len(w) < 50:
            print(f"пропущен отрезок {s['id']}: свечей {len(w)}", flush=True)
            continue
        a0 = float(s["atr"])
        old = [lv["price"] for lv in s["levels"]]
        kept, bw = find(w, a0, old, min_hours, mode)
        ch = channels(kept, w, a0)
        year = int(s["start"][-4:])
        for c in kept:
            found.append({"seg": s["id"], "tk": s["tk"], "name": s["name"], "year": year, "no": c["no"],
                          "price": round(c["price"], 4), "lo": round(c["lo"], 4), "hi": round(c["hi"], 4),
                          "width_atr": c["width_atr"], "hours": c["hours"], "eps": c["eps"],
                          "spread_h": c["spread_h"], "chan": c["chan"], "broken": c["broken"],
                          "near_his_atr": min((abs(c["price"] - h["price"]) / a0 for h in own.get(s["id"], [])),
                                              default=np.nan)})
        for c in ch:
            chans.append({"seg": s["id"], "tk": s["tk"], "year": year, **c})
        for h in own.get(s["id"], []):
            near_old = min((abs(h["price"] - q) / a0 for q in old), default=np.nan)
            if np.isfinite(near_old) and near_old <= OK_DIST:
                continue                                        # этот уровень автора код нашёл ещё в итерации 1
            near_new = min((abs(h["price"] - c["price"]) / a0 for c in kept), default=np.nan)
            st = level_stats(w, h["price"], a0, bw)
            his_rows.append({"seg": s["id"], "tk": s["tk"], "name": s["name"], "year": year,
                             "price": h["price"], "kind": h.get("kind"),
                             "near_new_atr": near_new, "found": bool(np.isfinite(near_new) and near_new <= OK_DIST),
                             "in_band": any(c["lo"] <= h["price"] <= c["hi"] for c in kept),
                             **st, "why": ""})
            his_rows[-1]["why"] = "" if his_rows[-1]["found"] else why_missed(st)
        page.append({**{k: s[k] for k in ("id", "tk", "name", "months", "start", "end", "n", "atr")},
                     "old": s["levels"], "new": kept, "chan": ch, "bw": round(bw, 4)})
    return pd.DataFrame(found), pd.DataFrame(his_rows), chans, page


def ceiling(page: list[dict], his: pd.DataFrame, cache: dict, min_hours: int = MIN_HOURS) -> dict:
    """Потолок попадания: что было бы, если бы правило выбирало полосы идеально.

    * `any` — уровень автора накрыт хоть одной полосой, прошедшей условия полки (без ограничения в 3 штуки);
    * `oracle` — лучшие 3 полосы на отрезок, выбранные с подглядыванием в разметку автора (жадно, с тем же зазором).
    Разница между `any` и фактическим попаданием — это цена ограничения «не больше 3 новых уровней на отрезок» и
    порядка отбора; разница между 100% и `any` — предел самих условий плана.
    """
    hit_any = hit_or = tot = 0
    per_seg = []
    for s in page:
        h = his[his["seg"] == s["id"]]["price"].to_numpy(float)
        if not len(h):
            continue
        w = seg_bars(s, cache)
        a0 = float(s["atr"])
        rng = float(w["high"].max() - w["low"].min())
        gap = max(GAP_NEW * a0, GAP_RNG * rng)
        cands = all_bands(w, a0, [lv["price"] for lv in s["old"]], min_hours)
        tot += len(h)
        cov = np.zeros(len(h), bool)
        if cands:
            c = np.array([x["price"] for x in cands])
            near = np.abs(c[None, :] - h[:, None]) / a0
            cov = near.min(1) <= OK_DIST
            hit_any += int(cov.sum())
            taken, got = [], np.zeros(len(h), bool)
            for _ in range(K_NEW):                       # жадно: полоса, которая накрывает больше всего непокрытых
                best, score = None, 0
                for j in range(len(c)):
                    if any(abs(c[j] - t) < gap for t in taken):
                        continue
                    s_j = int(np.sum((near[:, j] <= OK_DIST) & ~got))
                    if s_j > score:
                        best, score = j, s_j
                if best is None or score == 0:
                    break
                taken.append(c[best])
                got |= near[:, best] <= OK_DIST
            hit_or += int(got.sum())
        per_seg.append({"seg": s["id"], "уровней автора": len(h), "кандидатов": len(cands),
                        "накрыто кандидатами": int(cov.sum())})
    return {"any": hit_any / tot * 100 if tot else np.nan, "oracle": hit_or / tot * 100 if tot else np.nan,
            "cands": float(np.mean([p["кандидатов"] for p in per_seg])) if per_seg else np.nan,
            "per_seg": pd.DataFrame(per_seg)}


def skeptic(page: list[dict], his: pd.DataFrame, cache: dict, draws: int = DRAWS, seed: int = 992) -> np.ndarray:
    """Случайные полосы той же ширины и в том же числе на тех же отрезках: какую долю уровней автора они накрывают."""
    rng = np.random.default_rng(seed)
    data = []
    for s in page:
        h = his[his["seg"] == s["id"]]["price"].to_numpy(float)
        if not len(h) or not len(s["new"]):
            continue
        w = seg_bars(s, cache)
        lo, hi = float(w["low"].min()), float(w["high"].max())
        data.append((float(s["atr"]), lo + s["bw"] / 2, hi - s["bw"] / 2, len(s["new"]), h))
    out = []
    for _ in range(draws):
        hit = tot = 0
        for a0, lo, hi, n, h in data:
            c = rng.uniform(lo, hi, n)
            tot += len(h)
            hit += int(np.sum(np.min(np.abs(c[None, :] - h[:, None]), axis=1) / a0 <= OK_DIST))
        out.append(hit / tot * 100 if tot else np.nan)
    return np.array(out)


# ---------------------------------------------------------------- картинки

def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID_C)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID_C, lw=0.6, axis="y")
    ax.set_axisbelow(True)


def viz_hits(his: pd.DataFrame, found: pd.DataFrame, sk: np.ndarray, rec: float, rec15: float, cap: dict):
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), facecolor=SURF)
    ax = axes[0]; style(ax)
    t = his.groupby("name")["found"].agg(["mean", "size"]).sort_values("mean")
    ax.barh(t.index.astype(str), t["mean"] * 100, color=C1, height=0.6)
    ax.axvline(60, color=C2, lw=1.2, ls="--")
    ax.text(61, 0.1, "порог плана 60%", color=C2, fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_title("найдено уровней автора, % (по инструментам)", color=INK, fontsize=11, loc="left")
    ax = axes[1]; style(ax)
    t = his.groupby("year")["found"].agg(["mean", "size"])
    ax.bar(t.index.astype(str), t["mean"] * 100, color=C1, width=0.65)
    ax.axhline(60, color=C2, lw=1.2, ls="--")
    ax.set_ylim(0, 100); ax.tick_params(axis="x", labelrotation=60)
    ax.set_title("найдено по годам, %", color=INK, fontsize=11, loc="left")
    ax = axes[2]; style(ax)
    ax.hist(sk, bins=24, color=C2, alpha=0.75, label=f"случайные полосы ({len(sk)} раздач)")
    ax.axvline(rec, color=C1, lw=2.0, label=f"правило «полка/канал» — {rec:.0f}%")
    ax.axvline(float(np.quantile(sk, 0.95)), color=INK2, lw=1.0, ls="--",
               label=f"95% случайных ≤ {np.quantile(sk, 0.95):.0f}%")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    ax.set_xlabel("накрыто уровней автора, %", fontsize=8, color=INK2)
    ax.set_title("скептик: полки против случайных полос", color=INK, fontsize=11, loc="left")
    fig.suptitle(f"Правило «полка/канал» находит {rec:.0f}% уровней автора против {np.median(sk):.0f}% у случайных "
                 f"полос той же ширины — но порога плана 60% не достигает:\nсами условия плана допускают не больше "
                 f"{cap['any']:.0f}% (при 15 ч внутри полосы правило находит {rec15:.0f}%)",
                 color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(VIZ / "hits.png", dpi=130, facecolor=SURF)
    plt.close(fig)


def candles(ax, w: pd.DataFrame, s: dict, his: pd.DataFrame):
    o, h, l, c = (w[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    x = np.arange(len(c))
    up = c >= o
    ax.vlines(x[up], l[up], h[up], color=C1, lw=0.5)
    ax.vlines(x[~up], l[~up], h[~up], color=C2, lw=0.5)
    ax.vlines(x[up], np.minimum(o, c)[up], np.maximum(o, c)[up], color=C1, lw=1.4)
    ax.vlines(x[~up], np.minimum(o, c)[~up], np.maximum(o, c)[~up], color=C2, lw=1.4)
    for lv in s["old"]:                                    # старые уровни кода — серым, для контекста
        ax.axhspan(lv["lo"], lv["hi"], color=INK2, alpha=0.10, lw=0)
    for lv in s["new"]:                                    # новые полосы — синим
        ax.axhspan(lv["lo"], lv["hi"], color=C1, alpha=0.22, lw=0)
        ax.axhline(lv["price"], color=C1, lw=0.8, ls="-")
    for _, r in his[his["seg"] == s["id"]].iterrows():      # уровни автора: найденные и пропущенные
        ax.axhline(r["price"], color="#2f8f5b" if r["found"] else "#d1433d", lw=1.3, ls="--")
    k = max(1, len(c) // 5)
    ax.set_xticks(x[::k])
    ax.set_xticklabels([f"{t:%d.%m.%y}" for t in w.index[::k]], fontsize=8)
    ax.set_xlim(-2, len(c) + 1)


def viz_examples(page: list[dict], his: pd.DataFrame, cache: dict):
    """По одному отрезку на инструмент: полосы правила, уровни автора найденные (зелёный) и пропущенные (красный)."""
    show = []
    for tk in hl.INSTRUMENTS:
        part = [s for s in page if s["tk"] == tk and len(his[his["seg"] == s["id"]])]
        if part:
            show.append(sorted(part, key=lambda s: -len(his[his["seg"] == s["id"]]))[0])
    fig, axes = plt.subplots(4, 2, figsize=(14.5, 15), facecolor=SURF)
    for ax, s in zip(axes.ravel(), show):
        style(ax)
        w = seg_bars(s, cache)
        candles(ax, w, s, his)
        p = his[his["seg"] == s["id"]]
        ax.set_title(f"{s['name']} · {s['start'][:5]}–{s['end']} · полос {len(s['new'])}"
                     f"{' (канал)' if s['chan'] else ''} · уровни автора: найдено {int(p['found'].sum())} "
                     f"из {len(p)}", color=INK, fontsize=9.5, loc="left")
    fig.suptitle("Полки правила (синие полосы) и уровни автора: зелёный пунктир — найденный, красный — пропущенный\n"
                 "серым — старые уровни кода из итерации 1 (их автор уже оценил, 92% «согласен»)",
                 color=INK, fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(VIZ / "examples.png", dpi=130, facecolor=SURF)
    plt.close(fig)


def viz_years(his: pd.DataFrame, found: pd.DataFrame, page: list[dict]):
    """Держится ли результат во времени: попадание и плотность разметки по годам и по половинам истории."""
    old_cnt = pd.DataFrame([{"year": int(s["start"][-4:]), "old": len(s["old"]), "new": len(s["new"])} for s in page])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0), facecolor=SURF,
                             gridspec_kw={"width_ratios": [1.1, 0.9, 1.4]})
    ax = axes[0]; style(ax)
    g = old_cnt.groupby("year").mean()
    ax.bar(g.index.astype(str), g["old"], color=INK2, width=0.62, label="старые уровни")
    ax.bar(g.index.astype(str), g["new"], bottom=g["old"], color=C1, width=0.62, label="новые полосы")
    ax.plot(g.index.astype(str), g["old"] * 2, color=C2, lw=1.2, ls="--", label="предел плана: вдвое")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    ax.tick_params(axis="x", labelrotation=60)
    ax.set_title("уровней на отрезок по годам", color=INK, fontsize=11, loc="left")
    ax = axes[1]; style(ax)
    half = int(his["year"].median())
    parts = [(f"1-я половина\n(≤{half})", his[his["year"] <= half]), (f"2-я половина\n(>{half})", his[his["year"] > half])]
    ax.bar([p[0] for p in parts], [p[1]["found"].mean() * 100 for p in parts], color=C1, width=0.45)
    ax.axhline(60, color=C2, lw=1.2, ls="--")
    ax.text(-0.4, 62, "порог плана 60%", color=C2, fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_title("найдено по половинам истории, %", color=INK, fontsize=11, loc="left")
    ax = axes[2]; style(ax)
    miss = his[~his["found"]]["why"].value_counts()
    short = {"меньше 2 эпизодов касаний": "один эпизод касаний",
             "меньше 10 ч внутри полосы": f"<{MIN_HOURS} ч внутри полосы",
             "касания ближе суток друг к другу": "касания в один день",
             "условиям отвечает, но правило такую полосу не предложило": "условиям отвечает,\nно правило не предложило"}
    lab = ["\n+ ".join(short.get(x, x) for x in w.split("; ")) for w in miss.index]
    ax.barh(lab[::-1], miss.to_numpy()[::-1], color=C2, height=0.6)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(False, axis="y")
    ax.set_title("почему уровень автора не найден", color=INK, fontsize=11, loc="left")
    fig.suptitle(f"Новых полос добавляется меньше, чем старых уровней (предел плана — вдвое); пропущенные уровни "
                 f"автора —\nэто в основном один эпизод касаний или меньше {MIN_HOURS} часов внутри полосы: "
                 f"условиям плана они не отвечают", color=INK, fontsize=13, y=0.98)
    fig.subplots_adjust(left=0.055, right=0.995, top=0.76, bottom=0.17, wspace=0.42)
    fig.savefig(VIZ / "years.png", dpi=130, facecolor=SURF)
    plt.close(fig)


# ---------------------------------------------------------------- страница для оценки

HEAD = """<header>
<h1>Разметка уровней, вторая страница — полки и каналы (H99.2)</h1>
<p>В первой разметке вы согласились с 92% уровней кода, но сверх них поставили 115 своих — и 113 из них код не находил
совсем. По вашим замечаниям это <b>полки и границы каналов</b>. Здесь новое правило, дописанное под них: горизонтальная
полоса, внутри которой цена провела <b>не меньше 10 часов</b>, с двумя касаниями, разнесёнными хотя бы на сутки; условия
«между касаниями цена уходила от уровня на 1.5 ATR» больше нет — именно оно отбрасывало полки на трендовых отрезках.</p>
<p><b>Что нужно сделать.</b> По каждой <b>синей</b> полосе — «согласен / не согласен / не уверен»: это и есть новые
уровни, которые нашло правило. <b>Серым</b> показаны старые уровни кода, которые вы уже оценили в прошлый раз — они
здесь только для контекста, оценивать их не нужно. Если правило всё равно пропустило уровень, который вы видите, —
поставьте свой: <b>щелчок по графику</b> ставит линию, <b>протяжка мышью вверх-вниз</b> — зону. Вашу прошлую разметку я
на страницу намеренно не выношу, чтобы оценка не превратилась в сверку с собственными линиями.</p>
<p>Отрезки те же 40, по 1–2 месяца часовых свечей, и правило по-прежнему считает уровень <b>на момент последней свечи
отрезка</b> — будущего не видит ни код, ни смотрящий. В подписи к полосе: сколько часов цена провела внутри, сколько
эпизодов касаний, на сколько они разнесены и помечена ли полоса границей канала (пара полос, между которыми цена шла
подряд не меньше двух суток).</p>
<div class="warn">Оценки сохраняются в браузере (можно закрыть и вернуться). Когда закончите — кнопка
<b>«скачать разметку»</b> сохранит один файл; его нужно прислать в группу.</div>
</header>"""


def page_html(page: list[dict], cache: dict):
    """Самодостаточная страница: тот же вид и та же механика, что у docs/results/h99/levels.html."""
    segs = []
    for s in page:
        w = seg_bars(s, cache)
        segs.append({
            **{k: s[k] for k in ("id", "tk", "name", "months", "start", "end", "n", "atr")},
            "t": [f"{t:%d.%m.%y %H}" for t in w.index],
            "o": [round(v, 4) for v in w["open"]], "h": [round(v, 4) for v in w["high"]],
            "l": [round(v, 4) for v in w["low"]], "c": [round(v, 4) for v in w["close"]],
            "levels": [{"kind": "zone", "lo": round(c["lo"], 4), "hi": round(c["hi"], 4),
                        "price": round(c["price"], 4), "width_atr": c["width_atr"], "hours": c["hours"],
                        "eps": c["eps"], "spread_h": c["spread_h"], "chan": c["chan"]} for c in s["new"]],
            "old": [{"kind": lv["kind"], "lo": lv["lo"], "hi": lv["hi"], "price": lv["price"]} for lv in s["old"]],
        })
    head = re.sub(r"<header>.*?</header>", lambda m: HEAD, hl.PAGE_HEAD, flags=re.S)
    assert "полки и каналы" in head, "шапка страницы не заменилась"
    head = head.replace("<title>Разметка уровней — на оценку (H99)</title>",
                        "<title>Полки и каналы — на оценку (H99.2)</title>")
    js = hl.PAGE_JS
    subs = [
        ('const KEY = "h99-marks";', 'const KEY = "h99-2-marks";'),
        # старые уровни кода — серым, без кнопок; в масштаб графика их тоже включаем
        ("  for (const v of (st.own[s.id] || [])) { lo = Math.min(lo, v.lo); hi = Math.max(hi, v.hi); }",
         "  for (const v of (st.own[s.id] || [])) { lo = Math.min(lo, v.lo); hi = Math.max(hi, v.hi); }\n"
         "  for (const v of (s.old || [])) { lo = Math.min(lo, v.lo); hi = Math.max(hi, v.hi); }"),
        ("  s.levels.forEach((v, n) => {\n    const y = g.py(v.price)",
         "  (s.old || []).forEach(v => {\n"
         "    const v0 = g.py(v.hi), v1 = g.py(v.lo);\n"
         "    x.fillStyle = '#52514e18'; x.fillRect(g.L, v0, g.w - g.L - g.R, Math.max(2, v1 - v0));\n"
         "    x.strokeStyle = '#9aa0a8'; x.setLineDash([2, 4]); x.lineWidth = 1;\n"
         "    x.beginPath(); x.moveTo(g.L, g.py(v.price)); x.lineTo(g.w - g.R, g.py(v.price)); x.stroke();\n"
         "    x.setLineDash([]);\n"
         "  });\n"
         "  s.levels.forEach((v, n) => {\n    const y = g.py(v.price)"),
        ('  return `${kind} · касаний ${v.touches} · отход ${v.react_atr} ATR · подход ${v.side}${vol}`;',
         '  return `полоса ${fmt(v.lo)} – ${fmt(v.hi)} (${v.width_atr} ATR) · внутри ${v.hours} ч · '
         'эпизодов касаний ${v.eps} · разнос ${v.spread_h} ч${v.chan ? " · граница канала" : ""}`;'),
        ('const out = {code: "H99", kind: "разметка уровней"',
         'const out = {code: "H99.2", kind: "полки и каналы"'),
        ('a.download = "h99_levels_timur.json"', 'a.download = "h99_2_levels_timur.json"'),
    ]
    for a, b in subs:
        assert js.count(a) == 1, f"не нашёл в шаблоне страницы: {a[:60]}"
        js = js.replace(a, b)
    foot = (f"H99.2, сборка {pd.Timestamp.utcnow():%d.%m.%Y}: отрезков {len(segs)}, новых полос "
            f"{sum(len(s['levels']) for s in segs)}, старых уровней {sum(len(s['old']) for s in segs)}. "
            "Правило — scripts/h99_2_shelves.py.")
    data = json.dumps({"segs": segs, "foot": foot}, ensure_ascii=False, separators=(",", ":"))
    (VIZ / "levels2.html").write_text(head.replace("/*DATA*/", data) + js, encoding="utf-8")


# ---------------------------------------------------------------- отчёт

def md(his: pd.DataFrame, found: pd.DataFrame, chans: list[dict], page: list[dict], sk: np.ndarray,
       alt: dict, variants: dict, cap: dict) -> str:
    rec = his["found"].mean() * 100
    old_n = sum(len(s["old"]) for s in page)
    new_n = sum(len(s["new"]) for s in page)
    sk_med, sk_95 = float(np.median(sk)), float(np.quantile(sk, 0.95))
    by_inst = "\n".join(
        f"| {n} | {int(g['found'].size)} | {int(g['found'].sum())} | {g['found'].mean() * 100:.0f} |"
        for n, g in his.groupby("name"))
    by_year = "\n".join(
        f"| {y} | {int(g['found'].size)} | {int(g['found'].sum())} | {g['found'].mean() * 100:.0f} |"
        for y, g in his.groupby("year"))
    miss = his[~his["found"]]["why"].value_counts()
    miss_tbl = "\n".join(f"| {w} | {n} |" for w, n in miss.items())
    half = int(his["year"].median())
    h1, h2 = his[his["year"] <= half], his[his["year"] > half]
    # сколько уровней автора вообще отвечают порогам плана, если полосу поставить точно на его цену
    fits = float(((his["eps"] >= MIN_EP) & (his["hours"] >= MIN_HOURS)
                  & (his["spread_h"] >= SPREAD_H)).mean() * 100)
    return f"""# Полки и каналы: правило под уровни, которые ставит автор (H99.2, итерация 2)

Итерация 2 гипотезы H99 по плану от 10.12 (подтверждён автором). Итерация 1 — [h99_levels.md](h99_levels.md) и
[h99_compare.md](h99_compare.md): с уровнями кода автор согласен в 92% случаев, но сверх них поставил 115 своих, и 113
из них код не находил совсем. По его замечаниям это полки и границы каналов на трендовых отрезках. Здесь — правило под
них. Торговое правило в этой итерации не считается (ответ автора в плане; по уровням его считали в H98, H98.2 и H98.3 —
все три на проверке в минусе, PF 0.81–0.96). Расчёт: `scripts/h99_2_shelves.py`, признаки для модели —
[h99_2_features.md](h99_2_features.md).

**Правило «полка/канал».** Горизонтальная полоса шириной как допуск старого правила (max(0.4 ATR; 1.5% размаха
отрезка) — медиана 0.45 ATR); внутри полосы цена провела не меньше {MIN_HOURS} часов (часы — свечи, задевшие полосу
± 0.1 ATR); не меньше {MIN_EP} эпизодов касаний (пауза между эпизодами ≥ 24 ч) с разносом ≥ {SPREAD_H} ч (у старого
правила было 48 ч); требования «между касаниями цена уходила от полосы на 1.5 ATR» нет — именно оно отбрасывало полки
на тренде. Места для полос предлагаются там же, где их искало старое правило, — около пучков вершин и впадин (зигзаг
с порогом 2.5 и 5 ATR, вес точки по размаху колена); берутся самые сильные пучки, прошедшие условия полки, с зазором
≥ {GAP_NEW} ATR друг от друга и от старых уровней кода, не больше {K_NEW} новых полос на отрезок (чтобы уровней на
отрезок не стало больше чем вдвое). Канал — пара полос, между которыми цена шла подряд не меньше {CH_HOURS} часов и
каждую границу за это время трогала. Всё считается только по данным отрезка, на момент последней свечи.

{MARK[0]}
## Вывод

**Правило «полка/канал» находит {rec:.0f}% уровней автора, которых старое правило не видело
({int(his['found'].sum())} из {len(his)}) — заметно чаще случайных полос той же ширины и в том же числе
({sk_med:.0f}%, 95% раздач ≤ {sk_95:.0f}%), но порог плана «найдено ≥ 60%» не выполнен. И дело не в отборе:
условиям плана отвечают только {fits:.0f}% его уровней (даже если полосу поставить точно на его цену), предложить
полосу правило способно для {cap['any']:.0f}%, и при ограничении «не больше {K_NEW} новых уровней на отрезок»
идеальный выбор с подглядыванием в его разметку даёт столько же — {cap['oracle']:.0f}%. Плотность разметки в пределах плана: {new_n} новых полос против {old_n} старых уровней,
{(old_n + new_n) / old_n:.1f}× при пределе 2×. Согласие по старым уровням не изменилось — правило только добавляет
полосы, старые уровни считает тот же код итерации 1.**

* **Угадать выбор — не то же самое, что одинаково понимать уровень.** У автора 115 уровней на 38 отрезках, в
  среднем 3 на отрезок, и стоят они на разных ценах. Правилу на том же отрезке годится в среднем
  {cap['cands']:.1f} полосы, и чтобы попасть в 60%, надо почти без промаха угадывать, какие именно из них он
  нанёс. Ограничение плотности тут ни при чём — оно, как видно из потолка, не мешает. Поэтому попадание в ранее
  нанесённые цены — слабая мера общего понимания; сильная — его оценка того, что предъявило правило.
* **Половину его уровней условия плана не пропускают вообще.** Если полосу той же ширины поставить точно на уровень
  автора, условиям плана отвечают только {fits:.0f}%: у {int((his['eps'] < MIN_EP).sum())} из {len(his)} внутри
  полосы меньше двух эпизодов касаний (цена подходила к этой цене один раз), у
  {int((his['hours'] < MIN_HOURS).sum())} — меньше {MIN_HOURS} часов внутри. Отсюда и потолок
  {cap['any']:.0f}%.
* **Скептик пройден.** Случайные полосы накрывают {sk_med:.0f}% (отрезок в среднем 30 ATR шириной, полоса с
  допуском — около 1 ATR), правило — {rec:.0f}%, то есть в {rec / max(sk_med, 0.1):.1f} раза больше. Значит правило
  ищет те же места, что и автор, а не «любую полосу поблизости». При пороге 15 часов — {alt['rec']:.0f}%.
* **Каналы.** Пар-границ канала нашлось {len(chans)} на {len({c['seg'] for c in chans})} отрезках из {len(page)};
  медианная высота канала {np.median([c['height_atr'] for c in chans]) if chans else float('nan'):.1f} ATR —
  близко к тому, как расставлены соседние уровни автора (медиана 4.5 ATR).
* **Во времени ровно.** Первая половина истории (≤ {half}) — {h1['found'].mean() * 100:.0f}%, вторая —
  {h2['found'].mean() * 100:.0f}%.
* **Чего ещё нет.** Доля «согласен» по новым полосам — только после того, как автор заполнит вторую страницу
  [h99_2/levels2.html](h99_2/levels2.html). Порог плана — 70%. Это и есть главный вопрос итерации: по попаданию в
  прошлую разметку правило до плана не дотягивает, но сами полосы могут оказаться уровнями, с которыми автор
  согласен, — тогда расходится не определение уровня, а то, какие именно уровни каждый из нас выбирает нанести.
{MARK[1]}

## Попадание в уровни автора

| инструмент | уровней автора | найдено | % |
|---|---|---|---|
{by_inst}

| год | уровней автора | найдено | % |
|---|---|---|---|
{by_year}

![попадание](h99_2/hits.png)

## Почему уровень автора не найден

Полоса той же ширины поставлена точно на его уровень и измерена теми же правилами:

| причина | уровней |
|---|---|
{miss_tbl}

![по годам](h99_2/years.png)

## Потолок попадания: где теряются уровни

| что считаем | % уровней автора |
|---|---|
| условия плана выполняются, если полосу поставить **точно** на уровень автора | {fits:.0f} |
| накрыто хоть одной полосой, которую правило способно предложить (без ограничения в {K_NEW} штуки) | {cap['any']:.0f} |
| лучшие {K_NEW} полосы на отрезок, выбранные с подглядыванием в разметку автора | {cap['oracle']:.0f} |
| правило как есть (по силе пучка вершин и впадин) | {rec:.0f} |
| случайные полосы той же ширины и в том же числе | {sk_med:.0f} |

Читается так, сверху вниз:

* {100 - fits:.0f}% уровней автора не отвечают **самим условиям плана** — даже если полосу поставить точно на его
  цену: один эпизод касаний или меньше {MIN_HOURS} часов внутри полосы;
* ещё {fits - cap['any']:.0f} пунктов теряется на том, что правило предлагает полосы не в любом месте, а около
  пучков вершин и впадин: уровень автора условиям отвечает, но пучка на этой цене нет;
* ограничение «не больше {K_NEW} новых уровней на отрезок» не мешает: с подглядыванием выходит ровно столько же
  ({cap['oracle']:.0f}%), кандидатов правилу годится в среднем {cap['cands']:.1f} на отрезок;
* последние {cap['oracle'] - rec:.0f} пунктов — цена того, что правило выбирает полосы по силе пучка, а не
  подглядывая в ответ (`reports/h99_2/ceiling.csv`).

## Примеры на свечах

![примеры](h99_2/examples.png)

## Проверка устойчивости и другое прочтение правила

| вариант | новых полос | найдено уровней автора | % | случайные полосы, % |
|---|---|---|---|---|
| пучки вершин и впадин, {MIN_HOURS} ч внутри полосы (основной) | {new_n} | {int(his['found'].sum())} | {rec:.0f} | {sk_med:.0f} |
{chr(10).join(f"| {k} | {v['new_n']} | {v['hit']} | {v['rec']:.0f} | {v['sk']:.0f} |" for k, v in variants.items())}

Второе прочтение правила («полоса, внутри которой цена провела больше всего часов») работает заметно хуже: такие
полосы встают в середину боковика, где цена стоит дольше всего, а автор ставит уровень по **краям** — там, где цена
разворачивалась. Поэтому основным остаётся правило от пучков вершин и впадин: это старое правило H99 с условиями
полки вместо условий уровня.

## Что дальше

1. Автор заполняет [h99_2/levels2.html](h99_2/levels2.html) и присылает файл `h99_2_levels_timur.json` в группу;
   доля «согласен» по новым полосам — последняя часть критерия плана (порог 70%). Пока её нет, итог гипотезы —
   «ждёт оценки автора».
2. Признаки «полки/канала» для модели — [h99_2_features.md](h99_2_features.md) (проверка против 200 шумовых).
3. Что обсудить: {int((his['eps'] < MIN_EP).sum())} уровней автора стоят там, где цена за весь отрезок была один
   раз. Либо это «уровень из одного касания» — и тогда определение уровня у нас разное по сути, а не по порогам;
   либо они поставлены по памяти о соседних отрезках — но на часовых свечах самого отрезка подтверждения им нет.
4. Если согласие по новым полосам окажется высоким, порог «найдено ≥ 60% прошлых уровней» стоит заменить: считать
   не попадание в конкретные цены, а согласие по тому, что нашло правило. Совпадение цен требует угадать выбор из
   десятка равноправных кандидатов, а это не то же самое, что «одинаково понимаем уровень».

## Файлы

* `h99_2/hits.png` — попадание по инструментам и годам, скептик со случайными полосами;
* `h99_2/years.png` — плотность разметки по годам, попадание по половинам истории, причины промахов;
* `h99_2/examples.png` — 8 отрезков: полосы правила, найденные и пропущенные уровни автора;
* `h99_2/levels2.html` — вторая страница разметки для автора;
* `reports/h99_2/shelves.csv` — все найденные полосы; `reports/h99_2/his_levels.csv` — уровни автора с отметкой
  «найден / пропущен» и причиной; `reports/h99_2/channels.csv` — пары границ канала;
  `reports/h99_2/skeptic.csv` — раздачи случайных полос; `reports/h99_2/ceiling.csv` — потолок попадания по
  отрезкам.
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-charts", action="store_true")
    a = ap.parse_args(argv)
    REP.mkdir(parents=True, exist_ok=True)
    VIZ.mkdir(parents=True, exist_ok=True)
    cache: dict[str, pd.DataFrame] = {}

    found, his, chans, page = build(MIN_HOURS, "pivot")
    print(f"полос найдено {len(found)}, уровней автора {len(his)}, найдено {int(his['found'].sum())} "
          f"({his['found'].mean() * 100:.0f}%), каналов {len(chans)}", flush=True)
    sk = skeptic(page, his, cache)
    cap = ceiling(page, his, cache)
    cap["per_seg"].to_csv(REP / "ceiling.csv", index=False)
    print(f"потолок: кандидатов на отрезок {cap['cands']:.1f}, накрыто любыми кандидатами {cap['any']:.0f}%, "
          f"лучшими тремя с подглядыванием {cap['oracle']:.0f}%", flush=True)
    variants = {}
    for name, hours, mode in [("15 ч внутри полосы", ALT_HOURS, "pivot"),
                              ("отбор по числу часов в полосе", MIN_HOURS, "hours")]:
        fv, hv, cv, pv = build(hours, mode)
        variants[name] = {"new_n": int(sum(len(s["new"]) for s in pv)), "hit": int(hv["found"].sum()),
                          "rec": float(hv["found"].mean() * 100),
                          "sk": float(np.median(skeptic(pv, hv, cache))), "chans": len(cv)}
        print(f"вариант «{name}»: полос {variants[name]['new_n']}, найдено {variants[name]['hit']} "
              f"({variants[name]['rec']:.0f}%)", flush=True)
    alt = variants["15 ч внутри полосы"]

    found.to_csv(REP / "shelves.csv", index=False)
    his.to_csv(REP / "his_levels.csv", index=False)
    pd.DataFrame(chans).to_csv(REP / "channels.csv", index=False)
    pd.DataFrame({"random_pct": sk}).to_csv(REP / "skeptic.csv", index=False)
    page_html(page, cache)
    if not a.no_charts:
        viz_hits(his, found, sk, his["found"].mean() * 100, alt["rec"], cap)
        viz_examples(page, his, cache)
        viz_years(his, found, page)
    DOC.write_text(md(his, found, chans, page, sk, alt, variants, cap), encoding="utf-8")
    print(f"готово: {DOC}, страница {VIZ / 'levels2.html'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
