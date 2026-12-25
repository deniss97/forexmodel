"""Общий генератор автономных HTML «в стандартном формате со сделками» (для Тимура: файл открывается двойным щелчком,
без интернета и без сервера). Основа — scripts/h96_3_html.py: свечи lightweight-charts (библиотека вшита в файл),
вкладки по инструментам, список сделок справа, стрелки ← →, линии вход / стоп / цель / выход, внизу накопленный итог.
Добавлено: выбор прогона (например, вариант выхода), сводка-фильтр сверху (щелчок по столбцу — фильтр), контур фигуры
по опорным точкам, момент, когда фигура стала видна, вкладка «Все бумаги» и ссылка на сделку: файл.html#1234.

    scripts/trades_page.py h95     # → docs/results/h95_2/trades_2026.html   фигуры как сигнал, сделки 2026 года
    scripts/trades_page.py h74     # → docs/results/h74_2/figures.html       762 фигуры на дневных свечах
    scripts/trades_page.py h109    # → docs/results/h109_2/trades.html       «покупка после обвала» с правилом объёма

Стратегии здесь не пересчитываются: берутся готовые таблицы сделок, скрипт только собирает страницу и сверяет числа.
"""
from __future__ import annotations

import gc
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import h94_html as H94  # noqa: E402  (lwc_js — библиотека графиков в файл, epoch — время МСК как «UTC»)

RES = ROOT / "docs" / "results"


# ─────────────────────────────── упаковка ───────────────────────────────

def decimals(price: float) -> int:
    """Знаков после запятой, чтобы в цене было 5 значащих цифр: 325.78, 8.2720, 5512.5."""
    return max(0, min(6, 5 - math.ceil(math.log10(max(price, 1e-6)))))


def candles(t: np.ndarray, o, h, l, c, step: int) -> dict:
    """Свечи компактно: целые числа в шагах цены, каждая свеча — разности (время в шагах step секунд, открытие от
    прошлого закрытия, закрытие от открытия, верхний и нижний хвост)."""
    dec = decimals(float(np.nanmedian(c)))
    k = 10 ** dec
    o, h, l, c = (np.rint(np.asarray(x, float) * k).astype(np.int64) for x in (o, h, l, c))
    sec = np.asarray(t, "datetime64[s]").astype(np.int64)
    dt = np.diff(sec, prepend=sec[0]) // step
    m = np.stack([dt, o - np.concatenate([[0], c[:-1]]), c - o, np.maximum(h - np.maximum(o, c), 0),
                  np.maximum(np.minimum(o, c) - l, 0)], axis=1)
    return {"t0": int(sec[0]), "step": step, "dec": dec, "b": m.ravel().tolist()}


def num(x, d: int = 4):
    """Число для JSON: округлить, пустое — null."""
    if x is None or not np.isfinite(x):
        return None
    v = round(float(x), d)
    return int(v) if v == int(v) else v


def build(out: Path, spec: dict) -> None:
    """spec: title, sub, note (HTML), insts {имя: {свечи}}, selects, facets, stats, eq, trades — см. вызовы ниже."""
    payload = json.dumps(spec, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (TEMPLATE.replace("@@TITLE@@", spec["title"])
            .replace("@@LWC@@", H94.lwc_js().replace("</script", "<\\/script"))
            .replace("@@DATA@@", payload))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"{out.relative_to(ROOT)}: {out.stat().st_size / 1e6:.2f} МБ, записей {len(spec['trades'])}", flush=True)


def pf(v) -> float:
    v = np.asarray(v, float)
    loss = -v[v <= 0].sum()
    return float(v[v > 0].sum() / loss) if loss > 0 else float("inf")


TRADE_STATS = [{"t": "сделок", "f": "n"}, {"t": "в плюсе, %", "f": "win", "k": 0}, {"t": "PF", "f": "pf", "k": 0},
               {"t": "сумма, %", "f": "sum", "k": 0}, {"t": "средняя, %", "f": "mean", "k": 0}]


# ─────────────────────────────── H95: фигуры, сделки 2026 ───────────────────────────────

def h95_bars(hp, inst: str, a: int) -> tuple[pd.DataFrame, int]:
    """Свечи с номера a (номера — как в таблице фигур). Кеш движка лежит на Яндекс Диске и читается минутами, поэтому
    нужный хвост один раз складывается рядом со сделками (≈0.1 МБ на инструмент)."""
    f = hp.DER / f"{inst}_bars_tail.parquet"
    if f.exists():
        b = pd.read_parquet(f)
        if b.index[0] <= a:
            return b.loc[a:], int(b.index[-1]) + 1
    b = hp.bars(inst).loc[a:]
    b.to_parquet(f)
    return b, int(b.index[-1]) + 1


def h95() -> None:
    import h95_patterns as hp

    y0 = pd.Timestamp("2026-01-01")
    exits, sides = list(hp.EXITS), ["все", "только лонг"]
    order = ["ATR 6/6", "цель", "время 24 ч", "время 72 ч"]
    assert set(order) == set(exits)
    figs: list[str] = []
    insts, trades, total, ends = {}, [], [], []
    warn = {"фигура не нашлась": 0, "вход не по открытию свечи": 0, "не закрыты к концу данных": 0}
    for inst in hp.INSTRUMENTS:
        t = pd.read_parquet(hp.DER / f"{inst}_trades.parquet")
        t = t[t["вход"] == "честно"]
        total.append(t[["инструмент", "направление", "выход", "open_dt", "profit_pct", "side", "фигура"]])
        t = t[t["open_dt"] >= y0].sort_values(["open_dt", "выход"])
        p = pd.read_parquet(hp.DER / f"{inst}_picks.parquet")
        p = p[p["signal_idx"].isin(set(t["signal_idx"]))]
        first = p["pivot_idx"].str.split(";").str[0].astype(int)      # у флагов древко начинается раньше start_idx
        a = max(0, int(min(first.min(), p["start_idx"].min())) - 60)
        b, _ = h95_bars(hp, inst, a)
        pats, where = [], {}
        for r in p.itertuples():
            key = (int(r.signal_idx), int(r.direction), r.name_ru)
            if key in where:
                continue
            where[key] = len(pats)
            px = [num(float(v), 5) for v in r.pivot_price.split(";")]
            pats.append({"p": [[int(i) - a, v] for i, v in zip(r.pivot_idx.split(";"), px)],
                         "k": int(r.known_at) - a, "b": int(r.breakout_idx) - a, "sg": int(r.signal_idx) - a,
                         "tp": num(r.target, 5), "sl": num(r.stop, 5), "q": num(r.score, 2)})
        o = b["open"].to_numpy(float)                            # o[номер - a]
        tm = b["time"].to_numpy()
        name = {"goldfut": "Золото (фьюч.)", "silvfut": "Серебро (фьюч.)"}.get(inst, inst.upper())
        for r in t.itertuples():
            side = 1 if r.side == "buy" else -1
            fig = r.фигура
            pid = where.get((int(r.signal_idx), side, fig))
            if pid is None:
                warn["фигура не нашлась"] += 1
            if abs(o[r.signal_idx + 1 - a] - r.open_price) > 1e-4 * abs(r.open_price):
                warn["вход не по открытию свечи"] += 1
            if fig not in figs:
                figs.append(fig)
            sl = tp = None
            why = {"stop_loss": "стоп", "take_profit": "цель", "timeout": "срок"}[r.exit_reason]
            if r.выход == "ATR 6/6":
                sl = r.open_price - side * 6 * r.atr_at_entry
                if why == "стоп" and side * (r.exit_price - sl) > 1e-6 * abs(sl):
                    why = "трейлинг"
            elif r.выход == "цель" and pid is not None:
                sl, tp = pats[pid]["sl"], pats[pid]["tp"]
            if why == "срок" and r.close_dt >= pd.Timestamp(tm[-1]):
                why = "конец данных"
                warn["не закрыты к концу данных"] += 1
            trades.append([name, [order.index(r.выход), sides.index(r.направление)], [fig, 0 if side > 0 else 1],
                           side, H94.epoch(r.open_dt), H94.epoch(r.close_dt), num(r.open_price, 5),
                           num(r.exit_price, 5), [num(r.profit_pct, 3)], why, pid, num(sl, 5), num(tp, 5), ""])
        s = b
        insts[name] = {**candles(s["time"].to_numpy(), s["open"], s["high"], s["low"], s["close"], 3600), "pats": pats}
        ends.append((name, pd.Timestamp(tm[-1])))
        print(f"{name}: свечей {len(s)}, данные до {tm[-1]}, сделок (все прогоны) {len(t)}, фигур {len(pats)}", flush=True)
        del b, s, o
        gc.collect()

    al = pd.concat(total, ignore_index=True)
    x = al[al["open_dt"] >= y0]
    figs = x[(x["направление"] == "все") & (x["выход"] == "ATR 6/6")]["фигура"].value_counts().index.tolist() + \
        [f for f in figs if f not in set(x[(x["направление"] == "все") & (x["выход"] == "ATR 6/6")]["фигура"])]
    for tr in trades:
        tr[2][0] = figs.index(tr[2][0])

    # сверка с итогом первой итерации: exits.csv (портфель, итог = сумма / 21 инструмент)
    ex = pd.read_csv(RES / "h95_patterns" / "exits.csv")
    print("\nсверка с exits.csv: направление, выход, период — сделок / PF / итог (наши → в файле)")
    n_inst = al["инструмент"].nunique()
    for r in ex.itertuples(index=False):
        lo, hi = ("2021", "2024") if r.период.startswith("выбор") else ("2024", "2100")
        v = al[(al["направление"] == r.направление) & (al["выход"] == r.выход) & (al["open_dt"] >= lo) & (al["open_dt"] < hi)]["profit_pct"]
        ok = len(v) == r.сделок and abs(pf(v) - r.PF) < 0.005 and abs(v.sum() / n_inst - r.итог) < 0.05
        print(f"  {r.направление:12s} {r.выход:10s} {r.период:20s} {len(v)}→{r.сделок}  {pf(v):.3f}→{r.PF:.3f}  "
              f"{v.sum() / n_inst:.2f}→{r.итог:.2f}  {'ок' if ok else 'РАСХОЖДЕНИЕ'}")
    print("\n2026 год по прогонам:")
    g = x.groupby(["направление", "выход"])["profit_pct"]
    print(g.agg(сделок="size", PF=pf, сумма="sum", средняя="mean").round(3).to_string())
    for d in sides:
        for e in order:
            q = x[(x["направление"] == d) & (x["выход"] == e)].groupby("фигура")["profit_pct"]
            print(f"\n2026, {d}, {e}\n" + q.agg(сделок="size", PF=pf, сумма="sum", средняя="mean").round(2)
                  .sort_values("сделок", ascending=False).to_string())
    for d in sides:
        q = x[x["направление"] == d].groupby(["инструмент", "выход"])["profit_pct"]
        print(f"\n2026, {d}, по бумагам\n" + q.agg(n="size", PF=pf, сумма="sum").round(2).unstack().to_string())
    print("\nпредупреждения:", warn)

    early = ", ".join(f"{n} — {d:%d.%m}" for n, d in ends if d < max(e for _, e in ends) - pd.Timedelta(days=20))
    last = max(e for _, e in ends)
    spec = {
        "title": "H95, итерация 2: сделки по фигурам, 2026 год",
        "sub": f"21 инструмент, часовые свечи, честный вход (фигура уже видна и пробита). Данные до {last:%d.%m.%Y}"
               + (f", раньше заканчиваются: {early}" if early else ""),
        "unit": "%", "eqTitle": "накопленный итог показанных сделок, % (каждая сделка на один и тот же объём)",
        "ctx": [15, 15], "kind": "сделок",
        "selects": [{"t": "Выход", "o": ["ATR 6/6", "цель фигуры", "через 24 ч", "через 72 ч"], "d": 0},
                    {"t": "Прогон", "o": ["лонг и шорт", "только лонг"], "d": 0}],
        "facets": [{"t": "фигура", "o": figs}, {"t": "сторона", "o": ["лонг", "шорт"]}],
        "stats": TRADE_STATS, "eq": 0, "insts": insts, "trades": trades,
        "note": """<p><b>Что на графике.</b> Синяя ломаная — контур фигуры по её опорным вершинам и впадинам; голубая
полоса — фигура; оранжевая полоса — час, когда фигура стала видна и пробита (сигнал); вход — по открытию следующего
часа. Зелёная или красная полоса — сделка держится. Лонг — синяя стрелка вверх под свечой, шорт — фиолетовая стрелка
вниз над свечой.</p>
<p><b>Выходы.</b> «ATR 6/6» — стоп 6 ATR часа от входа, после хода на 3 ATR стоп подтягивается за ценой на
расстоянии 6 ATR, не дольше 240 ч (на графике — начальный стоп). «Цель фигуры» — цель на высоту фигуры, стоп за
противоположный край. «Через 24 ч / 72 ч» — выход по времени, без стопа.</p>
<p><b>Прогоны.</b> «Лонг и шорт» и «только лонг» — два разных расчёта, складывать их нельзя: одновременно в бумаге
одна сделка, и в первом расчёте шорт занимает место, на котором во втором открылся бы лонг. Поэтому лонги первого
расчёта не равны второму расчёту.</p>
<p><b>Итоги</b> — после издержек (комиссия, проскальзывание, перенос позиции). Сумма % — простая сумма по сделкам на
одинаковый объём, не доходность счёта. PF — сумма прибылей к сумме убытков; больше 1 — в плюс. «Конец данных» — сделка
не успела закрыться, взята последняя цена. Цены акций с поправкой на дивиденды: старые свечи чуть ниже, чем в
терминале.</p>""",
    }
    build(RES / "h95_2" / "trades_2026.html", spec)


# ─────────────────────────────── H74: 762 фигуры ───────────────────────────────

def h74() -> None:
    import h74_patterns as hp

    ev = pd.read_pickle(hp.REP / "events.pkl")
    fw = pd.read_csv(hp.REP / "forward.csv", parse_dates=["date"]).set_index(["ticker", "pat", "date"])
    oc = pd.read_csv(hp.REP / "ocenki_2026-12-18.csv", sep=";", encoding="utf-8-sig")
    rate = dict(zip(oc["id"], oc["оценка"]))
    ev["id"] = ev["ticker"] + "-" + ev["pat"] + "-" + ev["date"].dt.strftime("%Y%m%d")
    print(f"фигур {len(ev)}, повторов id {int(ev['id'].duplicated().sum())}, оценок {len(oc)}, "
          f"из них нашлись {int(oc['id'].isin(ev['id']).sum())}")
    order = ev["pat"].value_counts().index.tolist()
    marks = ["фигура", "не фигура", "не знаю", None]
    insts, trades, rows = {}, [], []
    bad = {"дата не совпала": 0, "исход не совпал с forward.csv": 0, "нет исхода": 0}
    for tk in hp.TICKERS:
        h = hp.hourly(tk)
        d = hp.to_daily(h)
        c = h["close"].to_numpy(float)
        tr = pd.concat([h["high"] - h["low"], (h["high"] - h["close"].shift()).abs(),
                        (h["low"] - h["close"].shift()).abs()], axis=1).max(axis=1)
        atr = tr.rolling(24, min_periods=12).mean().to_numpy(float)
        hi, di = h.index, d.index
        pats = []
        for e in ev[ev["ticker"] == tk].sort_values("date").itertuples():
            if di[e.brk] != e.date or di[e.i0] != e.start:
                bad["дата не совпала"] += 1
            k = int(hi.searchsorted(e.date + pd.Timedelta(days=1)))              # как в h74_patterns.forward
            v, mk, tin, tout, pin, pout = [None] * 4, [], None, None, None, None
            if k < len(hi):
                tin, pin = hi[k].normalize(), c[k]
            if k < len(hi) - 72 and np.isfinite(atr[k]) and atr[k] > 0:
                v = [(c[k + 72] / c[k] - 1) * 100, (c[k + 24] / c[k] - 1) * 100, (c[k + 24] - c[k]) / atr[k],
                     (c[k + 72] - c[k]) / atr[k]]
                f = fw.loc[(tk, e.pat, e.date)]
                if abs(float(f["h72"]) - v[3]) > 1e-6 or abs(float(f["h24"]) - v[2]) > 1e-6:
                    bad["исход не совпал с forward.csv"] += 1
                mk = [[H94.epoch(hi[k + 24].normalize()), f"24 ч {v[1]:+.1f}%", 1 if v[1] > 0 else -1]]
                tout, pout = hi[k + 72].normalize(), c[k + 72]
            else:
                bad["нет исхода"] += 1
            r = rate.get(e.id)
            pts = {}
            for i, p in sorted(e.pts):
                pts.setdefault(int(i), p)
            pats.append({"p": [[i, num(p, 5)] for i, p in pts.items()],
                         "ln": [[int(a), num(pa, 5), int(z), num(pz, 5)] for a, pa, z, pz in e.lines],
                         "k": int(e.brk), "b": int(e.brk), "sg": int(e.brk)})
            trades.append([tk, [], [order.index(e.pat), marks.index(r), 0 if e.part == "выбор" else 1], 1,
                           H94.epoch(tin if tin is not None else e.date), None if tout is None else H94.epoch(tout),
                           num(pin, 5), num(pout, 5), [num(q, 3) for q in v], "72 ч" if tout is not None else "нет данных",
                           len(pats) - 1, None, None, e.note or "", mk])
            rows.append({"pat": e.pat, "оценка": r or "не оценена", "часть": e.part, "p72": v[0], "p24": v[1], "a24": v[2],
                         "a72": v[3]})
        insts[tk] = {**candles(di.to_numpy(), d["open"], d["high"], d["low"], d["close"], 86400), "pats": pats}
        print(f"{tk}: дней {len(d)} ({di[0].date()} … {di[-1].date()}), фигур {len(pats)}", flush=True)
        del h, d, c, tr, atr
        gc.collect()
    w = pd.DataFrame(rows).astype({k: float for k in ("p72", "p24", "a24", "a72")})
    agg = dict(n=("p72", "size"), с_исходом=("p72", "count"), a24=("a24", "mean"), a72=("a72", "mean"), p24=("p24", "mean"),
               p72=("p72", "mean"), рост72=("p72", lambda s: (s.dropna() > 0).mean() * 100))
    for by in (["pat"], ["оценка"], ["pat", "оценка"], ["pat", "часть"]):
        print("\n" + w.groupby(by).agg(**agg).round(2).to_string())
    print("всего", w[["a24", "a72", "p24", "p72"]].mean().round(3).to_dict(), "проверки:", bad)
    base = pd.read_csv(hp.REP / "baseline.csv")
    bm = base.groupby("h").apply(lambda g: float(np.average(g["mean"], weights=g["n"])), include_groups=False)
    spec = {
        "title": "H74, итерация 2: 762 найденные фигуры на дневных свечах",
        "sub": "19 акций, 2015–2026, пороги первой итерации; оценки «на глаз» — 202 примера, файл от 18.12",
        "unit": "%", "eqTitle": "накопленный ход за 72 часа торгов по показанным фигурам, % (без издержек)",
        "ctx": [15, 25], "kind": "фигур", "daily": 1, "selects": [],
        "facets": [{"t": "фигура", "o": [hp.PATS[p] for p in order]},
                   {"t": "оценка человека", "o": ["признана фигурой", "не признана", "«не знаю»", "не оценена"]},
                   {"t": "период", "o": ["2015–2020", "2021–2026"]}],
        "stats": [{"t": "фигур", "f": "n"}, {"t": "через 24 ч, %", "f": "mean", "k": 1},
                  {"t": "через 72 ч, %", "f": "mean", "k": 0}, {"t": "через 24 ч, ATR", "f": "mean", "k": 2},
                  {"t": "через 72 ч, ATR", "f": "mean", "k": 3}, {"t": "рост к 72 ч, %", "f": "win", "k": 0}],
        "eq": 0, "insts": insts, "trades": trades,
        "note": f"""<p><b>Что на графике.</b> Синяя ломаная — опорные точки фигуры, оранжевый пунктир — её линии (уровень
пробоя, линия шеи, стороны треугольника). Голубая полоса — фигура, оранжевая — день пробоя: закрытие выше линии, в этот
момент фигура стала видна. Все шесть фигур — на рост, поэтому вход везде лонг.</p>
<p><b>Вход и исход</b> — как в первой итерации: цена закрытия первого часа следующего торгового дня; исход — цена через
24 и 72 часа торгов (считаются часы основной сессии 10–18, то есть примерно 3 и 8 торговых дней). Это не сделки со
стопом и целью, а ход цены после пробоя, издержки не вычтены. ATR — средний размах часовой свечи за 24 часа до входа.
Для сравнения, обычный час рынка: {bm[24]:+.2f} ATR через 24 ч и {bm[72]:+.2f} через 72 ч.</p>
<p><b>Оценки.</b> «Признана фигурой» — 57 примеров из 202 (28 %), «не признана» — 112, «не знаю» — 33; остальные 560
фигур никто не оценивал: на странице оценки было до 40 примеров каждого вида. У фигур в самом конце данных исхода
ещё нет.</p>""",
    }
    build(RES / "h74_2" / "figures.html", spec)


# ─────────────────────────────── H109: покупка после обвала ───────────────────────────────

def h109() -> None:
    import h109_rules as Q

    t = Q.load()
    s = t[t["year"].between(*Q.SEL)]
    thr = float(s["vol5"].quantile(0.75))                        # тот же порог, что выбрал h109_rules (верхняя четверть)
    print(f"порог vol5: {thr:.4f}; на выборе сделок с правилом {int((s['vol5'] >= thr).sum())}")
    t = t[t["year"].between(*Q.CHK)].copy()
    keys = ["tk", "t_sig"]
    tr = pd.concat([pd.read_parquet(Q.DER4 / f"{k}.parquet", columns=[*keys, "t_in", "px_out", "stop_px", "stop", "exit"])
                    for k in t["tk"].unique()], ignore_index=True)
    tr = tr[(tr["stop"] == Q.STOP) & (tr["exit"] == Q.EXIT)].drop(columns=["stop", "exit"])
    ad = pd.concat([pd.read_parquet(Q.DER3 / f"{k}.parquet", columns=[*keys, "stop", "exit", "adj"])
                    for k in t["tk"].unique()], ignore_index=True)
    ad = ad[(ad["stop"] == "нет") & (ad["exit"] == "середина падения")][[*keys, "adj"]]
    n = len(t)
    t = t.merge(tr, on=keys).merge(ad, on=keys).sort_values("t_sig").reset_index(drop=True)
    assert len(t) == n
    t["rule"] = t["vol5"] >= thr
    for nm, x in (("все", t), ("правило выполнено", t[t["rule"]]), ("не выполнено", t[~t["rule"]])):
        print(f"{nm}: сделок {len(x)}, PF {pf(x['ret']):.3f}, итог {x['ret'].sum():+.1f}%, "
              f"в плюсе {(x['ret'] > 0).mean() * 100:.0f}%")
    print(t.groupby(["rule", "year"])["ret"].agg(n="size", PF=pf, сумма="sum").round(2).to_string())
    print(t.groupby(["tk", "rule"])["ret"].agg(n="size", PF=pf, сумма="sum").round(2).unstack().to_string())
    years = sorted(int(y) for y in t["year"].unique())
    insts, trades, bad = {}, [], 0
    for tk in sorted(t["tk"].unique(), key=lambda k: -int((t["tk"] == k).sum())):
        g = t[t["tk"] == tk]
        b = pd.read_parquet(ROOT / "data" / "derived" / "hourly" / f"{tk}.parquet")
        b = b[b.index >= "2020-12-01"][["open", "high", "low", "close"]]
        if g["t_out"].max() > b.index[-1]:                       # хвост новее часового кеша — из свечей итерации 3
            q = pd.read_parquet(Q.DER3 / f"bars1h_{tk}.parquet").set_index("time")[["open", "high", "low", "close"]]
            b = pd.concat([b, q[q.index > b.index[-1]]])
        pats = []
        tm = b.index
        pos = lambda x: max(0, int(tm.searchsorted(pd.Timestamp(x), side="right")) - 1)  # noqa: E731
        for r in g.itertuples():
            k = 1 / r.adj                                        # к ценам терминала (в таблице — с поправкой на дивиденды)
            t0 = pd.Timestamp(r.t_sig) - pd.Timedelta(minutes=120)
            i0, i1 = pos(t0), pos(r.t_sig)
            bar = b.iloc[pos(r.t_in)]
            if not bar["low"] * 0.999 <= r.entry * k <= bar["high"] * 1.001:
                bad += 1
            sig_px = r.p0 * (1 + r.move_pct / 100) * k
            pats.append({"p": [[i0, num(r.p0 * k, 5)], [i1, num(sig_px, 5)]] if i1 > i0 else [[i1, num(sig_px, 5)]],
                         "k": i1, "b": i1, "sg": i1})
            x = f"падение {r.move_pct:.2f}% · объём ×{r.vol5:.1f}"
            if np.isfinite(r.mkt_pct):
                x += f" · рынок {r.mkt_pct:+.2f}%"
            trades.append([tk, [], [0 if r.rule else 1, years.index(int(r.year))], 1, H94.epoch(r.t_in), H94.epoch(r.t_out),
                           num(r.entry * k, 5), num(r.px_out * k, 5), [num(r.ret, 3)], r.why, len(pats) - 1,
                           num(r.stop_px * k, 5), None, x])
        insts[tk] = {**candles(tm.to_numpy(), b["open"], b["high"], b["low"], b["close"], 3600), "pats": pats}
        print(f"{tk}: свечей {len(b)} до {tm[-1]}, сделок {len(g)}, последняя {g['t_out'].max()}", flush=True)
        del b
        gc.collect()
    print("вход вне часовой свечи:", bad)
    spec = {
        "title": "H109, итерация 2: покупка после обвала с правилом объёма, 2021–2026",
        "sub": f"19 акций, часовые свечи. Падение на 1.5 дневных ATR за 120 минут → покупка; правило: объём последних "
               f"5 минут не меньше {thr:.1f} обычных. Стоп 4 %, выход на закрытии дня",
        "unit": "%", "eqTitle": "накопленный итог показанных сделок, % (каждая сделка на один и тот же объём)",
        "ctx": [40, 14], "kind": "сделок", "selects": [], "dim": 1,
        "facets": [{"t": "правило объёма", "o": ["выполнено", "не выполнено"]}, {"t": "год", "o": [str(y) for y in years]}],
        "stats": TRADE_STATS, "eq": 0, "insts": insts, "trades": trades,
        "note": f"""<p><b>Что на графике.</b> Синяя линия — падение: от цены за 120 минут до сигнала к цене сигнала.
Оранжевая полоса — час сигнала, зелёная или красная — сделка держится. Вход — на открытии минуты после сигнала, поэтому
на часовой свече стрелка стоит на том же часе. Сделки, где правило не выполнено, на графике и в списке бледнее.</p>
<p><b>Правило.</b> Объём последних 5 минут перед сигналом делится на обычный объём 5 минут (среднее за 20 прошлых дней).
Порог {thr:.2f} выбран на 2016–2020 годах, показаны только годы проверки — 2021–2026. Порог подобран не по этим
сделкам, но само правило — одно из 13 проверенных, поэтому часть преимущества может быть везением отбора.</p>
<p><b>Итоги</b> — после издержек 0.1 % на сделку. Стоп 4 % от цены входа. Сумма % — простая сумма по сделкам на одинаковый
объём, не доходность счёта. PF — сумма прибылей к сумме убытков. Цены — как в терминале, без поправки на дивиденды.
Время московское.</p>""",
    }
    build(RES / "h109_2" / "trades.html", spec)


# ─────────────────────────────── страница ───────────────────────────────

TEMPLATE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>@@TITLE@@</title>
<style>
:root { color-scheme: light dark; --bg:#fff; --ink:#1d2433; --muted:#667085; --line:#e4e7ec; --up:#16a34a; --down:#dc2626; --sel:#e6efff;
  --blue:#2a78d6; --orange:#eb6834; --violet:#8b3fd1; --fig:rgba(42,120,214,.10); --sig:rgba(235,104,52,.38); --win:rgba(22,163,74,.12); --los:rgba(220,38,38,.11); }
@media (prefers-color-scheme: dark) { :root { --bg:#11151c; --ink:#e6e9ef; --muted:#98a2b3; --line:#2a313c; --sel:#1d2f4d; --blue:#5b9df0; --violet:#b98af0;
  --fig:rgba(91,157,240,.14); } }
* { box-sizing:border-box; }
html,body { margin:0; height:100%; }
body { display:flex; flex-direction:column; background:var(--bg); color:var(--ink); font:14px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }
header { padding:8px 14px 6px; border-bottom:1px solid var(--line); }
h1 { font-size:16.5px; margin:0; }
.sub { color:var(--muted); font-size:12.5px; }
button { border:1px solid var(--line); background:var(--bg); color:var(--ink); border-radius:6px; padding:3px 9px; cursor:pointer; font:inherit; font-size:12.5px; }
button.on { background:var(--sel); border-color:var(--blue); font-weight:600; }
.row { display:flex; gap:5px 6px; align-items:center; flex-wrap:wrap; margin-top:5px; }
.row .t { color:var(--muted); font-size:12.5px; margin-left:8px; } .row .t:first-child { margin-left:0; }
.sum { overflow-x:auto; margin-top:6px; }
.sum table { border-collapse:collapse; font-size:12px; font-variant-numeric:tabular-nums; }
.sum th, .sum td { padding:1px 8px; text-align:right; border-left:1px solid var(--line); white-space:nowrap; }
.sum th { font-weight:500; white-space:normal; vertical-align:bottom; line-height:1.2; max-width:118px; }
.sum th:first-child, .sum td:first-child { text-align:left; border-left:0; color:var(--muted); white-space:nowrap; }
.sum .g th { color:var(--muted); text-align:left; font-size:11.5px; padding-bottom:0; max-width:none; }
.sum .h th[data-f] { cursor:pointer; color:var(--blue); } .sum .h th[data-f]:hover { text-decoration:underline; }
.sum .on { background:var(--sel); font-weight:600; }
.sum .first { border-left:2px solid var(--muted); }
main { flex:1; min-height:0; display:flex; }
#chart { flex:1; min-width:0; position:relative; }
#eqBox { height:112px; border-top:1px solid var(--line); position:relative; } #eq { height:100%; }
.cap { position:absolute; left:10px; top:3px; z-index:3; font-size:11.5px; color:var(--muted); pointer-events:none; }
aside { width:470px; border-left:1px solid var(--line); display:flex; flex-direction:column; min-height:0; }
.nav { display:flex; gap:6px; padding:6px 8px; border-bottom:1px solid var(--line); align-items:center; }
.nav .pos { margin-left:auto; color:var(--muted); font-size:12.5px; }
.list { overflow:auto; flex:1; }
.list table { border-collapse:collapse; width:100%; font-size:12.5px; font-variant-numeric:tabular-nums; }
.list th { position:sticky; top:0; z-index:2; background:var(--bg); text-align:left; color:var(--muted); font-weight:500; padding:4px 6px; border-bottom:1px solid var(--line); }
.list td { padding:3px 6px; border-bottom:1px solid var(--line); vertical-align:top; }
tr.c { cursor:pointer; } tr.c:hover, tr.sel { background:var(--sel); } tr.sel td { font-weight:600; } tr.dim td { opacity:.55; } tr.sel.dim td { opacity:1; }
.u { color:var(--up); } .d { color:var(--down); } .n { color:var(--muted); font-size:11px; font-weight:400; }
.L { color:var(--blue); } .S { color:var(--violet); }
.legend { position:absolute; left:8px; top:6px; z-index:3; font-size:12px; max-width:calc(100% - 90px); color:var(--ink);
  background:color-mix(in srgb, var(--bg) 86%, transparent); padding:3px 7px; border-radius:4px; pointer-events:none; }
details { border-top:1px solid var(--line); padding:4px 14px; font-size:12.5px; } details p { margin:5px 0; max-width:120ch; } details[open] { max-height:42vh; overflow:auto; }
summary { cursor:pointer; color:var(--muted); }
@media (max-width: 860px) { body { height:auto; } main { flex-direction:column; } #chart { flex:none; height:58vh; } aside { width:auto; border-left:0; border-top:1px solid var(--line); height:44vh; } }
</style></head>
<body>
<header>
  <button id="fold" style="float:right">скрыть сводку</button><h1 id="title"></h1><div class="sub" id="sub"></div>
  <div class="row" id="selects"></div>
  <div class="row" id="tabs"></div>
  <div class="sum"><table id="sum"></table></div>
</header>
<main>
  <div id="chart"><div class="legend" id="legend"></div></div>
  <aside>
    <div class="nav"><button id="prev">← пред.</button><button id="next">след. →</button><button id="all">весь график</button><span class="pos" id="pos"></span></div>
    <div class="list"><table><thead><tr id="lh"></tr></thead><tbody id="rows"></tbody></table></div>
  </aside>
</main>
<div id="eqBox"><div class="cap" id="eqCap"></div><div id="eq"></div></div>
<details><summary>Как читать график и как посчитано</summary><div id="note"></div></details>
<script>@@LWC@@</script>
<script>
const D = @@DATA@@;
const $ = id => document.getElementById(id);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/-(?=\d)/g, '−');
// запись сделки: массив → объект
const T = D.trades.map((a, i) => ({ id: i + 1, tk: a[0], sel: a[1], f: a[2], s: a[3], tin: a[4], tout: a[5], pin: a[6], pout: a[7], v: a[8], why: a[9], pat: a[10], sl: a[11], tp: a[12], x: a[13], mk: a[14] || [] }));
const names = Object.keys(D.insts), ALL = '*';
const st = { tk: ALL, sel: D.selects.map(s => s.d), f: D.facets.map(() => null) };
let list = [], cur = -1, shown = null, times = [], lines = [], extra = [], levels = [];

$('title').textContent = D.title; $('sub').textContent = D.sub; $('note').innerHTML = D.note; $('eqCap').textContent = D.eqTitle;

const p2 = n => String(n).padStart(2, '0');
const fmt = t => { const d = new Date(t * 1000); const s = p2(d.getUTCDate()) + '.' + p2(d.getUTCMonth() + 1) + '.' + String(d.getUTCFullYear()).slice(2); return D.daily ? s : s + ' ' + p2(d.getUTCHours()) + ':' + p2(d.getUTCMinutes()); };
const sg = (x, n = 2) => { if (x == null || !isFinite(x)) return '—'; const a = Math.abs(x).toFixed(n); return (+a === 0 ? '' : x > 0 ? '+' : '−') + a; };
const cls = x => x > 0 ? 'u' : x < 0 ? 'd' : '';
const idxOf = t => { let lo = 0, hi = times.length - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (times[m] <= t) lo = m; else hi = m - 1; } return lo; };

function decode(c) {                                   // свечи из разностей; считаются один раз на инструмент
  if (c.data) return c.data;
  const k = 10 ** c.dec, out = []; let t = c.t0, pc = 0;
  for (let i = 0; i < c.b.length; i += 5) {
    t += c.b[i] * c.step; const o = pc + c.b[i + 1], cl = o + c.b[i + 2];
    out.push({ time: t, open: o / k, high: (Math.max(o, cl) + c.b[i + 3]) / k, low: (Math.min(o, cl) - c.b[i + 4]) / k, close: cl / k }); pc = cl;
  }
  c.b = null; return c.data = out;
}
const F = {
  n: a => [a.length, String(a.length)],
  win: (a, k) => { const v = a.map(t => t.v[k]).filter(x => x != null); return v.length ? [0, (v.filter(x => x > 0).length / v.length * 100).toFixed(0)] : [0, '—']; },
  pf: (a, k) => { let w = 0, l = 0; a.forEach(t => { const x = t.v[k]; if (x > 0) w += x; else if (x != null) l -= x; }); return !a.length ? [0, '—'] : l ? [w / l - 1, (w / l).toFixed(2)] : [1, '∞']; },
  sum: (a, k) => { if (!a.length) return [0, '—']; const s = a.reduce((q, t) => q + (t.v[k] || 0), 0); return [s, sg(s, 1)]; },
  mean: (a, k) => { const v = a.map(t => t.v[k]).filter(x => x != null); if (!v.length) return [0, '—']; const m = v.reduce((q, x) => q + x, 0) / v.length; return [m, sg(m, 2)]; },
};
const inScope = t => (st.tk === ALL || t.tk === st.tk) && t.sel.every((v, i) => v === st.sel[i]);
const byF = (t, skip) => t.f.every((v, i) => i === skip || st.f[i] === null || st.f[i] === v);

function summary() {
  const base = T.filter(inScope), cols = [{ t: 'всего по фильтру', a: base.filter(t => byF(t, -1)), k: -1 }];
  D.facets.forEach((fc, i) => { const b = base.filter(t => byF(t, i)); fc.o.forEach((o, j) => cols.push({ t: o, a: b.filter(t => t.f[i] === j), k: i, j, first: j === 0 })); });
  const c = q => (q.first ? 'first ' : '') + (q.k >= 0 && st.f[q.k] === q.j ? 'on' : '');
  $('sum').innerHTML = '<tr class="g"><th></th><th></th>' + D.facets.map(fc => `<th class="first" colspan="${fc.o.length}">${esc(fc.t)} (щелчок — фильтр)</th>`).join('') + '</tr>' +
    '<tr class="h"><th></th>' + cols.map(q => `<th class="${c(q)}" data-f="${q.k},${q.j ?? ''}">${esc(q.t)}</th>`).join('') + '</tr>' +
    D.stats.map(s => `<tr><td>${s.t}</td>` + cols.map(q => { const [m, txt] = F[s.f](q.a, s.k); return `<td class="${c(q)} ${'n win'.includes(s.f) ? '' : cls(m)}">${txt}</td>`; }).join('') + '</tr>').join('');
}
function controls() {
  $('selects').innerHTML = D.selects.map((s, i) => `<span class="t">${s.t}:</span>` + s.o.map((o, j) => `<button data-s="${i},${j}" class="${st.sel[i] === j ? 'on' : ''}">${o}</button>`).join('')).join('');
  const cnt = {}; T.forEach(t => { if (t.sel.every((v, i) => v === st.sel[i]) && byF(t, -1)) cnt[t.tk] = (cnt[t.tk] || 0) + 1; });
  $('tabs').innerHTML = [ALL, ...names].map(n => `<button data-tk="${esc(n)}" class="${st.tk === n ? 'on' : ''}">${n === ALL ? 'Все бумаги' : esc(n)} <span class="n">${n === ALL ? Object.values(cnt).reduce((a, b) => a + b, 0) : cnt[n] || 0}</span></button>`).join('');
}
const dim = t => D.dim && t.f[0] === 1;
function refresh(keep) {                                // пересобрать всё после смены фильтра; keep — id открытой сделки
  list = T.filter(t => inScope(t) && byF(t, -1)).sort((a, b) => a.tin - b.tin || a.id - b.id);
  controls(); summary();
  const all = st.tk === ALL;
  $('lh').innerHTML = '<th>№</th>' + (all ? '<th>бумага</th>' : '') + `<th>вход${D.daily ? '' : ', МСК'}</th><th>выход</th><th>итог</th>`;
  $('rows').innerHTML = list.map((t, i) => `<tr class="c ${dim(t) ? 'dim' : ''}" data-i="${i}"><td>${t.id}</td>` + (all ? `<td>${esc(t.tk)}</td>` : '') +
    `<td><span class="${t.s > 0 ? 'L' : 'S'}">${t.s > 0 ? '▲' : '▼'}</span> ${fmt(t.tin)}<div class="n">${esc(tag(t))}</div></td><td>${t.tout ? fmt(t.tout) : '—'}<div class="n">${t.why}</div></td>` +
    `<td class="${cls(t.v[0])}">${sg(t.v[0])}${t.v[0] == null ? '' : '%'}</td></tr>`).join('') || '<tr><td colspan="5" class="n">Под фильтр ничего не попало</td></tr>';
  const pts = []; let acc = 0;
  list.filter(t => t.tout && t.v[D.eq] != null).sort((a, b) => a.tout - b.tout).forEach(t => { acc += t.v[D.eq]; if (pts.length && pts[pts.length - 1].time === t.tout) pts[pts.length - 1].value = acc; else pts.push({ time: t.tout, value: acc }); });
  eqLine.setData(pts); eqChart.timeScale().fitContent();
  cur = -1;
  const k = keep ? list.findIndex(t => t.id === keep) : -1;
  if (k >= 0) show(k); else overview();
}
const tag = t => [D.facets[0].o[t.f[0]], D.daily ? D.facets[1].o[t.f[1]] : '', t.x].filter(Boolean).join(' · ');
function setInst(n) {
  if (shown === n) return;
  shown = n; const data = decode(D.insts[n]); times = data.map(c => c.time);
  const dec = D.insts[n].dec; cs.applyOptions({ priceFormat: { type: 'price', precision: dec, minMove: 1 / 10 ** dec } });
  chart.applyOptions({ watermark: { visible: true, text: n, fontSize: 40, color: css('--line'), horzAlign: 'right', vertAlign: 'bottom' } });
  cs.setData(data);
}
function clear() { lines.forEach(l => cs.removePriceLine(l)); lines = []; extra.forEach(s => chart.removeSeries(s)); extra = []; levels = []; band.setData([]); }
function markers(sel) {
  const m = [], c1 = css('--blue'), c2 = css('--violet'), mut = css('--muted');
  list.forEach(t => {
    if (t.tk !== shown || (sel && t.id === sel.id)) return;
    m.push({ time: times[idxOf(t.tin)], position: t.s > 0 ? 'belowBar' : 'aboveBar', shape: t.s > 0 ? 'arrowUp' : 'arrowDown', color: sel || dim(t) ? mut : t.s > 0 ? c1 : c2, text: sel ? '' : '№' + t.id, size: sel ? .6 : 1 });
  });
  if (sel) {
    const t = sel, P = pat(t);
    if (P && !D.dim) {
      const up = t.s > 0 ? 'aboveBar' : 'belowBar';
      if (P.b === P.k) m.push({ time: times[P.k], position: up, shape: 'circle', color: css('--orange'), text: 'пробой, фигура видна' });
      else { m.push({ time: times[P.b], position: up, shape: 'circle', color: css('--orange'), text: 'пробой' }); m.push({ time: times[P.k], position: up, shape: 'circle', color: css('--orange'), text: 'фигура видна' }); }
    }
    m.push({ time: times[idxOf(t.tin)], position: t.s > 0 ? 'belowBar' : 'aboveBar', shape: t.s > 0 ? 'arrowUp' : 'arrowDown', color: t.s > 0 ? c1 : c2, text: (t.s > 0 ? 'лонг' : 'шорт') + ' №' + t.id, size: 1.6 });
    t.mk.forEach(q => m.push({ time: times[idxOf(q[0])], position: 'aboveBar', shape: 'square', color: q[2] > 0 ? css('--up') : css('--down'), text: esc(q[1]), size: .7 }));
    if (t.tout) m.push({ time: times[idxOf(t.tout)], position: t.s > 0 ? 'aboveBar' : 'belowBar', shape: 'square', color: t.v[0] > 0 ? css('--up') : css('--down'), text: t.why + ' ' + sg(t.v[0]) + '%' });
  }
  cs.setMarkers(m.sort((a, b) => a.time - b.time));     // библиотека требует метки по возрастанию времени
}
const pat = t => t.pat == null ? null : D.insts[t.tk].pats[t.pat];
function overview() {
  clear(); cur = -1; setInst(st.tk === ALL ? (shown || (list[0] ? list[0].tk : names[0])) : st.tk);
  markers(null); chart.priceScale('right').applyOptions({ autoScale: true }); chart.timeScale().fitContent();
  document.querySelectorAll('tr.sel').forEach(r => r.classList.remove('sel'));
  $('legend').textContent = `${shown}: выберите строку справа или нажмите → на клавиатуре`; $('pos').textContent = `${D.kind}: ${list.length}`;
}
function seg(pts, o) { const s = chart.addLineSeries({ priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false, ...o }); s.setData(pts); extra.push(s); }
function show(i) {
  if (!list.length) return;
  cur = (i + list.length) % list.length; const t = list[cur], P = pat(t);
  clear(); setInst(t.tk);
  const a = idxOf(t.tin), z = t.tout ? idxOf(t.tout) : Math.min(a + 8, times.length - 1), b = new Map();
  let from = a;
  if (P) {
    from = Math.min(a, P.p[0][0], ...(P.ln || []).map(l => l[0]));
    if (!D.dim) for (let j = from; j <= P.sg; j++) b.set(j, css('--fig'));
    (P.ln || []).forEach(l => { if (l[2] > l[0]) seg([{ time: times[l[0]], value: l[1] }, { time: times[l[2]], value: l[3] }], { color: css('--orange'), lineWidth: 2, lineStyle: 2 }); });
    if (P.p.length > 1) seg(P.p.map(q => ({ time: times[q[0]], value: q[1] })), { color: css('--blue'), lineWidth: 3, pointMarkersVisible: true, pointMarkersRadius: 4 });
  }
  for (let j = a; j <= z; j++) b.set(j, css(t.v[0] == null ? '--fig' : t.v[0] > 0 ? '--win' : '--los'));
  if (P) b.set(P.sg, css('--sig'));
  band.setData([...b.keys()].sort((x, y) => x - y).map(j => ({ time: times[j], value: 1, color: b.get(j) })));
  const line = (price, color, title, style = 2) => { if (price != null) { lines.push(cs.createPriceLine({ price, color: css(color), lineWidth: 1, lineStyle: style, title })); levels.push(price); } };
  line(t.pin, '--blue', 'вход'); line(t.tp, '--up', 'цель'); line(t.sl, '--down', 'стоп'); line(t.pout, '--orange', D.daily ? '72 ч' : 'выход', 3);
  markers(t);
  chart.priceScale('right').applyOptions({ autoScale: true });
  chart.timeScale().setVisibleLogicalRange({ from: from - D.ctx[0], to: Math.max(z + D.ctx[1], from + 50) });
  document.querySelectorAll('tr.sel').forEach(r => r.classList.remove('sel'));
  const tr = $('rows').querySelector(`tr[data-i="${cur}"]`); if (tr) { tr.classList.add('sel'); tr.scrollIntoView({ block: 'nearest' }); }
  $('pos').textContent = `${cur + 1} из ${list.length}`;
  const seen = P && !D.dim ? ` · пробой ${fmt(times[P.b])}` + (P.k !== P.b ? ` · видна ${fmt(times[P.k])}` : '') + (P.q ? ` · оценка кода ${P.q}` : '') : '';
  $('legend').innerHTML = `<b>№${t.id} ${esc(t.tk)}, <span class="${t.s > 0 ? 'L' : 'S'}">${t.s > 0 ? 'лонг' : 'шорт'}</span></b> · ${D.dim ? 'правило объёма ' : ''}${esc(tag(t))}${seen}<br>` +
    `вход ${fmt(t.tin)} по ${t.pin}` + (t.sl != null ? ` · стоп ${t.sl}` : '') + (t.tp != null ? ` · цель ${t.tp}` : '') +
    (t.tout ? ` · выход ${fmt(t.tout)} по ${t.pout} (${t.why})` : ' · исхода ещё нет: данные закончились') +
    (t.v[0] != null ? ` · итог <b class="${cls(t.v[0])}">${sg(t.v[0])}%</b>` : '') + (D.daily && t.v[0] != null ? ` (${sg(t.v[3])} ATR), через 24 ч ${sg(t.v[1])}% (${sg(t.v[2])} ATR)` : '');
  try { history.replaceState(null, '', '#' + t.id); } catch (e) {}
}
function openId(id) {                                    // файл.html#1234 — открыть сделку 1234 в её прогоне
  const t = T[id - 1]; if (!t) return false;
  st.sel = [...t.sel]; st.f = D.facets.map(() => null); st.tk = t.tk; refresh(id); return true;
}
controls(); summary();                                  // шапка — до графиков: иначе она меняет их высоту уже после отрисовки
const opts = () => ({ autoSize: true, layout: { background: { color: css('--bg') }, textColor: css('--muted'), fontSize: 12 },
  grid: { vertLines: { color: css('--line') }, horzLines: { color: css('--line') } }, rightPriceScale: { borderColor: css('--line') },
  localization: { locale: 'ru-RU' } });
const chart = LightweightCharts.createChart($('chart'), { ...opts(), crosshair: { mode: 0 }, timeScale: { borderColor: css('--line'), timeVisible: !D.daily, secondsVisible: false, minBarSpacing: 0.02 } });
const band = chart.addHistogramSeries({ priceScaleId: 'band', priceLineVisible: false, lastValueVisible: false });
chart.priceScale('band').applyOptions({ scaleMargins: { top: 0, bottom: 0 }, visible: false });
const cs = chart.addCandlestickSeries({ upColor: css('--up'), downColor: css('--down'), borderVisible: false, wickUpColor: css('--up'), wickDownColor: css('--down'), priceLineVisible: false, lastValueVisible: false,
  autoscaleInfoProvider: orig => { const r = orig(); if (r && r.priceRange && levels.length) { r.priceRange.minValue = Math.min(r.priceRange.minValue, ...levels); r.priceRange.maxValue = Math.max(r.priceRange.maxValue, ...levels); } return r; } });
const eqChart = LightweightCharts.createChart($('eq'), { ...opts(), timeScale: { borderColor: css('--line'), timeVisible: false } });
const eqLine = eqChart.addLineSeries({ color: css('--blue'), lineWidth: 2, priceLineVisible: false });
$('selects').onclick = e => { const b = e.target.closest('button'); if (!b) return; const [i, j] = b.dataset.s.split(',').map(Number); st.sel[i] = j; refresh(); };
$('tabs').onclick = e => { const b = e.target.closest('button'); if (b) { st.tk = b.dataset.tk; refresh(); } };
$('sum').onclick = e => { const h = e.target.closest('th[data-f]'); if (!h) return; const [i, j] = h.dataset.f.split(',').map(Number); if (i < 0) st.f = st.f.map(() => null); else st.f[i] = st.f[i] === j ? null : j; refresh(cur >= 0 ? list[cur].id : 0); };
$('rows').onclick = e => { const r = e.target.closest('tr.c'); if (r) show(+r.dataset.i); };
$('prev').onclick = () => show(cur < 0 ? list.length - 1 : cur - 1); $('next').onclick = () => show(cur + 1); $('all').onclick = overview;
document.addEventListener('keydown', e => { if (e.key === 'ArrowRight') { e.preventDefault(); show(cur + 1); } if (e.key === 'ArrowLeft') { e.preventDefault(); show(cur < 0 ? list.length - 1 : cur - 1); } });
$('fold').onclick = () => { const h = $('sum').parentNode, on = h.hidden; h.hidden = !on; $('fold').textContent = on ? 'скрыть сводку' : 'показать сводку'; };
window.addEventListener('hashchange', () => openId(+location.hash.slice(1)));
if (!openId(+location.hash.slice(1))) refresh();
</script>
</body></html>
"""


def main(argv: list[str]) -> int:
    cmds = {"h95": h95, "h74": h74, "h109": h109}
    if len(argv) != 1 or argv[0] not in cmds:
        print(__doc__)
        return 1
    cmds[argv[0]]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
