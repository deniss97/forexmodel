"""H98.2 (итерация 2, просьба Тимура): страница со сделками на часовом графике — как файл по Лукойлу (H84), но вместо
объёма по уровням размечены входы правила «пробой уровня».

Две страницы, по образцу docs/results/h84_volume (самодостаточный HTML: данные и Plotly внутри, открывается двойным
щелчком, интернет и вход на claude.ai не нужны):
  * docs/results/h98_2_page/breakout_trades.html — правило итерации 1: вход после пробоя, когда цена отошла от уровня
    на 0.5% (лучший вариант), слой «вход сразу на пробое» для сравнения;
  * docs/results/h98_2_page/reverse_trades.html — обратная идея, одобренная автором: вход на возврате цены за уровень
    (слой для сравнения — правило пробоя).
Рядом кладутся index.html и reverse_index.html — те же страницы, но Plotly с CDN (для артефакта, файл в 30 раз легче).

Данные готовит scripts/h98_2_trades.py (--page и --rev): сделки, часовые свечи и уровни дня по LKOH и SBER с 2025 года.

Запуск: scripts/h98_2_page.py            # обе страницы
        scripts/h98_2_page.py --only brk # только страница правила пробоя
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "h98_2"
DIR = ROOT / "docs" / "results" / "h98_2_page"
TEMPLATE = DIR / "page.template.html"
CACHE = ROOT / "reports" / "h84"                      # тот же локальный Plotly, что у страницы H84
PLOTLY_URL = "https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.34.0/plotly.min.js"
PLOTLY = CACHE / "plotly-2.34.0.min.js"
TICKERS = {"LKOH": "Лукойл", "SBER": "Сбер"}
MAIN_DIST = "0.5%"                                    # лучший вариант итерации 1
REV_MAIN = ("0.5% за уровень", "ATR 2, трейлинг 2")   # лучший по периоду выбора вариант обратной идеи (h98_2_report)
HALVES = [("1-я половина 2025", "2025-01-01", "2025-07-01"), ("2-я половина 2025", "2025-07-01", "2026-01-01"),
          ("2026 год (до июня)", "2026-01-01", "2027-01-01")]


def pf(x: pd.Series) -> float:
    g, l = x[x > 0].sum(), -x[x < 0].sum()
    return float(g / l) if l > 0 else float("nan")


def stats_of(t: pd.DataFrame, base: pd.DataFrame) -> dict:
    """Сводка по бумаге: правило целиком, лонг и шорт отдельно, ложные пробои, сравнение без отступа."""
    p = t["profit_pct"]
    out = {"n": int(len(t)), "pnl": float(p.sum()), "pf": pf(p), "win": float((p > 0).mean()),
           "back": float(t["вернулась"].mean()) if len(t) else 0.0,
           "back_pnl": float(p[t["вернулась"]].sum())}
    for lab, s in (("long", 1), ("short", -1)):
        g = t[t["side"] == s]["profit_pct"]
        out[f"{lab}_n"], out[f"{lab}_pnl"], out[f"{lab}_pf"] = int(len(g)), float(g.sum()), pf(g)
    b = base["profit_pct"]
    out["base_n"], out["base_pnl"], out["base_pf"] = int(len(b)), float(b.sum()), pf(b)
    return out


def halves_of(t: pd.DataFrame) -> list[dict]:
    rows = []
    for lab, a, b in HALVES:
        g = t[(t["open_dt"] >= a) & (t["open_dt"] < b)]
        if g.empty:
            continue
        p = g["profit_pct"]
        rows.append({"label": lab, "n": int(len(g)), "pnl": float(p.sum()), "pf": pf(p),
                     "win": float((p > 0).mean()), "back": float(g["вернулась"].mean())})
    return rows


def returns_behind(bars: pd.DataFrame, t: pd.DataFrame, fail_side: int) -> pd.DataFrame:
    """Отметка «правило не сработало»: цена во время сделки закрылась по ту сторону уровня.

    fail_side=+1 — считаем возврат за уровень после пробоя (ложный пробой);
    fail_side=-1 — для обратной идеи: цена снова ушла за уровень в сторону пробоя (возврат не удержался).
    """
    cl = bars["close"]
    out = []
    for r in t.itertuples():
        seg = cl.loc[r.open_dt:r.close_dt]
        up = (r.brk_side > 0) if fail_side > 0 else (r.brk_side < 0)
        back = seg[(seg < r.level) if up else (seg > r.level)]
        out.append({"вернулась": bool(len(back)),
                    "возврат_ч": int((back.index[0] - r.open_dt).total_seconds() // 3600) if len(back) else -1})
    return pd.concat([t.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def instrument_data(tk: str, main: pd.DataFrame, base: pd.DataFrame) -> dict:
    """Свечи, уровни дня, окна по месяцам и сделки одной бумаги для страницы."""
    bars = pd.read_parquet(REP / f"bars_{tk}.parquet").sort_index()
    idx = bars.index
    pos = pd.Series(np.arange(len(idx)), index=idx)
    candles = [[t.strftime("%Y-%m-%dT%H:%M"), round(float(o), 4), round(float(h), 4), round(float(l), 4),
                round(float(c), 4)]
               for t, o, h, l, c in zip(idx, bars["open"], bars["high"], bars["low"], bars["close"])]
    day = pd.Series(idx.normalize(), index=idx)
    days = {d.strftime("%Y-%m-%d"): [int(pos[g.index[0]]), int(pos[g.index[-1]])] for d, g in bars.groupby(day)}
    lv = pd.read_parquet(REP / f"levels_{tk}.parquet")
    lo, hi = float(bars["low"].min()), float(bars["high"].max())
    levels = {d.strftime("%Y-%m-%d"): sorted({round(float(p), 3) for p in g["level"] if lo <= p <= hi})
              for d, g in lv.groupby("date") if d.strftime("%Y-%m-%d") in days}

    def rows(t: pd.DataFrame, tag: str) -> list[dict]:
        out = []
        for r in t.itertuples():
            if r.open_dt not in pos.index or r.close_dt not in pos.index:
                continue
            out.append({"dist": tag, "side": int(r.side), "brk": int(pos.get(r.brk_dt, pos[r.open_dt])),
                        "e": int(pos[r.open_dt]), "x": int(pos[r.close_dt]), "level": round(float(r.level), 3),
                        "ep": round(float(r.open_price), 4), "xp": round(float(r.exit_price), 4),
                        "pnl": round(float(r.profit_pct), 3), "reason": r.exit_reason, "h": int(r.hours_held),
                        "back": bool(r.вернулась), "backh": int(r.возврат_ч),
                        "edt": r.open_dt.strftime("%Y-%m-%dT%H:%M"), "xdt": r.close_dt.strftime("%Y-%m-%dT%H:%M")})
        return out

    trades = rows(main, MAIN_DIST) + rows(base, "base")
    # окна: календарный месяц плюс хвост до выхода из последней сделки месяца (чтобы сделка была видна целиком)
    months = sorted({c[0][:7] for c in candles})
    windows = []
    for m in months:
        ks = [k for k, c in enumerate(candles) if c[0][:7] == m]
        i0, i1 = ks[0], ks[-1]
        mt = [t for t in trades if t["dist"] == MAIN_DIST and i0 <= t["e"] <= i1]
        i1 = max([i1] + [t["x"] for t in mt])
        y, mo = m.split("-")
        windows.append({"label": f"{mo}.{y}", "i0": i0, "i1": min(i1, len(candles) - 1), "n": len(mt)})
    return {"name": TICKERS[tk], "candles": candles, "days": days, "levels": levels, "windows": windows,
            "trades": trades, "stats": stats_of(main, base), "halves": halves_of(main)}


def plotly_js() -> str:
    if not PLOTLY.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(PLOTLY_URL, headers={"User-Agent": "forexmodel-h98/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            PLOTLY.write_bytes(r.read())
    return PLOTLY.read_text(encoding="utf-8")


def pages(data: dict, texts: dict, stem: str) -> None:
    tpl = TEMPLATE.read_text(encoding="utf-8")
    for k, v in texts.items():
        tpl = tpl.replace("{{" + k + "}}", v)
    head, body = tpl.split("<!--BODY-->", 1)
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    body = body.replace("/*DATA*/", js, 1)
    (DIR / f"{stem}_index.html").write_text(
        head + body.replace("<!--PLOTLY-->", f'<script src="{PLOTLY_URL}"></script>', 1), encoding="utf-8")
    inline = "<script>\n" + plotly_js().replace("</script", "<\\/script") + "\n</script>"
    local = ('<!doctype html>\n<html lang="ru">\n<head>\n<meta charset="utf-8">\n'
             '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
             + head.replace('<meta name="claude:viewport-fit-sides" content="cover">\n', "") + "</head>\n<body>\n"
             + body.replace("<!--PLOTLY-->", inline, 1) + "\n</body>\n</html>\n")
    (DIR / f"{stem}.html").write_text(local, encoding="utf-8")
    for f in (f"{stem}_index.html", f"{stem}.html"):
        print(f"→ {(DIR / f).relative_to(ROOT)} ({(DIR / f).stat().st_size / 1e6:.1f} МБ)", flush=True)


HOW_BRK = """        <li><b>Уровень</b> — цена, где за прошлые 20 торговых дней прошло особенно много объёма (пик профиля
          объёма, вдвое выше соседних уровней ±2% цены). Пунктирная черта тянется от часа пробоя до выхода из сделки.</li>
        <li><b>Пробой</b> — час, когда свеча закрылась за уровнем (кружок). Дальше правило ждёт до 12 часов, пока цена
          отойдёт от уровня ещё на 0,5%, и только тогда входит — на открытии следующего часа (▲ лонг, ▼ шорт).</li>
        <li><b>Выход</b> (✕) — стоп 3 ATR от входа, трейлинг 3 ATR после хода в 1 ATR или предел по времени (10 дней).
          Цвет сделки — её итог после издержек 0,2% за круг и платы за шорт 0,05% за ночь.</li>
        <li><b>Жёлтый кружок</b> — во время сделки цена закрывалась уже по другую сторону уровня: пробой оказался
          ложным. Это главный источник убытка правила.</li>
        <li><b>Вход сразу на пробое</b> — тот же расчёт без отступа: видно, какие сделки отступ 0,5% отсекает.</li>
        <li>Светлая свеча — час закрылся выше открытия, тёмная — ниже. Свечи идут подряд, без пустот ночей и
          выходных; подписи на оси — начало каждого дня. Окно — месяц входа плюс хвост до выхода из последней
          сделки месяца.</li>"""

HOW_REV = """        <li><b>Уровень</b> — цена, где за прошлые 20 торговых дней прошло особенно много объёма (пик профиля
          объёма, вдвое выше соседних уровней ±2% цены). Пунктирная черта тянется от часа пробоя до выхода из сделки.</li>
        <li><b>Пробой</b> — час, когда свеча закрылась за уровнем (кружок). Правило ждёт до 12 часов: если цена
          закрылась обратно за уровнем, входим в сторону возврата — на открытии следующего часа (▲ лонг, ▼ шорт).</li>
        <li><b>Выход</b> (✕) — стоп 3 ATR от входа, трейлинг 3 ATR после хода в 1 ATR или предел по времени (10 дней).
          Цвет сделки — её итог после издержек 0,2% за круг и платы за шорт 0,05% за ночь.</li>
        <li><b>Жёлтый кружок</b> — во время сделки цена снова ушла за уровень в сторону пробоя: возврат не удержался.</li>
        <li><b>Сделки правила пробоя</b> — для сравнения: там, где обратная идея входит, правило пробоя уже закрылось
          или не входило вовсе.</li>
        <li>Светлая свеча — час закрылся выше открытия, тёмная — ниже. Свечи идут подряд, без пустот ночей и
          выходных; подписи на оси — начало каждого дня. Окно — месяц входа плюс хвост до выхода из последней
          сделки месяца.</li>"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", choices=["brk", "rev"], help="собрать только одну страницу")
    a = ap.parse_args(argv)
    DIR.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(REP / "page_trades.csv.gz", parse_dates=["open_dt", "close_dt", "brk_dt"])
    built = pd.Timestamp.now(tz="Europe/Moscow").strftime("%d.%m.%Y %H:%M")

    if a.only != "rev":
        inst = {}
        for tk in TICKERS:
            main_t = t[(t["instrument"] == tk) & (t["dist"] == MAIN_DIST)]
            base_t = t[(t["instrument"] == tk) & (t["dist"] == "без отступа")]
            inst[tk] = instrument_data(tk, main_t, base_t)
            s = inst[tk]["stats"]
            print(f"{tk}: сделок {s['n']}, итог {s['pnl']:+.1f}%, PF {s['pf']:.2f}, ложных пробоев "
                  f"{s['back'] * 100:.0f}%", flush=True)
        meta = {"source": "Часовые свечи Мосбиржи (data/derived/hourly), уровни — профиль объёма по минуткам "
                          "(правила H40). Сделки пересчитаны scripts/h98_2_trades.py --page; издержки 0,2% за круг, "
                          f"плата за шорт 0,05% за ночь. Собрано {built}.",
                "summary_note": "«Ложных пробоев» — доля сделок, где цена во время сделки закрылась обратно за "
                                "уровнем. PF — во сколько раз прибыль больше убытка (нужно больше 1).",
                "built": built}
        pages({"meta": meta, "inst": inst},
              {"TITLE": "Сделки на пробоях уровней",
               "EYEBROW": "H98 · итерация 2 · Лукойл и Сбер · часовые свечи · 2025–2026",
               "LEAD": "Как правило «вошли после пробоя уровня, когда цена отошла от него ещё на 0,5%» торговало на "
                       "самом деле: на часовых свечах видно уровень, час пробоя, вход, выход и итог каждой сделки. "
                       "Жёлтым кружком отмечены сделки, где цена во время сделки вернулась за уровень — то есть пробой "
                       "оказался ложным.",
               "BASE_LABEL": "вход сразу на пробое", "BACK_LABEL": "цена вернулась за уровень (ложный пробой)",
               "HOW": HOW_BRK}, "breakout_trades")

    if a.only != "brk" and (REP / "rev_trades.csv.gz").exists():
        r = pd.read_csv(REP / "rev_trades.csv.gz", parse_dates=["open_dt", "close_dt", "brk_dt"])
        dist, exits = REV_MAIN
        r = r[(r["dist"] == dist) & (r["exits"] == exits) & (r["instrument"].isin(TICKERS))
              & (r["open_dt"] >= "2025-01-01")]
        inst = {}
        for tk in TICKERS:
            bars = pd.read_parquet(REP / f"bars_{tk}.parquet").sort_index()
            main_t = returns_behind(bars, r[r["instrument"] == tk].copy(), fail_side=-1)
            base_t = t[(t["instrument"] == tk) & (t["dist"] == MAIN_DIST)]
            inst[tk] = instrument_data(tk, main_t, base_t)
            s = inst[tk]["stats"]
            print(f"{tk} (обратная идея): сделок {s['n']}, итог {s['pnl']:+.1f}%, PF {s['pf']:.2f}", flush=True)
        meta = {"source": "Те же данные и издержки, что на странице правила пробоя; сделки обратной идеи — "
                          f"scripts/h98_2_trades.py --rev, вариант «{dist}», выходы «{exits}». Собрано {built}.",
                "summary_note": "«Возврат не удержался» — доля сделок, где цена снова ушла за уровень в сторону "
                                "пробоя. PF — во сколько раз прибыль больше убытка.",
                "labels": {"back": "Возврат не удержался", "base": "Правило пробоя",
                           "tag_back": "возврат не удержался", "tag_base": "правило пробоя",
                           "col_back": "возврат не удержался"},
                "built": built}
        pages({"meta": meta, "inst": inst},
              {"TITLE": "Сделки на возврате за уровень",
               "EYEBROW": "H98 · итерация 2 · обратная идея · Лукойл и Сбер · 2025–2026",
               "LEAD": "Обратная идея: раз две трети пробоев ложные, входим не по пробою, а на возврате цены за "
                       "уровень — в сторону возврата. На свечах видно уровень, час пробоя, вход, выход и итог каждой "
                       "сделки; слоем для сравнения можно включить сделки правила пробоя.",
               "BASE_LABEL": "сделки правила пробоя", "BACK_LABEL": "цена снова ушла за уровень (возврат не удержался)",
               "HOW": HOW_REV}, "reverse_trades")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
