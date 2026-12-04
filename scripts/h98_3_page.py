"""H98.3 (итерация 3, просьба Тимура): страница со сделками и — обязательно — уровнями, пробои которых стали входами.

Самодостаточный HTML (данные и Plotly внутри файла, открывается двойным щелчком, интернет и вход на claude.ai не
нужны), по образцу страницы итерации 2 и файла H84: часовые свечи, сделки правила «пробой уровня + отступ» и полосы
уровней, размеченных по правилам H99. Ответы автора в плане учтены:
  * показываются **все** уровни, а не только те, что стали входами (переключатель «только те, что пробили со входом»);
  * полоса уровня нарисована **только на том отрезке времени, где уровень действует**, и не тянется на всю историю;
  * уровни — зоны и линии (как размечает H99), в подписи к каждому: касания, ширина, отход цены, объём к соседям;
  * отдельным слоем — уровни по объёму (правила H40), по которым считались итерации 1–2: видно, что это другие цены.

Данные готовятся здесь же (сделки пересчитываются функцией из scripts/h98_3_levels.py только для бумаг страницы).

    scripts/h98_3_page.py                 # страница по LKOH, SBER, GMKN, ROSN с 2025 года
    scripts/h98_3_page.py --from 2024-01-01 --only LKOH SBER
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import h98_3_levels as it3  # noqa: E402
import h99_levels as h99  # noqa: E402
from h98_levels import DISTS, EXITS, NAMES, bars, day_levels, price_of, profile  # noqa: E402
from h98_2_page import halves_of, plotly_js, stats_of  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "h98_3"
DIR = ROOT / "docs" / "results" / "h98_3_page"
TEMPLATE = DIR / "page.template.html"
PLOTLY_URL = "https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.34.0/plotly.min.js"
TICKERS = ["LKOH", "SBER", "GMKN", "ROSN"]
PAGE_FROM = "2025-01-01"
MAIN_DIST = "0.5%"                      # тот же отступ, что на странице итерации 2 (лучший по периоду выбора)
PAGE_EXIT = "ATR 3, трейлинг 3"
MATCH = 0.004                           # «тот же уровень в соседний день»: 0.4% цены
GAP_DAYS = 3                            # уровень пропал больше чем на столько торговых дней — отрезок действия кончен


def level_segments(lv: pd.DataFrame, days: pd.DatetimeIndex) -> list[dict]:
    """Отрезки действия уровней: соседние дни с «тем же» уровнем склеиваются в одну полосу (ответ автора на вопрос 3).

    День за днём разметка H99 даёт почти ту же полосу, слегка сдвигая границы. Чтобы на графике была одна полоса с
    понятной длиной, уровни соседних дней сцепляются, если их середины ближе 0.4% цены.
    """
    pos = pd.Series(np.arange(len(days)), index=days)
    open_segs: list[dict] = []
    done: list[dict] = []
    for day, g in lv.groupby("date", sort=True):
        k = pos.get(pd.Timestamp(day))
        if k is None:
            continue
        k = int(k)
        for s in list(open_segs):
            if k - s["k1"] > GAP_DAYS:
                done.append(s)
                open_segs.remove(s)
        for r in g.itertuples():
            mid = (r.lo + r.hi) / 2
            hit = None
            for s in open_segs:
                if abs(mid - s["mid"]) / max(mid, 1e-9) <= MATCH:
                    hit = s
                    break
            if hit is None:
                open_segs.append({"k0": k, "k1": k, "mid": mid, "los": [r.lo], "his": [r.hi],
                                  "tch": [r.touches], "wd": [r.width_atr], "rc": [r.react_atr],
                                  "kind": [r.kind], "days": {k}})
            else:
                hit["k1"] = k
                hit["los"].append(r.lo)
                hit["his"].append(r.hi)
                hit["tch"].append(r.touches)
                hit["wd"].append(r.width_atr)
                hit["rc"].append(r.react_atr)
                hit["kind"].append(r.kind)
                hit["days"].add(k)
                hit["mid"] = (float(np.median(hit["los"])) + float(np.median(hit["his"]))) / 2
    done += open_segs
    out = []
    for s in done:
        out.append({"lo": float(np.median(s["los"])), "hi": float(np.median(s["his"])),
                    "k0": s["k0"], "k1": s["k1"], "nd": len(s["days"]),
                    "tch": float(np.median(s["tch"])), "wd": float(np.median(s["wd"])),
                    "rc": float(np.median(s["rc"])),
                    "kind": "line" if s["kind"].count("line") > len(s["kind"]) / 2 else "zone"})
    return sorted(out, key=lambda s: (s["k0"], -s["lo"]))


def returns_behind(d: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """К каждой сделке: вернулась ли цена за пробитый уровень за время сделки (ложный пробой) и через сколько часов."""
    cl = d["close"]
    out = []
    for r in t.itertuples():
        seg = cl.loc[r.open_dt:r.close_dt]
        back = seg[(seg < r.level) if r.side > 0 else (seg > r.level)]
        out.append({"вернулась": bool(len(back)),
                    "возврат_ч": int((back.index[0] - r.open_dt).total_seconds() // 3600) if len(back) else -1})
    return pd.concat([t.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def instrument_data(tk: str, page_from: str) -> dict:
    """Свечи, полосы уровней, уровни по объёму, окна по месяцам и сделки одной бумаги."""
    d = bars(tk)
    lv_all = pd.read_parquet(it3.levels_file(tk, it3.LOOKBACKS[it3.MAIN_LB]))
    lv_day = it3.levels_by_day(lv_all)
    cfg = EXITS[PAGE_EXIT]
    parts = []
    for dname, tag in ((MAIN_DIST, "main"), ("без отступа", "base")):
        dist, kind = [(v, k) for n, v, k in DISTS if n == dname][0]
        t = it3.simulate(d, lv_day, tk, dist, kind, cfg)
        t = t[t["open_dt"] >= page_from].copy()
        if t.empty:
            continue
        t = returns_behind(d, t)
        t["dist"] = tag
        parts.append(t)
    tr = pd.concat(parts, ignore_index=True)
    main_t, base_t = tr[tr["dist"] == "main"], tr[tr["dist"] == "base"]

    w = d[d.index >= page_from]
    idx = w.index
    pos = pd.Series(np.arange(len(idx)), index=idx)
    candles = [[t.strftime("%Y-%m-%dT%H:%M"), round(float(o), 4), round(float(h), 4), round(float(l), 4),
                round(float(c), 4)]
               for t, o, h, l, c in zip(idx, w["open"], w["high"], w["low"], w["close"])]
    day = pd.Series(idx.normalize(), index=idx)
    spans = {dd.strftime("%Y-%m-%d"): [int(pos[g.index[0]]), int(pos[g.index[-1]])] for dd, g in w.groupby(day)}
    days = pd.DatetimeIndex(sorted(idx.normalize().unique()))

    # ---- полосы уровней H99: отрезки действия, объём к соседям, отметка «пробой стал входом»
    lv = lv_all[pd.to_datetime(lv_all["date"]) >= page_from]
    segs = level_segments(lv, days)
    lo_px, hi_px = float(w["low"].min()), float(w["high"].max())
    prof = h99.profile(tk)
    used_keys = [(float(r.level_lo), pd.Timestamp(r.brk_dt).normalize()) for r in main_t.itertuples()]
    out_segs = []
    for s in segs:
        if s["hi"] < lo_px or s["lo"] > hi_px:
            continue
        d0, d1 = days[s["k0"]], days[s["k1"]]
        i0 = spans[d0.strftime("%Y-%m-%d")][0]
        i1 = spans[d1.strftime("%Y-%m-%d")][1]
        mid = (s["lo"] + s["hi"]) / 2
        used = any(abs(p - mid) / mid <= MATCH and d0 <= dt <= d1 + pd.Timedelta(days=GAP_DAYS)
                   for p, dt in used_keys)
        pw = prof[(prof["hour"] >= d0) & (prof["hour"] <= d1 + pd.Timedelta(days=1))]
        vx = h99.vol_x(pw, s["lo"], s["hi"]) if len(pw) else float("nan")
        out_segs.append({"lo": round(s["lo"], 4), "hi": round(s["hi"], 4), "i0": i0, "i1": i1, "nd": s["nd"],
                         "tch": round(s["tch"], 1), "wd": round(s["wd"], 2), "rc": round(s["rc"], 2),
                         "vx": None if not np.isfinite(vx) else round(float(vx), 2), "kind": s["kind"],
                         "used": bool(used), "d0": d0.strftime("%d.%m.%y"), "d1": d1.strftime("%d.%m.%y")})

    # ---- уровни по объёму (H40) — слой сравнения, те самые уровни итераций 1–2
    lv40 = day_levels(d, profile(tk))
    vol = {}
    for dd, bs in sorted(lv40.items()):
        key = dd.strftime("%Y-%m-%d")
        if key not in spans:
            continue
        vol[key] = sorted({round(float(p), 3) for p in price_of(bs) if lo_px <= p <= hi_px})

    def rows(t: pd.DataFrame, tag: str) -> list[dict]:
        out = []
        for r in t.itertuples():
            if r.open_dt not in pos.index or r.close_dt not in pos.index:
                continue
            out.append({"dist": tag, "side": int(r.side), "brk": int(pos.get(r.brk_dt, pos[r.open_dt])),
                        "e": int(pos[r.open_dt]), "x": int(pos[r.close_dt]), "level": round(float(r.level), 3),
                        "llo": round(float(r.level_lo), 3), "lhi": round(float(r.level_hi), 3),
                        "ep": round(float(r.open_price), 4), "xp": round(float(r.exit_price), 4),
                        "pnl": round(float(r.profit_pct), 3), "reason": r.exit_reason, "h": int(r.hours_held),
                        "back": bool(r.вернулась), "backh": int(r.возврат_ч),
                        "edt": r.open_dt.strftime("%Y-%m-%dT%H:%M"), "xdt": r.close_dt.strftime("%Y-%m-%dT%H:%M")})
        return out

    trades = rows(main_t, "main") + rows(base_t, "base")
    months = sorted({c[0][:7] for c in candles})
    windows = []
    for m in months:
        ks = [k for k, c in enumerate(candles) if c[0][:7] == m]
        i0, i1 = ks[0], ks[-1]
        mt = [t for t in trades if t["dist"] == "main" and i0 <= t["e"] <= i1]
        i1 = max([i1] + [t["x"] for t in mt])
        y, mo = m.split("-")
        windows.append({"label": f"{mo}.{y}", "i0": i0, "i1": min(i1, len(candles) - 1), "n": len(mt)})
    print(f"{tk}: свечей {len(candles)}, сделок {len(main_t)}, итог {main_t['profit_pct'].sum():+.1f}%, "
          f"уровней-отрезков {len(out_segs)} (со входом {sum(s['used'] for s in out_segs)}), "
          f"уровней H40 в день {np.mean([len(v) for v in vol.values()]):.1f}", flush=True)
    del d, lv_all, lv_day, lv40, prof
    return {"name": NAMES[tk], "candles": candles, "days": spans, "segs": out_segs, "vol": vol,
            "windows": windows, "trades": trades, "stats": stats_of(main_t, base_t), "halves": halves_of(main_t)}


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


HOW = """        <li><b>Полоса уровня</b> (синяя или серая) — уровень, размеченный по правилам H99: цена, около которой
          больше всего вершин и впадин зигзага (пороги 2,5 и 5 ATR), с допуском «это одна цена» 0,4 ATR. Полоса от
          нижней до верхней опорной точки: узкая — линия, широкая — зона. Наведите мышь на квадратик в середине
          полосы — там написано, сколько у уровня касаний, какая ширина, насколько цена от него отходила и во сколько
          раз в полосе больше объёма, чем по соседним ценам ±2%.</li>
        <li><b>Длина полосы — это срок действия уровня</b>, а не вся история: уровни пересчитываются каждый торговый
          день по последним двум месяцам закрытых часов, и полоса нарисована на тех днях, когда уровень был в наборе.
          Синие полосы — те, пробой которых стал входом; серые пунктирные — остальные (их можно спрятать галочкой).</li>
        <li><b>Пробой</b> (кружок) — час, когда свеча закрылась за дальней границей полосы. Дальше правило ждёт до 12
          часов, пока цена отойдёт от границы ещё на 0,5%, и только тогда входит — на открытии следующего часа
          (▲ лонг, ▼ шорт). Если цена вернулась за уровень раньше, вход отменяется.</li>
        <li><b>Выход</b> (✕) — стоп 3 ATR от входа, трейлинг 3 ATR после хода в 1 ATR или предел по времени (10 дней).
          Цвет сделки — её итог после издержек 0,2% за круг и платы за шорт 0,05% за ночь.</li>
        <li><b>Жёлтый кружок</b> — во время сделки цена закрылась уже по другую сторону уровня: пробой оказался
          ложным. Это главный источник убытка правила.</li>
        <li><b>Уровни по объёму (H40)</b> — отдельный слой с пунктирными чертами: те самые уровни, по которым
          считались итерации 1 и 2 (пик профиля объёма за 20 торговых дней, вдвое выше соседних цен ±2%). Включите
          его, чтобы увидеть, что уровни «по объёму» и «по касаниям» — разные цены.</li>
        <li>Светлая свеча — час закрылся выше открытия, тёмная — ниже. Свечи идут подряд, без пустот ночей и
          выходных; подписи на оси — начало каждого дня. Окно — месяц входа плюс хвост до выхода из последней
          сделки месяца.</li>"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from", dest="page_from", default=PAGE_FROM)
    ap.add_argument("--only", nargs="*", help="только эти бумаги")
    a = ap.parse_args(argv)
    DIR.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)
    built = pd.Timestamp.now(tz="Europe/Moscow").strftime("%d.%m.%Y %H:%M")
    inst = {tk: instrument_data(tk, a.page_from) for tk in (a.only or TICKERS)}
    meta = {"source": "Часовые свечи Мосбиржи (data/derived/hourly), уровни размечены по правилам H99 скользящим "
                      "окном в два месяца (data/derived/h98_3), сделки — scripts/h98_3_page.py: отступ 0,5% от "
                      "границы уровня, выходы «ATR 3, трейлинг 3», издержки 0,2% за круг и 0,05% за ночь в шорте. "
                      f"Собрано {built}.",
            "summary_note": "«Ложных пробоев» — доля сделок, где цена во время сделки закрылась обратно за уровнем. "
                            "PF — во сколько раз прибыль больше убытка (нужно больше 1).",
            "built": built}
    pages({"meta": meta, "inst": inst},
          {"TITLE": "Сделки на пробоях уровней и сами уровни",
           "EYEBROW": "H98 · итерация 3 · уровни по разметке H99 · часовые свечи",
           "LEAD": "Уровни размечены по тем же правилам, что в H99 (вершины и впадины зигзага, а не объём), и "
                   "пересчитываются каждый торговый день только по прошлым данным. На свечах видно каждый уровень "
                   "со сроком его действия, час пробоя, вход после отступа 0,5%, выход и итог сделки. Синим — "
                   "уровни, пробой которых стал входом; жёлтым кружком — сделки, где цена вернулась за уровень.",
           "BASE_LABEL": "вход сразу на пробое", "BACK_LABEL": "цена вернулась за уровень (ложный пробой)",
           "HOW": HOW}, "breakout_levels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
