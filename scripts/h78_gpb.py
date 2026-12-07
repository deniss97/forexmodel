"""H78 (дополнение 07.12): следовать за «Инвестидеями» канала Газпромбанк Инвестиции (@gpb_investments) — только лонг,
акции Мосбиржи, дневные свечи.

    h78_gpb.py fetch    # дневные свечи ISS по нужным тикерам + IMOEX + дивиденды (кеш в data/derived/h78_gpb)
    h78_gpb.py report   # сделки, сравнения, docs/results/h78/h78_gpb.md + 2 PNG

Идеи взяты из выгрузки data/raw/news/tg_gpb_investments_h78.jsonl; таблица «пост -> бумага -> тикер» составлена
руками по текстам постов (IDEAS ниже), скрипт проверяет, что ни один пост с заголовком идеи не пропущен.
Сделка подписчика: вход по открытию следующего торгового дня после поста (вариант «быстрый» — по закрытию дня поста,
если пост до 18:00 МСК в торговый день), выход по закрытию через 20 / 60 / 120 торговых дней, издержки 0.1% на сделку.
Память: всё дневное, сотни строк на тикер.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moex_data as md  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "news" / "tg_gpb_investments_h78.jsonl"
DER = ROOT / "data" / "derived" / "h78_gpb"
OUT = ROOT / "docs" / "results" / "h78"
START, COST, HORIZONS, NRAND, WIN, SLOT = "2022-12-01", 0.001, (20, 60, 120), 200, 60, 5000

# Ручная таблица: id поста -> (бумага как в посте, тикер или None, сторона, класс, примечание).
# класс: акция — считаем; шорт / парная — не торгуем; облигация, иностранная — отдельно; не идея — подборки, итоги.
A, S = "акция", "шорт"
IDEAS = {
    4956: ("Сбер", "SBER", "лонг", A, "«Сбер: пора покупать?»"),
    5191: ("Магнит", "MGNT", "лонг", A, "обновлённая идея, «потенциал роста 15%»"),
    5782: ("Whoosh", "WUSH", "лонг", A, "«будет ли +15% на сильном отчёте?»"),
    5914: ("облигации Газпром Капитал", None, "лонг", "облигация", ""),
    6059: ("OZON", "OZON", "лонг", A, "до 2025 — расписки"),
    6160: ("МТС", "MTSS", "лонг", A, ""),
    6258: ("Сегежа", "SGZH", "лонг", A, "«до 30% в ближайшее время»"),
    6381: ("ЛУКОЙЛ", "LKOH", "лонг", A, ""),
    6436: ("облигации О'КЕЙ", None, "лонг", "облигация", ""),
    6493: ("ОГК-2", "OGKB", "лонг", A, ""),
    6631: ("облигации Балтийский лизинг", None, "лонг", "облигация", ""),
    6745: ("НОВАТЭК", "NVTK", "лонг", A, ""),
    6830: ("облигации ВСК", None, "лонг", "облигация", ""),
    6899: ("TCS Group", "T", "лонг", A, "TCSG, с 12.2024 — T"),
    6962: ("облигации Самолёта", None, "лонг", "облигация", ""),
    7133: ("облигации АФК Системы", None, "лонг", "облигация", ""),
    7157: ("Ренессанс Страхование", "RENI", "лонг", A, ""),
    7221: ("облигации Сэтл Групп", None, "лонг", "облигация", ""),
    7382: ("облигации Газпромбанка", None, "лонг", "облигация", ""),
    7412: ("Самолёт", "SMLT", "лонг", A, ""),
    7465: ("Татнефть", "TATN", "лонг", A, "обыкновенные (в тексте дивиденд на ао)"),
    7675: ("МТС", "MTSS", "шорт", S, "«МТС — в шорт»"),
    7695: ("облигации Борец", None, "лонг", "облигация", ""),
    7741: ("Магнит", "MGNT", "лонг", A, ""),
    7938: ("облигации ВИС Финанс", None, "лонг", "облигация", ""),
    8015: ("ФосАгро", "PHOR", "шорт", S, "«ФосАгро — в шорт»"),
    8136: ("Whoosh", "WUSH", "лонг", A, ""),
    8280: ("VK", "VKCO", "лонг", A, "«ставка на сильный отчёт»"),
    8756: ("ЛУКОЙЛ", "LKOH", "лонг", A, ""),
    8835: ("ФосАгро", "PHOR", "шорт", S, "«всё ещё в шорт»"),
    8860: ("АФК Система", "AFKS", "лонг", A, ""),
    9091: ("ВТБ", "VTBR", "шорт", S, "«ставка на падение»"),
    9179: ("Baidu", None, "лонг", "иностранная", ""),
    9200: ("ОФЗ 26229", None, "лонг", "облигация", ""),
    9294: ("Novabev (Белуга)", "BELU", "лонг", A, ""),
    9318: ("Астра", "ASTR", "лонг", A, ""),
    9345: ("облигации Азбуки Вкуса", None, "лонг", "облигация", ""),
    9588: ("Магнит", "MGNT", "лонг", A, ""),
    9661: ("Hua Hong Semiconductor", None, "лонг", "иностранная", ""),
    9714: ("Globaltrans", "GLTR", "лонг", A, "расписки, в 2025 сняты с торгов"),
    9778: ("Башнефть прив.", "BANEP", "лонг", A, ""),
    9801: ("OZON", "OZON", "лонг", A, ""),
    9845: ("Норникель", "GMKN", "шорт", S, "«Норникель в шорт»"),
    9880: ("VK", "VKCO", "лонг", A, ""),
    9883: ("облигации Балтийского лизинга", None, "лонг", "облигация", ""),
    9917: ("Роснефть", "ROSN", "лонг", A, ""),
    10020: ("Whoosh", "WUSH", "лонг", A, ""),
    10074: ("облигации НОВАТЭК", None, "лонг", "облигация", ""),
    10082: ("Яндекс", "YDEX", "лонг", A, "YNDX, с 07.2024 — YDEX"),
    10123: ("ЛУКОЙЛ", "LKOH", "лонг", A, ""),
    10203: ("АЛРОСА", "ALRS", "лонг", A, ""),
    10215: ("ЮГК", "UGLD", "лонг", A, ""),
    10303: ("НОВАТЭК", "NVTK", "лонг", A, ""),
    10330: ("Транснефть", "TRNFP", "лонг", A, "прив.; дробление 1:100 в 02.2024"),
    10385: ("Совкомбанк", "SVCB", "лонг", A, ""),
    10405: ("Эталон", "ETLN", "лонг", A, ""),
    10517: ("Северсталь", "CHMF", "лонг", A, ""),
    10536: ("X5 Group", "X5", "лонг", A, "FIVE, с 01.2025 — X5 (торги FIVE стояли)"),
    10705: ("НЛМК", "NLMK", "лонг", A, ""),
    10779: ("Роснефть", "ROSN", "лонг", A, ""),
    10804: ("Черкизово", "GCHE", "лонг", A, ""),
    10898: ("облигации Газпромбанка", None, "лонг", "облигация", ""),
    10935: ("ЕМС (ЮМГ)", "GEMC", "лонг", A, ""),
    10965: ("ЛУКОЙЛ", "LKOH", "лонг", A, ""),
    11154: ("Сургутнефтегаз прив.", "SNGSP", "лонг", A, ""),
    11263: ("Сбер", "SBER", "лонг", A, ""),
    11312: ("ЛСР", "LSRG", "лонг", A, ""),
    11452: ("Русагро", "RAGR", "лонг", A, "AGRO, с 2025 — RAGR"),
    11468: ("облигации Газпром нефти", None, "лонг", "облигация", ""),
    11632: ("Совкомбанк", "SVCB", "лонг", A, ""),
    11797: ("Роснефть", "ROSN", "лонг", A, ""),
    12040: ("Globaltrans", "GLTR", "лонг", A, ""),
    12140: ("Совкомфлот", "FLOT", "лонг", A, ""),
    12260: ("Аэрофлот", "AFLT", "лонг", A, ""),
    12760: ("Банк Санкт-Петербург", "BSPB", "лонг", A, ""),
    12771: ("ФосАгро", "PHOR", "шорт", S, "«ФосАгро в шорт»"),
    12924: ("Ленэнерго прив.", "LSNGP", "лонг", A, ""),
    13115: ("Газпром нефть", "SIBN", "лонг", A, ""),
    13214: ("НоваБев", "BELU", "лонг", A, ""),
    13351: ("облигация Газпром нефти", None, "лонг", "облигация", ""),
    13466: ("ЮГК / АЛРОСА", None, "лонг+шорт", "парная", "«лонг ЮГК, шорт АЛРОСА»"),
    13537: ("облигация БалтЛиз", None, "лонг", "облигация", ""),
    13789: ("облигация МБЭС", None, "лонг", "облигация", ""),
    13968: ("Транснефть", "TRNFP", "лонг", A, ""),
    14318: ("облигация Россети", None, "лонг", "облигация", ""),
    14736: ("Аэрофлот", "AFLT", "лонг", A, ""),
    14808: ("облигация БалтЛиз", None, "лонг", "облигация", ""),
    14955: ("ТКС Холдинг", "T", "лонг", A, ""),
    15010: ("облигация Газпром нефти", None, "лонг", "облигация", ""),
    15364: ("Хэдхантер", "HEAD", "лонг", A, "HHRU, с 2024 — HEAD"),
    15492: ("облигация АЛРОСА", None, "лонг", "облигация", ""),
    15651: ("Магнит", "MGNT", "лонг", A, ""),
    15769: ("облигация РусГидро", None, "лонг", "облигация", ""),
    15849: ("Ренессанс Страхование", "RENI", "лонг", A, ""),
    15950: ("Arenadata", "DATA", "лонг", A, ""),
    16270: ("ФосАгро", "PHOR", "лонг", A, "в этот раз лонг"),
    16325: ("IVA Technologies", "IVAT", "лонг", A, ""),
    16591: ("X5", "X5", "лонг", A, ""),
    16605: ("Яндекс", "YDEX", "лонг", A, ""),
    17190: ("ОФЗ-26248", None, "лонг", "облигация", ""),
    17869: ("Ренессанс Страхование", "RENI", "лонг", A, "«повышаем таргет»"),
    17917: ("Новабев", "BELU", "лонг", A, ""),
    17935: ("облигация РЖД", None, "лонг", "облигация", ""),
    18155: ("ОФЗ-26248", None, "лонг", "облигация", ""),
    18172: ("Сбербанк", "SBER", "лонг", A, ""),
    18265: ("Лента", "LENT", "лонг", A, ""),
    18568: ("Полюс", "PLZL", "лонг", A, "дробление 1:10 в 2025"),
    18876: ("Т-Технологии", "T", "лонг", A, ""),
    19165: ("ВТБ", "VTBR", "лонг", A, ""),
    19500: ("Банк Санкт-Петербург", "BSPB", "лонг", A, ""),
    19662: ("Транснефть", "TRNFP", "лонг", A, ""),
    20028: ("Промомед", "PRMD", "лонг", A, ""),
    20232: ("Совкомбанк", "SVCB", "лонг", A, ""),
    20573: ("Промомед", "PRMD", "лонг", A, ""),
    20901: ("НМТП", "NMTP", "лонг", A, ""),
    21131: ("ЛУКОЙЛ", "LKOH", "лонг", A, ""),
    21370: ("ЮМГ", "GEMC", "лонг", A, "«лонг ЮМГ»"),
    21621: ("Транснефть", "TRNFP", "лонг", A, ""),
    21725: ("Ленэнерго прив.", "LSNGP", "лонг", A, ""),
    21884: ("Новабев", "BELU", "лонг", A, ""),
    21980: ("ВТБ", "VTBR", "лонг", A, "«ВТБ в лонг. Что? Да!»"),
    22102: ("МТС", "MTSS", "лонг", A, ""),
    22198: ("ДОМ.РФ", "DOMRF", "лонг", A, ""),
    22383: ("Т-Технологии", "T", "лонг", A, ""),
    22593: ("Сбербанк", "SBER", "лонг", A, ""),
    22753: ("Промомед", "PRMD", "лонг", A, ""),
    22818: ("Промомед", "PRMD", "лонг", A, ""),
    23015: ("Совкомбанк", "SVCB", "лонг", A, ""),
    23189: ("X5", "X5", "лонг", A, ""),
    23336: ("ЮМГ", "GEMC", "лонг", A, ""),
    23519: ("Норникель", "GMKN", "лонг", A, ""),
    23669: ("Циан", "CNRU", "лонг", A, ""),
    23822: ("ДОМ.РФ", "DOMRF", "лонг", A, ""),
    23943: ("Лента", "LENT", "лонг", A, ""),
    24047: ("Промомед", "PRMD", "лонг", A, ""),
    24199: ("Группа Астра", "ASTR", "лонг", A, ""),
    24344: ("Хэдхантер", "HEAD", "лонг", A, ""),
    24522: ("Норникель", "GMKN", "лонг", A, ""),
    24653: ("Сбербанк", "SBER", "лонг", A, ""),
    24692: ("ДОМ.РФ", "DOMRF", "лонг", A, ""),
    24785: ("Промомед", "PRMD", "лонг", A, ""),
    24865: ("Магнит", "MGNT", "лонг", A, ""),
    24930: ("Газпром нефть", "SIBN", "лонг", A, "в заголовке «Газпром... нефть» — это SIBN, не GAZP"),
    25004: ("ЛУКОЙЛ", "LKOH", "лонг", A, ""),
    25068: ("Яндекс", "YDEX", "лонг", A, ""),
    25140: ("Северсталь", "CHMF", "лонг", A, ""),
    25261: ("Промомед", "PRMD", "лонг", A, ""),
}
# Посты с «Инвестиде…» в заголовке, которые не идеи: подборки, промежуточные итоги, обновление старой идеи 2022 г.
NOT_IDEAS = {6259: "итоги идей", 7098: "«цель близка» — обновление идеи 07.2022 по Самолёту",
             7152: "итоги идей", 7730: "напоминание об идее 7157", 7765: "напоминание об идее (Русагро, 05.2023)",
             9747: "главное за неделю", 11286: "главное за неделю", 11496: "главное за неделю",
             5188: "итог старой идеи (Positive)"}
# Тикер -> история кодов (склейка при смене кода; обмен 1:1)
CHAIN = {"T": ["TCSG", "T"], "HEAD": ["HHRU", "HEAD"], "X5": ["FIVE", "X5"], "YDEX": ["YNDX", "YDEX"],
         "RAGR": ["AGRO", "RAGR"]}
# дробления, которые попадают на даты идей-лонгов (история ISS уже приведена — поправка только для стоимости лота)
def MAXCAL(h: int) -> float:
    """Больше стольких календарных дней на h торговых — значит, в ряду дыра (бумага не торговалась)."""
    return h * 1.6 + 15


SPLITS = {"TRNFP": ("2024-02-21", 100)}
TARGETS = {6258: 0.30, 5191: 0.15, 5782: 0.15}   # цели в процентах, которые есть в тексте поста


def posts() -> dict[int, dict]:
    res = {}
    with open(SRC, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            res[int(d["id"])] = d
    return res


def check_coverage(P: dict) -> list[str]:
    """Посты с заголовком идеи, которых нет в таблице, — чтобы ручная таблица не теряла идеи."""
    miss = []
    for i, d in P.items():
        head = (d.get("text") or "")[:150]
        if (re.search(r"Инвестиде[яи]", head) or head.lstrip().startswith("🖌")) and i not in IDEAS and i not in NOT_IDEAS:
            if re.search(r"5 любопытных|Главное за неделю|Фокус недели|цель (выполнена|достигнута)|закрываем", head):
                continue
            miss.append(f"{i} {d['dt'][:10]} {head[:70]!r}")
    return miss


# ---------------------------------------------------------------- данные
def fetch_one(secid: str, kind: str = "shares") -> pd.DataFrame:
    p = DER / f"{secid}_1d.csv"
    if p.exists():
        return pd.read_csv(p)
    df = md.candles(secid, START, None, 24, kind)
    df.to_csv(p, index=False)
    print(f"  {secid}: {len(df)} дней", flush=True)
    return df


def fetch() -> None:
    DER.mkdir(parents=True, exist_ok=True)
    fetch_one("IMOEX", "index")
    fetch_one("MCFTR", "index")      # индекс полной доходности (с дивидендами) — оценка дивидендов
    tick = sorted({v[1] for v in IDEAS.values() if v[1]})
    for t in tick:
        for s in CHAIN.get(t, [t]):
            fetch_one(s)


def series(t: str) -> tuple[pd.DataFrame, list[str]]:
    """Дневки тикера (склейка кодов, поправка на дробления). Возвращает df[date, open, close, raw_close] и заметки."""
    notes, parts = [], []
    for s in CHAIN.get(t, [t]):
        d = pd.read_csv(DER / f"{s}_1d.csv")
        if len(d):
            d["date"] = pd.to_datetime(d["begin"]).dt.normalize()
            d = d[d.date.dt.dayofweek < 5]        # торги выходного дня (с 2025) не считаем — как у индекса
            parts.append(d[["date", "open", "close"]])
    df = pd.concat(parts).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    df["raw_close"], df["raw_open"] = df["close"], df["open"]
    if len(CHAIN.get(t, [])) > 1:
        notes.append(f"{t}: склейка {' → '.join(CHAIN[t])}")
    # дробление/консолидация: скачок цены в разы между соседними днями
    r = df["open"].values[1:] / df["close"].values[:-1]
    for k in np.where((r < 0.3) | (r > 3.3))[0]:
        f = r[k]
        df.loc[:k, ["open", "close"]] *= f
        notes.append(f"{t}: {df.date[k + 1]:%d.%m.%Y} цена изменилась в {1 / f:.1f} раза — история до этой даты "
                     f"приведена к новой цене")
    return df, notes


# ---------------------------------------------------------------- сделки
def stats(x: np.ndarray) -> dict:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return {"n": 0}
    pos, neg = x[x > 0].sum(), -x[x < 0].sum()
    srt = np.sort(x)
    return {"n": n, "mean": x.mean(), "med": np.median(x), "win": (x > 0).mean(), "pf": pos / neg if neg else np.inf,
            "sum": x.sum(), "sum_wo2": srt[:-2].sum() if n > 2 else np.nan,
            "t": x.mean() / (x.std(ddof=1) / np.sqrt(n)) if n > 2 else np.nan}


DIVS = ROOT / "data" / "dividends" / "moex_dividends.csv"   # таблица отсечек (dohod.ru + smart-lab), 21 бумага


def div_table(t: str) -> pd.DataFrame | None:
    d = pd.read_csv(DIVS)
    d = d[d.ticker == t]
    if d.empty:
        return None
    return pd.DataFrame({"date": pd.to_datetime(d.ex_date).dt.normalize(), "value": d.amount.astype(float)})


def div_in(dv, raw, dates, k0: int, k1: int) -> float:
    """Дивиденды (после НДФЛ 13%) с экс-датой в (вход, выход], в долях цены входа (сырой, как на бирже)."""
    if dv is None:
        return np.nan
    v = dv[(dv.date > dates[k0]) & (dv.date <= dates[k1])]["value"].sum()
    return v * 0.87 / raw[k0]


def build(P: dict):
    idx = pd.read_csv(DER / "IMOEX_1d.csv")
    idx["date"] = pd.to_datetime(idx["begin"]).dt.normalize()
    idx = idx.set_index("date")
    tri = pd.read_csv(DER / "MCFTR_1d.csv")
    tri["date"] = pd.to_datetime(tri["begin"]).dt.normalize()
    tri = tri.set_index("date")
    rows, notes, cache = [], [], {}
    for pid, (name, t, side, cls, note) in IDEAS.items():
        if cls != A:
            continue
        if t not in cache:
            df, nt = series(t)
            notes += nt
            cache[t] = (df, div_table(t))
        df, dv = cache[t]
        dt = pd.Timestamp(P[pid]["dt"])
        day = dt.normalize()
        k_next = int(df.date.searchsorted(day, side="right"))      # следующий торговый день после поста
        fast_ok = dt.hour < 18 and k_next > 0 and df.date[k_next - 1] == day
        lot = LOTS.get(t, 1)
        base = {"id": pid, "dt": dt, "name": name, "ticker": t, "note": note, "year": dt.year}
        if k_next >= len(df):
            rows.append({**base, "variant": "следующий день", "status": "нет цены"})
            continue
        # ISS отдаёт историю уже с поправкой на дробления (TRNFP, VTBR, PLZL, GMKN); для лота нужна цена как на бирже
        split = SPLITS.get(t)
        base["lot_rub"] = lot * df.raw_open[k_next] * (split[1] if split and df.date[k_next] < pd.Timestamp(split[0]) else 1)
        for variant in ("следующий день", "быстрый"):
            if variant == "быстрый" and not fast_ok:
                continue
            k0 = k_next if variant == "следующий день" else k_next - 1
            p0 = df.open[k0] if variant == "следующий день" else df.close[k0]
            d0 = df.date[k0]
            for h in HORIZONS:
                k1 = k0 + h
                r = {**base, "variant": variant, "h": h, "entry": d0}
                if k1 >= len(df):
                    rows.append({**r, "status": "ещё открыта"})
                    continue
                d1, p1 = df.date[k1], df.close[k1]
                if (d1 - d0).days > MAXCAL(h):     # торги прерывались (смена кода: FIVE→X5, YNDX→YDEX, GLTR снят)
                    rows.append({**r, "status": "торги прерваны"})
                    continue
                ret = p1 / p0 - 1 - COST
                i0 = idx.open.get(d0) if variant == "следующий день" else idx.close.get(d0)
                i1 = idx.close.get(d1)
                ridx = i1 / i0 - 1 if i0 and i1 else np.nan
                # дивиденды рынка за те же дни: MCFTR (полная доходность) минус IMOEX (ценовой), по закрытиям
                c0 = idx.close.get(d0 if variant == "быстрый" else idx.index[idx.index < d0].max())
                t0 = tri.close.get(d0 if variant == "быстрый" else tri.index[tri.index < d0].max())
                t1 = tri.close.get(d1)
                drag = (t1 / t0 - 1) - (i1 / c0 - 1) if t0 and t1 and c0 and i1 else np.nan
                own = div_in(dv, df.raw_open.values if variant == "следующий день" else df.raw_close.values,
                             df.date.values, k0, k1)
                ret_div = ret + (own if not np.isnan(own) else drag)
                # цель из текста: выход в первый день, когда закрытие >= цели, иначе по сроку
                tgt = TARGETS.get(pid)
                ret_tgt = np.nan
                if tgt:
                    seg = df.close.values[k0 + 1:k1 + 1] / p0 - 1
                    hit = np.where(seg >= tgt)[0]
                    ret_tgt = (seg[hit[0]] if len(hit) else seg[-1]) - COST
                rows.append({**r, "status": "закрыта", "exit": d1, "ret": ret, "ret_div": ret_div, "drag": drag, "own_div": own,
                             "idx": ridx, "exc": ret - ridx, "ret_tgt": ret_tgt, "k0": k0})
    return pd.DataFrame(rows), notes, cache


def randomize(tr: pd.DataFrame, cache: dict, h: int, rng, with_div: bool = False) -> np.ndarray:
    """200 наборов: та же бумага, тот же срок, вход в случайный день в пределах ±60 торговых дней от идеи."""
    sub = tr[(tr.h == h) & (tr.variant == "следующий день") & (tr.status == "закрыта")]
    if with_div:
        sub = sub[sub.own_div.notna()]
    out = np.zeros(NRAND)
    pools = []
    for _, r in sub.iterrows():
        df = cache[r.ticker][0]
        k0 = int(r.k0)
        lo, hi = max(0, k0 - WIN), min(len(df) - 1 - h, k0 + WIN)
        ks = np.arange(lo, hi + 1)
        dd = df.date.values
        ks = ks[(dd[ks + h] - dd[ks]).astype("timedelta64[D]").astype(int) <= MAXCAL(h)]
        pr = (df.close.values[ks + h] / df.open.values[ks]) - 1 - COST
        if with_div:
            dv = cache[r.ticker][1]
            pr = pr + np.array([div_in(dv, df.raw_open.values, df.date.values, k, k + h) for k in ks])
        pools.append(pr)
    for i in range(NRAND):
        out[i] = np.mean([p[rng.integers(len(p))] for p in pools])
    return out


LOTS: dict[str, int] = {}


def load_lots() -> None:
    p = DER / "lots.csv"
    if not p.exists():
        j = md.get_json("engines/stock/markets/shares/boards/TQBR/securities",
                        **{"iss.only": "securities", "securities.columns": "SECID,SHORTNAME,SECNAME,LOTSIZE"})["securities"]
        pd.DataFrame(j["data"], columns=j["columns"]).to_csv(p, index=False)
    d = pd.read_csv(p)
    LOTS.update(dict(zip(d.SECID, d.LOTSIZE)))
    for t in ("T", "HEAD", "X5", "YDEX", "RAGR", "GLTR"):    # сняты/сменили код — лот 1
        LOTS.setdefault(t, 1)


def closures(P: dict) -> tuple[int, int, int]:
    """Посты канала об итогах идей: сколько в плюс / в минус / без знака."""
    plus = minus = other = 0
    for d in P.values():
        h = (d.get("text") or "")[:160]
        if re.search(r"закрываем (инвест)?иде|цель (выполнена|достигнута)|: ?\+ ?\d+[,.]?\d*% за", h):
            if re.search(r"[−-]\d+[,.]?\d*%", h) and "закрываем" in h and "+" not in h:
                minus += 1
            elif "+" in h or "цель" in h:
                plus += 1
            else:
                other += 1
    return plus, minus, other


def f(x, pct=True, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x * 100:+.{d}f}%" if pct else f"{x:.{d}f}"


def row(name, s, extra=""):
    if s["n"] == 0:
        return f"| {name} | 0 | — | — | — | — | — | — |{extra}"
    return (f"| {name} | {s['n']} | {f(s['mean'])} | {f(s['med'])} | {s['win'] * 100:.0f}% | {f(s['pf'], False)} | "
            f"{f(s['sum'], d=1)} / {f(s['sum_wo2'], d=1)} | {f(s['t'], False)} |{extra}")


def report() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    load_lots()
    P = posts()
    miss = check_coverage(P)
    tr, notes, cache = build(P)
    tr.to_csv(DER / "trades.csv", index=False)
    rng = np.random.default_rng(78)
    nx = tr[(tr.variant == "следующий день") & (tr.status == "закрыта")]
    ideas = [(pid, *v) for pid, v in IDEAS.items()]
    longs = [i for i in ideas if i[4] == A]
    L = []
    L.append("# H78 (дополнение): «Инвестидеи» Газпромбанк Инвестиции — следовать ли нашему счёту\n")
    L.append(f"Расчёт {pd.Timestamp.today():%d.%m.%Y}, скрипт `scripts/h78_gpb.py`. Источник — выгрузка канала "
             f"@gpb_investments ({min(d['dt'] for d in P.values())[:10]} — {max(d['dt'] for d in P.values())[:10]}, "
             f"{len(P)} постов). Дневные свечи ISS (TQBR), индекс IMOEX. Только лонг.\n")
    # --- идеи
    cls = pd.Series([i[4] for i in ideas]).value_counts()
    L.append("## 1. Какие идеи есть в канале\n")
    L.append(f"Все посты-идеи найдены по заголовку «Инвестидея: …» (с 11.2025 — заголовок из эмодзи-карандашей), "
             f"плюс три поста начала 2023 г. с хэштегом #инвестидея; каждый прочитан и сопоставлен с тикером руками. "
             f"Всего {len(ideas)}: " + ", ".join(f"{k} — {v}" for k, v in cls.items()) + ". "
             f"Ещё {len(NOT_IDEAS)} постов со словом «Инвестидеи» в заголовке — подборки и итоги, не идеи.\n")
    L.append("**Направление, цель, срок.** В посте — только бумага и 2–4 строки «почему»; цель, срок и стоп остаются в "
             "приложении сервиса (по ссылке). Шорт пишут явно в заголовке («в шорт», «ставка на падение») — 6 шортов "
             "(МТС, ФосАгро ×3, Норникель, ВТБ), плюс 1 парная (лонг ЮГК / шорт АЛРОСА); мы их не считаем. Цель в процентах есть только в "
             f"{len(TARGETS)} постах (Сегежа «до 30%», Магнит «потенциал 15%», Whoosh «+15%») — вариант «выход по "
             "цели» поэтому почти пустой и приведён справочно.\n")
    if miss:
        L.append("Посты с похожим заголовком, не вошедшие в таблицу: " + "; ".join(miss) + "\n")
    L.append("### Таблица сопоставления (проверена руками)\n")
    L.append("| дата поста (МСК) | пост | бумага в посте | тикер | сторона | класс | примечание |")
    L.append("|---|---|---|---|---|---|---|")
    for pid, name, t, side, c, note in sorted(ideas, key=lambda i: P[i[0]]["dt"]):
        L.append(f"| {P[pid]['dt'][:16].replace('T', ' ')} | {pid} | {name} | {t or '—'} | {side} | {c} | {note} |")
    L.append("")
    if notes:
        L.append("Склейки кодов и обмены в свечах: " + "; ".join(sorted(set(notes))) + ". История ISS уже приведена к "
                 "дроблениям (Транснефть 1:100 в 02.2024, ВТБ 5000:1 в 07.2024, Норникель 1:100 в 04.2024, Полюс 1:10 в "
                 "03–04.2025 — видно по скачку объёма), доходности считаются верно; для стоимости лота Транснефти до "
                 "21.02.2024 цена умножена на 100. Торги выходного дня (с 2025) отброшены, чтобы дни совпадали с IMOEX.\n")
    nopen = tr[(tr.variant == "следующий день") & (tr.status == "ещё открыта")].groupby("h").size()
    L.append("Срок ещё не истёк (не входят в расчёт): " + ", ".join(f"{h} дней — {nopen.get(h, 0)} идей" for h in HORIZONS)
             + f". Без цены (нет торгов после поста): {int((tr.status == 'нет цены').sum())}. Срок попал на перерыв "
             "в торгах (FIVE до X5, YNDX до YDEX, снятие GLTR), сделка не считается: " + ", ".join(
                 f"{h} дней — {int(((tr.status == 'торги прерваны') & (tr.h == h) & (tr.variant == 'следующий день')).sum())}"
                 for h in HORIZONS) + ".\n")
    # --- результаты
    L.append("## 2. Сделка подписчика\n")
    L.append("Вход — открытие следующего торгового дня после поста; выход — закрытие через 20 / 60 / 120 торговых дней; "
             "издержки 0.1% на сделку (вычтены из доходности). К индексу — разница с IMOEX за те же дни. "
             "Доходность **ценовая** (свечи ISS без поправки на дивиденды; справочник дивидендов ISS с этой машины "
             "недоступен — 404). Строка «цена + дивиденды»: по факту (таблица отсечек, НДФЛ 13%) для 21 бумаги, для "
             "остальных — средняя дивидендная доходность рынка за те же дни (MCFTR − IMOEX). Идеи, у которых срок ещё не истёк, в расчёт не входят.\n")
    L.append("| срок, торговых дней | вариант | идей | средняя | медиана | в плюсе | PF | сумма / без 2 лучших | t |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    summary, rnd = {}, {}
    for h in HORIZONS:
        s = nx[nx.h == h]
        summary[h] = s
        L.append(row(f"{h} | цена", stats(s.ret)).replace("| ", "| ", 1))
        L.append(row(f"{h} | цена + дивиденды", stats(s.ret_div)))
        L.append(row(f"{h} | IMOEX за те же дни", stats(s.idx)))
        L.append(row(f"{h} | **к индексу**", stats(s.exc)))
        fs = tr[(tr.variant == "быстрый") & (tr.status == "закрыта") & (tr.h == h)]
        L.append(row(f"{h} | быстрый вход (закрытие дня поста), цена", stats(fs.ret)))
        rnd[h] = randomize(tr, cache, h, rng)
    L.append("")
    L.append("Справочно, выход по цели из текста (3 идеи, иначе по сроку 120 дней): " + ", ".join(
        f"{r['name']} {r['entry']:%d.%m.%Y}: {f(r['ret_tgt'], d=1)}" for _, r in nx[(nx.h == 120) & nx.ret_tgt.notna()].iterrows())
        + ".\n")
    ndiv = sum(1 for pid, v in IDEAS.items() if v[3] == A and "дивиденд" in (P[pid].get("text") or "").lower())
    cov = {h: summary[h][summary[h].own_div.notna()] for h in HORIZONS}
    L.append("**Дивиденды.** Для бумаг из таблицы отсечек `data/dividends/moex_dividends.csv` (21 бумага, до 10.2026) "
             "дивиденды взяты по факту (экс-дата внутри срока, НДФЛ 13%). " + "; ".join(
                 f"{h} дней — {len(cov[h])} из {len(summary[h])} сделок, дивиденды добавили им в среднем "
                 f"{f(cov[h].own_div.mean())} (рынку за те же дни {f(cov[h].drag.mean())})" for h in HORIZONS) + ". "
             f"{ndiv} из {sum(1 for v in IDEAS.values() if v[3] == A)} постов-лонгов упоминают дивиденды. "
             "IMOEX тоже ценовой, поэтому «к индексу» по цене сравнивает одинаково занижённые величины; ниже — "
             "то же с дивидендами против MCFTR (индекс полной доходности) и против случайных входов с дивидендами.\n")
    L.append("| срок | сделок (бумаги с таблицей отсечек) | цена | цена + дивиденды | MCFTR за те же дни | к MCFTR | случайных лучше (с дивидендами) |")
    L.append("|---|---|---|---|---|---|---|")
    rnd_div = {}
    for h in HORIZONS:
        c = cov[h]
        rnd_div[h] = randomize(tr, cache, h, rng, with_div=True)
        m = (c.ret + c.own_div).mean()
        L.append(f"| {h} | {len(c)} | {f(c.ret.mean())} | {f(m)} | {f((c.idx + c.drag).mean())} | "
                 f"{f(m - (c.idx + c.drag).mean())} | {(rnd_div[h] >= m).mean() * 100:.0f}% |")
    L.append("")
    # --- случайные
    L.append("## 3. Случайные входы в ту же бумагу\n")
    L.append(f"Для каждой идеи — случайный день входа в пределах ±{WIN} торговых дней от настоящего, тот же срок, та же "
             f"бумага; {NRAND} наборов. «Доля лучше» — доля случайных наборов, у которых средняя доходность не ниже, чем у "
             "идей (чем меньше, тем больше пользы от даты поста).\n")
    L.append("| срок | идей | средняя у идей | средняя у случайных (медиана наборов) | 5–95% случайных | доля случайных лучше |")
    L.append("|---|---|---|---|---|---|")
    better = {}
    for h in HORIZONS:
        m = summary[h].ret.mean()
        better[h] = (rnd[h] >= m).mean()
        L.append(f"| {h} | {len(summary[h])} | {f(m)} | {f(np.median(rnd[h]))} | {f(np.quantile(rnd[h], .05))} … "
                 f"{f(np.quantile(rnd[h], .95))} | {better[h] * 100:.0f}% |")
    L.append("")
    # --- по годам и половинам
    L.append("## 4. По годам и по половинам\n")
    L.append("| срок | разрез | идей | средняя | к индексу | в плюсе | t к индексу |")
    L.append("|---|---|---|---|---|---|---|")
    for h in HORIZONS:
        s = summary[h].sort_values("dt")
        for y in (2023, 2024, 2025, 2026):
            q = s[s.year == y]
            if len(q):
                st = stats(q.exc)
                L.append(f"| {h} | {y} | {len(q)} | {f(q.ret.mean())} | {f(q.exc.mean())} | {(q.ret > 0).mean() * 100:.0f}% | {f(st['t'], False)} |")
        half = len(s) // 2
        for nm, q in (("первая половина идей", s.iloc[:half]), ("вторая половина идей", s.iloc[half:])):
            st = stats(q.exc)
            L.append(f"| {h} | {nm} ({q.dt.min():%m.%Y}–{q.dt.max():%m.%Y}) | {len(q)} | {f(q.ret.mean())} | "
                     f"{f(q.exc.mean())} | {(q.ret > 0).mean() * 100:.0f}% | {f(st['t'], False)} |")
    L.append("")
    # --- счёт
    s60 = tr[(tr.variant == "следующий день") & (tr.h == 60) & tr.lot_rub.notna()].drop_duplicates("id")
    per_year = s60.groupby("year").size()
    fit = s60.groupby("year").apply(lambda q: (q.lot_rub <= SLOT).sum())
    nofit = s60[s60.lot_rub > SLOT]
    L.append("## 5. Что это даст счёту 15 тыс. ₽ (слот 5 тыс. ₽)\n")
    L.append("| год | идей (лонг, акции) | лот влезает в 5 тыс. ₽ |")
    L.append("|---|---|---|")
    for y in per_year.index:
        L.append(f"| {y} | {per_year[y]} | {fit.get(y, 0)} |")
    L.append("")
    L.append("Лот = текущий размер лота TQBR × цена открытия на день входа (без поправки на дробление — так, как было "
             "на бирже). Не влезают: " + ", ".join(f"{r['name']} {r['dt']:%m.%Y} ({r['lot_rub']:,.0f} ₽)".replace(",", " ")
                                                  for _, r in nofit.iterrows()) + ".\n")
    # пересечения по времени: сколько идей одновременно «живут» при сроке 60
    ev = []
    for _, r in nx[nx.h == 60].iterrows():
        ev += [(r.entry, 1), (r.exit, -1)]
    ev.sort()
    cur = mx = 0
    for _, e in ev:
        cur += e
        mx = max(mx, cur)
    L.append(f"При сроке 60 дней одновременно открыто до {mx} идей — больше трёх слотов счёта; часть идей пришлось бы "
             "пропускать.\n")
    pl, mi, ot = closures(P)
    L.append(f"**Итоги, которые публикует сам канал.** Постов «закрываем идею / цель достигнута / +N% за …» — {pl} в "
             f"плюс и {mi} в минус: о неудачных идеях канал почти не пишет, поэтому по его итогам судить нельзя.\n")
    # --- графики
    C1, C2, C3 = "#2a78d6", "#eb6834", "#9aa3ae"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, h in zip(axs, HORIZONS):
        m = summary[h].ret.mean()
        ax.hist(rnd[h] * 100, bins=25, color=C3, edgecolor="white")
        ax.axvline(m * 100, color=C2, lw=2.5, label=f"идеи: {m * 100:+.1f}%")
        ax.axvline(summary[h].idx.mean() * 100, color=C1, lw=2, ls="--", label=f"IMOEX: {summary[h].idx.mean() * 100:+.1f}%")
        ax.set_title(f"{h} торговых дней · {len(summary[h])} идей · случайные лучше в {better[h] * 100:.0f}%", fontsize=10)
        ax.set_xlabel("средняя доходность набора, %")
        ax.legend(frameon=False, fontsize=9)
    axs[0].set_ylabel("случайных наборов")
    verdict = "лучше случайных входов" if max(better.values()) < 0.1 else "не лучше случайных входов в ту же бумагу"
    fig.suptitle(f"Идеи Газпромбанк Инвестиции {verdict}: серым — 200 наборов со случайным днём входа (±60 дней)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "h78_gpb_random.png", dpi=130, facecolor="white")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    years = [2023, 2024, 2025, 2026]
    w = 0.26
    for j, (h, c) in enumerate(zip(HORIZONS, [C1, C2, C3])):
        s = summary[h]
        v = [s[s.year == y].exc.mean() * 100 if (s.year == y).any() else np.nan for y in years]
        n = [int((s.year == y).sum()) for y in years]
        b = ax.bar(np.arange(4) + (j - 1) * w, v, w, color=c, label=f"{h} дней")
        for rect, k in zip(b, n):
            if k:
                ax.annotate(str(k), (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                            ha="center", va="bottom" if rect.get_height() >= 0 else "top", fontsize=8, color="#555")
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(range(4), [str(y) for y in years])
    ax.set_ylabel("средняя доходность к IMOEX, п. п.")
    ax.legend(frameon=False, title="срок")
    good = sum((summary[60][summary[60].year == y].exc.mean() > 0) for y in years if (summary[60].year == y).any())
    ax.set_title(f"К индексу по годам: при сроке 60 дней идеи обгоняли IMOEX в {good} годах из "
                 f"{summary[60].year.nunique()} (над столбцом — число идей)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "h78_gpb_years.png", dpi=130, facecolor="white")
    plt.close(fig)
    L.append("![случайные входы](h78_gpb_random.png)\n\n![по годам](h78_gpb_years.png)\n")
    h1 = summary[60].sort_values("dt")
    a, b = h1.iloc[:len(h1) // 2], h1.iloc[len(h1) // 2:]
    y23 = h1[h1.year == 2023]
    L.append("## Как читать t и что осталось неоднозначным\n")
    L.append("* t посчитан так, будто сделки независимы. На деле окна пересекаются (до "
             f"{mx} идей одновременно при 60 днях), одни и те же бумаги повторяются (Промомед — 7 раз, ЛУКОЙЛ — 6), "
             "всё зависит от общего движения рынка — настоящая значимость заметно ниже, чем t ≈ 2.\n"
             "* Случайные входы в ту же бумагу ±60 дней — более строгое сравнение, чем индекс: оно убирает «выбор "
             "бумаги, которая и так росла». По нему польза даты поста не доказана (доля случайных лучше 18–23%).\n"
             "* В Telegram попадает не всё: в постах есть отсылки к идеям, которых в канале нет (например, Русагро 05.2023). "
             "Цели, сроки и закрытия живут в приложении сервиса — мы держим по фиксированному сроку.\n"
             "* С фактическими дивидендами (только 21 бумага из нашей таблицы отсечек, ~1/3 сделок) при сроке 60 дней "
             "случайные входы лучше лишь в 2% наборов — но это одна выборка из многих разрезов на 34 сделках, и в ней "
             "доминирует 2023 год; на 20 и 120 днях того же нет (30–31%).\n"
             "* Лот проверен по текущему размеру лота TQBR; исторические лоты могли отличаться.\n")
    L.append("<!-- вывод -->")
    L.append(f"* Следовать за «Инвестидеями» Газпромбанка как за сигналом на вход **не стоит**: за 2023–2026 их "
             f"{len(longs)} лонгов по акциям, при сроке 60 торговых дней в среднем {f(h1.ret.mean(), d=1)} на сделку и "
             f"{f(h1.exc.mean(), d=1)} к IMOEX, но случайный день входа в ту же бумагу (±60 дней) давал не хуже в "
             f"{better[60] * 100:.0f}% наборов — дата поста почти ничего не добавляет.")
    ex60 = {y: h1[h1.year == y].exc.mean() for y in (2024, 2025, 2026)}
    L.append(f"* Главный плюс — 2023 год ({len(y23)} идей, {f(y23.exc.mean(), d=1)} к индексу за 60 дней). Вторая "
             f"половина идей ({b.dt.min():%m.%Y}–{b.dt.max():%m.%Y}) — {f(b.ret.mean(), d=1)} на сделку и около нуля к "
             f"индексу; по годам к индексу 2024 {f(ex60[2024], d=1)}, 2025 {f(ex60[2025], d=1)}, 2026 "
             f"{f(ex60[2026], d=1)} — разброс без устойчивого преимущества.")
    L.append(f"* Идей в год: 2023 — {per_year.get(2023, 0)}, 2024 — {per_year.get(2024, 0)}, 2025 — "
             f"{per_year.get(2025, 0)}, 2026 — {per_year.get(2026, 0)} (≈2 в месяц); лот влезает в слот 5 тыс. ₽ "
             f"почти всегда ({int(fit.sum())} из {int(per_year.sum())}; не влезают ЛУКОЙЛ, иногда Магнит, Новабев, "
             "ФосАгро, Транснефть до дробления).")
    L.append(f"* Мешает: в посте нет цели, срока и выхода (они в приложении), при сроке 60 дней одновременно открыто "
             f"до {mx} идей (у нас 3 слота — какие пропускать, неясно), идеи повторяют одни и те же бумаги (Промомед 7 раз), а канал публикует только удачные закрытия "
             f"({pl} «в плюс», 0 «в минус») — по его итогам идеи выглядят лучше, чем есть.")
    L.append("* Прошлая оценка (+7.90% на сделку по 30 идеям, t = 2.00) держалась на малой выборке (30 идей по 21 бумаге); "
             "к тому же «Газпром… нефть» там был ошибочно разобран как GAZP (здесь — SIBN).")
    L.append("* Если использовать — только как список бумаг для нашей модели (признак «есть свежая идея брокера»), "
             "а не как сигнал на покупку.")
    L.append("<!-- /вывод -->")
    (OUT / "h78_gpb.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    # краткая сводка в консоль
    for h in HORIZONS:
        s = summary[h]
        print(h, len(s), f(s.ret.mean()), f(s.ret.median()), f(s.idx.mean()), f(s.exc.mean()),
              f(stats(s.exc)["t"], False), f(s.ret_div.mean()), f"rand>={better[h]:.2f}")
    print("miss", miss)
    print("notes", sorted(set(notes)))


if __name__ == "__main__":
    {"fetch": fetch, "report": report}[sys.argv[1]]()
