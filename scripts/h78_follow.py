"""H78: следовать за трейдерами — идеи из открытых телеграм-каналов превращаем в сделки (план подтверждён 27.11).

Пульса и историй публичных портфелей Т-Инвестиций у нас нет (ответ автора: «пока доступа нет»), поэтому проверяем
только каналы. Источники искали сами (ответ автора: «можешь пока самостоятельно поискать возможные источники») —
открытые каналы с идеями по акциям Мосбиржи, читаются без аккаунта через веб-версию t.me/s/<канал>.

    h78_follow.py export     # выгрузка постов каналов с 2023-01-01 (докачивает, можно прерывать)
    h78_follow.py ideas      # посты -> идеи (бумага, сторона, цель, стоп, срок)
    h78_follow.py trades     # идеи -> сделки на минутках (вход через 5 минут после поста)
    h78_follow.py report     # таблицы + графики + docs/results/h78_follow_traders.md

Вход — через 5 минут после публикации (ответ автора), издержки акций — профиль биржи (комиссия 0.10% за круг +
проскальзывание 0.05% на сторону). Выбор правил — первая половина истории идей, проверка — вторая.
Память: минутки читаются потоком по файлам, в памяти — только часовые свечи и идеи.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import _bootstrap  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h100_news import get, parse_page  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "news"
DER = ROOT / "data" / "derived" / "h78"
OUT = ROOT / "docs" / "results" / "h78"
SINCE = "2023-01-01"
SLEEP = 0.4
MSK = timedelta(hours=3)

# Каналы: имя в t.me -> (как называть, что это). Отбор 29.11: открытые (веб-версия отдаёт посты), история ≥ 2 лет,
# идеи по акциям Мосбиржи. Доступность и глубина проверяются в export (пишется в DER/channels.json).
CHANNELS = {
    "finamalert": ("Финам Торговые сигналы", "сигналы брокера: тикер, сторона, цель, стоп, срок"),
    "investornammvb": ("Инвестидеи | акции РФ", "сборник идей разных аналитиков в том же виде"),
    "ruforecasts": ("Инвестпрогнозы (Инвестминт)", "идеи аналитиков: цена идеи и целевая цена"),
    "bcs_express": ("БКС Экспресс", "аналитика и идеи брокера, свободный текст"),
    "alfa_investments": ("Альфа Инвестиции", "аналитика и идеи брокера, свободный текст"),
    "gpb_investments": ("Газпромбанк Инвестиции", "заголовки «Инвестидея: бумага» (без цели и стопа) + свободный текст"),
    "if_stocks": ("InvestFuture", "разборы бумаг, свободный текст"),
    "AK47pfl": ("АК47 (частный автор)", "частный автор о рынке РФ, свободный текст"),
    "mozgovikresearch": ("Мозговик (smart-lab)", "платная аналитика, часть постов открыта"),
    "cbrstocks": ("Сигналы РЦБ", "поток новостей и сигналов по бумагам"),
}

# Бумаги, по которым у нас есть минутки: тикер -> файл в data/raw
STOCKS = {
    "SBER": "SBER_1m_15-26.csv", "GAZP": "GAZP_1m_15-26_upd.csv", "LKOH": "LKOH_1m_15-26.csv",
    "MOEX": "MOEX_1m_15-26.csv", "MTSS": "MTSS_1m_15-26.csv",
    **{t: f"moex/{t}_1m.csv" for t in ["TATN", "NVTK", "GMKN", "ROSN", "VTBR", "PLZL", "SNGSP", "IRAO", "CHMF",
                                       "NLMK", "MAGN", "RTKM", "TRNFP", "AFLT", "ALRS", "AFKS"]},
}
NAMES = {"SBER": "Сбербанк", "GAZP": "Газпром", "LKOH": "ЛУКОЙЛ", "MOEX": "Мосбиржа", "MTSS": "МТС",
         "TATN": "Татнефть", "NVTK": "НОВАТЭК", "GMKN": "Норникель", "ROSN": "Роснефть", "VTBR": "ВТБ",
         "PLZL": "Полюс", "SNGSP": "Сургутнефтегаз ап", "IRAO": "Интер РАО", "CHMF": "Северсталь",
         "NLMK": "НЛМК", "MAGN": "ММК", "RTKM": "Ростелеком", "TRNFP": "Транснефть ап", "AFLT": "Аэрофлот",
         "ALRS": "АЛРОСА", "AFKS": "АФК Система"}
COST_PCT = 0.10 + 2 * 0.05   # комиссия за круг + проскальзывание на обе стороны, профиль configs/costs/exchange.yaml


def log(*a) -> None:
    print(f"[{datetime.now():%H:%M:%S}]", *a, flush=True)


def store(ch: str) -> Path:
    return RAW / f"tg_{ch}_h78.jsonl"


# ─────────────────────────────── 1. выгрузка постов ───────────────────────────────
def page(ch: str, param: str, anchor: int) -> list[dict]:
    h = get(f"https://t.me/s/{ch}?{param}={anchor}")
    time.sleep(SLEEP)
    return parse_page(h, ch) if h else []


def find_start(ch: str, target: datetime) -> int:
    """Номер поста около даты — делением пополам по номерам."""
    last = page(ch, "before", 10 ** 9)
    if not last:
        return 0
    lo, hi = 1, last[-1]["id"]
    while hi - lo > 40:
        mid = (lo + hi) // 2
        posts = page(ch, "before", mid)
        if not posts:
            lo = mid
            continue
        if datetime.fromisoformat(posts[-1]["dt"]) < target:
            lo = posts[-1]["id"]
        else:
            hi = posts[0]["id"]
    return lo


def last_id(f: Path) -> int | None:
    if not f.exists() or f.stat().st_size == 0:
        return None
    with f.open("rb") as fh:
        fh.seek(max(0, f.stat().st_size - 20000))
        lines = fh.read().decode("utf-8", "replace").strip().splitlines()
    for line in reversed(lines):
        try:
            return json.loads(line)["id"]
        except (ValueError, KeyError):
            continue
    return None


def export(channels: list[str], since: str, minutes: float) -> int:
    """Качает посты каналов подряд с даты since. Докачивает с последнего поста, можно прерывать и повторять."""
    RAW.mkdir(parents=True, exist_ok=True)
    DER.mkdir(parents=True, exist_ok=True)
    state_f = DER / "channels.json"
    state = json.loads(state_f.read_text(encoding="utf-8")) if state_f.exists() else {}
    t_all = time.time()
    for ch in channels:
        f = store(ch)
        anchor = last_id(f)
        if anchor is None:
            anchor = find_start(ch, datetime.fromisoformat(since))
            log(f"{ch}: начало — пост {anchor} (около {since})")
        else:
            log(f"{ch}: докачка после поста {anchor}")
        t0, n, req, empty, last_dt = time.time(), 0, 0, 0, ""
        with f.open("a", encoding="utf-8") as out:
            while True:
                posts = [p for p in page(ch, "after", anchor) if p["id"] > anchor]
                req += 1
                if not posts:
                    empty += 1
                    if empty >= 3:          # три пустые страницы подряд — дошли до конца канала
                        break
                    time.sleep(8)
                    continue
                empty = 0
                for p in posts:
                    out.write(json.dumps(p, ensure_ascii=False) + "\n")
                out.flush()
                n += len(posts)
                anchor, last_dt = posts[-1]["id"], posts[-1]["dt"]
                if req % 100 == 0:
                    log(f"  {ch}: запросов {req}, постов {n}, дошли до {last_dt}")
                if (time.time() - t_all) / 60 > minutes:
                    log(f"  {ch}: предел времени, остановились на посте {anchor} ({last_dt})")
                    break
        st = state.get(ch, {})
        st.update({"posts": st.get("posts", 0) + n, "last_id": anchor, "last_dt": last_dt or st.get("last_dt", ""),
                   "since": since})
        state[ch] = st
        state_f.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"{ch}: постов {n}, запросов {req}, последний {last_dt}, {(time.time() - t0) / 60:.0f} мин")
        if (time.time() - t_all) / 60 > minutes:
            log("предел времени на запуск — остальные каналы в следующий раз")
            break
    return 0


# ─────────────────────────────── 2. посты -> идеи ───────────────────────────────
# Правила разбора зафиксированы заранее (план, шаг 3). Два вида каналов:
#   «поля» — в посте готовый сигнал (тикер, сторона, цель, стоп, срок): берём поля как есть;
#   «текст» — идея словами: нужна одна наша бумага в посте и прямое слово из списка ниже.
FIELD_CHANNELS = {"finamalert", "investornammvb", "ruforecasts"}

# Слова, по которым узнаём бумагу (тикер или название). Порядок важен: сначала редкие названия.
WORDS = {
    "SBER": r"#?\bsber\b|сбербанк|\bсбер(а|у|е|ом)?\b",
    "GAZP": r"#?\bgazp\b|газпром(?!банк|\s*нефт)",
    "LKOH": r"#?\blkoh\b|лукойл",
    # «Мосбиржа» в тексте почти всегда место торгов, а не бумага: для свободного текста берём только тикер
    "MOEX": r"#?\bmoex\b|мосбирж|московск\w+ бирж",   # для «текста» заменяется на TEXT_WORDS
    "MTSS": r"#?\bmtss\b|\bмтс\b",
    "TATN": r"#?\btatn\b|татнефт",
    "NVTK": r"#?\bnvtk\b|новатэк",
    "GMKN": r"#?\bgmkn\b|норникел|норильск\w+ никел|\bгмк\b",
    "ROSN": r"#?\brosn\b|роснефт",
    "VTBR": r"#?\bvtbr\b|\bвтб\b",
    "PLZL": r"#?\bplzl\b|полюс",
    "SNGSP": r"#?\bsngsp\b|сургутнефтегаз\w*\s*(ап|прив)",
    "IRAO": r"#?\birao\b|интер\s*рао",
    "CHMF": r"#?\bchmf\b|северстал",
    "NLMK": r"#?\bnlmk\b|\bнлмк\b",
    "MAGN": r"#?\bmagn\b|\bммк\b|магнитогорск",
    "RTKM": r"#?\brtkm\b|ростелеком",
    "TRNFP": r"#?\btrnfp\b|транснефт",
    "AFLT": r"#?\baflt\b|аэрофлот",
    "ALRS": r"#?\balrs\b|алроса",
    "AFKS": r"#?\bafks\b|афк\s*систем",
}
WORD_RE = {t: re.compile(w, re.I) for t, w in WORDS.items()}
# для свободного текста: бумага — только по тикеру или однозначному названию (без «Мосбиржи» как места торгов
# и без «системы»/«полюса» в обычном смысле слова)
TEXT_WORDS = {**WORDS, "MOEX": r"#?\bmoex\b", "AFKS": r"#?\bafks\b|афк\s*систем",
              "PLZL": r"#?\bplzl\b|полюс\b(?!\s*(север|холод))"}
TEXT_RE = {t: re.compile(w, re.I) for t, w in TEXT_WORDS.items()}
# Слово автора о своём действии, а не пересказ чужого мнения: «покупаем», «рекомендуем покупать», «идея на покупку».
BUY_RE = re.compile(r"(покупаем|докупаем|берём|рекоменду\w* покупать|идея на (рост|покупку)|"
                    r"открываем (длинн\w+|лонг)|в лонг\b|добавляем в портфель|держим и покупаем|"
                    r"ставка на рост|покупать\s*[!.]|покупка\s*[!.])", re.I)
SELL_RE = re.compile(r"(продаём|продаем|рекоменду\w* продавать|идея на (падение|снижение|продажу)|"
                     r"открываем (коротк\w+|шорт)|в шорт\b|сокращаем позици|закрываем лонг|"
                     r"ставка на падение|продавать\s*[!.]|продажа\s*[!.])", re.I)
# Оговорки, из-за которых фраза не наше действие: вопрос, чужое мнение, отрицание.
NEG_RE = re.compile(r"\bне\s+(стоит|рекоменду|советуе|будем|стал|пора|время)|\bне\s+покупа|\bне\s+продава|"
                    r"\bрано\b|\bвоздерж|\bпока\s+не\b|стоит ли|можно ли|многие|аналитики|"
                    r"консенсус|по мнению|инвесторы (начали|стали)", re.I)
AD_RE = re.compile(r"erid|реклама|промокод|розыгрыш|подпис(ка|ывайтесь)|курс для|вебинар|бесплатн\w+ (курс|урок)|"
                   r"\bспонсор|партнёрск|партнерск", re.I)
# Поля готового сигнала
F_TICK = re.compile(r"Тикер:\s*#?([A-Za-z]{3,6})")
F_SIDE = re.compile(r"Идея:\s*(Long|Short|лонг|шорт)", re.I)
F_GOAL = re.compile(r"(?:Цель|Целевая цена):\s*([\d\s.,]+?)\s*(руб|₽|р\b)", re.I)
F_STOP = re.compile(r"Стоп[- ]?(?:приказ|лосс|заявка)?:\s*([\d\s.,]+?)\s*(руб|₽|р\b)", re.I)
F_TERM = re.compile(r"(?:Срок идеи|Горизонт|Срок):\s*([^\n]{1,40})", re.I)
F_PRICE = re.compile(r"Цена идеи:\s*([\d\s.,]+)\s*(руб|₽)", re.I)
F_HASH = re.compile(r"#([A-Z]{3,6})\b")
F_FROM = re.compile(r"иде\w+ от (\d{1,2}) ([а-я]+) (\d{4})", re.I)   # «идея от 29 сентября 2026» — когда идея вышла
# признак того, что в посте вообще есть торговая идея в полях (а не просто разговор о бумаге)
MARK_RE = re.compile(r"(Цель:|Целевая цена:|Стоп-приказ|Стоп-лосс|Идея:\s*(Long|Short)|Срок идеи)", re.I)
UNIT = {"дн": 1, "ден": 1, "нед": 7, "мес": 30, "год": 365, "лет": 365}
MONTHS = {m: i + 1 for i, m in enumerate(["январ", "феврал", "март", "апрел", "ма", "июн", "июл", "август",
                                          "сентябр", "октябр", "ноябр", "декабр"])}


def num(s: str) -> float | None:
    s = s.replace(" ", "").replace(" ", "").replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def term_days(s: str) -> int | None:
    """«3-4 недели» -> 28, «2-3 месяца» -> 90, «1-1,5 месяца» -> 45. Берём верхнюю границу срока."""
    s = s.lower()
    nums = [num(x) for x in re.findall(r"\d+(?:[.,]\d+)?", s)]
    nums = [x for x in nums if x]
    unit = next((v for k, v in UNIT.items() if k in s), None)
    if not nums or unit is None:
        return None
    return int(min(max(nums) * unit, 180))


def fields_idea(ch: str, p: dict) -> dict | None:
    """Идея из готового сигнала: тикер, сторона, цель, стоп, срок."""
    txt = p["text"]
    m_t = F_TICK.search(txt)
    tick = (m_t.group(1).upper() if m_t else None)
    if tick is None:                                     # формат Инвестминта: бумага в хештеге
        hs = [h for h in F_HASH.findall(txt) if h in STOCKS]
        tick = hs[0] if len(set(hs)) == 1 else None
    if tick not in STOCKS:
        return None
    m_s, m_g, m_st = F_SIDE.search(txt), F_GOAL.search(txt), F_STOP.search(txt)
    goal = num(m_g.group(1)) if m_g else None
    stop = num(m_st.group(1)) if m_st else None
    if m_s:
        side = 1 if m_s.group(1).lower() in ("long", "лонг") else -1
    elif goal and (m_p := F_PRICE.search(txt)) and (price := num(m_p.group(1))):
        side = 1 if goal > price else -1                 # цель выше цены идеи — на рост
    else:
        return None
    m_term = F_TERM.search(txt)
    days = term_days(m_term.group(1)) if m_term else None
    # «идея от 29 сентября 2026»: у пересказов идея выходит раньше поста — считаем задержку
    src_date = None
    if (m_f := F_FROM.search(txt)):
        mon = next((v for k, v in MONTHS.items() if m_f.group(2).lower().startswith(k)), None)
        if mon:
            src_date = f"{int(m_f.group(3)):04d}-{mon:02d}-{int(m_f.group(1)):02d}"
    return {"ticker": tick, "side": side, "target": goal, "stop": stop, "days": days, "kind": "поля",
            "src_date": src_date}


GPB_HEAD = re.compile(r"Инвестидея[:\s]+(.{0,90})", re.I)
GPB_SIDE = re.compile(r"в шорт|\bшорт\b|ставка на падение|на снижение", re.I)
GPB_SKIP = re.compile(r"облигаци|замещающ|\bбонд|закрыва\w+ идею|закрыли идею|фиксируем", re.I)


def gpb_idea(p: dict) -> dict | None:
    """Газпромбанк Инвестиции: заголовок «Инвестидея: <бумага>» или «<бумага> в лонг/шорт» (формат канала).

    Цели и стопа в посте нет (они в приложении сервиса), поэтому у таких идей только сторона и срок по умолчанию.
    """
    txt = p["text"]
    head = txt.split("\n")[0][:140] if "\n" in txt else txt[:140]
    m = GPB_HEAD.search(txt[:200])
    if m:
        head = m.group(1)
    elif not re.search(r"\bв (лонг|шорт)\b", head, re.I):
        return None
    if GPB_SKIP.search(head) or GPB_SKIP.search(txt[:200]):
        return None
    found = [t for t, r in TEXT_RE.items() if r.search(head)]
    if len(found) != 1:
        return None
    return {"ticker": found[0], "side": -1 if GPB_SIDE.search(head) else 1, "target": None, "stop": None,
            "days": None, "kind": "заголовок", "src_date": None}


def text_idea(ch: str, p: dict) -> dict | None:
    """Идея словами: ровно одна наша бумага в посте и прямое слово «покупать/продавать» рядом с ней."""
    txt = p["text"]
    if len(txt) < 80 or AD_RE.search(txt):
        return None
    found = [t for t, r in TEXT_RE.items() if r.search(txt)]
    if len(found) != 1:
        return None
    tick = found[0]
    sides = set()
    for sent in re.split(r"(?<=[.!?\n])\s+", txt):
        if not TEXT_RE[tick].search(sent) or NEG_RE.search(sent) or "?" in sent:
            continue
        if BUY_RE.search(sent):
            sides.add(1)
        if SELL_RE.search(sent):
            sides.add(-1)
    if len(sides) != 1:
        return None
    return {"ticker": tick, "side": sides.pop(), "target": None, "stop": None, "days": None, "kind": "текст",
            "src_date": None}


def ideas(channels: list[str], since: str) -> int:
    """Посты каналов -> таблица идей DER/ideas.csv (+ выборка для ручной проверки DER/manual_<канал>.txt)."""
    import random

    import pandas as pd

    DER.mkdir(parents=True, exist_ok=True)
    rows, stats = [], {}
    for ch in channels:
        f = store(ch)
        if not f.exists():
            log(f"{ch}: постов нет — пропускаю")
            continue
        n_posts, n_mark, got = 0, 0, []
        first_dt = last_dt = ""
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    p = json.loads(line)
                except ValueError:
                    continue
                if p["dt"] < since:
                    continue
                n_posts += 1
                first_dt = first_dt or p["dt"]
                last_dt = p["dt"]
                if MARK_RE.search(p["text"]):
                    n_mark += 1
                idea = (fields_idea(ch, p) if ch in FIELD_CHANNELS else
                        gpb_idea(p) if ch == "gpb_investments" else text_idea(ch, p))
                if idea is None:
                    continue
                idea.update({"channel": ch, "post_id": p["id"], "dt": p["dt"], "head": p["text"][:300]})
                got.append(idea)
        rows += got
        stats[ch] = {"постов": n_posts, "с признаками идеи": n_mark, "идей": len(got),
                     "период": f"{first_dt[:10]} — {last_dt[:10]}" if n_posts else "—"}
        log(f"{ch}: постов {n_posts}, идей {len(got)}")
        # выборка для ручной проверки: 25 случайных разобранных постов
        if got:
            random.seed(78)
            sample = random.sample(got, min(25, len(got)))
            (DER / f"manual_{ch}.txt").write_text(
                "\n\n".join(f"#{g['post_id']} {g['dt']} -> {g['ticker']} "
                            f"{'покупка' if g['side'] > 0 else 'продажа'} цель={g['target']} стоп={g['stop']} "
                            f"срок={g['days']}\n{g['head']}" for g in sample), encoding="utf-8")
    d = pd.DataFrame(rows)
    if d.empty:
        log("идей нет")
        return 1
    d = d.sort_values("dt")
    d.to_csv(DER / "ideas.csv", index=False)
    (DER / "ideas_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"всего идей {len(d)}, бумаг {d['ticker'].nunique()}, с {d['dt'].min()[:10]} по {d['dt'].max()[:10]}")
    log(f"с целью и стопом {int((d['target'].notna() & d['stop'].notna()).sum())}, со сроком {int(d['days'].notna().sum())}")
    return 0


# ─────────────────────────────── 3. идеи -> сделки ───────────────────────────────
DELAY_MIN = 5          # вход через 5 минут после поста (ответ автора в плане)
HORIZONS = (10, 20, 40, 60)   # сроки для идей без своего срока, календарных дней
MODES = ("идея", "срок")      # «идея» — цель, стоп и срок как в посте; «срок» — только срок
RANDOM_DRAWS = 20


def minute_bars(tk: str, since: str = "2022-12-01"):
    """Минутки бумаги с даты since: (время int64 нс, open, high, low, close). Файл читается потоком."""
    import numpy as np
    import pandas as pd

    cache = DER / "bars" / f"{tk}.npz"
    if cache.exists():
        z = np.load(cache)
        return tuple(z[k] for k in ("t", "o", "h", "l", "c"))
    path = ROOT / "data" / "raw" / STOCKS[tk]
    parts = []
    for chunk in pd.read_csv(path, usecols=["open", "high", "low", "close", "begin"], chunksize=400_000):
        c = chunk[chunk["begin"].astype(str) >= since]
        if len(c):
            parts.append(c)
    if not parts:
        return None
    d = pd.concat(parts, ignore_index=True)
    d["begin"] = pd.to_datetime(d["begin"])
    d = d.sort_values("begin")
    out = (d["begin"].to_numpy("datetime64[ns]").astype("int64"),
           *(d[c].to_numpy(dtype="float64") for c in ("open", "high", "low", "close")))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, t=out[0], o=out[1], h=out[2], l=out[3], c=out[4])
    return out


def divs(tk: str):
    """Дивиденды бумаги: (дата отсечки int64 нс, дивиденд в % цены). Берём готовую колонку dividend_pct."""
    import numpy as np
    import pandas as pd

    d = pd.read_csv(ROOT / "data" / "dividends" / "moex_dividends.csv", usecols=["ticker", "ex_date", "dividend_pct"])
    d = d[(d["ticker"] == tk) & d["dividend_pct"].notna()]
    if d.empty:
        return np.zeros(0, dtype="int64"), np.zeros(0)
    ex = pd.to_datetime(d["ex_date"]).to_numpy("datetime64[ns]").astype("int64")
    return ex, d["dividend_pct"].to_numpy(dtype="float64")


def rescale(target: float | None, stop: float | None, price: float) -> tuple[float | None, float | None, bool]:
    """Цены идеи — в масштаб наших свечей: у GMKN, TRNFP и других были сплиты, ISS отдаёт историю уже поделённой.

    Множитель — ближайшая степень 10 от отношения цели к цене входа. Если после этого цель всё равно
    отличается от цены больше чем в 3 раза, идею не берём (ошибка разбора).
    """
    import numpy as np

    if target is None:
        return None, stop, True
    k = 10.0 ** round(np.log10(target / price))
    t2 = target / k
    s2 = None if stop is None else stop / k
    ok = 0.33 < t2 / price < 3.0 and (s2 is None or 0.33 < s2 / price < 3.0)
    return t2, s2, ok


def one_trade(bars, i0: int, side: int, target, stop, deadline_ns: int):
    """Путь сделки от минутки i0 до срока: что сработало раньше — стоп, цель или срок."""
    import numpy as np

    t, o, h, lo, c = bars
    i1 = int(np.searchsorted(t, deadline_ns, "right"))
    i1 = min(max(i1, i0 + 1), len(t))
    hi_, lo_, op_ = h[i0:i1], lo[i0:i1], o[i0:i1]
    i_stop = i_goal = len(hi_)
    if stop is not None:
        hit = (lo_ <= stop) if side > 0 else (hi_ >= stop)
        if hit.any():
            i_stop = int(np.argmax(hit))
    if target is not None:
        hit = (hi_ >= target) if side > 0 else (lo_ <= target)
        if hit.any():
            i_goal = int(np.argmax(hit))
    if i_stop <= i_goal and i_stop < len(hi_):           # стоп считаем первым (осторожная оценка)
        j = i_stop
        px = op_[j] if (op_[j] <= stop if side > 0 else op_[j] >= stop) else stop   # гэп за стоп — по открытию
        return i0 + j, float(px), "стоп"
    if i_goal < len(hi_):
        j = i_goal
        px = op_[j] if (op_[j] >= target if side > 0 else op_[j] <= target) else target
        return i0 + j, float(px), "цель"
    return i1 - 1, float(c[i1 - 1]), "срок"


def trades(channels: list[str], seed: int = 78) -> int:
    """Идеи -> сделки на минутках: вход через 5 минут после поста, выходы в вариантах (цель/стоп/срок)."""
    import numpy as np
    import pandas as pd

    d = pd.read_csv(DER / "ideas.csv")
    d = d[d["channel"].isin(channels)]
    rows, rnd_rows, skip = [], [], {"нет минуток": 0, "цена не сходится": 0, "после данных": 0}
    rng = np.random.default_rng(seed)
    for tk, grp in d.groupby("ticker"):
        bars = minute_bars(tk)
        if bars is None:
            skip["нет минуток"] += len(grp)
            continue
        t = bars[0]
        ex_ns, ex_pct = divs(tk)
        # окно для случайных входов — ровно тот же период, в котором по этой бумаге выходили идеи
        w_lo = int(np.searchsorted(t, int(pd.Timestamp(pd.Timestamp(grp["dt"].min()) + MSK).as_unit("ns").value)))
        w_hi = int(np.searchsorted(t, int(pd.Timestamp(pd.Timestamp(grp["dt"].max()) + MSK).as_unit("ns").value)))
        w_hi = min(max(w_hi, w_lo + 1), len(t) - 10)
        for _, r in grp.iterrows():
            post = pd.Timestamp(r["dt"]) + MSK                      # пост в UTC -> время свечей (МСК)
            want = int(pd.Timestamp(post + pd.Timedelta(minutes=DELAY_MIN)).as_unit("ns").value)
            i0 = int(np.searchsorted(t, want, "left"))
            if i0 >= len(t) - 10:
                skip["после данных"] += 1
                continue
            entry = float(bars[1][i0])
            target, stop, ok = rescale(r["target"] if pd.notna(r["target"]) else None,
                                       r["stop"] if pd.notna(r["stop"]) else None, entry)
            if not ok:
                skip["цена не сходится"] += 1
                continue
            side = int(r["side"])
            for mode in MODES:
                for hz in HORIZONS:
                    days = int(r["days"]) if pd.notna(r["days"]) else hz
                    dl = int(pd.Timestamp(post + pd.Timedelta(days=days)).as_unit("ns").value)
                    tg, st = (target, stop) if mode == "идея" else (None, None)
                    i1, px, why = one_trade(bars, i0, side, tg, st, dl)
                    gross = side * (px / entry - 1) * 100
                    div = float(ex_pct[(ex_ns > t[i0]) & (ex_ns <= t[i1])].sum()) * side
                    nights = max(0, (t[i1] - t[i0]) // (24 * 3600 * 10 ** 9))
                    swap = 0.0 if side > 0 else -0.05 * nights      # шорт: плата за непокрытую позицию
                    rows.append({"channel": r["channel"], "ticker": tk, "side": side, "kind": r["kind"],
                                 "target": target, "stop": stop, "src_date": r.get("src_date"),
                                 "mode": mode, "horizon": hz, "post_dt": r["dt"], "post_id": r["post_id"],
                                 "open_dt": pd.Timestamp(t[i0]), "close_dt": pd.Timestamp(t[i1]),
                                 "open_price": entry, "exit_price": px,
                                 "gross_pct": gross + div, "profit_pct": gross + div - COST_PCT + swap,
                                 "exit_reason": why, "minutes": int(i1 - i0),
                                 "days_held": float((t[i1] - t[i0]) / (24 * 3600 * 10 ** 9))})
            # случайные входы для сравнения: та же бумага, тот же срок, вход в случайную минуту ±90 дней от идеи.
            # У идей без своего срока срок зависит от варианта, поэтому броски делаются на каждый срок отдельно.
            a = max(w_lo, int(np.searchsorted(t, int(pd.Timestamp(post - pd.Timedelta(days=90)).as_unit("ns").value))))
            b = min(w_hi, int(np.searchsorted(t, int(pd.Timestamp(post + pd.Timedelta(days=90)).as_unit("ns").value))))
            if b <= a:
                a, b = w_lo, w_hi
            for hz_r in ([None] if pd.notna(r["days"]) else HORIZONS):
                days = int(r["days"]) if hz_r is None else hz_r
                for k in rng.integers(a, b, RANDOM_DRAWS):
                    j0 = int(k)
                    dl = int((pd.Timestamp(t[j0]) + pd.Timedelta(days=days)).as_unit("ns").value)
                    j1, px, why = one_trade(bars, j0, side, None, None, dl)
                    e = float(bars[1][j0])
                    div = float(ex_pct[(ex_ns > t[j0]) & (ex_ns <= t[j1])].sum()) * side
                    rnd_rows.append({"ticker": tk, "side": side, "channel": r["channel"], "post_dt": r["dt"],
                                     "post_id": r["post_id"], "horizon": hz_r,
                                     "profit_pct": side * (px / e - 1) * 100 + div - COST_PCT})
        log(f"{tk}: идей {len(grp)}, сделок {len(rows)}")
        del bars
    tr = pd.DataFrame(rows)
    tr.to_parquet(DER / "trades.parquet", index=False)
    pd.DataFrame(rnd_rows).to_parquet(DER / "random.parquet", index=False)
    log(f"сделок {len(tr)} ({len(tr) // (len(MODES) * len(HORIZONS))} идей × {len(MODES) * len(HORIZONS)} вариантов), "
        f"пропущено: {skip}")
    (DER / "skip.json").write_text(json.dumps(skip, ensure_ascii=False), encoding="utf-8")
    return 0


# ─────────────────────────────── 4. метрики, графики, отчёт ───────────────────────────────
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2, C3 = "#2a78d6", "#eb6834", "#9aa3ae"
COLS = ["сделок", "итог", "выигрышей", "ожидание", "PF", "без_2_лучших", "просадка", "t", "лет_в_плюсе"]


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def mstats(tr) -> dict:
    """Метрики набора сделок по протоколу журнала; каждая сделка весит одинаково (один вход — одна позиция)."""
    from forexmodel.evaluation.experiments import metrics
    if tr is None or not len(tr):
        return {"сделок": 0}
    x = tr.assign(instrument="идеи", run="h78")
    return metrics(x, ["идеи"], "всё")


def row(name: str, m: dict) -> str:
    name = name.replace("|", "/")          # вертикальная черта ломает таблицу markdown
    def f(k):
        v = m.get(k)
        if v is None:
            return "—"
        if k == "сделок":
            return str(v)
        if k == "лет_в_плюсе":
            return str(v)
        if k in ("PF", "t"):
            return "—" if v != v else f"{v:.2f}"
        if k == "выигрышей":
            return f"{v:.0f}%"
        if k == "ожидание":
            return f"{v:+.2f}%"
        return f"{v:+.1f}"
    return "| " + " | ".join([name] + [f(k) for k in COLS]) + " |"


def table_head() -> list[str]:
    return ["| | " + " | ".join(COLS) + " |", "|" + "---|" * (len(COLS) + 1)]


def daily_div(tk: str, index):
    """Дивиденд бумаги долей цены по дням отсечки (для кривых капитала)."""
    import pandas as pd

    ex_ns, ex_pct = divs(tk)
    s = pd.Series(0.0, index=index)
    for ns, pct in zip(ex_ns, ex_pct, strict=True):
        d = pd.Timestamp(ns).normalize()
        if d in s.index:
            s.loc[d] += pct / 100
    return s


def buy_hold(tickers, start, end) -> dict:
    """«Купить и держать»: равные доли бумаг, от start до end, с дивидендами, минус один круг издержек."""
    import numpy as np
    import pandas as pd

    res, curves = {}, {}
    for tk in tickers:
        bars = minute_bars(tk)
        if bars is None:
            continue
        t, o, h, lo, c = bars
        a = int(np.searchsorted(t, int(pd.Timestamp(start).as_unit("ns").value), "left"))
        b = int(np.searchsorted(t, int(pd.Timestamp(end).as_unit("ns").value), "right")) - 1
        if b <= a:
            continue
        ex_ns, ex_pct = divs(tk)
        d = float(ex_pct[(ex_ns > t[a]) & (ex_ns <= t[b])].sum())
        res[tk] = (c[b] / o[a] - 1) * 100 + d - COST_PCT
        s = pd.Series(c[a:b], index=pd.to_datetime(t[a:b])).resample("D").last().dropna()
        r = s.pct_change().fillna(0) + daily_div(tk, s.index)          # с дивидендами, как в сделках
        curves[tk] = ((1 + r).cumprod() - 1) * 100
    port = pd.concat(curves, axis=1).ffill().mean(axis=1) if curves else pd.Series(dtype=float)
    dd = float((port - port.cummax()).min()) if len(port) else float("nan")
    eq = 1 + port / 100
    dd_rel = float(((eq / eq.cummax() - 1) * 100).min()) if len(port) else float("nan")
    return {"по бумагам": res, "итог": float(np.mean(list(res.values()))) if res else float("nan"),
            "просадка": dd, "просадка_отн": dd_rel, "кривая": port}


def portfolio_curve(bt):
    """Портфель идей как настоящий: каждый день делим деньги поровну между открытыми позициями.

    Дневная доходность — среднее по открытым позициям (с учётом стороны), издержки списываются в день входа.
    Возвращает кривую капитала в % и максимальную просадку в % от пика.
    """
    import numpy as np
    import pandas as pd

    rets = {}
    for tk in sorted(bt["ticker"].unique()):
        bars = minute_bars(tk)
        if bars is None:
            continue
        s = pd.Series(bars[4], index=pd.to_datetime(bars[0])).resample("D").last().dropna()
        rets[tk] = s.pct_change().fillna(0) + daily_div(tk, s.index)   # дивиденд в день отсечки — как в сделках
    days = pd.DatetimeIndex(sorted(set().union(*[r.index for r in rets.values()])))
    days = days[(days >= bt["open_dt"].min().normalize()) & (days <= bt["close_dt"].max().normalize())]
    opens = bt.assign(d0=bt["open_dt"].dt.normalize(), d1=bt["close_dt"].dt.normalize())
    out = []
    for d in days:
        live = opens[(opens["d0"] <= d) & (opens["d1"] > d)]
        if live.empty:
            out.append(0.0)
            continue
        r = np.mean([live.iloc[i]["side"] * rets[live.iloc[i]["ticker"]].get(d, 0.0) for i in range(len(live))])
        fresh = int((live["d0"] == d).sum())
        out.append(float(np.nan_to_num(r)) - COST_PCT / 100 * fresh / len(live))
    eq = (1 + pd.Series(out, index=days)).cumprod()
    dd = float(((eq / eq.cummax() - 1) * 100).min())
    return (eq - 1) * 100, dd


def report(channels: list[str]) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    OUT.mkdir(parents=True, exist_ok=True)
    tr = pd.read_parquet(DER / "trades.parquet")
    tr = tr[tr["channel"].isin(channels)].copy()
    tr["post_dt"] = pd.to_datetime(tr["post_dt"])
    rnd = pd.read_parquet(DER / "random.parquet")
    rnd["post_dt"] = pd.to_datetime(rnd["post_dt"])
    ideas_stats = json.loads((DER / "ideas_stats.json").read_text(encoding="utf-8"))
    all_ideas = pd.read_csv(DER / "ideas.csv")
    all_ideas = all_ideas[all_ideas["channel"].isin(channels)]
    n_ideas, n_no_term = len(all_ideas), int(all_ideas["days"].isna().sum())
    cut = tr["post_dt"].median()
    first, second = tr["post_dt"] < cut, tr["post_dt"] >= cut
    log(f"сделок {len(tr)}, граница половин {cut:%Y-%m-%d}")

    # 0. повторы: «Инвестидеи | акции РФ» пересказывают Финам — одну и ту же идею считаем один раз
    fin = {(t, round(float(g), 2)) for t, g in zip(tr[tr["channel"] == "finamalert"]["ticker"],
                                                   tr[tr["channel"] == "finamalert"]["target"].fillna(-1),
                                                   strict=True)}
    dup = tr.apply(lambda r: r["channel"] != "finamalert"
                   and (r["ticker"], round(float(r["target"]), 2) if pd.notna(r["target"]) else -1) in fin, axis=1)
    tr_all, tr = tr, tr[~dup].copy()
    first, second = tr["post_dt"] < cut, tr["post_dt"] >= cut
    rnd_all = rnd
    rnd = rnd[rnd["post_id"].isin(set(tr["post_id"]))]
    n_dup = int(dup.sum() / (len(MODES) * len(HORIZONS)))
    log(f"идей-повторов {n_dup}, в расчёте остаётся {len(tr) // (len(MODES) * len(HORIZONS))}")

    # 1. варианты выхода: выбор на первой половине, проверка на второй
    lines, best, best_key = [], None, None
    for mode in MODES:
        for hz in HORIZONS:
            sel = (tr["mode"] == mode) & (tr["horizon"] == hz)
            m1, m2 = mstats(tr[sel & first]), mstats(tr[sel & second])
            lines.append((f"{mode}, срок по умолчанию {hz} дн.", m1, m2))
            if best is None or m1.get("без_2_лучших", -99) > best.get("без_2_лучших", -99):
                best, best_key = m1, (mode, hz)
    mode, hz = best_key
    bt = tr[(tr["mode"] == mode) & (tr["horizon"] == hz)].copy()
    bt_all = tr_all[(tr_all["mode"] == mode) & (tr_all["horizon"] == hz)].copy()
    # у идей без своего срока броски сделаны на каждый срок — берём те, что соответствуют выбранному
    rnd = rnd[rnd["horizon"].isna() | (rnd["horizon"] == hz)]
    rnd_all = rnd_all[rnd_all["horizon"].isna() | (rnd_all["horizon"] == hz)]
    log(f"лучший вариант на первой половине: {mode}, срок {hz} дн.; сделок {len(bt)}")

    # 2. бенчмарки
    start, end = bt["open_dt"].min(), bt["close_dt"].max()
    bh = buy_hold(sorted(bt["ticker"].unique()), start, end)
    rnd_mean = float(rnd["profit_pct"].mean())
    rnd_total = rnd_mean * len(bt)
    s42 = pd.read_csv(ROOT / "docs" / "experiments" / "S42" / "trades.csv.gz", parse_dates=["open_dt", "close_dt"])
    s42_23 = s42[s42["open_dt"] >= "2023-01-01"]

    # 3. графики
    png = []
    # кривая итога: идеи против случайных входов
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=SURF)
    style(ax)
    b = bt.sort_values("close_dt")
    ax.plot(b["close_dt"], b["profit_pct"].cumsum(), color=C1, lw=2, label="идеи каналов")
    rmean = rnd.groupby("post_id")["profit_pct"].mean()       # случайный вход вместо каждой конкретной идеи
    ax.plot(b["close_dt"], b["post_id"].map(rmean).fillna(rnd_mean).cumsum(), color=C2, lw=2, ls="--",
            label="случайные входы в те же бумаги")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(cut, color=C3, lw=1, ls=":")
    ax.text(cut, ax.get_ylim()[1], " граница половин", color=INK2, fontsize=8, va="top")
    ax.set_ylabel("сумма результатов сделок, % от позиции", color=INK2)
    tot = b["profit_pct"].sum()
    ax.set_title(f"Идеи каналов против случайных входов: {tot:+.0f}% против {rnd_total:+.0f}% "
                 f"за {len(b)} сделок", color=INK, fontsize=12, loc="left")
    ax.legend(frameon=False, labelcolor=INK2, fontsize=9)
    fig.tight_layout()
    p = OUT / "h78_equity.png"
    fig.savefig(p, dpi=130, facecolor=SURF)
    plt.close(fig)
    png.append(p)

    # по годам
    fig, ax = plt.subplots(figsize=(9, 4.5), facecolor=SURF)
    style(ax)
    years = sorted(bt["post_dt"].dt.year.unique())
    v_idea = [bt[bt["post_dt"].dt.year == y]["profit_pct"].sum() for y in years]
    v_rnd = [len(bt[bt["post_dt"].dt.year == y]) * rnd[rnd["post_dt"].dt.year == y]["profit_pct"].mean()
             for y in years]      # случайные входы того же года: столько же сделок, средний результат броска
    x = np.arange(len(years))
    ax.bar(x - 0.2, v_idea, 0.4, color=C1, label="идеи каналов")
    ax.bar(x + 0.2, v_rnd, 0.4, color=C2, label="случайные входы")
    ax.set_xticks(x, [str(y) for y in years])
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("итог года, % от позиции", color=INK2)
    ok = sum(1 for v in v_idea if v > 0)
    ax.set_title(f"По годам: в плюсе {ok} из {len(years)} лет", color=INK, fontsize=12, loc="left")
    ax.legend(frameon=False, labelcolor=INK2, fontsize=9)
    fig.tight_layout()
    p = OUT / "h78_by_year.png"
    fig.savefig(p, dpi=130, facecolor=SURF)
    plt.close(fig)
    png.append(p)

    # по каналам
    ch_order = [c for c in CHANNELS if c in set(bt_all["channel"])]
    fig, ax = plt.subplots(figsize=(10, 4.8), facecolor=SURF)
    style(ax)
    vals = [bt[bt["channel"] == c]["profit_pct"].mean() for c in ch_order]
    vals2 = [rnd[rnd["channel"] == c]["profit_pct"].mean() for c in ch_order]
    cnts = [int((bt["channel"] == c).sum()) for c in ch_order]
    x = np.arange(len(ch_order))
    ax.bar(x - 0.2, vals, 0.4, color=C1, label="идеи канала")
    ax.bar(x + 0.2, vals2, 0.4, color=C2, label="случайные входы в те же бумаги")
    ax.set_xticks(x, [f"{CHANNELS[c][0]}\n{n} сделок" for c, n in zip(ch_order, cnts, strict=True)], fontsize=8)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("средний результат сделки, %", color=INK2)
    ax.legend(frameon=False, labelcolor=INK2, fontsize=9)
    worse = sum(1 for a, b2 in zip(vals, vals2, strict=True) if a < b2)
    ax.set_title(f"Средний результат одной сделки после издержек: идеи хуже случайного входа "
                 f"у {worse} каналов из {len(ch_order)}", color=INK, fontsize=12, loc="left")
    fig.tight_layout()
    p = OUT / "h78_channels.png"
    fig.savefig(p, dpi=130, facecolor=SURF)
    plt.close(fig)
    png.append(p)

    # портфель идей против «купить и держать» — одинаковые деньги, сопоставимые просадки
    pc, pdd = portfolio_curve(bt)
    fig, ax = plt.subplots(figsize=(10, 4.8), facecolor=SURF)
    style(ax)
    ax.plot(pc.index, pc.to_numpy(), color=C1, lw=2, label="портфель по идеям каналов")
    bhc = bh["кривая"]
    ax.plot(bhc.index, bhc.to_numpy(), color=C2, lw=2, ls="--", label="купить и держать те же бумаги")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("капитал, % к началу", color=INK2)
    ax.set_title(f"Портфель по идеям {pc.iloc[-1]:+.0f}% (просадка {pdd:.0f}%) против «купить и держать» "
                 f"{bhc.iloc[-1]:+.0f}% (просадка {bh['просадка_отн']:.0f}%)",
                 color=INK, fontsize=12, loc="left")
    ax.legend(frameon=False, labelcolor=INK2, fontsize=9)
    fig.tight_layout()
    p = OUT / "h78_portfolio.png"
    fig.savefig(p, dpi=130, facecolor=SURF)
    plt.close(fig)
    png.append(p)

    # «событие»: средний путь цены вокруг идеи — видно, догоняет идея движение или опережает его
    before, after = 10, 30
    paths, vols, halves = {}, {}, {}
    for tk, g in bt.drop_duplicates("post_id").groupby("ticker"):
        bars = minute_bars(tk)
        if bars is None:
            continue
        s = pd.Series(bars[4], index=pd.to_datetime(bars[0])).resample("D").last().dropna()
        idx = s.index
        for _, r in g.iterrows():
            k = int(idx.searchsorted(pd.Timestamp(r["open_dt"]).normalize()))
            if k - before < 0 or k + after >= len(s):
                continue
            seg = s.iloc[k - before:k + after + 1].to_numpy(dtype=float)
            side = int(r["side"])
            key = "первая половина" if r["post_dt"] < cut else "вторая половина"
            paths.setdefault(key, []).append(side * (seg / seg[before] - 1) * 100)
            vols.setdefault(key, []).append(np.abs(np.diff(seg) / seg[:-1]) * 100)
            halves[key] = halves.get(key, 0) + 1
    if paths:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=SURF)
        x = np.arange(-before, after + 1)
        for ax in (ax1, ax2):
            style(ax)
            ax.axvline(0, color=INK2, lw=0.9, ls=":")
        for key, color in (("первая половина", C1), ("вторая половина", C2)):
            if key not in paths:
                continue
            ax1.plot(x, np.mean(paths[key], axis=0), color=color, lw=2, label=f"{key} ({halves[key]} идей)")
            ax2.plot(x[1:], np.mean(vols[key], axis=0), color=color, lw=2, label=key)
        ax1.axhline(0, color=INK2, lw=0.8)
        ax1.set_xlabel("дней до и после поста", color=INK2)
        ax1.set_ylabel("цена в сторону идеи, %", color=INK2)
        ax1.set_title("Средний путь цены вокруг идеи", color=INK, fontsize=12, loc="left")
        ax1.legend(frameon=False, labelcolor=INK2, fontsize=9)
        ax2.set_xlabel("дней до и после поста", color=INK2)
        ax2.set_ylabel("средний размах за день, %", color=INK2)
        ax2.set_title("Сила колебаний", color=INK, fontsize=12, loc="left")
        fig.suptitle("Идея выходит после движения, а не до него", color=INK, fontsize=13, x=0.01, ha="left")
        fig.tight_layout()
        p = OUT / "h78_event.png"
        fig.savefig(p, dpi=130, facecolor=SURF)
        plt.close(fig)
        png.append(p)

    # сделки на свечах по бумагам с наибольшим числом сделок
    top = bt["ticker"].value_counts().head(4).index.tolist()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), facecolor=SURF)
    for ax, tk in zip(axes.ravel(), top, strict=False):
        style(ax)
        bars = minute_bars(tk)                       # дневные свечи из минуток (кеш DER/bars)
        if bars is None:
            continue
        m = pd.DataFrame({"high": bars[2], "low": bars[3], "close": bars[4]},
                         index=pd.to_datetime(bars[0]))
        day = m[m.index >= "2023-01-01"].resample("D").agg(high=("high", "max"), low=("low", "min"),
                                                           close=("close", "last")).dropna()
        ax.vlines(day.index, day["low"], day["high"], color=GRID, lw=0.6)
        ax.plot(day.index, day["close"], color=INK2, lw=0.8)
        g = bt[bt["ticker"] == tk]
        win = g["profit_pct"] > 0
        ax.scatter(g.loc[win, "open_dt"], g.loc[win, "open_price"], s=26, color=C1, marker="^",
                   label="вход (сделка в плюс)", zorder=3)
        ax.scatter(g.loc[~win, "open_dt"], g.loc[~win, "open_price"], s=26, color=C2, marker="v",
                   label="вход (сделка в минус)", zorder=3)
        for _, r in g.iterrows():
            ax.plot([r["open_dt"], r["close_dt"]], [r["open_price"], r["exit_price"]],
                    color=C1 if r["profit_pct"] > 0 else C2, lw=0.8, alpha=0.7)
        ax.set_title(f"{NAMES.get(tk, tk)}: {len(g)} сделок, итог {g['profit_pct'].sum():+.0f}%",
                     color=INK, fontsize=11, loc="left")
        ax.tick_params(axis="x", labelrotation=0, labelsize=8)
    axes[0][0].legend(frameon=False, labelcolor=INK2, fontsize=8, loc="lower right")
    fig.suptitle("Сделки по идеям каналов на свечах (день)", color=INK, fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    p = OUT / "h78_trades.png"
    fig.savefig(p, dpi=130, facecolor=SURF)
    plt.close(fig)
    png.append(p)

    # 4. отчёт
    md = ["# H78: следовать за трейдерами — идеи телеграм-каналов как сделки",
          "",
          f"Расчёт {datetime.now():%d.%m.%Y}, план подтверждён 27.11. Вход через 5 минут после поста, издержки "
          f"{COST_PCT:.2f}% за круг (комиссия 0.10% + проскальзывание 0.05% на сторону, профиль биржи).", ""]
    md += ["## Данные: что удалось собрать", "",
           "| канал | что это | выгружено | постов | постов с полями идеи | идей по нашим бумагам |",
           "|---|---|---|---|---|---|"]
    for c in ideas_stats:
        st = ideas_stats[c]
        md.append(f"| {CHANNELS[c][0].replace('|', '/')} (@{c}) | {CHANNELS[c][1]} | {st.get('период', '—')} | "
                  f"{st['постов']} | {st.get('с признаками идеи', '—')} | {st['идей']} |")
    md += ["", "Пульса и историй публичных портфелей Т-Инвестиций нет (ответ автора плана: «пока доступа нет»), "
               "эта часть гипотезы не считалась.", ""]
    skip = json.loads((DER / "skip.json").read_text(encoding="utf-8")) if (DER / "skip.json").exists() else {}
    if sum(skip.values()):
        md += [f"Из разобранных идей не стали сделками {sum(skip.values())}: "
               + ", ".join(f"{k} — {v}" for k, v in skip.items() if v)
               + ". Минутки SBER, GAZP, LKOH, MOEX и MTSS заканчиваются маем–июнем 2026, поэтому идеи по ним "
                 "после этой даты не считаются; по остальным 16 бумагам данные до 27.11.2026.", ""]
    mc = DER / "manual_check.json"
    if mc.exists():
        checks = json.loads(mc.read_text(encoding="utf-8"))
        md += ["### Ручная проверка разбора", "",
               "Выборка разобранных постов по каждому каналу прочитана глазами (файлы `data/derived/h78/manual_*.txt`):",
               "", "| канал | проверено постов | разобрано верно | что видно |", "|---|---|---|---|"]
        for c, v in checks.items():
            md.append(f"| {CHANNELS.get(c, (c,))[0].replace('|', '/')} | {v['проверено']} | {v['верно']} | "
                      f"{v['комментарий']} |")
        md.append("")
    delay = (bt.drop_duplicates("post_id")["open_dt"]
             - (pd.to_datetime(bt.drop_duplicates("post_id")["post_dt"]) + MSK)).dt.total_seconds() / 60
    md += [f"Вход: медианная задержка {delay.median():.1f} минуты после поста, "
           f"{(delay <= 10).mean() * 100:.0f}% сделок открыты в пределах 10 минут; "
           f"{(delay > 1440).mean() * 100:.0f}% ждали следующей сессии дольше суток (посты в выходные и ночью).", ""]
    md += ["## Выбор правила выхода: первая половина истории идей", "",
           f"Граница половин — {cut:%d.%m.%Y}. Выбор по итогу без двух лучших сделок (как в плане). "
           f"«Идея» — выход по цели, стопу и сроку из поста; «срок» — цель и стоп не ставим, держим до конца срока. "
           f"Срок по умолчанию влияет только на идеи без своего срока ({n_no_term} из {n_ideas}).", "",
           "| вариант | " + " | ".join(COLS) + " |", "|" + "---|" * (len(COLS) + 1)]
    for name, m1, _ in lines:
        md.append(row(f"{name} — выбор", m1))
    md += ["", "Те же варианты на второй половине (проверка):", "",
           "| вариант | " + " | ".join(COLS) + " |", "|" + "---|" * (len(COLS) + 1)]
    for name, _, m2 in lines:
        md.append(row(f"{name} — проверка", m2))
    md += ["", f"Выбран вариант: **{mode}, срок по умолчанию {hz} дней**.", ""]
    md += ["## Итог выбранного варианта", "",
           "Рядом с каждой строкой — случайные входы: та же бумага, тот же срок, вход в случайную минуту "
           f"в пределах ±90 дней от идеи ({RANDOM_DRAWS} бросков на идею).", "", *table_head()]

    def rnd_row(name: str, mask_bt, mask_rnd) -> str:
        n = int(mask_bt.sum())
        mean = float(rnd[mask_rnd]["profit_pct"].mean()) if mask_rnd.any() else float("nan")
        return row(name, {"сделок": n, "итог": mean * n, "ожидание": mean})

    md.append(row("вся история идей", mstats(bt)))
    md.append(rnd_row("— случайные входы вместо них", bt["ticker"].notna(), rnd["ticker"].notna()))
    md.append(row("первая половина (выбор)", mstats(bt[bt["post_dt"] < cut])))
    md.append(rnd_row("— случайные входы, первая половина", bt["post_dt"] < cut, rnd["post_dt"] < cut))
    md.append(row("вторая половина (проверка)", mstats(bt[bt["post_dt"] >= cut])))
    md.append(rnd_row("— случайные входы, вторая половина", bt["post_dt"] >= cut, rnd["post_dt"] >= cut))
    md += ["", f"Повторы: «Инвестидеи / акции РФ» пересказывают сигналы Финама — {n_dup} из "
               f"{len(bt_all)} идей повторяют идею другого канала (та же бумага и та же цель). "
               f"Везде выше и ниже такие повторы убраны; в таблице по каналам они показаны отдельно.", ""]
    md += ["### По каналам (с повторами, чтобы видеть каждый канал отдельно)", "", *table_head()]
    for c in ch_order:
        g = bt_all[bt_all["channel"] == c]
        md.append(row(CHANNELS[c][0], mstats(g)))
        md.append(row(f"— {CHANNELS[c][0]}, проверка", mstats(g[g["post_dt"] >= cut])))
        rc = rnd_all[rnd_all["channel"] == c]["profit_pct"].mean() if (rnd_all["channel"] == c).any() else float("nan")
        md.append(row(f"— случайные входы вместо идей {CHANNELS[c][0]}",
                      {"сделок": len(g), "ожидание": rc, "итог": rc * len(g)}))
    lag = bt[bt["src_date"].notna()].drop_duplicates("post_id")
    if len(lag):
        days_lag = (pd.to_datetime(lag["post_dt"]) - pd.to_datetime(lag["src_date"])).dt.total_seconds() / 86400
        md += ["", f"Свежесть идей: там, где в посте указана дата самой идеи ({len(lag)} идей), пост выходит в "
                   f"среднем через {days_lag.mean():.1f} дня после того, как аналитик её опубликовал "
                   f"(медиана {days_lag.median():.1f}, максимум {days_lag.max():.1f}). Пересказ Финама в "
                   f"«Инвестидеях» приходит в среднем на день позже оригинала.", ""]
    # парное сравнение: идея против собственных случайных входов (та же бумага, тот же срок, ±90 дней)
    pair = bt.assign(rnd=bt["post_id"].map(rnd.groupby("post_id")["profit_pct"].mean())).dropna(subset=["rnd"])
    diff = pair["profit_pct"] - pair["rnd"]
    t_diff = float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))) if len(diff) > 1 else float("nan")
    md += ["", "### Идея против случайного входа — парно", "",
           f"Для каждой идеи считаем разницу «результат по идее минус средний результат {RANDOM_DRAWS} случайных "
           f"входов в ту же бумагу на тот же срок». Средняя разница — **{diff.mean():+.2f}% на сделку** "
           f"(t = {t_diff:.2f}, {len(diff)} идей); на второй половине "
           f"{diff[pair['post_dt'] >= cut].mean():+.2f}%. Положительная разница означала бы, что момент входа "
           f"из поста лучше случайного.", ""]
    groups = [("лонги", pair["side"] == 1), ("шорты", pair["side"] == -1)]
    groups += [(CHANNELS[c][0].replace("|", "/"), pair["channel"] == c) for c in ch_order if (pair["channel"] == c).any()]
    for name, m in groups:
        s = diff[m]
        if len(s) > 1:
            ts = float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s))))
            md.append(f"* {name}: {len(s)} идей, разница {s.mean():+.2f}% на сделку (t = {ts:.2f}).")
    md.append("")
    im = tr[(tr["mode"] == "идея") & (tr["horizon"] == hz) & tr["post_id"].isin(set(bt["post_id"]))]
    if len(im):
        share = im["exit_reason"].value_counts(normalize=True) * 100
        md += ["", "### Как заканчивались сделки", "",
               f"Если выходить строго по правилам идеи (цель, стоп, срок): цель достигнута в "
               f"{share.get('цель', 0):.0f}% случаев, стоп — в {share.get('стоп', 0):.0f}%, по сроку закрыто "
               f"{share.get('срок', 0):.0f}%. Итог такого выхода — {im['profit_pct'].sum():+.1f}% против "
               f"{bt['profit_pct'].sum():+.1f}% у выхода только по сроку: стопы каналов срабатывают чаще, "
               f"чем доходят цели.", ""]
    longs, shorts = bt[bt["side"] > 0], bt[bt["side"] < 0]
    md += [f"Лонгов {len(longs)} (ожидание {longs['profit_pct'].mean():+.2f}% на сделку), "
           f"шортов {len(shorts)} (ожидание {shorts['profit_pct'].mean():+.2f}%)."
           if len(shorts) else f"Почти все идеи — на рост: лонгов {len(longs)}, шортов нет.", ""]
    md += ["", "### По бумагам", "", *table_head()]
    for tk, n in bt["ticker"].value_counts().items():
        if n >= 10:
            md.append(row(f"{NAMES.get(tk, tk)} ({tk})", mstats(bt[bt["ticker"] == tk])))
    md += ["", "### С чем сравниваем", "", *table_head()]
    md.append(row("идеи каналов", mstats(bt)))
    md.append(row("случайные входы в те же бумаги", {"сделок": len(bt), "итог": rnd_total, "ожидание": rnd_mean}))
    md.append(row("S42, сделки с 2023 года", mstats(s42_23.assign(profit_pct=s42_23["profit_pct"]))))
    md += ["",
           f"«Купить и держать» те же {len(bh['по бумагам'])} бумаг равными долями с {start:%d.%m.%Y} по "
           f"{end:%d.%m.%Y}: **{bhc.iloc[-1]:+.1f}%** с дивидендами (среднее арифметическое по бумагам без "
           f"пересборки — {bh['итог']:+.1f}%), максимальная просадка {bh['просадка_отн']:.1f}% от пика.", "",
           f"Сравнение на одних деньгах (каждый день капитал делится поровну между открытыми позициями по идеям, "
           f"в остальное время лежит в деньгах): портфель по идеям **{pc.iloc[-1]:+.1f}%** при просадке "
           f"{pdd:.1f}% против {bhc.iloc[-1]:+.1f}% и {bh['просадка_отн']:.1f}% у «купить и держать». "
           + ("Просадка меньше, чем у «купить и держать», но это не заслуга выбора идей: случайные входы в те же "
              f"бумаги на те же сроки дают {rnd_mean:+.2f}% на сделку против {bt['profit_pct'].mean():+.2f}% "
              "у идей — портфель выигрывает только тем, что часть времени деньги вне рынка."
              if pc.iloc[-1] >= bhc.iloc[-1] else
              "То есть идеи не добавляют доходности — это та же рыночная экспозиция, только меньшая."), "",
           "Просадка в таблицах — как в журнале экспериментов: в процентных пунктах суммы результатов сделок, "
           "без реинвестирования. Позиции по идеям идут внахлёст (одновременно открыто несколько), поэтому такая "
           "просадка больше, чем у реального портфеля с фиксированной долей на сделку.", ""]
    md += ["## Графики", ""] + [f"![{p.stem}]({p.name})" for p in png] + [""]
    (OUT / "h78_follow_traders.md").write_text("\n".join(md), encoding="utf-8")
    log(f"отчёт: {OUT / 'h78_follow_traders.md'}, картинок {len(png)}")
    for k, v in {"вариант": f"{mode}/{hz}", "итог": bt["profit_pct"].sum(), "сделок": len(bt),
                 "случайные": rnd_total, "купить_и_держать": bh["итог"]}.items():
        log(f"  {k}: {v}")
    return 0


# ─────────────────────────────── 5. журнал экспериментов ───────────────────────────────
def journal(channels: list[str], mode: str, hz: int, exp: str = "S67") -> int:
    """Сделки выбранного варианта -> reports/walk_forward/h78_<бумага>__ideas_trades.csv для журнала (catalog.yaml).

    Пишем только путь сделки (gross_unit_pct с дивидендами); издержки журнал пересчитает сам по профилю биржи.
    """
    import pandas as pd

    tr = pd.read_parquet(DER / "trades.parquet")
    tr = tr[tr["channel"].isin(channels) & (tr["mode"] == mode) & (tr["horizon"] == hz)]
    wf = ROOT / "reports" / "walk_forward"
    runs = {}
    for tk, g in tr.groupby("ticker"):
        g = g.sort_values("open_dt")
        out = pd.DataFrame({
            "signal_dt": pd.to_datetime(g["post_dt"]) + MSK, "open_dt": g["open_dt"], "close_dt": g["close_dt"],
            "side": ["buy" if s > 0 else "sell" for s in g["side"]], "predicted_class": 2,
            "open_price": g["open_price"], "exit_price": g["exit_price"],
            "gross_pct": g["gross_pct"], "gross_unit_pct": g["gross_pct"], "size": 1.0,
            "commission_pct": COST_PCT, "swap_pct": 0.0, "rollovers": 0,
            "profit_pct": g["profit_pct"], "profit_points": g["exit_price"] - g["open_price"],
            "exit_reason": g["exit_reason"].map({"стоп": "stop_loss", "цель": "take_profit", "срок": "timeout"}),
            "atr_at_entry": float("nan"), "minutes_in_trade": g["minutes"],
            "год": pd.to_datetime(g["open_dt"]).dt.year,
        })
        name = f"h78_{tk.lower()}__ideas"
        out.to_csv(wf / f"{name}_trades.csv", index=False)
        runs[tk.lower()] = [name]
        log(f"{tk}: {len(out)} сделок -> {name}_trades.csv")
    (DER / "journal_sources.json").write_text(json.dumps({exp: runs}, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"источники для catalog.yaml: {DER / 'journal_sources.json'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["export", "ideas", "trades", "report"])
    ap.add_argument("--channels", nargs="*", default=list(CHANNELS))
    ap.add_argument("--from", dest="since", default=SINCE)
    ap.add_argument("--minutes", type=float, default=240, help="предел времени на выгрузку, минут")
    a = ap.parse_args(argv)
    if a.step == "export":
        return export(a.channels, a.since, a.minutes)
    if a.step == "ideas":
        return ideas(a.channels, a.since)
    if a.step == "trades":
        return trades(a.channels)
    if a.step == "report":
        return report(a.channels)
    raise SystemExit(f"шаг {a.step} ещё не написан")


if __name__ == "__main__":
    raise SystemExit(main())
