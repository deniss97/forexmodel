"""H100: откуда брать новости и экономический календарь (план подтверждён 24.11).

Проверка источников новостей по готовым случаям резких ходов H94 (1.5+ дневных ATR за 60 минут, 2023–2026):
у какого источника есть новость про бумагу или про рынок за 60 минут до конца хода, с какой задержкой и есть ли
история. Источники: телеграм-каналы MarketTwits и РБК (выбор автора в плане) через веб-версию канала t.me/s/<канал>
(вход аккаунтом не нужен, время поста — с точностью до секунды), GDELT (мировой архив с шагом 15 минут) и
экономический календарь (что доступно бесплатно).

    python scripts/h100_news.py cases       # случаи H94 2023–2026 + случайные окна для сравнения
    python scripts/h100_news.py tg markettwits rbc_news    # посты в окнах (докачивает, можно прерывать)
    python scripts/h100_news.py gdelt       # GDELT на 30 сильнейших случаях
    python scripts/h100_news.py calendar    # что доступно из календарей, сверка времени с ценой
    python scripts/h100_news.py match       # покрытие, задержка → таблицы
    python scripts/h100_news.py viz         # картинки
Память: минутки читаются потоком (chunksize), в памяти только часовые свечи и посты.
"""
from __future__ import annotations

import gzip
import html
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
NEWS = RAW / "news"
DER = ROOT / "data" / "derived" / "h100"
OUT = ROOT / "docs" / "results" / "h100"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"

CHANNELS = {"markettwits": "MarketTwits", "rbc_news": "РБК"}
SRC = {"SBER": RAW / "SBER_1m_15-26.csv", "GAZP": RAW / "GAZP_1m_15-26_upd.csv", "LKOH": RAW / "LKOH_1m_15-26.csv",
       "ROSN": RAW / "moex" / "ROSN_1m.csv", "MOEX": RAW / "MOEX_1m_15-26.csv",
       "GOLD": RAW / "moex" / "GOLD_1m_fut.csv", "SILV": RAW / "moex" / "SILV_1m_fut.csv"}
NAMES = {"SBER": "Сбербанк", "GAZP": "Газпром", "LKOH": "ЛУКОЙЛ", "ROSN": "Роснефть", "MOEX": "Мосбиржа",
         "GOLD": "золото (фьючерс)", "SILV": "серебро (фьючерс)"}
# слова про саму бумагу
TICKER_RE = {
    "SBER": r"сбер|sber",
    "GAZP": r"газпром(?!банк)|gazp",
    "LKOH": r"лукойл|lkoh",
    "ROSN": r"роснефт|rosn",
    "MOEX": r"мосбирж|московская биржа|moex",
    "GOLD": r"золот|gold|xau",
    "SILV": r"серебр|silver|xag",
}
# слова про рынок в целом (режим, а не бумага)
MARKET_RE = (r"индекс мосбирж|imoex|ммвб|ртс\b|рынок акц|российский рынок|рубл|цб рф|банк россии|ключев\w* ставк|"
             r"санкци|нефть|brent|urals|опек|opec|путин|кремл|переговор|украин|сво\b|мобилизац|доллар|фрс|fomc|"
             r"инфляц|минфин|дивиденд|налог|экспорт|пошлин|газ\b|lng|спг")
MSK = timedelta(hours=3)
WIN_BEFORE, WIN_AFTER = 150, 45          # минут до/после случая, которые качаем
SLEEP = 0.35


def log(*a) -> None:
    print(f"[{datetime.now():%H:%M:%S}]", *a, flush=True)


# ─────────────────────────────── 1. случаи H94 и случайные окна ───────────────────────────────
def _norm(d):
    """Часовые свечи: колонка времени называется time."""
    if "time" not in d.columns:
        d = d.reset_index()
        d = d.rename(columns={d.columns[0]: "time"})
    return d


def hourly(tk: str):
    """Часовые свечи бумаги (кеш). Минутки читаются потоком — в памяти только часы."""
    import pandas as pd
    (DER / "hourly").mkdir(parents=True, exist_ok=True)
    cache = DER / "hourly" / f"{tk}.parquet"
    shared = ROOT / "data" / "derived" / "hourly" / f"{tk}.parquet"
    if cache.exists():
        return _norm(pd.read_parquet(cache))
    if shared.exists():
        d = _norm(pd.read_parquet(shared))
        d.to_parquet(cache, index=False)
        return d
    import csv
    bars: dict[str, list] = {}                               # час → [open, high, low, close, volume]
    with SRC[tk].open(encoding="utf-8", newline="") as f:     # строками, без pandas: памяти почти не нужно
        rd = csv.DictReader(f)
        tcol = "begin" if "begin" in (rd.fieldnames or []) else "time"
        for row in rd:
            h = row[tcol][:13]                               # 'YYYY-MM-DD HH'
            o, hi, lo, c = (float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"]))
            v = float(row["volume"] or 0)
            b = bars.get(h)
            if b is None:
                bars[h] = [o, hi, lo, c, v]
            else:
                b[1] = max(b[1], hi)
                b[2] = min(b[2], lo)
                b[3] = c
                b[4] += v
    d = pd.DataFrame([{"time": f"{h}:00:00", "open": b[0], "high": b[1], "low": b[2], "close": b[3], "volume": b[4]}
                      for h, b in sorted(bars.items())])
    d["time"] = pd.to_datetime(d["time"])
    d.to_parquet(cache, index=False)
    return d


def cmd_cases() -> None:
    import pandas as pd
    DER.mkdir(parents=True, exist_ok=True)
    ev = pd.read_parquet(ROOT / "data" / "derived" / "h94_cases.parquet",
                         columns=["tk", "w", "kind", "k", "dir", "t", "year", "hour", "move_pct", "atr_d_pct",
                                  "opening", "vol_ratio", "h1", "eod", "news"])
    c = ev[(ev["kind"] == "день") & (ev["w"] == 60) & (ev["k"] == 1.5) & (ev["year"] >= 2023)].copy()
    c = c.sort_values("t").reset_index(drop=True)
    c["case_id"] = [f"c{i:03d}" for i in range(len(c))]
    c.to_csv(DER / "cases.csv", index=False)
    log("случаев H94 (1.5 дневных ATR за 60 мин, 2023+):", len(c), "по бумагам:", dict(c["tk"].value_counts()))

    # случайные окна для сравнения: та же бумага, тот же год и час суток, другой день (не ближе 2 дней к любому случаю)
    rng = random.Random(100)
    rows = []
    for tk, g in c.groupby("tk"):
        h = hourly(tk)
        h = h[(h["time"] >= "2023-01-01")]
        bad = set()
        for t in g["t"]:
            for sh in (-1, 0, 1):
                bad.add((t + pd.Timedelta(days=sh)).date())
        pool = h[~h["time"].dt.date.isin(bad)]
        for _, r in g.iterrows():
            same = pool[(pool["time"].dt.year == r["year"]) & (pool["time"].dt.hour == r["hour"])]
            if same.empty:
                same = pool[pool["time"].dt.year == r["year"]]
            if same.empty:
                continue
            pick = same.iloc[rng.randrange(len(same))]["time"]
            rows.append({"case_id": r["case_id"], "tk": tk, "t": pick + pd.Timedelta(minutes=rng.randrange(60)),
                         "year": r["year"], "hour": r["hour"]})
    ctrl = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
    ctrl.to_csv(DER / "controls.csv", index=False)
    log("случайных окон:", len(ctrl))


# ─────────────────────────────── 2. телеграм-каналы через веб-версию ───────────────────────────────
def get(url: str, tries: int = 4) -> str:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "ru,en"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", "replace")
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            if i == tries - 1:
                log("  не открылось:", url, e)
                return ""
            time.sleep(2 + 3 * i)
    return ""


TAG = re.compile(r"<[^>]+>")
WRAP = re.compile(r'<div class="tgme_widget_message[^"]*js-widget_message"')


def parse_page(h: str, channel: str) -> list[dict]:
    """Посты со страницы t.me/s/<канал>: id, время (UTC), текст."""
    out = []
    for part in WRAP.split(h)[1:]:
        m_id = re.search(rf'data-post="{channel}/(\d+)"', part)
        m_t = re.search(r'<time datetime="([^"]+)"', part)
        if not m_id or not m_t:
            continue
        txt = ""
        m_txt = re.search(r'<div class="tgme_widget_message_text[^"]*"[^>]*>', part)
        if m_txt:
            tail = part[m_txt.end():]
            cut = min([p for p in (tail.find('tgme_widget_message_footer'), tail.find('tgme_widget_message_info'),
                                   tail.find('js-message_reply'), tail.find("<div")) if p > 0] or [len(tail)])
            txt = tail[:cut]
            txt = re.sub(r"<br\s*/?>", " \n", txt)
            txt = html.unescape(TAG.sub(" ", txt))
            txt = re.sub(r"[ \t]+", " ", txt).strip()
        out.append({"id": int(m_id.group(1)), "dt": m_t.group(1)[:19], "text": txt[:1500]})
    return sorted(out, key=lambda p: p["id"])


class Channel:
    """Посты канала: хранилище (jsonl) + докачка окон по времени."""

    def __init__(self, name: str):
        self.name = name
        NEWS.mkdir(parents=True, exist_ok=True)
        self.store = NEWS / f"tg_{name}.jsonl"
        self.state_f = NEWS / f"tg_{name}_windows.json"
        self.posts: dict[int, dict] = {}
        if self.store.exists():
            with self.store.open(encoding="utf-8") as f:
                for line in f:
                    try:
                        p = json.loads(line)
                    except ValueError:
                        continue
                    self.posts[p["id"]] = p
        self.done = set(json.loads(self.state_f.read_text()) if self.state_f.exists() else [])
        self.index = sorted((p["id"], dt(p["dt"])) for p in self.posts.values())
        self.new = 0
        self.req = 0

    # --- служебное
    def save(self, posts: list[dict]) -> None:
        fresh = [p for p in posts if p["id"] not in self.posts]
        if fresh:
            with self.store.open("a", encoding="utf-8") as f:
                for p in fresh:
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")
            self.new += len(fresh)
        for p in posts:
            self.posts[p["id"]] = p
        if posts:
            self.index = sorted((p["id"], dt(p["dt"])) for p in self.posts.values())

    def page(self, param: str, anchor: int) -> list[dict]:
        self.req += 1
        h = get(f"https://t.me/s/{self.name}?{param}={anchor}")
        time.sleep(SLEEP)
        posts = parse_page(h, self.name) if h else []
        self.save(posts)
        return posts

    def estimate_id(self, target: datetime) -> int:
        """Номер поста около времени target — по известным парам (номер, время)."""
        ix = self.index
        if not ix:
            return 0
        if target <= ix[0][1]:
            lo, hi = ix[0], ix[min(len(ix) - 1, 50)]
        elif target >= ix[-1][1]:
            lo, hi = ix[max(0, len(ix) - 51)], ix[-1]
        else:
            k = 0
            for i in range(len(ix) - 1):
                if ix[i][1] <= target <= ix[i + 1][1]:
                    k = i
                    break
            lo, hi = ix[k], ix[k + 1]
        if hi[1] == lo[1]:
            return lo[0]
        rate = (hi[0] - lo[0]) / max(1.0, (hi[1] - lo[1]).total_seconds())      # постов в секунду
        rate = min(max(rate, 1 / 3600), 1 / 20)                                  # 1 пост в час … 1 в 20 секунд
        return max(1, int(lo[0] + rate * (target - lo[1]).total_seconds()))

    def covers(self, t0: datetime, t1: datetime) -> bool:
        """Есть ли уже посты по обе стороны окна (значит окно скачано)."""
        before = [i for i, t in self.index if t <= t0]
        after = [i for i, t in self.index if t >= t1]
        return bool(before and after and min(after) - max(before) <= 40)

    def fetch_window(self, t0: datetime, t1: datetime, key: str = "") -> None:
        if key and key in self.done:
            return
        if self.covers(t0, t1):
            if key:
                self.done.add(key)
            return
        anchor = None
        for _ in range(10):                                   # найти страницу, которая кончается до начала окна
            g = self.estimate_id(t0)
            posts = self.page("before", g + 1)
            if not posts:
                anchor = max(1, g - 20)
                break
            first, last = dt(posts[0]["dt"]), dt(posts[-1]["dt"])
            if last <= t0:
                anchor = posts[-1]["id"]
                break
            if first <= t0 <= last:
                anchor = max([p["id"] for p in posts if dt(p["dt"]) <= t0] or [posts[0]["id"] - 1])
                break
            if first > t1 and (first - t1).total_seconds() < 1800:
                anchor = posts[0]["id"] - 1                    # уже рядом, дальше шагнём вперёд
                break
        if anchor is None:
            anchor = max(1, self.estimate_id(t0) - 20)
        for _ in range(14):                                    # шаг вперёд до конца окна
            posts = self.page("after", anchor)
            if not posts:
                break
            anchor = posts[-1]["id"]
            if dt(posts[-1]["dt"]) >= t1:
                break
        if key:
            self.done.add(key)
            self.state_f.write_text(json.dumps(sorted(self.done)), encoding="utf-8")


def dt(s: str) -> datetime:
    return datetime.fromisoformat(s[:19].replace("Z", ""))


def cmd_tg(args: list[str]) -> None:
    import pandas as pd
    chans = [a for a in args if a in CHANNELS] or list(CHANNELS)
    cases = pd.read_csv(DER / "cases.csv", parse_dates=["t"])
    ctrl = pd.read_csv(DER / "controls.csv", parse_dates=["t"])
    windows = ([("case", r["case_id"], r["t"]) for _, r in cases.iterrows()]
               + [("ctrl", r["case_id"], r["t"]) for _, r in ctrl.iterrows()])
    windows.sort(key=lambda w: w[2], reverse=True)
    for name in chans:
        ch = Channel(name)
        log(name, ": в хранилище", len(ch.posts), "постов, окон скачано", len(ch.done), "из", len(windows))
        if not ch.index:
            ch.page("before", 10 ** 9)                        # первая страница — чтобы знать последний номер
        t_start = time.time()
        for n, (kind, cid, t_msk) in enumerate(windows, 1):
            key = f"{kind}:{cid}"
            t_end = t_msk.to_pydatetime() - MSK + timedelta(minutes=WIN_AFTER)
            t_beg = t_msk.to_pydatetime() - MSK - timedelta(minutes=WIN_BEFORE)
            ch.fetch_window(t_beg, t_end, key)
            if n % 25 == 0:
                log(f"  {name}: окон {n}/{len(windows)}, запросов {ch.req}, новых постов {ch.new}, "
                    f"{(time.time() - t_start) / 60:.1f} мин")
        ch.state_f.write_text(json.dumps(sorted(ch.done)), encoding="utf-8")
        log(name, ": готово, постов", len(ch.posts), "новых", ch.new, "запросов", ch.req)




# ─────────────────────────────── 3. совпадение новостей со случаями ───────────────────────────────
def clean(t: str) -> str:
    """Обрезки разметки, если в тексте остался кусок тега."""
    i = t.find("<div")
    return (t[:i] if i > 0 else t).strip()


def plain(txt: str) -> str:
    """Текст поста для подписи на картинке: без эмодзи и лишних пробелов (в шрифте графиков эмодзи нет)."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s#№%$.,:;()\-+=/«»\"'!?]", "", txt)).strip()


def about(tk: str, txt: str) -> bool:
    """Пост про саму бумагу. Для акций Мосбиржи «индекс Мосбиржи» не считается — это про рынок, а не про бумагу."""
    if tk == "MOEX":
        txt = re.sub(r"индекс\w*\s+мосбирж\w*", " ", txt)
    return bool(re.search(TICKER_RE[tk], txt))


def load_posts(name: str) -> list[tuple[int, datetime, str]]:
    """Посты канала: (номер, время UTC, текст в нижнем регистре)."""
    f = NEWS / f"tg_{name}.jsonl"
    out = []
    if not f.exists():
        return out
    seen = set()
    with f.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                p = json.loads(line)
            except ValueError:
                continue
            if p["id"] in seen:
                continue
            seen.add(p["id"])
            out.append((p["id"], dt(p["dt"]), clean(p.get("text") or "").lower()))
    out.sort(key=lambda p: p[1])
    return out


def window_posts(posts, t0: datetime, t1: datetime) -> list[tuple[int, datetime, str]]:
    import bisect
    times = [p[1] for p in posts]
    i, j = bisect.bisect_left(times, t0), bisect.bisect_right(times, t1)
    return posts[i:j]


def cmd_match() -> None:
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    cases = pd.read_csv(DER / "cases.csv", parse_dates=["t"])
    ctrl = pd.read_csv(DER / "controls.csv", parse_dates=["t"])
    store = {name: load_posts(name) for name in CHANNELS}
    for name, posts in store.items():
        if posts:
            log(f"{CHANNELS[name]}: {len(posts)} постов, {posts[0][1]:%Y-%m-%d} … {posts[-1][1]:%Y-%m-%d}")
    rows = []
    for kind, tab in (("случай", cases), ("случайное окно", ctrl)):
        for _, r in tab.iterrows():
            t = r["t"].to_pydatetime() - MSK                 # конец хода, UTC
            beg = t - timedelta(minutes=60)                  # начало хода
            for name, posts in store.items():
                if not posts:
                    continue
                w = window_posts(posts, t - timedelta(minutes=WIN_BEFORE), t + timedelta(minutes=WIN_AFTER))
                tick = [p for p in w if about(r["tk"], p[2])]
                mkt = [p for p in w if re.search(MARKET_RE, p[2])]
                in_move = [p for p in tick if beg <= p[1] <= t]
                before = [p for p in tick if beg - timedelta(minutes=60) <= p[1] <= beg]
                after = [p for p in tick if t < p[1] <= t + timedelta(minutes=WIN_AFTER)]
                first = min([p[1] for p in tick if beg - timedelta(minutes=60) <= p[1] <= t + timedelta(minutes=45)],
                            default=None)
                rows.append({
                    "kind": kind, "case_id": r["case_id"], "tk": r["tk"], "t": r["t"], "year": r["year"],
                    "source": CHANNELS[name],
                    "dir": r.get("dir", 0), "move_pct": r.get("move_pct", float("nan")),
                    "posts_all": len(window_posts(posts, beg, t)),
                    "posts_tk_2h": len(tick),
                    "about_in_move": int(bool(in_move)),      # пост про бумагу в час хода
                    "about_before": int(bool(before)),        # пост про бумагу не позже начала хода
                    "about_after": int(bool(after)),          # только после хода
                    "market_in_move": int(bool(mkt and [p for p in mkt if beg <= p[1] <= t])),
                    "lead_min": (first - t).total_seconds() / 60 if first else float("nan"),
                })
    m = pd.DataFrame(rows)
    m.to_csv(DER / "match.csv", index=False)

    piv = []
    for (src, kind), g in m.groupby(["source", "kind"]):
        piv.append({"источник": src, "окна": kind, "n": len(g),
                    "про бумагу в час хода %": round(100 * g["about_in_move"].mean(), 1),
                    "про бумагу не позже начала %": round(100 * g["about_before"].mean(), 1),
                    "про рынок в час хода %": round(100 * g["market_in_move"].mean(), 1),
                    "постов в час хода, медиана": g["posts_all"].median()})
    cov = pd.DataFrame(piv).sort_values(["источник", "окна"])
    cov.to_csv(OUT / "coverage.csv", index=False)
    log("\n" + cov.to_string(index=False))

    # любой из двух каналов
    any_rows = []
    for (kind, cid), g in m.groupby(["kind", "case_id"]):
        any_rows.append({"kind": kind, "case_id": cid, "tk": g["tk"].iloc[0], "year": g["year"].iloc[0],
                         "about_in_move": g["about_in_move"].max(), "about_before": g["about_before"].max(),
                         "market_in_move": g["market_in_move"].max(), "posts_all": g["posts_all"].sum(),
                         "lead_min": g["lead_min"].min()})
    a = pd.DataFrame(any_rows)
    a.to_csv(DER / "match_any.csv", index=False)
    log("\nлюбой из каналов:\n" + a.groupby("kind")[["about_in_move", "about_before", "market_in_move"]]
        .mean().mul(100).round(1).to_string())
    by_year = a[a["kind"] == "случай"].groupby("year")[["about_in_move", "about_before", "market_in_move"]].agg(["mean", "size"])
    log("\nпо годам (случаи):\n" + by_year.to_string())
    by_tk = a[a["kind"] == "случай"].groupby("tk")[["about_in_move", "about_before"]].agg(["mean", "size"])
    log("\nпо бумагам (случаи):\n" + by_tk.to_string())
    by_year.to_csv(OUT / "coverage_by_year.csv")
    by_tk.to_csv(OUT / "coverage_by_ticker.csv")


# ─────────────────────────────── 4. GDELT ───────────────────────────────
GDELT_RE = {"SBER": "sberbank", "GAZP": "gazprom", "LKOH": "lukoil", "ROSN": "rosneft", "MOEX": "moscow exchange",
            "GOLD": "gold price", "SILV": "silver price"}


def cmd_gdelt(n: int = 30) -> None:
    import subprocess
    import pandas as pd
    cases = pd.read_csv(DER / "cases.csv", parse_dates=["t"])
    c = cases[cases["tk"].isin(["SBER", "GAZP", "LKOH", "ROSN", "MOEX"])].copy()
    c["abs_k"] = c["move_pct"].abs()
    c = c.sort_values("abs_k", ascending=False).head(n)
    tmp = Path("/tmp/claude-1000/h100_gdelt.zip")
    rows = []
    for _, r in c.iterrows():
        t = r["t"].to_pydatetime() - MSK
        hit, hit_t, files = 0, None, 0
        slot = (t - timedelta(minutes=60)).replace(second=0, microsecond=0)
        slot -= timedelta(minutes=slot.minute % 15)
        while slot <= t:
            stamp = slot.strftime("%Y%m%d%H%M%S")
            url = f"http://data.gdeltproject.org/gdeltv2/{stamp}.gkg.csv.zip"
            cmd = (f"curl -sL -m 90 '{url}' -o {tmp} && unzip -p {tmp} 2>/dev/null | "
                   f"grep -i -c '{GDELT_RE[r['tk']]}' || true")
            out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout.strip()
            k = int(out.split()[-1]) if out and out.split()[-1].isdigit() else 0
            files += 1
            if k and hit_t is None:
                hit_t = slot
            hit += k
            slot += timedelta(minutes=15)
        rows.append({"case_id": r["case_id"], "tk": r["tk"], "t": r["t"], "move_pct": r["move_pct"],
                     "files": files, "mentions": hit,
                     "lead_min": (hit_t - t).total_seconds() / 60 if hit_t else float("nan")})
        log("  gdelt", r["case_id"], r["tk"], f"{r['t']:%Y-%m-%d %H:%M}", "упоминаний", hit)
        tmp.unlink(missing_ok=True)
    g = pd.DataFrame(rows)
    g.to_csv(OUT / "gdelt.csv", index=False)
    log("\n" + g.to_string(index=False))
    log(f"\nGDELT: случаев {len(g)}, с упоминанием бумаги в час хода {(g['mentions'] > 0).mean() * 100:.0f}%")


# ─────────────────────────────── 5. календарь ───────────────────────────────
CAL_SOURCES = [
    ("ForexFactory (неделя, JSON)", "https://nfs.faireconomy.media/ff_calendar_thisweek.json"),
    ("ForexFactory (прошлая неделя)", "https://nfs.faireconomy.media/ff_calendar_lastweek.json"),
    ("ForexFactory (месяц)", "https://nfs.faireconomy.media/ff_calendar_thismonth.json"),
    ("ForexFactory (сайт, история)", "https://www.forexfactory.com/calendar?week=jun10.2024"),
    ("investing.com (история)", "https://ru.investing.com/economic-calendar/"),
    ("FRED (значения показателя)", "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL"),
    ("ALFRED (даты выхода)", "https://alfred.stlouisfed.org/release/downloaddates?rid=10"),
    ("ЦБ РФ (пресс-релизы)", "https://www.cbr.ru/press/"),
    ("Росстат", "https://rosstat.gov.ru/"),
    ("MOEX ISS (торговый календарь)", "https://iss.moex.com/iss/index.json"),
    ("EIA (нефть, недельный отчёт)", "https://ir.eia.gov/wpsr/overview.pdf"),
    ("GDELT (архив, 15 минут)", "http://data.gdeltproject.org/gdeltv2/20240613103000.gkg.csv.zip"),
    ("t.me/s/markettwits (история канала)", "https://t.me/s/markettwits"),
    ("t.me/s/rbc_news (история канала)", "https://t.me/s/rbc_news"),
]


def cmd_calendar() -> None:
    import subprocess
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for title, url in CAL_SOURCES:
        best = ("000", 0, "")
        for flag, note in (("-sL", ""), ("-sLk", "без проверки сертификата")):
            for _ in range(3):                                # связь бывает капризной: несколько попыток
                out = subprocess.run(["bash", "-c", f"curl {flag} -m 25 -A '{UA}' -o /dev/null "
                                                    f"-w '%{{http_code}} %{{size_download}}' '{url}'"],
                                     capture_output=True, text=True).stdout.split()
                code, size = (out + ["000", "0"])[:2]
                if int(size or 0) > best[1]:
                    best = (code, int(size or 0), note)
                if code == "200":
                    break
            if best[0] == "200":
                break
            time.sleep(1)
        rows.append({"источник": title, "адрес": url, "код ответа": best[0], "байт": best[1],
                     "открывается": "да" if best[0] == "200" and best[1] > 500 else "нет", "примечание": best[2]})
        log(f"  {title}: {best[0]} {best[1]} {best[2]}")
    cal = pd.DataFrame(rows)
    cal.to_csv(OUT / "calendar_sources.csv", index=False)

    # что внутри у того, что открывается: поля ForexFactory
    ff = subprocess.run(["bash", "-c", f"curl -sL -m 25 -A '{UA}' 'https://nfs.faireconomy.media/ff_calendar_thisweek.json'"],
                        capture_output=True, text=True).stdout
    try:
        js = json.loads(ff)
        log("ForexFactory: событий на неделю", len(js), "поля:", sorted(js[0]))
        with_f = sum(1 for e in js if str(e.get("forecast") or "").strip())
        log("  с прогнозом:", with_f, "из", len(js))
        (DER / "ff_week.json").write_text(json.dumps(js[:50], ensure_ascii=False, indent=1), encoding="utf-8")
    except (ValueError, IndexError, KeyError) as e:
        log("ForexFactory: не разобрался", e)

    # сверка времени события с реакцией цены: решения ЦБ 2023–2026 (то, что у нас уже есть)
    mt = pd.read_csv(ROOT / "data" / "calendar" / "cbr_key_rate_meetings.csv", comment="#")
    col = [c for c in mt.columns if "date" in c.lower() or "дата" in c.lower()][0]
    log("время пресс-релиза ЦБ в наших данных:", sorted(mt["time_msk"].dropna().unique())[:5])
    mt[col] = pd.to_datetime(mt[col])
    days = set(mt[mt[col] >= "2023-01-01"][col].dt.date)
    log("решений ЦБ 2023+:", len(days))
    h = hourly("SBER")
    h = h[h["time"] >= "2023-01-01"].copy()
    h["day"] = h["time"].dt.date
    h["hour"] = h["time"].dt.hour
    h["amp"] = (h["high"] - h["low"]) / h["close"] * 100
    ev = h[h["day"].isin(days)]
    rows = []
    for hr in range(10, 20):
        a = ev[ev["hour"] == hr]["amp"]
        b = h[(h["hour"] == hr) & (~h["day"].isin(days))]["amp"]
        rows.append({"час МСК": hr, "дни решения ЦБ, размах %": round(a.mean(), 3), "n": len(a),
                     "обычные дни, размах %": round(b.mean(), 3), "во сколько раз": round(a.mean() / b.mean(), 2) if len(b) else None})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "cbr_hours.csv", index=False)
    log("\nSBER, размах часа в дни решения ЦБ (решение в 13:30 МСК):\n" + r.to_string(index=False))

    # календарь из архива каналов: посты, где есть и факт, и прогноз
    macro = re.compile(r"инфляц|cpi|ппи|ставк|nfp|занятост|безработиц|gdp|впп|ввп|запас\w* нефт|eia|pmi|"
                       r"промышленн\w* производств|розничн\w* продаж|торгов\w* баланс")
    fcast = re.compile(r"прогноз|ожидал|ожидан|консенсус|против\s+\d|vs\s+\d|оценк")
    ex = []
    for name in CHANNELS:
        posts = load_posts(name)
        if not posts:
            continue
        mac = [p for p in posts if macro.search(p[2])]
        both = [p for p in mac if fcast.search(p[2])]
        log(f"{CHANNELS[name]}: постов {len(posts)}, про макро {len(mac)} ({100 * len(mac) / len(posts):.1f}%), "
            f"из них с прогнозом и фактом {len(both)} ({100 * len(both) / max(1, len(mac)):.0f}% макро-постов)")
        for p in both[:6]:
            ex.append({"источник": CHANNELS[name], "время UTC": p[1].isoformat(), "текст": p[2][:300]})
    if ex:
        pd.DataFrame(ex).to_csv(OUT / "calendar_from_channels.csv", index=False)
        log("примеры постов с прогнозом и фактом → calendar_from_channels.csv")


# ─────────────────────────────── 6. картинки ───────────────────────────────
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2 = "#2a78d6", "#eb6834"
UPC, DNC = "#1d7a55", "#b4462a"


def style(ax, title: str = "", xl: str = "", yl: str = "") -> None:
    ax.set_facecolor(SURF)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=8)
    if title:
        ax.set_title(title, fontsize=10, color=INK)
    if xl:
        ax.set_xlabel(xl, fontsize=8.5, color=INK2)
    if yl:
        ax.set_ylabel(yl, fontsize=8.5, color=INK2)


def minutes(tk: str, days: set):
    """Минутки бумаги только за нужные дни — построчно, без лишней памяти."""
    import csv
    import pandas as pd
    keep = {str(d) for d in days}
    rows = []
    with SRC[tk].open(encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        tcol = "begin" if "begin" in (rd.fieldnames or []) else "time"
        for row in rd:
            if row[tcol][:10] in keep:
                rows.append({"time": row[tcol], "open": float(row["open"]), "high": float(row["high"]),
                             "low": float(row["low"]), "close": float(row["close"]), "volume": float(row["volume"] or 0)})
    d = pd.DataFrame(rows)
    if len(d):
        d["time"] = pd.to_datetime(d["time"])
    return d


def cmd_viz() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(DER / "match.csv", parse_dates=["t"])
    a = pd.read_csv(DER / "match_any.csv")

    # ── 1. покрытие: источники и годы
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), facecolor=SURF)
    srcs = list(CHANNELS.values())
    ax = axes[0]
    x = np.arange(len(srcs) + 1)
    for i, (kind, col) in enumerate((("случай", C2), ("случайное окно", C1))):
        vals = [100 * m[(m["source"] == s) & (m["kind"] == kind)]["about_in_move"].mean() for s in srcs]
        vals.append(100 * a[a["kind"] == kind]["about_in_move"].mean())
        ax.bar(x + (i - 0.5) * 0.38, vals, width=0.36, color=col,
               label="резкий ход" if kind == "случай" else "случайный час")
        for xx, v in zip(x + (i - 0.5) * 0.38, vals):
            ax.text(xx, v + 1, f"{v:.0f}", ha="center", fontsize=8, color=INK2)
    ax.axhline(50, color=INK, lw=0.9, ls="--")
    ax.text(len(srcs) + 0.4, 51.5, "критерий 50%", fontsize=8, color=INK, ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels(srcs + ["любой\nиз двух"], fontsize=9)
    style(ax, "Есть пост про саму бумагу в час хода", yl="% случаев")
    ax.set_ylim(0, 62)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[1]
    for i, (lbl, col, key) in enumerate((("про бумагу", C2, "about_in_move"), ("про рынок", C1, "market_in_move"))):
        vals = [100 * a[(a["kind"] == k)][key].mean() for k in ("случай", "случайное окно")]
        ax.bar(np.arange(2) + (i - 0.5) * 0.38, vals, width=0.36, color=col, label=lbl)
        for xx, v in zip(np.arange(2) + (i - 0.5) * 0.38, vals):
            ax.text(xx, v + 1, f"{v:.0f}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["резкий ход", "случайный час"], fontsize=9)
    style(ax, "Любой из двух каналов: бумага и рынок", yl="% окон")
    ax.set_ylim(0, 115)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[2]
    years = sorted(a["year"].dropna().unique())
    for i, (kind, col, lbl) in enumerate((("случай", C2, "резкий ход"), ("случайное окно", C1, "случайный час"))):
        vals, ns = [], []
        for y in years:
            g = a[(a["kind"] == kind) & (a["year"] == y)]
            vals.append(100 * g["about_in_move"].mean())
            ns.append(len(g))
        ax.bar(np.arange(len(years)) + (i - 0.5) * 0.38, vals, width=0.36, color=col, label=lbl)
        if i == 0:
            for xx, v, n in zip(np.arange(len(years)) - 0.19, vals, ns):
                ax.text(xx, v + 1, f"{v:.0f}\nn={n}", ha="center", fontsize=7.5, color=INK2)
    ax.axhline(50, color=INK, lw=0.9, ls="--")
    ax.set_xticks(np.arange(len(years)))
    ax.set_xticklabels([int(y) for y in years], fontsize=9)
    style(ax, "По годам: пост про бумагу в час хода", yl="% случаев")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_ylim(0, 62)
    cov = 100 * a[a["kind"] == "случай"]["about_in_move"].mean()
    fig.suptitle(f"H100: у резких ходов 2023–2026 новость в телеграм-каналах есть в {cov:.0f}% случаев "
                 f"(в случайный час — {100 * a[a['kind'] == 'случайное окно']['about_in_move'].mean():.0f}%)",
                 fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "coverage.png", dpi=110, facecolor=SURF, bbox_inches="tight")
    plt.close(fig)

    # ── 2. задержка новости
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), facecolor=SURF)
    ax = axes[0]
    d = a[(a["kind"] == "случай")]["lead_min"].dropna()
    bins = np.arange(-120, 60, 10)
    ax.hist(d, bins=bins, color=C1, edgecolor=SURF)
    ax.axvline(-60, color=INK, lw=1.2)
    ax.text(-59, ax.get_ylim()[1] * 0.92, "начало хода", fontsize=8, color=INK)
    ax.axvline(0, color=C2, lw=1.2)
    ax.text(1, ax.get_ylim()[1] * 0.92, "конец хода", fontsize=8, color=C2)
    style(ax, "Когда вышел первый пост про бумагу", xl="минут до конца хода (−60 — начало хода)", yl="случаев")
    ax = axes[1]
    g = a[a["kind"] == "случай"]
    parts = [("поста нет", g["lead_min"].isna().mean(), GRID),
             ("только после хода", (g["lead_min"] > 0).mean(), INK2),
             ("внутри часа хода", ((g["lead_min"] > -60) & (g["lead_min"] <= 0)).mean(), C2),
             ("не позже начала хода", (g["lead_min"] <= -60).mean(), C1)]
    ax.barh([p[0] for p in parts], [100 * p[1] for p in parts], color=[p[2] for p in parts])
    for i, p in enumerate(parts):
        ax.text(100 * p[1] + 0.7, i, f"{100 * p[1]:.0f}%", va="center", fontsize=8.5, color=INK2)
    style(ax, "Успела ли новость к ходу", xl="% случаев")
    ax.grid(axis="y", lw=0)
    fig.suptitle("H100: новость чаще всего появляется уже внутри хода или после него", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "delay.png", dpi=110, facecolor=SURF, bbox_inches="tight")
    plt.close(fig)

    # ── 3. примеры: свечи + отметки постов
    store = {name: load_posts(name) for name in CHANNELS}
    cases = pd.read_csv(DER / "cases.csv", parse_dates=["t"])
    any_ = pd.read_csv(DER / "match_any.csv")
    with_news = set(any_[(any_["kind"] == "случай") & (any_["lead_min"].notna())]["case_id"])
    pick = cases[cases["opening"] == False].assign(ak=cases["move_pct"].abs()).sort_values("ak", ascending=False)
    a = pick[pick["case_id"].isin(with_news)].drop_duplicates("tk").head(4)      # 4 хода с новостью
    b_ = pick[~pick["case_id"].isin(with_news)].drop_duplicates("tk").head(4)    # 4 хода без новости
    pick = pd.concat([a, b_]).sort_values("t")
    days = {}
    for _, r in pick.iterrows():
        days.setdefault(r["tk"], set()).add(r["t"].date())
    mins = {tk: minutes(tk, ds) for tk, ds in days.items()}
    fig = plt.figure(figsize=(17, 11.5), facecolor=SURF)
    gs = fig.add_gridspec(4, 2, hspace=0.95, wspace=0.14)
    for n, (_, r) in enumerate(pick.iterrows()):
        t = r["t"].to_pydatetime()
        d = mins[r["tk"]]
        d = d[d["time"].dt.date == t.date()]
        if not len(d):
            continue
        d = d.set_index("time")
        lo_t, hi_t = t - timedelta(minutes=150), t + timedelta(minutes=180)
        b = d.resample("5min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        b = b[(b.index >= lo_t) & (b.index <= hi_t)]
        ax = fig.add_subplot(gs[n // 2, n % 2])
        xs = np.arange(len(b))
        up = b["close"] >= b["open"]
        col = np.where(up, UPC, DNC)
        ax.vlines(xs, b["low"], b["high"], color=col, lw=0.8)
        ax.bar(xs, (b["close"] - b["open"]).abs().clip(lower=1e-9), bottom=np.minimum(b["open"], b["close"]),
               color=col, width=0.7)
        i_ev = b.index.searchsorted(pd.Timestamp(t).floor("5min"))
        i_0 = b.index.searchsorted(pd.Timestamp(t - timedelta(minutes=60)).floor("5min"))
        ax.axvspan(i_0 - 0.5, i_ev + 0.5, color=C2, alpha=0.12)
        ax.axvline(i_ev, color=INK, lw=0.9)
        # посты про бумагу в этот день
        said = []
        for name, posts in store.items():
            for pid, pt, txt in posts:
                pm = pt + MSK
                if pm.date() != t.date() or not about(r["tk"], txt):
                    continue
                if not (t - timedelta(minutes=150) <= pm <= t + timedelta(minutes=45)):
                    continue
                i_p = b.index.searchsorted(pd.Timestamp(pm).floor("5min"))
                ax.axvline(min(i_p, len(b) - 1), color=C1, lw=1.1, ls="--")
                said.append((pm, CHANNELS[name], txt))
        said.sort()
        ticks = np.arange(0, len(b), max(1, len(b) // 6))
        ax.set_xticks(ticks)
        ax.set_xticklabels([b.index[i].strftime("%H:%M") for i in ticks], fontsize=7.5)
        what = "падение" if r["dir"] < 0 else "взлёт"
        note = "новостей про бумагу нет" if not said else (
            f"{said[0][0]:%H:%M} {said[0][1]}: {plain(said[0][2])[:78]}"
            + (f" (+ ещё {len(said) - 1} поста)" if len(said) > 1 else ""))
        style(ax, f"{NAMES[r['tk']]} {t:%d.%m.%Y %H:%M} · {what} {r['move_pct']:+.1f}% за час\n{note}")
        ax.title.set_fontsize(8.2)
    fig.suptitle("H100: резкие ходы и посты каналов про эту бумагу (пунктир — время поста, закрашено — час хода)",
                 fontsize=12, color=INK)
    fig.savefig(OUT / "cases_news.png", dpi=105, facecolor=SURF, bbox_inches="tight")
    plt.close(fig)

    # ── 4. «событие»: что делает цена вокруг поста про бумагу в обычный час
    # (все собранные посты про бумагу, кроме тех, что попали в ±3 часа от резкого хода этой бумаги:
    #  иначе картинка показывала бы сами резкие ходы, а не обычную новость)
    near = {}
    for _, r in cases.iterrows():
        near.setdefault(r["tk"], []).append(r["t"].to_pydatetime())
    ev = []
    for name, posts in store.items():
        for pid, pt, txt in posts:
            pm = pt + MSK
            for tk in TICKER_RE:
                if not about(tk, txt):
                    continue
                if any(abs((pm - c).total_seconds()) < 3 * 3600 for c in near.get(tk, [])):
                    continue
                ev.append({"tk": tk, "t": pm.replace(minute=0, second=0, microsecond=0), "year": pm.year})
    ev = pd.DataFrame(ev).drop_duplicates()
    log("постов про бумагу в обычные часы (вне резких ходов):", len(ev))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), facecolor=SURF)
    hrs = np.arange(-4, 5)
    for tkper, col, lbl in ((range(2023, 2025), C1, "2023–2024"), (range(2025, 2027), C2, "2025–2026")):
        paths, amps = [], []
        for tk, g in ev[ev["year"].isin(list(tkper))].groupby("tk"):
            h = hourly(tk).set_index("time")
            h = h[~h.index.duplicated()]
            h = h[h.index.year.isin(list(tkper))]
            amp = ((h["high"] - h["low"]) / h["close"] * 100)
            usual = dict(amp.groupby(h.index.hour).mean())        # обычный размах этого часа суток
            for t in g["t"]:
                try:
                    i = h.index.get_loc(pd.Timestamp(t))
                except KeyError:
                    continue
                if i - 4 < 0 or i + 4 >= len(h):
                    continue
                sl = h.iloc[i - 4:i + 5]
                base = sl["close"].iloc[4]
                paths.append((sl["close"].to_numpy() / base - 1) * 100)
                # размах каждого часа — в разах к обычному размаху того же часа суток (иначе видно только
                # привычную дневную волну: утром колебания больше)
                norm = np.array([usual.get(hh, np.nan) for hh in sl.index.hour])
                amps.append(amp.iloc[i - 4:i + 5].to_numpy() / norm)
        if not paths:
            continue
        axes[0].plot(hrs, np.mean(paths, axis=0), color=col, lw=2, marker="o", ms=3.5, label=f"{lbl} (n={len(paths)})")
        axes[1].plot(hrs, np.nanmean(amps, axis=0), color=col, lw=2, marker="o", ms=3.5, label=f"{lbl} (n={len(amps)})")
    for ax, ttl, yl in ((axes[0], "Средний путь цены вокруг поста про бумагу", "% от цены в час поста"),
                        (axes[1], "Сила колебаний: размах часа к обычному для этого часа суток", "во сколько раз")):
        ax.axvline(0, color=INK, lw=1)
        style(ax, ttl, xl="часов до и после поста", yl=yl)
        ax.legend(frameon=False, fontsize=8.5)
    fig.suptitle("H100 «событие»: пост канала про бумагу в обычный (не аномальный) час — цена и размах по часам",
                 fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "event_posts.png", dpi=110, facecolor=SURF, bbox_inches="tight")
    plt.close(fig)
    log("картинки:", ", ".join(p.name for p in sorted(OUT.glob("*.png"))))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "cases"
    if cmd == "cases":
        cmd_cases()
    elif cmd == "tg":
        cmd_tg(sys.argv[2:])
    elif cmd == "match":
        cmd_match()
    elif cmd == "gdelt":
        cmd_gdelt(int(sys.argv[2]) if len(sys.argv) > 2 else 30)
    elif cmd == "calendar":
        cmd_calendar()
    elif cmd == "viz":
        cmd_viz()
    else:
        sys.exit(f"нет команды {cmd}")
