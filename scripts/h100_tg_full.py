"""H100, итерация 3: полная выгрузка телеграм-канала подряд (а не окнами вокруг случаев, как в h100_news.py tg).

Веб-версия t.me/s/<канал>?after=<номер> отдаёт ~20 постов после номера: номер, время (UTC, до секунды), просмотры, текст.
Пишем в data/raw/news/tg_<канал>_full.jsonl (одна строка — пост), повторный запуск докачивает с последнего номера.
Памяти почти не ест: файл не читается целиком, только последняя строка.

    python scripts/h100_tg_full.py markettwits --from 2021-01-01     # начать с поста около этой даты
    python scripts/h100_tg_full.py markettwits                       # докачать до сегодняшнего дня
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h100_news import NEWS, SLEEP, WRAP, get, parse_page  # noqa: E402

def views_of(h: str) -> dict[int, int]:
    """Просмотры по номеру поста: «18.9K» → 18900, «1.2M» → 1200000."""
    out = {}
    for part in WRAP.split(h)[1:]:
        m_id = re.search(r'data-post="[^/"]+/(\d+)"', part)
        m_v = re.search(r'tgme_widget_message_views">([^<]+)<', part)
        if not m_id or not m_v:
            continue
        s = m_v.group(1).strip().upper()
        k = 1000 if s.endswith("K") else 1_000_000 if s.endswith("M") else 1
        try:
            out[int(m_id.group(1))] = int(float(s.rstrip("KM")) * k)
        except ValueError:
            pass
    return out


def page(name: str, param: str, anchor: int) -> tuple[list[dict], str]:
    h = get(f"https://t.me/s/{name}?{param}={anchor}")
    time.sleep(SLEEP)
    if not h:
        return [], ""
    posts = parse_page(h, name)
    v = views_of(h)
    for p in posts:
        p["views"] = v.get(p["id"])
    return posts, h


def find_start(name: str, target: datetime) -> int:
    """Номер поста около даты — делением пополам по номерам (страница before=<номер>)."""
    lo, hi = 1, page(name, "before", 10 ** 9)[0][-1]["id"]
    while hi - lo > 40:
        mid = (lo + hi) // 2
        posts, _ = page(name, "before", mid)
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("channel")
    ap.add_argument("--from", dest="since", default="2021-01-01")
    a = ap.parse_args()
    f = NEWS / f"tg_{a.channel}_full.jsonl"
    NEWS.mkdir(parents=True, exist_ok=True)
    anchor = last_id(f)
    if anchor is None:
        anchor = find_start(a.channel, datetime.fromisoformat(a.since))
        print(f"начало: пост {anchor} (около {a.since})", flush=True)
    else:
        print(f"докачка после поста {anchor}", flush=True)
    t0, n, req, empty = time.time(), 0, 0, 0
    with f.open("a", encoding="utf-8") as out:
        while True:
            posts, h = page(a.channel, "after", anchor)
            req += 1
            posts = [p for p in posts if p["id"] > anchor]
            if not posts:
                empty += 1
                if empty >= 3:            # три пустых страницы подряд — дошли до конца канала (или сбой сети)
                    break
                time.sleep(10)
                continue
            empty = 0
            for p in posts:
                out.write(json.dumps(p, ensure_ascii=False) + "\n")
            out.flush()
            n += len(posts)
            anchor = posts[-1]["id"]
            if req % 200 == 0:
                print(f"  запросов {req}, постов {n}, дошли до {posts[-1]['dt']}, {(time.time() - t0) / 60:.0f} мин",
                      flush=True)
    print(f"готово: постов {n}, запросов {req}, последний {anchor}, {(time.time() - t0) / 60:.0f} мин", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
