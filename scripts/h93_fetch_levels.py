"""H93: снимок «таблицы поводырей» Тимура (Google-таблица из полезных ссылок) — раз в день.

Зачем: в самой таблице живут только последние 3–4 дня, старые дни затираются. Поэтому историю нужно сохранять
самим: каждый запуск кладёт выгрузку CSV в data/raw/h93/povodyr_<дата>.csv (несколько килобайт) и, с --yadisk,
копию на Диск (yadisk:forexmodel/povodyr). Разбор снимков — scripts/h93_levels.py.

Запускать раз в сутки после полудня МСК (уровни трейдер выставляет утром). Задание планировщика ставит человек —
сам скрипт ничего не планирует.

    python scripts/h93_fetch_levels.py            # снимок в data/raw/h93/
    python scripts/h93_fetch_levels.py --yadisk   # и копию на Яндекс Диск
"""
from __future__ import annotations

import argparse
import subprocess
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "h93"
RCLONE = Path.home() / "bin" / "rclone" if (Path.home() / "bin" / "rclone").exists() else Path("/usr/bin/rclone")
SHEET = "1ShoCLrLnf8rkipsEmPJY-7L6i5dhx4kWRP8ZYOGjEys"     # «Таблица поводырей», ссылка № 7 из docs/results/sources_t68.md
URL = f"https://docs.google.com/spreadsheets/d/{SHEET}/export?format=csv"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--yadisk", action="store_true", help="скопировать снимки на Яндекс Диск")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:                       # noqa: S310 — фиксированный адрес
        body = r.read()
    if b"," not in body[:200]:
        print("таблица не отдалась (нет CSV) — проверь доступ по ссылке", flush=True)
        return 1
    f = OUT / f"povodyr_{date.today():%Y-%m-%d}.csv"
    f.write_bytes(body)
    days = sorted({ln.split(",")[0] for ln in body.decode("utf-8").splitlines()
                   if ln[:2].isdigit() and ln.count(".") >= 2})
    print(f"снимок {f.name}: {len(body)} байт, дни в таблице — {', '.join(days) or 'нет'}", flush=True)
    if a.yadisk:
        subprocess.run([str(RCLONE), "copy", str(OUT), "yadisk:forexmodel/povodyr", "--include", "povodyr_*.csv"],
                       check=True)
        print("[Диск] снимки выложены в yadisk:forexmodel/povodyr", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
