"""Сделки Мосбиржи текущего торгового дня с направлением (ISS, бесплатно, задержка 15 мин) → сразу на Яндекс Диск.

Историю сделок биржа бесплатно не отдаёт — только сделки текущего дня, а лента Т-Инвестиций (GetLastTrades) — только за
последний час (проверено 23.10 и 09.11). Лента ALGOPACK на Диске («обезличенные сделки») кончается 06.04.2026. Поэтому
свежую ленту копим сами (созвон 09.11, решение Дениса): каждые 15 минут дозабираем новые сделки по номеру
(tradeno + next_trade, без повторной загрузки дня).

С 17.12 на сервере ничего не копится (раньше день дописывался в горячий файл, и при полном диске 15.12 в нём остались
обрезанные строки — выгрузка встала на сутки):
  * каждый запуск — новые сделки отдельным куском yadisk:forexmodel/лента ISS/<бумага>/<год>/части/<дата>/
    <первая>-<последняя сделка>.csv.gz: кусок пишется атомарно в очередь data/raw/moex_trades/.spool и одним
    rclone move уходит на Диск (Яндекс не умеет дописывать в файл — поэтому куски, а не один файл); нет сети —
    кусок ждёт в очереди до следующего запуска;
  * законченный день (с 01:00 по Москве следующего дня) — куски с Диска → один <бумага>/<год>/<дата>.csv.gz, куски
    удаляются, на сервере остаётся только свёртка agg/<дата>.json (часовые свечи и объём покупок / продаж по рублю
    цены — её читает страница H84 «Объём по уровням LKOH» и разборы ленты). Учёт (номер последней сделки, открытые
    дни, собранные дни) — reports/live/yadisk_trades_manifest.json. Сбой — уведомление в исследовательский чат.

Дата — календарная (TRADEDATE): сделки сессии выходного дня биржа относит к торговому дню понедельника, а здесь они
лежат в своих днях. Колонки: TRADENO, TRADEDATE, TRADETIME, PRICE, QUANTITY, BUYSELL (инициатор: B / S),
TRADINGSESSION, TRADE_SESSION_DATE.

cron (часы сервера +05): каждые 15 минут, мимо почасового контура в :00
    5,20,35,50 * * * *  /home/dev/forexmodel/scripts/queues/moex_trades_nightly.sh

    python scripts/moex_trades.py                 # все бумаги контура: дозабрать сделки, куски на Диск, собрать дни
    python scripts/moex_trades.py LKOH SBER       # только эти
    python scripts/moex_trades.py --no-upload     # только в очередь, на Диск не отправлять
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import _bootstrap  # noqa: F401
import iss_tls  # корень Минцифры только для iss.moex.com
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "moex_trades"
SPOOL = OUT / ".spool"  # очередь кусков на отправку (дерево как на Диске)
MANIFEST = ROOT / "reports" / "live" / "yadisk_trades_manifest.json"
RCLONE = Path.home() / "bin" / "rclone"
REMOTE = "yadisk:forexmodel/лента ISS"
ISS = "https://iss.moex.com/iss/engines/stock/markets/shares/boards/{board}/securities/{secid}/trades.json"
COLS = ["TRADENO", "TRADEDATE", "TRADETIME", "PRICE", "QUANTITY", "BUYSELL", "TRADINGSESSION", "TRADE_SESSION_DATE"]
PAGE = 5000
SILENT_FROM_HOUR = 12  # с этого часа (МСК) бумага без сделок за день, когда другие торгуются, — сбой, уведомление
# 19 бумаг контура (S42 — SBER, GAZP, LKOH; S46 / S48 — 16 бумаг индекса) + MOEX, MTSS из первых выгрузок
SECIDS = ["SBER", "GAZP", "LKOH", "TATN", "NVTK", "GMKN", "ROSN", "VTBR", "PLZL", "SNGSP", "IRAO", "CHMF", "NLMK",
          "MAGN", "RTKM", "TRNFP", "AFLT", "ALRS", "AFKS", "MOEX", "MTSS"]


def get(url: str, tries: int = 4) -> dict:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "forexmodel-trades/1.0"})
            with urllib.request.urlopen(req, timeout=60, context=iss_tls.CONTEXT) as r:
                return json.loads(r.read())
        except Exception:  # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(3 * (k + 1))
    return {}


def fetch(secid: str, board: str = "TQBR", after: int | None = None) -> pd.DataFrame:
    """Сделки текущего торгового дня по бумаге — все или только с номером больше `after`, страницами по 5000."""
    parts = []
    start = 0
    while True:
        q = f"?iss.meta=off&iss.only=trades&limit={PAGE}&trades.columns={','.join(COLS)}"
        q += f"&tradeno={after}&next_trade=1" if after else f"&start={start}"
        j = get(ISS.format(board=board, secid=secid) + q)["trades"]
        df = pd.DataFrame(j["data"], columns=j["columns"])
        if df.empty:
            break
        parts.append(df[COLS])
        if len(df) < PAGE:
            break
        if after:
            after = int(df["TRADENO"].max())
        else:
            start += len(df)
        time.sleep(0.2)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLS)


def newest_tradeno(secid: str, board: str = "TQBR") -> int | None:
    """Номер самой свежей сделки по бумаге на бирже; None — сделок сегодня нет."""
    q = "?iss.meta=off&iss.only=trades&limit=1&reversed=1&trades.columns=TRADENO"
    data = get(ISS.format(board=board, secid=secid) + q)["trades"]["data"]
    return int(data[0][0]) if data else None


def aggregate(day: pd.DataFrame) -> dict:
    """Сделки одного календарного дня → часовые свечи и объём покупок / продаж по рублю цены."""
    d = day.copy()
    d["ts"] = pd.to_datetime(d["TRADEDATE"] + " " + d["TRADETIME"])
    d = d.sort_values(["ts", "TRADENO"])
    d["hour"] = d["ts"].dt.floor("1h")
    g = d.groupby("hour")
    candles = [[h.strftime("%Y-%m-%dT%H:%M"), float(r.o), float(r.h), float(r.l), float(r.c), int(r.v)]
               for h, r in pd.DataFrame({"o": g["PRICE"].first(), "h": g["PRICE"].max(), "l": g["PRICE"].min(),
                                         "c": g["PRICE"].last(), "v": g["QUANTITY"].sum()}).iterrows()]
    d["lvl"] = np.floor(d["PRICE"].astype(float)).astype(int)
    d["buy"] = np.where(d["BUYSELL"] == "B", d["QUANTITY"], 0)
    d["sell"] = np.where(d["BUYSELL"] == "S", d["QUANTITY"], 0)
    lv = d.groupby("lvl")[["buy", "sell"]].sum()
    return {"candles": candles, "levels": [[int(k), int(r.buy), int(r.sell)] for k, r in lv.iterrows()],
            "trades": int(len(d)), "undirected": int((~d["BUYSELL"].isin(["B", "S"])).sum())}


def atomic_write(path: Path, write) -> None:
    """Запись через временный файл и переименование: при полном диске (15.12) не остаётся обрезанного файла —
    либо старый, либо новый целиком."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_manifest(manifest: dict) -> None:
    atomic_write(MANIFEST, lambda p: p.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"))


def rclone(*args: str, timeout: int = 1800) -> subprocess.CompletedProcess:
    return subprocess.run([str(RCLONE), *args, "--stats", "0", "--retries", "3"], check=True, capture_output=True,
                          text=True, timeout=timeout)


def part_rel(secid: str, date: str, part: pd.DataFrame) -> str:
    """Путь куска на Диске (и в очереди SPOOL): номера первой и последней сделки — повтор не плодит дублей."""
    return f"{secid}/{date[:4]}/части/{date}/{int(part['TRADENO'].min())}-{int(part['TRADENO'].max())}.csv.gz"


def spool_part(secid: str, date: str, part: pd.DataFrame, manifest: dict) -> None:
    """Кусок сделок → очередь на отправку (gzip, атомарно); день помечается открытым."""
    part = part.sort_values("TRADENO")
    atomic_write(SPOOL / part_rel(secid, date, part),
                 lambda p: part.to_csv(p, index=False, compression={"method": "gzip"}))
    m = manifest.setdefault(secid, {})
    m["_last_tradeno"] = max(int(m.get("_last_tradeno") or 0), int(part["TRADENO"].max()))
    if date not in m.setdefault("_open", []):
        m["_open"].append(date)


def migrate_hot(secid: str, manifest: dict) -> None:
    """Горячие файлы старой схемы (<дата>.csv / .csv.gz, дописывались на сервере) → куски в очередь, файл удалить."""
    base = OUT / secid
    for f in sorted([*base.glob("*.csv"), *base.glob("*.csv.gz")]):
        day = pd.read_csv(f, dtype={"TRADINGSESSION": str}, on_bad_lines="skip")
        if len(day):
            spool_part(secid, f.name[:10], day.drop_duplicates("TRADENO"), manifest)
        f.unlink()


def collect(secid: str, manifest: dict, board: str = "TQBR") -> int:
    """Новые сделки по номеру → по куску на каждый календарный день в очередь отправки.

    Номер в учёте больше самого свежего на бирже — он испорчен (11.12 и 15.12 при полном диске склеились строки, и по
    10 бумагам лента молча стояла до 25.12): сбрасываем его и берём текущий день заново."""
    migrate_hot(secid, manifest)
    after = manifest.get(secid, {}).get("_last_tradeno") or None
    new = fetch(secid, board, after)
    if after is not None and new.empty:
        newest = newest_tradeno(secid, board)
        if newest is not None and newest < after:
            print(f"[учёт] {secid}: номер последней сделки {after} больше биржевого {newest} — беру день заново", flush=True)
            manifest[secid]["_last_tradeno"] = after = None
            new = fetch(secid, board)
    if after is not None and not new.empty:
        new = new[new["TRADENO"] > after]
    if new.empty:
        return 0
    for date, part in new.drop_duplicates("TRADENO").groupby("TRADEDATE"):
        spool_part(secid, date, part, manifest)
    save_manifest(manifest)  # после каждой бумаги: номер сделки не откатится, если упадёт следующая
    return len(new)


def push_spool() -> None:
    """Очередь → Диск одним вызовом rclone move: отправленное удаляется с сервера, неотправленное ждёт повтора."""
    if any(SPOOL.rglob("*.csv.gz")):
        rclone("move", str(SPOOL), REMOTE, "--include", "*.csv.gz", "--delete-empty-src-dirs")


def finish_day(secid: str, date: str, manifest: dict) -> None:
    """Законченный день: куски с Диска (+ файл дня, если он уже есть) → один <дата>.csv.gz, свёртка agg/<дата>.json,
    куски на Диске удалить. На сервере остаётся только свёртка."""
    year_dir = f"{REMOTE}/{secid}/{date[:4]}"
    tmp = OUT / ".tmp" / f"{secid}_{date}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        rclone("copy", f"{year_dir}/части/{date}", str(tmp / "parts"))
        if f"{date}.csv.gz" in rclone("lsf", year_dir, "--files-only", "--include", f"{date}.csv.gz").stdout.split():
            rclone("copyto", f"{year_dir}/{date}.csv.gz", str(tmp / "parts" / "_day.csv.gz"))
        files = sorted((tmp / "parts").glob("*.csv.gz"))
        if not files:
            raise RuntimeError("на Диске нет кусков дня")
        day = (pd.concat([pd.read_csv(f, dtype={"TRADINGSESSION": str}) for f in files], ignore_index=True)
               .drop_duplicates("TRADENO").sort_values("TRADENO"))
        atomic_write(OUT / secid / "agg" / f"{date}.json",
                     lambda p: p.write_text(json.dumps(aggregate(day), ensure_ascii=False, separators=(",", ":")),
                                            encoding="utf-8"))
        gz = tmp / f"{date}.csv.gz"
        day.to_csv(gz, index=False, compression="gzip")
        rclone("copyto", str(gz), f"{year_dir}/{date}.csv.gz")
        rclone("purge", f"{year_dir}/части/{date}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    m = manifest.setdefault(secid, {})
    m["_open"] = [d for d in m.get("_open", []) if d != date]
    m[date] = {"trades": int(len(day)), "undirected": int((~day["BUYSELL"].isin(["B", "S"])).sum()),
               "uploaded": pd.Timestamp.now().isoformat(timespec="seconds")}
    save_manifest(manifest)


def days_to_finish(manifest: dict, now_msk: pd.Timestamp) -> list[tuple[str, str]]:
    """Открытые дни раньше сегодняшнего, когда сессия точно кончилась и хвост (ISS с задержкой 15 мин) дозабран —
    с 01:00 по Москве следующего дня — и все куски дня уже на Диске (в очереди ничего не ждёт)."""
    today = now_msk.strftime("%Y-%m-%d")
    out = []
    for secid, m in manifest.items():
        if not isinstance(m, dict):
            continue
        for date in m.get("_open", []):
            ready = date < today and now_msk >= pd.Timestamp(date, tz="Europe/Moscow") + pd.Timedelta("25h")
            pending = SPOOL / secid / date[:4] / "части" / date
            if ready and not any(pending.glob("*.csv.gz")):
                out.append((secid, date))
    return sorted(out)


def silent_secids(secids: list[str], manifest: dict, now_msk: pd.Timestamp) -> list[str]:
    """Бумаги без единой сделки за сегодня, хотя по другим сделки идут (с 12:00 по Москве; торгов нет — пусто)."""
    if now_msk.hour < SILENT_FROM_HOUR:
        return []
    today = now_msk.strftime("%Y-%m-%d")
    alive = {s for s in secids if today in manifest.get(s, {}).get("_open", [])}
    return [s for s in secids if s not in alive] if alive else []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("secids", nargs="*", default=SECIDS)
    ap.add_argument("--board", default="TQBR")
    ap.add_argument("--no-upload", action="store_true", help="только собрать в очередь, на Диск не отправлять")
    a = ap.parse_args(argv)
    errors = []
    got = {}
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    for s in a.secids:
        try:
            got[s.upper()] = collect(s.upper(), manifest, a.board)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{s}: сбор — {str(e)[:150]}")
    print("[сбор] " + (", ".join(f"{k} +{v}" for k, v in got.items() if v) or "новых сделок нет"), flush=True)
    silent = silent_secids([s.upper() for s in a.secids], manifest, pd.Timestamp.now(tz="Europe/Moscow"))
    if silent:
        errors.append(f"сегодня ни одной сделки, хотя другие бумаги идут: {', '.join(silent)}")
    if not a.no_upload:
        try:
            push_spool()
        except Exception as e:  # noqa: BLE001  — куски остаются в очереди на сервере, повтор через 15 минут
            msg = e.stderr.strip().splitlines()[-1] if isinstance(e, subprocess.CalledProcessError) and e.stderr else str(e)
            errors.append(f"отправка кусков на Диск — {msg[:150]}")
        for secid, date in days_to_finish(manifest, pd.Timestamp.now(tz="Europe/Moscow")):
            try:
                finish_day(secid, date, manifest)
                print(f"[Диск] {secid} {date}: день собран", flush=True)
            except Exception as e:  # noqa: BLE001  — куски остаются на Диске, повтор через 15 минут
                msg = e.stderr.strip().splitlines()[-1] if isinstance(e, subprocess.CalledProcessError) and e.stderr else str(e)
                errors.append(f"{secid} {date}: сборка дня — {msg[:150]}")
    for e in errors:
        print(e, file=sys.stderr, flush=True)
    alert(errors, manifest)
    return 1 if errors else 0


def alert(errors: list[str], manifest: dict) -> None:
    """Сбой — в группу, но не чаще раза в 6 часов (скрипт идёт каждые 15 минут)."""
    if not errors:
        return
    last = manifest.get("_alert")
    if last and pd.Timestamp.now() - pd.Timestamp(last) < pd.Timedelta("6h"):
        return
    import notify
    notify.send("⚠️ Лента сделок Мосбиржи (сбор каждые 15 мин, куски сразу на Яндекс Диск):\n" + "\n".join(errors[:10])
                + "\nНеотправленное ждёт в очереди на сервере, повтор — автоматически.", channel="research")
    manifest["_alert"] = pd.Timestamp.now().isoformat(timespec="seconds")
    save_manifest(manifest)


if __name__ == "__main__":
    raise SystemExit(main())
