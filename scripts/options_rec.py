"""Снимки доски опционов Мосбиржи раз в час — копим свои данные (план недели 08–14.12, п. 6; решение Дениса 10.12:
«опционы включай, сразу на Я.Диск»). Историю доски потом не скачать, поэтому пишем сами.

Каждый запуск (cron раз в час в торговые часы):
  * ISS engines/futures/markets/options/securities — все серии (~40 тыс.): справочник (базовый актив, тип, страйк,
    центральный страйк, экспирация, вчерашние расчётная цена и открытый интерес) + рынок (bid/offer, последняя цена,
    сделки, объём, открытый интерес и его изменение, глубина стакана, время обновления);
  * ISS engines/futures/markets/forts/securities — фьючерсы (базовые активы опционов): последняя цена, bid/offer, ОИ.
Данные ISS без подписки — с задержкой ~15 минут; для истории доски это не важно.
Файлы: gzip CSV во временную папку → сразу rclone на yadisk:forexmodel/опционы/<год>/<дата>/<ЧЧ>_{options,futures}.csv.gz
и удаляются с сервера (на сервере ничего не копится). Учёт — reports/live/options_manifest.json; сбой — в
исследовательский чат не чаще раза в 6 часов.

cron (часы сервера +05 = МСК+2):  5 12-23 * * 1-5  /home/dev/forexmodel/scripts/queues/options_rec.sh
    (= 10:05–21:05 МСК; плюс вечерняя сессия:  5 0,1 * * 2-6 → 22:05 и 23:05 МСК)
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import moex_data as md  # noqa: E402

RCLONE = Path.home() / "bin" / "rclone"
REMOTE = "yadisk:forexmodel/опционы"
MANIFEST = ROOT / "reports" / "live" / "options_manifest.json"
MSK = timezone(timedelta(hours=3))
OPT_SEC = ["SECID", "ASSETCODE", "UNDERLYINGASSET", "UNDERLYINGTYPE", "OPTIONTYPE", "STRIKE", "CENTRALSTRIKE",
           "LASTTRADEDATE", "PREVSETTLEPRICE", "PREVOPENPOSITION", "UNDERLYINGSETTLEPRICE", "MINSTEP", "STEPPRICE"]
OPT_MD = ["SECID", "BID", "OFFER", "LAST", "NUMTRADES", "VOLTODAY", "VALTODAY", "OPENPOSITION", "OICHANGE",
          "SETTLEPRICE", "BIDDEPTHT", "OFFERDEPTHT", "UPDATETIME", "SYSTIME"]
FUT_SEC = ["SECID", "ASSETCODE", "LASTTRADEDATE", "PREVSETTLEPRICE", "PREVOPENPOSITION"]
FUT_MD = ["SECID", "BID", "OFFER", "LAST", "NUMTRADES", "VOLTODAY", "OPENPOSITION", "UPDATETIME", "SYSTIME"]


def board(path: str, sec_cols: list[str], md_cols: list[str]) -> pd.DataFrame:
    j = md.get_json(path)
    s = pd.DataFrame(j["securities"]["data"], columns=j["securities"]["columns"])
    m = pd.DataFrame(j["marketdata"]["data"], columns=j["marketdata"]["columns"])
    s = s[[c for c in sec_cols if c in s]]
    m = m[[c for c in md_cols if c in m]]
    return s.merge(m, on="SECID", how="left")


def main() -> int:
    now = datetime.now(MSK)
    stamp = now.strftime("%Y-%m-%d_%H")
    man = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    errors = []
    with tempfile.TemporaryDirectory(prefix="options_rec_") as tmp:
        for name, path, sc, mc in (("options", "engines/futures/markets/options/securities", OPT_SEC, OPT_MD),
                                   ("futures", "engines/futures/markets/forts/securities", FUT_SEC, FUT_MD)):
            try:
                t0 = time.time()
                d = board(path, sc, mc)
                d.insert(0, "snap_msk", now.strftime("%Y-%m-%d %H:%M:%S"))
                f = Path(tmp) / f"{name}.csv.gz"
                d.to_csv(f, index=False, compression="gzip")
                dst = f"{REMOTE}/{stamp[:4]}/{stamp[:10]}/{stamp[11:]}_{name}.csv.gz"
                r = subprocess.run([str(RCLONE), "copyto", str(f), dst], capture_output=True, text=True, timeout=600)
                if r.returncode:
                    raise RuntimeError(f"выгрузка: {r.stderr.strip()[-200:]}")
                man[f"{stamp} {name}"] = {"rows": len(d), "kb": round(f.stat().st_size / 1024), "s": round(time.time() - t0)}
                print(f"{stamp} {name}: {len(d)} строк, {f.stat().st_size // 1024} КБ → {dst}", flush=True)
            except Exception as e:  # noqa: BLE001
                errors.append(f"{stamp} {name}: {e}")
                print("ошибка", errors[-1], flush=True)
    if errors and time.time() - man.get("_alert", 0) > 6 * 3600:
        import notify  # noqa: PLC0415
        notify.send("⚠️ Доска опционов Мосбиржи (раз в час → Яндекс Диск):\n" + "\n".join(errors[:5]), channel="research")
        man["_alert"] = time.time()
    keys = sorted(k for k in man if not k.startswith("_"))
    for k in keys[:-400]:
        man.pop(k)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
