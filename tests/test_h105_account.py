"""H105 на счёте (scripts/h105_live.py: account_open, account_close, 18.12) — без брокера: состояние счёта во временной
папке, live_bot.do_open / do_close подменены."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import h105_live as H  # noqa: E402
import live_account as la  # noqa: E402
import live_bot  # noqa: E402

NOW = pd.Timestamp("2026-12-18 12:10")          # пятница
CFG = {"capital": 15000, "h105_budget": 10000, "slot": 5000, "lot_over_slot": True, "weekends": False, "stop": False,
       "strategies": {"S42": ["sber"], "H105": "all"}, "lots_file": "lots.json"}


@pytest.fixture
def acc(tmp_path, monkeypatch):
    for name, f in (("OUT", tmp_path), ("STATE", tmp_path / "account_state.json"), ("ALT", tmp_path / "alt.csv"),
                    ("TRADES", tmp_path / "trades.csv"), ("LOCK", tmp_path / ".lock"), ("STOP_FILE", tmp_path / "STOP"),
                    ("STRATEGY_STOP", tmp_path / "strategy_stop.json")):
        monkeypatch.setattr(la, name, f)
    monkeypatch.setattr(H, "ROOT", tmp_path)
    monkeypatch.setattr(H, "DER", tmp_path / "der")
    (tmp_path / "lots.json").write_text(json.dumps({"TATN": {"lot": 1}, "SBER": {"lot": 1}, "LKOH": {"lot": 1}, "GAZP": {"lot": 10}}))
    cfg = dict(CFG)
    monkeypatch.setattr(H, "account_cfg", lambda: cfg)
    monkeypatch.setattr(H, "say", lambda text: said.append(text))
    said, calls = [], []

    def fake_open(tg, key, name, fill=True):
        calls.append(("open", key))
        with la.state_lock():
            st = la.load_state()
            p = live_bot.find(st, key)
            if fill:
                p.update({"статус": "открыта", "исполнение": "API", "цена_входа": p["цена"]})
            else:
                p["ошибка"] = "цена выше допуска"
            la.save_state(st)

    def fake_close(tg, key, name, why=""):
        calls.append(("close", key, why))
        with la.state_lock():
            st = la.load_state()
            st["позиции"] = [x for x in st["позиции"] if la.pid(x) != key]
            la.save_state(st)

    monkeypatch.setattr(live_bot, "do_open", fake_open)
    monkeypatch.setattr(live_bot, "do_close", fake_close)
    return {"cfg": cfg, "said": said, "calls": calls, "fake_open": fake_open, "mp": monkeypatch}


def sig(tk="TATN", entry=537.5):
    return {"tk": tk, "t_in": str(NOW - pd.Timedelta(minutes=2)), "entry": entry, "target": entry * 1.01, "stop": entry * 0.96}


def positions():
    with la.state_lock():
        return la.load_state()["позиции"]


def test_buys_slot_from_h105_budget(acc):
    text = H.account_open(sig(), NOW)
    (p,) = positions()
    assert p["стратегия"] == "H105" and p["штук"] == 9 and p["статус"] == "открыта"      # 5000 // 537.5 = 9
    assert p["стоп"] == pytest.approx(537.5 * 0.96) and pd.Timestamp(p["срок"]) == pd.Timestamp("2026-12-18 23:40")
    assert text.startswith("На счёт: покупаю 9 шт.")


def test_budget_limits_to_two_slots_and_one_position_per_stock(acc):
    H.account_open(sig("TATN"), NOW)
    H.account_open(sig("SBER", 290.0), NOW)
    assert H.account_open(sig("LKOH", 5400.0), NOW).startswith("На счёт не берём: не хватает бюджета H105")
    assert H.account_open(sig("TATN"), NOW) == "На счёт не берём: бумага уже в позиции на счёте."
    assert len(positions()) == 2 and pd.read_csv(la.ALT)["стратегия"].eq("H105").all()


def test_switches_respected(acc):
    acc["cfg"]["strategies"]["H105"] = "off"
    assert "выключена" in H.account_open(sig(), NOW)
    acc["cfg"]["strategies"]["H105"] = "all"
    acc["cfg"]["stop"] = True
    assert "стоп-кран" in H.account_open(sig(), NOW)
    acc["cfg"]["stop"] = False
    assert "выходные" in H.account_open(sig(), pd.Timestamp("2026-12-19 12:10"))
    assert "поздно" in H.account_open(sig(), pd.Timestamp("2026-12-18 23:31"))
    assert positions() == [] and acc["calls"] == []


def test_unfilled_signal_is_dropped(acc):
    acc["mp"].setattr(live_bot, "do_open", lambda tg, key, name: acc["fake_open"](tg, key, name, fill=False))
    H.account_open(sig(), NOW)
    assert positions() == []
    assert pd.read_csv(la.ALT)["причина"].iat[-1].startswith("не исполнено: цена выше допуска")
    assert any("не открыта" in s for s in acc["said"])


def test_close_only_h105_and_at_most_three_tries(acc):
    H.account_open(sig("TATN"), NOW)
    with la.state_lock():                       # позиция S42 на той же бумаге счёта H105 не трогает
        st = la.load_state()
        st["позиции"].append({"стратегия": "S42", "бумага": "SBER", "вход_в": NOW, "цена": 290.0, "сумма": 4930.0,
                              "статус": "открыта", "штук": 17})
        la.save_state(st)
    acc["mp"].setattr(live_bot, "do_close", lambda tg, key, name, why="": acc["calls"].append(("close", key, why)))  # «не продалось»
    for _ in range(5):
        H.account_close(None, "конец дня")
    closes = [c for c in acc["calls"] if c[0] == "close"]
    assert len(closes) == 3 and all(c[1].startswith("H105:TATN") for c in closes)
