"""Сбор ленты ISS (scripts/moex_trades.py): испорченный номер последней сделки и молчащие бумаги — без сети."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import moex_trades as mt  # noqa: E402

DAY = "2026-12-25"
GOOD = [18603567214, 18603567300]


def frame(nos):
    return pd.DataFrame([[n, DAY, "10:00:00", 277.0, 1, "B", "1", DAY] for n in nos], columns=mt.COLS)


@pytest.fixture
def exchange(tmp_path, monkeypatch):
    monkeypatch.setattr(mt, "OUT", tmp_path)
    monkeypatch.setattr(mt, "SPOOL", tmp_path / ".spool")
    monkeypatch.setattr(mt, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(mt, "fetch", lambda s, board="TQBR", after=None: frame([n for n in GOOD if n > (after or 0)]))
    monkeypatch.setattr(mt, "newest_tradeno", lambda s, board="TQBR": GOOD[-1])


def test_corrupted_last_tradeno_recollects_the_day(exchange):
    m = {"SBER": {"_last_tradeno": 184020118402012684}}
    assert mt.collect("SBER", m) == 2
    assert m["SBER"]["_last_tradeno"] == GOOD[-1] and m["SBER"]["_open"] == [DAY]


def test_valid_last_tradeno_without_new_trades_stays(exchange):
    m = {"SBER": {"_last_tradeno": GOOD[-1]}}
    assert mt.collect("SBER", m) == 0
    assert m["SBER"]["_last_tradeno"] == GOOD[-1]


def test_no_trades_on_exchange_keeps_number(exchange, monkeypatch):
    monkeypatch.setattr(mt, "newest_tradeno", lambda s, board="TQBR": None)
    m = {"SBER": {"_last_tradeno": 184020118402012684}}
    assert mt.collect("SBER", m) == 0 and m["SBER"]["_last_tradeno"] == 184020118402012684


def test_silent_secids():
    m = {"GAZP": {"_open": [DAY]}, "SBER": {"_open": []}}
    at = lambda h: pd.Timestamp(f"{DAY} {h}:05", tz="Europe/Moscow")  # noqa: E731
    assert mt.silent_secids(["GAZP", "SBER", "ROSN"], m, at(13)) == ["SBER", "ROSN"]
    assert mt.silent_secids(["GAZP", "SBER"], m, at(11)) == []
    assert mt.silent_secids(["SBER", "ROSN"], m, at(13)) == []       # торгов нет ни по одной
