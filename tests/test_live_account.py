"""Решения счёта по сигналам (scripts/live_account.py: allocate, exits) — без брокера и файлов."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from live_account import allocate, exits  # noqa: E402

CFG = {"capital": 15000, "slot": 5000, "max_positions": 3, "lot_over_slot": True, "max_loss_pct": 10,
       "one_position_per_stock": True, "priority": ["S42", "S46", "S48"]}
LOTS = {"SBER": 1, "GAZP": 10, "LKOH": 1, "TATN": 1}
T = pd.Timestamp("2026-10-26 12:01")


def sig(strategy="S46", stock="SBER", price=290.0, stop=280.0, at=T):
    return {"стратегия": strategy, "бумага": stock, "вход_в": at, "цена": price, "стоп": stop, "срок": at + pd.Timedelta(hours=240)}


def pos(stock, amount, strategy="S46"):
    return {"стратегия": strategy, "бумага": stock, "вход_в": T - pd.Timedelta(days=1), "цена": 100.0, "сумма": amount,
            "стоп стратегии": 95.0, "стоп": 95.0, "штук": 1}


def test_slot_rounds_down_to_whole_lots():
    (t,), alt = allocate([sig("S46", "GAZP", price=114.75, stop=110)], [], CFG, LOTS)
    assert t["лоты"] == 4 and t["штук"] == 40 and abs(t["сумма"] - 4590) < 1e-6   # 5000 // 1147.5 = 4 лота по 10 шт.
    assert alt == []


def test_lot_over_slot_taken_when_cash_allows():
    (t,), _ = allocate([sig("S42", "LKOH", price=6144.5, stop=5800)], [], CFG, LOTS)
    assert t["лоты"] == 1 and t["сумма"] == 6144.5                # слот 5 тыс. меньше лота — берём 1 лот, денег 15 тыс.


def test_lot_over_slot_skipped_without_cash():
    take, (a,) = allocate([sig("S42", "LKOH", price=6144.5, stop=5800)], [pos("TATN", 5000), pos("SBER", 5000)], CFG, LOTS)
    assert take == [] and a["причина"].startswith("не хватает денег на лот")   # свободно 5 тыс. < 6.1 тыс.


def test_max_positions_and_one_per_stock():
    held = [pos("TATN", 4000), pos("GAZP", 4000)]
    signals = [sig("S46", "TATN"), sig("S46", "SBER"), sig("S48", "LKOH", price=6000, stop=5700)]   # S46 раньше S48
    take, alt = allocate(signals, held, CFG, LOTS)
    assert [t["бумага"] for t in take] == ["SBER"]
    reasons = {a["бумага"]: a["причина"] for a in alt}
    assert reasons["TATN"] == "бумага уже в позиции" and reasons["LKOH"] == "нет свободного слота"


def test_priority_and_time_order():
    later = sig("S42", "TATN", price=600, stop=580, at=T + pd.Timedelta(hours=1))
    take, _ = allocate([later, sig("S48", "SBER"), sig("S42", "GAZP", price=110, stop=100)], [pos("LKOH", 6000), pos("NVTK", 4000)], CFG, LOTS)
    assert [(t["стратегия"], t["бумага"]) for t in take] == [("S42", "GAZP")]   # раньше по времени, при равенстве — S42


def test_stop_capped_at_max_loss():
    (t,), _ = allocate([sig("S46", "SBER", price=300, stop=250)], [], CFG, LOTS)
    assert t["стоп"] == 270 and t["стоп стратегии"] == 250         # стоп стратегии −16.7% → потолок −10%
    (t,), _ = allocate([sig("S46", "SBER", price=300, stop=290)], [], CFG, LOTS)
    assert t["стоп"] == 290                                         # ближе потолка — стоп стратегии


def test_kill_switch_and_disabled_strategy():
    take, (a,) = allocate([sig()], [], CFG, LOTS, stop_on=True)
    assert take == [] and a["причина"] == "стоп-кран"
    take, (a,) = allocate([sig("S48")], [], CFG, LOTS, disabled={"S48"})
    assert take == [] and a["причина"].startswith("стратегия остановлена")


def test_exits_follow_strategy_trades():
    p42 = {**pos("SBER", 3000, "S42"), "вход_в": T}
    p46 = {**pos("TATN", 3000, "S46"), "вход_в": T}
    p48 = {**pos("NVTK", 3000, "S48"), "вход_в": T}
    s42 = {"SBER": {"открыта": False, "вход": T, "выход": T + pd.Timedelta(hours=5), "причина": "trailing_stop", "цена_выхода": 310.0}}
    it = {("S46", "TATN", T): {"открыта": True, "стоп": 96.5}}
    still, closed = exits([p42, p46, p48], s42, it)
    assert [p["бумага"] for p in still] == ["TATN"] and still[0]["стоп стратегии"] == 96.5
    by = {p["бумага"]: p for p in closed}
    assert by["SBER"]["причина"] == "trailing_stop" and by["SBER"]["цена выхода"] == 310.0
    assert by["NVTK"]["причина"] == "позиция стратегии не найдена"


# 29.10 (Денис): LKOH — всегда ровно 1 лот, деньги на него зарезервированы, пока его нет в позиции
FIX = {**CFG, "fixed_lots": {"LKOH": 1}, "strategies": {"S42": ["sber", "gazp", "lkoh"]}}
LOTS3 = {"SBER": 1, "GAZP": 10, "LKOH": 1}
PRICES = {"SBER": 298.0, "GAZP": 117.0, "LKOH": 6300.0}


def three():
    m = pd.Timedelta(minutes=1)
    return [sig("S42", "SBER", 298.0, 290.0, T), sig("S42", "GAZP", 117.0, 114.0, T + m), sig("S42", "LKOH", 6300.0, 6100.0, T + 2 * m)]


def test_without_fixed_lots_lkoh_is_squeezed_out():
    take, alt = allocate(three(), [], {**FIX, "fixed_lots": {}}, LOTS3, prices=PRICES)
    assert [p["бумага"] for p in take] == ["SBER", "GAZP"] and alt[0]["бумага"] == "LKOH"


def test_fixed_lkoh_always_one_lot_and_all_three_fit():
    take, alt = allocate(three(), [], FIX, LOTS3, prices=PRICES)
    assert not alt and [p["бумага"] for p in take] == ["SBER", "GAZP", "LKOH"]
    assert take[2]["лоты"] == 1 and take[2]["сумма"] == 6300.0
    assert take[1]["лоты"] == 3                                     # GAZP ужат резервом под LKOH: 3 лота, не 4
    assert sum(p["сумма"] for p in take) <= FIX["capital"]


def test_reserve_released_when_lkoh_held():
    held = [{**pos("LKOH", 6300.0, "S42"), "бумага": "LKOH"}]
    take, _ = allocate([sig("S42", "SBER", 298.0, 290.0)], held, FIX, LOTS3, prices=PRICES)
    assert take[0]["штук"] == 16                                    # полный слот 5 тыс.: резерв больше не нужен


# ---- mode: auto (11.11): покупка сразу по сигналу, уведомление в группу

def open_pos(at=T, status="к исполнению", assigned=T):
    p = {**sig("S42", "SBER", 298.0, 290.38, at), "лоты": 16, "штук": 16, "сумма": 4768.0, "стоп стратегии": 290.38,
         "активация": 301.81, "отступ": 7.62, "статус": status, "назначено": assigned}
    return p


def test_msg_open_auto_says_buying_automatically():
    import live_account as la
    text = la.msg_open(open_pos(), {"mode": "auto", "max_slippage_pct": 0.3})
    assert "Покупаю автоматически" in text and "298.89" in text and "«Исполнить»" not in text
    assert "«Исполнить»" in la.msg_open(open_pos(), {"mode": "button", "max_slippage_pct": 0.3})


def test_auto_open_buys_only_this_hour_signals(monkeypatch):
    import contextlib
    import types
    import live_account as la
    fresh, old, done = open_pos(), open_pos(T - pd.Timedelta(hours=3), assigned=T - pd.Timedelta(hours=3)), open_pos(status="открыта")
    done["бумага"] = "GAZP"
    monkeypatch.setattr(la, "state_lock", contextlib.nullcontext)
    monkeypatch.setattr(la, "load_state", lambda: {"позиции": [fresh, old, done]})
    sent, calls = [], []
    monkeypatch.setattr(la.notify, "send", lambda text, buttons=None, **k: sent.append((text, buttons)))
    fake = types.ModuleType("live_bot")
    fake.do_open = lambda say, key, name: calls.append((key, name))
    monkeypatch.setitem(sys.modules, "live_bot", fake)
    la.auto_open(T)
    assert calls == [(la.pid(fresh), "автоматически")]
    assert sent == []


def test_auto_open_error_reports_with_manual_buttons(monkeypatch):
    import contextlib
    import types
    import live_account as la
    p = open_pos()
    monkeypatch.setattr(la, "state_lock", contextlib.nullcontext)
    monkeypatch.setattr(la, "load_state", lambda: {"позиции": [p]})
    sent = []
    monkeypatch.setattr(la.notify, "send", lambda text, buttons=None, **k: sent.append((text, buttons)))
    fake = types.ModuleType("live_bot")

    def boom(say, key, name):
        raise RuntimeError("нет токена")
    fake.do_open = boom
    monkeypatch.setitem(sys.modules, "live_bot", fake)
    la.auto_open(T)
    assert len(sent) == 1 and "не удалась" in sent[0][0] and sent[0][1] == la.open_buttons(p)


# ---------------------------------------------------------------- H105 на своих деньгах (18.12)

def test_h105_positions_use_own_budget_not_capital_or_slots():
    held = [pos("TATN", 5000, "H105"), pos("NVTK", 5000, "H105"), pos("GAZP", 5000), pos("LKOH", 5000)]
    take, alt = allocate([sig("S46", "SBER"), sig("S46", "TATN")], held, CFG, LOTS)
    assert [t["бумага"] for t in take] == ["SBER"]                 # 2 позиции H105 не съели ни слот, ни capital
    assert {a["бумага"]: a["причина"] for a in alt} == {"TATN": "бумага уже в позиции"}   # но бумага H105 занята


def test_exits_leave_h105_to_its_script():
    p = pos("TATN", 5000, "H105")
    still, closed = exits([p], {}, {}, {})
    assert still == [p] and closed == []                           # «позиция стратегии не найдена» к H105 не относится


def test_money_line_shows_h105_budget():
    from live_account import money_line
    line = money_line([pos("TATN", 4800, "H105"), pos("GAZP", 4600)], {**CFG, "h105_budget": 10000})
    assert "4 600 ₽ из 15 000 ₽, позиций 1 из 3" in line and "H105 — 4 800 ₽ из 10 000 ₽, позиций 1" in line
