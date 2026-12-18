"""H96.4 «Покупка после обвала», итерация 4: защитный стоп от катастрофы и признак «на бумаге перестало работать».

Два вопроса автора (уточнение 10.12) и то, как они здесь считаются.

1. **На какой отметке ставить защитный стоп.** Задача не улучшить итог, а ограничить худший случай, поэтому главная
   мера — не PF, а глубина провала и «цена защиты» (сколько итога отдали за неё). Ответ автора на вопрос плана:
   просадки 15–20–25% он имеет в виду **на одну сделку**, приемлемо — до 5%. Поэтому считаем и худший случай одной
   сделки, и просадку набора. Сетка: «нет», 1 / 2 / 3 / 4 / 5 дневных ATR и 3 / 4 / 5 / 8 % от входа. Отметка
   выбирается только по 2021–2023 и проверяется на 2024–2026 (2016–2020 — справочно).
2. **Как в моменте увидеть, что на бумаге стратегия сломалась.** Три семейства правил: скользящий итог последних
   N = 5 / 8 / 10 сделок по бумаге, серия подряд проигрышных сделок (2 / 3 / 4) и доля сделок, закрытых по стопу.
   Сработало — бумага выключается на 3 месяца (ответ автора: отключаем до восстановления). Каждое правило
   сравнивается с 200 случайными выключениями той же длины и того же числа — в итерации 3 выяснилось, что 54%
   выдуманных правил «проходят» такую проверку из чистого шума.

Плюс предохранитель на уровне набора: новые входы останавливаются, если просадка от максимума достигла 10 / 15 / 20 %,
и возобновляются, когда капитал вернулся к прошлому максимуму.

Вход и выход не меняются (рабочий вариант итерации 2): падение на 1.5 дневных ATR за 120 минут, только лонг, цель
«середина падения», издержки 0.1% на сделку. Сделки — data/derived/h96_4 (scripts/h96_4_crash_buy.py), свечи для
картинок — data/derived/h96_3 с итерации 3.

    scripts/h96_4_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import h96_4_crash_buy as H  # noqa: E402
import h96_report as R1  # noqa: E402

ROOT = H.ROOT
DER = H.DER
DER3 = ROOT / "data" / "derived" / "h96_3"
OUT = ROOT / "docs" / "results" / "h96_4"
DOC = ROOT / "docs" / "results" / "h96_4.md"
SURF, INK, INK2, GRID = R1.SURF, R1.INK, R1.INK2, R1.GRID
C1, C2, C3 = R1.C1, R1.C2, R1.C3
SEL, CHK, OLD = R1.SEL, R1.CHK, (2016, 2020)
style, md, metrics, period, candles = R1.style, R1.md, R1.metrics, R1.period, R1.candles

MAIN_EXIT = "середина падения"
STOPS = ["нет", "1 ATR", "2 ATR", "3 ATR", "4 ATR", "5 ATR", "3%", "4%", "5%", "8%"]
KEEP = 2 / 3                      # сколько итога защита обязана сохранить на выборе
MAX_DD_TRADE = 5.0                # приемлемая потеря на одну сделку, % (ответ автора)
BREAK_LEVELS = (10.0, 15.0, 20.0)
OFF_DAYS = 90                     # «выключить бумагу на 3 месяца»
REPS = 200
RNG = np.random.default_rng(96_004)


# ---------------------------------------------------------------- данные

def load_trades() -> pd.DataFrame:
    parts = [pd.read_parquet(DER / f"{tk}.parquet") for tk in H.TICKERS if (DER / f"{tk}.parquet").exists()]
    t = pd.concat(parts, ignore_index=True)
    t = t[t["exit"] == MAIN_EXIT].reset_index(drop=True)
    t["t_in"] = pd.to_datetime(t["t_in"])
    t["t_out"] = pd.to_datetime(t["t_out"])
    return t


def pf(r: pd.Series | np.ndarray) -> float:
    r = np.asarray(r, float)
    w, l = r[r > 0].sum(), -r[r <= 0].sum()
    return w / l if l > 0 else np.inf


def dd(r: np.ndarray) -> float:
    """Просадка «на слот»: сделки идут одна за другой, накопленный итог против своего максимума, %."""
    cs = np.cumsum(r)
    return float((cs - np.maximum.accumulate(cs)).min()) if len(r) else 0.0


# ---------------------------------------------------------------- 1. худшая точка внутри сделки

def mae_table(free: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, (lo, hi) in (("выбор 2021–2023", SEL), ("проверка 2024–2026", CHK), ("справка 2016–2020", OLD)):
        x = period(free, lo, hi)
        if not len(x):
            continue
        for lab, col in (("в % от входа", "mae_exit_pct"), ("в дневных ATR", "mae_exit_atr")):
            q = x[col].quantile([0.5, 0.75, 0.9, 0.95, 0.99]).round(2)
            rows.append({"период": name, "сделок": len(x), "мера": lab,
                         "середина": q.iloc[0], "3 из 4": q.iloc[1], "9 из 10": q.iloc[2],
                         "19 из 20": q.iloc[3], "99 из 100": q.iloc[4], "худшая": round(x[col].max(), 2)})
    return pd.DataFrame(rows)


def mae_split(free: pd.DataFrame) -> pd.DataFrame:
    """Худшая точка отдельно у сделок, которые закрылись в плюсе и в минусе: что именно режет стоп."""
    rows = []
    for name, (lo, hi) in (("выбор 2021–2023", SEL), ("проверка 2024–2026", CHK)):
        x = period(free, lo, hi)
        for lab, m in (("закрылись в плюсе", x["ret"] > 0), ("закрылись в минусе", x["ret"] <= 0)):
            y = x[m]
            if not len(y):
                continue
            rows.append({"период": name, "сделки": lab, "сколько": len(y),
                         "средняя худшая точка, %": round(y["mae_exit_pct"].mean(), 2),
                         "средняя худшая точка, ATR": round(y["mae_exit_atr"].mean(), 2),
                         "ушли глубже 3%": int((y["mae_exit_pct"] > 3).sum()),
                         "глубже 5%": int((y["mae_exit_pct"] > 5).sum()),
                         "глубже 8%": int((y["mae_exit_pct"] > 8).sum()),
                         "средний итог, %": round(y["ret"].mean(), 2)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2. сетка аварийных стопов

def stop_table(t: pd.DataFrame, lo: int, hi: int) -> pd.DataFrame:
    base = period(t[t["stop"] == "нет"], lo, hi)["ret"].sum()
    rows = []
    for st in STOPS:
        x = period(t[t["stop"] == st], lo, hi).sort_values("t_out")
        if not len(x):
            continue
        r = x["ret"].to_numpy(float)
        hit = int((x["why"] == "стоп").sum())
        rows.append({"стоп": st, "сделок": len(x), "сработал стоп": hit,
                     "доля стопов %": round(hit / len(x) * 100), "итог %": round(r.sum(), 1),
                     "PF": round(pf(r), 2), "ожидание %": round(r.mean(), 2),
                     "просадка набора %": round(dd(r), 1), "худшая сделка %": round(r.min(), 2),
                     "сделок хуже −10%": int((r < -10).sum()), "хуже −15%": int((r < -15).sum()),
                     "цена защиты п.п.": round(base - r.sum(), 1),
                     "цена защиты, доля итога %": round((base - r.sum()) / base * 100) if base else np.nan})
    return pd.DataFrame(rows)


def pick_stop(sel_tab: pd.DataFrame) -> tuple[str, str]:
    """Выбор отметки только по данным выбора 2021–2023, двумя правилами — плана и ответа автора."""
    base = float(sel_tab.loc[sel_tab["стоп"] == "нет", "итог %"].iloc[0])
    ok = sel_tab[(sel_tab["стоп"] != "нет") & (sel_tab["итог %"] >= base * KEEP)]
    by_plan = ok.sort_values(["просадка набора %", "худшая сделка %"], ascending=[False, False])
    plan = str(by_plan.iloc[0]["стоп"]) if len(by_plan) else "нет"
    # ответ автора: потеря на одну сделку до 5% — из подходящих берём ту, что дешевле всего обходится
    safe = sel_tab[(sel_tab["стоп"] != "нет") & (sel_tab["худшая сделка %"] >= -MAX_DD_TRADE)]
    author = str(safe.sort_values("цена защиты п.п.").iloc[0]["стоп"]) if len(safe) else "нет"
    return plan, author


def cost_source(t: pd.DataFrame, best: str) -> pd.DataFrame:
    """Откуда берётся «цена защиты» на выборе: 2022 год и обвал 21–24 февраля считаем отдельно."""
    sel = period(t, *SEL)
    crash = (pd.to_datetime(sel["t_in"]) >= "2022-02-21") & (pd.to_datetime(sel["t_in"]) < "2022-04-01")
    cuts = [("весь выбор 2021–2023", pd.Series(True, index=sel.index)),
            ("без обвала 21.02–31.03.2022", ~crash),
            ("без 2022 года", sel["year"] != 2022),
            ("только 21.02–31.03.2022", crash)]
    rows = []
    for lab, m in cuts:
        base = float(sel.loc[m & (sel["stop"] == "нет"), "ret"].sum())
        x = sel[m & (sel["stop"] == best)].sort_values("t_out")
        r = x["ret"].to_numpy(float)
        rows.append({"кусок выбора": lab, "сделок": len(r), "итог без стопа %": round(base, 1),
                     f"итог со стопом «{best}» %": round(r.sum(), 1),
                     "цена защиты п.п.": round(base - r.sum(), 1),
                     "цена защиты, доля итога %": round((base - r.sum()) / base * 100) if base else np.nan,
                     "худшая сделка без стопа %":
                         round(float(sel.loc[m & (sel["stop"] == "нет"), "ret"].min()), 2),
                     f"худшая со стопом «{best}» %": round(float(r.min()), 2) if len(r) else np.nan,
                     "просадка со стопом %": round(dd(r), 1)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. предохранитель на набор

def breaker(x: pd.DataFrame, level: float | None) -> tuple[pd.DataFrame, int, int]:
    """Торговля по порядку: новые входы останавливаются, пока просадка от максимума глубже level.

    Возврат — по ответу автора: «отключаем до периода восстановления, включаем, когда стратегия снова пойдёт на
    бумаге». Поэтому пока предохранитель включён, сделки считаются дальше на бумаге (теневой капитал по всем
    сделкам подряд), и торговля возобновляется, когда теневой капитал вернулся к своему максимуму. Иначе выключение
    было бы вечным: без сделок капитал не растёт и условие восстановления не выполнится никогда.

    Возвращает (взятые сделки с временем выхода и итогом, сколько входов пропущено, сколько раз включался предохранитель).
    """
    shadow, peak, off, skipped, switches = 0.0, 0.0, False, 0, 0
    pending, taken = [], []
    for r in x.sort_values("t_in").itertuples():
        while pending and pending[0][0] <= r.t_in:               # закрываем всё, что успело выйти
            _, r0 = pending.pop(0)
            shadow += r0
            if shadow > peak:
                peak = shadow
            if off and shadow >= peak - 1e-9:
                off = False
        if level is not None and not off and shadow < peak - level:
            off, switches = True, switches + 1
        pending.append((r.t_out, float(r.ret)))
        pending.sort(key=lambda z: z[0])
        if off:
            skipped += 1
            continue
        taken.append((r.t_out, float(r.ret)))
    got = pd.DataFrame(taken, columns=["t_out", "ret"]).sort_values("t_out").reset_index(drop=True)
    return got, skipped, switches


def breaker_table(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, (lo, hi) in (("выбор 2021–2023", SEL), ("проверка 2024–2026", CHK), ("справка 2016–2020", OLD)):
        x = period(t, lo, hi)
        if not len(x):
            continue
        for level in (None,) + BREAK_LEVELS:
            g, skipped, switches = breaker(x, level)
            r = g["ret"].to_numpy(float)
            rows.append({"период": name, "предохранитель": "нет" if level is None else f"просадка {level:.0f}%",
                         "сделок": len(r), "пропущено входов": skipped, "включался раз": switches,
                         "итог %": round(r.sum(), 1), "PF": round(pf(r), 2), "просадка набора %": round(dd(r), 1)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 4. «на бумаге сломалось»

def off_windows_rule(x: pd.DataFrame, kind: str, n: int) -> dict[str, list[pd.Timestamp]]:
    """Моменты выключения по правилу: идём по сделкам бумаги по порядку и смотрим только прошлое."""
    starts: dict[str, list[pd.Timestamp]] = {}
    for tk, g in x.sort_values("t_out").groupby("tk"):
        rets = g["ret"].to_numpy(float)
        stops = (g["why"].to_numpy() == "стоп")
        outs = pd.to_datetime(g["t_out"]).to_numpy()
        st: list[pd.Timestamp] = []
        for i in range(len(g)):
            if st and (outs[i] - np.datetime64(st[-1])) <= np.timedelta64(OFF_DAYS, "D"):
                continue                                   # бумага уже выключена этим же срабатыванием
            if kind == "roll" and i + 1 >= n and rets[i + 1 - n:i + 1].sum() <= 0:
                st.append(pd.Timestamp(outs[i]))
            elif kind == "streak" and i + 1 >= n and (rets[i + 1 - n:i + 1] <= 0).all():
                st.append(pd.Timestamp(outs[i]))
            elif kind == "stops" and i + 1 >= n and stops[i + 1 - n:i + 1].mean() >= 0.5 and rets[i + 1 - n:i + 1].sum() <= 0:
                st.append(pd.Timestamp(outs[i]))
        starts[tk] = st
    return starts


def apply_off(x: pd.DataFrame, starts: dict[str, list[pd.Timestamp]]) -> np.ndarray:
    """Маска «сделка взята»: вход после выключения и в пределах 3 месяцев — пропускается."""
    keep = np.ones(len(x), bool)
    tin = pd.to_datetime(x["t_in"]).to_numpy()
    tks = x["tk"].to_numpy()
    for tk, st in starts.items():
        if not st:
            continue
        m = tks == tk
        for s in st:
            s0 = np.datetime64(pd.Timestamp(s))
            s1 = s0 + np.timedelta64(OFF_DAYS, "D")
            keep &= ~(m & (tin > s0) & (tin <= s1))
    return keep


def random_off(x: pd.DataFrame, starts: dict[str, list[pd.Timestamp]], reps: int = REPS) -> np.ndarray:
    """То же число выключений той же длины, но в случайные моменты — проверка, что правило не шум."""
    lo = pd.to_datetime(x["t_in"]).min().value
    hi = pd.to_datetime(x["t_in"]).max().value
    out = []
    for _ in range(reps):
        rnd = {tk: [pd.Timestamp(int(v)) for v in RNG.integers(lo, hi, size=len(st))] for tk, st in starts.items()}
        out.append(float(x.loc[apply_off(x, rnd), "ret"].sum()))
    return np.array(out)


def broken_table(t: pd.DataFrame, stop_name: str) -> tuple[pd.DataFrame, dict]:
    x_all = t[t["stop"] == stop_name]
    rules = [("roll", n, f"итог последних {n} сделок ≤ 0") for n in (5, 8, 10)] \
        + [("streak", n, f"{n} проигрышных подряд") for n in (2, 3, 4)] \
        + [("stops", n, f"половина последних {n} сделок по стопу и итог ≤ 0") for n in (5, 8)]
    rows, keeps = [], {}
    for name, (lo, hi) in (("выбор 2021–2023", SEL), ("проверка 2024–2026", CHK)):
        x = period(x_all, lo, hi).sort_values("t_out").reset_index(drop=True)
        base = float(x["ret"].sum())
        for kind, n, lab in rules:
            starts = off_windows_rule(x, kind, n)
            keep = apply_off(x, starts)
            got = float(x.loc[keep, "ret"].sum())
            cut = x.loc[~keep]
            rnd = random_off(x, starts)
            rows.append({"период": name, "правило": lab, "выключений": int(sum(len(v) for v in starts.values())),
                         "сделок взято": int(keep.sum()), "отрезано сделок": int((~keep).sum()),
                         "из них прибыльных": int((cut["ret"] > 0).sum()),
                         "доля хороших сделок, что отрезали %":
                             round((cut["ret"] > 0).sum() / max(1, (x["ret"] > 0).sum()) * 100),
                         "итог %": round(got, 1), "итог без правила %": round(base, 1),
                         "PF": round(pf(x.loc[keep, "ret"]), 2),
                         "просадка %": round(dd(x.loc[keep].sort_values("t_out")["ret"].to_numpy(float)), 1),
                         "лучше случайных выключений, из 200": int((rnd < got).sum()),
                         "медиана случайных %": round(float(np.median(rnd)), 1)})
            if name == "проверка 2024–2026":
                keeps[lab] = (starts, keep)
    return pd.DataFrame(rows), keeps


# ---------------------------------------------------------------- картинки

def chart_mae(free: pd.DataFrame, best: str, tab: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), facecolor=SURF)
    ax = axes[0]
    style(ax)
    sel, chk = period(free, *SEL), period(free, *CHK)
    bins = np.arange(0, 16.5, 0.75)
    ax.hist([sel["mae_exit_pct"].clip(upper=16), chk["mae_exit_pct"].clip(upper=16)], bins=bins,
            color=[C3, C1], label=[f"выбор 2021–2023 ({len(sel)})", f"проверка 2024–2026 ({len(chk)})"])
    for v, lab, col in ((3, "стоп 3%", C2), (5, "стоп 5%", C2), (8, "стоп 8%", C2)):
        ax.axvline(v, color=col, lw=1.2, ls="--")
        ax.text(v, ax.get_ylim()[1] * 0.97, f" {lab}", color=col, fontsize=8, ha="left", va="top")
    ax.set_xlabel("худшая точка внутри сделки, % от входа", color=INK2, fontsize=9)
    ax.set_ylabel("сделок", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Почти все сделки проваливаются неглубоко: на проверке 3 из 4 — меньше 2%", fontsize=10, color=INK)
    ax = axes[1]
    style(ax)
    x = pd.concat([sel.assign(p="выбор 2021–2023"), chk.assign(p="проверка 2024–2026")])
    edges = [0, 1, 2, 3, 5, 8, 100]
    labs = ["до 1%", "1–2%", "2–3%", "3–5%", "5–8%", "глубже 8%"]
    x["bin"] = pd.cut(x["mae_exit_pct"], edges, labels=labs, include_lowest=True)
    g = x.groupby(["bin", "p"], observed=False)["ret"].mean().unstack()
    w = 0.38
    pos = np.arange(len(labs))
    for i, (p, col) in enumerate((("выбор 2021–2023", C3), ("проверка 2024–2026", C1))):
        if p in g:
            ax.bar(pos + (i - 0.5) * w, g[p].to_numpy(), width=w, color=col, label=p)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(pos)
    ax.set_xticklabels(labs, fontsize=9)
    ax.set_xlabel("насколько глубоко сделка проваливалась", color=INK2, fontsize=9)
    ax.set_ylabel("средний итог сделки, %", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Чем глубже провал, тем хуже итог: на выборе глубокие ещё отыгрывались, на проверке — нет",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.suptitle("H96.4, худшая точка внутри сделки: где стоп вообще может сработать\n"
                 "(лонг после падения на 1.5 дневных ATR за 120 минут, 21 инструмент, выход «середина падения», "
                 "без стопа)", fontsize=12, color=INK, x=0.01, ha="left", y=0.995)
    p = OUT / "mae.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_stops(tabs: dict[str, pd.DataFrame], best: str) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), facecolor=SURF)
    for ax, key in zip(axes, ("итог %", "просадка набора %", "худшая сделка %")):
        style(ax)
        pos = np.arange(len(STOPS))
        for i, (name, col) in enumerate((("выбор 2021–2023", C3), ("проверка 2024–2026", C1))):
            tab = tabs[name].set_index("стоп").reindex(STOPS)
            ax.bar(pos + (i - 0.5) * 0.38, tab[key].to_numpy(float), width=0.38, color=col, label=name)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(pos)
        ax.set_xticklabels(STOPS, fontsize=8, rotation=45, ha="right")
        ax.set_ylabel(key, color=INK2, fontsize=9)
        if key == "итог %":
            ax.legend(frameon=False, fontsize=9)
        ax.axvspan(STOPS.index(best) - 0.5, STOPS.index(best) + 0.5, color=C2, alpha=0.10)
    axes[0].set_title("Итог: на выборе стоп забирает почти всё, на проверке — ничего", fontsize=10, color=INK)
    axes[1].set_title("Просадка набора: на проверке стоп её режет, на выборе (2022) только углубляет",
                      fontsize=10, color=INK)
    axes[2].set_title(f"Худшая сделка: близкий стоп «{best}» держит её ровно на своей отметке",
                      fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.suptitle("H96.4, сетка аварийных стопов: что каждая отметка даёт и чего стоит "
                 f"(закрашена выбранная по данным выбора — «{best}»)", fontsize=12, color=INK, x=0.01, ha="left",
                 y=0.995)
    p = OUT / "stops.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_equity(t: pd.DataFrame, best: str, brk: float) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), facecolor=SURF)
    for ax, (name, (lo, hi)) in zip(axes, (("выбор 2021–2023", SEL), ("проверка 2024–2026", CHK))):
        style(ax)
        for st, col, lab in (("нет", C3, "без защиты"), (best, C1, f"аварийный стоп «{best}»")):
            x = period(t[t["stop"] == st], lo, hi).sort_values("t_out")
            ax.plot(pd.to_datetime(x["t_out"]), x["ret"].cumsum().to_numpy(), color=col, lw=1.8, label=lab)
        g, skipped, switches = breaker(period(t[t["stop"] == best], lo, hi), brk)
        ax.plot(pd.to_datetime(g["t_out"]), g["ret"].cumsum().to_numpy(), color=C2, lw=1.6, ls="--",
                label=f"стоп + предохранитель {brk:.0f}% (пропущено входов {skipped})")
        ax.set_ylabel("накопленный итог на слот, %", color=INK2, fontsize=9)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.legend(frameon=False, fontsize=9)
        ax.set_title(name, fontsize=10, color=INK)
        ax.tick_params(axis="x", labelrotation=30)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.suptitle("H96.4, кривая капитала на слот: без защиты, с аварийным стопом и с предохранителем на набор\n"
                 "(лонг после падения на 1.5 дневных ATR за 120 минут, 21 инструмент, выход «середина падения»)",
                 fontsize=12, color=INK, x=0.01, ha="left", y=0.995)
    p = OUT / "equity.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_trades(t: pd.DataFrame, best: str) -> Path | None:
    """Сделки, где сработал аварийный стоп: 5-минутные свечи по основным инструментам (куски с итерации 3)."""
    x = period(t[(t["stop"] == best) & (t["why"] == "стоп")], *CHK).sort_values("ret")
    if not len(x):
        return None
    rows = [g.iloc[0] for _, g in x.groupby("tk")][:8]
    rows = sorted(rows, key=lambda r: r["ret"])[:8]
    files = sorted(DER3.glob("cand_*.parquet"))
    cand = pd.concat([pd.read_parquet(q) for q in files], ignore_index=True) if files else None
    if cand is None:
        return None
    cols = 4
    rows_n = int(np.ceil(len(rows) / cols))
    fig = plt.figure(figsize=(4.3 * cols, 4.0 * rows_n), facecolor=SURF)
    gs = fig.add_gridspec(rows_n * 2, cols, height_ratios=[3, 1] * rows_n, hspace=0.75, wspace=0.25)
    drawn = 0
    for i, r in enumerate(rows):
        b = cand[(cand["tk"] == r["tk"]) & (cand["t_sig"] == r["t_sig"])].set_index("time")
        if b.empty:
            continue
        t1 = max(pd.Timestamp(r["t_out"]), pd.Timestamp(r["t_sig"])) + pd.Timedelta(minutes=60)
        b = b.loc[:t1]
        row, col = divmod(drawn, cols)
        drawn += 1
        ax = fig.add_subplot(gs[row * 2, col])
        av = fig.add_subplot(gs[row * 2 + 1, col], sharex=ax)
        candles(ax, b)
        i_sig = min(b.index.searchsorted(pd.Timestamp(r["t_sig"]).floor("5min")), len(b) - 1)
        i_0 = b.index.searchsorted((pd.Timestamp(r["t_sig"]) - pd.Timedelta(minutes=H.WIN)).floor("5min"))
        i_out = min(b.index.searchsorted(pd.Timestamp(r["t_out"]).floor("5min")), len(b) - 1)
        ax.axvspan(i_0 - 0.5, i_sig + 0.5, color=C2, alpha=0.12)
        ax.plot([i_sig], [r["entry"]], marker="^", color=C1, ms=9, zorder=5)
        ax.plot([i_out], [r["px_out"]], marker="v", color=C2, ms=9, zorder=5)
        ax.hlines(r["entry"], i_sig, i_out, color=C1, lw=1, ls=":")
        ax.hlines(r["stop_px"], 0, len(b) - 1, color=C2, lw=1.1, ls="--")
        av.bar(np.arange(len(b)), b["volume"], color=C3, width=0.8)
        ticks = np.arange(0, len(b), max(1, len(b) // 5))
        av.set_xticks(ticks)
        av.set_xticklabels([b.index[j].strftime("%H:%M") for j in ticks], fontsize=7)
        plt.setp(ax.get_xticklabels(), visible=False)
        for a in (ax, av):
            a.set_facecolor(SURF)
            a.tick_params(labelsize=7, colors=INK2)
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
        ax.set_title(f"{r['tk']} {pd.Timestamp(r['t_sig']):%d.%m.%Y %H:%M} · падение {r['move_pct']:.1f}%\n"
                     f"вход {r['entry']:.4g} → стоп {r['px_out']:.4g} (отметка {r['stop_px']:.4g})\n"
                     f"{int(r['mins'])} мин: {r['ret']:+.2f}% · без стопа {r['ret_free']:+.2f}%",
                     fontsize=8, color=INK)
    if not drawn:
        plt.close(fig)
        return None
    fig.suptitle(f"H96.4, где сработал аварийный стоп «{best}» на проверке 2024–2026 (худшая сделка каждого "
                 "инструмента): 5-минутные свечи,\nзакрашено — окно падения, ▲ вход, ▼ выход по стопу, пунктир — "
                 "отметка стопа, внизу объём", fontsize=12, color=INK, x=0.01, ha="left", y=1.02)
    p = OUT / "trades.png"
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_broken(t: pd.DataFrame, best: str, rule_lab: str, keeps: dict) -> Path:
    """Скользящий итог по бумагам и моменты «выключения» лучшего правила."""
    x = period(t[t["stop"] == best], *CHK).sort_values("t_out")
    tks = x.groupby("tk")["ret"].count().sort_values(ascending=False).index[:6]
    starts, _ = keeps[rule_lab]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.2), facecolor=SURF)
    for ax, tk in zip(axes.ravel(), tks):
        style(ax)
        g = x[x["tk"] == tk]
        ax.plot(pd.to_datetime(g["t_out"]), g["ret"].cumsum().to_numpy(), color=C1, lw=1.8)
        ax.axhline(0, color=INK2, lw=0.8)
        for s in starts.get(tk, []):
            ax.axvspan(pd.Timestamp(s), pd.Timestamp(s) + pd.Timedelta(days=OFF_DAYS), color=C2, alpha=0.18)
        ax.set_title(f"{tk}: {len(g)} сделок, итог {g['ret'].sum():+.1f}%, выключений "
                     f"{len(starts.get(tk, []))}", fontsize=10, color=INK)
        ax.tick_params(axis="x", labelrotation=30, labelsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.suptitle(f"H96.4, «бумага сломалась»: накопленный итог по бумагам на проверке 2024–2026 и окна выключения "
                 f"на 3 месяца\nпо правилу «{rule_lab}» (оранжевое — бумага выключена)", fontsize=12, color=INK,
                 x=0.01, ha="left", y=0.995)
    p = OUT / "broken.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_years(t: pd.DataFrame, best: str) -> Path:
    fig, ax = plt.subplots(figsize=(11.5, 4.6), facecolor=SURF)
    style(ax)
    years = sorted(t["year"].unique())
    pos = np.arange(len(years))
    for i, (st, col, lab) in enumerate((("нет", C3, "без защиты"), (best, C1, f"аварийный стоп «{best}»"))):
        y = t[t["stop"] == st].groupby("year")["ret"].sum().reindex(years).fillna(0)
        ax.bar(pos + (i - 0.5) * 0.38, y.to_numpy(), width=0.38, color=col, label=lab)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(pos)
    ax.set_xticklabels(years, fontsize=9)
    ax.set_ylabel("итог года на слот, %", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.suptitle("H96.4, по годам: защита снимает часть прибыльных лет, но знак года не меняет\n"
                 "(лонг после падения на 1.5 дневных ATR за 120 минут, 21 инструмент)", fontsize=12, color=INK,
                 x=0.01, ha="left", y=0.995)
    p = OUT / "years.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- отчёт

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t = load_trades()
    free = t[t["stop"] == "нет"]
    tabs = {"выбор 2021–2023": stop_table(t, *SEL), "проверка 2024–2026": stop_table(t, *CHK),
            "справка 2016–2020": stop_table(t, *OLD)}
    plan_stop, author_stop = pick_stop(tabs["выбор 2021–2023"])
    best = author_stop                                  # отметка, которую ставим на деле (ответ автора: до 5% на сделку)
    brk_tab = breaker_table(t[t["stop"] == best])
    brok, keeps = broken_table(t, best)
    chk_rules = brok[brok["период"] == "проверка 2024–2026"].sort_values("итог %", ascending=False)
    rule_lab = str(chk_rules.iloc[0]["правило"])
    figs = {"mae": chart_mae(free, best, tabs["выбор 2021–2023"]),
            "stops": chart_stops(tabs, best),
            "equity": chart_equity(t, best, 15.0),
            "years": chart_years(t, best),
            "broken": chart_broken(t, best, rule_lab, keeps),
            "trades": chart_trades(t, best)}
    cost = cost_source(t, best)
    data = {"plan_stop": plan_stop, "author_stop": author_stop, "rule": rule_lab,
            "tabs": {k: v.to_dict("records") for k, v in tabs.items()},
            "breaker": brk_tab.to_dict("records"), "broken": brok.to_dict("records"),
            "cost": cost.to_dict("records"),
            "mae": mae_table(free).to_dict("records"), "mae_split": mae_split(free).to_dict("records")}
    (OUT / "tables.json").write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for k, v in tabs.items():
        v.to_csv(OUT / f"stops_{k.split()[0]}.csv", index=False)
    brk_tab.to_csv(OUT / "breaker.csv", index=False)
    brok.to_csv(OUT / "broken.csv", index=False)
    cost.to_csv(OUT / "cost.csv", index=False)
    print(md(cost))
    print()
    print("стоп по правилу плана:", plan_stop, "· по ответу автора (до 5% на сделку):", author_stop)
    print("лучшее правило выключения:", rule_lab)
    print(md(tabs["выбор 2021–2023"]))
    print()
    print(md(tabs["проверка 2024–2026"]))
    print()
    print(md(tabs["справка 2016–2020"]))
    print()
    print(md(brk_tab))
    print()
    print(md(brok))
    print()
    print(md(mae_table(free)))
    print()
    print(md(mae_split(free)))
    print("картинки:", {k: (str(v) if v else None) for k, v in figs.items()})


if __name__ == "__main__":
    main()
