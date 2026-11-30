"""H94.2 «Следование за резким изменением цены»: таблицы, графики и отчёт по сделкам из scripts/h94_2_follow.py.

Периоды (ответ автора на вопрос 2 плана): выбор 2021–2023, проверка 2024–2026; 2016–2020 — для справки.

Варианты правила выбираются только по данным выбора, двумя способами (оба назначены до взгляда на проверку):
  * как в H96 — среди прошедших фильтры (сделок ≥ 30, итог без двух лучших > 0, итог без 2022 года > 0, лет выбора
    в плюсе ≥ 2) берём лучший по PF;
  * устойчивый выбор — то же, но лучший по t-статистике средней сделки (учитывает число сделок, а не только PF).
Критерий плана проверяется на 2024–2026 для выбранного варианта: PF > 1.1, итог без двух лучших > 0, сделок ≥ 30,
лучше случайных входов. Отдельно показано семейство порога 1% за 5 минут — оно критерий проходит, но выбором его не
достать (это наблюдение по всему перебору вариантов, то есть кандидат на отдельную проверку, а не готовая стратегия).

    python scripts/h94_2_report.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import h94_2_follow as F  # noqa: E402
import h96_crash_buy as H96  # noqa: E402
from h96_report import INK, INK2, SURF, C1, C2, C3, candles, md, metrics, style  # noqa: E402

ROOT = F.ROOT
DER, OUT = F.DER, F.OUT
SEL, CHK, PRE = (2021, 2023), (2024, 2026), (2016, 2020)
COST, COST2 = F.COST, 0.10
S42 = {"LKOH": "lkoh_lo__impulse_6_3_long", "GAZP": "gazp_lo__impulse_6_3_long", "SBER": "sber_lo__impulse_6_3_long"}
LEVERS = (1, 5, 10, 50, 100)
FAM = {"окно": 5, "порог": "1%", "стоп": "нет", "выход": "закрытие дня"}      # семейство, проходящее критерий
PERIODS = (("2016–2020", PRE), ("2021–2023", SEL), ("2024–2026", CHK))


def period(d: pd.DataFrame, lo: int, hi: int, drop2022: bool = False) -> pd.DataFrame:
    x = d[(d["year"] >= lo) & (d["year"] <= hi)]
    return x[x["year"] != 2022] if drop2022 else x


def sd(n) -> str:
    """«42 сделки», «77 сделок» — чтобы в тексте отчёта не было «42 сделок»."""
    n = int(n)
    last, two = n % 10, n % 100
    word = "сделок" if 11 <= two <= 14 or last == 0 or last >= 5 else ("сделка" if last == 1 else "сделки")
    return f"{n} {word}"


def tstat(x: pd.Series) -> float:
    return float(x.mean() / x.sem()) if len(x) > 2 and x.sem() > 0 else np.nan


def load_main(cost: float = COST) -> pd.DataFrame:
    """Все варианты правила по бумаге автора (все бумаги целиком в память не помещаются)."""
    t = pd.read_parquet(DER / f"{F.MAIN}.parquet")
    t["ret"] = t["gross"] - cost
    return t


def load_variant(key: dict, cost: float = COST) -> pd.DataFrame:
    """Один вариант правила по всем бумагам — отбор на уровне файла."""
    flt = [("win", "==", int(key["окно"])), ("thr", "==", key["порог"]), ("stop", "==", key["стоп"]),
           ("exit", "==", key["выход"])]
    t = pd.concat([pd.read_parquet(p, filters=flt) for p in sorted(DER.glob("[A-Z]*.parquet"))], ignore_index=True)
    t["ret"] = t["gross"] - cost
    return t


def sub(d: pd.DataFrame, key: dict, dr: int = 1) -> pd.DataFrame:
    return d[(d["win"] == key["окно"]) & (d["thr"] == key["порог"]) & (d["stop"] == key["стоп"]) &
             (d["exit"] == key["выход"]) & (d["dir"] == dr)]


def name_of(key: dict) -> str:
    return (f"окно {int(key['окно'])} мин · порог {key['порог']} · стоп {key['стоп']} · выход {key['выход']}")


# ---------------------------------------------------------------- 1. форма крупных ходов (вопрос автора)

def shape_tables() -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    legs = pd.read_parquet(DER / f"shape_{F.MAIN}.parquet")
    bg = np.load(DER / f"bg_{F.MAIN}.npz")
    rows = []
    for win in F.WINS:
        b, v = bg[f"m{win}"], legs[f"m{win}"].dropna()
        rows.append({"окно": f"{win} минут", "крупных ходов": len(v),
                     "начало хода, медиана %": round(float(v.median()), 3),
                     "начало хода, среднее %": round(float(v.mean()), 3),
                     "обычный отрезок, медиана %": round(float(np.median(b)), 3),
                     "во сколько раз сильнее обычного": round(float(v.median() / np.median(b)), 1),
                     "это процентиль обычных": round(float((b < v.median()).mean() * 100), 1),
                     "верхний 1% обычных, от %": round(float(np.quantile(b, 0.99)), 3),
                     "доля начал в верхнем 1% обычных %": round(float((v > np.quantile(b, 0.99)).mean() * 100)),
                     "доля начал в верхнем 0.1% обычных %": round(float((v > np.quantile(b, 0.999)).mean() * 100)),
                     "начало хода в долях ATR, медиана": round(float(legs[f"m{win}_atr"].dropna().median()), 3)})
    shp = pd.DataFrame(rows)
    legs = legs.assign(per=np.where(legs["year"] <= 2020, "2016–2020",
                                    np.where(legs["year"] <= 2023, "2021–2023", "2024–2026")))
    byper = legs.groupby("per").agg(**{"ходов": ("leg_pct", "size"),
                                       "размер хода, медиана %": ("leg_pct", lambda s: round(s.abs().median(), 2)),
                                       "длина хода, медиана минут": ("mins", "median"),
                                       "первые 5 минут, медиана %": ("m5", "median"),
                                       "первые 10 минут, медиана %": ("m10", "median")}).round(3).reset_index()
    byper = byper.rename(columns={"per": "период"})

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), facecolor=SURF)
    ax = axes[0]
    style(ax)
    b = bg["m5"]
    b = b[np.isfinite(b)]
    v = legs["m5"].dropna()
    bins = np.linspace(0, 1.5, 70)
    ax.hist(np.clip(b, 0, 1.5), bins=bins, color=C3, log=True, label=f"любые 5 минут ({len(b) / 1e6:.1f} млн)")
    ax.hist(np.clip(v, 0, 1.5), bins=bins, color=C1, log=True, alpha=0.9,
            label=f"первые 5 минут крупных ходов ({len(v)})")
    ax.axvline(float(np.quantile(b, 0.99)), color=C2, lw=1.4, ls="--", label="верхний 1% обычных пятиминуток")
    ax.set_xlabel("ход за 5 минут, % (обрезано на 1.5)", color=INK2, fontsize=9)
    ax.set_ylabel("сколько раз (шкала логарифмическая)", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5)
    ax = axes[1]
    style(ax)
    x = np.arange(4)
    vals, labs, cols = [], [], []
    for win in F.WINS:
        vals += [float(np.median(bg[f"m{win}"])), float(legs[f"m{win}"].dropna().median())]
        labs += [f"{win} мин\nобычный отрезок", f"{win} мин\nначало крупного хода"]
        cols += [C3, C1]
    ax.bar(x, vals, color=cols, width=0.62)
    for xi, val in zip(x, vals):
        ax.text(xi, val + 0.012, f"{val:.3f}%", ha="center", fontsize=9, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylabel("ход за окно, медиана %", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    r5 = shp.loc[0]
    fig.suptitle(f"H94.2, вопрос автора: первые минуты крупных ходов ЛУКОЙЛа (от {F.BIG:g}%, {len(legs)} ходов "
                 f"2016–2026) резче обычных в {r5['во сколько раз сильнее обычного']:g} раза,\nно «не бывает в другие "
                 f"периоды» — не про них: медиана начала хода — это всего "
                 f"{r5['это процентиль обычных']:.0f}-й процентиль обычных пятиминуток,\nи лишь "
                 f"{r5['доля начал в верхнем 1% обычных %']:.0f}% крупных ходов начинаются рывком из верхнего 1%",
                 fontsize=11.5, color=INK, x=0.01, ha="left", y=0.995)
    p = OUT / "shape.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return shp, byper, p


# ---------------------------------------------------------------- 2. признак

def feature_chart() -> tuple[pd.DataFrame, Path]:
    f = pd.read_parquet(DER / f"feat_{F.MAIN}.parquet")
    dec = f[f["корзина"].str.isdigit()].copy()
    dec["корзина"] = dec["корзина"].astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), facecolor=SURF)
    for ax, win in zip(axes, F.WINS):
        style(ax)
        d = dec[dec["win"] == win]
        for (per, g), col in zip(d.groupby("период"), (C3, C1, C2)):
            g = g.sort_values("корзина")
            ax.plot(g["корзина"], g["вперёд закрытие дня %"], marker="o", ms=4, lw=1.8, color=col,
                    label=f"{per} ({int(g['минут'].sum() / 1000)} тыс. минут)")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(range(1, 11))
        ax.set_title(f"окно {win} минут", fontsize=10.5, color=INK2)
        ax.set_xlabel("корзина силы рывка: 1 — сильнее всего вниз, 10 — вверх", color=INK2, fontsize=9)
        ax.set_ylabel("ход цены до закрытия дня, % (среднее)", color=INK2, fontsize=9)
        ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.suptitle("H94.2, признак «сила рывка» по всем минутам ЛУКОЙЛа: 10 корзин хода за 5 и 10 минут (в долях "
                 "дневного ATR) и ход цены до закрытия дня.\nЕсли бы рывок «продолжался», линия шла бы слева вниз, "
                 "справа вверх; вместо этого она задрана с двух концов — после сильного падения цена к закрытию "
                 "отскакивает\n(это H96), а после сильного взлёта добавляет совсем немного, и только в 2021–2023",
                 fontsize=11.5, color=INK, x=0.01, ha="left", y=0.995)
    p = OUT / "feature.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return f[~f["корзина"].str.isdigit()].drop(columns=["tk"]).round(3), p


# ---------------------------------------------------------------- 3. варианты и выбор

def variant_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (win, thr, st, ex), g in d.groupby(["win", "thr", "stop", "exit"], observed=True):
        s, c, pr = period(g, *SEL), period(g, *CHK), period(g, *PRE)
        ms, mc, m22, mp = metrics(s), metrics(c), metrics(period(g, *SEL, drop2022=True)), metrics(pr)
        yr = s.groupby("year")["ret"].sum()
        rows.append({"окно": win, "порог": thr, "стоп": st, "выход": ex,
                     "сделок выбор": ms.get("сделок", 0), "итог выбор %": ms.get("итог %", 0),
                     "PF выбор": ms.get("PF", np.nan), "t выбор": round(tstat(s["ret"]), 2),
                     "без 2 лучших выбор %": ms.get("без 2 лучших %", 0),
                     "лет выбора в плюсе": int((yr > 0).sum()), "выбор без 2022 %": m22.get("итог %", 0),
                     "сделок проверка": mc.get("сделок", 0), "итог проверка %": mc.get("итог %", 0),
                     "PF проверка": mc.get("PF", np.nan), "t проверка": round(tstat(c["ret"]), 2),
                     "без 2 лучших проверка %": mc.get("без 2 лучших %", 0),
                     "просадка проверка %": mc.get("просадка %", 0),
                     "сделок 2016–2020": mp.get("сделок", 0), "итог 2016–2020 %": mp.get("итог %", 0),
                     "PF 2016–2020": mp.get("PF", np.nan)})
    return pd.DataFrame(rows)


def pick(vt: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    ok = vt[(vt["сделок выбор"] >= 30) & (vt["без 2 лучших выбор %"] > 0) & (vt["выбор без 2022 %"] > 0) &
            (vt["лет выбора в плюсе"] >= 2)]
    by_pf = ok.sort_values("PF выбор", ascending=False).iloc[0]
    by_t = ok.sort_values("t выбор", ascending=False).iloc[0]
    return by_pf, by_t, ok


def chart_variants(vt: pd.DataFrame, picks: list[pd.Series]) -> tuple[Path, float, int]:
    v = vt[(vt["сделок выбор"] >= 30) & (vt["сделок проверка"] >= 30)].copy()
    rho = float(v["PF выбор"].corr(v["PF проверка"], method="spearman"))
    passed = int(((vt["PF проверка"] > 1.1) & (vt["без 2 лучших проверка %"] > 0) &
                  (vt["сделок проверка"] >= 30)).sum())
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), facecolor=SURF)
    ax = axes[0]
    style(ax)
    ax.scatter(v["PF выбор"].clip(upper=5), v["PF проверка"].clip(upper=5), s=26, color=C3, alpha=0.7,
               label=f"вариант правила ({len(v)} шт.)")
    for p_, lab, mk in zip(picks, ("выбран по PF", "выбран по устойчивости"), ("*", "D")):
        ax.scatter([min(p_["PF выбор"], 5)], [min(p_["PF проверка"], 5)], s=130 if mk == "*" else 55, marker=mk,
                   color=C2, zorder=5, label=lab)
    ax.axhline(1.1, color=C2, lw=1.1, ls="--")
    ax.axvline(1, color=INK2, lw=0.9)
    ax.axhline(1, color=INK2, lw=0.9)
    ax.set_xlabel("PF на выборе 2021–2023 (обрезано на 5)", color=INK2, fontsize=9)
    ax.set_ylabel("PF на проверке 2024–2026", color=INK2, fontsize=9)
    ax.set_title(f"ранговая связь PF выбор → проверка {rho:+.2f}", fontsize=10.5, color=INK2)
    ax.legend(frameon=False, fontsize=8.5)
    ax = axes[1]
    style(ax)
    top = vt[vt["сделок выбор"] >= 30].sort_values("PF выбор", ascending=False).head(12).iloc[::-1]
    y = np.arange(len(top))
    ax.barh(y + 0.2, top["PF выбор"].clip(upper=7), 0.4, color=C3, label="выбор 2021–2023 (обрезано на 7)")
    ax.barh(y - 0.2, top["PF проверка"], 0.4, color=C1, label="проверка 2024–2026")
    ax.axvline(1, color=INK2, lw=0.9)
    ax.axvline(1.1, color=C2, lw=1.2, ls="--", label="порог плана PF 1.1")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{int(r['окно'])} мин · {r['порог']} · стоп {r['стоп']} · {r['выход']} "
                        f"({r['сделок выбор']}/{r['сделок проверка']} сд.)" for _, r in top.iterrows()], fontsize=8)
    ax.set_xlabel("PF (прибыль к убытку)", color=INK2, fontsize=9)
    ax.set_title("12 лучших по выбору — и что с ними на проверке", fontsize=10.5, color=INK2)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.suptitle(f"H94.2, лонг на ЛУКОЙЛе: лучшие на выборе настройки на проверке садятся к единице — "
                 f"у 12 лучших по PF выбора PF проверки {top['PF проверка'].min():.2f}–{top['PF проверка'].max():.2f}"
                 f"\n(показаны варианты, где в оба периода не меньше 30 сделок; критерий проверки прошли {passed} "
                 f"вариантов из {len(vt)} — при таком переборе это ожидаемо и само по себе ничего не доказывает)",
                 fontsize=11.5, color=INK, x=0.01, ha="left", y=0.995)
    p = OUT / "variants.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p, rho, passed


# ---------------------------------------------------------------- 4. годы

def chart_years(a: pd.DataFrame, b: pd.DataFrame, names: tuple[str, str]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=SURF)
    for ax, d, nm in zip(axes, (a, b), names):
        style(ax)
        g = d.groupby("year")["ret"].agg(["sum", "size"]).reindex(range(2016, 2027)).fillna(0)
        top = float(max(g["sum"].max() * 1.3, 5))
        ax.bar(g.index.astype(str), g["sum"], color=[C1 if v >= 0 else C2 for v in g["sum"]], width=0.65)
        for xi, (val, n) in enumerate(zip(g["sum"], g["size"])):
            ax.text(xi, val + top * 0.03 if val >= 0 else val - top * 0.1, f"{val:+.0f}\n{int(n)}", ha="center",
                    fontsize=7.5, color=INK2)
        ax.axhline(0, color=INK2, lw=0.9)
        lo = float(min(g["sum"].min() * 1.5, -top * 0.3))
        ax.set_ylim(lo, top * 1.2)
        ax.axvspan(4.5, 7.5, color=C3, alpha=0.12)
        ax.text(6, lo * 0.8, "выбор", ha="center", fontsize=8.5, color=INK2)
        ax.text(9, lo * 0.8, "проверка", ha="center", fontsize=8.5, color=INK2)
        ax.set_ylabel("итог года, % на один слот", color=INK2, fontsize=9)
        ax.set_title(nm, fontsize=10, color=INK2)
        ax.tick_params(axis="x", labelrotation=60)
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.suptitle("H94.2 по годам (над столбиком — итог года и число сделок): у выбранного правила ровного ряда нет, "
                 "а у семейства порога 1% весь большой плюс —\n2022 год; в 2016–2020 оба правила около нуля",
                 fontsize=11.5, color=INK, x=0.01, ha="left", y=0.995)
    p = OUT / "years.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 5. плечи (замечание автора)

def chart_lever(sel: pd.DataFrame, nm: str) -> tuple[pd.DataFrame, Path]:
    rows = []
    for name, (lo, hi) in (("выбор 2021–2023", SEL), ("проверка 2024–2026", CHK)):
        x = period(sel, lo, hi).sort_values("t_out")
        r = x["ret"].to_numpy() / 100
        if not len(r):
            continue
        for lev in LEVERS:
            eq = np.cumprod(np.maximum(1 + lev * r, 0))
            ruin = int(np.argmax(eq <= 0.01) + 1) if bool((eq <= 0.01).any()) else 0
            rows.append({"период": name, "плечо": lev, "сделок": len(r),
                         "итог со сложным процентом %": "счёт обнулился" if ruin else round((eq[-1] - 1) * 100, 1),
                         "худшая сделка, % счёта": round(float(r.min()) * 100 * lev, 1),
                         "просадка счёта %": round(float((eq / np.maximum.accumulate(eq) - 1).min() * 100), 1),
                         "обнулился на сделке №": ruin or ""})
    tab = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), facecolor=SURF)
    for ax, (name, (lo, hi)) in zip(axes, (("выбор 2021–2023", SEL), ("проверка 2024–2026", CHK))):
        style(ax)
        x = period(sel, lo, hi).sort_values("t_out")
        r = x["ret"].to_numpy() / 100
        for lev, col in zip(LEVERS, (C3, "#7aa6d8", C1, "#d8913a", C2)):
            eq = np.cumprod(np.maximum(1 + lev * r, 0))
            ax.plot(x["t_out"].to_numpy(), np.clip(eq, 1e-3, None), color=col, lw=1.6, label=f"плечо {lev}")
        ax.set_yscale("log")
        ax.axhline(1, color=INK2, lw=0.8)
        ax.set_title(name, fontsize=10.5, color=INK2)
        ax.set_ylabel("счёт, раз от начального (лог. шкала)", color=INK2, fontsize=9)
        ax.legend(frameon=False, fontsize=8.5)
        ax.tick_params(axis="x", labelrotation=20)
    worst = abs(float(sel["ret"].min()))
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.suptitle(f"H94.2, замечание автора про плечи до 100: плечо не делает правило лучше, оно растягивает и итог, "
                 f"и просадку.\nУ правила «{nm}» худшая сделка −{worst:.2f}% — плечо {int(100 / worst)} обнуляет счёт "
                 f"на ней одной (выход только на закрытии дня, стопа нет)", fontsize=11.5, color=INK, x=0.01,
                 ha="left", y=0.995)
    p = OUT / "lever.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return tab, p


# ---------------------------------------------------------------- 6. инструменты

def instruments(var: pd.DataFrame, key: dict) -> tuple[pd.DataFrame, Path]:
    sel = var[var["dir"] == 1]
    rows = []
    for tk, g in sel.groupby("tk", observed=True):
        for name, (lo, hi) in PERIODS:
            m = metrics(period(g, lo, hi))
            rows.append({"бумага": str(tk), "период": name, "сделок": m.get("сделок", 0),
                         "итог %": m.get("итог %", 0), "PF": m.get("PF", np.nan),
                         "на сделку %": m.get("ожидание %", np.nan)})
    tab = pd.DataFrame(rows)
    piv = tab.pivot(index="бумага", columns="период", values="на сделку %")
    fig, ax = plt.subplots(figsize=(11, 4.8), facecolor=SURF)
    style(ax)
    x = np.arange(len(piv))
    for i, (col, c) in enumerate(zip([p[0] for p in PERIODS], (C3, C1, C2))):
        ax.bar(x + (i - 1) * 0.27, piv[col].to_numpy(), 0.26, color=c, label=col)
    ax.axhline(0, color=INK2, lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(piv.index, fontsize=9)
    ax.set_ylabel("средний итог сделки, %", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    ok = int((piv["2024–2026"] > 0).sum())
    ax.set_title(f"H94.2, семейство порога 1% за 5 минут на других инструментах (лонг, выход на закрытии дня): "
                 f"на проверке 2024–2026 в плюсе {ok} из {len(piv)}\n({name_of(key)}; издержки {COST}% за круг)",
                 fontsize=11, color=INK, loc="left")
    p = OUT / "instruments.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return tab, p


# ---------------------------------------------------------------- 7. скептик

def pf_of(x: pd.Series) -> float:
    w, l = x[x > 0].sum(), -x[x <= 0].sum()
    return float(w / l) if l > 0 else np.inf


def chart_random(items: list[tuple[str, str, pd.DataFrame, str]]) -> tuple[Path, pd.DataFrame]:
    """items: (короткое имя, полное имя, сделки правила по ЛУКОЙЛу, тег файла случайных входов)."""
    specs = (("выбор 2021–2023", SEL, False), ("выбор без 2022 года", SEL, True), ("проверка 2024–2026", CHK, False))
    rows = []
    fig, axes = plt.subplots(len(items), 3, figsize=(13.5, 4.4 * len(items)), facecolor=SURF, squeeze=False)
    for r_i, (short, nm, trades, tag) in enumerate(items):
        rnd = pd.read_parquet(DER / f"rnd_{F.MAIN}_{tag}.parquet")
        rnd = rnd[rnd["dir"] == 1].copy()
        rnd["ret"] = rnd["gross"] - COST
        for c_i, (name, (lo, hi), d22) in enumerate(specs):
            ax = axes[r_i][c_i]
            style(ax)
            x = period(trades, lo, hi, d22)
            q = rnd[(rnd["year"] >= lo) & (rnd["year"] <= hi)]
            if d22:
                q = q[q["year"] != 2022]
            tot = q.groupby("rep")["ret"].sum()
            ours = float(x["ret"].sum())
            ax.hist(tot, bins=35, color=C3)
            ax.axvline(ours, color=C2, lw=2)
            lo_x, hi_x = min(float(tot.min()), ours), max(float(tot.max()), ours)
            ax.set_xlim(lo_x - (hi_x - lo_x) * 0.1, hi_x + (hi_x - lo_x) * 0.35)
            ax.text(ours, ax.get_ylim()[1] * 0.95, f" наш итог {ours:+.0f}%", color=C2, fontsize=9, ha="left",
                    va="top")
            ax.set_title(f"{name}: лучше {int((tot < ours).sum())} наборов из {len(tot)}", fontsize=9.5, color=INK)
            ax.set_xlabel("итог набора, %", color=INK2, fontsize=9)
            if c_i == 0:
                ax.set_ylabel(f"{short}\n\nсколько наборов", color=INK, fontsize=9.5)
            rows.append({"правило": nm, "период": name, "сделок": len(x), "итог %": round(ours, 1),
                         "PF": round(pf_of(x["ret"]), 2),
                         "медиана случайных %": round(float(tot.median()), 1),
                         "медиана PF случайных": round(float(q.groupby("rep")["ret"].apply(pf_of).median()), 2),
                         "лучше случайных, наборов из 200": int((tot < ours).sum())})
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.suptitle("H94.2, скептик: 200 наборов случайных входов — те же годы и часы суток, тот же стоп и выход, но без "
                 "рывка (лонг на ЛУКОЙЛе).\nВыбранное правило от случайных входов не отличается; семейство порога 1% "
                 "лучше всех 200 наборов в оба периода — то есть рывок там всё-таки работает",
                 fontsize=11.5, color=INK, x=0.01, ha="left", y=0.995)
    p = OUT / "random.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p, pd.DataFrame(rows)


# ---------------------------------------------------------------- 8. сделки на свечах

def chart_trades(var: pd.DataFrame, key: dict) -> Path:
    x = period(var[var["dir"] == 1], *CHK).sort_values("t_in")
    rows = [g.iloc[-1] for _, g in x.groupby("tk", observed=True) if len(g)]
    worst = x.sort_values("ret").iloc[0]
    if not any(r["tk"] == worst["tk"] and r["t_in"] == worst["t_in"] for r in rows):
        rows.append(worst)
    rows = sorted(rows, key=lambda r: (str(r["tk"]), r["t_in"]))
    bars = {}
    for tk in sorted({str(r["tk"]) for r in rows}):
        d = H96.load(tk, volume=True).set_index("time")
        for n, r in enumerate(rows):
            if str(r["tk"]) != tk:
                continue
            t0 = pd.Timestamp(r["t_sig"]) - pd.Timedelta(minutes=90)
            t1 = max(pd.Timestamp(r["t_out"]), pd.Timestamp(r["t_sig"])) + pd.Timedelta(minutes=60)
            bars[n] = d.loc[t0:t1].resample("5min").agg({"open": "first", "high": "max", "low": "min",
                                                         "close": "last", "volume": "sum"}).dropna()
        del d
    cols = 4
    rows_n = int(np.ceil(len(rows) / cols))
    fig = plt.figure(figsize=(4.3 * cols, 4.2 * rows_n), facecolor=SURF)
    gs = fig.add_gridspec(rows_n * 2, cols, height_ratios=[3, 1] * rows_n, hspace=0.85, wspace=0.25)
    for i, r in enumerate(rows):
        b = bars.get(i)
        if b is None or not len(b):
            continue
        row, col = divmod(i, cols)
        ax = fig.add_subplot(gs[row * 2, col])
        av = fig.add_subplot(gs[row * 2 + 1, col], sharex=ax)
        candles(ax, b)
        i_sig = min(b.index.searchsorted(pd.Timestamp(r["t_sig"]).floor("5min")), len(b) - 1)
        i_0 = b.index.searchsorted((pd.Timestamp(r["t_sig"]) - pd.Timedelta(minutes=int(key["окно"]))).floor("5min"))
        i_out = min(b.index.searchsorted(pd.Timestamp(r["t_out"]).floor("5min")), len(b) - 1)
        ax.axvspan(i_0 - 0.5, i_sig + 0.5, color=C2, alpha=0.14)
        ax.plot([i_sig], [r["entry"]], marker="^", color=C1, ms=9, zorder=5)
        ax.plot([i_out], [r["px_out"]], marker="v", color=C2, ms=9, zorder=5)
        ax.hlines(r["entry"], i_sig, i_out, color=C1, lw=1, ls=":")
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
        ax.set_title(f"{r['tk']} {pd.Timestamp(r['t_sig']):%d.%m.%Y %H:%M} · рывок {r['move_pct']:+.1f}% за "
                     f"{int(key['окно'])} мин\nвход {r['entry']:.4g} → выход {r['px_out']:.4g}\n"
                     f"{r['why']}, {int(r['mins'])} мин: {r['ret']:+.2f}%", fontsize=8, color=INK)
    fig.suptitle(f"H94.2, сделки семейства порога 1% за 5 минут на проверке 2024–2026 (по одной свежей на инструмент "
                 f"и худшая): 5-минутные свечи,\nзакрашено — окно рывка ({int(key['окно'])} мин), ▲ вход, ▼ выход, "
                 f"внизу объём", fontsize=12, color=INK, x=0.01, ha="left", y=1.012)
    p = OUT / "trades.png"
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 9. вспомогательные таблицы

def stop_table(long: pd.DataFrame, key: dict) -> pd.DataFrame:
    rows = []
    base = long[(long["win"] == key["окно"]) & (long["thr"] == key["порог"]) & (long["exit"] == key["выход"])]
    for st, g in base.groupby("stop", observed=True):
        for name, (lo, hi) in PERIODS:
            x = period(g, lo, hi)
            m = metrics(x)
            rows.append({"стоп": str(st), "период": name,
                         "размер стопа %": round(float(x["stop_pct"].mean()), 2) if x["stop_pct"].notna().any()
                         else np.nan, "сделок": m.get("сделок", 0),
                         "выходов по стопу %": round(float((x["why"] == "стоп").mean() * 100)) if len(x) else 0,
                         "итог %": m.get("итог %", 0), "PF": m.get("PF", np.nan),
                         "на сделку %": m.get("ожидание %", np.nan)})
    return pd.DataFrame(rows).sort_values(["период", "стоп"])


def continuation_table(lk: pd.DataFrame) -> pd.DataFrame:
    """Обратная задача: как часто рывок переходит в большой ход (по максимуму хода до конца дня)."""
    base = lk[(lk["stop"] == "нет") & (lk["exit"] == "закрытие дня")]
    rows = []
    for (win, thr, dr), g in base.groupby(["win", "thr", "dir"], observed=True):
        for name, (lo, hi) in PERIODS:
            x = period(g, lo, hi)
            if not len(x):
                continue
            rows.append({"окно": int(win), "порог": str(thr), "сторона": "взлёт" if dr > 0 else "обвал",
                         "период": name, "рывков": len(x),
                         "рывок, медиана %": round(float(x["move_pct"].abs().median()), 2),
                         "дошло ещё +1% %": round(float((x["mfe"] >= 1).mean() * 100)),
                         "дошло ещё +2% %": round(float((x["mfe"] >= 2).mean() * 100)),
                         "максимум хода, медиана %": round(float(x["mfe"].median()), 2),
                         "к закрытию дня, среднее %": round(float(x["gross"].mean()), 3)})
    return pd.DataFrame(rows)


def s42_overlap(var: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tk, name in S42.items():
        f = ROOT / "reports" / "walk_forward" / f"{name}_trades.csv"
        x = var[(var["tk"] == tk) & (var["dir"] == 1)]
        if not f.exists() or not len(x):
            continue
        s = pd.read_csv(f, usecols=["open_dt", "close_dt"], parse_dates=["open_dt", "close_dt"])
        inside = [bool(((s["open_dt"] <= t) & (s["close_dt"] >= t)).any()) for t in x["t_in"]]
        rows.append({"бумага": tk, "сделок правила": len(x), "из них внутри позиции S42": int(np.sum(inside)),
                     "доля %": round(float(np.mean(inside)) * 100)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- отчёт

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lk = load_main()
    long, short = lk[lk["dir"] == 1], lk[lk["dir"] == -1]

    shp, shp_per, p_shape = shape_tables()
    tails, p_feat = feature_chart()
    vt = variant_table(long)
    by_pf, by_t, okset = pick(vt)
    p_var, rho, passed = chart_variants(vt, [by_pf, by_t])

    pick_key = {k: by_pf[k] for k in ("окно", "порог", "стоп", "выход")}
    t_key = {k: by_t[k] for k in ("окно", "порог", "стоп", "выход")}
    var_fam = load_variant(FAM)                              # выбранное семейство по всем бумагам
    pick_lk, fam_lk = sub(long, pick_key), sub(long, FAM)

    p_years = chart_years(pick_lk, fam_lk, (f"выбранное правило: {name_of(pick_key)}",
                                            f"семейство порога 1%: {name_of(FAM)}"))
    p_tr = chart_trades(var_fam, FAM)
    lev, p_lev = chart_lever(fam_lk, name_of(FAM))
    inst, p_inst = instruments(var_fam, FAM)
    p_rnd, rnd_tab = chart_random([("выбранное правило\n(0.5 ATR за 5 мин, выход через 30 мин)",
                                    f"выбранное правило ({name_of(pick_key)})", pick_lk, "pfpick"),
                                   ("семейство порога 1%\n(1% за 5 мин, выход на закрытии дня)",
                                    f"семейство порога 1% ({name_of(FAM)})", fam_lk, "fam1pct")])
    ovl = s42_overlap(var_fam)
    stops = stop_table(long, FAM)
    cont = continuation_table(lk)

    m_pick_chk, m_fam_chk = metrics(period(pick_lk, *CHK)), metrics(period(fam_lk, *CHK))
    m_fam_chk10 = metrics(period(fam_lk, *CHK).assign(ret=lambda x: x["gross"] - COST2))
    m_fam_pre, m_fam_sel = metrics(period(fam_lk, *PRE)), metrics(period(fam_lk, *SEL))
    inst_chk = inst[inst["период"] == "2024–2026"].set_index("бумага")["на сделку %"]
    inst_ok = int((inst_chk > 0).sum())
    inst_list = ", ".join(f"{b} {v:+.2f}%" for b, v in inst_chk.sort_values(ascending=False).items())
    inst_silv = float(inst_chk.get("SILV", np.nan))
    rnd_pick = rnd_tab[(rnd_tab["правило"].str.startswith("выбранное")) &
                       (rnd_tab["период"] == "проверка 2024–2026")].iloc[0]
    rnd_fam = rnd_tab[(rnd_tab["правило"].str.startswith("семейство")) &
                      (rnd_tab["период"] == "проверка 2024–2026")].iloc[0]

    crit = {"PF проверки > 1.1": bool(m_pick_chk.get("PF", 0) > 1.1),
            "итог без двух лучших > 0": bool(m_pick_chk.get("без 2 лучших %", 0) > 0),
            "сделок не меньше 30": bool(m_pick_chk.get("сделок", 0) >= 30),
            "лучше случайных входов": bool(rnd_pick["лучше случайных, наборов из 200"] >= 190)}
    crit_fam = {"PF проверки > 1.1": bool(m_fam_chk.get("PF", 0) > 1.1),
                "итог без двух лучших > 0": bool(m_fam_chk.get("без 2 лучших %", 0) > 0),
                "сделок не меньше 30": bool(m_fam_chk.get("сделок", 0) >= 30),
                "лучше случайных входов": bool(rnd_fam["лучше случайных, наборов из 200"] >= 190)}
    verdict = all(crit.values())

    with open(OUT.parent / "h94_2.md", "w", encoding="utf-8") as f:
        w = lambda s="": f.write(s + "\n")  # noqa: E731
        w("# H94.2: следование за резким изменением цены (итерация 2 к H94; план подтверждён 26.11)")
        w()
        w("Уточнение автора: сузить рамки — ЛУКОЙЛ, ходы больше 2%, разобрать первые 5–10 минут хода и проверить "
          "правило «после 5 / 10 минут резкого хода входить в сторону пробоя» (вход по цене начала 6-й и 11-й "
          "минуты), перебрать стопы (гипотеза автора: после рывка можно заходить с коротким стопом). Периоды — "
          "выбор 2021–2023, проверка 2024–2026. Направления оба, итог по лонгу отдельно. Замечание к плану: "
          "попробовать плечи вплоть до 100.")
        w()
        w("<!-- вывод -->")
        w("## Вывод")
        w()
        w(f"**{'Подтвердилась' if verdict else 'Не подтвердилась'}: выбранное на 2021–2023 правило на проверке "
          f"2024–2026 критерий плана не проходит** (" +
          "; ".join(f"{k} — {'да' if v else 'нет'}" for k, v in crit.items()) + ").")
        w()
        w(f"* **Первые минуты крупных ходов действительно резче обычных, но не уникальны.** Начало хода от "
          f"{F.BIG:g}% (1481 ход на ЛУКОЙЛе 2016–2026): за первые 5 минут медиана "
          f"{shp.loc[0, 'начало хода, медиана %']}% против {shp.loc[0, 'обычный отрезок, медиана %']}% у любой "
          f"пятиминутки — в {shp.loc[0, 'во сколько раз сильнее обычного']:g} раза больше, но это лишь "
          f"{shp.loc[0, 'это процентиль обычных']:.0f}-й процентиль: в верхний 1% обычных пятиминуток попадают "
          f"{shp.loc[0, 'доля начал в верхнем 1% обычных %']:.0f}% начал крупных ходов. Таких же резких "
          f"пятиминуток в истории на порядок больше, чем крупных ходов, — по одной резкой пятиминутке отличить "
          f"начало большого хода нельзя.")
        w(f"* **Выбор лучшего варианта не переносится.** Из {len(vt)} вариантов правила фильтры выбора прошли "
          f"{len(okset)}; лучший по PF выбора ({name_of(pick_key)}) даёт на выборе PF {by_pf['PF выбор']} и на "
          f"проверке PF {by_pf['PF проверка']} ({sd(m_pick_chk.get('сделок'))}, итог "
          f"{m_pick_chk.get('итог %')}%), и от случайных входов он не отличается "
          f"(лучше {int(rnd_pick['лучше случайных, наборов из 200'])} наборов из 200). Второй способ выбора — по "
          f"устойчивости (t-статистика средней сделки) — даёт {name_of(t_key)}: PF выбора {by_t['PF выбор']}, PF "
          f"проверки {by_t['PF проверка']}. Связь между периодами в целом есть (ранговая связь PF {rho:+.2f} по "
          f"всем вариантам), но она про плохие варианты: они плохи в обоих периодах, а из лучших на выборе ни один "
          f"не повторился.")
        w(f"* **Короткий стоп после рывка себя не оправдал** (гипотеза автора проверена прямо). Стоп в 0.1 дневного "
          f"ATR — это 0.24% от цены в 2024–2026 и 0.56% в 2021–2023, то есть меньше самого рывка, — выбивает 80–93% "
          f"сделок: на проверке он даёт −0.13% на сделку против +0.55% без стопа, на выборе +0.08% против "
          f"+0.73%. Стоп «за начало рывка» (1.3% от цены) выбивает 38–60% сделок и тоже хуже. Не мешают только "
          f"далёкие стопы 0.5–1 дневного ATR (1.2–5.6% от цены): на проверке стоп в 1 ATR даже немного помогает "
          f"(PF 2.70 против 1.95, срабатывает в 7% сделок), но это уже не «короткий стоп». В 2016–2020, где само "
          f"правило около нуля, короткие стопы наоборот слегка в плюсе (PF 1.33) — при таком размере эффекта это "
          f"шум.")
        w(f"* **Зато у одного семейства вход в сторону рывка работает — и на проверке тоже.** Порог 1% за 5 минут, "
          f"лонг, без стопа, выход на закрытии дня: выбор 2021–2023 — {sd(m_fam_sel.get('сделок'))}, итог "
          f"{m_fam_sel.get('итог %')}%, PF {m_fam_sel.get('PF')}; проверка 2024–2026 — "
          f"{sd(m_fam_chk.get('сделок'))}, итог {m_fam_chk.get('итог %')}%, PF {m_fam_chk.get('PF')}, без двух "
          f"лучших {m_fam_chk.get('без 2 лучших %')}%, просадка {m_fam_chk.get('просадка %')}%, на сделку "
          f"{m_fam_chk.get('ожидание %')}%; лучше всех 200 наборов случайных входов в оба периода. То же правило "
          f"на остальных инструментах на проверке 2024–2026 в плюсе на {inst_ok} из {len(inst_chk)} "
          f"({inst_list}) — это уже не одна бумага. Но: в 2016–2020 это же правило около нуля "
          f"({sd(m_fam_pre.get('сделок'))}, итог {m_fam_pre.get('итог %')}%, PF {m_fam_pre.get('PF')}), больше "
          f"половины плюса выбора — 2022 год, критерий проверки прошли {passed} вариантов из {len(vt)} (при таком "
          f"переборе это ожидаемо), а на серебре правило без стопа теряет {abs(inst_silv):.2f}% на сделку: там "
          f"бывают дни вроде 30.01.2026, когда вход в сторону рывка к закрытию дня даёт −21%. Поэтому это не "
          f"вывод, а кандидат на отдельную проверку.")
        w("* **Шорт после обвала не работает** (как и в первой итерации): после падения цена чаще отскакивает, "
          "поэтому вход вниз в сторону рывка на проверке в минусе почти во всех вариантах.")
        w(f"* **Плечи.** Правило от плеча не становится лучше: плечо умножает и итог, и просадку. У семейства "
          f"порога 1% худшая сделка −{abs(float(fam_lk['ret'].min())):.2f}% — плечо "
          f"{int(100 / abs(float(fam_lk['ret'].min())))} обнуляет счёт на ней одной, а стопа в этом правиле нет: "
          f"убыток ограничен только ходом дня. Для такого входа плечи выше 5–10 — это не «поймать движение», а "
          f"лотерея на выживание счёта.")
        w()
        w(f"**Зерно.** Вход в лонг в первую минуту после рывка на 1% за 5 минут (не на открытии, выход на закрытии "
          f"дня) на ЛУКОЙЛе даёт +{m_fam_chk.get('ожидание %')}% на сделку на 2024–2026 и "
          f"+{m_fam_sel.get('ожидание %')}% на 2021–2023, обыгрывая 200 из 200 наборов случайных входов в те же "
          f"часы, и держится на {inst_ok} из {len(inst_chk)} инструментов на проверке — но только начиная с 2021 "
          f"года; в 2016–2020 эффекта нет. Важно, что вход должен быть на первой же минуте, когда рывок случился: "
          f"если считать по всем минутам рывка подряд (признак, раздел 2), средний ход вперёд почти нулевой — "
          f"опоздание на несколько минут съедает весь эффект. И второе: работает это без стопа, то есть риск "
          f"одной сделки равен ходу дня (худшая на ЛУКОЙЛе −10.5%, на серебре −21%).")
        w("<!-- /вывод -->")
        w()
        w("## 1. Вопрос автора: первые 5–10 минут крупных ходов — они «отличительно резкие»?")
        w()
        w(f"Крупный ход — нога зигзага по минутным закрытиям не меньше {F.BIG:g}% (разворот тоже {F.BIG:g}%); "
          f"начало хода — его крайняя точка. Фон («обычный отрезок») — все отрезки той же длины в том же дне, "
          f"кроме первых {F.OPEN_SKIP} минут дня.")
        w()
        w(md(shp))
        w()
        w(md(shp_per))
        w()
        w(f"![форма](h94_2/{p_shape.name})")
        w()
        w("Обратная задача — как часто рывок переходит в большой ход (по максимуму хода от входа до конца дня):")
        w()
        w(md(cont[(cont["окно"] == 5)]))
        w()
        w("## 2. Признак «сила рывка» по всем минутам")
        w()
        w("Хвосты распределения (остальные корзины — на графике):")
        w()
        w(md(tails))
        w()
        w(f"![признак](h94_2/{p_feat.name})")
        w()
        w("## 3. Торговое правило: вход в сторону рывка")
        w()
        w(f"Выбор по PF: **{name_of(pick_key)}**; выбор по устойчивости: **{name_of(t_key)}**. "
          f"Фильтры выбора прошли {len(okset)} вариантов из {len(vt)}, критерий проверки — {passed}.")
        w()
        rows = []
        for nm, d in ((f"выбранное правило ({name_of(pick_key)})", pick_lk), (f"семейство 1% ({name_of(FAM)})", fam_lk)):
            for name, (lo, hi) in PERIODS:
                m = metrics(period(d, lo, hi))
                rows.append({"правило": nm, "период": name, **{k: m.get(k) for k in
                            ("сделок", "итог %", "PF", "ожидание %", "без 2 лучших %", "просадка %", "лет в плюсе")}})
        w(md(pd.DataFrame(rows)))
        w()
        w(f"![варианты](h94_2/{p_var.name})")
        w()
        w(f"![годы](h94_2/{p_years.name})")
        w()
        w(f"![сделки](h94_2/{p_tr.name})")
        w()
        w("### 40 вариантов правила с лучшим PF выбора (лонг, ЛУКОЙЛ)")
        w()
        w(md(vt.sort_values("PF выбор", ascending=False).head(40).round(2)))
        w()
        w("## 4. Стопы (гипотеза автора о коротком стопе)")
        w()
        w(md(stops))
        w()
        w("## 5. Шорт в сторону обвала (для справки, вопрос 3 плана)")
        w()
        w(md(variant_table(short).sort_values("PF выбор", ascending=False).head(12).round(2)))
        w()
        w("## 6. Другие инструменты (семейство порога 1%)")
        w()
        w(md(inst))
        w()
        w(f"![инструменты](h94_2/{p_inst.name})")
        w()
        w("## 7. Скептик: случайные входы")
        w()
        w(md(rnd_tab))
        w()
        w(f"![случайные](h94_2/{p_rnd.name})")
        w()
        w("## 8. Плечи (замечание автора)")
        w()
        w(md(lev))
        w()
        w(f"![плечи](h94_2/{p_lev.name})")
        w()
        w("## 9. Пересечение с S42 и издержки")
        w()
        w(md(ovl))
        w()
        w(f"Издержки у семейства порога 1% на проверке: при {COST}% за круг итог {m_fam_chk.get('итог %')}% "
          f"(PF {m_fam_chk.get('PF')}), при {COST2}% с запасом на проскальзывание — {m_fam_chk10.get('итог %')}% "
          f"(PF {m_fam_chk10.get('PF')}). Сделки короткие (до конца дня), поэтому свопов и переносов нет.")
        w()
        w("## Как считали")
        w()
        w("1. Минутки SBER, GAZP, LKOH, ROSN, MOEX и фьючерсов GOLD, SILV, 2016–2026; цены акций с поправкой на "
          "дивиденды (гэп отсечки — не рывок). Рывок — ход за 5 или 10 минут не меньше порога (0.2 / 0.35 / 0.5 "
          "дневного ATR либо 0.5% / 1% / 2%); окно не задевает прошлый день, минута рывка не в первые 30 минут дня, "
          "следующий рывок в ту же сторону — не раньше чем через 60 минут.")
        w("2. Вход — открытие следующей минуты (цена начала 6-й или 11-й минуты, как просил автор). Стопы: нет, "
          "0.1 / 0.25 / 0.5 / 1 дневной ATR, за начало рывка. Выходы: 30 минут, 60 минут, закрытие дня, откат на "
          "половину рывка от максимума хода, цель в два стопа. Стоп внутри минуты считается сработавшим первым, "
          "гэп хуже стопа исполняется по открытию минуты. Издержки 0.04% за круг (тариф биржи, как у S42 на "
          "акциях), отдельно показано 0.10%.")
        w("3. Варианты выбирались только по 2021–2023 двумя способами (по PF и по t-статистике средней сделки "
          "среди прошедших фильтры), проверка — 2024–2026, 2016–2020 для справки. Семейство порога 1% отдельно "
          "помечено как наблюдение по всему перебору, а не результат выбора.")
        w("4. Скептик — 200 наборов случайных входов в те же годы и часы суток с той же геометрией стопа и выхода.")
        w("5. Форма крупных ходов — зигзаг 2% по минутным закрытиям; признак — ход за 5 и 10 минут в долях дневного "
          "ATR по всем минутам, 10 корзин внутри каждого периода.")
        w("6. «Закрытие дня» — последняя минута календарного дня, то есть конец вечерней сессии (около 23:50): "
          "ликвидность там ниже, чем днём, — это ограничение расчёта. Сделки внутри дня, переносов и свопов нет.")
        w("7. Скрипты: `scripts/h94_2_follow.py` (рывки, сделки, форма ходов, признак, случайные входы), "
          "`scripts/h94_2_report.py` (таблицы, графики, этот отчёт). Журнал сделок — "
          "`data/derived/h94_2/<бумага>.parquet`.")
    print("отчёт", OUT.parent / "h94_2.md")
    print("выбор по PF:", name_of(pick_key), "| критерий:", crit, "| вердикт:", verdict)
    print("выбор по t :", name_of(t_key), "| PF проверки", by_t["PF проверка"])
    print("семейство 1%:", m_fam_chk, "| критерий:", crit_fam)


if __name__ == "__main__":
    main()
