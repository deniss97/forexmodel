"""H99.2: признаки «полки/канала» для модели — и проверка их полезности против 200 выдуманных шумовых (как в H96.3).

Пункт 5 плана. Признаки считаются на момент последней свечи отрезка (будущего не видно) по тому же правилу
«полка/канал», что в scripts/h99_2_shelves.py:
  * `dist_atr`  — расстояние от цены до ближней границы полосы, в ATR (0, если цена внутри полосы);
  * `chan_atr`  — ширина коридора вокруг цены: от ближней полосы снизу до ближней полосы сверху, в ATR
                  (если с какой-то стороны полосы нет — до края отрезка);
  * `hours_in`  — сколько часов цена провела внутри ближней полосы;
  * `broken`    — сколько найденных полос уже пробито (цена закрывалась и выше, и ниже полосы);
  * `n_shelf`   — сколько полос нашлось на отрезке (заодно, чтобы видеть, не в числе ли полос всё дело).

Что вперёд: ход цены за 40 и 160 часов после конца отрезка (≈ 5 и 20 торговых дней), в ATR отрезка.

Процедура (та же, что в H96.3): на первой половине истории (отрезки до 2021 включительно) для признака выбирается
лучший порог из девяти децилей в обе стороны, на второй половине (2022+) считается прибавка к среднему ходу цены.
Через ту же процедуру прогоняются 200 признаков из чистого шума: признак идёт дальше только если он лучше 95%
шумовых.

    python scripts/h99_2_features.py                 # вся сборка
    python scripts/h99_2_features.py --no-charts
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("H99_2_ROOT") or Path(__file__).resolve().parents[1])
OUT = Path(os.environ.get("H99_2_OUT") or ROOT)
sys.path.insert(0, str(ROOT / "scripts"))

import _bootstrap  # noqa: F401,E402
import h99_2_shelves as sh  # noqa: E402
import h99_levels as hl  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

VIZ = OUT / "docs" / "results" / "h99_2"
REP = OUT / "reports" / "h99_2"
DOC = OUT / "docs" / "results" / "h99_2_features.md"
MARK = ("<!-- вывод -->", "<!-- /вывод -->")

FWD = (40, 160)                      # часов вперёд: ≈ 5 и 20 торговых дней
MAIN = "fwd40"
SPLIT = 2021                         # отрезки до этого года включительно — выбор порога, дальше — проверка
HALVES = [("2022–2023", 2022, 2023), ("2024–2026", 2024, 2026)]   # половины проверки: держится ли прибавка
N_FAKE, SEED = 200, 11
MIN_PART = 50                        # меньше наблюдений в правиле не берём

FEATS = [("dist_atr", "расстояние до ближней границы полосы, ATR"),
         ("chan_atr", "ширина коридора вокруг цены, ATR"),
         ("hours_in", "часов внутри ближней полосы"),
         ("broken", "сколько полос пробито"),
         ("n_shelf", "сколько полос нашлось")]
SHOW = [f for f in FEATS if f[0] != "n_shelf"]

SURF, INK, INK2, GRID_C = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2 = "#2a78d6", "#eb6834"


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID_C)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID_C, lw=0.6, axis="y")
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- признаки по всем отрезкам-кандидатам

def rows_for(tk: str, d: pd.DataFrame) -> list[dict]:
    out = []
    cl_all = d["close"].to_numpy(float)
    for c in hl.windows(tk, d):
        i_end = int(d.index.searchsorted(c["end"]))
        w = d.iloc[c["i0"]: i_end + 1]
        a0 = float(np.median(w["atr"].to_numpy(float)))
        if not np.isfinite(a0) or a0 <= 0 or len(w) < 50:
            continue
        old = [lv["price"] for lv in hl.levels(w, None)]
        kept, _ = sh.find(w, a0, old)
        if not kept:
            continue
        sh.channels(kept, w, a0)                       # отметка «полоса — граница канала»
        cl = float(w["close"].iloc[-1])
        inside = any(k["lo"] <= cl <= k["hi"] for k in kept)
        dist = 0.0 if inside else min(min(abs(cl - k["lo"]), abs(cl - k["hi"])) for k in kept) / a0
        up = min([k["lo"] for k in kept if k["lo"] > cl], default=float(w["high"].max()))
        dn = max([k["hi"] for k in kept if k["hi"] < cl], default=float(w["low"].min()))
        near = min(kept, key=lambda k: abs(k["price"] - cl))
        row = {"tk": tk, "seg": f"{tk}-{c['start']:%Y%m}-{c['months']}m", "year": int(c["start"].year),
               "ym_end": f"{c['end']:%Y-%m}",
               "dist_atr": round(dist, 3), "chan_atr": round((up - dn) / a0, 3), "hours_in": near["hours"],
               "broken": sum(1 for k in kept if k["broken"]), "n_shelf": len(kept),
               "in_band": inside, "chan": any(k["chan"] for k in kept)}
        for h in FWD:
            j = i_end + h
            row[f"fwd{h}"] = round((cl_all[j] - cl) / a0, 3) if j < len(cl_all) else np.nan
        out.append(row)
    return out


def build() -> pd.DataFrame:
    rows = []
    for tk in hl.INSTRUMENTS:
        d = hl.bars(tk)
        r = rows_for(tk, d)
        rows += r
        print(f"{tk}: отрезков с полками {len(r)}", flush=True)
        del d
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- отбор порога и шум

def rule(train: pd.DataFrame, test: pd.DataFrame, col: str, target: str) -> dict | None:
    """Лучший порог на первой половине истории и прибавка к среднему ходу цены на второй (процедура H96.3)."""
    best = None
    for q in np.quantile(train[col].to_numpy(float), np.arange(0.1, 0.91, 0.1)):
        for sign in (">=", "<="):
            m = train[col] >= q if sign == ">=" else train[col] <= q
            if m.sum() < MIN_PART or (~m).sum() < MIN_PART:
                continue
            v = float(train.loc[m, target].mean())
            if best is None or v > best[0]:
                best = (v, sign, float(q))
    if best is None:
        return None
    _, sign, q = best
    m = test[col] >= q if sign == ">=" else test[col] <= q
    if m.sum() < 20:
        return None
    out = {"правило": f"{col} {sign} {q:.2f}", "порог": round(q, 3), "сторона": sign,
           "выбор, ATR": round(best[0], 3), "отрезков на проверке": int(m.sum()),
           "на проверке, ATR": round(float(test.loc[m, target].mean()), 3),
           "прибавка на проверке, ATR": round(float(test.loc[m, target].mean() - test[target].mean()), 3)}
    for lab, a, b in HALVES:                                   # держится ли прибавка внутри проверки
        p = test[(test["year"] >= a) & (test["year"] <= b)]
        mp = p[col] >= q if sign == ">=" else p[col] <= q
        out[f"прибавка {lab}"] = round(float(p.loc[mp, target].mean() - p[target].mean()), 3) \
            if mp.sum() >= 20 else np.nan
        out[f"отрезков {lab}"] = int(mp.sum())
    return out


def noise(train: pd.DataFrame, test: pd.DataFrame, target: str, n: int = N_FAKE, rho: float = 0.0) -> np.ndarray:
    """Выдуманные признаки через ту же процедуру. rho > 0 — «липкий» шум: соседние отрезки похожи, как у настоящего.

    Простой шум (rho = 0) слишком добрый судья: настоящий признак меняется медленно, поэтому правило по нему выбирает
    не случайные отрезки, а подряд идущие месяцы — а на нашем рынке все восемь инструментов ходят вместе, так что
    «удачный месяц» накрывает сразу все. Случайные числа такого сделать не могут, липкий шум — может.
    """
    rng = np.random.default_rng(SEED)
    tr, te = train.copy(), test.copy()
    out = []
    for _ in range(n):
        for d in (tr, te):
            if rho <= 0:
                d["_n"] = rng.standard_normal(len(d))
                continue
            v = np.empty(len(d))
            for tk in d["tk"].unique():                        # по каждому инструменту — свой AR(1) по времени
                m = (d["tk"] == tk).to_numpy()
                k = int(m.sum())
                e = rng.standard_normal(k)
                x = np.empty(k)
                x[0] = e[0]
                for i in range(1, k):
                    x[i] = rho * x[i - 1] + np.sqrt(1 - rho ** 2) * e[i]
                v[m] = x
            d["_n"] = v
        r = rule(tr, te, "_n", target)
        if r:
            out.append(r["прибавка на проверке, ATR"])
    return np.array(out)


def month_boot(test: pd.DataFrame, col: str, sign: str, q: float, target: str,
               draws: int = 2000, seed: int = 7) -> dict:
    """Сколько независимых месяцев стоит за прибавкой и выживает ли она, если считать по месяцам.

    Отрезки сильно перекрываются (1 и 2 месяца с одного начала), а восемь инструментов нашего рынка ходят вместе —
    поэтому «прибавка» может держаться на нескольких удачных месяцах. Считаем прибавку по каждому месяцу конца
    отрезка, потом берём среднее по месяцам и трясём месяцы с возвращением.
    """
    m = test[col] >= q if sign == ">=" else test[col] <= q
    sel = test[m]
    if sel.empty:
        return {"месяцев": 0, "прибавка по месяцам, ATR": np.nan, "раздач ≤ 0, %": np.nan}
    per = (sel.groupby("ym_end")[target].mean() - test[target].mean()).to_numpy(float)
    rng = np.random.default_rng(seed)
    boot = rng.choice(per, size=(draws, len(per)), replace=True).mean(1)
    return {"месяцев": int(len(per)), "прибавка по месяцам, ATR": round(float(per.mean()), 3),
            "раздач ≤ 0, %": round(float((boot <= 0).mean() * 100), 1)}


def stickiness(f: pd.DataFrame, cols: list[str]) -> float:
    """Насколько признак «липкий» во времени: связь соседних по времени отрезков одного инструмента (медиана)."""
    out = []
    for tk, g in f.sort_values(["tk", "seg"]).groupby("tk"):
        for c in cols:
            v = g[c].to_numpy(float)
            if len(v) > 20 and np.std(v) > 0:
                out.append(float(np.corrcoef(v[:-1], v[1:])[0, 1]))
    return float(np.median(out)) if out else 0.0


# ---------------------------------------------------------------- картинки

def viz_deciles(f: pd.DataFrame):
    """«Признак»: 10 корзин значения признака и ход цены вперёд, по периодам истории."""
    periods = [("2016–2020", 2016, 2020), ("2021–2023", 2021, 2023), ("2024–2026", 2024, 2026)]
    fig, axes = plt.subplots(len(SHOW), 3, figsize=(12, 3.0 * len(SHOW)), sharey="row", facecolor=SURF)
    for r, (col, name) in enumerate(SHOW):
        for ax, (lab, a, b) in zip(axes[r], periods):
            style(ax)
            g = f[(f["year"] >= a) & (f["year"] <= b)].dropna(subset=[MAIN, col]).copy()
            if len(g) < 30:
                ax.set_title(f"{lab}: мало данных", color=INK2, fontsize=9, loc="left")
                continue
            g["q"] = pd.qcut(g[col].rank(method="first"), 10, labels=False) + 1
            s = g.groupby("q")[MAIN].agg(["mean", "std", "count"])
            se = s["std"] / np.sqrt(s["count"])
            ax.bar(s.index, s["mean"], width=0.8, color=C1)
            ax.errorbar(s.index, s["mean"], yerr=se, fmt="none", ecolor=INK2, lw=1, capsize=0)
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_xticks([1, 5, 10], ["1\nменьше", "5", "10\nбольше"], fontsize=8)
            if r == 0:
                ax.set_title(lab, color=INK, fontsize=10, loc="left")
        axes[r][0].set_ylabel(name.split(",")[0][:28], color=INK2, fontsize=9)
    fig.suptitle("Признаки «полки/канала»: 10 корзин значения признака и ход цены за 40 ч вперёд (в ATR), по периодам\n"
                 "столбики подняты общим ходом рынка (до 2023 он положительный) — смотреть надо на наклон, "
                 "а он в 2024–2026 исчезает",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(VIZ / "feature.png", dpi=130, facecolor=SURF)
    plt.close(fig)


def viz_noise(res: pd.DataFrame, nz: np.ndarray, nz2: np.ndarray, rho: float):
    fig, ax = plt.subplots(figsize=(9.5, 4.6), facecolor=SURF)
    style(ax)
    b = np.histogram_bin_edges(np.r_[nz, nz2], bins=34)
    ax.hist(nz, bins=b, color=C2, alpha=0.70, label=f"{len(nz)} простых шумовых признаков")
    ax.hist(nz2, bins=b, color=INK2, alpha=0.45, label=f"{len(nz2)} липких шумовых (ρ={rho:.2f})")
    q95, q95_2 = float(np.quantile(nz, 0.95)), float(np.quantile(nz2, 0.95))
    ax.axvline(q95, color=C2, lw=1.2, ls="--", label=f"95% простого шума ≤ {q95:.2f} ATR")
    ax.axvline(q95_2, color=INK2, lw=1.2, ls="--", label=f"95% липкого шума ≤ {q95_2:.2f} ATR")
    top = ax.get_ylim()[1]
    for _, r in res.iterrows():
        ax.axvline(r["прибавка на проверке, ATR"], color=C1, lw=1.8)
        ax.text(r["прибавка на проверке, ATR"], top * 0.97, f" {r['признак'].split(',')[0]}", color=C1,
                fontsize=8, rotation=90, va="top")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
    ax.set_xlabel("прибавка к ходу цены за 40 ч на проверке, ATR", fontsize=9, color=INK2)
    n2 = int((res["прибавка на проверке, ATR"] > q95_2).sum())
    ax.set_title(("Признаки полки против шума: простой шум они обыгрывают, липкий во времени — нет"
                  if n2 == 0 else f"Признаки полки против шума: {n2} из {len(res)} обыгрывают и простой шум, "
                                  f"и липкий,") +
                 "\nно по месяцам, а не по перекрывающимся отрезкам, прибавка не подтверждается",
                 color=INK, fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(VIZ / "noise.png", dpi=130, facecolor=SURF)
    plt.close(fig)


# ---------------------------------------------------------------- отчёт

def md(f: pd.DataFrame, res: pd.DataFrame, nz: np.ndarray, nz2: np.ndarray, rho: float) -> str:
    q95 = float(np.quantile(nz, 0.95))
    q95_2 = float(np.quantile(nz2, 0.95)) if len(nz2) else float("nan")
    best = res["прибавка на проверке, ATR"].max()
    share = float((nz >= best).mean() * 100)
    share2 = float((nz2 >= best).mean() * 100) if len(nz2) else float("nan")
    n_pass = int((res["прибавка на проверке, ATR"] > q95).sum())
    n_pass2 = int((res["прибавка на проверке, ATR"] > q95_2).sum())
    hold = res[(res["прибавка на проверке, ATR"] > q95)
               & (res[f"прибавка {HALVES[0][0]}"] > 0) & (res[f"прибавка {HALVES[1][0]}"] > 0)]
    tbl = ("| признак | правило (порог с первой половины) | отрезков на проверке | прибавка на проверке, ATR | "
           f"в том числе {HALVES[0][0]} | {HALVES[1][0]} | лучше 95% простого шума | лучше 95% липкого шума |\n"
           "|---|---|---|---|---|---|---|---|\n")
    for _, r in res.iterrows():
        tbl += (f"| {r['признак']} | {r['правило']} | {r['отрезков на проверке']} | "
                f"{r['прибавка на проверке, ATR']:+.3f} | {r[f'прибавка {HALVES[0][0]}']:+.3f} | "
                f"{r[f'прибавка {HALVES[1][0]}']:+.3f} | "
                f"{'да' if r['прибавка на проверке, ATR'] > q95 else 'нет'} | "
                f"{'да' if r['прибавка на проверке, ATR'] > q95_2 else 'нет'} |\n")
    mon = ("| признак | месяцев в выборке | прибавка, если считать по месяцам, ATR | "
           "раздач бутстрапа с нулём и хуже, % |\n|---|---|---|---|\n")
    for _, r in res.iterrows():
        mon += (f"| {r['признак']} | {r['месяцев']} | {r['прибавка по месяцам, ATR']:+.3f} | "
                f"{r['раздач ≤ 0, %']:.0f} |\n")
    cor = "| признак | связь с ходом цены вперёд (Спирмен), 1-я половина | 2-я половина |\n|---|---|---|\n"
    tr, te = f[f["year"] <= SPLIT], f[f["year"] > SPLIT]
    cors = []
    for col, name in FEATS:
        a = tr[[col, MAIN]].dropna().corr(method="spearman").iloc[0, 1]
        b = te[[col, MAIN]].dropna().corr(method="spearman").iloc[0, 1]
        cors += [a, b]
        cor += f"| {name} | {a:+.3f} | {b:+.3f} |\n"
    cor_min, cor_max = min(cors), max(cors)
    survive = res[(res["прибавка на проверке, ATR"] > q95) & (res["раздач ≤ 0, %"] < 5)
                  & (res[f"прибавка {HALVES[0][0]}"] > 0) & (res[f"прибавка {HALVES[1][0]}"] > 0)]
    verdict = ("все три проверки (шум, половины проверки, месячный бутстрап) не проходит ни один признак"
               if survive.empty else
               "все три проверки проходит " + ", ".join(f"«{r['признак']}»" for _, r in survive.iterrows()))
    best_row = res.loc[res["прибавка на проверке, ATR"].idxmax()]
    halves = ("ни у одного признака прибавка не держится в обеих половинах проверки" if hold.empty else
              "в обеих половинах проверки прибавка держится у " + ", ".join(f"«{r['признак']}»"
                                                                            for _, r in hold.iterrows()))
    return f"""# Признаки «полки/канала» для модели: проверка против шума (H99.2, пункт 5 плана)

Правило «полка/канал» и попадание в разметку автора — [h99_2_shelves.md](h99_2_shelves.md). Здесь пятый пункт плана:
годятся ли полки как **признаки модели**. Расчёт: `scripts/h99_2_features.py`.

Признаки считаются на момент последней свечи отрезка (будущего не видно) на **всех** отрезках-кандидатах, а не только
на 40 размеченных: {len(f)} отрезков по 1–2 месяца часовых свечей, 8 инструментов, {f['year'].min()}–{f['year'].max()}.
Что вперёд — ход цены за 40 и 160 часов после конца отрезка, в ATR отрезка. Порог признака выбирается на отрезках до
{SPLIT} года включительно, проверяется на {SPLIT + 1}+; через ту же процедуру прогнаны {len(nz)} признаков из чистого
шума (случайные числа вместо значения признака).

{MARK[0]}
## Вывод

**По букве критерия плана ({len(nz)} признаков из чистого шума, порог «лучше 95% шума» — {q95:+.3f} ATR) проверку
проходят {n_pass} признака из {len(res)}: лучший — «{best_row['признак']}», прибавка {best:+.3f} ATR к ходу цены за
40 ч. Но это артефакт перекрытия отрезков: если усреднить сначала внутри календарного месяца, та же прибавка
становится {best_row['прибавка по месяцам, ATR']:+.3f} ATR, а ноль и хуже выпадает в
{best_row['раздач ≤ 0, %']:.0f}% раздач месячного бутстрапа. То же и у остальных прошедших: у всех доля раздач с
нулём и хуже выше 5%. Итог: {verdict}; передавать их в модель как сигнал направления я бы не стал.**

* **Почему шумовая проверка плана здесь слишком добрая.** Один календарный месяц даёт до 16 строк — 8 инструментов
  × месячный и двухмесячный отрезок. Инструменты нашего рынка ходят вместе, поэтому признак срабатывает у всех
  сразу, и удачный месяц входит в среднее с весом 16. Независимые случайные числа так сгруппироваться не умеют —
  отсюда и низкая планка. Липкий шум (AR(1) с той же связью соседних отрезков, ρ = {rho:+.2f}) поднимает её лишь до
  {q95_2:+.3f} ATR ({n_pass2} признака проходят и его), а месячный бутстрап отсеивает всех.
* **Связь признака с ходом цены вперёд почти нулевая** — Спирмен от {cor_min:+.3f} до {cor_max:+.3f} по
  половинам истории (таблица ниже); знак между половинами не держится.
* **Внутри проверки**: {halves} — но и у них прибавка по месяцам укладывается в случайность (столбцы
  {HALVES[0][0]} и {HALVES[1][0]} в первой таблице, месяцы — во второй).
* Это согласуется с итерацией 1 и с H98: уровень показывает **место**, где цена чаще бывает, но не говорит, что
  она там развернётся. Отсюда же и минус у торговых правил на уровнях (H98, H98.2, H98.3).
* Полезное для модели всё же есть, но не как признак доходности: полки размечают **границы коридора**, в котором
  цена сейчас находится, и это та разметка, которой автор пользуется глазами. Для модели это кандидат в признаки
  состояния («цена у границы / в середине коридора»), а не в сигнал направления.
{MARK[1]}

## Признаки против шума

Два судьи: простой шум — как в H96.3 (независимые случайные числа), липкий — AR(1) с той же связью соседних отрезков,
что у настоящих признаков (ρ = {rho:+.2f}), по каждому инструменту отдельно.

{tbl}
![шум](h99_2/noise.png)

## Сколько независимых месяцев стоит за прибавкой

Отрезки сильно перекрываются (из одного месяца выходит и месячный, и двухмесячный), а восемь инструментов нашего
рынка ходят вместе — поэтому сотня «отрезков на проверке» может оказаться несколькими удачными месяцами. Здесь
прибавка считается сначала по каждому месяцу конца отрезка, потом усредняется по месяцам, а месяцы трясутся с
возвращением (2000 раздач):

{mon}

## Связь с ходом цены вперёд по половинам истории

{cor}
![признак](h99_2/feature.png)

## Файлы

* `reports/h99_2/features.csv` — признаки и ход цены вперёд по каждому отрезку-кандидату;
* `reports/h99_2/features_rules.csv` — выбранные пороги и прибавка на проверке;
* `reports/h99_2/features_noise.csv` — {len(nz)} шумовых прогонов;
* `h99_2/feature.png` — 10 корзин признака и ход цены вперёд по периодам; `h99_2/noise.png` — признаки против шума.
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-charts", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="взять готовый reports/h99_2/features.csv")
    a = ap.parse_args(argv)
    REP.mkdir(parents=True, exist_ok=True)
    VIZ.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(REP / "features.csv") if (a.reuse and (REP / "features.csv").exists()) else build()
    f.to_csv(REP / "features.csv", index=False)
    print(f"отрезков с признаками {len(f)}", flush=True)
    g = f.dropna(subset=[MAIN])
    tr, te = g[g["year"] <= SPLIT], g[g["year"] > SPLIT]
    print(f"выбор порога на {len(tr)} отрезках, проверка на {len(te)}", flush=True)
    rows = []
    for col, name in FEATS:
        r = rule(tr, te, col, MAIN)
        if r:
            rows.append({"признак": name, **r, **month_boot(te, col, r["сторона"], r["порог"], MAIN)})
    res = pd.DataFrame(rows)
    rho = stickiness(g, [c for c, _ in FEATS])
    nz = noise(tr, te, MAIN)
    nz2 = noise(tr, te, MAIN, rho=max(rho, 0.0))
    res.to_csv(REP / "features_rules.csv", index=False)
    pd.DataFrame({"прибавка, ATR": nz, "прибавка липкий шум, ATR": nz2}).to_csv(REP / "features_noise.csv",
                                                                                index=False)
    print(f"признаков {len(res)}, лучший {res['прибавка на проверке, ATR'].max():+.3f} ATR, "
          f"95% простого шума ≤ {np.quantile(nz, 0.95):+.3f}, липкого (ρ={rho:.2f}) ≤ "
          f"{np.quantile(nz2, 0.95):+.3f} ATR", flush=True)
    if not a.no_charts:
        viz_deciles(g)
        viz_noise(res, nz, nz2, rho)
    DOC.write_text(md(g, res, nz, nz2, rho), encoding="utf-8")
    print(f"готово: {DOC}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
