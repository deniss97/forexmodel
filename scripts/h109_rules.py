"""H109, часть 1: простые правила «откат близко» после резкого падения — выбор порога на 2016–2020, проверка 2021–2026.

Берём случаи главного варианта H96 (падение на 1.5 дневных ATR за 120 минут, 19 акций и два фьючерса) и признаки,
посчитанные на минуту сигнала в итерации 3 (data/derived/h96_3). Общая мерка по плану у всех правил одна: вход на
открытии следующей минуты, аварийный стоп 4% от цены входа, выход — закрытие дня (сделки из data/derived/h96_4).
Новый признак этой итерации — «цена у минимума за 20 сессий» (по часовым свечам из итерации 3).

Что считается:
  1. 10 корзин каждого признака и средний итог сделки — отдельно на выборе и на проверке (график «признак»).
  2. Правило из признака: сторона и порог (квартили) подбираются только на 2016–2020, проверяются на 2021–2026.
  3. Два скептика: (а) 200 выдуманных признаков из чистого шума через ту же процедуру; (б) случайные правила —
     2000 случайных наборов того же числа сделок из тех же лет проверки.
  4. Разбивка итога по годам и по половинам истории.

Признаки по ленте (доля покупок) есть только с 2022 года и только по дням, которые прочитаны в итерации 3, — для них
выбор 2022–2023, проверка 2024–2026, и это отмечается в таблице.

    scripts/h109_rules.py      → docs/results/h109_rules.md (черновик части 1), docs/results/h109/*.png, *.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import h96_3_report as R  # noqa: E402  (признаки, корзины, скептик — те же функции, что в итерации 3)

DER = ROOT / "data" / "derived" / "h109"
DER3 = ROOT / "data" / "derived" / "h96_3"
DER4 = ROOT / "data" / "derived" / "h96_4"
OUT = ROOT / "docs" / "results" / "h109"
DOC = ROOT / "docs" / "results" / "h109_rules.md"
SURF, INK, INK2, GRID, C1, C2, C3 = R.SURF, R.INK, R.INK2, R.GRID, R.C1, R.C2, R.C3
SEL, CHK = (2016, 2020), (2021, 2026)          # выбор и проверка этой итерации
R.SEL, R.CHK = SEL, CHK                        # скептик из итерации 3 должен считать на наших периодах
TAPE_SEL, TAPE_CHK = (2022, 2023), (2024, 2026)
STOP, EXIT = "4%", "закрытие дня"              # общая мерка плана
TAPE_COLS = ("tp_delta", "tp_delta5", "tp_vol")

# правила «откат близко»: признак, как читать по-человечески, что означают большие значения
FEATS = [
    ("r5", "падение замедлилось: ход последних 5 минут, %", "падение замедлилось"),
    ("share5", "доля последних 5 минут в падении", "падение ускоряется к концу"),
    ("off_low", "отскок уже начался: отход от минимума, %", "цена уже отскочила"),
    ("pos_range", "где закрылась минута в диапазоне падения", "закрытие у верха"),
    ("down_run", "минут подряд вниз", "длинная серия падения"),
    ("vol5", "объём 5 минут к обычному", "объём намного выше обычного"),
    ("low20", "цена у минимума 20 сессий, ATR", "минимум далеко внизу"),
    ("move_pct", "размер падения, %", "падение меньше"),
    ("atr_pct", "дневной ATR, % цены", "бумага волатильнее"),
    ("lvl_cross", "пробито крупных уровней", "пробито больше уровней"),
    ("lvl_dn", "до крупного уровня снизу, ATR", "опоры снизу рядом нет"),
    ("mkt_pct", "ход рынка за окно, %", "рынок не падал"),
    ("alone", "бумага минус рынок, п.п.", "падала вместе с рынком"),
    ("tp_delta", "лента: дельта покупок за окно", "в ленте больше покупок"),
    ("tp_delta5", "лента: дельта покупок за 5 минут", "в ленте больше покупок"),
    ("tp_vol", "лента: оборот окна к обычному", "оборот намного выше"),
]


# ---------------------------------------------------------------- данные

def low20(t: pd.DataFrame) -> pd.DataFrame:
    """Признак «цена сигнала у минимума 20 прошлых сессий», в дневных ATR: 0 — ровно на минимуме, больше — выше него.

    Дневные минимумы считает scripts/h109_low20.py по кэшу минуток (с поправкой на дивиденды).
    """
    f = DER / "low20.parquet"
    if not f.exists():
        t["low20"] = np.nan
        return t
    lows = pd.read_parquet(f)
    lows["day"] = pd.to_datetime(lows["day"])
    t["day"] = pd.to_datetime(t["t_sig"]).dt.normalize()
    m = t.merge(lows, on=["tk", "day"], how="left")
    px_sig = t["p0"].to_numpy() * (1 + t["move_pct"].to_numpy() / 100)       # цена закрытия минуты сигнала
    t["low20"] = (px_sig - m["low20"].to_numpy()) / t["atr"].to_numpy()
    return t.drop(columns=["day"])


def load() -> pd.DataFrame:
    """Случаи главного варианта с признаками (итерация 3) и итогом сделки по общей мерке (стоп 4%, закрытие дня)."""
    feats = pd.concat([pd.read_parquet(p) for p in sorted(DER3.glob("[A-Z]*.parquet"))], ignore_index=True)
    feats = feats[(feats["stop"] == "нет") & (feats["exit"] == "середина падения")].copy()
    keep = ["tk", "t_sig", "year", "hour", "move_pct", "atr_pct", "entry", "p0", "atr", "mkt_pct", "alone", "r5",
            "share5", "green5", "pos_range", "off_low", "vol5", "down_run", "lvl_cross", "lvl_dn", "lvl_up"]
    feats = feats[[c for c in keep if c in feats.columns]]
    tr = pd.concat([pd.read_parquet(p) for p in sorted(DER4.glob("[A-Z]*.parquet"))], ignore_index=True)
    tr = tr[(tr["stop"] == STOP) & (tr["exit"] == EXIT)][["tk", "t_sig", "ret", "t_out", "why", "mae_day_pct"]]
    t = feats.merge(tr, on=["tk", "t_sig"], how="inner")
    t = R.add_tape(t)                                            # признаки по ленте (есть только с 2022 года)
    t = low20(t)
    return t.sort_values("t_sig").reset_index(drop=True)


# ---------------------------------------------------------------- правила

def rule_table(t: pd.DataFrame, feats: list[tuple[str, str, str]], sel, chk) -> tuple[pd.DataFrame, dict, dict]:
    """Сторона и порог признака подбираются на выборе (квартили, не меньше четверти сделок), проверяются на проверке."""
    base_s, base_c = R.metrics(R.period(t, *sel)), R.metrics(R.period(t, *chk))
    rows = []
    for col, lab, big in feats:
        if col not in t.columns:
            continue
        d = t[np.isfinite(t[col].astype(float))]
        s, c = R.period(d, *sel), R.period(d, *chk)
        if len(s) < 40 or len(c) < 20:
            continue
        best = None
        for q in (0.25, 0.5, 0.75):
            thr = float(s[col].quantile(q))
            for side in ("≥", "≤"):
                keep = (s[col] >= thr) if side == "≥" else (s[col] <= thr)
                if keep.mean() < 0.25 or keep.sum() < 20:
                    continue
                m = R.metrics(s[keep])
                if best is None or m["PF"] > best[0]["PF"]:
                    best = (m, thr, side)
        if best is None:
            continue
        m_s, thr, side = best
        keep_c = (c[col] >= thr) if side == "≥" else (c[col] <= thr)
        m_c = R.metrics(c[keep_c])
        half = len(c) // 2
        h1, h2 = R.metrics(c.iloc[:half][keep_c.iloc[:half]]), R.metrics(c.iloc[half:][keep_c.iloc[half:]])
        rows.append({"правило": f"{lab} {side} {thr:.3g}", "признак": col,
                     "сделок выбор": m_s["сделок"], "PF выбор": m_s["PF"], "ср. сделка выбор %": m_s["ожидание %"],
                     "сделок проверка": m_c["сделок"], "доля сделок проверки %": round(float(keep_c.mean()) * 100),
                     "итог проверка %": m_c["итог %"], "PF проверка": m_c["PF"],
                     "ср. сделка проверка %": m_c["ожидание %"], "без 2 лучших %": m_c["без 2 лучших %"],
                     "просадка %": m_c["просадка %"], "лет в плюсе": m_c["лет в плюсе"],
                     "PF 1-й половины": h1.get("PF"), "PF 2-й половины": h2.get("PF"),
                     "лучше, чем без правила": "да" if (m_c.get("PF", 0) > base_c["PF"]
                                                        and m_c["ожидание %"] > base_c["ожидание %"]) else "нет"})
    d = pd.DataFrame(rows)
    if not d.empty:
        d = d.sort_values("PF проверка", ascending=False).reset_index(drop=True)
    return d, base_s, base_c


def random_same_size(t: pd.DataFrame, n: int, chk, reps: int = 2000, seed: int = 7) -> dict:
    """Случайные правила: 2000 случайных наборов того же числа сделок из тех же лет проверки."""
    r = R.period(t, *chk)["ret"].to_numpy(float)
    if len(r) <= n or n < 5:
        return {}
    rng = np.random.default_rng(seed)
    pf, mean = np.empty(reps), np.empty(reps)
    for i in range(reps):
        x = r[rng.choice(len(r), n, replace=False)]
        w, l = x[x > 0].sum(), -x[x <= 0].sum()
        pf[i] = w / l if l > 0 else np.inf
        mean[i] = x.mean()
    return {"pf": pf, "mean": mean}


def rank_vs_random(real_pf: float, pf: np.ndarray) -> float:
    return float((pf < real_pf).mean() * 100)


# ---------------------------------------------------------------- графики

def chart_deciles(t: pd.DataFrame, feats, sel, chk) -> Path:
    cols = 4
    rows_n = int(np.ceil(len(feats) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.1 * cols, 3.1 * rows_n), facecolor=SURF, squeeze=False)
    for i, (col, lab, _) in enumerate(feats):
        ax = axes[i // cols][i % cols]
        R.style(ax)
        d = t[np.isfinite(t[col].astype(float))].copy() if col in t.columns else pd.DataFrame()
        if len(d) < 60:
            ax.set_axis_off()
            continue
        d["q"] = pd.qcut(d[col].rank(method="first"), 10, labels=False) + 1
        for nm, per, color, lw in (("выбор", sel, C3, 1.4), ("проверка", chk, C1, 2.0)):
            g = R.period(d, *per).groupby("q")["ret"].mean()
            if len(g):
                ax.plot(g.index, g.to_numpy(), color=color, lw=lw, marker="o", ms=3.4, label=nm)
        ax.axhline(0, color=C2, lw=0.9, ls="--")
        ax.set_title(lab, fontsize=9, color=INK)
        ax.tick_params(labelsize=7.5)
        if i == 0:
            ax.legend(fontsize=7, frameon=False)
    for j in range(len(feats), rows_n * cols):
        axes[j // cols][j % cols].set_axis_off()
    fig.suptitle("H109, часть 1: 10 корзин значения признака (от меньшего к большему) и средний итог сделки, %\n"
                 "серая линия — выбор 2016–2020, синяя — проверка 2021–2026; признак полезен, только если наклон "
                 "один и тот же на обеих", fontsize=12.5, color=INK, x=0.01, ha="left", y=1.0)
    p = OUT / "rules_feats.png"
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_rules(tab: pd.DataFrame, base_c: dict, noise: dict) -> Path:
    d = tab.head(12).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, max(4.0, 0.42 * len(d) + 1.6)), facecolor=SURF,
                             gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    R.style(ax)
    y = np.arange(len(d))
    ax.barh(y - 0.2, d["PF выбор"].to_numpy(float), height=0.38, color=C3, label="выбор 2016–2020")
    ax.barh(y + 0.2, d["PF проверка"].to_numpy(float), height=0.38, color=C1, label="проверка 2021–2026")
    ax.axvline(base_c["PF"], color=C2, lw=1.4, ls="--", label=f"без правила на проверке (PF {base_c['PF']})")
    ax.set_yticks(y)
    ax.set_yticklabels([s[:52] for s in d["правило"]], fontsize=8)
    ax.set_xlabel("PF (прибыль к убытку)", color=INK2, fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax = axes[1]
    R.style(ax)
    if noise.get("pf") is not None:
        pf = np.clip(np.asarray(noise["pf"], float), 0, 6)
        ax.hist(pf, bins=40, color=C3, label="выдуманные признаки (шум)")
        ax.axvline(float(np.nanquantile(pf, 0.95)), color=INK2, lw=1.2, ls=":", label="95% шума")
    best = float(tab["PF проверка"].iloc[0]) if len(tab) else np.nan
    ax.axvline(best, color=C1, lw=1.8, label=f"лучшее настоящее правило (PF {best:.2f})")
    ax.axvline(base_c["PF"], color=C2, lw=1.4, ls="--", label="без правила")
    ax.set_xlabel("PF на проверке", color=INK2, fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    fig.suptitle("H109, часть 1: правила «откат близко» — порог выбран на 2016–2020, проверен на 2021–2026\n"
                 "справа — те же 200 правил из чистого шума: если настоящее правило внутри шума, преимущества нет",
                 fontsize=12.5, color=INK, x=0.01, ha="left", y=1.02)
    p = OUT / "rules_pf.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_years(t: pd.DataFrame, tab: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(11, 4.2), facecolor=SURF)
    R.style(ax)
    years = sorted(t["year"].unique())
    allr = t.groupby("year")["ret"].sum().reindex(years).fillna(0)
    x = np.arange(len(years))
    ax.bar(x - 0.2, allr.to_numpy(), width=0.38, color=C3, label="все падения без правила")
    if len(tab):
        col, rule = tab["признак"].iloc[0], tab["правило"].iloc[0]
        thr = float(rule.split()[-1])
        side = "≥" if "≥" in rule else "≤"
        keep = (t[col] >= thr) if side == "≥" else (t[col] <= thr)
        g = t[keep.fillna(False)].groupby("year")["ret"].sum().reindex(years).fillna(0)
        ax.bar(x + 0.2, g.to_numpy(), width=0.38, color=C1, label=f"лучшее правило: {rule[:46]}")
    ax.axhline(0, color=INK2, lw=0.9)
    ax.axvline(len(years) - 6.5, color=C2, lw=1.2, ls="--")
    ax.text(len(years) - 6.4, ax.get_ylim()[1] * 0.9, "проверка →", fontsize=8, color=C2)
    ax.set_xticks(x)
    ax.set_xticklabels(years, fontsize=9)
    ax.set_ylabel("итог за год, %", color=INK2, fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    fig.suptitle("H109, часть 1: итог по годам — держится ли правило во времени", fontsize=12.5, color=INK,
                 x=0.01, ha="left", y=1.02)
    p = OUT / "rules_years.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- отчёт

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t = load()
    print(f"случаев с признаками и сделкой: {len(t)}, {t['year'].min()}–{t['year'].max()}, "
          f"бумаг {t['tk'].nunique()}", flush=True)
    feats_c = [f for f in FEATS if f[0] not in TAPE_COLS and f[0] in t.columns
               and t[f[0]].notna().sum() >= 60]
    feats_t = [f for f in FEATS if f[0] in TAPE_COLS and f[0] in t.columns and t[f[0]].notna().sum() >= 40]
    tab, base_s, base_c = rule_table(t, feats_c, SEL, CHK)
    tab_t, base_ts, base_tc = (rule_table(t, feats_t, TAPE_SEL, TAPE_CHK) if feats_t else (pd.DataFrame(), {}, {}))
    noise = R.rules_noise(t.assign(**{}), n_fake=200) if len(t) > 200 else {}
    rnd = {}
    if len(tab):
        n = int(tab["сделок проверка"].iloc[0])
        rnd = random_same_size(t, n, CHK)
    tab.to_csv(OUT / "rules.csv", index=False)
    if len(tab_t):
        tab_t.to_csv(OUT / "rules_tape.csv", index=False)
    p1 = chart_deciles(t, feats_c + feats_t, SEL, CHK)
    p2 = chart_rules(tab, base_c, noise)
    p3 = chart_years(t, tab)
    lines = ["# H109, часть 1 (черновик): правила «откат близко»\n",
             f"Случаев падения на 1.5 дневных ATR за 120 минут с признаками: {len(t)} "
             f"({t['year'].min()}–{t['year'].max()}, бумаг {t['tk'].nunique()}). Общая мерка: вход в следующую минуту, "
             f"стоп {STOP} от входа, выход — {EXIT}.\n",
             "**Без всякого правила — то, с чем сравниваем.**\n",
             R.md(pd.DataFrame([{"период": "выбор 2016–2020", **base_s},
                                {"период": "проверка 2021–2026", **base_c}]).round(2)), "",
             "## Правила по свечам, объёму, уровням и рынку\n", R.md(tab) if len(tab) else "нет данных", ""]
    if len(tab_t):
        lines += [f"## Правила по ленте (с 2022, выбор 2022–2023, проверка 2024–2026)\n",
                  f"Без правила на проверке: {base_tc}.\n", R.md(tab_t), ""]
    if noise:
        lines += [f"**Скептик 1 — выдуманные признаки.** {noise['шумовых признаков']} признаков из чистого шума через "
                  f"ту же процедуру: прошли проверку {noise['из них прошли проверку, %']}%, медиана PF проверки "
                  f"{noise['медиана PF проверки у шума']}, 95-я доля {noise['95-я доля PF проверки у шума']} "
                  f"(без правила {noise['PF проверки без правила']}).\n"]
    if rnd and len(tab):
        best = float(tab["PF проверка"].iloc[0])
        lines += [f"**Скептик 2 — случайные правила того же размера.** 2000 случайных наборов по "
                  f"{int(tab['сделок проверка'].iloc[0])} сделок из лет проверки: лучшее правило обыгрывает "
                  f"{rank_vs_random(best, rnd['pf']):.0f}% из них по PF и "
                  f"{rank_vs_random(float(tab['ср. сделка проверка %'].iloc[0]), rnd['mean']):.0f}% по средней "
                  f"сделке.\n"]
    lines += [f"Графики: `{p1.name}`, `{p2.name}`, `{p3.name}`.\n"]
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"готово: {DOC}", flush=True)


if __name__ == "__main__":
    main()
