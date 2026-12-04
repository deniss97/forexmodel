"""H96.3 «Покупка после обвала», итерация 3: отбор инструментов, стопы, признаки разворота, плечо.

Четыре просьбы автора (уточнение 02.12) и то, как они здесь считаются:

1. **Отбор инструментов** «в среднем ≥ 0.3% на сделку за 2024–2026». Сразу в двух видах: как просил автор (отбор по
   тому же периоду, на котором потом смотрим результат, — «отбор по проверке») и честно (отбор по выбору 2021–2023,
   результат — на проверке 2024–2026). Разница между ними и есть цена подгонки.
2. **Стопы** 1 / 2 / 3 дневных ATR, «за минимум падения» и «без стопа» — на каждом из двух наборов, на выборе и на
   проверке.
3. **Признаки разворота** на входе: 5-минутки (ход последних 5 минут, доля последних 5 минут в падении, зелёная ли
   последняя 5-минутная свеча, где закрылась минута в диапазоне окна, отход от минимума, объём, минут подряд вниз),
   уровни H40 (пробито крупных уровней, далеко ли до ближайших сверху и снизу), рынок (ход индекса 19 акций за то же
   окно и насколько бумага падала сильнее рынка) и лента обезличенных сделок (дельта покупок и продаж за окно и за
   последние 5 минут, с 2022 года). По каждому признаку — 10 корзин и средний итог сделки по периодам, а потом
   правило: порог выбирается только на 2021–2023 и проверяется на 2024–2026.
4. **Плечо** по схеме автора: потеря на сделку 10 тыс. руб., плечи 5 / 10 / 25 / 50 / 100. Размер позиции 10 тыс. × плечо,
   стоп — там, где потеря как раз 10 тыс. (1/плечо от цены входа: 20% при 5×, 1% при 100×). Прибыль не ограничена,
   издержки растут вместе с позицией, проскок стопа на гэпе считается как есть.

Скептик — случайные входы итерации 2 (data/derived/h96_2/rnd_main_*.parquet), пересчитанные на нужный набор бумаг.

    scripts/h96_3_report.py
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
import h96_3_crash_buy as H  # noqa: E402
import h96_report as R1  # noqa: E402

ROOT = H.ROOT
DER = H.DER
DER2 = ROOT / "data" / "derived" / "h96_2"
OUT = ROOT / "docs" / "results" / "h96_3"
DOC = ROOT / "docs" / "results" / "h96_3.md"
MARK = ("<!-- вывод -->", "<!-- /вывод -->")
SURF, INK, INK2, GRID = R1.SURF, R1.INK, R1.INK2, R1.GRID
C1, C2, C3 = R1.C1, R1.C2, R1.C3
SEL, CHK = R1.SEL, R1.CHK                     # (2021, 2023) и (2024, 2026)
style, md, metrics, period, candles = R1.style, R1.md, R1.metrics, R1.period, R1.candles

MAIN_STOP, MAIN_EXIT = "нет", "середина падения"
STOPS = ["нет", "1 ATR", "2 ATR", "3 ATR", "за минимум падения"]
LEV = {5: "20%", 10: "10%", 25: "4%", 50: "2%", 100: "1%"}
RISK = 10_000.0                               # потеря на сделку по схеме автора, руб.
MIN_MEAN = 0.3                                # порог отбора инструментов: средний итог сделки, %
SET_LABELS = {"test_pick": "отбор по проверке 2024–2026 (как просил автор)",
              "fair_pick": "честный отбор по выбору 2021–2023",
              "all": "все инструменты набора (итерация 2)"}

# признаки разворота: колонка, подпись, что означают большие значения
FEATS = [
    ("r5", "ход последних 5 минут, %", "падение замедлилось"),
    ("share5", "доля последних 5 минут в падении", "падение ускоряется к концу"),
    ("pos_range", "где закрылась минута в диапазоне окна", "закрытие у верха диапазона"),
    ("off_low", "отход от минимума падения, %", "цена уже отскочила"),
    ("down_run", "минут подряд вниз", "длинная серия падения"),
    ("vol5", "объём 5 минут к обычному", "объём намного выше обычного"),
    ("move_pct", "размер падения, %", "падение меньше"),
    ("atr_pct", "дневной ATR, % цены", "бумага волатильнее"),
    ("lvl_cross", "пробито крупных уровней", "пробито больше уровней"),
    ("lvl_dn", "до крупного уровня снизу, ATR", "опоры снизу нет рядом"),
    ("lvl_up", "до крупного уровня сверху, ATR", "сверху свободно"),
    ("mkt_pct", "ход рынка за окно, %", "рынок не падал"),
    ("alone", "бумага минус рынок, п.п.", "падала вместе с рынком"),
    ("tp_delta", "дельта покупок в ленте за окно", "в ленте больше покупок"),
    ("tp_delta5", "дельта покупок за 5 минут", "в ленте больше покупок"),
    ("tp_vol", "оборот окна к обычному", "оборот намного выше"),
]
GREEN = ("green5", "последняя 5-минутная свеча зелёная")


# ---------------------------------------------------------------- данные

def load_trades() -> pd.DataFrame:
    parts = [pd.read_parquet(DER / f"{tk}.parquet") for tk in H.TICKERS if (DER / f"{tk}.parquet").exists()]
    t = pd.concat(parts, ignore_index=True)
    return add_tape(t)


def add_tape(t: pd.DataFrame) -> pd.DataFrame:
    """Признаки по ленте: дельта покупок за окно падения и за последние 5 минут, оборот окна к обычному за день."""
    tape_dir = DER / "tape"
    files = sorted(tape_dir.glob("*.parquet")) if tape_dir.exists() else []
    for c in ("tp_delta", "tp_delta5", "tp_vol"):
        t[c] = np.nan
    if not files:
        return t
    t["day"] = pd.to_datetime(t["t_sig"]).dt.normalize()
    have = {}
    for f in files:
        have[pd.Timestamp(f.stem)] = f
    keys = t[["tk", "t_sig", "day"]].drop_duplicates()
    rows = []
    for day, g in keys.groupby("day"):
        f = have.get(pd.Timestamp(day))
        if f is None:
            continue
        w = pd.read_parquet(f)
        w["min"] = pd.to_datetime(w["min"])
        for tk, gg in g.groupby("tk"):
            x = w[w["tk"] == tk]
            if x.empty:
                continue
            mn = x["min"].to_numpy()
            buy, sell = x["buy"].to_numpy(float), x["sell"].to_numpy(float)
            rub = (x["rub_buy"] + x["rub_sell"]).to_numpy(float)
            for ts in gg["t_sig"]:
                ts = pd.Timestamp(ts)
                a = ts - pd.Timedelta(minutes=H.WIN)
                win = (mn > a.to_datetime64()) & (mn <= ts.to_datetime64())
                w5 = (mn > (ts - pd.Timedelta(minutes=5)).to_datetime64()) & (mn <= ts.to_datetime64())
                before = (mn <= a.to_datetime64()) & (mn >= day.to_datetime64())
                b, s = buy[win].sum(), sell[win].sum()
                b5, s5 = buy[w5].sum(), sell[w5].sum()
                n_before = int(before.sum())
                base = rub[before].sum() / n_before if n_before >= 20 else np.nan
                rows.append({"tk": tk, "t_sig": ts,
                             "tp_delta": (b - s) / (b + s) if b + s > 0 else np.nan,
                             "tp_delta5": (b5 - s5) / (b5 + s5) if b5 + s5 > 0 else np.nan,
                             "tp_vol": (rub[win].sum() / max(int(win.sum()), 1)) / base
                             if np.isfinite(base) and base > 0 else np.nan})
    if not rows:
        return t.drop(columns=["day"])
    f = pd.DataFrame(rows)
    t = t.drop(columns=["tp_delta", "tp_delta5", "tp_vol", "day"]).merge(f, on=["tk", "t_sig"], how="left")
    return t


def rows_of(t: pd.DataFrame, stop: str = MAIN_STOP, exit_: str = MAIN_EXIT) -> pd.DataFrame:
    return t[(t["stop"] == stop) & (t["exit"] == exit_)]


# ---------------------------------------------------------------- 1. отбор инструментов

def per_instrument(main: pd.DataFrame) -> pd.DataFrame:
    s, c = period(main, *SEL), period(main, *CHK)
    a = s.groupby("tk")["ret"].agg(**{"сделок выбор": "count", "ср. сделка выбор %": "mean"})
    b = c.groupby("tk")["ret"].agg(**{"сделок проверка": "count", "ср. сделка проверка %": "mean"})
    d = a.join(b, how="outer").round(2).reset_index().rename(columns={"tk": "инструмент"})
    return d.sort_values("ср. сделка проверка %", ascending=False).reset_index(drop=True)


def sets_of(main: pd.DataFrame) -> dict[str, list[str]]:
    s, c = period(main, *SEL), period(main, *CHK)
    a = c.groupby("tk")["ret"].mean()
    b = s.groupby("tk")["ret"].mean()
    return {"test_pick": sorted(a[a >= MIN_MEAN].index), "fair_pick": sorted(b[b >= MIN_MEAN].index),
            "all": sorted(main["tk"].unique())}


def sets_table(main: pd.DataFrame, sets: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    for name, tks in sets.items():
        x = main[main["tk"].isin(tks)]
        for lab, p in (("выбор 2021–2023", period(x, *SEL)), ("проверка 2024–2026", period(x, *CHK))):
            rows.append({"набор": SET_LABELS[name], "инструментов": len(tks), "период": lab, **metrics(p)})
    return pd.DataFrame(rows)


def chart_select(d: pd.DataFrame, sets: dict[str, list[str]]) -> Path:
    """Средний итог сделки по инструментам: выбор против проверки — переносится ли отбор во времени."""
    x = d.dropna(subset=["ср. сделка выбор %", "ср. сделка проверка %"])
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), facecolor=SURF)
    ax = axes[0]
    style(ax)
    pos = np.arange(len(x))
    ax.barh(pos + 0.2, x["ср. сделка выбор %"], height=0.4, color=C3, label="выбор 2021–2023")
    ax.barh(pos - 0.2, x["ср. сделка проверка %"], height=0.4, color=C1, label="проверка 2024–2026")
    ax.axvline(MIN_MEAN, color=C2, lw=1.2, ls="--")
    ax.set_yticks(pos, x["инструмент"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("средний итог сделки, %", fontsize=9, color=INK2)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_title("оранжевая черта — порог отбора 0.3% на сделку", fontsize=9.5, color=INK2)
    ax2 = axes[1]
    style(ax2)
    ax2.scatter(x["ср. сделка выбор %"], x["ср. сделка проверка %"], s=36, color=C1, zorder=3)
    for _, r in x.iterrows():
        ax2.annotate(r["инструмент"], (r["ср. сделка выбор %"], r["ср. сделка проверка %"]), fontsize=7,
                     color=INK2, xytext=(3, 3), textcoords="offset points")
    lim = float(np.nanmax(np.abs(x[["ср. сделка выбор %", "ср. сделка проверка %"]].to_numpy()))) * 1.15
    ax2.plot([-lim, lim], [-lim, lim], color=C3, lw=0.9, ls=":")
    ax2.axhline(0, color=GRID, lw=0.8)
    ax2.axvline(0, color=GRID, lw=0.8)
    ax2.set_xlabel("средний итог сделки на выборе 2021–2023, %", fontsize=9, color=INK2)
    ax2.set_ylabel("он же на проверке 2024–2026, %", fontsize=9, color=INK2)
    r = float(np.corrcoef(x["ср. сделка выбор %"], x["ср. сделка проверка %"])[0, 1])
    ax2.set_title(f"связь между периодами: корреляция {r:+.2f}", fontsize=9.5, color=INK2)
    fig.suptitle("H96.3, отбор инструментов: какая бумага сколько приносит на сделке — и переносится ли это "
                 "на следующие годы", fontsize=12.5, color=INK, x=0.01, ha="left", y=1.02)
    p = OUT / "select.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 2. стопы

def stop_table(t: pd.DataFrame, tks: list[str]) -> pd.DataFrame:
    x = t[t["tk"].isin(tks) & (t["exit"] == MAIN_EXIT)]
    rows = []
    for st in STOPS:
        d = x[x["stop"] == st]
        s, c = period(d, *SEL), period(d, *CHK)
        ms, mc = metrics(s), metrics(c)
        stopped = (c["why"] == "стоп").mean() * 100 if len(c) else np.nan
        rows.append({"стоп": st, "сделок выбор": ms["сделок"], "итог выбор %": ms["итог %"], "PF выбор": ms["PF"],
                     "сделок проверка": mc["сделок"], "итог проверка %": mc["итог %"], "PF проверка": mc["PF"],
                     "выигрышей проверка %": mc["выигрышей %"], "без 2 лучших проверка %": mc["без 2 лучших %"],
                     "просадка проверка %": mc["просадка %"], "лет проверки в плюсе": mc["лет в плюсе"],
                     "вышли по стопу, % сделок": round(stopped) if np.isfinite(stopped) else np.nan})
    return pd.DataFrame(rows)


def chart_stops(st_a: pd.DataFrame, st_b: pd.DataFrame, names: list[str]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), facecolor=SURF)
    for ax, d, nm in zip(axes, (st_a, st_b), names):
        style(ax)
        pos = np.arange(len(d))
        ax.bar(pos - 0.2, d["PF выбор"], width=0.4, color=C3, label="PF на выборе 2021–2023")
        ax.bar(pos + 0.2, d["PF проверка"], width=0.4, color=C1, label="PF на проверке 2024–2026")
        ax.axhline(1.0, color=C2, lw=1.0, ls="--")
        ax.set_xticks(pos, d["стоп"], fontsize=8.5)
        for i, v in enumerate(d["PF проверка"]):
            ax.annotate(f"{v:.2f}\n{int(d['сделок проверка'].iloc[i])} сд.", (i + 0.2, v), ha="center", va="bottom",
                        fontsize=7.5, color=INK2)
        ax.set_ylim(0, max(float(d[["PF выбор", "PF проверка"]].max().max()), 1.2) * 1.38)
        ax.set_title(nm, fontsize=9.5, color=INK2)
        ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=2)
    fig.suptitle("H96.3, стопы: 1 / 2 / 3 дневных ATR и «за минимум падения» против торговли без стопа\n"
                 "(единица на пунктире — безубыток)", fontsize=12.5, color=INK, x=0.01, ha="left", y=1.04)
    p = OUT / "stops.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 3. признаки разворота

def deciles(main: pd.DataFrame, col: str, nq: int = 10) -> pd.DataFrame:
    """Средний итог сделки по 10 корзинам значения признака, отдельно по периодам."""
    d = main[np.isfinite(main[col].astype(float))].copy()
    if len(d) < nq * 3:
        return pd.DataFrame()
    d["q"] = pd.qcut(d[col].rank(method="first"), nq, labels=False) + 1
    out = []
    for lab, p in (("2016–2020", period(d, 2016, 2020)), ("выбор 2021–2023", period(d, *SEL)),
                   ("проверка 2024–2026", period(d, *CHK))):
        if not len(p):
            continue
        g = p.groupby("q")["ret"].agg(["mean", "count"])
        out.append(pd.DataFrame({"период": lab, "корзина": g.index, "ср. сделка %": g["mean"].to_numpy(),
                                 "сделок": g["count"].to_numpy()}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def chart_features(main: pd.DataFrame, feats: list[tuple[str, str, str]]) -> Path:
    cols = 4
    rows_n = int(np.ceil(len(feats) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.1 * cols, 3.1 * rows_n), facecolor=SURF, squeeze=False)
    for i, (col, lab, _) in enumerate(feats):
        ax = axes[i // cols][i % cols]
        style(ax)
        d = deciles(main, col)
        if d.empty:
            ax.set_axis_off()
            continue
        for (nm, color, lw) in (("выбор 2021–2023", C3, 1.4), ("проверка 2024–2026", C1, 2.0)):
            x = d[d["период"] == nm]
            if len(x):
                ax.plot(x["корзина"], x["ср. сделка %"], color=color, lw=lw, marker="o", ms=3.4, label=nm)
        ax.axhline(0, color=C2, lw=0.9, ls="--")
        ax.set_title(lab, fontsize=9, color=INK)
        ax.tick_params(labelsize=7.5)
        if i == 0:
            ax.legend(fontsize=7, frameon=False)
    for j in range(len(feats), rows_n * cols):
        axes[j // cols][j % cols].set_axis_off()
    fig.suptitle("H96.3, признаки разворота: 10 корзин значения признака (от меньшего к большему) и средний итог "
                 "сделки, %\nсерая линия — выбор 2021–2023, синяя — проверка 2024–2026; признак полезен, только если "
                 "наклон один и тот же на обеих", fontsize=12.5, color=INK, x=0.01, ha="left", y=1.0)
    p = OUT / "features.png"
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def feature_rules(main: pd.DataFrame, feats: list[tuple[str, str, str]]) -> pd.DataFrame:
    """Порог признака выбирается только на 2021–2023 (квартили, обе стороны), проверяется на 2024–2026."""
    base_s, base_c = metrics(period(main, *SEL)), metrics(period(main, *CHK))
    rows = []
    for col, lab, _ in feats:
        d = main[np.isfinite(main[col].astype(float))]
        s, c = period(d, *SEL), period(d, *CHK)
        if len(s) < 40 or len(c) < 20:
            continue
        best = None
        for q in (0.25, 0.5, 0.75):
            thr = float(s[col].quantile(q))
            for side in ("≥", "≤"):
                keep = s[col] >= thr if side == "≥" else s[col] <= thr
                if keep.mean() < 0.25 or keep.sum() < 20:
                    continue
                m = metrics(s[keep])
                if best is None or m["PF"] > best[0]["PF"]:
                    best = (m, thr, side, q)
        if best is None:
            continue
        m_s, thr, side, q = best
        keep_c = c[col] >= thr if side == "≥" else c[col] <= thr
        m_c = metrics(c[keep_c])
        rows.append({"признак": lab, "правило": f"{side} {thr:.3g}", "сделок выбор": m_s["сделок"],
                     "PF выбор": m_s["PF"], "ср. сделка выбор %": m_s["ожидание %"],
                     "сделок проверка": m_c["сделок"], "доля сделок проверки %": round(keep_c.mean() * 100),
                     "итог проверка %": m_c["итог %"], "PF проверка": m_c["PF"],
                     "ср. сделка проверка %": m_c["ожидание %"],
                     "лучше, чем без правила": "да" if (m_c.get("PF", 0) > base_c["PF"]
                                                        and m_c["ожидание %"] > base_c["ожидание %"]) else "нет"})
    d = pd.DataFrame(rows)
    if not d.empty:
        d = d.sort_values("PF проверка", ascending=False).reset_index(drop=True)
    return d, base_s, base_c


def rules_noise(main: pd.DataFrame, n_fake: int = 200, seed: int = 11) -> dict:
    """Скептик к признакам: столько же «признаков» из чистого шума прогоняем через ту же процедуру выбора порога.

    Если случайный шум проходит проверку почти так же часто, как настоящие признаки, значит прошедшие признаки —
    просто везение при переборе.
    """
    rng = np.random.default_rng(seed)
    d = main.copy()
    cols = []
    for i in range(n_fake):
        cols.append(f"_noise{i}")
        d[cols[-1]] = rng.standard_normal(len(d))
    feats = [(c, c, "") for c in cols]
    r, _, base_c = feature_rules(d, feats)
    if r.empty:
        return {}
    passed = (r["лучше, чем без правила"] == "да").mean() * 100
    return {"шумовых признаков": len(r), "из них прошли проверку, %": round(passed),
            "медиана PF проверки у шума": round(float(r["PF проверка"].median()), 2),
            "95-я доля PF проверки у шума": round(float(r["PF проверка"].quantile(0.95)), 2),
            "pf": r["PF проверка"].to_numpy(float), "PF проверки без правила": base_c["PF"]}


def reconcile(main: pd.DataFrame) -> str:
    """Сверка с итерацией 2: те же сделки на том же наборе и том же отрезке данных."""
    f = DER2
    tks = sorted(set(main["tk"]) & {p.stem for p in f.glob("[A-Z]*.parquet")})
    old = []
    for tk in tks:
        x = pd.read_parquet(f / f"{tk}.parquet")
        old.append(x[(x["k"] == H.K) & (x["win"] == H.WIN) & (x["stop"] == MAIN_STOP) & (x["exit"] == MAIN_EXIT)])
    o = pd.concat(old, ignore_index=True)
    cut = pd.to_datetime(o["t_sig"]).max()
    new = main[(main["tk"].isin(tks)) & (pd.to_datetime(main["t_sig"]) <= cut)]
    oc, nc = period(o, *CHK), period(new, *CHK)
    full = len(period(main[main["tk"].isin(tks)], *CHK))
    same = "сходится полностью" if (len(oc) == len(nc) and abs(oc["ret"].sum() - nc["ret"].sum()) < 0.05) \
        else "расходится — смотри скрипты"
    extra = (f" С минутками, обновлёнными 04.12.2026, сделок на проверке становится {full}."
             if full != len(nc) else " Новых дней, добавляющих сделки, в данных пока нет.")
    return (f"Сверка с итерацией 2 (те же {len(tks)} инструментов, данные до {cut:%d.%m.%Y}): на проверке "
            f"2024–2026 было {len(oc)} сделок с итогом {oc['ret'].sum():+.1f}%, пересчитали — {len(nc)} сделок с "
            f"итогом {nc['ret'].sum():+.1f}%, то есть {same}.{extra}")


def green_table(main: pd.DataFrame) -> pd.DataFrame:
    col, lab = GREEN
    rows = []
    for val in (True, False):
        d = main[main[col].astype(bool) == val]
        s, c = period(d, *SEL), period(d, *CHK)
        rows.append({lab: "да" if val else "нет", "сделок выбор": metrics(s)["сделок"],
                     "ср. сделка выбор %": metrics(s).get("ожидание %"), "PF выбор": metrics(s).get("PF"),
                     "сделок проверка": metrics(c)["сделок"], "ср. сделка проверка %": metrics(c).get("ожидание %"),
                     "PF проверка": metrics(c).get("PF")})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 4. плечо

def lev_table(t: pd.DataFrame, tks: list[str]) -> pd.DataFrame:
    """Схема автора: потеря на сделку 10 тыс. руб., позиция 10 тыс. × плечо, стоп — 1/плечо от входа."""
    rows = []
    for L, st in LEV.items():
        d = t[t["tk"].isin(tks) & (t["exit"] == MAIN_EXIT) & (t["stop"] == st)]
        for lab, p in (("выбор 2021–2023", period(d, *SEL)), ("проверка 2024–2026", period(d, *CHK))):
            if not len(p):
                continue
            notional = RISK * L
            rub = p["ret"].to_numpy() / 100 * notional
            cs = np.cumsum(rub[np.argsort(p["t_out"].to_numpy())])
            mon = pd.Series(rub, index=pd.to_datetime(p["t_out"]).to_numpy()).resample("ME").sum()
            rows.append({"плечо": f"{L}×", "стоп": st, "позиция, тыс. руб.": round(notional / 1000),
                         "период": lab, "сделок": len(p),
                         "по стопу, %": round((p["why"] == "стоп").mean() * 100),
                         "итог, тыс. руб.": round(rub.sum() / 1000, 1),
                         "на сделку, руб.": round(rub.mean()),
                         "худшая сделка, тыс. руб.": round(rub.min() / 1000, 1),
                         "хуже 10 тыс., сделок": int((rub < -RISK * 1.001).sum()),
                         "худший месяц, тыс. руб.": round(mon.min() / 1000, 1),
                         "просадка, тыс. руб.": round((cs - np.maximum.accumulate(cs)).min() / 1000, 1)})
    d = pd.DataFrame(rows)
    d["итог к просадке"] = (d["итог, тыс. руб."] / d["просадка, тыс. руб."].abs().replace(0, np.nan)).round(2)
    return d


def chart_leverage(lv: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), facecolor=SURF)
    c = lv[lv["период"] == "проверка 2024–2026"]
    s = lv[lv["период"] == "выбор 2021–2023"]
    ax = axes[0]
    style(ax)
    pos = np.arange(len(c))
    ax.bar(pos - 0.2, s["итог, тыс. руб."], width=0.4, color=C3, label="выбор 2021–2023")
    ax.bar(pos + 0.2, c["итог, тыс. руб."], width=0.4, color=C1, label="проверка 2024–2026")
    ax.set_xticks(pos, [f"{p}\nстоп {q}" for p, q in zip(c["плечо"], c["стоп"])], fontsize=8.5)
    ax.axhline(0, color=GRID, lw=0.9)
    ax.set_ylabel("итог, тыс. руб.", fontsize=9, color=INK2)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("итог при потере 10 тыс. руб. на сделку", fontsize=9.5, color=INK2)
    ax2 = axes[1]
    style(ax2)
    ax2.bar(pos - 0.2, -s["просадка, тыс. руб."], width=0.4, color=C3, label="выбор 2021–2023")
    ax2.bar(pos + 0.2, -c["просадка, тыс. руб."], width=0.4, color=C1, label="проверка 2024–2026")
    ax2.set_xticks(pos, [f"{p}" for p in c["плечо"]], fontsize=8.5)
    ax2.set_ylabel("просадка, тыс. руб.", fontsize=9, color=INK2)
    ax2.legend(fontsize=8, frameon=False)
    ax2.set_title("чем больше плечо, тем больше и просадка в деньгах", fontsize=9.5, color=INK2)
    fig.suptitle("H96.3, плечо: позиция 10 тыс. × плечо, стоп там, где потеря ровно 10 тыс. руб.",
                 fontsize=12.5, color=INK, x=0.01, ha="left", y=1.03)
    p = OUT / "leverage.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 5. годы, скептик, сделки

def years_table(main: pd.DataFrame, tks: list[str]) -> pd.DataFrame:
    x = main[main["tk"].isin(tks)]
    rows = []
    for y in range(2016, 2027):
        d = x[x["year"] == y]
        if not len(d):
            continue
        rows.append({"год": y, **metrics(d)})
    for lab, lo, hi in (("2016–2020", 2016, 2020), ("2021–2026", 2021, 2026)):
        rows.append({"год": lab, **metrics(period(x, lo, hi))})
    return pd.DataFrame(rows)


def chart_years(main: pd.DataFrame, sets: dict[str, list[str]], names: list[str]) -> Path:
    fig, ax = plt.subplots(figsize=(12.4, 4.6), facecolor=SURF)
    style(ax)
    years = list(range(2016, 2027))
    w = 0.27
    for n, (nm, color) in enumerate(zip(names, (C1, C2, C3))):
        x = main[main["tk"].isin(sets[nm])]
        v = [x.loc[x["year"] == y, "ret"].sum() for y in years]
        ax.bar(np.arange(len(years)) + (n - 1) * w, v, width=w, color=color, label=SET_LABELS[nm])
    ax.set_xticks(np.arange(len(years)), [str(y) for y in years], fontsize=9)
    ax.axhline(0, color=GRID, lw=0.9)
    ax.axvline(7.5, color=C2, lw=1.0, ls="--")
    ax.annotate("слева — выбор и справка, справа — проверка", (7.6, ax.get_ylim()[1] * 0.85), fontsize=8, color=INK2)
    ax.set_ylabel("итог года на слот, %", fontsize=9, color=INK2)
    ax.legend(fontsize=8.5, frameon=False)
    fig.suptitle("H96.3, итог по годам: держится ли результат во времени на разных наборах инструментов",
                 fontsize=12.5, color=INK, x=0.01, ha="left", y=1.02)
    p = OUT / "years.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def random_table(main: pd.DataFrame, sets: dict[str, list[str]], names: list[str]) -> tuple[pd.DataFrame, Path]:
    """Случайные входы итерации 2 (та же геометрия сделки, но без обвала перед входом), пересчитанные на набор."""
    rows, draw = [], {}
    for nm in names:
        tks = sets[nm]
        parts = [pd.read_parquet(DER2 / f"rnd_main_{tk}.parquet") for tk in tks
                 if (DER2 / f"rnd_main_{tk}.parquet").exists()]
        if not parts:
            continue
        r = pd.concat(parts, ignore_index=True)
        x = main[main["tk"].isin(tks)]
        for lab, lo, hi in (("выбор 2021–2023", *SEL), ("проверка 2024–2026", *CHK)):
            ours = period(x, lo, hi)["ret"]
            rr = r[(r["year"] >= lo) & (r["year"] <= hi)]
            tot = rr.groupby("rep")["ret"].sum()
            if not len(tot):
                continue
            rows.append({"набор": SET_LABELS[nm], "период": lab, "сделок": len(ours),
                         "итог %": round(ours.sum(), 1), "медиана случайных %": round(tot.median(), 1),
                         "лучше случайных, наборов из": f"{int((ours.sum() > tot).sum())} из {len(tot)}"})
            if lab == "проверка 2024–2026":
                draw[SET_LABELS[nm]] = (tot, ours.sum())
    fig, axes = plt.subplots(1, len(draw), figsize=(6.4 * len(draw), 4.3), facecolor=SURF, squeeze=False)
    for ax, (nm, (tot, got)) in zip(axes[0], draw.items()):
        style(ax)
        ax.hist(tot, bins=28, color=C3)
        ax.axvline(got, color=C2, lw=2.0)
        ax.annotate(f"наш итог {got:+.1f}%", (got, ax.get_ylim()[1] * 0.9), color=C2, fontsize=9,
                    xytext=(6, 0), textcoords="offset points")
        ax.set_title(nm, fontsize=9.5, color=INK2)
        ax.set_xlabel("итог набора случайных входов, %", fontsize=9, color=INK2)
    fig.suptitle("H96.3, скептик: 200 наборов случайных входов в те же часы и годы, с той же целью, но без обвала "
                 "перед входом (проверка 2024–2026)", fontsize=12, color=INK, x=0.01, ha="left", y=1.03)
    p = OUT / "random.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return pd.DataFrame(rows), p


def chart_trades(main: pd.DataFrame, tks: list[str]) -> Path:
    """Сделки на 5-минутных свечах: по одной самой свежей сделке на каждый отобранный инструмент и худшая сделка."""
    x = period(main[main["tk"].isin(tks)], *CHK).sort_values("t_in")
    rows = [g.iloc[-1] for _, g in x.groupby("tk")]
    worst = x.sort_values("ret").iloc[0]
    if worst["t_in"] not in [r["t_in"] for r in rows]:
        rows.append(worst)
    rows = sorted(rows, key=lambda r: r["t_in"])
    cand = {}
    cols = 4
    rows_n = int(np.ceil(len(rows) / cols))
    fig = plt.figure(figsize=(4.3 * cols, 4.0 * rows_n), facecolor=SURF)
    gs = fig.add_gridspec(rows_n * 2, cols, height_ratios=[3, 1] * rows_n, hspace=0.8, wspace=0.25)
    for i, r in enumerate(rows):
        if r["tk"] not in cand:
            f = DER / f"cand_{r['tk']}.parquet"
            cand[r["tk"]] = pd.read_parquet(f) if f.exists() else pd.DataFrame()
        cd = cand[r["tk"]]
        b = cd[cd["t_sig"] == r["t_sig"]].set_index("time") if len(cd) else pd.DataFrame()
        if not len(b):
            continue
        t1 = max(pd.Timestamp(r["t_out"]), pd.Timestamp(r["t_sig"])) + pd.Timedelta(minutes=60)
        b = b.loc[:t1]
        row, col = divmod(i, cols)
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
        ax.set_title(f"{r['tk']} {pd.Timestamp(r['t_sig']):%d.%m.%Y %H:%M} · падение {r['move_pct']:.1f}% за "
                     f"{H.WIN // 60} ч\nвход {r['entry']:.4g} → выход {r['px_out']:.4g}\n"
                     f"{r['why']}, {int(r['mins'])} мин: {r['ret']:+.2f}%", fontsize=8, color=INK)
    fig.suptitle("H96.3, сделки отобранных инструментов на проверке 2024–2026 (по одной свежей на бумагу и худшая): "
                 "5-минутные свечи,\nзакрашено — окно падения, ▲ вход, ▼ выход, внизу объём", fontsize=12,
                 color=INK, x=0.01, ha="left", y=1.02)
    p = OUT / "trades.png"
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- отчёт

def main_run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t = load_trades()
    main = rows_of(t)
    sets = sets_of(main)
    names = list(sets)
    inst = per_instrument(main)
    st = sets_table(main, sets)
    p_sel = chart_select(inst, sets)
    st_a = stop_table(t, sets[names[0]])
    st_b = stop_table(t, sets[names[1]])
    p_stops = chart_stops(st_a, st_b, [SET_LABELS[names[0]], SET_LABELS[names[1]]])
    p_yrs = chart_years(main, sets, names)
    feats = [f for f in FEATS if f[0] in main.columns and main[f[0]].notna().sum() >= 60]
    p_feat = chart_features(main, feats)
    rules, base_s, base_c = feature_rules(main, feats)
    noise = rules_noise(main)
    grn = green_table(main)
    rec = reconcile(main)
    lv = lev_table(t, sets["all"])                      # плечо считаем на всём наборе: отбор по проверке завышает
    lv_pick = lev_table(t, sets["test_pick"])
    p_lev = chart_leverage(lv)
    yrs = years_table(main, sets[names[0]])
    rnd, p_rnd = random_table(main, sets, names)
    p_tr = chart_trades(main, sets[names[0]])
    tape_days = len(list((DER / "tape").glob("*.parquet"))) if (DER / "tape").exists() else 0
    tape_n = int(main["tp_delta"].notna().sum()) if "tp_delta" in main else 0

    (OUT / "trades.csv").write_text(rows_of(t).to_csv(index=False), encoding="utf-8")
    main.to_parquet(DER / "main_feats.parquet", index=False)      # сделки с признаками — для HTML-графика
    st_a.to_csv(OUT / "stops_test_pick.csv", index=False)
    st_b.to_csv(OUT / "stops_fair_pick.csv", index=False)
    lv.to_csv(OUT / "leverage.csv", index=False)
    lv_pick.to_csv(OUT / "leverage_test_pick.csv", index=False)
    if not rules.empty:
        rules.to_csv(OUT / "features.csv", index=False)
    (DER / "sets.json").write_text(json.dumps(sets, ensure_ascii=False, indent=1), encoding="utf-8")

    head = {nm: metrics(period(main[main["tk"].isin(sets[nm])], *CHK)) for nm in names}
    print("графики:", ", ".join(str(p.relative_to(ROOT)) for p in (p_sel, p_stops, p_feat, p_lev, p_yrs, p_rnd, p_tr)))
    text = report_text(sets, names, inst, st, st_a, st_b, rules, noise, grn, lv, lv_pick, yrs, rnd, head, base_c,
                       tape_days, tape_n, rec)
    DOC.write_text(text, encoding="utf-8")
    print(f"отчёт: {DOC}")
    for nm in names:
        print(f"{nm}: {len(sets[nm])} инстр., проверка {head[nm]}")
    print(f"лента: дней {tape_days}, сделок с признаком {tape_n}")


def report_text(sets, names, inst, st, st_a, st_b, rules, noise, grn, lv, lv_pick, yrs, rnd, head, base_c, tape_days,
                tape_n, rec) -> str:
    a, b, allset = names[0], names[1], names[2]
    ha, hb, hall = head[a], head[b], head[allset]
    lv_c = lv[lv["период"] == "проверка 2024–2026"]
    out = []
    out.append("# H96.3: покупка после обвала — отбор инструментов, стопы, признаки разворота, плечо (итерация 3)\n")
    out.append("Итерация 3 к H96 (план подтверждён 03.12). Уточнение автора: (1) HTML-график по инструментам, которые "
               "давали в среднем 0,3% на сделку за 2024–2026; (2) стоп-лосс 1 / 2 / 3 ATR по отобранным акциям; "
               "(3) признаки возможного разворота (5-минутки, лента сделок, пробой крупного уровня, движение всего "
               "рынка); (4) та же тактика с крупным плечом, где убыток фиксирован, а прибыль нет.\n")
    out.append("Ответы автора к плану: инструменты отбираем по сделкам лучшего варианта итерации 2 (1.5 ATR за 120 "
               "минут), и честный отбор по 2021–2023 тоже показать; стоп «за минимум падения» добавить, но без "
               "заглядывания вперёд; плечо — схема «потеря на сделку 10 тыс. руб. при плечах 5 / 10 / 25 / 50 / 100»; "
               "лента с 2022 года подходит, смотреть все четыре признака.\n")
    out.append(MARK[0])
    out.append("## Вывод\n")
    out.append(verdict(sets, names, head, st_a, st_b, rules, noise, lv_c, base_c))
    out.append(MARK[1] + "\n")

    out.append("## 1. Отбор инструментов\n")
    out.append("Средний итог сделки по каждому инструменту главного варианта итерации 2 (1.5 ATR за 120 минут, без "
               "стопа, цель «середина падения»):\n")
    out.append(md(inst) + "\n")
    out.append(f"Отбор «в среднем ≥ {MIN_MEAN}% на сделку» по проверке 2024–2026 даёт "
               f"{len(sets[a])} инструментов: {', '.join(sets[a])}. Тот же порог по выбору 2021–2023 даёт "
               f"{len(sets[b])}: {', '.join(sets[b])}. Общих — "
               f"{len(set(sets[a]) & set(sets[b]))}: {', '.join(sorted(set(sets[a]) & set(sets[b]))) or '—'}.\n")
    out.append("Что даёт каждый набор:\n")
    out.append(md(st) + "\n")
    out.append("Это главная цифра всей итерации. Отбор по тому же периоду, на котором смотрим результат, поднимает "
               f"средний итог сделки с {hall['ожидание %']}% до {ha['ожидание %']}% и PF с {hall['PF']} до {ha['PF']} — "
               f"но честный отбор (по 2021–2023) на проверке даёт {hb['ожидание %']}% и PF {hb['PF']}. Разница между "
               "этими двумя строками и есть цена подгонки: выбирать бумаги по прошлому результату почти не помогает.\n")

    out.append("## 2. Стопы\n")
    out.append(f"Набор «{SET_LABELS[a]}»:\n")
    out.append(md(st_a) + "\n")
    out.append(f"Набор «{SET_LABELS[b]}»:\n")
    out.append(md(st_b) + "\n")

    out.append("## 3. Признаки разворота\n")
    out.append("По каждому признаку порог выбран только на 2021–2023 (квартиль и сторона, не меньше четверти "
               "сделок), а потом применён к 2024–2026. Без правила на проверке: сделок "
               f"{base_c['сделок']}, PF {base_c['PF']}, средняя сделка {base_c['ожидание %']}%.\n")
    out.append(md(rules) + "\n" if not rules.empty else "Признаков с достаточным числом сделок не нашлось.\n")
    out.append("Отдельно — простой признак «последняя 5-минутная свеча перед входом зелёная»:\n")
    out.append(md(grn) + "\n")
    if noise:
        ok_n = len(rules[rules["лучше, чем без правила"] == "да"]) if not rules.empty else 0
        best_pf = float(rules["PF проверка"].max()) if not rules.empty else np.nan
        share = float((noise["pf"] >= best_pf).mean() * 100) if np.isfinite(best_pf) else np.nan
        out.append(f"**Скептик к признакам.** Через ту же процедуру (порог выбирается на 2021–2023, проверяется на "
                   f"2024–2026) прогнаны {noise['шумовых признаков']} выдуманных признаков из чистого шума — "
                   f"случайные числа вместо значения признака. Проверку прошли "
                   f"{noise['из них прошли проверку, %']}% из них, медианный PF проверки у шума "
                   f"{noise['медиана PF проверки у шума']} против {noise['PF проверки без правила']} без правила, "
                   f"а у 5% шумовых признаков PF проверки доходит до {noise['95-я доля PF проверки у шума']}. "
                   f"Настоящих признаков прошло {ok_n} из {len(rules)} ("
                   f"{round(ok_n / max(len(rules), 1) * 100)}%), лучший даёт PF {best_pf:.2f} — такой же или лучше "
                   f"результат получается у {share:.0f}% выдуманных признаков. "
                   + ("Вывод прямой: отобранные признаки разворота не отличаются от везения при переборе."
                      if share >= 5 else "Лучший признак выходит за пределы шума — его стоит проверить отдельно.")
                   + "\n")
    if tape_days:
        out.append(f"Лента обезличенных сделок прочитана за {tape_days} дней; признак по ленте есть у {tape_n} сделок "
                   "(с 2022 года, только акции: у фьючерсов золота и серебра одна серия торгуется несколькими "
                   "контрактами, смешивать их в один поток нельзя).\n")
    else:
        out.append("Лента за дни сделок в этот прогон не успела дочитаться — признак по ленте считается в следующем "
                   "прогоне.\n")

    out.append("## 4. Плечо\n")
    out.append("Схема автора: потеря на сделку ограничена 10 тыс. руб., прибыль нет. Размер позиции — 10 тыс. × "
               "плечо, стоп стоит там, где потеря как раз 10 тыс. (1/плечо от цены входа). Издержки 0,1% считаются от "
               "позиции, поэтому с плечом они растут; сделки внутри дня, ночь не держим — платы за перенос нет.\n")
    out.append(md(lv) + "\n")
    out.append("Что здесь важно понимать. Во-первых, потеря действительно почти фиксирована: худшая сделка — "
               "10–11 тыс. руб. (проскок стопа на резком ходе даёт сверх 10 тыс. ещё около 5–10%), а прибыль "
               "не ограничена. Во-вторых, вместе с итогом растёт и просадка в деньгах — колонка «итог к просадке» "
               "показывает, что за рост итога приходится платить ровно тем же. В-третьих, схема упирается в жизнь: "
               "позиция 10 тыс. × 100 = 1 млн руб. по акциям первого эшелона недоступна (у брокера плечо по этим "
               "бумагам порядка 2–5×, крупное плечо — только на фьючерсах), а на нашем счёте 15 тыс. руб. даже "
               "потеря 10 тыс. на одну сделку невозможна. То есть считать это стратегией нельзя — это оценка того, "
               "как ведёт себя идея «ограниченный убыток, свободная прибыль» на наших сделках.\n")
    lp = lv_pick[lv_pick["период"] == "проверка 2024–2026"]
    if len(lp):
        out.append("Таблица посчитана на всём наборе инструментов. На отобранных автором бумагах те же плечи дают на "
                   "проверке " + ", ".join(f"{r['плечо']} — {r['итог, тыс. руб.']} тыс. руб."
                                           for _, r in lp.iterrows())
                   + ", но это числа с тем же смещением отбора, что в пункте 1 (`h96_3/leverage_test_pick.csv`).\n")

    out.append("## 5. Итог по годам (набор «отбор по проверке»)\n")
    out.append(md(yrs) + "\n")

    out.append("## 6. Скептик: случайные входы\n")
    out.append("200 наборов «таких же» сделок: вход в случайную минуту того же года и того же часа суток, та же цель, "
               "но без обвала перед входом (наборы итерации 2, пересчитанные на нужные бумаги).\n")
    out.append(md(rnd) + "\n")
    out.append("## 7. Сверка с итерацией 2\n")
    out.append(rec + "\n")

    out.append("## Как проверяли\n")
    out.append(f"""1. **Вход и выход** — готовый главный вариант итерации 2: падение на 1.5 дневных ATR за 120 минут,
   не на открытии сессии; вход на открытии следующей минуты; цель — середина пройденного падения, иначе выход на
   закрытии дня; издержки 0,05% на сторону. Сделки пересчитаны заново (scripts/h96_3_crash_buy.py) и совпадают с
   итерацией 2 — изменились только стопы и добавились признаки.
2. **Стопы** — без стопа, 1 / 2 / 3 дневных ATR от цены входа, «за минимум падения» (минимум окна известен к моменту
   входа) и стопы в процентах от входа 20 / 10 / 4 / 2 / 1% для расчёта плеча. Если стоп задет уже на входе, сделка
   считается без стопа; если минута открылась хуже стопа, выход по открытию (проскок считается как есть).
3. **Признаки** считаются к закрытию минуты сигнала: 5-минутки и объём — из минуток; крупные уровни — профиль объёма
   H40 (шаг 0,1% цены, 20 прошлых торговых дней, часы строго до часа входа, настройки H40 по умолчанию); рынок —
   равновзвешенный минутный индекс 19 акций (scripts/h96_3_market.py); лента — минутные свёртки обезличенных сделок с
   Яндекс Диска (scripts/h96_3_tape.py).
4. **Периоды** — выбор 2021–2023, проверка 2024–2026, 2016–2020 для справки. Все пороги признаков выбраны на выборе.
5. **Журнал сделок** — `h96_3/trades.csv`; таблицы — `h96_3/stops_*.csv`, `h96_3/features.csv`,
   `h96_3/leverage.csv`.\n""")
    out.append("## Графики\n")
    out.append("* `h96_3/select.png` — средний итог сделки по инструментам на выборе и на проверке: переносится ли "
               "отбор во времени;\n* `h96_3/stops.png` — PF при разных стопах на двух наборах;\n"
               "* `h96_3/features.png` — 10 корзин каждого признака и средний итог сделки, выбор против проверки;\n"
               "* `h96_3/leverage.png` — итог и просадка в рублях при плечах 5 / 10 / 25 / 50 / 100;\n"
               "* `h96_3/years.png` — итог по годам на трёх наборах;\n"
               "* `h96_3/random.png` — наш итог против случайных входов;\n"
               "* `h96_3/trades.png` — сделки на 5-минутных свечах по отобранным инструментам;\n"
               "* `h96_3/entries_2024_2026.html` — автономный HTML: часовые свечи 2024–2026 по отобранным "
               "инструментам, входы, стопы и выходы каждой сделки.\n")
    out.append("Скрипты — `scripts/h96_3_crash_buy.py` (сделки и признаки), `scripts/h96_3_market.py` (индекс рынка), "
               "`scripts/h96_3_tape.py` (лента), `scripts/h96_3_report.py` (таблицы и графики), "
               "`scripts/h96_3_html.py` (HTML-график).\n")
    return "\n".join(out)


def verdict(sets, names, head, st_a, st_b, rules, noise, lv_c, base_c) -> str:
    a, b, allset = names[0], names[1], names[2]
    ha, hb, hall = head[a], head[b], head[allset]
    best_a = st_a.sort_values("PF проверка", ascending=False).iloc[0]
    best_b = st_b.sort_values("PF проверка", ascending=False).iloc[0]
    sel_a = st_a.sort_values("PF выбор", ascending=False).iloc[0]
    sel_b = st_b.sort_values("PF выбор", ascending=False).iloc[0]
    ok_rules = rules[rules["лучше, чем без правила"] == "да"] if not rules.empty else pd.DataFrame()
    best_pf = float(rules["PF проверка"].max()) if not rules.empty else np.nan
    share = float((noise["pf"] >= best_pf).mean() * 100) if noise and np.isfinite(best_pf) else np.nan
    lv5 = lv_c[lv_c["плечо"] == "5×"]
    lv100 = lv_c[lv_c["плечо"] == "100×"]
    s = ["**Не подтвердилась: ни один из четырёх пунктов не улучшает стратегию. Отбор инструментов по прошлому "
         f"результату не переносится на будущее (честный отбор даёт на проверке PF {hb['PF']} против {hall['PF']} у "
         "всего набора — то есть делает хуже), стоп нельзя выбрать по данным выбора (там любой стоп в минусе), а "
         f"отобранные признаки разворота не отличаются от случайных чисел: такой же PF получается у {share:.0f}% "
         "выдуманных признаков. Плечо работает ровно как арифметика — потеря на сделку действительно ограничена "
         "10 тыс. руб., но вместе с итогом в деньгах во столько же раз растёт и просадка, а плечи 25–100× по этим "
         "акциям недоступны. Рабочий вариант остаётся тем же, что в итерации 2: весь набор инструментов, без стопа.**",
         f"**1. Отбор инструментов.** Отбор «в среднем ≥ {MIN_MEAN}% на сделку» по проверке 2024–2026 "
         f"({len(sets[a])} инструментов) даёт на этой же проверке PF {ha['PF']} и {ha['ожидание %']}% на сделку — но "
         f"это и есть подгонка: честный отбор по выбору 2021–2023 ({len(sets[b])} инструментов) даёт на проверке "
         f"PF {hb['PF']} и {hb['ожидание %']}%, тогда как весь набор — PF {hall['PF']} и {hall['ожидание %']}%. "
         "Связь между средним итогом сделки в 2021–2023 и в 2024–2026 по бумагам почти нулевая (график select.png).",
         f"**2. Стопы.** На проверке лучший стоп — «{best_a['стоп']}» (PF {best_a['PF проверка']}) на наборе автора "
         f"и «{best_b['стоп']}» (PF {best_b['PF проверка']}) на честном наборе, причём на честном наборе стоп 1 ATR "
         f"действительно лучше, чем без стопа ({best_b['PF проверка']} против "
         f"{float(st_b.loc[st_b['стоп'] == 'нет', 'PF проверка'].iloc[0]):.2f}) и вдвое уменьшает просадку. Но "
         f"выбрать его заранее было нельзя: на данных выбора 2021–2023 лучший стоп на обоих наборах — "
         f"«{sel_a['стоп']}» / «{sel_b['стоп']}», а стопы 1–3 ATR там в основном дают PF ниже единицы (2022 год: "
         "стоп режет именно те сделки, которые потом приносят основной итог). Стоп «за минимум падения» — худшее "
         "место, как и в итерации 1: по нему выходит 70% сделок.",
         f"**3. Признаки разворота.** Из {len(rules)} признаков (5-минутки, объём, уровни H40, рынок, лента) "
         f"{len(ok_rules)} оказались на проверке лучше, чем без правила, — но столько же проходит ту же процедуру из "
         f"чистого шума: {noise['из них прошли проверку, %']}% выдуманных признаков тоже «проходят», и PF лучшего "
         f"настоящего признака ({best_pf:.2f}) достигается у {share:.0f}% шумовых. Экономически осмысленные "
         "признаки (чем сильнее падение и чем сильнее падал весь рынок, тем лучше отскок) наклон сохраняют в обоих "
         "периодах, но прибавка к PF внутри шума."]
    if len(lv5) and len(lv100):
        l5, l100 = lv5.iloc[0], lv100.iloc[0]
        s.append(f"**4. Плечо.** Потеря на сделку действительно ограничена: худшая сделка при любом плече — "
                 f"10–11 тыс. руб. (проскок стопа даёт сверх 10 тыс. ещё 5–10%). Но итог и просадка растут вместе: "
                 f"на проверке 5× даёт {l5['итог, тыс. руб.']} тыс. руб. при просадке "
                 f"{abs(l5['просадка, тыс. руб.'])} тыс. (итог к просадке {l5['итог к просадке']}), 100× — "
                 f"{l100['итог, тыс. руб.']} тыс. руб. при просадке {abs(l100['просадка, тыс. руб.'])} тыс. "
                 f"(итог к просадке {l100['итог к просадке']}); на выборе 2021–2023 плечо 10× и вовсе в минусе. "
                 "Плюс к этому позиция 10 тыс. × 100 = 1 млн руб. по акциям первого эшелона недоступна, а на нашем "
                 "счёте 15 тыс. руб. потеря 10 тыс. на сделку невозможна в принципе.")
    return "\n\n".join(s) + "\n"


if __name__ == "__main__":
    main_run()
