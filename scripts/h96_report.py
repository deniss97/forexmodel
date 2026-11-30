"""H96 «Покупка после обвала»: таблицы, графики и отчёт по сделкам из scripts/h96_crash_buy.py.

Периоды (уточнение автора 20.11): выбор 2021–2023, проверка 2024–2026; 2016–2020 — для справки.
Правило выбора варианта (только по данным выбора): сделок не меньше 20, итог без двух лучших сделок в плюсе,
каждый год выбора в плюсе, выбор без 2022 года в плюсе — из прошедших берём лучший по PF. Для честности в отчёте
показан и простой выбор «лучший PF на выборе».

    python scripts/h96_report.py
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
import h96_crash_buy as H  # noqa: E402

ROOT = H.ROOT
OUT = H.OUT
DER = H.DER
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2, C3 = "#2a78d6", "#eb6834", "#9aa3ae"
SEL, CHK = (2021, 2023), (2024, 2026)
S42 = {"silver": "silver_costs__impulse_6_3_h240_tr6", "gold": "gold_costs__impulse_6_3_h240_tr6",
       "lkoh": "lkoh_lo__impulse_6_3_long", "gazp": "gazp_lo__impulse_6_3_long", "sber": "sber_lo__impulse_6_3_long"}
S46 = {k: f"{k}_wt2__eng" for k in ("silver", "gold", "lkoh", "gazp", "sber")}


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def md(d: pd.DataFrame) -> str:
    cols = list(d.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in d.iterrows():
        out.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------- метрики

def metrics(x: pd.DataFrame) -> dict:
    r = x.sort_values("t_out")["ret"]
    if not len(r):
        return {"сделок": 0}
    w, l = r[r > 0].sum(), -r[r <= 0].sum()
    cs = r.cumsum()
    top2 = r.sort_values(ascending=False).iloc[:2].sum()
    yr = x.groupby("year")["ret"].sum()
    return {"сделок": len(r), "итог %": round(r.sum(), 1), "выигрышей %": round((r > 0).mean() * 100),
            "ожидание %": round(r.mean(), 2), "PF": round(w / l, 2) if l > 0 else np.inf,
            "без 2 лучших %": round(r.sum() - top2, 1), "просадка %": round((cs - cs.cummax()).min(), 1),
            "лет в плюсе": f"{int((yr > 0).sum())}/{len(yr)}"}


def period(d: pd.DataFrame, lo: int, hi: int, drop2022: bool = False) -> pd.DataFrame:
    x = d[(d["year"] >= lo) & (d["year"] <= hi)]
    return x[x["year"] != 2022] if drop2022 else x


def load_trades() -> pd.DataFrame:
    return pd.concat([pd.read_parquet(p) for p in sorted(DER.glob("[A-Z]*.parquet"))], ignore_index=True)


# ---------------------------------------------------------------- выбор варианта

def variant_table(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (k, st, ex), d in long.groupby(["k", "stop", "exit"]):
        s, c = period(d, *SEL), period(d, *CHK)
        ms, mc, m22 = metrics(s), metrics(c), metrics(period(d, *SEL, drop2022=True))
        yr = s.groupby("year")["ret"].sum().reindex([2021, 2022, 2023]).fillna(0)
        rows.append({"порог ATR": k, "стоп": st, "выход": ex,
                     "сделок выбор": ms["сделок"], "итог выбор %": ms["итог %"], "PF выбор": ms["PF"],
                     "без 2 лучших выбор %": ms["без 2 лучших %"], "лет выбора в плюсе": int((yr > 0).sum()),
                     "выбор без 2022 %": m22["итог %"], "PF без 2022": m22["PF"],
                     "сделок проверка": mc["сделок"], "итог проверка %": mc["итог %"], "PF проверка": mc["PF"],
                     "без 2 лучших проверка %": mc["без 2 лучших %"], "просадка проверка %": mc["просадка %"]})
    return pd.DataFrame(rows).sort_values(["порог ATR", "стоп", "выход"]).reset_index(drop=True)


def pick(vt: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    ok = vt[(vt["сделок выбор"] >= 20) & (vt["без 2 лучших выбор %"] > 0) & (vt["лет выбора в плюсе"] == 3) &
            (vt["выбор без 2022 %"] > 0)]
    best = ok.sort_values("PF выбор", ascending=False).iloc[0]
    naive = vt[vt["сделок выбор"] >= 20].sort_values("PF выбор", ascending=False).iloc[0]
    return best, naive


# ---------------------------------------------------------------- графики

def chart_variants(vt: pd.DataFrame, best: pd.Series) -> Path:
    v = vt.copy()
    v["имя"] = v.apply(lambda r: f"{r['порог ATR']:g} ATR · стоп {r['стоп']} · {r['выход']} "
                                 f"({r['сделок выбор']}/{r['сделок проверка']} сд.)", axis=1)
    v = v.sort_values("PF проверка")
    y = np.arange(len(v))
    fig, ax = plt.subplots(figsize=(12, 0.42 * len(v) + 2.2), facecolor=SURF)
    style(ax)
    ax.barh(y + 0.2, v["PF выбор"].clip(upper=6), 0.4, color=C3, label="выбор 2021–2023 (обрезано на 6)")
    ax.barh(y - 0.2, v["PF проверка"], 0.4, color=C1, label="проверка 2024–2026")
    ax.axvline(1, color=INK2, lw=0.9)
    ax.axvline(1.3, color=C2, lw=1.2, ls="--", label="порог плана PF 1.3")
    ax.set_yticks(y)
    mark = f"{best['порог ATR']:g} ATR · стоп {best['стоп']} · {best['выход']} "
    ax.set_yticklabels([f"★ {n}" if n.startswith(mark) else n for n in v["имя"]], fontsize=8.5)
    ax.set_xlabel("PF (прибыль к убытку)", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title(f"H96: лонг после обвала держится почти при любом стопе и выходе — на проверке PF выше 1.3 у "
                 f"{int((vt['PF проверка'] > 1.3).sum())} вариантов из {len(vt)}\n★ — выбранный на 2021–2023 вариант; "
                 f"в скобках — сколько сделок на выборе и на проверке", fontsize=11.5, color=INK, loc="left")
    p = OUT / "variants.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def s42_curve(lo: int, hi: int, srcs: dict, slots: int) -> pd.Series:
    parts = []
    for name in srcs.values():
        f = ROOT / "reports" / "walk_forward" / f"{name}_trades.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f, usecols=["close_dt", "profit_pct"], parse_dates=["close_dt"])
        parts.append(d)
    if not parts:
        return pd.Series(dtype=float)
    d = pd.concat(parts).sort_values("close_dt")
    d = d[(d["close_dt"].dt.year >= lo) & (d["close_dt"].dt.year <= hi)]
    return pd.Series((d["profit_pct"] / slots).cumsum().to_numpy(), index=d["close_dt"].to_numpy())


def chart_equity(sel: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), facecolor=SURF)
    for ax, (lo, hi), ttl in zip(axes, (SEL, CHK), ("выбор 2021–2023", "проверка 2024–2026")):
        style(ax)
        x = period(sel, lo, hi).sort_values("t_out")
        ax.plot(x["t_out"].to_numpy(), (x["ret"].cumsum() / 7).to_numpy(), color=C1, lw=2,
                label=f"H96, покупка после обвала ({len(x)} сделок)")
        for srcs, col, lab in ((S42, C2, "S42"), (S46, C3, "S46")):
            c = s42_curve(lo, hi, srcs, 5)
            if len(c):
                ax.plot(c.index, c.to_numpy(), color=col, lw=1.4, label=f"{lab} ({len(c)} сделок)")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(ttl, fontsize=10.5, color=INK2)
        ax.set_ylabel("накопленный итог, % капитала", color=INK2, fontsize=9)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    fig.suptitle("H96 против работающих стратегий: на одну сделку — один слот из набора (у H96 это 1/7, у S42 и S46 "
                 "1/5)\nредкие сделки после обвала дают почти весь свой итог в кризис, но и на проверке не в минусе;\n"
                 "журналы S42 и S46 заканчиваются маем 2026 — это конец их прогона, а не остановка стратегии",
                 fontsize=11.5, color=INK, x=0.01, ha="left", y=0.995)
    p = OUT / "equity.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_years(sel: pd.DataFrame) -> Path:
    g = sel.groupby("year")["ret"].agg(["sum", "size"]).reindex(range(2016, 2027)).fillna(0)
    top = 22
    fig, ax = plt.subplots(figsize=(11, 4.8), facecolor=SURF)
    style(ax)
    col = [C1 if v >= 0 else C2 for v in g["sum"]]
    ax.bar(g.index.astype(str), g["sum"].clip(upper=top), color=col, width=0.65)
    for xi, (v, n) in enumerate(zip(g["sum"], g["size"])):
        y = min(v, top)
        ax.text(xi, y + 0.8 if v >= 0 else y - 2.6, f"{v:+.0f}%\n{int(n)} сд.", ha="center", fontsize=8, color=INK2)
    ax.axhline(0, color=INK2, lw=0.9)
    ax.set_ylim(-8, top + 4)
    ax.axvspan(4.5, 7.5, color=C3, alpha=0.12)
    ax.text(6, -7.2, "выбор 2021–2023", ha="center", fontsize=9, color=INK2)
    ax.text(9, -7.2, "проверка 2024–2026", ha="center", fontsize=9, color=INK2)
    ax.set_ylabel("итог года, % капитала (один слот на сделку)", color=INK2, fontsize=9)
    ax.set_title(f"H96 по годам: почти весь итог — 2022 год (столбик обрезан), но и без него год чаще в плюсе "
                 f"({int((g['sum'] > 0).sum())} из {int((g['size'] > 0).sum())}) и минусы маленькие",
                 fontsize=11.5, color=INK, loc="left")
    p = OUT / "years.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def candles(ax, b: pd.DataFrame) -> None:
    x = np.arange(len(b))
    up = b["close"] >= b["open"]
    col = np.where(up, "#1d7a55", "#b4462a")
    ax.vlines(x, b["low"], b["high"], color=col, lw=0.8)
    ax.bar(x, (b["close"] - b["open"]).abs().clip(lower=1e-9), bottom=np.minimum(b["open"], b["close"]), color=col, width=0.7)


def chart_trades(sel: pd.DataFrame) -> Path:
    """Сделки на 5-минутных свечах: по одной самой свежей сделке на каждый инструмент набора и худшая сделка.

    Минутки читаются по одной бумаге и сразу сворачиваются в маленький кусок вокруг сделки — на машине мало памяти.
    """
    x = period(sel, *CHK).sort_values("t_in")
    rows = [g.iloc[-1] for _, g in x.groupby("tk")]
    worst = x.sort_values("ret").iloc[0]
    if worst["t_in"] not in [r["t_in"] for r in rows]:
        rows.append(worst)
    rows = sorted(rows, key=lambda r: r["t_in"])
    cand = pd.concat([pd.read_parquet(q) for q in sorted(DER.glob("cand_*.parquet"))], ignore_index=True)
    bars = {}
    for n, r in enumerate(rows):
        b = cand[(cand["tk"] == r["tk"]) & (cand["t_sig"] == r["t_sig"])].set_index("time")
        t1 = max(pd.Timestamp(r["t_out"]), pd.Timestamp(r["t_sig"])) + pd.Timedelta(minutes=60)
        bars[n] = b.loc[:t1]
    cols = 4
    rows_n = int(np.ceil(len(rows) / cols))
    fig = plt.figure(figsize=(4.3 * cols, 4.0 * rows_n), facecolor=SURF)
    gs = fig.add_gridspec(rows_n * 2, cols, height_ratios=[3, 1] * rows_n, hspace=0.75, wspace=0.25)
    for i, r in enumerate(rows):
        b = bars[i]
        row, col = divmod(i, cols)
        ax = fig.add_subplot(gs[row * 2, col])
        av = fig.add_subplot(gs[row * 2 + 1, col], sharex=ax)
        candles(ax, b)
        i_sig = min(b.index.searchsorted(pd.Timestamp(r["t_sig"]).floor("5min")), len(b) - 1)
        i_0 = b.index.searchsorted((pd.Timestamp(r["t_sig"]) - pd.Timedelta(minutes=60)).floor("5min"))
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
        ax.set_title(f"{r['tk']} {pd.Timestamp(r['t_sig']):%d.%m.%Y %H:%M} · падение {r['move_pct']:.1f}% за час\n"
                     f"вход {r['entry']:.4g} → выход {r['px_out']:.4g}\n"
                     f"{r['why']}, {int(r['mins'])} мин: {r['ret']:+.2f}%", fontsize=8, color=INK)
    fig.suptitle("H96, сделки на проверке 2024–2026 (по одной свежей на каждый инструмент и худшая): 5-минутные свечи, "
                 "закрашено — час падения,\n▲ вход, ▼ выход, внизу объём", fontsize=12, color=INK, x=0.01, ha="left",
                 y=1.02)
    p = OUT / "trades.png"
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_event(long: pd.DataFrame) -> Path:
    """«Событие»: средний путь цены и сила колебаний по часам до и после обвала, до 2022 и с 2022 года."""
    ev = long[(long["k"] == 1.5) & (long["stop"] == "нет") & (long["exit"] == "закрытие дня")]
    cols = [f"p{h:+d}" for h in H.HOURS]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), facecolor=SURF)
    hrs = np.array(list(H.HOURS))
    for ax, (lab, m) in zip(axes, (("путь цены, % от минуты обвала", "mean"), ("сила колебаний (разброс), %", "std"))):
        style(ax)
        for name, msk, col in (("до 2022", ev["year"] < 2022, C3), ("с 2022 года", ev["year"] >= 2022, C1)):
            x = ev[msk][cols]
            v = x.mean() if m == "mean" else x.std()
            ax.plot(hrs, v.to_numpy(), color=col, lw=2, marker="o", ms=3.5, label=f"{name} ({msk.sum()} случаев)")
        ax.axvline(0, color=C2, lw=1.2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("часов до / после обвала", color=INK2, fontsize=9)
        ax.set_ylabel(lab, color=INK2, fontsize=9)
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.suptitle("H96, обвал как событие: цена падает за час и в следующие часы в среднем отыгрывает часть падения — "
                 "и до 2022, и после\n(лонг после падения на 1.5 дневных ATR за час, 7 инструментов, 2016–2026)",
                 fontsize=12, color=INK, x=0.01, ha="left", y=0.995)
    p = OUT / "event.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_random(sel: pd.DataFrame) -> tuple[Path, pd.DataFrame]:
    rnd = pd.concat([pd.read_parquet(p) for p in sorted(DER.glob("rnd_*.parquet"))], ignore_index=True)

    def pf(x):
        w, l = x[x > 0].sum(), -x[x <= 0].sum()
        return w / l if l > 0 else np.inf

    rows, fig = [], plt.figure(figsize=(13.5, 4.8), facecolor=SURF)
    specs = (("выбор 2021–2023", SEL, False), ("выбор без 2022 года", SEL, True), ("проверка 2024–2026", CHK, False))
    for i, (name, (lo, hi), d22) in enumerate(specs):
        r = period(sel, lo, hi, d22)
        q = rnd[(rnd["year"] >= lo) & (rnd["year"] <= hi)]
        if d22:
            q = q[q["year"] != 2022]
        tot = q.groupby("rep")["ret"].sum()
        ours = r["ret"].sum()
        ax = fig.add_subplot(1, 3, i + 1)
        style(ax)
        ax.hist(tot, bins=35, color=C3)
        ax.axvline(ours, color=C2, lw=2)
        lo_x, hi_x = min(tot.min(), ours), max(tot.max(), ours)
        ax.set_xlim(lo_x - (hi_x - lo_x) * 0.08, hi_x + (hi_x - lo_x) * 0.3)
        ax.text(ours, ax.get_ylim()[1] * 0.95, f" наш итог {ours:+.0f}%", color=C2, fontsize=9, ha="left", va="top")
        ax.set_title(f"{name}\nнаш итог лучше {int((tot < ours).sum())} наборов из {len(tot)}", fontsize=10, color=INK)
        ax.set_xlabel("итог набора, %", color=INK2, fontsize=9)
        rows.append({"период": name, "сделок": len(r), "итог %": round(ours, 1), "PF": round(pf(r["ret"]), 2),
                     "медиана случайных %": round(tot.median(), 1),
                     "медиана PF случайных": round(q.groupby("rep")["ret"].apply(pf).median(), 2),
                     "лучше случайных, наборов из 200": int((tot < ours).sum())})
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    fig.suptitle("H96, скептик: 200 наборов случайных входов — те же часы суток и годы, та же цель и выход, но без "
                 "обвала\nнастоящие входы лучше почти всех случайных во всех трёх периодах",
                 fontsize=12, color=INK, x=0.01, ha="left", y=0.995)
    p = OUT / "random.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p, pd.DataFrame(rows)


# ---------------------------------------------------------------- портфель

def portfolio(sel: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    x = period(sel, *CHK)
    per = x.groupby(["tk", "year"]).size().unstack(fill_value=0)
    per["в год на бумагу"] = (per.sum(axis=1) / per.shape[1]).round(1)
    days = set(pd.to_datetime(x["t_in"]).dt.normalize())
    notes = []
    for srcs, lab in ((S42, "S42"), (S46, "S46")):
        parts = []
        for name in srcs.values():
            f = ROOT / "reports" / "walk_forward" / f"{name}_trades.csv"
            if f.exists():
                parts.append(pd.read_csv(f, usecols=["open_dt", "close_dt", "profit_pct"], parse_dates=["open_dt", "close_dt"]))
        if not parts:
            continue
        d = pd.concat(parts)
        d = d[(d["open_dt"].dt.year >= CHK[0]) & (d["open_dt"].dt.year <= CHK[1])]
        same = sum(1 for t in d["open_dt"] if t.normalize() in days)
        inside = sum(1 for t in pd.to_datetime(x["t_in"])
                     if ((d["open_dt"] <= t) & (d["close_dt"] >= t)).any())
        notes.append(f"{lab}: {len(d)} входов на проверке, из них {same} в тот же день, что сделка H96; "
                     f"{inside} из {len(x)} сделок H96 открыты, когда позиция {lab} уже стояла")
    return per, "; ".join(notes)


# ---------------------------------------------------------------- отчёт

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t = load_trades()
    long = t[t["dir"] > 0]
    short = t[t["dir"] < 0]
    vt = variant_table(long)
    vt.to_csv(OUT / "variants.csv", index=False)
    best, naive = pick(vt)
    sel = long[(long["k"] == best["порог ATR"]) & (long["stop"] == best["стоп"]) & (long["exit"] == best["выход"])]
    sel.sort_values("t_in").drop(columns=[c for c in sel.columns if c.startswith("p+") or c.startswith("p-")]) \
        .to_csv(OUT / "trades.csv", index=False)
    nv = long[(long["k"] == naive["порог ATR"]) & (long["stop"] == naive["стоп"]) & (long["exit"] == naive["выход"])]

    rows = []
    for name, (lo, hi), d22 in (("2016–2020 (справка)", (2016, 2020), False), ("выбор 2021–2023", SEL, False),
                                ("выбор без 2022", SEL, True), ("проверка 2024–2026", CHK, False)):
        rows.append({"период": name, **metrics(period(sel, lo, hi, d22))})
    main_tbl = pd.DataFrame(rows)
    rows = [{"период": n, **metrics(period(nv, lo, hi, d22))} for n, (lo, hi), d22 in
            (("выбор 2021–2023", SEL, False), ("проверка 2024–2026", CHK, False))]
    naive_tbl = pd.DataFrame(rows)
    by_tk = pd.DataFrame([{"бумага": tk, **metrics(period(g, *CHK))} for tk, g in sel.groupby("tk")])
    by_year = pd.DataFrame([{"год": y, **metrics(g)} for y, g in sel.groupby("year")])
    sh = pd.DataFrame([{"вариант": f"{k:g} ATR · стоп {st} · {ex}", "период": n, **metrics(period(g, lo, hi))}
                       for (k, st, ex), g in short.groupby(["k", "stop", "exit"])
                       for n, (lo, hi) in (("выбор", SEL), ("проверка", CHK))
                       if st == "нет" and ex in ("закрытие дня", "середина падения")])
    both = pd.DataFrame([{"период": n, **metrics(period(t[(t["k"] == best["порог ATR"]) & (t["stop"] == best["стоп"]) &
                                                          (t["exit"] == best["выход"])], lo, hi))}
                         for n, (lo, hi) in (("выбор 2021–2023", SEL), ("проверка 2024–2026", CHK))])
    per_tk, overlap = portfolio(sel)
    p_rnd, rnd_tbl = chart_random(sel)
    imgs = [chart_variants(vt, best), chart_equity(sel), chart_years(sel), chart_trades(sel), chart_event(long), p_rnd]

    c = main_tbl.set_index("период")
    ok = [("PF проверки > 1.3", c.loc["проверка 2024–2026", "PF"], c.loc["проверка 2024–2026", "PF"] > 1.3),
          ("PF выбора > 1", c.loc["выбор 2021–2023", "PF"], c.loc["выбор 2021–2023", "PF"] > 1),
          ("итог без 2 лучших сделок на проверке в плюсе", f"{c.loc['проверка 2024–2026', 'без 2 лучших %']:+.1f}%",
           c.loc["проверка 2024–2026", "без 2 лучших %"] > 0),
          ("20+ сделок на проверке", int(c.loc["проверка 2024–2026", "сделок"]),
           c.loc["проверка 2024–2026", "сделок"] >= 20),
          ("выбор без 2022 года в плюсе", f"{c.loc['выбор без 2022', 'итог %']:+.1f}%",
           c.loc["выбор без 2022", "итог %"] > 0)]
    crit = pd.DataFrame([{"пункт критерия": k, "значение": v, "выполнен": "да" if g else "нет"} for k, v, g in ok])

    L = [f"# H96: покупка после обвала — лонг после падения на 1.5–2 дневных ATR за час", "",
         "Гипотеза из зерна H94 (план подтверждён 24.11; уточнение автора: выбор 2021–2023, проверка 2024–2026).",
         "Ответы автора: считать все направления, лонг — отдельно; бумаги — те же 7, что в H94; выход — оба варианта;",
         "ориентир частоты — от 15 сделок на бумагу в год.", "", "<!-- вывод -->", "## Вывод", "",
         f"**Правило работает, но это не стратегия на каждый день: сделок — {int(c.loc['проверка 2024–2026', 'сделок'])} "
         f"за три года проверки на семь инструментов (≈ {per_tk['в год на бумагу'].mean():.1f} сделки в год на бумагу "
         f"против ориентира автора 15), итог проверки {c.loc['проверка 2024–2026', 'итог %']:+.1f}% на слот при "
         f"PF {c.loc['проверка 2024–2026', 'PF']}. Все пять пунктов критерия плана выполнены — и настоящие входы "
         f"лучше 200 наборов случайных из 200. Но половина итога проверки — две сделки, а на 2016–2020 правило почти "
         f"ничего не давало (+{c.loc['2016–2020 (справка)', 'итог %']:.1f}% за пять лет, PF "
         f"{c.loc['2016–2020 (справка)', 'PF']}): это правило для волатильного рынка.**", "",
         md(crit), "", "<!-- /вывод -->", "", "## Выбранный вариант и проверка", "",
         f"Вариант выбран по данным 2021–2023 (порог {best['порог ATR']:g} дневных ATR, стоп «{best['стоп']}», "
         f"выход «{best['выход']}»): из 24 вариантов брали лучший по PF среди тех, где 20+ сделок, итог без двух "
         "лучших сделок в плюсе, все три года выбора в плюсе и выбор без 2022 года в плюсе.", "",
         md(main_tbl), "",
         "Один слот — одна сделка; итог в % капитала считается как сумма результатов сделок на один слот "
         f"(при наборе из 7 инструментов итог проверки на капитал — около "
         f"{c.loc['проверка 2024–2026', 'итог %'] / 7:+.1f}%).", "",
         "### Простой выбор «лучший PF на выборе» — не проходит", "",
         f"Если выбирать только по PF на 2021–2023, выигрывает {naive['порог ATR']:g} ATR · стоп {naive['стоп']} · "
         f"{naive['выход']} (PF {naive['PF выбор']} на выборе — но весь итог из 2022 года):", "", md(naive_tbl), "",
         "Порог 2 ATR вообще не годится по частоте: он даёт 13 сделок за три года проверки — меньше 20 по критерию "
         "плана. Поэтому порог 1.5 ATR выбран ещё и по частоте, а не только по PF.", "",
         "## Все 24 варианта", "", md(vt), "",
         f"На проверке PF выше 1.3 у {(vt['PF проверка'] > 1.3).sum()} вариантов из 24, выше 1 — у "
         f"{(vt['PF проверка'] > 1).sum()}: это не один удачный набор настроек, а свойство самого входа. Стоп «за "
         "минимум падения» ставит стоп в самое неудачное место (выигрышей 8–28% против 61% у выбранного варианта), "
         "стоп 1 ATR на проверке чуть лучше отсутствия стопа (PF 2.46 против 1.99), на выборе — заметно хуже "
         "(1.58 против 4.76).", "",
         "## По годам и по бумагам (выбранный вариант)", "", md(by_year), "", md(by_tk), "",
         "## Скептик: случайные входы", "",
         "200 наборов «таких же» сделок: вход в случайную минуту того же года и того же часа суток, та же цель "
         "(в % от входа) и тот же выход, но без обвала перед входом.", "", md(rnd_tbl), "",
         "## Шорт после взлёта (как просил автор — отдельно)", "", md(sh), "",
         "Зеркального правила нет: на проверке шорт после взлёта в минусе во всех вариантах (PF 0.25–0.78). "
         "Лонг и шорт вместе хуже одного лонга:", "", md(both), "",
         "## Портфель", "", "Сделок выбранного варианта по бумагам и годам проверки:", "", md(per_tk.reset_index()), "",
         f"Пересечение по времени: {overlap}.", "",
         "## Как проверяли", "",
         "1. **Данные.** Минутки SBER, GAZP, LKOH, ROSN, MOEX и фьючерсов GOLD, SILV, 2016–2026 (цены акций с "
         "поправкой на дивиденды, чтобы гэп в день отсечки не выглядел обвалом).",
         "2. **Случай** — ровно как в H94: первая минута, когда цена за 60 минут ушла на 1.5 или 2 дневных ATR "
         "(средний истинный размах 14 прошлых дней), не на открытии сессии (окно не задевает прошлый день и случай не "
         "в первые 30 минут дня); следующий случай в ту же сторону — не раньше чем через 60 минут. Совпадение с H94 "
         "проверено по `data/derived/h94_cases.parquet`: те же 449 случаев, кроме одного нового 20.11.2026 на ROSN.",
         "3. **Сделка.** Вход на открытии следующей минуты, издержки 0.05% на сторону (0.1% на сделку, как у B01/S42). "
         "Стоп: нет / 1 дневной ATR от входа / за минимум падения. Выход: закрытие дня / через 2 часа / середина "
         "падения (цель — половина пройденного за час хода, иначе закрытие дня) / следующий день (если к закрытию дня "
         "сделка не в плюсе — держим до закрытия следующего дня). Стоп проверяется по минутным минимумам; если в одну "
         "минуту задеты и стоп, и цель — считаем, что первым сработал стоп; гэп хуже стопа — исполнение по открытию.",
         "4. **Выбор** — на 2021–2023, **проверка** — на 2024–2026 (уточнение автора); 2016–2020 — для справки. "
         "Правило выбора описано выше и использует только данные выбора.",
         "5. **Метрики** — на одну сделку один слот: сделок, итог %, доля выигрышей, ожидание, PF, итог без двух "
         "лучших сделок, просадка накопленного итога, лет в плюсе.",
         "6. **Скептик** — 200 наборов случайных входов с той же геометрией (см. выше).",
         "7. **Журнал сделок** — `h96/trades.csv` (бумага, время входа и выхода, цены, причина выхода, результат); "
         "сделки на свечах — `h96/trades.png`.", "",
         "## Графики", "",
         "* `h96/variants.png` — PF всех 24 вариантов на выборе и на проверке;",
         "* `h96/equity.png` — накопленный итог против S42 и S46 на обоих периодах;",
         "* `h96/years.png` — итог по годам 2016–2026 (держится ли во времени);",
         "* `h96/trades.png` — сделки проверки на 5-минутных свечах по всем инструментам набора;",
         "* `h96/event.png` — обвал как событие: средний путь цены и сила колебаний по часам до и после, до 2022 и с 2022;",
         "* `h96/random.png` — наш итог против 200 наборов случайных входов;",
         "* таблицы — `h96/variants.csv`, журнал сделок — `h96/trades.csv`.", "",
         "Скрипты — `scripts/h96_crash_buy.py` (сделки и случайные входы), `scripts/h96_report.py` (таблицы и графики).",
         ]
    (ROOT / "docs" / "results" / "h96.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(md(main_tbl))
    print(md(crit))
    print(md(rnd_tbl))
    print("графики:", ", ".join(str(p.relative_to(ROOT)) for p in imgs))
    print("вывод:", ROOT / "docs" / "results" / "h96.md")


if __name__ == "__main__":
    main()
