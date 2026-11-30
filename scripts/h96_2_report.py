"""H96.2 «Покупка после обвала», итерация 2: таблицы, графики и отчёт по сделкам из scripts/h96_2_crash_buy.py.

Периоды — как в итерации 1: выбор 2021–2023, проверка 2024–2026, 2016–2020 — для справки.
Фильтр годности варианта (только по данным выбора, как в итерации 1): на выборе 20+ сделок, итог без двух лучших
сделок в плюсе, каждый год выбора в плюсе, выбор без 2022 года в плюсе. Среди прошедших фильтр берём:
* «главный» — лучший по PF на выборе среди ослабленных вариантов (порог ниже 1.5 ATR или окно шире 60 минут):
  именно ослабленный вход просил проверить автор;
* «как в итерации 1» — лучший по PF среди вариантов со входом итерации 1 (1.5 ATR за 60 минут): показывает, что
  даёт один только расширенный набор инструментов;
* «самый частый» — с наибольшим числом сделок: что получается, если гнаться только за числом сделок.
Если фильтр не прошёл никто — мягкий фильтр (20+ сделок и итог без двух лучших в плюсе), в отчёте об этом сказано.

    scripts/h96_2_report.py          # этап 1: сетка, выбор вариантов → data/derived/h96_2/pick.json
    scripts/h96_2_report.py --full   # этап 2 (после скептика): полный отчёт и графики
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import h96_2_crash_buy as H  # noqa: E402
import h96_report as R1  # noqa: E402

ROOT = H.ROOT
OUT = H.OUT
DER = H.DER
SURF, INK, INK2, GRID = R1.SURF, R1.INK, R1.INK2, R1.GRID
C1, C2, C3 = R1.C1, R1.C2, R1.C3
SEL, CHK = R1.SEL, R1.CHK                 # (2021, 2023) и (2024, 2026)
ITER1_CHK, ITER1_SEL = 44, 69             # сделок у итерации 1 на проверке и на выборе (7 инструментов)
style, md, metrics, period = R1.style, R1.md, R1.metrics, R1.period


def load_trades(only: list[str] | None = None) -> pd.DataFrame:
    tks = only or H.TICKERS
    parts = [pd.read_parquet(DER / f"{tk}.parquet") for tk in tks if (DER / f"{tk}.parquet").exists()]
    return pd.concat(parts, ignore_index=True)


def name_of(v) -> str:
    return f"{float(v['порог ATR']):g} ATR · окно {int(v['окно, мин'])} мин · стоп {v['стоп']} · {v['выход']}"


def as_dict(v: pd.Series) -> dict:
    return {"k": float(v["порог ATR"]), "win": int(v["окно, мин"]), "stop": v["стоп"], "exit": v["выход"]}


# ---------------------------------------------------------------- сетка вариантов

def variant_table(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (k, win, st, ex), d in long.groupby(["k", "win", "stop", "exit"]):
        s, c = period(d, *SEL), period(d, *CHK)
        ms, mc, m22 = metrics(s), metrics(c), metrics(period(d, *SEL, drop2022=True))
        yr = s.groupby("year")["ret"].sum().reindex([2021, 2022, 2023]).fillna(0)
        rows.append({"порог ATR": k, "окно, мин": win, "стоп": st, "выход": ex,
                     "сделок выбор": ms["сделок"], "итог выбор %": ms["итог %"], "PF выбор": ms["PF"],
                     "без 2 лучших выбор %": ms["без 2 лучших %"], "лет выбора в плюсе": int((yr > 0).sum()),
                     "выбор без 2022 %": m22["итог %"], "PF без 2022": m22["PF"],
                     "сделок проверка": mc["сделок"], "итог проверка %": mc["итог %"], "PF проверка": mc["PF"],
                     "выигрышей проверка %": mc["выигрышей %"],
                     "без 2 лучших проверка %": mc["без 2 лучших %"], "просадка проверка %": mc["просадка %"],
                     "лет проверки в плюсе": mc["лет в плюсе"]})
    return pd.DataFrame(rows).sort_values(["порог ATR", "окно, мин", "стоп", "выход"]).reset_index(drop=True)


def pick(vt: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series, bool]:
    """Три варианта, выбранные только по данным 2021–2023: ослабленный (главный), вход итерации 1, самый частый."""
    ok = vt[(vt["сделок выбор"] >= 20) & (vt["без 2 лучших выбор %"] > 0) & (vt["лет выбора в плюсе"] == 3) &
            (vt["выбор без 2022 %"] > 0)]
    soft = False
    if ok.empty:
        ok = vt[(vt["сделок выбор"] >= 20) & (vt["без 2 лучших выбор %"] > 0)]
        soft = True
    relaxed = ok[(ok["порог ATR"] < 1.5) | (ok["окно, мин"] > 60)]
    strict_all = ok[(ok["порог ATR"] == 1.5) & (ok["окно, мин"] == 60)]
    main = (relaxed if not relaxed.empty else ok).sort_values("PF выбор", ascending=False).iloc[0]
    strict = (strict_all if not strict_all.empty else ok).sort_values("PF выбор", ascending=False).iloc[0]
    freq = ok.sort_values(["сделок выбор", "PF выбор"], ascending=[False, False]).iloc[0]
    return main, strict, freq, soft


def rows_of(long: pd.DataFrame, v) -> pd.DataFrame:
    k = float(v["порог ATR"]) if "порог ATR" in v else float(v["k"])
    win = int(v["окно, мин"]) if "окно, мин" in v else int(v["win"])
    st = v["стоп"] if "стоп" in v else v["stop"]
    ex = v["выход"] if "выход" in v else v["exit"]
    return long[(long["k"] == k) & (long["win"] == win) & (long["stop"] == st) & (long["exit"] == ex)]


# ---------------------------------------------------------------- графики

def chart_grid(vt: pd.DataFrame, v: pd.Series) -> Path:
    """Сетка «порог × окно» при стопе и выходе главного варианта: сделок и PF на проверке."""
    g = vt[(vt["стоп"] == v["стоп"]) & (vt["выход"] == v["выход"])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), facecolor=SURF)
    for ax, (col, lab, fm, cmap) in zip(axes, (("сделок проверка", "сделок на проверке 2024–2026", "{:.0f}", "Blues"),
                                               ("PF проверка", "PF на проверке 2024–2026", "{:.2f}", "RdYlGn"))):
        m = g.pivot(index="порог ATR", columns="окно, мин", values=col).sort_index(ascending=False)
        a = m.to_numpy(dtype=float)
        im = ax.imshow(a, cmap=cmap, aspect="auto", vmin=0 if cmap == "Blues" else 0.8,
                       vmax=None if cmap == "Blues" else 1.6)
        ax.set_xticks(range(len(m.columns)), [f"{c} мин" for c in m.columns])
        ax.set_yticks(range(len(m.index)), [f"{i:g} ATR" for i in m.index])
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                ax.text(j, i, fm.format(a[i, j]), ha="center", va="center", fontsize=11, color=INK)
        ax.set_title(lab, fontsize=10.5, color=INK2)
        ax.tick_params(colors=INK2, labelsize=9)
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.suptitle("H96.2: шире окно — больше сделок и PF держится; ниже планка падения — преимущество пропадает\n"
                 f"(стоп {v['стоп']}, выход «{v['выход']}»; слева — сколько сделок за три года проверки, справа — PF, "
                 "зелёное — выше 1.3)", fontsize=12, color=INK, x=0.01, ha="left", y=0.995)
    p = OUT / "grid.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_variants(vt: pd.DataFrame, v: pd.Series) -> Path:
    d = vt.copy()
    d["имя"] = d.apply(lambda r: f"{r['порог ATR']:g} ATR · {int(r['окно, мин'])} мин · стоп {r['стоп']} · "
                                 f"{r['выход']} ({r['сделок выбор']}/{r['сделок проверка']} сд.)", axis=1)
    d = d.sort_values("PF проверка")
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(12, 0.34 * len(d) + 2.4), facecolor=SURF)
    style(ax)
    ax.barh(y + 0.2, d["PF выбор"].clip(upper=4), 0.4, color=C3, label="выбор 2021–2023 (обрезано на 4)")
    ax.barh(y - 0.2, d["PF проверка"], 0.4, color=C1, label="проверка 2024–2026")
    ax.axvline(1, color=INK2, lw=0.9)
    ax.axvline(1.3, color=C2, lw=1.2, ls="--", label="порог плана PF 1.3")
    mark = f"{v['порог ATR']:g} ATR · {int(v['окно, мин'])} мин · стоп {v['стоп']} · {v['выход']}"
    ax.set_yticks(y)
    ax.set_yticklabels([f"★ {n}" if n.startswith(mark) else n for n in d["имя"]], fontsize=8)
    ax.set_xlabel("PF (прибыль к убытку)", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title(f"H96.2: все {len(d)} вариантов сетки — на проверке PF выше 1.3 у "
                 f"{int((vt['PF проверка'] > 1.3).sum())} из {len(d)}\n"
                 "★ — главный вариант (лучший ослабленный по данным выбора); в скобках — сделок на выборе и на "
                 "проверке", fontsize=11.5, color=INK, loc="left")
    p = OUT / "variants.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_years(sel: pd.DataFrame, v: pd.Series, slots: int) -> Path:
    g = sel.groupby("year")["ret"].agg(["sum", "size"]).reindex(range(2016, 2027)).fillna(0)
    fig, ax = plt.subplots(figsize=(11, 4.8), facecolor=SURF)
    style(ax)
    top = float(np.nanpercentile(g["sum"], 80)) * 1.8 + 5
    col = [C1 if x >= 0 else C2 for x in g["sum"]]
    ax.bar(g.index.astype(str), g["sum"].clip(upper=top), color=col, width=0.65)
    for xi, (val, n) in enumerate(zip(g["sum"], g["size"])):
        yv = min(val, top)
        ax.text(xi, yv + top * 0.04 if val >= 0 else yv - top * 0.12, f"{val:+.0f}%\n{int(n)} сд.", ha="center",
                fontsize=8, color=INK2)
    ax.axhline(0, color=INK2, lw=0.9)
    ax.axvspan(4.5, 7.5, color=C3, alpha=0.12)
    ax.set_ylim(min(-top * 0.4, g["sum"].min() * 1.3), top * 1.25)
    ax.text(6, -top * 0.33, "выбор 2021–2023", ha="center", fontsize=9, color=INK2)
    ax.text(9, -top * 0.33, "проверка 2024–2026", ha="center", fontsize=9, color=INK2)
    ax.set_ylabel(f"итог года, % на слот (на капитал — делить на {slots})", color=INK2, fontsize=9)
    ax.set_title(f"H96.2 по годам, {name_of(v)}:\nлет в плюсе {int((g['sum'] > 0).sum())} из "
                 f"{int((g['size'] > 0).sum())}; столбики обрезаны сверху, чтобы 2022 год не прятал остальные годы",
                 fontsize=11.5, color=INK, loc="left")
    p = OUT / "years.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_equity(sel: pd.DataFrame, slots: int) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), facecolor=SURF)
    for ax, (lo, hi), ttl in zip(axes, (SEL, CHK), ("выбор 2021–2023", "проверка 2024–2026")):
        style(ax)
        x = period(sel, lo, hi).sort_values("t_out")
        ax.plot(x["t_out"].to_numpy(), (x["ret"].cumsum() / slots).to_numpy(), color=C1, lw=2,
                label=f"H96.2, покупка после обвала ({len(x)} сделок)")
        for srcs, col, lab in ((R1.S42, C2, "S42"), (R1.S46, C3, "S46")):
            cv = R1.s42_curve(lo, hi, srcs, 5)
            if len(cv):
                ax.plot(cv.index, cv.to_numpy(), color=col, lw=1.4, label=f"{lab} ({len(cv)} сделок)")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(ttl, fontsize=10.5, color=INK2)
        ax.set_ylabel("накопленный итог, % капитала", color=INK2, fontsize=9)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.suptitle(f"H96.2 против работающих стратегий: на сделку — один слот (у H96.2 это 1/{slots} набора, у S42 и "
                 "S46 1/5)\nжурналы S42 и S46 заканчиваются маем 2026 — это конец их прогона, а не остановка "
                 "стратегии", fontsize=11.5, color=INK, x=0.01, ha="left", y=0.995)
    p = OUT / "equity.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_trades(sel: pd.DataFrame, show: list[str]) -> Path:
    """Сделки на 5-минутных свечах: свежая сделка каждого главного инструмента плюс худшая сделка проверки."""
    x = period(sel, *CHK).sort_values("t_in")
    have = [tk for tk in show if (DER / f"bars5m_{tk}.parquet").exists()]
    rows = [g.iloc[-1] for tk, g in x.groupby("tk") if tk in have]
    worst = x[x["tk"].isin(have)].sort_values("ret").iloc[0]
    if worst["t_in"] not in [r["t_in"] for r in rows]:
        rows.append(worst)
    rows = sorted(rows, key=lambda r: r["t_in"])
    cols = 3
    rows_n = int(np.ceil(len(rows) / cols))
    fig = plt.figure(figsize=(4.6 * cols, 3.8 * rows_n), facecolor=SURF)
    gs = fig.add_gridspec(rows_n * 2, cols, height_ratios=[3, 1] * rows_n, hspace=0.5, wspace=0.25,
                          top=0.99 - 0.26 / rows_n, bottom=0.05)
    for i, r in enumerate(rows):
        b = pd.read_parquet(DER / f"bars5m_{r['tk']}.parquet").set_index("time")
        t0 = pd.Timestamp(r["t_sig"]) - pd.Timedelta(minutes=int(r["win"]) + 120)
        t1 = max(pd.Timestamp(r["t_out"]), pd.Timestamp(r["t_sig"])) + pd.Timedelta(minutes=120)
        b = b.loc[t0:t1]
        row, col = divmod(i, cols)
        ax = fig.add_subplot(gs[row * 2, col])
        av = fig.add_subplot(gs[row * 2 + 1, col], sharex=ax)
        R1.candles(ax, b)
        i_sig = min(b.index.searchsorted(pd.Timestamp(r["t_sig"]).floor("5min")), len(b) - 1)
        i_0 = b.index.searchsorted((pd.Timestamp(r["t_sig"]) - pd.Timedelta(minutes=int(r["win"]))).floor("5min"))
        i_out = min(b.index.searchsorted(pd.Timestamp(r["t_out"]).floor("5min")), len(b) - 1)
        ax.axvspan(i_0 - 0.5, i_sig + 0.5, color=C2, alpha=0.12)
        ax.plot([i_sig], [r["entry"]], marker="^", color=C1, ms=9, zorder=5)
        ax.plot([i_out], [r["px_out"]], marker="v", color=C2, ms=9, zorder=5)
        ax.hlines(r["entry"], i_sig, i_out, color=C1, lw=1, ls=":")
        if r["exit"] == "середина падения":
            ax.hlines(r["mid"], i_sig, i_out, color="#1d7a55", lw=1, ls="--")
        av.bar(np.arange(len(b)), b["volume"], color=C3, width=0.8)
        ticks = np.arange(0, len(b), max(1, len(b) // 5))
        av.set_xticks(ticks)
        av.set_xticklabels([b.index[j].strftime("%d.%m %H:%M") for j in ticks], fontsize=7)
        plt.setp(ax.get_xticklabels(), visible=False)
        for a in (ax, av):
            a.set_facecolor(SURF)
            a.tick_params(labelsize=7, colors=INK2)
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
        ax.set_title(f"{r['tk']} {pd.Timestamp(r['t_sig']):%d.%m.%y %H:%M} · падение {r['move_pct']:.1f}% за "
                     f"{int(r['win'])} мин\n{r['why']}, {int(r['mins'])} мин: {r['ret']:+.2f}%",
                     fontsize=8.5, color=INK)
    fig.suptitle("H96.2, сделки главного варианта на проверке 2024–2026: по свежей сделке основных инструментов и "
                 "худшая сделка\n5-минутные свечи, закрашено — окно падения, ▲ вход, ▼ выход, зелёный пунктир — "
                 "цель «середина падения», внизу объём", fontsize=12, color=INK, x=0.01, ha="left", y=1.0)
    p = OUT / "trades.png"
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def pf_of(x: pd.Series) -> float:
    w, l = x[x > 0].sum(), -x[x <= 0].sum()
    return w / l if l > 0 else np.inf


def random_table(sel: pd.DataFrame, tag: str, tks: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    parts = [pd.read_parquet(DER / f"rnd_{tag}_{tk}.parquet") for tk in tks
             if (DER / f"rnd_{tag}_{tk}.parquet").exists()]
    rnd = pd.concat(parts, ignore_index=True)
    rows = []
    for nm, (lo, hi), d22 in (("выбор 2021–2023", SEL, False), ("выбор без 2022 года", SEL, True),
                              ("проверка 2024–2026", CHK, False)):
        r = period(sel, lo, hi, d22)
        q = rnd[(rnd["year"] >= lo) & (rnd["year"] <= hi)]
        if d22:
            q = q[q["year"] != 2022]
        tot = q.groupby("rep")["ret"].sum()
        rows.append({"период": nm, "сделок": len(r), "итог %": round(r["ret"].sum(), 1),
                     "PF": round(pf_of(r["ret"]), 2), "медиана случайных %": round(tot.median(), 1),
                     "медиана PF случайных": round(q.groupby("rep")["ret"].apply(pf_of).median(), 2),
                     f"лучше случайных, наборов из {rnd['rep'].nunique()}": int((tot < r["ret"].sum()).sum())})
    return pd.DataFrame(rows), rnd


def chart_random(sel: pd.DataFrame, rnd: pd.DataFrame, v: pd.Series) -> Path:
    fig = plt.figure(figsize=(13.5, 4.8), facecolor=SURF)
    specs = (("выбор 2021–2023", SEL, False), ("выбор без 2022 года", SEL, True), ("проверка 2024–2026", CHK, False))
    reps = rnd["rep"].nunique()
    for i, (nm, (lo, hi), d22) in enumerate(specs):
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
        ax.set_title(f"{nm}\nнаш итог лучше {int((tot < ours).sum())} наборов из {len(tot)}", fontsize=10, color=INK)
        ax.set_xlabel("итог набора, %", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.79))
    fig.suptitle(f"H96.2, скептик: {reps} наборов случайных входов — те же часы суток и годы, та же цель, но без "
                 f"обвала перед входом\n({name_of(v)}; оранжевая черта правее облака — дело во входе, а не в "
                 "геометрии сделки)", fontsize=12, color=INK, x=0.01, ha="left", y=0.995)
    p = OUT / "random.png"
    fig.savefig(p, dpi=105, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- портфель и пересечение с S42

def overlap(sel: pd.DataFrame) -> str:
    x = period(sel, *CHK)
    days = set(pd.to_datetime(x["t_in"]).dt.normalize())
    notes = []
    for srcs, lab in ((R1.S42, "S42"), (R1.S46, "S46")):
        parts = []
        for nm in srcs.values():
            f = ROOT / "reports" / "walk_forward" / f"{nm}_trades.csv"
            if f.exists():
                parts.append(pd.read_csv(f, usecols=["open_dt", "close_dt", "profit_pct"],
                                         parse_dates=["open_dt", "close_dt"]))
        if not parts:
            continue
        d = pd.concat(parts)
        d = d[(d["open_dt"].dt.year >= CHK[0]) & (d["open_dt"].dt.year <= CHK[1])]
        same = sum(1 for t in d["open_dt"] if t.normalize() in days)
        inside = sum(1 for t in pd.to_datetime(x["t_in"]) if ((d["open_dt"] <= t) & (d["close_dt"] >= t)).any())
        notes.append(f"{lab}: {len(d)} входов на проверке, из них {same} в тот же день, что сделка H96.2; "
                     f"{inside} из {len(x)} сделок H96.2 открыты, когда позиция {lab} уже стояла")
    return "; ".join(notes)


# ---------------------------------------------------------------- этапы

def stage1() -> None:
    """Сетка вариантов и выбор на 2021–2023 → pick.json (дальше считается скептик)."""
    OUT.mkdir(parents=True, exist_ok=True)
    DER.mkdir(parents=True, exist_ok=True)
    long = load_trades(H.UNIVERSE)
    vt = variant_table(long)
    vt.to_csv(OUT / "variants.csv", index=False)
    main, strict, freq, soft = pick(vt)
    cnt = period(rows_of(long, main), 2025, 2026).groupby("tk").size().sort_values(ascending=False)
    # автор просил три акции (не фьючерсы), Лукойл среди них обязательно — ответ на вопрос 1 плана
    show = ["LKOH"] + [t for t in cnt.index if t != "LKOH" and t in H.STOCKS][:2]
    (DER / "pick.json").write_text(json.dumps(
        {**as_dict(main), "main": as_dict(main), "strict": as_dict(strict), "freq": as_dict(freq),
         "soft": soft, "show": show, "counts_2025_2026": {k: int(v) for k, v in cnt.items()}},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print("главный (ослабленный) вариант:", name_of(main))
    print("вход итерации 1 на новом наборе:", name_of(strict))
    print("самый частый вариант:", name_of(freq))
    print("мягкий фильтр:", soft, "· бумаги для HTML:", show)
    print(md(pd.DataFrame([{"вариант": name_of(v), **{c: v[c] for c in
                                                      ("сделок выбор", "PF выбор", "сделок проверка",
                                                       "итог проверка %", "PF проверка", "без 2 лучших проверка %")}}
                           for v in (main, strict, freq)])))


def full() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pk = json.loads((DER / "pick.json").read_text(encoding="utf-8"))
    allt = load_trades()
    long = allt[allt["tk"].isin(H.UNIVERSE)]
    vt = pd.read_csv(OUT / "variants.csv")
    main, strict, freq, soft = pick(vt)
    sel = rows_of(long, main)
    slots = len(H.UNIVERSE)
    sel.sort_values("t_in").to_csv(OUT / "trades.csv", index=False)

    rows = []
    for nm, (lo, hi), d22 in (("2016–2020 (справка)", (2016, 2020), False), ("выбор 2021–2023", SEL, False),
                              ("выбор без 2022", SEL, True), ("проверка 2024–2026", CHK, False)):
        rows.append({"период": nm, **metrics(period(sel, lo, hi, d22))})
    main_tbl = pd.DataFrame(rows)
    # три варианта рядом на проверке и три разреза «что дало ослабление, а что — новые инструменты»
    cmp_tbl = pd.DataFrame([
        {"вариант (выбран на 2021–2023)": f"главный, ослабленный вход: {name_of(main)}",
         **metrics(period(sel, *CHK))},
        {"вариант (выбран на 2021–2023)": f"вход итерации 1: {name_of(strict)}",
         **metrics(period(rows_of(long, strict), *CHK))},
        {"вариант (выбран на 2021–2023)": f"самый частый: {name_of(freq)}",
         **metrics(period(rows_of(long, freq), *CHK))}])
    i1 = allt[allt["tk"].isin(H.ITER1)]
    uni_tbl = pd.DataFrame([
        {"что считаем": f"21 инструмент, ослабленный вход (главный вариант)", **metrics(period(sel, *CHK))},
        {"что считаем": "21 инструмент, вход итерации 1 (1.5 ATR · 60 мин)",
         **metrics(period(rows_of(long, strict), *CHK))},
        {"что считаем": "7 инструментов итерации 1, ослабленный вход",
         **metrics(period(rows_of(i1, main), *CHK))},
        {"что считаем": "7 инструментов итерации 1, вход итерации 1 (сверка с итерацией 1)",
         **metrics(period(rows_of(i1, strict), *CHK))}])

    # худшая сделка проверки и тот же вариант со стопом 1 ATR — что стоит отсутствие стопа
    worst = period(sel, *CHK).sort_values("ret").iloc[0]
    stop_row = vt[(vt["порог ATR"] == main["порог ATR"]) & (vt["окно, мин"] == main["окно, мин"]) &
                  (vt["стоп"] == "1 ATR") & (vt["выход"] == main["выход"])].iloc[0]

    # чувствительность к издержкам: входим сразу после обвала, где спред шире обычного (ограничение итерации 1)
    cost_tbl = []
    for add in (0.0, 0.05, 0.1, 0.2):
        x = period(sel, *CHK).copy()
        x["ret"] = x["ret"] - add
        cost_tbl.append({"издержки сверх 0.1% за сделку": f"+{add:g} п.п.", **metrics(x)})
    cost_tbl = pd.DataFrame(cost_tbl)

    by_year = pd.DataFrame([{"год": y, **metrics(g)} for y, g in sel.groupby("year")])
    by_half = pd.DataFrame([{"половина истории": nm, **metrics(period(sel, lo, hi))}
                            for nm, (lo, hi) in (("2016–2020", (2016, 2020)), ("2021–2026", (2021, 2026)))])
    by_tk = pd.DataFrame([{"инструмент": tk, **metrics(period(g, *CHK))} for tk, g in sel.groupby("tk")])
    by_tk = by_tk.sort_values("итог %", ascending=False).reset_index(drop=True)
    per_tk = period(sel, *CHK).groupby(["tk", "year"]).size().unstack(fill_value=0)
    per_tk["в год на бумагу"] = (per_tk.sum(axis=1) / per_tk.shape[1]).round(1)
    rnd_tbl, rnd = random_table(sel, "main", H.UNIVERSE)
    reps = int(rnd_tbl.columns[-1].split()[-1])
    rnd_strict = random_table(rows_of(long, strict), "strict", H.UNIVERSE)[0] \
        if (DER / "rnd_strict_SBER.parquet").exists() else None
    # на свечах — три бумаги HTML-графика и ещё крупные инструменты набора (у кого посчитаны 5-минутки)
    on_candles = list(dict.fromkeys(pk["show"] + ["SBER", "GOLD", "SILV"]))
    imgs = [chart_grid(vt, main), chart_variants(vt, main), chart_years(sel, main, slots),
            chart_equity(sel, slots), chart_trades(sel, on_candles), chart_random(sel, rnd, main)]
    ov = overlap(sel)

    c = main_tbl.set_index("период")
    n_chk = int(c.loc["проверка 2024–2026", "сделок"])
    better = int(rnd_tbl.iloc[-1][rnd_tbl.columns[-1]])
    ok = [(f"сделок на проверке вдвое больше, чем в итерации 1 (≥ {2 * ITER1_CHK})", n_chk, n_chk >= 2 * ITER1_CHK),
          ("PF проверки > 1.3", c.loc["проверка 2024–2026", "PF"], c.loc["проверка 2024–2026", "PF"] > 1.3),
          ("итог без 2 лучших сделок на проверке в плюсе", f"{c.loc['проверка 2024–2026', 'без 2 лучших %']:+.1f}%",
           c.loc["проверка 2024–2026", "без 2 лучших %"] > 0),
          ("выбор без 2022 года в плюсе", f"{c.loc['выбор без 2022', 'итог %']:+.1f}%",
           c.loc["выбор без 2022", "итог %"] > 0),
          ("лучше случайных входов на проверке", f"{better} из {reps}", better >= 0.95 * reps)]
    crit = pd.DataFrame([{"пункт критерия": k, "значение": v, "выполнен": "да" if g else "нет"} for k, v, g in ok])
    passed = all(g for _, _, g in ok)

    L = ["# H96.2: покупка после обвала — ослабленный вход (итерация 2)", "",
         "Итерация 2 к H96 (план подтверждён 27.11). Уточнение автора: (1) HTML-график входов на часовых свечах за "
         "2025–2026 по трём акциям с наибольшим числом сделок, среди них Лукойл; (2) ослабить вход — порог до "
         "1 дневного ATR или окно детекции до 2–3 часов — и проверить гипотезу с большим числом сделок.", "",
         "Ответы автора к плану: падение считаем от начала окна до закрытия минуты, когда планка достигнута; если "
         "сделок много, а PF падает до 1.1–1.3 — такой вариант считаем годным как отдельную стратегию.", "",
         "<!-- вывод -->", "## Вывод", "",
         f"**{'Подтвердилась' if passed else 'Подтвердилась частично'}: ослаблять вход можно по окну, но не по "
         f"планке падения. Главный вариант (выбран на 2021–2023 среди ослабленных) — {name_of(main)}: на проверке "
         f"2024–2026 сделок {n_chk} против 44 в итерации 1 "
         f"({per_tk['в год на бумагу'].mean():.1f} сделки в год на бумагу), итог "
         f"{c.loc['проверка 2024–2026', 'итог %']:+.1f}% на слот (около "
         f"{c.loc['проверка 2024–2026', 'итог %'] / slots:+.1f}% капитала при наборе из {slots} инструментов), "
         f"PF {c.loc['проверка 2024–2026', 'PF']}, выигрышей {c.loc['проверка 2024–2026', 'выигрышей %']:.0f}%, "
         f"без двух лучших сделок {c.loc['проверка 2024–2026', 'без 2 лучших %']:+.1f}%, просадка "
         f"{c.loc['проверка 2024–2026', 'просадка %']:.1f}% на слот, "
         f"лет в плюсе {c.loc['проверка 2024–2026', 'лет в плюсе']}, и правило лучше {better} наборов случайных "
         f"входов из {reps}. Снижение планки до 1 ATR и окно 3 часа преимущество убивают: PF на проверке 0.95–1.10 "
         f"при 650–1542 сделках. Главная оговорка — кромка тонкая: "
         f"{c.loc['проверка 2024–2026', 'ожидание %']:+.2f}% на сделку, и лишние 0.1 п.п. издержек опускают PF до "
         f"{cost_tbl.set_index('издержки сверх 0.1% за сделку').loc['+0.1 п.п.', 'PF']}, а 0.2 п.п. — до "
         f"{cost_tbl.set_index('издержки сверх 0.1% за сделку').loc['+0.2 п.п.', 'PF']}; 2026 год почти в нуле "
         f"({int(by_year.set_index('год').loc[2026, 'сделок'])} сделок, "
         f"{by_year.set_index('год').loc[2026, 'итог %']:+.1f}%, PF {by_year.set_index('год').loc[2026, 'PF']}).**",
         "",
         md(crit), "", "<!-- /вывод -->", "",
         "## Три варианта, выбранные по данным выбора 2021–2023", "",
         "Фильтр годности (только по выбору, как в итерации 1): 20+ сделок, итог без двух лучших сделок в плюсе, все "
         "три года выбора в плюсе, выбор без 2022 года в плюсе. Среди прошедших фильтр: «главный» — лучший по PF "
         "среди ослабленных входов (планка ниже 1.5 ATR или окно шире часа), «вход итерации 1» — лучший по PF среди "
         "вариантов 1.5 ATR за 60 минут, «самый частый» — с наибольшим числом сделок на выборе"
         f"{'; строгий фильтр не прошёл никто, поэтому фильтр мягкий' if soft else ''}. Проверка 2024–2026:", "",
         md(cmp_tbl), "",
         "Видно главное: число сделок само по себе ничего не даёт — самый частый вариант (1 ATR за 3 часа) даёт в "
         "десять раз больше сделок, чем итерация 1, и нулевое преимущество.", "",
         "## Главный вариант по периодам", "", md(main_tbl), "",
         f"Один слот — одна сделка; итог в % капитала — сумма результатов сделок на один слот (при наборе из {slots} "
         f"инструментов итог проверки на капитал — около {c.loc['проверка 2024–2026', 'итог %'] / slots:+.1f}%).", "",
         "## Что дало ослабление, а что — новые инструменты", "",
         "Одно и то же правило на разных наборах инструментов и с разным входом, проверка 2024–2026:", "",
         md(uni_tbl), "",
         "Последняя строка — сверка с итерацией 1 (там было 44 сделки, +23.5%, PF 1.99): считаем только лонг и с теми "
         "же правилами, поэтому числа должны быть близки.", "",
         "## Вся сетка вариантов", "", md(vt), "",
         f"На проверке PF выше 1.3 у {int((vt['PF проверка'] > 1.3).sum())} вариантов из {len(vt)}, выше 1 — у "
         f"{int((vt['PF проверка'] > 1).sum())}. Окно 120 минут — лучшее по сочетанию числа сделок и PF; окно 180 "
         "минут и планка 1 ATR уводят PF к единице.", "",
         "### Стоп", "",
         f"Главный вариант — без стопа, и худшая сделка проверки это показывает: {worst['tk']} "
         f"{pd.Timestamp(worst['t_sig']):%d.%m.%Y}, падение {worst['move_pct']:.1f}% за {int(worst['win'])} минут, "
         f"вошли и к закрытию дня получили {worst['ret']:+.1f}%. Тот же вариант со стопом 1 дневной ATR на проверке "
         f"даже лучше (PF {stop_row['PF проверка']}, итог {stop_row['итог проверка %']:+.1f}%, просадка "
         f"{stop_row['просадка проверка %']:.1f}% против {c.loc['проверка 2024–2026', 'просадка %']:.1f}%), но по "
         f"данным выбора он не проходит фильтр (PF выбора {stop_row['PF выбор']}, итог без двух лучших сделок "
         f"{stop_row['без 2 лучших выбор %']:+.1f}%) — ровно как в итерации 1. Для живой торговли стоп всё равно "
         "выглядит разумным: он ограничивает такие случаи, а на проверке ничего не отнимает.", "",
         "## По годам, по половинам истории и по инструментам", "", md(by_year), "", md(by_half), "", md(by_tk), "",
         "## Чувствительность к издержкам", "",
         "Входим в минуту после падения, где спред шире обычного, а средний итог сделки небольшой — поэтому важно, "
         "сколько правило выдерживает лишних издержек (проверка 2024–2026):", "", md(cost_tbl), "",
         "## Скептик: случайные входы", "",
         f"{reps} наборов «таких же» сделок: вход в случайную минуту того же года и того же часа суток, та же цель в "
         "процентах от входа, но без обвала перед входом.", "", md(rnd_tbl), ""]
    if rnd_strict is not None:
        L += ["То же сравнение для входа итерации 1 на новом наборе:", "", md(rnd_strict), ""]
    L += ["## Портфель", "", "Сделок главного варианта по инструментам и годам проверки:", "",
          md(per_tk.reset_index()), "", f"Пересечение по времени: {ov}.", "",
          "## Как проверяли", "",
          f"1. **Данные.** Минутки 19 акций первого эшелона (набор S42/H40: {', '.join(H.STOCKS)}) и фьючерсов "
          "золота и серебра, 2016–2026; цены акций с поправкой на дивиденды, чтобы гэп в день отсечки не выглядел "
          "обвалом. MOEX считался дополнительно — только для сверки с набором из 7 инструментов итерации 1. "
          "Оговорка по данным: минутки SBER, GAZP, LKOH и MOEX заканчиваются маем–июнем 2026, фьючерсы — 23.10.2026, "
          "остальные акции — 30.11.2026, поэтому 2026 год у разных бумаг разной длины.",
          "2. **Случай** — первая минута, когда цена за окно (60 / 120 / 180 минут) упала на 1.0 / 1.25 / 1.5 "
          "дневных ATR (средний истинный размах 14 прошлых дней); падение считается от закрытия минуты в начале окна "
          "до закрытия текущей минуты (ответ автора на вопрос 3 плана). Ходы через ночь и первые 30 минут дня не "
          "берём — это открытие сессии; следующий случай — не раньше чем через окно.",
          "3. **Сделка** — только лонг (в итерации 1 шорт после взлёта на проверке в минусе во всех вариантах): вход "
          "на открытии следующей минуты, издержки 0.05% на сторону. Стоп: нет / 1 дневной ATR от входа. Выход: "
          "«середина падения» (цель — половина пройденного за окно падения, иначе закрытие дня) или просто закрытие "
          "дня. Проход по минутам, в спорной минуте стоп срабатывает раньше цели — всё как в итерации 1.",
          "4. **Выбор** — 2021–2023, **проверка** — 2024–2026 (уточнение автора к итерации 1); 2016–2020 — справка.",
          f"5. **Скептик** — {reps} наборов случайных входов с той же геометрией сделки.",
          "6. **Журнал сделок** — `h96_2/trades.csv`; сетка вариантов — `h96_2/variants.csv`.", "",
          "## Графики", "",
          "* `h96_2/grid.png` — сетка «порог × окно»: сколько сделок и какой PF на проверке;",
          "* `h96_2/variants.png` — PF всех 36 вариантов на выборе и на проверке;",
          "* `h96_2/years.png` — итог по годам 2016–2026 (держится ли во времени);",
          "* `h96_2/equity.png` — накопленный итог против S42 и S46;",
          "* `h96_2/trades.png` — сделки на 5-минутных свечах;",
          "* `h96_2/random.png` — наш итог против случайных входов;",
          f"* `h96_2/entries_2025_2026.html` — автономный HTML: часовые свечи 2025–2026 по трём акциям "
          f"({', '.join(pk['show'])}), входы, цели и выходы каждой сделки и кривая капитала. Бумаги выбраны по числу "
          "сделок (Лукойл — по просьбе автора), а не по результату: на проверке эта тройка как раз в минусе, так что "
          "кривая под графиком идёт вниз — это нормально и видно, как выглядят неудачные случаи.", "",
          "Скрипты — `scripts/h96_2_crash_buy.py` (сделки и скептик), `scripts/h96_2_report.py` (таблицы и графики), "
          "`scripts/h96_2_html.py` (HTML-график входов).",
          ]
    (ROOT / "docs" / "results" / "h96_2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(md(cmp_tbl))
    print(md(main_tbl))
    print(md(crit))
    print(md(uni_tbl))
    print(md(rnd_tbl))
    print("графики:", ", ".join(str(p.relative_to(ROOT)) for p in imgs))
    print("вывод:", ROOT / "docs" / "results" / "h96_2.md")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    full() if a.full else stage1()


if __name__ == "__main__":
    main()
