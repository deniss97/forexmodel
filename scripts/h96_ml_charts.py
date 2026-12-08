"""H105: наглядно «с моделью и без» для отчёта и созвона 07.12.

1. Накопленный итог 2024 → сегодня: все сигналы H96 широкого (1.0 ATR), отобранные моделью и полоса 1000 случайных
   отборов того же числа сделок в каждом году (5–95%, медиана) — видно, что модель выше случайности.
2. Просадка от пика: все сигналы против отобранных.
3. Наш счёт: 3 слота по 5 тыс. ₽ (в рублях, по порядку сигналов, 4-й и дальше пропускаем) — H96 1.5 ATR (основной
   вариант итерации 2), H96 1.0 ATR без модели, H96 1.0 ATR с моделью: итог, PF, просадка, худший месяц.

Модель — та же, что в scripts/h96_ml_filter.py: признаки X без календаря ЦБ и X, обучение с 2021, ансамбль 5 запусков,
верхние 50% (прогнозы — data/derived/ml_study/h96_ml_filter_preds.parquet).

    scripts/h96_ml_charts.py   → docs/results/h96_ml_filter/compare.png, account.png, account.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ml_study as S  # noqa: E402

OUT = ROOT / "docs" / "results" / "h96_ml_filter"
SURF, GRID, INK, INK2, C1, C2, C3 = "#fcfcfb", "#e4e3df", "#0b0b0b", "#52514e", "#2a78d6", "#eb6834", "#9a9893"
SLOT, LIMIT = 5000.0, 3


def trades(k: float) -> pd.DataFrame:
    t = pd.concat([pd.read_parquet(ROOT / "data/derived/h96_final" / f"{tk}.parquet") for tk in S.TK])
    t = t[(t["k"] == k) & (t["win"] == 120) & (t["stop"] == "нет") & (t["exit"] == "середина падения")]
    return t[["tk", "t_sig", "t_in", "t_out", "ret"]].sort_values("t_in").reset_index(drop=True)


def ensemble(fs: str) -> pd.DataFrame:
    p = pd.read_parquet(S.DER / "h96_ml_filter_preds.parquet")
    p = p[(p["fs"] == fs) & (p["start"] == "2021")]
    e = p.groupby(["tk", "t_ev"]).agg(ret=("ret", "first"), year=("year", "first"), p=("p", "mean"),
                                      thr=("thr50", "mean")).reset_index()
    e["take"] = e["p"] >= e["thr"]
    return e


def account(t: pd.DataFrame) -> tuple[pd.Series, dict]:
    """3 слота по 5 тыс. ₽: берём сигналы по порядку, пока занято меньше 3 позиций; результат в ₽ на дату выхода."""
    open_, rows = [], []
    for r in t.sort_values("t_in").itertuples():
        open_ = [o for o in open_ if o > r.t_in]
        if len(open_) < LIMIT:
            open_.append(r.t_out)
            rows.append((r.t_out, SLOT * r.ret / 100))
    s = pd.Series([v for _, v in rows], index=[d for d, _ in rows]).sort_index()
    eq = s.cumsum()
    m = s.groupby(s.index.to_period("M")).sum()
    w, l = s[s > 0].sum(), -s[s < 0].sum()
    return eq, {"сделок": len(s), "итог, ₽": round(float(s.sum())), "PF": round(float(w / l), 2) if l > 0 else None,
                "в среднем на сделку, ₽": round(float(s.mean()), 1), "просадка, ₽": round(float((eq - eq.cummax()).min())),
                "худший месяц, ₽": round(float(m.min())), "месяцев в плюсе": f"{int((m > 0).sum())}/{len(m)}"}


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t10, t15 = trades(1.0), trades(1.5)
    res = {}
    for fs in ("X без ЦБ", "X"):
        e = ensemble(fs)
        e24 = e[e["year"] >= 2024].sort_values("t_ev").reset_index(drop=True)
        take = e24[e24["take"]]
        # случайные отборы того же числа сделок в каждом году → кривые на общей шкале времени
        rng = np.random.default_rng(105)
        grid = e24["t_ev"].to_numpy()
        curves = []
        for _ in range(1000):
            mask = np.zeros(len(e24), bool)
            for y, g in e24.groupby("year"):
                n = int(take["year"].eq(y).sum())
                mask[rng.choice(g.index.to_numpy(), size=n, replace=False)] = True
            curves.append(np.cumsum(np.where(mask, e24["ret"].to_numpy(), 0.0)))
        C = np.vstack(curves)
        lo, md, hi = np.percentile(C, 5, axis=0), np.percentile(C, 50, axis=0), np.percentile(C, 95, axis=0)
        mod = np.cumsum(np.where(e24["take"], e24["ret"], 0.0))
        allc = np.cumsum(e24["ret"].to_numpy())
        final_better = float((C[:, -1] >= mod[-1]).mean() * 100)
        if fs == "X без ЦБ":
            fig, ax = plt.subplots(1, 2, figsize=(14.5, 4.8), facecolor=SURF, gridspec_kw={"width_ratios": [1.55, 1]})
            for a_ in ax:
                a_.set_facecolor(SURF); a_.grid(True, color=GRID, lw=0.6); [a_.spines[q].set_visible(False) for q in ("top", "right")]
            ax[0].fill_between(grid, lo, hi, color=C3, alpha=0.25, lw=0, label="случайный отбор того же числа сделок (5–95%)")
            ax[0].plot(grid, md, color=C3, lw=1, ls="--")
            ax[0].plot(grid, allc, color=INK2, lw=1.2, label=f"все сигналы, без модели ({len(e24)})")
            ax[0].plot(grid, mod, color=C1, lw=2.2, label=f"отобранные моделью ({int(e24['take'].sum())})")
            ax[0].legend(frameon=False, fontsize=9, loc="upper left")
            ax[0].set_title(f"Накопленный итог на слот, %: модель выше полосы случайных отборов (лучше в {final_better:.1f}%)",
                            loc="left", fontsize=10)
            dd_all = allc - np.maximum.accumulate(allc)
            dd_mod = mod - np.maximum.accumulate(mod)
            ax[1].fill_between(grid, dd_all, 0, color=C3, alpha=0.5, lw=0, label=f"без модели: худшая {dd_all.min():.0f}%")
            ax[1].fill_between(grid, dd_mod, 0, color=C1, alpha=0.7, lw=0, label=f"с моделью: худшая {dd_mod.min():.0f}%")
            ax[1].legend(frameon=False, fontsize=9, loc="lower left")
            ax[1].set_title("Просадка от пика, % на слот", loc="left", fontsize=10)
            fig.suptitle("H96 широкий (1.0 ATR за 2 ч): с моделью и без, проверка 2024 → 07.12.2026", x=0.01, ha="left", fontsize=12)
            fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(OUT / "compare.png", dpi=125, facecolor=SURF); plt.close(fig)
        res[fs] = {"отобрано": int(e24["take"].sum()), "из": len(e24), "итог модели, %": round(float(mod[-1]), 1),
                   "итог всех, %": round(float(allc[-1]), 1), "медиана случайных, %": round(float(md[-1]), 1),
                   "случайных лучше, %": final_better,
                   "просадка без модели, %": round(float((allc - np.maximum.accumulate(allc)).min()), 1),
                   "просадка с моделью, %": round(float((mod - np.maximum.accumulate(mod)).min()), 1)}
        # для счёта
        tk_take = take[["tk", "t_ev"]].rename(columns={"t_ev": "t_sig"})
        res[fs]["filtered"] = t10.merge(tk_take, on=["tk", "t_sig"])
    # счёт: 3 слота × 5 тыс.
    since = pd.Timestamp("2024-01-01")
    variants = {"H96 1.5 ATR (итерация 2)": t15[t15["t_in"] >= since],
                "H96 1.0 ATR без модели": t10[t10["t_in"] >= since],
                "H96 1.0 ATR + модель (X без ЦБ)": res["X без ЦБ"]["filtered"],
                "H96 1.0 ATR + модель (X)": res["X"]["filtered"]}
    acc, curves = {}, {}
    for k, t in variants.items():
        curves[k], acc[k] = account(t[t["t_in"] >= since])
    fig, a_ = plt.subplots(figsize=(13, 4.6), facecolor=SURF); a_.set_facecolor(SURF)
    a_.grid(True, color=GRID, lw=0.6); [a_.spines[q].set_visible(False) for q in ("top", "right")]
    sty = {"H96 1.5 ATR (итерация 2)": (C2, 1.6, "-"), "H96 1.0 ATR без модели": (INK2, 1.3, "-"),
           "H96 1.0 ATR + модель (X без ЦБ)": (C1, 2.4, "-"), "H96 1.0 ATR + модель (X)": (C1, 1.3, ":")}
    for k, eq in curves.items():
        c, w, ls = sty[k]
        a_.plot(eq.index, eq.values, color=c, lw=w, ls=ls,
                label=f"{k}: {acc[k]['итог, ₽']:+,} ₽, PF {acc[k]['PF']}, просадка {acc[k]['просадка, ₽']:,} ₽".replace(",", " "))
    a_.axhline(0, color=INK2, lw=0.8)
    a_.legend(frameon=False, fontsize=9, loc="upper left")
    a_.set_title("Наш счёт: 3 слота по 5 000 ₽, до 3 позиций одновременно — накопленный результат, ₽ (2024 → 07.12.2026)",
                 loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "account.png", dpi=125, facecolor=SURF); plt.close(fig)
    for fs in res:
        res[fs].pop("filtered")
    (OUT / "account.json").write_text(json.dumps({"curves": res, "account": acc}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"curves": res, "account": acc}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
