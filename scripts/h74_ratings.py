"""H74, оценка разметки на глаз (18.12): доля «это фигура» по фигурам и ход цены после пробоя по оценке.

Вход — файл оценок со страницы docs/results/h74_patterns/patterns.html (reports/h74/ocenki_2026-12-18.csv) и ход цены
после пробоя reports/h74/forward.csv (scripts/h74_patterns.py). Выход — docs/results/h74_patterns/h74_ratings.png и
reports/h74/ratings_summary.json.

    python scripts/h74_ratings.py [файл оценок]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "h74"
PNG = ROOT / "docs" / "results" / "h74_patterns" / "h74_ratings.png"
BG, INK, INK2, GRID = "#f6f4ef", "#15233b", "#4a5568", "#dcd7cc"
BLUE, RED, GRAY = "#2459b3", "#b3261e", "#9aa3ae"


def main(argv: list[str]) -> None:
    src = Path(argv[0]) if argv else REP / "ocenki_2026-12-18.csv"
    o = pd.read_csv(src, sep=";", encoding="utf-8-sig")
    f = pd.read_csv(REP / "forward.csv")
    f["id"] = f["ticker"] + "-" + f["pat"] + "-" + pd.to_datetime(f["date"]).dt.strftime("%Y%m%d")
    m = o.merge(f[["id", "h24", "h72"]].drop_duplicates("id"), on="id", how="left")

    by = o.groupby("фигура")["оценка"].value_counts().unstack(fill_value=0)
    by["доля"] = by.get("фигура", 0) / by.sum(axis=1)
    by = by.sort_values("доля")
    a, b = m.loc[m["оценка"] == "фигура", "h72"].dropna(), m.loc[m["оценка"] == "не фигура", "h72"].dropna()
    summary = {"оценено": len(o), "фигура": int((o["оценка"] == "фигура").sum()),
               "доля": float((o["оценка"] == "фигура").mean()),
               "доля без «не знаю»": float((o["оценка"] == "фигура").sum() / (o["оценка"] != "не знаю").sum()),
               "по фигурам": {k: round(float(v), 3) for k, v in by["доля"].items()},
               "h72 фигура": [round(float(a.mean()), 3), round(float(a.median()), 3), len(a)],
               "h72 не фигура": [round(float(b.mean()), 3), round(float(b.median()), 3), len(b)],
               "p t-тест": float(stats.ttest_ind(a, b, equal_var=False).pvalue),
               "p Манн-Уитни": float(stats.mannwhitneyu(a, b).pvalue)}
    (REP / "ratings_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=BG, gridspec_kw={"width_ratios": [1.3, 1]})
    for ax in (ax1, ax2):
        ax.set_facecolor(BG)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2)
    y = range(len(by))
    ax1.barh(list(y), by["доля"] * 100, color=BLUE, height=0.6, zorder=2)
    ax1.axvline(80, color=RED, lw=1.5, ls="--")
    ax1.text(79, -0.45, "порог плана 80 % ", color=RED, ha="right", va="center", fontsize=9)
    for i, (k, r) in enumerate(by.iterrows()):
        n = int(r.drop("доля").sum())
        ax1.text(r["доля"] * 100 + 1, i, f"{r['доля'] * 100:.0f} %  ({int(r.get('фигура', 0))} из {n})", va="center", color=INK, fontsize=9)
    ax1.set_yticks(list(y), by.index, color=INK)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("доля ответов «это фигура», %", color=INK2)
    ax1.set_title(f"Разметку признали фигурой в {summary['доля'] * 100:.0f} % примеров\n(критерий — не меньше 80 %)", color=INK, loc="left", fontsize=11)
    ax1.grid(axis="x", color=GRID, lw=0.6)

    cats = ["фигура", "не знаю", "не фигура"]
    vals = [m.loc[m["оценка"] == c, "h72"].dropna() for c in cats]
    ax2.bar(cats, [v.mean() for v in vals], color=[BLUE, GRAY, RED], width=0.55, zorder=2)
    for i, v in enumerate(vals):
        ax2.text(i, v.mean() + (0.04 if v.mean() >= 0 else -0.04), f"{v.mean():+.2f} (n = {len(v)})", ha="center",
                 va="bottom" if v.mean() >= 0 else "top", color=INK, fontsize=9)
    lo, hi = min(v.mean() for v in vals), max(v.mean() for v in vals)
    ax2.set_ylim(lo - 0.25, hi + 0.25)
    ax2.axhline(0, color=INK2, lw=0.8)
    ax2.set_ylabel("за 72 ч, ATR часа (среднее)", color=INK2)
    ax2.set_title(f"Ход после пробоя по оценке:\n«фигура» лучше, но не значимо (p = {summary['p t-тест']:.2f})", color=INK, loc="left", fontsize=11)
    ax2.grid(axis="y", color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(PNG, dpi=110, facecolor=BG)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
