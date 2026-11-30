"""H99, второй шаг: сравнение моей разметки уровней с разметкой автора (файл со страницы docs/results/h99/levels.html).

Страница отдаёт один файл `h99_levels_timur.json`:
  {"verdicts": {"<отрезок>#<номер уровня>": "1" | "0" | "?"},      — согласен / не согласен / не уверен
   "own": {"<отрезок>": [{"kind": "line"|"zone", "lo":…, "hi":…, "price":…}, …]},   — его собственные уровни
   "notes": {"<отрезок>": "замечание"}}
Моя разметка — docs/results/h99/segments.json (её пишет scripts/h99_levels.py).

Считается то, что записано в плане H99:
  * доля «согласен» — всего и по инструментам, годам, виду уровня, числу касаний, ширине и объёму в полосе;
  * для каждого уровня автора — расстояние до ближайшего моего уровня на том же отрезке, в ATR отрезка;
  * сколько моих уровней автор не поставил сам (считается только по отрезкам, где он вообще ставил свои);
  * критерий плана: согласие ≥ 70% ИЛИ медианное расстояние между уровнями ≤ 0.5 ATR.

    python scripts/h99_compare.py reports/h99/h99_levels_timur.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VIZ = ROOT / "docs" / "results" / "h99"
REP = ROOT / "reports" / "h99"
DOC = ROOT / "docs" / "results" / "h99_compare.md"
MARK = ("<!-- вывод -->", "<!-- /вывод -->")
OK_SHARE, OK_DIST = 70.0, 0.5            # критерий плана: согласие ≥ 70% или медиана расхождения ≤ 0.5 ATR

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2 = "#2a78d6", "#eb6834"


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, lw=0.6, axis="y")
    ax.set_axisbelow(True)


def load(answer: Path) -> tuple[list[dict], dict]:
    segs = json.loads((VIZ / "segments.json").read_text(encoding="utf-8"))["segs"]
    ans = json.loads(answer.read_text(encoding="utf-8"))
    return segs, ans


def table(segs: list[dict], ans: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Две таблицы: мои уровни с оценкой автора и уровни автора с расстоянием до ближайшего моего."""
    v, own = ans.get("verdicts", {}), ans.get("own", {})
    mine, his = [], []
    for s in segs:
        a0, year = s["atr"], int(s["start"][-4:])
        his_lv = own.get(s["id"], [])
        for n, lv in enumerate(s["levels"]):
            near = min((abs(h["price"] - lv["price"]) / a0 for h in his_lv), default=np.nan)
            mine.append({"seg": s["id"], "tk": s["tk"], "name": s["name"], "year": year, "months": s["months"],
                         "no": n + 1, "kind": lv["kind"], "price": lv["price"], "width_atr": lv["width_atr"],
                         "touches": lv["touches"], "react_atr": lv["react_atr"], "vol_x": lv["vol_x"],
                         "dens": lv.get("dens"), "verdict": v.get(f"{s['id']}#{n}"),
                         "his_near_atr": near, "his_on_seg": len(his_lv)})
        for h in his_lv:
            near = min((abs(h["price"] - lv["price"]) / a0 for lv in s["levels"]), default=np.nan)
            his.append({"seg": s["id"], "tk": s["tk"], "name": s["name"], "year": year, "kind": h.get("kind"),
                        "price": h["price"], "width_atr": (h["hi"] - h["lo"]) / a0, "my_near_atr": near})
    return pd.DataFrame(mine), pd.DataFrame(his)


def share(d: pd.DataFrame) -> float:
    """Доля «согласен» среди оценённых уровней (без «не уверен»)."""
    s = d[d["verdict"].isin(["1", "0"])]
    return float((s["verdict"] == "1").mean() * 100) if len(s) else float("nan")


def by(d: pd.DataFrame, col: str) -> pd.DataFrame:
    g = d[d["verdict"].isin(["1", "0"])].groupby(col)
    return pd.DataFrame({"оценено": g.size(), "согласен, %": (g["verdict"].apply(lambda s: (s == "1").mean() * 100))})


def viz(mine: pd.DataFrame, his: pd.DataFrame, agree: float, dist: float):
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), facecolor=SURF)
    ax = axes[0]; style(ax)
    t = by(mine, "name").sort_values("согласен, %")
    ax.barh(t.index.astype(str), t["согласен, %"], color=C1, height=0.6)
    ax.axvline(OK_SHARE, color=C2, lw=1.2, ls="--")
    ax.set_title("согласие по инструментам, %", color=INK, fontsize=11, loc="left")
    ax = axes[1]; style(ax)
    t = by(mine, "year")
    ax.bar(t.index.astype(str), t["согласен, %"], color=C1, width=0.65)
    ax.axhline(OK_SHARE, color=C2, lw=1.2, ls="--")
    ax.tick_params(axis="x", labelrotation=60)
    ax.set_title("согласие по годам, %", color=INK, fontsize=11, loc="left")
    ax = axes[2]; style(ax)
    d = his["my_near_atr"].dropna()
    if len(d):
        ax.hist(d, bins=np.arange(0, max(3.0, float(d.max()) + 0.25), 0.25), color=C1)
        ax.axvline(OK_DIST, color=C2, lw=1.2, ls="--")
    ax.set_title("уровни автора: расстояние до ближайшего моего, ATR", color=INK, fontsize=11, loc="left")
    fig.suptitle(f"Согласие {agree:.0f}% при пороге {OK_SHARE:.0f}%; медианное расхождение "
                 f"{dist:.2f} ATR при пороге {OK_DIST} ATR", color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(VIZ / "compare.png", dpi=130, facecolor=SURF)
    plt.close(fig)


def md(mine: pd.DataFrame, his: pd.DataFrame, ans: dict) -> str:
    agree = share(mine)
    rated = int(mine["verdict"].isin(["1", "0"]).sum())
    unsure = int((mine["verdict"] == "?").sum())
    dist = float(his["my_near_atr"].median()) if len(his) else float("nan")
    close = float((his["my_near_atr"] <= OK_DIST).mean() * 100) if len(his) else float("nan")
    seen = mine[mine["his_on_seg"] > 0]
    missed = float((seen["his_near_atr"] > OK_DIST).mean() * 100) if len(seen) else float("nan")
    passed = (agree >= OK_SHARE) or (dist <= OK_DIST)
    mine["ширина"] = pd.cut(mine["width_atr"], [-0.01, 0.25, 0.5, 1.0, 9], labels=["до 0.25 ATR", "0.25–0.5",
                                                                                   "0.5–1", "больше 1"])
    mine["касаний"] = pd.cut(mine["touches"], [1, 2, 3, 5, 99], labels=["2", "3", "4–5", "6 и больше"])
    mine["объём"] = pd.cut(mine["vol_x"], [-0.01, 0.8, 1.2, 99], labels=["мало (<×0.8)", "как у соседей",
                                                                         "много (>×1.2)"])
    def tbl(col, name):
        t = by(mine, col)
        rows = "\n".join(f"| {i} | {r['оценено']:.0f} | {r['согласен, %']:.0f} |" for i, r in t.iterrows()
                         if r["оценено"] > 0)
        return f"| {name} | оценено | согласен, % |\n|---|---|---|\n{rows}\n"
    notes = "\n".join(f"* **{k}** — {t.strip()}" for k, t in (ans.get("notes") or {}).items() if t.strip())
    return f"""# Уровни: насколько совпали моя разметка и разметка автора (H99, второй шаг)

Разметка автора прислана со страницы [h99/levels.html](h99/levels.html) ({ans.get('at', '')[:10]}).
Моя разметка и её определение — [h99_levels.md](h99_levels.md). Сравнение: `scripts/h99_compare.py`.

{MARK[0]}
## Вывод

**{'Критерий плана выполнен' if passed else 'Критерий плана не выполнен'}: согласие
{agree:.0f}% (порог {OK_SHARE:.0f}%), медианное расхождение между уровнями автора и ближайшими моими
{dist:.2f} ATR (порог {OK_DIST} ATR).**

* Оценено уровней: {rated} (ещё {unsure} — «не уверен»), своих уровней автор поставил {len(his)}
  на {his['seg'].nunique() if len(his) else 0} отрезках.
* В пределах {OK_DIST} ATR от какого-нибудь моего уровня — {close:.0f}% уровней автора.
* Моих уровней, которых у автора нет (только по отрезкам, где он ставил свои): {missed:.0f}%.
{MARK[1]}

## Согласие по разрезам

{tbl('name', 'инструмент')}
{tbl('year', 'год')}
{tbl('kind', 'вид уровня')}
{tbl('касаний', 'касаний')}
{tbl('ширина', 'ширина')}
{tbl('объём', 'объём в полосе')}

## Замечания автора по отрезкам

{notes or '(замечаний нет)'}

## Файлы

* `h99/compare.png` — согласие по инструментам и годам, расстояния до уровней автора;
* `reports/h99/compare_mine.csv` — мои уровни с оценкой автора; `reports/h99/compare_his.csv` — уровни автора.
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("answer", help="файл с разметкой автора (h99_levels_timur.json)")
    a = ap.parse_args(argv)
    segs, ans = load(Path(a.answer))
    mine, his = table(segs, ans)
    REP.mkdir(parents=True, exist_ok=True)
    mine.to_csv(REP / "compare_mine.csv", index=False)
    his.to_csv(REP / "compare_his.csv", index=False)
    agree = share(mine)
    dist = float(his["my_near_atr"].median()) if len(his) else float("nan")
    viz(mine, his, agree, dist)
    DOC.write_text(md(mine, his, ans), encoding="utf-8")
    print(f"оценено {int(mine['verdict'].isin(['1', '0']).sum())} уровней, согласие {agree:.0f}%, "
          f"уровней автора {len(his)}, медианное расхождение {dist:.2f} ATR → {DOC.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
