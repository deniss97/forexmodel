"""H99, второй шаг: сравнение моей разметки уровней с разметкой автора (файл со страницы docs/results/h99/levels.html).

Страница отдаёт один файл `h99_levels_timur.json`:
  {"verdicts": {"<отрезок>#<номер уровня>": "1" | "0" | "?"},      — согласен / не согласен / не уверен
   "own": {"<отрезок>": [{"kind": "line"|"zone", "lo":…, "hi":…, "price":…}, …]},   — его собственные уровни
   "notes": {"<отрезок>": "замечание"}}
Моя разметка — docs/results/h99/segments.json (её пишет scripts/h99_levels.py).

Считается то, что записано в плане H99:
  * доля «согласен» — всего и по инструментам, годам, виду уровня, числу касаний, ширине и объёму в полосе;
  * для каждого уровня автора — расстояние до ближайшего моего уровня на том же отрезке, в ATR отрезка;
  * критерий плана: согласие ≥ 70% ИЛИ медианное расстояние между уровнями ≤ 0.5 ATR.

Поправка 07.12 (по присланной разметке): автор ставил свои уровни НЕ вместо моих, а В ДОПОЛНЕНИЕ к ним — с моими он
согласен на отдельной кнопке. Поэтому «расстояние от его уровня до ближайшего моего» — не расхождение разметок, а
признак «этот уровень код не нашёл» (> 0.5 ATR — новый уровень). Расхождение по одним и тем же уровням меряет только
доля согласия. Для новых уровней автора и для моих по часовым свечам отрезка считается одно и то же — касания
(эпизоды, как в h99_levels.py), часы в полосе, где во времени отрезка цена была у уровня, ход цены за отрезок, —
чтобы понять, какие уровни код пропускает и почему.

    python scripts/h99_compare.py docs/results/h99/levels_timur_2026-12-05.json   (разметка Тимура от 05.12)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import h99_levels as hl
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


def anatomy(segs: list[dict], ans: dict) -> pd.DataFrame:
    """Одинаковые характеристики для моих уровней и уровней автора по часовым свечам отрезка (только сам отрезок)."""
    own, cache, rows = ans.get("own", {}), {}, []
    for s in segs:
        if s["tk"] not in cache:
            cache[s["tk"]] = hl.bars(s["tk"])
        d = cache[s["tk"]]
        m = pd.Timestamp(pd.to_datetime(s["start"], dayfirst=True))
        if d.index.tz is not None:
            m = m.tz_localize(d.index.tz)
        w = d[(d.index >= m) & (d.index < m + pd.DateOffset(months=int(s["months"])))]
        if len(w) < 50:
            continue
        hi, lo, c = w["high"].to_numpy(float), w["low"].to_numpy(float), w["close"].to_numpy(float)
        a0, n = float(s["atr"]), len(w)
        rng = float(hi.max() - lo.min())
        trend = abs(c[-1] - c[0]) / rng if rng > 0 else np.nan     # 1 — цена прошла весь размах в одну сторону
        mine_p = [lv["price"] for lv in s["levels"]]
        items = [("код", lv["lo"], lv["hi"], lv["price"]) for lv in s["levels"]]
        items += [("автор", h["lo"], h["hi"], h["price"]) for h in own.get(s["id"], [])]
        for who, blo, bhi, price in items:
            pad = 0.1 * a0
            eps = hl.episodes(hi, lo, blo, bhi, pad)
            touch = np.flatnonzero((hi >= blo - pad) & (lo <= bhi + pad))
            spread = (eps[-1][1] - eps[0][0]) if eps else 0
            near = min((abs(price - q) / a0 for q in mine_p), default=np.nan) if who == "автор" else 0.0
            rows.append({"seg": s["id"], "who": who, "price": price, "near_code_atr": near,
                         "eps": len(eps), "hours": len(touch), "spread_h": spread,
                         "code_ok": len(eps) >= 2 and spread >= hl.GAP_H,
                         "t_mid": float(touch.mean() / n) if len(touch) else np.nan,
                         "trend": trend, "inside": bool(lo.min() <= price <= hi.max())})
    return pd.DataFrame(rows)


def share(d: pd.DataFrame) -> float:
    """Доля «согласен» среди оценённых уровней (без «не уверен»)."""
    s = d[d["verdict"].isin(["1", "0"])]
    return float((s["verdict"] == "1").mean() * 100) if len(s) else float("nan")


def by(d: pd.DataFrame, col: str) -> pd.DataFrame:
    g = d[d["verdict"].isin(["1", "0"])].groupby(col)
    return pd.DataFrame({"оценено": g.size(), "согласен, %": (g["verdict"].apply(lambda s: (s == "1").mean() * 100))})


def viz(mine: pd.DataFrame, his: pd.DataFrame, agree: float, new_share: float, an: pd.DataFrame | None = None):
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
    if an is not None and len(an):
        code = an[an["who"] == "код"]["t_mid"].dropna()
        new = an[(an["who"] == "автор") & (an["near_code_atr"] > OK_DIST)]["t_mid"].dropna()
        b = np.linspace(0, 1, 11)
        ax.hist(code, bins=b, color=C1, alpha=0.75, label=f"уровни кода ({len(code)})", density=True)
        ax.hist(new, bins=b, color=C2, alpha=0.6, label=f"новые уровни автора ({len(new)})", density=True)
        ax.legend(frameon=False, fontsize=8)
        ax.set_xlabel("где во времени отрезка цена была у уровня (0 — начало, 1 — конец)", fontsize=8, color=INK2)
    ax.set_title("когда цена стояла у уровня", color=INK, fontsize=11, loc="left")
    fig.suptitle(f"Согласие с уровнями кода {agree:.0f}% при пороге {OK_SHARE:.0f}%; "
                 f"сверх них автор ставит свои — {new_share:.0f}% из них код не нашёл", color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(VIZ / "compare.png", dpi=130, facecolor=SURF)
    plt.close(fig)


def md(mine: pd.DataFrame, his: pd.DataFrame, ans: dict, an: pd.DataFrame) -> str:
    agree = share(mine)
    rated = int(mine["verdict"].isin(["1", "0"]).sum())
    unsure = int((mine["verdict"] == "?").sum())
    dist = float(his["my_near_atr"].median()) if len(his) else float("nan")
    close = float((his["my_near_atr"] <= OK_DIST).mean() * 100) if len(his) else float("nan")
    passed = agree >= OK_SHARE          # расстояние — не расхождение разметок (см. поправку 07.12 в шапке)
    code = an[an["who"] == "код"]
    new = an[(an["who"] == "автор") & (an["near_code_atr"] > OK_DIST)]
    dup = an[(an["who"] == "автор") & (an["near_code_atr"] <= OK_DIST)]

    def col(d):
        return (f"{len(d)} | {d['eps'].median():.0f} | {d['hours'].median():.0f} | {d['spread_h'].median():.0f} | "
                f"{d['code_ok'].mean() * 100:.0f} | {d['t_mid'].median():.2f} | {d['trend'].median():.2f}")
    anat = ("| уровни | сколько | эпизодов касаний (медиана) | часов в полосе | разнос касаний, ч | "
            "прошли бы правило кода «≥ 2 касания через ≥ 48 ч», % | где во времени (0 — начало, 1 — конец) | "
            "ход цены за отрезок к размаху |\n|---|---|---|---|---|---|---|---|\n"
            f"| мои (код) | {col(code)} |\n| новые уровни автора (> {OK_DIST} ATR от моих) | {col(new)} |\n")
    chan = sum(1 for t in (ans.get("notes") or {}).values() if "канал" in t.lower())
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

**{'Критерий плана выполнен' if passed else 'Критерий плана не выполнен'}: с уровнями кода автор согласен в
{agree:.0f}% случаев (порог {OK_SHARE:.0f}%). Значит, то, что код называет уровнем, автор тоже видит уровнем. Но
видит и больше: сверх уровней кода он поставил {len(his)} своих на {his['seg'].nunique() if len(his) else 0}
отрезках из {len(set(mine['seg']))}, и {len(new)} из них ({len(new) / max(len(his), 1) * 100:.0f}%) код не нашёл
совсем (дальше {OK_DIST} ATR от любого уровня кода).**

* Оценено уровней кода: {rated} (ещё {unsure} — «не уверен»), «не согласен» — {int((mine['verdict'] == '0').sum())}.
* Своих уровней автора рядом с уровнем кода (≤ {OK_DIST} ATR) — {len(dup)}: там разметки совпали.
* Какие уровни код пропускает — таблица ниже. В замечаниях к {chan} отрезкам автор сам пишет, что его новые
  уровни — «скорее каналы цены» (границы, внутри которых цена шла долго), а не уровни «в классическом понимании».
* Прежние цифры этого отчёта («медианное расхождение {dist:.2f} ATR», «99% моих уровней автор не поставил») были
  неверно истолкованы: автор ставил свои уровни в дополнение к моим, а не вместо них (поправка 07.12).
{MARK[1]}

## Какие уровни код пропускает

Одни и те же характеристики по часовым свечам отрезка (полоса уровня ± 0.1 ATR; эпизоды касаний — как в
`h99_levels.py`, пауза между эпизодами ≥ {hl.SEP} ч):

{anat}
![что пропускает код](h99/compare.png)

![примеры](h99/compare_examples.png)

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

* `h99/compare.png` — согласие по инструментам и годам, когда цена стояла у уровней кода и у новых уровней автора;
* `h99/compare_examples.png` — 6 отрезков: уровни кода и уровни автора на свечах;
* `reports/h99/compare_anatomy.csv` — характеристики каждого уровня (код и автор);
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
    an = anatomy(segs, ans)
    an.to_csv(REP / "compare_anatomy.csv", index=False)
    new_share = float((his["my_near_atr"] > OK_DIST).mean() * 100) if len(his) else float("nan")
    viz(mine, his, agree, new_share, an)
    DOC.write_text(md(mine, his, ans, an), encoding="utf-8")
    print(f"оценено {int(mine['verdict'].isin(['1', '0']).sum())} уровней, согласие {agree:.0f}%, "
          f"уровней автора {len(his)}, из них новых {new_share:.0f}% → {DOC.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
