"""H105, проверки перед решением о проде (07.12): вариант, который предлагается зафиксировать, — H96 широкий
(1.0 ATR за 120 мин) + CatBoost на признаках X без календаря ЦБ, обучение на сигналах с 2021 года, верхние 50%.

  1. Переобучение раз в месяц (как будет в проде) вместо раза в год: каждый месяц 2024-01 → 2026-12 модель учится на
     всех сигналах с 2021 до (начало месяца − 10 дней), 3 запуска, среднее прогнозов.
  2. Порог: по всем прогнозам на обучающих сигналах (как раньше) или по последним 300 сигналам (калибровка по недавнему
     окну) — какая доля сигналов берётся и что с качеством.
  3. На что смотрит модель-фильтр: средняя важность признаков CatBoost.
  4. Насколько надёжен результат: бутстреп по сделкам (2000 повторов) — 90%-й интервал PF отобранных и разницы
     «отобранные минус все» в средней сделке; и по месяцам — доля месяцев, где отобранные лучше всех.
  5. Спред в минуту входа для сигналов 1.0 ATR (снимки стакана с 14.11) — частые и мелкие падения дороже?

    scripts/h96_ml_checks.py [папка со снимками стакана]   → docs/results/h96_ml_checks.md, docs/results/h96_ml_filter/checks.png
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ml_study as S  # noqa: E402
import h96_ml_filter as F  # noqa: E402

OUT = ROOT / "docs" / "results" / "h96_ml_filter"
DOC = ROOT / "docs" / "results" / "h96_ml_checks.md"
FEATS = F.FS["X без ЦБ"]
FF = FEATS + ["move_pct", "atr_pct", "ev_hour"]
START = pd.Timestamp("2021-01-08")


def pf(r) -> float:
    r = np.asarray(r)
    l = -r[r < 0].sum()
    return float(r[r > 0].sum() / l) if l > 0 else np.inf


def monthly(X: pd.DataFrame, seeds=(0, 1, 2)) -> tuple[pd.DataFrame, pd.Series]:
    from catboost import CatBoostClassifier
    rows, imp = [], np.zeros(len(FF))
    months = pd.period_range("2024-01", "2026-12", freq="M")
    for m in months:
        m0 = m.to_timestamp()
        te = X[(X["t_ev"] >= m0) & (X["t_ev"] < (m + 1).to_timestamp())]
        if not len(te):
            continue
        tr = X[(X["t_ev"] >= START) & (X["t_ev"] < m0 - pd.Timedelta(days=10))]
        ps, ptr_all = [], []
        for sd in seeds:
            mdl = CatBoostClassifier(iterations=300, depth=5, learning_rate=0.05, verbose=0, thread_count=2,
                                     random_seed=sd, allow_writing_files=False)
            mdl.fit(tr[FF].to_numpy(np.float32), (tr["ret"] > 0).astype(int).to_numpy())
            ps.append(mdl.predict_proba(te[FF].to_numpy(np.float32))[:, 1])
            ptr_all.append(mdl.predict_proba(tr[FF].to_numpy(np.float32))[:, 1])
            imp += mdl.get_feature_importance()
        p, ptr = np.mean(ps, axis=0), np.mean(ptr_all, axis=0)
        d = te[["tk", "t_ev", "ret"]].copy()
        d["p"] = p
        d["thr_all"] = float(np.median(ptr))
        d["thr_recent"] = float(np.median(ptr[-300:]))                  # последние 300 обучающих сигналов
        d["month"] = str(m)
        rows.append(d)
        S.log("месяц", m, len(te), round(float(np.median(ptr)), 3))
    return pd.concat(rows), pd.Series(imp / imp.sum(), index=FF).sort_values(ascending=False)


def boot(all_r: np.ndarray, take: np.ndarray, n=2000, seed=7) -> dict:
    rng = np.random.default_rng(seed)
    pfs, diffs = [], []
    for _ in range(n):
        i = rng.integers(0, len(all_r), len(all_r))
        a, t = all_r[i], take[i]
        if t.sum() < 5:
            continue
        pfs.append(pf(a[t])); diffs.append(a[t].mean() - a.mean())
    q = lambda x: [round(float(np.percentile(x, 5)), 3), round(float(np.percentile(x, 95)), 3)]
    return {"PF отобранных, 90%": q(pfs), "разница средней сделки, п.п., 90%": q(diffs),
            "доля повторов, где отобранные лучше всех, %": round(float((np.array(diffs) > 0).mean() * 100), 1)}


def spread(folder: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(folder.glob("*.jsonl.gz")):
        for line in gzip.open(f, "rt"):
            r = json.loads(line)
            if r.get("a") and r.get("b"):
                a, b = r["a"][0][0], r["b"][0][0]
                rows.append({"s": r["s"], "t": pd.Timestamp(r["t"]).tz_convert("Europe/Moscow").tz_localize(None),
                             "bp": (a - b) / ((a + b) / 2) * 1e4})
    ob = pd.DataFrame(rows)
    t = pd.concat([pd.read_parquet(ROOT / "data/derived/h96_final" / f"{tk}.parquet") for tk in S.TK])
    t = t[(t["k"] == 1.0) & (t["win"] == 120) & (t["stop"] == "нет") & (t["exit"] == "середина падения")
          & (t["t_in"] >= ob["t"].min())]
    out = []
    for _, x in t.iterrows():
        s = ob[ob["s"] == x["tk"]]
        at = s[(s["t"] - x["t_in"]).abs() <= pd.Timedelta(minutes=1)]["bp"]
        norm = s[(s["t"].dt.date == x["t_in"].date()) & ((s["t"] - x["t_in"]).abs() > pd.Timedelta(minutes=30))]["bp"]
        if len(at):
            out.append({"бумага": x["tk"], "вход": x["t_in"], "спред на входе, б.п.": round(at.median(), 1),
                        "обычно, б.п.": round(norm.median(), 1) if len(norm) else np.nan, "сделка, %": round(x["ret"], 2)})
    return pd.DataFrame(out)


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if "--plot" in sys.argv:                                     # только перерисовать по сохранённому
        M = pd.read_parquet(S.DER / "h96_ml_monthly.parquet")
        imp = pd.Series(json.loads((OUT / "checks_imp.json").read_text())).sort_values(ascending=False)
        sys.argv.remove("--plot")
    else:
        E = S.events_h96(1.0)
        X = F.features(E, S.SETS["N"])
        M, imp = monthly(X)
        M.to_parquet(S.DER / "h96_ml_monthly.parquet", index=False)
        (OUT / "checks_imp.json").write_text(json.dumps(imp.round(4).to_dict()), encoding="utf-8")
    res = {}
    allr = M["ret"].to_numpy()
    for name, col in (("порог по всем обучающим", "thr_all"), ("порог по последним 300", "thr_recent")):
        take = (M["p"] >= M[col]).to_numpy()
        r = M.loc[take, "ret"]
        res[name] = {"взято": int(take.sum()), "из": len(M), "доля, %": round(take.mean() * 100),
                     "PF всех": round(pf(allr), 2), "PF взятых": round(pf(r), 2),
                     "сделка всех, %": round(float(allr.mean()), 3), "сделка взятых, %": round(float(r.mean()), 3),
                     "без 2 лучших взятых, %": round(float(np.sort(r.to_numpy())[:-2].sum()), 1),
                     **boot(allr, take)}
        mm = M.assign(take=take).groupby("month").apply(
            lambda g: pd.Series({"all": g["ret"].mean(), "tk": g.loc[g["take"], "ret"].mean() if g["take"].any() else np.nan}))
        res[name]["месяцев, где взятые лучше всех"] = f"{int((mm['tk'] > mm['all']).sum())}/{int(mm['tk'].notna().sum())}"
        for y in (2024, 2025, 2026):
            g = M[M["t_ev"].dt.year == y]
            tk_ = g[g["p"] >= g[col]]["ret"]
            res[name][f"{y}: PF всех → взятых"] = f"{pf(g['ret']):.2f} → {pf(tk_):.2f} ({len(tk_)} из {len(g)})"
    sp = spread(Path(sys.argv[1])) if len(sys.argv) > 1 else pd.DataFrame()
    if len(sp):
        sp.to_csv(OUT / "spread_k10.csv", index=False)
        res["спред 1.0 ATR"] = {"сигналов": len(sp), "медиана на входе, б.п.": float(sp["спред на входе, б.п."].median()),
                                "медиана обычно, б.п.": float(sp["обычно, б.п."].median()),
                                "максимум на входе, б.п.": float(sp["спред на входе, б.п."].max())}
    res["важность"] = imp.head(12).round(3).to_dict()
    (OUT / "checks.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    # картинка: помесячный итог с моделью и без (переобучение раз в месяц) + важность
    SURF, GRID, INK2, C1, C3 = "#fcfcfb", "#e4e3df", "#52514e", "#2a78d6", "#9a9893"
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.4), facecolor=SURF, gridspec_kw={"width_ratios": [1.6, 1]})
    for a_ in ax:
        a_.set_facecolor(SURF); a_.grid(True, color=GRID, lw=0.6); [a_.spines[q].set_visible(False) for q in ("top", "right")]
    Ms = M.sort_values("t_ev")
    tk_ = Ms[Ms["p"] >= Ms["thr_all"]]
    ax[0].plot(Ms["t_ev"], Ms["ret"].cumsum(), color=INK2, lw=1.2, label=f"без модели ({len(Ms)})")
    ax[0].plot(tk_["t_ev"], tk_["ret"].cumsum(), color=C1, lw=2.2, label=f"с моделью: переобучение раз в месяц, порог по обучающим ({len(tk_)})")
    ax[0].legend(frameon=False, fontsize=9, loc="upper left")
    ax[0].set_title("Как будет в проде: модель переобучается каждый месяц (накопленный итог на слот, %)", loc="left", fontsize=10)
    im = imp.head(10)[::-1]
    names = {"mkt_r1": "ход рынка за час", "drop2": "глубина падения в ATR", "r1": "ход бумаги за час", "mkt_r72": "ход рынка за 3 дня", "mkt_r24": "ход рынка за сутки", "rel72": "бумага минус рынок, 3 дня",
             "rel24": "бумага минус рынок, сутки", "disp24": "разброс бумаг за сутки", "breadth24": "доля падающих бумаг",
             "atrd": "дневной ATR", "atr24": "ATR часа", "move_pct": "глубина падения", "atr_pct": "ATR на сигнале",
             "ev_hour": "час сигнала", "d_to_div": "дней до дивидендов", "div_pct": "размер дивиденда", "r168": "ход за неделю",
             "r72": "ход за 3 дня", "r24": "ход за сутки", "dens480": "уровень по касаниям", "pos20": "место в диапазоне 20 дн.",
             "dlo20": "до минимума 20 дн.", "dhi20": "до максимума 20 дн.", "ema72_240": "наклон EMA 3/10 дн.",
             "ema24_72": "наклон EMA 1/3 дн.", "volz": "объём к обычному", "futoi5": "FUTOI юрлица", "mkt_crash": "обвалов на рынке",
             "day_ret": "ход с начала дня", "gap": "ночной гэп", "wday": "день недели", "hour": "час", "r168": "ход за неделю"}
    ax[1].barh([names.get(i, i) for i in im.index], im.values, color=C1)
    ax[1].set_title("На что смотрит модель-фильтр (доля важности)", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "checks.png", dpi=125, facecolor=SURF); plt.close(fig)
    DOC.write_text(f"""# H105: проверки перед решением о проде (07.12)

{__doc__.split(chr(10), 1)[1]}

```
{json.dumps(res, ensure_ascii=False, indent=1, default=str)}
```

{S.md(sp.set_index('бумага')) if len(sp) else ''}

![проверки](h96_ml_filter/checks.png)
""", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
