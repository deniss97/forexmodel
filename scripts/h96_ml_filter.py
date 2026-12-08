"""H96 + фильтр моделью (продолжение исследования «модель на новых данных», 07.12): «покупка после обвала» в широком
варианте (падение на 1.0 дневного ATR за 120 минут, вход в следующую минуту, цель — середина падения, иначе закрытие
дня, без стопа; 19 акций) и CatBoost, который по признакам на момент сигнала решает — брать сигнал или пропустить.

Что проверяется (всё — по годам, модель учится только на сигналах раньше проверяемого года, разрыв 10 дней):
  1. По годам 2023 / 2024 / 2025 / 2026 — держится ли отбор в каждом году, особенно в слабом 2026.
  2. По бумагам — не держится ли всё на одной-двух.
  3. Случайный отбор того же числа сделок из тех же лет (2000 повторов) — лучше ли модель случайности.
  4. Признаки: X (все без новостей), X без календаря ЦБ (подозрение на «метку времени»), X без календаря ЦБ и
     дивидендов, N (с новостями).
  5. Порог: брать верхние 25 / 50 / 75% по прогнозу (порог — по прогнозам на обучающих сигналах).
  6. Окно обучения: с 2021 и с 2016.
  7. Ансамбль из 5 запусков (среднее прогнозов) против одиночных.
  8. Нагрузка: сколько отобранных сделок одновременно (у нас слот 5 тыс. ₽, до 3 позиций).

    scripts/h96_ml_filter.py          → docs/results/h96_ml_filter.md, docs/results/h96_ml_filter/*.png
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
DOC = ROOT / "docs" / "results" / "h96_ml_filter.md"
DER = S.DER
YEARS = [2023, 2024, 2025, 2026]
CBR = ["h_to_cbr", "h_from_cbr"]
DIV = ["d_to_div", "div_pct"]
FS = {"X": S.SETS["X"], "X без ЦБ": [f for f in S.SETS["X"] if f not in CBR],
      "X без календаря": [f for f in S.SETS["X"] if f not in CBR + DIV], "N": S.SETS["N"]}
SEEDS = range(5)


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 3:
        return {"сделок": len(r)}
    w, l = r[r > 0].sum(), -r[r < 0].sum()
    return {"сделок": len(r), "итог, %": round(float(r.sum()), 1), "ожидание, %": round(float(r.mean()), 3),
            "PF": round(float(w / l), 2) if l > 0 else float("inf"),
            "без 2 лучших, %": round(float(r.sort_values().iloc[:-2].sum()), 1),
            "выигрышей, %": round(float((r > 0).mean() * 100))}


def features(E: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    P = pd.read_parquet(DER / "panel.parquet", columns=["time", "tk"] + sorted(set(S.SETS["N"])))
    P["t_close"] = P["time"] + pd.Timedelta(hours=1)
    P = P.sort_values("t_close")
    X = pd.merge_asof(E.sort_values("t_ev"), P.drop(columns="time"), left_on="t_ev", right_on="t_close", by="tk",
                      direction="backward", tolerance=pd.Timedelta(days=4))
    X["ev_hour"] = X["t_ev"].dt.hour
    return X


def predict(X: pd.DataFrame, feats: list[str], start: str, seed: int) -> pd.DataFrame:
    """Прогнозы для сигналов 2023–2026: по годам, обучение на сигналах с start до (год − 10 дней)."""
    ff = feats + ["move_pct", "atr_pct", "ev_hour"]
    out = []
    for y in YEARS:
        y0 = pd.Timestamp(f"{y}-01-01")
        tr = X[(X["t_ev"] >= start) & (X["t_ev"] < y0 - pd.Timedelta(days=10))]
        te = X[(X["t_ev"] >= y0) & (X["t_ev"] < pd.Timestamp(f"{y + 1}-01-01"))]
        if len(tr) < 150 or not len(te):
            continue
        pc, _ = S.fit_predict("cb", tr[ff].to_numpy(np.float32), (tr["ret"] > 0).astype(int).to_numpy(),
                              np.vstack([te[ff].to_numpy(np.float32), tr[ff].to_numpy(np.float32)]), seed=seed)
        p, ptr = pc[:len(te)], pc[len(te):]
        d = te[["tk", "t_ev", "ret"]].copy()
        d["p"] = p
        for q in (0.25, 0.5, 0.75):
            d[f"thr{int(q * 100)}"] = float(np.quantile(ptr, q))
        d["year"] = y
        out.append(d)
    return pd.concat(out)


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    E = S.events_h96(1.0)
    X = features(E, S.SETS["N"])
    preds = {}
    for fs, feats in FS.items():
        for start in ("2021-01-08", "2016-01-01"):
            if fs == "N" and start == "2016-01-01":
                continue                                   # новостей до 2021 нет
            runs = []
            for seed in SEEDS:
                d = predict(X, feats, start, seed)
                d["seed"] = seed
                runs.append(d)
                S.log(fs, start[:4], seed, len(d))
            preds[(fs, start[:4])] = pd.concat(runs)
    allp = pd.concat([d.assign(fs=k[0], start=k[1]) for k, d in preds.items()])
    allp.to_parquet(DER / "h96_ml_filter_preds.parquet", index=False)

    base = preds[("X", "2021")].query("seed == 0")[["tk", "t_ev", "ret", "year"]]
    rows, years_rows, tk_rows, thr_rows = [], [], [], []
    rng = np.random.default_rng(96)
    for (fs, st), d in preds.items():
        # ансамбль: среднее прогнозов и порогов по 5 запускам
        ens = d.groupby(["tk", "t_ev"]).agg(ret=("ret", "first"), year=("year", "first"), p=("p", "mean"),
                                            thr25=("thr25", "mean"), thr50=("thr50", "mean"), thr75=("thr75", "mean")).reset_index()
        for q in (25, 50, 75):
            take = ens[ens["p"] >= ens[f"thr{q}"]]
            s24 = take[take["year"] >= 2024]
            # случайный отбор того же числа сделок внутри каждого года
            pf_rand = []
            for _ in range(1000):
                parts = [g.sample(n=int((take["year"] == y).sum()), random_state=int(rng.integers(1e9)))
                         for y, g in ens[ens["year"] >= 2024].groupby("year") if (take["year"] == y).sum() > 0]
                r = pd.concat(parts)["ret"]
                pf_rand.append(r[r > 0].sum() / max(-r[r < 0].sum(), 1e-9))
            st24 = stats(s24["ret"])
            pf_rand = np.array(pf_rand)
            single = [stats(d[(d["seed"] == s) & (d["p"] >= d[f"thr{q}"]) & (d["year"] >= 2024)]["ret"]).get("PF", np.nan)
                      for s in SEEDS]
            row = {"признаки": fs, "обучение с": st, "берём верхние, %": 100 - q, **{f"{k} (2024–26)": v for k, v in st24.items()},
                   "PF одиночных: мин–макс": f"{np.nanmin(single):.2f}–{np.nanmax(single):.2f}",
                   "случайный отбор лучше, %": round(float((pf_rand >= st24.get("PF", np.inf)).mean() * 100), 1),
                   "PF случайного (медиана)": round(float(np.median(pf_rand)), 2)}
            rows.append(row)
            if q == 50:
                for y in YEARS:
                    a, t = ens[ens["year"] == y]["ret"], take[take["year"] == y]["ret"]
                    years_rows.append({"признаки": fs, "обучение с": st, "год": y, "все: сделок": len(a),
                                       "все: PF": stats(a).get("PF"), "все: ожид.": stats(a).get("ожидание, %"),
                                       "взято": len(t), "взято: PF": stats(t).get("PF"), "взято: ожид.": stats(t).get("ожидание, %")})
                if fs == "X" and st == "2021":
                    for tk, g in ens[ens["year"] >= 2024].groupby("tk"):
                        tg = take[(take["tk"] == tk) & (take["year"] >= 2024)]["ret"]
                        tk_rows.append({"бумага": tk, "все: сделок": len(g), "все: ожид.": round(g["ret"].mean(), 3),
                                        "взято": len(tg), "взято: ожид.": round(tg.mean(), 3) if len(tg) else np.nan})
                    best_take, best_ens = take, ens
    T = pd.DataFrame(rows)
    Y = pd.DataFrame(years_rows)
    K = pd.DataFrame(tk_rows).sort_values("все: сделок", ascending=False)
    # нагрузка: одновременные сделки (вход → выход того же дня)
    tr96 = pd.concat([pd.read_parquet(ROOT / "data/derived/h96_final" / f"{tk}.parquet") for tk in S.TK])
    tr96 = tr96[(tr96["k"] == 1.0) & (tr96["win"] == 120) & (tr96["stop"] == "нет") & (tr96["exit"] == "середина падения")]
    bt = best_take.merge(tr96[["tk", "t_sig", "t_in", "t_out"]], left_on=["tk", "t_ev"], right_on=["tk", "t_sig"])
    ev = pd.concat([pd.DataFrame({"t": bt["t_in"], "d": 1}), pd.DataFrame({"t": bt["t_out"], "d": -1})]).sort_values(["t", "d"])
    conc = ev["d"].cumsum()
    load = {"сделок в месяц (2024–26)": round(len(bt[bt["year"] >= 2024]) / 35, 1), "максимум одновременно": int(conc.max()),
            "доля времени с > 3 позиций, %": round(float((conc > 3).mean() * 100), 1)}
    # с лимитом 3 позиции: берём по порядку, пропускаем 4-ю и дальше
    bt = bt.sort_values("t_in")
    open_, kept = [], []
    for _, r in bt.iterrows():
        open_ = [o for o in open_ if o > r["t_in"]]
        if len(open_) < 3:
            open_.append(r["t_out"]); kept.append(r)
    lim = pd.DataFrame(kept)
    load["с лимитом 3 позиции (2024–26)"] = stats(lim[lim["year"] >= 2024]["ret"])

    # графики
    SURF, GRID, INK2, C1, C2, C3 = "#fcfcfb", "#e4e3df", "#52514e", "#2a78d6", "#eb6834", "#9a9893"
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.4), facecolor=SURF)
    for a_ in ax:
        a_.set_facecolor(SURF); a_.grid(True, color=GRID, lw=0.6, axis="y"); [a_.spines[q].set_visible(False) for q in ("top", "right")]
    yx = Y[(Y["признаки"] == "X") & (Y["обучение с"] == "2021")]
    xs = np.arange(len(yx))
    ax[0].bar(xs - 0.2, yx["все: ожид."], 0.4, color=C3, label="все сигналы")
    ax[0].bar(xs + 0.2, yx["взято: ожид."], 0.4, color=C1, label="отобранные моделью")
    for i, r in enumerate(yx.itertuples()):
        ax[0].text(i - 0.2, r[6], f"{r[4]}", ha="center", va="bottom", fontsize=8, color=INK2)
        ax[0].text(i + 0.2, r[9], f"{r[7]}", ha="center", va="bottom", fontsize=8, color=C1)
    ax[0].set_xticks(xs, yx["год"]); ax[0].axhline(0, color=INK2, lw=0.8); ax[0].legend(frameon=False)
    ax[0].set_title("По годам: средняя сделка, % (над столбиком — число сделок)", loc="left", fontsize=10)
    b = best_ens[best_ens["year"] >= 2024]
    eq_all = b.sort_values("t_ev")["ret"].cumsum().to_numpy()
    tk_ = best_take[best_take["year"] >= 2024].sort_values("t_ev")
    ax[1].plot(b.sort_values("t_ev")["t_ev"], eq_all, color=C3, lw=1.4, label=f"все сигналы ({len(b)})")
    ax[1].plot(tk_["t_ev"], tk_["ret"].cumsum(), color=C1, lw=1.8, label=f"отобранные моделью ({len(tk_)})")
    ax[1].legend(frameon=False); ax[1].set_title("Накопленный итог на слот, %, 2024 → 07.12.2026", loc="left", fontsize=10)
    fig.suptitle("H96 широкий + фильтр CatBoost (признаки X, обучение с 2021, ансамбль 5 запусков, берём верхние 50%)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(OUT / "filter.png", dpi=125, facecolor=SURF); plt.close(fig)

    def md(df):
        return S.md(df.set_index(df.columns[0]))
    DOC.write_text(f"""# H96 + фильтр моделью: проверки для гипотезы (07.12)

{__doc__.split(chr(10), 1)[1]}

## Варианты фильтра (проверка 2024 → 07.12.2026; ансамбль 5 запусков)

{md(T)}

## По годам (берём верхние 50%)

{md(Y)}

## По бумагам (X, обучение с 2021, верхние 50%, 2024–2026)

{md(K)}

## Нагрузка на счёт

{json.dumps(load, ensure_ascii=False, indent=1)}

![фильтр](h96_ml_filter/filter.png)
""", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps({"variants": rows, "years": years_rows, "load": load},
                                                 ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(T.to_string()); print(Y.to_string()); print(K.to_string()); print(load)


if __name__ == "__main__":
    main()
