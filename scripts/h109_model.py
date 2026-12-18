"""H109, часть 2: модель продолжения резкого движения — вероятность на каждой минуте, что ход пройдёт ещё 0.5 ATR
в ту же сторону раньше, чем откатит на 0.5 ATR (в пределах 60 минут).

Данные — data/derived/h109/mins_*.parquet (строка на минуту движения, признаки по свечам и рынку, метка «продолжилось»),
сделки H96 — data/derived/h109/trades_*.parquet. Надстройка по ленте обезличенных сделок — минутные свёртки
data/derived/h96_3/tape (есть только по дням сделок H96 с 2022 года), поэтому модель «свечи + лента» считается на
подвыборке и об этом прямо сказано в отчёте.

Что считается:
  1. Три модели: логистическая регрессия (база) и CatBoost на признаках по свечам; те же модели на подвыборке с
     лентой — со свечными признаками и со свечными + лентой (видно, что добавляет лента).
  2. Обучение только на прошлом: для каждого проверяемого года модель учится на минутах всех прошлых лет.
  3. Качество: AUC в целом и по годам, калибровка (10 корзин прогноза против факта), доля продолжений как эталон.
  4. Скептики: перемешанные метки (3 повтора) и месячный бутстрап AUC (2000 повторов по месяцам).
  5. В деньгах: прогноз в минуту сигнала как фильтр входа сделки H96 (стоп 4%, выход — закрытие дня) и выход из
     сделки по прогнозу (закрываемся в первую минуту, где модель даёт продолжение выше порога).

    scripts/h109_model.py      → docs/results/h109_model.md (черновик части 2), docs/results/h109/model_*.png, *.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import h96_3_report as R  # noqa: E402

DER = ROOT / "data" / "derived" / "h109"
TAPE = ROOT / "data" / "derived" / "h96_3" / "tape"
OUT = ROOT / "docs" / "results" / "h109"
DOC = ROOT / "docs" / "results" / "h109_model.md"
SURF, INK, INK2, GRID, C1, C2, C3 = R.SURF, R.INK, R.INK2, R.GRID, R.C1, R.C2, R.C3
KEYS = ["tk", "mdir", "t", "t_sig", "year", "month", "hour", "y"]
MIN_TRAIN = 800                       # меньше этого числа обучающих минут год не проверяем
COST = 0.10


# ---------------------------------------------------------------- данные

def load_minutes() -> pd.DataFrame:
    f = sorted(DER.glob("mins_*.parquet"))
    d = pd.concat([pd.read_parquet(p) for p in f], ignore_index=True)
    return d.sort_values("t").reset_index(drop=True)


def load_trades() -> pd.DataFrame:
    f = sorted(DER.glob("trades_*.parquet"))
    t = pd.concat([pd.read_parquet(p) for p in f], ignore_index=True)
    t = t[(t["вариант"] == "H96 + стоп 4%") & (t["плечо"] == 1) & (t["mdir"] == -1)].reset_index(drop=True)
    t["t_out"] = pd.to_datetime(t["t_in"]) + pd.to_timedelta(t["mins"] - 1, unit="m")
    return t


def add_tape(d: pd.DataFrame) -> pd.DataFrame:
    """Признаки по ленте на минуту: перевес покупок за 5 и 15 минут, число и средний размер сделок к обычному за день."""
    files = {p.stem: p for p in sorted(TAPE.glob("*.parquet"))} if TAPE.exists() else {}
    cols = ["лента: перевес покупок 5 мин", "лента: перевес покупок 15 мин", "лента: сделок 5 мин к обычному",
            "лента: средний чек 5 мин к обычному"]
    for c in cols:
        d[c] = np.nan
    if not files:
        return d
    d["day"] = pd.to_datetime(d["t"]).dt.normalize()
    out = []
    for day, g in d.groupby("day"):
        p = files.get(f"{day:%Y-%m-%d}")
        if p is None:
            continue
        w = pd.read_parquet(p)
        w["min"] = pd.to_datetime(w["min"])
        for tk, gg in g.groupby("tk"):
            x = w[w["tk"] == tk]
            if x.empty:
                continue
            x = x.set_index("min").sort_index()
            buy, sell = x["buy"].astype(float), x["sell"].astype(float)
            nn = (x["n_buy"] + x["n_sell"]).astype(float)
            rub = (x["rub_buy"] + x["rub_sell"]).astype(float)
            b5, s5 = buy.rolling(5).sum(), sell.rolling(5).sum()
            b15, s15 = buy.rolling(15).sum(), sell.rolling(15).sum()
            n5 = nn.rolling(5).sum()
            chk5 = rub.rolling(5).sum() / n5.replace(0, np.nan)
            n_day, chk_day = nn.mean(), (rub.sum() / max(nn.sum(), 1))
            fr = pd.DataFrame({
                "лента: перевес покупок 5 мин": ((b5 - s5) / (b5 + s5)).to_numpy(),
                "лента: перевес покупок 15 мин": ((b15 - s15) / (b15 + s15)).to_numpy(),
                "лента: сделок 5 мин к обычному": (n5 / (n_day * 5)).to_numpy() if n_day > 0 else np.nan,
                "лента: средний чек 5 мин к обычному": (chk5 / chk_day).to_numpy() if chk_day > 0 else np.nan,
            }, index=x.index)
            v = fr.reindex(pd.DatetimeIndex(gg["t"]))
            out.append(pd.DataFrame(v.to_numpy(), index=gg.index, columns=cols))
    if out:
        upd = pd.concat(out)
        d.loc[upd.index, cols] = upd.to_numpy()
    return d.drop(columns=["day"])


# ---------------------------------------------------------------- модели

def feature_cols(d: pd.DataFrame, with_tape: bool) -> list[str]:
    cols = [c for c in d.columns if c not in KEYS and d[c].dtype.kind == "f" or c in ("минут от сигнала",)]
    cols = [c for c in d.columns if c not in KEYS and pd.api.types.is_numeric_dtype(d[c])]
    tape = [c for c in cols if c.startswith("лента")]
    return cols if with_tape else [c for c in cols if c not in tape]


def walk_forward(d: pd.DataFrame, cols: list[str], model: str = "lr", seed: int = 0) -> pd.DataFrame:
    """Прогноз на каждый год по модели, обученной только на прошлых годах."""
    years = sorted(d["year"].unique())
    res = []
    for y in years:
        tr, te = d[d["year"] < y], d[d["year"] == y]
        if len(tr) < MIN_TRAIN or len(te) < 60 or tr["y"].nunique() < 2:
            continue
        med = tr[cols].median()
        Xtr = tr[cols].fillna(med).to_numpy(float)
        Xte = te[cols].fillna(med).to_numpy(float)
        Xtr = np.nan_to_num(Xtr, nan=0.0, posinf=0.0, neginf=0.0)
        Xte = np.nan_to_num(Xte, nan=0.0, posinf=0.0, neginf=0.0)
        if model == "lr":
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.3, random_state=seed))
            m.fit(Xtr, tr["y"].to_numpy())
            p = m.predict_proba(Xte)[:, 1]
        else:
            from catboost import CatBoostClassifier
            m = CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, verbose=0, random_seed=seed,
                                   allow_writing_files=False, thread_count=2)
            m.fit(Xtr, tr["y"].to_numpy())
            p = m.predict_proba(Xte)[:, 1]
        res.append(pd.DataFrame({"tk": te["tk"].to_numpy(), "t": te["t"].to_numpy(), "t_sig": te["t_sig"].to_numpy(),
                                 "year": y, "month": te["month"].to_numpy(), "y": te["y"].to_numpy(), "p": p,
                                 "минут от сигнала": te["минут от сигнала"].to_numpy()}))
    return pd.concat(res, ignore_index=True) if res else pd.DataFrame()


def quality(pr: pd.DataFrame) -> dict:
    if pr.empty or pr["y"].nunique() < 2:
        return {}
    auc = roc_auc_score(pr["y"], pr["p"])
    by_year = {int(y): round(float(roc_auc_score(g["y"], g["p"])), 3) for y, g in pr.groupby("year")
               if g["y"].nunique() > 1}
    mon = [float(roc_auc_score(g["y"], g["p"])) for _, g in pr.groupby("month") if g["y"].nunique() > 1 and len(g) >= 30]
    return {"минут": len(pr), "доля продолжений": round(float(pr["y"].mean()), 3), "AUC": round(float(auc), 3),
            "AUC по годам": by_year, "AUC по месяцам (среднее)": round(float(np.mean(mon)), 3) if mon else None,
            "месяцев": len(mon), "Бриер": round(float(((pr["p"] - pr["y"]) ** 2).mean()), 4),
            "_mon": mon}


def month_bootstrap(mon: list[float], reps: int = 2000, seed: int = 3) -> tuple[float, float]:
    if len(mon) < 5:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    a = np.asarray(mon, float)
    s = np.array([a[rng.integers(0, len(a), len(a))].mean() for _ in range(reps)])
    return (round(float(np.quantile(s, 0.05)), 3), round(float(np.quantile(s, 0.95)), 3))


def shuffled_auc(d: pd.DataFrame, cols: list[str], reps: int = 3) -> list[float]:
    out = []
    for s in range(reps):
        rng = np.random.default_rng(100 + s)
        z = d.copy()
        z["y"] = rng.permutation(z["y"].to_numpy())
        pr = walk_forward(z, cols, "lr", seed=s)
        if not pr.empty and pr["y"].nunique() > 1:
            out.append(round(float(roc_auc_score(pr["y"], pr["p"])), 3))
    return out


# ---------------------------------------------------------------- деньги

def money(pr: pd.DataFrame, tr: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """Фильтр входа и выход по прогнозу против обычного выхода H96 (стоп 4%, закрытие дня)."""
    p0 = pr[pr["минут от сигнала"] == 0][["tk", "t_sig", "p", "year"]].rename(columns={"p": "p_sig"})
    t = tr.merge(p0, on=["tk", "t_sig"], how="inner", suffixes=("", "_p"))
    rows = []
    if t.empty:
        return pd.DataFrame()
    base = R.metrics(t)
    rows.append({"вариант": "все сделки H96 (стоп 4%, закрытие дня)", **base})
    for q in (0.5, 0.25):
        # порог — только по прошлым годам (в год проверки заглядывать нельзя)
        keep = []
        for y in sorted(t["year"].unique()):
            past = t[t["year"] < y]["p_sig"]
            if len(past) < 30:
                continue
            thr = float(past.quantile(q))
            cur = t[t["year"] == y]
            keep.append(cur[cur["p_sig"] <= thr])
        sub = pd.concat(keep, ignore_index=True) if keep else pd.DataFrame(columns=t.columns)
        rows.append({"вариант": f"фильтр входа: нижние {int(q * 100)}% вероятности продолжения падения "
                                f"(порог по прошлым годам)", **R.metrics(sub)})
    # выход по прогнозу: закрываемся в первую минуту, где модель даёт продолжение выше порога
    price = d[["tk", "t_sig", "t", "пройдено от начала хода, ATR", "минут от сигнала"]].copy()
    f0 = price[price["минут от сигнала"] == 0][["tk", "t_sig", "пройдено от начала хода, ATR"]].rename(
        columns={"пройдено от начала хода, ATR": "f0"})
    price = price.merge(f0, on=["tk", "t_sig"], how="left")
    pm = pr.merge(price, on=["tk", "t_sig", "t", "минут от сигнала"], how="left")
    pm = pm.merge(t[["tk", "t_sig", "entry", "atr", "mins", "ret", "dir", "year"]], on=["tk", "t_sig"],
                  how="inner", suffixes=("", "_t"))
    # цена закрытия минуты: от цены входа отсчитываем, насколько ход ушёл дальше, чем в минуту сигнала (mdir = −1)
    pm["цена"] = pm["entry"] - (pm["пройдено от начала хода, ATR"] - pm["f0"]) * pm["atr"]
    pm["мин_от_входа"] = pm["минут от сигнала"]
    for thr in (0.6, 0.7):
        hit = pm[(pm["p"] >= thr) & (pm["мин_от_входа"] >= 1)].sort_values("мин_от_входа")
        first = hit.groupby(["tk", "t_sig"]).first().reset_index()
        z = t.merge(first[["tk", "t_sig", "цена", "мин_от_входа"]], on=["tk", "t_sig"], how="left")
        use = z["цена"].notna() & (z["мин_от_входа"] < z["mins"])
        z["ret2"] = np.where(use, z["dir"] * (z["цена"] / z["entry"] - 1) * 100 - COST, z["ret"])
        zz = z.drop(columns="ret").rename(columns={"ret2": "ret"})
        rows.append({"вариант": f"выход по прогнозу (порог {thr}), закрыто досрочно {int(use.sum())} сделок",
                     **R.metrics(zz)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- графики

def chart_model(pr_lr: pd.DataFrame, pr_cb: pd.DataFrame, q_lr: dict, q_cb: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), facecolor=SURF)
    ax = axes[0]
    R.style(ax)
    for pr, q, nm, col in ((pr_lr, q_lr, "регрессия", C3), (pr_cb, q_cb, "CatBoost", C1)):
        if pr.empty:
            continue
        b = pd.qcut(pr["p"].rank(method="first"), 10, labels=False)
        g = pr.groupby(b).agg(p=("p", "mean"), y=("y", "mean"))
        ax.plot(g["p"] * 100, g["y"] * 100, color=col, lw=1.8, marker="o", ms=4, label=f"{nm} (AUC {q.get('AUC')})")
    ax.plot([0, 100], [0, 100], color=C2, lw=1.0, ls="--", label="идеальная калибровка")
    ax.set_xlabel("прогноз: вероятность продолжения, %", color=INK2, fontsize=9)
    ax.set_ylabel("на деле продолжилось, %", color=INK2, fontsize=9)
    ax.set_title("Калибровка: прогноз против факта", fontsize=10, color=INK)
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    R.style(ax)
    for q, nm, col in ((q_lr, "регрессия", C3), (q_cb, "CatBoost", C1)):
        if not q.get("AUC по годам"):
            continue
        ys = sorted(q["AUC по годам"])
        ax.plot(ys, [q["AUC по годам"][y] for y in ys], color=col, lw=1.8, marker="o", ms=4, label=nm)
    ax.axhline(0.5, color=C2, lw=1.2, ls="--", label="случайная (0.5)")
    ax.set_title("AUC по годам: держится ли во времени", fontsize=10, color=INK)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, frameon=False)
    ax = axes[2]
    R.style(ax)
    mon = q_cb.get("_mon") or q_lr.get("_mon") or []
    if mon:
        ax.hist(np.asarray(mon, float), bins=16, color=C1)
        ax.axvline(0.5, color=C2, lw=1.4, ls="--", label="случайная (0.5)")
        ax.axvline(float(np.mean(mon)), color=INK2, lw=1.4, label=f"среднее {np.mean(mon):.3f}")
        ax.legend(fontsize=8, frameon=False)
    ax.set_title("AUC по месяцам (лучшая модель)", fontsize=10, color=INK)
    best = max([q for q in (q_lr, q_cb) if q], key=lambda q: q.get("AUC", 0), default={})
    fig.suptitle("H109, часть 2: модель продолжения резкого движения — обучение только на прошлых годах\n"
                 f"вывод: AUC {best.get('AUC')} при доле продолжений {best.get('доля продолжений')}",
                 fontsize=12.5, color=INK, x=0.01, ha="left", y=1.04)
    p = OUT / "model_quality.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


def chart_case(d: pd.DataFrame, pr: pd.DataFrame) -> Path:
    """Одно резкое движение поминутно: цена и вероятность продолжения поверх неё."""
    m = pr.merge(d[["tk", "t_sig", "t", "пройдено от начала хода, ATR"]], on=["tk", "t_sig", "t"], how="left")
    cand = m.groupby(["tk", "t_sig"]).size().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(11, 4.4), facecolor=SURF)
    R.style(ax)
    if len(cand):
        tk, ts = cand.index[0]
        g = m[(m["tk"] == tk) & (m["t_sig"] == ts)].sort_values("t")
        x = np.arange(len(g))
        ax.plot(x, g["пройдено от начала хода, ATR"].to_numpy(float), color=C1, lw=1.8, label="пройдено от начала хода, ATR")
        ax2 = ax.twinx()
        ax2.plot(x, g["p"].to_numpy(float) * 100, color=C2, lw=1.6, label="вероятность продолжения, %")
        ax2.set_ylim(0, 100)
        ax2.set_ylabel("вероятность продолжения, %", color=C2, fontsize=9)
        ax.set_xlabel("минут от сигнала", color=INK2, fontsize=9)
        ax.set_ylabel("пройдено от начала хода, ATR", color=INK2, fontsize=9)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        fig.suptitle(f"H109, часть 2: пример движения — {tk}, {pd.Timestamp(ts):%d.%m.%Y %H:%M}\n"
                     "синяя — насколько далеко ушла цена, оранжевая — что модель думала о продолжении",
                     fontsize=12.5, color=INK, x=0.01, ha="left", y=1.04)
    p = OUT / "model_case.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- отчёт

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_minutes()
    d = add_tape(d)
    tape_cols = [c for c in d.columns if c.startswith("лента")]
    has_tape = d[tape_cols].notna().all(axis=1)
    print(f"минут размечено {len(d)}, доля продолжений {d['y'].mean():.3f}, с лентой {int(has_tape.sum())}", flush=True)
    cols = feature_cols(d, with_tape=False)
    pr_lr = walk_forward(d, cols, "lr")
    pr_cb = walk_forward(d, cols, "cb")
    q_lr, q_cb = quality(pr_lr), quality(pr_cb)
    lo_lr, hi_lr = month_bootstrap(q_lr.get("_mon", []))
    lo_cb, hi_cb = month_bootstrap(q_cb.get("_mon", []))
    sh = shuffled_auc(d, cols)
    # лента: та же модель на подвыборке, со свечами и со свечами + лентой
    tape_res = {}
    dt = d[has_tape]
    if len(dt) >= 400:
        q_a = quality(walk_forward(dt, cols, "cb"))
        q_b = quality(walk_forward(dt, feature_cols(dt, with_tape=True), "cb"))
        tape_res = {"минут с лентой": len(dt), "дней": int(pd.to_datetime(dt["t"]).dt.normalize().nunique()),
                    "AUC только свечи": q_a.get("AUC"), "AUC свечи + лента": q_b.get("AUC")}
    tr = load_trades()
    best_pr = pr_cb if q_cb.get("AUC", 0) >= q_lr.get("AUC", 0) else pr_lr
    mn = money(best_pr, tr, d)
    p1 = chart_model(pr_lr, pr_cb, q_lr, q_cb)
    p2 = chart_case(d, best_pr)
    if not mn.empty:
        mn.to_csv(OUT / "model_money.csv", index=False)
    pd.DataFrame([{"модель": "регрессия", **{k: v for k, v in q_lr.items() if not k.startswith("_")}},
                  {"модель": "CatBoost", **{k: v for k, v in q_cb.items() if not k.startswith("_")}}]).to_csv(
        OUT / "model_quality.csv", index=False)
    lines = ["# H109, часть 2 (черновик): модель продолжения резкого движения\n",
             f"Размечено минут: {len(d)} по {d['tk'].nunique()} инструментам, "
             f"{pd.to_datetime(d['t']).min():%d.%m.%Y}–{pd.to_datetime(d['t']).max():%d.%m.%Y}. "
             f"Продолжение (ещё 0.5 ATR раньше отката на 0.5 ATR, в пределах часа) случается в "
             f"{d['y'].mean() * 100:.1f}% минут — это эталон, который должна обыграть модель.\n",
             f"**Регрессия:** {q_lr.get('AUC')}, по годам {q_lr.get('AUC по годам')}, "
             f"среднее по месяцам {q_lr.get('AUC по месяцам (среднее)')} (90% интервал месячного бутстрапа "
             f"{lo_lr}–{hi_lr}).\n",
             f"**CatBoost:** {q_cb.get('AUC')}, по годам {q_cb.get('AUC по годам')}, "
             f"среднее по месяцам {q_cb.get('AUC по месяцам (среднее)')} (90% интервал {lo_cb}–{hi_cb}).\n",
             f"**Перемешанные метки:** AUC {sh} — столько даёт та же процедура, когда предсказывать нечего.\n"]
    if tape_res:
        lines.append(f"**Лента (надстройка, подвыборка):** {tape_res}.\n")
    if not mn.empty:
        lines += ["## В деньгах: прогноз как фильтр входа и как выход\n", R.md(mn.round(2)), ""]
    lines.append(f"Графики: `{p1.name}`, `{p2.name}`.\n")
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"готово: {DOC}", flush=True)


if __name__ == "__main__":
    main()
