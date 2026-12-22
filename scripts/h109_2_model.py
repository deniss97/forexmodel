"""H109, итерация 2, пункт 4 Тимура: какие были признаки у модели продолжения, каков баланс классов, когда она включалась.

Модель и данные — ровно из итерации 1 (scripts/h109_model.py, CatBoost, обучение только на прошлых годах), ничего не
подбирается. Важность — насколько падает AUC на проверяемом году, если признак перемешать (а не «важность внутри дерева»).

    scripts/h109_2_model.py      # → docs/results/h109_2/model.md, model.png, features.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import h109_model as M  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from catboost import CatBoostClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

OUT = M.ROOT / "docs" / "results" / "h109_2"
OUT.mkdir(parents=True, exist_ok=True)
d = M.load_minutes()
cols = M.feature_cols(d, False)
rng = np.random.default_rng(9)
imp, prs = {c: [] for c in cols}, []
for y in sorted(d["year"].unique()):
    tr, te = d[d["year"] < y], d[d["year"] == y]
    if len(tr) < M.MIN_TRAIN or len(te) < 60:
        continue
    med = tr[cols].median()

    def mat(q):
        return np.nan_to_num(q[cols].fillna(med).to_numpy(float), nan=0, posinf=0, neginf=0)

    A, T = mat(tr), mat(te)
    m = CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, verbose=0, random_seed=0,
                           allow_writing_files=False, thread_count=2).fit(A, tr["y"].to_numpy())
    p = m.predict_proba(T)[:, 1]
    a0 = roc_auc_score(te["y"], p)
    prs.append(te.assign(p=p))
    for j, c in enumerate(cols):
        ds = []
        for _ in range(3):
            Z = T.copy()
            Z[:, j] = rng.permutation(Z[:, j])
            ds.append(a0 - roc_auc_score(te["y"], m.predict_proba(Z)[:, 1]))
        imp[c].append(np.mean(ds))
P = pd.concat(prs, ignore_index=True)
I = pd.DataFrame({"потеря AUC": {c: np.mean(v) for c, v in imp.items()},
                  "лет с пользой": {c: f"{int(np.sum(np.array(v) > 0))}/{len(v)}" for c, v in imp.items()},
                  "среднее при продолжении": d[d.y == 1][cols].mean(), "среднее при откате": d[d.y == 0][cols].mean()})
I = I.sort_values("потеря AUC", ascending=False)
I.round(4).to_csv(OUT / "features.csv")


def tab(g, name):
    return pd.DataFrame({"минут": g.size(), "продолжений, %": (g["y"].mean() * 100).round(1)}).rename_axis(name)


def md(x):
    head = [str(x.index.name or "")] + list(map(str, x.columns))
    rows = ["| " + " | ".join([str(i)] + [str(v) for v in r]) + " |" for i, r in zip(x.index, x.astype(object).values.tolist())]
    return "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join(rows)


side = tab(d.assign(s=np.where(d.mdir < 0, "падение", "рост")).groupby("s"), "сторона")
bins = pd.cut(P["p"], [0, .3, .4, .5, .6, .7, 1])
cal = pd.DataFrame({"минут": P.groupby(bins, observed=True).size(),
                    "продолжилось на деле, %": (P.groupby(bins, observed=True)["y"].mean() * 100).round(1)}).rename_axis("прогноз")
P["on"] = P["p"] >= 0.6
P["mb"] = pd.cut(P["минут от сигнала"], [-1, 0, 5, 15, 30, 60, 1e4],
                 labels=["минута сигнала", "1–5", "6–15", "16–30", "31–60", "> 60"])
on = P[P["on"]]


def when(key, name):
    return pd.DataFrame({"минут": P.groupby(key, observed=True).size(),
                         "включений, % минут": (P.groupby(key, observed=True)["on"].mean() * 100).round(1),
                         "продолжилось при включении, %": (on.groupby(key, observed=True)["y"].mean() * 100).round(1),
                         "продолжений вообще, %": (P.groupby(key, observed=True)["y"].mean() * 100).round(1)}).rename_axis(name)


wh, hr = when("mb", "минут от сигнала"), when("hour", "час МСК")
(OUT / "model.md").write_text(f"""# H109, итерация 2, п. 4: что было внутри модели продолжения

Минут движения {len(d)}, случаев {d.groupby(['tk', 't_sig']).ngroups}, признаков {len(cols)}. Проверено вне обучения
{len(P)} минут, AUC {roc_auc_score(P.y, P.p):.3f} (0.5 — монетка).

## Баланс классов

Продолжений (класс 1) {d.y.mean() * 100:.1f} %, откатов или «ничего за час» (класс 0) {100 - d.y.mean() * 100:.1f} %.

{md(side)}

{md(tab(d.groupby("year"), "год"))}

{md(tab(d.groupby("tk"), "бумага"))}

## Признаки: польза на годах, которых модель не видела

Сколько AUC теряется, если признак перемешать. Около нуля или минус — признак не помогает.

{md(I.round(4).rename_axis('признак'))}

## Уверенность модели против факта

{md(cal)}

## Когда прогноз включался (≥ 60 %)

Включений {len(on)} минут из {len(P)} ({len(on) / len(P) * 100:.1f} %), движение после них продолжилось в
{on.y.mean() * 100:.1f} % — против {P.y.mean() * 100:.1f} % в среднем.

{md(wh)}

{md(hr)}

![модель](model.png)
""", encoding="utf-8")
R = M.R
fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), facecolor=M.SURF)
for a in ax:
    R.style(a)
t = I["потеря AUC"].head(12)[::-1]
ax[0].barh([c[:38] for c in t.index], t.values * 100, color=M.C1)
ax[0].set_title("Польза признака: потеря AUC без него, п. п.", fontsize=10)
ax[0].tick_params(labelsize=7.5)
v = cal["продолжилось на деле, %"]
ax[1].bar(range(len(cal)), v, color=M.C1)
ax[1].axhline(P.y.mean() * 100, color=M.C2, ls="--", lw=1.2)
ax[1].set_xticks(range(len(cal)), [f"{int(i.left * 100)}–{int(i.right * 100)}%" for i in cal.index])
ax[1].set_title("Прогноз (снизу) и сколько продолжилось на деле, %", fontsize=10)
for i, (n, z) in enumerate(zip(cal["минут"], v)):
    ax[1].text(i, z + .6, f"{z:.0f}%\n{n} мин", ha="center", fontsize=7.5)
ax[1].set_ylim(0, 75)
x = range(len(wh))
ax[2].bar(x, wh["включений, % минут"], color=M.C3, label="включений, % минут")
ax[2].plot(x, wh["продолжилось при включении, %"], color=M.C1, marker="o", label="продолжилось при включении, %")
ax[2].plot(x, wh["продолжений вообще, %"], color=M.C2, ls="--", label="продолжений вообще, %")
ax[2].set_xticks(x, wh.index, fontsize=7.5)
ax[2].legend(frameon=False, fontsize=8)
ax[2].set_title("Когда включалась: минут от сигнала", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "model.png", dpi=120)
print((OUT / "model.md").read_text())
