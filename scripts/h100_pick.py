"""H100.2, часть (б) Дениса: выбор шаблона новостей на 2021–2023 и проверка на 2024–2026 со случайными входами.

Берёт перебор scripts/h100_templates.py (data/derived/h100/templates/base_trades.parquet, variants.csv), досчитывает
сторону «шорт» (в переборе были «обе» и «лонг»), применяет критерий плана:
  выбор 2021–2023 — PF > 1.15, итог без 2 лучших > 0, ≥ 30 сделок; из прошедших берётся лучший по «без 2 лучших»
  отдельно для «обе», «лонг», «шорт»;
  проверка 2024–2026 — PF > 1.1, без 2 лучших > 0 и итог лучше 95% случайных повторов.
Случайный повтор: каждый пост варианта на 2024–2026 переносится на случайный торговый день проверки той же бумаги в тот
же час суток; дальше то же правило (тон поста / ход цены за k минут), тот же выход и стоп, снятие пересечений. 200 раз.

    python scripts/h100_pick.py          # → data/derived/h100/templates/{variants_all.csv,pick.json,random.csv},
                                         #   docs/results/h100/t2_*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import h100_templates as T  # noqa: E402

DER, OUT = T.DER, T.OUT
NREP = 200
RNG = np.random.default_rng(100)
TEST = (T.SEL[1], T.TEST_END)


def variants_all(B: pd.DataFrame) -> pd.DataFrame:
    V = pd.read_csv(DER / "variants.csv")
    if (V["стороны"] == "шорт").any():
        return V
    rows = []
    for tpl in ["любой пост"] + list(T.TEMPLATES):
        sub = B if tpl == "любой пост" else B[B[tpl]]
        sub = sub[sub["side"] < 0]
        for (rule, hold, stop), g in sub.groupby(["rule", "hold", "stop"]):
            v = pd.concat([T.no_overlap(x) for _, x in g.groupby("tk")])
            for half, (a, z) in {"выбор": T.SEL, "проверка": TEST}.items():
                h = v[(v["open_dt"] >= a) & (v["open_dt"] < z)].sort_values("open_dt")
                rows.append({"шаблон": tpl, "правило": rule, "выход": hold, "стоп ATR": stop, "стороны": "шорт",
                             "период": half, **T.metrics(h["profit"].reset_index(drop=True),
                                                         h["open_dt"].reset_index(drop=True))})
    V = pd.concat([V, pd.DataFrame(rows)], ignore_index=True)
    V.to_csv(DER / "variants_all.csv", index=False)
    return V


def wide(V: pd.DataFrame) -> pd.DataFrame:
    k = ["шаблон", "правило", "выход", "стоп ATR", "стороны"]
    a = V[V["период"] == "выбор"].set_index(k)
    b = V[V["период"] == "проверка"].set_index(k)
    W = a.drop(columns="период").join(b.drop(columns="период"), lsuffix=" выб", rsuffix=" пров").reset_index()
    W["прошёл выбор"] = (W["PF выб"] > 1.15) & (W["без 2 лучших % выб"] > 0) & (W["сделок выб"] >= 30)
    W["прошёл проверку"] = (W["PF пров"] > 1.1) & (W["без 2 лучших % пров"] > 0)
    return W


def subset(B: pd.DataFrame, v: dict) -> pd.DataFrame:
    s = B if v["шаблон"] == "любой пост" else B[B[v["шаблон"]]]
    s = s[(s["rule"] == v["правило"]) & (s["hold"] == str(v["выход"])) & (s["stop"] == float(v["стоп ATR"]))]
    if v["стороны"] == "лонг":
        s = s[s["side"] > 0]
    elif v["стороны"] == "шорт":
        s = s[s["side"] < 0]
    return s


def actual(B: pd.DataFrame, v: dict) -> pd.DataFrame:
    s = subset(B, v)
    out = pd.concat([T.no_overlap(x) for _, x in s.groupby("tk")])
    return out.sort_values("open_dt")


def random_entries(px: T.Px, posts: pd.DataFrame, v: dict, nrep: int) -> list[pd.DataFrame]:
    """posts: посты варианта на проверке (t_p0 — первая минута после поста, tone). Возвращает nrep наборов сделок."""
    tm = px.t
    test = np.flatnonzero((tm >= np.datetime64(TEST[0])) & (tm < np.datetime64(TEST[1])))
    hour = (tm[test].astype("datetime64[h]") - tm[test].astype("datetime64[D]")).astype(int)
    buckets = {h: test[hour == h] for h in np.unique(hour)}
    rule, hold, stop = v["правило"], v["выход"], float(v["стоп ATR"])
    hold = hold if hold == "день" else int(hold)
    want = {"обе": 0, "лонг": 1, "шорт": -1}[v["стороны"]]
    p0s = np.searchsorted(tm, posts["t"].to_numpy(), side="right")
    hrs = [int((tm[min(p, len(tm) - 1)].astype("datetime64[h]") - tm[min(p, len(tm) - 1)].astype("datetime64[D]"))
               .astype(int)) for p in p0s]
    reps = []
    for _ in range(nrep):
        rows = []
        for h, tn in zip(hrs, posts["tone"].to_numpy()):
            pool = buckets.get(h)
            if pool is None or not len(pool):
                continue
            p0 = int(pool[RNG.integers(len(pool))])
            if p0 + 6 >= len(tm):
                continue
            if rule == "tone":
                if tn == 0:
                    continue
                e, d = p0 + 1, int(tn)
            else:
                k = int(rule[-1])
                e = p0 + k
                if px.day_of[e] != px.day_of[p0]:
                    continue
                mv = px.c[p0 + k - 1] / px.o[p0] - 1
                if mv == 0:
                    continue
                d = int(np.sign(mv)) * (1 if rule.startswith("react") else -1)
            if px.day_of[e] != px.day_of[p0] or (want and d != want):
                continue
            pr, x = px.trade(e, d, hold, stop)
            rows.append((tm[e], tm[x], pr))
        r = pd.DataFrame(rows, columns=["open_dt", "close_dt", "profit"])
        reps.append(T.no_overlap(r) if len(r) else r)
    return reps


def main() -> int:
    B = pd.read_parquet(DER / "base_trades.parquet")
    B["hold"] = B["hold"].astype(str)
    P = pd.read_parquet(DER / "posts_tagged.parquet")[["id", "tk", "t", "tone"]]
    V = variants_all(B)
    W = wide(V)
    W.to_csv(DER / "variants_wide.csv", index=False)
    n_all, n_sel = len(W), int(W["прошёл выбор"].sum())
    both = W["прошёл выбор"] & W["прошёл проверку"]
    print(f"вариантов {n_all}; прошли выбор {n_sel}; из них прошли и проверку (PF>1.1, без 2 лучших>0) {int(both.sum())}")
    print("по сторонам:", W[W["прошёл выбор"]].groupby("стороны").size().to_dict())

    picks = []
    for side in ("обе", "лонг", "шорт"):
        c = W[W["прошёл выбор"] & (W["стороны"] == side)]
        if not len(c):
            print(f"{side}: ни один вариант не прошёл выбор")
            continue
        picks.append(c.loc[c["без 2 лучших % выб"].idxmax()].to_dict())
    cols = ["шаблон", "правило", "выход", "стоп ATR", "стороны", "сделок выб", "итог % выб", "PF выб",
            "без 2 лучших % выб", "сделок пров", "итог % пров", "PF пров", "без 2 лучших % пров", "годы в плюсе пров"]
    pd.set_option("display.width", 260)
    print(pd.DataFrame(picks)[cols].to_string(index=False))

    # случайные повторы на проверке
    res = {i: [[] for _ in range(NREP)] for i in range(len(picks))}
    for tk in T.TICKER_RE:
        px = None
        for i, v in enumerate(picks):
            s = subset(B, v)
            s = s[(s["tk"] == tk) & (s["open_dt"] >= TEST[0])]
            if not len(s):
                continue
            ids = s["id"].unique()
            posts = P[(P["tk"] == tk) & P["id"].isin(ids)].drop_duplicates("id")
            if px is None:
                px = T.Px(tk)
            for r, d in enumerate(random_entries(px, posts, v, NREP)):
                res[i][r].append(d)
        del px
        print(f"{tk}: случайные повторы готовы", flush=True)

    out, rnd_rows = [], []
    for i, v in enumerate(picks):
        a = actual(B, v)
        at = a[a["open_dt"] >= TEST[0]]
        sums, ex2 = [], []
        for r in range(NREP):
            parts = [x for x in res[i][r] if len(x)]
            x = pd.concat(parts) if parts else pd.DataFrame({"profit": []})
            sums.append(x["profit"].sum())
            ex2.append(x["profit"].sum() - x["profit"].nlargest(2).sum())
            rnd_rows.append({"вариант": i, "повтор": r, "итог %": sums[-1], "без 2 лучших %": ex2[-1], "сделок": len(x)})
        sums = np.array(sums)
        share = float((at["profit"].sum() > sums).mean())
        v = {**v, "доля случайных хуже": share, "случайные: медиана итога": float(np.median(sums)),
             "случайные: 95-й перцентиль": float(np.quantile(sums, .95))}
        v["подтвердилась"] = bool(v["PF пров"] > 1.1 and v["без 2 лучших % пров"] > 0 and share >= .95)
        out.append(v)
        print(f"{v['стороны']}: {v['шаблон']} / {v['правило']} / {v['выход']} / стоп {v['стоп ATR']}: проверка "
              f"{v['итог % пров']:+.1f}% (PF {v['PF пров']:.2f}), лучше {share:.0%} случайных "
              f"(медиана {np.median(sums):+.1f}%, 95-й перц. {np.quantile(sums, .95):+.1f}%) → "
              f"{'ДА' if v['подтвердилась'] else 'нет'}", flush=True)
    pd.DataFrame(rnd_rows).to_csv(DER / "random.csv", index=False)
    summ = {"variants": n_all, "passed_sel": n_sel, "passed_both": int(both.sum()),
            "passed_sel_by_side": W[W["прошёл выбор"]].groupby("стороны").size().to_dict(),
            "picks": [{k: (v[k] if not isinstance(v[k], (np.floating, np.integer, np.bool_)) else v[k].item())
                       for k in v} for v in out]}
    (DER / "pick.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    # ── графики
    OUT.mkdir(parents=True, exist_ok=True)
    # 1) выбор против проверки: есть ли связь
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    w = W[W["сделок выб"] >= 30]
    ax.scatter(w["PF выб"].clip(0, 2.5), w["PF пров"].clip(0, 2.5), s=6, alpha=.35, color="#8a8f98",
               label=f"все варианты с ≥30 сделками ({len(w)})")
    s = W[W["прошёл выбор"]]
    ax.scatter(s["PF выб"].clip(0, 2.5), s["PF пров"].clip(0, 2.5), s=22, color="#d0632b",
               label=f"прошли выбор 2021–2023 ({len(s)})")
    ax.axhline(1.1, color="#2f6fb0", lw=.8, ls="--")
    ax.axvline(1.15, color="#d0632b", lw=.8, ls="--")
    ax.set_xlabel("PF на выборе 2021–2023")
    ax.set_ylabel("PF на проверке 2024–2026")
    ax.set_title(f"H100.2. Шаблоны новостей × правило × выход: {n_sel} прошли выбор, {int(both.sum())} из них — "
                 f"и проверку", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "t2_select_vs_test.png", dpi=130)
    plt.close(fig)

    # 2) капитал выбранных вариантов + коридор случайных на проверке
    R = pd.DataFrame(rnd_rows)
    fig, axes = plt.subplots(1, len(out), figsize=(5.2 * len(out), 4.2), squeeze=False)
    for ax, (i, v) in zip(axes[0], enumerate(out)):
        a = actual(B, v)
        ax.step(a["close_dt"], a["profit"].cumsum(), where="post", color="#d0632b", lw=1.5)
        ax.axvline(TEST[0], color="k", lw=.8, ls="--")
        ax.axhline(0, color="k", lw=.5)
        r = R[R["вариант"] == i]["итог %"]
        base = a[a["open_dt"] < TEST[0]]["profit"].sum()
        ax.errorbar([a["close_dt"].max()], [base + r.median()], yerr=[[r.median() - r.quantile(.05)],
                    [r.quantile(.95) - r.median()]], fmt="o", color="#2f6fb0", capsize=4,
                    label="случайные входы на проверке: медиана и 5–95%")
        ax.set_title(f"{v['стороны']}: «{v['шаблон']}», {v['правило']}, выход {v['выход']}"
                     f"{', стоп 1 ATR' if v['стоп ATR'] else ''}\nпроверка {v['итог % пров']:+.1f}%, "
                     f"PF {v['PF пров']:.2f}, лучше {v['доля случайных хуже']:.0%} случайных", fontsize=9)
        ax.grid(alpha=.3)
        ax.tick_params(axis="x", labelsize=8, rotation=30)
    axes[0][0].set_ylabel("накопленный итог, % (сумма сделок)")
    axes[0][0].legend(fontsize=7, loc="upper left")
    fig.suptitle("H100.2. Лучшие на 2021–2023 варианты; справа от пунктира — проверка 2024–2026", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "t2_equity.png", dpi=130)
    plt.close(fig)

    # 3) по шаблонам: лучший вариант шаблона на выборе и что с ним на проверке
    rows = []
    for tpl, g in W[W["сделок выб"] >= 30].groupby("шаблон"):
        b = g.loc[g["без 2 лучших % выб"].idxmax()]
        rows.append((tpl, b["без 2 лучших % выб"], b["без 2 лучших % пров"], b["сделок выб"], b["сделок пров"]))
    rows.sort(key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(rows))
    ax.barh(y + .2, [r[1] for r in rows], .4, color="#d0632b", label="выбор 2021–2023")
    ax.barh(y - .2, [r[2] for r in rows], .4, color="#2f6fb0", label="проверка 2024–2026")
    ax.set_yticks(y, [f"{r[0]} ({int(r[3])}/{int(r[4])} сд.)" for r in rows], fontsize=8)
    ax.axvline(0, color="k", lw=.6)
    ax.set_xlabel("итог без 2 лучших сделок, % (лучший вариант шаблона по выбору)")
    ax.set_title("H100.2. Лучший вариант каждого шаблона на выборе — и он же на проверке", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "t2_templates.png", dpi=130)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
