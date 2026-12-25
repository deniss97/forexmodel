"""H106, контроль выбранного варианта: сдвиг сигнала смеси по времени, месячный бутстрап, модели по отдельности.
Запуск: python scripts/h106_control.py 24|72  → docs/results/h106/control_<H>.json"""
import json, sys
import numpy as np, pandas as pd
import h106_vol_dir as M

H = int(sys.argv[1]); rng = np.random.default_rng(106)
D, _ = M.table(H)
D = D.sort_values(["tk", "i"]).reset_index(drop=True)
tr = ((D["ema24_72"] > 0) & (D["ema72_240"] > 0)).to_numpy()
R = f"ret{H}"
out = {}
pf = lambda r: round(float(r[r > 0].sum() / -r[r < 0].sum()), 2) if (r < 0).any() else np.nan
grp = [g.to_numpy() for g in D.groupby(["tk", "yr"]).indices.values() for g in [pd.Index(g)]]
for vn, vc in (("сильный ход X", "r_vX"), ("сильный ход +фон", "r_vE")):
    base = (D[vc] >= 0.8).to_numpy() & tr
    r, TT = {}, {}
    for nm, m in (("смесь", "r_mix"), ("CatBoost", "r_cbE"), ("CatBoost без фона", "r_cbX"), ("линейная", "r_lrE"), ("нейросеть", "r_mlpE"), ("перемешанные метки", "r_shE")):
        t = M.pick(D, base & (D[m] >= 0.8).to_numpy(), H)
        r[nm] = {p: M.st(t.loc[q, R]) for p, q in (("2021–2023", t["yr"] <= 2023), ("2024–2026", t["yr"] >= 2024))}
        TT[nm] = t
    for cn, cm in (("смесь", "r_mix"), ("линейная", "r_lrE")):
        sig = (D[cm] >= 0.8).to_numpy()
        sh = []
        for _ in range(200):
            s = np.zeros(len(D), bool)
            for g in grp: s[g] = np.roll(sig[g], rng.integers(100, max(101, len(g) - 100)))
            t = M.pick(D, base & s, H); b = t[t["yr"] >= 2024][R]
            sh.append((pf(b), b.mean(), len(b)))
        S = pd.DataFrame(sh, columns=["pf", "mean", "n"])
        b = TT[cn][TT[cn]["yr"] >= 2024]
        mo = b.groupby(b["time"].dt.to_period("M"))[R].agg(["sum", "count"]).to_numpy()
        k = rng.integers(0, len(mo), (5000, len(mo))); bs = mo[k, 0].sum(1) / mo[k, 1].sum(1)
        r["контроль: " + cn] = {"PF": pf(b[R]), "сдвиг: медиана PF": round(S["pf"].median(), 2), "сдвиг: 95 % PF": round(S["pf"].quantile(.95), 2), "сдвиг не хуже, %": round((S["pf"] >= pf(b[R])).mean() * 100, 1),
                         "сделок в сдвиге": int(S["n"].median()), "бутстрап по месяцам, средняя 5–95 %": [round(float(x), 3) for x in np.quantile(bs, [.05, .95])], "доля бутстрапа ≤ 0, %": round(float((bs <= 0).mean() * 100), 1),
                         "по годам, %": {int(y): [len(g), round(float(g[R].sum()), 1), pf(g[R])] for y, g in TT[cn].groupby("yr")},
                         "топ бумаг, %": b.groupby("tk")[R].sum().sort_values(ascending=False).round(1).head(4).to_dict()}
    out[vn] = r
(M.OUT / f"control_{H}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
for v, r in out.items():
    print("==", H, v)
    for k, x in r.items(): print("  ", k, json.dumps(x, ensure_ascii=False, default=float) if "контроль" in k else {p: (v.get("сделок"), v.get("PF"), v.get("итог, %")) for p, v in x.items()})
