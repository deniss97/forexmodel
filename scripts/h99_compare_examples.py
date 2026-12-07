"""H99: 6 отрезков — уровни кода (синие) и уровни автора (оранжевые) на часовых свечах → docs/results/h99/compare_examples.png."""
import json, sys
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[1]
segs = {s["id"]: s for s in json.load(open(R/"docs/results/h99/segments.json"))["segs"]}
t = json.load(open(R/"reports/h99/h99_levels_timur.json"))
pick = ["SBER-201603-2m", "SBER-202302-2m", "GAZP-202604-1m", "LKOH-202211-2m", "NVTK-202509-1m", "TATN-202301-1m"]
fig, axs = plt.subplots(3, 2, figsize=(15, 13), facecolor="#fcfcfb")
for ax, sid in zip(axs.flat, pick):
    s = segs[sid]; tk = s["tk"]
    f = R/"data/derived/hourly"/f"{tk}.parquet"
    d = pd.read_parquet(f, columns=["close", "high", "low"]).sort_index()
    a, b = pd.to_datetime(s["start"], dayfirst=True), pd.to_datetime(s["end"], dayfirst=True) + pd.Timedelta(days=1)
    idx = d.index.tz_localize(None) if d.index.tz is not None else d.index
    d = d[(idx >= a) & (idx < b)].reset_index(drop=True)
    ax.vlines(d.index, d["low"], d["high"], color="#9a9893", lw=0.6); ax.plot(d.index, d["close"], color="#0b0b0b", lw=0.8)
    for i, lv in enumerate(s["levels"]):
        v = t["verdicts"].get(f"{sid}#{i}")
        ax.axhspan(lv["lo"], max(lv["hi"], lv["lo"] + s["atr"] * 0.08), color="#2a78d6", alpha=0.35 if v != "0" else 0.12)
        ax.text(len(d) * 1.005, lv["price"], "код" + (" ✗" if v == "0" else ""), color="#2a78d6", fontsize=8, va="center")
    for j, h in enumerate(t["own"].get(sid, [])):
        ax.axhspan(h["lo"], max(h["hi"], h["lo"] + s["atr"] * 0.08), color="#eb6834", alpha=0.45)
        ax.text(-len(d) * 0.01, h["price"], f"Т{j+1}", color="#eb6834", fontsize=8, va="center", ha="right")
    ax.set_title(f"{sid}: код {len(s['levels'])} ур., Тимур добавил {len(t['own'].get(sid, []))}", fontsize=10, loc="left")
    ax.set_facecolor("#fcfcfb"); ax.set_xticks([])
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.suptitle("H99: Тимур согласен с 92% уровней кода и добавляет свои между ними — по его словам, чаще границы каналов\n"
             "синие — уровни кода (бледные — «не согласен»), оранжевые — уровни Тимура", fontsize=12, x=0.01, ha="left")
fig.tight_layout(); out = R/"docs/results/h99/compare_examples.png"; fig.savefig(out, dpi=110); print(out)
