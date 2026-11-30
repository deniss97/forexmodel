"""H100.2: сделки выбранного на 2021–2023 варианта («обе стороны», см. data/derived/h100/templates/pick.json) на часовых
свечах LKOH и SBER за 2025–2026 — картинка для отчёта (docs/results/h100/t2_trades_lkoh_sber.png)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import h100_html as HT  # noqa: E402
import h100_pick as PK  # noqa: E402


def main() -> int:
    pk = json.loads((PK.DER / "pick.json").read_text(encoding="utf-8"))["picks"][0]
    B = pd.read_parquet(PK.DER / "base_trades.parquet")
    B["hold"] = B["hold"].astype(str)
    a = PK.actual(B, pk)
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5))
    for ax, tk in zip(axes, ("LKOH", "SBER")):
        c = HT.candles(tk)
        t = a[(a["tk"] == tk) & (a["open_dt"] >= "2025-01-01")]
        ax.plot(c["time"], c["close"], color="#666", lw=.6)
        px = c.set_index("time")["close"]
        for r in t.itertuples():
            y = px.asof(r.open_dt.floor("h"))
            ax.scatter(r.open_dt, y, marker="^" if r.side > 0 else "v", s=26,
                       color="#1a9850" if r.profit > 0 else "#d73027", zorder=3)
        ax.set_title(f"{tk}: {len(t)} сделок 2025–2026, сумма {t['profit'].sum():+.1f}%, "
                     f"выигрышных {(t['profit'] > 0).mean():.0%}", fontsize=10)
        ax.grid(alpha=.3)
    fig.suptitle(f"H100.2. Выбранный на 2021–2023 вариант: «{pk['шаблон']}», правило {pk['правило']}, выход "
                 f"{pk['выход']} — ▲ лонг, ▼ шорт; зелёный — в плюс, красный — в минус", fontsize=10)
    fig.tight_layout()
    fig.savefig(PK.OUT / "t2_trades_lkoh_sber.png", dpi=120)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
