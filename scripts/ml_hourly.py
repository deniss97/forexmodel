"""Часовые свечи 19 акций до сегодняшнего дня (минутки с поправкой на дивиденды — та же загрузка, что в H96)
→ data/derived/ml_study/h_<бумага>.parquet. Для исследования «модель на новых данных» (план недели 07.12, п. 3)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import h96_final  # noqa: F401  — подменяет источники SBER/GAZP/LKOH на живые файлы
import h96_2_crash_buy as H2

tk = sys.argv[1]
d = H2.load(tk, volume=True).set_index("time")
h = d.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(subset=["close"])
out = ROOT / "data" / "derived" / "ml_study" / f"h_{tk}.parquet"
h.to_parquet(out)
print(tk, len(h), h.index.min(), h.index.max(), flush=True)
