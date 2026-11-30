"""H100, итерация 2, часть Дениса (28.11): можно ли заработать на новостях MarketTwits — «шаблоны» новостей, выбор на
2021–2023, проверка на 2024–2026, бизнес-метрики как во всех гипотезах.

Новости — полная выгрузка канала (scripts/h100_tg_full.py → data/raw/news/tg_markettwits_full.jsonl, время UTC до
секунды). Пост про бумагу — по названию/тикеру. Шаблон — тип новости по словам (отчётность, дивиденды, байбэк/SPO,
рекомендации, санкции, сделки, прогноз, производство, налоги/регулирование, ставка ЦБ) или «любой пост про бумагу»;
тон — по словам роста/снижения.

Вход: p0 — первая минута, начавшаяся после поста. Правила направления:
  tone      — по тону поста (посты без тона пропускаются), вход на открытии p0+1 (минута на реакцию);
  react<k>  — по ходу цены за первые k минут (open p0 → close p0+k−1), вход на открытии p0+k;
  fade<k>   — против этого хода.
Выход через 15 / 30 / 60 / 120 минут или на закрытии дня (без переноса через ночь), без стопа или стоп 1 часовой ATR
(гэп за стоп — по открытию минуты). Комиссия 0.04% за круг. Посты вне торгов — вход на открытии (не позже 4 суток).
Сделки одного варианта по одной бумаге не пересекаются (пока позиция открыта, новые посты пропускаются).

    python scripts/h100_templates.py run        # таблицы → data/derived/h100/templates/, docs/results/h100/
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NEWS = ROOT / "data" / "raw" / "news" / "tg_markettwits_full.jsonl"
DER = ROOT / "data" / "derived" / "h100" / "templates"
OUT = ROOT / "docs" / "results" / "h100"
RAW = ROOT / "data" / "raw"
SRC = {"SBER": RAW / "live" / "SBER_1m_live.csv", "GAZP": RAW / "live" / "GAZP_1m_live.csv",
       "LKOH": RAW / "live" / "LKOH_1m_live.csv", "ROSN": RAW / "moex" / "ROSN_1m.csv",
       "GMKN": RAW / "moex" / "GMKN_1m.csv", "NVTK": RAW / "moex" / "NVTK_1m.csv", "TATN": RAW / "moex" / "TATN_1m.csv"}
TICKER_RE = {"SBER": r"сбер(?!еж)|sber", "GAZP": r"газпром(?!\s*нефт|банк)|gazp", "LKOH": r"лукойл|lukoil|lkoh",
             "ROSN": r"роснефт|rosn", "GMKN": r"норникел|норильск\w* никел|gmkn", "NVTK": r"новат[эе]к|novatek|nvtk",
             "TATN": r"татнефт|tatn"}
TEMPLATES = {
    "отчётность": r"отч[её]т|мсфо|рсбу|чист\w* прибыл|выручк|ebitda|финрезульт|квартал",
    "дивиденды": r"дивиденд",
    "байбэк / SPO": r"обратн\w* выкуп|байбэк|buyback|\bspo\b|допэмисси|размещени",
    "рекомендации": r"рекомендац|целев\w* цен|таргет|рейтинг|покупать|продавать|overweight|underweight",
    "санкции": r"санкц",
    "сделки": r"сделк|приобрет|поглощ|слияни|покупк\w* дол|продаж\w* дол|актив",
    "прогноз компании": r"прогноз|ожида|guidance|планир|стратеги",
    "производство": r"добыч|производств|экспорт|поставк|переработ",
    "налоги и регулирование": r"налог|ндпи|пошлин|минфин|законопроект|госдум|правительств|минэнерго",
    "ставка ЦБ": r"ключев\w* ставк|банк росси|\bцб\b",
}
POS = r"рост|вырос|растут|повыс|увелич|выше прогноз|выше ожидан|выше консенсус|рекорд|одобр|покупать|апгрейд|улучш|возобнов"
NEG = r"сниж|упал|паден|пониз|сократ|сокращ|ниже прогноз|ниже ожидан|ниже консенсус|убыт|отказ|продавать|штраф|запрет|приостанов|ухудш"
RULES = ["tone", "react1", "react3", "react5", "fade1", "fade3", "fade5"]
HOLDS = [15, 30, 60, 120, "день"]
STOPS = [0.0, 1.0]
COST = 0.04
SEL = (pd.Timestamp("2021-01-01"), pd.Timestamp("2024-01-01"))
TEST_END = pd.Timestamp("2027-01-01")
MSK = pd.Timedelta(hours=3)


# ─────────────────────────────── новости ───────────────────────────────
ANY = re.compile("|".join(f"(?:{r})" for r in TICKER_RE.values()))


def posts() -> tuple[pd.DataFrame, int]:
    """Посты, где упомянута хотя бы одна бумага (поток: весь канал в память не читается)."""
    rows, n = [], 0
    with NEWS.open(encoding="utf-8") as f:
        for line in f:
            try:
                p = json.loads(line)
            except ValueError:
                continue
            n += 1
            low = (p.get("text") or "")[:1500].lower()
            if ANY.search(low):
                rows.append((p["id"], p["dt"], low, p.get("views")))
    d = pd.DataFrame(rows, columns=["id", "dt", "low", "views"]).drop_duplicates("id")
    d["t"] = pd.to_datetime(d["dt"]) + MSK
    return d.sort_values("t").reset_index(drop=True), n


def tag(d: pd.DataFrame) -> pd.DataFrame:
    """Пост × бумага: шаблоны и тон."""
    out = []
    for tk, rx in TICKER_RE.items():
        m = d[d["low"].str.contains(rx, regex=True)].copy()
        m["tk"] = tk
        for name, trx in TEMPLATES.items():
            m[name] = m["low"].str.contains(trx, regex=True)
        m["tone"] = np.sign(m["low"].str.count(POS) - m["low"].str.count(NEG)).astype(int)
        out.append(m)
    return pd.concat(out, ignore_index=True)


# ─────────────────────────────── цены и сделки ───────────────────────────────
class Px:
    def __init__(self, tk: str):
        start = str(SEL[0] - pd.Timedelta(days=30))
        t, o, h, lo, c = [], [], [], [], []
        for ch in pd.read_csv(SRC[tk], usecols=["open", "high", "low", "close", "begin"], chunksize=100_000,
                              dtype={"open": "float32", "high": "float32", "low": "float32", "close": "float32"}):
            ch = ch[ch["begin"] >= start]                       # строки ISO-времени сравниваются как даты
            if len(ch):
                t.append(pd.to_datetime(ch["begin"]).to_numpy())
                for arr, col in ((o, "open"), (h, "high"), (lo, "low"), (c, "close")):
                    arr.append(ch[col].to_numpy())
            del ch
        self.t = np.concatenate(t)
        self.o, self.h, self.l, self.c = (np.concatenate(a) for a in (o, h, lo, c))
        del t, o, h, lo, c
        if not (np.diff(self.t) > np.timedelta64(0)).all():              # обычно ряд уже по времени и без повторов
            k = np.unique(self.t, return_index=True)[1]
            self.t, self.o, self.h, self.l, self.c = (x[k] for x in (self.t, self.o, self.h, self.l, self.c))
        day = self.t.astype("datetime64[D]")
        self.day_end = np.r_[np.flatnonzero(day[1:] != day[:-1]), len(day) - 1]       # последняя минута каждого дня
        self.day_of = np.searchsorted(self.day_end, np.arange(len(day))).astype(np.int32)
        hour = self.t.astype("datetime64[h]")
        hs = np.r_[0, np.flatnonzero(hour[1:] != hour[:-1]) + 1]                      # начала часов
        hh, hl = np.maximum.reduceat(self.h, hs), np.minimum.reduceat(self.l, hs)
        hc = self.c[np.r_[hs[1:] - 1, len(self.c) - 1]]
        prev = np.r_[np.nan, hc[:-1]]
        tr = np.nanmax(np.c_[hh - hl, np.abs(hh - prev), np.abs(hl - prev)], axis=1)
        atr = pd.Series(tr / hc * 100).rolling(14).mean().shift(1).to_numpy()         # прошлые 14 закрытых часов
        self.atr_t, self.atr_v = hour[hs].astype("datetime64[ns]"), atr

    def atr_at(self, i: int) -> float:
        j = np.searchsorted(self.atr_t, self.t[i], side="right") - 1
        return float(self.atr_v[j]) if j >= 0 else np.nan

    def trade(self, e: int, d: int, hold, stop: float) -> tuple[float, int]:
        """Сделка от открытия минуты e в сторону d: (результат %, индекс минуты выхода)."""
        last = self.day_end[self.day_of[e]]
        if hold == "день":
            x = last
        else:
            x = min(last, np.searchsorted(self.t, self.t[e] + np.timedelta64(hold, "m"), side="left") - 1)
            x = max(x, e)
        en = self.o[e]
        if stop > 0:
            a = self.atr_at(e)
            if np.isfinite(a) and a > 0:
                lvl = en * (1 - d * stop * a / 100)
                seg = self.l[e:x + 1] if d > 0 else self.h[e:x + 1]
                hit = np.flatnonzero((seg <= lvl) if d > 0 else (seg >= lvl))
                if len(hit):
                    k = e + hit[0]
                    fill = min(lvl, self.o[k]) if d > 0 else max(lvl, self.o[k])
                    return d * (fill / en - 1) * 100 - COST, k
        return d * (self.c[x] / en - 1) * 100 - COST, x


def base_trades(px: Px, t_post: np.ndarray, tone: np.ndarray) -> pd.DataFrame:
    """Все сделки по всем постам бумаги для всех правил × выходов × стопов (до снятия пересечений)."""
    rows = []
    p0s = np.searchsorted(px.t, t_post, side="right")             # первая минута, начавшаяся строго после поста
    for n, (p0, tn) in enumerate(zip(p0s, tone)):
        if p0 + 6 >= len(px.t) or (px.t[p0] - t_post[n]) > np.timedelta64(4, "D"):
            continue
        for rule in RULES:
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
            if e >= len(px.t) or px.day_of[e] != px.day_of[p0]:
                continue
            for hold in HOLDS:
                for stop in STOPS:
                    pr, x = px.trade(e, d, hold, stop)
                    rows.append((n, rule, str(hold), stop, d, px.t[e], px.t[x], pr))
    return pd.DataFrame(rows, columns=["post", "rule", "hold", "stop", "side", "open_dt", "close_dt", "profit"])


def no_overlap(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("open_dt")
    keep, last = [], np.datetime64("1970-01-01")
    for i, o, c in zip(g.index, g["open_dt"].to_numpy(), g["close_dt"].to_numpy()):
        if o >= last:
            keep.append(i)
            last = c
    return g.loc[keep]


def metrics(p: pd.Series, dt: pd.Series) -> dict:
    if len(p) == 0:
        return {"сделок": 0, "итог %": 0.0, "PF": np.nan, "без 2 лучших %": 0.0, "просадка %": 0.0, "годы в плюсе": "0/0"}
    eq = p.cumsum()
    w, l = p[p > 0].sum(), -p[p < 0].sum()
    yrs = p.groupby(dt.dt.year).sum()
    return {"сделок": len(p), "итог %": round(p.sum(), 2), "PF": round(w / l, 3) if l else np.inf,
            "без 2 лучших %": round(p.sum() - p.nlargest(2).sum(), 2), "просадка %": round(float((eq - eq.cummax()).min()), 2),
            "годы в плюсе": f"{int((yrs > 0).sum())}/{len(yrs)}"}


def run() -> None:
    DER.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    d, n_all = posts()
    print(f"постов в канале {n_all}, про бумаги {len(d)}: {d['t'].min()} … {d['t'].max()}", flush=True)
    tg = tag(d[(d["t"] >= SEL[0]) & (d["t"] < TEST_END)])
    tg.drop(columns=["low"]).to_parquet(DER / "posts_tagged.parquet", index=False)
    print(tg.groupby("tk").size().to_string(), flush=True)
    allt = []
    for tk in TICKER_RE:
        g = tg[tg["tk"] == tk].reset_index(drop=True)
        px = Px(tk)
        b = base_trades(px, g["t"].to_numpy(), g["tone"].to_numpy())
        b["tk"] = tk
        b = b.merge(g[["id"] + list(TEMPLATES)].reset_index().rename(columns={"index": "post"}), on="post")
        allt.append(b)
        print(f"{tk}: постов {len(g)}, сделок до снятия пересечений {len(b)}", flush=True)
        del px
    T = pd.concat(allt, ignore_index=True)
    T.to_parquet(DER / "base_trades.parquet", index=False)
    rows = []
    for tpl in ["любой пост"] + list(TEMPLATES):
        sub = T if tpl == "любой пост" else T[T[tpl]]
        for (rule, hold, stop), g in sub.groupby(["rule", "hold", "stop"]):
            for sides in ("обе", "лонг"):
                gg = g if sides == "обе" else g[g["side"] > 0]
                v = pd.concat([no_overlap(x) for _, x in gg.groupby("tk")]) if len(gg) else gg
                for half, (a, z) in {"выбор": SEL, "проверка": (SEL[1], TEST_END)}.items():
                    h = v[(v["open_dt"] >= a) & (v["open_dt"] < z)].sort_values("open_dt")
                    rows.append({"шаблон": tpl, "правило": rule, "выход": hold, "стоп ATR": stop, "стороны": sides,
                                 "период": half, **metrics(h["profit"].reset_index(drop=True),
                                                         h["open_dt"].reset_index(drop=True))})
    R = pd.DataFrame(rows)
    R.to_csv(DER / "variants.csv", index=False)
    print("вариантов:", len(R) // 2, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        run()
