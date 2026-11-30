"""H100.2, часть (а) Тимура: новости MarketTwits на часовых свечах LKOH и SBER за 2025–2026.

Ответы автора на вопросы плана (27.11): популярность — по просмотрам поста; показывать и новости про бумагу, и
общерыночные; топ-20 — за каждое полугодие.

На графике: ● над свечой — в этот час были посты про бумагу (размер — по просмотрам самого популярного); ★ — пост из
топ-20 полугодия про бумагу; ■ под свечой — пост из топ-20 полугодия общерыночных. Галочка «все общерыночные» добавляет
точки под свечами для всех общерыночных постов. Наведение на свечу — внизу тексты всех постов этого часа (про бумагу и
общерыночные) с просмотрами и ходом цены за час и до конца дня. Справа — топ-20 по полугодиям, щелчок — переход.
Посты вне торгов привязаны к первой свече после них. Время МСК.

    python scripts/h100_html.py      # → docs/results/h100/news_lkoh_sber_2025_2026.html
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import h94_html as H94  # noqa: E402

NEWS = ROOT / "data" / "raw" / "news" / "tg_markettwits_full.jsonl"
OUT = ROOT / "docs" / "results" / "h100" / "news_lkoh_sber_2025_2026.html"
SRC = {"LKOH": ROOT / "data" / "raw" / "live" / "LKOH_1m_live.csv",
       "SBER": ROOT / "data" / "raw" / "live" / "SBER_1m_live.csv"}
TK_RE = {"LKOH": re.compile(r"лукойл|lukoil|lkoh"), "SBER": re.compile(r"сбер(?!еж)|sber")}
NAMES = {"LKOH": "ЛУКОЙЛ", "SBER": "Сбербанк"}
MARKET = re.compile(r"ключев\w* ставк|банк росси|\bцб\b|санкц|imoex|индекс мосбирж|нефт|brent|\bрубл|минфин|офз|"
                    r"перегов|мирн\w* план|перемири|пошлин|опек")
START = "2025-01-01"
MSK = pd.Timedelta(hours=3)
TEXT = 300


def candles(tk: str) -> pd.DataFrame:
    parts = []
    for ch in pd.read_csv(SRC[tk], usecols=["open", "high", "low", "close", "begin"], chunksize=200_000,
                          dtype={"open": "float32", "high": "float32", "low": "float32", "close": "float32"}):
        ch = ch[ch["begin"] >= START]
        if len(ch):
            ch["h"] = pd.to_datetime(ch["begin"]).dt.floor("h")
            parts.append(ch.drop(columns="begin"))
    m = pd.concat(parts)
    h = m.groupby("h").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
    return h.reset_index().rename(columns={"h": "time"})


def posts() -> pd.DataFrame:
    rows = []
    with NEWS.open(encoding="utf-8") as f:
        for line in f:
            try:
                p = json.loads(line)
            except ValueError:
                continue
            if p["dt"] < "2024-12-31":
                continue
            txt = (p.get("text") or "").strip()
            low = txt.lower()
            tks = [tk for tk, rx in TK_RE.items() if rx.search(low)]
            mk = bool(MARKET.search(low))
            if not tks and not mk:
                continue
            rows.append((p["id"], p["dt"], int(p.get("views") or 0), txt[:TEXT] + ("…" if len(txt) > TEXT else ""),
                         ",".join(tks), mk))
    d = pd.DataFrame(rows, columns=["id", "dt", "views", "text", "tks", "market"]).drop_duplicates("id")
    d["t"] = pd.to_datetime(d["dt"]) + MSK
    return d[d["t"] >= START].sort_values("t").reset_index(drop=True)


def half(t: pd.Timestamp) -> str:
    return f"{t.year} {'I' if t.month <= 6 else 'II'} пол."


def main() -> int:
    P = posts()
    P["half"] = P["t"].map(half)
    # общерыночных постов ~10 тыс. в год — в файл идёт четверть самых просматриваемых за месяц (и все топ-20 полугодия)
    mk = P[P["market"]].copy()
    mk["q"] = mk.groupby(mk["t"].dt.to_period("M"))["views"].transform(lambda v: v.quantile(.75))
    top_m = set()
    for _, g in mk.groupby("half"):
        top_m |= set(g.nlargest(20, "views")["id"])
    keep_m = mk[(mk["views"] >= mk["q"]) | mk["id"].isin(top_m)]
    txt, inst = {}, {}
    halves = sorted(P["half"].unique())
    for tk in SRC:
        c = candles(tk)
        ct = c["time"].to_numpy()
        mine = P[P["tks"].str.contains(tk)].copy()
        mkt = keep_m[~keep_m["tks"].str.contains(tk)].copy()
        top_s = set()
        for _, g in mine.groupby("half"):
            top_s |= set(g.nlargest(20, "views")["id"])
        rows = []
        for d, kind, top in ((mine, 0, top_s), (mkt, 1, top_m)):
            bar = np.searchsorted(ct, d["t"].dt.floor("h").to_numpy(), side="left")      # вне торгов → следующая свеча
            for r, b in zip(d.itertuples(), bar):
                if b >= len(c):
                    continue
                txt[int(r.id)] = r.text
                rows.append([int(r.id), H94.epoch(r.t), int(b), int(r.views), kind, int(r.id in top),
                             halves.index(r.half)])
        inst[tk] = {"name": NAMES[tk],
                    "candles": [[H94.epoch(x.time), round(float(x.open), 2), round(float(x.high), 2),
                                 round(float(x.low), 2), round(float(x.close), 2)] for x in c.itertuples()],
                    "posts": rows, "last": f"{c['time'].max():%d.%m.%Y}"}
        print(f"{tk}: свечей {len(c)}, постов про бумагу {len(mine)}, общерыночных в файле {len(mkt)} "
              f"(всего общерыночных {len(P[P['market'] & ~P['tks'].str.contains(tk)])})", flush=True)
    data = {"inst": inst, "txt": txt, "halves": halves}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page(data), encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}: {OUT.stat().st_size / 1e6:.1f} МБ")
    return 0


def page(data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>H100.2 — новости MarketTwits на часовых свечах LKOH и SBER, 2025–2026</title>
<style>
:root {{ --bg:#fff; --ink:#1d2433; --muted:#667085; --line:#e4e7ec; --up:#16a34a; --down:#dc2626; --sel:#eef4ff;
         --blue:#2a78d6; --orange:#eb6834; --violet:#7c4dbd; --grey:#98a2b3; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#11151c; --ink:#e6e9ef; --muted:#98a2b3; --line:#2a313c; --sel:#1d2a40; }} }}
* {{ box-sizing:border-box; }}
html,body {{ margin:0; height:100%; background:var(--bg); color:var(--ink); font:14px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }}
header {{ padding:10px 16px 8px; border-bottom:1px solid var(--line); }}
h1 {{ font-size:16.5px; margin:0 0 3px; }}
.sub {{ color:var(--muted); font-size:12.5px; }}
main {{ display:flex; height:calc(100% - 300px); min-height:360px; }}
#chart {{ flex:1; min-width:0; position:relative; }}
aside {{ width:400px; border-left:1px solid var(--line); display:flex; flex-direction:column; }}
.nav {{ display:flex; gap:6px; padding:7px 8px; border-bottom:1px solid var(--line); align-items:center; flex-wrap:wrap; }}
.nav button, .nav select {{ border:1px solid var(--line); background:var(--bg); color:var(--ink); border-radius:6px; padding:4px 9px; cursor:pointer; font-size:13px; }}
.nav button.on {{ background:var(--sel); border-color:var(--blue); font-weight:600; }}
.nav label {{ font-size:12.5px; color:var(--muted); display:flex; gap:4px; align-items:center; }}
.list {{ overflow:auto; flex:1; }}
.it {{ padding:6px 9px; border-bottom:1px solid var(--line); cursor:pointer; font-size:12.5px; }}
.it:hover, .it.on {{ background:var(--sel); }}
.meta {{ color:var(--muted); font-size:11.5px; }}
.u {{ color:var(--up); }} .d {{ color:var(--down); }}
.tag {{ display:inline-block; font-size:10.5px; padding:0 5px; border-radius:8px; margin-right:4px; color:#fff; }}
.tag.s {{ background:var(--blue); }} .tag.m {{ background:var(--violet); }}
#hover {{ height:210px; overflow:auto; border-top:1px solid var(--line); padding:6px 16px; font-size:13px; }}
#hover .p {{ padding:4px 0; border-bottom:1px dashed var(--line); white-space:pre-wrap; }}
.legend {{ position:absolute; left:10px; top:8px; z-index:3; font-size:12px; color:var(--muted);
           background:color-mix(in srgb, var(--bg) 85%, transparent); padding:3px 6px; border-radius:4px; pointer-events:none; }}
@media (max-width: 860px) {{ main {{ flex-direction:column; height:auto; }} #chart {{ height:55vh; }} aside {{ width:auto; border-left:0; border-top:1px solid var(--line); height:40vh; }} }}
</style></head>
<body>
<header>
  <h1>H100.2 — новости MarketTwits на часовых свечах, 2025–2026</h1>
  <div class="sub" id="head"></div>
</header>
<main>
  <div id="chart"><div class="legend" id="legend"></div></div>
  <aside>
    <div class="nav" id="tabs"></div>
    <div class="nav">
      <select id="half"></select>
      <button id="kS" class="on">про бумагу</button><button id="kM">общерыночные</button>
      <label><input type="checkbox" id="allM"> все общерыночные на графике</label>
    </div>
    <div class="list" id="top"></div>
  </aside>
</main>
<div id="hover"><span class="meta">Наведи на свечу — здесь появятся все посты этого часа.</span></div>
<script>{H94.lwc_js().replace("</script", "<\\/script")}</script>
<script>
const RAW = {payload};
const D = {{}};
for (const [tk, d] of Object.entries(RAW.inst)) {{
  const c = d.candles, n = c.length, lastOfDay = new Array(n);
  for (let i = n - 1, end = n - 1; i >= 0; i--) {{
    if (i < n - 1 && Math.floor(c[i][0] / 86400) !== Math.floor(c[i + 1][0] / 86400)) end = i;
    lastOfDay[i] = end;
  }}
  D[tk] = {{ name: d.name, candles: c, last: d.last, posts: d.posts.map(p => ({{
    id: p[0], t: p[1], b: p[2], v: p[3], k: p[4] ? 'm' : 's', top: p[5], h: RAW.halves[p[6]], x: RAW.txt[p[0]],
    m1: (c[p[2]][4] / c[p[2]][1] - 1) * 100, md: (c[lastOfDay[p[2]]][4] / c[p[2]][1] - 1) * 100 }})) }};
}}
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const chart = LightweightCharts.createChart(document.getElementById('chart'), {{
  autoSize: true,
  layout: {{ background: {{ color: css('--bg') }}, textColor: css('--muted'), fontSize: 12 }},
  grid: {{ vertLines: {{ color: css('--line') }}, horzLines: {{ color: css('--line') }} }},
  rightPriceScale: {{ borderColor: css('--line') }},
  timeScale: {{ borderColor: css('--line'), timeVisible: true, secondsVisible: false }},
  localization: {{ locale: 'ru-RU' }},
}});
const cs = chart.addCandlestickSeries({{ upColor: css('--up'), downColor: css('--down'), borderVisible: false,
  wickUpColor: css('--up'), wickDownColor: css('--down'), priceLineVisible: false }});
const fmt = t => {{ const d = new Date(t * 1000); const p = n => String(n).padStart(2, '0');
  return p(d.getUTCDate()) + '.' + p(d.getUTCMonth() + 1) + '.' + String(d.getUTCFullYear()).slice(2) + ' ' + p(d.getUTCHours()) + ':' + p(d.getUTCMinutes()); }};
const esc = s => s.replace(/[&<>]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;'}}[c]));
const kv = v => v >= 1000 ? (v / 1000).toFixed(v >= 10000 ? 0 : 1) + ' тыс.' : String(v);
const sgn = x => (x > 0 ? '+' : '') + x.toFixed(2) + '%';
let tk = Object.keys(D)[0], kind = 's', byBar = new Map(), times = [];
const tabs = document.getElementById('tabs');
tabs.innerHTML = Object.keys(D).map(n => `<button class="tab" data-tk="${{n}}">${{n}}</button>`).join('');
function markers() {{
  const d = D[tk], all = document.getElementById('allM').checked, mk = [];
  const sBars = new Map();
  d.posts.forEach(p => {{ if (p.k === 's') sBars.set(p.b, Math.max(sBars.get(p.b) || 0, p.v)); }});
  const vmax = Math.max(...sBars.values(), 1);
  sBars.forEach((v, b) => mk.push({{ time: times[b], position: 'aboveBar', color: css('--blue'), shape: 'circle',
    size: 0.5 + 1.5 * Math.sqrt(v / vmax) }}));
  d.posts.forEach(p => {{
    if (p.k === 's' && p.top) mk.push({{ time: times[p.b], position: 'aboveBar', color: css('--orange'), shape: 'arrowDown', text: '★' }});
    else if (p.k === 'm' && p.top) mk.push({{ time: times[p.b], position: 'belowBar', color: css('--violet'), shape: 'square', size: 0.8 }});
    else if (p.k === 'm' && all) mk.push({{ time: times[p.b], position: 'belowBar', color: css('--grey'), shape: 'circle', size: 0.3 }});
  }});
  mk.sort((a, b) => a.time - b.time);
  cs.setMarkers(mk);
}}
function topList() {{
  const d = D[tk], h = document.getElementById('half').value;
  const ps = d.posts.filter(p => p.k === kind && p.top && p.h === h).sort((a, b) => b.v - a.v);
  document.getElementById('top').innerHTML = ps.map((p, i) =>
    `<div class="it" data-b="${{p.b}}"><span class="meta">${{i + 1}}. ${{fmt(p.t)}} · ${{kv(p.v)}} просмотров · час ` +
    `<span class="${{p.m1 > 0 ? 'u' : 'd'}}">${{sgn(p.m1)}}</span>, до закрытия дня <span class="${{p.md > 0 ? 'u' : 'd'}}">${{sgn(p.md)}}</span></span>` +
    `<br>${{esc(p.x)}}</div>`).join('') || '<div class="it meta">нет постов</div>';
}}
function setTk(n) {{
  tk = n; const d = D[tk];
  times = d.candles.map(c => c[0]);
  cs.setData(d.candles.map(c => ({{ time: c[0], open: c[1], high: c[2], low: c[3], close: c[4] }})));
  byBar = new Map();
  d.posts.forEach(p => {{ if (!byBar.has(p.b)) byBar.set(p.b, []); byBar.get(p.b).push(p); }});
  const halves = [...new Set(d.posts.map(p => p.h))];
  const sel = document.getElementById('half');
  const keep = sel.value;
  sel.innerHTML = halves.map(h => `<option>${{h}}</option>`).join('');
  if (halves.includes(keep)) sel.value = keep;
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('on', b.dataset.tk === tk));
  const nS = d.posts.filter(p => p.k === 's').length, nM = d.posts.length - nS;
  document.getElementById('head').innerHTML = `<b>${{tk}}</b> (${{d.name}}): часовые свечи с 01.2025 по ${{d.last}}; ` +
    `постов про бумагу <b>${{nS}}</b>, общерыночных <b>${{nM}}</b> (ставка и ЦБ, санкции, нефть, рубль, ОФЗ, переговоры, пошлины; в файле — четверть самых просматриваемых за месяц и все топ-20). ` +
    `● — посты про бумагу в этот час (крупнее — больше просмотров), ★ — топ-20 полугодия про бумагу, ` +
    `■ — топ-20 полугодия общерыночных. Популярность — просмотры поста в канале. Время МСК.`;
  markers(); topList();
  chart.timeScale().fitContent();
}}
chart.subscribeCrosshairMove(param => {{
  if (!param.time) return;
  let lo = 0, hi = times.length - 1;
  while (lo < hi) {{ const m = (lo + hi + 1) >> 1; if (times[m] <= param.time) lo = m; else hi = m - 1; }}
  const ps = (byBar.get(lo) || []).slice().sort((a, b) => (a.k === b.k ? b.v - a.v : (a.k === 's' ? -1 : 1)));
  const c = D[tk].candles[lo];
  document.getElementById('legend').textContent = `${{fmt(c[0])}} · O ${{c[1]}} H ${{c[2]}} L ${{c[3]}} C ${{c[4]}} · постов в этот час: ${{ps.length}}`;
  if (!ps.length) return;
  document.getElementById('hover').innerHTML = `<div class="meta">Свеча ${{fmt(c[0])}}: ход за час ` +
    `<span class="${{ps[0].m1 > 0 ? 'u' : 'd'}}">${{sgn(ps[0].m1)}}</span>, от открытия свечи до закрытия дня ` +
    `<span class="${{ps[0].md > 0 ? 'u' : 'd'}}">${{sgn(ps[0].md)}}</span></div>` +
    ps.map(p => `<div class="p"><span class="tag ${{p.k}}">${{p.k === 's' ? 'про бумагу' : 'рынок'}}</span>` +
      `<span class="meta">${{fmt(p.t)}} · ${{kv(p.v)}} просмотров${{p.top ? ' · ★ топ-20 полугодия' : ''}}</span>\\n${{esc(p.x)}}</div>`).join('');
}});
tabs.addEventListener('click', e => {{ const b = e.target.closest('.tab'); if (b) setTk(b.dataset.tk); }});
document.getElementById('half').onchange = topList;
document.getElementById('kS').onclick = () => {{ kind = 's'; kS.classList.add('on'); kM.classList.remove('on'); topList(); }};
document.getElementById('kM').onclick = () => {{ kind = 'm'; kM.classList.add('on'); kS.classList.remove('on'); topList(); }};
document.getElementById('allM').onchange = markers;
document.getElementById('top').addEventListener('click', e => {{
  const it = e.target.closest('.it[data-b]'); if (!it) return;
  document.querySelectorAll('.it.on').forEach(x => x.classList.remove('on')); it.classList.add('on');
  const b = +it.dataset.b;
  chart.timeScale().setVisibleLogicalRange({{ from: b - 60, to: b + 25 }});
}});
setTk(tk);
</script>
</body></html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
