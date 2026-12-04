"""H96.3, пункт 1 уточнения автора: входы «покупки после обвала» на часовом графике 2024–2026 по отобранным
инструментам (те, что давали в среднем ≥ 0.3% на сделку за 2024–2026).

Автономный HTML (библиотека графиков внутри файла, как в scripts/h94_html.py и h96_2_html.py): часовые свечи, на них
у каждой сделки — окно падения (полоса), вход ▲, цель «середина падения», уровень стопа 1 ATR и выход ▼; справа
список сделок с признаками разворота на входе (щелчок или ← / → — перейти к сделке), снизу — накопленный итог.

Набор инструментов берётся из data/derived/h96_3/sets.json (его пишет scripts/h96_3_report.py).

    scripts/h96_3_html.py            # → docs/results/h96_3/entries_2024_2026.html
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import h94_html as H94  # noqa: E402  (lwc_js — библиотека графиков в файл, epoch — время МСК как «UTC»)
import h96_3_crash_buy as H  # noqa: E402

DER = H.DER
OUT = ROOT / "docs" / "results" / "h96_3"
YEARS = (2024, 2026)


def all_trades() -> pd.DataFrame:
    """Сделки главного варианта с признаками разворота (их готовит scripts/h96_3_report.py)."""
    f = DER / "main_feats.parquet"
    if f.exists():
        return pd.read_parquet(f)
    parts = [pd.read_parquet(p) for p in sorted(DER.glob("[A-Z]*.parquet"))]
    t = pd.concat(parts, ignore_index=True)
    t = t[(t["stop"] == "нет") & (t["exit"] == "середина падения")]
    return t.assign(tp_delta=float("nan"))


def trades(all_t: pd.DataFrame, tk: str) -> pd.DataFrame:
    t = all_t[(all_t["tk"] == tk) & all_t["year"].between(*YEARS)]
    return t.sort_values("t_in").reset_index(drop=True)


def bars(tk: str) -> pd.DataFrame:
    b = pd.read_parquet(DER / f"bars1h_{tk}.parquet")
    return b[b["time"] >= f"{YEARS[0] - 1}-10-01"].reset_index(drop=True)


def signs(r) -> str:
    """Признаки разворота на входе — коротко, для списка сделок."""
    p = []
    if pd.notna(r.pos_range):
        p.append(f"отход от минимума {r.off_low:.2f}%")
    if pd.notna(r.mkt_pct):
        p.append(f"рынок {r.mkt_pct:+.2f}%")
    if pd.notna(r.lvl_cross):
        p.append(f"пробито уровней {int(r.lvl_cross)}")
    if pd.notna(r.tp_delta):
        p.append(f"лента {r.tp_delta:+.2f}")
    return " · ".join(p)


def pack(tk: str, t: pd.DataFrame) -> dict:
    b = bars(tk)
    hour = [int(H94.epoch(x)) for x in b["time"]]
    rows = []
    for n, r in enumerate(t.itertuples(), 1):
        t0 = pd.Timestamp(r.t_sig) - pd.Timedelta(minutes=H.WIN)
        rows.append({"n": n, "t0": H94.epoch(t0), "sig": H94.epoch(r.t_sig), "tin": H94.epoch(r.t_in),
                     "tout": H94.epoch(r.t_out), "entry": round(float(r.entry), 4), "mid": round(float(r.mid), 4),
                     "stop": round(float(r.entry) - float(r.atr), 4), "out": round(float(r.px_out), 4),
                     "ret": round(float(r.ret), 2), "why": r.why, "move": round(float(r.move_pct), 2),
                     "mins": int(r.mins), "sign": signs(r)})
    return {"candles": [[ti, round(x.open, 4), round(x.high, 4), round(x.low, 4), round(x.close, 4)]
                        for ti, x in zip(hour, b.itertuples())],
            "trades": rows, "last": f"{b['time'].max():%d.%m.%Y}"}


def page(data: dict, eq: list[list], note: str) -> str:
    title = ("H96.3: входы «покупки после обвала» на часовых свечах, 2024–2026 — отобранные инструменты "
             f"({', '.join(data)}) · 1.5 ATR за {H.WIN} мин, без стопа, выход «середина падения»")
    payload = json.dumps({"inst": data, "eq": eq, "win": H.WIN}, ensure_ascii=False, separators=(",", ":"))
    return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>H96.3 — входы после обвала, 2024–2026</title>
<style>
:root {{ --bg:#fff; --ink:#1d2433; --muted:#667085; --line:#e4e7ec; --up:#16a34a; --down:#dc2626; --sel:#eef4ff;
         --band:rgba(235,104,52,.18); --blue:#2a78d6; --orange:#eb6834; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#11151c; --ink:#e6e9ef; --muted:#98a2b3; --line:#2a313c; --sel:#1d2a40; }} }}
* {{ box-sizing:border-box; }}
html,body {{ margin:0; height:100%; background:var(--bg); color:var(--ink); font:14px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }}
header {{ padding:10px 16px 8px; border-bottom:1px solid var(--line); }}
h1 {{ font-size:16.5px; margin:0 0 3px; }}
.sub {{ color:var(--muted); font-size:12.5px; }}
.sub b {{ color:var(--ink); }}
main {{ display:flex; height:calc(100% - 210px); }}
#chart {{ flex:1; min-width:0; position:relative; }}
#eq {{ height:120px; border-top:1px solid var(--line); }}
aside {{ width:420px; border-left:1px solid var(--line); display:flex; flex-direction:column; }}
.nav {{ display:flex; gap:6px; padding:8px; border-bottom:1px solid var(--line); align-items:center; flex-wrap:wrap; }}
.nav button {{ border:1px solid var(--line); background:var(--bg); color:var(--ink); border-radius:6px; padding:4px 10px; cursor:pointer; font-size:13px; }}
.nav button.on {{ background:var(--sel); border-color:var(--blue); font-weight:600; }}
.nav .pos {{ margin-left:auto; color:var(--muted); font-size:12.5px; }}
.list {{ overflow:auto; flex:1; }}
table {{ border-collapse:collapse; width:100%; font-size:12.5px; }}
th {{ position:sticky; top:0; background:var(--bg); text-align:left; color:var(--muted); font-weight:500; padding:5px 6px; border-bottom:1px solid var(--line); }}
td {{ padding:4px 6px; border-bottom:1px solid var(--line); }}
tr.c {{ cursor:pointer; }} tr.c:hover {{ background:var(--sel); }} tr.on {{ background:var(--sel); font-weight:600; }}
.u {{ color:var(--up); }} .d {{ color:var(--down); }} .n {{ color:var(--muted); font-size:11px; }}
.legend {{ position:absolute; left:10px; top:8px; z-index:3; font-size:12px; color:var(--muted);
           background:color-mix(in srgb, var(--bg) 85%, transparent); padding:3px 6px; border-radius:4px; pointer-events:none; }}
.foot {{ padding:6px 16px; color:var(--muted); font-size:12px; border-top:1px solid var(--line); }}
@media (max-width: 820px) {{ main {{ flex-direction:column; height:auto; }} #chart {{ height:58vh; }} aside {{ width:auto; border-left:0; border-top:1px solid var(--line); height:36vh; }} }}
</style></head>
<body>
<header>
  <h1>{title}</h1>
  <div class="sub" id="head"></div>
</header>
<main>
  <div id="chart"><div class="legend" id="legend"></div></div>
  <aside>
    <div class="nav" id="tabs"></div>
    <div class="nav"><button id="prev">← пред.</button><button id="next">след. →</button><button id="all">весь график</button><span class="pos" id="pos"></span></div>
    <div class="list"><table><thead><tr><th>№</th><th>вход, МСК</th><th>падение</th><th>выход</th><th>итог</th></tr></thead><tbody id="rows"></tbody></table></div>
  </aside>
</main>
<div id="eq"></div>
<div class="foot">{note}</div>
<script>{H94.lwc_js().replace("</script", "<\\/script")}</script>
<script>
const D = {payload};
const CTX = 40;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const el = document.getElementById('chart');
const chart = LightweightCharts.createChart(el, {{
  autoSize: true,
  layout: {{ background: {{ color: css('--bg') }}, textColor: css('--muted'), fontSize: 12 }},
  grid: {{ vertLines: {{ color: css('--line') }}, horzLines: {{ color: css('--line') }} }},
  rightPriceScale: {{ borderColor: css('--line') }},
  timeScale: {{ borderColor: css('--line'), timeVisible: true, secondsVisible: false }},
  localization: {{ locale: 'ru-RU' }},
}});
const band = chart.addHistogramSeries({{ priceScaleId: 'band', priceLineVisible: false, lastValueVisible: false }});
chart.priceScale('band').applyOptions({{ scaleMargins: {{ top: 0, bottom: 0 }}, visible: false }});
const cs = chart.addCandlestickSeries({{ upColor: css('--up'), downColor: css('--down'), borderVisible: false,
  wickUpColor: css('--up'), wickDownColor: css('--down'), priceLineVisible: false }});
const eqChart = LightweightCharts.createChart(document.getElementById('eq'), {{
  autoSize: true,
  layout: {{ background: {{ color: css('--bg') }}, textColor: css('--muted'), fontSize: 11 }},
  grid: {{ vertLines: {{ color: css('--line') }}, horzLines: {{ color: css('--line') }} }},
  rightPriceScale: {{ borderColor: css('--line') }},
  timeScale: {{ borderColor: css('--line'), timeVisible: false }},
  localization: {{ locale: 'ru-RU' }},
}});
const eqLine = eqChart.addLineSeries({{ color: css('--blue'), lineWidth: 2, priceLineVisible: false }});
eqLine.setData(D.eq.map(p => ({{ time: p[0], value: p[1] }})));
eqChart.timeScale().fitContent();

const fmt = t => {{ const d = new Date(t * 1000); const p = n => String(n).padStart(2, '0');
  return p(d.getUTCDate()) + '.' + p(d.getUTCMonth() + 1) + '.' + String(d.getUTCFullYear()).slice(2) + ' ' + p(d.getUTCHours()) + ':' + p(d.getUTCMinutes()); }};
const names = Object.keys(D.inst);
let tk = names[0], times = [], cur = -1, lines = [];
const rows = document.getElementById('rows'), legend = document.getElementById('legend');
document.getElementById('tabs').innerHTML = names.map(n =>
  `<button class="tab" data-tk="${{n}}">${{n}} <span class="n">${{D.inst[n].trades.length}} сд.</span></button>`).join('');
const idxOf = t => {{ let lo = 0, hi = times.length - 1; while (lo < hi) {{ const m = (lo + hi + 1) >> 1; if (times[m] <= t) lo = m; else hi = m - 1; }} return lo; }};
function setTk(name) {{
  tk = name; cur = -1;
  const d = D.inst[tk];
  times = d.candles.map(c => c[0]);
  cs.setData(d.candles.map(c => ({{ time: c[0], open: c[1], high: c[2], low: c[3], close: c[4] }})));
  const inBand = new Set();
  d.trades.forEach(t => {{ for (let j = idxOf(t.t0); j <= idxOf(t.tout); j++) inBand.add(times[j]); }});
  band.setData(times.map(t => ({{ time: t, value: inBand.has(t) ? 1 : 0, color: inBand.has(t) ? css('--band') : 'rgba(0,0,0,0)' }})));
  cs.setMarkers(d.trades.flatMap(t => [
    {{ time: times[idxOf(t.tin)], position: 'belowBar', color: css('--blue'), shape: 'arrowUp', text: '№' + t.n + ' вход' }},
    {{ time: times[idxOf(t.tout)], position: 'aboveBar', color: t.ret > 0 ? css('--up') : css('--down'), shape: 'arrowDown',
       text: (t.ret > 0 ? '+' : '') + t.ret.toFixed(2) + '%' }},
  ]).sort((a, b) => a.time - b.time));          // библиотека требует метки по возрастанию времени
  rows.innerHTML = d.trades.map(t => `<tr class="c" data-n="${{t.n}}"><td>${{t.n}}</td><td>${{fmt(t.tin)}}` +
    `<div class="n">${{t.sign}}</div></td>` +
    `<td class="d">${{t.move.toFixed(2)}}%</td><td>${{t.why}} <span class="n">${{t.mins}} мин</span></td>` +
    `<td class="${{t.ret > 0 ? 'u' : 'd'}}">${{t.ret > 0 ? '+' : ''}}${{t.ret.toFixed(2)}}%</td></tr>`).join('');
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('on', b.dataset.tk === tk));
  const wins = d.trades.filter(t => t.ret > 0).length, sum = d.trades.reduce((a, t) => a + t.ret, 0);
  document.getElementById('head').innerHTML = `<b>${{tk}}</b>: сделок <b>${{d.trades.length}}</b>, ` +
    `выигрышных <b>${{wins}}</b>, сумма итогов <b class="${{sum > 0 ? 'u' : 'd'}}">${{sum > 0 ? '+' : ''}}${{sum.toFixed(1)}}%</b> ` +
    `(на один слот) · свечи часовые, данные до ${{d.last}} · полоса — от начала падения до выхода, ` +
    `▲ вход, ▼ выход, пунктиры — цель, уровень стопа 1 ATR и выход. Время МСК.`;
  chart.timeScale().fitContent();
  legend.textContent = '';
  lines.forEach(l => cs.removePriceLine(l)); lines = [];
}}
function show(i) {{
  const d = D.inst[tk];
  if (!d.trades.length) return;
  cur = (i + d.trades.length) % d.trades.length;
  const t = d.trades[cur];
  chart.timeScale().setVisibleLogicalRange({{ from: idxOf(t.t0) - CTX, to: idxOf(t.tout) + 12 }});
  lines.forEach(l => cs.removePriceLine(l));
  lines = [
    cs.createPriceLine({{ price: t.entry, color: css('--blue'), lineWidth: 1, lineStyle: 2, title: 'вход' }}),
    cs.createPriceLine({{ price: t.mid, color: css('--up'), lineWidth: 1, lineStyle: 2, title: 'цель' }}),
    cs.createPriceLine({{ price: t.stop, color: css('--down'), lineWidth: 1, lineStyle: 2, title: 'стоп 1 ATR' }}),
    cs.createPriceLine({{ price: t.out, color: css('--orange'), lineWidth: 1, lineStyle: 3, title: 'выход' }}),
  ];
  document.querySelectorAll('tr.on').forEach(r => r.classList.remove('on'));
  const tr = rows.querySelector(`tr[data-n="${{t.n}}"]`); if (tr) {{ tr.classList.add('on'); tr.scrollIntoView({{ block: 'nearest' }}); }}
  document.getElementById('pos').textContent = (cur + 1) + ' из ' + d.trades.length;
  legend.innerHTML = `№${{t.n}} ${{tk}}: падение ${{t.move.toFixed(2)}}% за ${{D.win}} мин · вход ${{fmt(t.tin)}} по ${{t.entry}} · ` +
    `цель ${{t.mid}} · стоп 1 ATR ${{t.stop}} · выход ${{fmt(t.tout)}} по ${{t.out}} (${{t.why}}, ${{t.mins}} мин) · ` +
    `итог ${{t.ret > 0 ? '+' : ''}}${{t.ret.toFixed(2)}}%<br>признаки на входе: ${{t.sign || '—'}}`;
}}
document.getElementById('tabs').addEventListener('click', e => {{ const b = e.target.closest('.tab'); if (b) setTk(b.dataset.tk); }});
rows.addEventListener('click', e => {{ const tr = e.target.closest('tr.c'); if (tr) show(+tr.dataset.n - 1); }});
document.getElementById('prev').onclick = () => show(cur - 1);
document.getElementById('next').onclick = () => show(cur + 1);
document.getElementById('all').onclick = () => {{ chart.timeScale().fitContent(); legend.textContent = ''; lines.forEach(l => cs.removePriceLine(l)); lines = []; }};
document.addEventListener('keydown', e => {{ if (e.key === 'ArrowRight') show(cur + 1); if (e.key === 'ArrowLeft') show(cur - 1); }});
setTk(names[0]);
</script>
</body></html>
"""


def main() -> int:
    sets = json.loads((DER / "sets.json").read_text(encoding="utf-8"))
    tks = sets["test_pick"]
    all_t = all_trades()
    data, picked = {}, []
    for tk in tks:
        t = trades(all_t, tk)
        if not len(t) or not (DER / f"bars1h_{tk}.parquet").exists():
            continue
        data[tk] = pack(tk, t)
        picked.append(t)
    eq, acc = [], 0.0
    allt = pd.concat(picked, ignore_index=True).sort_values("t_out")
    for r in allt.itertuples():
        acc += float(r.ret)
        t = H94.epoch(pd.Timestamp(r.t_out))
        if eq and eq[-1][0] == t:                    # две сделки вышли в одну минуту — одна точка кривой
            eq[-1][1] = round(acc, 2)
        else:
            eq.append([t, round(acc, 2)])
    tot = float(allt["ret"].sum())
    note = (f"Инструменты отобраны по просьбе автора: средний итог сделки за 2024–2026 не меньше 0.3% "
            f"({len(data)} бумаг). Важно: отбор сделан по тому же периоду, который показан на графике, — такая "
            f"картина всегда красивее, чем будет в жизни; честный отбор и его результат — в docs/results/h96_3.md. "
            f"Вход — падение на 1.5 дневных ATR за {H.WIN} минут (не на открытии сессии), покупка на открытии "
            f"следующей минуты, цель — середина падения, иначе выход на закрытии дня; издержки 0.05% на сторону уже "
            f"в итоге сделки; стоп на графике показан уровнем 1 ATR, но сами сделки считаны без стопа. Снизу — "
            f"накопленный итог всех сделок показанных бумаг на один слот: {len(allt)} сделок за 2024–2026, "
            f"{tot:+.1f}%.")
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "entries_2024_2026.html"
    p.write_text(page(data, eq, note), encoding="utf-8")
    for tk, d in data.items():
        print(f"{tk}: сделок {len(d['trades'])}, свечей {len(d['candles'])}, данные до {d['last']}")
    print(f"{p.relative_to(ROOT)}: {p.stat().st_size / 1e6:.1f} МБ, сделок всего {len(allt)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
