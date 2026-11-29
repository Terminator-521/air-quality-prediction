import { BANDS, band, bandIndex, POLLUTANTS, LABEL, subIndex, dailyFromHourly } from './naqi.js';

/* ───────── helpers ───────── */
const $ = (s, r = document) => r.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmtDay = new Intl.DateTimeFormat('en-IN', { weekday: 'short', day: 'numeric', month: 'short' });
const fmtLong = new Intl.DateTimeFormat('en-IN', { day: 'numeric', month: 'long', year: 'numeric' });
const fmtShort = new Intl.DateTimeFormat('en-IN', { day: 'numeric', month: 'short' });
const day = (s) => new Date(s + 'T00:00:00');
const isoDay = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
const addDays = (d, n) => { const x = new Date(d); x.setDate(x.getDate() + n); return x; };
const daysBetween = (a, b) => Math.round((b - a) / 864e5);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const getJSON = async (u) => { const r = await fetch(u, { cache: 'no-cache' }); if (!r.ok) throw new Error(`${u}: ${r.status}`); return r.json(); };
const bandVar = ['--good', '--sat', '--mod', '--poor', '--vpoor', '--severe'];
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const PINNED = ['Delhi', 'Mumbai', 'Bengaluru', 'Kolkata', 'Chennai'];

const S = { cities: [], forecast: null, metrics: null, city: null, entry: null, hist: null, live: null, liveErr: null, waiting: false, token: 0, sort: 'worst', year: null, dialIdx: 0, trend: null, score: null };
const charts = {};

/* ───────── theme ───────── */
function initTheme() {
  try { const t = localStorage.getItem('hawa-theme'); if (t) document.documentElement.dataset.theme = t; } catch {}
  $('#theme').addEventListener('click', () => {
    const next = css('color-scheme') === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem('hawa-theme', next); } catch {}
    restyleAll();
  });
}
function restyleAll() {
  const m = document.querySelector('meta[name="theme-color"]'); if (m) m.content = css('--bg');
  if (S.city) { renderOverviewChart(); renderOutlook(); renderDial(); renderTrend(); }
  if (map) setTiles();
  markers.forEach((mk, name) => mk.setIcon(pinIcon(name)));
}

/* ───────── live data from Open-Meteo (browser → API, CORS enabled) ───────── */
const istHourKey = () => new Date().toLocaleString('sv-SE', { timeZone: 'Asia/Kolkata' }).slice(0, 13).replace(' ', 'T') + ':00';

async function fetchLive(c) {
  const p = new URLSearchParams({
    latitude: c.lat.toFixed(4), longitude: c.lon.toFixed(4), hourly: POLLUTANTS.map((x) => x.om).join(','),
    timezone: 'Asia/Kolkata', past_days: '3', forecast_days: '5',
  });
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), 10000);
  try {
    const r = await fetch(`https://air-quality-api.open-meteo.com/v1/air-quality?${p}`, { signal: ctl.signal });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const h = (await r.json()).hourly;
    const key = istHourKey();
    let i = h.time.indexOf(key);
    if (i < 0) i = Math.max(0, h.time.findIndex((t) => t > key) - 1);
    const now = {};
    for (const x of POLLUTANTS) { const v = h[x.om][i]; now[x.key] = v == null ? null : x.key === 'co' ? v / 1000 : v; }
    return { time: h.time[i], now, daily: dailyFromHourly(h), today: key.slice(0, 10) };
  } finally { clearTimeout(timer); }
}

/* ───────── view model: what the overview shows right now ───────── */
const SERIES_NOTE = { calibrated: ' (Open-Meteo readings adjusted to the CPCB scale)', 'open-meteo': ' (Open-Meteo)', 'cpcb-history': ' (CPCB records)' };
const freshEntry = () => S.entry && S.entry.stale_days <= 3;

function view() {
  if (S.waiting) return { kind: 'wait', items: [] };
  const e = S.entry, lv = S.live;
  if (e && (freshEntry() || !lv)) {
    return {
      kind: 'stored', dominant: e.current.dominant, nextDom: e.next_dominant,
      items: [{ date: e.as_of, label: fmtDay.format(day(e.as_of)), aqi: e.current.aqi },
        ...e.forecast.map((f) => ({ date: f.date, label: fmtDay.format(day(f.date)), aqi: f.aqi, lo: f.lo, hi: f.hi }))],
    };
  }
  if (lv) {
    const up = lv.daily.filter((d) => d.date >= lv.today && !Number.isNaN(d.aqi)).slice(0, 6);
    if (up.length) return { kind: 'live', dominant: up[0].dominant, items: up.map((d) => ({ date: d.date, label: fmtDay.format(day(d.date)), aqi: d.aqi })) };
  }
  return { kind: 'none', items: [] };
}

/* ───────── top bar, tabs, notices ───────── */
function renderTop() {
  const c = S.city;
  const parts = (opt) => new Intl.DateTimeFormat('en-US', { timeZone: 'Asia/Kolkata', ...opt }).format(new Date());
  $('#stamp').textContent = `${parts({ weekday: 'long', month: 'long', day: 'numeric' })} · ${parts({ hour: '2-digit', minute: '2-digit', hour12: false })} · ${c.name}`;
  $('#crumb-city').textContent = c.name;
  const names = PINNED.filter((n) => S.cities.some((x) => x.name === n));
  const list = c.tracked && !names.includes(c.name) ? [c.name, ...names] : names;
  $('#city-tabs').innerHTML = (c.tracked ? '' : `<button type="button" aria-pressed="true">${esc(c.name)}</button>`) +
    list.map((n) => `<button type="button" data-city="${esc(n)}" aria-pressed="${c.tracked && n === c.name}">${esc(n)}</button>`).join('');
  const chip = $('#live-chip');
  if (S.live) chip.innerHTML = `<i style="--bc:var(--good)"></i>Live · hour starting ${esc(S.live.time.slice(11))} IST`;
  else if (S.liveErr) chip.innerHTML = '<i style="--bc:var(--vpoor)"></i>Live data unavailable';
  else chip.innerHTML = '<i></i>Fetching live data…';
}

function renderNotice() {
  const v = view(), c = S.city, e = S.entry, n = $('#notice');
  const msgs = [];
  if (v.kind === 'live' && e && e.stale_days > 3) msgs.push(`Hawa's stored forecast for ${esc(c.name)} ends at ${fmtLong.format(day(e.as_of))}, so this view uses the Open-Meteo model until the data pipeline runs again.`);
  if (v.kind === 'live' && !e) msgs.push(`Hawa's trained forecast covers ${S.cities.length} tracked cities. This place shows the Open-Meteo model forecast instead.${nearestHint(c)}`);
  if (v.kind === 'stored' && e.stale_days > 3) msgs.push(`These are the latest stored readings (${e.stale_days} days old). New data arrives when the collection job runs.`);
  if (v.kind === 'none' && S.liveErr) msgs.push('The live data service did not respond. Check your connection and <a href="" id="retry">try again</a>.');
  n.hidden = !msgs.length;
  n.innerHTML = msgs.join(' ');
  wireNearest();
  const r = $('#retry'); if (r) r.onclick = (ev) => { ev.preventDefault(); selectCity(c); };
}
function nearest(c) {
  let best = null;
  for (const t of S.cities) { const d = Math.hypot((t.lat - c.lat) * 111, (t.lon - c.lon) * 111 * Math.cos((c.lat * Math.PI) / 180)); if (!best || d < best.d) best = { t, d }; }
  return best;
}
function nearestHint(c) {
  const n = nearest(c);
  return n ? ` Nearest tracked city: <a href="" data-pick="${esc(n.t.slug)}">${esc(n.t.name)}</a> (${Math.round(n.d)} km).` : '';
}
function wireNearest() {
  document.querySelectorAll('[data-pick]').forEach((a) => a.addEventListener('click', (ev) => { ev.preventDefault(); const t = S.cities.find((x) => x.slug === a.dataset.pick); if (t) selectCity({ ...t, tracked: true }); }));
}

/* ───────── KPI cards ───────── */
function yearStats() {
  if (!S.hist) return null;
  const start = day(S.hist.start), end = addDays(start, S.hist.aqi.length - 1);
  const y = end.getFullYear();
  const counts = new Array(6).fill(0), months = Array.from({ length: 12 }, () => [0, 0]);
  S.hist.aqi.forEach((v, i) => { if (v == null) return; const d = addDays(start, i); if (d.getFullYear() !== y) return; counts[bandIndex(v)]++; months[d.getMonth()][0] += v; months[d.getMonth()][1]++; });
  const total = counts.reduce((a, b) => a + b, 0);
  const worst = months.map(([s, n], i) => (n >= 10 ? { i, v: s / n } : null)).filter(Boolean).sort((a, b) => b.v - a.v)[0];
  return { y, counts, total, worst };
}

function kpiPollutant(v) {
  if (S.live) {
    const rows = POLLUTANTS.map((p) => ({ p, c: S.live.now[p.key], s: subIndex(p.key, S.live.now[p.key]) })).filter((r) => !Number.isNaN(r.s)).sort((a, b) => b.s - a.s);
    if (rows.length) {
      const [t, n2] = rows, bb = band(t.s);
      const fmt = (r) => (r.p.key === 'co' ? r.c.toFixed(2) : r.c < 10 ? r.c.toFixed(1) : Math.round(r.c));
      return `<h3>Main pollutant now</h3><div class="big"><b>${t.p.label}</b></div>
        <p class="sub"><b>${fmt(t)} ${t.p.unit}</b> · ${bb.name} level</p>
        <div class="segbar push" role="img" aria-label="Severity ${bandIndex(t.s) + 1} of 6">${BANDS.map((_, i) => `<i class="${i <= bandIndex(t.s) ? 'on' : ''}"></i>`).join('')}</div>
        <p class="sub">${n2 ? `Then ${n2.p.label} at ${fmt(n2)} ${n2.p.unit}` : ''}</p>`;
    }
  }
  const nd = v.nextDom && Object.entries(v.nextDom).sort((a, b) => b[1] - a[1])[0];
  const key = nd ? nd[0] : v.dominant;
  if (key) {
    const lvl = bandIndex(v.items[0].aqi);
    return `<h3>${nd ? 'Likely main pollutant next day' : 'Main pollutant'}</h3><div class="big"><b>${LABEL[key]}</b></div>
      <p class="sub">${nd ? `<b>${Math.round(nd[1] * 100)}%</b> chance` : 'On the latest reading'}</p>
      <div class="segbar push" role="img" aria-label="Severity ${lvl + 1} of 6">${BANDS.map((_, i) => `<i class="${i <= lvl ? 'on' : ''}"></i>`).join('')}</div>
      <p class="sub">${esc(band(v.items[0].aqi).name)} overall air quality</p>`;
  }
  return '<h3>Main pollutant</h3><div class="big"><b>–</b></div><p class="sub">Not available for this place yet.</p>';
}

function renderKPIs() {
  const box = $('#kpis'), v = view();
  if (!v.items.length) {
    box.innerHTML = v.kind === 'wait' ? '<div class="card skel"></div>'.repeat(4) : '<article class="card kpi"><h3>No data</h3><p class="sub">Nothing to show for this place yet.</p></article>';
    $('#advice').textContent = '';
    return;
  }
  const first = v.items[0], b = band(first.aqi);
  $('#advice').textContent = b.advice;

  // 1 · AQI now with a 14-day sparkline and week-on-week trend
  let spark = [], prev = [];
  if (v.kind === 'stored' && S.hist) {
    const end = daysBetween(day(S.hist.start), day(S.entry.as_of));
    spark = S.hist.aqi.slice(Math.max(0, end - 13), end + 1);
    prev = S.hist.aqi.slice(Math.max(0, end - 7), end).filter((x) => x != null);
  } else if (v.kind === 'live') {
    const all = S.live.daily.filter((d) => !Number.isNaN(d.aqi));
    spark = all.map((d) => d.aqi);
    prev = all.filter((d) => d.date < S.live.today).map((d) => d.aqi);
  }
  const top = Math.max(1, ...spark.map((x) => x ?? 0));
  let trend = '';
  if (prev.length >= 3) {
    const pct = Math.round(((first.aqi - mean(prev)) / mean(prev)) * 100);
    trend = `<p class="trend ${pct > 0 ? 'up' : ''}">${pct > 0 ? '↗' : '↘'} ${Math.abs(pct)}% ${pct > 0 ? 'above' : 'below'} the previous week</p>`;
  } else trend = `<p class="sub">${v.kind === 'live' ? 'Open-Meteo model estimate' : S.entry.series === 'open-meteo' ? 'From Open-Meteo data' : 'From CPCB daily records'}</p>`;
  const k1 = `<h3>${v.kind === 'live' ? 'AQI today' : `Latest AQI · ${esc(fmtShort.format(day(first.date)))}`}</h3>
    <div class="big"><b>${first.aqi}</b><span class="chip band ${b.cls}">${b.name}</span></div>${trend}
    ${spark.length ? `<div class="spark push" role="img" aria-label="Daily AQI, last ${spark.length} days">${spark.map((x) => `<i style="--h:${((x ?? 0) / top) * 100}%"></i>`).join('')}</div>` : ''}`;

  // 2 · the days ahead
  const fc = v.items.slice(1);
  let k2 = '<h3>Next days</h3><p class="sub">No forecast available.</p>';
  if (fc.length) {
    const bad = fc.filter((d) => d.aqi > 200).length;
    const best = fc.reduce((m, d) => (d.aqi < m.aqi ? d : m)), worst = fc.reduce((m, d) => (d.aqi > m.aqi ? d : m));
    k2 = `<h3>Next ${fc.length} days</h3>
      <div class="kpi-row"><div class="big"><b>${Math.round(mean(fc.map((d) => d.aqi)))}</b><span class="unit">avg</span></div>
      <div class="ring" style="--p:${(bad / fc.length) * 100}%" role="img" aria-label="${bad} of ${fc.length} days Poor or worse"><span>${bad}/${fc.length}</span></div></div>
      <p class="sub push"><b>${bad} of ${fc.length}</b> days Poor or worse</p>
      <p class="sub">Best ${esc(best.label)} (${best.aqi}) · worst ${esc(worst.label)} (${worst.aqi})</p>`;
  }

  // 4 · bad-air days this year
  const ys = yearStats();
  const k4 = ys && ys.total
    ? `<h3>Poor or worse days in ${ys.y}</h3><div class="big"><b>${ys.counts.slice(3).reduce((a, c) => a + c, 0)}</b><span class="unit">of ${ys.total}</span></div>
       <ul class="chips push">${[[3, 'Poor'], [4, 'Very poor'], [5, 'Severe']].map(([i, n]) => `<li class="chip ${BANDS[i].cls}"><i></i>${ys.counts[i]} ${n}</li>`).join('')}</ul>
       <p class="sub">${ys.worst ? `Worst month ${new Date(ys.y, ys.worst.i, 1).toLocaleString('en-IN', { month: 'long' })} · avg ${Math.round(ys.worst.v)}` : ''}</p>`
    : `<h3>Poor or worse days</h3><div class="big"><b>–</b></div><p class="sub">${S.city.tracked ? 'Loading history…' : 'History is available for tracked cities.'}</p>`;

  box.innerHTML = [k1, k2, kpiPollutant(v), k4].map((h) => `<article class="card kpi">${h}</article>`).join('');
}

/* ───────── dial ───────── */
function dialSVG(it) {
  const C = 130, R = 92, ang = (f) => 135 + 270 * Math.min(0.999, Math.max(0, f));
  const pt = (deg, r) => [C + r * Math.cos((deg * Math.PI) / 180), C + r * Math.sin((deg * Math.PI) / 180)];
  const arc = (f0, f1, r) => { const [x0, y0] = pt(ang(f0), r), [x1, y1] = pt(ang(f1), r); return `M${x0.toFixed(2)} ${y0.toFixed(2)}A${r} ${r} 0 ${ang(f1) - ang(f0) > 180 ? 1 : 0} 1 ${x1.toFixed(2)} ${y1.toFixed(2)}`; };
  const f = it.aqi / 500, b = band(it.aqi), col = css(bandVar[bandIndex(it.aqi)]);
  let seg = '', lo = 0;
  BANDS.forEach((bd, i) => { seg += `<path d="${arc(lo / 500, bd.max / 500, R)}" stroke="${css(bandVar[i])}" stroke-opacity=".32" stroke-width="13" fill="none"/>`; lo = bd.max; });
  let ticks = '';
  for (let v = 0; v <= 500; v += 25) {
    const major = v % 100 === 0, [x0, y0] = pt(ang(v / 500), 107), [x1, y1] = pt(ang(v / 500), major ? 116 : 112);
    ticks += `<line x1="${x0.toFixed(1)}" y1="${y0.toFixed(1)}" x2="${x1.toFixed(1)}" y2="${y1.toFixed(1)}" stroke="${css('--muted')}" stroke-width="${major ? 2 : 1}" stroke-linecap="round" opacity="${major ? .8 : .45}"/>`;
    if (major && v > 0 && v < 500) { const [tx, ty] = pt(ang(v / 500), 74); ticks += `<text x="${tx.toFixed(1)}" y="${(ty + 3.5).toFixed(1)}" text-anchor="middle" font-size="10" font-weight="600" fill="${css('--muted')}">${v}</text>`; }
  }
  const [kx, ky] = pt(ang(f), R);
  const range = it.lo != null ? `likely ${it.lo}–${it.hi}` : '';
  return `<div class="plate"><svg viewBox="0 0 260 260" role="img" aria-label="AQI ${it.aqi}, ${b.name}${range ? ', ' + range : ''}">
    <circle cx="${C}" cy="${C}" r="66" fill="${css('--bg')}" stroke="${css('--line')}" stroke-width="1" opacity=".6"/>
    ${ticks}${seg}
    ${it.aqi > 0 ? `<path d="${arc(0, f, R)}" stroke="${col}" stroke-width="13" stroke-linecap="round" fill="none"/>` : ''}
    <circle cx="${kx.toFixed(2)}" cy="${ky.toFixed(2)}" r="9.5" fill="${css('--flat')}" stroke="${col}" stroke-width="4.5"/>
    <text x="${C}" y="104" text-anchor="middle" font-size="12" font-weight="700" fill="${css('--muted')}">AQI</text>
    <text x="${C}" y="148" text-anchor="middle" font-size="50" font-weight="800" letter-spacing="-2" fill="${css('--ink')}">${it.aqi}</text>
    <text x="${C}" y="170" text-anchor="middle" font-size="13" font-weight="700" fill="${css('--ink')}">${b.name}</text>
    <text x="${C}" y="187" text-anchor="middle" font-size="10.5" font-weight="500" fill="${css('--muted')}">${range}</text>
  </svg></div>`;
}

function renderDial() {
  const v = view(), box = $('#dial');
  if (!v.items.length) { box.innerHTML = '<div class="skel" style="width:240px;height:240px;border-radius:50%"></div>'; $('#dial-seg').innerHTML = ''; $('#dial-pill').innerHTML = ''; $('#dial-day').textContent = ''; return; }
  const n = v.items.length;
  S.dialIdx = Math.min(S.dialIdx, n - 1);
  const it = v.items[S.dialIdx], b = band(it.aqi);
  box.innerHTML = dialSVG(it);
  $('#dial-pill').className = `pill ${b.cls}`;
  $('#dial-pill').innerHTML = `<i></i>${b.name}`;
  const name = (i) => (i === 0 ? (v.kind === 'live' ? 'Today' : 'Latest') : i === 1 ? 'Next day' : `+${i} days`);
  const picks = [...new Set([0, 1, 3, n - 1].filter((i) => i >= 0 && i < n))];
  $('#dial-seg').innerHTML = picks.map((i) => `<button type="button" data-d="${i}" aria-pressed="${i === S.dialIdx}">${name(i)}</button>`).join('');
  $('#dial-day').innerHTML = `${esc(it.label)}<small>${S.dialIdx === 0 ? (v.kind === 'live' ? 'model estimate' : 'latest reading') : it.lo != null ? `likely ${it.lo}–${it.hi}` : 'model forecast'}</small>`;
  $('#dial-prev').disabled = S.dialIdx === 0; $('#dial-next').disabled = S.dialIdx === n - 1;
  $('#dial-prev').style.opacity = S.dialIdx === 0 ? 0.4 : 1; $('#dial-next').style.opacity = S.dialIdx === n - 1 ? 0.4 : 1;
}
function setupDial() {
  $('#dial-seg').addEventListener('click', (ev) => { const b = ev.target.closest('[data-d]'); if (b) { S.dialIdx = +b.dataset.d; renderDial(); } });
  $('#dial-prev').addEventListener('click', () => { S.dialIdx = Math.max(0, S.dialIdx - 1); renderDial(); });
  $('#dial-next').addEventListener('click', () => { S.dialIdx += 1; renderDial(); });
}

/* ───────── charts ───────── */
const nowLine = {
  id: 'nowLine',
  afterDatasetsDraw(chart, _a, opts) {
    if (opts.index == null) return;
    const { ctx, chartArea: a, scales: { x } } = chart;
    const px = x.getPixelForValue(opts.index);
    ctx.save();
    ctx.strokeStyle = css('--accent'); ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(px, a.top); ctx.lineTo(px, a.bottom); ctx.stroke();
    ctx.fillStyle = css('--accent'); ctx.font = `700 11px ${getComputedStyle(document.body).fontFamily}`; ctx.textAlign = 'right';
    ctx.fillText(opts.label || 'now', px - 6, a.top + 12);
    ctx.restore();
  },
};
function lineChart(id, labels, datasets, pluginOpts = {}) {
  charts[id]?.destroy();
  Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
  Chart.defaults.font.weight = 600;
  Chart.defaults.color = css('--muted');
  charts[id] = new Chart($('#' + id), {
    type: 'line', plugins: [nowLine],
    data: { labels, datasets },
    options: {
      responsive: true, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
      scales: {
        y: { beginAtZero: true, grid: { color: css('--line') }, border: { display: false }, ticks: { maxTicksLimit: 6 } },
        x: { grid: { display: false }, border: { display: false }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 9 } },
      },
      plugins: {
        legend: { display: false },
        tooltip: { filter: (i) => !i.dataset.label.startsWith('_'), backgroundColor: css('--flat'), titleColor: css('--ink'), bodyColor: css('--ink'), borderColor: css('--line'), borderWidth: 1, cornerRadius: 12, padding: 10, boxPadding: 4 },
        nowLine: pluginOpts,
      },
    },
  });
}
const areaFill = (c0, c1) => (ctx) => {
  const a = ctx.chart.chartArea; if (!a) return c1;
  const g = ctx.chart.ctx.createLinearGradient(0, a.top, 0, a.bottom); g.addColorStop(0, c0); g.addColorStop(1, c1); return g;
};
const alpha = (hex, a) => { const n = parseInt(hex.slice(1), 16); return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`; };

function renderOverviewChart() {
  const v = view(), accent = css('--accent'), blue = css('--blue');
  const card = $('#ovchart').closest('.chart-card');
  if (!v.items.length) { charts.ovchart?.destroy(); $('#chart-key').innerHTML = ''; $('#chart-chips').innerHTML = ''; return; }
  let labels, actual, lo, hi, fc, nowIdx, key, chips;
  if (v.kind === 'stored') {
    const e = S.entry, asOf = day(e.as_of), N = 45;
    const dates = Array.from({ length: N + 7 }, (_, i) => addDays(asOf, i - N + 1));
    actual = dates.map((d) => {
      if (!S.hist) return d.getTime() === asOf.getTime() ? e.current.aqi : null;
      const i = daysBetween(day(S.hist.start), d);
      return d <= asOf && i >= 0 ? S.hist.aqi[i] ?? null : null;
    });
    const m = new Map(e.forecast.map((f) => [f.date, f]));
    const pick = (k) => dates.map((d) => { const f = m.get(isoDay(d)); return f ? f[k] : d.getTime() === asOf.getTime() ? e.current.aqi : null; });
    labels = dates.map((d) => fmtShort.format(d)); lo = pick('lo'); hi = pick('hi'); fc = pick('aqi'); nowIdx = N - 1;
    key = [['Recorded', accent], ['Forecast', blue], ['Likely range', alpha(blue, 0.35)]];
    const rec = actual.map((x, i) => ({ x, i })).filter((o) => o.x != null);
    const peak = rec.length ? rec.reduce((a, b) => (b.x > a.x ? b : a)) : null;
    chips = [peak ? [`Peak ${peak.x} on ${labels[peak.i]}`, accent] : null, [`Forecast average ${Math.round(mean(e.forecast.map((f) => f.aqi)))}`, blue],
      e.burning?.elevated ? [`Burning signal elevated (${e.burning.index}× normal PM2.5 per CO)`, css('--accent')] : null,
      e.next_dominant ? [`Next day: ${LABEL[Object.entries(e.next_dominant).sort((a, b) => b[1] - a[1])[0][0]]} likely main pollutant`, css('--muted')] : null];
  } else {
    const all = S.live.daily.filter((d) => !Number.isNaN(d.aqi));
    labels = all.map((d) => fmtShort.format(day(d.date)));
    nowIdx = Math.max(0, all.findIndex((d) => d.date === S.live.today));
    actual = all.map((d, i) => (i <= nowIdx ? d.aqi : null));
    fc = all.map((d, i) => (i >= nowIdx ? d.aqi : null)); lo = hi = all.map(() => null);
    key = [['Model estimate', accent], ['Model forecast', blue]];
    const pk = all.reduce((a, b) => (b.aqi > a.aqi ? b : a));
    chips = [[`Peak ${pk.aqi} on ${fmtShort.format(day(pk.date))}`, accent], [`Average next days ${Math.round(mean(all.slice(nowIdx).map((d) => d.aqi)))}`, blue]];
  }
  $('#chart-key').innerHTML = key.map(([t, c]) => `<li style="--k:${c}">${t}</li>`).join('');
  $('#chart-chips').innerHTML = chips.filter(Boolean).map(([t, c]) => `<li style="--k:${c}">${esc(t)}</li>`).join('');
  $('#h-chart').textContent = v.kind === 'stored' ? 'AQI · last 45 days and next 7' : 'AQI · last days and next 5';
  lineChart('ovchart', labels, [
    { label: 'Recorded', data: actual, borderColor: accent, backgroundColor: areaFill(alpha(accent, 0.7), alpha(accent, 0.03)), fill: 'origin', borderWidth: 2.5, pointRadius: 0, pointHoverRadius: 4, tension: 0.3 },
    { label: '_lo', data: lo, borderWidth: 0, pointRadius: 0, fill: false },
    { label: 'Likely range', data: hi, borderWidth: 0, pointRadius: 0, fill: '-1', backgroundColor: alpha(blue, 0.28) },
    { label: 'Forecast', data: fc, borderColor: blue, backgroundColor: blue, borderWidth: 2.5, borderDash: [6, 4], pointRadius: 3, pointBackgroundColor: blue, tension: 0.3 },
  ], { index: nowIdx, label: v.kind === 'stored' ? 'latest' : 'now' });
}

function renderOutlook() {
  const note = $('#outlook-note'), card = $('#outlook').closest('.chart-card');
  const lv = S.live;
  if (!lv) { card.hidden = true; return; }
  card.hidden = false;
  const daily = lv.daily.filter((d) => !Number.isNaN(d.aqi));
  const labels = daily.map((d) => d.date);
  const accent = css('--accent'), blue = css('--blue');
  const sets = [{ label: 'Open-Meteo model (CAMS)', data: daily.map((d) => d.aqi), borderColor: css('--muted'), borderDash: [6, 4], borderWidth: 2.5, pointRadius: 3, tension: 0.25 }];
  if (freshEntry()) {
    const m = new Map(S.entry.forecast.map((f) => [f.date, f]));
    sets.push({ label: '_lo', data: labels.map((l) => m.get(l)?.lo ?? null), borderWidth: 0, pointRadius: 0, fill: false });
    sets.push({ label: 'Likely range', data: labels.map((l) => m.get(l)?.hi ?? null), borderWidth: 0, pointRadius: 0, fill: '-1', backgroundColor: alpha(blue, 0.25) });
    sets.push({ label: 'Hawa forecast', data: labels.map((l) => m.get(l)?.aqi ?? null), borderColor: accent, backgroundColor: accent, borderWidth: 2.5, pointRadius: 4, tension: 0.25 });
    note.textContent = 'Both lines are daily AQI on the India scale. Where they disagree, the shaded range shows how unsure Hawa is.';
  } else note.textContent = S.entry ? "Hawa's own forecast for this city appears here once fresh data has been collected." : "Hawa's own forecast covers tracked cities only.";
  lineChart('outlook', labels.map((d) => fmtShort.format(day(d))), sets);
}

/* ───────── live tiles ───────── */
function renderLive() {
  const tiles = $('#tiles'), lv = S.live;
  if (!lv) {
    tiles.innerHTML = `<p class="meta">${S.liveErr ? 'Live readings are not available right now.' : ''}</p>`;
    $('#live-meta').innerHTML = S.liveErr ? '<a href="" id="retry2">Try again</a>' : '';
    const r = $('#retry2'); if (r) r.onclick = (ev) => { ev.preventDefault(); selectCity(S.city); };
    return;
  }
  const subs = POLLUTANTS.map((p) => subIndex(p.key, lv.now[p.key]));
  const maxI = subs.reduce((m, x, i) => (!Number.isNaN(x) && x > (subs[m] ?? -1) ? i : m), 0);
  tiles.innerHTML = POLLUTANTS.map((p, i) => {
    const val = lv.now[p.key], s = subs[i], b = Number.isNaN(s) ? null : band(s);
    const txt = val == null ? '–' : p.key === 'co' ? val.toFixed(2) : val < 10 ? val.toFixed(1) : Math.round(val);
    return `<div class="tile ${i === maxI && b ? 'is-dom' : ''} ${b ? b.cls : 'b-none'}">
      <div class="nm">${p.label}<small>${i === maxI && b ? 'Highest now' : ''}</small></div>
      <div class="num">${txt}<small>${p.unit}</small></div>
      <div class="meter" aria-hidden="true"><i style="--w:${Math.max(3, (s / 500) * 100 || 0)}%"></i></div>
      <div class="cat">${b ? b.name : 'No reading'}</div>
      <div class="hint">${p.hint}</div></div>`;
  }).join('');
  $('#live-meta').textContent = `${S.city.name} · hour starting ${lv.time.slice(11)} IST · Open-Meteo (CAMS model)`;
}

/* ───────── seven-day forecast ───────── */
function renderForecast() {
  const e = S.entry, strip = $('#fc-strip'), tbl = $('#fctable').closest('.card'), dc = $('#dom-card');
  if (!e) {
    strip.innerHTML = ''; tbl.hidden = true; dc.hidden = true;
    $('#fc-meta').innerHTML = `No trained forecast for ${esc(S.city.name)}.${nearestHint(S.city)}`;
    wireNearest();
    return;
  }
  tbl.hidden = false;
  renderWhy(e);
  $('#fc-meta').textContent = `Issued from data through ${fmtLong.format(day(e.as_of))}${SERIES_NOTE[e.series] || ''}. The range covers about 80% of past outcomes.`;
  strip.innerHTML = e.forecast.map((f) => { const b = band(f.aqi); return `<li><span class="d">${esc(fmtDay.format(day(f.date)))}</span><span class="v">${f.aqi}</span><span class="r">likely ${f.lo}–${f.hi}</span><span class="chip band ${b.cls}">${b.name}</span></li>`; }).join('');
  const pol = e.pollutants;
  const head = `<thead><tr><th>Day</th><th>AQI</th><th>Likely range</th><th>Category</th>${pol ? POLLUTANTS.map((p) => `<th>${p.label} <small>${p.unit}</small></th>`).join('') : ''}</tr></thead>`;
  const rows = e.forecast.map((f, i) => {
    const b = band(f.aqi);
    return `<tr><td>${fmtDay.format(day(f.date))}</td><td><b>${f.aqi}</b></td><td>${f.lo}–${f.hi}</td><td><span class="chip band ${b.cls}">${b.name}</span></td>${pol ? POLLUTANTS.map((p) => `<td>${pol[p.key] ? pol[p.key][i] : '–'}</td>`).join('') : ''}</tr>`;
  }).join('');
  $('#fctable').innerHTML = `${head}<tbody>${rows}</tbody>`;
  if (e.next_dominant) {
    dc.hidden = false;
    dc.innerHTML = `<h3>Likely main pollutant the next day</h3>` + Object.entries(e.next_dominant).sort((a, b) => b[1] - a[1]).map(([k, val]) => `<div class="dom-row"><span>${LABEL[k]}</span><span class="track"><i style="--w:${val * 100}%"></i></span><span>${Math.round(val * 100)}%</span></div>`).join('');
  } else dc.hidden = true;
}

function renderWhy(e) {
  const w = $('#why-card');
  if (!e.drivers?.length) { w.hidden = true; return; }
  w.hidden = false;
  const mx = Math.max(...e.drivers.map((d) => Math.abs(d.effect)), 1);
  w.innerHTML = `<h3>Why tomorrow looks like this</h3><p class="small">How many AQI points each input adds (right) or removes (left) compared with a typical day.</p>` +
    e.drivers.map((d) => `<div class="why-row ${d.effect < 0 ? 'neg' : ''}"><span>${esc(d.label)}</span><span>${d.effect > 0 ? '+' : '−'}${Math.abs(d.effect)}</span><span class="bar"><i style="--w:${(Math.abs(d.effect) / mx) * 50}%"></i></span></div>`).join('');
}

/* ───────── map + ranking ───────── */
let map = null, tileLayer = null;
const markers = new Map();
const entryOf = (name) => S.forecast?.cities?.[name];
function pinIcon(name) {
  const e = entryOf(name), val = e ? e.current.aqi : null, sel = S.city && S.city.name === name, size = sel ? 36 : 28;
  const b = val == null ? { cls: 'b-none' } : band(val);
  return L.divIcon({ className: '', iconSize: [size, size], html: `<div class="pin ${b.cls}" style="width:${size}px;height:${size}px;${sel ? 'border-color:var(--accent);border-width:3px' : ''}">${val ?? ''}</div>` });
}
function setTiles() {
  const dark = css('color-scheme') === 'dark';
  tileLayer?.remove();
  const style = dark ? 'Canvas/World_Dark_Gray_Base' : 'Canvas/World_Light_Gray_Base';
  tileLayer = L.tileLayer(`https://server.arcgisonline.com/ArcGIS/rest/services/${style}/MapServer/tile/{z}/{y}/{x}`, { maxZoom: 10, attribution: 'Tiles © Esri, HERE, Garmin, © OpenStreetMap contributors' }).addTo(map);
}
function drawMap() {
  if (!S.forecast) { $('#mapbox').innerHTML = '<p class="meta" style="padding:1.25rem">Forecast data is not available.</p>'; return; }
  map = L.map('mapbox', { zoomControl: true, scrollWheelZoom: false, attributionControl: false }).fitBounds([[7.5, 69], [34, 90]]);
  setTiles();
  for (const c of S.cities) {
    if (!entryOf(c.name)) continue;
    const m = L.marker([c.lat, c.lon], { icon: pinIcon(c.name), keyboard: true, title: `${c.name}: AQI ${entryOf(c.name).current.aqi}` }).addTo(map);
    m.on('click', () => selectCity({ ...c, tracked: true }));
    markers.set(c.name, m);
  }
}
const refreshMapSelection = () => markers.forEach((m, name) => m.setIcon(pinIcon(name)));

function renderRanking() {
  const list = S.cities.filter((c) => entryOf(c.name)).map((c) => ({ c, e: entryOf(c.name) }));
  list.sort((a, b) => (S.sort === 'worst' ? b.e.current.aqi - a.e.current.aqi : a.e.current.aqi - b.e.current.aqi));
  const newest = list.reduce((m, x) => (x.e.as_of > m ? x.e.as_of : m), '');
  $('#map-meta').textContent = list.length ? `Latest stored reading per city; newest is ${fmtLong.format(day(newest))}.` : '';
  $('#rank').innerHTML = list.map(({ c, e }, i) => {
    const b = band(e.current.aqi);
    return `<li class="${S.city && S.city.name === c.name ? 'is-current' : ''}"><button type="button" data-slug="${c.slug}"><span class="pos">${i + 1}</span><span class="nm ${b.cls}">${esc(c.name)}<small>${esc(c.state)}</small><span class="bar" style="--w:${(e.current.aqi / 500) * 100}%"></span></span><span class="v">${e.current.aqi}</span></button></li>`;
  }).join('');
}

/* ───────── a year of air ───────── */
function renderYears() {
  const box = $('#years'), cal = $('#cal'), sum = $('#year-summary');
  if (!S.hist) { box.innerHTML = ''; cal.innerHTML = ''; sum.innerHTML = `<p class="meta">${S.city.tracked ? 'History is loading or not available.' : 'Yearly history is available for tracked cities.'}</p>`; $('#cal-wrap').hidden = true; return; }
  $('#cal-wrap').hidden = false;
  const start = day(S.hist.start), end = addDays(start, S.hist.aqi.length - 1);
  const years = []; for (let y = start.getFullYear(); y <= end.getFullYear(); y++) years.push(y);
  if (!years.includes(S.year)) S.year = years[years.length - 1];
  box.innerHTML = years.map((y) => `<button type="button" aria-pressed="${y === S.year}" data-y="${y}">${y}</button>`).join('');
  box.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => { S.year = +b.dataset.y; renderYears(); }));
  drawCalendar(S.year, start);
}
function drawCalendar(year, histStart) {
  const cal = $('#cal');
  const jan1 = new Date(year, 0, 1), dec31 = new Date(year, 11, 31);
  const off = (jan1.getDay() + 6) % 7;
  const colOf = (d) => Math.floor((off + daysBetween(jan1, d)) / 7) + 1;
  let html = '';
  const counts = new Array(6).fill(0), monthSum = Array.from({ length: 12 }, () => [0, 0]);
  for (let d = new Date(jan1); d <= dec31; d = addDays(d, 1)) {
    const k = daysBetween(histStart, d), val = k >= 0 ? S.hist.aqi[k] : null;
    const col = colOf(d), row = ((off + daysBetween(jan1, d)) % 7) + 2;
    if (val == null) html += `<i class="d none" style="grid-column:${col};grid-row:${row}" title="${fmtLong.format(d)}: no data"></i>`;
    else { const b = band(val); counts[bandIndex(val)]++; monthSum[d.getMonth()][0] += val; monthSum[d.getMonth()][1]++; html += `<i class="d ${b.cls}" style="grid-column:${col};grid-row:${row}" title="${fmtLong.format(d)}: AQI ${val}, ${b.name}"></i>`; }
  }
  for (let m = 0; m < 12; m++) html += `<span class="m" style="grid-column:${colOf(new Date(year, m, 1))} / span 3">${fmtShort.format(new Date(year, m, 1)).split(' ')[1]}</span>`;
  html += `<span class="burn" style="grid-column:${colOf(new Date(year, 9, 15))} / ${colOf(new Date(year, 10, 30)) + 1}">Crop-burning season</span>`;
  cal.innerHTML = html;
  const total = counts.reduce((a, b) => a + b, 0), sum = $('#year-summary');
  if (!total) { sum.innerHTML = `<p class="meta">No data for ${year}.</p>`; return; }
  const poorPlus = counts.slice(3).reduce((a, b) => a + b, 0);
  const worst = monthSum.map(([s, n], i) => (n >= 10 ? { i, v: s / n } : null)).filter(Boolean).sort((a, b) => b.v - a.v)[0];
  const mon = (i) => new Date(year, i, 1).toLocaleString('en-IN', { month: 'long' });
  sum.innerHTML = `<p><b>${poorPlus}</b> of ${total} days in ${year} were Poor or worse${worst ? `. The worst month was ${mon(worst.i)}, averaging AQI ${Math.round(worst.v)}` : ''}.${S.hist.om_from && day(S.hist.om_from).getFullYear() <= year ? ` From ${fmtLong.format(day(S.hist.om_from))} the days come from Open-Meteo model data rather than CPCB records.` : ''}</p>
    <div class="stack" role="img" aria-label="Share of days by category">${counts.map((c, i) => `<i class="${BANDS[i].cls}" style="--w:${(c / total) * 100}%"></i>`).join('')}</div>
    <div class="stack-legend">${BANDS.map((b, i) => `<span class="${b.cls}">${b.name} ${counts[i]}</span>`).join('')}</div>`;
}

function renderTrend() {
  const card = $('#trend-card'), t = S.trend?.cities?.[S.city?.name];
  if (!t) { card.hidden = true; charts.trend?.destroy(); return; }
  card.hidden = false;
  const accent = css('--accent'), blue = css('--blue');
  $('#trend-key').innerHTML = [['Yearly average', accent], ['Weather removed', blue]].map(([n, c]) => `<li style="--k:${c}">${n}</li>`).join('');
  $('#trend-note').textContent = S.trend.note;
  lineChart('trend', t.years.map(String), [
    { label: 'Yearly average', data: t.raw, borderColor: accent, backgroundColor: accent, borderWidth: 2.5, pointRadius: 4, tension: 0.2 },
    { label: 'Weather removed', data: t.adjusted, borderColor: blue, backgroundColor: blue, borderWidth: 2.5, borderDash: [6, 4], pointRadius: 4, tension: 0.2 },
  ]);
}

function renderExtras() {
  const m = S.metrics, sc = S.score, pct = (x) => (x == null ? '–' : `${Math.round(x * 100)}%`);
  // report card from logged forecasts
  const intro = $('#track-intro'), tr = $('#track');
  if (!sc || !sc.scored) {
    intro.textContent = `Every forecast Hawa publishes is saved and later compared with what was recorded. ${sc && sc.pending ? `${sc.pending} forecasts are waiting for their day.` : 'None have been saved yet.'} Results will appear here.`;
    tr.innerHTML = '';
  } else {
    intro.textContent = `${sc.scored} past forecasts compared with what was recorded (${sc.first_issued} to ${sc.last_target}). ${sc.pending} are still waiting for their day.`;
    tr.innerHTML = `<thead><tr><th>Days</th><th>Forecasts</th><th>Error</th><th>Category</th><th>Range</th><th>Severe caught</th></tr></thead><tbody>` +
      sc.by_horizon.map((r) => `<tr><td>${r.horizon}</td><td>${r.n}</td><td><b>${r.mae}</b></td><td>${pct(r.band_accuracy)}</td><td>${pct(r.coverage)}</td><td>${r.severe_days ? `${r.severe_caught} of ${r.severe_days}` : '–'}</td></tr>`).join('') + '</tbody>';
  }
  // severe days, seasons, ablation, calibration
  const ex = $('#extra-intro'), ev = $('#events'), ab = $('#ablate'), cb = $('#calib');
  ev.innerHTML = ab.innerHTML = cb.innerHTML = '';
  if (!m) { ex.textContent = 'Not available yet.'; return; }
  ex.textContent = 'Severe days matter most for health, so they are scored separately. ">300 caught" is the share of days above 300 that the forecast also put above it. Error is in AQI points.';
  const rows = m.aqi.filter((r) => r.events);
  if (rows.length) {
    ev.innerHTML = `<thead><tr><th>Days</th><th>&gt;300 caught</th><th>Same as today</th><th>&gt;200 caught</th><th>Winter error</th><th>Other error</th></tr></thead><tbody>` +
      rows.map((r) => { const e3 = r.events['300'], e2 = r.events['200']; return `<tr><td>${r.horizon}</td><td><b>${pct(e3.pod)}</b> <small>of ${e3.events}</small></td><td>${pct(e3.pod_persistence)}</td><td>${pct(e2.pod)}</td><td>${r.seasons?.winter?.mae ?? '–'}</td><td>${r.seasons?.other?.mae ?? '–'}</td></tr>`; }).join('') + '</tbody>';
  }
  const nm = { without_weather: 'Weather', without_neighbors: 'Nearby cities' };
  const ablRows = Object.entries(m.ablation || {}).flatMap(([k, list]) => list.map((r) => `<tr><td>${nm[k] || k}</td><td>${r.horizon}</td><td>${r.mae_with}</td><td>${r.mae_without}</td></tr>`));
  if (ablRows.length) ab.innerHTML = `<thead><tr><th>Input</th><th>Days</th><th>Error with</th><th>Without</th></tr></thead><tbody>${ablRows.join('')}</tbody>`;
  const cal = (m.calibration || []).filter((r) => r.baseline_raw_cams_mae != null);
  if (cal.length) cb.innerHTML = `<thead><tr><th>Days</th><th>Open-Meteo error</th><th>After adjusting to CPCB</th></tr></thead><tbody>` + cal.map((r) => `<tr><td>${r.horizon}</td><td>${r.baseline_raw_cams_mae}</td><td><b>${r.mae}</b></td></tr>`).join('') + '</tbody>';
}

/* ───────── data & model section ───────── */
function renderModel() {
  const m = S.metrics;
  if (!m) { $('#acc-intro').textContent = 'Accuracy figures are not available yet.'; renderExtras(); return; }
  $('#md-meta').textContent = `Models retrained ${fmtLong.format(new Date(m.generated_at))} · ${m.model}`;
  let intro = `Scored on the last ${m.holdout.days} days of data (${fmtShort.format(day(m.holdout.start))} to ${fmtLong.format(day(m.holdout.end))}), which the model never saw while learning. "Same as today" is the simple guess that tomorrow will look like today.`;
  if (m.dominant_pollutant) intro += ` The next-day main pollutant is right ${Math.round(m.dominant_pollutant.accuracy * 100)}% of the time, against ${Math.round(m.dominant_pollutant.baseline_same_as_today * 100)}% for "same as today".`;
  $('#acc-intro').textContent = intro;
  renderExtras();
  $('#acc').innerHTML = `<thead><tr><th>Days ahead</th><th>Typical error (AQI)</th><th>"Same as today" error</th><th>Right category</th><th>Range hit rate</th></tr></thead><tbody>` +
    m.aqi.map((r) => `<tr><td>${r.horizon}</td><td><b>${r.mae}</b></td><td>${r.baseline_persistence_mae}</td><td>${Math.round(r.band_accuracy * 100)}%</td><td>${Math.round(r.interval_coverage_80 * 100)}%</td></tr>`).join('') + '</tbody>';
  const names = { hist: 'CPCB and Kaggle daily AQI', om: 'Open-Meteo stored readings' };
  const parts = m.data.map((d) => `${names[d.src] || d.src}: ${d.rows.toLocaleString('en-IN')} city-days across ${d.cities} places, ${fmtShort.format(day(d.start))} ${day(d.start).getFullYear()} to ${fmtShort.format(day(d.end))} ${day(d.end).getFullYear()}`);
  const hasOm = m.data.some((d) => d.src === 'om');
  $('#sources-note').innerHTML = `<b>Data in this build.</b> ${parts.join('. ')}.${hasOm ? '' : ' Live collection has not stored any readings in this build yet; pollutant-level forecasts appear once it has.'} Pollutant columns in the Kaggle files were left out because every value is a fixed multiple of that day's AQI.`;
}

/* ───────── search ───────── */
function setupSearch() {
  const q = $('#q'), list = $('#results');
  let items = [], active = -1, timer = 0, seq = 0;
  const close = () => { list.hidden = true; q.setAttribute('aria-expanded', 'false'); active = -1; };
  const render = () => {
    list.innerHTML = items.map((it, i) => it.group ? `<li class="grp" role="presentation">${esc(it.group)}</li>` : `<li role="option" id="opt${i}" data-i="${i}" aria-selected="${i === active}">${esc(it.c.name)}<small>${esc(it.c.state || '')}</small></li>`).join('');
    list.hidden = !items.length; q.setAttribute('aria-expanded', String(!!items.length));
  };
  const pick = (it) => { close(); q.value = ''; selectCity(it.c); q.blur(); };
  const tracked = (term) => S.cities.filter((c) => c.name.toLowerCase().includes(term) || c.state.toLowerCase().includes(term)).slice(0, 8).map((c) => ({ c: { ...c, tracked: true } }));
  q.addEventListener('input', () => {
    const term = q.value.trim().toLowerCase();
    clearTimeout(timer);
    if (!term) return close();
    const t = tracked(term);
    items = t.length ? [{ group: 'Tracked cities (forecast + live)' }, ...t] : [];
    active = items.findIndex((i) => !i.group);
    render();
    if (term.length < 3) return;
    timer = setTimeout(async () => {
      const mine = ++seq;
      try {
        const r = await fetch(`https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(term)}&count=8&language=en&format=json&countryCode=IN`);
        const j = await r.json();
        if (mine !== seq) return;
        const known = new Set(t.map((x) => x.c.name.toLowerCase()));
        const more = (j.results || []).filter((p) => !known.has(p.name.toLowerCase())).slice(0, 5)
          .map((p) => ({ c: { name: p.name, state: [p.admin2, p.admin1].filter(Boolean).join(', '), lat: p.latitude, lon: p.longitude, tracked: false } }));
        if (!more.length) return;
        items = [...(t.length ? [{ group: 'Tracked cities (forecast + live)' }, ...t] : []), { group: 'Other places (live data only)' }, ...more];
        active = items.findIndex((i) => !i.group);
        render();
      } catch { /* geocoding is optional */ }
    }, 280);
  });
  q.addEventListener('keydown', (ev) => {
    const opts = items.map((it, i) => (it.group ? -1 : i)).filter((i) => i >= 0);
    if (ev.key === 'ArrowDown' || ev.key === 'ArrowUp') {
      if (!opts.length) return; ev.preventDefault();
      const p = opts.indexOf(active); active = opts[(p + (ev.key === 'ArrowDown' ? 1 : opts.length - 1)) % opts.length]; render();
      q.setAttribute('aria-activedescendant', `opt${active}`);
    } else if (ev.key === 'Enter') { if (items[active] && !items[active].group) { ev.preventDefault(); pick(items[active]); } }
    else if (ev.key === 'Escape') close();
  });
  list.addEventListener('mousedown', (ev) => { const li = ev.target.closest('li[data-i]'); if (li) { ev.preventDefault(); pick(items[+li.dataset.i]); } });
  document.addEventListener('click', (ev) => { if (!ev.target.closest('.finder')) close(); });
}

/* ───────── section navigation highlight ───────── */
function setupSpy() {
  const links = [...document.querySelectorAll('[data-nav]')];
  const set = (id) => links.forEach((a) => a.setAttribute('aria-current', String(a.dataset.nav === id)));
  const io = new IntersectionObserver((es) => {
    const vis = es.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)[0];
    if (vis) set(vis.target.id);
  }, { rootMargin: '-15% 0px -65% 0px' });
  ['overview', 'pollutants', 'forecast', 'map', 'history', 'model'].forEach((id) => io.observe(document.getElementById(id)));
  set('overview');
}

/* ───────── selecting a place ───────── */
async function selectCity(c) {
  const token = ++S.token;
  S.city = c; S.entry = c.tracked ? entryOf(c.name) || null : null;
  S.hist = null; S.live = null; S.liveErr = null; S.dialIdx = 0;
  S.waiting = !S.entry || !freshEntry();
  const u = new URL(location.href); u.search = '';
  if (c.tracked) u.searchParams.set('city', c.slug); else { u.searchParams.set('place', c.name); u.searchParams.set('lat', c.lat.toFixed(3)); u.searchParams.set('lon', c.lon.toFixed(3)); }
  history.replaceState(null, '', u);
  document.title = `${c.name} air quality – Hawa`;
  $('#refresh').classList.add('is-busy');

  $('#tiles').innerHTML = '<div class="tile skel"></div>'.repeat(6);
  $('#live-meta').textContent = 'Fetching live readings…';
  const paint = () => { renderTop(); renderNotice(); renderKPIs(); renderDial(); renderOverviewChart(); renderForecast(); };
  paint(); renderYears(); renderTrend(); renderRanking(); refreshMapSelection();

  const histP = c.tracked ? getJSON(`data/history/${c.slug}.json`).catch(() => null) : Promise.resolve(null);
  const liveP = fetchLive(c).then((v) => { S.live = v; }, (e) => { S.liveErr = e; });
  histP.then((h) => { if (token !== S.token) return; S.hist = h; renderYears(); renderKPIs(); renderOverviewChart(); });
  await liveP;
  if (token !== S.token) return;
  S.waiting = false;
  paint(); renderLive(); renderOutlook();
  $('#refresh').classList.remove('is-busy');
}

/* ───────── boot ───────── */
async function boot() {
  initTheme(); setupDial(); setupSpy();
  $('#legend').innerHTML = BANDS.map((b, i) => `<li class="${b.cls}"><i></i>${b.name} <span class="small">${i ? BANDS[i - 1].max + 1 : 0}–${b.max}</span></li>`).join('');
  const [cities, forecast, metrics, trend, score] = await Promise.all([getJSON('data/cities.json').catch(() => []), getJSON('data/forecast.json').catch(() => null), getJSON('data/metrics.json').catch(() => null), getJSON('data/trend.json').catch(() => null), getJSON('data/scorecard.json').catch(() => null)]);
  S.cities = cities; S.forecast = forecast; S.metrics = metrics; S.trend = trend; S.score = score;
  setupSearch(); drawMap(); renderModel();
  $('#city-tabs').addEventListener('click', (ev) => { const b = ev.target.closest('[data-city]'); const c = b && S.cities.find((x) => x.name === b.dataset.city); if (c) selectCity({ ...c, tracked: true }); });
  $('#refresh').addEventListener('click', () => S.city && selectCity(S.city));
  $('#rank').addEventListener('click', (ev) => { const b = ev.target.closest('[data-slug]'); const c = b && S.cities.find((x) => x.slug === b.dataset.slug); if (c) { selectCity({ ...c, tracked: true }); $('#overview').scrollIntoView({ behavior: 'smooth' }); } });
  document.querySelectorAll('[data-sort]').forEach((b) => b.addEventListener('click', () => {
    S.sort = b.dataset.sort;
    document.querySelectorAll('[data-sort]').forEach((x) => x.setAttribute('aria-selected', String(x === b)));
    renderRanking();
  }));
  const p = new URL(location.href).searchParams;
  let start = S.cities.find((c) => c.slug === p.get('city')) || S.cities.find((c) => c.name === 'Delhi') || S.cities[0];
  if (start) start = { ...start, tracked: true };
  if (p.get('place') && p.get('lat')) start = { name: p.get('place'), state: '', lat: +p.get('lat'), lon: +p.get('lon'), tracked: false };
  if (!start) { $('#h-over').textContent = 'No data yet'; $('#stamp').textContent = 'Run the data pipeline to create the public/data files (see README).'; return; }
  restyleAll();
  await selectCity(start);
}
boot();
