/* quantlab dashboard.
   Charts are hand-rendered SVG at the container's true pixel size (re-rendered
   on resize) so text stays crisp and undistorted -- a viewBox stretched with
   preserveAspectRatio="none" would skew every label. */
'use strict';

const $ = (id) => document.getElementById(id);
const SVG_NS = 'http://www.w3.org/2000/svg';

/* ------------------------------------------------------------- formatting */

const pct = (v, digits = 2) => (v === null || v === undefined || !isFinite(v))
  ? '—' : `${(v * 100).toFixed(digits)}%`;
const signedPct = (v, digits = 2) => (v === null || v === undefined || !isFinite(v))
  ? '—' : `${v >= 0 ? '+' : ''}${(v * 100).toFixed(digits)}%`;
/* A difference between two returns is measured in percentage points. */
const signedPoints = (v, digits = 1) => (v === null || v === undefined || !isFinite(v))
  ? '—' : `${v >= 0 ? '+' : ''}${(v * 100).toFixed(digits)} pp`;
const num = (v, digits = 2) => (v === null || v === undefined || !isFinite(v))
  ? '—' : v.toFixed(digits);

function money(v) {
  if (v === null || v === undefined || !isFinite(v)) return '—';
  const abs = Math.abs(v);
  const digits = abs >= 1000 ? 0 : abs >= 1 ? 2 : 6;
  return v.toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

function axisMoney(v) {
  const abs = Math.abs(v);
  if (abs >= 1e9) return (v / 1e9).toFixed(1) + 'B';
  if (abs >= 1e6) return (v / 1e6).toFixed(1) + 'M';
  if (abs >= 1e4) return (v / 1e3).toFixed(0) + 'k';
  if (abs >= 1) return v.toFixed(0);
  return v.toPrecision(2);
}

function fmtDate(iso, withTime) {
  const d = new Date(iso);
  const date = d.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: '2-digit' });
  return withTime ? `${date} ${d.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })}` : date;
}

/* Nice round tick values covering [lo, hi]. */
function ticks(lo, hi, count = 5) {
  if (!isFinite(lo) || !isFinite(hi)) return [0];
  if (lo === hi) return [lo];
  const raw = (hi - lo) / count;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  const step = (norm >= 7.5 ? 10 : norm >= 3.5 ? 5 : norm >= 1.5 ? 2 : 1) * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(v);
  return out.length ? out : [lo, hi];
}

const el = (name, attrs = {}, text) => {
  const node = document.createElementNS(SVG_NS, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
};

/* ------------------------------------------------------------------ chart */

const tooltip = () => $('tooltip');

/**
 * @param {HTMLElement} host      container; sized by CSS
 * @param {Object} spec
 *   series  [{key,label,color,points:[{t,v}],area?,dash?}]
 *   yFormat  fn for axis + tooltip
 *   bands   [{from,to}] shaded x-ranges (ISO timestamps)
 *   baseline number|null  y value to anchor an area to
 *   labelEnds bool  direct-label each series at its final point
 */
function drawChart(host, spec) {
  host.replaceChildren();
  const rect = host.getBoundingClientRect();
  const W = Math.max(320, Math.round(rect.width));
  const H = Math.max(160, Math.round(rect.height));
  const pad = { t: 12, r: spec.labelEnds ? 62 : 16, b: 26, l: 52 };

  const live = spec.series.filter((s) => s.points && s.points.length > 1);
  if (!live.length) return;

  const xs = live.flatMap((s) => s.points.map((p) => Date.parse(p.t)));
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  let lo = Infinity, hi = -Infinity;
  for (const s of live) for (const p of s.points) {
    if (p.v === null || !isFinite(p.v)) continue;
    if (p.v < lo) lo = p.v;
    if (p.v > hi) hi = p.v;
  }
  if (spec.baseline !== undefined && spec.baseline !== null) {
    lo = Math.min(lo, spec.baseline); hi = Math.max(hi, spec.baseline);
  }
  if (!isFinite(lo) || !isFinite(hi)) return;
  if (lo === hi) { lo -= 1; hi += 1; }
  const padY = (hi - lo) * 0.08;
  lo -= padY; hi += padY;

  const sx = (t) => pad.l + ((t - x0) / (x1 - x0 || 1)) * (W - pad.l - pad.r);
  const sy = (v) => pad.t + (1 - (v - lo) / (hi - lo)) * (H - pad.t - pad.b);

  const svg = el('svg', { width: W, height: H, role: 'img', 'aria-label': spec.aria || 'chart' });
  const yFormat = spec.yFormat || axisMoney;
  const tipFormat = spec.tipFormat || yFormat;

  // shaded x-bands (position held) go behind everything
  for (const band of spec.bands || []) {
    const a = sx(Date.parse(band.from)), b = sx(Date.parse(band.to));
    svg.appendChild(el('rect', {
      x: a, y: pad.t, width: Math.max(1, b - a), height: H - pad.t - pad.b,
      fill: 'var(--series-3)', opacity: 0.13,
    }));
  }

  for (const v of ticks(lo, hi, 5)) {
    const y = sy(v);
    if (y < pad.t - 1 || y > H - pad.b + 1) continue;
    svg.appendChild(el('line', { x1: pad.l, y1: y, x2: W - pad.r, y2: y, class: 'grid-line' }));
    svg.appendChild(el('text', { x: pad.l - 8, y: y + 3.5, class: 'tick tick-y' }, yFormat(v)));
  }

  const span = x1 - x0;
  const withTime = span < 6 * 864e5;
  const xtCount = W < 480 ? 3 : 5;
  for (let i = 0; i < xtCount; i++) {
    const t = x0 + (span * i) / (xtCount - 1);
    const x = sx(t);
    svg.appendChild(el('text', {
      x: Math.min(Math.max(x, pad.l + 16), W - pad.r - 16),
      y: H - pad.b + 16, class: 'tick tick-x',
    }, fmtDate(new Date(t).toISOString(), withTime)));
  }
  svg.appendChild(el('line', { x1: pad.l, y1: H - pad.b, x2: W - pad.r, y2: H - pad.b, class: 'axis-line' }));

  const endLabels = [];
  for (const s of live) {
    const pts = s.points.filter((p) => p.v !== null && isFinite(p.v));
    if (pts.length < 2) continue;
    const d = pts.map((p, i) => `${i ? 'L' : 'M'}${sx(Date.parse(p.t)).toFixed(1)},${sy(p.v).toFixed(1)}`).join('');

    if (s.area) {
      const base = sy(spec.baseline ?? lo);
      svg.appendChild(el('path', {
        d: `${d}L${sx(Date.parse(pts[pts.length - 1].t)).toFixed(1)},${base}L${sx(Date.parse(pts[0].t)).toFixed(1)},${base}Z`,
        fill: s.color, opacity: 0.15, class: 'series-area',
      }));
    }
    const path = el('path', { d, class: 'series-line', stroke: s.color });
    if (s.dash) path.setAttribute('stroke-dasharray', s.dash);
    svg.appendChild(path);

    if (spec.labelEnds) {
      const last = pts[pts.length - 1];
      endLabels.push({ x: Math.min(sx(Date.parse(last.t)) + 7, W - 4), y: sy(last.v), label: s.label, color: s.color });
    }
  }

  // Nudge apart any end labels that would overlap, keeping them in the plot.
  if (endLabels.length) {
    const MIN_GAP = 14;
    endLabels.sort((a, b) => a.y - b.y);
    for (let i = 1; i < endLabels.length; i++) {
      const gap = endLabels[i].y - endLabels[i - 1].y;
      if (gap < MIN_GAP) endLabels[i].y = endLabels[i - 1].y + MIN_GAP;
    }
    const overflow = endLabels[endLabels.length - 1].y - (H - pad.b);
    if (overflow > 0) for (const l of endLabels) l.y -= overflow;
    for (const l of endLabels) {
      svg.appendChild(el('text', {
        x: l.x, y: Math.max(pad.t + 8, l.y) + 4, class: 'end-label', fill: l.color,
      }, l.label));
    }
  }

  // hover layer: crosshair + dots + tooltip
  const cross = el('line', { class: 'crosshair', y1: pad.t, y2: H - pad.b, opacity: 0 });
  svg.appendChild(cross);
  const dots = live.map((s) => {
    const c = el('circle', { r: 4, fill: s.color, class: 'cursor-dot', opacity: 0 });
    svg.appendChild(c);
    return c;
  });

  const hit = el('rect', { x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b, class: 'hit' });
  svg.appendChild(hit);

  const hide = () => {
    cross.setAttribute('opacity', 0);
    dots.forEach((d) => d.setAttribute('opacity', 0));
    tooltip().hidden = true;
  };

  const move = (event) => {
    const box = svg.getBoundingClientRect();
    const px = event.clientX - box.left;
    const t = x0 + ((px - pad.l) / (W - pad.l - pad.r)) * span;
    cross.setAttribute('x1', px); cross.setAttribute('x2', px); cross.setAttribute('opacity', 1);

    const rows = [];
    live.forEach((s, i) => {
      let best = null, bestGap = Infinity;
      for (const p of s.points) {
        if (p.v === null || !isFinite(p.v)) continue;
        const gap = Math.abs(Date.parse(p.t) - t);
        if (gap < bestGap) { bestGap = gap; best = p; }
      }
      if (!best) { dots[i].setAttribute('opacity', 0); return; }
      dots[i].setAttribute('cx', sx(Date.parse(best.t)));
      dots[i].setAttribute('cy', sy(best.v));
      dots[i].setAttribute('opacity', 1);
      rows.push({ label: s.label, color: s.color, value: tipFormat(best.v), t: best.t });
    });
    if (!rows.length) return hide();

    const tip = tooltip();
    tip.innerHTML =
      `<div class="tt-time">${fmtDate(rows[0].t, withTime)}</div>` +
      rows.map((r) => `<div class="tt-row"><span><i style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${r.color};margin-right:6px"></i>${r.label}</span><b>${r.value}</b></div>`).join('');
    tip.hidden = false;
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    let left = event.clientX + 14;
    if (left + tw > window.innerWidth - 8) left = event.clientX - tw - 14;
    let top = event.clientY - th - 12;
    if (top < 8) top = event.clientY + 16;
    tip.style.left = `${left}px`;
    tip.style.top = `${top}px`;
  };

  hit.addEventListener('mousemove', move);
  hit.addEventListener('mouseleave', hide);
  host.appendChild(svg);
}

/* Re-render charts on resize, debounced. */
const rendered = new Map();
function renderChart(host, spec) {
  rendered.set(host, spec);
  drawChart(host, spec);
}
let resizeTimer;
window.addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => rendered.forEach((spec, host) => drawChart(host, spec)), 150);
});

/* Contiguous runs where the strategy held a position. */
function positionBands(points) {
  const bands = [];
  let start = null;
  for (let i = 0; i < points.length; i++) {
    const held = points[i].v !== null && Math.abs(points[i].v) > 1e-9;
    if (held && start === null) start = points[i].t;
    if (!held && start !== null) { bands.push({ from: start, to: points[i].t }); start = null; }
  }
  if (start !== null) bands.push({ from: start, to: points[points.length - 1].t });
  return bands;
}

/* --------------------------------------------------------------- controls */

let CATALOG = null;

async function api(path) {
  const response = await fetch(path, { headers: { Accept: 'application/json' } });
  let body;
  try { body = await response.json(); }
  catch { throw new Error(`Server returned ${response.status} (not JSON). The function may have failed to start.`); }
  if (!response.ok) {
    const err = new Error(body.message || `Request failed (${response.status})`);
    err.kind = body.error;
    err.status = response.status;
    throw err;
  }
  return body;
}

function renderParams() {
  const chosen = CATALOG.strategies.find((s) => s.id === $('strategy').value);
  const host = $('params');
  host.replaceChildren();
  if (!chosen) return;

  for (const spec of chosen.params) {
    const label = document.createElement('label');
    const caption = document.createElement('span');
    caption.textContent = spec.label;
    const input = document.createElement('input');
    input.id = `param-${spec.name}`;
    input.dataset.param = spec.name;

    if (spec.type === 'bool') {
      label.className = 'field check';
      input.type = 'checkbox';
      input.checked = Boolean(spec.default);
      label.append(input, caption);
    } else {
      label.className = 'field field-sm';
      input.type = 'number';
      input.value = spec.default ?? '';
      if (spec.min !== undefined) input.min = spec.min;
      if (spec.max !== undefined) input.max = spec.max;
      if (spec.type === 'float') input.step = 'any';
      label.append(caption, input);
    }
    host.appendChild(label);
  }
}

function providerNote() {
  const id = $('provider').value;
  const meta = CATALOG.providers.find((p) => p.id === id);
  const banner = $('banner');

  if (meta && meta.synthetic) {
    banner.innerHTML = '<b>Sample data.</b> These bars are generated, not a market feed — ' +
      'good for exercising the engine and the UI, useless for judging a strategy. ' +
      'Pick a live source to backtest something real.';
    banner.hidden = false;
  } else if (meta && meta.needs_key && !meta.available) {
    banner.innerHTML = '<b>No API key configured.</b> Set <code>ALPHAVANTAGE_API_KEY</code> in your ' +
      'Vercel project environment variables and redeploy to use this source.';
    banner.hidden = false;
  } else if (meta && meta.daily_limit) {
    banner.innerHTML = `<b>${meta.label}: ${meta.daily_limit} requests/day.</b> ` +
      'Responses are edge-cached for 5 minutes so repeat visits do not each cost a request.';
    banner.hidden = false;
  } else {
    banner.hidden = true;
  }
}

function buildQuery() {
  const params = new URLSearchParams({
    provider: $('provider').value,
    symbol: $('symbol').value.trim() || 'BTC',
    market: $('market').value.trim() || 'USD',
    interval: $('interval').value,
    strategy: $('strategy').value,
    capital: $('capital').value || '10000',
    fee: String((Number($('fee').value) || 0) / 10000),
    slippage: String((Number($('slippage').value) || 0) / 10000),
  });
  for (const input of $('params').querySelectorAll('[data-param]')) {
    params.set(input.dataset.param, input.type === 'checkbox' ? String(input.checked) : input.value);
  }
  return params.toString();
}

/* ---------------------------------------------------------------- results */

function tile(label, value, cls, sub) {
  return `<div class="tile"><dt>${label}</dt><dd class="${cls || ''}">${value}` +
    (sub ? `<div class="sub">${sub}</div>` : '') + '</dd></div>';
}

function renderResults(data) {
  const m = data.metrics;
  const sign = (v) => (v > 0 ? 'pos' : v < 0 ? 'neg' : '');

  $('context').innerHTML = [
    `<span>${data.meta.symbol}/${data.meta.market} · ${data.meta.interval}</span>`,
    `<span>Source <b>${data.meta.provider}</b></span>`,
    `<span><b>${data.meta.bars.toLocaleString()}</b> bars</span>`,
    `<span>${fmtDate(data.meta.start)} → ${fmtDate(data.meta.end)}</span>`,
    `<span>Costs <b>${(data.costs.fee_rate * 1e4).toFixed(1)}</b> + <b>${(data.costs.slippage_rate * 1e4).toFixed(1)}</b> bps/side</span>`,
  ].join('');

  $('tiles').innerHTML = [
    tile('Total return', signedPct(m.total_return), sign(m.total_return),
      `${money(data.costs.capital)} → ${money(data.costs.capital * (1 + m.total_return))}`),
    tile('Edge vs buy &amp; hold', signedPoints(data.benchmark.edge), sign(data.benchmark.edge),
      `hold ${signedPct(data.benchmark.hold_return)}`),
    tile('Sharpe', num(m.sharpe), sign(m.sharpe), `Sortino ${num(m.sortino)}`),
    tile('Max drawdown', pct(m.max_drawdown), 'neg', `Calmar ${num(m.calmar)}`),
    tile('Win rate', pct(m.win_rate, 1), '', `${m.n_trades} trades`),
    tile('Exposure', pct(m.exposure, 1), '', `turnover ${num(m.turnover, 1)}×`),
  ].join('');

  const s = data.series;
  $('legend-equity').innerHTML =
    `<span><i style="background:var(--series-1)"></i>Strategy</span>` +
    `<span><i style="background:var(--series-2)"></i>Buy &amp; hold</span>`;
  $('legend-price').innerHTML =
    `<span><i style="background:var(--series-1)"></i>Price</span>` +
    `<span><i style="background:var(--series-3);opacity:.5"></i>In position</span>`;

  renderChart($('chart-equity'), {
    aria: 'Strategy equity curve against buy and hold',
    labelEnds: true,
    yFormat: axisMoney,
    tipFormat: money,
    series: [
      { key: 'equity', label: 'Strategy', color: 'var(--series-1)', points: s.equity },
      { key: 'hold', label: 'Hold', color: 'var(--series-2)', points: s.hold },
    ],
  });

  renderChart($('chart-price'), {
    aria: 'Price with shaded periods where a position was held',
    yFormat: axisMoney,
    tipFormat: money,
    bands: positionBands(s.position),
    series: [{ key: 'price', label: 'Price', color: 'var(--series-1)', points: s.price }],
  });

  renderChart($('chart-drawdown'), {
    aria: 'Strategy drawdown from running peak equity',
    yFormat: (v) => `${(v * 100).toFixed(0)}%`,
    tipFormat: (v) => pct(v, 2),
    baseline: 0,
    series: [{ key: 'dd', label: 'Drawdown', color: 'var(--critical)', points: s.drawdown, area: true }],
  });

  renderMetricsTable(data);
  renderTradesTable(data);
  $('results').hidden = false;
}

const METRIC_ROWS = [
  ['total_return', 'Total return', pct, 'Net of fees and slippage.'],
  ['cagr', 'CAGR', pct, 'Annualised, from the bar spacing.'],
  ['ann_volatility', 'Annualised volatility', pct, ''],
  ['sharpe', 'Sharpe', num, 'Excess return per unit of volatility.'],
  ['sortino', 'Sortino', num, 'Penalises downside deviation only.'],
  ['max_drawdown', 'Max drawdown', pct, 'Worst peak-to-trough decline.'],
  ['calmar', 'Calmar', num, 'CAGR ÷ max drawdown.'],
  ['win_rate', 'Win rate', pct, 'Share of in-position bars that gained.'],
  ['profit_factor', 'Profit factor', num, 'Gross gains ÷ gross losses.'],
  ['exposure', 'Exposure', pct, 'Share of bars holding a position.'],
  ['turnover', 'Turnover', num, 'Summed |Δposition|; each unit costs.'],
  ['n_trades', 'Trades', (v) => String(v), ''],
  ['n_bars', 'Bars', (v) => v.toLocaleString(), ''],
];

function renderMetricsTable(data) {
  const rows = METRIC_ROWS.map(([key, label, format, note]) =>
    `<tr><td class="metric-name">${label}</td><td>${format(data.metrics[key])}</td><td class="metric-note">${note}</td></tr>`
  ).join('');
  $('panel-metrics').innerHTML =
    `<table><caption class="sr-only">All performance metrics</caption>` +
    `<thead><tr><th>Metric</th><th>Value</th><th>Notes</th></tr></thead><tbody>${rows}</tbody></table>`;
}

function renderTradesTable(data) {
  if (!data.trades.length) {
    $('panel-trades').innerHTML =
      '<p class="metric-note">No position changes. The strategy never triggered on this data — ' +
      'try a longer history, a shorter interval, or looser parameters.</p>';
    return;
  }
  const shown = data.trades.length;
  const rows = data.trades.map((t) => {
    const dir = t.to > t.from ? 'Buy' : 'Sell';
    return `<tr><td>${fmtDate(t.t, true)}</td><td>${dir}</td><td>${money(t.price)}</td>` +
      `<td>${num(t.from)} → ${num(t.to)}</td><td>${pct(t.cost, 3)}</td></tr>`;
  }).join('');
  const note = data.n_trades_total > shown
    ? `<p class="metric-note">Showing the most recent ${shown} of ${data.n_trades_total} trades.</p>` : '';
  $('panel-trades').innerHTML =
    `<table><caption class="sr-only">Trades</caption><thead><tr><th>Time</th><th>Side</th>` +
    `<th>Price</th><th>Weight</th><th>Cost</th></tr></thead><tbody>${rows}</tbody></table>${note}`;
}

function renderQuota(meta) {
  const badge = $('quota');
  if (!meta.quota) { badge.hidden = true; return; }
  const q = meta.quota;
  badge.textContent = `${q.remaining_today}/${q.daily_limit} requests left today`;
  badge.hidden = false;
}

/* ------------------------------------------------------------------- boot */

async function run(event) {
  if (event) event.preventDefault();
  const button = $('run');
  const status = $('status');
  button.disabled = true;
  status.className = 'status';
  status.textContent = 'Fetching bars and running the backtest…';

  try {
    const data = await api(`/api/backtest?${buildQuery()}`);
    renderResults(data);
    renderQuota(data.meta);
    status.textContent = `Done — ${data.meta.bars.toLocaleString()} bars, ${data.metrics.n_trades} trades.`;
  } catch (error) {
    status.className = 'status is-error';
    status.innerHTML = `<b>${error.kind || 'Error'}</b> — ${error.message}`;
  } finally {
    button.disabled = false;
  }
}

function initTheme() {
  const stored = (() => { try { return localStorage.getItem('quantlab-theme'); } catch { return null; } })();
  if (stored) document.documentElement.dataset.theme = stored;
  $('theme').addEventListener('click', () => {
    const root = document.documentElement;
    const dark = root.dataset.theme
      ? root.dataset.theme === 'dark'
      : matchMedia('(prefers-color-scheme: dark)').matches;
    root.dataset.theme = dark ? 'light' : 'dark';
    try { localStorage.setItem('quantlab-theme', root.dataset.theme); } catch { /* private mode */ }
    rendered.forEach((spec, host) => drawChart(host, spec));
  });
}

function initTabs() {
  for (const tab of document.querySelectorAll('.tab')) {
    tab.addEventListener('click', () => {
      for (const other of document.querySelectorAll('.tab')) {
        const on = other === tab;
        other.classList.toggle('is-active', on);
        other.setAttribute('aria-selected', String(on));
      }
      $('panel-metrics').hidden = tab.dataset.tab !== 'metrics';
      $('panel-trades').hidden = tab.dataset.tab !== 'trades';
    });
  }
}

async function boot() {
  initTheme();
  initTabs();
  try {
    CATALOG = await api('/api/catalog');
  } catch (error) {
    $('status').className = 'status is-error';
    $('status').innerHTML = `<b>Could not load configuration</b> — ${error.message}`;
    return;
  }

  const provider = $('provider');
  provider.replaceChildren(...CATALOG.providers.map((p) => {
    const option = document.createElement('option');
    option.value = p.id;
    option.textContent = p.available ? p.label : `${p.label} (needs key)`;
    option.disabled = !p.available;
    return option;
  }));

  $('interval').replaceChildren(...CATALOG.intervals.map((id) => {
    const option = document.createElement('option');
    option.value = id;
    option.textContent = id;
    return option;
  }));
  $('interval').value = 'daily';

  $('strategy').replaceChildren(...CATALOG.strategies.map((s) => {
    const option = document.createElement('option');
    option.value = s.id;
    option.textContent = s.label;
    option.title = s.doc;
    return option;
  }));

  if (CATALOG.strategies.some((s) => s.id === 'ema_cross')) $('strategy').value = 'ema_cross';

  $('fee').value = (CATALOG.defaults.fee_rate * 1e4).toFixed(1);
  $('slippage').value = (CATALOG.defaults.slippage_rate * 1e4).toFixed(1);

  // Prefer the configured key, then the keyless live feed, then synthetic.
  const preference = ['alphavantage', 'kraken', 'sample'];
  const usable = preference.find((id) => CATALOG.providers.some((p) => p.id === id && p.available));
  if (usable) provider.value = usable;

  provider.addEventListener('change', providerNote);
  $('strategy').addEventListener('change', renderParams);
  $('controls').addEventListener('submit', run);

  renderParams();
  providerNote();
  run();
}

document.addEventListener('DOMContentLoaded', boot);
