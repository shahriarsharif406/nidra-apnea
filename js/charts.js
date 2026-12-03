// Hand-written SVG charts. Colours here are the darker "ink-on-glass" variants of the palette so that every
// graphic keeps >= 3:1 contrast on the light glass panels (text >= 4.5:1). See css/style.css for the tokens.
import { h, s, clear, clamp, num, ciText, hhmm, DASH } from './util.js';

export const C = {
  ink: '#0B1F26', ink2: '#2F4750', grid: '#C5D8D6', tealD: '#0A7F75', teal: '#0FB5A6', coral: '#E8402F', coralD: '#B3261A',
  saff: '#FFB627', saffD: '#7A4F00', panel: '#F4FBF9',
};
let uid = 0;
const runs = (arr, pred) => {
  const out = []; let st = -1;
  for (let i = 0; i <= arr.length; i++) {
    const on = i < arr.length && pred(arr[i], i);
    if (on && st < 0) st = i; else if (!on && st >= 0) { out.push([st, i]); st = -1; }
  }
  return out;
};

/* ------------------------------------------------------------------ night timeline */
export function drawTimeline(svg, night, width, onScrub) {
  const m = night.minutes, n = m.t_min.length, thr = night.threshold;
  const L = 58, R = 10, W = Math.max(240, Math.floor(width)), pw = W - L - R;
  const yExp = 4, yFlag = 24, yAbs = 44, yP = 62, hP = 70, yAxis = yP + hP, H = yAxis + 26;
  const id = 'c' + (++uid);
  const X = (i) => L + (i / n) * pw;
  clear(svg);
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('width', W); svg.setAttribute('height', H);
  const g = s('g');
  const lab = (t, y) => s('text', { x: L - 8, y, 'text-anchor': 'end', class: 'tl-lab', text: t });
  g.append(lab('Expert', yExp + 11), lab('Model', yFlag + 11), lab('Abstain', yAbs + 8), lab('P(apnea)', yP + 12));
  g.append(s('text', { x: L - 8, y: yP + hP, 'text-anchor': 'end', class: 'tl-lab', text: '0' }));
  // lane backgrounds
  for (const [y, hh] of [[yExp, 16], [yFlag, 16], [yAbs, 10]]) g.append(s('rect', { x: L, y, width: pw, height: hh, rx: 3, fill: '#E4F0EE' }));
  g.append(s('rect', { x: L, y: yP, width: pw, height: hP, rx: 3, fill: '#E9F4F2' }));
  // expert labels: apnea (coral) / unknown (hatched grey)
  const defs = s('defs',
    s('pattern', { id: id + 'h', width: 4, height: 4, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' }, s('rect', { width: 4, height: 4, fill: '#E4F0EE' }), s('line', { x1: 0, y1: 0, x2: 0, y2: 4, stroke: '#7A8F93', 'stroke-width': 1.5 })),
    s('clipPath', { id: id + 'c' }, s('rect', { x: L, y: yP, width: pw, height: Math.max(0, (1 - thr) * hP) })));
  g.append(defs);
  for (const [a, b] of runs(m.label, (v) => v === 1)) g.append(s('rect', { x: X(a), y: yExp, width: Math.max(1.5, X(b) - X(a)), height: 16, fill: C.coral }));
  for (const [a, b] of runs(m.label, (v) => v === -1)) g.append(s('rect', { x: X(a), y: yExp, width: Math.max(1.5, X(b) - X(a)), height: 16, fill: `url(#${id}h)` }));
  // model flags (p >= tau, not abstained)
  const flagged = m.prob.map((p, i) => p != null && p >= thr && !m.abstain[i]);
  for (const [a, b] of runs(flagged, (v) => v)) g.append(s('rect', { x: X(a), y: yFlag, width: Math.max(1.5, X(b) - X(a)), height: 16, fill: C.coral }));
  // abstained minutes in saffron, across the lanes
  for (const [a, b] of runs(m.abstain, (v) => v === 1)) {
    const x = X(a), w = Math.max(2, X(b) - X(a));
    g.append(s('rect', { x, y: yAbs, width: w, height: 10, fill: C.saff, stroke: C.saffD, 'stroke-width': 1 }));
    g.append(s('rect', { x, y: yP, width: w, height: hP, fill: C.saff, opacity: 0.32 }));
  }
  // probability area + line (above-threshold part tinted coral)
  const pts = m.prob.map((p, i) => [X(i + 0.5), yP + (1 - (p == null ? 0 : p)) * hP]);
  if (pts.length) {
    const line = 'M' + pts.map((p) => p[0].toFixed(1) + ' ' + p[1].toFixed(1)).join('L');
    const area = line + `L${pts[pts.length - 1][0].toFixed(1)} ${yAxis}L${pts[0][0].toFixed(1)} ${yAxis}Z`;
    g.append(s('path', { d: area, fill: C.teal, opacity: 0.32 }));
    g.append(s('path', { d: area, fill: C.coral, opacity: 0.5, 'clip-path': `url(#${id}c)` }));
    g.append(s('path', { d: line, fill: 'none', stroke: C.tealD, 'stroke-width': 1.4, 'stroke-linejoin': 'round' }));
  }
  const yT = yP + (1 - thr) * hP;
  g.append(s('line', { x1: L, x2: L + pw, y1: yT, y2: yT, stroke: C.ink, 'stroke-width': 1, 'stroke-dasharray': '5 4' }));
  g.append(s('text', { x: L + pw - 2, y: yT - 4, 'text-anchor': 'end', class: 'tl-lab', text: `threshold ${num(thr, 2)}` }));
  // axis
  const hours = n / 60, step = width < 520 ? 2 : 1;
  for (let hr = 0; hr <= hours; hr += step) {
    const x = X(hr * 60);
    g.append(s('line', { x1: x, x2: x, y1: yAxis, y2: yAxis + 4, stroke: C.ink2 }));
    g.append(s('text', { x, y: yAxis + 17, 'text-anchor': 'middle', class: 'tl-lab', text: `${hr}h` }));
  }
  // playhead
  const ph = s('g', { class: 'tl-ph' }, s('line', { x1: 0, x2: 0, y1: 0, y2: yAxis, stroke: C.ink, 'stroke-width': 2 }),
    s('circle', { cx: 0, cy: yAxis, r: 6, fill: '#fff', stroke: C.ink, 'stroke-width': 2 }));
  g.append(ph); svg.append(g);
  const setMinute = (i) => ph.setAttribute('transform', `translate(${X(clamp(i, 0, n - 1) + 0.5).toFixed(1)} 0)`);
  // pointer scrubbing
  const at = (ev) => {
    const r = svg.getBoundingClientRect();
    const x = ((ev.clientX - r.left) / r.width) * W;
    return clamp(Math.floor(((x - L) / pw) * n), 0, n - 1);
  };
  let drag = false;
  svg.onpointerdown = (ev) => { drag = true; svg.setPointerCapture(ev.pointerId); onScrub(at(ev)); };
  svg.onpointermove = (ev) => { if (drag) onScrub(at(ev)); };
  svg.onpointerup = svg.onpointercancel = () => { drag = false; };
  return { setMinute };
}

/* ------------------------------------------------------------------ ECG snippet */
export function drawEcg(svg, snip) {
  const W = 320, H = 84, pad = 6;
  clear(svg); svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  if (!snip || !snip.mv.length) return;
  const mv = snip.mv, step = Math.max(1, Math.floor(mv.length / 700));
  let lo = Infinity, hi = -Infinity;
  for (const v of mv) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const sx = (i) => pad + (i / (mv.length - 1)) * (W - 2 * pad), sy = (v) => H - pad - ((v - lo) / (hi - lo || 1)) * (H - 2 * pad);
  let d = '';
  for (let i = 0; i < mv.length; i += step) d += (d ? 'L' : 'M') + sx(i).toFixed(1) + ' ' + sy(mv[i]).toFixed(1);
  svg.append(s('rect', { x: 0, y: 0, width: W, height: H, rx: 8, fill: '#E9F4F2' }));
  svg.append(s('path', { d, fill: 'none', stroke: C.ink, 'stroke-width': 1.2, 'stroke-linejoin': 'round' }));
  for (const r of snip.rpeaks) if (r < mv.length) svg.append(s('circle', { cx: sx(r), cy: sy(mv[r]) - 0, r: 2.6, fill: C.coral, stroke: C.ink, 'stroke-width': 0.8 }));
}

/* ------------------------------------------------------------------ leaky vs honest bar pair */
const SHORT = { L1: 'Random minutes', L2: 'Official split', H1: 'Held-out people', H1_record: 'Held-out records' };
export function drawLeaky(svg, protocols, metric, ghost) {
  const W = 480, H = 300, L = 44, R = 8, T = 34, B = 82, pw = W - L - R, ph = H - T - B;
  clear(svg); svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const ordered = ['L1', 'L2', 'H1', 'H1_record'].map((id) => protocols.find((p) => p.id === id)).filter(Boolean);
  let minLo = 1;
  for (const p of ordered) { const c = p.metrics[metric]; if (c && c.lo != null) minLo = Math.min(minLo, c.lo); }
  const y0 = Math.min(0.5, Math.floor(minLo * 10) / 10), y1 = 1;
  const Y = (v) => T + (1 - (v - y0) / (y1 - y0)) * ph;
  for (let v = y0; v <= y1 + 1e-9; v += 0.1) {
    svg.append(s('line', { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: C.grid, 'stroke-width': 1 }));
    svg.append(s('text', { x: L - 6, y: Y(v) + 4, 'text-anchor': 'end', class: 'ch-num', text: v.toFixed(1) }));
  }
  svg.append(s('text', { x: L, y: 12, class: 'ch-lab', text: `${metric === 'auroc' ? 'AUROC' : metric} — axis starts at ${y0.toFixed(1)}${y0 === 0.5 ? ' (chance for AUROC)' : ''}` }));
  const bw = 62, slot = pw / ordered.length;
  ordered.forEach((p, i) => {
    const c = p.metrics[metric]; if (!c || c.point == null) return;
    const cx = L + slot * (i + 0.5), x = cx - bw / 2, leaky = p.leaks;
    const col = ghost ? '#8EA3A6' : leaky ? C.coral : C.teal;
    const bar = s('rect', { class: 'bar', x, y: Y(c.point), width: bw, height: Math.max(1, Y(y0) - Y(c.point)), rx: 4, fill: col, stroke: C.ink, 'stroke-width': 1.5, style: `--i:${i}` });
    if (leaky) bar.setAttribute('fill-opacity', '0.9');
    svg.append(bar);
    // CI whisker
    if (c.lo != null && c.hi != null) {
      svg.append(s('line', { x1: cx, x2: cx, y1: Y(c.lo), y2: Y(c.hi), stroke: C.ink, 'stroke-width': 2 }));
      for (const v of [c.lo, c.hi]) svg.append(s('line', { x1: cx - 7, x2: cx + 7, y1: Y(v), y2: Y(v), stroke: C.ink, 'stroke-width': 2 }));
    }
    svg.append(s('text', { x: cx, y: Y(c.hi != null ? c.hi : c.point) - 6, 'text-anchor': 'middle', class: 'ch-val', text: ghost ? '—' : c.point.toFixed(2) })); // review: no invented numbers printed in fixture mode
    const base = H - B + 16;
    svg.append(s('text', { x: cx, y: base, 'text-anchor': 'middle', class: 'ch-cat', text: p.id === 'H1_record' ? 'H1 (record)' : p.id }));
    svg.append(s('text', { x: cx, y: base + 14, 'text-anchor': 'middle', class: 'ch-lab', text: SHORT[p.id] || p.name }));
    svg.append(s('text', { x: cx, y: base + 28, 'text-anchor': 'middle', class: 'ch-num', text: ghost ? '[—]' : `[${c.lo != null ? c.lo.toFixed(2) : DASH}${DASH}${c.hi != null ? c.hi.toFixed(2) : DASH}]` }));
  });
  // group brackets
  const grp = (a, b, text, col) => {
    const xa = L + slot * a + 8, xb = L + slot * b - 8, y = H - 12;
    svg.append(s('line', { x1: xa, x2: xb, y1: y - 8, y2: y - 8, stroke: col, 'stroke-width': 3, 'stroke-linecap': 'round' }));
    svg.append(s('text', { x: (xa + xb) / 2, y: y + 4, 'text-anchor': 'middle', class: 'ch-grp', fill: col, text }));
  };
  grp(0, 2, 'LEAKY SPLITS', C.coralD); grp(2, 4, 'HONEST SPLITS', C.tealD);
}

/* ------------------------------------------------------------------ UCDDB AHI scatter */
export function drawScatter(svg, records, { selected, linked, onSelect, ghost }) {
  const W = 340, H = 338, L = 46, R = 12, T = 12, B = 92, pw = W - L - R, ph = H - T - B;
  clear(svg); svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const ok = records.filter((r) => r.status === 'ok' && r.ahi_hat != null);
  const mx = Math.max(60, ...records.map((r) => r.ahi_ref), ...ok.map((r) => r.ahi_hat));
  const max = Math.ceil(mx / 20) * 20;
  const X = (v) => L + (v / max) * pw, Y = (v) => T + (1 - v / max) * ph;
  const rail = Y(0) + 66;
  svg.append(s('rect', { x: X(15), y: Y(15), width: X(max) - X(15), height: Y(0) - Y(15), fill: C.coral, opacity: 0.16 }));
  svg.append(s('rect', { x: X(0), y: Y(max), width: X(15) - X(0), height: Y(15) - Y(max), fill: C.saff, opacity: 0.2 }));
  svg.append(s('text', { x: X(max) - 4, y: Y(0) - 6, 'text-anchor': 'end', class: 'ch-lab', fill: C.coralD, text: 'false reassurance' }));
  svg.append(s('text', { x: X(0) + 4, y: Y(max) + 12, class: 'ch-lab', fill: C.saffD, text: 'false alarm' }));
  for (let v = 0; v <= max; v += 20) {
    svg.append(s('line', { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: C.grid }));
    svg.append(s('text', { x: L - 6, y: Y(v) + 4, 'text-anchor': 'end', class: 'ch-num', text: String(v) }));
    svg.append(s('text', { x: X(v), y: Y(0) + 15, 'text-anchor': 'middle', class: 'ch-num', text: String(v) }));
  }
  svg.append(s('line', { x1: X(0), y1: Y(0), x2: X(max), y2: Y(max), stroke: C.ink2, 'stroke-dasharray': '4 4' }));
  for (const v of [15]) {
    svg.append(s('line', { x1: X(v), x2: X(v), y1: Y(0), y2: Y(max), stroke: C.ink, 'stroke-width': 1.2, 'stroke-dasharray': '2 3' }));
    svg.append(s('line', { x1: X(0), x2: X(max), y1: Y(v), y2: Y(v), stroke: C.ink, 'stroke-width': 1.2, 'stroke-dasharray': '2 3' }));
  }
  svg.append(s('text', { x: L + pw / 2, y: Y(0) + 34, 'text-anchor': 'middle', class: 'ch-lab', text: 'Reference AHI (events/h)' }));
  svg.append(s('text', { x: 12, y: T + ph / 2, 'text-anchor': 'middle', class: 'ch-lab', transform: `rotate(-90 12 ${T + ph / 2})`, text: 'Nidra estimate (events/h)' }));
  const dot = (r, cx, cy, kind) => {
    const fn = r.ahi_ref >= 15 && r.ahi_hat != null && r.ahi_hat < 15;
    const isSel = selected === r.record_id;
    const col = ghost ? '#8EA3A6' : kind === 'none' ? C.saff : fn ? C.coral : C.teal;
    const shape = kind === 'none' ? s('path', { d: `M${cx - 5} ${cy + 4}L${cx + 5} ${cy + 4}L${cx} ${cy - 5}Z`, fill: col, stroke: C.saffD, 'stroke-width': 1.5 })
      : fn ? s('path', { d: `M${cx} ${cy - 6}L${cx + 6} ${cy}L${cx} ${cy + 6}L${cx - 6} ${cy}Z`, fill: col, stroke: C.ink, 'stroke-width': 1.5 })
        : s('circle', { cx, cy, r: 5, fill: col, stroke: C.ink, 'stroke-width': 1.5 });
    const label = `${r.record_id}: reference AHI ${num(r.ahi_ref, 1)}, ${r.ahi_hat == null ? 'no estimate (insufficient signal)' : 'Nidra ' + num(r.ahi_hat, 1)} events per hour` + (fn ? ', false reassurance' : '');
    const can = linked && linked.has(r.record_id);
    const gEl = s('g', { class: 'pt' + (isSel ? ' sel' : '') + (can ? ' link' : ''), tabindex: can ? 0 : null, role: can ? 'button' : 'img', 'aria-label': label }, s('title', { text: label }));
    if (isSel) gEl.append(s('circle', { cx, cy, r: 11, fill: 'none', stroke: C.ink, 'stroke-width': 2.5 }));
    gEl.append(shape);
    if (can) {
      gEl.addEventListener('click', () => onSelect(r.record_id));
      gEl.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect(r.record_id); } });
    }
    svg.append(gEl);
  };
  for (const r of ok) dot(r, X(r.ahi_ref), Y(r.ahi_hat), 'ok');
  svg.append(s('line', { x1: L, x2: W - R, y1: rail, y2: rail, stroke: C.grid, 'stroke-dasharray': '2 3' }));
  svg.append(s('text', { x: L, y: rail - 9, class: 'ch-lab', text: 'no estimate (insufficient signal)' }));
  for (const r of records.filter((q) => !(q.status === 'ok' && q.ahi_hat != null))) dot(r, X(r.ahi_ref), rail, 'none');
}

/* ------------------------------------------------------------------ severity confusion table */
export function confusionTable(sev) {
  const ab = { normal: 'Normal', mild: 'Mild', moderate: 'Moderate', severe: 'Severe' };
  const max = Math.max(1, ...sev.confusion.flat());
  const rows = sev.confusion.map((row, i) => h('tr', null,
    h('th', { scope: 'row' }, ab[sev.labels[i]] || sev.labels[i]),
    row.map((v, j) => h('td', { class: 'cf' + (i === j ? ' diag' : ''), style: `--a:${(v / max).toFixed(2)}` }, String(v)))));
  return h('table', { class: 'confusion' },
    h('caption', null, 'Severity: reference (rows) vs Nidra (columns), records'),
    h('thead', null, h('tr', null, h('th', { scope: 'col' }, ''), sev.labels.map((l) => h('th', { scope: 'col' }, ab[l] || l)))),
    h('tbody', null, rows));
}
