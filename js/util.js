// Tiny DOM + formatting helpers. All data-derived text goes through textContent (never innerHTML).
const SVGNS = 'http://www.w3.org/2000/svg';

function apply(el, attrs) {
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.setAttribute('class', v);
    else if (k === 'text') el.textContent = v;
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else el.setAttribute(k, v === true ? '' : String(v));
  }
}
function append(el, kids) {
  for (const k of kids.flat(Infinity)) {
    if (k == null || k === false) continue;
    el.append(k instanceof Node ? k : document.createTextNode(String(k)));
  }
  return el;
}
export const h = (tag, attrs, ...kids) => { const el = document.createElement(tag); apply(el, attrs); return append(el, kids); };
export const s = (tag, attrs, ...kids) => { const el = document.createElementNS(SVGNS, tag); apply(el, attrs); return append(el, kids); };
export const clear = (el) => { while (el.firstChild) el.removeChild(el.firstChild); return el; };
export const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
export const lerp = (a, b, t) => a + (b - a) * t;
export const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

export const DASH = '–';
export const num = (v, dp = 2) => (v == null || !Number.isFinite(v) ? '—' : v.toFixed(dp));
/** "0.86 [0.83–0.89]" — point estimate with its 95 % CI. */
export function ciText(c, dp = 2) {
  if (!c || c.point == null) return 'not available';
  const lo = c.lo == null ? '—' : c.lo.toFixed(dp), hi = c.hi == null ? '—' : c.hi.toFixed(dp);
  return `${c.point.toFixed(dp)} [${lo}${DASH}${hi}]`;
}
export function ciSpoken(c, dp = 2) {
  if (!c || c.point == null) return 'not available';
  return `${c.point.toFixed(dp)}, 95 percent confidence interval ${c.lo.toFixed(dp)} to ${c.hi.toFixed(dp)}`;
}
export const DATASETS = { 'apnea-ecg': 'Apnea-ECG', ucddb: 'UCDDB' };
export const PROTOCOLS = {
  H1: 'held-out people (grouped CV)', E1: 'external cohort', L1: 'leaky split', L2: 'leaky split', H1_record: 'record-grouped CV',
};
export const dsName = (d) => (Array.isArray(d) ? d.map((x) => DATASETS[x] || x).join(' + ') : DATASETS[d] || String(d));
export const hhmm = (min) => `${Math.floor(min / 60)}h${String(Math.round(min % 60)).padStart(2, '0')}`;
export const SEV_LABEL = { normal: 'normal (<5)', mild: 'mild (5–<15)', moderate: 'moderate (15–<30)', severe: 'severe (≥30)' };
export const prefersReducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;
export function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }
