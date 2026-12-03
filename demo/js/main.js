import { DataStore } from './data.js';
import { h, clear, clamp, num, hhmm, prefersReducedMotion, debounce, dsName } from './util.js';
import { drawTimeline, drawEcg } from './charts.js';
import { nightPicker, renderHero, buildNightPanel, renderSummary, renderAhi, renderLeaky, renderFailures, renderProvenance, nightOptionText } from './sections.js';

const $ = (id) => document.getElementById(id);
const store = new DataStore();
const st = { manifest: null, night: null, entry: null, minute: 0, playing: false, ui: null, tl: null, sea: null, ahi: null, leak: null, fails: null, leakCtl: null, snip: 'apnea', ready: false };
const reduced = () => prefersReducedMotion();
const pickers = []; const playBtns = [];

/* ---------------------------------------------------------------- fixture guard UI */
function updateFixtureUI(reasons) {
  document.body.classList.add('is-fixture');
  const b = $('banner'); b.hidden = false;
  clear($('banner-reasons'));
  $('banner-reasons').append(...reasons.slice(0, 2).map((r) => h('li', null, r)), reasons.length > 2 ? h('li', null, `+${reasons.length - 2} more`) : null);
  document.documentElement.style.setProperty('--banner-h', b.offsetHeight + 'px');
  if (st.manifest) rerenderAll();
}
function rerenderAll() {
  renderHeroPanel();
  if (st.ahi) renderAhiPanel();
  if (st.leak) renderLeakyPanel();
  if (st.fails) renderFailsPanel();
  renderProvenance($('prov'), st.manifest, store.fixture);
  if (st.night && st.ui) renderSummary(st.ui.summary, st.night, st.ahi, store.fixture);
}
window.addEventListener('resize', debounce(() => { if (!$('banner').hidden) document.documentElement.style.setProperty('--banner-h', $('banner').offsetHeight + 'px'); }, 150));

/* ---------------------------------------------------------------- night selection + playback */
function makePlayBtn() {
  const b = h('button', { type: 'button', class: 'btn play', 'aria-label': 'Play or pause the night' });
  b.addEventListener('click', () => setPlaying(!st.playing));
  playBtns.push(b); return b;
}
function makePicker(id) {
  const p = nightPicker(st.manifest, id, (rid) => selectNight(rid));
  pickers.push(p); return p;
}
function syncPlayUI() {
  for (const b of playBtns) { b.textContent = st.playing ? 'Pause' : 'Play night'; b.setAttribute('aria-pressed', String(st.playing)); }
}
function setPlaying(v) { st.playing = v; syncPlayUI(); if (v) startTicker(); }
let tickRaf = 0, acc = 0, lastT = 0;
function startTicker() {
  cancelAnimationFrame(tickRaf); lastT = performance.now();
  const step = (now) => {
    if (!st.playing) return;
    const dt = Math.min(0.2, (now - lastT) / 1000); lastT = now;
    if (!document.hidden && st.night) {
      acc += dt * (reduced() ? 2 : 9); // minutes of recording per real second
      while (acc >= 1) { acc -= 1; const n = st.night.minutes.t_min.length; setMinute(st.minute + 1 >= n ? firstEventStart() : st.minute + 1); }
    }
    tickRaf = requestAnimationFrame(step);
  };
  tickRaf = requestAnimationFrame(step);
}
function firstEventStart() {
  const lab = st.night.minutes.label; const i = lab.indexOf(1);
  return Math.max(0, (i < 0 ? 0 : i) - 6);
}

async function selectNight(rid, { initial = false } = {}) {
  const entry = st.manifest.nights.find((n) => n.record_id === rid); if (!entry) return;
  let night;
  try { night = await store.night(entry); } catch (err) { announce('Could not load night ' + rid + ': ' + err.message); $('night-panel').append(h('p', { class: 'warn', role: 'alert' }, 'Could not load this night: ' + err.message)); return; }
  st.entry = entry; st.night = night;
  pickers.forEach((p) => { p.value = rid; });
  if (!st.ui) {
    st.ui = buildNightPanel($('night-panel'), { pickerEl2: makePicker('pick-night'), playBtn2: makePlayBtn(), onScrub: (i) => setMinute(i), onRange: (i) => setMinute(i) });
    const ro = new ResizeObserver(debounce(() => drawNight(), 80)); ro.observe(st.ui.tlWrap);
    pickers[1].value = rid; syncPlayUI();
  }
  st.snip = (night.ecg_snippets.find((x) => x.kind === 'apnea') || night.ecg_snippets[0] || {}).kind || 'apnea';
  const n = night.minutes.t_min.length;
  st.ui.range.max = n - 1;
  st.ui.sub.textContent = `${dsName(night.dataset)} · ${night.protocol === 'E1' ? 'external cohort (never trained on)' : 'held-out people (grouped CV)'} · ${night.held_out_note}`;
  drawNight();
  renderSummary(st.ui.summary, night, st.ahi, store.fixture);
  drawSnippet();
  if (st.ahi) renderAhiPanel();
  setMinute(firstEventStart());
  announce(`Night ${rid} selected. ${dsName(night.dataset)}. ${n} minutes.`);
  if (!reduced() && (initial || st.playing)) setPlaying(true);
  else if (reduced()) setPlaying(false);
  if (!initial && location.hash === '' ) { /* keep position */ }
}
function drawNight() {
  if (!st.night || !st.ui) return;
  const w = st.ui.tlWrap.clientWidth || 600;
  st.tl = drawTimeline(st.ui.svg, st.night, w, (i) => setMinute(i));
  st.ui.svg.setAttribute('aria-label', `Timeline for ${st.night.record_id}: expert labels, model flags, abstained minutes and model probability over ${hhmm(st.night.minutes.t_min.length)}.`);
  st.tl.setMinute(st.minute);
}
function drawSnippet() {
  const { ecgSvg, ecgTabs, ecgCap } = st.ui; const kinds = st.night.ecg_snippets;
  clear(ecgTabs);
  kinds.forEach((k) => ecgTabs.append(h('button', { type: 'button', class: 'tab', 'aria-pressed': String(k.kind === st.snip), onclick: () => { st.snip = k.kind; drawSnippet(); } }, k.kind === 'apnea' ? 'Apnea minute' : 'Normal minute')));
  const cur = kinds.find((k) => k.kind === st.snip) || kinds[0];
  drawEcg(ecgSvg, cur);
  ecgCap.textContent = cur ? `From minute ${Math.floor(cur.start_s / 60)} (${hhmm(cur.start_s / 60)}), 100 Hz, red dots = detected R-peaks. De-identified public recording.` : 'No ECG snippet exported for this night.';
  ecgSvg.setAttribute('aria-label', cur ? `ECG snippet, ${cur.kind} minute, ${cur.rpeaks.length} heartbeats in 30 seconds` : 'No ECG snippet');
  if (st.sea && cur) st.sea.setEcg(cur.mv);
}
function setMinute(i) {
  const night = st.night; if (!night || !st.ui) return;
  const m = night.minutes, n = m.t_min.length, thr = night.threshold;
  i = clamp(Math.round(i), 0, n - 1); st.minute = i;
  const p = m.prob[i], ab = m.abstain[i] === 1, lab = m.label[i];
  const flag = !ab && p != null && p >= thr;
  const status = ab ? 'abstain' : flag ? 'flag' : 'ok';
  // smooth over +-1 minute so the sea does not jitter
  let sum = 0, cnt = 0; for (let k = i - 1; k <= i + 1; k++) if (k >= 0 && k < n && m.prob[k] != null) { sum += m.prob[k]; cnt++; }
  const breathing = ab ? 0.6 : 1 - (cnt ? sum / cnt : 0.5);
  st.ui.range.value = i;
  const txt = ab ? `model abstains (signal quality ${num(m.sqi[i], 2)})` : `model P(apnea) ${num(p, 2)} ${flag ? 'flags apnea' : 'says breathing'}`;
  const exp = lab === 1 ? 'expert: apnea' : lab === 0 ? 'expert: normal' : 'expert label unknown';
  const line = `Minute ${i} (${hhmm(i)}) · ${txt} · ${exp}`;
  st.ui.range.setAttribute('aria-valuetext', line);
  st.ui.readout.className = 'readout ' + status; st.ui.readout.textContent = line;
  const lh = $('live-hero'); if (lh) { lh.className = 'live ' + status; lh.textContent = line; }
  if (st.tl) st.tl.setMinute(i);
  if (st.sea) st.sea.set({ breathing, status });
}
function announce(t) { $('sr-status').textContent = t; }

/* ---------------------------------------------------------------- panels */
function renderHeroPanel() {
  renderHero($('hero-panel'), { manifest: st.manifest, fixture: store.fixture, pickerEl: pickers[0] || (makePicker('pick-hero')), playBtn: playBtns[0] || makePlayBtn() });
  if (st.night) pickers[0].value = st.entry.record_id;
}
function renderAhiPanel() { renderAhi($('ahi-panel'), st.ahi, { manifest: st.manifest, fixture: store.fixture, selected: st.entry && st.entry.record_id, onSelect: (rid) => { selectNight(rid); $('night').scrollIntoView({ behavior: reduced() ? 'auto' : 'smooth' }); } }); }
function renderLeakyPanel() { st.leakCtl = renderLeaky($('leaky-panel'), st.leak, { fixture: store.fixture }); if (revealed.has('leaky') && !reduced()) st.leakCtl.replay(); }
function renderFailsPanel() { renderFailures($('fail-panel'), st.fails, { manifest: st.manifest, onOpen: (rid) => { selectNight(rid); $('night').scrollIntoView({ behavior: reduced() ? 'auto' : 'smooth' }); } }); }
function failed(el, what, err) { clear(el); el.append(h('p', { class: 'warn', role: 'alert' }, `Could not load ${what}: ${err.message}`)); }

async function loadLazy() {
  const jobs = [
    ['ahi_ucddb', (d) => { st.ahi = d; renderAhiPanel(); if (st.night) renderSummary(st.ui.summary, st.night, st.ahi, store.fixture); }, 'ahi-panel'],
    ['leakage', (d) => { st.leak = d; renderLeakyPanel(); }, 'leaky-panel'],
    ['failures', (d) => { st.fails = d; renderFailsPanel(); }, 'fail-panel'],
  ];
  await Promise.all(jobs.map(([k, ok, host]) => store.file(k).then(ok).catch((e) => failed($(host), k + '.json', e))));
  rerenderAll(); // a late file may have flipped fixture mode
}

/* ---------------------------------------------------------------- 3D (lazy) */
async function startSea() {
  const canvas = $('sea');
  const hasGL = (() => { try { const c = document.createElement('canvas'); return !!(c.getContext('webgl2')); } catch { return false; } })();
  if (!hasGL) { document.body.classList.add('no-3d'); announce('3D view unavailable on this device; showing a still image. All data is shown below.'); return; }
  try {
    const { createSea } = await import('./sea.js');
    const small = window.matchMedia('(max-width: 720px)').matches || (navigator.hardwareConcurrency || 8) <= 4;
    const sea = createSea(canvas, { reducedMotion: reduced(), lowPower: small, onLost: () => { document.body.classList.remove('has-3d'); document.body.classList.add('no-3d'); } });
    st.sea = sea;
    document.body.classList.add('has-3d');
    drawSnippet(); if (st.night) setMinute(st.minute);
    onScroll(); sea.start(); if (reduced()) sea.once();
    window.__nidraSea = sea;
  } catch (err) {
    console.warn('3D disabled:', err);
    document.body.classList.add('no-3d');
    announce('3D view could not start; showing a still image. All data is shown below.');
  }
}

/* ---------------------------------------------------------------- scroll, nav, reveal */
const revealed = new Set();
let scrollQueued = false;
function onScroll() {
  if (scrollQueued) return; scrollQueued = true;
  requestAnimationFrame(() => {
    scrollQueued = false;
    const max = document.documentElement.scrollHeight - window.innerHeight;
    if (st.sea) st.sea.setScroll(max > 0 ? window.scrollY / max : 0);
  });
}
function setupObservers() {
  window.addEventListener('scroll', onScroll, { passive: true });
  const links = [...document.querySelectorAll('.nav a')];
  const io = new IntersectionObserver((es) => {
    for (const e of es) if (e.isIntersecting) {
      links.forEach((a) => (a.getAttribute('href') === '#' + e.target.id ? a.setAttribute('aria-current', 'true') : a.removeAttribute('aria-current')));
    }
  }, { rootMargin: '-45% 0px -45% 0px' });
  document.querySelectorAll('.chapter').forEach((c) => io.observe(c));
  if (!('IntersectionObserver' in window) || reduced()) { document.querySelectorAll('.chapter').forEach((c) => c.classList.add('in')); return; }
  const rv = new IntersectionObserver((es) => {
    for (const e of es) if (e.isIntersecting) {
      e.target.classList.add('in');
      if (e.target.id === 'leaky' && !revealed.has('leaky')) { revealed.add('leaky'); if (st.leakCtl) st.leakCtl.replay(); }
      rv.unobserve(e.target);
    }
  }, { threshold: 0.12 });
  document.querySelectorAll('.chapter').forEach((c) => rv.observe(c));
  // safety net: never leave content hidden
  setTimeout(() => document.querySelectorAll('.chapter').forEach((c) => c.classList.add('in')), 6000);
}

/* ---------------------------------------------------------------- boot */
async function boot() {
  store.onFixture(updateFixtureUI);
  setupObservers();
  document.querySelector('.menu')?.addEventListener('click', (e) => { if (e.target.closest('a')) e.currentTarget.removeAttribute('open'); });
  try { st.manifest = await store.loadManifest(); }
  catch (err) {
    $('hero-panel').append(h('h1', null, 'The night, measured.'), h('p', { class: 'warn', role: 'alert' }, err.message),
      h('p', { class: 'note' }, 'Serve this folder over HTTP (python3 -m http.server -d demo) and make sure data/manifest.json exists. See demo/README.md.'));
    document.body.classList.add('no-3d'); return;
  }
  renderHeroPanel();
  const def = st.manifest.nights.find((n) => n.dataset === 'ucddb' && ['moderate', 'severe'].includes(n.severity_ref)) || st.manifest.nights[0];
  if (!def) { $('night-panel').append(h('p', { class: 'warn' }, 'The manifest lists no nights.')); return; }
  await selectNight(def.record_id, { initial: true });
  st.ready = true; document.body.classList.add('ready');
  loadLazy();
  const go = () => startSea();
  ('requestIdleCallback' in window) ? requestIdleCallback(go, { timeout: 1200 }) : setTimeout(go, 200);
}
boot();
