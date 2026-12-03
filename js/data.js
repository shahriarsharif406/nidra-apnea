// Loads the exported JSON (docs/DATA_CONTRACT.md §3) using paths relative to the demo root, so it works under a
// GitHub Pages sub-path (https://user.github.io/repo/). Enforces the honesty guard: anything whose envelope says
// data_source != 'physionet' (or a manifest with synthetic_watermark != false) flips the whole page to
// "DEVELOPMENT FIXTURE" mode, which hides every headline claim.
const ROOT = new URL('../', import.meta.url); // demo/ directory, independent of page URL form

const SAFE_REL = /^[A-Za-z0-9_\-./]+$/;
function candidates() {
  const list = [];
  const q = new URLSearchParams(location.search).get('data');
  if (q && SAFE_REL.test(q) && !q.includes('..') && !q.startsWith('/')) list.push(q.endsWith('/') ? q : q + '/');
  list.push('data/', 'data-fixture/'); // data_synthetic/ only via ?data=data_synthetic (dev)
  return [...new Set(list)];
}

export class DataStore {
  constructor() { this.base = null; this.manifest = null; this.cache = new Map(); this.fixture = false; this.reasons = []; this.listeners = []; }
  onFixture(fn) { this.listeners.push(fn); if (this.fixture) fn(this.reasons); }
  _flag(reason) {
    if (!this.reasons.includes(reason)) this.reasons.push(reason);
    if (!this.fixture) { this.fixture = true; }
    this.listeners.forEach((f) => f(this.reasons));
  }
  /** Every loaded file passes through here: the envelope must exist and say physionet, else fixture mode. */
  _check(obj, name) {
    const e = obj && obj.envelope;
    if (!e || typeof e !== 'object') { this._flag(`${name}: no provenance envelope`); return; }
    if (e.data_source !== 'physionet') this._flag(`${name}: data_source = ${e.data_source}`);
    if (obj.synthetic_watermark === true) this._flag(`${name}: synthetic_watermark = true`);
  }
  async _fetchJSON(rel) {
    const res = await fetch(new URL(rel, ROOT), { cache: 'no-cache' });
    if (!res.ok) throw new Error(`${rel}: HTTP ${res.status}`);
    return res.json();
  }
  async loadManifest() {
    let lastErr = null;
    for (const c of candidates()) {
      try {
        const m = await this._fetchJSON(c + 'manifest.json');
        this.base = c; this.manifest = m; break;
      } catch (err) { lastErr = err; }
    }
    if (!this.manifest) throw new Error('No exported data found (tried ' + candidates().join(', ') + '). ' + (lastErr ? lastErr.message : ''));
    for (const k of ['headline', 'nights', 'files', 'criteria', 'attribution']) {
      if (!(k in this.manifest)) throw new Error(`manifest.json is missing "${k}"`);
    }
    this._check(this.manifest, 'manifest.json');
    if (this.base !== 'data/') this._flag(`loaded from ${this.base} (not the exported real-data folder data/)`);
    return this.manifest;
  }
  async file(key) {
    const rel = this.manifest.files[key];
    return this._load(rel, rel);
  }
  async night(entry) { return this._load(entry.file, entry.file, validateNight); }
  async _load(rel, name, validate) {
    if (!rel || !SAFE_REL.test(rel) || rel.includes('..') || rel.startsWith('/')) throw new Error('Refusing unsafe path in manifest: ' + rel);
    if (this.cache.has(rel)) return this.cache.get(rel);
    const p = this._fetchJSON(this.base + rel).then((o) => { this._check(o, name); if (validate) validate(o); return o; });
    this.cache.set(rel, p);
    try { return await p; } catch (e) { this.cache.delete(rel); throw e; }
  }
}

function validateNight(n) {
  const m = n.minutes, len = m.t_min.length;
  for (const k of ['prob', 'label', 'abstain', 'sqi', 'hr_bpm', 'edr']) {
    if (!Array.isArray(m[k]) || m[k].length !== len) throw new Error(`night ${n.record_id}: minutes.${k} length mismatch`);
  }
  if (n.dataset === 'apnea-ecg' && (n.summary.ahi_ref != null || n.summary.ahi_hat != null)) {
    // contract rule: Apnea-ECG never has an AHI. Drop it rather than display it.
    n.summary.ahi_ref = null; n.summary.ahi_hat = null; n.summary.severity_ref = null; n.summary.severity_hat = null;
  }
}
