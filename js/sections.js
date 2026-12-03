// Builds the DOM for every chapter from the exported JSON. Every number carries its CI and its dataset.
import { h, clear, num, ciText, ciSpoken, dsName, hhmm, DASH, SEV_LABEL } from './util.js';
import { drawTimeline, drawEcg, drawLeaky, drawScatter, confusionTable, C } from './charts.js';
import { s } from './util.js';

const sevChip = (v) => (v ? h('span', { class: 'sev sev-' + v }, v) : h('span', { class: 'sev' }, DASH));
export const dsTag = (ds, protocol) => h('span', { class: 'ds' }, dsName(ds) + (protocol ? ' · ' + protocol : ''));

/** A stat: label, big number, CI line, dataset tag. */
export function stat(label, ciObj, { dp = 2, unit = '', ds, protocol, note } = {}) {
  return h('div', { class: 'stat', role: 'group', 'aria-label': `${label}: ${ciSpoken(ciObj, dp)}${unit ? ' ' + unit : ''}. Dataset ${dsName(ds)}.` },
    h('span', { class: 'k' }, label),
    h('span', { class: 'v', 'aria-hidden': 'true' }, ciObj && ciObj.point != null ? num(ciObj.point, dp) : DASH, unit ? h('span', { class: 'u' }, ' ' + unit) : null),
    h('span', { class: 'ci', 'aria-hidden': 'true' }, ciObj && ciObj.point != null ? `95% CI ${num(ciObj.lo, dp)}${DASH}${num(ciObj.hi, dp)}` : 'CI not available'),
    h('span', { class: 'ds', 'aria-hidden': 'true' }, dsName(ds) + (protocol ? ' · ' + protocol : '')),
    note ? h('span', { class: 'note', 'aria-hidden': 'true' }, note) : null);
}

export function nightOptionText(e) {
  const sev = e.severity_ref ? ` · ${e.severity_ref}` : '';
  return `${e.record_id} · ${dsName(e.dataset)}${sev}${e.has_failure ? ' · failure case' : ''}`;
}
export function nightPicker(manifest, id, onPick) {
  const sel = h('select', { id, class: 'sel', 'aria-label': 'Held-out night to display' });
  for (const ds of ['ucddb', 'apnea-ecg']) {
    const list = manifest.nights.filter((n) => n.dataset === ds);
    if (!list.length) continue;
    const og = h('optgroup', { label: ds === 'ucddb' ? 'UCDDB (external cohort — AHI shown)' : 'Apnea-ECG (held-out people — apnea-min/h, never AHI)' });
    for (const e of list) og.append(h('option', { value: e.record_id, text: nightOptionText(e) }));
    sel.append(og);
  }
  sel.addEventListener('change', () => onPick(sel.value));
  return sel;
}

/* ------------------------------------------------------------------ hero */
export function renderHero(host, ctx) {
  const { manifest, fixture, pickerEl, playBtn } = ctx;
  clear(host);
  const hl = manifest.headline;
  host.append(
    h('p', { class: 'kicker' }, 'Nidra · sleep-apnea screening from one ECG lead'),
    h('h1', null, 'The night, measured.'),
    h('p', { class: 'lede' }, 'Pick a night the model never saw in training. The sea’s swell is the model’s breathing estimate; it flattens when the model flags apnea. Then check it against sleep-lab experts.'),
    h('div', { class: 'picker' }, h('label', { for: 'pick-hero' }, 'Pick a held-out night'), pickerEl, playBtn),
    h('p', { class: 'live', id: 'live-hero', 'aria-hidden': 'true' }, ' '),
    fixture
      ? h('div', { class: 'fx-note', role: 'note' }, h('strong', null, 'Headline numbers hidden.'), ' This page is showing a development fixture, so no result is claimed here.')
      : h('div', { class: 'stats' },
        stat('Honest minute AUROC', hl.auroc_H1, { ds: 'apnea-ecg', protocol: 'held-out people' }),
        stat('AHI error (MAE)', hl.ucddb_ahi_mae, { dp: 1, unit: 'events/h', ds: 'ucddb', protocol: `external, n=${hl.n_ucddb_scored}` }),
        stat('AHI ≥ 15: sensitivity', hl.ucddb_sens15, { ds: 'ucddb', protocol: 'external' }),
        stat('AHI ≥ 15: specificity', hl.ucddb_spec15, { ds: 'ucddb', protocol: 'external' })),
    h('a', { class: 'cue', href: '#night' }, 'See the night against the experts', h('span', { 'aria-hidden': 'true' }, ' ↓')));
}

/* ------------------------------------------------------------------ night chapter */
export function buildNightPanel(host, ctx) {
  const { pickerEl2, playBtn2, onScrub, onRange } = ctx;
  clear(host);
  const tlWrap = h('div', { class: 'tl' });
  const svg = s('svg', { class: 'tl-svg', role: 'img', 'aria-label': 'Timeline of one night' });
  tlWrap.append(svg);
  const range = h('input', { type: 'range', class: 'scrub', min: 0, max: 100, value: 0, step: 1, 'aria-label': 'Scrub through the night, minute by minute' });
  range.addEventListener('input', () => onRange(Number(range.value)));
  const readout = h('p', { class: 'readout', id: 'readout', 'aria-hidden': 'true' }, ' ');
  const legend = h('ul', { class: 'legend', 'aria-label': 'Legend' },
    h('li', null, h('i', { class: 'sw coral' }), 'Apnea (expert label) / model flag'),
    h('li', null, h('i', { class: 'sw hatch' }), 'Expert label unknown'),
    h('li', null, h('i', { class: 'sw saff' }), 'Abstained: signal too noisy'),
    h('li', null, h('i', { class: 'sw teal' }), 'Model P(apnea)'));
  const head = h('div', { class: 'ph' },
    h('div', null, h('h2', { id: 'night-h' }, 'Model vs expert, minute by minute'), h('p', { class: 'sub', id: 'night-sub' }, ' ')),
    h('div', { class: 'picker compact' }, h('label', { for: 'pick-night' }, 'Night'), pickerEl2, playBtn2));
  const left = h('div', { class: 'col-main' }, tlWrap, h('div', { class: 'ctrl' }, range), readout, legend);
  const ecgSvg = s('svg', { class: 'ecg', role: 'img', 'aria-label': 'ECG snippet' });
  const ecgTabs = h('div', { class: 'tabs', role: 'group', 'aria-label': 'ECG snippet kind' });
  const aside = h('aside', { class: 'col-side', 'aria-label': 'This night' },
    h('div', { id: 'night-summary' }), h('div', { class: 'ecg-box' }, h('h3', null, 'ECG, 30 s'), ecgTabs, ecgSvg, h('p', { class: 'cap', id: 'ecg-cap' }, ' ')));
  host.append(head, h('div', { class: 'grid-night' }, left, aside));
  return { svg, tlWrap, range, readout, ecgSvg, ecgTabs, sub: head.querySelector('#night-sub'), summary: aside.querySelector('#night-summary'), ecgCap: aside.querySelector('#ecg-cap') };
}

export function renderSummary(el, night, cohort, fixture) {
  clear(el);
  const sm = night.summary, ds = night.dataset;
  const pair = (a, b, unit) => h('div', { class: 'pair' },
    h('div', null, h('span', { class: 'k' }, 'Reference'), h('span', { class: 'v' }, num(a, 1))),
    h('div', null, h('span', { class: 'k' }, 'Nidra'), h('span', { class: 'v' }, num(b, 1))),
    h('span', { class: 'u' }, unit));
  if (sm.status === 'insufficient_signal') {
    el.append(h('h3', null, 'Nidra abstains'), h('p', { class: 'warn' }, `Too many noisy minutes (coverage ${num(sm.coverage * 100, 0)}%). Rather than guess, Nidra gives no estimate for this night.`));
  } else if (ds === 'ucddb') {
    el.append(h('h3', null, 'Apnea–hypopnea index'), pair(sm.ahi_ref, sm.ahi_hat, 'events/h'),
      h('p', { class: 'sevrow' }, sevChip(sm.severity_ref), h('span', { 'aria-hidden': 'true' }, ' → '), sevChip(sm.severity_hat)));
  } else {
    el.append(h('h3', null, 'Apnea-minutes per hour'), pair(sm.ami_ref, sm.ami_hat, 'apnea-min/h'),
      h('p', { class: 'note' }, 'Apnea-ECG has per-minute labels only, so no AHI is shown for it. This is not an AHI.'));
  }
  el.append(h('p', { class: 'ds-line' }, dsTag(ds, night.protocol), h('span', { class: 'note' }, ' single night: no CI.')));
  if (ds === 'ucddb' && cohort && !fixture) {
    el.append(h('p', { class: 'note' }, `Typical error across nights: MAE ${ciText(cohort.mae, 1)} events/h · UCDDB, n=${cohort.mae.n_clusters ?? 'scored'}.`));
  } else if (ds === 'ucddb' && cohort) {
    el.append(h('p', { class: 'note' }, 'Cohort error band hidden (fixture).'));
  }
  el.append(h('p', { class: 'note mm' }, `This night, minutes: accuracy ${num(sm.minute_accuracy, 2)} · sens ${num(sm.minute_sensitivity, 2)} · spec ${num(sm.minute_specificity, 2)}`,
    ` (${sm.n_minutes} min, coverage ${num(sm.coverage * 100, 0)}%).`));
}

/* ------------------------------------------------------------------ AHI chapter */
export function renderAhi(host, ahi, ctx) {
  const { manifest, fixture, selected, onSelect } = ctx;
  clear(host);
  const linked = new Set(manifest.nights.filter((n) => n.dataset === 'ucddb').map((n) => n.record_id));
  const svg = s('svg', { class: 'scatter', role: 'group', 'aria-label': 'Reference AHI versus Nidra estimate for each UCDDB record' });
  drawScatter(svg, ahi.records, { selected, linked, onSelect, ghost: fixture });
  const nOk = ahi.records.filter((r) => r.status === 'ok').length;
  const sc = ahi.screen15, ba = ahi.bland_altman;
  const n = ahi.mae.n_clusters;
  const stats = h('div', { class: 'stats col' },
    stat('AHI error (MAE)', ahi.mae, { dp: 1, unit: 'events/h', ds: 'ucddb', protocol: `E1, n=${nOk}` }),
    stat('Sensitivity, AHI ≥ 15', sc.sensitivity, { ds: 'ucddb', protocol: `E1, ${sc.tp} of ${sc.tp + sc.fn} caught` }),
    stat('Specificity, AHI ≥ 15', sc.specificity, { ds: 'ucddb', protocol: `E1, ${sc.tn} of ${sc.tn + sc.fp} cleared` }));
  const more = h('details', { class: 'more' }, h('summary', null, 'Agreement, severity classes, mapping'),
    h('div', { class: 'more-body' },
      stat('Bland–Altman bias', ba.bias, { dp: 1, unit: 'events/h', ds: 'ucddb', protocol: 'E1' }),
      h('p', { class: 'note' }, `95% limits of agreement for single nights: ${num(ba.loa_lo, 1)} to ${num(ba.loa_hi, 1)} events/h; proportional-bias slope ${num(ba.prop_bias_slope, 2)} (n=${ba.n}). UCDDB.`),
      stat('Linear-weighted kappa (4 classes)', ahi.severity.kappa_linear, { ds: 'ucddb', protocol: 'E1' }),
      confusionTable(ahi.severity),
      h('p', { class: 'note' }, `Recalibrated secondary MAE (leave-one-out on UCDDB): ${ciText(ahi.mae_recal, 1)} events/h. AMI→AHI mapping: ${ahi.mapping.source} (a=${num(ahi.mapping.a, 2)}, b=${num(ahi.mapping.b, 2)}).`)));
  host.append(
    h('div', { class: 'ph' }, h('div', null,
      h('h2', { id: 'ahi-h' }, 'AHI: Nidra vs the sleep lab'),
      h('p', { class: 'sub' }, `UCDDB only · external cohort · trained on Apnea-ECG, never on these people · ${nOk} scored, ${ahi.records.length - nOk} abstained (insufficient signal)`))),
    h('div', { class: 'grid-ahi' }, h('figure', { class: 'fig' }, svg, h('figcaption', null,
      'Each mark is one UCDDB record. Dashed lines: AHI = 15 events/h. Diamonds: reference ≥ 15 but Nidra < 15 (false reassurance). Triangles: no estimate.')),
    h('div', null, stats, more)));
}

/* ------------------------------------------------------------------ leaky vs honest */
export function renderLeaky(host, leak, ctx) {
  const { fixture } = ctx;
  clear(host);
  let metric = 'auroc';
  const svg = s('svg', { class: 'leaky', role: 'img', 'aria-label': 'Bar chart: leaky versus honest evaluation splits' });
  const tabs = h('div', { class: 'tabs', role: 'radiogroup', 'aria-label': 'Metric' });
  const redraw = () => {
    drawLeaky(svg, leak.protocols, metric, fixture);
    svg.setAttribute('aria-label', 'Bar chart of ' + metric + ' by split: ' + leak.protocols.map((p) => `${p.id} ${ciSpoken(p.metrics[metric])}`).join('; '));
    tabs.querySelectorAll('button').forEach((b) => b.setAttribute('aria-checked', String(b.dataset.m === metric)));
  };
  for (const [m, lbl] of [['auroc', 'AUROC'], ['sensitivity', 'Sensitivity'], ['specificity', 'Specificity'], ['accuracy', 'Accuracy']]) {
    tabs.append(h('button', { type: 'button', role: 'radio', 'data-m': m, 'aria-checked': m === metric ? 'true' : 'false', onclick: () => { metric = m; redraw(); } }, lbl));
  }
  const gap = leak.gaps.find((g) => g.metric === 'auroc' && g.from === 'L1') || leak.gaps[0];
  const gapBlock = fixture
    ? h('p', { class: 'fx-note' }, h('strong', null, 'Gap statement hidden.'), ' Development fixture: no result is claimed.')
    : h('div', { class: 'gap' }, h('span', { class: 'k' }, `AUROC gap, ${gap.from} minus ${gap.to}`), h('span', { class: 'big' }, num(gap.ci.point, 2)),
      h('span', { class: 'ci' }, `95% CI ${num(gap.ci.lo, 2)}${DASH}${num(gap.ci.hi, 2)}`), h('span', { class: 'ds' }, `Apnea-ECG · ${leak.n_records} records, ${leak.n_subject_groups} subject groups`));
  const why = h('dl', { class: 'why' }, leak.protocols.map((p) => [
    h('dt', null, h('i', { class: 'sw ' + (p.leaks ? 'coral' : 'teal') }), `${p.id} · ${p.name}`, h('span', { class: 'tag ' + (p.leaks ? 'leak' : 'honest') }, p.leaks ? 'leaks' : 'honest')),
    h('dd', null, p.why)]));
  host.append(
    h('div', { class: 'ph' }, h('div', null, h('h2', { id: 'leaky-h' }, 'Leaky split vs Honest split'),
      h('p', { class: 'sub' }, 'Same model, same features, same data. Only the way people are divided between training and test changes.'))),
    h('div', { class: 'grid-leaky' },
      h('div', null, gapBlock, why),
      h('div', { class: 'fig' }, tabs, svg, h('p', { class: 'cap' }, `Apnea-ECG · ${leak.n_records} records · ${leak.n_minutes.toLocaleString('en-US')} minutes. Bars: point estimate; whiskers: 95% CI (cluster bootstrap over people).`))));
  redraw();
  return { replay() { svg.classList.remove('grow'); void svg.getBoundingClientRect(); svg.classList.add('grow'); } };
}

/* ------------------------------------------------------------------ failures */
const DIR_LABEL = { false_reassurance: 'False reassurance', false_alarm: 'False alarm' };
export function renderFailures(host, fails, ctx) {
  const { manifest, onOpen } = ctx;
  clear(host);
  const order = (c) => (c.direction === 'false_reassurance' ? 0 : c.direction === 'false_alarm' ? 1 : 2);
  const cases = [...fails.cases].sort((a, b) => order(a) - order(b));
  const have = new Set(manifest.nights.map((n) => n.record_id));
  const list = h('ul', { class: 'cards', tabindex: 0, 'aria-label': 'Failure cases' }, cases.map((c) => h('li', { class: 'card' + (c.direction === 'false_reassurance' ? ' red' : '') },
    h('div', { class: 'card-top' }, c.direction ? h('span', { class: 'badge ' + c.direction }, DIR_LABEL[c.direction]) : h('span', { class: 'badge other' }, 'Other failure'),
      c.codes.map((k) => h('span', { class: 'code', title: fails.codes[k] || k }, k))),
    h('h3', null, c.record_id),
    h('p', { class: 'ds-line' }, dsTag(c.dataset, c.protocol)),
    c.dataset === 'ucddb'
      ? h('p', { class: 'nums' }, c.ahi_hat == null ? `Reference ${num(c.ahi_ref, 1)} events/h → Nidra abstained` : `Reference ${num(c.ahi_ref, 1)} → Nidra ${num(c.ahi_hat, 1)} events/h`)
      : h('p', { class: 'nums' }, 'Per-minute labels only; no AHI.'),
    h('p', { class: 'codes-txt' }, c.codes.map((k) => `${k}: ${fails.codes[k] || ''}`).join(' · ')),
    h('p', { class: 'expl' }, c.explanation),
    c.night_file && have.has(c.record_id) ? h('button', { type: 'button', class: 'btn', onclick: () => onOpen(c.record_id) }, 'Show this night') : null)));
  host.append(h('div', { class: 'ph' }, h('div', null, h('h2', { id: 'fail-h' }, 'Where it fails'),
    h('p', { class: 'sub' }, 'Shown, not hidden. Every false reassurance (a person with AHI ≥ 15 that Nidra clears) is listed first.'))),
  cases.length ? list : h('p', { class: 'warn' }, 'No failure cases are listed in this export. Check results/failures.json before trusting that.'));
}

/* ------------------------------------------------------------------ limits / provenance */
export function renderProvenance(host, manifest, fixture) {
  clear(host);
  const e = manifest.envelope;
  host.append(h('h3', null, 'Provenance'),
    h('p', { class: 'mono sm' }, `data_source=${e.data_source} · dataset=${Array.isArray(e.dataset) ? e.dataset.join('+') : e.dataset} · commit=${String(e.git_commit).slice(0, 10)}${e.git_dirty ? ' (dirty)' : ''} · protocol frozen at ${manifest.protocol_commit} · config ${String(e.config_hash).slice(0, 12)} · ${e.created_utc}`),
    h('ul', { class: 'attr' }, manifest.attribution.map((a) => h('li', null, a))));
  if (!fixture) {
    host.append(h('h3', null, 'Pre-registered bars (our own, not a regulatory standard)'),
      h('ul', { class: 'crit' }, manifest.criteria.map((c) => h('li', null, h('span', { class: 'tag ' + (c.status === 'MET' ? 'honest' : c.status === 'NOT MET' ? 'leak' : 'na') }, c.status), ` ${c.id}: ${c.text}`, c.value != null ? ` (observed ${num(c.value, 3)})` : ''))));
  }
}
