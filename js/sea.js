// Realistic dusk-to-dawn sea. Shader-based Gerstner swell + sky dome with stars, moon and horizon glow.
// Swell amplitude = the model's breathing probability for the selected night/minute (flat sea = flagged apnea).
// Loaded lazily (dynamic import) so the first paint never waits for 1.4 MB of three.js.
import * as THREE from '../vendor/three.module.js';

const col = (hex) => new THREE.Color(hex);
const KEYS = [ // time-of-night keyframes: zenith, horizon, glow, light direction, star visibility, light strength
  { p: 0.00, zen: '#0F5666', hor: '#FF9A4D', glow: '#FF7A3A', light: [0.34, 0.040, -1], stars: 0.15, ls: 1.0, deep: '#0C6470' },
  { p: 0.22, zen: '#0A3F4C', hor: '#E8704F', glow: '#FF6A4A', light: [0.30, 0.020, -1], stars: 0.70, ls: 0.7, deep: '#0A515C' },
  { p: 0.55, zen: '#052A33', hor: '#17727A', glow: '#BFEBE3', light: [-0.35, 0.34, -1], stars: 1.00, ls: 0.55, deep: '#07404B' },
  { p: 0.82, zen: '#0A4351', hor: '#F08A5A', glow: '#FFB070', light: [-0.30, 0.030, -1], stars: 0.45, ls: 0.8, deep: '#0C5E69' },
  { p: 1.00, zen: '#1B7C86', hor: '#FFB86B', glow: '#FFC970', light: [-0.28, 0.060, -1], stars: 0.04, ls: 1.0, deep: '#118089' },
];
const tmpA = new THREE.Color(), tmpB = new THREE.Color();
function keyAt(p) {
  let i = 0; while (i < KEYS.length - 2 && p > KEYS[i + 1].p) i++;
  const a = KEYS[i], b = KEYS[i + 1], t = Math.min(1, Math.max(0, (p - a.p) / (b.p - a.p))), e = t * t * (3 - 2 * t);
  const mix = (ka) => tmpA.set(a[ka]).lerp(tmpB.set(b[ka]), e).clone();
  return {
    zen: mix('zen'), hor: mix('hor'), glow: mix('glow'), deep: mix('deep'),
    light: new THREE.Vector3(...a.light).lerp(new THREE.Vector3(...b.light), e).normalize(),
    stars: a.stars + (b.stars - a.stars) * e, ls: a.ls + (b.ls - a.ls) * e,
  };
}

const SKY_GLSL = /* glsl */`
uniform vec3 uZenith; uniform vec3 uHorizon; uniform vec3 uGlow; uniform vec3 uLight; uniform float uStars; uniform float uTime; uniform float uLS;
float hash31(vec3 p){ p = fract(p*0.3183099 + .1); p *= 17.0; return fract(p.x*p.y*p.z*(p.x+p.y+p.z)); }
float vnoise(vec3 x){ vec3 i=floor(x), f=fract(x); f=f*f*(3.-2.*f);
  return mix(mix(mix(hash31(i),hash31(i+vec3(1,0,0)),f.x),mix(hash31(i+vec3(0,1,0)),hash31(i+vec3(1,1,0)),f.x),f.y),
             mix(mix(hash31(i+vec3(0,0,1)),hash31(i+vec3(1,0,1)),f.x),mix(hash31(i+vec3(0,1,1)),hash31(i+vec3(1,1,1)),f.x),f.y),f.z); }
vec3 skyCol(vec3 d){
  float hgt = clamp(d.y, 0.0, 1.0);
  float tz = smoothstep(0.0, 0.55, hgt);
  vec3 c = mix(uHorizon, uZenith, pow(tz, 0.8));
  float sd = max(dot(d, normalize(uLight)), 0.0);
  c += uGlow * (pow(sd, 14.0)*0.22 + pow(sd, 90.0)*0.45 + pow(sd, 1400.0)*2.2*uLS) * (1.0 - hgt*0.6);
  c += uGlow * 0.10 * exp(-abs(d.y)*16.0) * uLS;
  // stars (cell hash on the unit sphere), fading with uStars and toward the horizon
  vec3 sp = d*170.0; vec3 id = floor(sp); vec3 f = fract(sp) - 0.5;
  float r = hash31(id), mag = hash31(id + 7.7);
  float star = step(0.9972, r) * smoothstep(0.30, 0.0, length(f)) * (0.35 + 0.65*mag);
  float tw = 0.75 + 0.25*sin(uTime*1.7 + r*400.0);
  c += vec3(1.0, 0.96, 0.88) * star * tw * uStars * smoothstep(0.03, 0.30, d.y) * 1.6;
  // faint milky band
  float band = exp(-pow(dot(d, normalize(vec3(0.35, 0.55, -0.75))), 2.0) * 22.0);
  float cloud = vnoise(d*7.0) * 0.6 + vnoise(d*19.0) * 0.4;
  c += vec3(0.55, 0.85, 0.85) * band * cloud * 0.10 * uStars * smoothstep(0.05, 0.4, d.y);
  return c;
}`;

const SKY_VS = /* glsl */`varying vec3 vDir; void main(){ vDir = normalize(position); vec4 p = modelViewMatrix*vec4(position,1.0); gl_Position = projectionMatrix*p; gl_Position.z = gl_Position.w; }`;
const SKY_FS = /* glsl */`varying vec3 vDir; ${SKY_GLSL}
void main(){ vec3 d = normalize(vDir); vec3 c = skyCol(d);
  // below-horizon floor so the dome never shows a seam where the sea mesh ends
  c = mix(c, uHorizon*0.9, smoothstep(0.0, -0.08, d.y));
  gl_FragColor = vec4(pow(max(c, vec3(0.0)), vec3(1.22)) * 0.95, 1.0);
  #include <colorspace_fragment>
}`;

const WATER_VS = /* glsl */`
uniform float uTime; uniform float uAmp;
varying vec3 vWorld; varying vec3 vN; varying float vH;
const int NW = 6;
void main(){
  vec3 p = position;
  float dist = length(p.xz);
  // wave table: direction angle, wavelength, amplitude, steepness
  float ang[NW] = float[NW](0.12, -0.45, 0.65, -0.90, 1.25, 0.30);
  float len[NW] = float[NW](46.0, 27.0, 16.0, 9.5, 5.4, 3.1);
  float amp[NW] = float[NW](0.62, 0.38, 0.22, 0.12, 0.060, 0.030);
  float stp[NW] = float[NW](0.55, 0.50, 0.45, 0.40, 0.30, 0.25);
  vec3 q = vec3(p.x, 0.0, p.z); float dydx = 0.0, dydz = 0.0, hh = 0.0;
  for (int i = 0; i < NW; i++){
    vec2 d = vec2(sin(ang[i]), -cos(ang[i]));
    float k = 6.2831853 / len[i];
    float w = sqrt(9.81 * k) * 0.55;                      // deep-water dispersion (slowed for calm cinematic swell)
    float fade = (i >= 4) ? smoothstep(140.0, 25.0, dist) : 1.0;   // tame aliasing of short waves in the distance
    float a = amp[i] * mix(0.14, 1.0, uAmp) * fade;       // 0.14 floor: a "flat" sea still has ripples
    float ph = k * dot(d, p.xz) - w * uTime;
    float s = sin(ph), c = cos(ph);
    hh += a * s;
    q.xz += stp[i] * a * d * c;                           // Gerstner horizontal motion -> sharper crests
    dydx += a * k * d.x * c; dydz += a * k * d.y * c;
  }
  q.y = hh;
  vH = hh;
  vN = normalize(vec3(-dydx, 1.0, -dydz));
  vec4 wp = modelMatrix * vec4(q, 1.0);
  vWorld = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}`;
const WATER_FS = /* glsl */`
uniform vec3 uDeep; uniform vec3 uScatter; uniform float uAmp; uniform float uGlitter; uniform vec3 uTint;
varying vec3 vWorld; varying vec3 vN; varying float vH;
${SKY_GLSL}
void main(){
  vec3 V = normalize(cameraPosition - vWorld);
  float dist = length(cameraPosition - vWorld);
  // fine ripple normal (cheap, distance-faded), so glitter breaks up naturally
  vec2 u = vWorld.xz;
  float t = uTime;
  vec2 rip = vec2(sin(u.x*1.9 + u.y*0.7 + t*0.9) + sin(u.x*3.3 - u.y*1.7 - t*1.3), cos(u.y*2.3 - u.x*0.9 + t*1.1) + cos(u.y*4.1 + u.x*1.3 - t*0.8)) * 0.018;
  rip *= smoothstep(160.0, 10.0, dist) * mix(0.5, 1.0, uAmp);
  vec3 N = normalize(vN + vec3(rip.x, 0.0, rip.y));
  float ndv = max(dot(N, V), 0.0);
  float fres = 0.05 + 0.95 * pow(1.0 - ndv, 5.0);
  vec3 R = reflect(-V, N); R.y = abs(R.y);
  vec3 refl = skyCol(R);
  float crest = smoothstep(-0.25, 0.9, vH);
  vec3 body = mix(uDeep, uScatter, crest * 0.60 + 0.12 + pow(1.0 - ndv, 2.0) * 0.18);
  body += refl * 0.22;                                    // sky-lit body colour
  vec3 c = mix(body, refl, fres);
  // sun / moon glitter
  vec3 L = normalize(uLight); vec3 Hh = normalize(L + V);
  float spec = pow(max(dot(N, Hh), 0.0), 380.0) * 3.0 + pow(max(dot(N, Hh), 0.0), 40.0) * 0.18;
  c += uGlow * spec * uGlitter * uLS * smoothstep(0.0, 0.2, L.y + 0.1);
  // state tint (very subtle): coral when flagged, saffron when abstained, teal otherwise
  c = mix(c, c * uTint, 0.10);
  // distance fog -> exactly the sky colour behind the horizon (no seam)
  float fog = 1.0 - exp(-dist * 0.0105);
  vec3 fogCol = skyCol(normalize(vec3(-V.x, 0.012, -V.z)));
  c = mix(c, fogCol, clamp(fog, 0.0, 1.0));
  gl_FragColor = vec4(pow(max(c, vec3(0.0)), vec3(1.22)) * 0.95, 1.0);
  #include <colorspace_fragment>
}`;

function seaGeometry(rings, segs) {
  // polar grid, log-spaced radii: dense near the camera, sparse at the horizon; forward arc only (capped geometry)
  const arc = Math.PI * 1.15, r0 = 1.2, r1 = 1100;
  const pos = new Float32Array((rings + 1) * (segs + 1) * 3), idx = [];
  let o = 0;
  for (let i = 0; i <= rings; i++) {
    const r = r0 * Math.pow(r1 / r0, i / rings);
    for (let j = 0; j <= segs; j++) {
      const a = -arc / 2 + (j / segs) * arc;
      pos[o++] = Math.sin(a) * r; pos[o++] = 0; pos[o++] = -Math.cos(a) * r;
    }
  }
  for (let i = 0; i < rings; i++) for (let j = 0; j < segs; j++) {
    const a = i * (segs + 1) + j, b = a + segs + 1;
    idx.push(a, b, a + 1, b, b + 1, a + 1);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setIndex(idx);
  g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 2000);
  return g;
}

export function createSea(canvas, opts = {}) {
  const reduced = !!opts.reducedMotion, small = !!opts.lowPower;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: !small, alpha: false, powerPreference: 'high-performance' });
  const gl = renderer.getContext();
  if (!gl) throw new Error('no webgl context');
  let pr = Math.min(window.devicePixelRatio || 1, small ? 1.5 : 1.75);
  renderer.setPixelRatio(pr);
  renderer.setClearColor(0x062a33, 1);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 3000);
  const CAM_Y = 2.4; camera.position.set(0, CAM_Y, 0);

  const shared = {
    uZenith: { value: col('#0F5666') }, uHorizon: { value: col('#FF9A4D') }, uGlow: { value: col('#FF7A3A') },
    uLight: { value: new THREE.Vector3(0.3, 0.04, -1).normalize() }, uStars: { value: 0.2 }, uTime: { value: 0 }, uLS: { value: 1 },
  };
  const sky = new THREE.Mesh(new THREE.SphereGeometry(900, 48, 32),
    new THREE.ShaderMaterial({ uniforms: shared, vertexShader: SKY_VS, fragmentShader: SKY_FS, side: THREE.BackSide, depthWrite: false, depthTest: false }));
  sky.renderOrder = -2; sky.frustumCulled = false; scene.add(sky);

  const water = new THREE.Mesh(seaGeometry(small ? 70 : 110, small ? 110 : 170),
    new THREE.ShaderMaterial({
      uniforms: { ...shared, uAmp: { value: 1 }, uDeep: { value: col('#073B45') }, uScatter: { value: col('#1FD9C4') }, uGlitter: { value: 1 }, uTint: { value: col('#9FFFF0') } },
      vertexShader: WATER_VS, fragmentShader: WATER_FS, side: THREE.DoubleSide,
    }));
  water.frustumCulled = false; scene.add(water);

  /* ECG ribbon floating above the water (a real snippet from the selected night; additive glow) */
  const ECG_N = 360, RIB_W = 11, RIB_H = 1.5;
  const ribPos = new Float32Array(ECG_N * 2 * 3), ribIdx = [];
  for (let i = 0; i < ECG_N - 1; i++) { const a = i * 2; ribIdx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
  const ribGeo = new THREE.BufferGeometry();
  ribGeo.setAttribute('position', new THREE.BufferAttribute(ribPos, 3)); ribGeo.setIndex(ribIdx);
  const ribCore = new THREE.Mesh(ribGeo, new THREE.MeshBasicMaterial({ color: 0x7FF5E6, transparent: true, opacity: 1, depthWrite: false, side: THREE.DoubleSide }));
  const ribGeo2 = ribGeo.clone();
  const ribGlow = new THREE.Mesh(ribGeo2, new THREE.MeshBasicMaterial({ color: 0x06303A, transparent: true, opacity: 0.55, depthWrite: false, side: THREE.DoubleSide }));
  const ribbon = new THREE.Group(); ribbon.add(ribGlow, ribCore); ribbon.position.set(0, CAM_Y + 1.5, -15); scene.add(ribbon);
  let ecg = new Float32Array(ECG_N).fill(0);
  function writeRibbon(reveal) {
    const n = Math.max(2, Math.floor(ECG_N * reveal));
    for (const geo of [ribGeo, ribGeo2]) {
      const w = geo === ribGeo ? 0.075 : 0.15, P = geo.attributes.position.array;
      for (let i = 0; i < ECG_N; i++) {
        const x = (i / (ECG_N - 1) - 0.5) * RIB_W, y = ecg[i] * RIB_H;
        const vis = i < n ? 1 : 0; // unrevealed points collapse onto the last visible one
        const k = Math.min(i, n - 1), xx = (k / (ECG_N - 1) - 0.5) * RIB_W, yy = ecg[k] * RIB_H;
        const X = vis ? x : xx, Y = vis ? y : yy;
        P[i * 6] = X; P[i * 6 + 1] = Y - w; P[i * 6 + 2] = 0; P[i * 6 + 3] = X; P[i * 6 + 4] = Y + w; P[i * 6 + 5] = 0;
      }
      geo.attributes.position.needsUpdate = true;
    }
  }
  const state = {
    ampTarget: 1, amp: 1, status: 'ok', progress: 0.12, progTarget: 0.12, scroll: 0, intro: reduced ? 1 : 0, reveal: reduced ? 1 : 0,
    tint: new THREE.Color('#9FFFF0'), tintTarget: new THREE.Color('#9FFFF0'), ribCol: new THREE.Color(0x7FF5E6), ribTarget: new THREE.Color(0x7FF5E6),
  };
  const STATUS = { ok: ['#9FFFF0', 0x7FF5E6, 0x0FB5A6], flag: ['#FF9C8F', 0xFF8A7D, 0xFF5A4D], abstain: ['#FFE08A', 0xFFD36B, 0xFFB627] };

  function resize() {
    const w = canvas.clientWidth || window.innerWidth, h = canvas.clientHeight || window.innerHeight;
    renderer.setSize(w, h, false); camera.aspect = w / h;
    // keep the framing roughly constant on tall (mobile) screens
    camera.fov = w / h < 0.8 ? 62 : 50; camera.updateProjectionMatrix();
    ribbon.scale.setScalar(Math.min(1, Math.max(0.55, (w / h) / 1.6)));
  }
  resize();

  let time = reduced ? 14 : 0, last = performance.now(), running = false, raf = 0, slow = 0, frames = 0, fpsT = performance.now();
  const perf = { fps: 0, pr };
  window.__nidraPerf = perf;

  function applyKey() {
    const k = keyAt(state.progress);
    shared.uZenith.value.copy(k.zen); shared.uHorizon.value.copy(k.hor); shared.uGlow.value.copy(k.glow);
    shared.uLight.value.copy(k.light); shared.uStars.value = k.stars; shared.uLS.value = k.ls;
    water.material.uniforms.uDeep.value.copy(k.deep);
  }
  function frame(now, force) {
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    time += reduced ? 0 : dt;
    shared.uTime.value = time;
    const sm = 1 - Math.exp(-dt * (reduced ? 40 : 2.2));
    state.amp += (state.ampTarget - state.amp) * (force ? 1 : sm);
    state.progress += (state.progTarget - state.progress) * (force ? 1 : 1 - Math.exp(-dt * 2.0));
    state.tint.lerp(state.tintTarget, force ? 1 : sm); state.ribCol.lerp(state.ribTarget, force ? 1 : sm);
    if (!reduced && state.intro < 1) state.intro = Math.min(1, state.intro + dt / 6.0);
    if (!reduced && state.reveal < 1 && state.intro > 0.45) state.reveal = Math.min(1, state.reveal + dt / 3.2);
    water.material.uniforms.uAmp.value = state.amp;
    water.material.uniforms.uTint.value.copy(state.tint);
    water.material.uniforms.uGlitter.value = 0.55 + 0.45 * state.amp;
    ribCore.material.color.copy(state.ribCol);
    applyKey();
    // camera: stars -> sea glide (hero moment), then slow scroll-linked tilt
    const e = state.intro, ez = e * e * (3 - 2 * e);
    const base = -0.085 - 0.07 * Math.sin(Math.PI * Math.min(1, state.scroll));
    const pitch = base + (1 - ez) * 0.62;
    camera.rotation.set(pitch, reduced ? 0 : Math.sin(time * 0.11) * 0.012, reduced ? 0 : Math.sin(time * 0.17) * 0.004, 'YXZ');
    camera.position.y = CAM_Y + (reduced ? 0 : Math.sin(time * 0.35) * 0.05);
    ribbon.position.y = CAM_Y + 1.5 + (reduced ? 0 : Math.sin(time * 0.5) * 0.04);
    writeRibbon(ez > 0.01 || reduced ? Math.max(state.reveal, reduced ? 1 : 0) : 0);
    renderer.render(scene, camera);
    // lightweight adaptive resolution (60 fps target): back off if frames are consistently slow
    if (!force) {
      frames++;
      if (now - fpsT > 1000) { perf.fps = Math.round((frames * 1000) / (now - fpsT)); frames = 0; fpsT = now;
        if (perf.fps && perf.fps < 40) slow++; else slow = Math.max(0, slow - 1);
        if (slow >= 2 && pr > 0.7) { pr = Math.max(0.7, pr * 0.8); renderer.setPixelRatio(pr); resize(); slow = 0; perf.pr = pr; } }
    }
  }
  function loop(now) { if (!running) return; frame(now); raf = requestAnimationFrame(loop); }
  const onVis = () => { if (document.hidden) stop(); else if (!reduced) start(); };
  function start() { if (running || reduced) return; running = true; last = performance.now(); raf = requestAnimationFrame(loop); }
  function stop() { running = false; cancelAnimationFrame(raf); }
  const once = () => { frame(performance.now(), true); };
  document.addEventListener('visibilitychange', onVis);
  canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); stop(); opts.onLost && opts.onLost(); });
  window.addEventListener('resize', () => { resize(); if (reduced) once(); });

  setEcg(null);
  function setEcg(mv) {
    const out = new Float32Array(ECG_N);
    if (mv && mv.length > 8) {
      mv = mv.slice(0, 800); // ~8 s of the snippet keeps the ribbon legible (about 9 beats)
      let lo = Infinity, hi = -Infinity; for (const v of mv) { if (v < lo) lo = v; if (v > hi) hi = v; }
      const mid = (lo + hi) / 2, sc = 1 / ((hi - lo) / 2 || 1);
      for (let i = 0; i < ECG_N; i++) out[i] = (mv[Math.floor((i / (ECG_N - 1)) * (mv.length - 1))] - mid) * sc * 0.5;
    }
    ecg = out; state.reveal = reduced ? 1 : Math.min(state.reveal, 0.35); if (reduced) once();
  }
  return {
    start, stop, once,
    /** amp01: breathing probability (1 = calm swell, 0 = flat); status: ok | flag | abstain */
    set({ breathing, status }) {
      if (breathing != null) state.ampTarget = Math.min(1, Math.max(0, breathing));
      if (status && STATUS[status] && status !== state.status) {
        state.status = status; const [t, r] = STATUS[status];
        state.tintTarget.set(t); state.ribTarget.set(r);
        
      }
      if (reduced) once();
    },
    setScroll(p) { state.scroll = p; state.progTarget = Math.min(1, 0.12 + 0.88 * Math.max(0, p)); if (reduced) once(); },
    setEcg,
    resize,
    dispose() { stop(); renderer.dispose(); },
    perf,
  };
}
