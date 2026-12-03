# Nidra demo (static site)

Plain ES modules, no build step. Three.js r187 and the fonts (Fraunces, Space Grotesk, JetBrains Mono; OFL) are
self-hosted in `vendor/` and `assets/fonts/`, so nothing is fetched from a CDN. Works under a GitHub Pages sub-path
because every fetch is resolved relative to the demo root (`import.meta.url`).

## Run locally
    python3 -m http.server -d demo 8000      # then open http://localhost:8000/
(`file://` does not work: browsers block module imports and `fetch`.)

## Data loading and the honesty guard
`js/data.js` reads `data/manifest.json` first, then nights/other files lazily (contract: `docs/DATA_CONTRACT.md` §3).
Lookup order: `?data=<relative/dir>` (dev only), `data/`, `data-fixture/`.
The page enters **DEVELOPMENT FIXTURE mode** (full-width banner, headline numbers/gap/criteria hidden, charts greyed
and watermarked) whenever any loaded file has `envelope.data_source != "physionet"`, a manifest has
`synthetic_watermark != false`, or the data came from anywhere but `data/`. Apnea-ECG nights only ever show
apnea-minutes/hour (an AHI on an Apnea-ECG night is dropped at load).

`data-fixture/` is invented data for UI work (`python3 demo/tools/make_fixture.py` regenerates it and validates it
against `docs/schemas/`). Do not deploy it as results.

## Swap in real data
1. `python -m nidra.run_all --config configs/default.yaml` (real PhysioNet run).
2. `python scripts/check_results_provenance.py results demo/data`
3. Make sure the real export is in `demo/data/` (manifest.json, leakage.json, ahi_ucddb.json, calibration.json,
   failures.json, nights/*.json). Reload: banner gone, headline chips appear.
`demo/data_synthetic/` (pipeline smoke output) can be previewed with `?data=data_synthetic`; it will show the banner.

## Deploy to GitHub Pages
Publish the `demo/` folder (not Cloudflare). Either a workflow that uploads `demo/` with `actions/upload-pages-artifact`
+ `actions/deploy-pages`, or Settings > Pages > branch `main`, folder `/demo` if the repo layout allows. Do not
publish `demo/_qa/` or `demo/data-fixture/` unless you want the fixture reachable.

## Accessibility / performance notes
Skip link, keyboard-operable picker, scrubber (arrow keys), tabs and failure cards; visible focus ring; text >= 4.5:1;
`prefers-reduced-motion` = no autoplay, no intro glide, static sea frames; no WebGL2 = still image (`assets/sea-fallback.svg`)
and all data panels unchanged. 3D is lazy-loaded after the first data render, pixel ratio capped and reduced
adaptively below ~40 fps, sea mesh <= 19k vertices (12k on small screens), render loop pauses on hidden tabs.
`demo/tools/qa_shots.py` and `qa_modes.py` (Playwright) write screenshots to `demo/_qa/`.
