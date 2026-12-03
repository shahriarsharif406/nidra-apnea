"""Visual QA: screenshots + console errors. Usage: python3 demo/tools/qa_shots.py [url] [outdir]  (needs playwright+chromium)."""
import sys, json
from playwright.sync_api import sync_playwright
URL = sys.argv[1] if len(sys.argv) > 1 else 'http://localhost:8765/index.html'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/home/claude/nidra-apnea/demo/_qa'
ARGS = ['--use-angle=swiftshader', '--use-gl=angle', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--enable-webgl']
SECS = ['hero', 'night', 'ahi', 'leaky', 'failures', 'limits']
with sync_playwright() as p:
    b = p.chromium.launch(args=ARGS)
    for name, vp, mobile in [('desktop', (1440, 900), False), ('mobile', (390, 844), True)]:
        ctx = b.new_context(viewport={'width': vp[0], 'height': vp[1]}, device_scale_factor=1, is_mobile=mobile, has_touch=mobile)
        pg = ctx.new_page(); logs = []
        pg.on('console', lambda m: logs.append(f'{m.type}: {m.text}'))
        pg.on('pageerror', lambda e: logs.append(f'pageerror: {e}'))
        pg.goto(URL); pg.wait_for_timeout(5500)
        for sid in SECS:
            pg.evaluate(f"document.getElementById('{sid}').scrollIntoView({{behavior:'instant', block:'start'}})")
            pg.wait_for_timeout(1800 if sid != 'hero' else 200)
            # scroll so the panel is bottom-aligned in view like a reader would see it
            pg.evaluate(f"(()=>{{const s=document.getElementById('{sid}');window.scrollTo(0, s.offsetTop + s.offsetHeight - innerHeight)}})()")
            pg.wait_for_timeout(1500)
            pg.screenshot(path=f'{OUT}/{name}_{sid}.png')
        info = pg.evaluate("({gl: document.body.className, fps: window.__nidraPerf, w: document.documentElement.scrollWidth, iw: innerWidth})")
        print(name, json.dumps(info)); print('\n'.join(logs) or '(no console messages)')
        ctx.close()
    b.close()
