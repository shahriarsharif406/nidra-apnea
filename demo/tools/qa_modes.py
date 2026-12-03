"""QA of fallback modes: no WebGL, reduced motion, keyboard. Prints console problems; saves shots to demo/_qa/."""
from playwright.sync_api import sync_playwright
OUT='/home/claude/nidra-apnea/demo/_qa'; URL='http://localhost:8765/index.html'
with sync_playwright() as p:
    b = p.chromium.launch(args=['--disable-gpu','--disable-webgl','--disable-3d-apis'])
    pg = b.new_page(viewport={'width':1280,'height':800}); logs=[]
    pg.on('console', lambda m: logs.append(m.type+': '+m.text)); pg.on('pageerror', lambda e: logs.append('pageerror: '+str(e)))
    pg.goto(URL); pg.wait_for_timeout(2500)
    print('no-webgl body class:', pg.evaluate('document.body.className')); pg.screenshot(path=f'{OUT}/nowebgl_hero.png'); print(logs); b.close()
    b = p.chromium.launch(args=['--use-angle=swiftshader','--use-gl=angle','--enable-unsafe-swiftshader'])
    ctx = b.new_context(viewport={'width':1280,'height':800}, reduced_motion='reduce'); pg = ctx.new_page(); logs=[]
    pg.on('pageerror', lambda e: logs.append(str(e))); pg.goto(URL); pg.wait_for_timeout(3000)
    m1 = pg.inner_text('#readout'); pg.wait_for_timeout(1500); m2 = pg.inner_text('#readout')
    print('reduced-motion: playback static:', m1 == m2, '| playing label:', pg.inner_text('.play'))
    pg.keyboard.press('Tab'); print('first tab focus:', pg.evaluate('document.activeElement.textContent.trim()'))
    pg.focus('.scrub'); pg.keyboard.press('ArrowRight'); pg.keyboard.press('ArrowRight'); print('scrub ->', pg.inner_text('#readout')[:40]); pg.screenshot(path=f'{OUT}/reduced_night.png'); print(logs); b.close()
