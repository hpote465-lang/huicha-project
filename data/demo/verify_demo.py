# 验证真实回放：图片加载、标注框、轮播、切换数据源
import pathlib
from playwright.sync_api import sync_playwright

CONSOLE = pathlib.Path(r"D:\huicha-project\.git\ui-design-runs\前端页面优化-20261201-202828-41f3\console")
with sync_playwright() as pw:
    b = pw.chromium.launch()
    pg = b.new_page(viewport={"width": 1440, "height": 900})
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(CONSOLE.as_uri() + "/index.html")
    pg.wait_for_timeout(1200)
    print("demo count:", pg.evaluate("window.__DEMO_DATA__.length"))
    for step in (0, 5, 17):
        pg.evaluate(f"()=>{{demoIdx={step};renderDemo({step});}}")
        pg.wait_for_timeout(600)
        info = pg.evaluate("""()=>({src:document.querySelector('#liveImg').currentSrc.split('/').pop(),
            w:document.querySelector('#liveImg').naturalWidth,
            boxes:document.querySelectorAll('#overlaySvg rect').length,
            hud:document.querySelector('#hudSrc').textContent})""")
        print(step, info, flush=True)
        pg.screenshot(path=str(CONSOLE / f"shots-v2/demo-{step}.png"))
    # 切到本机摄像头再切回，确认恢复与重启
    pg.eval_on_selector('[data-chip="src"]:nth-of-type(3)', "c=>c.click()")
    pg.wait_for_timeout(300)
    print("after cam:", pg.evaluate("document.querySelector('#hudSrc').textContent"))
    pg.eval_on_selector('[data-chip="src"]:nth-of-type(1)', "c=>c.click()")
    pg.wait_for_timeout(300)
    print("back to demo:", pg.evaluate("document.querySelector('#hudSrc').textContent"))
    print("JS errors:", errs)
    b.close()
