"""Render screenshots from the synthetic app; does not inspect a deployment."""
from pathlib import Path
import tempfile
import threading
from playwright.sync_api import sync_playwright
from compute_scheduler.monitor.server import make_server


def main():
    output = Path(__file__).resolve().parents[1] / 'docs' / 'screenshots'
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as root:
        server = make_server(Path(root)/'unused.json',root,True,0)
        thread = threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True,args=['--no-sandbox','--disable-dev-shm-usage','--disable-gpu'])
                for size,width,height in [('desktop',1440,1080),('mobile',390,844)]:
                    page = browser.new_page(viewport={'width':width,'height':height})
                    errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
                    page.goto(f'http://127.0.0.1:{server.server_port}')
                    page.wait_for_selector('#machines .gpu')
                    for theme in ('light','dark'):
                        page.evaluate('(dark)=>document.body.classList.toggle("dark",dark)',theme=='dark')
                        for tab in ('overview','timeline','rules'):
                            page.locator(f'[data-tab="{tab}"]').click()
                            if tab=='rules':page.wait_for_selector('#policy-machines .card')
                            if tab=='timeline':page.wait_for_selector('.lane')
                            page.wait_for_timeout(100)
                            suffix='' if theme=='light' else '-dark'
                            page.screenshot(path=str(output/f'{tab}-{size}{suffix}.png'),full_page=True)
                    page.locator('#lang').click()
                    page.screenshot(path=str(output/f'rules-{size}-zh.png'),full_page=True)
                    assert not errors,errors
                    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                    page.close()
                browser.close()
        finally:
            server.shutdown();server.server_close();thread.join()
    print(f'Generated synthetic screenshots in {output.name}')


if __name__=='__main__':main()
