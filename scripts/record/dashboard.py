"""The dashboard, used with the mouse."""
import contextlib
import html
import threading
import time

import gif

from x_sched.panel import server

WIDTH, HEIGHT = 1280, 780
AT = 22, 52                                              # where the page is in the picture of the window
HALF = 900                                               # the width of GIFs that share a row of the README
COVER = """<!doctype html><style>
body { margin: 0; width: 1324px; height: 854px; overflow: hidden }
main { position: absolute; left: 22px; top: 18px; width: 1280px; height: 814px; border-radius: 12px; box-shadow: 0 0 0 1px #343e50, 0 0 0 99px #0c121b }
header { display: flex; align-items: center; gap: 7px; height: 34px; padding: 0 12px; border-radius: 12px 12px 0 0; box-sizing: border-box; background: #161a22;
         color: #96a2b4; font: 11px Menlo, monospace }
header > i { width: 11px; height: 11px; border-radius: 50%; background: var(--c) }
header > span { margin: 0 auto; padding: 4px 90px; border: 1px solid #2c3442; border-radius: 6px; background: #0d1016 }
</style><main><header><i style="--c: #ff5f57"></i><i style="--c: #febc2e"></i><i style="--c: #28c840"></i><span>ADDRESS</span></header></main>"""
POINTER = """(() => {
  const pointer = document.createElement("div");
  pointer.innerHTML = '<svg width="22" height="22" viewBox="0 0 24 24"><path d="M4 2l15 11-6.5 1.2L16 21l-3 1.4-3.4-6.7L4 20z" fill="#fff" stroke="#111" stroke-width="1.3" stroke-linejoin="round"/></svg>';
  pointer.style.cssText = "position: fixed; left: -4px; top: -2px; z-index: 999; pointer-events: none; transform: translate(640px, 420px); filter: drop-shadow(0 2px 3px #0008)";
  document.body.append(pointer);
  addEventListener("pointermove", ({ clientX, clientY }) => (pointer.style.transform = `translate(${clientX}px, ${clientY}px)`), true);
  addEventListener("pointerdown", () => pointer.firstChild.animate([{ scale: 0.7 }, { scale: 1 }], 250), true);
})()"""


class Recording:
    def __init__(self, page, address):
        self.page, self.frames = page, []
        page.size(WIDTH + 44, HEIGHT + 74)
        page.show(COVER.replace("ADDRESS", html.escape(address)))
        page.call("Emulation.setDefaultBackgroundColorOverride", color=dict(r=0, g=0, b=0, a=0))
        self.cover = page.screenshot()
        page.call("Emulation.setDefaultBackgroundColorOverride")
        page.size(WIDTH, HEIGHT)
        page.mouse = WIDTH / 2, HEIGHT / 2

    def open(self, url, ready):
        self.page.open(url)
        self.page.until(f"document.querySelector('{ready}')")
        self.page.js(POINTER)
        time.sleep(1)

    def shoot(self, ms):
        self.frames.append((self.page.screenshot(), ms))

    def watch(self, seconds):
        """Record what goes on by itself."""
        end = time.monotonic() + seconds
        while (begin := time.monotonic()) < end:
            self.shoot(200)
            time.sleep(max(0, begin + 0.2 - time.monotonic()))

    def go(self, selector):
        """Move the mouse to an element."""
        (x0, y0), (x1, y1) = self.page.mouse, self.page.place(selector)
        for step in range(1, 15):
            part = (step / 14) ** 2 * (3 - step / 7)
            self.page.move(x0 + (x1 - x0) * part, y0 + (y1 - y0) * part)
            self.shoot(28)

    def click(self, selector):
        self.go(selector)
        self.page.press()
        self.page.release()
        for _ in range(4):
            self.shoot(50)

    def scroll(self, selector):
        """Scroll until an element is at the top."""
        begin = self.page.js("scrollY")
        end = begin + self.page.js(f"document.querySelector('{selector}').getBoundingClientRect().top") - 24
        for step in range(1, 11):
            part = (step / 10) ** 2 * (3 - step / 5)
            self.page.js(f"scrollTo(0, {begin + (end - begin) * part})")
            self.shoot(50)

    def save(self, path, width=None):
        gif.save(self.frames, path, self.cover, AT, width)


def record_burst(page, lab, path):
    """Five jobs are submitted while the dashboard is open."""
    names = [f"bert-base-ablation-a{i}" for i in range(5)]
    submit = threading.Thread(target=lambda: [lab.run(f"x-sched run -n {name} --line nlp --gpu {8 + 2 * i}G -- python train.py --model bert-base --ablation a{i}") for i, name in enumerate(names)])
    recording = Recording(page, lab.url)
    recording.open(lab.url + "?lang=en&theme=dark", "#machines .gpu")
    recording.watch(1.5)
    submit.start()
    recording.go('[data-key="tile-jobs"]')
    recording.watch(3)
    recording.scroll("#section-machines")
    recording.watch(2.5)
    recording.scroll("#section-queue")
    recording.click("#queue tbody tr")
    recording.watch(2)
    recording.click('a[href="#timeline"]')
    recording.watch(1.5)
    recording.go("#lanes-gpu-node-a .job:nth-of-type(6)")
    recording.watch(1.5)
    recording.click("#lanes-gpu-node-a .job:nth-of-type(6)")
    recording.watch(2)
    submit.join()
    recording.save(path)
    for name in names:
        lab.run(f"x-sched cancel {name}")


def record_lending(page, lab, path):
    recording = Recording(page, lab.url)
    recording.open(lab.url + "?lang=en&theme=dark#rules", "#rules-rows .rule-gpu")
    recording.watch(1)
    recording.click('#rules-gpu-node-a [data-index="7"]')
    recording.watch(0.6)
    recording.click("#access-note")
    page.move(page.mouse[0] + 90, page.mouse[1] + 30)               # the pointer would hide what is typed
    for end in range(2, 17, 2):
        page.js(f'document.querySelector("#access-note").value = "Chen until Friday".slice(0, {end + 1})')
        recording.shoot(60)
    recording.click('#access-menu [data-state="lent"]')
    recording.watch(3)
    recording.save(path, HALF)
    lab.run("x-sched ctl gpu-access gpu-node-a 7 use")


def record_guard(page, path):
    """The scene of `x-sched demo` in which two jobs waste their GPUs."""
    with invented() as url:
        recording = Recording(page, url.removeprefix("http://"))
        recording.open(url + "/?lang=en&theme=dark", "#machines .gpu")
        recording.watch(1)
        recording.click('[data-action="guard"]')
        recording.watch(2)
        recording.scroll("#section-machines")
        recording.go('#machine-gpu-node-a .gpu[data-gpu="4"]')
        recording.watch(2)
        recording.scroll("body")
        recording.click('[data-action="fix"]')
        recording.watch(1.5)
        recording.scroll("#section-machines")
        recording.watch(2.5)
        recording.save(path, HALF)


@contextlib.contextmanager
def invented():
    """The address of `x-sched demo`."""
    demo = server.make_server(["--demo", "--port", "0"])
    threading.Thread(target=demo.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{demo.server_port}"
    finally:
        demo.shutdown()
        demo.server_close()


def take_screenshots(page, lab, folder):
    lab.run("x-sched ctl gpu-access gpu-node-a 7 lent --note 'Chen until Friday'")
    page.size(1440, 900, scale=2)
    for name, settings in (("overview-dark", "lang=en&theme=dark#overview"), ("overview-light", "lang=en&theme=light#overview"), ("overview-zh", "lang=zh&theme=dark#overview"),
                           ("timeline-dark", "lang=en&theme=dark#timeline"), ("rules-dark", "lang=en&theme=dark#rules")):
        page.open(f"{lab.url}?{settings}")
        page.until("document.querySelector('#machines .gpu-chart .stroke[d^=M], #lanes .job, #rules-rows .rule-gpu')")
        time.sleep(3)
        (folder / f"{name}.png").write_bytes(page.screenshot())
        print(name, flush=True)
    lab.run("x-sched ctl gpu-access gpu-node-a 7 use")
