#!/usr/bin/env python3
"""Record high-fidelity English animated GIFs and 2x Retina screenshots for x-sched README.

Requires:
  - Google Chrome (headless CDP)
  - Pillow (`pip install pillow` then `python3 scripts/record_demos.py`)

Outputs:
  docs/demos/hero-storm.gif
  docs/demos/live-policy-lend.gif
  docs/demos/waste-guard.gif
  docs/demos/cli-xctl.gif
  docs/screenshots/overview-dark.png
  docs/screenshots/overview-light.png
  docs/screenshots/timeline-dark.png
  docs/screenshots/rules-dark.png
  docs/screenshots/overview-zh.png
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from x_sched.panel import server as P  # noqa: E402

DEMOS_DIR = REPO / "docs" / "demos"
SHOTS_DIR = REPO / "docs" / "screenshots"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


class CDP:
    """Minimal stdlib Chrome DevTools Protocol WebSocket client."""

    def __init__(self, port=19235, width=1280, height=740, scale=1):
        self.port = port
        self.udd = tempfile.mkdtemp(prefix="xsched-rec-")
        self.proc = subprocess.Popen(
            [
                CHROME,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--hide-scrollbars",
                f"--window-size={width},{height}",
                f"--force-device-scale-factor={scale}",
                f"--remote-debugging-port={port}",
                f"--user-data-dir={self.udd}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        ws_url = None
        for _ in range(50):
            try:
                tabs = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=2).read())
                for t in tabs:
                    if t.get("type") == "page":
                        ws_url = t["webSocketDebuggerUrl"]
                        break
                if ws_url:
                    break
            except Exception:
                time.sleep(0.15)
        if not ws_url:
            raise RuntimeError("Could not connect to Chrome CDP")
        m = re.match(r"ws://([^:/]+):(\d+)(/.*)", ws_url)
        host, p, path = m.group(1), int(m.group(2)), m.group(3)
        self.sock = socket.create_connection((host, p), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode()
        req = (
            f"GET {path} HTTP/1.1\r\nHost: {host}:{p}\r\nUpgrade: websocket\r\n"
            f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.sock.recv(4096)
        self.cid = 0
        self.errors = []
        self.call("Page.enable")
        self.call("Runtime.enable")
        self.set_viewport(width, height, scale)

    def _send(self, obj):
        raw = json.dumps(obj).encode()
        mask = os.urandom(4)
        hdr = bytearray([0x81])
        n = len(raw)
        if n < 126:
            hdr.append(0x80 | n)
        elif n < 65536:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", n))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", n))
        hdr.extend(mask)
        self.sock.sendall(bytes(hdr) + bytes(b ^ mask[i & 3] for i, b in enumerate(raw)))

    def _recv(self):
        def rd(k):
            out = b""
            while len(out) < k:
                c = self.sock.recv(k - len(out))
                if not c:
                    raise EOFError()
                out += c
            return out

        while True:
            b1, b2 = rd(2)
            op = b1 & 0x0F
            ln = b2 & 0x7F
            if ln == 126:
                ln = struct.unpack("!H", rd(2))[0]
            elif ln == 127:
                ln = struct.unpack("!Q", rd(8))[0]
            if b2 & 0x80:
                m = rd(4)
                data = bytes(x ^ m[i & 3] for i, x in enumerate(rd(ln)))
            else:
                data = rd(ln)
            if op == 1:
                return json.loads(data.decode())
            if op == 8:
                raise EOFError()

    def call(self, method, params=None):
        self.cid += 1
        mid = self.cid
        self._send({"id": mid, "method": method, "params": params or {}})
        while True:
            msg = self._recv()
            if msg.get("method") == "Runtime.exceptionThrown":
                self.errors.append(msg["params"])
            if msg.get("id") == mid:
                return msg.get("result", {})

    def set_viewport(self, w, h, scale=1):
        self.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": w, "height": h, "deviceScaleFactor": scale, "mobile": False},
        )

    def goto(self, url, wait=1.4, tab=None):
        self.call("Page.navigate", {"url": "about:blank"})
        time.sleep(0.15)
        self.call("Page.navigate", {"url": url})
        time.sleep(wait)
        if tab:
            self.js(f"if (typeof v8Switch === 'function') v8Switch({json.dumps(tab)})")
            time.sleep(0.5)

    def js(self, expr, await_promise=False):
        r = self.call(
            "Runtime.evaluate",
            {"expression": expr, "returnByValue": True, "awaitPromise": await_promise},
        )
        return (r.get("result") or {}).get("value")

    def png_bytes(self):
        r = self.call("Page.captureScreenshot", {"format": "png"})
        return base64.b64decode(r["data"])

    def grab_pil(self):
        return Image.open(io.BytesIO(self.png_bytes())).convert("RGB")

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass
        self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()
        shutil.rmtree(self.udd, ignore_errors=True)


def save_gif(frames_and_ms, out_path: Path, max_colors=256):
    """Save [(PIL.Image RGB, duration_ms), ...] as a crisp, compact animated GIF."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imgs = []
    durs = []
    # Build a shared global adaptive palette from evenly sampled frames so colors never flicker
    sample = frames_and_ms[:: max(1, len(frames_and_ms) // 8)]
    w, h = frames_and_ms[0][0].size
    strip = Image.new("RGB", (w, h * len(sample)))
    for i, (im, _) in enumerate(sample):
        strip.paste(im, (0, i * h))
    pal = strip.quantize(colors=max_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    for im, dur in frames_and_ms:
        q = im.quantize(palette=pal, dither=Image.Dither.NONE)
        imgs.append(q)
        durs.append(dur)
    imgs[0].save(
        out_path,
        save_all=True,
        append_images=imgs[1:],
        duration=durs,
        loop=0,
        optimize=True,
        disposal=2,
    )
    kb = out_path.stat().st_size / 1024
    print(f"  saved {out_path.relative_to(REPO)} ({len(imgs)} frames, {kb:.0f} KB)")


def pulse_button(cdp: CDP, selector: str):
    cdp.js(
        f"""(() => {{
          const el = document.querySelector({json.dumps(selector)});
          if (!el) return;
          el.style.boxShadow = '0 0 0 3px rgba(57,135,229,0.85), 0 0 18px rgba(57,135,229,0.55)';
          el.style.transform = 'scale(1.03)';
        }})()"""
    )


def unpulse_button(cdp: CDP, selector: str):
    cdp.js(
        f"""(() => {{
          const el = document.querySelector({json.dumps(selector)});
          if (!el) return;
          el.style.boxShadow = '';
          el.style.transform = '';
        }})()"""
    )


def smooth_scroll(cdp: CDP, frames, y0, y1, steps=10, step_ms=70):
    for i in range(1, steps + 1):
        t = i / steps
        e = 0.5 - 0.5 * math.cos(math.pi * t)
        y = int(round(y0 + (y1 - y0) * e))
        cdp.js(f"window.scrollTo(0, {y})")
        time.sleep(0.04)
        frames.append((cdp.grab_pil(), step_ms))


def record_hero_storm(cdp: CDP, base: str):
    print("[1/4] Recording hero-storm.gif ...")
    cdp.set_viewport(1280, 760, 1)
    cdp.goto(f"{base}/?theme=dark&lang=en#tab=overview", wait=1.5, tab="overview")
    cdp.js("window.__demoTrigger('reset')", await_promise=True)
    time.sleep(0.7)
    cdp.js("window.scrollTo(0, 0)")
    time.sleep(0.2)

    frames = []
    # Calm baseline hold
    frames.append((cdp.grab_pil(), 1400))

    # Highlight & click Launch 18-Job Storm
    pulse_button(cdp, '[data-demo-act="storm"]')
    time.sleep(0.08)
    frames.append((cdp.grab_pil(), 420))

    cdp.js("window.__demoTrigger('storm')", await_promise=True)
    unpulse_button(cdp, '[data-demo-act="storm"]')
    time.sleep(0.8)
    frames.append((cdp.grab_pil(), 1700))

    # Smooth scroll down to Machines section to show all 4 hosts & GPUs lighting up
    target_y = cdp.js("Math.max(520, (document.getElementById('sec-machines')?.offsetTop || 680) - 24)") or 660
    smooth_scroll(cdp, frames, 0, target_y, steps=10, step_ms=65)
    frames.append((cdp.grab_pil(), 2200))

    # Scroll cleanly back to top for seamless loop
    smooth_scroll(cdp, frames, target_y, 0, steps=8, step_ms=55)
    frames.append((cdp.grab_pil(), 600))
    save_gif(frames, DEMOS_DIR / "hero-storm.gif")


def record_live_policy_lend(cdp: CDP, base: str):
    print("[2/4] Recording live-policy-lend.gif ...")
    cdp.set_viewport(1280, 760, 1)
    cdp.goto(f"{base}/?theme=dark&lang=en", wait=1.2)
    cdp.js("window.__demoTrigger('reset')", await_promise=True)
    time.sleep(0.5)
    cdp.goto(f"{base}/?theme=dark&lang=en#tab=policy", wait=1.5)
    cdp.js("window.scrollTo(0, 0)")
    time.sleep(0.2)

    frames = []
    frames.append((cdp.grab_pil(), 1600))

    # Highlight GPU 6 chip + Lend button
    pulse_button(cdp, '[data-demo-act="lend"]')
    cdp.js(
        """(() => {
          const cards = [...document.querySelectorAll('#gpu-access .gpu-chip, #gpu-access button, #gpu-access [data-gpu="6"]')];
          const g6 = cards.find(el => (el.dataset && el.dataset.gpu === '6') || /GPU\\s*6\\b|\\b6\\b/.test(el.textContent || ''));
          if (g6) g6.style.outline = '2px solid #d29922';
        })()"""
    )
    time.sleep(0.1)
    frames.append((cdp.grab_pil(), 550))

    # Trigger Lend Shared GPU -> policy v12 -> v13, GPU 6 becomes dashed Lent
    cdp.js("window.__demoTrigger('lend')", await_promise=True)
    unpulse_button(cdp, '[data-demo-act="lend"]')
    time.sleep(0.9)
    frames.append((cdp.grab_pil(), 2500))

    # Scroll slightly down to show Sharing & Yield sliders + Fair-share line weights
    smooth_scroll(cdp, frames, 0, 320, steps=7, step_ms=65)
    frames.append((cdp.grab_pil(), 1600))
    smooth_scroll(cdp, frames, 320, 0, steps=6, step_ms=55)
    save_gif(frames, DEMOS_DIR / "live-policy-lend.gif")


def record_waste_guard(cdp: CDP, base: str):
    print("[3/4] Recording waste-guard.gif ...")
    cdp.set_viewport(1280, 760, 1)
    cdp.goto(f"{base}/?theme=dark&lang=en#tab=overview", wait=1.3, tab="overview")
    cdp.js("window.__demoTrigger('reset')", await_promise=True)
    time.sleep(0.6)
    cdp.js("window.scrollTo(0, 0)")

    frames = []
    frames.append((cdp.grab_pil(), 1100))

    # Click 4m Waste Guard
    pulse_button(cdp, '[data-demo-act="guard"]')
    time.sleep(0.08)
    frames.append((cdp.grab_pil(), 420))

    cdp.js("window.__demoTrigger('guard')", await_promise=True)
    unpulse_button(cdp, '[data-demo-act="guard"]')
    time.sleep(0.85)
    frames.append((cdp.grab_pil(), 1700))

    # Scroll down to Queue showing 6 bad-decode siblings AUTO-HELD (kind=perf)
    q_y = cdp.js("Math.max(400, (document.getElementById('sec-queue')?.offsetTop || 1100) - 32)") or 1050
    smooth_scroll(cdp, frames, 0, q_y, steps=10, step_ms=60)
    frames.append((cdp.grab_pil(), 2000))

    # Scroll back up and click perf_kit Auto-Resume
    smooth_scroll(cdp, frames, q_y, 0, steps=8, step_ms=55)
    pulse_button(cdp, '[data-demo-act="fix"]')
    time.sleep(0.08)
    frames.append((cdp.grab_pil(), 420))

    cdp.js("window.__demoTrigger('fix')", await_promise=True)
    unpulse_button(cdp, '[data-demo-act="fix"]')
    time.sleep(0.85)
    frames.append((cdp.grab_pil(), 2200))
    save_gif(frames, DEMOS_DIR / "waste-guard.gif")


def record_cli_xctl(cdp: CDP):
    print("[4/4] Recording cli-xctl.gif ...")
    font_path = REPO / "x_sched" / "panel" / "static" / "fonts" / "JetBrainsMono-latin-18be452724bf.woff2"
    font_b64 = base64.b64encode(font_path.read_bytes()).decode()

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
@font-face {{
  font-family: 'JBMono';
  src: url(data:font/woff2;base64,{font_b64}) format('woff2');
  font-weight: 400 700;
}}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  width: 1120px; height: 640px; overflow: hidden;
  background: radial-gradient(circle at 20% 10%, #172336 0%, #0b1017 65%);
  display: flex; align-items: center; justify-content: center;
  font-family: 'JBMono', ui-monospace, monospace;
}}
.win {{
  width: 1056px; height: 584px; border-radius: 14px; overflow: hidden;
  background: #0d1117; border: 1px solid #2b3545;
  box-shadow: 0 24px 64px rgba(0,0,0,0.65);
  display: flex; flex-direction: column;
}}
.bar {{
  height: 38px; background: #161b22; border-bottom: 1px solid #21262d;
  display: flex; align-items: center; padding: 0 14px; gap: 8px;
}}
.dot {{ width: 12px; height: 12px; border-radius: 50%; }}
.r {{ background: #ff5f56; }} .y {{ background: #ffbd2e; }} .g {{ background: #27c93f; }}
.title {{
  flex: 1; text-align: center; color: #8b949e; font-size: 12.5px; margin-right: 44px;
}}
.term {{
  flex: 1; padding: 18px 22px; color: #e6edf3; font-size: 13.5px; line-height: 1.56;
  white-space: pre; overflow: hidden;
}}
.p {{ color: #58a6ff; font-weight: 700; }}
.cmd {{ color: #f0f6fc; font-weight: 600; }}
.dim {{ color: #7d8590; }}
.ok {{ color: #3fb950; font-weight: 600; }}
.warn {{ color: #d29922; font-weight: 600; }}
.cyan {{ color: #39c5cf; }}
.purp {{ color: #bc8cff; }}
.badge {{
  display: inline-block; padding: 1px 7px; border-radius: 4px;
  background: rgba(63,185,80,0.16); color: #3fb950; font-weight: 700;
}}
.badge-w {{
  display: inline-block; padding: 1px 7px; border-radius: 4px;
  background: rgba(210,153,34,0.18); color: #e3b341; font-weight: 700;
}}
.cur {{ display: inline-block; width: 8px; height: 15px; background: #58a6ff; vertical-align: -2px; }}
</style></head><body>
<div class="win">
  <div class="bar">
    <span class="dot r"></span><span class="dot y"></span><span class="dot g"></span>
    <span class="title">xctl — zsh · x-sched v2.1 (powered by x-kernel)</span>
  </div>
  <div class="term" id="t"></div>
</div>
</body></html>"""

    tmp = Path(tempfile.mkdtemp(prefix="xsched-cli-")) / "term.html"
    tmp.write_text(html, encoding="utf-8")

    cdp.set_viewport(1120, 640, 1)
    cdp.goto("file://" + str(tmp), wait=0.4)

    out1 = """<span class="dim">hub</span> <span class="ok">ONLINE</span>  <span class="dim">solve_ms</span>=<span class="cyan">0.15 ms</span>  <span class="dim">nodes</span>=<span class="ok">4/4</span>  <span class="dim">gpus</span>=<span class="ok">11 active</span>  <span class="dim">oom</span>=<span class="ok">0</span>
<span class="dim">HOST          TIER    GPUS   OUR VRAM    GPU UTIL   CPU LOAD   STATE</span>
workstation   32g     1/1    18.2/32G    <span class="ok">88%</span>         5.8/32    <span class="ok">prime · online</span>
gpu-node-a    80g     7/8    198/640G    <span class="ok">92%</span>        62.0/128   <span class="ok">online (1 lent)</span>
gpu-node-b    141g    2/2    205/282G    <span class="ok">96%</span>        34.0/96    <span class="ok">online · H200</span>
cloud-pool    L4      2/3     32/46G     <span class="ok">86%</span>         4.2/32    <span class="cyan">elastic · 284 CU</span>"""

    out2 = """<span class="cyan">task</span>: vis-vit-large-f3   <span class="cyan">state</span>: <span class="ok">running</span> on <span class="purp">gpu-node-a/4</span> (24.0 GiB · 8 CPU)
<span class="badge-w">PIN SOFTENED</span>  <span class="dim">reason</span>=debug_single_host -> converted hard pin to <span class="cyan">prefer</span> + <span class="purp">fairness_group=vis-vit-large</span>
<span class="dim">hw_lock</span>: 80g tier matched across sibling seeds · <span class="dim">dep_gate</span>: smoke-check auto-relaxed (--anywhere)
<span class="dim">goodput</span>: eff=<span class="ok">0.97</span>  mfu=<span class="ok">0.49</span>  <span class="dim">eta</span>: 21m 40s"""

    out3 = """<span class="dim">source</span>: live host telemetry (workstation/0 · attempt nlp-probe-1~1)
  <span class="cyan">gpu_busy_mean</span> : <span class="ok">0.914</span>   <span class="dim">(>= 0.50 target)</span>      <span class="cyan">tf32_matmul</span> : <span class="ok">on (auto)</span>
  <span class="cyan">vram_peak_gib</span> : <span class="ok">17.84</span>   <span class="dim">(rec --gpu-gib 21)</span>  <span class="cyan">cuda_leaks</span>  : <span class="ok">0</span>
  <span class="cyan">cpu_rss_peak</span>  : <span class="ok">20.1G</span>   <span class="dim">(threads capped 6)</span>  <span class="cyan">perf_gate</span>   : <span class="badge">PASS</span>
<span class="ok">✓</span> Wrote perf_receipt.txt -> ready for 24-job parallel fan-out"""

    steps = [
        ("xctl status", out1, 1700),
        ("xctl why vis-vit-large-f3", out2, 2000),
        ("xctl receipt nlp-probe-1 --out perf_receipt.txt", out3, 2800),
    ]

    frames = []
    history = ""
    for cmd, out, hold_ms in steps:
        prompt = '<span class="p">❯</span> '
        # Type command in crisp chunks
        chunks = [cmd[: max(1, int(len(cmd) * f))] for f in (0.28, 0.56, 0.84, 1.0)]
        for ch in chunks:
            cur_html = history + prompt + f'<span class="cmd">{ch}</span><span class="cur"></span>'
            cdp.js(f"document.getElementById('t').innerHTML = {json.dumps(cur_html)}")
            frames.append((cdp.grab_pil(), 110))
        history += prompt + f'<span class="cmd">{cmd}</span>\n' + out + "\n\n"
        done_html = history + prompt + '<span class="cur"></span>'
        cdp.js(f"document.getElementById('t').innerHTML = {json.dumps(done_html)}")
        frames.append((cdp.grab_pil(), hold_ms))

    save_gif(frames, DEMOS_DIR / "cli-xctl.gif", max_colors=128)
    shutil.rmtree(tmp.parent, ignore_errors=True)


def capture_static_screenshots(cdp: CDP, base: str):
    print("[5/5] Capturing fresh 2x Retina screenshots (EN + ZH) ...")
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    # Remove stale v2.0 filenames so docs/screenshots/ stays clean
    for old in ("overview-desktop-dark.png", "overview-desktop.png", "timeline-desktop-dark.png", "rules-desktop-dark.png"):
        p = SHOTS_DIR / old
        if p.exists():
            p.unlink()

    cdp.set_viewport(1440, 980, 2)

    # 1. Overview Dark EN (active Storm state so dashboard shines!)
    cdp.goto(f"{base}/?theme=dark&lang=en#tab=overview", wait=1.5, tab="overview")
    cdp.js("window.__demoTrigger('storm')", await_promise=True)
    time.sleep(0.9)
    cdp.js("window.scrollTo(0, 0)")
    (SHOTS_DIR / "overview-dark.png").write_bytes(cdp.png_bytes())

    # 2. Overview Light EN
    cdp.goto(f"{base}/?theme=light&lang=en#tab=overview", wait=1.5, tab="overview")
    cdp.js("window.scrollTo(0, 0)")
    (SHOTS_DIR / "overview-light.png").write_bytes(cdp.png_bytes())

    # 3. Timeline Dark EN
    cdp.goto(f"{base}/?theme=dark&lang=en#tab=timeline", wait=1.6, tab="timeline")
    cdp.js("window.scrollTo(0, 0)")
    (SHOTS_DIR / "timeline-dark.png").write_bytes(cdp.png_bytes())

    # 4. Rules Dark EN (reset first so GPU 7 is lent, then show clean policy page)
    cdp.goto(f"{base}/?theme=dark&lang=en#tab=policy", wait=1.2, tab="policy")
    cdp.js("window.__demoTrigger('reset')", await_promise=True)
    time.sleep(0.6)
    cdp.js("window.scrollTo(0, 0)")
    (SHOTS_DIR / "rules-dark.png").write_bytes(cdp.png_bytes())

    # 5. Overview Dark ZH (showcases instant EN <-> 中文 toggle!)
    cdp.goto(f"{base}/?theme=dark&lang=zh#tab=overview", wait=1.4, tab="overview")
    cdp.js("window.__demoTrigger('storm')", await_promise=True)
    time.sleep(0.9)
    cdp.js("window.scrollTo(0, 0)")
    (SHOTS_DIR / "overview-zh.png").write_bytes(cdp.png_bytes())

    for fn in sorted(SHOTS_DIR.glob("*.png")):
        print(f"  saved {fn.relative_to(REPO)} ({fn.stat().st_size / 1024:.0f} KB)")


def main():
    srv = P.make_server(["--demo", "--bind", "127.0.0.1", "--port", "0"])
    port = srv.server_port
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    cdp = CDP(port=19235, width=1280, height=760, scale=1)
    try:
        record_hero_storm(cdp, base)
        record_live_policy_lend(cdp, base)
        record_waste_guard(cdp, base)
        record_cli_xctl(cdp)
        capture_static_screenshots(cdp, base)
        print(f"DONE! JS errors: {len(cdp.errors)}")
        if cdp.errors:
            print(cdp.errors[:5])
            sys.exit(1)
    finally:
        cdp.close()
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
