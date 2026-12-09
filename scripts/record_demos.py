#!/usr/bin/env python3
"""Record the README GIFs and screenshots from a real x-sched cluster.

Everything on screen is produced by the real Hub, solver, node agents, CLI, MCP server and web panel running
locally as the live demo lab (`x-sched demo --live`, see x_sched/lab/live.py). Only the GPUs are emulated.

    python3 scripts/record_demos.py                       # controlled lab for terminal/agent + warm lab for panel
    python3 scripts/record_demos.py --warm-lab DIR        # reuse an already-running, warmed-up lab for panel shots
    python3 scripts/record_demos.py --only terminal,agent

Outputs (docs/demos/*.gif, docs/screenshots/*.png):
    terminal.gif   real `x-sched run / ps / why / logs` session
    agent.gif      real MCP tool calls (`x-sched mcp`) next to the live cluster state
    dashboard.gif  real web panel while a burst of jobs is submitted
    lending.gif    lending a shared GPU from the Rules page (written to the Hub policy)
    overview-dark.png, overview-light.png, timeline-dark.png, rules-dark.png, overview-zh.png

Requires Google Chrome, Pillow and (recommended) ffmpeg.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import random
import re
import shlex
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

from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from x_sched.lab import live as lab  # noqa: E402

DEMOS_DIR = REPO / "docs" / "demos"
SHOTS_DIR = REPO / "docs" / "screenshots"
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
FONT_DIR = REPO / "x_sched" / "panel" / "static" / "fonts"
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


# ---------------------------------------------------------------- Chrome DevTools Protocol (stdlib only)
class CDP:
    """Minimal stdlib Chrome DevTools Protocol WebSocket client."""

    def __init__(self, port=19236, width=1280, height=800, scale=1):
        self.port = port
        self.udd = tempfile.mkdtemp(prefix="xsched-rec-")
        self.proc = subprocess.Popen(
            [CHROME, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars", "--force-color-profile=srgb",
             f"--window-size={width},{height}", f"--remote-debugging-port={port}", f"--user-data-dir={self.udd}", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        ws_url = None
        for _ in range(80):
            try:
                tabs = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=2).read())
                ws_url = next((t["webSocketDebuggerUrl"] for t in tabs if t.get("type") == "page"), None)
                if ws_url:
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.15)
        if not ws_url:
            raise RuntimeError("Could not connect to Chrome CDP")
        m = re.match(r"ws://([^:/]+):(\d+)(/.*)", ws_url)
        host, p, path = m.group(1), int(m.group(2)), m.group(3)
        self.sock = socket.create_connection((host, p), timeout=60)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall((f"GET {path} HTTP/1.1\r\nHost: {host}:{p}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                           f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.sock.recv(4096)
        self.cid, self.errors = 0, []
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
            op, ln = b1 & 0x0F, b2 & 0x7F
            if ln == 126:
                ln = struct.unpack("!H", rd(2))[0]
            elif ln == 127:
                ln = struct.unpack("!Q", rd(8))[0]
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
            if msg.get("method") == "Page.javascriptDialogOpening":
                self._send({"id": 10_000_000 + mid, "method": "Page.handleJavaScriptDialog", "params": {"accept": True}})
            if msg.get("id") == mid:
                return msg.get("result", {})

    def set_viewport(self, w, h, scale=1):
        self.w, self.h = w, h
        self.call("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": scale, "mobile": False})

    def goto(self, url, wait=1.5):
        self.call("Page.navigate", {"url": "about:blank"})
        time.sleep(0.15)
        self.call("Page.navigate", {"url": url})
        time.sleep(wait)

    def js(self, expr, await_promise=False):
        r = self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": await_promise})
        return (r.get("result") or {}).get("value")

    def png_bytes(self):
        return base64.b64decode(self.call("Page.captureScreenshot", {"format": "png"})["data"])

    def grab(self):
        return Image.open(io.BytesIO(self.png_bytes())).convert("RGB")

    def close(self):
        try:
            self.sock.close()
        except Exception:  # noqa: BLE001
            pass
        self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except Exception:  # noqa: BLE001
            self.proc.kill()
        shutil.rmtree(self.udd, ignore_errors=True)


# ---------------------------------------------------------------- GIF encoding
def save_gif(frames, out_path: Path, max_colors=256):
    """Encode [(PIL RGB, duration_ms)] to a compact GIF (ffmpeg palette + delta rectangles; Pillow fallback)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("ffmpeg"):
        tmp = Path(tempfile.mkdtemp(prefix="xsched-gif-"))
        try:
            lines = []
            for i, (im, ms) in enumerate(frames):
                p = tmp / f"f{i:05d}.png"
                im.save(p)
                lines += [f"file '{p}'", f"duration {max(20, int(ms)) / 1000:.3f}"]
            lines.append(f"file '{tmp / f'f{len(frames) - 1:05d}.png'}'")
            (tmp / "list.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            vf = (f"split[a][b];[a]palettegen=max_colors={max_colors}:stats_mode=full[p];"
                  f"[b][p]paletteuse=dither=none:diff_mode=rectangle")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"),
                            "-vf", vf, "-fps_mode", "vfr", "-loop", "0", str(out_path)], check=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    else:
        pal = frames[len(frames) // 2][0].quantize(colors=max_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        imgs = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im, _ in frames]
        imgs[0].save(out_path, save_all=True, append_images=imgs[1:], duration=[d for _, d in frames], loop=0, optimize=True)
    total = sum(d for _, d in frames) / 1000
    print(f"  saved {out_path.relative_to(REPO)} ({len(frames)} frames, {total:.1f}s, {out_path.stat().st_size / 1024:.0f} KB)")


# ---------------------------------------------------------------- browser studio frame (panel recordings)
class StudioFrame:
    """macOS-style browser window around panel captures, pre-rendered once so each frame composites fast."""

    def __init__(self, inner_w: int, inner_h: int, url_text: str):
        self.pad, self.pad_top, self.bar_h, self.radius = 22, 18, 34, 12
        self.inner_w, self.inner_h = inner_w, inner_h
        self.win_w, self.win_h = inner_w, inner_h + self.bar_h
        self.w, self.h = self.win_w + 2 * self.pad, self.win_h + self.pad_top + self.pad
        bg = Image.new("RGBA", (self.w, self.h), (10, 14, 21, 255))
        glow = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        gd.ellipse((-140, -200, int(self.w * 0.55), int(self.h * 0.6)), fill=(57, 135, 229, 40))
        gd.ellipse((int(self.w * 0.5), int(self.h * 0.35), self.w + 200, self.h + 220), fill=(25, 158, 112, 30))
        bg = Image.alpha_composite(bg, glow.filter(ImageFilter.GaussianBlur(70)))
        sh = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle((self.pad, self.pad_top + 8, self.pad + self.win_w, self.pad_top + self.win_h + 10),
                                             radius=self.radius, fill=(0, 0, 0, 160))
        self.base = Image.alpha_composite(bg, sh.filter(ImageFilter.GaussianBlur(16)))
        win = Image.new("RGBA", (self.win_w, self.win_h), (14, 16, 20, 255))
        wd = ImageDraw.Draw(win)
        wd.rectangle((0, 0, self.win_w, self.bar_h), fill=(22, 26, 34, 255))
        wd.line((0, self.bar_h - 1, self.win_w, self.bar_h - 1), fill=(38, 45, 58, 255))
        cy = self.bar_h // 2
        for cx, col in ((18, (255, 95, 87)), (37, (254, 188, 46)), (56, (40, 200, 64))):
            wd.ellipse((cx - 5.5, cy - 5.5, cx + 5.5, cy + 5.5), fill=col + (255,))
        pw, ph = 420, 22
        px, py = (self.win_w - pw) // 2, (self.bar_h - ph) // 2
        wd.rounded_rectangle((px, py, px + pw, py + ph), radius=6, fill=(13, 16, 22, 255), outline=(44, 52, 66, 255))
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 11)
        except Exception:  # noqa: BLE001
            font = ImageFont.load_default()
        tw = wd.textlength(url_text, font=font)
        wd.text((px + (pw - tw) / 2, py + 4), url_text, fill=(150, 162, 180, 255), font=font)
        self.win = win
        self.mask = Image.new("L", (self.win_w, self.win_h), 0)
        ImageDraw.Draw(self.mask).rounded_rectangle((0, 0, self.win_w - 1, self.win_h - 1), radius=self.radius, fill=255)
        self.border = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        ImageDraw.Draw(self.border).rounded_rectangle((self.pad, self.pad_top, self.pad + self.win_w - 1, self.pad_top + self.win_h - 1),
                                                      radius=self.radius, outline=(52, 62, 80, 255))

    def wrap(self, content: Image.Image) -> Image.Image:
        win = self.win.copy()
        win.paste(content.convert("RGBA"), (0, self.bar_h))
        out = self.base.copy()
        out.paste(win, (self.pad, self.pad_top), self.mask)
        return Image.alpha_composite(out, self.border).convert("RGB")


# ---------------------------------------------------------------- lab helpers
class Lab:
    def __init__(self, root: Path, port: int, panel_port: int):
        self.root, self.port, self.panel_port = root, port, panel_port
        self.state = lab.lab_paths(root)["state"]
        self.url = f"http://127.0.0.1:{panel_port}"

    def env(self) -> dict:
        e = lab.cli_env(self.root)
        e["PATH"] = f"{lab.lab_paths(self.root)['bin']}{os.pathsep}{e.get('PATH', '')}"
        e.update(FORCE_COLOR="1", COLUMNS="118")
        return e

    def sh(self, cmd: str, timeout=30.0) -> str:
        r = subprocess.run(shlex.split(cmd), env=self.env(), cwd=str(lab.lab_paths(self.root)["work"]),
                           capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).rstrip("\n")

    def jobs(self) -> list[dict]:
        r = subprocess.run(["x-sched", "ps", "--all", "--json"], env={**self.env(), "FORCE_COLOR": ""}, capture_output=True, text=True)
        try:
            return json.loads(r.stdout or "[]")
        except ValueError:
            return []

    def hub_get(self, path: str) -> dict:
        from x_sched.kernel import xctl
        old = os.environ.get("XK_STATE_DIR")
        os.environ["XK_STATE_DIR"] = str(self.state)
        try:
            for k in ("XK_HUB", "XK_KEY_FILE", "XK_ID", "XK_CLUSTER_CONFIG"):
                os.environ.pop(k, None)
            return xctl.get(path)
        finally:
            if old is None:
                os.environ.pop("XK_STATE_DIR", None)
            else:
                os.environ["XK_STATE_DIR"] = old


def start_controlled_lab(root: Path, port: int, panel_port: int) -> tuple[Lab, lab.GpuEmulator]:
    if root.exists():
        lab.down(root)
        shutil.rmtree(root, ignore_errors=True)
    res, emu = lab.up(root, port, panel_port, speed=1.0, seed_hours=0)
    if not res.get("ok"):
        raise RuntimeError(f"controlled lab failed to start: {res.get('error')}")
    return Lab(root, port, panel_port), emu


def wait_until(pred, timeout=30.0, every=0.5):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(every)
    return False


# ---------------------------------------------------------------- terminal renderer (real command output)
_SGR = {"1": "b", "2": "d", "31": "r", "32": "g", "33": "y", "34": "bl", "35": "m", "36": "c", "90": "gr"}


def ansi_html(s: str) -> str:
    out, classes, opened = [], set(), False
    for part in re.split(r"(\x1b\[[0-9;]*m)", s):
        m = re.fullmatch(r"\x1b\[([0-9;]*)m", part)
        if not m:
            out.append(html.escape(part))
            continue
        if opened:
            out.append("</span>")
            opened = False
        for c in (m.group(1) or "0").split(";"):
            if c in ("0", ""):
                classes = set()
            elif c in _SGR:
                classes.add(_SGR[c])
        if classes:
            out.append(f'<span class="{" ".join(sorted(classes))}">')
            opened = True
    if opened:
        out.append("</span>")
    return "".join(out)


def _font_face(name: str, file: str) -> str:
    b64 = base64.b64encode((FONT_DIR / file).read_bytes()).decode()
    return f"@font-face{{font-family:'{name}';src:url(data:font/woff2;base64,{b64}) format('woff2');font-weight:100 900;}}"


TERM_CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{width:__W__px;height:__H__px;overflow:hidden;display:flex;align-items:center;justify-content:center;
  background:radial-gradient(1100px 600px at 12% 0%,rgba(57,135,229,.20),transparent 60%),
             radial-gradient(900px 600px at 100% 100%,rgba(25,158,112,.14),transparent 60%),#0a0e15;
  font-family:'XSMono',ui-monospace,Menlo,monospace}
.win{width:calc(100% - 48px);height:calc(100% - 44px);border-radius:12px;overflow:hidden;background:#0d1117;
  border:1px solid #2b3445;box-shadow:0 24px 60px rgba(0,0,0,.55);display:flex;flex-direction:column}
.bar{height:36px;flex:none;background:#161b24;border-bottom:1px solid #232b38;display:flex;align-items:center;padding:0 14px;gap:8px}
.dot{width:12px;height:12px;border-radius:50%}.r0{background:#ff5f57}.y0{background:#febc2e}.g0{background:#28c840}
.title{flex:1;text-align:center;color:#8b949e;font-size:12.5px;margin-right:52px;font-family:'XSSans',system-ui,sans-serif}
#t{flex:1;padding:16px 20px;color:#d1d7e0;font-size:14px;line-height:1.52;white-space:pre;overflow:hidden}
.b{font-weight:700}.d{opacity:.6}.r{color:#ff7b72}.g{color:#3fb950}.y{color:#e3b341}.bl{color:#58a6ff}.m{color:#d2a8ff}.c{color:#39c5cf}.gr{color:#7d8590}
.pp{color:#58a6ff}.pc{color:#3fb950;font-weight:700}.cmd{color:#f0f6fc}
.cur{display:inline-block;width:8px;height:17px;background:#c9d1d9;vertical-align:-3px;margin-left:1px}
"""


class Terminal:
    def __init__(self, cdp: CDP, title: str, w=1200, h=700):
        self.cdp, self.frames, self.buf = cdp, [], ""
        css = _font_face("XSMono", "JetBrainsMono-latin-18be452724bf.woff2") + _font_face("XSSans", "Inter-latin-3100e775e861.woff2")
        css += TERM_CSS.replace("__W__", str(w)).replace("__H__", str(h))
        page = (f"<!doctype html><html><head><meta charset='utf-8'><style>{css}</style></head><body><div class='win'>"
                f"<div class='bar'><span class='dot r0'></span><span class='dot y0'></span><span class='dot g0'></span>"
                f"<span class='title'>{html.escape(title)}</span></div><div id='t'></div></div></body></html>")
        self.tmp = Path(tempfile.mkdtemp(prefix="xsched-term-")) / "term.html"
        self.tmp.write_text(page, encoding="utf-8")
        cdp.set_viewport(w, h, 1)
        cdp.goto("file://" + str(self.tmp), wait=0.6)
        self.prompt = '<span class="pp">~/llm-sweep</span> <span class="pc">\u276f</span> '

    def render(self, extra="", cursor=True):
        body = self.buf + extra + ('<span class="cur"></span>' if cursor else "")
        self.cdp.js(f"(()=>{{const t=document.getElementById('t');t.innerHTML={json.dumps(body)};t.scrollTop=t.scrollHeight}})()")

    def snap(self, ms):
        self.frames.append((self.cdp.grab(), ms))

    def type(self, cmd: str, rng: random.Random):
        i = 0
        self.render(self.prompt)
        self.snap(500)
        while i < len(cmd):
            i = min(len(cmd), i + rng.choice((2, 3, 3, 4)))
            self.render(self.prompt + f'<span class="cmd">{html.escape(cmd[:i])}</span>')
            self.snap(rng.choice((40, 50, 60)))
        self.snap(260)
        self.buf += self.prompt + f'<span class="cmd">{html.escape(cmd)}</span>\n'

    def output(self, text: str, hold_ms: int, stream=False):
        lines = text.split("\n")
        if stream and len(lines) > 4:
            step = max(1, len(lines) // 4)
            for k in range(step, len(lines), step):
                self.render("\n".join(ansi_html(x) for x in lines[:k]) + "\n", cursor=False)
                self.snap(70)
        self.buf += ansi_html(text) + "\n\n"
        self.render(self.prompt)
        self.snap(hold_ms)

    def done(self):
        shutil.rmtree(self.tmp.parent, ignore_errors=True)


def record_terminal(cdp: CDP, L: Lab):
    print("[terminal] real CLI session ...")
    rng = random.Random(4)
    term = Terminal(cdp, "zsh \u2014 ~/llm-sweep")
    steps = [
        ("x-sched run -n llama3-8b-lora-s4 --line nlp --gpu 40G -- python train.py --model llama3-8b --lora --seed 4", 1500, False),
        ("x-sched ps", 2600, True),
        ("x-sched why llama3-8b-lora-s4", 2800, False),
        ("x-sched logs llama3-8b-lora-s0 -n 7", 3600, False),
    ]
    for cmd, hold, stream in steps:
        term.type(cmd, rng)
        out = L.sh(cmd)
        if cmd.startswith("x-sched run"):
            time.sleep(2.5)                                    # let the solver place it before `ps`
        term.output(out, hold, stream)
    term.done()
    save_gif(term.frames, DEMOS_DIR / "terminal.gif")


# ---------------------------------------------------------------- agent (real MCP tool calls) + live cluster pane
AGENT_CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{width:1280px;height:720px;overflow:hidden;background:radial-gradient(1000px 600px at 8% 0%,rgba(57,135,229,.18),transparent 60%),
  radial-gradient(900px 600px at 100% 100%,rgba(25,158,112,.13),transparent 60%),#0a0e15;font-family:'XSSans',system-ui,sans-serif;
  display:flex;gap:18px;padding:22px}
.pane{border-radius:12px;background:#0d1117;border:1px solid #2b3445;box-shadow:0 20px 50px rgba(0,0,0,.5);overflow:hidden;display:flex;flex-direction:column}
.left{flex:1.55}.right{flex:1}
.bar{height:36px;flex:none;background:#161b24;border-bottom:1px solid #232b38;display:flex;align-items:center;padding:0 14px;gap:8px;color:#8b949e;font-size:12.5px}
.dot{width:12px;height:12px;border-radius:50%}.r0{background:#ff5f57}.y0{background:#febc2e}.g0{background:#28c840}
.ttl{flex:1;text-align:center}.pill{font-family:'XSMono',monospace;font-size:11px;font-weight:700;color:#3fb950;background:#132b20;border:1px solid #245d42;border-radius:10px;padding:2px 9px}
#t{flex:1;padding:16px 18px;font-family:'XSMono',monospace;font-size:13.2px;line-height:1.55;color:#c9d1d9;white-space:pre-wrap;overflow:hidden}
.u{color:#f0f6fc;font-weight:700}.p{color:#58a6ff;font-weight:700}.tool{color:#3fb950}.tn{color:#d2a8ff;font-weight:700}.arg{color:#79c0ff}
.res{color:#8b949e}.ok{color:#3fb950;font-weight:700}.cur{display:inline-block;width:8px;height:16px;background:#c9d1d9;vertical-align:-3px}
.spin{color:#e3b341}
#c{flex:1;padding:12px 14px;display:flex;flex-direction:column;gap:9px}
.hdr{font-family:'XSMono',monospace;font-size:11px;font-weight:700;letter-spacing:.06em;color:#8b949e;display:flex;justify-content:space-between}
.node{background:#151b25;border:1px solid #263142;border-radius:9px;padding:9px 11px}
.nn{font-family:'XSMono',monospace;font-size:12.5px;font-weight:700;color:#f0f6fc}.ns{font-size:11px;color:#7d8590;margin:2px 0 7px}
.gpus{display:flex;gap:7px;flex-wrap:wrap}
.g{width:30px;height:30px;border-radius:6px;position:relative;font-family:'XSMono',monospace;font-size:9px;color:#0d1117;display:flex;align-items:flex-end;justify-content:center;padding-bottom:2px;font-weight:700}
.idle{border:1.5px dashed #3a4656}.ext{background:repeating-linear-gradient(135deg,#3b4352 0 4px,#2a303b 4px 8px)}
.lent{border:1.5px solid #e3b341}.new{box-shadow:0 0 0 2px #f0f6fc,0 0 14px rgba(240,246,252,.55)}
.leg{display:flex;gap:12px;flex-wrap:wrap;font-size:11px;color:#8b949e;margin-top:auto}.leg i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:5px;vertical-align:-1px}
.q{font-family:'XSMono',monospace;font-size:11.5px;color:#8b949e}
"""


class AgentScreen:
    def __init__(self, cdp: CDP, L: Lab):
        self.cdp, self.L, self.frames, self.buf, self.new = cdp, L, [], "", set()
        css = _font_face("XSMono", "JetBrainsMono-latin-18be452724bf.woff2") + _font_face("XSSans", "Inter-latin-3100e775e861.woff2") + AGENT_CSS
        page = (f"<!doctype html><html><head><meta charset='utf-8'><style>{css}</style></head><body>"
                "<div class='pane left'><div class='bar'><span class='dot r0'></span><span class='dot y0'></span><span class='dot g0'></span>"
                "<span class='ttl'>coding agent \u2014 ~/llm-sweep</span><span class='pill'>MCP \u00b7 x-sched</span></div><div id='t'></div></div>"
                "<div class='pane right'><div class='bar'><span class='ttl'>live cluster (x-sched Hub)</span></div><div id='c'></div></div>"
                "</body></html>")
        self.tmp = Path(tempfile.mkdtemp(prefix="xsched-agent-")) / "agent.html"
        self.tmp.write_text(page, encoding="utf-8")
        cdp.set_viewport(1280, 720, 1)
        cdp.goto("file://" + str(self.tmp), wait=0.6)
        self.cluster_html, self.cluster_ts = "", 0.0
        self.colors = {d["id"]: d["dark"] for d in json.loads((L.state / "dashboard.config.json").read_text()).get("lines", [])}

    def cluster(self, force=False) -> str:
        if not force and time.time() - self.cluster_ts < 0.7:
            return self.cluster_html
        snap, pol = self.L.hub_get("/v1/snapshot"), self.L.hub_get("/v1/policy")
        tasks, slots = snap.get("tasks") or {}, snap.get("slots") or {}
        on_slot = {}
        for a in (snap.get("attempts") or {}).values():
            if a.get("state") in ("starting", "running"):
                for sid in (a.get("slots") or [a.get("slot")]):
                    on_slot.setdefault(sid, []).append(a.get("task"))
        ga = pol.get("gpu_access") or {}
        dash = json.loads((self.L.state / "dashboard.config.json").read_text())
        parts = [f"<div class='hdr'><span>NODES \u00b7 GPUs</span><span>{sum(1 for t in tasks.values() if t.get('state') in ('running', 'starting'))} running \u00b7 "
                 f"{sum(1 for t in tasks.values() if t.get('state') == 'pending')} queued</span></div>"]
        for h in dash.get("order") or []:
            m = (dash.get("machines") or {}).get(h) or {}
            try:
                hw = json.loads((lab.lab_paths(self.L.root)["gpu"] / f"{h}.json").read_text()).get("gpus") or {}
            except (OSError, ValueError):
                hw = {}
            cells = []
            for i in m.get("allowed_gpus") or []:
                sid = f"{h}/{i}"
                jobs = on_slot.get(sid) or []
                st = ((ga.get(h) or {}).get(str(i)) or {}).get("state", "use")
                ext = float((hw.get(str(i)) or {}).get("external_mib") or 0) > 512
                if jobs:
                    line = (tasks.get(jobs[0]) or {}).get("line") or "other"
                    cls = "g new" if any(j in self.new for j in jobs) else "g"
                    cells.append(f"<div class='{cls}' style='background:{self.colors.get(line, '#8a8f99')}'>{len(jobs) if len(jobs) > 1 else ''}</div>")
                elif st in ("lent", "lend"):
                    cells.append("<div class='g lent'></div>")
                elif ext:
                    cells.append("<div class='g ext'></div>")
                else:
                    cells.append("<div class='g idle'></div>")
            parts.append(f"<div class='node'><div class='nn'>{html.escape(h)}</div><div class='ns'>{html.escape(m.get('subtitle', ''))}</div>"
                         f"<div class='gpus'>{''.join(cells)}</div></div>")
        leg = "".join(f"<span><i style='background:{c}'></i>{n}</span>" for n, c in (("NLP", self.colors.get("nlp")), ("Vision", self.colors.get("vision")),
                                                                                      ("Speech", self.colors.get("speech")), ("Bio-ML", self.colors.get("bio"))))
        parts.append(f"<div class='leg'>{leg}<span><i class='ext' style='background:repeating-linear-gradient(135deg,#3b4352 0 3px,#2a303b 3px 6px)'></i>colleagues</span>"
                     "<span><i style='border:1.5px dashed #3a4656'></i>idle</span><span><i style='box-shadow:0 0 0 2px #f0f6fc;background:#58a6ff'></i>just submitted</span></div>")
        self.cluster_html, self.cluster_ts = "".join(parts), time.time()
        return self.cluster_html

    def render(self, extra="", cursor=True, force=False):
        body = self.buf + extra + ("<span class='cur'></span>" if cursor else "")
        self.cdp.js(f"(()=>{{const t=document.getElementById('t');t.innerHTML={json.dumps(body)};t.scrollTop=t.scrollHeight;"
                    f"document.getElementById('c').innerHTML={json.dumps(self.cluster(force))}}})()")

    def snap(self, ms):
        self.frames.append((self.cdp.grab(), ms))

    def type_line(self, prefix: str, text: str, cls: str, rng, cps=(3, 5)):
        i = 0
        while i < len(text):
            i = min(len(text), i + rng.randint(*cps))
            self.render(prefix + f"<span class='{cls}'>{html.escape(text[:i])}</span>")
            self.snap(rng.choice((35, 45)))
        self.buf += prefix + f"<span class='{cls}'>{html.escape(text)}</span>\n"

    def hold(self, total_ms: int, step_ms=450):
        t = 0
        while t < total_ms:
            self.render(force=True)
            self.snap(step_ms)
            t += step_ms
            time.sleep(step_ms / 1000 * 0.6)


class Mcp:
    def __init__(self, L: Lab):
        self.p = subprocess.Popen(["x-sched", "mcp"], env={**L.env(), "FORCE_COLOR": ""}, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.i = 0
        self.req("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "record_demos", "version": "1"}})

    def req(self, method, params):
        self.i += 1
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.i, "method": method, "params": params}) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def tool(self, name, args):
        r = self.req("tools/call", {"name": name, "arguments": args})["result"]
        return json.loads(r["content"][0]["text"])

    def close(self):
        self.p.terminate()


def _args_str(a: dict) -> str:
    return ", ".join(f'{k}="{v}"' if isinstance(v, str) else f"{k}={v}" for k, v in a.items())


def record_agent(cdp: CDP, L: Lab):
    print("[agent] real MCP session ...")
    rng = random.Random(11)
    scr, mcp = AgentScreen(cdp, L), Mcp(L)
    seeds = [f"whisper-small-sweep-s{s}" for s in range(4)]
    prompt = ("Run a 4-seed sweep of train.py for whisper-small (12 GB each) on whatever GPUs are idle. "
              "Don't touch my colleagues' jobs. Tell me where each seed landed.")
    scr.render(force=True)
    scr.snap(700)
    scr.type_line("<span class='p'>\u203a </span>", prompt, "u", rng, cps=(4, 7))
    scr.buf += "\n"
    scr.render()
    scr.snap(500)

    def call(name, args, summarize):
        scr.buf += f"<span class='tool'>\u25cf </span><span class='tn'>x-sched</span> \u00b7 {name}(<span class='arg'>{html.escape(_args_str(args))}</span>)\n"
        scr.render("<span class='spin'>  \u2026 running</span>\n", cursor=False)
        scr.snap(380)
        out = mcp.tool(name, args)
        for line in summarize(out):
            scr.buf += f"<span class='res'>  \u2514 {html.escape(line)}</span>\n"
        scr.render(force=True)
        scr.snap(900)
        return out

    def sum_status(o):
        nodes = o.get("nodes") or {}
        gpus = [s for n in nodes.values() for s in n.get("slots") or [] if s.get("index") is not None]
        idle = [s["slot"] for s in gpus if s.get("state") == "up" and not s.get("running_jobs")]
        down = [s for s in gpus if s.get("state") != "up"]
        return [f"{len(nodes)} nodes \u00b7 {len(gpus)} GPUs \u00b7 {len(idle)} idle \u00b7 {len(down)} busy with colleagues' processes",
                "idle: " + (", ".join(idle[:5]) or "none")]

    call("cluster_status", {}, sum_status)
    for s, name in enumerate(seeds):
        a = {"name": name, "cmd": f"python train.py --model whisper-small --seed {s}", "gpu_gib": 12, "line": "speech"}
        scr.new.add(name)
        call("run_job", a, lambda o: [f"queued {o.get('name')} ({o.get('gpu_gib', 12):g} GiB)" if o.get("ok") else f"error: {o.get('error')}"])
    scr.hold(2600)

    def sum_jobs(o):
        rows = {j["name"]: j for j in o.get("jobs") or [] if j.get("name") in seeds}
        return [f"{n.rsplit('-', 1)[1]}  {rows.get(n, {}).get('state', '?'):<8} {rows.get(n, {}).get('slot') or ''}" for n in seeds]

    jobs = call("list_jobs", {"line": "speech"}, sum_jobs)
    rows = {j["name"]: j for j in jobs.get("jobs") or [] if j.get("name") in seeds}
    pending = [n for n in seeds if (rows.get(n) or {}).get("state") == "pending"]
    if pending:
        def sum_why(o):
            w = o.get("why") or {}
            hosts = w.get("hosts") or []
            q = [h.get("queue_s") for h in hosts if h.get("queue_s")]
            best = min(q) if q else None
            reasons = []
            for h in hosts:
                notes = [s.split(": ", 1)[1] for s in (h.get("slots") or []) if ": " in s and not s.endswith("state down")]
                reasons.append(f"{h.get('host')}: {(h.get('reason') or (notes[0] if notes else 'in use by others')).split(';')[0]}")
            out = reasons[:4]
            if best:
                out.append(f"earliest start ~{best / 60:.0f} min (estimated), when a running job finishes")
            return out
        call("why_job", {"name": pending[0]}, sum_why)
    running = {n: (rows.get(n) or {}).get("slot") for n in seeds if (rows.get(n) or {}).get("state") == "running"}
    msg = f"{len(running)} of 4 seeds are running: " + ", ".join(f"{n.rsplit('-', 1)[1]} on {slot}" for n, slot in running.items()) + "."
    if pending:
        msg += f" {pending[0].rsplit('-', 1)[1]} is queued and starts automatically when a GPU frees up."
    msg += " GPUs used by your colleagues were left alone."
    scr.buf += "\n"
    scr.type_line("<span class='ok'>\u2713 </span>", msg, "", rng, cps=(5, 8))
    scr.hold(3200)
    mcp.close()
    shutil.rmtree(scr.tmp.parent, ignore_errors=True)
    save_gif(scr.frames, DEMOS_DIR / "agent.gif")


# ---------------------------------------------------------------- panel recordings (real web dashboard)
TL_3H_JS = "[...document.querySelectorAll('button')].find(b => b.textContent.trim() === '3 h' && b.offsetParent)"

CURSOR_JS = r"""
(() => {
  if (window.__cur) return;
  const c = document.createElement('div');
  c.innerHTML = '<svg width="22" height="22" viewBox="0 0 24 24"><path d="M4 2l15 11-6.5 1.2L16 21l-3 1.4-3.4-6.7L4 20z" fill="#fff" stroke="#111" stroke-width="1.3" stroke-linejoin="round"/></svg>';
  c.style.cssText = 'position:fixed;left:0;top:0;z-index:2147483647;pointer-events:none;transform:translate(640px,420px);filter:drop-shadow(0 2px 3px rgba(0,0,0,.5))';
  document.body.appendChild(c);
  const r = document.createElement('div');
  r.style.cssText = 'position:fixed;z-index:2147483646;pointer-events:none;width:34px;height:34px;margin:-17px 0 0 -17px;border-radius:50%;border:2px solid rgba(88,166,255,.9);opacity:0';
  document.body.appendChild(r);
  window.__cur = {c, r, x: 640, y: 420};
  window.__curMove = (x, y) => { window.__cur.x = x; window.__cur.y = y; c.style.transform = `translate(${x}px,${y}px)`; };
  window.__curRipple = (s) => { r.style.left = window.__cur.x + 'px'; r.style.top = window.__cur.y + 'px'; r.style.opacity = s > 0 ? String(1 - s) : '0';
                                r.style.transform = `scale(${0.5 + s})`; };
  window.__center = (sel) => { const el = typeof sel === 'string' ? document.querySelector(sel) : sel; if (!el) return null;
                               const b = el.getBoundingClientRect(); return [b.left + b.width / 2, b.top + b.height / 2]; };
})()
"""


class PanelRec:
    def __init__(self, cdp: CDP, L: Lab, w=1280, h=780):
        self.cdp, self.L, self.frames = cdp, L, []
        self.frame = StudioFrame(w, h, f"127.0.0.1:{L.panel_port}  \u00b7  x-sched")
        cdp.set_viewport(w, h, 1)

    def open(self, tab: str, wait=4.5):
        self.cdp.goto(f"{self.L.url}/?theme=dark&lang=en#tab={tab}", wait=wait)
        self.cdp.js("window.confirm = () => true; window.alert = () => {};")
        self.cdp.js(CURSOR_JS)

    def snap(self, ms):
        self.frames.append((self.frame.wrap(self.cdp.grab()), ms))

    def live(self, seconds: float, step_ms=220):
        t_end = time.time() + seconds
        while time.time() < t_end:
            t0 = time.time()
            self.snap(step_ms)
            time.sleep(max(0.0, step_ms / 1000 - (time.time() - t0)))

    def move(self, target, steps=14, step_ms=28):
        xy = self.cdp.js(f"window.__center({json.dumps(target)})") if isinstance(target, str) else target
        if not xy:
            return None
        x0, y0 = self.cdp.js("[window.__cur.x, window.__cur.y]")
        for i in range(1, steps + 1):
            t = i / steps
            e = t * t * (3 - 2 * t)
            self.cdp.js(f"window.__curMove({x0 + (xy[0] - x0) * e:.1f}, {y0 + (xy[1] - y0) * e:.1f})")
            self.snap(step_ms)
        return xy

    def click(self, selector: str, js_click: str | None = None):
        if self.move(selector) is None:
            raise RuntimeError(f"element not found: {selector}")
        for s in (0.15, 0.45, 0.8):
            self.cdp.js(f"window.__curRipple({s})")
            self.snap(45)
        self.cdp.js(js_click or f"document.querySelector({json.dumps(selector)}).click()")
        self.cdp.js("window.__curRipple(0)")

    def scroll(self, y1: int, steps=16, step_ms=40):
        y0 = self.cdp.js("window.scrollY") or 0
        for i in range(1, steps + 1):
            t = i / steps
            e = t * t * (3 - 2 * t)
            self.cdp.js(f"window.scrollTo(0, {y0 + (y1 - y0) * e:.0f})")
            self.snap(step_ms)


def cjk_leaks(cdp: CDP) -> list[str]:
    """Visible text that still contains Chinese while the panel is in English mode (i18n coverage check)."""
    return cdp.js(r"""(() => { const out = new Set(); const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
      while (w.nextNode()) { const n = w.currentNode, p = n.parentElement; if (!p || !p.offsetParent) continue;
        const r = p.getBoundingClientRect(); if (r.bottom < 0 || r.top > innerHeight) continue;
        if (/[\u4e00-\u9fff]/.test(n.textContent) && !p.closest('#lang-toggle')) out.add(n.textContent.trim().slice(0, 80)); }
      return [...out].slice(0, 40); })()""") or []


def record_dashboard(cdp: CDP, L: Lab):
    print("[dashboard] real panel during a submission burst ...")
    pr = PanelRec(cdp, L)
    pr.open("overview")
    pr.live(2.0)
    burst = [f"bert-base-ablation-a{i}" for i in range(5)]

    def submit():
        for i, n in enumerate(burst):
            L.sh(f"x-sched run -n {n} --line nlp --gpu {8 + 2 * i}G -- python train.py --model bert-base --ablation a{i}")
    th = threading.Thread(target=submit, daemon=True)
    th.start()
    pr.move("#kpi-jobs, .kpi-card:nth-child(4), .kpi:nth-child(4)", steps=12)
    pr.live(2.4)
    mach_y = cdp.js("(()=>{const e=[...document.querySelectorAll('h2,h3,.sec-title,.section-title')].find(x=>/^Machines/.test(x.textContent.trim()));return e?e.getBoundingClientRect().top+scrollY-70:1050})()")
    pr.scroll(int(mach_y), steps=18)
    pr.live(3.0)
    q_y = cdp.js("(()=>{const e=[...document.querySelectorAll('h2,h3,.sec-title,.section-title')].find(x=>/^Queue/.test(x.textContent.trim()));return e?e.getBoundingClientRect().top+scrollY-90:2000})()")
    pr.scroll(int(q_y), steps=14)
    pr.live(2.6)
    th.join(timeout=30)
    pr.click("a[href='#tab=timeline']")
    pr.live(1.4)
    cdp.js("window.scrollTo(0,0)")
    pr.live(2.6)
    pr.scroll(460, steps=16)
    pr.live(2.4)
    leaks = cjk_leaks(cdp)
    save_gif(pr.frames, DEMOS_DIR / "dashboard.gif")
    for n in burst:
        L.sh(f"x-sched cancel {n}")
    return leaks


def record_lending(cdp: CDP, L: Lab, host="gpu-node-a", gpu="7"):
    print("[lending] lend a shared GPU from the Rules page ...")
    L.sh(f"x-sched ctl gpu-access {host} {gpu} use")
    pr = PanelRec(cdp, L)
    pr.open("policy")
    pr.live(1.2)
    sel = f"button.rv-g[data-access-machine='{host}'][data-access-gpu='{gpu}']"
    pr.click(sel)
    pr.live(0.7)
    lend = "[...document.querySelectorAll('button')].find(b => b.dataset.accessState === 'lent' && b.offsetParent)"
    cdp.js(f"window.__lendBtn = {lend}")
    xy = cdp.js("window.__center(window.__lendBtn)")
    pr.move(xy)
    for s in (0.15, 0.45, 0.8):
        cdp.js(f"window.__curRipple({s})")
        pr.snap(45)
    cdp.js("window.__lendBtn.click(); window.__curRipple(0)")
    pr.live(1.2)
    apply_js = "[...document.querySelectorAll('button.btn.primary')].find(b => b.textContent.trim()==='Apply' && b.offsetParent)"
    ay = cdp.js(f"(()=>{{const b={apply_js};return b?b.getBoundingClientRect().top+scrollY-520:0}})()")
    pr.scroll(int(ay), steps=20)
    xy = cdp.js(f"window.__center({apply_js})")
    pr.move(xy)
    for s in (0.15, 0.45, 0.8):
        cdp.js(f"window.__curRipple({s})")
        pr.snap(45)
    cdp.js(f"{apply_js}.click(); window.__curRipple(0)")
    pr.live(2.2)
    pr.scroll(0, steps=18)
    pr.live(2.6)
    pol = L.hub_get("/v1/policy")
    st = (((pol.get("gpu_access") or {}).get(host) or {}).get(gpu) or {}).get("state")
    print(f"  hub policy after Apply: {host}/{gpu} -> {st} (revision {pol.get('revision')})")
    save_gif(pr.frames, DEMOS_DIR / "lending.gif")
    L.sh(f"x-sched ctl gpu-access {host} {gpu} use")


def capture_screenshots(cdp: CDP, L: Lab):
    print("[screenshots] 2x captures from the real panel ...")
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    cdp.set_viewport(1440, 900, 2)
    leaks = {}
    for name, q, tab in (("overview-dark", "theme=dark&lang=en", "overview"), ("overview-light", "theme=light&lang=en", "overview"),
                         ("timeline-dark", "theme=dark&lang=en", "timeline"), ("rules-dark", "theme=dark&lang=en", "policy"),
                         ("overview-zh", "theme=dark&lang=zh", "overview")):
        if name == "rules-dark":
            L.sh("x-sched ctl gpu-access gpu-node-a 7 lent --note 'Shared with teammate'")
        cdp.goto(f"{L.url}/?{q}#tab={tab}", wait=5.0)
        cdp.js("window.scrollTo(0,0)")
        time.sleep(0.8)
        (SHOTS_DIR / f"{name}.png").write_bytes(cdp.png_bytes())
        if name == "rules-dark":
            L.sh("x-sched ctl gpu-access gpu-node-a 7 use")
        if "lang=en" in q:
            leaks[name] = cjk_leaks(cdp)
        print(f"  saved docs/screenshots/{name}.png ({(SHOTS_DIR / f'{name}.png').stat().st_size / 1024:.0f} KB)")
    return leaks


# ---------------------------------------------------------------- main
def prefill_controlled(L: Lab):
    """Make the controlled lab look like a normal busy afternoon, leaving a few GPUs free for the recordings."""
    cat = {j["name"]: j for j in lab.catalog()}
    for n in ("llama3-8b-lora-s0", "llama3-8b-lora-s1", "llama3-8b-lora-s2", "llama3-8b-lora-s3", "qwen2.5-7b-sft",
              "vit-b16-in1k-f0", "esm2-650m-cv-f0", "whisper-small-ft-s1", "tokenize-c4-shard07"):
        L.sh("x-sched " + " ".join(shlex.quote(x) for x in lab.run_args(cat[n])))
    wait_until(lambda: sum(1 for j in L.jobs() if j.get("state") == "running") >= 9, timeout=60)
    time.sleep(20)                                           # let logs and progress accumulate


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="terminal,agent,dashboard,lending,screenshots")
    ap.add_argument("--warm-lab", default="", help="Directory of a running, warmed-up lab used for panel recordings and screenshots")
    ap.add_argument("--warm-panel-port", type=int, default=8799)
    ap.add_argument("--warm-port", type=int, default=18990)
    ap.add_argument("--ctl-dir", default=str(Path(tempfile.gettempdir()) / "xsched-rec-lab"))
    a = ap.parse_args()
    only = set(a.only.split(","))
    cdp = CDP(port=19236)
    emu, ctl = None, None
    report = {}
    try:
        if only & {"terminal", "agent"}:
            ctl, emu = start_controlled_lab(Path(a.ctl_dir), 18991, 8800)
            prefill_controlled(ctl)
            if "terminal" in only:
                record_terminal(cdp, ctl)
            if "agent" in only:
                record_agent(cdp, ctl)
        if only & {"dashboard", "lending", "screenshots"}:
            if not a.warm_lab:
                raise SystemExit("--warm-lab DIR is required for panel recordings (start one with `x-sched demo --live` and let it run ~20 min)")
            warm = Lab(Path(a.warm_lab).expanduser().resolve(), a.warm_port, a.warm_panel_port)
            if "dashboard" in only:
                report["dashboard"] = record_dashboard(cdp, warm)
            if "lending" in only:
                record_lending(cdp, warm)
            if "screenshots" in only:
                report.update(capture_screenshots(cdp, warm))
        leaks = {k: v for k, v in report.items() if v}
        if leaks:
            print("WARNING: untranslated Chinese visible in English captures:")
            print(json.dumps(leaks, ensure_ascii=False, indent=1))
        print(f"DONE. JS errors: {len(cdp.errors)}")
        for e in cdp.errors[:3]:
            print("  ", (e.get("exceptionDetails") or {}).get("exception", {}).get("description", "")[:300])
        return 0
    finally:
        cdp.close()
        if ctl is not None:
            if emu is not None:
                emu.stop_ev.set()
            lab.down(ctl.root)


if __name__ == "__main__":
    sys.exit(main())
