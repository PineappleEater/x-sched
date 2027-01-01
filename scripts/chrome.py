"""Opens pages in a headless Chrome and uses them like a visitor: mouse, keyboard, screenshots.

It speaks the DevTools protocol with nothing but the standard library. The tests of the dashboard, the release checks
and the recordings for the README need no more than this. The commands go through a pipe and not through a port, which
other people on the same computer could use as well.
"""
from __future__ import annotations

import base64
import json
import os
import select
import shutil
import signal
import subprocess
import tempfile
import time
from contextlib import suppress
from pathlib import Path

NAMES = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")
ON_A_MAC = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FLAGS = ("--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-color-profile=srgb", "--no-first-run", "--use-mock-keychain",
         "--password-store=basic", "--remote-debugging-pipe")
PLACE = """async (selector) => {
  for (let last = ""; ; await new Promise(requestAnimationFrame)) {
    const node = document.querySelector(selector);
    if (!node?.checkVisibility({ visibilityProperty: true })) return null;
    node.scrollIntoViewIfNeeded();
    const { x, y, width, height } = node.getBoundingClientRect();
    const moves = document.getAnimations().some(({ playState, effect }) => playState === "running" && effect.getTiming().iterations < Infinity && effect.target.contains(node));
    if (!moves && last === (last = [x, y, width, height].join())) return [x + width / 2, y + height / 2];
  }
}"""
KEYS = {"Enter": 13, "Escape": 27, "ArrowLeft": 37, "ArrowRight": 39}


def find() -> str | None:
    """The Chrome or Chromium of this computer. $CHROME names another one, or none at all if it is empty."""
    if "CHROME" in os.environ:
        return os.environ["CHROME"] or None
    return next(filter(None, map(shutil.which, NAMES)), ON_A_MAC if os.path.exists(ON_A_MAC) else None)


class Chrome:
    """One window. Close it in the end, or use it in a `with` statement."""

    def __init__(self, width=1440, height=900, path=None):
        path = path or find()
        if not path:
            raise RuntimeError("There is no Chrome or Chromium here. $CHROME can name one")
        self.session, self.asked, self.rest, self.errors, self.mouse = {}, 0, b"", [], (0, 0)          # errors: what scripts of the page did not catch
        self.folder = Path(tempfile.mkdtemp(prefix="xs-chrome-"))
        flags = [*FLAGS, *(["--no-sandbox"] if "CI" in os.environ or os.geteuid() == 0 else []), f"--user-data-dir={self.folder}"]
        commands, mine = os.pipe()
        self.answers, answers = os.pipe()
        self.commands = open(mine, "wb")
        self.process = subprocess.Popen(["bash", "-c", f'exec "$0" "$@" 3<&{commands} 4>&{answers}', path, *flags], pass_fds=(commands, answers),
                                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        os.close(commands)
        os.close(answers)
        try:
            target = self.call("Target.createTarget", url="about:blank")["targetId"]
            self.session = {"sessionId": self.call("Target.attachToTarget", targetId=target, flatten=True)["sessionId"]}
            self.call("Page.enable")
            self.call("Runtime.enable")
            self.size(width, height)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.process.terminate()
        with suppress(subprocess.TimeoutExpired):
            self.process.wait(5)
        with suppress(ProcessLookupError, PermissionError):          # a helper that it has just started may not notice that it is gone
            os.killpg(self.process.pid, signal.SIGKILL)
        self.process.wait()
        self.commands.close()
        os.close(self.answers)
        shutil.rmtree(self.folder, ignore_errors=True)

    # ---------- the protocol ----------

    def _send(self, number, method, params):
        self.commands.write(json.dumps({"id": number, "method": method, "params": params, **self.session}).encode() + b"\0")
        self.commands.flush()

    def _receive(self):
        parts = [self.rest]
        while b"\0" not in parts[-1]:
            if not select.select([self.answers], [], [], 60)[0]:
                raise RuntimeError("Chrome does not answer")
            parts.append(os.read(self.answers, 1 << 20))
            if not parts[-1]:
                raise RuntimeError("Chrome has ended")
        message, _, self.rest = b"".join(parts).partition(b"\0")
        return json.loads(message)

    def call(self, method, **params):
        """Send a command, and return the answer to it."""
        self.asked += 1
        self._send(self.asked, method, params)
        while True:
            message = self._receive()
            if message.get("method") == "Runtime.exceptionThrown":
                self.errors.append(_text(message["params"]["exceptionDetails"]))
            elif message.get("method") == "Page.javascriptDialogOpening":
                self._send(0, "Page.handleJavaScriptDialog", {"accept": True})
            elif message.get("id") == self.asked:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']['message']}")
                return message["result"]

    # ---------- the page ----------

    def size(self, width, height, scale=1, touch=False):
        self.call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=scale, mobile=touch)
        self.call("Emulation.setTouchEmulationEnabled", enabled=touch)

    def open(self, url):
        self.call("Page.navigate", url="about:blank")               # or a new part after the # would not load the page again
        self.call("Page.navigate", url=url)
        self.until("document.readyState === 'complete'")

    def show(self, html):
        """Show a page of your own."""
        self.call("Page.navigate", url="about:blank")
        self.call("Page.setDocumentContent", frameId=self.call("Page.getFrameTree")["frameTree"]["frame"]["id"], html=html)
        self.js("document.fonts.ready.then(() => true)")

    def js(self, expression):
        """The value of an expression. Promises are waited for."""
        reply = self.call("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in reply:
            raise RuntimeError(f"{expression}: {_text(reply['exceptionDetails'])}")
        return reply["result"].get("value")

    def until(self, expression, timeout=15):
        """Wait for an expression to be true, and return its value. It may fail as long as the page is loading."""
        deadline, problem = time.monotonic() + timeout, None
        while True:
            try:
                if value := self.js(f"Promise.resolve(({expression})).then((value) => value instanceof Node || value)"):
                    return value
            except RuntimeError as error:
                problem = error
            if time.monotonic() > deadline:
                raise AssertionError(f"Not true after {timeout} seconds: {expression}") from problem
            time.sleep(0.05)

    def screenshot(self):
        return base64.b64decode(self.call("Page.captureScreenshot", format="png")["data"])

    # ---------- the visitor ----------

    def place(self, selector):
        """The middle of an element, once it is there and stands still. It is scrolled into view."""
        return self.until(f"({PLACE})({json.dumps(selector)})")

    def _mouse(self, kind, x, y, **more):
        self.mouse = x, y
        self.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, **more)

    def move(self, x, y):
        self._mouse("mouseMoved", x, y)

    def hover(self, selector):
        self.move(*self.place(selector))

    def press(self):
        self._mouse("mousePressed", *self.mouse, button="left", buttons=1, clickCount=1)

    def release(self):
        self._mouse("mouseReleased", *self.mouse, button="left", clickCount=1)

    def click(self, selector):
        self.hover(selector)
        self.press()
        self.release()

    def drag(self, selector, dx, dy=0):
        self.hover(selector)
        self.press()
        x, y = self.mouse
        for step in range(1, 9):
            self._mouse("mouseMoved", x + dx * step / 8, y + dy * step / 8, button="left", buttons=1)
        self.release()

    def wheel(self, selector, dx=0, dy=0, ctrl=False):
        self._mouse("mouseWheel", *self.place(selector), deltaX=dx, deltaY=dy, modifiers=2 if ctrl else 0)

    def key(self, name):
        text = {"text": "\r"} if name == "Enter" else {}                # a button is pressed by the character
        for kind, more in (("keyDown", text), ("keyUp", {})):
            self.call("Input.dispatchKeyEvent", type=kind, key=name, code=name, windowsVirtualKeyCode=KEYS[name], **more)

    def write(self, selector, text):
        """Put a text into an input, instead of what is there."""
        self.click(selector)
        self.js("document.activeElement.select()")
        self.call("Input.insertText", text=text)


def _text(details):
    return details.get("exception", {}).get("description") or details["text"]
