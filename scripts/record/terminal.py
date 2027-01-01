"""A terminal as a web page, and a session in it with real commands."""
import base64
import html
import json
import random
import re
import time
from pathlib import Path

import gif

from x_sched.panel import server

FONTS = Path(server.STATIC) / "fonts"
COLORS = {"1": "bold", "2": "dim", "31": "red", "32": "green", "33": "yellow", "34": "blue", "35": "violet", "36": "cyan", "90": "gray"}
STYLE = """
* { box-sizing: border-box; margin: 0 }
body { display: flex; gap: 18px; height: 100vh; padding: 22px; overflow: hidden; color: #c9d1d9; font: 13px/1.5 Sans;
       background: radial-gradient(1100px 600px at 12% 0%, #3987e533, transparent 60%), radial-gradient(900px 600px at 100% 100%, #199e7024, transparent 60%), #0a0e15 }
.window { flex: 1; display: flex; flex-direction: column; overflow: hidden; border: 1px solid #2b3445; border-radius: 12px; background: #0d1117; box-shadow: 0 24px 60px #0008 }
.window > header { display: flex; align-items: center; gap: 8px; padding: 8px 14px; border-bottom: 1px solid #232b38; background: #161b24; color: #8b949e; font-size: 12.5px }
.window > header > i { width: 12px; height: 12px; border-radius: 50%; background: var(--c) }
.window > header > span { flex: 1; text-align: center }
#text { flex: 1; padding: 16px 20px; overflow: hidden; font: 13.6px/1.52 Mono; white-space: pre-wrap }
.bold { font-weight: 700 } .dim { opacity: .6 } .red { color: #ff7b72 } .green { color: #3fb950 } .yellow { color: #e3b341 } .blue { color: #58a6ff }
.violet { color: #d2a8ff } .cyan { color: #39c5cf } .gray { color: #7d8590 } .typed { color: #f0f6fc }
.cursor { display: inline-block; width: 8px; height: 17px; margin-left: 1px; background: #c9d1d9; vertical-align: -3px }
"""


def font(name, file):
    data = base64.b64encode(next(FONTS.glob(file)).read_bytes()).decode()
    return f"@font-face {{ font-family: {name}; font-weight: 100 900; src: url(data:font/woff2;base64,{data}) }}"


def colored(text):
    """The output of a command as HTML."""
    out, classes = [], set()
    for i, part in enumerate(re.split(r"\x1b\[([\d;]*)m", text)):
        if i % 2:                                                   # it sets colors
            for code in part.split(";"):
                classes = classes | {COLORS[code]} if code in COLORS else set()
        elif part:
            out.append(f'<span class="{" ".join(sorted(classes))}">{html.escape(part)}</span>' if classes else html.escape(part))
    return "".join(out)


class Terminal:
    """`beside` makes the HTML of a second window, each time a picture is taken."""

    def __init__(self, page, title, width, height, style="", beside=None):
        self.page, self.beside, self.frames, self.text, self.rng = page, beside, [], "", random.Random(4)
        page.size(width, height)
        dots = "".join(f'<i style="--c: {color}"></i>' for color in ("#ff5f57", "#febc2e", "#28c840"))
        style = font("Mono", "JetBrainsMono-latin-*.woff2") + font("Sans", "Inter-latin-*.woff2") + STYLE + style
        page.show(f'<!doctype html><style>{style}</style><div class="window"><header>{dots}<span>{html.escape(title)}</span></header><div id="text"></div></div>'
                  + ('<div class="window" id="beside"></div>' if beside else ""))

    def shoot(self, ms, more="", cursor=True):
        """Take a picture that stays for so long. `more` is only on this one."""
        text = self.text + more + ('<span class="cursor"></span>' if cursor else "")
        self.page.js(f"text.innerHTML = {json.dumps(text)}; text.scrollTop = text.scrollHeight" + (f"; beside.innerHTML = {json.dumps(self.beside())}" if self.beside else ""))
        self.frames.append((self.page.screenshot(), ms))

    def write(self, text):
        self.text += text

    def type(self, text, steps=(2, 4)):
        done = 0
        while done < len(text):
            done += self.rng.randint(*steps)
            self.shoot(50, f'<span class="typed">{html.escape(text[:done])}</span>')
        self.write(f'<span class="typed">{html.escape(text)}</span>\n')


def record(page, lab, path):
    terminal = Terminal(page, "zsh \u2014 ~/llm-sweep", 1200, 700)
    prompt = '<span class="blue">~/llm-sweep</span> <span class="green bold">\u276f</span> '
    for command, ms in (("x-sched run -n llama3-8b-lora-s4 --line nlp --gpu 40G -- python train.py --model llama3-8b --lora --seed 4", 1500),
                        ("x-sched ps", 2600), ("x-sched why llama3-8b-lora-s4", 2800), ("x-sched logs llama3-8b-lora-s0 -n 7", 3600)):
        terminal.write(prompt)
        terminal.shoot(500)
        terminal.type(command)
        terminal.write(colored(lab.run(command)) + "\n\n")
        terminal.shoot(ms, prompt)
        if "run" in command:
            time.sleep(2.5)                                         # until the solver has looked at it
    lab.run("x-sched cancel llama3-8b-lora-s4")
    gif.save(terminal.frames, path)
