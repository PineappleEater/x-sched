"""Opens the dashboard of the demo in Chrome and uses it like a visitor. Skipped where there is no Chrome."""
import importlib.util
import json
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from x_sched.panel import demo, server

spec = importlib.util.spec_from_file_location("chrome", Path(__file__).resolve().parents[1] / "scripts" / "chrome.py")
chrome = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chrome)

READY = {"overview": ("#machines .gpu-chart .stroke[d^=M]", "#trend-chart .trend-line", "#queue tr"), "timeline": ("#lanes .job",), "rules": ("#rules-rows .rule-gpu",)}


@unittest.skipUnless(chrome.find(), "there is no Chrome here")
class PageCase(unittest.TestCase):
    hub, dashboard = demo.DemoHub, demo.DASHBOARD

    @classmethod
    def setUpClass(cls):
        with mock.patch.multiple(demo, DemoHub=cls.hub, DASHBOARD=cls.dashboard):
            cls.server = server.make_server(["--demo", "--port", "0"])
        cls.state = cls.server.RequestHandlerClass.st
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"
        threading.Thread(target=cls.server.serve_forever, args=(0.02,), daemon=True).start()
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(cls.server.shutdown)
        cls.page = chrome.Chrome()
        cls.addClassCleanup(cls.page.close)

    def setUp(self):
        self.state.hub.play("reset")
        self.state.refresh()
        self.page.size(1440, 900)
        self.page.open(self.url + "/favicon.svg")
        self.page.js("localStorage.clear()")
        self.page.errors.clear()

    def tearDown(self):
        self.assertEqual(self.page.errors, [])

    def show(self, part, lang="en"):
        self.page.open(f"{self.url}/?lang={lang}#{part}")
        for selector in READY[part]:
            self.wait(selector)

    def wait(self, selector, what="true"):
        """Until there is such an element, and `what` holds for it: an expression about `node`."""
        return self.page.until(f"[...document.querySelectorAll({json.dumps(selector)})].some((node) => {what})")

    def gone(self, selector):
        return self.page.until(f"![...document.querySelectorAll({json.dumps(selector)})].some((node) => node.checkVisibility({{ visibilityProperty: true }}))")

    def text(self, selector):
        return self.page.js(f"document.querySelector({json.dumps(selector)}).innerText")

    def texts(self, selector):
        return self.page.js(f"[...document.querySelectorAll({json.dumps(selector)})].map((node) => node.innerText)")

    def policy(self, *path):
        value = self.state.hub.policy
        for key in path:
            value = value.get(key, {})
        return value


class PageTests(PageCase):
    def change(self, change):
        """Let `change(snapshot, now)` work on all that the Hub answers from now on."""
        ask = self.state.hub.snapshot

        def snapshot(now):
            snap = ask(now)
            change(snap, now)
            return snap
        self.addCleanup(self.state.refresh)
        self.addCleanup(self.state.hub.__dict__.pop, "snapshot")
        self.state.hub.snapshot = snapshot
        self.state.refresh()

    def add(self, *machines, jobs=()):
        """Further machines report to the Hub, each with a GPU, and further jobs wait, each for a line of its own."""
        def more(snap, now):
            for name in machines:
                snap["hosts"][name] = dict(pool="pool:new", last=now)
                snap["slots"][name + "/0"] = dict(host=name, index="0", tier="80g", vram=78, state="up")
            snap["tasks"].update({name: dict(state="pending", line=name) for name in jobs})
        self.change(more)

    # ---------- all parts ----------

    def test_every_part_opens_in_both_languages(self):
        for lang, titles in (("en", ["Overview", "Timeline", "Rules"]), ("zh", ["\u603b\u89c8", "\u65f6\u95f4\u7ebf", "\u7528\u5361\u89c4\u5219"])):
            for part, title in zip(READY, titles):
                self.show(part, lang)
                self.assertEqual(self.text("#page-title"), title)

    def test_the_machines_have_the_same_order_everywhere(self):
        self.change(lambda snap, now: snap.update(hosts=dict(reversed(snap["hosts"].items()))))
        for part, rows, names in (("overview", "#machines > *", demo.DASHBOARD["order"]), ("timeline", "#lanes > *", demo.DASHBOARD["order"]), ("rules", "#rules-rows > *", [*demo.NODES])):
            self.show(part)
            self.assertEqual(self.page.js(f"[...document.querySelectorAll({json.dumps(rows)})].map((node) => node.id.replace(/^[a-z]+-/, ''))"), names)

    def test_no_part_is_wider_than_a_phone(self):
        self.page.size(390, 844, touch=True)
        for part in READY:
            self.show(part)
            self.assertLessEqual(self.page.js("document.documentElement.scrollWidth"), 390, part)

    def test_the_side_bar(self):
        self.show("overview")
        self.page.click('#contents [data-part="section-queue"]')
        self.page.until("scrollY > 300")
        self.page.drag("#side-resizer", 80)
        width = self.page.js("document.querySelector('#side').offsetWidth")
        self.page.click("#theme")
        self.assertEqual(self.page.js("document.querySelector('#side-toggle').click(), document.querySelector('.app').getAnimations().length"), 1, "it glides")
        self.gone("#side")
        self.show("overview")                                       # the browser remembers all of this
        self.assertEqual(self.page.js("document.documentElement.dataset.theme"), "light")
        self.gone("#side")
        self.page.click("#side-toggle")
        self.assertEqual(self.page.js("document.querySelector('#side').offsetWidth"), width)

    def test_the_language_can_be_changed(self):
        self.show("overview")
        self.page.click("#language")
        self.page.until("document.documentElement.lang === 'zh-CN' && document.querySelector('#machines .gpu')")
        self.page.click("#language")
        self.page.until("document.documentElement.lang === 'en' && document.querySelector('#machines .gpu')")

    def test_it_says_so_if_the_hub_is_silent(self):
        self.show("overview")
        ask, self.state.hub.get = self.state.hub.get, None          # calling it raises an error
        self.addCleanup(setattr, self.state.hub, "get", ask)
        self.page.until("document.querySelector('#alerts-badge').innerText === '2'")
        self.state.last_ok = time.time() - 40
        self.wait("#updated .dot.bad")
        self.assertRegex(self.text("#updated"), r"No connection for \d+s")

    # ---------- the overview ----------

    def test_the_overview(self):
        self.show("overview")
        self.assertEqual((len(self.texts("#tiles > *")), len(self.texts("#machines > *"))), (6, 4))
        self.page.hover('#tiles [data-key="tile-memory"]')
        self.wait('[data-key="tile-memory"] .tile-more', "node.checkVisibility({ visibilityProperty: true }) && node.innerText.includes('NLP & Agents')")

    def test_the_trends(self):
        self.show("overview")
        for choice in ('[data-metric="running"]', '[data-range="1h"]', '[data-step="60"]'):
            self.page.click("#section-trends " + choice)
            self.wait(f'#section-trends {choice}[aria-pressed="true"]')
        self.page.until("import('/static/js/state.js').then(({ state }) => state.trends.step === 60 && state.trends.end - state.trends.begin < 4000)")        # the answer
        lines = len(self.texts("#trend-chart .trend-line"))
        self.page.click('#trend-table [data-series="gpu-node-a"] button')
        self.page.until(f"document.querySelectorAll('#trend-chart .trend-line').length === {lines - 1}")
        self.page.hover("#trend-chart")
        self.wait(".tip", "!node.hidden && node.innerText.includes('workstation') && !node.innerText.includes('gpu-node-a')")
        line = self.page.js("document.querySelector('.trend-cursor').getBoundingClientRect().x")
        y = self.page.mouse[1]
        self.page.move(0, 0)
        self.wait(".tip", "node.hidden")
        self.page.move(line, y)
        self.wait(".trend-cursor", "node.matches(':hover')")        # it has come under the pointer, which stands still
        self.assertFalse(self.page.js("document.querySelector('.tip').hidden"))
        self.page.drag("#trend-chart", 200)
        self.wait('#trend-tools [data-key="reset"]')
        self.page.click('#trend-tools [data-key="reset"]')
        self.gone('#trend-tools [data-key="reset"]')

    def test_the_queue(self):
        self.show("overview")
        for order in ("ascending", "descending"):
            self.page.click('#queue [data-sort="needs"]')
            self.wait(f'#queue th[aria-sort="{order}"]')
        self.assertIn("94.6 GiB", self.texts("#queue tbody tr")[0])
        self.page.click("#queue tbody tr")
        self.wait("#queue .job-more", "node.innerText.includes('Claude Code')")
        self.page.click('#queue-categories [data-category="dependency"]')
        self.wait("#queue tbody tr", "node.innerText.includes('bio-ecg-summary')")
        for category in ("running", "dependency"):                  # the page is drawn again while it still has the jobs of the last category
            self.page.js(f"""import('/static/js/queue.js').then(({{ drawQueue }}) => {{ document.querySelector('[data-category="{category}"]').click(); drawQueue(); }})""")

    def test_the_drawer_of_a_machine_has_room_for_many_others(self):
        self.add(*(f"gpu-node-{i:02}" for i in range(16)))
        for width in (1440, 390):
            self.page.size(width, 844)
            self.show("overview")
            self.page.click("#machine-gpu-node-07 .gpu")
            self.page.until("document.querySelectorAll('.machine-dots button').length === 20")
            self.wait("#machine-drawer .close", f"node.getBoundingClientRect().right <= {width}")
            self.assertGreater(self.page.js("document.querySelector('#machine-title').offsetWidth"), 120)

    def test_a_machine_in_its_drawer(self):
        self.show("overview")
        self.page.click('#machine-gpu-node-a .gpu[data-gpu="1"]')
        self.wait("#machine-title", "node.innerText === 'gpu-node-a \u00b7 GPU1'")
        self.page.click('#machine-drawer [data-access="lent"]')
        self.wait('#machine-drawer [data-access="lent"][aria-pressed="true"]')
        self.assertEqual(self.policy("gpu_access", "gpu-node-a", "1", "state"), "lent")
        for view, found in (("hour", ".hour-chart"), ("resources", ".facts"), ("speed", ".speed")):
            self.page.click(f'#machine-drawer [data-view="{view}"]')
            self.wait("#machine-drawer " + found)
        self.page.click('#machine-drawer [data-view="resources"]')
        self.page.click('#machine-drawer [data-show-gpu=""]')
        self.wait("#machine-drawer .facts + p", "node.previousElementSibling.innerText.includes('python3 probe.py')")
        self.page.click("#machine-drawer [data-queue]")
        self.gone("#machine-drawer")
        self.wait("#queue-machine", "node.value === 'gpu-node-a'")
        self.page.click('#machine-gpu-node-b [data-view="jobs"]')
        self.wait("#machine-drawer", "!node.hidden")
        self.page.key("Escape")
        self.gone("#machine-drawer")

    def test_alerts_are_read_once(self):
        self.show("overview")
        self.wait("#alerts-badge", "node.innerText === '1'")
        self.page.click("#alerts-open")
        self.wait("#alerts li", "node.innerText.includes('bio-ecg-eval-k11')")
        self.page.click("#alerts-mark-read")
        self.wait("#alerts-badge", "node.innerText === '0'")
        self.page.key("Escape")
        self.gone("#alerts-drawer")
        self.show("overview")
        self.wait('[data-key="tile-alerts"]', "node.innerText.includes('All of them read')")

    def test_the_buttons_of_the_demo(self):
        self.show("overview")
        for action, says in (("storm", "has placed 16 of 18 jobs"), ("guard", "only 9% busy"), ("fix", "94% busy"), ("lend", "GPU 6 of gpu-node-a is lent"), ("fast", "15 minutes"),
                             ("reset", "Try what happens")):
            self.page.click(f'#demo-bar [data-action="{action}"]')
            self.wait("#demo-bar p", f"node.innerText.includes({json.dumps(says)})")
            if action == "storm":
                self.wait('[data-key="tile-jobs"] .tile-value', "node.innerText.startsWith('23')")

    # ---------- the timeline ----------

    def window(self):
        return self.page.js("import('/static/js/timeline-window.js').then(({ windowNow }) => windowNow())")

    def test_the_timeline_names_a_job_only_under_the_pointer(self):
        self.show("timeline")
        self.assertEqual(set(self.texts("#lanes .strip")), {""})
        self.page.hover("#lanes-workstation .job")
        self.wait(".tip", "!node.hidden && /-r\\d+/.test(node.querySelector('.pop-head').innerText)")
        self.page.hover("#lanes-workstation header")
        self.gone(".tip")

    def test_the_timeline_moves_and_zooms(self):
        self.show("timeline")
        begin, end = self.window()
        self.page.drag("#lanes-workstation .track", 300)
        self.assertLess(self.window()[1], end)
        self.page.wheel("#lanes-workstation .track", dy=-300, ctrl=True)
        self.assertLess(self.window()[1] - self.window()[0], (end - begin) / 2)
        before = self.window()
        self.assertEqual(self.text("#timeline-tools .count"), " \u2013 ".join(time.strftime("%m/%d %H:%M", time.localtime(ts)) for ts in before))
        self.page.drag("#ruler", 200)
        self.assertTrue(before[0] < self.window()[0] < self.window()[1] < before[1])
        self.page.click('#timeline-tools [data-move="0"]')
        self.wait('#timeline-tools [data-range="24h"][aria-pressed="true"]')
        self.page.click("#lanes-workstation .job:nth-of-type(6)")
        self.assertLess(self.window()[1] - self.window()[0], (end - begin) / 2)
        self.wait(".tip", "!node.hidden")

    def test_the_timeline_of_one_line(self):
        self.show("timeline")
        self.page.click('#timeline-tools [data-line="bio"]')
        self.wait("#lanes .job.faint")
        self.page.click('#timeline-tools [data-range="3h"]')
        lanes = len(self.texts("#lanes .lane"))
        self.page.click("#timeline-tools [data-busy]")
        self.page.until("[...document.querySelectorAll('#lanes .lane')].every((lane) => lane.querySelector('.job:not(.faint)'))")
        self.assertTrue(0 < len(self.texts("#lanes .lane")) < lanes)

    def test_the_days_on_an_axis_when_summer_time_ends(self):
        self.page.call("Emulation.setTimezoneOverride", timezoneId="America/New_York")
        self.addCleanup(self.page.call, "Emulation.setTimezoneOverride", timezoneId="")
        ticks = "import('/static/js/axis.js').then(({ timeTicks }) => timeTicks(...['2026-10-30T12:00', '2026-11-03T12:00'].map((text) => new Date(text) / 1000), 5))"
        self.assertEqual(self.page.js(ticks + ".then((ticks) => ticks.map(({ ts, text }) => [new Date(1000 * ts).getHours(), text]))"), [[0, "10/31"], [0, "11/01"], [0, "11/02"], [0, "11/03"]])

    # ---------- the rules ----------

    def test_edits_wait_until_they_are_applied(self):
        self.show("rules")
        self.gone("#apply-bar")
        self.page.click('#rules-gpu-node-a [data-value="greedy"]')
        self.page.write('#rules-workstation [data-path*="gpu_cap_gib"]', "20")
        self.page.click('[data-key="sharing-gpu-node-a"] .pip:nth-child(6)')
        self.page.drag('[data-key="sharing-gpu-node-b"] [data-path*="share_util_pct"]', 60)
        self.assertEqual(len(self.texts("#edits li")), 4)
        self.assertIn("gpu-node-a: base GPUs 4 \u2192 6", self.texts("#edits li"))
        self.assertEqual(self.policy("machines", "gpu-node-a", "mode"), "balanced")
        self.page.click("#apply")
        self.gone("#apply-bar")
        self.assertEqual((self.policy("machines", "gpu-node-a", "mode"), self.policy("machines", "gpu-node-a", "base_cards")), ("greedy", 6))
        self.assertEqual(self.policy("machines", "workstation", "tune", "greedy", "gpu_cap_gib"), 20)
        self.show("rules")
        self.assertEqual(self.page.js("document.querySelector('#rules-workstation [data-path*=gpu_cap_gib]').value"), "20")

    def test_nothing_can_be_edited_while_edits_are_on_their_way(self):
        self.show("rules")
        post = self.state.hub.post
        self.addCleanup(self.state.hub.__dict__.pop, "post")
        self.state.hub.post = lambda *args: (time.sleep(1), post(*args))[1]
        self.page.click('#rules-gpu-node-a [data-value="greedy"]')
        self.page.click("#apply")
        self.page.click('#rules-gpu-node-b [data-value="gentle"]')
        self.assertEqual(self.texts("#edits li"), ["gpu-node-a: mode Balanced \u2192 Greedy"])
        self.gone("#apply-bar")
        self.assertEqual((self.policy("machines", "gpu-node-a", "mode"), self.policy("machines", "gpu-node-b", "mode")), ("greedy", "balanced"))
        self.page.click('#rules-gpu-node-b [data-value="gentle"]')
        self.assertEqual(self.texts("#edits li"), ["gpu-node-b: mode Balanced \u2192 Gentle"])

    def test_a_number_goes_where_it_is_typed(self):
        self.show("rules")
        lines = self.texts("#limit-rows .line")
        self.page.write('[data-path*="vision"]', "2")
        self.assertEqual(self.texts("#limit-rows .line"), lines, "nothing moves")
        self.add(jobs=["acoustics"])                                # a line that is new comes before the others
        self.wait("#limit-rows .line", "node.innerText.toLowerCase() === 'acoustics'")
        self.page.call("Input.insertText", text="5")
        self.assertEqual(self.texts("#edits li"), ["Weight of Vision 1 \u2192 25"])

    def test_what_applies_already_is_no_edit(self):
        self.show("rules")
        for path, value in (('#rules-workstation [data-path*="gpu_margin_gib"]', "1"), ('[data-path*="speech"]', "1")):
            self.assertEqual(self.page.js(f"document.querySelector({json.dumps(path)}).value"), value)
            self.page.write(path, "3")
            self.assertEqual(len(self.texts("#edits li")), 1)
            self.page.write(path, value)
            self.gone("#apply-bar")

    def test_a_machine_that_is_new(self):
        self.show("rules")
        self.add("gpu-node-new")
        self.wait("#machine-status", "node.innerText.includes('gpu-node-new')")
        self.assertEqual(len(self.texts("#rules-rows > *")), 3)
        self.page.js("dispatchEvent(new HashChangeEvent('hashchange'))")          # as if the page was opened again
        self.wait("#rules-gpu-node-new .rule-gpu")

    def test_the_highlight_slides_to_the_choice(self):
        self.show("rules")
        self.page.js("window.thumb = document.querySelector('#rules-gpu-node-a .thumb')")
        self.page.click('#rules-gpu-node-a [data-value="greedy"]')
        self.page.until("thumb.isConnected && Math.abs(thumb.getBoundingClientRect().left - document.querySelector('#rules-gpu-node-a [data-value=greedy]').getBoundingClientRect().left) < 1")

    def test_edits_stay_if_the_hub_refuses_them(self):
        self.show("rules")
        post, self.state.hub.post = self.state.hub.post, lambda path, body: (400, {"error": "Not today"})
        self.addCleanup(setattr, self.state.hub, "post", post)
        self.page.click('#rules-gpu-node-a [data-value="gentle"]')
        self.page.click("#apply")
        self.wait(".toast.failed", "node.innerText.endsWith('Not today')")
        self.assertEqual(len(self.texts("#edits li")), 1)
        self.page.click("#discard")
        self.gone("#apply-bar")

    def test_a_gpu_is_lent_at_once(self):
        self.show("rules")
        self.page.click('#rules-gpu-node-a [data-value="greedy"]')
        self.page.click('#rules-gpu-node-a .rule-gpu[data-index="2"]')
        self.page.write("#access-note", "Lin until Friday")
        self.page.click('#access-menu [data-state="lent"]')
        self.wait('#rules-gpu-node-a .rule-gpu.lent[data-index="2"]')
        self.assertEqual(self.policy("gpu_access", "gpu-node-a", "2", "note"), "Lin until Friday")
        self.page.js("document.activeElement.blur(), document.querySelector('#rules-gpu-node-a [data-index=\"2\"]').focus()")          # as if another window was in front
        self.assertFalse(self.page.js("!document.querySelector('.tip').hidden && document.querySelector('.tip').innerText.startsWith('GPU2')"), "the pointer is elsewhere")
        self.assertEqual(self.policy("machines", "gpu-node-a", "mode"), "balanced", "other edits are not sent along")
        self.page.click("#apply")                                   # also while the message about the GPU is there
        self.gone("#apply-bar")
        self.assertEqual(self.policy("machines", "gpu-node-a", "mode"), "greedy")

    def test_a_gpu_is_lent_with_the_keyboard(self):
        self.show("rules")
        self.page.js("document.querySelector('#rules-gpu-node-a [data-index=\"2\"]').focus()")
        for key, focused in (("Enter", '#access-menu [data-state="use"]'), ("Escape", '#rules-gpu-node-a [data-index="2"]')):
            self.page.key(key)
            self.page.until(f"document.activeElement.matches({json.dumps(focused)})")
        self.gone("#access-menu")
        self.wait(".tip", "!node.hidden && node.innerText.startsWith('GPU2 \u00b7 Usable')")
        self.state.hub.post("/v1/policy", {"patch": {"cards": {"gpu-node-a/2": {"state": "lent"}}}, "actor": "somebody else"})
        self.state.refresh()
        self.wait(".tip", "node.innerText.startsWith('GPU2 \u00b7 Lent')")


BAD = '"><img src=x>'


class Hostile(demo.DemoHub):
    """Whatever a user or a machine can name has a piece of a page in its name."""

    fixed = {"running", "pending", "up", "acquirable", "colab", "use", "lent", "off", "gentle", "balanced", "greedy"}          # words of the Hub itself
    by_name = {"hosts", "slots", "tasks", "attempts", "progress", "cpu_by_job", "gpu_access", "machines", "line_weights"}

    def get(self, path, timeout=None):
        return self.spoil(super().get(path))

    def spoil(self, value, key=""):
        if isinstance(value, dict):
            return {self.spoil(k) if key in self.by_name else k: self.spoil(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [self.spoil(v) for v in value]
        return value + BAD if isinstance(value, str) and not value.isdigit() and value not in self.fixed else value

    def snapshot(self, now):
        snap = super().snapshot(now)
        snap["tasks"]["bio-ecg-report"] = snap["tasks"]["bio-ecg-summary"]           # two that wait for the same jobs share a row
        return snap

    def post(self, path, body):
        return 400, {"error": BAD}


class HostilePageTests(PageCase):
    hub, dashboard = Hostile, {"demo": True, "order": [], "roles": {}, "lines": [], "machines": {}}

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        past = cls.state.hist
        past.db.execute("UPDATE frame SET host = host || ?", (BAD,))
        past.db.execute("UPDATE job SET host = host || ?1, data = json_set(data, '$.name', json_extract(data, '$.name') || ?1)", (BAD,))
        past.load_recent(time.time())

    def press(self, *selectors):
        """Press all such elements, one after the other. No name becomes a part of the page."""
        for selector in selectors:
            pressed = self.page.js(f"""(() => {{
              const all = () => document.querySelectorAll({json.dumps(selector)});
              let k = 0;
              for (; k < all().length && !document.images.length; k += 1) all()[k].click();
              return k;
            }})()""")
            self.assertGreater(pressed, 0, selector)
            self.look(f"{selector}, number {pressed}")

    def point(self, selector):
        self.page.hover(selector)
        self.wait(".tip", "!node.hidden")
        self.look(selector)

    def look(self, where):
        self.assertEqual(self.page.js("document.images.length"), 0, where)

    def test_names_are_only_text(self):
        self.show("overview")
        self.look("the overview")
        self.state.hub.play("storm")                                # now there are jobs that wait
        self.state.refresh()
        self.show("overview")
        self.point("#trend-chart")
        for category in ("running", "resource", "dependency"):
            self.press(f'[data-category="{category}"]')
            self.wait(f'[data-category="{category}"][aria-pressed="true"]')
            self.press("#queue [data-open]")
        self.press("#machines .gpu", "#machine-drawer [data-view]")
        for k in range(len(self.texts(".machine-dots button"))):
            for view in ("hour", "resources", "speed", "jobs"):
                self.press(f".machine-dots button:nth-child({k + 1})", f'#machine-drawer [data-view="{view}"]', "[data-show-gpu]")
        self.press("#alerts-open")
        self.assertIn(BAD, self.text("#alerts"))
        self.show("timeline")
        self.look("the timeline")
        self.point("#lanes .job")
        self.press("#timeline-tools [data-line]")
        self.show("rules")
        self.look("the rules")
        self.point(".rule-gpu.lent")
        self.press("#rules-rows .rule-gpu", '#access-menu [data-state="off"]')
        self.wait(".toast.failed", f"node.innerText.endsWith({json.dumps(BAD)})")
        self.look("the message")
        self.press('#rules-rows [data-value="gentle"]')
        self.page.write('[data-path*="lines"]', "2")
        self.look("the edits")
        self.assertIn(BAD, self.text("#edits"))
