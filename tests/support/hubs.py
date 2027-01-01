"""A Hub that runs in the test, and nodes that only report."""
import os
import threading
import time
import unittest
from pathlib import Path

from support.home import new_folder

from x_sched.kernel import hub_http
from x_sched.kernel.hub import Hub
from x_sched.kernel.schema import Attempt, family
from x_sched.providers import COLAB_POOL


def new_hub(folder, **config):
    """A Hub that keeps everything in `folder`. Without other settings it knows the nodes a and b, each with a pool of its own."""
    os.makedirs(folder, exist_ok=True)
    key = Path(folder, 'admin.key')
    key.write_text('test-key')
    return Hub({'keys': {'admin': str(key)}, 'db': str(Path(folder, 'hub.db')), 'stale_s': 60, 'pools_of_host': {'a': 'pool:a', 'b': 'pool:b'}, **config}, folder)


def new_cloud_hub(folder, **config):
    """A Hub that also knows Colab. Its node is node-a."""
    return new_hub(folder, **{'pools_of_host': {'node-a': 'pool:a', 'cloud-colab': COLAB_POOL}, **config})


def serve(case, hub, port=0, rounds=True):
    """Let the Hub answer over HTTP until the test ends, and return its address. Without `rounds` only what needs no answer from its loop."""
    if rounds:
        loop = threading.Thread(target=hub.loop, daemon=True)
        loop.start()
        case.addCleanup(loop.join, 5.0)
        case.addCleanup(hub.stop)
    server = hub_http._ReusableHTTPServer(('127.0.0.1', port), hub_http.make_handler(hub))
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    case.addCleanup(server.server_close)
    case.addCleanup(server.shutdown)
    return f'http://127.0.0.1:{server.server_port}'


def add_host(hub, name, pool, now, cards=None, *, cpu=32.0, ram=64.0, cpu_phys=None, caps=(), tier='24g', load1m=0.0):
    """A node reports: `cards` has the GiB of each GPU, {'0': 24.0} if not given."""
    gpus = {i: dict(tier=tier, limit_gib=gib, state='up') for i, gib in ({'0': 24.0} if cards is None else cards).items()}
    hub.op_poll(dict(host=name, hb=dict(pool=pool, cpu=cpu, cpu_phys=cpu if cpu_phys is None else cpu_phys, ram_gib=ram, paused=False, caps=list(caps), cards=gpus,
                                        running=[], load1m=load1m)), now)


def submit(hub, name, now, script='#!/bin/bash\nsleep 1\n', **header):
    answer = hub.op_submit([dict(name=name, script=script, header=header)], now)
    assert answer['accepted'] == [name], answer
    return hub.tasks[name]


def run_att(hub, task, slot, started, samples=None, receipt=None):
    """The job runs on `slot` since `started`."""
    host, _, gpu = slot.partition('/')
    attempt = Attempt(f'{task.id}~1', task.id, host, slot, gpu, task.req, 'running', started, started, receipt=dict(receipt or {}), samples=dict(samples or {}))
    hub.attempts[attempt.id] = attempt
    task.state = 'running'
    return attempt


def round_(hub, now):
    """One round of the Hub, without the solver."""
    hub.snap = hub.build_snapshot(now)
    hub.publish(now, 0.0, 0)
    return hub.snap


class HubCase(unittest.TestCase):
    """A Hub with a node for each entry of `nodes`, which has the GiB of its GPUs. `config` has settings of the Hub, and `self.td` is its directory."""

    nodes, config = {'a': [24.0], 'b': [24.0]}, {}

    def setUp(self):
        self.td, self.now = new_folder(self), time.time()
        self.hub = new_hub(self.td, **self.config)
        self.addCleanup(self.hub.db.con.close)
        for name, gpus in self.nodes.items():
            add_host(self.hub, name, 'pool:drive' if name == 'colab' else f'pool:{name}', self.now, {str(i): gib for i, gib in enumerate(gpus)})

    def seed_fam(self, name, vram=None, ram=None):
        """What earlier jobs of this kind used."""
        seen = self.hub.fam.setdefault((family(name), '24g'), {})
        seen.update({key: list(values) for key, values in (('vram', vram), ('ram', ram)) if values})
