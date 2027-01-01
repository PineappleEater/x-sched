"""Nodes without a network: their directories are on this computer, and what would run over SSH runs here."""
import os
import tempfile
import time
import unittest
from unittest import mock

from support.hubs import add_host, new_hub, run_att

from x_sched.kernel import relay_commands, relay_runner

# Tests make files look old by changing their date. What the file system notes on its own says that they were written just now.
by_date = mock.patch.object(relay_commands, 'WRITTEN', 'written = lambda s: s.st_mtime')


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)


class FakeSSH(relay_runner.Runner):
    """Notes which node each command was for, and runs it here. `corrupt` is called after each copy."""

    def __init__(self):
        self.calls, self.corrupt = [], None

    def argv(self, alias, cmd='bash -s'):
        return ['FAKE', alias or 'local', cmd]

    def run(self, argv, input=None, timeout=600, env=None):
        self.calls.append(('run', argv[1], argv[2][:60]))
        return super().run(['bash', '-c', argv[2]], input=input, timeout=timeout)

    def pipe(self, src_argv, dst_argv, bps, timeout, src_input=None, dst_input_prefix=None, env=None):
        self.calls.append(('pipe', src_argv[1] if src_argv[0] == 'FAKE' else 'local', dst_argv[1], bps))
        source = ['bash', '-c', src_argv[2]] if src_argv[0] == 'FAKE' else src_argv
        result = super().pipe(source, ['bash', '-c', dst_argv[2]], 0, timeout)
        if self.corrupt:
            self.corrupt()
        return result


class RelayCase(unittest.TestCase):
    """The nodes a and b with a GPU of `gib` GiB each. Results of the line `rl` go to a. `self.dirs` has the directories of both nodes."""

    gib, line, config, relay = 24.0, 'rl', {}, {}

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.td, self.now = folder.name, time.time()
        self.dirs = {pool: {kind: os.path.join(self.td, pool[5:], kind) for kind in ('work', 'data')} for pool in ('pool:a', 'pool:b')}
        for path in [path for dirs in self.dirs.values() for path in dirs.values()]:
            os.makedirs(path)
        relay = dict(inline=True, agent_configs=os.path.join(self.td, 'none'), pool_dirs=self.dirs, **self.relay)
        self.hub = new_hub(self.td, **{'pools': {'pool:a': {'ssh': 'host-a'}, 'pool:b': {'ssh': 'host-b'}}, 'line_home': {self.line: 'pool:a'},
                                       'solver': {'allow_stage': True}, 'relay': relay, **self.config})
        self.addCleanup(self.hub.db.con.close)
        self.fake = self.hub.relay.runner = FakeSSH()
        for name in 'ab':
            add_host(self.hub, name, f'pool:{name}', self.now, {'0': self.gib}, cpu_phys=0.0)

    def submit(self, name, script='#!/usr/bin/env bash\nexit 1\n', **header):
        answer = self.hub.op_submit([dict(name=name, script=script, header=header)], self.now)
        self.assertEqual(answer['accepted'], [name], answer)
        return self.hub.tasks[name]

    def finish_on(self, task, host):
        self.hub.end_attempt(run_att(self.hub, task, f'{host}/0', self.now), 0, self.now + 1, '')
        for _ in range(3):
            self.hub.relay.pump()
