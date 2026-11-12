"""Adapter protocol: collect(machine) -> JSON-compatible timestamped snapshot.
Slurm can implement this protocol later; submission is intentionally unsupported.
"""
from concurrent.futures import ThreadPoolExecutor
from . import local, ssh_nvidia, colab


def collect_all(policy):
    def one(item):
        name, machine = item
        adapter = {'local': local, 'ssh_nvidia': ssh_nvidia, 'colab': colab}[machine['adapter']]
        return name, adapter.collect(machine)
    with ThreadPoolExecutor(max_workers=min(8, len(policy['machines']))) as pool:
        return dict(pool.map(one, policy['machines'].items()))
