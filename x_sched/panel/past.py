"""An invented past for the demos: jobs that never ran, and what the machines would have reported meanwhile."""
import collections
import itertools
import json
import math
import random
from typing import NamedTuple

from .adapter import gpu_row
from .history import STEP_S, sample
from .state import tiles


class Job(NamedTuple):
    machine: str
    gpu: str | None                  # None: it only needs the CPU
    start: float
    end: float
    name: str
    line: str
    gib: float
    cpu: int
    util: float                      # how busy it keeps its GPU, in percent
    card: str = ''


# For each kind of GPU: name, line, GiB, hours, CPU cores
LARGE = {
    '24g': [('yolov8m-coco', 'vision', 12, 2.4, 6), ('whisper-small-ft', 'speech', 11, 2.2, 4), ('ecg-transformer', 'bio', 14, 2.8, 6),
            ('bert-large-ablation', 'nlp', 15, 2.5, 6), ('wav2vec2-ctc', 'speech', 10, 2.1, 4)],
    '32g': [('llama3-8b-probe', 'nlp', 22, 2.2, 6), ('vit-aug-ablation', 'vision', 18, 2.8, 6), ('whisper-lora-dev', 'speech', 14, 1.9, 4),
            ('esm2-fold-debug', 'bio', 20, 2.5, 6), ('sam2-mask-eval', 'vision', 24, 2.1, 6), ('qwen2.5-rag-eval', 'nlp', 18, 1.8, 4)],
    '80g': [('llama3-8b-sft', 'nlp', 38, 4.2, 8), ('vit-huge-pretrain', 'vision', 40, 4.6, 8), ('esm2-3b-finetune', 'bio', 42, 3.8, 8),
            ('whisper-large-v3', 'speech', 32, 3.4, 8), ('sdxl-lora-sweep', 'vision', 34, 3.2, 8), ('mistral-7b-dpo', 'nlp', 39, 4.0, 8)],
    '141g': [('qwen2.5-32b-sft', 'nlp', 76, 5.5, 12), ('llama3-70b-qlora', 'nlp', 84, 6.2, 12), ('alphafold-msa-ft', 'bio', 72, 4.8, 12),
             ('internvl-26b-sft', 'vision', 78, 5.0, 12)],
}
SMALL = {                            # jobs that share a GPU with a large one
    '80g': [('mmlu-eval', 'nlp', 14, 1.8, 4), ('clip-retrieval', 'vision', 12, 1.6, 4), ('librispeech-eval', 'speech', 10, 1.5, 4), ('casp15-score', 'bio', 14, 1.9, 4)],
    '141g': [('gsm8k-eval-batch', 'nlp', 18, 2.2, 4), ('coco-det-eval', 'vision', 16, 2.0, 4), ('bio-embed-infer', 'bio', 16, 2.4, 4)],
}
CPU_ONLY = [('tokenize-c4-shard', 'nlp', 0, 2.2, 12), ('pack-imagenet-wds', 'vision', 0, 2.6, 16), ('extract-mel-spec', 'speech', 0, 1.9, 10),
            ('msa-align-batch', 'bio', 0, 2.8, 14)]


def invent_jobs(nodes, others, begin, ends):
    """One job after the other on each GPU that no one else uses, and on the CPU of each machine. `ends(machine, gpu)` says until when."""
    rng, number, jobs = random.Random(42), itertools.count(1), []

    def fill(machine, gpu, kinds, first, util, start, pauses):
        end = ends(machine, gpu)
        for name, line, gib, hours, cpu in itertools.islice(itertools.cycle(kinds), first, None):
            stop = start + hours * 3600 * rng.uniform(0.75, 1.25)
            if stop > end - 900:
                stop = end - 30
            if stop - start < 900:
                return
            jobs.append(Job(machine, gpu, start, stop, f'{name}-r{next(number):02d}', line, round(gib * rng.uniform(0.9, 1.08), 1), cpu, rng.uniform(*util), f'{line}-exp'))
            start = stop + rng.uniform(*pauses)

    for machine, node in nodes.items():
        if node.get('rented'):                       # a pool in the cloud, whose GPU is only there while it has a job
            fill(machine, '0', LARGE[node['tier']], 0, (70, 90), begin + rng.uniform(3600, 7200), (5400, 14400))
            continue
        for i in range(node['n']):
            if others.get((machine, str(i)), (0,))[0] >= 25:
                continue
            fill(machine, str(i), LARGE[node['tier']], i * 3 + len(machine), (82, 96), begin - rng.uniform(0, 3000), (180, 660))
            if node['tier'] in SMALL and i % 3 != 1:
                fill(machine, str(i), SMALL[node['tier']], i, (14, 24), begin + rng.uniform(1800, 5400), (3600, 7200))
        fill(machine, None, CPU_ONLY, len(machine), (0, 0), begin - rng.uniform(0, 3600), (1200, 3600))
    return jobs


def write(history, nodes, others, jobs, begin, end):
    """Put the jobs into a history, and the samples of the machines that go with them."""
    rng, on = random.Random(7), collections.defaultdict(list)
    for job in jobs:
        on[job.machine, job.gpu].append(job)

    def machine_at(name, node, t):
        wave, gpus = 3.5 * math.sin(t / 1680) + 2.5 * math.cos(t / 4500), []
        running = [j for j in on[name, None] if j.start <= t < j.end]
        for i in map(str, range(node['n'])):
            here, (gib, util, *_) = [j for j in on[name, i] if j.start <= t < j.end], others.get((name, i), (0, 0))
            if node.get('rented') and not here:
                continue
            running += here
            busy = sum(j.util for j in here) + util
            own = sum(j.gib for j in here)
            gpus.append(gpu_row(i, node['gpu'], node['total'], min(node['total'], own + gib + 0.4), own, [{'line': j.line, 'gib': j.gib} for j in here],
                                round(min(99, max(0, busy + wave + rng.uniform(-2, 2))) if busy else rng.uniform(0, 2), 1), idle=not here and util < 15))
        row = {'ok': True, 'gpus': gpus, 'jobs': running}
        if node['cpu']:
            cores = sum(j.cpu for j in running)
            row.update(cpu_cores=node['cpu'], cpu_own_cores=min(node['cpu'], cores), cpu_busy_pct=round(min(94, 100 * cores / node['cpu'] + 8 + rng.uniform(-2, 2)), 1))
        return row

    frames, kpis = [], []
    for minute in range(int(begin // STEP_S) * STEP_S, int(end), STEP_S):
        machines = {name: machine_at(name, node, minute) for name, node in nodes.items()}
        frames += [(name, minute, json.dumps(sample(row, minute))) for name, row in machines.items()]
        kpis.append((minute, json.dumps(tiles(machines, 0))))
    docs = [(attempt := f'{j.name}~{j.start:.0f}', j.machine, j.gpu, j.start, j.end, json.dumps(dict(j._asdict(), attempt=attempt))) for j in jobs]
    with history.lock:
        for table, rows in (('frame', frames), ('kpi', kpis), ('job', docs)):
            history.db.executemany(f"INSERT OR REPLACE INTO {table} VALUES ({','.join('?' * len(rows[0]))})", rows)
        history.db.commit()
