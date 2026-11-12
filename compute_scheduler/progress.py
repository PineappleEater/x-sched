"""Job-side atomic progress and measured resource evidence."""
import json
import os
from pathlib import Path
import time
from .storage import atomic, read


def update(done, total, stage='work', **metrics):
    target = os.environ.get('JOB_PROGRESS')
    if target:
        atomic(target, dict(done=done, total=total, stage=stage, ts=time.time(), **metrics))


def report_metrics(**values):
    target = os.environ.get('JOB_METRICS')
    if target:
        atomic(target, dict(read(target, {}) or {}, **values))
    print(json.dumps({'compute_scheduler_metrics': values}), flush=True)
