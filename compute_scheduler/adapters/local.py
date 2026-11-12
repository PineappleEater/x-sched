"""Bounded, read-only NVIDIA and Linux proc telemetry."""
import csv
import io
import os
from pathlib import Path
import shutil
import subprocess
import time
from .container import limits
from .cpu import sample
from .memory import pressure


def parse_nvidia(output):
    result = {}
    for fields in csv.reader(io.StringIO(output)):
        if not fields:
            continue
        idx, total, used, util, temperature = (x.strip() for x in fields)
        result[idx] = dict(total_gib=float(total) / 1024, used_gib=float(used) / 1024,
                           util=float(util), temperature=float(temperature))
    return result


def collect(machine):
    now = time.time()
    out = dict(ok=True, ts=now, cpu_total=os.cpu_count() or 1, cpu_load=os.getloadavg()[0], gpus={})
    try:
        fields = dict((line.split(':')[0], int(line.split()[1])) for line in Path('/proc/meminfo').read_text().splitlines())
        out['memory_free_gib'] = fields['MemAvailable'] / 2**20
        out['memory_physical_free_gib'] = out['memory_free_gib']
        out['swap_total_gib'] = fields['SwapTotal'] / 2**20
        out['swap_free_gib'] = fields['SwapFree'] / 2**20
        out['disk_free_gib'] = shutil.disk_usage(machine['work']).free / 2**30
    except (OSError, ValueError, KeyError) as exc:
        out.update(ok=False, error=str(exc))
    quota = limits()
    out['cpu_total'] = min(out['cpu_total'], quota.get('cpu', out['cpu_total']))
    out['memory_free_gib'] = min(out.get('memory_free_gib', 0), quota.get('memory_free_gib', float('inf')))
    out['mem_low'] = pressure(machine, out)
    try:
        out.update(sample(quota=quota.get('cpu')))
    except (OSError, ValueError, KeyError) as exc:
        out.update(ok=False, error=f'CPU telemetry unavailable: {exc}')
    if machine['gpus']:
        try:
            proc = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.total,memory.used,utilization.gpu,temperature.gpu',
                                   '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10, check=True)
            out['gpus'] = parse_nvidia(proc.stdout)
            # Attribute only tagged pool children; never infer ownership from reservations.
            ids = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True, timeout=10, check=True)
            uuids = {row[1].strip(): row[0].strip() for row in csv.reader(io.StringIO(ids.stdout)) if row}
            processes = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                                        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10, check=True)
            owned = {g: 0.0 for g in out['gpus']}
            known = {g: True for g in out['gpus']}
            for fields in csv.reader(io.StringIO(processes.stdout)):
                if len(fields) != 3:
                    continue
                uuid, pid, memory = (v.strip() for v in fields)
                try:
                    tagged = any(v.startswith(b'COMPUTE_SCHEDULER_JOB=') for v in Path(f'/proc/{int(pid)}/environ').read_bytes().split(b'\0'))
                    if tagged and uuid in uuids:
                        owned[uuids[uuid]] += float(memory) / 1024
                except (OSError, ValueError):
                    if uuid in uuids:
                        known[uuids[uuid]] = False
            for g, row in out['gpus'].items():
                row['ownership_known'] = known[g]
                if known[g]:
                    row['external_gib'] = max(0, row['used_gib'] - owned[g])
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            out.update(gpu_error=str(exc))
    return out
