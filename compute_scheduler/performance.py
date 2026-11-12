"""Optional in-process PyTorch probe. PyTorch is imported only by GPU jobs."""
import time
from .progress import report_metrics


def union_duration(intervals):
    total, end = 0.0, float('-inf')
    for start, stop in sorted(intervals):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def summarize(events, wall_s, steps, busy_target=None):
    """Use the union of device intervals, not a double-counted sum across streams."""
    kernels = [e for e in events if 'cuda' in str(getattr(e, 'device_type', '')).lower()]
    intervals = [(float(e.time_range.start), float(e.time_range.end)) for e in kernels]
    gpu_s = union_duration(intervals) / 1e6
    cpu = sorted(events, key=lambda e: float(getattr(e, 'self_cpu_time_total', 0)), reverse=True)[:8]
    gpu = sorted(kernels, key=lambda e: float(e.time_range.end - e.time_range.start), reverse=True)[:8]
    busy = min(1.0, gpu_s / wall_s) if wall_s > 0 else 0
    return dict(steps=steps, wall_s_per_step=wall_s/steps, gpu_s_per_step=gpu_s/steps,
                gpu_busy_ratio=busy, kernels_per_step=len(kernels)/steps,
                cpu_top=[(e.name, float(getattr(e, 'self_cpu_time_total', 0))/1000/steps) for e in cpu],
                gpu_top=[(e.name, float(e.time_range.end-e.time_range.start)/1000/steps) for e in gpu],
                advice='Compare batch/stack throughput and inspect CPU launch/data hotspots' if busy_target is None or busy < busy_target else 'GPU compute meets the policy target')


def probe_steps(step_fn, n=5, policy=None, sampled_util_pct=None):
    import torch
    if not torch.cuda.is_available():
        return {'skipped': 'no CUDA; not valid GPU probe evidence'}
    if n <= 0:
        raise ValueError('probe steps must be positive')
    from torch.profiler import profile, ProfilerActivity
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        start=time.perf_counter()
        for _ in range(n):step_fn()
        torch.cuda.synchronize()
        wall=time.perf_counter()-start
    target=policy['gates']['min_gpu_busy_ratio'] if policy else None
    result=summarize(prof.events(),wall,n,target)
    result['peak_gib']=torch.cuda.max_memory_reserved()/2**30
    if sampled_util_pct is not None:
        result['util_pct']=sampled_util_pct
    report_metrics(**result)
    return result


def report_peak(gib=None):
    if gib is None:
        try:
            import torch
            if not torch.cuda.is_available():return None
            torch.cuda.synchronize()
            gib=max(torch.cuda.max_memory_reserved(i) for i in range(torch.cuda.device_count()))/2**30
        except (ImportError, RuntimeError, ValueError):
            return None
    if gib > 0:
        report_metrics(peak_gib=gib)
        return gib
    return None
