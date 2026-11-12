from types import SimpleNamespace as E
from compute_scheduler.performance import union_duration,summarize,report_peak
from compute_scheduler.progress import report_metrics
from compute_scheduler.storage import read


def test_overlapping_gpu_streams_are_not_double_counted():
    events=[E(device_type='CUDA',time_range=E(start=a,end=b),name='kernel',self_cpu_time_total=0)
            for a,b in [(0,600000),(400000,900000)]]
    r=summarize(events,1,2,busy_target=.7)
    assert r['gpu_busy_ratio']==.9 and r['kernels_per_step']==1
    assert union_duration([(0,3),(1,2),(4,6)])==5


def test_peak_reporting_preserves_probe_metrics(tmp_path,monkeypatch):
    target=tmp_path/'metrics.json';monkeypatch.setenv('JOB_METRICS',str(target))
    report_metrics(gpu_busy_ratio=.8,util_pct=90)
    assert report_peak(4)==4
    assert read(target)=={'gpu_busy_ratio':.8,'util_pct':90,'peak_gib':4}
