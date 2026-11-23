# `tools/perf_kit/` · 跨项目高性能科研计算底座

> 2026-11-21 建立。新项目（`multimodal`、`bio`、`vision`、`sm` 及未来所有课题）默认直接复用本库原语，不再每开一张实验卡就重搓慢数据管线、泄漏 CUDA 上下文或盲写单核循环。

## 四大模块一览

| 模块 | 解决什么根因 | 核心入口 |
|---|---|---|
| [`packed_dataset.py`](packed_dataset.py) | 评测/训练反复在线解码原始 PNG/AVI/EDF/深度图（占全组近一半 GPU·h） | `PackedShardWriter`、`PackedShardReader`、`PackedTorchDataset` |
| [`cpu_gpu_pipeline.py`](cpu_gpu_pipeline.py) | `ProcessPool` worker 触碰 CUDA（16 worker = 16 个 CUDA 上下文）或 BLAS 线程自旋 | `run_cpu_gpu_pipeline`、`default_cpu_workers` |
| [`shared_vllm.py`](shared_vllm.py) | vLLM 贪婪占满整卡显存、多轮 REPL 沙箱超订 CPU 核数 | `build_vllm_cmd`、`BoundedSandboxPool` |
| [`torch_fast.py`](torch_fast.py) | 漏开 TF32/bf16、Python 循环逐窗调 SciPy 滤波/FFT、优化后漏做数值等价校验 | `enable_fast_torch`、`batched_fft_bandpass`、`batched_welch_psd`、`verify_numerical_equiv` |

## 最小用法示例

### 1. 零解码二进制数据集（纯 CPU 一次性打包 → 训练/评测零拷贝顺序读）
```python
from tools.perf_kit import PackedShardWriter, PackedShardReader

# Step 1 (纯 CPU 作业一次性跑)：
with PackedShardWriter("data/pure-packed") as w:
    for rec_id, frames_u8 in decode_all_once():
        w.add_array(rec_id, frames_u8, meta={"fps": 30})

# Step 2 (所有折的训练/评测零解码读取)：
reader = PackedShardReader("data/pure-packed")
arr = reader.get_array(0)   # 零拷贝 mmap 视图，无 PNG/视频解码
```

### 2. 防 CUDA 泄漏的 CPU→GPU 生产消费管线
```python
from tools.perf_kit import run_cpu_gpu_pipeline

# cpu_fn 在强制 CUDA_VISIBLE_DEVICES="" + OMP=1 的纯 CPU worker 里运行
# gpu_batch_fn 仅在主进程（唯一 1 个 CUDA 上下文）批量前向
results, stats = run_cpu_gpu_pipeline(
    items=video_ids,
    cpu_fn=load_and_crop_cpu,
    gpu_batch_fn=model_forward_batch,
    batch_size=32,
    prefetch_batches=3,
)
print(stats)  # wall_s, cpu_wait_s, gpu_s, items_per_s, gpu_fraction
```

### 3. 共享 vLLM（显式 KV cache 上限）+ 有界 CPU 沙箱并发池
```python
from tools.perf_kit import build_vllm_cmd, BoundedSandboxPool

cmd = build_vllm_cmd("Qwen/Qwen3-8B", port=8000, kv_cache_gib=12.0, max_num_seqs=32)
pool = BoundedSandboxPool()  # 默认自动钉在 $XP_CPU，绝不超订同机核数
res = await pool.run_async(["python3", "sandbox.py"], input_text=code)
```

### 4. PyTorch 快路径 + 数值等价核验（专项优化冲刺必备）
```python
from tools.perf_kit import enable_fast_torch, batched_fft_bandpass, verify_numerical_equiv

enable_fast_torch()
report = verify_numerical_equiv(old_fn, new_fn, sample_inputs, atol=1e-4)
assert report["ok"], report
```

## 配套工具
- **机器签名剖析与 Roofline 收据**：`python3 tools/scripts/perf_profile_run.py e2e --data-gb 40 --items 60 -- <cmd>`
- **每周全组算力效率体检**：`python3 tools/scripts/compute_efficiency_audit.py`（输出 `experiments/plans/efficiency/YYYY-MM-DD.md`）
- **独立量化优化冲刺卡模板**：`tools/skills/task-cards/perf-opt-card-template.md`
