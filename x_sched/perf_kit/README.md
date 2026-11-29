# `tools/perf_kit/` · 跨项目高性能科研计算底座

> 2026-11-21 建立。新项目（`multimodal`、`bio`、`vision`、`sm` 及未来所有课题）默认直接复用本库原语，不再每开一张实验卡就重搓慢数据管线、泄漏 CUDA 上下文或盲写单核循环。

## 八大模块一览

| 模块 | 解决什么根因 | 核心入口 |
|---|---|---|
| [`packed_dataset.py`](packed_dataset.py) | 评测/训练反复在线解码原始 PNG/AVI/EDF/深度图（占全组近一半 GPU·h） | `PackedShardWriter`、`PackedShardReader`、`PackedTorchDataset` |
| [`cpu_gpu_pipeline.py`](cpu_gpu_pipeline.py) | `ProcessPool` worker 触碰 CUDA（16 worker = 16 个 CUDA 上下文）或 BLAS 线程自旋 | `run_cpu_gpu_pipeline`、`default_cpu_workers` |
| [`video_roi.py`](video_roi.py) | 整帧 `rgb48le` + `np.rot90` 后才裁 ~6% ROI、`thread_type="AUTO"/"FRAME"` 抢核或 Py3.12 GIL 死锁、静态分片长尾 | `iter_nvdec_roi_frames`、`build_nvdec_roi_cmd`、`yuv420_roi_to_rgb8`、`ffmpeg_roi_filter`、`run_dynamic_pool` |
| [`gpu_handoff.py`](gpu_handoff.py) | GPU 作业前向 5 秒却被串行 CPU 解码/滤波/打分堵死整卡 0% 利用率 | `run_gpu_forward_handoff`、`run_cpu_postprocess_handoff`、`ShardHandoffStore` |
| [`manifest_verify.py`](manifest_verify.py) | 作业标 `done` 但跨机同步缺折/空文件/截断，导致下游静默偏置汇总 | `write_manifest`、`verify_manifest`、`verify_expected_grid`、`assert_complete` |
| [`paired_stats.py`](paired_stats.py) | 按窗口而非受试者/聚类做 bootstrap 导致 CI 假窄、或静默丢 NaN/缺 ID | `align_paired_records`、`paired_bootstrap_ci`、`paired_sign_flip_pvalue`、`format_paired_summary` |
| [`shared_vllm.py`](shared_vllm.py) | vLLM 贪婪占满整卡显存、多轮 REPL 沙箱超订 CPU 核数 | `build_vllm_cmd`、`BoundedSandboxPool` |
| [`torch_fast.py`](torch_fast.py) | 漏开 TF32/bf16、K 折同构模型串行前向、Python 循环逐窗调 SciPy 滤波/FFT、漏做数值等价校验 | `enable_fast_torch`、`stack_folds_vmap`、`batched_fft_bandpass`、`batched_welch_psd`、`verify_numerical_equiv` |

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

### 5. 视频/图像 ROI-first 预处理 + 动态 LPT CPU 池
```python
from x_sched.perf_kit import yuv420_roi_to_rgb8, ffmpeg_roi_filter, run_dynamic_pool

# 先按偶数 chroma 边界裁 YUV420 平面，再仅对小 ROI 做降位宽/转 RGB8/旋转
roi_rgb8 = yuv420_roi_to_rgb8(y_plane, u_plane, v_plane, bbox=(200, 160, 520, 480), bit_depth=10, rot90_k=1)

# 或直接生成 crop-first 的 FFmpeg -vf 滤镜链
vf = ffmpeg_roi_filter((200, 160, 520, 480), transpose=1, out_size=(128, 128))

# 按耗时降序（LPT）动态抢占分发，自动禁止 worker 触碰 CUDA、禁用 BLAS/解码器多线程自旋与慢盘无 .pyc 冷启动
results, stats = run_dynamic_pool(video_paths, process_one_video, weight_fn=os.path.getsize, workers=8)
```

### 6. GPU 纯前向异步落盘 + CPU 池解耦后处理
```python
from x_sched.perf_kit import run_gpu_forward_handoff, run_cpu_postprocess_handoff

gpu_stats = run_gpu_forward_handoff(samples, model_forward_batch, out_dir="runs/raw_preds", batch_size=32)
scores, cpu_stats = run_cpu_postprocess_handoff("runs/raw_preds", decode_and_score_shard, workers=8)
```

### 7. 跨折/跨机产出完整性门禁
```python
from x_sched.perf_kit import verify_expected_grid, assert_complete, write_manifest, verify_manifest

expected = [f"fold_{f}/subj_{s}.npz" for f in range(5) for s in subjects]
assert_complete(verify_expected_grid("runs/exp1", expected, min_bytes=64), context="exp1 5-fold")
write_manifest("runs/exp1", "runs/exp1/manifest.json")
assert_complete(verify_manifest("runs/exp1", "runs/exp1/manifest.json"))
```

### 8. 受试者/聚类级配对 Bootstrap CI 与符号翻转检验
```python
from x_sched.perf_kit import align_paired_records, paired_bootstrap_ci, format_paired_summary

keys, base_v, cand_v = align_paired_records(base_by_id, cand_by_id)
rep = paired_bootstrap_ci(base_v, cand_v, clusters=subject_ids, higher_is_better=False, seed=0)
print(format_paired_summary(rep, metric_name="MAE"))
```

## 配套工具
- **机器签名剖析与 Roofline 收据**：`python3 tools/scripts/perf_profile_run.py e2e --data-gb 40 --items 60 -- <cmd>`
- **每周全组算力效率体检**：`python3 tools/scripts/compute_efficiency_audit.py`（输出 `experiments/plans/efficiency/YYYY-MM-DD.md`）
- **独立量化优化冲刺卡模板**：`tools/skills/task-cards/perf-opt-card-template.md`

## 持续沉淀组件库的飞轮

每次在科研过程中遇到空转告警、效率体检上榜或做出 ≥3× 的实测提速，结案时按 **3 条准入门槛** 决定是否沉淀进本库（避免退化成杂货铺）：
1. **两次复用原则（Rule of Two）**：同类瓶颈在 ≥2 个课题/实验中出现，或单次实测省下 ≥10 GPU·h / ≥3× 加速；
2. **彻底去课题化**：只收通用原语（零解码、管线、ROI、解耦交接、完整性校验、配对统计、沙箱、评测加速），不写死任何具体论文的数据目录、模型权重或业务字段；
3. **四件套闭环**：纯 stdlib 兼容实现 + 单测（`tests/test_perf_kit.py`）+ 本页最小示例 +（存在近零误报特征时）在 `x_sched/gates/perf_gate.py` 补一条对应的静态反模式检查。
