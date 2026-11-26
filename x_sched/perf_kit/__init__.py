"""tools.perf_kit — PhD Workspace 跨项目高性能科研计算底座（2026-11-21 建立）。

提供 4 类经单测验证的标准原语，消除跨项目反复出现的慢实现与噪声邻居：
- packed_dataset: 零解码顺序二进制分片读写（memmap + manifest），替代重复在线解 PNG/视频/EDF
- cpu_gpu_pipeline: 隔离 CUDA 上下文与 BLAS 线程的 CPU 预处理 → 单 GPU 批量前向骨架
- shared_vllm: 显式 --kv-cache-memory-bytes 的共享 vLLM 启动命令 + 有界 CPU 沙箱并发池
- torch_fast: TF32/bf16/compile 快路径、批量向量化信号滤波/PSD 与数值等价核验器
- video_roi: ROI-first YUV420 cropping/conversion + LPT dynamic single-thread CPU pool
"""
from .packed_dataset import PackedShardReader, PackedShardWriter
from .cpu_gpu_pipeline import default_cpu_workers, run_cpu_gpu_pipeline
from .shared_vllm import BoundedSandboxPool, build_vllm_cmd
from .torch_fast import (
    autocast_ctx,
    batched_fft_bandpass,
    batched_welch_psd,
    enable_fast_torch,
    safe_compile,
    verify_numerical_equiv,
)
from .video_roi import (
    clamp_even_bbox,
    crop_yuv420_planes,
    ffmpeg_roi_filter,
    order_longest_first,
    run_dynamic_pool,
    yuv420_roi_to_rgb8,
)

__all__ = [
    "PackedShardWriter",
    "PackedShardReader",
    "default_cpu_workers",
    "run_cpu_gpu_pipeline",
    "BoundedSandboxPool",
    "build_vllm_cmd",
    "enable_fast_torch",
    "autocast_ctx",
    "safe_compile",
    "batched_fft_bandpass",
    "batched_welch_psd",
    "verify_numerical_equiv",
    "clamp_even_bbox",
    "crop_yuv420_planes",
    "yuv420_roi_to_rgb8",
    "ffmpeg_roi_filter",
    "order_longest_first",
    "run_dynamic_pool",
]
