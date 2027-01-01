"""x_sched.perf_kit — Cross-project high-performance research compute primitives.

Provides 8 unit-tested, stdlib-compatible primitives that eliminate common
research bottlenecks, silent partial outputs, and evaluation statistics bugs:
- packed_dataset: zero-decode sequential binary shard reader/writer (mmap + manifest)
- cpu_gpu_pipeline: CUDA-isolated CPU worker -> single-GPU batched forward pipeline
- video_roi: ROI-first YUV420 cropping/conversion + LPT dynamic single-thread CPU pool
- gpu_handoff: GPU forward-only async atomic shard handoff + decoupled CPU post-process pool
- manifest_verify: cross-node fold/shard completeness, non-empty, and SHA-256 verification
- paired_stats: subject/cluster-level paired bootstrap CI & sign-flip permutation testing
- shared_vllm: explicit --kv-cache-memory-bytes vLLM launcher + bounded CPU sandbox pool
- torch_fast: TF32/bf16/compile fast paths, batched FFT/Welch/causal recurrence ops, and numerical equivalence check
- api_eval_runner: subject-ordered window concurrency + fcntl-locked budget ledger + drain-tail ETA
- fast_eval_primitives: KV-cache greedy decode, lossless eval shard merging, atomic frozen-feature cache, XP_CPU thread pool, and 60s roofline gate
- train_runner: pinned bump arena, zero-sync guard, VRAM planner, two-slot packing evidence, signed probe receipts, and perf probe runner (lazy-exported)
"""
from importlib import import_module as _import_module
from importlib.util import find_spec as _find_spec

from .fast_eval_primitives import (
    FrozenFeatureCache,
    kv_greedy_decode,
    merge_eval_shards,
    parallel_cpu_map,
    project_perf_gate,
)
from .packed_dataset import PackedShardReader, PackedShardWriter
from .cpu_gpu_pipeline import default_cpu_workers, run_cpu_gpu_pipeline
from .shared_vllm import (
    BoundedSandboxPool,
    append_prediction_journal,
    build_vllm_cmd,
    bwrap_mounts,
    bwrap_python_ro_mounts,
    bwrap_ro_bind_args,
    discover_sibling_journals,
    load_resumed_predictions,
    pack_dir_tar_zst,
    recommend_kv_cache_gib,
    stage_bundle_to_local_tmp,
    stream_predictions_resume,
)
from .torch_fast import (
    autocast_ctx,
    batched_causal_recurrence,
    batched_fft_bandpass,
    batched_welch_psd,
    enable_fast_torch,
    fused_multi_arm_step,
    probe_fused_step_vram_gib,
    recommend_backward_chunk,
    safe_compile,
    stack_folds_vmap,
    verify_numerical_equiv,
)
from .video_roi import (
    build_nvdec_roi_cmd,
    clamp_even_bbox,
    crop_yuv420_planes,
    ffmpeg_roi_filter,
    iter_nvdec_roi_frames,
    order_longest_first,
    run_dynamic_pool,
    yuv420_roi_to_rgb8,
)
from .gpu_handoff import (
    ShardHandoffStore,
    build_three_stage_plan,
    build_two_stage_eval_plan,
    codec_worker_env,
    load_handoff_payload,
    resolve_xp_cpu,
    run_cpu_codec_handoff,
    run_cpu_npz_stage2,
    run_cpu_postprocess_handoff,
    run_gpu_forward_handoff,
    run_gpu_npz_stage1,
    safe_shard_stem,
    save_npz_handoff,
    to_npz_payload,
    x264_single_thread_flags,
)
from .api_eval_runner import (
    LockedBudgetLedger,
    compute_api_eta,
    run_subject_window_eval,
    tapered_concurrency_limit,
)
from .manifest_verify import (
    assert_complete,
    build_manifest,
    sha256_file,
    verify_expected_grid,
    verify_manifest,
    write_manifest,
)
from .paired_stats import (
    align_paired_records,
    batched_clustered_partial_spearman_ci,
    clustered_auroc_ci,
    format_paired_summary,
    paired_bootstrap_ci,
    paired_sign_flip_pvalue,
)

__all__ = [
    "PackedShardWriter",
    "PackedShardReader",
    "FrozenFeatureCache",
    "kv_greedy_decode",
    "merge_eval_shards",
    "parallel_cpu_map",
    "project_perf_gate",
    "default_cpu_workers",
    "run_cpu_gpu_pipeline",
    "BoundedSandboxPool",
    "append_prediction_journal",
    "build_vllm_cmd",
    "bwrap_mounts",
    "bwrap_python_ro_mounts",
    "bwrap_ro_bind_args",
    "discover_sibling_journals",
    "load_resumed_predictions",
    "pack_dir_tar_zst",
    "recommend_kv_cache_gib",
    "stage_bundle_to_local_tmp",
    "stream_predictions_resume",
    "enable_fast_torch",
    "autocast_ctx",
    "safe_compile",
    "batched_fft_bandpass",
    "batched_welch_psd",
    "stack_folds_vmap",
    "batched_causal_recurrence",
    "verify_numerical_equiv",
    "recommend_backward_chunk",
    "fused_multi_arm_step",
    "probe_fused_step_vram_gib",
    "clamp_even_bbox",
    "crop_yuv420_planes",
    "yuv420_roi_to_rgb8",
    "ffmpeg_roi_filter",
    "build_nvdec_roi_cmd",
    "iter_nvdec_roi_frames",
    "order_longest_first",
    "run_dynamic_pool",
    "ShardHandoffStore",
    "safe_shard_stem",
    "to_npz_payload",
    "save_npz_handoff",
    "load_handoff_payload",
    "resolve_xp_cpu",
    "run_gpu_forward_handoff",
    "run_cpu_postprocess_handoff",
    "run_gpu_npz_stage1",
    "run_cpu_npz_stage2",
    "codec_worker_env",
    "x264_single_thread_flags",
    "run_cpu_codec_handoff",
    "build_two_stage_eval_plan",
    "build_three_stage_plan",
    "LockedBudgetLedger",
    "tapered_concurrency_limit",
    "compute_api_eta",
    "run_subject_window_eval",
    "sha256_file",
    "build_manifest",
    "write_manifest",
    "verify_manifest",
    "verify_expected_grid",
    "assert_complete",
    "align_paired_records",
    "paired_bootstrap_ci",
    "paired_sign_flip_pvalue",
    "batched_clustered_partial_spearman_ci",
    "clustered_auroc_ci",
    "format_paired_summary",
]

_TRAIN_RUNNER_EXPORTS = (
    "PinBumpArena",
    "ZeroSyncGuard",
    "VramPlan",
    "choose_vram_config",
    "build_two_slot_evidence",
    "sign_probe_receipt",
    "verify_probe_receipt",
    "run_perf_probe",
)

_PAGECACHE_WARM_EXPORTS = (
    "apply_idle_ionice_if_rotational",
    "host_mem_available_bytes",
    "is_rotational_device",
    "warm_mmap_pagecache",
)

if _find_spec(".train_runner", __name__) is not None:
    __all__.extend(("train_runner", *_TRAIN_RUNNER_EXPORTS))
if _find_spec(".pagecache_warm", __name__) is not None:
    __all__.extend(("pagecache_warm", *_PAGECACHE_WARM_EXPORTS))


def __getattr__(name: str):
    if name == "train_runner":
        mod = _import_module(".train_runner", __name__)
        globals()[name] = mod
        return mod
    if name in _TRAIN_RUNNER_EXPORTS:
        mod = _import_module(".train_runner", __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    if name == "pagecache_warm":
        mod = _import_module(".pagecache_warm", __name__)
        globals()[name] = mod
        return mod
    if name in _PAGECACHE_WARM_EXPORTS:
        mod = _import_module(".pagecache_warm", __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    extra = list(_TRAIN_RUNNER_EXPORTS) + ["train_runner"] if _find_spec(".train_runner", __name__) is not None else []
    if _find_spec(".pagecache_warm", __name__) is not None:
        extra.extend(("pagecache_warm", *_PAGECACHE_WARM_EXPORTS))
    return sorted(set(globals()) | set(extra))
