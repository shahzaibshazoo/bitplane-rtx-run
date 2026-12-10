"""BitPlane-Attn V3.2: Zero-Multiply LOP3+POPC Long-Context KV-Cache Attention."""

__version__ = "3.2.0"

from .cuda_ext import (
    audit_sass_zero_mul,
    detect_cuda_arch,
    get_cuda_ext,
    get_device_profile,
)
from .baselines import (
    ALL_METHODS,
    HardwareTelemetrySampler,
    build_kivi2_cache_gpu,
    build_quest_cache_gpu,
    build_shadowkv_cache_gpu,
    build_snapkv_cache_gpu,
    build_streamingllm_cache_gpu,
    build_v3_cache_gpu,
    compute_acc_metrics,
    compute_method_telemetry,
    extract_seed_kv_gpu,
    merge_online_lse,
    run_method_step,
    sdpa_with_tail_exact,
    tensor_tree_bytes,
)

__all__ = [
    "__version__",
    "ALL_METHODS",
    "HardwareTelemetrySampler",
    "audit_sass_zero_mul",
    "build_kivi2_cache_gpu",
    "build_quest_cache_gpu",
    "build_shadowkv_cache_gpu",
    "build_snapkv_cache_gpu",
    "build_streamingllm_cache_gpu",
    "build_v3_cache_gpu",
    "compute_acc_metrics",
    "compute_method_telemetry",
    "detect_cuda_arch",
    "extract_seed_kv_gpu",
    "get_cuda_ext",
    "get_device_profile",
    "merge_online_lse",
    "run_method_step",
    "sdpa_with_tail_exact",
    "tensor_tree_bytes",
]
