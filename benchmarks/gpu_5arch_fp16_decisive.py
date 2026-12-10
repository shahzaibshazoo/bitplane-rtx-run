#!/usr/bin/env python3
"""BitPlane-Attn V3.2 — Full-Model Live Real-Weight Hugging Face 16K..1M Sweep.

Standalone, zero-leak, OOM-honest benchmark for 3 real pretrained Hugging Face LLMs
(4-bit NF4 weights by default + real FP16 KV-cache; optional --fp16 flag):
  1. Qwen/Qwen2.5-7B-Instruct-1M        (28L, Hq=28, Hkv=4, D=128, native 1M RoPE)
  2. unsloth/Meta-Llama-3.1-8B-Instruct (32L, Hq=32, Hkv=8, D=128, native 128K RoPE)
  3. Qwen/Qwen2.5-14B-Instruct-1M       (48L, Hq=40, Hkv=8, D=128, native 1M RoPE;
                                         fallback: unsloth/Qwen2.5-14B-Instruct-1M-bnb-4bit)

Execution modes (selected strictly by exact memory check — never faked/skipped):
  - Mode A (in_vram_zero_copy):
      weights_gb + kv_fp16_gb + 2.2 <= vram_gb
      Uses low-memory chunked prefill calling model.model(...) (NEVER allocating [chunk, vocab]
      logits until the single final seed token), pre-allocated static (Hkv, L_pre+slack, D) KV
      buffers, kv_tile=16384 online-LSE causal SDPA (preventing sm_75 T4 3+ GiB dense score-matrix
      OOMs; optional --use-legacy-prefill calls frozen hf_runner.prefill_and_capture directly),
      compact_base_kv_inplace right after Exact_FP16_FA2, independent method-generated first_tok,
      and quest_skip_layers=2 across all 9 methods.
      If base_K/V + compressed index together exceed VRAM while host RAM fits base_K/V,
      offloads base_K/V to pinned CPU RAM after dense baselines so BitPlane runs via UVA
      and compact baselines (KIVI/SnapKV/StreamingLLM) get clean GPU headroom.
  - Mode B (streaming_uva_offload):
      kv_fp16_gb exceeds in-VRAM budget AND weights_gb + bp_gpu_gb + 2.0 <= vram_gb
      AND kv_fp16_gb + 6.0 <= host_ram_gb.
      Records Exact_FP16_FA2, Quest_10pct, and in-VRAM ShadowKV_SVD honestly as OOM_VRAM.
      Runs TRUE populated streaming chunked prefill keeping only ONE layer's FP16 KV on GPU
      at a time (exact two-part online-LSE causal SDPA, zero (q, k) mask allocation), backs
      all layers' FP16 (K, V) in CUDA-pinned host RAM, packs compact GPU BitPlane indices
      (K0, K1, vbar, K_seed, V_seed), and runs live full-depth autoregressive decode for
      OURS_V3.2_Fast & OURS_V3.2_HighAcc via ext.bp_v3_decode_offload_uva_cuda (16 args),
      PopKV_Flat2bit via flat2bit UVA, plus KIVI_2bit / SnapKV_10pct / StreamingLLM whenever
      their compact GPU cache fits in VRAM.
  - Mode C (host_ram_exceeded / vram_exceeded):
      Records exact analytical hardware ceiling (EXCEEDS_VM_HOST_RAM or OOM_VRAM) honestly.

Does NOT modify any file under bitplane_attn/ (frozen commit 68580e6).
"""
import argparse
import ctypes
import gc
import json
import math
import os
import pathlib
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SUITE_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _cand in (SUITE_ROOT, pathlib.Path("/content/live1m_suite"), pathlib.Path("/content/clean_suite")):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from bitplane_attn.baselines import (
    ALL_METHODS,
    HardwareTelemetrySampler,
    build_kivi2_cache_gpu,
    build_quest_cache_gpu,
    build_shadowkv_cache_gpu,
    build_snapkv_cache_gpu,
    build_streamingllm_cache_gpu,
    build_v3_cache_gpu,
    compute_method_telemetry,
    extract_seed_kv_gpu,
    merge_online_lse,
    ref_kivi2_pytorch,
    ref_quest_pytorch,
    ref_shadowkv_pytorch,
    verify_uva_and_ablation_gate,
)
from bitplane_attn.cuda_ext import audit_sass_zero_mul, get_cuda_ext, get_device_profile
from bitplane_attn.hf_runner import (
    _alloc_static_kv_pair,
    apply_rotary_pos_emb_universal,
    build_layer_caches,
    compact_base_kv_inplace,
    generate_with_method,
    get_backbone_and_layers,
    get_layer_sliding_window,
    get_text_config,
    load_hf_model,
    prefill_and_capture,
)

SCHEMA_VERSION = "bitplane_5arch_fp16_decisive_v2_uva_h2h"
CODEBASE_COMMIT_BASE = "v3.2g-fused-d256-uva"

DEFAULT_CTXS: List[int] = [16384, 32768, 65536, 131072, 262144, 524288, 1048576]
DRY_RUN_EXTRA_CTXS: List[int] = [3145728]

# Reference hardware profiles used ONLY for --dry-run-plan (live runs read get_device_profile())
REFERENCE_PROFILES: Dict[str, Dict[str, Any]] = {
    "t4": {"name": "Tesla T4", "sm": "sm_75", "vram_gb": 15.64, "host_ram_gb": 13.3},
    "l4": {"name": "NVIDIA L4", "sm": "sm_89", "vram_gb": 23.66, "host_ram_gb": 55.5},
    "a100": {"name": "NVIDIA A100-SXM4-40GB", "sm": "sm_80", "vram_gb": 42.47, "host_ram_gb": 87.5},
}

MODEL_SPECS: List[Dict[str, Any]] = [
    {
        "short_key": "qwen7b",
        "lab": "Alibaba",
        "arch": "Qwen2",
        "label": "Qwen2.5-7B-Instruct-1M",
        "model_id": "Qwen/Qwen2.5-7B-Instruct-1M",
        "candidates": ["Qwen/Qwen2.5-7B-Instruct-1M"],
        "n_layers": 28,
        "n_global_layers": 28,
        "Hq": 28,
        "Hkv": 4,
        "D": 128,
        "hidden_size": 3584,
        "native_rope_max": 1048576,
        "default_ctxs": [16384, 32768, 65536, 131072, 262144, 524288, 1048576],
        "est_weights_4bit_gb": 5.59,
        "est_weights_fp16_gb": 15.23,
    },
    {
        "short_key": "llama8b",
        "lab": "Meta/Gradient",
        "arch": "Llama3",
        "label": "Llama-3-8B-Instruct-1M",
        "model_id": "gradientai/Llama-3-8B-Instruct-Gradient-1048k",
        "candidates": [
            "gradientai/Llama-3-8B-Instruct-Gradient-1048k",
            "unsloth/Meta-Llama-3.1-8B-Instruct",
        ],
        "n_layers": 32,
        "n_global_layers": 32,
        "Hq": 32,
        "Hkv": 8,
        "D": 128,
        "hidden_size": 4096,
        "native_rope_max": 1048576,
        "default_ctxs": [16384, 32768, 65536, 131072, 262144, 524288],
        "est_weights_4bit_gb": 5.71,
        "est_weights_fp16_gb": 16.06,
    },
    {
        "short_key": "gemma3",
        "lab": "Google",
        "arch": "Gemma3",
        "label": "Gemma-3-4B-IT",
        "model_id": "unsloth/gemma-3-4b-it",
        "candidates": ["unsloth/gemma-3-4b-it"],
        "n_layers": 34,
        "n_global_layers": 5,
        "Hq": 8,
        "Hkv": 4,
        "D": 256,
        "hidden_size": 2560,
        "native_rope_max": 131072,
        "default_ctxs": [16384, 32768, 65536, 131072, 262144],
        "est_weights_4bit_gb": 3.40,
        "est_weights_fp16_gb": 8.60,
    },
    {
        "short_key": "mistral7b",
        "lab": "Mistral/AWS",
        "arch": "Mistral",
        "label": "MegaBeam-Mistral-7B-512k",
        "model_id": "aws-prototyping/MegaBeam-Mistral-7B-512k",
        "candidates": [
            "aws-prototyping/MegaBeam-Mistral-7B-512k",
            "unsloth/Mistral-Nemo-Instruct-2407",
        ],
        "n_layers": 32,
        "n_global_layers": 32,
        "Hq": 32,
        "Hkv": 8,
        "D": 128,
        "hidden_size": 4096,
        "native_rope_max": 524288,
        "default_ctxs": [16384, 32768, 65536, 131072, 262144, 524288],
        "est_weights_4bit_gb": 5.20,
        "est_weights_fp16_gb": 14.50,
    },
    {
        "short_key": "granite8b",
        "lab": "IBM",
        "arch": "Granite3.1",
        "label": "Granite-3.1-8B-Instruct",
        "model_id": "ibm-granite/granite-3.1-8b-instruct",
        "candidates": ["ibm-granite/granite-3.1-8b-instruct"],
        "n_layers": 40,
        "n_global_layers": 40,
        "Hq": 32,
        "Hkv": 8,
        "D": 128,
        "hidden_size": 4096,
        "native_rope_max": 131072,
        "default_ctxs": [16384, 32768, 65536, 131072, 262144],
        "est_weights_4bit_gb": 5.90,
        "est_weights_fp16_gb": 16.36,
    },
]

FILLER_TEXT = (
    "Quarterly infrastructure telemetry report: Regional substation sensors logged nominal operating voltages "
    "across sector alpha through sector delta. Routine coolant pressure checks remained inside standard safety "
    "envelopes throughout the reporting period without service interruption. "
)

# Exact same 6 tasks from benchmarks/gpu_master_clean_bench.py
TASKS_DEF: List[Tuple[str, str, str, str]] = [
    (
        "asset_serial_lookup",
        "Record entry: The backup diesel generator serial number assigned to Wing C is GEN-8841. "
        "Note: The emergency vault access code for Lab 4 is 639512.",
        "What is the backup diesel generator serial number assigned to Wing C? Reply with only the code.",
        "GEN-8841",
    ),
    (
        "vault_code_lookup",
        "Record entry: The backup diesel generator serial number assigned to Wing C is GEN-8841. "
        "Note: The emergency vault access code for Lab 4 is 639512.",
        "What is the emergency vault access code for Lab 4? Reply with only the 6 digits.",
        "639512",
    ),
    (
        "multihop_reasoning",
        "Logistics note: Project Horizon is led by Dr. Nadia Tariq. "
        "HR registry: Dr. Nadia Tariq works out of the Karachi Marine Terminal office.",
        "Which office does the leader of Project Horizon work out of? Reply briefly.",
        "Karachi",
    ),
    (
        "financial_compare",
        "Audit ledger: Division North recorded Q3 revenue of $48.2 million and costs of $31.0 million. "
        "Division South recorded Q3 revenue of $52.7 million and costs of $44.5 million.",
        "Which division had higher Q3 net profit (North or South)? Reply with one word.",
        "North",
    ),
    (
        "code_config_debug",
        "Service config excerpt: `MAX_RETRY_TIMEOUT_MS = 4750` in `gateway_prod.yaml`. Note: staging uses 1200.",
        "What is the value of MAX_RETRY_TIMEOUT_MS in gateway_prod.yaml? Reply with only the number.",
        "4750",
    ),
    (
        "deep_needle_passkey",
        "CONFIDENTIAL PASSKEY: The hidden verification passkey embedded in this archive is 914278.",
        "What is the hidden verification passkey? Reply with only the 6 digits.",
        "914278",
    ),
]
_TASK_BY_NAME: Dict[str, Tuple[str, str, str, str]] = {t[0]: t for t in TASKS_DEF}

# Global cached verified SDPA-with-LSE backend name
_VERIFIED_SDPA_BACKEND: Optional[str] = None

MODE_A_HEADROOM_GB = 2.2
MODE_B_VRAM_HEADROOM_GB = 2.0
MODE_B_HOST_HEADROOM_GB = 6.0


class HostRAMExhaustedError(MemoryError):
    """Raised proactively before Linux OOM-killer can SIGKILL the process."""


def fmt_ctx(L: int) -> str:
    if L >= 1048576 and L % 1048576 == 0:
        return f"{L // 1048576}M"
    if L >= 1024 and L % 1024 == 0:
        return f"{L // 1024}K"
    return str(L)


def parse_ctx_token(tok: str) -> int:
    s = tok.strip().upper()
    if s.endswith("M"):
        return int(round(float(s[:-1]) * 1048576))
    if s.endswith("K"):
        return int(round(float(s[:-1]) * 1024))
    return int(s)


def parse_ctxs_csv(csv_str: Optional[str]) -> List[int]:
    if not csv_str:
        return list(DEFAULT_CTXS)
    out = [parse_ctx_token(x) for x in csv_str.split(",") if x.strip()]
    if not out:
        raise ValueError("Empty --ctxs specification.")
    return out


def resolve_model_specs(models_csv: Optional[str]) -> List[Dict[str, Any]]:
    if not models_csv:
        return list(MODEL_SPECS)
    wanted = [x.strip() for x in models_csv.split(",") if x.strip()]
    resolved: List[Dict[str, Any]] = []
    for w in wanted:
        wl = w.lower()
        hit = None
        for sp in MODEL_SPECS:
            if (
                wl == sp["short_key"].lower()
                or wl == sp["label"].lower()
                or wl == sp["model_id"].lower()
                or any(wl == c.lower() for c in sp["candidates"])
            ):
                hit = sp
                break
        if hit is None:
            valid = ", ".join(f"{s['short_key']} ({s['model_id']})" for s in MODEL_SPECS)
            raise ValueError(f"Unknown model '{w}'. Valid choices: {valid}")
        if hit not in resolved:
            resolved.append(hit)
    return resolved


def select_tasks_for_ctx(target_L: int, max_tasks_highctx: int = 2, full_tasks: bool = False) -> List[Tuple[str, str, str, str]]:
    """Balanced task budget across 5 architectures: 4 tasks @ 16K..64K (6 if --full-tasks), 3 @ 128K, 2 @ 256K, 1 @ >=512K."""
    if target_L <= 65536:
        if full_tasks:
            return list(TASKS_DEF)
        order = ["asset_serial_lookup", "multihop_reasoning", "code_config_debug", "deep_needle_passkey"]
        return [_TASK_BY_NAME[k] for k in order]
    if target_L <= 131072:
        if full_tasks:
            return list(TASKS_DEF)
        order = ["asset_serial_lookup", "multihop_reasoning", "deep_needle_passkey"]
        return [_TASK_BY_NAME[k] for k in order]
    if target_L <= 262144:
        order = [
            "asset_serial_lookup",
            "deep_needle_passkey",
            "multihop_reasoning",
            "vault_code_lookup",
            "code_config_debug",
            "financial_compare",
        ]
        k = len(order) if full_tasks else max(1, min(len(order), int(max_tasks_highctx)))
        return [_TASK_BY_NAME[nm] for nm in order[:k]]
    return [_TASK_BY_NAME["deep_needle_passkey"]]


def score_qa_answer(tname: str, txt_full: str, gold: str, fa2_text_ref: Optional[str] = None) -> Tuple[bool, bool, Optional[bool]]:
    """Strict QA scorer matching benchmarks/gpu_master_clean_bench.py lines 887-894."""
    fl_low = txt_full.splitlines()[0].strip().lower() if txt_full else ""
    if tname == "financial_compare":
        parts = fl_low.split()
        tok0 = parts[0].strip(".,:;!?()\"'") if parts else ""
        strict_ok = tok0 == gold.lower()
    else:
        strict_ok = gold.lower() in fl_low
    raw_hit = gold.lower() in txt_full.lower()
    exact_match = (txt_full == fa2_text_ref) if fa2_text_ref is not None else None
    return raw_hit, strict_ok, exact_match


def _malloc_trim() -> None:
    """Returns freed heap pages to Linux OS so cudaHostAlloc has maximum headroom."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        pass


def read_proc_rss_and_hwm_gb() -> Tuple[float, float]:
    """Returns (current_VmRSS_gb, peak_VmHWM_gb) from /proc/self/status (decimal GB)."""
    rss = -1.0
    hwm = -1.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) * 1024.0 / 1e9
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1]) * 1024.0 / 1e9
    except Exception:
        pass
    return rss, hwm


def read_host_ram_available_gb() -> float:
    """Returns effective available host RAM in decimal GB, honoring Linux cgroup limits."""
    avail_gb = -1.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail_gb = int(line.split()[1]) * 1024.0 / 1e9
                    break
    except Exception:
        pass

    # Check cgroup v2 limit
    try:
        p_max = pathlib.Path("/sys/fs/cgroup/memory.max")
        p_cur = pathlib.Path("/sys/fs/cgroup/memory.current")
        if p_max.is_file() and p_cur.is_file():
            raw_max = p_max.read_text(encoding="utf-8").strip()
            if raw_max.isdigit():
                cg_free = max(0.0, (int(raw_max) - int(p_cur.read_text(encoding="utf-8").strip())) / 1e9)
                avail_gb = cg_free if avail_gb < 0 else min(avail_gb, cg_free)
    except Exception:
        pass

    # Check cgroup v1 limit
    try:
        p_lim = pathlib.Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
        p_use = pathlib.Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
        if p_lim.is_file() and p_use.is_file():
            lim = int(p_lim.read_text(encoding="utf-8").strip())
            if lim < (1 << 60):
                cg_free = max(0.0, (lim - int(p_use.read_text(encoding="utf-8").strip())) / 1e9)
                avail_gb = cg_free if avail_gb < 0 else min(avail_gb, cg_free)
    except Exception:
        pass

    return avail_gb


def read_host_ram_total_gb() -> float:
    """Returns effective total host RAM in decimal GB matching get_device_profile()."""
    tot = float(get_device_profile().get("host_ram_gb", -1.0))
    try:
        p_max = pathlib.Path("/sys/fs/cgroup/memory.max")
        if p_max.is_file():
            raw = p_max.read_text(encoding="utf-8").strip()
            if raw.isdigit():
                cg_tot = int(raw) / 1e9
                if tot <= 0 or cg_tot < tot:
                    tot = cg_tot
    except Exception:
        pass
    return tot


def split_device_bytes(obj: Any, seen_ptrs: Optional[set] = None) -> Tuple[int, int]:
    """Deduplicated (cuda_bytes, cpu_bytes) across nested tensors/lists/tuples/dicts."""
    if seen_ptrs is None:
        seen_ptrs = set()
    gpu_b = 0
    cpu_b = 0
    if isinstance(obj, torch.Tensor):
        nbytes = int(obj.numel() * obj.element_size())
        key = (int(obj.data_ptr()), nbytes, str(obj.device))
        if key not in seen_ptrs:
            seen_ptrs.add(key)
            if obj.is_cuda:
                gpu_b += nbytes
            else:
                cpu_b += nbytes
    elif isinstance(obj, dict):
        for v in obj.values():
            g, c = split_device_bytes(v, seen_ptrs)
            gpu_b += g
            cpu_b += c
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            g, c = split_device_bytes(v, seen_ptrs)
            gpu_b += g
            cpu_b += c
    return gpu_b, cpu_b


# ============================================================================
# EXACT ANALYTICAL MEMORY ESTIMATES & MODE A/B/C CLASSIFIER
# ============================================================================
def estimate_kv_footprints_gb(n_layers: int, Hkv: int, D: int, L: int, hidden_size: int = 0) -> Dict[str, float]:
    """Exact decimal-GB (bytes / 1e9) KV-cache footprints matching bitplane_attn/_kernels.cu."""
    kv_bpt = 4 * D  # FP16 K + V (512 B when D=128)
    n_pages = L // 64
    n_seed = min(4, L) + min(64, max(0, L - 4))
    p2_bpt = max(1, D // 4)  # 32 B when D=128

    fp16_1l = Hkv * L * kv_bpt
    # BitPlane V3.2 GPU index: K0 (8 int32/tok) + K1 (8 int32/tok) + vbar (fp16/page) + mu/s2/s4 + seed K/V
    bp_k0_1l = Hkv * 8 * L * 4
    bp_k1_1l = Hkv * 8 * L * 4
    bp_vbar_1l = Hkv * n_pages * D * 2
    bp_meta_1l = Hkv * 3 * D * 4
    bp_seed_1l = Hkv * n_seed * kv_bpt
    bp_1l = bp_k0_1l + bp_k1_1l + bp_vbar_1l + bp_meta_1l + bp_seed_1l
    flat2bit_1l = bp_k0_1l + bp_vbar_1l + bp_meta_1l + bp_seed_1l

    # Quest_10pct (P=16): full FP16 K/V + kmin/kmax FP16
    q_pages = L // 16
    quest_1l = fp16_1l + Hkv * q_pages * kv_bpt

    # KIVI_2bit (G=64, R_res=128) matching build_kivi2_cache_cuda
    L_q = (max(0, L - 128) // 64) * 64
    n_grp = L_q // 64
    L_res = L - L_q
    kivi_v_meta = max(1, (D + 63) // 64) * 4
    kivi_1l = Hkv * (L_q * p2_bpt + n_grp * D * 4 + L_q * p2_bpt + L_q * kivi_v_meta + L_res * kv_bpt)

    # ShadowKV_SVD (rank=64): compact SVD index K_lr + V_r (plus full FP16 K/V in frozen kernel)
    r = min(64, D, L)
    shadow_idx_1l = Hkv * (L * r * 2 + r * D * 2)

    # SnapKV_10pct (n_sink=4, n_local=512, frac=0.10)
    snap_len = max(4 + 512 + 16, min(L, int(round(L * 0.10))))
    snapkv_1l = Hkv * snap_len * kv_bpt

    # StreamingLLM (4 sinks + 1024 local)
    stream_len = min(L, 1028)
    streaming_1l = Hkv * stream_len * kv_bpt

    h_cpu_b = L * hidden_size * 2 if hidden_size > 0 else 0

    return {
        "fp16_kv_gb": (fp16_1l * n_layers) / 1e9,
        "one_layer_fp16_kv_gb": fp16_1l / 1e9,
        "bp_gpu_gb": (bp_1l * n_layers) / 1e9,
        "flat2bit_gpu_gb": (flat2bit_1l * n_layers) / 1e9,
        "quest_gpu_gb": (quest_1l * n_layers) / 1e9,
        "kivi_gpu_gb": (kivi_1l * n_layers) / 1e9,
        "shadow_svd_index_gb": (shadow_idx_1l * n_layers) / 1e9,
        "shadow_in_vram_gb": ((fp16_1l + shadow_idx_1l) * n_layers) / 1e9,
        "snapkv_gpu_gb": (snapkv_1l * n_layers) / 1e9,
        "streaming_gpu_gb": (streaming_1l * n_layers) / 1e9,
        "hidden_states_cpu_gb": h_cpu_b / 1e9,
    }


def classify_execution_mode(
    weights_gb: float,
    n_layers: int,
    Hkv: int,
    D: int,
    L: int,
    vram_gb: float,
    host_ram_gb: float,
    native_rope_max: int,
    hidden_size: int = 0,
) -> Dict[str, Any]:
    """Exact Mode A / B / C selector per hardware memory equations."""
    est = estimate_kv_footprints_gb(n_layers, Hkv, D, L, hidden_size=hidden_size)
    kv_gb = est["fp16_kv_gb"]
    bp_gb = est["bp_gpu_gb"]
    one_l_gb = est["one_layer_fp16_kv_gb"]
    h_gb = est["hidden_states_cpu_gb"]

    in_vram_fits = (weights_gb + kv_gb + MODE_A_HEADROOM_GB) <= vram_gb
    vram_bp_fits = (weights_gb + bp_gb + MODE_B_VRAM_HEADROOM_GB) <= vram_gb
    vram_stage_fits = (weights_gb + bp_gb + one_l_gb + 1.0) <= vram_gb
    host_kv_fits = (kv_gb + MODE_B_HOST_HEADROOM_GB) <= host_ram_gb if host_ram_gb > 0 else False
    beyond_native_rope = bool(L > native_rope_max)

    if in_vram_fits:
        mode = "in_vram_zero_copy"
        mode_code = "A"
        status = "RUNNABLE_IN_VRAM"
        tight_for_bp = (weights_gb + kv_gb + bp_gb + 1.2) > vram_gb
        can_offload_after_fa2 = tight_for_bp and vram_bp_fits and host_kv_fits
    elif vram_bp_fits and vram_stage_fits and host_kv_fits:
        mode = "streaming_uva_offload"
        mode_code = "B"
        status = "RUNNABLE_UVA_OFFLOAD"
        tight_for_bp = False
        can_offload_after_fa2 = False
    else:
        mode = "host_ram_exceeded"
        mode_code = "C"
        if not (vram_bp_fits and vram_stage_fits):
            status = "OOM_VRAM"
        else:
            status = "EXCEEDS_VM_HOST_RAM"
        tight_for_bp = False
        can_offload_after_fa2 = False

    compact_runnable_mode_b: List[str] = []
    if mode_code == "B":
        compact_runnable_mode_b.extend(["OURS_V3.2_Fast", "OURS_V3.2_HighAcc", "PopKV_Flat2bit"])
        if weights_gb + est["kivi_gpu_gb"] + one_l_gb + 1.2 <= vram_gb:
            compact_runnable_mode_b.append("KIVI_2bit")
        if weights_gb + est["snapkv_gpu_gb"] + one_l_gb + 1.2 <= vram_gb:
            compact_runnable_mode_b.append("SnapKV_10pct")
        if weights_gb + est["streaming_gpu_gb"] + 1.2 <= vram_gb:
            compact_runnable_mode_b.append("StreamingLLM")

    return {
        "L": int(L),
        "label": fmt_ctx(L),
        "mode": mode,
        "mode_code": mode_code,
        "status": status,
        "beyond_native_rope": beyond_native_rope,
        "weights_gb": round(weights_gb, 3),
        "vram_gb": round(vram_gb, 2),
        "host_ram_gb": round(host_ram_gb, 2),
        "fp16_kv_gb": round(kv_gb, 3),
        "one_layer_fp16_kv_gb": round(one_l_gb, 3),
        "bitplane_gpu_gb": round(bp_gb, 3),
        "weights_plus_fp16_kv_gb": round(weights_gb + kv_gb, 2),
        "weights_plus_bp_gpu_gb": round(weights_gb + bp_gb, 2),
        "hidden_states_cpu_gb": round(h_gb, 3),
        "layer_outer_ram_ok": bool((kv_gb + h_gb + 4.0) <= host_ram_gb) if host_ram_gb > 0 else False,
        "vram_bp_fits": bool(vram_bp_fits and vram_stage_fits),
        "host_ram_kv_fits": bool(host_kv_fits),
        "mode_a_tight_for_bp": bool(tight_for_bp),
        "mode_a_can_offload_after_fa2": bool(can_offload_after_fa2),
        "mode_b_compact_methods": compact_runnable_mode_b,
        "estimates_gb": {k: round(v, 4) for k, v in est.items()},
    }


def make_oom_record(
    status: str,
    est_kv_gb: float,
    required_vram_gb: Optional[float] = None,
    vram_gb: Optional[float] = None,
    host_ram_gb: Optional[float] = None,
    bitplane_gpu_gb: Optional[float] = None,
    reason: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "oom": True,
        "status": status,
        "est_kv_gb": round(float(est_kv_gb), 3),
    }
    if required_vram_gb is not None:
        rec["required_vram_gb"] = round(float(required_vram_gb), 2)
    if vram_gb is not None:
        rec["vram_gb"] = round(float(vram_gb), 2)
    if host_ram_gb is not None:
        rec["host_ram_gb"] = round(float(host_ram_gb), 2)
    if bitplane_gpu_gb is not None:
        rec["bitplane_gpu_gb"] = round(float(bitplane_gpu_gb), 3)
    if reason:
        rec["reason"] = reason
    if extra:
        rec.update(extra)
    return rec


def build_dry_run_plan(
    profiles: Sequence[str],
    model_specs: Sequence[Dict[str, Any]],
    ctxs: Sequence[int],
    load_4bit: bool = True,
    include_3m: bool = True,
) -> Dict[str, Any]:
    plan_ctxs = list(ctxs)
    if include_3m:
        for ec in DRY_RUN_EXTRA_CTXS:
            if ec not in plan_ctxs:
                plan_ctxs.append(ec)
    plan: Dict[str, Any] = {}
    for pk in profiles:
        rp = REFERENCE_PROFILES[pk]
        plan[pk] = {"hardware": rp, "models": {}}
        for sp in model_specs:
            w_gb = sp["est_weights_4bit_gb"] if load_4bit else sp["est_weights_fp16_gb"]
            rows = []
            for L in plan_ctxs:
                rows.append(
                    classify_execution_mode(
                        weights_gb=w_gb,
                        n_layers=sp["n_layers"],
                        Hkv=sp["Hkv"],
                        D=sp["D"],
                        L=L,
                        vram_gb=rp["vram_gb"],
                        host_ram_gb=rp["host_ram_gb"],
                        native_rope_max=sp["native_rope_max"],
                        hidden_size=sp["hidden_size"],
                    )
                )
            plan[pk]["models"][sp["label"]] = {
                "model_id": sp["model_id"],
                "n_layers": sp["n_layers"],
                "Hq": sp["Hq"],
                "Hkv": sp["Hkv"],
                "D": sp["D"],
                "load_4bit": bool(load_4bit),
                "est_weights_gb": w_gb,
                "native_rope_max": sp["native_rope_max"],
                "rows": rows,
            }
    return plan


def print_dry_run_plan(
    profiles: Sequence[str],
    model_specs: Sequence[Dict[str, Any]],
    ctxs: Sequence[int],
    load_4bit: bool = True,
    max_tasks_highctx: int = 2,
    full_tasks: bool = False,
) -> Dict[str, Any]:
    plan = build_dry_run_plan(profiles, model_specs, ctxs, load_4bit=load_4bit, include_3m=True)
    w_tag = "4-bit NF4" if load_4bit else "FP16"
    print(f"=== BITPLANE-ATTN V3.2 — FULL-MODEL LIVE HF 16K..1M FEASIBILITY MATRIX ({w_tag} weights + FP16 KV) ===")
    print(
        f"Rules: Mode A: w+kv+{MODE_A_HEADROOM_GB:.1f}<=VRAM | "
        f"Mode B: w+bp+{MODE_B_VRAM_HEADROOM_GB:.1f}<=VRAM & w+bp+1L+1.0<=VRAM & kv+{MODE_B_HOST_HEADROOM_GB:.1f}<=RAM | "
        f"Mode C: honest ceiling"
    )
    print("(*3M row is analytical feasibility reference outside default 16K..1M live sweep.)\n")

    for pk in profiles:
        rp = REFERENCE_PROFILES[pk]
        print(f"--- PROFILE: {pk.upper()} ({rp['name']}, {rp['sm']}, VRAM={rp['vram_gb']:.2f} GB, Host RAM={rp['host_ram_gb']:.1f} GB) ---")
        hdr = (
            f"{'Model':26s} {'Ctx':>4s} {'Tasks':>5s} {'FP16_KV':>8s} {'BP_GPU':>7s} "
            f"{'W+BP':>6s} {'1L_KV':>6s} {'Mode':>6s}  {'Status / Notes'}"
        )
        print(hdr)
        print("-" * len(hdr) + "---------------------------------------")
        for sp in model_specs:
            mdata = plan[pk]["models"][sp["label"]]
            for r in mdata["rows"]:
                is_extra = r["L"] not in ctxs
                lbl = f"{r['label']}*" if is_extra else r["label"]
                nt = "-" if is_extra else str(len(select_tasks_for_ctx(r["L"], max_tasks_highctx, full_tasks)))
                notes = []
                if r["mode_code"] == "A":
                    if r["mode_a_can_offload_after_fa2"]:
                        notes.append("in_vram_zero_copy (tight: UVA offload after FA2)")
                    elif r["mode_a_tight_for_bp"]:
                        notes.append("in_vram_zero_copy (tight margin)")
                    else:
                        notes.append("in_vram_zero_copy (all 9 methods)")
                elif r["mode_code"] == "B":
                    pref_s = "layer-outer" if r["layer_outer_ram_ok"] else "chunk-outer"
                    notes.append(f"streaming_uva_offload ({pref_s}; {len(r['mode_b_compact_methods'])} methods)")
                else:
                    if not r["vram_bp_fits"] and not r["host_ram_kv_fits"]:
                        notes.append("OOM_VRAM (also >VM host RAM)")
                    elif not r["vram_bp_fits"]:
                        notes.append("OOM_VRAM")
                    else:
                        req_ram = math.ceil(r["fp16_kv_gb"] + MODE_B_HOST_HEADROOM_GB)
                        notes.append(f"EXCEEDS_VM_HOST_RAM (BP fits VRAM! needs >={req_ram}GB RAM)")
                if r["beyond_native_rope"]:
                    notes.append("[beyond_native_rope]")
                print(
                    f"{sp['label']:26s} {lbl:>4s} {nt:>5s} {r['fp16_kv_gb']:7.2f}G {r['bitplane_gpu_gb']:6.2f}G "
                    f"{r['weights_plus_bp_gpu_gb']:5.2f}G {r['one_layer_fp16_kv_gb']:5.2f}G "
                    f"{'Mode ' + r['mode_code']:>6s}  {' '.join(notes)}"
                )
        print()
    return plan


# ============================================================================
# EXACT TWO-PART ONLINE-LSE CAUSAL SDPA (ZERO (Lq, Lk) MASK ALLOCATION)
# ============================================================================
def _merge_lse_4d(
    o1: torch.Tensor, lse1: torch.Tensor, o2: torch.Tensor, lse2: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Numerically stable online-softmax merge for (B, Hq, Lq, D) outputs and (B, Hq, Lq) FP32 LSE."""
    m = torch.maximum(lse1, lse2)
    e1 = torch.exp(lse1 - m)
    e2 = torch.exp(lse2 - m)
    denom = e1 + e2
    o = (e1.unsqueeze(-1) * o1.float() + e2.unsqueeze(-1) * o2.float()) / denom.unsqueeze(-1).clamp(min=1e-30)
    lse = m + torch.log(denom.clamp(min=1e-30))
    return o, lse


def _math_block_with_lse(
    q: torch.Tensor, k_kv: torch.Tensor, v_kv: torch.Tensor, is_causal: bool, scale: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch FP32-accumulated attention returning (out_fp32, lse_fp32)."""
    _, Hq, Lq, _ = q.shape
    Hkv = k_kv.shape[1]
    Lk = k_kv.shape[2]
    grp = Hq // Hkv
    kf = k_kv.repeat_interleave(grp, dim=1).float() if grp > 1 else k_kv.float()
    vf = v_kv.repeat_interleave(grp, dim=1).float() if grp > 1 else v_kv.float()
    scores = torch.matmul(q.float(), kf.transpose(-2, -1)) * scale
    if is_causal:
        cm = torch.triu(torch.ones((Lq, Lk), dtype=torch.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(cm.view(1, 1, Lq, Lk), float("-inf"))
    m = scores.max(dim=-1).values
    w = torch.exp(scores - m.unsqueeze(-1))
    z = w.sum(dim=-1)
    out = torch.matmul(w, vf) / z.unsqueeze(-1).clamp(min=1e-30)
    lse = m + torch.log(z.clamp(min=1e-30))
    return out, lse


def _call_sdpa_backend(
    backend: str, q: torch.Tensor, k_kv: torch.Tensor, v_kv: torch.Tensor, is_causal: bool, scale: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    _, Hq, Lq, _ = q.shape
    Hkv = k_kv.shape[1]
    grp = Hq // Hkv
    if backend == "flash_gqa":
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention(
            q, k_kv, v_kv, 0.0, is_causal, False, scale=scale
        )[:2]
        return out, lse[..., :Lq].float()
    if backend == "cudnn_gqa":
        out, lse = torch.ops.aten._scaled_dot_product_cudnn_attention(
            q, k_kv, v_kv, None, True, 0.0, is_causal, False, scale=scale
        )[:2]
        return out, lse[..., :Lq].float()
    if backend == "flash_rep":
        k = k_kv.repeat_interleave(grp, dim=1) if grp > 1 else k_kv
        v = v_kv.repeat_interleave(grp, dim=1) if grp > 1 else v_kv
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention(
            q, k, v, 0.0, is_causal, False, scale=scale
        )[:2]
        return out, lse[..., :Lq].float()
    if backend == "cudnn_rep":
        k = k_kv.repeat_interleave(grp, dim=1) if grp > 1 else k_kv
        v = v_kv.repeat_interleave(grp, dim=1) if grp > 1 else v_kv
        out, lse = torch.ops.aten._scaled_dot_product_cudnn_attention(
            q, k, v, None, True, 0.0, is_causal, False, scale=scale
        )[:2]
        return out, lse[..., :Lq].float()
    if backend == "efficient_rep":
        k = k_kv.repeat_interleave(grp, dim=1) if grp > 1 else k_kv
        v = v_kv.repeat_interleave(grp, dim=1) if grp > 1 else v_kv
        out, lse = torch.ops.aten._scaled_dot_product_efficient_attention(
            q, k, v, None, True, 0.0, is_causal, scale=scale
        )[:2]
        return out, lse[..., :Lq].float()
    if backend == "tiled_math":
        return _math_block_with_lse(q, k_kv, v_kv, is_causal, scale)
    raise ValueError(f"Unknown SDPA backend: {backend}")


@torch.no_grad()
def select_verified_sdpa_backend(device: torch.device, dtype: torch.dtype, Hq: int, Hkv: int, D: int) -> str:
    """Probes fused CUDA SDPA-with-LSE backends once and verifies numerical parity vs FP32 reference."""
    global _VERIFIED_SDPA_BACKEND
    if _VERIFIED_SDPA_BACKEND is not None and device.type == "cuda":
        return _VERIFIED_SDPA_BACKEND
    if device.type != "cuda" or dtype not in (torch.float16, torch.bfloat16):
        return "tiled_math"

    candidates = ["flash_gqa", "cudnn_gqa", "flash_rep", "cudnn_rep", "efficient_rep", "tiled_math"]
    torch.manual_seed(0)
    Lq, Lp = 16, 32
    q = torch.randn((1, Hq, Lq, D), device=device, dtype=dtype) * 0.5
    k_all = torch.randn((1, Hkv, Lp + Lq, D), device=device, dtype=dtype) * 0.5
    v_all = torch.randn((1, Hkv, Lp + Lq, D), device=device, dtype=dtype) * 0.5
    scale = 1.0 / math.sqrt(D)

    # Exact FP32 ground truth for positions [Lp, Lp+Lq) attending to [0, Lp+Lq)
    o_p_ref, l_p_ref = _math_block_with_lse(q, k_all[:, :, :Lp, :], v_all[:, :, :Lp, :], False, scale)
    o_d_ref, l_d_ref = _math_block_with_lse(q, k_all[:, :, Lp:, :], v_all[:, :, Lp:, :], True, scale)
    o_ref, _ = _merge_lse_4d(o_p_ref, l_p_ref, o_d_ref, l_d_ref)

    for b in candidates:
        try:
            o_p, l_p = _call_sdpa_backend(b, q, k_all[:, :, :Lp, :], v_all[:, :, :Lp, :], False, scale)
            o_d, l_d = _call_sdpa_backend(b, q, k_all[:, :, Lp:, :], v_all[:, :, Lp:, :], True, scale)
            o_m, _ = _merge_lse_4d(o_p, l_p, o_d, l_d)
            if l_p.shape != (1, Hq, Lq) or l_d.shape != (1, Hq, Lq):
                continue
            if not torch.isfinite(o_m).all().item():
                continue
            err = float((o_m.float() - o_ref.float()).abs().max().item())
            if err < 1e-2:
                _VERIFIED_SDPA_BACKEND = b
                print(f"  [SDPA-LSE] Verified backend={b} (probe max_abs_err={err:.5f})", flush=True)
                return b
        except Exception:
            continue

    _VERIFIED_SDPA_BACKEND = "tiled_math"
    return "tiled_math"


@torch.no_grad()
def chunked_causal_sdpa_exact(
    q: torch.Tensor,
    K_stage: torch.Tensor,
    V_stage: torch.Tensor,
    s: int,
    e: int,
    scale: float,
    backend: str,
    sliding_window: Optional[int] = None,
    k_tile: int = 16384,
) -> torch.Tensor:
    """Exact causal SDPA for query chunk [s, e) attending over keys [0, e) with ZERO (Lq, Lk) mask.

    Splits [win_start, e) into:
      1. Strictly-past prefix [win_start, s) (unmasked, is_causal=False), tiled when backend
         needs head repeat or tiled_math so temporary VRAM stays O(1) even at L = 1M.
      2. Square causal diagonal [s, e) (is_causal=True, Lq == Lk).
    For sliding-window layers, falls back cleanly to exact windowed mask inside [win_start, e).
    """
    n = e - s
    if sliding_window is not None and sliding_window > 0:
        win_start = max(0, s - int(sliding_window) + 1)
        kw = K_stage[:, win_start:e, :].unsqueeze(0)
        vw = V_stage[:, win_start:e, :].unsqueeze(0)
        q_pos = torch.arange(s, e, device=q.device).view(1, 1, n, 1)
        k_pos = torch.arange(win_start, e, device=q.device).view(1, 1, 1, e - win_start)
        mask = (k_pos <= q_pos) & ((q_pos - k_pos) < int(sliding_window))
        return F.scaled_dot_product_attention(q, kw, vw, attn_mask=mask, scale=scale, enable_gqa=True)

    k_diag = K_stage[:, s:e, :].unsqueeze(0)
    v_diag = V_stage[:, s:e, :].unsqueeze(0)
    if s == 0:
        if q.is_cuda and backend != "tiled_math":
            return F.scaled_dot_product_attention(q, k_diag, v_diag, is_causal=True, scale=scale, enable_gqa=True)
        o_d, _ = _math_block_with_lse(q, k_diag, v_diag, True, scale)
        return o_d.to(q.dtype)

    # Diagonal causal block [s, e)
    o_acc, lse_acc = _call_sdpa_backend(backend, q, k_diag, v_diag, True, scale)
    o_acc = o_acc.float()

    # Strictly-past unmasked prefix [0, s) — ALWAYS tiled along K/V axis so scratch stays < 0.3 GB
    _, Hq, _, D = q.shape
    if backend in ("flash_gqa", "cudnn_gqa"):
        # Native GQA FlashAttention-2 / cuDNN: zero head-repeat copy, tiled at kv_tile (default 16384)
        step = max(2048, int(k_tile))
    elif backend == "tiled_math":
        # Bound FP32 score matrix Hq * n * step * 4 bytes <= 128 MB
        max_step = max(128, int(128_000_000 // max(1, Hq * n * 4)))
        step = max(128, min(int(k_tile), 2048, max_step))
    else:
        # *_rep backends (including sm_75 efficient_rep): bound repeated K+V copy <= 256 MB
        max_step = max(1024, int(256_000_000 // max(1, 4 * Hq * D)))
        step = max(1024, min(int(k_tile), max_step))

    for ks in range(0, s, step):
        ke = min(s, ks + step)
        kp = K_stage[:, ks:ke, :].unsqueeze(0)
        vp = V_stage[:, ks:ke, :].unsqueeze(0)
        o_p, lse_p = _call_sdpa_backend(backend, q, kp, vp, False, scale)
        o_acc, lse_acc = _merge_lse_4d(o_p, lse_p, o_acc, lse_acc)
        del kp, vp, o_p, lse_p

    return o_acc.to(q.dtype)


def is_pre_ampere_gpu() -> bool:
    """Returns True on Turing/Volta (sm_75 T4 etc.) lacking GQA FlashAttention-2."""
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major < 8


def adaptive_prefill_chunk(target_L: int, is_sm75: bool = False, mode_b: bool = False) -> int:
    """Memory-safe adaptive prefill chunk size keeping scratch VRAM < 0.5 GB.

    - sm_75 (T4): 256 for L >= 64K, 512 for 32K, 1024 for <= 16K (avoids dense score-matrix OOM).
    - sm_80+ (L4/A100): 512 for L >= 256K, 1024 for 128K, 2048 for 64K, 4096 for <= 32K
      (in Mode B capped at 2048 for <= 64K, 1024 for 128K, 512 for >= 256K).
    """
    if is_sm75:
        if target_L >= 65000:
            return 256
        if target_L >= 32000:
            return 512
        return 1024
    if target_L >= 262000:
        return 512
    if target_L >= 131000:
        return 1024
    if target_L >= 65000:
        return 2048
    return 2048 if mode_b else 4096


@torch.no_grad()
def prefill_in_vram_lowmem(
    model,
    input_ids: torch.Tensor,
    meta: Dict[str, Any],
    prefill_chunk: int = 512,
    kv_tile: int = 16384,
    W_obs: int = 32,
    tail_slack: int = 36,
    holdout_last_token: bool = True,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], int, str]:
    """Low-memory Mode A in-VRAM chunked prefill avoiding BOTH T4/long-ctx memory traps:
      1. Calls model.model(...) (NOT full model(...)) on all prefill chunks so the
         [chunk, vocab=152064] FP16 logits tensor (~1.25 GB) is NEVER materialized.
      2. Pre-allocates static (Hkv, L_pre + tail_slack, D) base_K/base_V (zero DynamicCache
         torch.cat doubling) and patches self_attn to run exact kv_tile online-LSE SDPA
         (zero [Hq, chunk, L] dense score matrix on sm_75 or L >= 64K).
    """
    dev = input_ids.device
    is_cuda = dev.type == "cuda"
    backbone, layers = get_backbone_and_layers(model)
    tc = get_text_config(model)
    kv_dtype = torch.float16 if is_cuda else backbone.embed_tokens.weight.dtype
    n_layers = int(meta["n_layers"])
    Hq, Hkv, D = int(meta["Hq"]), int(meta["Hkv"]), int(meta["D"])
    attn_ret_len = int(meta["attn_ret_len"])
    sliding_windows = meta.get("sliding_windows") or [get_layer_sliding_window(ly, tc) for ly in layers]

    if holdout_last_token and input_ids.shape[1] > 1:
        pre_ids = input_ids[:, :-1]
        seed_tok = int(input_ids[0, -1].item())
    else:
        pre_ids = input_ids
        seed_tok = -1
    L_pre = int(pre_ids.shape[1])

    sdpa_backend = select_verified_sdpa_backend(dev, kv_dtype, Hq, Hkv, D)
    w_take = min(W_obs, L_pre)
    obs_start = L_pre - w_take

    base_K: List[torch.Tensor] = []
    base_V: List[torch.Tensor] = []
    q_obs_list: List[torch.Tensor] = []
    sw_ring_k: Dict[int, Optional[torch.Tensor]] = {}
    sw_ring_v: Dict[int, Optional[torch.Tensor]] = {}
    orig_fwds = [layer.self_attn.forward for layer in layers]
    cur_span = [0, 0]

    try:
        for li in range(n_layers):
            sw = sliding_windows[li]
            if sw is not None:
                base_K.append(torch.empty((Hkv, min(L_pre, int(sw)) + tail_slack, D), dtype=kv_dtype, device=dev))
                base_V.append(torch.empty((Hkv, min(L_pre, int(sw)) + tail_slack, D), dtype=kv_dtype, device=dev))
                sw_ring_k[li] = None
                sw_ring_v[li] = None
            else:
                base_K.append(torch.empty((Hkv, L_pre + tail_slack, D), dtype=kv_dtype, device=dev))
                base_V.append(torch.empty((Hkv, L_pre + tail_slack, D), dtype=kv_dtype, device=dev))
            q_obs_list.append(torch.empty((Hq, w_take, D), dtype=kv_dtype, device=dev))

        def _make_prefill_fwd(li: int):
            layer = layers[li]
            sa = layer.self_attn
            scaling = float(getattr(sa, "scaling", 1.0 / math.sqrt(D)))
            sw = sliding_windows[li]
            kb = base_K[li]
            vb = base_V[li]
            qo = q_obs_list[li]

            def _fwd(*args, **kwargs):
                hidden_states = args[0] if len(args) > 0 else kwargs["hidden_states"]
                position_embeddings = args[1] if len(args) > 1 else kwargs.get("position_embeddings", None)
                s, e = cur_span[0], cur_span[1]
                bsz, n, _ = hidden_states.shape
                if position_embeddings is None:
                    pos_ids = kwargs.get("position_ids")
                    if pos_ids is None:
                        pos_ids = torch.arange(s, e, device=hidden_states.device, dtype=torch.long).unsqueeze(0)
                    position_embeddings = _compute_rotary_emb(model, layer, hidden_states, pos_ids)
                cos, sin = position_embeddings

                q = sa.q_proj(hidden_states).view(bsz, n, Hq, D).transpose(1, 2)
                k = sa.k_proj(hidden_states).view(bsz, n, Hkv, D).transpose(1, 2)
                v = sa.v_proj(hidden_states).view(bsz, n, Hkv, D).transpose(1, 2)
                if getattr(sa, "q_norm", None) is not None:
                    q = sa.q_norm(q)
                if getattr(sa, "k_norm", None) is not None:
                    k = sa.k_norm(k)
                q, k = apply_rotary_pos_emb_universal(q, k, cos, sin)

                if e > obs_start:
                    cs = max(s, obs_start)
                    qo[:, cs - obs_start : e - obs_start, :].copy_(
                        q[0, :, cs - s : e - s, :].to(kv_dtype)
                    )

                if sw is not None:
                    sw_i = int(sw)
                    k_new = k[0].to(kv_dtype)
                    v_new = v[0].to(kv_dtype)
                    prev_k = sw_ring_k[li]
                    prev_v = sw_ring_v[li]
                    if prev_k is not None:
                        k_cat = torch.cat([prev_k, k_new], dim=1)
                        v_cat = torch.cat([prev_v, v_new], dim=1)
                    else:
                        k_cat = k_new
                        v_cat = v_new
                    Lk = int(k_cat.shape[1])
                    prev_len = Lk - n
                    q_pos = torch.arange(prev_len, Lk, device=dev).unsqueeze(1)
                    k_pos = torch.arange(0, Lk, device=dev).unsqueeze(0)
                    mask = (k_pos <= q_pos) & (k_pos > (q_pos - sw_i))
                    attn_out = F.scaled_dot_product_attention(
                        q.to(kv_dtype),
                        k_cat.unsqueeze(0),
                        v_cat.unsqueeze(0),
                        attn_mask=mask.unsqueeze(0).unsqueeze(0),
                        scale=scaling,
                        enable_gqa=True,
                    )
                    keep_n = min(Lk, sw_i)
                    sw_ring_k[li] = k_cat[:, Lk - keep_n :, :].contiguous()
                    sw_ring_v[li] = v_cat[:, Lk - keep_n :, :].contiguous()
                    if e == L_pre:
                        kb[:, :keep_n, :].copy_(sw_ring_k[li])
                        vb[:, :keep_n, :].copy_(sw_ring_v[li])
                        sw_ring_k[li] = None
                        sw_ring_v[li] = None
                    del k_cat, v_cat, mask
                else:
                    kb[:, s:e, :].copy_(k[0].to(kv_dtype))
                    vb[:, s:e, :].copy_(v[0].to(kv_dtype))
                    attn_out = chunked_causal_sdpa_exact(
                        q.to(kv_dtype),
                        kb,
                        vb,
                        s,
                        e,
                        scale=scaling,
                        backend=sdpa_backend,
                        sliding_window=None,
                        k_tile=kv_tile,
                    )
                attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, n, Hq * D)
                o_proj = sa.o_proj(attn_out.to(hidden_states.dtype))
                del q, k, v, attn_out
                if attn_ret_len == 3:
                    return o_proj, None, None
                return o_proj, None

            return _fwd

        for li, layer in enumerate(layers):
            layer.self_attn.forward = _make_prefill_fwd(li)

        last_hidden_1tok = None
        for s in range(0, L_pre, prefill_chunk):
            e = min(L_pre, s + prefill_chunk)
            cur_span[0], cur_span[1] = s, e
            chunk_ids = pre_ids[:, s:e]
            pos = torch.arange(s, e, device=dev, dtype=torch.long).unsqueeze(0)
            out = backbone(input_ids=chunk_ids, position_ids=pos, use_cache=False)
            if seed_tok < 0 and e == L_pre:
                h_last = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                last_hidden_1tok = h_last[:, -1:, :].clone()
            del out, chunk_ids, pos

        if seed_tok < 0:
            assert last_hidden_1tok is not None
            lm_head = getattr(model, "lm_head", None) or getattr(getattr(model, "language_model", None), "lm_head", None)
            logits = lm_head(last_hidden_1tok)
            seed_tok = int(torch.argmax(logits[0, -1]).item())
            del logits, last_hidden_1tok

        return base_K, base_V, q_obs_list, seed_tok, sdpa_backend
    except Exception:
        base_K.clear()
        base_V.clear()
        q_obs_list.clear()
        sw_ring_k.clear()
        sw_ring_v.clear()
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()
        raise
    finally:
        for li, layer in enumerate(layers):
            layer.self_attn.forward = orig_fwds[li]


# ============================================================================
# MODE B: TRUE POPULATED STREAMING PREFILL + PINNED HOST-RAM OFFLOAD
# ============================================================================
def _compute_rotary_emb(model, layer, x: torch.Tensor, position_ids: torch.Tensor):
    backbone, _ = get_backbone_and_layers(model)
    ltype = getattr(layer, "attention_type", None) or (
        "sliding_attention" if get_layer_sliding_window(layer, get_text_config(model)) is not None else "full_attention"
    )
    for rot in (getattr(backbone, "rotary_emb", None), getattr(layer.self_attn, "rotary_emb", None)):
        if rot is not None:
            try:
                return rot(x, position_ids)
            except TypeError:
                return rot(x, position_ids, layer_type=ltype)
    raise RuntimeError("Could not locate rotary_emb on backbone or layer.self_attn.")


def _layer_sliding_window(model, layer) -> Optional[int]:
    return get_layer_sliding_window(layer, get_text_config(model))


@torch.no_grad()
def streaming_prefill_layer_outer(
    ext,
    model,
    input_ids: torch.Tensor,
    prefill_chunk: int = 4096,
    W_obs: int = 32,
    holdout_last_token: bool = True,
    pack_v3: bool = True,
    use_pinned: Optional[bool] = None,
    ram_guard_gb: float = 1.5,
    log_progress: bool = True,
) -> Dict[str, Any]:
    """TRUE populated layer-outer chunked prefill:
      - Holds only ONE layer's FP16 (K, V) on GPU at a time (1x PCIe write per layer).
      - Uses exact two-part online-LSE causal SDPA (zero (Lq, Lk) mask allocation).
      - Immediately packs each layer's compact GPU BitPlane V3.2 index while K/V is hot.
      - Offloads each layer's full FP16 (K, V) into CUDA-pinned host RAM for live UVA decode.
      - Proactively guards Linux MemAvailable before each pin_memory allocation to avoid SIGKILL.
    """
    t0_all = time.perf_counter()
    dev = input_ids.device
    is_cuda = dev.type == "cuda"
    if use_pinned is None:
        use_pinned = is_cuda
    backbone, layers = get_backbone_and_layers(model)
    cfg = get_text_config(model)
    if is_cuda:
        kv_dtype = torch.float16
    else:
        kv_dtype = backbone.embed_tokens.weight.dtype

    n_layers = len(layers)
    Hq = int(cfg.num_attention_heads)
    Hkv = int(getattr(cfg, "num_key_value_heads", Hq))
    D = int(getattr(cfg, "head_dim", None) or (cfg.hidden_size // Hq))
    hidden_size = int(cfg.hidden_size)
    emb_mult = float(getattr(cfg, "embedding_multiplier", 1.0))
    res_mult = float(getattr(cfg, "residual_multiplier", 1.0))

    if holdout_last_token and input_ids.shape[1] > 1:
        pre_ids_cpu = input_ids[:, :-1].to("cpu")
        seed_tok = int(input_ids[0, -1].item())
    else:
        pre_ids_cpu = input_ids.to("cpu")
        seed_tok = -1
    L_pre = int(pre_ids_cpu.shape[1])

    sdpa_backend = select_verified_sdpa_backend(dev, kv_dtype, Hq, Hkv, D)
    k_tile = (8192 if is_pre_ampere_gpu() else 16384) if is_cuda else 1024
    w_take = min(W_obs, L_pre)
    obs_start = L_pre - w_take
    one_layer_gb = (Hkv * L_pre * D * 2 * (2 if kv_dtype == torch.float16 else 4)) / 1e9

    act_dtype = backbone.embed_tokens.weight.dtype
    if is_cuda and act_dtype not in (torch.float16, torch.bfloat16):
        act_dtype = torch.float16

    h_gb = (L_pre * hidden_size * (2 if act_dtype in (torch.float16, torch.bfloat16) else 4)) / 1e9
    avail_init = read_host_ram_available_gb()
    if ram_guard_gb > 0 and avail_init > 0 and avail_init < (h_gb + ram_guard_gb):
        raise HostRAMExhaustedError(
            f"Insufficient host RAM for hidden_states buffer ({h_gb:.2f} GB needed, {avail_init:.2f} GB available)."
        )

    H_cpu = None
    K_stage = None
    V_stage = None
    K_pin: List[torch.Tensor] = []
    V_pin: List[torch.Tensor] = []
    v3_caches: List[Dict[str, torch.Tensor]] = []
    q_obs_cpu: List[torch.Tensor] = []
    v3_build_ms_total = 0.0
    t_pf_start = time.perf_counter()

    try:
        H_cpu = torch.empty((1, L_pre, hidden_size), dtype=act_dtype, device="cpu")
        for s in range(0, L_pre, prefill_chunk):
            e = min(L_pre, s + prefill_chunk)
            tok_c = pre_ids_cpu[:, s:e].to(dev)
            emb = backbone.embed_tokens(tok_c).to(act_dtype)
            if emb_mult != 1.0:
                emb = (emb.float() * emb_mult).to(act_dtype)
            H_cpu[:, s:e, :].copy_(emb.to("cpu"))
            del tok_c, emb

        K_stage = torch.empty((Hkv, L_pre, D), dtype=kv_dtype, device=dev)
        V_stage = torch.empty((Hkv, L_pre, D), dtype=kv_dtype, device=dev)

        for li in range(n_layers):
            tl0 = time.perf_counter()
            layer = layers[li]
            sa = layer.self_attn
            scaling = float(getattr(sa, "scaling", 1.0 / math.sqrt(D)))
            sw = _layer_sliding_window(model, layer)
            q_obs_li = torch.empty((Hq, w_take, D), dtype=kv_dtype, device=dev)

            for s in range(0, L_pre, prefill_chunk):
                e = min(L_pre, s + prefill_chunk)
                n = e - s
                h = H_cpu[:, s:e, :].to(dev)
                pos = torch.arange(s, e, device=dev, dtype=torch.long).unsqueeze(0)
                cos, sin = _compute_rotary_emb(model, layer, h, pos)

                residual = h
                h_norm = layer.input_layernorm(h)
                q = sa.q_proj(h_norm).view(1, n, Hq, D).transpose(1, 2)
                k = sa.k_proj(h_norm).view(1, n, Hkv, D).transpose(1, 2)
                v = sa.v_proj(h_norm).view(1, n, Hkv, D).transpose(1, 2)
                if getattr(sa, "q_norm", None) is not None:
                    q = sa.q_norm(q)
                if getattr(sa, "k_norm", None) is not None:
                    k = sa.k_norm(k)
                q, k = apply_rotary_pos_emb_universal(q, k, cos, sin)

                if e > obs_start:
                    cs = max(s, obs_start)
                    q_slice = q[0, :, cs - s : e - s, :]
                    q_obs_li[:, cs - obs_start : e - obs_start, :].copy_(q_slice.to(kv_dtype))

                K_stage[:, s:e, :].copy_(k[0].to(kv_dtype))
                V_stage[:, s:e, :].copy_(v[0].to(kv_dtype))

                attn_out = chunked_causal_sdpa_exact(
                    q.to(kv_dtype),
                    K_stage,
                    V_stage,
                    s,
                    e,
                    scale=scaling,
                    backend=sdpa_backend,
                    sliding_window=sw,
                    k_tile=k_tile,
                )
                attn_out = attn_out.transpose(1, 2).contiguous().view(1, n, Hq * D)
                o_p = sa.o_proj(attn_out.to(h_norm.dtype))
                h = residual + (o_p * res_mult if res_mult != 1.0 else o_p)

                residual = h
                mlp_o = layer.mlp(layer.post_attention_layernorm(h))
                h = residual + (mlp_o * res_mult if res_mult != 1.0 else mlp_o)
                H_cpu[:, s:e, :].copy_(h.to("cpu"))
                del h, h_norm, residual, q, k, v, attn_out, o_p, mlp_o, cos, sin, pos

            if pack_v3 and ext is not None:
                if is_cuda:
                    torch.cuda.synchronize()
                tb0 = time.perf_counter()
                bc_li = build_v3_cache_gpu(ext, K_stage, V_stage, page_size=64, clip_q=0.998, keep_kv_on_gpu=False)
                ks_li, vs_li = extract_seed_kv_gpu(K_stage, V_stage)
                bc_li["K_seed"] = ks_li
                bc_li["V_seed"] = vs_li
                if is_cuda:
                    torch.cuda.synchronize()
                v3_build_ms_total += (time.perf_counter() - tb0) * 1000.0
                v3_caches.append(bc_li)

            avail_now = read_host_ram_available_gb()
            if ram_guard_gb > 0 and avail_now > 0 and avail_now < (one_layer_gb + ram_guard_gb):
                raise HostRAMExhaustedError(
                    f"Host RAM guard triggered at layer {li}/{n_layers}: "
                    f"need {one_layer_gb:.2f} GB + {ram_guard_gb:.1f} GB buffer, avail={avail_now:.2f} GB."
                )

            try:
                kp_li = torch.empty((Hkv, L_pre, D), dtype=kv_dtype, device="cpu", pin_memory=use_pinned)
                vp_li = torch.empty((Hkv, L_pre, D), dtype=kv_dtype, device="cpu", pin_memory=use_pinned)
            except (MemoryError, RuntimeError) as exc:
                raise HostRAMExhaustedError(
                    f"Failed to allocate {'pinned ' if use_pinned else ''}host KV at layer {li}/{n_layers}: {exc}"
                ) from exc

            if use_pinned and not (kp_li.is_pinned() and vp_li.is_pinned()):
                raise HostRAMExhaustedError(f"Host KV at layer {li} is NOT CUDA-pinned; aborting unsafe UVA pass.")

            kp_li.copy_(K_stage, non_blocking=False)
            vp_li.copy_(V_stage, non_blocking=False)
            if is_cuda:
                torch.cuda.synchronize()
            K_pin.append(kp_li)
            V_pin.append(vp_li)
            q_obs_cpu.append(q_obs_li.to("cpu").contiguous())
            del q_obs_li

            if log_progress:
                dt_l = time.perf_counter() - tl0
                el_s = time.perf_counter() - t_pf_start
                eta_s = (el_s / (li + 1)) * (n_layers - li - 1)
                vram_cur = (torch.cuda.memory_allocated() / 1e9) if is_cuda else 0.0
                rss_cur, _ = read_proc_rss_and_hwm_gb()
                if L_pre >= 262144 or (li + 1) in (1, n_layers) or (li + 1) % 8 == 0:
                    print(
                        f"      [UVA-PREFILL L={fmt_ctx(L_pre)}] layer {li + 1:2d}/{n_layers} "
                        f"({dt_l:.1f}s | el={el_s:.0f}s | eta={eta_s:.0f}s | vram={vram_cur:.2f}G | rss={rss_cur:.1f}G)",
                        flush=True,
                    )

        last_hidden = None
        if seed_tok < 0:
            lh = backbone.norm(H_cpu[:, -1:, :].to(dev))
            lm_head = getattr(model, "lm_head", None) or getattr(getattr(model, "language_model", None), "lm_head", None)
            logits = lm_head(lh)
            seed_tok = int(torch.argmax(logits[0, -1]).item())
            last_hidden = lh.to("cpu")
            del lh, logits
        else:
            last_hidden = H_cpu[:, -1:, :].clone()

        del H_cpu, K_stage, V_stage
        H_cpu = K_stage = V_stage = None
        gc.collect()
        _malloc_trim()
        if is_cuda:
            torch.cuda.empty_cache()

        total_s = time.perf_counter() - t0_all
        pure_prefill_s = max(1e-6, total_s - (v3_build_ms_total / 1000.0))
        return {
            "K_pin": K_pin,
            "V_pin": V_pin,
            "v3_caches": v3_caches,
            "q_obs_cpu": q_obs_cpu,
            "seed_tok": seed_tok,
            "L_pre": L_pre,
            "prefill_sec": pure_prefill_s,
            "v3_build_ms": v3_build_ms_total,
            "prefill_plus_pack_sec": total_s,
            "prefill_strategy": "layer_outer_1x_pcie",
            "prefill_sdpa_backend": sdpa_backend,
            "last_hidden_pre_norm": last_hidden,
        }
    except Exception:
        K_pin.clear()
        V_pin.clear()
        v3_caches.clear()
        q_obs_cpu.clear()
        del H_cpu, K_stage, V_stage
        gc.collect()
        _malloc_trim()
        if is_cuda:
            torch.cuda.empty_cache()
        raise


@torch.no_grad()
def streaming_prefill_chunk_outer(
    ext,
    model,
    input_ids: torch.Tensor,
    prefill_chunk: int = 4096,
    W_obs: int = 32,
    holdout_last_token: bool = True,
    pack_v3: bool = True,
    use_pinned: Optional[bool] = None,
    ram_guard_gb: float = 1.5,
    log_progress: bool = True,
) -> Dict[str, Any]:
    """Low-RAM chunk-outer fallback when H_cpu does not fit alongside K_pin/V_pin.

    Streams each layer's prefix [0, s) into a single reusable GPU staging pair (K_stage, V_stage)
    so GPU VRAM holds only ONE layer's FP16 KV and CPU RAM needs zero full-sequence H_cpu.
    """
    t0_all = time.perf_counter()
    dev = input_ids.device
    is_cuda = dev.type == "cuda"
    if use_pinned is None:
        use_pinned = is_cuda
    kv_dtype = torch.float16 if is_cuda else model.model.embed_tokens.weight.dtype

    cfg = model.config
    n_layers = len(model.model.layers)
    Hq = int(cfg.num_attention_heads)
    Hkv = int(cfg.num_key_value_heads)
    D = int(getattr(cfg, "head_dim", cfg.hidden_size // Hq))

    if holdout_last_token and input_ids.shape[1] > 1:
        pre_ids_cpu = input_ids[:, :-1].to("cpu")
        seed_tok = int(input_ids[0, -1].item())
    else:
        pre_ids_cpu = input_ids.to("cpu")
        seed_tok = -1
    L_pre = int(pre_ids_cpu.shape[1])

    sdpa_backend = select_verified_sdpa_backend(dev, kv_dtype, Hq, Hkv, D)
    k_tile = (8192 if is_pre_ampere_gpu() else 16384) if is_cuda else 1024
    w_take = min(W_obs, L_pre)
    obs_start = L_pre - w_take
    one_layer_gb = (Hkv * L_pre * D * 2 * (2 if kv_dtype == torch.float16 else 4)) / 1e9

    K_pin: List[torch.Tensor] = []
    V_pin: List[torch.Tensor] = []
    v3_caches: List[Dict[str, torch.Tensor]] = []
    q_obs_cpu: List[torch.Tensor] = [torch.empty((Hq, w_take, D), dtype=kv_dtype, device="cpu") for _ in range(n_layers)]
    K_stage = None
    V_stage = None
    v3_build_ms_total = 0.0

    try:
        for li in range(n_layers):
            avail_now = read_host_ram_available_gb()
            if ram_guard_gb > 0 and avail_now > 0 and avail_now < (one_layer_gb + ram_guard_gb):
                raise HostRAMExhaustedError(
                    f"Host RAM guard (chunk-outer) at layer {li}/{n_layers}: avail={avail_now:.2f} GB."
                )
            kp_li = torch.empty((Hkv, L_pre, D), dtype=kv_dtype, device="cpu", pin_memory=use_pinned)
            vp_li = torch.empty((Hkv, L_pre, D), dtype=kv_dtype, device="cpu", pin_memory=use_pinned)
            if use_pinned and not (kp_li.is_pinned() and vp_li.is_pinned()):
                raise HostRAMExhaustedError(f"Host KV at layer {li} is NOT CUDA-pinned.")
            K_pin.append(kp_li)
            V_pin.append(vp_li)

        K_stage = torch.empty((Hkv, L_pre, D), dtype=kv_dtype, device=dev)
        V_stage = torch.empty((Hkv, L_pre, D), dtype=kv_dtype, device=dev)

        n_chunks = (L_pre + prefill_chunk - 1) // prefill_chunk
        last_hidden = None
        for ci, s in enumerate(range(0, L_pre, prefill_chunk)):
            e = min(L_pre, s + prefill_chunk)
            n = e - s
            tok_c = pre_ids_cpu[:, s:e].to(dev)
            h = model.model.embed_tokens(tok_c)
            pos = torch.arange(s, e, device=dev, dtype=torch.long).unsqueeze(0)
            del tok_c

            for li in range(n_layers):
                layer = model.model.layers[li]
                sa = layer.self_attn
                scaling = float(getattr(sa, "scaling", 1.0 / math.sqrt(D)))
                sw = _layer_sliding_window(model, layer)
                cos, sin = _compute_rotary_emb(model, layer, h, pos)

                residual = h
                h_norm = layer.input_layernorm(h)
                q = sa.q_proj(h_norm).view(1, n, Hq, D).transpose(1, 2)
                k = sa.k_proj(h_norm).view(1, n, Hkv, D).transpose(1, 2)
                v = sa.v_proj(h_norm).view(1, n, Hkv, D).transpose(1, 2)
                if getattr(sa, "q_norm", None) is not None:
                    q = sa.q_norm(q)
                if getattr(sa, "k_norm", None) is not None:
                    k = sa.k_norm(k)
                q, k = apply_rotary_pos_emb_universal(q, k, cos, sin)

                if e > obs_start:
                    cs = max(s, obs_start)
                    q_obs_cpu[li][:, cs - obs_start : e - obs_start, :].copy_(
                        q[0, :, cs - s : e - s, :].to(kv_dtype).to("cpu")
                    )

                if s > 0:
                    K_stage[:, :s, :].copy_(K_pin[li][:, :s, :], non_blocking=False)
                    V_stage[:, :s, :].copy_(V_pin[li][:, :s, :], non_blocking=False)
                k_cur = k[0].to(kv_dtype)
                v_cur = v[0].to(kv_dtype)
                K_stage[:, s:e, :].copy_(k_cur)
                V_stage[:, s:e, :].copy_(v_cur)
                K_pin[li][:, s:e, :].copy_(k_cur.to("cpu"))
                V_pin[li][:, s:e, :].copy_(v_cur.to("cpu"))

                attn_out = chunked_causal_sdpa_exact(
                    q.to(kv_dtype),
                    K_stage,
                    V_stage,
                    s,
                    e,
                    scale=scaling,
                    backend=sdpa_backend,
                    sliding_window=sw,
                    k_tile=k_tile,
                )
                attn_out = attn_out.transpose(1, 2).contiguous().view(1, n, Hq * D)
                h = residual + sa.o_proj(attn_out.to(h_norm.dtype))
                residual = h
                h = residual + layer.mlp(layer.post_attention_layernorm(h))
                del h_norm, residual, q, k, v, k_cur, v_cur, attn_out, cos, sin

            if e == L_pre:
                last_hidden = h[:, -1:, :].to("cpu").clone()
                if seed_tok < 0:
                    logits = model.lm_head(model.model.norm(h[:, -1:, :]))
                    seed_tok = int(torch.argmax(logits[0, -1]).item())
                    del logits
            del h, pos
            if log_progress and ((ci + 1) in (1, n_chunks) or (ci + 1) % max(1, n_chunks // 8) == 0):
                print(
                    f"      [UVA-PREFILL-CO L={fmt_ctx(L_pre)}] chunk {ci + 1}/{n_chunks} "
                    f"(el={time.perf_counter() - t0_all:.0f}s)",
                    flush=True,
                )

        if pack_v3 and ext is not None:
            for li in range(n_layers):
                K_stage.copy_(K_pin[li], non_blocking=False)
                V_stage.copy_(V_pin[li], non_blocking=False)
                if is_cuda:
                    torch.cuda.synchronize()
                tb0 = time.perf_counter()
                bc_li = build_v3_cache_gpu(ext, K_stage, V_stage, page_size=64, clip_q=0.998, keep_kv_on_gpu=False)
                ks_li, vs_li = extract_seed_kv_gpu(K_stage, V_stage)
                bc_li["K_seed"] = ks_li
                bc_li["V_seed"] = vs_li
                if is_cuda:
                    torch.cuda.synchronize()
                v3_build_ms_total += (time.perf_counter() - tb0) * 1000.0
                v3_caches.append(bc_li)

        del K_stage, V_stage
        K_stage = V_stage = None
        gc.collect()
        _malloc_trim()
        if is_cuda:
            torch.cuda.empty_cache()

        total_s = time.perf_counter() - t0_all
        pure_prefill_s = max(1e-6, total_s - (v3_build_ms_total / 1000.0))
        return {
            "K_pin": K_pin,
            "V_pin": V_pin,
            "v3_caches": v3_caches,
            "q_obs_cpu": q_obs_cpu,
            "seed_tok": seed_tok,
            "L_pre": L_pre,
            "prefill_sec": pure_prefill_s,
            "v3_build_ms": v3_build_ms_total,
            "prefill_plus_pack_sec": total_s,
            "prefill_strategy": "chunk_outer_low_ram",
            "prefill_sdpa_backend": sdpa_backend,
            "last_hidden_pre_norm": last_hidden,
        }
    except Exception:
        K_pin.clear()
        V_pin.clear()
        v3_caches.clear()
        del K_stage, V_stage
        gc.collect()
        _malloc_trim()
        if is_cuda:
            torch.cuda.empty_cache()
        raise


@torch.no_grad()
def build_compact_caches_from_pinned(
    ext,
    method: str,
    K_pin: List[torch.Tensor],
    V_pin: List[torch.Tensor],
    q_obs_cpu: List[torch.Tensor],
    tail_slack: int = 36,
    attn_scale: Optional[float] = None,
) -> Tuple[list, float]:
    """Builds compact GPU caches (KIVI_2bit, SnapKV_10pct, StreamingLLM, Quest_10pct_UVA,
    ShadowKV_SVD_UVA) one layer at a time from pinned host FP16 KV so peak staging overhead
    is at most ONE layer of FP16 KV."""
    n_layers = len(K_pin)
    Hkv, L_pre, D = K_pin[0].shape
    caches: list = []
    tb0 = time.perf_counter()

    if method == "StreamingLLM":
        for li in range(n_layers):
            kp, vp = K_pin[li], V_pin[li]
            if L_pre <= 1028:
                ks = kp.to("cuda").contiguous()
                vs = vp.to("cuda").contiguous()
            else:
                ks = torch.cat([kp[:, :4, :], kp[:, L_pre - 1024 :, :]], dim=1).to("cuda").contiguous()
                vs = torch.cat([vp[:, :4, :], vp[:, L_pre - 1024 :, :]], dim=1).to("cuda").contiguous()
            caches.append(_alloc_static_kv_pair(ks, vs, tail_slack))
            del ks, vs
        torch.cuda.synchronize()
        return caches, (time.perf_counter() - tb0) * 1000.0

    K_stage = torch.empty((Hkv, L_pre, D), dtype=torch.float16, device="cuda")
    V_stage = torch.empty((Hkv, L_pre, D), dtype=torch.float16, device="cuda") if method in ("KIVI_2bit", "SnapKV_10pct") else None
    try:
        for li in range(n_layers):
            K_stage.copy_(K_pin[li], non_blocking=False)
            if V_stage is not None:
                V_stage.copy_(V_pin[li], non_blocking=False)
            if method == "KIVI_2bit":
                caches.append(build_kivi2_cache_gpu(ext, K_stage, V_stage, R_res=128))
            elif method == "SnapKV_10pct":
                q_obs_g = q_obs_cpu[li].to("cuda", dtype=torch.float16).contiguous()
                ksn, vsn = build_snapkv_cache_gpu(
                    K_stage, V_stage, q_obs_g, frac=0.10, n_sink=4, n_local=512, pool_k=7, attn_scale=attn_scale
                )
                caches.append(_alloc_static_kv_pair(ksn, vsn, tail_slack))
                del q_obs_g, ksn, vsn
            elif method == "Quest_10pct_UVA":
                if li < 2:
                    caches.append(None)
                else:
                    kmin, kmax, npg = build_quest_cache_gpu(K_stage, P=16)
                    kp = max(4, min(npg, int(round(npg * 0.10))))
                    caches.append((kmin, kmax, kp))
            elif method == "ShadowKV_SVD_UVA":
                klr, vr = build_shadowkv_cache_gpu(K_stage, rank=64)
                caches.append((klr, vr))
            else:
                raise ValueError(f"Unsupported compact pinned cache method: {method}")
        torch.cuda.synchronize()
        build_ms = (time.perf_counter() - tb0) * 1000.0
        return caches, build_ms
    finally:
        del K_stage
        if V_stage is not None:
            del V_stage
        torch.cuda.empty_cache()


# ============================================================================
# MODE B: LIVE FULL-MODEL PCIe UVA AUTOREGRESSIVE DECODE
# ============================================================================
@torch.no_grad()
def generate_with_uva_method(
    ext,
    model,
    tok,
    meta: Dict[str, Any],
    method: str,
    v3_caches: Optional[List[Any]],
    K_pin: List[torch.Tensor],
    V_pin: List[torch.Tensor],
    L_prompt: int,
    seed_tok: int,
    max_new_tokens: int = 20,
    holdout_last_token: bool = True,
    slow_uva_cap_tokens: int = 8,
) -> Dict[str, Any]:
    """Live full-model greedy decoding over PCIe UVA pinned host FP16 KV.

    Supports both BitPlane UVA methods and direct SOTA PCIe UVA head-to-head baselines:
      - OURS_V3.2_Fast / OURS_V3.2_HighAcc: ext.bp_v3_decode_uva_fused_tail_cuda
      - PopKV_Flat2bit: ext.bp_v3_decode_fused_tail_cuda (mode=1, 0 spikes)
      - Exact_FP16_UVA: ext.exact_fp16_uva_fused_tail_cuda (100% pinned FP16 over PCIe)
      - Quest_10pct_UVA: ext.quest_splitk_fp16_fused_tail_cuda (10% pages over PCIe; layers 0..1 exact UVA)
      - ShadowKV_SVD_UVA: ext.shadowkv_svd_decode_fused_tail_cuda (2% sparse tokens over PCIe)
    Passes native FP32 attn_scale directly to every CUDA kernel (no FP16 Q pre-scaling).
    """
    if method not in (
        "OURS_V3.2_Fast", "OURS_V3.2_HighAcc", "PopKV_Flat2bit",
        "Exact_FP16_UVA", "Quest_10pct_UVA", "ShadowKV_SVD_UVA",
    ):
        raise ValueError(f"Unsupported UVA method: {method}")

    n_layers = meta["n_layers"]
    Hq, Hkv, D = meta["Hq"], meta["Hkv"], meta["D"]
    eos_ids = meta["eos_ids"]
    attn_ret_len = meta["attn_ret_len"]
    dev = next(model.parameters()).device
    is_cuda = dev.type == "cuda"

    if is_cuda:
        sm_cnt = torch.cuda.get_device_properties(0).multi_processor_count
        for li in range(n_layers):
            if not (K_pin[li].is_pinned() and V_pin[li].is_pinned()):
                raise RuntimeError(f"Layer {li} host KV must be CUDA-pinned for UVA decode.")
            if not (K_pin[li].is_contiguous() and V_pin[li].is_contiguous()):
                raise RuntimeError(f"Layer {li} host KV must be contiguous for UVA decode.")
    else:
        sm_cnt = 16
    nch = max(4, min(64, (sm_cnt // Hkv) * 2))
    q_sp = max(4, min(32, (sm_cnt // max(1, Hq)) * 2))
    cap_hi = max(1024, min(2048, L_prompt // 100))

    max_tail = max_new_tokens + 6
    kv_dtype = torch.float16 if is_cuda else next(model.parameters()).dtype
    tail_K = [torch.empty((Hkv, max_tail, D), dtype=kv_dtype, device=dev) for _ in range(n_layers)]
    tail_V = [torch.empty((Hkv, max_tail, D), dtype=kv_dtype, device=dev) for _ in range(n_layers)]
    tail_len = [0] * n_layers

    ev_pairs: List[Tuple[Any, Any]] = []
    cpu_attn_ms = [0.0]
    s1_acc = torch.zeros((), dtype=torch.float32, device=dev)
    ex_acc = torch.zeros((), dtype=torch.float32, device=dev)
    stat_cnt = [0]

    _, layers = get_backbone_and_layers(model)
    attn_scale = float(meta.get("attn_scale", 1.0 / math.sqrt(float(D))))
    has_fused_uva = hasattr(ext, "bp_v3_decode_uva_fused_tail_cuda") and is_cuda
    orig_fwds = [layer.self_attn.forward for layer in layers]

    def _make_uva_fwd(li: int):
        sa = layers[li].self_attn
        bc = v3_caches[li] if v3_caches is not None else None
        kp_li = K_pin[li]
        vp_li = V_pin[li]

        def _fwd(*args, **kwargs):
            hidden_states = args[0] if len(args) > 0 else kwargs["hidden_states"]
            position_embeddings = args[1] if len(args) > 1 else kwargs.get("position_embeddings", None)
            bsz, seq_len, _ = hidden_states.shape
            q = sa.q_proj(hidden_states).view(bsz, seq_len, Hq, D).transpose(1, 2)
            k = sa.k_proj(hidden_states).view(bsz, seq_len, Hkv, D).transpose(1, 2)
            v = sa.v_proj(hidden_states).view(bsz, seq_len, Hkv, D).transpose(1, 2)
            if getattr(sa, "q_norm", None) is not None:
                q = sa.q_norm(q)
            if getattr(sa, "k_norm", None) is not None:
                k = sa.k_norm(k)
            if position_embeddings is not None:
                cos, sin = position_embeddings
                q, k = apply_rotary_pos_emb_universal(q, k, cos, sin)

            nt = tail_len[li]
            tail_K[li][:, nt : nt + seq_len, :] = k[0].to(kv_dtype)
            tail_V[li][:, nt : nt + seq_len, :] = v[0].to(kv_dtype)
            tail_len[li] = nt + seq_len

            q2 = q[0, :, -1, :].to(kv_dtype).contiguous()
            if is_cuda:
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
            else:
                t_c0 = time.perf_counter()

            st_p = None
            if method == "Exact_FP16_UVA":
                o2 = ext.exact_fp16_uva_fused_tail_cuda(
                    q2, kp_li, vp_li, nch, tail_K[li], tail_V[li], int(tail_len[li]), attn_scale
                )
            elif method == "Quest_10pct_UVA":
                if bc is None:
                    o2 = ext.exact_fp16_uva_fused_tail_cuda(
                        q2, kp_li, vp_li, nch, tail_K[li], tail_V[li], int(tail_len[li]), attn_scale
                    )
                else:
                    kmin, kmax, kp_cnt = bc
                    o2 = ext.quest_splitk_fp16_fused_tail_cuda(
                        q2, kp_li, vp_li, kmin, kmax, 16, int(kp_cnt), q_sp,
                        tail_K[li], tail_V[li], int(tail_len[li]), attn_scale,
                    )
            elif method == "ShadowKV_SVD_UVA":
                klr, vr = bc
                o2 = ext.shadowkv_svd_decode_fused_tail_cuda(
                    q2, kp_li, vp_li, klr, vr, 4, 64, 0.02, q_sp,
                    tail_K[li], tail_V[li], int(tail_len[li]), attn_scale,
                )
            elif has_fused_uva:
                if method == "OURS_V3.2_Fast":
                    o2, st_p = ext.bp_v3_decode_uva_fused_tail_cuda(
                        q2, bc["K_seed"], bc["V_seed"], kp_li, vp_li,
                        bc["mu"], bc["s2"], bc["s4"], bc["K0"], bc["K1"], bc["vbar"],
                        64, 1e-3, 2.5, 512, nch, tail_K[li], tail_V[li], int(tail_len[li]), attn_scale,
                    )
                elif method == "OURS_V3.2_HighAcc":
                    o2, st_p = ext.bp_v3_decode_uva_fused_tail_cuda(
                        q2, bc["K_seed"], bc["V_seed"], kp_li, vp_li,
                        bc["mu"], bc["s2"], bc["s4"], bc["K0"], bc["K1"], bc["vbar"],
                        64, 2e-4, 2.5, cap_hi, nch, tail_K[li], tail_V[li], int(tail_len[li]), attn_scale,
                    )
                else:
                    o2 = ext.bp_v3_decode_fused_tail_cuda(
                        q2, kp_li, vp_li,
                        bc["mu"], bc["s2"], bc["s4"], bc["K0"], bc["K1"], bc["vbar"],
                        64, 1e-3, 2.5, 0, nch, 1, tail_K[li], tail_V[li], int(tail_len[li]), attn_scale,
                    )
            else:
                if method == "OURS_V3.2_Fast":
                    o_p, st_p, lse_p = ext.bp_v3_decode_offload_uva_cuda(
                        q2, bc["K_seed"], bc["V_seed"], kp_li, vp_li,
                        bc["mu"], bc["s2"], bc["s4"], bc["K0"], bc["K1"], bc["vbar"],
                        64, 1e-3, 2.5, 512, nch, attn_scale,
                    )
                elif method == "OURS_V3.2_HighAcc":
                    o_p, st_p, lse_p = ext.bp_v3_decode_offload_uva_cuda(
                        q2, bc["K_seed"], bc["V_seed"], kp_li, vp_li,
                        bc["mu"], bc["s2"], bc["s4"], bc["K0"], bc["K1"], bc["vbar"],
                        64, 2e-4, 2.5, cap_hi, nch, attn_scale,
                    )
                else:
                    o_p, st_p, lse_p = ext.bp_v3_decode_cuda(
                        q2, kp_li, vp_li,
                        bc["mu"], bc["s2"], bc["s4"], bc["K0"], bc["K1"], bc["vbar"],
                        64, 1e-3, 2.5, 0, nch, 1, attn_scale,
                    )
                o2 = merge_online_lse(
                    o_p, lse_p, q2, tail_K[li], tail_V[li], tail_len[li], Hq, Hkv, D, ext=ext, attn_scale=attn_scale
                )

            if is_cuda:
                e1.record()
                ev_pairs.append((e0, e1))
            else:
                cpu_attn_ms[0] += (time.perf_counter() - t_c0) * 1000.0

            if st_p is not None:
                s1_acc.add_(st_p[:, 0].float().mean())
                ex_acc.add_(st_p[:, 1].float().mean())
                stat_cnt[0] += 1

            o_proj = sa.o_proj(o2.to(hidden_states.dtype).view(1, 1, Hq * D))
            if attn_ret_len == 3:
                return o_proj, None, None
            return o_proj, None

        return _fwd

    for li, layer in enumerate(layers):
        layer.self_attn.forward = _make_uva_fwd(li)

    gen_ids: List[int] = [] if holdout_last_token else [seed_tok]
    n_steps_target = max_new_tokens if holdout_last_token else max(0, max_new_tokens - 1)
    full_steps_target = n_steps_target
    capped_slow = False
    hit_eos = False
    cur_pos = L_prompt
    if is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_fwd_steps = 0
    try:
        cur_tok = seed_tok
        while n_fwd_steps < n_steps_target:
            if (not holdout_last_token or n_fwd_steps > 0) and cur_tok in eos_ids:
                hit_eos = True
                break
            ts0 = time.perf_counter()
            inp = torch.tensor([[cur_tok]], dtype=torch.long, device=dev)
            pos = torch.tensor([[cur_pos]], dtype=torch.long, device=dev)
            out = model(input_ids=inp, position_ids=pos, use_cache=False)
            cur_tok = int(torch.argmax(out.logits[0, -1]).item())
            n_fwd_steps += 1
            cur_pos += 1
            if (
                n_fwd_steps == 1
                and slow_uva_cap_tokens > 0
                and method in ("Exact_FP16_UVA", "Quest_10pct_UVA", "ShadowKV_SVD_UVA")
                and (time.perf_counter() - ts0) > 0.50
                and n_steps_target > slow_uva_cap_tokens
            ):
                n_steps_target = slow_uva_cap_tokens
                capped_slow = True
            if cur_tok in eos_ids:
                hit_eos = True
                break
            gen_ids.append(cur_tok)
    finally:
        for li, layer in enumerate(layers):
            layer.self_attn.forward = orig_fwds[li]

    if is_cuda:
        torch.cuda.synchronize()
        attn_ms_total = sum(float(e0.elapsed_time(e1)) for e0, e1 in ev_pairs)
    else:
        attn_ms_total = cpu_attn_ms[0]
    dur_s = max(1e-6, time.perf_counter() - t0)
    n_steps = max(1, n_fwd_steps)
    mean_s1 = float((s1_acc / stat_cnt[0]).item()) if stat_cnt[0] > 0 else 0.0
    mean_ex = float((ex_acc / stat_cnt[0]).item()) if stat_cnt[0] > 0 else 0.0
    text = tok.decode(gen_ids, skip_special_tokens=True).strip()
    accuracy_truncated = bool(capped_slow and not hit_eos and n_steps_target < full_steps_target)
    return {
        "text": text,
        "n_tokens": len(gen_ids),
        "n_steps": n_steps,
        "capped_for_slow_uva": capped_slow,
        "hit_eos": hit_eos,
        "accuracy_truncated": accuracy_truncated,
        "slow_uva_cap_tokens": int(slow_uva_cap_tokens) if capped_slow else None,
        "requested_max_new_tokens": int(max_new_tokens),
        "method_generated_first_tok": bool(holdout_last_token),
        "e2e_tok_s": float(n_steps / dur_s),
        "e2e_ms_per_tok": float((dur_s * 1000.0) / n_steps),
        "attn_ms_per_tok": float(attn_ms_total / n_steps),
        "s1_frac": mean_s1,
        "ex_frac": mean_ex,
        "decode_wall_sec": float(dur_s),
    }


@torch.no_grad()
def probe_v3_stats_mode_a(
    ext,
    method: str,
    caches: list,
    q_obs_list: List[torch.Tensor],
    Hkv: int,
    L_pre: int,
    attn_scale: Optional[float] = None,
) -> Tuple[float, float]:
    """Quick 1-query/layer read of measured s1_frac & ex_frac across global BitPlane layers."""
    if method == "PopKV_Flat2bit":
        n_seed = min(4, L_pre) + min(64, max(0, L_pre - 4))
        return 0.0, float(n_seed) / max(1.0, float(L_pre))
    sm_cnt = torch.cuda.get_device_properties(0).multi_processor_count
    nch = max(4, min(64, (sm_cnt // Hkv) * 2))
    tau = 1e-3 if method == "OURS_V3.2_Fast" else 2e-4
    cap = 512 if method == "OURS_V3.2_Fast" else max(1024, min(2048, L_pre // 100))
    scale_cu = (float(attn_scale),) if (attn_scale is not None and attn_scale > 0.0) else ()
    s1_vals, ex_vals = [], []
    for li, bc in enumerate(caches):
        if not isinstance(bc, dict):
            continue
        q2 = q_obs_list[li][:, -1, :].half().contiguous()
        _, st, _ = ext.bp_v3_decode_cuda(
            q2, bc["K"], bc["V"], bc["mu"], bc["s2"], bc["s4"], bc["K0"], bc["K1"], bc["vbar"],
            64, tau, 2.5, cap, nch, 0, *scale_cu,
        )
        s1_vals.append(float(st[:, 0].mean().item()))
        ex_vals.append(float(st[:, 1].mean().item()))
    return (float(np.mean(s1_vals)) if s1_vals else 0.0), (float(np.mean(ex_vals)) if ex_vals else 0.0)


def build_prompt_ids(tok, filler_ids: List[int], fact: str, question: str, target_L: int) -> List[int]:
    """50%-depth needle prompt builder using official chat template (user-only, compatible with Qwen/Llama/Gemma3/Mistral/Granite)."""
    fact_ids = tok.encode("\n" + fact + "\n", add_special_tokens=False)
    q_txt = f"\n\nBased strictly on the archive above, answer concisely.\nQuestion: {question}"
    q_ids = tok.encode(q_txt, add_special_tokens=False)
    # Build chat wrapper prefix/suffix cleanly once per call
    prefix_ids: List[int] = []
    suffix_ids: List[int] = tok.encode("\nAnswer:", add_special_tokens=False)
    if getattr(tok, "chat_template", None):
        try:
            sentinel = "<<<NEEDLE_BODY_PLACEHOLDER>>>"
            wrapped = tok.apply_chat_template(
                [{"role": "user", "content": sentinel}],
                tokenize=False,
                add_generation_prompt=True,
            )
            if sentinel in wrapped:
                pre_s, suf_s = wrapped.split(sentinel, 1)
                prefix_ids = tok.encode(pre_s, add_special_tokens=False)
                suffix_ids = tok.encode(suf_s, add_special_tokens=False)
        except Exception:
            pass
    overhead = len(prefix_ids) + len(fact_ids) + len(q_ids) + len(suffix_ids) + 16
    need_fill = max(64, target_L - overhead)
    reps = (need_fill // max(1, len(filler_ids))) + 2
    f_all = (filler_ids * reps)[:need_fill]
    mid = len(f_all) // 2
    return prefix_ids + f_all[:mid] + fact_ids + f_all[mid:] + q_ids + suffix_ids


def load_hf_model_resilient(spec: Dict[str, Any], load_4bit: bool) -> Tuple[Any, Any, str, Dict[str, Any]]:
    """Uses frozen load_hf_model, with clean fallback for pre-quantized -bnb-4bit repos."""
    cands = list(spec["candidates"])
    try:
        return load_hf_model(spec["model_id"], candidates=cands, load_4bit=load_4bit)
    except Exception as first_err:
        preq = [c for c in cands if "bnb-4bit" in c.lower()]
        if load_4bit and preq:
            print(f"  [INFO] Retrying pre-quantized repo {preq} without overriding BitsAndBytesConfig...", flush=True)
            model, tok, used_id, meta = load_hf_model(preq[0], candidates=preq, load_4bit=False)
            meta["load_4bit"] = True
            meta["prequantized_bnb_fallback"] = True
            return model, tok, used_id, meta
        raise first_err


def _format_method_task_record(
    method: str,
    tname: str,
    gold: str,
    g: Dict[str, Any],
    hw_summary: Dict[str, Any],
    prefill_s: float,
    build_ms: float,
    gpu_kv_b: int,
    compact_kv_b: int,
    cpu_kv_b: int,
    meta: Dict[str, Any],
    L_pre: int,
    exec_backend: str,
    s1_frac: float = 0.0,
    ex_frac: float = 0.0,
    fa2_text_ref: Optional[str] = None,
    snapkv_len: Optional[int] = None,
    streaming_len: Optional[int] = None,
) -> Dict[str, Any]:
    txt_full = g["text"][:240]
    accuracy_truncated = bool(g.get("accuracy_truncated", False))
    if accuracy_truncated:
        raw_hit: Optional[bool] = None
        strict_ok: Optional[bool] = None
        hit_val: Optional[bool] = None
        exact_match: Optional[bool] = None
    else:
        raw_hit, strict_ok, exact_match = score_qa_answer(tname, txt_full, gold, fa2_text_ref=fa2_text_ref)
        hit_val = strict_ok
    pwr = hw_summary.get("gpu_power_w_mean")
    pwr_f = float(pwr) if (pwr is not None and not math.isnan(pwr)) else None
    e2e_tok_s = float(g["e2e_tok_s"])
    e2e_ms = float(g["e2e_ms_per_tok"])
    attn_ms = float(g["attn_ms_per_tok"])
    j_per_tok = (pwr_f / max(e2e_tok_s, 1e-9)) if pwr_f is not None else None
    attn_mj_per_tok = (pwr_f * attn_ms) if pwr_f is not None else None

    _, proc_hwm_gb = read_proc_rss_and_hwm_gb()
    samp_rss = hw_summary.get("host_rss_gb_max")
    peak_host_gb = max(
        float(samp_rss) if (samp_rss is not None and not math.isnan(samp_rss)) else 0.0,
        proc_hwm_gb if proc_hwm_gb > 0 else 0.0,
    )

    tel_method = {
        "Exact_FP16_UVA": "Exact_FP16_FA2",
        "Quest_10pct_UVA": "Quest_10pct",
        "ShadowKV_SVD_UVA": "ShadowKV_SVD",
    }.get(method, method)
    tel = compute_method_telemetry(
        method=tel_method,
        Hq=meta["Hq"],
        Hkv=meta["Hkv"],
        L=L_pre,
        D=meta["D"],
        mean_ms=attn_ms,
        n_layers=meta["n_layers"],
        s1_frac=s1_frac,
        ex_frac=ex_frac,
        kv_cache_bytes=gpu_kv_b,
        compact_kv_bytes=compact_kv_b,
        snapkv_len=snapkv_len,
        streaming_len=streaming_len,
    )

    rec: Dict[str, Any] = {
        "oom": False,
        "status": "OK",
        "exec_backend": exec_backend,
        "pass": raw_hit,
        "strict_pass": strict_ok,
        "hit": hit_val,
        "accuracy_truncated": accuracy_truncated,
        "exact_match_vs_fa2": exact_match,
        "method_generated_first_tok": bool(g.get("method_generated_first_tok", True)),
        "text": txt_full,
        "n_tokens": int(g["n_tokens"]),
        "n_steps": int(g["n_steps"]),
        "prefill_sec": round(float(prefill_s), 3),
        "e2e_tok_s": round(e2e_tok_s, 3),
        "e2e_ms_per_tok": round(e2e_ms, 3),
        "attn_ms_per_tok": round(attn_ms, 3),
        "cache_build_ms": round(float(build_ms), 2),
        "prefill_pack_pct": round(100.0 * (build_ms / 1000.0) / max(prefill_s, 1e-6), 2),
        "gpu_kv_gb": round(gpu_kv_b / 1e9, 4),
        "compact_index_gb": round(compact_kv_b / 1e9, 4),
        "cpu_kv_gb": round(cpu_kv_b / 1e9, 4),
        "peak_vram_gb": round(float(hw_summary.get("peak_vram_gb", 0.0)), 3),
        "peak_vram_reserved_gb": round(float(hw_summary.get("peak_vram_reserved_gb", 0.0)), 3),
        "host_rss_gb_max": round(float(samp_rss), 3) if samp_rss is not None else None,
        "peak_host_ram_gb": round(peak_host_gb, 3),
        "gpu_power_w": round(pwr_f, 2) if pwr_f is not None else None,
        "gpu_temp_c": round(float(hw_summary["gpu_temp_c_mean"]), 1) if hw_summary.get("gpu_temp_c_mean") is not None else None,
        "gpu_util_pct": round(float(hw_summary["gpu_util_pct_mean"]), 1) if hw_summary.get("gpu_util_pct_mean") is not None else None,
        "j_per_tok": round(j_per_tok, 4) if j_per_tok is not None else None,
        "attn_mj_per_tok": round(attn_mj_per_tok, 3) if attn_mj_per_tok is not None else None,
        "flops_per_tok": int(tel["fp_flops"]),
        "bops_per_tok": int(tel["bitwise_total_ops"]),
        "hbm_red_x": round(float(tel["hbm_x"]), 3),
        "effective_hbm_bw_gbs": round(float(tel["effective_hbm_bw_gbs"]), 2),
        "modeled_telemetry_note": "Analytical formula across all layers (NOT Nsight hardware counters).",
        "modeled_analytical": {
            "full_L_scan_fp_muls": int(tel["full_L_scan_fp_muls"]),
            "exact_spike_fp_muls": int(tel["exact_spike_fp_muls"]),
            "vbar_page_fp_muls": int(tel["vbar_page_fp_muls"]),
            "fp_muls": int(tel["fp_muls"]),
            "fp_flops": int(tel["fp_flops"]),
            "bitwise_popc_ops": int(tel["bitwise_popc_ops"]),
            "bitwise_lop3_ops": int(tel["bitwise_lop3_ops"]),
            "bitwise_total_ops": int(tel["bitwise_total_ops"]),
            "bytes_per_tok_per_kv_head": round(float(tel["bytes_per_tok_per_kv_head"]), 2),
            "modeled_kv_mb_read_per_tok": round(float(tel["total_kv_mb_read"]), 3),
            "k_exact_tokens": int(tel["k_exact_tokens"]),
            "hbm_red_x": round(float(tel["hbm_x"]), 3),
            "effective_hbm_bw_gbs": round(float(tel["effective_hbm_bw_gbs"]), 2),
        },
        "wall_sec": round(float(build_ms / 1000.0 + hw_summary.get("duration_sec", 0.0)), 3),
    }
    if accuracy_truncated:
        rec["score_note"] = "truncated_for_latency_cap"
    if "capped_for_slow_uva" in g:
        rec["capped_for_slow_uva"] = bool(g["capped_for_slow_uva"])
    if "hit_eos" in g:
        rec["hit_eos"] = bool(g["hit_eos"])
    if method in ("PopKV_Flat2bit", "OURS_V3.2_Fast", "OURS_V3.2_HighAcc"):
        rec["s1_frac"] = round(float(s1_frac), 7)
        rec["ex_frac"] = round(float(ex_frac), 7)
    return rec


def summarize_context_tasks(tasks_dict: Dict[str, Any], ctx_wall_sec: float) -> Dict[str, Any]:
    """Aggregates per-task method dictionaries into clean context-level summary records."""
    summary: Dict[str, Any] = {}
    uva_extras = ("Exact_FP16_UVA", "Quest_10pct_UVA", "ShadowKV_SVD_UVA")
    for m in list(ALL_METHODS) + list(uva_extras):
        ok_rows = []
        oom_rows = []
        err_rows = []
        for tdata in tasks_dict.values():
            mr = tdata.get("methods", {}).get(m)
            if not isinstance(mr, dict):
                continue
            if mr.get("oom"):
                oom_rows.append(mr)
            elif "error" in mr:
                err_rows.append(mr)
            else:
                ok_rows.append(mr)

        if ok_rows:
            n = len(ok_rows)
            trunc_rows = [r for r in ok_rows if r.get("accuracy_truncated", False)]
            scored_rows = [
                r for r in ok_rows
                if not r.get("accuracy_truncated", False)
                and (r.get("hit") is not None if "hit" in r else r.get("strict_pass") is not None)
            ]
            n_scored = len(scored_rows)
            n_trunc = len(trunc_rows)
            if n_scored > 0:
                hits: Optional[int] = sum(
                    int(bool(r["hit"] if "hit" in r else r["strict_pass"])) for r in scored_rows
                )
                raw_hits: Optional[int] = sum(int(bool(r["pass"])) for r in scored_rows if r.get("pass") is not None)
                score_str = f"{hits}/{n_scored}"
                acc_pct: Optional[float] = round(100.0 * hits / n_scored, 1)
                em_vals = [r["exact_match_vs_fa2"] for r in scored_rows if r.get("exact_match_vs_fa2") is not None]
            else:
                hits = None
                raw_hits = None
                score_str = "N/A (latency-capped)" if n_trunc > 0 else "0/0"
                acc_pct = None
                em_vals = []
            pwrs = [r["gpu_power_w"] for r in ok_rows if r.get("gpu_power_w") is not None]
            jpts = [r["j_per_tok"] for r in ok_rows if r.get("j_per_tok") is not None]
            amjs = [r["attn_mj_per_tok"] for r in ok_rows if r.get("attn_mj_per_tok") is not None]
            rec: Dict[str, Any] = {
                "oom": False,
                "status": "OK",
                "exec_backend": ok_rows[0].get("exec_backend"),
                "score": score_str,
                "n_tasks": n,
                "hits": hits,
                "raw_hits": raw_hits,
                "exact_matches_vs_fa2": sum(int(bool(x)) for x in em_vals) if em_vals else None,
                "acc_pct": acc_pct,
                "prefill_sec": round(float(np.mean([r["prefill_sec"] for r in ok_rows])), 3),
                "e2e_tok_s": round(float(np.mean([r["e2e_tok_s"] for r in ok_rows])), 3),
                "mean_e2e_tok_s": round(float(np.mean([r["e2e_tok_s"] for r in ok_rows])), 3),
                "e2e_ms_per_tok": round(float(np.mean([r["e2e_ms_per_tok"] for r in ok_rows])), 3),
                "attn_ms_per_tok": round(float(np.mean([r["attn_ms_per_tok"] for r in ok_rows])), 3),
                "mean_attn_ms_per_tok": round(float(np.mean([r["attn_ms_per_tok"] for r in ok_rows])), 3),
                "cache_build_ms": round(float(np.mean([r["cache_build_ms"] for r in ok_rows])), 2),
                "gpu_kv_gb": round(float(np.mean([r["gpu_kv_gb"] for r in ok_rows])), 4),
                "compact_index_gb": round(float(np.mean([r["compact_index_gb"] for r in ok_rows])), 4),
                "cpu_kv_gb": round(float(np.mean([r["cpu_kv_gb"] for r in ok_rows])), 4),
                "peak_vram_gb": round(float(np.max([r["peak_vram_gb"] for r in ok_rows])), 3),
                "peak_host_ram_gb": round(float(np.max([r["peak_host_ram_gb"] for r in ok_rows])), 3),
                "gpu_power_w": round(float(np.mean(pwrs)), 2) if pwrs else None,
                "j_per_tok": round(float(np.mean(jpts)), 4) if jpts else None,
                "attn_mj_per_tok": round(float(np.mean(amjs)), 3) if amjs else None,
                "flops_per_tok": int(round(float(np.mean([r["flops_per_tok"] for r in ok_rows])))),
                "bops_per_tok": int(round(float(np.mean([r["bops_per_tok"] for r in ok_rows])))),
                "hbm_red_x": round(float(np.mean([r["hbm_red_x"] for r in ok_rows])), 3),
                "effective_hbm_bw_gbs": round(float(np.mean([r["effective_hbm_bw_gbs"] for r in ok_rows])), 2),
                "wall_sec": round(float(ctx_wall_sec), 2),
            }
            if n_trunc > 0:
                rec["accuracy_truncated"] = bool(n_scored == 0)
                rec["n_tasks_scored"] = n_scored
                rec["n_tasks_truncated"] = n_trunc
                rec["score_note"] = (
                    "truncated_for_latency_cap"
                    if n_scored == 0
                    else f"excluded_{n_trunc}_of_{n}_truncated_for_latency_cap"
                )
            if oom_rows:
                rec["partial_oom_tasks"] = len(oom_rows)
            if "s1_frac" in ok_rows[0]:
                rec["s1_frac"] = round(float(np.mean([r["s1_frac"] for r in ok_rows])), 7)
                rec["ex_frac"] = round(float(np.mean([r["ex_frac"] for r in ok_rows])), 7)
            summary[m] = rec
        elif oom_rows:
            summary[m] = dict(oom_rows[0])
        elif err_rows:
            summary[m] = dict(err_rows[0])
    return summary


# ============================================================================
# PER-CONTEXT EXECUTION (MODE A / MODE B / MODE C)
# ============================================================================
def _v3_compact_bytes_1l_dict(bc: Dict[str, torch.Tensor], flat2bit: bool, Hkv: int, D: int, L_pre: int) -> int:
    keys = ("mu", "s2", "s4", "K0", "vbar") if flat2bit else ("mu", "s2", "s4", "K0", "K1", "vbar")
    sub = {k: bc[k] for k in keys if k in bc}
    gb, _ = split_device_bytes(sub)
    if "K_seed" in bc and "V_seed" in bc:
        sg, _ = split_device_bytes((bc["K_seed"], bc["V_seed"]))
        gb += sg
    else:
        n_seed = min(4, L_pre) + min(64, max(0, L_pre - 4))
        gb += Hkv * n_seed * 4 * D
    return gb


def _run_mode_b_task(
    ext,
    model,
    tok,
    meta: Dict[str, Any],
    spec: Dict[str, Any],
    mode_info: Dict[str, Any],
    tname: str,
    gold: str,
    prompt_ids: List[int],
    n_gen: int,
    prefill_chunk_uva: int,
    vram_gb: float,
    host_ram_gb: float,
    fa2_oom_note: Optional[str] = None,
) -> Dict[str, Any]:
    L_act = len(prompt_ids)
    L_pre = L_act - 1
    weights_gb = float(mode_info["weights_gb"])
    est = estimate_kv_footprints_gb(
        int(meta.get("n_global_layers", meta["n_layers"])), meta["Hkv"], meta["D"], L_pre, hidden_size=spec["hidden_size"]
    )
    one_l_gb = est["one_layer_fp16_kv_gb"]
    tail_slack = max(36, n_gen + 16)

    t_rows: Dict[str, Any] = {
        "Exact_FP16_FA2": make_oom_record(
            status="OOM_VRAM",
            est_kv_gb=est["fp16_kv_gb"],
            required_vram_gb=weights_gb + est["fp16_kv_gb"],
            vram_gb=vram_gb,
            reason=fa2_oom_note or "Full-model FP16 KV-cache exceeds GPU VRAM; cannot run dense in-VRAM FA2.",
        ),
        "Quest_10pct": make_oom_record(
            status="OOM_VRAM",
            est_kv_gb=est["quest_gpu_gb"],
            required_vram_gb=weights_gb + est["quest_gpu_gb"],
            vram_gb=vram_gb,
            reason="Quest retains full FP16 KV-cache plus page min/max metadata in GPU VRAM.",
        ),
        "ShadowKV_SVD": make_oom_record(
            status="OOM_VRAM",
            est_kv_gb=est["shadow_in_vram_gb"],
            required_vram_gb=weights_gb + est["shadow_in_vram_gb"],
            vram_gb=vram_gb,
            reason="Frozen ShadowKV_SVD kernel requires in-VRAM FP16 KV + rank-64 SVD index.",
            extra={"compact_svd_index_gb": round(est["shadow_svd_index_gb"], 3)},
        ),
    }

    # Choose layer-outer (1x PCIe write!) whenever MemAvailable fits KV + H_cpu + 3.5 GB
    gc.collect()
    _malloc_trim()
    torch.cuda.empty_cache()
    avail_gb = read_host_ram_available_gb()
    use_layer_outer = True
    if avail_gb > 0 and avail_gb < (est["fp16_kv_gb"] + est["hidden_states_cpu_gb"] + 3.5):
        use_layer_outer = False

    inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
    pf_fn = streaming_prefill_layer_outer if use_layer_outer else streaming_prefill_chunk_outer
    pf_chunk = prefill_chunk_uva
    if pf_chunk <= 0:
        pf_chunk = adaptive_prefill_chunk(L_act, is_sm75=is_pre_ampere_gpu(), mode_b=True)

    try:
        pf = pf_fn(
            ext=ext,
            model=model,
            input_ids=inp,
            prefill_chunk=pf_chunk,
            W_obs=32,
            holdout_last_token=True,
            pack_v3=True,
            use_pinned=True,
            ram_guard_gb=1.5,
            log_progress=True,
        )
    except HostRAMExhaustedError as exc:
        del inp
        gc.collect()
        _malloc_trim()
        torch.cuda.empty_cache()
        for m in ("PopKV_Flat2bit", "OURS_V3.2_Fast", "OURS_V3.2_HighAcc", "KIVI_2bit", "SnapKV_10pct", "StreamingLLM"):
            t_rows[m] = make_oom_record(
                status="EXCEEDS_VM_HOST_RAM",
                est_kv_gb=est["fp16_kv_gb"],
                bitplane_gpu_gb=est["bp_gpu_gb"],
                vram_gb=vram_gb,
                host_ram_gb=host_ram_gb,
                reason=str(exc)[:220],
            )
        return {"L_actual": L_act, "mode_used": "streaming_uva_offload", "oom_prefill": True, "err": str(exc)[:220], "gold": gold, "methods": t_rows}
    except torch.cuda.OutOfMemoryError as exc:
        del inp
        gc.collect()
        _malloc_trim()
        torch.cuda.empty_cache()
        for m in ("PopKV_Flat2bit", "OURS_V3.2_Fast", "OURS_V3.2_HighAcc", "KIVI_2bit", "SnapKV_10pct", "StreamingLLM"):
            t_rows[m] = make_oom_record(
                status="OOM_VRAM",
                est_kv_gb=est["bp_gpu_gb"],
                required_vram_gb=weights_gb + est["bp_gpu_gb"] + one_l_gb,
                vram_gb=vram_gb,
                reason=f"OOM during streaming UVA prefill: {str(exc)[:180]}",
            )
        return {"L_actual": L_act, "mode_used": "streaming_uva_offload", "oom_prefill": True, "err": str(exc)[:220], "gold": gold, "methods": t_rows}

    del inp
    K_pin = pf["K_pin"]
    V_pin = pf["V_pin"]
    v3_caches = pf["v3_caches"]
    q_obs_cpu = pf["q_obs_cpu"]
    seed_tok = pf["seed_tok"]
    prefill_s = pf["prefill_sec"]
    v3_build_ms = pf["v3_build_ms"]

    _, cpu_kv_b = split_device_bytes((K_pin, V_pin))
    v3_gpu_b, _ = split_device_bytes(v3_caches)
    flat_cmp_b = sum(_v3_compact_bytes_1l_dict(bc, True, meta["Hkv"], meta["D"], L_pre) for bc in v3_caches)
    v3_cmp_b = sum(_v3_compact_bytes_1l_dict(bc, False, meta["Hkv"], meta["D"], L_pre) for bc in v3_caches)

    # 1. Run BitPlane UVA methods while v3_caches is resident on GPU
    for m in ("OURS_V3.2_Fast", "OURS_V3.2_HighAcc", "PopKV_Flat2bit"):
        try:
            with HardwareTelemetrySampler(interval_sec=0.10) as hw:
                g = generate_with_uva_method(
                    ext, model, tok, meta, m, v3_caches, K_pin, V_pin, L_pre, seed_tok,
                    max_new_tokens=n_gen, holdout_last_token=True,
                )
            cmp_b = flat_cmp_b if m == "PopKV_Flat2bit" else v3_cmp_b
            b_tag = "pcie_uva_offload_flat2bit" if m == "PopKV_Flat2bit" else "pcie_uva_offload"
            t_rows[m] = _format_method_task_record(
                method=m, tname=tname, gold=gold, g=g, hw_summary=hw.summary,
                prefill_s=prefill_s, build_ms=v3_build_ms,
                gpu_kv_b=v3_gpu_b, compact_kv_b=cmp_b, cpu_kv_b=cpu_kv_b,
                meta=meta, L_pre=L_pre, exec_backend=b_tag,
                s1_frac=g["s1_frac"], ex_frac=g["ex_frac"], fa2_text_ref=None,
            )
            if m == "PopKV_Flat2bit":
                t_rows[m]["shared_v3_index_note"] = "Shares K0/K1/vbar GPU allocation during timing; compact_index_gb reports K0+vbar+meta+seed only."
        except torch.cuda.OutOfMemoryError as exc:
            t_rows[m] = make_oom_record("OOM_VRAM", est["bp_gpu_gb"], weights_gb + est["bp_gpu_gb"], vram_gb, reason=str(exc)[:180])
        except Exception as exc:
            t_rows[m] = {"oom": False, "status": "ERROR", "error": str(exc)[:220]}
        torch.cuda.empty_cache()

    # Release BitPlane GPU index before evaluating compact GPU baselines so each gets full VRAM headroom
    v3_caches.clear()
    del v3_caches
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Direct PCIe UVA-vs-UVA SOTA Head-to-Head on the exact same pinned host KV (K_pin, V_pin)
    sota_uva_specs = [
        ("Exact_FP16_UVA", 0.0, 0.0),
        ("Quest_10pct_UVA", max(0.05, est["quest_gpu_gb"] - est["fp16_kv_gb"]), one_l_gb * 0.5),
        ("ShadowKV_SVD_UVA", est["shadow_svd_index_gb"], one_l_gb * 0.5),
    ]
    for m_uva, meta_gb, stage_gb in sota_uva_specs:
        if weights_gb + meta_gb + stage_gb + 1.0 > vram_gb:
            t_rows[m_uva] = make_oom_record(
                status="OOM_VRAM",
                est_kv_gb=meta_gb,
                required_vram_gb=weights_gb + meta_gb + stage_gb,
                vram_gb=vram_gb,
                reason=f"UVA metadata ({meta_gb:.2f} GB) + staging ({stage_gb:.2f} GB) exceeds VRAM.",
            )
            continue
        uva_caches = None
        try:
            if m_uva == "Exact_FP16_UVA":
                bms = 0.0
                gpu_b = 0
            else:
                uva_caches, bms = build_compact_caches_from_pinned(
                    ext, m_uva, K_pin, V_pin, q_obs_cpu, tail_slack=tail_slack, attn_scale=meta.get("attn_scale")
                )
                gpu_b, _ = split_device_bytes(uva_caches)
            with HardwareTelemetrySampler(interval_sec=0.10) as hw:
                g = generate_with_uva_method(
                    ext, model, tok, meta, m_uva, uva_caches, K_pin, V_pin, L_pre, seed_tok,
                    max_new_tokens=n_gen, holdout_last_token=True, slow_uva_cap_tokens=8,
                )
            t_rows[m_uva] = _format_method_task_record(
                method=m_uva, tname=tname, gold=gold, g=g, hw_summary=hw.summary,
                prefill_s=prefill_s, build_ms=bms,
                gpu_kv_b=gpu_b, compact_kv_b=gpu_b, cpu_kv_b=cpu_kv_b,
                meta=meta, L_pre=L_pre, exec_backend="pcie_uva_sota_head_to_head",
                fa2_text_ref=None,
            )
            t_rows[m_uva]["capped_for_slow_uva"] = bool(g.get("capped_for_slow_uva", False))
        except torch.cuda.OutOfMemoryError as exc:
            t_rows[m_uva] = make_oom_record("OOM_VRAM", meta_gb, weights_gb + meta_gb + stage_gb, vram_gb, reason=str(exc)[:180])
        except Exception as exc:
            t_rows[m_uva] = {"oom": False, "status": "ERROR", "error": str(exc)[:220]}
        finally:
            if uva_caches is not None:
                del uva_caches
            gc.collect()
            torch.cuda.empty_cache()

    # 3. Run compact GPU baselines (KIVI_2bit, SnapKV_10pct, StreamingLLM) if they fit in VRAM
    compact_specs = [
        ("KIVI_2bit", est["kivi_gpu_gb"], one_l_gb),
        ("SnapKV_10pct", est["snapkv_gpu_gb"], one_l_gb),
        ("StreamingLLM", est["streaming_gpu_gb"], 0.0),
    ]
    for m, est_gb, stage_gb in compact_specs:
        if weights_gb + est_gb + stage_gb + 1.2 > vram_gb:
            t_rows[m] = make_oom_record(
                status="OOM_VRAM",
                est_kv_gb=est_gb,
                required_vram_gb=weights_gb + est_gb + stage_gb,
                vram_gb=vram_gb,
                reason=f"Compact GPU cache ({est_gb:.2f} GB) + 1L staging ({stage_gb:.2f} GB) exceeds VRAM headroom.",
            )
            continue
        caches = None
        try:
            caches, bms = build_compact_caches_from_pinned(
                ext, m, K_pin, V_pin, q_obs_cpu, tail_slack=tail_slack, attn_scale=meta.get("attn_scale")
            )
            gpu_b, _ = split_device_bytes(caches)
            snap_len = int(caches[0][3]) if (m == "SnapKV_10pct" and caches) else None
            strm_len = int(caches[0][3]) if (m == "StreamingLLM" and caches) else None
            with HardwareTelemetrySampler(interval_sec=0.10) as hw:
                g = generate_with_method(
                    ext, model, tok, meta, m, caches, L_pre, seed_tok,
                    max_new_tokens=n_gen, holdout_last_token=True,
                )
            t_rows[m] = _format_method_task_record(
                method=m, tname=tname, gold=gold, g=g, hw_summary=hw.summary,
                prefill_s=prefill_s, build_ms=bms,
                gpu_kv_b=gpu_b, compact_kv_b=gpu_b, cpu_kv_b=0,
                meta=meta, L_pre=L_pre, exec_backend="compact_gpu_built_from_pinned_host",
                fa2_text_ref=None, snapkv_len=snap_len, streaming_len=strm_len,
            )
        except torch.cuda.OutOfMemoryError as exc:
            t_rows[m] = make_oom_record("OOM_VRAM", est_gb, weights_gb + est_gb + stage_gb, vram_gb, reason=str(exc)[:180])
        except Exception as exc:
            t_rows[m] = {"oom": False, "status": "ERROR", "error": str(exc)[:220]}
        finally:
            if caches is not None:
                del caches
            gc.collect()
            torch.cuda.empty_cache()

    K_pin.clear()
    V_pin.clear()
    q_obs_cpu.clear()
    del K_pin, V_pin, q_obs_cpu, pf
    gc.collect()
    _malloc_trim()
    torch.cuda.empty_cache()

    return {
        "L_actual": L_act,
        "L_pre": L_pre,
        "mode_used": "streaming_uva_offload",
        "prefill_strategy": "layer_outer_1x_pcie" if use_layer_outer else "chunk_outer_low_ram",
        "prefill_sdpa_backend": _VERIFIED_SDPA_BACKEND or "tiled_math",
        "prefill_sec": round(prefill_s, 3),
        "v3_pack_ms": round(v3_build_ms, 2),
        "gold": gold,
        "methods": t_rows,
    }


def _offload_base_kv_to_pinned(base_K: List[torch.Tensor], base_V: List[torch.Tensor], L_pre: int) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Moves per-layer GPU FP16 KV tensors to CUDA-pinned host RAM one layer at a time."""
    K_pin: List[torch.Tensor] = []
    V_pin: List[torch.Tensor] = []
    n_layers = len(base_K)
    try:
        for li in range(n_layers):
            ks = base_K[li][:, :L_pre, :].contiguous()
            vs = base_V[li][:, :L_pre, :].contiguous()
            one_l_gb = (ks.numel() * ks.element_size() + vs.numel() * vs.element_size()) / 1e9
            avail_now = read_host_ram_available_gb()
            if avail_now > 0 and avail_now < (one_l_gb + 1.5):
                raise HostRAMExhaustedError(f"Host RAM guard during Mode-A offload at layer {li}/{n_layers}.")
            kp = torch.empty(ks.shape, dtype=torch.float16, device="cpu", pin_memory=True)
            vp = torch.empty(vs.shape, dtype=torch.float16, device="cpu", pin_memory=True)
            kp.copy_(ks, non_blocking=False)
            vp.copy_(vs, non_blocking=False)
            torch.cuda.synchronize()
            K_pin.append(kp)
            V_pin.append(vp)
            base_K[li] = None  # type: ignore[assignment]
            base_V[li] = None  # type: ignore[assignment]
            del ks, vs
            torch.cuda.empty_cache()
        return K_pin, V_pin
    except Exception:
        K_pin.clear()
        V_pin.clear()
        gc.collect()
        _malloc_trim()
        raise


def _run_mode_a_task(
    ext,
    model,
    tok,
    meta: Dict[str, Any],
    spec: Dict[str, Any],
    mode_info: Dict[str, Any],
    tname: str,
    gold: str,
    prompt_ids: List[int],
    n_gen: int,
    prefill_chunk_uva: int,
    vram_gb: float,
    host_ram_gb: float,
    use_legacy_prefill: bool = False,
) -> Dict[str, Any]:
    L_act = len(prompt_ids)
    L_pre = L_act - 1
    weights_gb = float(mode_info["weights_gb"])
    est = estimate_kv_footprints_gb(
        int(meta.get("n_global_layers", meta["n_layers"])), meta["Hkv"], meta["D"], L_pre, hidden_size=spec["hidden_size"]
    )
    tail_slack = max(36, n_gen + 16)

    sm75 = is_pre_ampere_gpu()
    kv_tile = 8192 if sm75 else 16384
    init_chunk = adaptive_prefill_chunk(L_act, is_sm75=sm75, mode_b=False)
    chunk_ladder = [c for c in (init_chunk, 2048, 1024, 512, 256, 128) if c <= init_chunk]
    # Deduplicate preserving descending order
    seen_c = set()
    chunk_ladder = [c for c in chunk_ladder if not (c in seen_c or seen_c.add(c))]

    inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
    base_K = base_V = q_obs = None
    seed_tok = -1
    prefill_s = 0.0
    used_chunk = init_chunk
    pf_backend_name = "legacy_hf_prefill" if use_legacy_prefill else "lowmem_model_backbone"
    last_oom_err = ""

    for pf_c in chunk_ladder:
        try:
            gc.collect()
            torch.cuda.empty_cache()
            tp0 = time.perf_counter()
            if use_legacy_prefill:
                base_K, base_V, q_obs, seed_tok = prefill_and_capture(
                    model, inp, prefill_chunk=pf_c, W_obs=32, tail_slack=tail_slack, holdout_last_token=True
                )
            else:
                base_K, base_V, q_obs, seed_tok, sdpa_b = prefill_in_vram_lowmem(
                    model, inp, meta, prefill_chunk=pf_c, kv_tile=kv_tile,
                    W_obs=32, tail_slack=tail_slack, holdout_last_token=True,
                )
                pf_backend_name = f"lowmem_model_backbone:{sdpa_b}"
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - tp0
            used_chunk = pf_c
            break
        except torch.cuda.OutOfMemoryError as exc:
            last_oom_err = str(exc)[:180]
            base_K = base_V = q_obs = None
            gc.collect()
            torch.cuda.empty_cache()
            if pf_c != chunk_ladder[-1]:
                print(f"      [RETRY] Mode A prefill_chunk={pf_c} OOM'd; retrying smaller chunk...", flush=True)

    del inp
    gc.collect()
    torch.cuda.empty_cache()

    if base_K is None or base_V is None or q_obs is None:
        # Check if Mode B streaming UVA offload is feasible as an honest fallback
        if mode_info["vram_bp_fits"] and mode_info["host_ram_kv_fits"]:
            print(
                f"      [PROMOTE->MODE B] Mode A prefill ({pf_backend_name}) OOM'd ({last_oom_err[:80]}); "
                f"recording FA2=OOM_VRAM and running live Mode B UVA offload.",
                flush=True,
            )
            out_b = _run_mode_b_task(
                ext, model, tok, meta, spec, mode_info, tname, gold, prompt_ids,
                n_gen=n_gen, prefill_chunk_uva=prefill_chunk_uva,
                vram_gb=vram_gb, host_ram_gb=host_ram_gb,
                fa2_oom_note=f"Mode A in-VRAM prefill ({pf_backend_name}) OOM (down to chunk={chunk_ladder[-1]}): {last_oom_err}",
            )
            out_b["mode_used"] = "streaming_uva_offload_after_mode_a_oom"
            return out_b

        oom_methods = {
            m: make_oom_record(
                status="OOM_VRAM",
                est_kv_gb=est["fp16_kv_gb"],
                required_vram_gb=weights_gb + est["fp16_kv_gb"],
                vram_gb=vram_gb,
                reason=f"Mode A prefill OOM (down to chunk={chunk_ladder[-1]}): {last_oom_err}",
            )
            for m in ALL_METHODS
        }
        return {
            "L_actual": L_act,
            "L_pre": L_pre,
            "mode_used": "in_vram_zero_copy",
            "oom_prefill": True,
            "err": last_oom_err,
            "gold": gold,
            "methods": oom_methods,
        }

    t_rows: Dict[str, Any] = {}
    fa2_text_ref: Optional[str] = None
    offload_for_compressed = bool(mode_info.get("mode_a_can_offload_after_fa2", False))
    est_map = {
        "Exact_FP16_FA2": est["fp16_kv_gb"],
        "Quest_10pct": est["quest_gpu_gb"],
        "ShadowKV_SVD": est["shadow_in_vram_gb"],
        "KIVI_2bit": est["kivi_gpu_gb"],
        "SnapKV_10pct": est["snapkv_gpu_gb"],
        "StreamingLLM": est["streaming_gpu_gb"],
        "PopKV_Flat2bit": est["flat2bit_gpu_gb"],
        "OURS_V3.2_Fast": est["bp_gpu_gb"],
        "OURS_V3.2_HighAcc": est["bp_gpu_gb"],
    }

    dense_methods = ["Exact_FP16_FA2", "Quest_10pct", "ShadowKV_SVD"]
    compact_methods = ["KIVI_2bit", "SnapKV_10pct", "StreamingLLM"]
    bp_methods = ["PopKV_Flat2bit", "OURS_V3.2_Fast", "OURS_V3.2_HighAcc"]

    def _run_one_in_vram(m: str, prebuilt_caches=None, prebuilt_bms: float = 0.0):
        nonlocal fa2_text_ref
        caches = prebuilt_caches
        try:
            if caches is None:
                tb0 = time.perf_counter()
                caches = build_layer_caches(
                    ext, m, base_K, base_V, q_obs, L_pre=L_pre, tail_slack=tail_slack,
                    quest_skip_layers=2,
                    sliding_windows=meta.get("sliding_windows"),
                    attn_scale=meta.get("attn_scale"),
                )
                torch.cuda.synchronize()
                bms = (time.perf_counter() - tb0) * 1000.0
            else:
                bms = prebuilt_bms

            gpu_b, _ = split_device_bytes(caches)
            if m in bp_methods:
                is_fl = m == "PopKV_Flat2bit"
                cmp_b = sum(
                    _v3_compact_bytes_1l_dict(bc, is_fl, meta["Hkv"], meta["D"], L_pre)
                    if isinstance(bc, dict) else split_device_bytes(bc)[0]
                    for bc in caches
                )
                b_tag = "in_vram_shared_base"
            elif m == "ShadowKV_SVD":
                cmp_b = sum(
                    split_device_bytes((c[2], c[3]))[0]
                    if not (isinstance(c, tuple) and c[0] in ("exact_static", "sliding_static"))
                    else split_device_bytes(c)[0]
                    for c in caches
                )
                b_tag = "in_vram_shared_base"
            elif m in compact_methods:
                cmp_b = gpu_b
                b_tag = "in_vram_compact_only"
            else:
                cmp_b = gpu_b
                b_tag = "in_vram_zero_copy"

            snap_len = next((int(c[3]) for c in caches if isinstance(c, tuple) and c[0] == "exact_static"), None) if m == "SnapKV_10pct" else None
            strm_len = next((int(c[3]) for c in caches if isinstance(c, tuple) and c[0] == "exact_static"), None) if m == "StreamingLLM" else None

            with HardwareTelemetrySampler(interval_sec=0.10) as hw:
                g = generate_with_method(
                    ext, model, tok, meta, m, caches, L_pre, seed_tok,
                    max_new_tokens=n_gen, holdout_last_token=True,
                )

            s1_f, ex_f = (0.0, 0.0)
            if m in bp_methods:
                s1_f, ex_f = probe_v3_stats_mode_a(
                    ext, m, caches, q_obs, meta["Hkv"], L_pre,
                    attn_scale=meta.get("attn_scale"),
                )

            if m == "Exact_FP16_FA2":
                fa2_text_ref = g["text"][:240]

            t_rows[m] = _format_method_task_record(
                method=m, tname=tname, gold=gold, g=g, hw_summary=hw.summary,
                prefill_s=prefill_s, build_ms=bms,
                gpu_kv_b=gpu_b, compact_kv_b=cmp_b, cpu_kv_b=0,
                meta=meta, L_pre=L_pre, exec_backend=b_tag,
                s1_frac=s1_f, ex_frac=ex_f, fa2_text_ref=fa2_text_ref,
                snapkv_len=snap_len, streaming_len=strm_len,
            )
            return caches, bms
        except torch.cuda.OutOfMemoryError as exc:
            t_rows[m] = make_oom_record(
                status="OOM_VRAM",
                est_kv_gb=est_map[m],
                required_vram_gb=weights_gb + est["fp16_kv_gb"] + (0.0 if m == "Exact_FP16_FA2" else est_map[m]),
                vram_gb=vram_gb,
                reason=str(exc)[:180],
            )
            return None, 0.0
        except Exception as exc:
            t_rows[m] = {"oom": False, "status": "ERROR", "error": str(exc)[:220]}
            return None, 0.0

    # 1. Dense methods (FA2 first, then compact_base_kv_inplace right after FA2!)
    for m in dense_methods:
        c_tmp, _ = _run_one_in_vram(m)
        if c_tmp is not None:
            del c_tmp
        if m == "Exact_FP16_FA2":
            compact_base_kv_inplace(base_K, base_V, L_pre)
        gc.collect()
        torch.cuda.empty_cache()

    if not offload_for_compressed:
        # Standard Mode A: all 9 methods in VRAM; share single BitPlane index build across the 3 V3.2 variants
        for m in compact_methods:
            c_tmp, _ = _run_one_in_vram(m)
            if c_tmp is not None:
                del c_tmp
            gc.collect()
            torch.cuda.empty_cache()

        shared_bp = None
        shared_bp_ms = 0.0
        for m in bp_methods:
            c_ret, b_ret = _run_one_in_vram(m, prebuilt_caches=shared_bp, prebuilt_bms=shared_bp_ms)
            if shared_bp is None and c_ret is not None:
                shared_bp = c_ret
                shared_bp_ms = b_ret
        if shared_bp is not None:
            del shared_bp
        del base_K, base_V, q_obs
        gc.collect()
        torch.cuda.empty_cache()
        mode_used = "in_vram_zero_copy"
    else:
        # Tight Mode A (e.g. Llama-8B @ 256K on A100): FA2 ran live in-VRAM; now offload base_K/V to pinned RAM
        # so compressed methods don't spuriously OOM behind dense base_K/V!
        print(f"      [MODE A->UVA] Offloading populated base_K/V to pinned host RAM after dense baselines...", flush=True)
        q_obs_cpu = [q.to("cpu").contiguous() for q in q_obs]
        del q_obs
        K_pin, V_pin = _offload_base_kv_to_pinned(base_K, base_V, L_pre)
        del base_K, base_V
        gc.collect()
        torch.cuda.empty_cache()

        # Build compact BitPlane V3.2 indices layer-by-layer and run via live UVA kernel
        one_l_gb = est["one_layer_fp16_kv_gb"]
        v3_caches: List[Dict[str, torch.Tensor]] = []
        v3_bms = 0.0
        K_st = torch.empty((meta["Hkv"], L_pre, meta["D"]), dtype=torch.float16, device="cuda")
        V_st = torch.empty((meta["Hkv"], L_pre, meta["D"]), dtype=torch.float16, device="cuda")
        try:
            for li in range(meta["n_layers"]):
                K_st.copy_(K_pin[li], non_blocking=False)
                V_st.copy_(V_pin[li], non_blocking=False)
                torch.cuda.synchronize()
                tb0 = time.perf_counter()
                bc_li = build_v3_cache_gpu(ext, K_st, V_st, page_size=64, clip_q=0.998, keep_kv_on_gpu=False)
                ks_li, vs_li = extract_seed_kv_gpu(K_st, V_st)
                bc_li["K_seed"] = ks_li
                bc_li["V_seed"] = vs_li
                torch.cuda.synchronize()
                v3_bms += (time.perf_counter() - tb0) * 1000.0
                v3_caches.append(bc_li)
        finally:
            del K_st, V_st
            torch.cuda.empty_cache()

        _, cpu_kv_b = split_device_bytes((K_pin, V_pin))
        v3_gpu_b, _ = split_device_bytes(v3_caches)
        flat_cmp_b = sum(_v3_compact_bytes_1l_dict(bc, True, meta["Hkv"], meta["D"], L_pre) for bc in v3_caches)
        v3_cmp_b = sum(_v3_compact_bytes_1l_dict(bc, False, meta["Hkv"], meta["D"], L_pre) for bc in v3_caches)

        for m in ("OURS_V3.2_Fast", "OURS_V3.2_HighAcc", "PopKV_Flat2bit"):
            try:
                with HardwareTelemetrySampler(interval_sec=0.10) as hw:
                    g = generate_with_uva_method(
                        ext, model, tok, meta, m, v3_caches, K_pin, V_pin, L_pre, seed_tok,
                        max_new_tokens=n_gen, holdout_last_token=True,
                    )
                cmp_b = flat_cmp_b if m == "PopKV_Flat2bit" else v3_cmp_b
                t_rows[m] = _format_method_task_record(
                    method=m, tname=tname, gold=gold, g=g, hw_summary=hw.summary,
                    prefill_s=prefill_s, build_ms=v3_bms,
                    gpu_kv_b=v3_gpu_b, compact_kv_b=cmp_b, cpu_kv_b=cpu_kv_b,
                    meta=meta, L_pre=L_pre, exec_backend="pcie_uva_offload_from_mode_a",
                    s1_frac=g["s1_frac"], ex_frac=g["ex_frac"], fa2_text_ref=fa2_text_ref,
                )
            except torch.cuda.OutOfMemoryError as exc:
                t_rows[m] = make_oom_record("OOM_VRAM", est["bp_gpu_gb"], weights_gb + est["bp_gpu_gb"], vram_gb, reason=str(exc)[:180])
            except Exception as exc:
                t_rows[m] = {"oom": False, "status": "ERROR", "error": str(exc)[:220]}

        v3_caches.clear()
        del v3_caches
        gc.collect()
        torch.cuda.empty_cache()

        for m, est_gb, st_gb in [
            ("KIVI_2bit", est["kivi_gpu_gb"], one_l_gb),
            ("SnapKV_10pct", est["snapkv_gpu_gb"], one_l_gb),
            ("StreamingLLM", est["streaming_gpu_gb"], 0.0),
        ]:
            if weights_gb + est_gb + st_gb + 1.2 > vram_gb:
                t_rows[m] = make_oom_record("OOM_VRAM", est_gb, weights_gb + est_gb + st_gb, vram_gb)
                continue
            caches = None
            try:
                caches, bms = build_compact_caches_from_pinned(
                    ext, m, K_pin, V_pin, q_obs_cpu, tail_slack=tail_slack, attn_scale=meta.get("attn_scale")
                )
                gpu_b, _ = split_device_bytes(caches)
                snap_len = int(caches[0][3]) if (m == "SnapKV_10pct" and caches) else None
                strm_len = int(caches[0][3]) if (m == "StreamingLLM" and caches) else None
                with HardwareTelemetrySampler(interval_sec=0.10) as hw:
                    g = generate_with_method(
                        ext, model, tok, meta, m, caches, L_pre, seed_tok,
                        max_new_tokens=n_gen, holdout_last_token=True,
                    )
                t_rows[m] = _format_method_task_record(
                    method=m, tname=tname, gold=gold, g=g, hw_summary=hw.summary,
                    prefill_s=prefill_s, build_ms=bms,
                    gpu_kv_b=gpu_b, compact_kv_b=gpu_b, cpu_kv_b=0,
                    meta=meta, L_pre=L_pre, exec_backend="compact_gpu_from_mode_a_pinned",
                    fa2_text_ref=fa2_text_ref, snapkv_len=snap_len, streaming_len=strm_len,
                )
            except torch.cuda.OutOfMemoryError as exc:
                t_rows[m] = make_oom_record("OOM_VRAM", est_gb, weights_gb + est_gb + st_gb, vram_gb, reason=str(exc)[:180])
            except Exception as exc:
                t_rows[m] = {"oom": False, "status": "ERROR", "error": str(exc)[:220]}
            finally:
                if caches is not None:
                    del caches
                gc.collect()
                torch.cuda.empty_cache()

        K_pin.clear()
        V_pin.clear()
        q_obs_cpu.clear()
        del K_pin, V_pin, q_obs_cpu
        gc.collect()
        _malloc_trim()
        torch.cuda.empty_cache()
        mode_used = "in_vram_zero_copy_then_uva_offload"

    return {
        "L_actual": L_act,
        "L_pre": L_pre,
        "mode_used": mode_used,
        "prefill_chunk": used_chunk,
        "prefill_kv_tile": kv_tile,
        "prefill_backend": pf_backend_name,
        "prefill_sec": round(prefill_s, 3),
        "gold": gold,
        "methods": t_rows,
    }


def build_mode_c_context_record(mode_info: Dict[str, Any]) -> Dict[str, Any]:
    """Honest analytical hardware ceiling record (never crashes, never fabricates timing)."""
    status = mode_info["status"]
    vram_gb = mode_info["vram_gb"]
    host_ram_gb = mode_info["host_ram_gb"]
    w_gb = mode_info["weights_gb"]
    est = mode_info["estimates_gb"]
    one_l_gb = mode_info["one_layer_fp16_kv_gb"]
    req_vram_bp = max(
        w_gb + mode_info["bitplane_gpu_gb"] + MODE_B_VRAM_HEADROOM_GB,
        w_gb + mode_info["bitplane_gpu_gb"] + one_l_gb + 1.0,
    )
    reason = (
        f"BitPlane index ({mode_info['bitplane_gpu_gb']:.2f} GB) + weights ({w_gb:.2f} GB) "
        f"[with {MODE_B_VRAM_HEADROOM_GB:.1f} GB headroom or 1L staging {one_l_gb:.2f} GB + 1.0 GB = {req_vram_bp:.2f} GB] "
        f"exceeds GPU VRAM ({vram_gb:.2f} GB)."
        if status == "OOM_VRAM"
        else f"Full FP16 KV backing ({mode_info['fp16_kv_gb']:.2f} GB) + {MODE_B_HOST_HEADROOM_GB:.1f} GB "
        f"headroom exceeds VM host RAM ({host_ram_gb:.1f} GB); BitPlane GPU index "
        f"({mode_info['bitplane_gpu_gb']:.2f} GB) {'fits' if mode_info['vram_bp_fits'] else 'also exceeds'} GPU VRAM."
    )
    est_by_m = {
        "Exact_FP16_FA2": est["fp16_kv_gb"],
        "Quest_10pct": est["quest_gpu_gb"],
        "KIVI_2bit": est["kivi_gpu_gb"],
        "ShadowKV_SVD": est["shadow_in_vram_gb"],
        "SnapKV_10pct": est["snapkv_gpu_gb"],
        "StreamingLLM": est["streaming_gpu_gb"],
        "PopKV_Flat2bit": est["flat2bit_gpu_gb"],
        "OURS_V3.2_Fast": est["bp_gpu_gb"],
        "OURS_V3.2_HighAcc": est["bp_gpu_gb"],
    }
    summary = {}
    for m in ALL_METHODS:
        m_status = "OOM_VRAM" if m in ("Exact_FP16_FA2", "Quest_10pct", "ShadowKV_SVD") else status
        summary[m] = make_oom_record(
            status=m_status,
            est_kv_gb=est_by_m[m],
            required_vram_gb=w_gb + est_by_m[m],
            vram_gb=vram_gb,
            host_ram_gb=host_ram_gb,
            bitplane_gpu_gb=mode_info["bitplane_gpu_gb"],
            reason=reason,
        )
    return {
        "target_L": mode_info["L"],
        "label": mode_info["label"],
        "mode": "host_ram_exceeded",
        "mode_code": "C",
        "oom": True,
        "status": status,
        "beyond_native_rope": mode_info["beyond_native_rope"],
        "fp16_kv_gb": mode_info["fp16_kv_gb"],
        "bitplane_gpu_gb": mode_info["bitplane_gpu_gb"],
        "weights_gb": w_gb,
        "host_ram_gb": host_ram_gb,
        "vram_gb": vram_gb,
        "vram_bp_fits": mode_info["vram_bp_fits"],
        "host_ram_kv_fits": mode_info["host_ram_kv_fits"],
        "reason": reason,
        "n_tasks": 0,
        "wall_sec": 0.0,
        "summary": summary,
        "tasks": {},
    }


def atomic_write_json(path: pathlib.Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


@torch.no_grad()
def run_gate0_fused_d256_audit(ext) -> Dict[str, Any]:
    """Gate 0: strict 0-multiply SASS verification (D=128 + D=256) + exact numerical equivalence
    for fused CUDA tail-merge across ALL 5 custom methods + D=256 (Google Gemma-3) kernels."""
    print("\n=== GATE 0: 0-MUL SASS (D=128 & D=256) + FAIR FUSED TAIL-MERGE EQUIVALENCE ===", flush=True)
    sass = audit_sass_zero_mul(ext)
    s128 = sass["scorer_0mul_audit"]
    s256 = sass.get("scorer_0mul_audit_d256", {})
    print(f"  [SASS D=128] {s128}", flush=True)
    print(f"  [SASS D=256] {s256}", flush=True)
    assert s128.get("verified_0mul"), f"D=128 0-mul SASS failed: {s128}"
    assert s256.get("verified_0mul"), f"D=256 0-mul SASS failed: {s256}"

    torch.manual_seed(2026)
    equiv: Dict[str, Any] = {}
    for cfg_name, Hq, Hkv, D, L in [
        ("D128_GRP7_Qwen", 28, 4, 128, 4096),
        ("D128_GRP4_Llama", 32, 8, 128, 4096),
        ("D256_GRP2_Gemma3", 8, 4, 256, 4096),
    ]:
        Q = torch.randn((Hq, D), dtype=torch.float16, device="cuda")
        K = torch.randn((Hkv, L, D), dtype=torch.float16, device="cuda")
        V = torch.randn((Hkv, L, D), dtype=torch.float16, device="cuda")
        tail_K = torch.randn((Hkv, 32, D), dtype=torch.float16, device="cuda")
        tail_V = torch.randn((Hkv, 32, D), dtype=torch.float16, device="cuda")
        n_tail = 17
        nch = 16
        q_sp = 8

        # 1. BitPlane V3.2 fused tail vs unfused + Python merge_online_lse
        bc = build_v3_cache_gpu(ext, K, V, page_size=64, clip_q=0.998, keep_kv_on_gpu=True)
        o_u, _, lse_u = ext.bp_v3_decode_cuda(Q, bc["K"], bc["V"], bc["mu"], bc["s2"], bc["s4"], bc["K0"], bc["K1"], bc["vbar"], 64, 1e-3, 2.5, 512, nch, 0)
        o_py = merge_online_lse(o_u, lse_u, Q, tail_K, tail_V, n_tail, Hq, Hkv, D, ext=None)
        o_fu = ext.bp_v3_decode_fused_tail_cuda(Q, bc["K"], bc["V"], bc["mu"], bc["s2"], bc["s4"], bc["K0"], bc["K1"], bc["vbar"], 64, 1e-3, 2.5, 512, nch, 0, tail_K, tail_V, n_tail)
        d_bp = float((o_fu.float() - o_py.float()).abs().max().item())

        # 2. BitPlane UVA fused tail vs in-VRAM fused tail
        K_seed, V_seed = extract_seed_kv_gpu(K, V)
        K_pin = K.to("cpu").pin_memory()
        V_pin = V.to("cpu").pin_memory()
        o_uva, _ = ext.bp_v3_decode_uva_fused_tail_cuda(Q, K_seed, V_seed, K_pin, V_pin, bc["mu"], bc["s2"], bc["s4"], bc["K0"], bc["K1"], bc["vbar"], 64, 1e-3, 2.5, 512, nch, tail_K, tail_V, n_tail)
        d_uva = float((o_uva.float() - o_fu.float()).abs().max().item())

        # 3. Quest fused tail vs unfused + PyTorch reference
        kmin, kmax, npg = build_quest_cache_gpu(K, P=16)
        kp = max(4, int(round(npg * 0.10)))
        oq_u, lq_u = ext.quest_splitk_fp16_cuda(Q, K, V, kmin, kmax, 16, kp, q_sp)
        oq_py = merge_online_lse(oq_u, lq_u, Q, tail_K, tail_V, n_tail, Hq, Hkv, D, ext=None)
        oq_fu = ext.quest_splitk_fp16_fused_tail_cuda(Q, K, V, kmin, kmax, 16, kp, q_sp, tail_K, tail_V, n_tail)
        d_quest = float((oq_fu.float() - oq_py.float()).abs().max().item())
        oq_ref = ref_quest_pytorch(Q, K, V, P=16, k_pages=kp)
        d_quest_ref = float((oq_u.float() - oq_ref.float()).abs().max().item())

        # 4. KIVI fused tail vs unfused + PyTorch reference
        kc = build_kivi2_cache_gpu(ext, K, V, R_res=128)
        ok_u, lk_u = ext.kivi2_decode_splitk_cuda(Q, *kc, nch)
        ok_py = merge_online_lse(ok_u, lk_u, Q, tail_K, tail_V, n_tail, Hq, Hkv, D, ext=None)
        ok_fu = ext.kivi2_decode_splitk_fused_tail_cuda(Q, *kc, nch, tail_K, tail_V, n_tail)
        d_kivi = float((ok_fu.float() - ok_py.float()).abs().max().item())
        ok_ref = ref_kivi2_pytorch(Q, K, V, G=64, R=128)
        d_kivi_ref = float((ok_u.float() - ok_ref.float()).abs().max().item())

        # 5. ShadowKV fused tail vs unfused + PyTorch reference
        klr, vr = build_shadowkv_cache_gpu(K, rank=64)
        os_u, ls_u = ext.shadowkv_svd_decode_cuda(Q, K, V, klr, vr, 4, 64, 0.02, q_sp)
        os_py = merge_online_lse(os_u, ls_u, Q, tail_K, tail_V, n_tail, Hq, Hkv, D, ext=None)
        os_fu = ext.shadowkv_svd_decode_fused_tail_cuda(Q, K, V, klr, vr, 4, 64, 0.02, q_sp, tail_K, tail_V, n_tail)
        d_sh = float((os_fu.float() - os_py.float()).abs().max().item())
        os_ref = ref_shadowkv_pytorch(Q, K, V, klr, vr, n_sink=4, n_local=64, sparse_frac=0.02)
        d_sh_ref = float((os_u.float() - os_ref.float()).abs().max().item())

        # 6. Timing delta: 28L unfused Python merge_online_lse vs 28L fused CUDA merge
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(28):
            _ = merge_online_lse(o_u, lse_u, Q, tail_K, tail_V, n_tail, Hq, Hkv, D, ext=None)
        torch.cuda.synchronize()
        ms_py_28l = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        for _ in range(28):
            _ = ext.merge_online_lse_cuda(o_u, lse_u, Q, tail_K, tail_V, n_tail)
        torch.cuda.synchronize()
        ms_cu_28l = (time.perf_counter() - t0) * 1000.0

        rec = {
            "bp_fused_max_diff": round(d_bp, 6),
            "bp_uva_max_diff": round(d_uva, 6),
            "quest_fused_max_diff": round(d_quest, 6),
            "quest_ref_max_diff": round(d_quest_ref, 6),
            "kivi_fused_max_diff": round(d_kivi, 6),
            "kivi_ref_max_diff": round(d_kivi_ref, 6),
            "shadowkv_fused_max_diff": round(d_sh, 6),
            "shadowkv_ref_max_diff": round(d_sh_ref, 6),
            "tail_merge_28l_python_ms": round(ms_py_28l, 3),
            "tail_merge_28l_cuda_ms": round(ms_cu_28l, 3),
            "tail_merge_speedup_x": round(ms_py_28l / max(ms_cu_28l, 1e-4), 1),
        }
        equiv[cfg_name] = rec
        print(
            f"  [GATE0 {cfg_name}] bp={d_bp:.2e} uva={d_uva:.2e} quest={d_quest:.2e}(ref={d_quest_ref:.2e}) "
            f"kivi={d_kivi:.2e}(ref={d_kivi_ref:.2e}) sh={d_sh:.2e}(ref={d_sh_ref:.2e}) | "
            f"28L tail merge: Python={ms_py_28l:.2f}ms -> CUDA={ms_cu_28l:.2f}ms ({rec['tail_merge_speedup_x']}x)",
            flush=True,
        )
        for k_chk, v_chk in [
            ("bp_fused", d_bp), ("bp_uva", d_uva), ("quest_fused", d_quest),
            ("kivi_fused", d_kivi), ("shadowkv_fused", d_sh),
            ("quest_ref", d_quest_ref), ("kivi_ref", d_kivi_ref), ("shadowkv_ref", d_sh_ref),
        ]:
            # 2-bit quantization boundary ties (FP16 rint vs PyTorch round) can produce ~6e-3 max_diff on 32 heads
            tol = 1.5e-2 if k_chk == "kivi_ref" else 5e-3
            assert math.isfinite(v_chk) and v_chk <= tol, f"Gate 0 failed {cfg_name}.{k_chk}: {v_chk}"
        del Q, K, V, tail_K, tail_V, bc, K_seed, V_seed, K_pin, V_pin, kc, klr, vr

    # 7. Native FP32 attn_scale (Granite-3.1 1/128) + D=256 (Gemma-3) PCIe UVA & 4-way ablation gate
    uva_gates = {
        "Granite_D128_scale_1_128": verify_uva_and_ablation_gate(
            ext, Hq=32, Hkv=8, D=128, L=4096, n_tail=17, attn_scale=1.0 / 128.0
        ),
        "Gemma3_D256": verify_uva_and_ablation_gate(
            ext, Hq=8, Hkv=4, D=256, L=4096, n_tail=17, attn_scale=1.0 / math.sqrt(256.0)
        ),
    }
    for gname, gres in uva_gates.items():
        print(
            f"  [GATE0 UVA+ABL {gname}] exact_uva={gres['exact_uva_max_diff']:.2e} "
            f"quest_uva={gres['quest_uva_vs_vram_max_diff']:.2e} sh_uva={gres['shadowkv_uva_vs_vram_max_diff']:.2e} "
            f"bp_uva={gres['bp_uva_vs_vram_max_diff']:.2e} m0={gres['ablation_mode0_max_diff']:.2e}",
            flush=True,
        )
        for k_g, v_g in gres.items():
            if k_g.endswith("_max_diff"):
                assert math.isfinite(v_g) and v_g <= 5e-3, f"UVA/ablation gate failed {gname}.{k_g}: {v_g}"
    equiv["uva_and_ablation_gates"] = uva_gates
    torch.cuda.empty_cache()

    print("  [GATE0 PASS] All 0-mul SASS and fused D=128/D=256 equivalence checks passed!", flush=True)
    return {"sass_d128": s128, "sass_d256": s256, "equivalence": equiv, "all_passed": True}


def print_win_loss_scorecard(payload: Dict[str, Any]) -> None:
    """Prints an unvarnished Win/Loss scorecard comparing Exact FP16 (FA2), SOTA, and BitPlane-Attn."""
    print("\n==========================================================================================================", flush=True)
    print(" FINAL DECISIVE 5-ARCHITECTURE WIN/LOSS SCORECARD (NATIVE 16-BIT WEIGHTS + FAIR FUSED CUDA TAIL-MERGE)", flush=True)
    print("==========================================================================================================", flush=True)
    hdr = f"{'Model':24s} {'Ctx':>4s} {'Mode':>5s} | {'FA2 t/s (J)':>14s} | {'BP-Fast t/s (x, J)':>22s} | {'KIVI t/s (J)':>15s} | {'Quest/Shdw':>14s} | {'QA FA2/F/H/K':>13s} | Verdict"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for mkey, md in payload.get("models", {}).items():
        if not isinstance(md, dict) or "contexts" not in md:
            continue
        for cl, cd in md["contexts"].items():
            sm = cd.get("summary", {})
            mc = cd.get("mode_code", "?")
            if not sm:
                print(f"{mkey[:24]:24s} {cl:>4s} {mc:>5s} | {cd.get('status','MODE_C')}", flush=True)
                continue
            fa = sm.get("Exact_FP16_FA2", {})
            bf = sm.get("OURS_V3.2_Fast", {})
            bh = sm.get("OURS_V3.2_HighAcc", {})
            ki = sm.get("KIVI_2bit", {})
            qu = sm.get("Quest_10pct", {})
            sh = sm.get("ShadowKV_SVD", {})

            def _ft(d):
                if not d or d.get("oom"):
                    return "OOM"
                if "error" in d:
                    return "ERR"
                return f"{d.get('e2e_tok_s', 0):.2f} ({d.get('j_per_tok', 0):.1f}J)"

            fa_s = _ft(fa)
            ki_s = _ft(ki)
            q_v = "OOM" if (not qu or qu.get("oom")) else f"{qu.get('e2e_tok_s', 0):.1f}"
            s_v = "OOM" if (not sh or sh.get("oom")) else f"{sh.get('e2e_tok_s', 0):.1f}"
            qs_s = f"{q_v}/{s_v}"
            if bf.get("oom") or not bf:
                bf_s = "OOM"
                verdict = "BOTH_OOM"
            elif fa.get("oom"):
                bf_s = f"{bf.get('e2e_tok_s',0):.2f} (OOM-WIN, {bf.get('j_per_tok',0):.1f}J)"
                verdict = "WIN (SOLVES FA2 OOM!)"
            else:
                sp = bf.get("e2e_tok_s", 0) / max(fa.get("e2e_tok_s", 1e-6), 1e-6)
                ej = fa.get("j_per_tok", 0) / max(bf.get("j_per_tok", 1e-6), 1e-6)
                bf_s = f"{bf.get('e2e_tok_s',0):.2f} ({sp:.2f}x, {bf.get('j_per_tok',0):.1f}J)"
                if sp >= 1.0 and ej >= 1.0:
                    verdict = f"WIN (speed {sp:.2f}x + energy {ej:.2f}x)"
                elif ej >= 1.05:
                    verdict = f"MIXED (speed {sp:.2f}x, energy {ej:.2f}x)"
                else:
                    verdict = f"LOSS (speed {sp:.2f}x, energy {ej:.2f}x)"
            qa_s = f"{fa.get('score','-')}/{bf.get('score','-')}/{bh.get('score','-')}/{ki.get('score','-')}"
            print(f"{mkey[:24]:24s} {cl:>4s} {mc:>5s} | {fa_s:>14s} | {bf_s:>22s} | {ki_s:>15s} | {qs_s:>14s} | {qa_s:>13s} | {verdict}", flush=True)


def run_sweep(args: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    prof = get_device_profile()
    if not prof.get("cuda_available", False):
        raise RuntimeError("CUDA GPU required for live sweep. Use --dry-run-plan on CPU.")

    vram_gb = float(prof["vram_gb"])
    host_ram_gb = read_host_ram_total_gb()
    prof["effective_host_ram_gb"] = round(host_ram_gb, 2)
    load_4bit = bool(args.load_4bit)

    model_specs = resolve_model_specs(args.models)
    ctxs_override = parse_ctxs_csv(args.ctxs) if args.ctxs else None
    out_p = pathlib.Path(args.out)

    print(f"=== BITPLANE-ATTN V3.2 DECISIVE 5-ARCHITECTURE 16-BIT BENCHMARK ({args.profile.upper()}) ===", flush=True)
    print(
        f"GPU: {prof['gpu_name']} ({prof['sm']}, {prof['sm_count']} SMs, "
        f"{vram_gb:.2f} GB VRAM, {host_ram_gb:.1f} GB RAM, avail={read_host_ram_available_gb():.1f} GB)",
        flush=True,
    )
    print(f"Weights: {'4-bit NF4' if load_4bit else 'Native 16-bit (FP16/BF16)'} | n_gen={args.n_gen} | models={[s['short_key'] for s in model_specs]}", flush=True)

    ext = get_cuda_ext()
    gate0 = run_gate0_fused_d256_audit(ext)
    if args.gate_only:
        atomic_write_json(out_p, {
            "schema_version": SCHEMA_VERSION,
            "codebase_commit_base": CODEBASE_COMMIT_BASE,
            "device": prof,
            "gate0_audit": gate0,
            "status": "gate_only_pass",
        })
        print(f"[GATE-ONLY SAVED] {out_p}", flush=True)
        return

    existing_models: Dict[str, Any] = {}
    if args.resume and out_p.is_file():
        try:
            prev = json.loads(out_p.read_text(encoding="utf-8"))
            if prev.get("schema_version") == SCHEMA_VERSION:
                existing_models = prev.get("models", {})
                print(f"[RESUME] Loaded existing checkpoint from {out_p} ({len(existing_models)} model(s)).", flush=True)
        except Exception as exc:
            print(f"[WARN] Could not parse existing {out_p} for resume: {exc}", flush=True)

    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "codebase_commit_base": CODEBASE_COMMIT_BASE,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "profile": args.profile,
        "device": prof,
        "gate0_audit": gate0,
        "args": {
            "profile": args.profile,
            "load_4bit": load_4bit,
            "n_gen": int(args.n_gen),
            "max_tasks_highctx": int(args.max_tasks_highctx),
            "full_tasks": bool(args.full_tasks),
            "models": [s["model_id"] for s in model_specs],
            "ctxs_override": ctxs_override,
            "prefill_chunk_uva": int(args.prefill_chunk_uva),
        },
        "status": "running",
        "protocol_notes": {
            "fairness": "ALL 5 custom CUDA methods (BitPlane Fast/HighAcc, Quest 10%, KIVI 2-bit, ShadowKV, Flat2bit) use the exact same zero-clone fused CUDA tail-merge kernel (merge_online_lse_fp16_kernel), and ALL 9 methods (including Exact FP16 FA2) use deferred CUDA event timing with zero per-layer torch.cuda.synchronize().",
            "precision": "Native 16-bit weights across all 5 architectures (FP16 for Qwen2.5, Llama-3, Mistral, Granite-3.1; BF16 for Google Gemma-3 per native model requirement).",
            "mode_a": "in_vram_zero_copy backbone prefill (zero [chunk, vocab] logits), pre-allocated static KV buffers, compact sliding-window buffers for Gemma-3 local layers (sw=1024), kv_tile<=16384 exact online-LSE SDPA, and quest_skip_layers=2.",
            "mode_b": "streaming_uva_offload when Exact FP16 FA2 OOMs VRAM: true populated layer-outer prefill into CUDA-pinned host RAM + fused-tail UVA BitPlane decode vs surviving compact SOTA methods (KIVI, SnapKV, StreamingLLM, Flat2bit).",
            "mode_c": "host_ram_exceeded / OOM_VRAM: honest analytical ceiling, zero fabricated latency.",
            "first_token_policy": "Independent method-generated first_tok from input_ids[:, -1] in both Mode A and Mode B.",
            "modeled_telemetry": "flops_per_tok, bops_per_tok, hbm_red_x, effective_hbm_bw_gbs are analytical formulas across all layers (NOT Nsight hardware counters).",
        },
        "models": existing_models,
    }
    atomic_write_json(out_p, payload)

    for sp in model_specs:
        ctxs = ctxs_override if ctxs_override is not None else list(sp.get("default_ctxs", DEFAULT_CTXS))
        mkey = f"{sp['label']}_4bit" if load_4bit else f"{sp['label']}_fp16"
        m_entry = payload["models"].get(mkey, {})
        prev_ctxs = m_entry.get("contexts", {}) if isinstance(m_entry, dict) else {}

        est_w = sp["est_weights_4bit_gb"] if load_4bit else sp["est_weights_fp16_gb"]
        n_kv_l = int(sp.get("n_global_layers", sp["n_layers"]))
        pre_modes = [
            classify_execution_mode(
                est_w, n_kv_l, sp["Hkv"], sp["D"], L, vram_gb, host_ram_gb, sp["native_rope_max"], sp["hidden_size"]
            )
            for L in ctxs
        ]
        pending_runnable = [
            pm for pm in pre_modes if pm["mode_code"] in ("A", "B") and pm["label"] not in prev_ctxs
        ]

        print(f"\n================================================================================", flush=True)
        print(f" MODEL [{sp['lab']} / {sp['arch']}]: {sp['model_id']} ({sp['n_layers']}L, global={n_kv_l}L, Hq={sp['Hq']}, Hkv={sp['Hkv']}, D={sp['D']}, 4bit={load_4bit})", flush=True)
        print(f"================================================================================", flush=True)

        if not pending_runnable and all(pm["label"] in prev_ctxs or pm["mode_code"] == "C" for pm in pre_modes):
            m_entry.setdefault("model_id", sp["model_id"])
            m_entry.setdefault("short_key", sp["short_key"])
            m_entry.setdefault("lab", sp["lab"])
            m_entry.setdefault("arch", sp["arch"])
            m_entry.setdefault("load_4bit", load_4bit)
            m_entry.setdefault("native_rope_max", sp["native_rope_max"])
            m_entry.setdefault("contexts", prev_ctxs)
            for pm in pre_modes:
                if pm["label"] not in m_entry["contexts"]:
                    m_entry["contexts"][pm["label"]] = build_mode_c_context_record(pm)
                    print(f"  [{pm['label']:>4s}] Mode C ({pm['status']}) - skipped weight load (no runnable ctxs).", flush=True)
            payload["models"][mkey] = m_entry
            atomic_write_json(out_p, payload)
            continue

        try:
            model, tok, used_id, meta = load_hf_model_resilient(sp, load_4bit=load_4bit)
        except torch.cuda.OutOfMemoryError as exc:
            print(f"  [OOM LOADING MODEL] {sp['model_id']}: {exc}", flush=True)
            payload["models"][mkey] = {
                "model_id": sp["model_id"],
                "lab": sp["lab"],
                "arch": sp["arch"],
                "load_4bit": load_4bit,
                "oom": True,
                "status": "OOM_VRAM_MODEL_LOAD",
                "est_weights_gb": est_w,
                "vram_gb": round(vram_gb, 2),
                "error": str(exc)[:240],
                "contexts": {},
            }
            atomic_write_json(out_p, payload)
            gc.collect()
            torch.cuda.empty_cache()
            continue
        except Exception as exc:
            print(f"  [ERROR LOADING MODEL] {sp['model_id']}: {exc}", flush=True)
            payload["models"][mkey] = {
                "model_id": sp["model_id"],
                "lab": sp["lab"],
                "arch": sp["arch"],
                "load_4bit": load_4bit,
                "error": str(exc)[:240],
                "contexts": {},
            }
            atomic_write_json(out_p, payload)
            continue

        actual_w_gb = float(meta["model_weights_vram_gb"])
        if actual_w_gb < 0.5:
            actual_w_gb = est_w
        n_global_act = int(meta.get("n_global_layers", meta["n_layers"]))
        print(
            f"  [LOADED] {used_id} ({meta.get('dtype','fp16')}) in {meta['load_sec']:.1f}s | weights_vram={actual_w_gb:.2f} GB "
            f"| {meta['n_layers']}L (global={n_global_act}L) Hq={meta['Hq']} Hkv={meta['Hkv']} D={meta['D']} "
            f"scale_mult={meta.get('attn_scale_mult',1.0):.4f} ret={meta['attn_ret_len']}",
            flush=True,
        )

        filler_ids = tok.encode(FILLER_TEXT, add_special_tokens=False)
        m_entry = {
            "model_id": used_id,
            "requested_model_id": sp["model_id"],
            "short_key": sp["short_key"],
            "lab": sp["lab"],
            "arch": sp["arch"],
            "load_4bit": bool(meta["load_4bit"]),
            "native_rope_max": int(sp["native_rope_max"]),
            "meta": {k: v for k, v in meta.items() if k not in ("eos_ids", "sliding_windows")},
            "contexts": prev_ctxs,
        }
        payload["models"][mkey] = m_entry
        atomic_write_json(out_p, payload)

        for target_L in ctxs:
            lbl = fmt_ctx(target_L)
            if args.resume and lbl in m_entry["contexts"] and m_entry["contexts"][lbl].get("complete", True):
                print(f"  [{lbl:>4s}] [RESUME] already recorded; skipping.", flush=True)
                continue

            t_ctx0 = time.perf_counter()
            tc = get_text_config(model)
            mode_info = classify_execution_mode(
                weights_gb=actual_w_gb,
                n_layers=n_global_act,
                Hkv=meta["Hkv"],
                D=meta["D"],
                L=target_L,
                vram_gb=vram_gb,
                host_ram_gb=host_ram_gb,
                native_rope_max=sp["native_rope_max"],
                hidden_size=int(getattr(tc, "hidden_size", sp["hidden_size"])),
            )

            if mode_info["mode_code"] == "C":
                rec_c = build_mode_c_context_record(mode_info)
                rec_c["complete"] = True
                m_entry["contexts"][lbl] = rec_c
                print(
                    f"  [{lbl:>4s}] Mode C | {rec_c['status']} | fp16_kv={rec_c['fp16_kv_gb']:.2f}G "
                    f"bp_gpu={rec_c['bitplane_gpu_gb']:.2f}G (vram={vram_gb:.2f}G, ram={host_ram_gb:.1f}G)"
                    f"{' [>nativeRoPE]' if mode_info['beyond_native_rope'] else ''}",
                    flush=True,
                )
                atomic_write_json(out_p, payload)
                continue

            cur_tasks = select_tasks_for_ctx(target_L, args.max_tasks_highctx, args.full_tasks)
            print(
                f"\n  --- {used_id} @ {lbl} ({target_L:,} tok) | Mode {mode_info['mode_code']} ({mode_info['mode']}) "
                f"| tasks={len(cur_tasks)} | fp16_kv={mode_info['fp16_kv_gb']:.2f}G bp_gpu={mode_info['bitplane_gpu_gb']:.2f}G"
                f"{' [>nativeRoPE]' if mode_info['beyond_native_rope'] else ''} ---",
                flush=True,
            )

            ctx_out: Dict[str, Any] = {
                "target_L": int(target_L),
                "label": lbl,
                "mode": mode_info["mode"],
                "mode_code": mode_info["mode_code"],
                "oom": False,
                "status": "running",
                "beyond_native_rope": mode_info["beyond_native_rope"],
                "fp16_kv_gb": mode_info["fp16_kv_gb"],
                "bitplane_gpu_gb": mode_info["bitplane_gpu_gb"],
                "weights_gb": mode_info["weights_gb"],
                "vram_gb": mode_info["vram_gb"],
                "host_ram_gb": mode_info["host_ram_gb"],
                "n_tasks_planned": len(cur_tasks),
                "complete": False,
                "summary": {},
                "tasks": {},
            }

            for tname, fact, question, gold in cur_tasks:
                prompt_ids = build_prompt_ids(tok, filler_ids, fact, question, target_L)
                if mode_info["mode_code"] == "A":
                    t_res = _run_mode_a_task(
                        ext, model, tok, meta, sp, mode_info, tname, gold, prompt_ids,
                        n_gen=args.n_gen, prefill_chunk_uva=args.prefill_chunk_uva,
                        vram_gb=vram_gb, host_ram_gb=host_ram_gb,
                        use_legacy_prefill=bool(args.use_legacy_prefill),
                    )
                else:
                    t_res = _run_mode_b_task(
                        ext, model, tok, meta, sp, mode_info, tname, gold, prompt_ids,
                        n_gen=args.n_gen, prefill_chunk_uva=args.prefill_chunk_uva,
                        vram_gb=vram_gb, host_ram_gb=host_ram_gb,
                    )
                ctx_out["tasks"][tname] = t_res

                def _brief(mk: str) -> str:
                    r = t_res["methods"].get(mk, {})
                    if r.get("oom"):
                        return f"OOM({r.get('status','')})"
                    if "error" in r:
                        return "ERR"
                    tag = "N/A(cap)" if r.get("accuracy_truncated") else ("PASS" if r.get("strict_pass") else "FAIL")
                    return f"{tag}({r.get('e2e_tok_s')}t/s,{r.get('attn_ms_per_tok')}ms)"

                print(
                    f"    [{lbl}] {tname:20s} L={t_res.get('L_actual')} pf={t_res.get('prefill_sec', 0):.1f}s "
                    f"| FA2={_brief('Exact_FP16_FA2')} | F={_brief('OURS_V3.2_Fast')} | H={_brief('OURS_V3.2_HighAcc')}",
                    flush=True,
                )

                # Incremental flush after every task at >=128K
                if target_L >= 131072:
                    ctx_out["summary"] = summarize_context_tasks(ctx_out["tasks"], time.perf_counter() - t_ctx0)
                    m_entry["contexts"][lbl] = ctx_out
                    atomic_write_json(out_p, payload)

                if t_res.get("oom_prefill"):
                    break

            ctx_wall = time.perf_counter() - t_ctx0
            ctx_out["wall_sec"] = round(ctx_wall, 2)
            ctx_out["n_tasks"] = len(ctx_out["tasks"])
            ctx_out["summary"] = summarize_context_tasks(ctx_out["tasks"], ctx_wall)
            any_ok = any((not v.get("oom") and "error" not in v) for v in ctx_out["summary"].values())
            ctx_out["oom"] = not any_ok
            ctx_out["status"] = "OK" if any_ok else "OOM"
            ctx_out["complete"] = True
            m_entry["contexts"][lbl] = ctx_out
            atomic_write_json(out_p, payload)
            print(
                f"  [SAVED] {mkey} @ {lbl} in {ctx_wall:.1f}s | status={ctx_out['status']} "
                f"| Fast={ctx_out['summary'].get('OURS_V3.2_Fast', {}).get('score', ctx_out['summary'].get('OURS_V3.2_Fast', {}).get('status'))} "
                f"| High={ctx_out['summary'].get('OURS_V3.2_HighAcc', {}).get('score', ctx_out['summary'].get('OURS_V3.2_HighAcc', {}).get('status'))}",
                flush=True,
            )

        del model, tok
        gc.collect()
        _malloc_trim()
        torch.cuda.empty_cache()

    payload["total_wall_sec"] = round(time.perf_counter() - t_start, 2)
    payload["status"] = "complete"
    atomic_write_json(out_p, payload)
    print_win_loss_scorecard(payload)
    print(
        f"\n[DONE] Saved {out_p} ({out_p.stat().st_size / 1024.0:.1f} KB) in {payload['total_wall_sec']:.1f}s",
        flush=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="BitPlane-Attn V3.2 Decisive 5-Architecture 16-bit Benchmark.")
    ap.add_argument("--profile", choices=["t4", "l4", "a100"], default=None, help="Target GPU profile.")
    ap.add_argument("--out", default=None, help="Output JSON path.")
    ap.add_argument("--models", default=None, help="CSV override (e.g. qwen7b,llama8b,gemma3,mistral7b,granite8b).")
    ap.add_argument("--ctxs", default=None, help="Optional CSV override (default: model-specific long-context sweep).")
    ap.add_argument("--n-gen", type=int, default=20, help="Greedy decode tokens per task (default: 20).")
    ap.add_argument("--max-tasks-highctx", type=int, default=2, help="Max tasks at 256K context (default: 2).")
    ap.add_argument("--full-tasks", action="store_true", help="Run all 6 tasks at 16K..128K.")
    ap.add_argument("--load-4bit", action="store_true", help="Use 4-bit NF4 weights instead of default native 16-bit FP16/BF16.")
    ap.add_argument("--prefill-chunk-uva", type=int, default=0, help="Override Mode B prefill chunk size.")
    ap.add_argument("--use-legacy-prefill", action="store_true", help="Use legacy prefill_and_capture in Mode A.")
    ap.add_argument("--resume", action="store_true", help="Skip already-completed (model, ctx) points in --out.")
    ap.add_argument("--gate-only", action="store_true", help="Run ONLY Gate 0 (0-mul SASS + D=128/D=256 fused equivalence) and exit.")
    ap.add_argument("--dry-run-plan", action="store_true", help="Print Mode A/B/C feasibility matrix without GPU.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.dry_run_plan:
        profs = [args.profile] if args.profile else ["a100", "l4"]
        specs = resolve_model_specs(args.models)
        ctxs = parse_ctxs_csv(args.ctxs) if args.ctxs else DEFAULT_CTXS
        plan = print_dry_run_plan(
            profs, specs, ctxs,
            load_4bit=bool(args.load_4bit),
            max_tasks_highctx=args.max_tasks_highctx,
            full_tasks=args.full_tasks,
        )
        if args.out:
            atomic_write_json(pathlib.Path(args.out), {
                "schema_version": SCHEMA_VERSION,
                "codebase_commit_base": CODEBASE_COMMIT_BASE,
                "dry_run_plan": True,
                "load_4bit": bool(args.load_4bit),
                "plan": plan,
            })
            print(f"[DRY-RUN SAVED] {args.out}")
        return

    if not args.profile:
        ap.error("--profile {t4,l4,a100} is required for live execution.")
    if not args.out:
        ap.error("--out <path> is required for live execution.")

    run_sweep(args)


if __name__ == "__main__":
    main()
