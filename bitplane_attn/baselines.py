"""Modular cache builders, 9-method attention wrappers, PyTorch equivalence references,
and live hardware telemetry sampler (pynvml + psutil).

Supported methods (ALL_METHODS):
  1. Exact_FP16_FA2
  2. Quest_10pct (ICML 2024)
  3. KIVI_2bit (ICML 2024, fixed stride-256 FP16 min/scale parity)
  4. ShadowKV_SVD (ICML 2025, rank=64 + top-2%)
  5. SnapKV_10pct (NeurIPS 2024, true observation-window eviction)
  6. StreamingLLM (ICLR 2024, 4 sinks + 1024 local window)
  7. PopKV_Flat2bit (Ablation: Plane-0 + Vbar only, 0-mul)
  8. OURS_V3.2_Fast (2-bit Plane-0 + selective Plane-1 + exact spike rescue, cap=512, 0-mul)
  9. OURS_V3.2_HighAcc (cap=max(1024, min(2048, L//100)), tau=2e-4, 0-mul)
"""
import math
import os
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ALL_METHODS: List[str] = [
    "Exact_FP16_FA2",
    "Quest_10pct",
    "KIVI_2bit",
    "ShadowKV_SVD",
    "SnapKV_10pct",
    "StreamingLLM",
    "PopKV_Flat2bit",
    "OURS_V3.2_Fast",
    "OURS_V3.2_HighAcc",
]

# Optional NVML / psutil backends for live GPU power, temp, util, and CPU/RSS telemetry
try:
    import pynvml as _pynvml
    _pynvml.nvmlInit()
    _nvml_handle = _pynvml.nvmlDeviceGetHandleByIndex(0)
    _HAS_NVML = True
except Exception:
    _pynvml = None
    _nvml_handle = None
    _HAS_NVML = False

try:
    import psutil as _psutil
    _proc_self = _psutil.Process(os.getpid())
    _psutil.cpu_percent(interval=None)
    _HAS_PSUTIL = True
except Exception:
    _psutil = None
    _proc_self = None
    _HAS_PSUTIL = False


def _read_proc_stat_cpu():
    try:
        with open("/proc/stat", "r", encoding="utf-8") as f:
            parts = f.readline().split()
        vals = [int(x) for x in parts[1:]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        return idle, sum(vals)
    except Exception:
        return None, None


def _read_proc_rss_gb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1e6
    except Exception:
        pass
    return -1.0


def _sample_gpu_once() -> Tuple[float, float, float, float]:
    """Returns (gpu_util_pct, mem_ctrl_util_pct, power_w, temp_c)."""
    if _HAS_NVML and _nvml_handle is not None:
        gpu_u = mem_u = pwr = temp = float("nan")
        try:
            u = _pynvml.nvmlDeviceGetUtilizationRates(_nvml_handle)
            gpu_u, mem_u = float(u.gpu), float(u.memory)
        except Exception:
            pass
        try:
            pwr = float(_pynvml.nvmlDeviceGetPowerUsage(_nvml_handle)) / 1000.0
        except Exception:
            pass
        try:
            temp = float(
                _pynvml.nvmlDeviceGetTemperature(_nvml_handle, _pynvml.NVML_TEMPERATURE_GPU)
            )
        except Exception:
            pass
        return gpu_u, mem_u, pwr, temp
    try:
        out = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,utilization.memory,power.draw,temperature.gpu",
                    "--format=csv,noheader,nounits",
                    "-i",
                    "0",
                ],
                text=True,
                timeout=1.5,
            )
            .strip()
            .splitlines()[0]
        )
        vals = []
        for p in out.split(",")[:4]:
            try:
                vals.append(float(p.strip()))
            except Exception:
                vals.append(float("nan"))
        while len(vals) < 4:
            vals.append(float("nan"))
        return vals[0], vals[1], vals[2], vals[3]
    except Exception:
        return float("nan"), float("nan"), float("nan"), float("nan")


def _safe_stat(arr):
    valid = [x for x in arr if x is not None and not math.isnan(x) and x >= 0.0]
    if not valid:
        return None, None
    return float(np.mean(valid)), float(np.max(valid))


class HardwareTelemetrySampler:
    """Background 100ms sampler for GPU power, temp, utilization, VRAM, and host RSS."""

    def __init__(self, interval_sec: float = 0.10):
        self.interval_sec = interval_sec if _HAS_NVML else max(interval_sec, 0.20)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._samples: Dict[str, List[float]] = {
            "gpu_u": [],
            "mem_u": [],
            "pwr": [],
            "temp": [],
            "cpu_u": [],
            "rss_gb": [],
        }
        self._prev_cpu = None
        self._t0 = 0.0
        self.summary: Dict[str, Any] = {}

    def _take_sample(self):
        gpu_u, mem_u, pwr, temp = _sample_gpu_once()
        if _HAS_PSUTIL:
            try:
                cpu_u = float(_psutil.cpu_percent(interval=None))
            except Exception:
                cpu_u = float("nan")
            try:
                rss_gb = float(_proc_self.memory_info().rss) / 1e9
            except Exception:
                rss_gb = float("nan")
        else:
            idle, total = _read_proc_stat_cpu()
            cpu_u = float("nan")
            if idle is not None and self._prev_cpu is not None:
                di = idle - self._prev_cpu[0]
                dt = total - self._prev_cpu[1]
                if dt > 0:
                    cpu_u = max(0.0, min(100.0, 100.0 * (1.0 - di / float(dt))))
            if idle is not None:
                self._prev_cpu = (idle, total)
            rss_gb = _read_proc_rss_gb()

        self._samples["gpu_u"].append(gpu_u)
        self._samples["mem_u"].append(mem_u)
        self._samples["pwr"].append(pwr)
        self._samples["temp"].append(temp)
        self._samples["cpu_u"].append(cpu_u)
        self._samples["rss_gb"].append(rss_gb)

    def _run(self):
        while not self._stop.wait(self.interval_sec):
            self._take_sample()

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self._stop.clear()
        for k in self._samples:
            self._samples[k].clear()
        if not _HAS_PSUTIL:
            idle, total = _read_proc_stat_cpu()
            if idle is not None:
                self._prev_cpu = (idle, total)
        else:
            try:
                _psutil.cpu_percent(interval=None)
            except Exception:
                pass
        self._t0 = time.perf_counter()
        self._take_sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._take_sample()
        dur = time.perf_counter() - self._t0
        gu_m, gu_x = _safe_stat(self._samples["gpu_u"])
        mu_m, mu_x = _safe_stat(self._samples["mem_u"])
        pw_m, pw_x = _safe_stat(self._samples["pwr"])
        tp_m, tp_x = _safe_stat(self._samples["temp"])
        cu_m, cu_x = _safe_stat(self._samples["cpu_u"])
        rs_m, rs_x = _safe_stat(self._samples["rss_gb"])
        self.summary = {
            "backend": "pynvml" if _HAS_NVML else "nvidia-smi",
            "cpu_backend": "psutil" if _HAS_PSUTIL else "procfs",
            "n_samples": len(self._samples["gpu_u"]),
            "duration_sec": float(dur),
            "gpu_util_pct_mean": gu_m,
            "gpu_util_pct_max": gu_x,
            "gpu_mem_ctrl_util_pct_mean": mu_m,
            "gpu_mem_ctrl_util_pct_max": mu_x,
            "gpu_power_w_mean": pw_m,
            "gpu_power_w_max": pw_x,
            "gpu_temp_c_mean": tp_m,
            "gpu_temp_c_max": tp_x,
            "cpu_util_pct_mean": cu_m,
            "cpu_util_pct_max": cu_x,
            "host_rss_gb_mean": rs_m,
            "host_rss_gb_max": rs_x,
            "peak_vram_gb": float(torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0,
            "peak_vram_reserved_gb": float(torch.cuda.max_memory_reserved() / 1e9) if torch.cuda.is_available() else 0.0,
        }
        return False


def tensor_tree_bytes(obj: Any, seen_ptrs=None) -> int:
    """Exact deduplicated GPU/CPU byte count across nested tensors/lists/tuples/dicts."""
    if seen_ptrs is None:
        seen_ptrs = set()
    total = 0
    if isinstance(obj, torch.Tensor):
        key = (int(obj.data_ptr()), int(obj.numel() * obj.element_size()), str(obj.device))
        if key not in seen_ptrs:
            seen_ptrs.add(key)
            total += int(obj.numel() * obj.element_size())
    elif isinstance(obj, dict):
        for v in obj.values():
            total += tensor_tree_bytes(v, seen_ptrs)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            total += tensor_tree_bytes(v, seen_ptrs)
    return total


def compute_method_telemetry(
    method: str,
    Hq: int,
    Hkv: int,
    L: int,
    D: int,
    mean_ms: float,
    n_layers: int = 1,
    s1_frac: float = 0.0,
    ex_frac: float = 0.0,
    kv_cache_bytes: Optional[int] = None,
    compact_kv_bytes: Optional[int] = None,
    quest_P: int = 16,
    quest_frac: float = 0.10,
    kivi_R: int = 128,
    shadow_rank: int = 64,
    shadow_frac: float = 0.02,
    snapkv_len: Optional[int] = None,
    streaming_len: Optional[int] = None,
) -> Dict[str, Any]:
    """Analytical formula-based telemetry model for KV bytes read, FP_MULs, bitwise POPC+LOP3 ops,
    and modeled effective HBM GB/s (= modeled_bytes / measured_latency_ms; NOT Nsight hardware counters)."""
    exact_kv_bytes_1L = int(Hkv * L * 2 * D * 2)
    exact_kv_bytes = exact_kv_bytes_1L * n_layers

    full_L_scan_fp_muls_1L = 0
    exact_spike_fp_muls_1L = 0
    vbar_page_fp_muls_1L = 0
    other_fp_muls_1L = 0
    bitwise_popc_1L = 0
    bitwise_lop3_1L = 0
    kv_bytes_read_1L = 0
    k_exact_toks = 0

    kv_bpt = 4 * D           # FP16 K + V bytes per token per KV head (512 when D=128)
    k_bpt = 2 * D            # FP16 K (or V) bytes per token per KV head (256 when D=128)
    p2_bpt = max(1, D // 4)  # 2-bit packed bytes per token per KV head (32 when D=128)
    kivi_v_groups = max(1, (D + 63) // 64)
    kivi_v_meta_bpt = kivi_v_groups * 4  # FP16 min + scale per 64-dim V group (8 when D=128)

    if method == "Exact_FP16_FA2":
        kv_bytes_read_1L = exact_kv_bytes_1L
        full_L_scan_fp_muls_1L = Hq * L * D
        other_fp_muls_1L = Hq * L * D
        k_exact_toks = L
    elif method == "Quest_10pct":
        npg = L // quest_P
        kp = max(4, min(npg, int(round(npg * quest_frac)))) if npg > 0 else 0
        L_sel = kp * quest_P + (L - npg * quest_P)
        kv_bytes_read_1L = Hkv * npg * kv_bpt + Hkv * L_sel * kv_bpt
        full_L_scan_fp_muls_1L = 2 * Hq * npg * D
        exact_spike_fp_muls_1L = 2 * Hq * L_sel * D
        k_exact_toks = L_sel
    elif method == "KIVI_2bit":
        L_q = (max(0, L - kivi_R) // 64) * 64
        n_groups = L_q // 64
        L_res = L - L_q
        kv_bytes_read_1L = Hkv * (L_q * p2_bpt + n_groups * D * 4 + L_q * p2_bpt + L_q * kivi_v_meta_bpt + L_res * kv_bpt)
        full_L_scan_fp_muls_1L = Hq * L * D + Hkv * L_q * D
        other_fp_muls_1L = Hq * L * D + Hkv * L_q * D
        k_exact_toks = L_res
    elif method == "ShadowKV_SVD":
        n_sink = min(4, L)
        local_start = max(n_sink, L - 64)
        mid_len = max(0, local_start - n_sink)
        k_sp = max(1, min(mid_len, int(round(L * shadow_frac)))) if mid_len > 0 else 0
        L_sel = n_sink + k_sp + (L - local_start)
        r = min(shadow_rank, D, L)
        kv_bytes_read_1L = Hkv * (r * D * 2 + L * r * 2 + L_sel * kv_bpt)
        full_L_scan_fp_muls_1L = Hq * L * r
        exact_spike_fp_muls_1L = 2 * Hq * L_sel * D
        other_fp_muls_1L = Hq * D * r
        k_exact_toks = L_sel
    elif method == "SnapKV_10pct":
        L_kept = snapkv_len if snapkv_len is not None else max(532, min(L, int(round(L * 0.10))))
        kv_bytes_read_1L = Hkv * L_kept * kv_bpt
        full_L_scan_fp_muls_1L = Hq * L_kept * D
        other_fp_muls_1L = Hq * L_kept * D
        k_exact_toks = L_kept
    elif method == "StreamingLLM":
        L_kept = streaming_len if streaming_len is not None else min(L, 1028)
        kv_bytes_read_1L = Hkv * L_kept * kv_bpt
        full_L_scan_fp_muls_1L = Hq * L_kept * D
        other_fp_muls_1L = Hq * L_kept * D
        k_exact_toks = L_kept
    elif method in ("PopKV_Flat2bit", "OURS_V3.2_Fast", "OURS_V3.2_HighAcc"):
        n_pages = L // 64
        n_seed = min(4, L) + max(0, L - max(min(4, L), max(0, L - 64)))
        if method == "PopKV_Flat2bit":
            s1_f = 0.0
            k_ex = n_seed
        else:
            s1_f = float(s1_frac)
            k_ex = max(n_seed, int(round(float(ex_frac) * L)))
        n_samp = 64 if max(0, L - 64) > 132 else 0
        kv_bytes_read_1L = int(
            Hkv * (L * p2_bpt + n_pages * k_bpt + round(s1_f * L) * p2_bpt + k_ex * kv_bpt + n_samp * k_bpt)
        )
        full_L_scan_fp_muls_1L = 0
        exact_spike_fp_muls_1L = 2 * Hq * k_ex * D
        vbar_page_fp_muls_1L = Hq * n_pages * D
        other_fp_muls_1L = Hq * n_samp * D
        n_words = max(1, (D + 31) // 32)
        ops_per_tok = 5 * 2 * n_words  # 5 query bit-planes x 2 key bit-planes x ceil(D/32) words (40 when D=128)
        bitwise_popc_1L = int(round(ops_per_tok * Hq * L * (1.0 + s1_f)))
        bitwise_lop3_1L = int(round(ops_per_tok * Hq * L * (1.0 + s1_f)))
        k_exact_toks = k_ex
    else:
        raise ValueError(f"Unknown method: {method}")

    total_fp_muls_1L = full_L_scan_fp_muls_1L + exact_spike_fp_muls_1L + vbar_page_fp_muls_1L + other_fp_muls_1L
    total_fp_muls = int(total_fp_muls_1L * n_layers)
    total_fp_flops = int(2 * total_fp_muls)
    total_popc = int(bitwise_popc_1L * n_layers)
    total_lop3 = int(bitwise_lop3_1L * n_layers)
    total_bitwise = total_popc + total_lop3
    total_kv_bytes_read = int(kv_bytes_read_1L * n_layers)

    bytes_per_tok = float(kv_bytes_read_1L) / max(1.0, float(Hkv * L))
    ms_safe = max(float(mean_ms), 1e-6)
    eff_bw_gbs = float(total_kv_bytes_read) / (ms_safe * 1e6)
    eff_gflops = float(total_fp_flops) / (ms_safe * 1e6)
    eff_gbops = float(total_bitwise) / (ms_safe * 1e6)
    hbm_x = float(exact_kv_bytes) / max(1.0, float(total_kv_bytes_read))

    out: Dict[str, Any] = {
        "n_layers": int(n_layers),
        "k_exact_tokens": int(k_exact_toks),
        "full_L_scan_fp_muls": int(full_L_scan_fp_muls_1L * n_layers),
        "exact_spike_fp_muls": int(exact_spike_fp_muls_1L * n_layers),
        "vbar_page_fp_muls": int(vbar_page_fp_muls_1L * n_layers),
        "fp_muls": total_fp_muls,
        "fp_flops": total_fp_flops,
        "bitwise_popc_ops": total_popc,
        "bitwise_lop3_ops": total_lop3,
        "bitwise_total_ops": total_bitwise,
        "effective_gflops": float(eff_gflops),
        "effective_gbops": float(eff_gbops),
        "bytes_per_tok_per_kv_head": float(bytes_per_tok),
        "total_kv_bytes_read": total_kv_bytes_read,
        "total_kv_mb_read": float(total_kv_bytes_read / 1e6),
        "effective_hbm_bw_gbs": float(eff_bw_gbs),
        "hbm_x": float(hbm_x),
        "exact_fp16_kv_vram_gb": float(exact_kv_bytes / 1e9),
    }
    if kv_cache_bytes is not None:
        out["kv_cache_vram_gb"] = float(kv_cache_bytes / 1e9)
        out["kv_compression_ratio"] = float(exact_kv_bytes) / max(1.0, float(kv_cache_bytes))
    if compact_kv_bytes is not None:
        out["compact_gpu_kv_vram_gb"] = float(compact_kv_bytes / 1e9)
        out["compact_kv_compression_ratio"] = float(exact_kv_bytes) / max(1.0, float(compact_kv_bytes))
    return out


# ============================================================================
# CACHE BUILDERS FOR ALL 9 METHODS
# ============================================================================
@torch.no_grad()
def build_v3_cache_gpu(ext, K_fp16, V_fp16, page_size: int = 64, clip_q: float = 0.998, keep_kv_on_gpu: bool = True):
    Hkv, L, D = K_fp16.shape
    step = max(1, L // 16384)
    K_sub = (K_fp16[:, 4::step, :] if L > 16 else K_fp16).float()
    mu = K_sub.mean(dim=1)
    ch_max = torch.empty((Hkv, D), dtype=torch.float32, device=K_fp16.device)
    for h in range(Hkv):
        ch_max[h] = torch.clamp(torch.quantile((K_sub[h] - mu[h]).abs(), clip_q, dim=0), min=1e-6)
    del K_sub
    s2 = (ch_max * 0.5).contiguous()
    s4 = (ch_max * 0.125).contiguous()
    mu = mu.contiguous()
    ch_max = ch_max.contiguous()
    K0_bits, K1_bits, vbar = ext.build_v3_index_cuda(K_fp16, V_fp16, mu, ch_max, s4, page_size)
    out = {"mu": mu, "s2": s2, "s4": s4, "K0": K0_bits, "K1": K1_bits, "vbar": vbar}
    if keep_kv_on_gpu:
        out["K"] = K_fp16.contiguous()
        out["V"] = V_fp16.contiguous()
    return out


@torch.no_grad()
def extract_seed_kv_gpu(K_fp16, V_fp16):
    L = K_fp16.shape[1]
    n_sink = min(4, L)
    ls = max(n_sink, max(0, L - 64))
    return (
        torch.cat([K_fp16[:, :n_sink, :], K_fp16[:, ls:, :]], dim=1).contiguous(),
        torch.cat([V_fp16[:, :n_sink, :], V_fp16[:, ls:, :]], dim=1).contiguous(),
    )


@torch.no_grad()
def build_quest_cache_gpu(K_fp16, P: int = 16):
    Hkv, L, D = K_fp16.shape
    n_pages = L // P
    if n_pages == 0:
        empty = torch.empty((Hkv, 0, D), dtype=torch.float16, device=K_fp16.device)
        return empty, empty, 0
    Kp = K_fp16[:, : n_pages * P, :].view(Hkv, n_pages, P, D)
    return Kp.min(dim=2).values.contiguous(), Kp.max(dim=2).values.contiguous(), n_pages


@torch.no_grad()
def build_shadowkv_cache_gpu(K_fp16, rank: int = 64):
    Hkv, L, D = K_fp16.shape
    r = min(rank, D, L)
    cov = torch.zeros((Hkv, D, D), dtype=torch.float32, device=K_fp16.device)
    chunk = 32768
    for s in range(0, L, chunk):
        e = min(L, s + chunk)
        kc = K_fp16[:, s:e, :].float()
        cov.baddbmm_(kc.transpose(1, 2), kc)
    _, evecs = torch.linalg.eigh(cov)
    V_r = evecs[:, :, -r:].transpose(1, 2).half().contiguous()
    K_lr = torch.empty((Hkv, L, r), dtype=torch.float16, device=K_fp16.device)
    for s in range(0, L, chunk):
        e = min(L, s + chunk)
        K_lr[:, s:e, :] = torch.bmm(K_fp16[:, s:e, :], V_r.transpose(1, 2))
    return K_lr.contiguous(), V_r


@torch.no_grad()
def build_kivi2_cache_gpu(ext, K_fp16, V_fp16, R_res: int = 128):
    return ext.build_kivi2_cache_cuda(K_fp16, V_fp16, R_res)


@torch.no_grad()
def build_streamingllm_cache_gpu(K_fp16, V_fp16, n_sink: int = 4, n_local: int = 1024):
    L = K_fp16.shape[1]
    if L <= n_sink + n_local:
        return K_fp16.contiguous(), V_fp16.contiguous()
    return (
        torch.cat([K_fp16[:, :n_sink, :], K_fp16[:, L - n_local :, :]], dim=1).contiguous(),
        torch.cat([V_fp16[:, :n_sink, :], V_fp16[:, L - n_local :, :]], dim=1).contiguous(),
    )


@torch.no_grad()
def build_snapkv_cache_gpu(
    K_fp16,
    V_fp16,
    q_obs,
    frac: float = 0.10,
    n_sink: int = 4,
    n_local: int = 512,
    pool_k: int = 5,
    attn_scale: Optional[float] = None,
):
    Hkv, L, D = K_fp16.shape
    Hq, W, _ = q_obs.shape
    grp = Hq // Hkv
    total_budget = max(n_sink + n_local + 16, min(L, int(round(L * frac))))
    if L <= total_budget:
        return K_fp16.contiguous(), V_fp16.contiguous()
    mid_end = max(n_sink, L - n_local)
    hh_budget = max(0, min(mid_end - n_sink, total_budget - n_sink - (L - mid_end)))
    inv_sd = float(attn_scale) if (attn_scale is not None and attn_scale > 0.0) else (1.0 / math.sqrt(D))
    q_g = q_obs.view(Hkv, grp, W, D).float()

    chunk = 16384
    m_max = torch.full((Hkv, grp, W), -1e30, dtype=torch.float32, device=K_fp16.device)
    l_sum = torch.zeros((Hkv, grp, W), dtype=torch.float32, device=K_fp16.device)
    obs_start = L - W
    for s in range(0, L, chunk):
        e = min(L, s + chunk)
        kc = K_fp16[:, s:e, :].float()
        sc = torch.einsum("hgwd,hcd->hgwc", q_g, kc) * inv_sd
        if e > obs_start:
            q_pos = torch.arange(obs_start, L, device=K_fp16.device).view(1, 1, W, 1)
            k_pos = torch.arange(s, e, device=K_fp16.device).view(1, 1, 1, e - s)
            sc = sc.masked_fill(k_pos > q_pos, -1e9)
        mc = sc.max(dim=-1).values
        m_new = torch.maximum(m_max, mc)
        l_sum = l_sum * torch.exp(m_max - m_new) + torch.exp(sc - m_new.unsqueeze(-1)).sum(dim=-1)
        m_max = m_new
    lse = m_max + torch.log(l_sum.clamp(min=1e-30))

    mid_len = mid_end - n_sink
    imp = torch.empty((Hkv, mid_len), dtype=torch.float32, device=K_fp16.device)
    for s in range(n_sink, mid_end, chunk):
        e = min(mid_end, s + chunk)
        kc = K_fp16[:, s:e, :].float()
        sc = torch.einsum("hgwd,hcd->hgwc", q_g, kc) * inv_sd
        probs = torch.exp(sc - lse.unsqueeze(-1))
        imp[:, s - n_sink : e - n_sink] = probs.sum(dim=(1, 2))

    if pool_k > 1 and mid_len >= pool_k:
        imp_pool = F.max_pool1d(imp.unsqueeze(1), kernel_size=pool_k, stride=1, padding=pool_k // 2).squeeze(1)
    else:
        imp_pool = imp

    if hh_budget > 0:
        if hh_budget <= 2048:
            hh_rel = torch.topk(imp_pool, hh_budget, dim=-1, sorted=False).indices
        else:
            hh_rel = torch.argsort(imp_pool, dim=-1, descending=True)[:, :hh_budget]
        hh_idx = torch.sort(hh_rel + n_sink, dim=-1).values
    else:
        hh_idx = torch.empty((Hkv, 0), dtype=torch.long, device=K_fp16.device)

    sink_idx = torch.arange(0, n_sink, device=K_fp16.device).unsqueeze(0).expand(Hkv, -1)
    loc_idx = torch.arange(mid_end, L, device=K_fp16.device).unsqueeze(0).expand(Hkv, -1)
    sel_idx = torch.cat([sink_idx, hh_idx, loc_idx], dim=1)
    idx_exp = sel_idx.unsqueeze(-1).expand(-1, -1, D)
    return torch.gather(K_fp16, 1, idx_exp).contiguous(), torch.gather(V_fp16, 1, idx_exp).contiguous()


# ============================================================================
# ONLINE LSE MERGE, ACCURACY METRICS & UNIFIED DISPATCHER
# ============================================================================
@torch.no_grad()
def merge_online_lse(
    o_pre,
    lse_pre,
    q2,
    k_buf,
    v_buf,
    n_tail: int,
    Hq: int,
    Hkv: int,
    D: int,
    ext=None,
    attn_scale: Optional[float] = None,
):
    if n_tail <= 0:
        return o_pre
    if ext is not None and hasattr(ext, "merge_online_lse_cuda") and D in (128, 256) and q2.is_cuda:
        if attn_scale is not None and attn_scale > 0.0:
            return ext.merge_online_lse_cuda(o_pre, lse_pre, q2, k_buf, v_buf, int(n_tail), float(attn_scale))
        return ext.merge_online_lse_cuda(o_pre, lse_pre, q2, k_buf, v_buf, int(n_tail))
    grp = Hq // Hkv
    scale = float(attn_scale) if (attn_scale is not None and attn_scale > 0.0) else (1.0 / math.sqrt(D))
    k_nr = k_buf[:, :n_tail, :].repeat_interleave(grp, dim=0).float()
    v_nr = v_buf[:, :n_tail, :].repeat_interleave(grp, dim=0).float()
    s_new = torch.bmm(k_nr, q2.float().unsqueeze(-1)).squeeze(-1) * scale
    m_new = s_new.max(dim=-1).values
    w_new = torch.exp(s_new - m_new.unsqueeze(-1))
    z_new = w_new.sum(dim=-1)
    o_new = torch.bmm(w_new.unsqueeze(1), v_nr).squeeze(1) / (z_new.unsqueeze(-1) + 1e-12)
    lse_new = m_new + torch.log(z_new.clamp(min=1e-30))
    lse_p = lse_pre.float()
    has_pre = torch.isfinite(lse_p) & (lse_p > -1e20)
    lse_safe = torch.where(has_pre, lse_p, lse_new)
    m_tot = torch.maximum(lse_safe, lse_new)
    wp = torch.where(has_pre, torch.exp(lse_safe - m_tot), torch.zeros_like(lse_new)).unsqueeze(-1)
    wn = torch.exp(lse_new - m_tot).unsqueeze(-1)
    o_pre_safe = torch.where(has_pre.unsqueeze(-1), o_pre.float(), torch.zeros_like(o_new))
    return (wp * o_pre_safe + wn * o_new) / (wp + wn + 1e-12)


@torch.no_grad()
def sdpa_static_buffer_exact(
    q2, K_buf, V_buf, cur_len: int, Hq: int, Hkv: int, D: int, attn_scale: Optional[float] = None
):
    """Zero-copy SDPA over a pre-allocated static KV buffer slice [:, :cur_len, :]."""
    scale_arg = float(attn_scale) if (attn_scale is not None and attn_scale > 0.0) else None
    return F.scaled_dot_product_attention(
        q2.view(1, Hq, 1, D),
        K_buf[:, :cur_len, :].unsqueeze(0),
        V_buf[:, :cur_len, :].unsqueeze(0),
        enable_gqa=True,
        scale=scale_arg,
    )[0, :, 0, :]


@torch.no_grad()
def sdpa_with_tail_exact(
    q2, K_pre, V_pre, tail_k, tail_v, n_tail: int, Hq: int, Hkv: int, D: int, attn_scale: Optional[float] = None
):
    """Legacy fallback when caller passes a fixed-size K_pre without static slack."""
    K_all = torch.cat([K_pre, tail_k[:, :n_tail, :]], dim=1) if n_tail > 0 else K_pre
    V_all = torch.cat([V_pre, tail_v[:, :n_tail, :]], dim=1) if n_tail > 0 else V_pre
    scale_arg = float(attn_scale) if (attn_scale is not None and attn_scale > 0.0) else None
    return F.scaled_dot_product_attention(
        q2.view(1, Hq, 1, D), K_all.unsqueeze(0), V_all.unsqueeze(0), enable_gqa=True, scale=scale_arg
    )[0, :, 0, :]


def compute_acc_metrics(o_hat, o_ref) -> Tuple[float, float, float]:
    o_f = o_hat.float()
    if torch.isnan(o_f).any():
        raise RuntimeError("NaN detected in attention output!")
    rel = torch.linalg.norm(o_f - o_ref, dim=-1) / (torch.linalg.norm(o_ref, dim=-1) + 1e-12)
    cos = F.cosine_similarity(o_f, o_ref, dim=-1)
    return float(rel.mean().item()), float(rel.max().item()), float(cos.mean().item())


@torch.no_grad()
def run_method_step(
    ext,
    method: str,
    Q_2d,
    cache,
    tail_k,
    tail_v,
    n_tail: int,
    Hq: int,
    Hkv: int,
    D: int,
    nch: int,
    q_sp: int,
    L_pre: int,
    layer_idx: int = 2,
    attn_scale: Optional[float] = None,
):
    """Unified single-layer decode step for any of the 9 methods (zero-copy static buffer for SDPA paths,
    and fair fused CUDA tail-merge with zero .clone() overhead for ALL 5 custom CUDA methods)."""
    use_scale = (attn_scale is not None) and (attn_scale > 0.0)
    scale_arg = float(attn_scale) if use_scale else None
    scale_cu = (float(attn_scale),) if use_scale else ()
    if isinstance(cache, tuple) and len(cache) == 4 and cache[0] == "exact_static":
        _, K_buf, V_buf, L_base = cache
        return sdpa_static_buffer_exact(Q_2d, K_buf, V_buf, L_base + n_tail, Hq, Hkv, D, attn_scale=scale_arg)
    if isinstance(cache, tuple) and len(cache) == 5 and cache[0] == "sliding_static":
        _, K_buf, V_buf, L_base, sw = cache
        cur = L_base + n_tail
        s0 = max(0, cur - sw)
        return F.scaled_dot_product_attention(
            Q_2d.view(1, Hq, 1, D),
            K_buf[:, s0:cur, :].unsqueeze(0),
            V_buf[:, s0:cur, :].unsqueeze(0),
            enable_gqa=True,
            scale=scale_arg,
        )[0, :, 0, :]
    if method in ("Exact_FP16_FA2", "SnapKV_10pct", "StreamingLLM"):
        return sdpa_with_tail_exact(Q_2d, cache[0], cache[1], tail_k, tail_v, n_tail, Hq, Hkv, D, attn_scale=scale_arg)
    has_fused = hasattr(ext, "bp_v3_decode_fused_tail_cuda")
    if method == "Quest_10pct":
        K_pre, V_pre, kmin, kmax, kp = cache
        if layer_idx < 2:
            return sdpa_with_tail_exact(Q_2d, K_pre, V_pre, tail_k, tail_v, n_tail, Hq, Hkv, D, attn_scale=scale_arg)
        if has_fused:
            return ext.quest_splitk_fp16_fused_tail_cuda(Q_2d, K_pre, V_pre, kmin, kmax, 16, kp, q_sp, tail_k, tail_v, int(n_tail), *scale_cu)
        o_p, lse_p = ext.quest_splitk_fp16_cuda(Q_2d, K_pre, V_pre, kmin, kmax, 16, kp, q_sp, *scale_cu)
        return merge_online_lse(o_p, lse_p, Q_2d, tail_k, tail_v, n_tail, Hq, Hkv, D, ext=ext, attn_scale=scale_arg)
    if method == "KIVI_2bit":
        if has_fused:
            return ext.kivi2_decode_splitk_fused_tail_cuda(Q_2d, *cache, nch, tail_k, tail_v, int(n_tail), *scale_cu)
        o_p, lse_p = ext.kivi2_decode_splitk_cuda(Q_2d, *cache, nch, *scale_cu)
        return merge_online_lse(o_p, lse_p, Q_2d, tail_k, tail_v, n_tail, Hq, Hkv, D, ext=ext, attn_scale=scale_arg)
    if method == "ShadowKV_SVD":
        K_pre, V_pre, klr, vr = cache
        if has_fused:
            return ext.shadowkv_svd_decode_fused_tail_cuda(Q_2d, K_pre, V_pre, klr, vr, 4, 64, 0.02, q_sp, tail_k, tail_v, int(n_tail), *scale_cu)
        o_p, lse_p = ext.shadowkv_svd_decode_cuda(Q_2d, K_pre, V_pre, klr, vr, 4, 64, 0.02, q_sp, *scale_cu)
        return merge_online_lse(o_p, lse_p, Q_2d, tail_k, tail_v, n_tail, Hq, Hkv, D, ext=ext, attn_scale=scale_arg)
    if method == "PopKV_Flat2bit":
        bc = cache
        if has_fused:
            return ext.bp_v3_decode_fused_tail_cuda(Q_2d, bc["K"], bc["V"], bc["mu"], bc["s2"], bc["s4"], bc["K0"], bc["K1"], bc["vbar"], 64, 1e-3, 2.5, 0, nch, 1, tail_k, tail_v, int(n_tail), *scale_cu)
        o_p, _, lse_p = ext.bp_v3_decode_cuda(Q_2d, bc["K"], bc["V"], bc["mu"], bc["s2"], bc["s4"], bc["K0"], bc["K1"], bc["vbar"], 64, 1e-3, 2.5, 0, nch, 1, *scale_cu)
        return merge_online_lse(o_p, lse_p, Q_2d, tail_k, tail_v, n_tail, Hq, Hkv, D, ext=ext, attn_scale=scale_arg)
    if method == "OURS_V3.2_Fast":
        bc = cache
        if has_fused:
            return ext.bp_v3_decode_fused_tail_cuda(Q_2d, bc["K"], bc["V"], bc["mu"], bc["s2"], bc["s4"], bc["K0"], bc["K1"], bc["vbar"], 64, 1e-3, 2.5, 512, nch, 0, tail_k, tail_v, int(n_tail), *scale_cu)
        o_p, _, lse_p = ext.bp_v3_decode_cuda(Q_2d, bc["K"], bc["V"], bc["mu"], bc["s2"], bc["s4"], bc["K0"], bc["K1"], bc["vbar"], 64, 1e-3, 2.5, 512, nch, 0, *scale_cu)
        return merge_online_lse(o_p, lse_p, Q_2d, tail_k, tail_v, n_tail, Hq, Hkv, D, ext=ext, attn_scale=scale_arg)
    if method == "OURS_V3.2_HighAcc":
        bc = cache
        cap_hi = max(1024, min(2048, L_pre // 100))
        if has_fused:
            return ext.bp_v3_decode_fused_tail_cuda(Q_2d, bc["K"], bc["V"], bc["mu"], bc["s2"], bc["s4"], bc["K0"], bc["K1"], bc["vbar"], 64, 2e-4, 2.5, cap_hi, nch, 0, tail_k, tail_v, int(n_tail), *scale_cu)
        o_p, _, lse_p = ext.bp_v3_decode_cuda(Q_2d, bc["K"], bc["V"], bc["mu"], bc["s2"], bc["s4"], bc["K0"], bc["K1"], bc["vbar"], 64, 2e-4, 2.5, cap_hi, nch, 0, *scale_cu)
        return merge_online_lse(o_p, lse_p, Q_2d, tail_k, tail_v, n_tail, Hq, Hkv, D, ext=ext, attn_scale=scale_arg)
    raise ValueError(f"Unknown method: {method}")


# ============================================================================
# PURE PYTORCH REFERENCES FOR MANDATORY EQUIVALENCE GATE
# ============================================================================
@torch.no_grad()
def ref_exact_attn(Q, K, V, attn_scale: Optional[float] = None):
    Hq, D = Q.shape
    Hkv, _, _ = K.shape
    grp = Hq // Hkv
    inv_sd = float(attn_scale) if (attn_scale is not None and attn_scale > 0.0) else (1.0 / math.sqrt(D))
    kf = K.repeat_interleave(grp, dim=0).float()
    vf = V.repeat_interleave(grp, dim=0).float()
    sc = torch.bmm(kf, Q.float().unsqueeze(-1)).squeeze(-1) * inv_sd
    w = torch.softmax(sc, dim=-1)
    return torch.bmm(w.unsqueeze(1), vf).squeeze(1)


@torch.no_grad()
def ref_kivi2_pytorch(Q, K, V, G: int = 64, R: int = 128, attn_scale: Optional[float] = None):
    Hq, D = Q.shape
    Hkv, L, _ = K.shape
    grp = Hq // Hkv
    L_q = (max(0, L - R) // G) * G
    K_rec = K.float().clone()
    V_rec = V.float().clone()
    if L_q > 0:
        n_g = L_q // G
        kg = K[:, :L_q, :].float().view(Hkv, n_g, G, D)
        kmin_raw = kg.min(dim=2).values
        kmax_raw = kg.max(dim=2).values
        kmin = kmin_raw.half().float()
        ksc = ((kmax_raw - kmin_raw) / 3.0).clamp(min=1e-6).half().float().clamp(min=1e-6)
        kq = torch.clamp(torch.round((kg - kmin.unsqueeze(2)) / ksc.unsqueeze(2)), 0, 3)
        K_rec[:, :L_q, :] = (kmin.unsqueeze(2) + kq * ksc.unsqueeze(2)).view(Hkv, L_q, D)

        # V is quantized per-token in D//64 groups of 64 channels (matching kivi_quant_v_kernel)
        vg = V[:, :L_q, :].float().view(Hkv, L_q, D // 64, 64)
        vmin_raw = vg.min(dim=-1).values
        vmax_raw = vg.max(dim=-1).values
        vmin = vmin_raw.half().float()
        vsc = ((vmax_raw - vmin_raw) / 3.0).clamp(min=1e-6).half().float().clamp(min=1e-6)
        vq = torch.clamp(torch.round((vg - vmin.unsqueeze(-1)) / vsc.unsqueeze(-1)), 0, 3)
        V_rec[:, :L_q, :] = (vmin.unsqueeze(-1) + vq * vsc.unsqueeze(-1)).view(Hkv, L_q, D)
    return ref_exact_attn(Q, K_rec, V_rec, attn_scale=attn_scale)


@torch.no_grad()
def ref_quest_pytorch(Q, K, V, P: int = 16, k_pages: int = 10, attn_scale: Optional[float] = None):
    Hq, D = Q.shape
    Hkv, L, _ = K.shape
    grp = Hq // Hkv
    kmin, kmax, n_pages = build_quest_cache_gpu(K, P)
    out = torch.empty((Hq, D), dtype=torch.float32, device=Q.device)
    inv_sd = float(attn_scale) if (attn_scale is not None and attn_scale > 0.0) else (1.0 / math.sqrt(D))
    for hq in range(Hq):
        hkv = hq // grp
        qf = Q[hq].float()
        p_scores = torch.maximum(qf * kmin[hkv].float(), qf * kmax[hkv].float()).sum(dim=-1)
        kp = max(0, min(k_pages, n_pages))
        if kp > 0:
            top_p = torch.topk(p_scores, kp, largest=True).indices
            tok_idx = (top_p.unsqueeze(-1) * P + torch.arange(P, device=Q.device)).reshape(-1)
        else:
            tok_idx = torch.empty((0,), dtype=torch.long, device=Q.device)
        if n_pages * P < L:
            tok_idx = torch.cat([tok_idx, torch.arange(n_pages * P, L, device=Q.device)])
        ks = K[hkv, tok_idx].float()
        vs = V[hkv, tok_idx].float()
        w = torch.softmax((ks @ qf) * inv_sd, dim=-1)
        out[hq] = w @ vs
    return out


@torch.no_grad()
def ref_shadowkv_pytorch(
    Q, K, V, K_lr, V_r, n_sink: int = 4, n_local: int = 64, sparse_frac: float = 0.02, attn_scale: Optional[float] = None
):
    """Exact PyTorch reference for shadowkv_svd_decode_cuda.
    Matches the CUDA low-rank FP16 torch.bmm score projection and deterministic
    lowest-index tie-breaking (just as ref_kivi2_pytorch rounds min/scale to FP16)."""
    Hq, D = Q.shape
    Hkv, L, _ = K.shape
    grp = Hq // Hkv
    inv_sd = float(attn_scale) if (attn_scale is not None and attn_scale > 0.0) else (1.0 / math.sqrt(D))
    n_sink_eff = min(n_sink, L)
    local_start = max(n_sink_eff, L - n_local)
    mid_len = max(0, local_start - n_sink_eff)
    k_sp = max(1, min(mid_len, int(round(L * sparse_frac)))) if mid_len > 0 else 0
    sc_all_fp16 = None
    if k_sp > 0 and Q.dtype == torch.float16 and K_lr.dtype == torch.float16 and V_r.dtype == torch.float16:
        q_g = Q.contiguous().view(Hkv, grp, D)
        if Q.is_cuda and K_lr.is_cuda and V_r.is_cuda:
            q_lr_b = torch.bmm(q_g, V_r.transpose(1, 2))
            sc_all_fp16 = torch.bmm(q_lr_b, K_lr.transpose(1, 2)).view(Hq, L)
        else:
            q_lr_b = torch.bmm(q_g.float(), V_r.float().transpose(1, 2)).half()
            sc_all_fp16 = torch.bmm(q_lr_b.float(), K_lr.float().transpose(1, 2)).half().view(Hq, L)
    out = torch.empty((Hq, D), dtype=torch.float32, device=Q.device)
    for hq in range(Hq):
        hkv = hq // grp
        qf = Q[hq].float()
        sel = [torch.arange(0, n_sink_eff, device=Q.device)]
        if k_sp > 0:
            if sc_all_fp16 is not None:
                sc_mid = sc_all_fp16[hq, n_sink_eff:local_start].float()
            else:
                q_lr = qf @ V_r[hkv].float().T
                sc_mid = K_lr[hkv, n_sink_eff:local_start].float() @ q_lr
            sel.append(torch.sort(sc_mid, descending=True, stable=True).indices[:k_sp] + n_sink_eff)
        if local_start < L:
            sel.append(torch.arange(local_start, L, device=Q.device))
        tok_idx = torch.cat(sel)
        w = torch.softmax((K[hkv, tok_idx].float() @ qf) * inv_sd, dim=-1)
        out[hq] = w @ V[hkv, tok_idx].float()
    return out


@torch.no_grad()
def ref_ours_v32_pytorch(
    Q,
    K,
    V,
    mu,
    s2,
    s4,
    page_size: int = 64,
    tau_spike: float = 1e-3,
    kappa: float = 2.5,
    max_exact_cap: int = 512,
    flat2bit_mode: int = 0,
    attn_scale: Optional[float] = None,
    return_details: bool = False,
):
    """Exact PyTorch reference matching BitPlane V3.2 CUDA kernels across all 4 ablation modes:
      0 = Complete V3.2 (2-bit Stage-0 -> 4-bit Stage-1 -> Exact FP16 spikes)
      1 = Coarse-Only Flat 2-bit (Stage-0 -> V_bar with jc2; s1=0, spikes=0)
      2 = Refinement-Only (Stage-0 -> 4-bit Stage-1 -> V_bar with jc4; spikes=0)
      3 = Exact-Without-Refinement (Stage-0 -> direct Exact FP16 spikes; skips K1, s1=0)
    """
    if flat2bit_mode not in (0, 1, 2, 3):
        raise ValueError(f"flat2bit_mode must be in (0, 1, 2, 3), got {flat2bit_mode}")
    Hq, D = Q.shape
    Hkv, L, _ = K.shape
    grp = Hq // Hkv
    inv_sd = float(attn_scale) if (attn_scale is not None and attn_scale > 0.0) else (1.0 / math.sqrt(D))
    n_pages = L // page_size
    ch_max = s2 * 2.0
    q_k = torch.clamp(torch.floor((K.float() - mu.unsqueeze(1) + ch_max.unsqueeze(1)) / s4.unsqueeze(1)), 0, 15).to(torch.int32)
    w_p0 = 4 * ((q_k >> 3) & 1) + 2 * ((q_k >> 2) & 1) - 3
    w_p1 = 4 * ((q_k >> 1) & 1) + 2 * (q_k & 1) - 3
    Vbar = (
        V[:, : n_pages * page_size, :].float().view(Hkv, n_pages, page_size, D).mean(dim=2).half().float()
        if n_pages > 0
        else torch.empty((Hkv, 0, D), device=Q.device)
    )
    n_sink = min(4, L)
    local_start = max(0, L - 64)
    ls = max(n_sink, local_start)
    seed_idx = torch.cat([torch.arange(0, n_sink, device=Q.device), torch.arange(ls, L, device=Q.device)])
    n_seed = len(seed_idx)
    outs = []
    stats_rows = []
    spike_lists = []
    n_s1_list = []
    for hq in range(Hq):
        hkv = hq // grp
        qf = Q[hq].float()
        qt = qf * s2[hkv] * 0.5 * inv_sd
        cshift = float((mu[hkv] * qf).sum().item()) * inv_sd
        sig2 = math.sqrt(float(((qf * s2[hkv]) ** 2).sum().item())) * inv_sd * 0.28867513459
        sig4 = math.sqrt(float(((qf * s4[hkv]) ** 2).sum().item())) * inv_sd * 0.28867513459
        qscale = max(float(qt.abs().max().item()), 1e-9) / 15.0
        qint = torch.clamp(torch.round(qt / qscale), -15, 15).to(torch.int32)
        seed_sc = (K[hkv, seed_idx].float() @ qf) * inv_sd
        smax = float(seed_sc.max().item())
        m_bg = smax
        if local_start > 132:
            step = max(1, (local_start - 4) // 64)
            s_idx = torch.arange(4, 4 + 64 * step, step, device=Q.device)[:64]
            sc_s = (K[hkv, s_idx].float() @ qf) * inv_sd
            top2_vals, top2_pos = torch.topk(sc_s, 2)
            m_bg = max(smax, float(top2_vals[0].item()))
            z_seed_sc = float(torch.exp(seed_sc - m_bg).sum().item())
            mask_bg = torch.ones(64, dtype=torch.bool, device=Q.device)
            mask_bg[top2_pos] = False
            z_bg_avg = float(torch.exp(sc_s[mask_bg] - m_bg).mean().item())
            z_est = z_seed_sc + 0.25 * float(local_start - 4) * z_bg_avg + float(torch.exp(top2_vals - m_bg).sum().item())
        else:
            z_est = float(torch.exp(seed_sc - m_bg).sum().item())
        thr = m_bg + math.log(max(z_est, 1e-30)) + math.log(max(tau_spike, 1e-30))
        jc2 = min(0.5 * sig2 * sig2, 2.0)
        jc4 = min(0.5 * sig4 * sig4, 2.0)
        m_est = m_bg + 2.0
        seed_w = torch.exp(seed_sc - m_est)
        seed_Z = float(seed_w.sum().item())
        seed_O = seed_w @ V[hkv, seed_idx].float()

        lim_p = n_pages * page_size
        page_w = torch.zeros(n_pages, dtype=torch.float32, device=Q.device)
        spike_toks = torch.empty((0,), dtype=torch.long, device=Q.device)
        n_s1_h = 0
        if lim_p > 0:
            toks = torch.arange(lim_p, device=Q.device)
            mask_ns = (toks >= 4) & (toks < local_start)
            sv = (w_p0[hkv, :lim_p].float() @ qint.float()).to(torch.int32)

            def _clamp_i32_thr(x: float) -> int:
                if not math.isfinite(x):
                    return -1000000 if x < 0.0 else 1000000
                return int(math.floor(min(max(x, -1000000.0), 1000000.0)))

            thr_s1_int = _clamp_i32_thr((thr - cshift - kappa * sig2) / qscale)
            exp_cut_int = _clamp_i32_thr((-14.0 - (cshift - m_est + jc2)) / qscale)
            pass_s0 = (mask_ns & (sv > thr_s1_int)) if flat2bit_mode != 1 else torch.zeros_like(mask_ns)
            is_p0 = mask_ns & (~pass_s0) & (sv > exp_cut_int)
            if is_p0.any():
                page_w.index_add_(0, toks[is_p0] // page_size, torch.exp((cshift - m_est + jc2) + sv[is_p0].float() * qscale))

            cand_toks = torch.empty((0,), dtype=torch.long, device=Q.device)
            cand_sc = torch.empty((0,), dtype=torch.float32, device=Q.device)
            jc_dem = jc4

            if pass_s0.any():
                if flat2bit_mode == 3:
                    # Exact-Without-Refinement: skip K1 read; Stage-0 survivors go straight to spike candidates with sh2
                    cand_toks = toks[pass_s0]
                    cand_sc = cshift + sv[pass_s0].float() * qscale
                    jc_dem = jc2
                else:
                    # Mode 0 (Complete) or Mode 2 (Refinement-Only): read K1 and compute 4-bit score sh4
                    s1_idx = toks[pass_s0]
                    n_s1_h = int(len(s1_idx))
                    acc1 = (w_p1[hkv, s1_idx].float() @ qint.float()).to(torch.int32)
                    acc1_div4 = torch.div(acc1, 4, rounding_mode="floor")
                    sh4 = cshift + (sv[s1_idx] + acc1_div4).float() * qscale
                    if flat2bit_mode == 0:
                        is_sp = (sh4 + kappa * sig4) > thr
                        dem = ~is_sp
                    else:
                        # Mode 2 (Refinement-Only): all Stage-1 tokens accumulate into V_bar with jc4, zero exact spikes
                        is_sp = torch.zeros_like(sh4, dtype=torch.bool)
                        dem = torch.ones_like(sh4, dtype=torch.bool)
                    if dem.any():
                        diff = sh4[dem] - m_est + jc4
                        ok = diff > -14.0
                        if ok.any():
                            page_w.index_add_(0, s1_idx[dem][ok] // page_size, torch.exp(diff[ok]))
                    if is_sp.any():
                        cand_toks = s1_idx[is_sp]
                        cand_sc = sh4[is_sp]
                        jc_dem = jc4

            if len(cand_toks) > 0:
                eff_cap = 0 if flat2bit_mode in (1, 2) else max_exact_cap
                cap_rem = min(2048, len(cand_toks)) if eff_cap < 0 else min(2048, max(0, eff_cap - n_seed))
                if len(cand_toks) > cap_rem:
                    if cap_rem == 0:
                        diff_d = cand_sc - m_est + jc_dem
                        ok_d = diff_d > -14.0
                        if ok_d.any():
                            page_w.index_add_(0, cand_toks[ok_d] // page_size, torch.exp(diff_d[ok_d]))
                        spike_toks = torch.empty((0,), dtype=torch.long, device=Q.device)
                    else:
                        lo_v = float(cand_sc.min().item())
                        hi_v = float(cand_sc.max().item())
                        eps = max(1e-4, max(abs(lo_v), abs(hi_v)) * 1e-5)
                        l_th = lo_v - eps
                        r_th = hi_v + eps
                        for _ in range(16):
                            mid_th = 0.5 * (l_th + r_th)
                            if int((cand_sc >= mid_th).sum().item()) > cap_rem:
                                l_th = mid_th
                            else:
                                r_th = mid_th
                        cthr = r_th
                        keep_m = cand_sc >= cthr
                        drop_m = ~keep_m
                        if drop_m.any():
                            diff_d = cand_sc[drop_m] - m_est + jc_dem
                            ok_d = diff_d > -14.0
                            if ok_d.any():
                                page_w.index_add_(0, cand_toks[drop_m][ok_d] // page_size, torch.exp(diff_d[ok_d]))
                        spike_toks = cand_toks[keep_m][:cap_rem]
                else:
                    spike_toks = cand_toks

        nz = page_w > 1e-12
        vbar_Z = float(page_w[nz].sum().item()) if nz.any() else 0.0
        vbar_O = page_w[nz] @ Vbar[hkv, nz] if nz.any() else torch.zeros(D, dtype=torch.float32, device=Q.device)
        if len(spike_toks) > 0:
            sp_sc = (K[hkv, spike_toks].float() @ qf) * inv_sd
            m_all = max(m_est, float(sp_sc.max().item()))
            rescale = math.exp(m_est - m_all)
            sp_w = torch.exp(sp_sc - m_all)
            sp_Z = float(sp_w.sum().item())
            sp_O = sp_w @ V[hkv, spike_toks].float()
        else:
            rescale = 1.0
            sp_Z = 0.0
            sp_O = torch.zeros(D, dtype=torch.float32, device=Q.device)
        outs.append(((seed_O + vbar_O) * rescale + sp_O) / ((seed_Z + vbar_Z) * rescale + sp_Z + 1e-12))
        stats_rows.append([float(n_s1_h) / float(L), float(n_seed + len(spike_toks)) / float(L)])
        spike_lists.append(spike_toks)
        n_s1_list.append(n_s1_h)
    out_t = torch.stack(outs, dim=0)
    if return_details:
        return out_t, torch.tensor(stats_rows, dtype=torch.float32, device=Q.device), spike_lists, n_s1_list
    return out_t


@torch.no_grad()
def verify_uva_and_ablation_gate(
    ext,
    Hq: int = 28,
    Hkv: int = 4,
    D: int = 128,
    L: int = 4096,
    n_tail: int = 17,
    attn_scale: Optional[float] = None,
) -> Dict[str, Any]:
    """Gate-0 CUDA equivalence verifier for PCIe UVA kernels (Exact FP16, Quest, ShadowKV, BitPlane),
    4-way ablation modes (0/1/2/3), spike-index export, non-contiguous tail slices, lse_pre=-inf,
    and explicit FP32 attn_scale (e.g. Granite-3.1 1/128)."""
    torch.manual_seed(2026)
    dev = torch.device("cuda")
    Q = torch.randn((Hq, D), dtype=torch.float16, device=dev)
    K = torch.randn((Hkv, L, D), dtype=torch.float16, device=dev)
    V = torch.randn((Hkv, L, D), dtype=torch.float16, device=dev)
    # Inject 8 strong spikes per KV head so all 4 ablation modes exercise non-trivial spikes
    grp = Hq // Hkv
    for h in range(Hkv):
        for s in range(8):
            pos = 128 + s * max(64, (L - 256) // 8)
            K[h, pos] = (Q[h * grp].float() * 1.5).half()
    tail_K = torch.randn((Hkv, 32, D), dtype=torch.float16, device=dev)
    tail_V = torch.randn((Hkv, 32, D), dtype=torch.float16, device=dev)
    K_pin = K.to("cpu").pin_memory()
    V_pin = V.to("cpu").pin_memory()
    scale_cu = float(attn_scale) if (attn_scale is not None and attn_scale > 0.0) else -1.0
    nch = 16
    q_sp = 8

    res: Dict[str, Any] = {"Hq": Hq, "Hkv": Hkv, "D": D, "L": L, "attn_scale": attn_scale}

    # 1. Exact FP16 UVA (pinned host) vs exact PyTorch reference (+ tail)
    o_ex_uva, lse_ex_uva = ext.exact_fp16_uva_cuda(Q, K_pin, V_pin, nch, scale_cu)
    o_ex_ref = ref_exact_attn(Q, K, V, attn_scale=attn_scale)
    res["exact_uva_max_diff"] = float((o_ex_uva.float() - o_ex_ref).abs().max().item())
    o_ex_fu = ext.exact_fp16_uva_fused_tail_cuda(Q, K_pin, V_pin, nch, tail_K, tail_V, n_tail, scale_cu)
    o_ex_py = merge_online_lse(o_ex_uva, lse_ex_uva, Q, tail_K, tail_V, n_tail, Hq, Hkv, D, ext=None, attn_scale=attn_scale)
    res["exact_uva_fused_tail_max_diff"] = float((o_ex_fu.float() - o_ex_py.float()).abs().max().item())

    # 2. Quest UVA (pinned host) vs VRAM & PyTorch reference
    kmin, kmax, npg = build_quest_cache_gpu(K, P=16)
    kp = max(4, int(round(npg * 0.10)))
    oq_uva = ext.quest_splitk_fp16_fused_tail_cuda(Q, K_pin, V_pin, kmin, kmax, 16, kp, q_sp, tail_K, tail_V, n_tail, scale_cu)
    oq_vram = ext.quest_splitk_fp16_fused_tail_cuda(Q, K, V, kmin, kmax, 16, kp, q_sp, tail_K, tail_V, n_tail, scale_cu)
    res["quest_uva_vs_vram_max_diff"] = float((oq_uva.float() - oq_vram.float()).abs().max().item())

    # 3. ShadowKV UVA (pinned host) vs VRAM
    klr, vr = build_shadowkv_cache_gpu(K, rank=64)
    os_uva = ext.shadowkv_svd_decode_fused_tail_cuda(Q, K_pin, V_pin, klr, vr, 4, 64, 0.02, q_sp, tail_K, tail_V, n_tail, scale_cu)
    os_vram = ext.shadowkv_svd_decode_fused_tail_cuda(Q, K, V, klr, vr, 4, 64, 0.02, q_sp, tail_K, tail_V, n_tail, scale_cu)
    res["shadowkv_uva_vs_vram_max_diff"] = float((os_uva.float() - os_vram.float()).abs().max().item())

    # 4. BitPlane V3.2 UVA + 4-way ablation modes (0, 1, 2, 3) + spike export
    bc = build_v3_cache_gpu(ext, K, V, page_size=64, clip_q=0.998, keep_kv_on_gpu=True)
    K_seed, V_seed = extract_seed_kv_gpu(K, V)
    o_bp_uva, _ = ext.bp_v3_decode_uva_fused_tail_cuda(
        Q, K_seed, V_seed, K_pin, V_pin, bc["mu"], bc["s2"], bc["s4"], bc["K0"], bc["K1"], bc["vbar"],
        64, 1e-3, 2.5, 512, nch, tail_K, tail_V, n_tail, scale_cu,
    )
    o_bp_vram = ext.bp_v3_decode_fused_tail_cuda(
        Q, K, V, bc["mu"], bc["s2"], bc["s4"], bc["K0"], bc["K1"], bc["vbar"],
        64, 1e-3, 2.5, 512, nch, 0, tail_K, tail_V, n_tail, scale_cu,
    )
    res["bp_uva_vs_vram_max_diff"] = float((o_bp_uva.float() - o_bp_vram.float()).abs().max().item())

    for mode in (0, 1, 2, 3):
        o_cu, st_cu, lse_cu, sp_idx, n_kept, n_raw, n_s1 = ext.bp_v3_decode_with_spikes_cuda(
            Q, K, V, bc["mu"], bc["s2"], bc["s4"], bc["K0"], bc["K1"], bc["vbar"],
            64, 1e-3, 2.5, 512, nch, mode, scale_cu,
        )
        o_ref, st_ref, _, _ = ref_ours_v32_pytorch(
            Q, K, V, bc["mu"], bc["s2"], bc["s4"],
            page_size=64, tau_spike=1e-3, kappa=2.5, max_exact_cap=512,
            flat2bit_mode=mode, attn_scale=attn_scale, return_details=True,
        )
        res[f"ablation_mode{mode}_max_diff"] = float((o_cu.float() - o_ref.float()).abs().max().item())
        res[f"ablation_mode{mode}_s1_mean"] = float(st_cu[:, 0].mean().item())
        res[f"ablation_mode{mode}_ex_mean"] = float(st_cu[:, 1].mean().item())
        if mode in (1, 3):
            assert int(n_s1.sum().item()) == 0, f"Mode {mode} must have n_s1 == 0"
        if mode in (1, 2):
            assert int(n_kept.sum().item()) == 0 and int(n_raw.sum().item()) == 0, f"Mode {mode} must have 0 spikes"

    # 5. Edge cases in merge_online_lse_cuda: non-contiguous slice, n_tail=0, lse_pre=-inf
    o_slice = ext.merge_online_lse_cuda(o_ex_uva, lse_ex_uva, Q, tail_K[:, :n_tail, :], tail_V[:, :n_tail, :], n_tail, scale_cu)
    res["merge_noncontig_slice_max_diff"] = float((o_slice.float() - o_ex_py.float()).abs().max().item())
    o_zero = ext.merge_online_lse_cuda(o_ex_uva, lse_ex_uva, Q, tail_K, tail_V, 0, scale_cu)
    res["merge_ntail0_max_diff"] = float((o_zero.float() - o_ex_uva.float()).abs().max().item())
    lse_neginf = torch.full((Hq,), float("-inf"), dtype=torch.float32, device=dev)
    o_nan = torch.full((Hq, D), float("nan"), dtype=torch.float16, device=dev)
    o_tail_only_cu = ext.merge_online_lse_cuda(o_nan, lse_neginf, Q, tail_K, tail_V, n_tail, scale_cu)
    o_tail_only_ref = ref_exact_attn(Q, tail_K[:, :n_tail, :], tail_V[:, :n_tail, :], attn_scale=attn_scale)
    assert not torch.isnan(o_tail_only_cu).any(), "NaN in merge_online_lse_cuda when lse_pre=-inf!"
    res["merge_neginf_lse_max_diff"] = float((o_tail_only_cu.float() - o_tail_only_ref).abs().max().item())
    return res
