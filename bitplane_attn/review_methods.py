"""PyTorch reimplementations of the three methods the internal review asked us to compare against.

  SparQ          Ribar et al., ICML 2024 (arXiv 2312.04985), Algorithm 1 and Appendix B code.
  FIER           Wang et al., Findings of EMNLP 2025 (arXiv 2508.08256), Algorithm 1, Eq. 5, and the quantizer
                 its official repo intended (triton_quantize_and_pack_along_last_dim: min/max per 32-token group
                 per channel, codes rounded to 0/1). The repo's wired-in quantizer is a stub that returns random
                 values, so it cannot be used as is.
  HashAttention  Desai et al., ICML 2025 (arXiv 2412.14468) and github.com/xAlg-ai/HashAttention-1.0: per layer and
                 per query head 3-layer MLPs (D-128-128-32, SiLU) on post-RoPE q and k, sign codes, Hamming
                 similarity, first 128 and last 128 tokens always kept, top-k of the rest. Needs trained weights.

Every method plugs into hf_runner.generate_with_method through run_method_step and merges the newly generated
tail tokens exactly, the same way every other method in the suite does.

Settings (one token budget for all three so they are comparable, see REVIEW_DEFAULTS):
  budget 2048 tokens per head per layer. SparQ r = D/4 (32 at D=128, the paper's r), local window l = k/4 (paper
  Table G1). SparQ step 3 (mean-value reallocation) is off because the paper omits it for GQA models and all five
  models here use GQA. FIER group size 32, first two layers dense (paper Sec. 4.1). HashAttention all layers sparse
  (official code), sink 128 and recent 128 inside the budget.
These are reference implementations in PyTorch, not the authors' fused kernels, so their measured latency is an upper
bound on what an optimized kernel would take. Accuracy is the comparison that matters.
"""
import math
from typing import Any, Dict, List, Optional

import torch

REVIEW_METHODS: List[str] = ["SparQ", "FIER", "HashAttention"]
REVIEW_DEFAULTS: Dict[str, Any] = {
    "budget": 2048,
    "sparq_r_frac": 0.25,
    "sparq_local_frac": 0.25,
    "fier_group": 32,
    "fier_skip_layers": 2,
    "hash_init": 128,
    "hash_recent": 128,
}

def _scale(attn_scale: Optional[float], D: int) -> float:
    return float(attn_scale) if (attn_scale is not None and attn_scale > 0.0) else 1.0 / math.sqrt(D)


@torch.no_grad()
def _attend_selected(q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, idx: torch.Tensor, kv_of_q: torch.Tensor,
                     scale: float):
    """Exact softmax attention of each query head over its selected tokens.
    q (Hq, D), K/V (Hkv, L, D), idx (Hq, k) token indices, kv_of_q (Hq,) KV head of each query head.
    Returns o (Hq, D) float32 and lse (Hq,) float32."""
    Ks = K[kv_of_q.unsqueeze(1), idx]          # (Hq, k, D)
    Vs = V[kv_of_q.unsqueeze(1), idx]
    s = torch.einsum("hkd,hd->hk", Ks.float(), q.float()) * scale
    lse = torch.logsumexp(s, dim=-1)
    w = torch.exp(s - lse.unsqueeze(-1))
    o = torch.einsum("hk,hkd->hd", w, Vs.float())
    return o, lse


@torch.no_grad()
def _merge_tail(o_pre, lse_pre, q, tail_k, tail_v, n_tail: int, Hq: int, Hkv: int, D: int, scale: float):
    """Exact merge of the decode tail (tokens generated so far) with the selected-prompt attention."""
    if n_tail <= 0:
        return o_pre
    grp = Hq // Hkv
    kt = tail_k[:, :n_tail, :].repeat_interleave(grp, dim=0).float()
    vt = tail_v[:, :n_tail, :].repeat_interleave(grp, dim=0).float()
    s = torch.einsum("hkd,hd->hk", kt, q.float()) * scale
    lse_t = torch.logsumexp(s, dim=-1)
    o_t = torch.einsum("hk,hkd->hd", torch.exp(s - lse_t.unsqueeze(-1)), vt)
    m = torch.maximum(lse_pre, lse_t)
    wp = torch.exp(lse_pre - m).unsqueeze(-1)
    wt = torch.exp(lse_t - m).unsqueeze(-1)
    return (wp * o_pre + wt * o_t) / (wp + wt)


# ----------------------------------------------------------------------------------------------------------- SparQ
@torch.no_grad()
def build_sparq_cache(K: torch.Tensor, V: torch.Tensor, cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {"kind": "sparq", "K": K, "V": V, "cfg": cfg}


@torch.no_grad()
def sparq_step(q, c, tail_k, tail_v, n_tail, Hq, Hkv, D, attn_scale):
    K, V, cfg = c["K"], c["V"], c["cfg"]
    L = K.shape[1]
    grp = Hq // Hkv
    sc = _scale(attn_scale, D)
    kv_of_q = torch.arange(Hq, device=q.device) // grp
    k = int(cfg["budget"])
    if L <= k:
        idx = torch.arange(L, device=q.device).unsqueeze(0).expand(Hq, L)
        o, lse = _attend_selected(q, K, V, idx, kv_of_q, sc)
        return _merge_tail(o, lse, q, tail_k, tail_v, n_tail, Hq, Hkv, D, sc)
    r = max(1, int(round(D * float(cfg["sparq_r_frac"]))))
    qf = q.float()
    # step 1: r largest |q| components, shared within each GQA group (Appendix B: abs(Q).sum over the group)
    i1 = torch.topk(qf.abs().view(Hkv, grp, D).sum(dim=1), r, dim=-1).indices            # (Hkv, r)
    K_r = torch.gather(K, 2, i1.unsqueeze(1).expand(Hkv, L, r)).float()                    # (Hkv, L, r)
    q_r = torch.gather(qf.view(Hkv, grp, D), 2, i1.unsqueeze(1).expand(Hkv, grp, r))       # (Hkv, grp, r)
    # temperature correction (Eq. 9), written for a general attention scale: logits * sc / sqrt(|q_r|_1 / |q|_1)
    frac = (q_r.abs().sum(-1) / qf.abs().view(Hkv, grp, D).sum(-1).clamp_min(1e-12)).clamp_min(1e-12)
    logits = torch.einsum("klr,kgr->kgl", K_r, q_r) * (sc / torch.sqrt(frac)).unsqueeze(-1)
    s_hat = torch.softmax(logits, dim=-1).sum(dim=1)                                        # (Hkv, L), group sum
    # local window of the last l prompt tokens is always selected (Algorithm 1 mask m)
    l_loc = min(L, int(round(k * float(cfg["sparq_local_frac"]))))
    if l_loc > 0:
        s_hat[:, L - l_loc:] += float(grp) + 1.0
    i2 = torch.topk(s_hat, k, dim=-1).indices                                              # (Hkv, k) shared
    o, lse = _attend_selected(q, K, V, i2[kv_of_q], kv_of_q, sc)
    return _merge_tail(o, lse, q, tail_k, tail_v, n_tail, Hq, Hkv, D, sc)


# ------------------------------------------------------------------------------------------------------------ FIER
@torch.no_grad()
def build_fier_cache(K: torch.Tensor, V: torch.Tensor, cfg: Dict[str, Any]) -> Dict[str, Any]:
    Hkv, L, D = K.shape
    g = int(cfg["fier_group"])
    G = L // g
    c = {"kind": "fier", "K": K, "V": V, "cfg": cfg, "G": G, "g": g}
    if G == 0:
        return c
    Kg = K[:, : G * g, :].view(Hkv, G, g, D)
    mn = Kg.min(dim=2).values                                                              # (Hkv, G, D) zero point
    mx = Kg.max(dim=2).values
    scale = (mx.float() - mn.float())                                                      # 1-bit: (mx - mn) / (2^1 - 1)
    codes = torch.empty((Hkv, G, g, D // 8), dtype=torch.uint8, device=K.device)          # 1 bit per element, packed
    for h in range(Hkv):                                                                    # one head at a time keeps peak memory low
        x = (Kg[h].float() - mn[h].float().unsqueeze(1)) / scale[h].clamp_min(1e-12).unsqueeze(1)
        codes[h] = _pack_bits(x.clamp_(0, 1).round_() - 0.5)                               # code 1 -> bit set
    c.update({"mn": mn.half(), "scale": scale.half(), "codes": codes})
    return c


@torch.no_grad()
def fier_step(q, c, tail_k, tail_v, n_tail, Hq, Hkv, D, attn_scale):
    K, V, cfg, G, g = c["K"], c["V"], c["cfg"], c["G"], c["g"]
    L = K.shape[1]
    grp = Hq // Hkv
    sc = _scale(attn_scale, D)
    kv_of_q = torch.arange(Hq, device=q.device) // grp
    k = int(cfg["budget"])
    n_rem = L - G * g                       # tokens after the last full group are always kept
    if L <= k or G == 0:
        idx = torch.arange(L, device=q.device).unsqueeze(0).expand(Hq, L)
        o, lse = _attend_selected(q, K, V, idx, kv_of_q, sc)
        return _merge_tail(o, lse, q, tail_k, tail_v, n_tail, Hq, Hkv, D, sc)
    qv = q.float().view(Hkv, grp, D)
    mn, scale, codes = c["mn"].float(), c["scale"].float(), c["codes"]
    # score of token t in group G_t: q . (mn + code * scale) = q.mn + sum_d code * (q_d * scale_d)   (Algorithm 1 step 2)
    base = torch.einsum("kGd,kjd->kjG", mn, qv)                                            # (Hkv, grp, G)
    est = torch.empty((Hkv, grp, G, g), dtype=torch.float32, device=q.device)
    gc = max(1, (1 << 22) // (g * D))                                                       # groups per chunk, ~16 MB unpacked
    for h in range(Hkv):
        qs = scale[h].unsqueeze(0) * qv[h].unsqueeze(1)                                    # (grp, G, D)
        for a in range(0, G, gc):
            b = min(G, a + gc)
            est[h, :, a:b] = torch.einsum("Gtd,jGd->jGt", _unpack_bits(codes[h, a:b], D), qs[:, a:b])
    est = (est + base.unsqueeze(-1)).view(Hq, G * g)                                       # per query head
    k_top = max(1, min(G * g, k - n_rem))
    idx = torch.topk(est, k_top, dim=-1).indices                                           # per query head (official)
    if n_rem > 0:
        rem = torch.arange(G * g, L, device=q.device).unsqueeze(0).expand(Hq, n_rem)
        idx = torch.cat([idx, rem], dim=1)
    o, lse = _attend_selected(q, K, V, idx, kv_of_q, sc)
    return _merge_tail(o, lse, q, tail_k, tail_v, n_tail, Hq, Hkv, D, sc)


# --------------------------------------------------------------------------------------------------- HashAttention
def hash_mlp(x: torch.Tensor, W: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Batched per-head 3-layer MLP. x (H, N, D) -> (H, N, bits). W keys w1 b1 w2 b2 w3 b3 with a leading head axis."""
    h = torch.nn.functional.silu(torch.baddbmm(W["b1"].unsqueeze(1), x, W["w1"]))
    h = torch.nn.functional.silu(torch.baddbmm(W["b2"].unsqueeze(1), h, W["w2"]))
    return torch.baddbmm(W["b3"].unsqueeze(1), h, W["w3"])


def _pack_bits(z: torch.Tensor) -> torch.Tensor:
    """Sign codes to packed bytes. z (..., bits) float -> (..., bits/8) uint8, bit set where z >= 0."""
    b = (z >= 0).to(torch.uint8)
    *lead, nb = b.shape
    b = b.view(*lead, nb // 8, 8)
    w = (2 ** torch.arange(8, device=z.device, dtype=torch.uint8))
    return (b * w).sum(dim=-1).to(torch.uint8)


def _unpack_bits(b: torch.Tensor, nbits: int) -> torch.Tensor:
    """Inverse of _pack_bits: (..., nbits/8) uint8 -> (..., nbits) float32 of 0/1."""
    sh = torch.arange(8, device=b.device, dtype=torch.uint8)
    return ((b.unsqueeze(-1) >> sh) & 1).view(*b.shape[:-1], nbits).float()


@torch.no_grad()
def build_hash_cache(K: torch.Tensor, V: torch.Tensor, cfg: Dict[str, Any], Wk: Dict[str, torch.Tensor], Wq,
                     Hq: int) -> Dict[str, Any]:
    Hkv, L, D = K.shape
    grp = Hq // Hkv
    kv_of_q = torch.arange(Hq, device=K.device) // grp
    sig = []
    chunk = 32768
    for s in range(0, L, chunk):
        e = min(L, s + chunk)
        xk = K[kv_of_q, s:e, :].to(Wk["w1"].dtype)                                         # (Hq, n, D), repeat_kv as official
        sig.append(_pack_bits(hash_mlp(xk, Wk)))
    return {"kind": "hash", "K": K, "V": V, "cfg": cfg, "Wq": Wq, "sig": torch.cat(sig, dim=1)}  # sig (Hq, L, bits/8)


@torch.no_grad()
def hash_step(q, c, tail_k, tail_v, n_tail, Hq, Hkv, D, attn_scale):
    K, V, cfg, sig = c["K"], c["V"], c["cfg"], c["sig"]
    L = K.shape[1]
    grp = Hq // Hkv
    sc = _scale(attn_scale, D)
    kv_of_q = torch.arange(Hq, device=q.device) // grp
    k, n0, n1 = int(cfg["budget"]), int(cfg["hash_init"]), int(cfg["hash_recent"])
    if L <= k:
        idx = torch.arange(L, device=q.device).unsqueeze(0).expand(Hq, L)
        o, lse = _attend_selected(q, K, V, idx, kv_of_q, sc)
        return _merge_tail(o, lse, q, tail_k, tail_v, n_tail, Hq, Hkv, D, sc)
    qsig = _pack_bits(hash_mlp(q.unsqueeze(1).to(c["Wq"]["w1"].dtype), c["Wq"]))           # (Hq, 1, bits/8)
    mid = sig[:, n0: L - n1, :]
    x = mid ^ qsig                                                                          # XOR of packed codes
    ham = torch.zeros(x.shape[:-1], dtype=torch.int32, device=q.device)
    for b in range(8):                                                                      # popcount, bit by bit
        ham += ((x >> b) & 1).sum(dim=-1, dtype=torch.int32)                                # Hamming distance (Hq, Lmid)
    heavy = max(0, min(ham.shape[1], k - n0 - n1))
    sel = torch.topk(-ham.float(), heavy, dim=-1).indices + n0                             # smallest Hamming per head
    fixed = torch.cat([torch.arange(n0, device=q.device), torch.arange(L - n1, L, device=q.device)])
    idx = torch.cat([fixed.unsqueeze(0).expand(Hq, -1), sel], dim=1)
    o, lse = _attend_selected(q, K, V, idx, kv_of_q, sc)
    return _merge_tail(o, lse, q, tail_k, tail_v, n_tail, Hq, Hkv, D, sc)


def load_hash_weights(path: str, device="cuda", dtype=torch.float16) -> Dict[int, Dict[str, Dict[str, torch.Tensor]]]:
    """Weights saved by hashattn/train_hashattention.py: {layer: {'k': {w1..b3}, 'q': {...}}}, w as (H, in, out)."""
    raw = torch.load(path, map_location="cpu")
    return {int(li): {side: {n: t.to(device=device, dtype=dtype) for n, t in d.items()} for side, d in sides.items()}
            for li, sides in raw["layers"].items()}


# ------------------------------------------------------------------------------------------------ dispatch / build
_STEPS = {"sparq": sparq_step, "fier": fier_step, "hash": hash_step}


def make_step(orig_step):
    """Wrap hf_runner.run_method_step: the three review methods get their own step, everything else is unchanged."""
    def step(ext, method, Q_2d, cache, tail_k, tail_v, n_tail, Hq, Hkv, D, nch, q_sp, L_pre, layer_idx=2, attn_scale=None):
        if isinstance(cache, dict) and cache.get("kind") in _STEPS:
            return _STEPS[cache["kind"]](Q_2d, cache, tail_k, tail_v, int(n_tail), Hq, Hkv, D, attn_scale)
        return orig_step(ext, method, Q_2d, cache, tail_k, tail_v, n_tail, Hq, Hkv, D, nch, q_sp, L_pre,
                         layer_idx=layer_idx, attn_scale=attn_scale)
    return step


@torch.no_grad()
def build_review_caches(base_layer_caches: list, method: str, Hq: int, cfg: Optional[Dict[str, Any]] = None,
                        hash_weights: Optional[Dict[int, Dict[str, Dict[str, torch.Tensor]]]] = None) -> list:
    """Turn the Exact_FP16_FA2 per-layer caches (zero-copy views of the prefill KV) into review-method caches.
    Sliding-window layers (Gemma-3 local layers) stay as they are for every method, as in the rest of the suite."""
    cfg = {**REVIEW_DEFAULTS, **(cfg or {})}
    out = []
    for li, c in enumerate(base_layer_caches):
        if isinstance(c, tuple) and c[0] == "sliding_static":
            out.append(c)
            continue
        K, V, L = c[1][:, : c[3], :], c[2][:, : c[3], :], int(c[3])
        if method == "SparQ":
            out.append(build_sparq_cache(K, V, cfg))
        elif method == "FIER":
            out.append(c if li < int(cfg["fier_skip_layers"]) else build_fier_cache(K, V, cfg))
        elif method == "HashAttention":
            if hash_weights is None or li not in hash_weights:
                raise KeyError(f"no HashAttention weights for layer {li}")
            w = hash_weights[li]
            out.append(build_hash_cache(K, V, cfg, w["k"], w["q"], Hq))
        else:
            raise ValueError(method)
    return out


# ------------------------------------------------------------------------------------------------ modeled telemetry
def review_method_telemetry(method: str, Hq: int, Hkv: int, L: int, D: int, mean_ms: float, n_layers: int = 1,
                            kv_cache_bytes: Optional[int] = None, compact_kv_bytes: Optional[int] = None,
                            cfg: Optional[Dict[str, Any]] = None, **_ignored) -> Dict[str, Any]:
    """Same analytical model and output keys as baselines.compute_method_telemetry, written for the three review
    methods as implemented here (FIER and HashAttention select per query head, SparQ per KV head)."""
    cfg = {**REVIEW_DEFAULTS, **(cfg or {})}
    k = min(L, int(cfg["budget"]))
    kv_bpt = 4 * D
    grp = max(1, Hq // Hkv)
    exact_1L = Hkv * L * kv_bpt
    per_layer = []                       # (bytes, scan_muls, exact_muls, other_muls, popc, lop3)
    for li in range(n_layers):
        if L <= k:
            per_layer.append((exact_1L, Hq * L * D, Hq * L * D, 0, 0, 0))
        elif method == "SparQ":
            r = max(1, int(round(D * float(cfg["sparq_r_frac"]))))
            per_layer.append((Hkv * (L * r * 2 + k * kv_bpt), Hq * L * r, 2 * Hq * k * D, 0, 0, 0))
        elif method == "FIER":
            if li < int(cfg["fier_skip_layers"]):
                per_layer.append((exact_1L, Hq * L * D, Hq * L * D, 0, 0, 0))
            else:
                G = L // int(cfg["fier_group"])
                per_layer.append((Hkv * (L * D // 8 + G * D * 4) + Hq * k * kv_bpt, Hq * G * D * 2, 2 * Hq * k * D, 0, 0, 0))
        elif method == "HashAttention":
            words = 1
            mlp = Hq * (D * 128 + 128 * 128 + 128 * 32)
            per_layer.append((Hq * L * 4 + Hq * k * kv_bpt, 0, 2 * Hq * k * D, mlp, Hq * L * words, Hq * L * words))
        else:
            raise ValueError(method)
    tot = [sum(x[i] for x in per_layer) for i in range(6)]
    fp_muls = tot[1] + tot[2] + tot[3]
    ms = max(float(mean_ms), 1e-6)
    out = {
        "n_layers": int(n_layers), "k_exact_tokens": int(k),
        "full_L_scan_fp_muls": int(tot[1]), "exact_spike_fp_muls": int(tot[2]), "vbar_page_fp_muls": 0,
        "fp_muls": int(fp_muls), "fp_flops": int(2 * fp_muls),
        "bitwise_popc_ops": int(tot[4]), "bitwise_lop3_ops": int(tot[5]), "bitwise_total_ops": int(tot[4] + tot[5]),
        "effective_gflops": float(2 * fp_muls) / (ms * 1e6), "effective_gbops": float(tot[4] + tot[5]) / (ms * 1e6),
        "bytes_per_tok_per_kv_head": float(tot[0] / n_layers) / max(1.0, float(Hkv * L)),
        "total_kv_bytes_read": int(tot[0]), "total_kv_mb_read": float(tot[0] / 1e6),
        "effective_hbm_bw_gbs": float(tot[0]) / (ms * 1e6),
        "hbm_x": float(exact_1L * n_layers) / max(1.0, float(tot[0])),
        "exact_fp16_kv_vram_gb": float(exact_1L * n_layers / 1e9),
        "modeled_for": f"{method} reference implementation (budget {k})",
    }
    if kv_cache_bytes is not None:
        out["kv_cache_vram_gb"] = float(kv_cache_bytes / 1e9)
        out["kv_compression_ratio"] = float(exact_1L * n_layers) / max(1.0, float(kv_cache_bytes))
    if compact_kv_bytes is not None:
        out["compact_gpu_kv_vram_gb"] = float(compact_kv_bytes / 1e9)
        out["compact_kv_compression_ratio"] = float(exact_1L * n_layers) / max(1.0, float(compact_kv_bytes))
    return out


def review_cache_bytes(caches: list) -> int:
    """Bytes the method adds on top of the full fp16 KV (FIER codes and scales, HashAttention signatures)."""
    n = 0
    for c in caches:
        if isinstance(c, dict):
            for key in ("codes", "mn", "scale", "sig"):
                t = c.get(key)
                if isinstance(t, torch.Tensor):
                    n += t.numel() * t.element_size()
    return n
