"""Hugging Face model loader and live KV-cache attention runner with RTX 5070 Ti 16GB defaults.

VRAM-adaptive defaults:
  - 16 GB class GPUs (e.g., RTX 5070 Ti 16GB, T4 16GB):
      * Qwen/Qwen2.5-3B-Instruct: native FP16 weights, up to 32K context
      * Qwen/Qwen2.5-7B-Instruct-1M: 4-bit NF4 weights + real FP16 KV-cache, up to 128K context
      * unsloth/Meta-Llama-3.1-8B-Instruct: 4-bit NF4 weights + real FP16 KV-cache, up to 64K context
  - >= 24 GB GPUs (L4 24GB, A100 40GB/80GB):
      * Native FP16 weights for 7B/8B models (or 4-bit if explicitly requested).
"""
import gc
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .baselines import (
    build_kivi2_cache_gpu,
    build_quest_cache_gpu,
    build_shadowkv_cache_gpu,
    build_snapkv_cache_gpu,
    build_streamingllm_cache_gpu,
    build_v3_cache_gpu,
    run_method_step,
)
from .cuda_ext import get_device_profile


def recommended_quantization(model_id: str, vram_gb: Optional[float] = None) -> bool:
    """Returns True if 4-bit NF4 weights should be used for clean VRAM headroom."""
    if vram_gb is None:
        vram_gb = get_device_profile()["vram_gb"]
    low = model_id.lower()
    if "0.5b" in low or "1.5b" in low or "3b" in low:
        return False
    # 7B/8B+ models use 4-bit NF4 weights on <= 22 GB GPUs (such as RTX 5070 Ti 16GB)
    # so the full real FP16 KV-cache and BitPlane index fit with zero OOMs.
    return bool(vram_gb < 22.0)


def recommended_max_context(model_id: str, vram_gb: Optional[float] = None) -> int:
    """Returns safe default max context length for a given model and GPU VRAM."""
    if vram_gb is None:
        vram_gb = get_device_profile()["vram_gb"]
    low = model_id.lower()
    if "3b" in low:
        return 32768
    if "llama-3.1-8b" in low or "llama-3" in low:
        return 65536 if vram_gb < 32.0 else 131072
    if "7b" in low:
        return 131072 if vram_gb >= 15.0 else 32768
    return 32768


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_universal(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Works across Qwen2.5, Llama-3.1, and standard HF RoPE implementations."""
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    q_embed = (q * cos_u) + (_rotate_half(q) * sin_u)
    k_embed = (k * cos_u) + (_rotate_half(k) * sin_u)
    return q_embed, k_embed


def get_text_config(model_or_cfg):
    cfg = getattr(model_or_cfg, "config", model_or_cfg)
    return getattr(cfg, "text_config", cfg)


def get_backbone_and_layers(model):
    """Returns (backbone_module, layers_list) across Qwen2, Llama, Mistral, Granite, and Gemma-3."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model, model.model.layers
    if hasattr(model, "language_model"):
        lm = model.language_model
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            return lm.model, lm.model.layers
        if hasattr(lm, "layers"):
            return lm, lm.layers
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        lm = model.model.language_model
        if hasattr(lm, "layers"):
            return lm, lm.layers
    raise AttributeError(f"Could not locate decoder layers on {type(model).__name__}")


def get_layer_sliding_window(layer, tc) -> Optional[int]:
    """Returns sliding_window size if this layer is a local sliding-window layer (e.g. Gemma-3), else None."""
    sa = getattr(layer, "self_attn", None)
    if sa is not None:
        is_sl = getattr(sa, "is_sliding", None)
        if is_sl is True:
            return int(getattr(sa, "sliding_window", None) or getattr(tc, "sliding_window", 1024) or 1024)
        if is_sl is False:
            return None
    ltype = getattr(layer, "attention_type", None)
    if ltype == "sliding_attention":
        return int(getattr(tc, "sliding_window", 1024) or 1024)
    if ltype == "full_attention":
        return None
    return None


def compute_attn_scale(tc, D: int) -> float:
    """Returns native FP32 attention logit scaling factor applied to Q @ K^T.
    Standard models (Qwen2.5, Llama-3, Mistral): 1 / sqrt(D).
    IBM Granite-3.1: attention_multiplier (e.g. 1/128 = 0.0078125).
    Google Gemma-2 / Gemma-3: query_pre_attn_scalar ** -0.5 (e.g. 1/sqrt(256) or 1/sqrt(168)).
    """
    am = getattr(tc, "attention_multiplier", None)
    if am is not None:
        return float(am)
    qpas = getattr(tc, "query_pre_attn_scalar", None)
    if qpas is not None and float(qpas) > 0:
        return 1.0 / math.sqrt(float(qpas))
    return 1.0 / math.sqrt(float(D))


def compute_attn_scale_mult(tc, D: int) -> float:
    """Returns multiplier s such that (s * Q) @ K^T / sqrt(D) equals model's native attention scaling.
    Retained for backwards compatibility; prefer passing native FP32 `attn_scale` directly to kernels
    to avoid FP16 dynamic-range loss on Granite-3.1 and non-standard query_pre_attn_scalar models.
    """
    return compute_attn_scale(tc, D) * math.sqrt(float(D))


def get_eos_ids(tok, model) -> set:
    ids = set()
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, (list, tuple)):
            ids.update(int(x) for x in tok.eos_token_id)
        else:
            ids.add(int(tok.eos_token_id))
    gen_eos = getattr(model.generation_config, "eos_token_id", None)
    if gen_eos is not None:
        if isinstance(gen_eos, (list, tuple)):
            ids.update(int(x) for x in gen_eos)
        else:
            ids.add(int(gen_eos))
    for tok_str in ("<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<end_of_turn>", "<|end_of_role|>"):
        tid = tok.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0:
            ids.add(int(tid))
    return ids


@torch.no_grad()
def detect_attn_return_len(model) -> int:
    """Detects whether self_attn.forward returns a 2-tuple or 3-tuple in the installed transformers version."""
    _, layers = get_backbone_and_layers(model)
    attn0 = layers[0].self_attn
    orig_fwd = attn0.forward
    ret_len = [2]

    def _probe(*args, **kwargs):
        out = orig_fwd(*args, **kwargs)
        if isinstance(out, tuple):
            ret_len[0] = len(out)
        return out

    attn0.forward = _probe
    try:
        dummy = torch.tensor([[1, 2]], dtype=torch.long, device="cuda")
        _ = model(input_ids=dummy, use_cache=False)
    finally:
        attn0.forward = orig_fwd
    return ret_len[0]


def load_hf_model(
    model_id: str,
    candidates: Optional[Sequence[str]] = None,
    load_4bit: Optional[bool] = None,
    preferred_dtype: Optional[torch.dtype] = None,
) -> Tuple[Any, Any, str, Dict[str, Any]]:
    """Loads a Hugging Face causal LM (Qwen2, Llama, Mistral, Granite, Gemma-3) in FP16/BF16 or 4-bit NF4."""
    profile = get_device_profile()
    if load_4bit is None:
        load_4bit = recommended_quantization(model_id, profile["vram_gb"])

    cand_list = list(candidates) if candidates else [model_id]
    last_err = None

    for cid in cand_list:
        try:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            vram_before = float(torch.cuda.memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
            t0 = time.perf_counter()
            raw_cfg = AutoConfig.from_pretrained(cid)
            mtype = str(getattr(raw_cfg, "model_type", "")).lower()
            is_gemma3 = "gemma3" in mtype
            use_dtype = preferred_dtype
            if use_dtype is None:
                use_dtype = torch.bfloat16 if ("gemma" in mtype and torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
            tok = AutoTokenizer.from_pretrained(cid)
            if load_4bit:
                from transformers import BitsAndBytesConfig

                qcfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=use_dtype,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                if is_gemma3:
                    from transformers import Gemma3ForConditionalGeneration
                    model = Gemma3ForConditionalGeneration.from_pretrained(
                        cid, quantization_config=qcfg, attn_implementation="sdpa", device_map="cuda"
                    ).eval()
                else:
                    model = AutoModelForCausalLM.from_pretrained(
                        cid, quantization_config=qcfg, attn_implementation="sdpa", device_map="cuda"
                    ).eval()
            else:
                cls = AutoModelForCausalLM
                if is_gemma3:
                    from transformers import Gemma3ForConditionalGeneration
                    cls = Gemma3ForConditionalGeneration
                try:
                    model = cls.from_pretrained(
                        cid, dtype=use_dtype, attn_implementation="sdpa", device_map="cuda"
                    ).eval()
                except TypeError:
                    model = cls.from_pretrained(
                        cid, torch_dtype=use_dtype, attn_implementation="sdpa", device_map="cuda"
                    ).eval()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            load_sec = time.perf_counter() - t0
            vram_after = float(torch.cuda.memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
            tc = get_text_config(model)
            _, layers = get_backbone_and_layers(model)
            Hq = int(tc.num_attention_heads)
            Hkv = int(getattr(tc, "num_key_value_heads", Hq))
            D = int(getattr(tc, "head_dim", None) or (tc.hidden_size // Hq))
            n_layers = len(layers)
            sliding_windows = [get_layer_sliding_window(ly, tc) for ly in layers]
            global_layers = [i for i, sw in enumerate(sliding_windows) if sw is None]
            meta = {
                "model_id": cid,
                "model_type": mtype,
                "dtype": str(use_dtype).replace("torch.", ""),
                "load_4bit": bool(load_4bit),
                "load_sec": float(load_sec),
                "model_weights_vram_gb": max(0.0, vram_after - vram_before),
                "n_layers": n_layers,
                "n_global_layers": len(global_layers),
                "n_sliding_layers": n_layers - len(global_layers),
                "sliding_windows": sliding_windows,
                "Hq": Hq,
                "Hkv": Hkv,
                "GRP": Hq // Hkv,
                "D": D,
                "attn_scale": compute_attn_scale(tc, D),
                "attn_scale_mult": compute_attn_scale_mult(tc, D),
                "max_position_embeddings": int(getattr(tc, "max_position_embeddings", 0) or 0),
                "eos_ids": get_eos_ids(tok, model),
                "attn_ret_len": detect_attn_return_len(model),
            }
            return model, tok, cid, meta
        except Exception as e:
            last_err = e
            continue

    raise RuntimeError(f"Failed to load any candidate in {cand_list}: {last_err}")


def _alloc_static_kv_pair(K_src: torch.Tensor, V_src: torch.Tensor, slack: int) -> Tuple[str, torch.Tensor, torch.Tensor, int]:
    """Allocates zero-copy static decode KV buffers of shape (Hkv, L_base + slack, D)."""
    Hkv, L_base, D = K_src.shape
    Kb = torch.empty((Hkv, L_base + slack, D), dtype=torch.float16, device=K_src.device)
    Vb = torch.empty((Hkv, L_base + slack, D), dtype=torch.float16, device=V_src.device)
    Kb[:, :L_base, :].copy_(K_src)
    Vb[:, :L_base, :].copy_(V_src)
    return ("exact_static", Kb, Vb, int(L_base))


@torch.no_grad()
def compact_base_kv_inplace(base_K: List[torch.Tensor], base_V: List[torch.Tensor], L_pre: int) -> None:
    """Trims slack-padded static KV buffers down to exact contiguous (Hkv, L_pre, D) one layer at a time.
    Preserves shorter sliding-window layers (shape[1] < L_pre, e.g. Gemma-3 sw=1024) unchanged."""
    for li in range(len(base_K)):
        if base_K[li].shape[1] > L_pre or not base_K[li].is_contiguous():
            base_K[li] = base_K[li][:, : min(int(base_K[li].shape[1]), L_pre), :].contiguous()
        if base_V[li].shape[1] > L_pre or not base_V[li].is_contiguous():
            base_V[li] = base_V[li][:, : min(int(base_V[li].shape[1]), L_pre), :].contiguous()


@torch.no_grad()
def prefill_and_capture(
    model,
    input_ids: torch.Tensor,
    prefill_chunk: int = 4096,
    W_obs: int = 32,
    tail_slack: int = 64,
    holdout_last_token: bool = True,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], int]:
    """Chunked prefill returning per-layer FP16 (K, V) with pre-allocated tail_slack
    (so Exact_FP16_FA2 runs with ZERO torch.cat copies), observation queries q_obs, and seed token.

    When holdout_last_token=True (Round-2 Codex fix), prefills input_ids[:, :-1] and returns
    last_prompt_tok = input_ids[0, -1] so every method independently generates its own first_tok.
    """
    tc = get_text_config(model)
    _, layers = get_backbone_and_layers(model)
    n_layers = len(layers)
    Hq = int(tc.num_attention_heads)
    Hkv = int(getattr(tc, "num_key_value_heads", Hq))
    D = int(getattr(tc, "head_dim", None) or (tc.hidden_size // Hq))
    if holdout_last_token and input_ids.shape[1] > 1:
        pre_ids = input_ids[:, :-1]
        seed_tok = int(input_ids[0, -1].item())
    else:
        pre_ids = input_ids
        seed_tok = -1
    L_prompt = int(pre_ids.shape[1])

    q_obs_list: List[Optional[torch.Tensor]] = [None] * n_layers
    obs_start = max(0, L_prompt - W_obs)
    orig_fwds = [layer.self_attn.forward for layer in layers]

    cur_chunk_end = [0]

    def _make_capture(li: int, orig_fn: Callable):
        def _fwd(*args, **kwargs):
            hidden_states = args[0] if len(args) > 0 else kwargs["hidden_states"]
            position_embeddings = args[1] if len(args) > 1 else kwargs.get("position_embeddings", None)
            bsz, seq_len, _ = hidden_states.shape
            pos_ids = kwargs.get("position_ids", None)
            end_pos = int(pos_ids[0, -1].item()) if pos_ids is not None else (cur_chunk_end[0] - 1)
            if end_pos >= obs_start:
                sa = layers[li].self_attn
                q_proj = sa.q_proj(hidden_states).view(bsz, seq_len, Hq, D).transpose(1, 2)
                if hasattr(sa, "q_norm") and sa.q_norm is not None:
                    q_proj = sa.q_norm(q_proj)
                if position_embeddings is not None:
                    cos, sin = position_embeddings
                    q_proj, _ = apply_rotary_pos_emb_universal(q_proj, q_proj, cos, sin)
                take = min(W_obs, seq_len)
                qn = q_proj[0, :, -take:, :].half().contiguous()
                if q_obs_list[li] is None:
                    q_obs_list[li] = qn
                else:
                    q_obs_list[li] = torch.cat([q_obs_list[li], qn], dim=1)[:, -W_obs:, :].contiguous()
            return orig_fn(*args, **kwargs)
        return _fwd

    for li, layer in enumerate(layers):
        layer.self_attn.forward = _make_capture(li, orig_fwds[li])

    past_key_values = None
    last_logits = None
    try:
        for s in range(0, L_prompt, prefill_chunk):
            e = min(L_prompt, s + prefill_chunk)
            cur_chunk_end[0] = e
            chunk_ids = pre_ids[:, s:e]
            pos = torch.arange(s, e, device=input_ids.device, dtype=torch.long).unsqueeze(0)
            out = model(input_ids=chunk_ids, position_ids=pos, past_key_values=past_key_values, use_cache=True)
            past_key_values = out.past_key_values
            last_logits = out.logits[:, -1, :]
    finally:
        for li, layer in enumerate(layers):
            layer.self_attn.forward = orig_fwds[li]

    if seed_tok < 0:
        seed_tok = int(torch.argmax(last_logits[0]).item())

    base_K: List[torch.Tensor] = []
    base_V: List[torch.Tensor] = []
    for li in range(n_layers):
        if hasattr(past_key_values, "key_cache"):
            ks = past_key_values.key_cache[li][0].half()
            vs = past_key_values.value_cache[li][0].half()
            try:
                past_key_values.key_cache[li] = None
                past_key_values.value_cache[li] = None
            except Exception:
                pass
        elif hasattr(past_key_values, "layers"):
            ks = past_key_values.layers[li].keys[0].half()
            vs = past_key_values.layers[li].values[0].half()
            try:
                past_key_values.layers[li].keys = None
                past_key_values.layers[li].values = None
            except Exception:
                pass
        else:
            ks = past_key_values[li][0][0].half()
            vs = past_key_values[li][1][0].half()
        ks_len = int(ks.shape[1])
        if tail_slack > 0:
            kb = torch.empty((Hkv, ks_len + tail_slack, D), dtype=torch.float16, device=ks.device)
            vb = torch.empty((Hkv, ks_len + tail_slack, D), dtype=torch.float16, device=vs.device)
            kb[:, :ks_len, :].copy_(ks)
            vb[:, :ks_len, :].copy_(vs)
            base_K.append(kb)
            base_V.append(vb)
        else:
            base_K.append(ks.contiguous())
            base_V.append(vs.contiguous())
        del ks, vs

    del past_key_values
    return base_K, base_V, q_obs_list, seed_tok


@torch.no_grad()
def build_layer_caches(
    ext,
    method: str,
    base_K: List[torch.Tensor],
    base_V: List[torch.Tensor],
    q_obs_list: List[torch.Tensor],
    L_pre: Optional[int] = None,
    tail_slack: int = 64,
    quest_skip_layers: int = 2,
    sliding_windows: Optional[List[Optional[int]]] = None,
    attn_scale_mult: float = 1.0,
    attn_scale: Optional[float] = None,
):
    """Builds per-layer method-specific KV caches on GPU with zero-copy static SDPA buffers,
    exact sliding-window handling (e.g. Gemma-3 local layers), native FP32 attn_scale,
    and Quest skip_first_n_layers=2."""
    n_layers = len(base_K)
    caches = []
    for li in range(n_layers):
        K_raw, V_raw = base_K[li], base_V[li]
        D_li = int(K_raw.shape[2])
        eff_scale = (
            float(attn_scale)
            if (attn_scale is not None and attn_scale > 0.0)
            else (float(attn_scale_mult) / math.sqrt(float(D_li)))
        )
        sw = sliding_windows[li] if (sliding_windows is not None and li < len(sliding_windows)) else None
        if sw is not None:
            L_raw = int(K_raw.shape[1])
            L_use = min(L_raw, int(L_pre)) if L_pre is not None else L_raw
            keep = min(L_use, int(sw))
            s0 = max(0, L_use - keep)
            _, Kb, Vb, L_b = _alloc_static_kv_pair(K_raw[:, s0:L_use, :], V_raw[:, s0:L_use, :], tail_slack)
            caches.append(("sliding_static", Kb, Vb, L_b, int(sw)))
            continue
        L_l = int(L_pre) if L_pre is not None else int(K_raw.shape[1])
        has_slack = int(K_raw.shape[1]) >= L_l + max(1, tail_slack // 2)
        if method == "Exact_FP16_FA2":
            if has_slack:
                caches.append(("exact_static", K_raw, V_raw, L_l))
            else:
                caches.append(_alloc_static_kv_pair(K_raw[:, :L_l, :], V_raw[:, :L_l, :], tail_slack))
        elif method == "Quest_10pct":
            if li < quest_skip_layers:
                if has_slack:
                    caches.append(("exact_static", K_raw, V_raw, L_l))
                else:
                    caches.append(_alloc_static_kv_pair(K_raw[:, :L_l, :], V_raw[:, :L_l, :], tail_slack))
            else:
                K_l = K_raw if (K_raw.shape[1] == L_l and K_raw.is_contiguous()) else K_raw[:, :L_l, :].contiguous()
                V_l = V_raw if (V_raw.shape[1] == L_l and V_raw.is_contiguous()) else V_raw[:, :L_l, :].contiguous()
                kmin, kmax, npg = build_quest_cache_gpu(K_l, P=16)
                kp = max(4, min(npg, int(round(npg * 0.10))))
                caches.append((K_l, V_l, kmin, kmax, kp))
        elif method == "KIVI_2bit":
            K_l = K_raw if (K_raw.shape[1] == L_l and K_raw.is_contiguous()) else K_raw[:, :L_l, :].contiguous()
            V_l = V_raw if (V_raw.shape[1] == L_l and V_raw.is_contiguous()) else V_raw[:, :L_l, :].contiguous()
            caches.append(build_kivi2_cache_gpu(ext, K_l, V_l, R_res=128))
        elif method == "ShadowKV_SVD":
            K_l = K_raw if (K_raw.shape[1] == L_l and K_raw.is_contiguous()) else K_raw[:, :L_l, :].contiguous()
            V_l = V_raw if (V_raw.shape[1] == L_l and V_raw.is_contiguous()) else V_raw[:, :L_l, :].contiguous()
            klr, vr = build_shadowkv_cache_gpu(K_l, rank=64)
            caches.append((K_l, V_l, klr, vr))
        elif method == "SnapKV_10pct":
            qo = q_obs_list[li]
            ksn, vsn = build_snapkv_cache_gpu(
                K_raw[:, :L_l, :],
                V_raw[:, :L_l, :],
                qo,
                frac=0.10,
                n_sink=4,
                n_local=512,
                pool_k=7,
                attn_scale=eff_scale,
            )
            caches.append(_alloc_static_kv_pair(ksn, vsn, tail_slack))
            del ksn, vsn
        elif method == "StreamingLLM":
            kst, vst = build_streamingllm_cache_gpu(K_raw[:, :L_l, :], V_raw[:, :L_l, :], n_sink=4, n_local=1024)
            caches.append(_alloc_static_kv_pair(kst, vst, tail_slack))
            del kst, vst
        elif method in ("PopKV_Flat2bit", "OURS_V3.2_Fast", "OURS_V3.2_HighAcc"):
            K_l = K_raw if (K_raw.shape[1] == L_l and K_raw.is_contiguous()) else K_raw[:, :L_l, :].contiguous()
            V_l = V_raw if (V_raw.shape[1] == L_l and V_raw.is_contiguous()) else V_raw[:, :L_l, :].contiguous()
            caches.append(build_v3_cache_gpu(ext, K_l, V_l, page_size=64, clip_q=0.998, keep_kv_on_gpu=True))
        else:
            raise ValueError(f"Unknown method: {method}")
    return caches


@torch.no_grad()
def generate_with_method(
    ext,
    model,
    tok,
    meta: Dict[str, Any],
    method: str,
    caches: list,
    L_prompt: int,
    seed_tok: int,
    max_new_tokens: int = 24,
    holdout_last_token: bool = True,
) -> Dict[str, Any]:
    """Runs greedy decoding using the selected KV-cache method across all layers.

    When holdout_last_token=True, L_prompt is L_full - 1 and seed_tok is input_ids[0, -1],
    so every method independently predicts its own first output token through its patched
    attention kernel. Static KV buffers ('exact_static') write in-place with ZERO torch.cat.
    """
    n_layers = meta["n_layers"]
    Hq, Hkv, D = meta["Hq"], meta["Hkv"], meta["D"]
    eos_ids = meta["eos_ids"]
    attn_ret_len = meta["attn_ret_len"]
    attn_scale = float(meta.get("attn_scale", float(meta.get("attn_scale_mult", 1.0)) / math.sqrt(float(D))))
    use_explicit_scale = abs(attn_scale - (1.0 / math.sqrt(float(D)))) > 1e-7
    step_scale = attn_scale if use_explicit_scale else None
    _, layers = get_backbone_and_layers(model)

    sm_cnt = torch.cuda.get_device_properties(0).multi_processor_count
    nch = max(4, min(64, (sm_cnt // Hkv) * 2))
    q_sp = max(4, min(64, (sm_cnt // Hq) * 2 if Hq <= sm_cnt else 4))

    max_tail = max_new_tokens + 6
    tail_K = [torch.empty((Hkv, max_tail, D), dtype=torch.float16, device="cuda") for _ in range(n_layers)]
    tail_V = [torch.empty((Hkv, max_tail, D), dtype=torch.float16, device="cuda") for _ in range(n_layers)]
    tail_len = [0] * n_layers
    ev_pairs: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []

    orig_fwds = [layer.self_attn.forward for layer in layers]

    def _make_decode_fwd(li: int):
        sa = layers[li].self_attn
        c_li = caches[li]
        is_static = isinstance(c_li, tuple) and len(c_li) in (4, 5) and c_li[0] in ("exact_static", "sliding_static")
        has_qnorm = hasattr(sa, "q_norm") and sa.q_norm is not None
        has_knorm = hasattr(sa, "k_norm") and sa.k_norm is not None

        def _fwd(*args, **kwargs):
            hidden_states = args[0] if len(args) > 0 else kwargs["hidden_states"]
            position_embeddings = args[1] if len(args) > 1 else kwargs.get("position_embeddings", None)
            bsz, seq_len, _ = hidden_states.shape
            q = sa.q_proj(hidden_states).view(bsz, seq_len, Hq, D).transpose(1, 2)
            k = sa.k_proj(hidden_states).view(bsz, seq_len, Hkv, D).transpose(1, 2)
            v = sa.v_proj(hidden_states).view(bsz, seq_len, Hkv, D).transpose(1, 2)
            if has_qnorm:
                q = sa.q_norm(q)
            if has_knorm:
                k = sa.k_norm(k)
            if position_embeddings is not None:
                cos, sin = position_embeddings
                q, k = apply_rotary_pos_emb_universal(q, k, cos, sin)

            nt = tail_len[li]
            k_h = k[0].half()
            v_h = v[0].half()
            if is_static:
                K_buf, V_buf, L_base = c_li[1], c_li[2], c_li[3]
                K_buf[:, L_base + nt : L_base + nt + seq_len, :] = k_h
                V_buf[:, L_base + nt : L_base + nt + seq_len, :] = v_h
            else:
                tail_K[li][:, nt : nt + seq_len, :] = k_h
                tail_V[li][:, nt : nt + seq_len, :] = v_h
            tail_len[li] = nt + seq_len

            q2 = q[0, :, -1, :].half().contiguous()

            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            o2 = run_method_step(
                ext,
                method,
                q2,
                c_li,
                tail_K[li],
                tail_V[li],
                tail_len[li],
                Hq,
                Hkv,
                D,
                nch,
                q_sp,
                L_prompt,
                layer_idx=li,
                attn_scale=step_scale,
            )
            e1.record()
            ev_pairs.append((e0, e1))

            o_proj = sa.o_proj(o2.to(hidden_states.dtype).view(1, 1, Hq * D))
            if attn_ret_len == 3:
                return o_proj, None, None
            return o_proj, None

        return _fwd

    for li, layer in enumerate(layers):
        layer.self_attn.forward = _make_decode_fwd(li)

    gen_ids: List[int] = [] if holdout_last_token else [seed_tok]
    n_steps_target = max_new_tokens if holdout_last_token else (max_new_tokens - 1)
    cur_pos = L_prompt
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_fwd_steps = 0
    try:
        cur_tok = seed_tok
        for _ in range(n_steps_target):
            if (not holdout_last_token or n_fwd_steps > 0) and cur_tok in eos_ids:
                break
            inp = torch.tensor([[cur_tok]], dtype=torch.long, device="cuda")
            pos = torch.tensor([[cur_pos]], dtype=torch.long, device="cuda")
            out = model(input_ids=inp, position_ids=pos, use_cache=False)
            cur_tok = int(torch.argmax(out.logits[0, -1]).item())
            n_fwd_steps += 1
            cur_pos += 1
            if cur_tok in eos_ids:
                break
            gen_ids.append(cur_tok)
    finally:
        for li, layer in enumerate(layers):
            layer.self_attn.forward = orig_fwds[li]

    torch.cuda.synchronize()
    dur_s = max(1e-6, time.perf_counter() - t0)
    attn_ms_total = sum(float(e0.elapsed_time(e1)) for e0, e1 in ev_pairs)
    n_steps = max(1, n_fwd_steps)
    text = tok.decode(gen_ids, skip_special_tokens=True).strip()
    return {
        "text": text,
        "n_tokens": len(gen_ids),
        "n_steps": n_steps,
        "method_generated_first_tok": bool(holdout_last_token),
        "e2e_tok_s": float(n_steps / dur_s),
        "e2e_ms_per_tok": float((dur_s * 1000.0) / n_steps),
        "attn_ms_per_tok": float(attn_ms_total / n_steps),
    }
