"""Review competitors: SparQ, FIER and HashAttention against Exact FA2 and OURS Fast / High-Acc.

Reuses the decisive 5-architecture harness unchanged for model loading, prompts, tasks, prefill, decoding, scoring,
telemetry sampling, resume and saving. Only the per-task method list changes. The three review methods keep the
full fp16 KV cache on the GPU (that is how all three papers run them), so a context whose fp16 KV does not fit in
VRAM is recorded as not runnable for every method in this file. OURS beyond-VRAM results come from the main lanes.

  python3 benchmarks/gpu_competitors_review.py --profile a100 --models llama8b --ctxs 16K,32K \
      --out results/review_a100.json [--hash-weights-dir hash_weights] [--budget 2048] [--resume]

HashAttention needs trained mappings per model (hash_weights/<short_key>.pt from benchmarks/hashattn_train.py).
When a model has no weights file, HashAttention is recorded as NOT_AVAILABLE_NO_WEIGHTS. It is never replaced by
an untrained hash.
"""
import gc
import json
import os
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import gpu_5arch_fp16_decisive as H  # noqa: E402
import bitplane_attn.hf_runner as HR  # noqa: E402
from bitplane_attn import review_methods as RM  # noqa: E402

REVIEW_ALL = ["Exact_FP16_FA2", "SparQ", "FIER", "HashAttention", "OURS_V3.2_Fast", "OURS_V3.2_HighAcc"]
STATE = {"hash_dir": None, "hash_cache": {}, "cfg": dict(RM.REVIEW_DEFAULTS), "only_hash": False}

# generate_with_method looks up run_method_step in hf_runner's globals, so this routes the three review caches
# to their own decode step and leaves every other method on the original path.
HR.run_method_step = RM.make_step(HR.run_method_step)
_orig_tel = H.compute_method_telemetry


def _tel(method, **kw):
    if method in RM.REVIEW_METHODS:
        return RM.review_method_telemetry(method, cfg=STATE["cfg"], **kw)
    return _orig_tel(method=method, **kw)


H.compute_method_telemetry = _tel
H.ALL_METHODS = list(REVIEW_ALL)          # summaries and OOM records cover exactly this file's methods


def _hash_weights(short_key: str):
    if short_key in STATE["hash_cache"]:
        return STATE["hash_cache"][short_key]
    w = None
    if STATE["hash_dir"]:
        p = pathlib.Path(STATE["hash_dir"]) / f"{short_key}.pt"
        if p.is_file():
            w = RM.load_hash_weights(str(p))
    STATE["hash_cache"] = {short_key: w}  # keep only the current model's weights on the GPU
    return w


def _not_runnable(status, reason, est_gb, need_gb, vram_gb):
    return {m: H.make_oom_record(status=status, est_kv_gb=est_gb, required_vram_gb=need_gb, vram_gb=vram_gb, reason=reason)
            for m in REVIEW_ALL}


def _mode_b_task(ext, model, tok, meta, spec, mode_info, tname, gold, prompt_ids, n_gen, prefill_chunk_uva,
                 vram_gb, host_ram_gb, fa2_oom_note=""):
    L_pre = len(prompt_ids) - 1
    reason = ("full fp16 KV cache does not fit in VRAM. SparQ, FIER and HashAttention keep the full KV on the GPU "
              "and have no offload path, so this context is outside their design. " + fa2_oom_note)[:300]
    return {"L_actual": len(prompt_ids), "L_pre": L_pre, "mode_used": "not_runnable_kv_exceeds_vram", "gold": gold,
            "methods": _not_runnable("OOM_VRAM", reason, mode_info["fp16_kv_gb"],
                                     mode_info["weights_gb"] + mode_info["fp16_kv_gb"], vram_gb)}


def _mode_a_task(ext, model, tok, meta, spec, mode_info, tname, gold, prompt_ids, n_gen, prefill_chunk_uva,
                 vram_gb, host_ram_gb, use_legacy_prefill=False):
    L_act = len(prompt_ids)
    L_pre = L_act - 1
    tail_slack = max(36, n_gen + 16)
    sm75 = H.is_pre_ampere_gpu()
    kv_tile = 8192 if sm75 else 16384
    init_chunk = H.adaptive_prefill_chunk(L_act, is_sm75=sm75, mode_b=False)
    ladder = []
    for c in (init_chunk, 2048, 1024, 512, 256, 128):
        if c <= init_chunk and c not in ladder:
            ladder.append(c)
    inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
    base_K = base_V = q_obs = None
    seed_tok, prefill_s, last_err, pf_name = -1, 0.0, "", "lowmem_model_backbone"
    for pf_c in ladder:
        try:
            gc.collect()
            torch.cuda.empty_cache()
            t0 = time.perf_counter()
            base_K, base_V, q_obs, seed_tok, sdpa_b = H.prefill_in_vram_lowmem(
                model, inp, meta, prefill_chunk=pf_c, kv_tile=kv_tile, W_obs=32, tail_slack=tail_slack,
                holdout_last_token=True)
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - t0
            pf_name = f"lowmem_model_backbone:{sdpa_b}"
            break
        except torch.cuda.OutOfMemoryError as exc:
            last_err = str(exc)[:180]
            base_K = base_V = q_obs = None
    del inp
    gc.collect()
    torch.cuda.empty_cache()
    if base_K is None:
        out = _mode_b_task(ext, model, tok, meta, spec, mode_info, tname, gold, prompt_ids, n_gen, prefill_chunk_uva,
                           vram_gb, host_ram_gb, fa2_oom_note=f"In-VRAM prefill OOM: {last_err}")
        out["oom_prefill"] = True
        return out

    rows, fa2_ref = {}, None
    est = H.estimate_kv_footprints_gb(int(meta.get("n_global_layers", meta["n_layers"])), meta["Hkv"], meta["D"], L_pre,
                                      hidden_size=spec["hidden_size"])

    def _record(m, caches, g, hw, bms, gpu_b, cmp_b, backend, s1=0.0, ex=0.0):
        nonlocal fa2_ref
        if m == "Exact_FP16_FA2":
            fa2_ref = g["text"][:240]
        rec = H._format_method_task_record(
            method=m, tname=tname, gold=gold, g=g, hw_summary=hw.summary, prefill_s=prefill_s, build_ms=bms,
            gpu_kv_b=gpu_b, compact_kv_b=cmp_b, cpu_kv_b=0, meta=meta, L_pre=L_pre, exec_backend=backend,
            s1_frac=s1, ex_frac=ex, fa2_text_ref=fa2_ref)
        if m in RM.REVIEW_METHODS:
            rec["review_method_config"] = dict(STATE["cfg"])
        rows[m] = rec

    def _fail(m, exc):
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            rows[m] = H.make_oom_record(status="OOM_VRAM", est_kv_gb=est["fp16_kv_gb"],
                                        required_vram_gb=mode_info["weights_gb"] + est["fp16_kv_gb"], vram_gb=vram_gb,
                                        reason=str(exc)[:180])
        else:
            rows[m] = {"oom": False, "status": "ERROR", "error": f"{type(exc).__name__}: {str(exc)[:200]}"}

    exact = None
    # 1. Exact FA2 on zero-copy static buffers (same as the main harness)
    try:
        tb = time.perf_counter()
        exact = HR.build_layer_caches(ext, "Exact_FP16_FA2", base_K, base_V, q_obs, L_pre=L_pre, tail_slack=tail_slack,
                                      quest_skip_layers=2, sliding_windows=meta.get("sliding_windows"),
                                      attn_scale=meta.get("attn_scale"))
        torch.cuda.synchronize()
        bms = (time.perf_counter() - tb) * 1000.0
        gpu_b, _ = H.split_device_bytes(exact)
        with H.HardwareTelemetrySampler(interval_sec=0.10) as hw:
            g = HR.generate_with_method(ext, model, tok, meta, "Exact_FP16_FA2", exact, L_pre, seed_tok,
                                        max_new_tokens=n_gen, holdout_last_token=True)
        _record("Exact_FP16_FA2", exact, g, hw, bms, gpu_b, gpu_b, "in_vram_zero_copy")
    except Exception as exc:  # noqa: BLE001
        _fail("Exact_FP16_FA2", exc)

    # 2. Review methods, built on views of the same prefill KV
    for m in RM.REVIEW_METHODS:
        if STATE["only_hash"] and m != "HashAttention":
            continue
        if exact is None:
            rows[m] = {"oom": False, "status": "ERROR", "error": "exact base caches unavailable"}
            continue
        hw_w = None
        if m == "HashAttention":
            hw_w = _hash_weights(spec["short_key"])
            if hw_w is None:
                rows[m] = {"oom": False, "status": "NOT_AVAILABLE_NO_WEIGHTS",
                           "error": f"no trained HashAttention mappings for {spec['short_key']} (not substituted)"}
                continue
        caches = None
        try:
            tb = time.perf_counter()
            caches = RM.build_review_caches(exact, m, meta["Hq"], cfg=STATE["cfg"], hash_weights=hw_w)
            torch.cuda.synchronize()
            bms = (time.perf_counter() - tb) * 1000.0
            extra = RM.review_cache_bytes(caches)
            gpu_b, _ = H.split_device_bytes(exact)
            with H.HardwareTelemetrySampler(interval_sec=0.10) as hw:
                g = HR.generate_with_method(ext, model, tok, meta, m, caches, L_pre, seed_tok,
                                            max_new_tokens=n_gen, holdout_last_token=True)
            _record(m, caches, g, hw, bms, gpu_b + extra, gpu_b + extra, "in_vram_pytorch_reference")
        except Exception as exc:  # noqa: BLE001
            _fail(m, exc)
        finally:
            del caches
            gc.collect()
            torch.cuda.empty_cache()

    del exact
    gc.collect()
    torch.cuda.empty_cache()
    HR.compact_base_kv_inplace(base_K, base_V, L_pre)

    # 3. OURS Fast and High-Acc, sharing one index build (same as the main harness)
    shared, shared_ms = None, 0.0
    for m in (() if STATE["only_hash"] else ("OURS_V3.2_Fast", "OURS_V3.2_HighAcc")):
        try:
            if shared is None:
                tb = time.perf_counter()
                shared = HR.build_layer_caches(ext, m, base_K, base_V, q_obs, L_pre=L_pre, tail_slack=tail_slack,
                                               quest_skip_layers=2, sliding_windows=meta.get("sliding_windows"),
                                               attn_scale=meta.get("attn_scale"))
                torch.cuda.synchronize()
                shared_ms = (time.perf_counter() - tb) * 1000.0
            gpu_b, _ = H.split_device_bytes(shared)
            cmp_b = sum(H._v3_compact_bytes_1l_dict(bc, False, meta["Hkv"], meta["D"], L_pre)
                        if isinstance(bc, dict) else H.split_device_bytes(bc)[0] for bc in shared)
            with H.HardwareTelemetrySampler(interval_sec=0.10) as hw:
                g = HR.generate_with_method(ext, model, tok, meta, m, shared, L_pre, seed_tok,
                                            max_new_tokens=n_gen, holdout_last_token=True)
            s1, ex = H.probe_v3_stats_mode_a(ext, m, shared, q_obs, meta["Hkv"], L_pre, attn_scale=meta.get("attn_scale"))
            _record(m, shared, g, hw, shared_ms, gpu_b, cmp_b, "in_vram_shared_base", s1, ex)
        except Exception as exc:  # noqa: BLE001
            _fail(m, exc)
    del shared, base_K, base_V, q_obs
    gc.collect()
    torch.cuda.empty_cache()
    return {"L_actual": L_act, "L_pre": L_pre, "prefill_sec": round(prefill_s, 3), "prefill_backend": pf_name,
            "mode_used": "in_vram_zero_copy", "gold": gold, "methods": rows}


H._run_mode_a_task = _mode_a_task
H._run_mode_b_task = _mode_b_task

_orig_mode_c = H.build_mode_c_context_record


def _mode_c(mode_info):
    """Host-RAM-exceeded context. The harness only knows memory estimates for its own methods, so build the record
    for those, then give each review method the FA2 record: they keep the full fp16 KV on the GPU, so the same
    OOM_VRAM verdict and fp16 KV estimate apply."""
    saved = list(H.ALL_METHODS)
    H.ALL_METHODS = [m for m in saved if m not in RM.REVIEW_METHODS]
    try:
        rec = _orig_mode_c(mode_info)
    finally:
        H.ALL_METHODS = saved
    ref = rec["summary"]["Exact_FP16_FA2"]
    for m in RM.REVIEW_METHODS:
        if m in saved:
            r = dict(ref)
            r["status"] = "OOM_VRAM"
            r["reason"] = ("full fp16 KV cache exceeds VRAM and host RAM. " + m + " keeps the full KV on the GPU and "
                           "has no offload path. " + str(ref.get("reason", "")))[:400]
            rec["summary"][m] = r
    rec["summary"] = {m: rec["summary"][m] for m in saved}
    return rec


H.build_mode_c_context_record = _mode_c

_orig_write = H.atomic_write_json


def _write(path, obj):
    if isinstance(obj, dict) and "models" in obj:
        obj.setdefault("review_protocol", {
            "methods": REVIEW_ALL,
            "config": dict(STATE["cfg"]),
            "hash_weights_dir": STATE["hash_dir"],
            "only_hash": STATE["only_hash"],
            "notes": RM.__doc__.strip(),
        })
    return _orig_write(path, obj)


H.atomic_write_json = _write


def main():
    ap = H.build_arg_parser()
    ap.add_argument("--hash-weights-dir", default=None)
    ap.add_argument("--budget", type=int, default=RM.REVIEW_DEFAULTS["budget"])
    ap.add_argument("--only-hash", action="store_true",
                    help="run only Exact FA2 (reference) and HashAttention, for the late HashAttention lanes")
    args = ap.parse_args()
    global REVIEW_ALL
    if args.only_hash:
        STATE["only_hash"] = True
        REVIEW_ALL = ["Exact_FP16_FA2", "HashAttention"]
        H.ALL_METHODS = list(REVIEW_ALL)
    if not args.profile or not args.out:
        ap.error("--profile and --out are required")
    STATE["hash_dir"] = args.hash_weights_dir
    STATE["cfg"]["budget"] = int(args.budget)
    ns = {k: v for k, v in vars(args).items() if k not in ("hash_weights_dir", "budget", "only_hash")}
    H.run_sweep(type(args)(**ns))


if __name__ == "__main__":
    main()
