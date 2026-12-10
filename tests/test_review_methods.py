"""Checks the three review methods against slow, literal reference implementations. Runs on CPU.
python3 tests/test_review_methods.py
"""
import math
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from bitplane_attn import review_methods as R  # noqa: E402

torch.manual_seed(0)
FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}")
    if not ok:
        FAILS.append(name)


def exact_full(q, K, V, tk, tv, nt, scale):
    """Dense attention over prompt plus tail, per query head with GQA."""
    Hq, D = q.shape
    Hkv = K.shape[0]
    g = Hq // Hkv
    Kc = torch.cat([K, tk[:, :nt]], 1).float()
    Vc = torch.cat([V, tv[:, :nt]], 1).float()
    out = []
    for h in range(Hq):
        w = torch.softmax(Kc[h // g] @ q[h].float() * scale, -1)
        out.append(w @ Vc[h // g])
    return torch.stack(out)


def attend_idx(q, K, V, tk, tv, nt, scale, sel_per_head):
    """Dense attention restricted to the given prompt tokens per query head, plus every tail token."""
    Hq, D = q.shape
    Hkv = K.shape[0]
    g = Hq // Hkv
    out = []
    for h in range(Hq):
        idx = torch.as_tensor(sorted(set(int(i) for i in sel_per_head[h])))
        Kc = torch.cat([K[h // g, idx], tk[h // g, :nt]], 0).float()
        Vc = torch.cat([V[h // g, idx], tv[h // g, :nt]], 0).float()
        w = torch.softmax(Kc @ q[h].float() * scale, -1)
        out.append(w @ Vc)
    return torch.stack(out)


def setup(Hq=8, Hkv=2, L=3000, D=64, nt=5):
    q = torch.randn(Hq, D)
    K = torch.randn(Hkv, L, D)
    V = torch.randn(Hkv, L, D)
    K[:, 100:110] += 2.5 * q.view(Hkv, Hq // Hkv, D).mean(1, keepdim=True)   # a few strongly relevant tokens
    tk = torch.randn(Hkv, 16, D)
    tv = torch.randn(Hkv, 16, D)
    return q, K, V, tk, tv, nt


def sparq_ref(q, K, V, k, r, l, scale):
    """Literal SparQ Algorithm 1 with the Appendix B GQA sharing. Returns selected prompt indices per query head."""
    Hq, D = q.shape
    Hkv, L, _ = K.shape
    g = Hq // Hkv
    sel = []
    for kv in range(Hkv):
        qg = q[kv * g:(kv + 1) * g].float()
        i1 = torch.topk(qg.abs().sum(0), r).indices
        s_sum = torch.zeros(L)
        for j in range(g):
            tau = math.sqrt(D * qg[j, i1].abs().sum() / qg[j].abs().sum())
            logits = (K[kv][:, i1].float() @ qg[j, i1]) / tau * (scale * math.sqrt(D))
            s_sum += torch.softmax(logits, -1)
        m = torch.zeros(L)
        m[L - l:] = 1e9
        i2 = torch.topk(s_sum + m, k).indices
        sel += [i2] * g
    return sel


def fier_ref(q, K, k, gsz):
    """Literal FIER: quantize each 32-token group per channel to 1 bit (min/max, round), dequantize, score, top-k."""
    Hq, D = q.shape
    Hkv, L, _ = K.shape
    g = Hq // Hkv
    G = L // gsz
    Kd = K.clone().float()
    for kv in range(Hkv):
        for gi in range(G):
            blk = K[kv, gi * gsz:(gi + 1) * gsz].float()
            mn, mx = blk.min(0).values, blk.max(0).values
            code = ((blk - mn) / (mx - mn).clamp_min(1e-12)).clamp(0, 1).round()
            # s and z are stored in fp16, as in the paper
            Kd[kv, gi * gsz:(gi + 1) * gsz] = code * (mx - mn).half().float() + mn.half().float()
    n_rem = L - G * gsz
    sel = []
    for h in range(Hq):
        est = Kd[h // g, :G * gsz] @ q[h].float()
        top = torch.topk(est, k - n_rem).indices
        sel.append(torch.cat([top, torch.arange(G * gsz, L)]))
    return sel


def main():
    sc = 1.0 / 8.0
    # 1. budget >= L: every method must equal dense attention (including the decode tail)
    q, K, V, tk, tv, nt = setup(L=1500)
    ref = exact_full(q, K, V, tk, tv, nt, sc)
    cfg = {**R.REVIEW_DEFAULTS, "budget": 4096}
    for name, c in (("SparQ", R.build_sparq_cache(K, V, cfg)), ("FIER", R.build_fier_cache(K, V, cfg))):
        o = R._STEPS[c["kind"]](q, c, tk, tv, nt, 8, 2, 64, sc)
        check(f"{name} equals dense when budget covers all tokens", torch.allclose(o, ref, atol=1e-4), f"max err {(o - ref).abs().max():.2e}")

    # 2. SparQ selection and output vs the literal reference
    q, K, V, tk, tv, nt = setup(L=3000)
    cfg = {**R.REVIEW_DEFAULTS, "budget": 256}
    c = R.build_sparq_cache(K, V, cfg)
    o = R.sparq_step(q, c, tk, tv, nt, 8, 2, 64, sc)
    sel = sparq_ref(q, K, V, k=256, r=16, l=64, scale=sc)
    o_ref = attend_idx(q, K, V, tk, tv, nt, sc, sel)
    check("SparQ matches the literal Algorithm 1", torch.allclose(o, o_ref, atol=1e-4), f"max err {(o - o_ref).abs().max():.2e}")
    ex = exact_full(q, K, V, tk, tv, nt, sc)
    cos = torch.nn.functional.cosine_similarity(o, ex, dim=-1).mean()
    check("SparQ stays close to dense attention", cos > 0.9, f"cosine {cos:.4f}")

    # 3. FIER quantizer and selection vs the literal reference (L not a multiple of 32)
    q, K, V, tk, tv, nt = setup(L=3010)
    cfg = {**R.REVIEW_DEFAULTS, "budget": 256}
    c = R.build_fier_cache(K, V, cfg)
    o = R.fier_step(q, c, tk, tv, nt, 8, 2, 64, sc)
    sel = fier_ref(q, K, k=256, gsz=32)
    o_ref = attend_idx(q, K, V, tk, tv, nt, sc, sel)
    check("FIER matches the literal quantize, dequantize and top-k", torch.allclose(o, o_ref, atol=1e-3), f"max err {(o - o_ref).abs().max():.2e}")
    D_ = K.shape[2]
    check("FIER stores 1 bit per key element", c["codes"].numel() * 8 == K.shape[0] * (K.shape[1] // 32) * 32 * D_)

    # 4. HashAttention: Hamming top-k equals the official +-1 dot-product ranking, sink and recent always kept
    Hq, Hkv, D, L = 8, 2, 64, 3000
    q, K, V, tk, tv, nt = setup(Hq, Hkv, L, D)
    def rand_w():
        return {"w1": torch.randn(Hq, D, 128) * 0.1, "b1": torch.zeros(Hq, 128), "w2": torch.randn(Hq, 128, 128) * 0.1,
                "b2": torch.zeros(Hq, 128), "w3": torch.randn(Hq, 128, 32) * 0.1, "b3": torch.zeros(Hq, 32)}
    Wk, Wq = rand_w(), rand_w()
    cfg = {**R.REVIEW_DEFAULTS, "budget": 512}
    c = R.build_hash_cache(K, V, cfg, Wk, Wq, Hq)
    o = R.hash_step(q, c, tk, tv, nt, Hq, Hkv, D, sc)
    g = Hq // Hkv
    sel = []
    for h in range(Hq):
        def mlp(x, W):
            x = torch.nn.functional.silu(x @ W["w1"][h] + W["b1"][h])
            x = torch.nn.functional.silu(x @ W["w2"][h] + W["b2"][h])
            return x @ W["w3"][h] + W["b3"][h]
        ks = torch.where(mlp(K[h // g], Wk) >= 0, 1.0, -1.0)
        qs = torch.where(mlp(q[h:h + 1], Wq) >= 0, 1.0, -1.0)
        score = (ks @ qs.T).squeeze(1)                  # official baddbmm of sign codes
        mid = score[128:L - 128]
        top = torch.topk(mid, 512 - 256).indices + 128
        sel.append(torch.cat([torch.arange(128), torch.arange(L - 128, L), top]))
    o_ref = attend_idx(q, K, V, tk, tv, nt, sc, sel)
    err = (o - o_ref).abs().max()
    # ties in Hamming distance can swap equal-score tokens, so compare loosely and report
    check("HashAttention matches the official sign-code ranking", err < 5e-2, f"max err {err:.2e}")

    print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
