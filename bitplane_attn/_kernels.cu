#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <climits>
#include <limits>

namespace {

#define BP_MAX_SPIKES 65536
#define BP_SMEM_CAP   2048
#define BP_QBITS 5
#define BP_QMAX  15

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFF, v, off);
    return v;
}

__device__ __forceinline__ void load_half4(const half* ptr, float& a, float& b, float& c, float& d) {
    uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    half2 h0 = *reinterpret_cast<const half2*>(&raw.x);
    half2 h1 = *reinterpret_cast<const half2*>(&raw.y);
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    a = f0.x; b = f0.y; c = f1.x; d = f1.y;
}

struct V3HeadMeta {
    float cshift;
    float qscale;
    float sig2;
    float sig4;
    float thr;
    float m_est;
    int32_t thr_s1_int;
    int32_t exp_cut_int;
    int32_t q_sum3;
    int32_t n_seed;
};

// ============================================================================
// ZERO-TEMP-MEMORY FUSED GPU QUANTIZE + BIT-SLICED PACKING (D=128 & D=256)
// ============================================================================
template<int D_DIM>
__global__ void quantize_pack_bitsliced_kv_kernel(
    const half* __restrict__ K_fp16,   // (Hkv, L, D_DIM)
    const float* __restrict__ mu,      // (Hkv, D_DIM)
    const float* __restrict__ ch_max,  // (Hkv, D_DIM)
    const float* __restrict__ s4,      // (Hkv, D_DIM)
    uint32_t* __restrict__ K0_bits,    // (Hkv, 2*W, L)
    uint32_t* __restrict__ K1_bits,    // (Hkv, 2*W, L)
    int Hkv, int L
) {
    constexpr int W = D_DIM / 32;
    constexpr int W2 = 2 * W;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int t = blockIdx.x * 8 + warp_id;

    __shared__ float s_mu[D_DIM], s_cmax[D_DIM], s_s4[D_DIM];
    if (tid < D_DIM) {
        s_mu[tid]   = mu[(size_t)hkv * D_DIM + tid];
        s_cmax[tid] = ch_max[(size_t)hkv * D_DIM + tid];
        s_s4[tid]   = s4[(size_t)hkv * D_DIM + tid];
    }
    __syncthreads();
    if (t >= L) return;

    const half* row = K_fp16 + ((size_t)hkv * (size_t)L + (size_t)t) * D_DIM;
    const size_t base_out = (size_t)hkv * (size_t)W2 * (size_t)L + (size_t)t;

    #pragma unroll
    for (int w = 0; w < W; ++w) {
        int d = w * 32 + lane;
        float v = __half2float(row[d]);
        int q = (int)floorf((v - s_mu[d] + s_cmax[d]) / s_s4[d]);
        q = max(0, min(15, q));
        uint32_t m0 = __ballot_sync(0xFFFFFFFF, (q >> 3) & 1);
        uint32_t l0 = __ballot_sync(0xFFFFFFFF, (q >> 2) & 1);
        uint32_t m1 = __ballot_sync(0xFFFFFFFF, (q >> 1) & 1);
        uint32_t l1 = __ballot_sync(0xFFFFFFFF, q & 1);
        if (lane == 0) {
            K0_bits[base_out + (size_t)w * (size_t)L]       = m0;
            K0_bits[base_out + (size_t)(w + W) * (size_t)L] = l0;
            K1_bits[base_out + (size_t)w * (size_t)L]       = m1;
            K1_bits[base_out + (size_t)(w + W) * (size_t)L] = l1;
        }
    }
}

template<int D_DIM>
__global__ void build_vbar_kernel(
    const half* __restrict__ V_fp16,
    half* __restrict__ V_bar,
    int Hkv, int L, int page_size, int n_pages
) {
    constexpr int CH = D_DIM / 128;
    const int hkv = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int p = blockIdx.x * 8 + warp_id;
    if (p >= n_pages) return;

    const half* Vh = V_fp16 + (size_t)hkv * (size_t)L * D_DIM;
    float a[CH][4];
    #pragma unroll
    for (int c = 0; c < CH; ++c) { a[c][0] = 0.0f; a[c][1] = 0.0f; a[c][2] = 0.0f; a[c][3] = 0.0f; }

    const size_t base_t = (size_t)p * (size_t)page_size;
    for (int i = 0; i < page_size; ++i) {
        const half* row = Vh + (base_t + (size_t)i) * D_DIM;
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            float v0, v1, v2, v3;
            load_half4(row + c * 128 + lane * 4, v0, v1, v2, v3);
            a[c][0] += v0; a[c][1] += v1; a[c][2] += v2; a[c][3] += v3;
        }
    }
    const float inv_p = 1.0f / (float)page_size;
    half* out_base = V_bar + ((size_t)hkv * (size_t)n_pages + (size_t)p) * D_DIM;
    #pragma unroll
    for (int c = 0; c < CH; ++c) {
        half* out = out_base + c * 128 + lane * 4;
        half2 h0 = __floats2half2_rn(a[c][0] * inv_p, a[c][1] * inv_p);
        half2 h1 = __floats2half2_rn(a[c][2] * inv_p, a[c][3] * inv_p);
        uint2 packed;
        packed.x = *reinterpret_cast<uint32_t*>(&h0);
        packed.y = *reinterpret_cast<uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(out) = packed;
    }
}

// ============================================================================
// V3.2 KERNEL 1: FIXED-68 SEED EXACT FP16 (half2) + 5-BIT SIGNED Q PACK
// ============================================================================
template<int D_DIM>
__global__ void bp_v3_seed_qbit_kernel(
    const half* __restrict__ Q,
    const half* __restrict__ K_src,
    const half* __restrict__ V_src,
    const half* __restrict__ K_samp_src,
    const float* __restrict__ mu,
    const float* __restrict__ s2,
    const float* __restrict__ s4,
    int Hq, int Hkv, int L, int is_seed_compact,
    float tau_spike, float kappa, float attn_scale,
    uint32_t* __restrict__ qbit_out,
    V3HeadMeta* __restrict__ meta_out,
    float* __restrict__ seed_O_out,
    float* __restrict__ seed_Z_out,
    int32_t* __restrict__ n_spikes_out,
    int32_t* __restrict__ n_s1_out
) {
    constexpr int CH = D_DIM / 128;
    constexpr int W  = D_DIM / 32;
    const int hq = blockIdx.x;
    const int hkv = hq / (Hq / Hkv);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float scale = (attn_scale > 0.0f) ? attn_scale : rsqrtf((float)D_DIM);

    __shared__ float s_q[D_DIM], s_qt[D_DIM], s_buf[D_DIM];
    __shared__ int32_t s_qint[D_DIM];
    __shared__ int32_t s_seed_idx[72];
    __shared__ float   s_seed_sc[72], s_samp_sc[64];
    __shared__ float   s_wO[8][D_DIM], s_wZ[8];
    __shared__ float   s_m_est;

    if (tid == 0) { n_spikes_out[hq] = 0; n_s1_out[hq] = 0; }

    float qv  = (tid < D_DIM) ? __half2float(Q[(size_t)hq * D_DIM + tid]) : 0.0f;
    float muv = (tid < D_DIM) ? mu[(size_t)hkv * D_DIM + tid] : 0.0f;
    float s2v = (tid < D_DIM) ? s2[(size_t)hkv * D_DIM + tid] : 0.0f;
    float s4v = (tid < D_DIM) ? s4[(size_t)hkv * D_DIM + tid] : 0.0f;
    float qt  = qv * s2v * 0.5f * scale;
    if (tid < D_DIM) { s_q[tid] = qv; s_qt[tid] = qt; }

    if (tid < D_DIM) s_buf[tid] = muv * qv;
    __syncthreads();
    for (int s = D_DIM / 2; s > 0; s >>= 1) { if (tid < s) s_buf[tid] += s_buf[tid + s]; __syncthreads(); }
    float cshift = s_buf[0] * scale;

    if (tid < D_DIM) { float x = qv * s2v; s_buf[tid] = x * x; }
    __syncthreads();
    for (int s = D_DIM / 2; s > 0; s >>= 1) { if (tid < s) s_buf[tid] += s_buf[tid + s]; __syncthreads(); }
    float sig2 = sqrtf(s_buf[0]) * scale * 0.28867513459f;

    if (tid < D_DIM) { float x = qv * s4v; s_buf[tid] = x * x; }
    __syncthreads();
    for (int s = D_DIM / 2; s > 0; s >>= 1) { if (tid < s) s_buf[tid] += s_buf[tid + s]; __syncthreads(); }
    float sig4 = sqrtf(s_buf[0]) * scale * 0.28867513459f;

    if (tid < D_DIM) s_buf[tid] = fabsf(qt);
    __syncthreads();
    for (int s = D_DIM / 2; s > 0; s >>= 1) { if (tid < s) s_buf[tid] = fmaxf(s_buf[tid], s_buf[tid + s]); __syncthreads(); }
    float qscale = fmaxf(s_buf[0], 1e-9f) / (float)BP_QMAX;

    if (tid < D_DIM) {
        int iv = __float2int_rn(s_qt[tid] / qscale);
        iv = max(-BP_QMAX, min(BP_QMAX, iv));
        s_qint[tid] = iv;
        int w_word = tid >> 5;
        #pragma unroll
        for (int k = 0; k < BP_QBITS; ++k) {
            uint32_t mask = __ballot_sync(0xFFFFFFFF, (iv >> k) & 1);
            if (lane == 0) qbit_out[((size_t)hq * BP_QBITS + k) * W + w_word] = mask;
        }
    }
    __syncthreads();

    const int n_sink = (L < 4) ? L : 4;
    const int local_start = (L > 64) ? (L - 64) : 0;
    const int ls = (local_start < n_sink) ? n_sink : local_start;
    const int n_seed = n_sink + (L - ls);
    if (tid < n_sink) s_seed_idx[tid] = tid;
    if (tid >= n_sink && tid < n_seed) s_seed_idx[tid] = ls + (tid - n_sink);
    __syncthreads();

    float q_r[CH][4];
    #pragma unroll
    for (int c = 0; c < CH; ++c) {
        q_r[c][0] = s_q[c * 128 + lane * 4 + 0];
        q_r[c][1] = s_q[c * 128 + lane * 4 + 1];
        q_r[c][2] = s_q[c * 128 + lane * 4 + 2];
        q_r[c][3] = s_q[c * 128 + lane * 4 + 3];
    }

    const size_t stride_hkv = is_seed_compact ? ((size_t)n_seed * D_DIM) : ((size_t)L * D_DIM);
    const half* Kh = K_src + (size_t)hkv * stride_hkv;
    const half* Vh = V_src + (size_t)hkv * stride_hkv;

    for (int i = warp_id; i < n_seed; i += 8) {
        const size_t tok = is_seed_compact ? (size_t)i : (size_t)s_seed_idx[i];
        const half* kr = Kh + tok * D_DIM;
        float acc = 0.0f;
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            float k0, k1, k2, k3;
            load_half4(kr + c * 128 + lane * 4, k0, k1, k2, k3);
            acc += k0 * q_r[c][0] + k1 * q_r[c][1] + k2 * q_r[c][2] + k3 * q_r[c][3];
        }
        acc = warp_sum(acc) * scale;
        if (lane == 0) s_seed_sc[i] = acc;
    }
    if (K_samp_src != nullptr && local_start > 132) {
        const half* Ksamp_h = K_samp_src + (size_t)hkv * (size_t)L * D_DIM;
        const int step = max(1, (local_start - 4) / 64);
        for (int i = warp_id; i < 64; i += 8) {
            const size_t tok = (size_t)(4 + i * step);
            const half* kr = Ksamp_h + tok * D_DIM;
            float acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < CH; ++c) {
                float k0, k1, k2, k3;
                load_half4(kr + c * 128 + lane * 4, k0, k1, k2, k3);
                acc += k0 * q_r[c][0] + k1 * q_r[c][1] + k2 * q_r[c][2] + k3 * q_r[c][3];
            }
            acc = warp_sum(acc) * scale;
            if (lane == 0) s_samp_sc[i] = acc;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t qsum = 0;
        for (int d = 0; d < D_DIM; ++d) qsum += s_qint[d];
        float smax = -1e30f;
        for (int i = 0; i < n_seed; ++i) if (s_seed_sc[i] > smax) smax = s_seed_sc[i];
        float m_bg = smax;
        float z_est = 0.0f;
        if (K_samp_src != nullptr && local_start > 132) {
            int top1_i = 0, top2_i = 1;
            if (s_samp_sc[1] > s_samp_sc[0]) { top1_i = 1; top2_i = 0; }
            for (int i = 2; i < 64; ++i) {
                float v = s_samp_sc[i];
                if (v > s_samp_sc[top1_i]) { top2_i = top1_i; top1_i = i; }
                else if (v > s_samp_sc[top2_i]) { top2_i = i; }
            }
            m_bg = fmaxf(smax, s_samp_sc[top1_i]);
            float zlb_sc = 0.0f;
            for (int i = 0; i < n_seed; ++i) zlb_sc += expf(s_seed_sc[i] - m_bg);
            float bg_sum = 0.0f;
            for (int i = 0; i < 64; ++i) if (i != top1_i && i != top2_i) bg_sum += expf(s_samp_sc[i] - m_bg);
            z_est = zlb_sc + 0.25f * (float)(local_start - 4) * (bg_sum * (1.0f / 62.0f))
                  + expf(s_samp_sc[top1_i] - m_bg) + expf(s_samp_sc[top2_i] - m_bg);
        } else {
            for (int i = 0; i < n_seed; ++i) z_est += expf(s_seed_sc[i] - m_bg);
        }
        float thr = m_bg + logf(fmaxf(z_est, 1e-30f)) + logf(fmaxf(tau_spike, 1e-30f));
        float jc2 = fminf(0.5f * sig2 * sig2, 2.0f);
        float m_est = m_bg + 2.0f;
        s_m_est = m_est;
        auto clamp_i32_thr = [](float x) -> int32_t {
            if (!isfinite(x)) return (x < 0.0f) ? -1000000 : 1000000;
            return (int32_t)floorf(fminf(fmaxf(x, -1000000.0f), 1000000.0f));
        };
        meta_out[hq] = {
            cshift, qscale, sig2, sig4, thr, m_est,
            clamp_i32_thr((thr - cshift - kappa * sig2) / qscale),
            clamp_i32_thr((-14.0f - (cshift - m_est + jc2)) / qscale),
            3 * qsum, n_seed
        };
    }
    __syncthreads();

    const float m_est = s_m_est;
    float o[CH][4];
    #pragma unroll
    for (int c = 0; c < CH; ++c) { o[c][0] = 0.0f; o[c][1] = 0.0f; o[c][2] = 0.0f; o[c][3] = 0.0f; }
    float z_reg = 0.0f;
    for (int i = warp_id; i < n_seed; i += 8) {
        float w = __expf(s_seed_sc[i] - m_est);
        z_reg += w;
        const size_t tok = is_seed_compact ? (size_t)i : (size_t)s_seed_idx[i];
        const half* vr = Vh + tok * D_DIM;
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            float v0, v1, v2, v3;
            load_half4(vr + c * 128 + lane * 4, v0, v1, v2, v3);
            o[c][0] += w * v0; o[c][1] += w * v1; o[c][2] += w * v2; o[c][3] += w * v3;
        }
    }
    if (lane == 0) s_wZ[warp_id] = z_reg;
    #pragma unroll
    for (int c = 0; c < CH; ++c) {
        s_wO[warp_id][c * 128 + lane * 4 + 0] = o[c][0];
        s_wO[warp_id][c * 128 + lane * 4 + 1] = o[c][1];
        s_wO[warp_id][c * 128 + lane * 4 + 2] = o[c][2];
        s_wO[warp_id][c * 128 + lane * 4 + 3] = o[c][3];
    }
    __syncthreads();
    if (tid < D_DIM) { float s = 0.0f; for (int w = 0; w < 8; ++w) s += s_wO[w][tid]; seed_O_out[(size_t)hq * D_DIM + tid] = s; }
    if (tid == 0) { float s = 0.0f; for (int w = 0; w < 8; ++w) s += s_wZ[w]; seed_Z_out[hq] = s; }
}

// ============================================================================
// V3.2 KERNEL 2: FUSED GQA BIT-SLICED LOP3+POPC (0-MUL KEY SCORER, D=128)
//   Kept bit-for-bit identical to commit 68580e6 for exact SASS verification.
// ============================================================================
__device__ __forceinline__ int32_t popc_bitplane_score_0mult(
    uint32_t km0, uint32_t km1, uint32_t km2, uint32_t km3,
    uint32_t kl0, uint32_t kl1, uint32_t kl2, uint32_t kl3,
    const uint32_t qb[BP_QBITS][4], int32_t q_sum3
) {
    int32_t dm = 0, dl = 0;
    #pragma unroll
    for (int k = 0; k < BP_QBITS - 1; ++k) {
        int cm = __popc(km0 & qb[k][0]) + __popc(km1 & qb[k][1]) + __popc(km2 & qb[k][2]) + __popc(km3 & qb[k][3]);
        int cl = __popc(kl0 & qb[k][0]) + __popc(kl1 & qb[k][1]) + __popc(kl2 & qb[k][2]) + __popc(kl3 & qb[k][3]);
        dm += cm << k;
        dl += cl << k;
    }
    int cm_s = __popc(km0 & qb[BP_QBITS - 1][0]) + __popc(km1 & qb[BP_QBITS - 1][1])
             + __popc(km2 & qb[BP_QBITS - 1][2]) + __popc(km3 & qb[BP_QBITS - 1][3]);
    int cl_s = __popc(kl0 & qb[BP_QBITS - 1][0]) + __popc(kl1 & qb[BP_QBITS - 1][1])
             + __popc(kl2 & qb[BP_QBITS - 1][2]) + __popc(kl3 & qb[BP_QBITS - 1][3]);
    dm -= cm_s << (BP_QBITS - 1);
    dl -= cl_s << (BP_QBITS - 1);
    return (dm << 2) + (dl << 1) - q_sum3;
}

__device__ __forceinline__ int32_t popc_bitplane_score_0mult_256(
    const uint32_t km[8], const uint32_t kl[8],
    const uint32_t qb[BP_QBITS][8], int32_t q_sum3
) {
    int32_t dm = 0, dl = 0;
    #pragma unroll
    for (int k = 0; k < BP_QBITS - 1; ++k) {
        int cm = __popc(km[0] & qb[k][0]) + __popc(km[1] & qb[k][1]) + __popc(km[2] & qb[k][2]) + __popc(km[3] & qb[k][3])
               + __popc(km[4] & qb[k][4]) + __popc(km[5] & qb[k][5]) + __popc(km[6] & qb[k][6]) + __popc(km[7] & qb[k][7]);
        int cl = __popc(kl[0] & qb[k][0]) + __popc(kl[1] & qb[k][1]) + __popc(kl[2] & qb[k][2]) + __popc(kl[3] & qb[k][3])
               + __popc(kl[4] & qb[k][4]) + __popc(kl[5] & qb[k][5]) + __popc(kl[6] & qb[k][6]) + __popc(kl[7] & qb[k][7]);
        dm += cm << k;
        dl += cl << k;
    }
    int cm_s = __popc(km[0] & qb[BP_QBITS - 1][0]) + __popc(km[1] & qb[BP_QBITS - 1][1])
             + __popc(km[2] & qb[BP_QBITS - 1][2]) + __popc(km[3] & qb[BP_QBITS - 1][3])
             + __popc(km[4] & qb[BP_QBITS - 1][4]) + __popc(km[5] & qb[BP_QBITS - 1][5])
             + __popc(km[6] & qb[BP_QBITS - 1][6]) + __popc(km[7] & qb[BP_QBITS - 1][7]);
    int cl_s = __popc(kl[0] & qb[BP_QBITS - 1][0]) + __popc(kl[1] & qb[BP_QBITS - 1][1])
             + __popc(kl[2] & qb[BP_QBITS - 1][2]) + __popc(kl[3] & qb[BP_QBITS - 1][3])
             + __popc(kl[4] & qb[BP_QBITS - 1][4]) + __popc(kl[5] & qb[BP_QBITS - 1][5])
             + __popc(kl[6] & qb[BP_QBITS - 1][6]) + __popc(kl[7] & qb[BP_QBITS - 1][7]);
    dm -= cm_s << (BP_QBITS - 1);
    dl -= cl_s << (BP_QBITS - 1);
    return (dm << 2) + (dl << 1) - q_sum3;
}

// Isolated 0-multiply scorer kernel for strict cuobjdump -sass verification (D=128)
__global__ void bp_v32_popc_scorer_0mul_audit(
    const uint32_t* __restrict__ K0_bits,
    const uint32_t* __restrict__ qb_in,
    int32_t q_sum3, int L,
    int32_t* __restrict__ out_scores
) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ uint32_t s_qb[BP_QBITS][4];
    if (threadIdx.x < BP_QBITS * 4) {
        s_qb[threadIdx.x >> 2][threadIdx.x & 3] = qb_in[threadIdx.x];
    }
    __syncthreads();
    if (t >= L) return;
    const size_t Ls = (size_t)L;
    const size_t ts = (size_t)t;
    uint32_t km0 = K0_bits[0 * Ls + ts], km1 = K0_bits[1 * Ls + ts];
    uint32_t km2 = K0_bits[2 * Ls + ts], km3 = K0_bits[3 * Ls + ts];
    uint32_t kl0 = K0_bits[4 * Ls + ts], kl1 = K0_bits[5 * Ls + ts];
    uint32_t kl2 = K0_bits[6 * Ls + ts], kl3 = K0_bits[7 * Ls + ts];
    out_scores[t] = popc_bitplane_score_0mult(km0, km1, km2, km3, kl0, kl1, kl2, kl3, s_qb, q_sum3);
}

// Isolated 0-multiply scorer kernel for strict cuobjdump -sass verification (D=256, Google Gemma)
__global__ void bp_v32_popc_scorer_0mul_audit_d256(
    const uint32_t* __restrict__ K0_bits,
    const uint32_t* __restrict__ qb_in,
    int32_t q_sum3, int L,
    int32_t* __restrict__ out_scores
) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ uint32_t s_qb[BP_QBITS][8];
    if (threadIdx.x < BP_QBITS * 8) {
        s_qb[threadIdx.x >> 3][threadIdx.x & 7] = qb_in[threadIdx.x];
    }
    __syncthreads();
    if (t >= L) return;
    const size_t Ls = (size_t)L;
    const size_t ts = (size_t)t;
    uint32_t km[8], kl[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        km[w] = K0_bits[(size_t)w * Ls + ts];
        kl[w] = K0_bits[(size_t)(w + 8) * Ls + ts];
    }
    out_scores[t] = popc_bitplane_score_0mult_256(km, kl, s_qb, q_sum3);
}

template<int GRP>
__global__ void bp_v3_fused_popc_splitk_kernel(
    const uint32_t* __restrict__ K0_bits,
    const uint32_t* __restrict__ K1_bits,
    const half* __restrict__ V_bar,
    const uint32_t* __restrict__ qbit_in,
    const V3HeadMeta* __restrict__ meta_in,
    int Hq, int Hkv, int L, int D, int n_pages, int n_chunks, float kappa, int flat2bit_mode,
    int32_t* __restrict__ spike_idx_out,
    float* __restrict__ spike_sc_out,
    int32_t* __restrict__ n_spikes_io,
    int32_t* __restrict__ n_s1_io,
    float* __restrict__ part_O_out,
    float* __restrict__ part_Z_out
) {
    const int hkv = blockIdx.y;
    const int chunk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int hq_base = hkv * GRP;

    __shared__ uint32_t s_qb[GRP][BP_QBITS][4];
    __shared__ V3HeadMeta s_hm[GRP];
    __shared__ float s_jc2[GRP], s_jc4[GRP], s_base_off[GRP], s_m2[GRP];
    __shared__ float s_wO[8][128], s_wZ[8];

    for (int idx = tid; idx < GRP * BP_QBITS * 4; idx += 256) {
        int g = idx / (BP_QBITS * 4);
        int rem = idx % (BP_QBITS * 4);
        int k = rem >> 2;
        int w = rem & 3;
        s_qb[g][k][w] = qbit_in[((size_t)(hq_base + g) * BP_QBITS + k) * 4 + w];
    }
    for (int idx = tid; idx < GRP; idx += 256) {
        V3HeadMeta m = meta_in[hq_base + idx];
        s_hm[idx] = m;
        float jc2 = fminf(0.5f * m.sig2 * m.sig2, 2.0f);
        float jc4 = fminf(0.5f * m.sig4 * m.sig4, 2.0f);
        s_jc2[idx] = jc2;
        s_jc4[idx] = jc4;
        s_base_off[idx] = m.cshift - m.m_est + jc2;
        s_m2[idx] = kappa * m.sig4;
    }
    __syncthreads();

    const size_t Ls = (size_t)L;
    const uint32_t* K0h = K0_bits + (size_t)hkv * 8 * Ls;
    const uint32_t* K1h = K1_bits + (size_t)hkv * 8 * Ls;
    const half* Vbh     = V_bar + (size_t)hkv * (size_t)n_pages * (size_t)D;

    const int local_start = (L > 64) ? (L - 64) : 0;
    const int p_per_chunk = (n_pages + n_chunks - 1) / n_chunks;
    const int p_begin = chunk * p_per_chunk;
    const int p_end   = min(n_pages, p_begin + p_per_chunk);

    float o_reg[GRP][4];
    float z_reg[GRP];
    int   s1_reg[GRP];
    #pragma unroll
    for (int g = 0; g < GRP; ++g) {
        o_reg[g][0] = 0.0f; o_reg[g][1] = 0.0f; o_reg[g][2] = 0.0f; o_reg[g][3] = 0.0f;
        z_reg[g] = 0.0f;
        s1_reg[g] = 0;
    }

    for (int p = p_begin + warp_id; p < p_end; p += 8) {
        const int base_t = p * 64;
        float w_sum[GRP];
        #pragma unroll
        for (int g = 0; g < GRP; ++g) w_sum[g] = 0.0f;

        #pragma unroll
        for (int tk = 0; tk < 2; ++tk) {
            int t = base_t + lane + tk * 32;
            bool skip = (t < 4) || (t >= local_start);
            const size_t ts = (size_t)t;
            uint32_t km0 = K0h[(size_t)0 * Ls + ts];
            uint32_t km1 = K0h[(size_t)1 * Ls + ts];
            uint32_t km2 = K0h[(size_t)2 * Ls + ts];
            uint32_t km3 = K0h[(size_t)3 * Ls + ts];
            uint32_t kl0 = K0h[(size_t)4 * Ls + ts];
            uint32_t kl1 = K0h[(size_t)5 * Ls + ts];
            uint32_t kl2 = K0h[(size_t)6 * Ls + ts];
            uint32_t kl3 = K0h[(size_t)7 * Ls + ts];
            if (skip) continue;

            // flat2bit_mode (ablation_mode):
            //   0 = Complete BitPlane V3.2 (Stage-0 2-bit -> Stage-1 4-bit -> Exact FP16 spikes)
            //   1 = Coarse-Only Flat 2-bit (Stage-0 2-bit -> V_bar with jc2; s1=0, spikes=0)
            //   2 = Refinement-Only (Stage-0 2-bit -> Stage-1 4-bit -> V_bar with jc4; spikes=0)
            //   3 = Exact-Without-Refinement (Stage-0 2-bit -> direct Exact FP16 spikes; skips K1, s1=0)
            int32_t sv_g[GRP];
            uint32_t s1_mask = 0;
            #pragma unroll
            for (int g = 0; g < GRP; ++g) {
                int32_t sv = popc_bitplane_score_0mult(km0, km1, km2, km3, kl0, kl1, kl2, kl3, s_qb[g], s_hm[g].q_sum3);
                sv_g[g] = sv;
                if (flat2bit_mode != 1 && sv > s_hm[g].thr_s1_int) {
                    if (flat2bit_mode == 3) {
                        float sh2 = s_hm[g].cshift + (float)sv * s_hm[g].qscale;
                        int hq = hq_base + g;
                        int pos = atomicAdd(&n_spikes_io[hq], 1);
                        if (pos < BP_MAX_SPIKES) {
                            spike_idx_out[(size_t)hq * BP_MAX_SPIKES + pos] = t;
                            spike_sc_out[(size_t)hq * BP_MAX_SPIKES + pos]  = sh2;
                        } else {
                            float diff = s_base_off[g] + (float)sv * s_hm[g].qscale;
                            if (diff > -14.0f) w_sum[g] += __expf(diff);
                        }
                    } else {
                        s1_mask |= (1u << g);
                    }
                } else if (sv > s_hm[g].exp_cut_int) {
                    w_sum[g] += __expf(s_base_off[g] + (float)sv * s_hm[g].qscale);
                }
            }
            if (s1_mask) {
                uint32_t p1m0 = K1h[(size_t)0 * Ls + ts];
                uint32_t p1m1 = K1h[(size_t)1 * Ls + ts];
                uint32_t p1m2 = K1h[(size_t)2 * Ls + ts];
                uint32_t p1m3 = K1h[(size_t)3 * Ls + ts];
                uint32_t p1l0 = K1h[(size_t)4 * Ls + ts];
                uint32_t p1l1 = K1h[(size_t)5 * Ls + ts];
                uint32_t p1l2 = K1h[(size_t)6 * Ls + ts];
                uint32_t p1l3 = K1h[(size_t)7 * Ls + ts];
                #pragma unroll
                for (int g = 0; g < GRP; ++g) {
                    if (s1_mask & (1u << g)) {
                        s1_reg[g]++;
                        int32_t acc1 = popc_bitplane_score_0mult(p1m0, p1m1, p1m2, p1m3, p1l0, p1l1, p1l2, p1l3, s_qb[g], s_hm[g].q_sum3);
                        float sh4 = s_hm[g].cshift + (float)(sv_g[g] + (acc1 >> 2)) * s_hm[g].qscale;
                        if (flat2bit_mode == 0 && (sh4 + s_m2[g] > s_hm[g].thr)) {
                            int hq = hq_base + g;
                            int pos = atomicAdd(&n_spikes_io[hq], 1);
                            if (pos < BP_MAX_SPIKES) {
                                spike_idx_out[(size_t)hq * BP_MAX_SPIKES + pos] = t;
                                spike_sc_out[(size_t)hq * BP_MAX_SPIKES + pos]  = sh4;
                            } else {
                                float diff = sh4 - s_hm[g].m_est + s_jc4[g];
                                if (diff > -14.0f) w_sum[g] += __expf(diff);
                            }
                        } else {
                            float diff = sh4 - s_hm[g].m_est + s_jc4[g];
                            if (diff > -14.0f) w_sum[g] += __expf(diff);
                        }
                    }
                }
            }
        }

        float Wp[GRP];
        bool any_w = false;
        #pragma unroll
        for (int g = 0; g < GRP; ++g) {
            float w = __shfl_sync(0xFFFFFFFF, warp_sum(w_sum[g]), 0);
            Wp[g] = w;
            if (w > 1e-12f) any_w = true;
        }
        if (any_w) {
            float v0, v1, v2, v3;
            load_half4(Vbh + (size_t)p * (size_t)D + lane * 4, v0, v1, v2, v3);
            #pragma unroll
            for (int g = 0; g < GRP; ++g) {
                float w = Wp[g];
                if (w > 1e-12f) {
                    z_reg[g] += w;
                    o_reg[g][0] += w * v0;
                    o_reg[g][1] += w * v1;
                    o_reg[g][2] += w * v2;
                    o_reg[g][3] += w * v3;
                }
            }
        }
    }

    #pragma unroll
    for (int g = 0; g < GRP; ++g) {
        int hq = hq_base + g;
        int ls1 = s1_reg[g];
        for (int off = 16; off > 0; off >>= 1) ls1 += __shfl_down_sync(0xFFFFFFFF, ls1, off);
        if (lane == 0 && ls1 > 0) atomicAdd(&n_s1_io[hq], ls1);
        if (lane == 0) s_wZ[warp_id] = z_reg[g];
        s_wO[warp_id][lane * 4 + 0] = o_reg[g][0];
        s_wO[warp_id][lane * 4 + 1] = o_reg[g][1];
        s_wO[warp_id][lane * 4 + 2] = o_reg[g][2];
        s_wO[warp_id][lane * 4 + 3] = o_reg[g][3];
        __syncthreads();
        if (tid < D) {
            float s = 0.0f;
            for (int w = 0; w < 8; ++w) s += s_wO[w][tid];
            part_O_out[((size_t)hq * (size_t)n_chunks + (size_t)chunk) * (size_t)D + tid] = s;
        }
        if (tid == 0) {
            float sz = 0.0f;
            for (int w = 0; w < 8; ++w) sz += s_wZ[w];
            part_Z_out[(size_t)hq * (size_t)n_chunks + (size_t)chunk] = sz;
        }
        __syncthreads();
    }
}

// D=256 specialization for Google Gemma-2 / Gemma-3 (0-mul POPC key scorer)
template<int GRP>
__global__ void bp_v3_fused_popc_splitk_d256_kernel(
    const uint32_t* __restrict__ K0_bits,
    const uint32_t* __restrict__ K1_bits,
    const half* __restrict__ V_bar,
    const uint32_t* __restrict__ qbit_in,
    const V3HeadMeta* __restrict__ meta_in,
    int Hq, int Hkv, int L, int n_pages, int n_chunks, float kappa, int flat2bit_mode,
    int32_t* __restrict__ spike_idx_out,
    float* __restrict__ spike_sc_out,
    int32_t* __restrict__ n_spikes_io,
    int32_t* __restrict__ n_s1_io,
    float* __restrict__ part_O_out,
    float* __restrict__ part_Z_out
) {
    const int hkv = blockIdx.y;
    const int chunk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int hq_base = hkv * GRP;

    __shared__ uint32_t s_qb[GRP][BP_QBITS][8];
    __shared__ V3HeadMeta s_hm[GRP];
    __shared__ float s_jc2[GRP], s_jc4[GRP], s_base_off[GRP], s_m2[GRP];
    __shared__ float s_wO[8][256], s_wZ[8];

    for (int idx = tid; idx < GRP * BP_QBITS * 8; idx += 256) {
        int g = idx / (BP_QBITS * 8);
        int rem = idx % (BP_QBITS * 8);
        int k = rem >> 3;
        int w = rem & 7;
        s_qb[g][k][w] = qbit_in[((size_t)(hq_base + g) * BP_QBITS + k) * 8 + w];
    }
    for (int idx = tid; idx < GRP; idx += 256) {
        V3HeadMeta m = meta_in[hq_base + idx];
        s_hm[idx] = m;
        float jc2 = fminf(0.5f * m.sig2 * m.sig2, 2.0f);
        float jc4 = fminf(0.5f * m.sig4 * m.sig4, 2.0f);
        s_jc2[idx] = jc2;
        s_jc4[idx] = jc4;
        s_base_off[idx] = m.cshift - m.m_est + jc2;
        s_m2[idx] = kappa * m.sig4;
    }
    __syncthreads();

    const size_t Ls = (size_t)L;
    const uint32_t* K0h = K0_bits + (size_t)hkv * 16 * Ls;
    const uint32_t* K1h = K1_bits + (size_t)hkv * 16 * Ls;
    const half* Vbh     = V_bar + (size_t)hkv * (size_t)n_pages * 256;

    const int local_start = (L > 64) ? (L - 64) : 0;
    const int p_per_chunk = (n_pages + n_chunks - 1) / n_chunks;
    const int p_begin = chunk * p_per_chunk;
    const int p_end   = min(n_pages, p_begin + p_per_chunk);

    float o_reg[GRP][8];
    float z_reg[GRP];
    int   s1_reg[GRP];
    #pragma unroll
    for (int g = 0; g < GRP; ++g) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) o_reg[g][j] = 0.0f;
        z_reg[g] = 0.0f;
        s1_reg[g] = 0;
    }

    for (int p = p_begin + warp_id; p < p_end; p += 8) {
        const int base_t = p * 64;
        float w_sum[GRP];
        #pragma unroll
        for (int g = 0; g < GRP; ++g) w_sum[g] = 0.0f;

        #pragma unroll
        for (int tk = 0; tk < 2; ++tk) {
            int t = base_t + lane + tk * 32;
            bool skip = (t < 4) || (t >= local_start);
            const size_t ts = (size_t)t;
            uint32_t km[8], kl[8];
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                km[w] = K0h[(size_t)w * Ls + ts];
                kl[w] = K0h[(size_t)(w + 8) * Ls + ts];
            }
            if (skip) continue;

            int32_t sv_g[GRP];
            uint32_t s1_mask = 0;
            #pragma unroll
            for (int g = 0; g < GRP; ++g) {
                int32_t sv = popc_bitplane_score_0mult_256(km, kl, s_qb[g], s_hm[g].q_sum3);
                sv_g[g] = sv;
                if (flat2bit_mode != 1 && sv > s_hm[g].thr_s1_int) {
                    if (flat2bit_mode == 3) {
                        float sh2 = s_hm[g].cshift + (float)sv * s_hm[g].qscale;
                        int hq = hq_base + g;
                        int pos = atomicAdd(&n_spikes_io[hq], 1);
                        if (pos < BP_MAX_SPIKES) {
                            spike_idx_out[(size_t)hq * BP_MAX_SPIKES + pos] = t;
                            spike_sc_out[(size_t)hq * BP_MAX_SPIKES + pos]  = sh2;
                        } else {
                            float diff = s_base_off[g] + (float)sv * s_hm[g].qscale;
                            if (diff > -14.0f) w_sum[g] += __expf(diff);
                        }
                    } else {
                        s1_mask |= (1u << g);
                    }
                } else if (sv > s_hm[g].exp_cut_int) {
                    w_sum[g] += __expf(s_base_off[g] + (float)sv * s_hm[g].qscale);
                }
            }
            if (s1_mask) {
                uint32_t p1m[8], p1l[8];
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    p1m[w] = K1h[(size_t)w * Ls + ts];
                    p1l[w] = K1h[(size_t)(w + 8) * Ls + ts];
                }
                #pragma unroll
                for (int g = 0; g < GRP; ++g) {
                    if (s1_mask & (1u << g)) {
                        s1_reg[g]++;
                        int32_t acc1 = popc_bitplane_score_0mult_256(p1m, p1l, s_qb[g], s_hm[g].q_sum3);
                        float sh4 = s_hm[g].cshift + (float)(sv_g[g] + (acc1 >> 2)) * s_hm[g].qscale;
                        if (flat2bit_mode == 0 && (sh4 + s_m2[g] > s_hm[g].thr)) {
                            int hq = hq_base + g;
                            int pos = atomicAdd(&n_spikes_io[hq], 1);
                            if (pos < BP_MAX_SPIKES) {
                                spike_idx_out[(size_t)hq * BP_MAX_SPIKES + pos] = t;
                                spike_sc_out[(size_t)hq * BP_MAX_SPIKES + pos]  = sh4;
                            } else {
                                float diff = sh4 - s_hm[g].m_est + s_jc4[g];
                                if (diff > -14.0f) w_sum[g] += __expf(diff);
                            }
                        } else {
                            float diff = sh4 - s_hm[g].m_est + s_jc4[g];
                            if (diff > -14.0f) w_sum[g] += __expf(diff);
                        }
                    }
                }
            }
        }

        float Wp[GRP];
        bool any_w = false;
        #pragma unroll
        for (int g = 0; g < GRP; ++g) {
            float w = __shfl_sync(0xFFFFFFFF, warp_sum(w_sum[g]), 0);
            Wp[g] = w;
            if (w > 1e-12f) any_w = true;
        }
        if (any_w) {
            const half* vr = Vbh + (size_t)p * 256;
            float v0, v1, v2, v3, v4, v5, v6, v7;
            load_half4(vr + lane * 4, v0, v1, v2, v3);
            load_half4(vr + 128 + lane * 4, v4, v5, v6, v7);
            #pragma unroll
            for (int g = 0; g < GRP; ++g) {
                float w = Wp[g];
                if (w > 1e-12f) {
                    z_reg[g] += w;
                    o_reg[g][0] += w * v0; o_reg[g][1] += w * v1;
                    o_reg[g][2] += w * v2; o_reg[g][3] += w * v3;
                    o_reg[g][4] += w * v4; o_reg[g][5] += w * v5;
                    o_reg[g][6] += w * v6; o_reg[g][7] += w * v7;
                }
            }
        }
    }

    #pragma unroll
    for (int g = 0; g < GRP; ++g) {
        int hq = hq_base + g;
        int ls1 = s1_reg[g];
        for (int off = 16; off > 0; off >>= 1) ls1 += __shfl_down_sync(0xFFFFFFFF, ls1, off);
        if (lane == 0 && ls1 > 0) atomicAdd(&n_s1_io[hq], ls1);
        if (lane == 0) s_wZ[warp_id] = z_reg[g];
        s_wO[warp_id][lane * 4 + 0] = o_reg[g][0];
        s_wO[warp_id][lane * 4 + 1] = o_reg[g][1];
        s_wO[warp_id][lane * 4 + 2] = o_reg[g][2];
        s_wO[warp_id][lane * 4 + 3] = o_reg[g][3];
        s_wO[warp_id][128 + lane * 4 + 0] = o_reg[g][4];
        s_wO[warp_id][128 + lane * 4 + 1] = o_reg[g][5];
        s_wO[warp_id][128 + lane * 4 + 2] = o_reg[g][6];
        s_wO[warp_id][128 + lane * 4 + 3] = o_reg[g][7];
        __syncthreads();
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += s_wO[w][tid];
        part_O_out[((size_t)hq * (size_t)n_chunks + (size_t)chunk) * 256 + tid] = s;
        if (tid == 0) {
            float sz = 0.0f;
            for (int w = 0; w < 8; ++w) sz += s_wZ[w];
            part_Z_out[(size_t)hq * (size_t)n_chunks + (size_t)chunk] = sz;
        }
        __syncthreads();
    }
}

// ============================================================================
// V3.2 KERNEL 3: VECTORIZED half2 FINAL EXACT FP16 SPIKES + SPLIT-K REDUCTION
// ============================================================================
template<int D_DIM>
__global__ void bp_v3_final_reduce_kernel(
    const half* __restrict__ Q, const half* __restrict__ K_exact, const half* __restrict__ V_exact,
    const half* __restrict__ V_bar, const V3HeadMeta* __restrict__ meta_in,
    const float* __restrict__ seed_O_in, const float* __restrict__ seed_Z_in,
    const float* __restrict__ part_O_in, const float* __restrict__ part_Z_in,
    int32_t* __restrict__ spike_idx_io, float* __restrict__ spike_sc_io,
    const int32_t* __restrict__ n_spikes_in, const int32_t* __restrict__ n_s1_in,
    int Hq, int Hkv, int L, int page_size, int n_pages, int n_chunks, int max_exact_cap,
    int use_jc2_demote, float attn_scale,
    half* __restrict__ O_out, float* __restrict__ stats_out, float* __restrict__ lse_out,
    int32_t* __restrict__ n_spikes_kept_out
) {
    constexpr int CH = D_DIM / 128;
    const int hq = blockIdx.x, hkv = hq / (Hq / Hkv), tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const float inv_sd = (attn_scale > 0.0f) ? attn_scale : rsqrtf((float)D_DIM);
    __shared__ float s_q[D_DIM], s_m_all, s_wO[8][D_DIM], s_wZ[8], s_cap_thr, s_lo[256], s_hi[256];
    __shared__ int32_t s_n_sp, s_cnt[256];
    __shared__ int32_t s_kidx[BP_SMEM_CAP];
    __shared__ float   s_ksc[BP_SMEM_CAP];

    if (tid < D_DIM) s_q[tid] = __half2float(Q[(size_t)hq * D_DIM + tid]);
    __syncthreads();

    float q_r[CH][4];
    #pragma unroll
    for (int c = 0; c < CH; ++c) {
        q_r[c][0] = s_q[c * 128 + lane * 4 + 0];
        q_r[c][1] = s_q[c * 128 + lane * 4 + 1];
        q_r[c][2] = s_q[c * 128 + lane * 4 + 2];
        q_r[c][3] = s_q[c * 128 + lane * 4 + 3];
    }

    const V3HeadMeta hm = meta_in[hq];
    int32_t* sp_idx = spike_idx_io + (size_t)hq * BP_MAX_SPIKES;
    float*   sp_sc  = spike_sc_io  + (size_t)hq * BP_MAX_SPIKES;
    const int n_raw = min(n_spikes_in[hq], BP_MAX_SPIKES);
    // max_exact_cap < 0 => uncapped (up to BP_SMEM_CAP=2048); max_exact_cap >= 0 => total exact tokens (n_seed + n_sp) <= max_exact_cap.
    const int cap_rem = (max_exact_cap < 0) ? BP_SMEM_CAP : min(BP_SMEM_CAP, max(0, max_exact_cap - hm.n_seed));
    const float jc_dem = use_jc2_demote
        ? fminf(0.5f * hm.sig2 * hm.sig2, 2.0f)
        : fminf(0.5f * hm.sig4 * hm.sig4, 2.0f);
    float dO[CH][4];
    #pragma unroll
    for (int c = 0; c < CH; ++c) { dO[c][0] = 0.0f; dO[c][1] = 0.0f; dO[c][2] = 0.0f; dO[c][3] = 0.0f; }
    float dem_Z = 0.0f;

    if (n_raw > cap_rem) {
        if (cap_rem == 0) {
            const half* Vbh = V_bar + (size_t)hkv * (size_t)n_pages * D_DIM;
            const int lim_p = n_pages * page_size;
            for (int i = warp_id; i < n_raw; i += 8) {
                float sc_d = sp_sc[i]; int t = sp_idx[i];
                float diff = sc_d - hm.m_est + jc_dem;
                if (diff > -14.0f && t < lim_p) {
                    float w = __expf(diff); dem_Z += w;
                    const half* vr = Vbh + (size_t)(t / page_size) * D_DIM;
                    #pragma unroll
                    for (int c = 0; c < CH; ++c) {
                        float v0, v1, v2, v3;
                        load_half4(vr + c * 128 + lane * 4, v0, v1, v2, v3);
                        dO[c][0] += w * v0; dO[c][1] += w * v1; dO[c][2] += w * v2; dO[c][3] += w * v3;
                    }
                }
            }
            if (tid == 0) s_n_sp = 0;
        } else {
            float llo = 1e30f, lhi = -1e30f;
            for (int i = tid; i < n_raw; i += 256) { float v = sp_sc[i]; if (v < llo) llo = v; if (v > lhi) lhi = v; }
            s_lo[tid] = llo; s_hi[tid] = lhi; __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s) { s_lo[tid] = fminf(s_lo[tid], s_lo[tid+s]); s_hi[tid] = fmaxf(s_hi[tid], s_hi[tid+s]); }
                __syncthreads();
            }
            float eps = fmaxf(1e-4f, fmaxf(fabsf(s_lo[0]), fabsf(s_hi[0])) * 1e-5f);
            float l = s_lo[0] - eps, r = s_hi[0] + eps;
            for (int it = 0; it < 16; ++it) {
                float mid = 0.5f * (l + r); int c = 0;
                for (int i = tid; i < n_raw; i += 256) if (sp_sc[i] >= mid) c++;
                s_cnt[tid] = c; __syncthreads();
                for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_cnt[tid] += s_cnt[tid+s]; __syncthreads(); }
                if (s_cnt[0] > cap_rem) l = mid; else r = mid;
                __syncthreads();
            }
            if (tid == 0) s_cap_thr = r;
            __syncthreads();
            const float cthr = s_cap_thr;
            const half* Vbh = V_bar + (size_t)hkv * (size_t)n_pages * D_DIM;
            const int lim_p = n_pages * page_size;
            for (int i = warp_id; i < n_raw; i += 8) {
                float sc_d = sp_sc[i]; int t = sp_idx[i];
                if (sc_d < cthr) {
                    float diff = sc_d - hm.m_est + jc_dem;
                    if (diff > -14.0f && t < lim_p) {
                        float w = __expf(diff); dem_Z += w;
                        const half* vr = Vbh + (size_t)(t / page_size) * D_DIM;
                        #pragma unroll
                        for (int c = 0; c < CH; ++c) {
                            float v0, v1, v2, v3;
                            load_half4(vr + c * 128 + lane * 4, v0, v1, v2, v3);
                            dO[c][0] += w * v0; dO[c][1] += w * v1; dO[c][2] += w * v2; dO[c][3] += w * v3;
                        }
                    }
                }
            }
            __syncthreads();
            if (tid == 0) s_n_sp = 0;
            __syncthreads();
            for (int i = tid; i < n_raw; i += 256) {
                float sc = sp_sc[i];
                if (sc >= cthr) {
                    int p = atomicAdd(&s_n_sp, 1);
                    if (p < cap_rem) { s_kidx[p] = sp_idx[i]; s_ksc[p] = sc; }
                }
            }
            __syncthreads();
            if (tid == 0 && s_n_sp > cap_rem) s_n_sp = cap_rem;
            __syncthreads();
            const int n_kept_tmp = s_n_sp;
            for (int i = tid; i < n_kept_tmp; i += 256) {
                sp_idx[i] = s_kidx[i];
                sp_sc[i]  = s_ksc[i];
            }
        }
    } else {
        if (tid == 0) s_n_sp = n_raw;
    }
    __syncthreads();
    const int n_sp = s_n_sp;
    if (tid == 0 && n_spikes_kept_out != nullptr) n_spikes_kept_out[hq] = n_sp;

    const half* Kh = K_exact + (size_t)hkv * (size_t)L * D_DIM;
    const half* Vh = V_exact + (size_t)hkv * (size_t)L * D_DIM;
    float wmax_sp = hm.m_est;
    for (int i = warp_id; i < n_sp; i += 8) {
        const size_t tok = (size_t)sp_idx[i];
        const half* kr = Kh + tok * D_DIM;
        float acc = 0.0f;
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            float k0, k1, k2, k3;
            load_half4(kr + c * 128 + lane * 4, k0, k1, k2, k3);
            acc += k0 * q_r[c][0] + k1 * q_r[c][1] + k2 * q_r[c][2] + k3 * q_r[c][3];
        }
        acc = warp_sum(acc) * inv_sd;
        if (lane == 0) { sp_sc[i] = acc; if (acc > wmax_sp) wmax_sp = acc; }
    }
    if (lane == 0) s_wZ[warp_id] = wmax_sp;
    __syncthreads();
    if (tid == 0) { float ma = hm.m_est; for (int w = 0; w < 8; ++w) if (s_wZ[w] > ma) ma = s_wZ[w]; s_m_all = ma; }
    __syncthreads();

    const float m_all = s_m_all, rescale = __expf(hm.m_est - m_all);
    float o[CH][4];
    #pragma unroll
    for (int c = 0; c < CH; ++c) {
        o[c][0] = dO[c][0] * rescale; o[c][1] = dO[c][1] * rescale;
        o[c][2] = dO[c][2] * rescale; o[c][3] = dO[c][3] * rescale;
    }
    float z_reg = dem_Z * rescale;
    for (int i = warp_id; i < n_sp; i += 8) {
        float w = __expf(sp_sc[i] - m_all); z_reg += w;
        const size_t tok = (size_t)sp_idx[i];
        const half* vr = Vh + tok * D_DIM;
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            float v0, v1, v2, v3;
            load_half4(vr + c * 128 + lane * 4, v0, v1, v2, v3);
            o[c][0] += w * v0; o[c][1] += w * v1; o[c][2] += w * v2; o[c][3] += w * v3;
        }
    }
    if (lane == 0) s_wZ[warp_id] = z_reg;
    #pragma unroll
    for (int c = 0; c < CH; ++c) {
        s_wO[warp_id][c * 128 + lane * 4 + 0] = o[c][0];
        s_wO[warp_id][c * 128 + lane * 4 + 1] = o[c][1];
        s_wO[warp_id][c * 128 + lane * 4 + 2] = o[c][2];
        s_wO[warp_id][c * 128 + lane * 4 + 3] = o[c][3];
    }
    __syncthreads();

    if (tid < D_DIM) {
        float num = seed_O_in[(size_t)hq * D_DIM + tid] * rescale, den = seed_Z_in[hq] * rescale;
        for (int c = 0; c < n_chunks; ++c) {
            num += part_O_in[((size_t)hq * (size_t)n_chunks + (size_t)c) * D_DIM + tid] * rescale;
            den += part_Z_in[(size_t)hq * (size_t)n_chunks + (size_t)c] * rescale;
        }
        for (int w = 0; w < 8; ++w) { num += s_wO[w][tid]; den += s_wZ[w]; }
        O_out[(size_t)hq * D_DIM + tid] = __float2half(num / (den + 1e-12f));
        if (tid == 0 && lse_out != nullptr) lse_out[hq] = m_all + logf(fmaxf(den, 1e-30f));
    }
    if (tid == 0 && stats_out != nullptr) {
        stats_out[hq * 2 + 0] = (float)n_s1_in[hq] / (float)L;
        stats_out[hq * 2 + 1] = (float)(hm.n_seed + n_sp) / (float)L;
    }
}

// ============================================================================
// FAIR FUSED CUDA ONLINE-LSE TAIL MERGE (D=128 & D=256, USED BY ALL METHODS)
// Replaces 24-op unfused Python merge_online_lse() with 1 single ~4us launch!
// ============================================================================
template<int D_DIM>
__global__ void merge_online_lse_fp16_kernel(
    const half* __restrict__ O_pre,
    const float* __restrict__ lse_pre,
    const half* __restrict__ Q,
    const half* __restrict__ tail_K,
    const half* __restrict__ tail_V,
    int Hq, int Hkv, int n_tail,
    int64_t k_stride_h, int64_t k_stride_t,
    int64_t v_stride_h, int64_t v_stride_t,
    float attn_scale,
    half* __restrict__ O_out
) {
    constexpr int CH = D_DIM / 128;
    constexpr int NW = D_DIM / 32; // 4 warps (128 thr) for D=128; 8 warps (256 thr) for D=256
    const int hq = blockIdx.x;
    const int hkv = hq / (Hq / Hkv);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float o_pre_val = __half2float(O_pre[(size_t)hq * D_DIM + tid]);
    if (n_tail <= 0) {
        O_out[(size_t)hq * D_DIM + tid] = __float2half(o_pre_val);
        return;
    }

    __shared__ float s_q[D_DIM], s_wm[NW], s_wl[NW], s_wo[NW][D_DIM];
    s_q[tid] = __half2float(Q[(size_t)hq * D_DIM + tid]);
    __syncthreads();

    const float inv_sd = (attn_scale > 0.0f) ? attn_scale : rsqrtf((float)D_DIM);
    float q_r[CH][4];
    #pragma unroll
    for (int c = 0; c < CH; ++c) {
        q_r[c][0] = s_q[c * 128 + lane * 4 + 0];
        q_r[c][1] = s_q[c * 128 + lane * 4 + 1];
        q_r[c][2] = s_q[c * 128 + lane * 4 + 2];
        q_r[c][3] = s_q[c * 128 + lane * 4 + 3];
    }

    const half* Kh = tail_K + (size_t)hkv * (size_t)k_stride_h;
    const half* Vh = tail_V + (size_t)hkv * (size_t)v_stride_h;

    float m_i = -1e30f, l_i = 0.0f;
    float o[CH][4];
    #pragma unroll
    for (int c = 0; c < CH; ++c) { o[c][0] = 0.0f; o[c][1] = 0.0f; o[c][2] = 0.0f; o[c][3] = 0.0f; }

    for (int t = warp_id; t < n_tail; t += NW) {
        const half* kr = Kh + (size_t)t * (size_t)k_stride_t;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            float k0, k1, k2, k3;
            load_half4(kr + c * 128 + lane * 4, k0, k1, k2, k3);
            dot += k0 * q_r[c][0] + k1 * q_r[c][1] + k2 * q_r[c][2] + k3 * q_r[c][3];
        }
        dot = __shfl_sync(0xFFFFFFFF, warp_sum(dot) * inv_sd, 0);
        float m_new = fmaxf(m_i, dot);
        float alpha = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        float w = __expf(dot - m_new);
        l_i = l_i * alpha + w;
        const half* vr = Vh + (size_t)t * (size_t)v_stride_t;
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            float v0, v1, v2, v3;
            load_half4(vr + c * 128 + lane * 4, v0, v1, v2, v3);
            o[c][0] = o[c][0] * alpha + w * v0;
            o[c][1] = o[c][1] * alpha + w * v1;
            o[c][2] = o[c][2] * alpha + w * v2;
            o[c][3] = o[c][3] * alpha + w * v3;
        }
        m_i = m_new;
    }

    if (lane == 0) { s_wm[warp_id] = m_i; s_wl[warp_id] = l_i; }
    #pragma unroll
    for (int c = 0; c < CH; ++c) {
        s_wo[warp_id][c * 128 + lane * 4 + 0] = o[c][0];
        s_wo[warp_id][c * 128 + lane * 4 + 1] = o[c][1];
        s_wo[warp_id][c * 128 + lane * 4 + 2] = o[c][2];
        s_wo[warp_id][c * 128 + lane * 4 + 3] = o[c][3];
    }
    __syncthreads();

    const float lp = lse_pre[hq];
    const bool has_pre = isfinite(lp) && (lp > -1e20f);
    float m_tot = has_pre ? lp : -1e30f;
    #pragma unroll
    for (int w = 0; w < NW; ++w) {
        if (s_wl[w] > 0.0f && s_wm[w] > m_tot) m_tot = s_wm[w];
    }
    float wp = has_pre ? __expf(lp - m_tot) : 0.0f;
    float num = has_pre ? (wp * o_pre_val) : 0.0f;
    float den = wp;
    #pragma unroll
    for (int w = 0; w < NW; ++w) {
        if (s_wl[w] > 0.0f) {
            float sc = __expf(s_wm[w] - m_tot);
            num += sc * s_wo[w][tid];
            den += sc * s_wl[w];
        }
    }
    O_out[(size_t)hq * D_DIM + tid] = __float2half(num / (den + 1e-12f));
}

// ============================================================================
// BASELINE 1: QUEST (Tang et al., ICML 2024) — VECTORIZED SPLIT-K FP16 CUDA
//   v32h Fairness Upgrades (P1 + P2):
//     - Exact O(N) 256-bin radix top-k selector (eliminates torch::argsort cliff)
//     - GQA-fused page scorer (1x Kmin/Kmax DRAM read shared across GRP heads)
//     - Power-of-two shift/mask for P=16/32/64 page indexing
// ============================================================================
__device__ __forceinline__ uint16_t fp16_to_ord(half h) {
    uint16_t u = *reinterpret_cast<const uint16_t*>(&h);
    // Raw IEEE-754 bit check for NaN (immune to --use_fast_math)
    if ((u & 0x7FFFu) > 0x7C00u) return 0u;
    // Canonicalize -0.0 to +0.0 so tie sets match IEEE-754 stable sort
    if ((u & 0x7FFFu) == 0u) return 0x8000u;
    return (u & 0x8000u) ? (uint16_t)(~u) : (uint16_t)(u | 0x8000u);
}

__device__ __forceinline__ uint32_t fp32_to_ord(float f) {
    uint32_t u = *reinterpret_cast<const uint32_t*>(&f);
    // Raw IEEE-754 bit check for NaN (immune to --use_fast_math)
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    // Canonicalize -0.0f to +0.0f so tie sets match IEEE-754 stable sort
    if ((u & 0x7FFFFFFFu) == 0u) return 0x80000000u;
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

// Exact 3-pass O(L) radix top-k selector for FP16 scores (ShadowKV SVD).
// Selects exactly k_target unique indices in [beg, end) with deterministic
// lowest-index tie-breaking matching torch.sort(..., descending=True, stable=True).
__global__ void select_topk_radix_fp16_kernel(
    const half* __restrict__ scores, // (Hq, stride_l)
    int stride_l, int beg, int end, int k_target,
    int32_t* __restrict__ out_idx    // (Hq, k_target)
) {
    const int hq = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthr = blockDim.x;
    if (k_target <= 0 || end <= beg) return;
    const half* row = scores + (size_t)hq * (size_t)stride_l;
    int32_t* out_row = out_idx + (size_t)hq * (size_t)k_target;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_ties[32];
    __shared__ uint32_t s_bhi, s_ord_thr, s_strict_cnt, s_tie_quota, s_tie_total;
    __shared__ uint32_t s_strict_pos, s_tie_pos;

    // Pass 1: upper 8 bits (ord >> 8)
    if (tid < 256) s_hist[tid] = 0u;
    __syncthreads();
    for (int i = beg + tid; i < end; i += nthr) {
        uint16_t ord = fp16_to_ord(row[i]);
        atomicAdd(&s_hist[ord >> 8], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t kt = (uint32_t)k_target;
        uint32_t chosen = 0u;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= kt) { chosen = (uint32_t)b; break; }
            acc += c;
        }
        s_bhi = chosen;
        s_strict_cnt = acc;
    }
    __syncthreads();

    // Pass 2: lower 8 bits (ord & 0xFF) within bucket s_bhi
    const uint32_t bhi = s_bhi;
    if (tid < 256) s_hist[tid] = 0u;
    __syncthreads();
    for (int i = beg + tid; i < end; i += nthr) {
        uint16_t ord = fp16_to_ord(row[i]);
        if ((uint32_t)(ord >> 8) == bhi) {
            atomicAdd(&s_hist[ord & 0xFFu], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = s_strict_cnt;
        uint32_t kt = (uint32_t)k_target;
        uint32_t chosen = 0u;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= kt) { chosen = (uint32_t)b; break; }
            acc += c;
        }
        s_ord_thr = (bhi << 8) | chosen;
        s_strict_cnt = acc;
        s_tie_quota = kt - acc;
        s_tie_total = s_hist[chosen];
        s_strict_pos = 0u;
        s_tie_pos = 0u;
    }
    __syncthreads();

    // Pass 3: emit all strict_cnt items with ord > ord_thr, plus strictly the lowest tie_quota
    // indices with ord == ord_thr. Zero barriers on fast path when tie_total == tie_quota.
    const uint32_t ord_thr = s_ord_thr;
    const uint32_t strict_cnt = s_strict_cnt;
    const uint32_t tie_quota = s_tie_quota;
    if (s_tie_total == tie_quota) {
        for (int i = beg + tid; i < end; i += nthr) {
            uint32_t ord = (uint32_t)fp16_to_ord(row[i]);
            if (ord > ord_thr) {
                uint32_t p = atomicAdd(&s_strict_pos, 1u);
                if (p < strict_cnt) out_row[p] = i;
            } else if (ord == ord_thr) {
                uint32_t tp = atomicAdd(&s_tie_pos, 1u);
                if (tp < tie_quota) out_row[strict_cnt + tp] = i;
            }
        }
    } else {
        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        const int n_warps = nthr >> 5;
        const uint32_t lane_mask_lt = (1u << lane) - 1u;
        for (int base = beg; base < end; base += nthr) {
            const int i = base + tid;
            const bool in_rng = (i < end);
            const uint32_t ord = in_rng ? (uint32_t)fp16_to_ord(row[i]) : 0u;
            if (in_rng && ord > ord_thr) {
                uint32_t p = atomicAdd(&s_strict_pos, 1u);
                if (p < strict_cnt) out_row[p] = i;
            }
            const uint32_t tie_base = s_tie_pos;
            if (tie_base < tie_quota) {
                const bool is_tie = in_rng && (ord == ord_thr);
                const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, is_tie);
                if (lane == 0) s_warp_ties[warp_id] = (uint32_t)__popc(wmask);
                __syncthreads();
                if (tid == 0) {
                    uint32_t sum = 0u;
                    for (int w = 0; w < n_warps; ++w) {
                        uint32_t c = s_warp_ties[w];
                        s_warp_ties[w] = sum;
                        sum += c;
                    }
                    s_tie_pos = tie_base + sum;
                }
                __syncthreads();
                if (is_tie) {
                    uint32_t tp = tie_base + s_warp_ties[warp_id] + (uint32_t)__popc(wmask & lane_mask_lt);
                    if (tp < tie_quota) out_row[strict_cnt + tp] = i;
                }
                __syncthreads();
            }
        }
    }
}

// Exact 5-pass O(n_pages) radix top-k selector for FP32 scores (Quest page selection).
// Selects exactly k_target unique indices in [0, n_items) with deterministic
// lowest-index tie-breaking matching torch.sort(..., descending=True, stable=True).
__global__ void select_topk_radix_fp32_kernel(
    const float* __restrict__ scores, // (Hq, n_items)
    int n_items, int k_target,
    int32_t* __restrict__ out_idx     // (Hq, k_target)
) {
    const int hq = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthr = blockDim.x;
    if (k_target <= 0 || n_items <= 0) return;
    const float* row = scores + (size_t)hq * (size_t)n_items;
    int32_t* out_row = out_idx + (size_t)hq * (size_t)k_target;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_ties[32];
    __shared__ uint32_t s_prefix, s_strict_cnt, s_rem, s_tie_total;
    __shared__ uint32_t s_strict_pos, s_tie_pos;

    if (tid == 0) {
        s_prefix = 0u;
        s_strict_cnt = 0u;
        s_rem = (uint32_t)k_target;
        s_tie_total = 0u;
    }
    __syncthreads();

    const uint32_t kMasks[4] = {0x00000000u, 0xFF000000u, 0xFFFF0000u, 0xFFFFFF00u};
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = kMasks[pass];
        const uint32_t prefix = s_prefix;
        if (tid < 256) s_hist[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < n_items; i += nthr) {
            uint32_t ord = fp32_to_ord(row[i]);
            if ((ord & mask) == prefix) {
                atomicAdd(&s_hist[(ord >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = 0u;
            uint32_t rem = s_rem;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = s_hist[b];
                if (acc + c >= rem) { chosen = (uint32_t)b; break; }
                acc += c;
            }
            s_prefix = prefix | (chosen << shift);
            s_strict_cnt += acc;
            s_rem = rem - acc;
            if (pass == 3) s_tie_total = s_hist[chosen];
        }
        __syncthreads();
    }

    if (tid == 0) { s_strict_pos = 0u; s_tie_pos = 0u; }
    __syncthreads();

    const uint32_t ord_thr = s_prefix;
    const uint32_t strict_cnt = s_strict_cnt;
    const uint32_t tie_quota = s_rem;
    if (s_tie_total == tie_quota) {
        for (int i = tid; i < n_items; i += nthr) {
            uint32_t ord = fp32_to_ord(row[i]);
            if (ord > ord_thr) {
                uint32_t p = atomicAdd(&s_strict_pos, 1u);
                if (p < strict_cnt) out_row[p] = i;
            } else if (ord == ord_thr) {
                uint32_t tp = atomicAdd(&s_tie_pos, 1u);
                if (tp < tie_quota) out_row[strict_cnt + tp] = i;
            }
        }
    } else {
        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        const int n_warps = nthr >> 5;
        const uint32_t lane_mask_lt = (1u << lane) - 1u;
        for (int base = 0; base < n_items; base += nthr) {
            const int i = base + tid;
            const bool in_rng = (i < n_items);
            const uint32_t ord = in_rng ? fp32_to_ord(row[i]) : 0u;
            if (in_rng && ord > ord_thr) {
                uint32_t p = atomicAdd(&s_strict_pos, 1u);
                if (p < strict_cnt) out_row[p] = i;
            }
            const uint32_t tie_base = s_tie_pos;
            if (tie_base < tie_quota) {
                const bool is_tie = in_rng && (ord == ord_thr);
                const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, is_tie);
                if (lane == 0) s_warp_ties[warp_id] = (uint32_t)__popc(wmask);
                __syncthreads();
                if (tid == 0) {
                    uint32_t sum = 0u;
                    for (int w = 0; w < n_warps; ++w) {
                        uint32_t c = s_warp_ties[w];
                        s_warp_ties[w] = sum;
                        sum += c;
                    }
                    s_tie_pos = tie_base + sum;
                }
                __syncthreads();
                if (is_tie) {
                    uint32_t tp = tie_base + s_warp_ties[warp_id] + (uint32_t)__popc(wmask & lane_mask_lt);
                    if (tp < tie_quota) out_row[strict_cnt + tp] = i;
                }
                __syncthreads();
            }
        }
    }
}

template<int GRP, int D_DIM>
__global__ void quest_page_score_fp16_gqa_kernel(
    const half* __restrict__ Q,
    const half* __restrict__ Kmin,
    const half* __restrict__ Kmax,
    float* __restrict__ pscores,
    int Hq, int Hkv, int n_pages
) {
    constexpr int CH = D_DIM / 128;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int p = blockIdx.x * 8 + warp_id;
    const int hq_base = hkv * GRP;

    __shared__ float s_q[GRP][CH][4][32];
    for (int idx = tid; idx < GRP * D_DIM; idx += 256) {
        int g = idx / D_DIM;
        int d = idx % D_DIM;
        int c = d >> 7;
        int dl = d & 127;
        s_q[g][c][dl & 3][dl >> 2] = __half2float(Q[(size_t)(hq_base + g) * D_DIM + d]);
    }
    __syncthreads();
    if (p >= n_pages) return;

    const half* mnr = Kmin + ((size_t)hkv * (size_t)n_pages + (size_t)p) * D_DIM;
    const half* mxr = Kmax + ((size_t)hkv * (size_t)n_pages + (size_t)p) * D_DIM;
    float mn[CH][4], mx[CH][4];
    #pragma unroll
    for (int c = 0; c < CH; ++c) {
        load_half4(mnr + c * 128 + lane * 4, mn[c][0], mn[c][1], mn[c][2], mn[c][3]);
        load_half4(mxr + c * 128 + lane * 4, mx[c][0], mx[c][1], mx[c][2], mx[c][3]);
    }
    #pragma unroll
    for (int g = 0; g < GRP; ++g) {
        float acc = 0.0f;
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            float q0 = s_q[g][c][0][lane];
            float q1 = s_q[g][c][1][lane];
            float q2 = s_q[g][c][2][lane];
            float q3 = s_q[g][c][3][lane];
            acc += fmaxf(q0 * mn[c][0], q0 * mx[c][0])
                 + fmaxf(q1 * mn[c][1], q1 * mx[c][1])
                 + fmaxf(q2 * mn[c][2], q2 * mx[c][2])
                 + fmaxf(q3 * mn[c][3], q3 * mx[c][3]);
        }
        acc = warp_sum(acc);
        if (lane == 0) pscores[(size_t)(hq_base + g) * (size_t)n_pages + (size_t)p] = acc;
    }
}

__global__ void quest_page_score_fp16_kernel(
    const half* __restrict__ Q, const half* __restrict__ Kmin, const half* __restrict__ Kmax,
    float* __restrict__ pscores, int Hq, int Hkv, int n_pages, int D
) {
    const int hq = blockIdx.y, hkv = hq / (Hq / Hkv), p = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (p >= n_pages) return;
    float acc = 0.0f;
    const half* qr = Q + (size_t)hq * (size_t)D;
    const half* mnr = Kmin + ((size_t)hkv * (size_t)n_pages + (size_t)p) * (size_t)D;
    const half* mxr = Kmax + ((size_t)hkv * (size_t)n_pages + (size_t)p) * (size_t)D;
    for (int c = 0; c < D; c += 128) {
        float q0, q1, q2, q3, mn0, mn1, mn2, mn3, mx0, mx1, mx2, mx3;
        load_half4(qr + c + lane * 4, q0, q1, q2, q3);
        load_half4(mnr + c + lane * 4, mn0, mn1, mn2, mn3);
        load_half4(mxr + c + lane * 4, mx0, mx1, mx2, mx3);
        acc += fmaxf(q0 * mn0, q0 * mx0) + fmaxf(q1 * mn1, q1 * mx1)
             + fmaxf(q2 * mn2, q2 * mx2) + fmaxf(q3 * mn3, q3 * mx3);
    }
    acc = warp_sum(acc);
    if (lane == 0) pscores[(size_t)hq * (size_t)n_pages + (size_t)p] = acc;
}

template<int D_DIM>
__global__ void quest_sparse_attn_splitk_part(
    const half* __restrict__ Q, const half* __restrict__ K_exact, const half* __restrict__ V_exact,
    const int32_t* __restrict__ sel_pg, int Hq, int Hkv, int L, int P, int k_pages, int n_pages, int n_splits,
    float attn_scale,
    float* __restrict__ pO, float* __restrict__ pL, float* __restrict__ pM
) {
    constexpr int CH = D_DIM / 128;
    const int hq = blockIdx.y, sp = blockIdx.x, hkv = hq / (Hq / Hkv);
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const float inv_sd = (attn_scale > 0.0f) ? attn_scale : rsqrtf((float)D_DIM);
    __shared__ float s_q[D_DIM], s_wmax[8], s_wsum[8], s_wout[8][D_DIM];
    if (tid < D_DIM) s_q[tid] = __half2float(Q[(size_t)hq * D_DIM + tid]);
    __syncthreads();

    float q_r[CH][4];
    #pragma unroll
    for (int c = 0; c < CH; ++c) {
        q_r[c][0] = s_q[c * 128 + lane * 4 + 0];
        q_r[c][1] = s_q[c * 128 + lane * 4 + 1];
        q_r[c][2] = s_q[c * 128 + lane * 4 + 2];
        q_r[c][3] = s_q[c * 128 + lane * 4 + 3];
    }

    const half* Kh = K_exact + (size_t)hkv * (size_t)L * D_DIM;
    const half* Vh = V_exact + (size_t)hkv * (size_t)L * D_DIM;
    const int32_t* pg = sel_pg + (size_t)hq * (size_t)k_pages;
    const int total_tok = k_pages * P + (L - n_pages * P);
    const int chunk = (total_tok + n_splits - 1) / n_splits;
    const int i0 = sp * chunk, i1 = min(total_tok, i0 + chunk);

    float m_i = -1e30f, l_i = 0.0f;
    float o[CH][4];
    #pragma unroll
    for (int c = 0; c < CH; ++c) { o[c][0] = 0.0f; o[c][1] = 0.0f; o[c][2] = 0.0f; o[c][3] = 0.0f; }
    const bool p_pow2 = (P > 0) && ((P & (P - 1)) == 0);
    const int p_shift = p_pow2 ? (__ffs(P) - 1) : 0;
    const int p_mask = P - 1;
    const int kp_tok = k_pages * P;
    const int np_tok = n_pages * P;
    for (int idx = i0 + warp_id; idx < i1; idx += 8) {
        int t;
        if (idx < kp_tok) {
            int p_i = p_pow2 ? (idx >> p_shift) : (idx / P);
            int p_o = p_pow2 ? (idx & p_mask) : (idx % P);
            t = p_pow2 ? ((pg[p_i] << p_shift) | p_o) : (pg[p_i] * P + p_o);
        } else {
            t = np_tok + (idx - kp_tok);
        }
        const half* kr = Kh + (size_t)t * D_DIM;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            float k0, k1, k2, k3;
            load_half4(kr + c * 128 + lane * 4, k0, k1, k2, k3);
            dot += k0 * q_r[c][0] + k1 * q_r[c][1] + k2 * q_r[c][2] + k3 * q_r[c][3];
        }
        dot = __shfl_sync(0xFFFFFFFF, warp_sum(dot) * inv_sd, 0);
        float m_new = fmaxf(m_i, dot), alpha = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f, w = __expf(dot - m_new);
        l_i = l_i * alpha + w;
        const half* vr = Vh + (size_t)t * D_DIM;
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            float v0, v1, v2, v3;
            load_half4(vr + c * 128 + lane * 4, v0, v1, v2, v3);
            o[c][0] = o[c][0] * alpha + w * v0;
            o[c][1] = o[c][1] * alpha + w * v1;
            o[c][2] = o[c][2] * alpha + w * v2;
            o[c][3] = o[c][3] * alpha + w * v3;
        }
        m_i = m_new;
    }
    if (lane == 0) { s_wmax[warp_id] = m_i; s_wsum[warp_id] = l_i; }
    #pragma unroll
    for (int c = 0; c < CH; ++c) {
        s_wout[warp_id][c * 128 + lane * 4 + 0] = o[c][0];
        s_wout[warp_id][c * 128 + lane * 4 + 1] = o[c][1];
        s_wout[warp_id][c * 128 + lane * 4 + 2] = o[c][2];
        s_wout[warp_id][c * 128 + lane * 4 + 3] = o[c][3];
    }
    __syncthreads();
    if (tid < D_DIM) {
        float mg = -1e30f;
        for (int w = 0; w < 8; ++w) if (s_wsum[w] > 0.0f && s_wmax[w] > mg) mg = s_wmax[w];
        float num = 0.0f, den = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (s_wsum[w] > 0.0f) {
                float sc = __expf(s_wmax[w] - mg);
                den += s_wsum[w] * sc;
                num += s_wout[w][tid] * sc;
            }
        }
        pO[((size_t)hq * (size_t)n_splits + (size_t)sp) * D_DIM + tid] = num;
        if (tid == 0) { pL[(size_t)hq * (size_t)n_splits + (size_t)sp] = den; pM[(size_t)hq * (size_t)n_splits + (size_t)sp] = mg; }
    }
}

__global__ void quest_splitk_combine_lse(
    const float* __restrict__ pO, const float* __restrict__ pL, const float* __restrict__ pM,
    int Hq, int D, int n_splits, half* __restrict__ O_out, float* __restrict__ lse_out
) {
    const int hq = blockIdx.x, d = threadIdx.x;
    if (d >= D) return;
    float mg = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        if (pL[(size_t)hq * (size_t)n_splits + (size_t)s] > 0.0f) {
            float m = pM[(size_t)hq * (size_t)n_splits + (size_t)s];
            if (m > mg) mg = m;
        }
    }
    float num = 0.0f, den = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        float l = pL[(size_t)hq * (size_t)n_splits + (size_t)s];
        if (l > 0.0f) {
            float sc = __expf(pM[(size_t)hq * (size_t)n_splits + (size_t)s] - mg);
            den += l * sc;
            num += pO[((size_t)hq * (size_t)n_splits + (size_t)s) * (size_t)D + d] * sc;
        }
    }
    O_out[(size_t)hq * (size_t)D + d] = __float2half(num / (den + 1e-12f));
    if (d == 0 && lse_out != nullptr) lse_out[hq] = mg + logf(fmaxf(den, 1e-30f));
}

// ============================================================================
// BASELINE 2: SHADOWKV SVD (Sun et al., ICML 2025) — TOKEN SPARSE SPLIT-K
// ============================================================================
template<int D_DIM>
__global__ void shadowkv_sparse_attn_splitk_part(
    const half* __restrict__ Q, const half* __restrict__ K_exact, const half* __restrict__ V_exact,
    const int32_t* __restrict__ top_idx, int Hq, int Hkv, int L,
    int n_sink, int k_sparse, int local_start, int n_splits, float attn_scale,
    float* __restrict__ pO, float* __restrict__ pL, float* __restrict__ pM
) {
    constexpr int CH = D_DIM / 128;
    const int hq = blockIdx.y, sp = blockIdx.x, hkv = hq / (Hq / Hkv);
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const float inv_sd = (attn_scale > 0.0f) ? attn_scale : rsqrtf((float)D_DIM);
    __shared__ float s_q[D_DIM], s_wmax[8], s_wsum[8], s_wout[8][D_DIM];
    if (tid < D_DIM) s_q[tid] = __half2float(Q[(size_t)hq * D_DIM + tid]);
    __syncthreads();

    float q_r[CH][4];
    #pragma unroll
    for (int c = 0; c < CH; ++c) {
        q_r[c][0] = s_q[c * 128 + lane * 4 + 0];
        q_r[c][1] = s_q[c * 128 + lane * 4 + 1];
        q_r[c][2] = s_q[c * 128 + lane * 4 + 2];
        q_r[c][3] = s_q[c * 128 + lane * 4 + 3];
    }

    const half* Kh = K_exact + (size_t)hkv * (size_t)L * D_DIM;
    const half* Vh = V_exact + (size_t)hkv * (size_t)L * D_DIM;
    const int32_t* ti = top_idx + (size_t)hq * (size_t)k_sparse;
    const int n_local = L - local_start;
    const int total_tok = n_sink + k_sparse + n_local;
    const int chunk = (total_tok + n_splits - 1) / n_splits;
    const int i0 = sp * chunk, i1 = min(total_tok, i0 + chunk);

    float m_i = -1e30f, l_i = 0.0f;
    float o[CH][4];
    #pragma unroll
    for (int c = 0; c < CH; ++c) { o[c][0] = 0.0f; o[c][1] = 0.0f; o[c][2] = 0.0f; o[c][3] = 0.0f; }
    for (int idx = i0 + warp_id; idx < i1; idx += 8) {
        int t;
        if (idx < n_sink) t = idx;
        else if (idx < n_sink + k_sparse) t = ti[idx - n_sink];
        else t = local_start + (idx - n_sink - k_sparse);

        const half* kr = Kh + (size_t)t * D_DIM;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            float k0, k1, k2, k3;
            load_half4(kr + c * 128 + lane * 4, k0, k1, k2, k3);
            dot += k0 * q_r[c][0] + k1 * q_r[c][1] + k2 * q_r[c][2] + k3 * q_r[c][3];
        }
        dot = __shfl_sync(0xFFFFFFFF, warp_sum(dot) * inv_sd, 0);
        float m_new = fmaxf(m_i, dot), alpha = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f, w = __expf(dot - m_new);
        l_i = l_i * alpha + w;
        const half* vr = Vh + (size_t)t * D_DIM;
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            float v0, v1, v2, v3;
            load_half4(vr + c * 128 + lane * 4, v0, v1, v2, v3);
            o[c][0] = o[c][0] * alpha + w * v0;
            o[c][1] = o[c][1] * alpha + w * v1;
            o[c][2] = o[c][2] * alpha + w * v2;
            o[c][3] = o[c][3] * alpha + w * v3;
        }
        m_i = m_new;
    }
    if (lane == 0) { s_wmax[warp_id] = m_i; s_wsum[warp_id] = l_i; }
    #pragma unroll
    for (int c = 0; c < CH; ++c) {
        s_wout[warp_id][c * 128 + lane * 4 + 0] = o[c][0];
        s_wout[warp_id][c * 128 + lane * 4 + 1] = o[c][1];
        s_wout[warp_id][c * 128 + lane * 4 + 2] = o[c][2];
        s_wout[warp_id][c * 128 + lane * 4 + 3] = o[c][3];
    }
    __syncthreads();
    if (tid < D_DIM) {
        float mg = -1e30f;
        for (int w = 0; w < 8; ++w) if (s_wsum[w] > 0.0f && s_wmax[w] > mg) mg = s_wmax[w];
        float num = 0.0f, den = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (s_wsum[w] > 0.0f) {
                float sc = __expf(s_wmax[w] - mg);
                den += s_wsum[w] * sc;
                num += s_wout[w][tid] * sc;
            }
        }
        pO[((size_t)hq * (size_t)n_splits + (size_t)sp) * D_DIM + tid] = num;
        if (tid == 0) { pL[(size_t)hq * (size_t)n_splits + (size_t)sp] = den; pM[(size_t)hq * (size_t)n_splits + (size_t)sp] = mg; }
    }
}

// ============================================================================
// BASELINE 3: KIVI-2BIT (Liu et al., ICML 2024) — D=128 & D=256
// ============================================================================
template<int D_DIM>
__global__ void kivi_quant_k_kernel(
    const half* __restrict__ K_fp16,
    uint8_t* __restrict__ K_q,       // (Hkv, L_q, D_DIM/4)
    half* __restrict__ K_min,        // (Hkv, n_groups, D_DIM)
    half* __restrict__ K_scale,      // (Hkv, n_groups, D_DIM)
    int Hkv, int L, int L_q, int n_groups
) {
    constexpr int BP = D_DIM / 4;
    const int hkv = blockIdx.y;
    const int g = blockIdx.x;
    const int d = threadIdx.x; // 0..D_DIM-1
    const int lane = d & 31;
    if (g >= n_groups) return;

    const half* Kh = K_fp16 + (size_t)hkv * (size_t)L * D_DIM;
    const size_t t_base = (size_t)g * 64;
    float mn = 1e30f, mx = -1e30f;
    for (int i = 0; i < 64; ++i) {
        float v = __half2float(Kh[(t_base + (size_t)i) * D_DIM + d]);
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    float sc = fmaxf((mx - mn) * (1.0f / 3.0f), 1e-6f);
    half mn_h = __float2half(mn);
    half sc_h = __float2half(sc);
    float mn_f = __half2float(mn_h);
    float sc_f = fmaxf(__half2float(sc_h), 1e-6f);
    sc_h = __float2half(sc_f);
    float inv_sc = 1.0f / sc_f;

    const size_t goff = ((size_t)hkv * (size_t)n_groups + (size_t)g) * D_DIM + d;
    K_min[goff] = mn_h;
    K_scale[goff] = sc_h;

    uint8_t* Kqh = K_q + (size_t)hkv * (size_t)L_q * BP;
    for (int i = 0; i < 64; ++i) {
        float v = __half2float(Kh[(t_base + (size_t)i) * D_DIM + d]);
        int q = max(0, min(3, __float2int_rn((v - mn_f) * inv_sc)));
        int q0 = __shfl_sync(0xFFFFFFFF, q, (lane & ~3) + 0);
        int q1 = __shfl_sync(0xFFFFFFFF, q, (lane & ~3) + 1);
        int q2 = __shfl_sync(0xFFFFFFFF, q, (lane & ~3) + 2);
        int q3 = __shfl_sync(0xFFFFFFFF, q, (lane & ~3) + 3);
        if ((lane & 3) == 0) {
            Kqh[(t_base + (size_t)i) * BP + (d >> 2)] = (uint8_t)(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
        }
    }
}

template<int D_DIM>
__global__ void kivi_quant_v_kernel(
    const half* __restrict__ V_fp16,
    uint8_t* __restrict__ V_q,       // (Hkv, L_q, D_DIM/4)
    half* __restrict__ V_min,        // (Hkv, L_q, D_DIM/64)
    half* __restrict__ V_scale,      // (Hkv, L_q, D_DIM/64)
    int Hkv, int L, int L_q
) {
    constexpr int CH = D_DIM / 128;
    constexpr int BP = D_DIM / 4;
    constexpr int VG = D_DIM / 64;
    const int hkv = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 8 + warp_id;
    if (t >= L_q) return;

    const half* vr = V_fp16 + ((size_t)hkv * (size_t)L + (size_t)t) * D_DIM;
    #pragma unroll
    for (int c = 0; c < CH; ++c) {
        float v0, v1, v2, v3;
        load_half4(vr + c * 128 + lane * 4, v0, v1, v2, v3);
        float mn = fminf(fminf(v0, v1), fminf(v2, v3));
        float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFF, mn, off));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFF, mx, off));
        }
        float sc = fmaxf((mx - mn) * (1.0f / 3.0f), 1e-6f);
        half mn_h = __float2half(mn);
        float mn_f = __half2float(mn_h);
        float sc_f = fmaxf(__half2float(__float2half(sc)), 1e-6f);
        half sc_h = __float2half(sc_f);
        float inv_sc = 1.0f / sc_f;

        if (lane == 0) {
            V_min[((size_t)hkv * (size_t)L_q + (size_t)t) * VG + c * 2 + 0] = mn_h;
            V_scale[((size_t)hkv * (size_t)L_q + (size_t)t) * VG + c * 2 + 0] = sc_h;
        } else if (lane == 16) {
            V_min[((size_t)hkv * (size_t)L_q + (size_t)t) * VG + c * 2 + 1] = mn_h;
            V_scale[((size_t)hkv * (size_t)L_q + (size_t)t) * VG + c * 2 + 1] = sc_h;
        }
        int q0 = max(0, min(3, __float2int_rn((v0 - mn_f) * inv_sc)));
        int q1 = max(0, min(3, __float2int_rn((v1 - mn_f) * inv_sc)));
        int q2 = max(0, min(3, __float2int_rn((v2 - mn_f) * inv_sc)));
        int q3 = max(0, min(3, __float2int_rn((v3 - mn_f) * inv_sc)));
        V_q[((size_t)hkv * (size_t)L_q + (size_t)t) * BP + c * 32 + lane] = (uint8_t)(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
    }
}

// v32h Fairness Upgrade (P3): 4-token/warp vectorized uint32_t + group-64 softmax KIVI-2bit.
// Preserves exact cache layout and <1e-4 parity vs ref_kivi2_pytorch while reducing:
//   MUFU.EX2 by 42.7x, o_reg*alpha by 64x, LDG by 7.1x, and warp SHFL by 6.6x.
template<int GRP, int D_DIM>
struct alignas(16) KiviQShared {
    float q[GRP][D_DIM];
};

template<int D_DIM>
union alignas(16) KiviWarpKV {
    struct { uint16_t km[D_DIM]; uint16_t ks[D_DIM]; } k;
    struct { uint16_t vmn[64 * (D_DIM / 64)]; uint16_t vsc[64 * (D_DIM / 64)]; uint32_t vq[D_DIM / 4]; } v;
};

template<int GRP, int D_DIM>
union alignas(16) KiviWorkShared {
    float s_sc[8][GRP][64];
    float s_wout[8][D_DIM];
};

template<int GRP, int D_DIM>
__global__ void kivi_decode_splitk_part(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ K_q,
    const half* __restrict__ K_min,
    const half* __restrict__ K_scale,
    const uint8_t* __restrict__ V_q,
    const half* __restrict__ V_min,
    const half* __restrict__ V_scale,
    int Hq, int Hkv, int L_q, int n_groups, int n_splits, float attn_scale,
    float* __restrict__ pO, float* __restrict__ pL, float* __restrict__ pM
) {
    constexpr int CH = D_DIM / 128;
    constexpr int BP = D_DIM / 4;
    constexpr int VG = D_DIM / 64;
    static_assert(
        sizeof(KiviQShared<GRP, D_DIM>) + 8 * sizeof(KiviWarpKV<D_DIM>) + sizeof(KiviWorkShared<GRP, D_DIM>) + 64 <= 49152,
        "kivi_decode_splitk_part static SMEM must remain <= 48 KB"
    );
    const int hkv = blockIdx.y;
    const int sp = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int sub_t = lane >> 3;   // 0..3 (4 tokens processed simultaneously per warp in Pass 1)
    const int d_lane = lane & 7;   // 0..7 (8 lanes per token, 16 channels = 1 uint32_t per chunk)
    const int hq_base = hkv * GRP;
    const float inv_sd = (attn_scale > 0.0f) ? attn_scale : rsqrtf((float)D_DIM);

    // Total static SMEM (all strictly <= 25.1 KB << 48 KB on T4 sm_75 & L4 sm_89):
    //   D=128, GRP=8: 4096 + 5120 + 16384 + 64 = 25,664 B (25.06 KB)
    //   D=128, GRP=7: 3584 + 5120 + 14336 + 64 = 23,104 B (22.56 KB)
    //   D=256, GRP=4: 4096 + 10240 + 8192 + 64 = 22,592 B (22.06 KB)
    // Per-warp KiviWarpKV[8] guarantees disjoint warp storage with trivial uint16_t fields.
    __shared__ KiviQShared<GRP, D_DIM> s_q_box;
    __shared__ KiviWarpKV<D_DIM> kv_u[8];
    __shared__ KiviWorkShared<GRP, D_DIM> smem_u;
    __shared__ float s_wmax[8], s_wsum[8];

    for (int idx = tid; idx < GRP * D_DIM; idx += 256) {
        int g = idx / D_DIM;
        int d = idx % D_DIM;
        s_q_box.q[g][d] = __half2float(Q[(size_t)(hq_base + g) * D_DIM + d]);
    }
    __syncthreads();

    const uint8_t* Kqh = K_q + (size_t)hkv * (size_t)L_q * BP;
    const uint8_t* Vqh = V_q + (size_t)hkv * (size_t)L_q * BP;
    const half* Kmh = K_min + (size_t)hkv * (size_t)n_groups * D_DIM;
    const half* Ksh = K_scale + (size_t)hkv * (size_t)n_groups * D_DIM;
    const half* Vmh = V_min + (size_t)hkv * (size_t)L_q * VG;
    const half* Vsh = V_scale + (size_t)hkv * (size_t)L_q * VG;
    const int vgrp = lane >> 4;

    const int g_per_sp = (n_groups + n_splits - 1) / n_splits;
    const int g0 = sp * g_per_sp;
    const int g1 = min(n_groups, g0 + g_per_sp);

    float m_i[GRP], l_i[GRP], o_reg[GRP][CH][4];
    #pragma unroll
    for (int gh = 0; gh < GRP; ++gh) {
        m_i[gh] = -1e30f; l_i[gh] = 0.0f;
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            o_reg[gh][c][0] = 0.0f; o_reg[gh][c][1] = 0.0f; o_reg[gh][c][2] = 0.0f; o_reg[gh][c][3] = 0.0f;
        }
    }

    for (int g = g0 + warp_id; g < g1; g += 8) {
        const size_t t_base = (size_t)g * 64;

        // ---- Pass 1: Coalesced 4-token/warp Q @ K_g^T (128B LDG.E, LDS.128, 3 SHFL/head) ----
        const uint32_t* km_src = reinterpret_cast<const uint32_t*>(Kmh + (size_t)g * D_DIM);
        const uint32_t* ks_src = reinterpret_cast<const uint32_t*>(Ksh + (size_t)g * D_DIM);
        uint32_t* km_dst = reinterpret_cast<uint32_t*>(kv_u[warp_id].k.km);
        uint32_t* ks_dst = reinterpret_cast<uint32_t*>(kv_u[warp_id].k.ks);
        #pragma unroll
        for (int j = 0; j < D_DIM / 64; ++j) {
            km_dst[j * 32 + lane] = km_src[j * 32 + lane];
            ks_dst[j * 32 + lane] = ks_src[j * 32 + lane];
        }
        __syncwarp();

        const half* s_km_h = reinterpret_cast<const half*>(kv_u[warp_id].k.km);
        const half* s_ks_h = reinterpret_cast<const half*>(kv_u[warp_id].k.ks);

        for (int i4 = 0; i4 < 16; ++i4) {
            const size_t t = t_base + (size_t)i4 * 4 + (size_t)sub_t;
            const uint32_t* kq_row = reinterpret_cast<const uint32_t*>(Kqh + t * BP);
            float dot[GRP];
            #pragma unroll
            for (int gh = 0; gh < GRP; ++gh) dot[gh] = 0.0f;

            #pragma unroll
            for (int c = 0; c < CH; ++c) {
                uint32_t kw = kq_row[c * 8 + d_lane];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int d0 = c * 128 + d_lane * 16 + b * 4;
                    const uint32_t kb = (kw >> (b * 8)) & 0xFFu;
                    float km0, km1, km2, km3, ks0, ks1, ks2, ks3;
                    load_half4(s_km_h + d0, km0, km1, km2, km3);
                    load_half4(s_ks_h + d0, ks0, ks1, ks2, ks3);
                    const float kd0 = km0 + ks0 * (float)(kb & 3u);
                    const float kd1 = km1 + ks1 * (float)((kb >> 2) & 3u);
                    const float kd2 = km2 + ks2 * (float)((kb >> 4) & 3u);
                    const float kd3 = km3 + ks3 * (float)((kb >> 6) & 3u);
                    #pragma unroll
                    for (int gh = 0; gh < GRP; ++gh) {
                        float4 qv = *reinterpret_cast<const float4*>(&s_q_box.q[gh][d0]);
                        dot[gh] += qv.x * kd0 + qv.y * kd1 + qv.z * kd2 + qv.w * kd3;
                    }
                }
            }
            #pragma unroll
            for (int gh = 0; gh < GRP; ++gh) {
                float v = dot[gh];
                v += __shfl_down_sync(0xFFFFFFFF, v, 4);
                v += __shfl_down_sync(0xFFFFFFFF, v, 2);
                v += __shfl_down_sync(0xFFFFFFFF, v, 1);
                if (d_lane == 0) smem_u.s_sc[warp_id][gh][i4 * 4 + sub_t] = v * inv_sd;
            }
        }
        __syncwarp();

        // ---- Step 1.5: Parallel group-64 softmax (32 tokens/warp, 1 rescale per 64 toks) ----
        #pragma unroll
        for (int gh = 0; gh < GRP; ++gh) {
            float s0 = smem_u.s_sc[warp_id][gh][lane];
            float s1 = smem_u.s_sc[warp_id][gh][lane + 32];
            float mg = fmaxf(s0, s1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mg = fmaxf(mg, __shfl_xor_sync(0xFFFFFFFF, mg, off));
            }
            float m_new = fmaxf(m_i[gh], mg);
            float alpha = (l_i[gh] > 0.0f) ? __expf(m_i[gh] - m_new) : 0.0f;
            float w0 = __expf(s0 - m_new);
            float w1 = __expf(s1 - m_new);
            smem_u.s_sc[warp_id][gh][lane]      = w0;
            smem_u.s_sc[warp_id][gh][lane + 32] = w1;
            float ls = w0 + w1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                ls += __shfl_xor_sync(0xFFFFFFFF, ls, off);
            }
            l_i[gh] = l_i[gh] * alpha + ls;
            m_i[gh] = m_new;
            #pragma unroll
            for (int c = 0; c < CH; ++c) {
                o_reg[gh][c][0] *= alpha;
                o_reg[gh][c][1] *= alpha;
                o_reg[gh][c][2] *= alpha;
                o_reg[gh][c][3] *= alpha;
            }
        }
        __syncwarp();

        // ---- Pass 2: Coalesced 4-token V_q + bulk V_min/V_scale accumulation (0 alpha muls) ----
        const uint32_t* vmn_src = reinterpret_cast<const uint32_t*>(Vmh + t_base * VG);
        const uint32_t* vsc_src = reinterpret_cast<const uint32_t*>(Vsh + t_base * VG);
        uint32_t* vmn_dst = reinterpret_cast<uint32_t*>(kv_u[warp_id].v.vmn);
        uint32_t* vsc_dst = reinterpret_cast<uint32_t*>(kv_u[warp_id].v.vsc);
        #pragma unroll
        for (int j = 0; j < VG; ++j) {
            vmn_dst[j * 32 + lane] = vmn_src[j * 32 + lane];
            vsc_dst[j * 32 + lane] = vsc_src[j * 32 + lane];
        }
        const half* s_vmn_h = reinterpret_cast<const half*>(kv_u[warp_id].v.vmn);
        const half* s_vsc_h = reinterpret_cast<const half*>(kv_u[warp_id].v.vsc);
        const uint8_t* vq_bytes = reinterpret_cast<const uint8_t*>(kv_u[warp_id].v.vq);

        for (int i4 = 0; i4 < 16; ++i4) {
            const uint32_t* vq_src = reinterpret_cast<const uint32_t*>(Vqh + (t_base + (size_t)i4 * 4) * BP);
            __syncwarp();
            #pragma unroll
            for (int c = 0; c < CH; ++c) {
                kv_u[warp_id].v.vq[c * 32 + lane] = vq_src[c * 32 + lane];
            }
            __syncwarp();

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int tok_i = i4 * 4 + k;
                float vd[CH][4];
                #pragma unroll
                for (int c = 0; c < CH; ++c) {
                    const uint8_t vb = vq_bytes[k * BP + c * 32 + lane];
                    const float vmn = __half2float(s_vmn_h[tok_i * VG + c * 2 + vgrp]);
                    const float vsc = __half2float(s_vsc_h[tok_i * VG + c * 2 + vgrp]);
                    vd[c][0] = vmn + vsc * (float)(vb & 3u);
                    vd[c][1] = vmn + vsc * (float)((vb >> 2) & 3u);
                    vd[c][2] = vmn + vsc * (float)((vb >> 4) & 3u);
                    vd[c][3] = vmn + vsc * (float)((vb >> 6) & 3u);
                }
                #pragma unroll
                for (int gh = 0; gh < GRP; ++gh) {
                    const float w = smem_u.s_sc[warp_id][gh][tok_i];
                    #pragma unroll
                    for (int c = 0; c < CH; ++c) {
                        o_reg[gh][c][0] += w * vd[c][0];
                        o_reg[gh][c][1] += w * vd[c][1];
                        o_reg[gh][c][2] += w * vd[c][2];
                        o_reg[gh][c][3] += w * vd[c][3];
                    }
                }
            }
        }
        __syncwarp();
    }

    // Wait for all warps to finish reading smem_u.s_sc before reusing smem_u.s_wout
    __syncthreads();

    #pragma unroll
    for (int gh = 0; gh < GRP; ++gh) {
        int hq = hq_base + gh;
        if (lane == 0) { s_wmax[warp_id] = m_i[gh]; s_wsum[warp_id] = l_i[gh]; }
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            smem_u.s_wout[warp_id][c * 128 + lane * 4 + 0] = o_reg[gh][c][0];
            smem_u.s_wout[warp_id][c * 128 + lane * 4 + 1] = o_reg[gh][c][1];
            smem_u.s_wout[warp_id][c * 128 + lane * 4 + 2] = o_reg[gh][c][2];
            smem_u.s_wout[warp_id][c * 128 + lane * 4 + 3] = o_reg[gh][c][3];
        }
        __syncthreads();
        if (tid < D_DIM) {
            float mg = -1e30f;
            for (int w = 0; w < 8; ++w) if (s_wsum[w] > 0.0f && s_wmax[w] > mg) mg = s_wmax[w];
            float num = 0.0f, den = 0.0f;
            for (int w = 0; w < 8; ++w) {
                if (s_wsum[w] > 0.0f) {
                    float sc = __expf(s_wmax[w] - mg);
                    den += s_wsum[w] * sc;
                    num += smem_u.s_wout[w][tid] * sc;
                }
            }
            pO[((size_t)hq * (size_t)n_splits + (size_t)sp) * D_DIM + tid] = num;
            if (tid == 0) {
                pL[(size_t)hq * (size_t)n_splits + (size_t)sp] = den;
                pM[(size_t)hq * (size_t)n_splits + (size_t)sp] = mg;
            }
        }
        __syncthreads();
    }
}

template<int D_DIM>
__global__ void kivi_combine_residual_kernel(
    const half* __restrict__ Q,
    const half* __restrict__ K_res,
    const half* __restrict__ V_res,
    const float* __restrict__ pO, const float* __restrict__ pL, const float* __restrict__ pM,
    int Hq, int Hkv, int L_res, int n_splits, float attn_scale,
    half* __restrict__ O_out, float* __restrict__ lse_out
) {
    constexpr int CH = D_DIM / 128;
    const int hq = blockIdx.x, hkv = hq / (Hq / Hkv), tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const float inv_sd = (attn_scale > 0.0f) ? attn_scale : rsqrtf((float)D_DIM);
    __shared__ float s_q[D_DIM], s_wmax[8], s_wsum[8], s_wout[8][D_DIM];
    if (tid < D_DIM) s_q[tid] = __half2float(Q[(size_t)hq * D_DIM + tid]);
    __syncthreads();

    float q_r[CH][4];
    #pragma unroll
    for (int c = 0; c < CH; ++c) {
        q_r[c][0] = s_q[c * 128 + lane * 4 + 0];
        q_r[c][1] = s_q[c * 128 + lane * 4 + 1];
        q_r[c][2] = s_q[c * 128 + lane * 4 + 2];
        q_r[c][3] = s_q[c * 128 + lane * 4 + 3];
    }

    const half* Kh = K_res + (size_t)hkv * (size_t)L_res * D_DIM;
    const half* Vh = V_res + (size_t)hkv * (size_t)L_res * D_DIM;
    float m_i = -1e30f, l_i = 0.0f;
    float o[CH][4];
    #pragma unroll
    for (int c = 0; c < CH; ++c) { o[c][0] = 0.0f; o[c][1] = 0.0f; o[c][2] = 0.0f; o[c][3] = 0.0f; }

    for (int t = warp_id; t < L_res; t += 8) {
        const half* kr = Kh + (size_t)t * D_DIM;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            float k0, k1, k2, k3;
            load_half4(kr + c * 128 + lane * 4, k0, k1, k2, k3);
            dot += k0 * q_r[c][0] + k1 * q_r[c][1] + k2 * q_r[c][2] + k3 * q_r[c][3];
        }
        dot = __shfl_sync(0xFFFFFFFF, warp_sum(dot) * inv_sd, 0);
        float m_new = fmaxf(m_i, dot), alpha = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f, w = __expf(dot - m_new);
        l_i = l_i * alpha + w;
        const half* vr = Vh + (size_t)t * D_DIM;
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            float v0, v1, v2, v3;
            load_half4(vr + c * 128 + lane * 4, v0, v1, v2, v3);
            o[c][0] = o[c][0] * alpha + w * v0;
            o[c][1] = o[c][1] * alpha + w * v1;
            o[c][2] = o[c][2] * alpha + w * v2;
            o[c][3] = o[c][3] * alpha + w * v3;
        }
        m_i = m_new;
    }
    if (lane == 0) { s_wmax[warp_id] = m_i; s_wsum[warp_id] = l_i; }
    #pragma unroll
    for (int c = 0; c < CH; ++c) {
        s_wout[warp_id][c * 128 + lane * 4 + 0] = o[c][0];
        s_wout[warp_id][c * 128 + lane * 4 + 1] = o[c][1];
        s_wout[warp_id][c * 128 + lane * 4 + 2] = o[c][2];
        s_wout[warp_id][c * 128 + lane * 4 + 3] = o[c][3];
    }
    __syncthreads();

    if (tid < D_DIM) {
        float mg = -1e30f;
        for (int s = 0; s < n_splits; ++s) {
            if (pL[(size_t)hq * (size_t)n_splits + (size_t)s] > 0.0f) {
                float m = pM[(size_t)hq * (size_t)n_splits + (size_t)s];
                if (m > mg) mg = m;
            }
        }
        for (int w = 0; w < 8; ++w) if (s_wsum[w] > 0.0f && s_wmax[w] > mg) mg = s_wmax[w];
        float num = 0.0f, den = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            float l = pL[(size_t)hq * (size_t)n_splits + (size_t)s];
            if (l > 0.0f) {
                float sc = __expf(pM[(size_t)hq * (size_t)n_splits + (size_t)s] - mg);
                den += l * sc;
                num += pO[((size_t)hq * (size_t)n_splits + (size_t)s) * D_DIM + tid] * sc;
            }
        }
        for (int w = 0; w < 8; ++w) {
            if (s_wsum[w] > 0.0f) {
                float sc = __expf(s_wmax[w] - mg);
                den += s_wsum[w] * sc;
                num += s_wout[w][tid] * sc;
            }
        }
        O_out[(size_t)hq * D_DIM + tid] = __float2half(num / (den + 1e-12f));
        if (tid == 0 && lse_out != nullptr) lse_out[hq] = mg + logf(fmaxf(den, 1e-30f));
    }
}

// ============================================================================
// BASELINE 4: EXACT FP16 PCIe UVA SPLIT-K ATTENTION (GQA-FUSED, D=128 & D=256)
//   Optimal 1x PCIe read per KV head reused across all GRP query heads.
// ============================================================================
template<int GRP, int D_DIM>
__global__ void exact_fp16_uva_splitk_part_gqa(
    const half* __restrict__ Q,
    const half* __restrict__ K_exact,
    const half* __restrict__ V_exact,
    int Hq, int Hkv, int L, int n_splits, float attn_scale,
    float* __restrict__ pO, float* __restrict__ pL, float* __restrict__ pM
) {
    constexpr int CH = D_DIM / 128;
    const int hkv = blockIdx.y;
    const int sp = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int hq_base = hkv * GRP;
    const float inv_sd = (attn_scale > 0.0f) ? attn_scale : rsqrtf((float)D_DIM);

    __shared__ float s_q[GRP][CH][4][32];
    __shared__ float s_wmax[8], s_wsum[8], s_wout[8][D_DIM];

    for (int idx = tid; idx < GRP * D_DIM; idx += 256) {
        int g = idx / D_DIM;
        int d = idx % D_DIM;
        int c = d >> 7;
        int dl = d & 127;
        s_q[g][c][dl & 3][dl >> 2] = __half2float(Q[(size_t)(hq_base + g) * D_DIM + d]);
    }
    __syncthreads();

    const half* Kh = K_exact + (size_t)hkv * (size_t)L * D_DIM;
    const half* Vh = V_exact + (size_t)hkv * (size_t)L * D_DIM;

    const int chunk = (L + n_splits - 1) / n_splits;
    const int t0 = sp * chunk;
    const int t1 = min(L, t0 + chunk);

    float m_i[GRP], l_i[GRP], o_reg[GRP][CH][4];
    #pragma unroll
    for (int gh = 0; gh < GRP; ++gh) {
        m_i[gh] = -1e30f; l_i[gh] = 0.0f;
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            o_reg[gh][c][0] = 0.0f; o_reg[gh][c][1] = 0.0f; o_reg[gh][c][2] = 0.0f; o_reg[gh][c][3] = 0.0f;
        }
    }

    for (int t = t0 + warp_id; t < t1; t += 8) {
        const half* kr = Kh + (size_t)t * D_DIM;
        const half* vr = Vh + (size_t)t * D_DIM;
        float kd[CH][4], vd[CH][4];
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            load_half4(kr + c * 128 + lane * 4, kd[c][0], kd[c][1], kd[c][2], kd[c][3]);
            load_half4(vr + c * 128 + lane * 4, vd[c][0], vd[c][1], vd[c][2], vd[c][3]);
        }
        #pragma unroll
        for (int gh = 0; gh < GRP; ++gh) {
            float dot = 0.0f;
            #pragma unroll
            for (int c = 0; c < CH; ++c) {
                dot += s_q[gh][c][0][lane] * kd[c][0] + s_q[gh][c][1][lane] * kd[c][1]
                     + s_q[gh][c][2][lane] * kd[c][2] + s_q[gh][c][3][lane] * kd[c][3];
            }
            dot = __shfl_sync(0xFFFFFFFF, warp_sum(dot) * inv_sd, 0);
            float m_new = fmaxf(m_i[gh], dot);
            float alpha = (l_i[gh] > 0.0f) ? __expf(m_i[gh] - m_new) : 0.0f;
            float w = __expf(dot - m_new);
            l_i[gh] = l_i[gh] * alpha + w;
            #pragma unroll
            for (int c = 0; c < CH; ++c) {
                o_reg[gh][c][0] = o_reg[gh][c][0] * alpha + w * vd[c][0];
                o_reg[gh][c][1] = o_reg[gh][c][1] * alpha + w * vd[c][1];
                o_reg[gh][c][2] = o_reg[gh][c][2] * alpha + w * vd[c][2];
                o_reg[gh][c][3] = o_reg[gh][c][3] * alpha + w * vd[c][3];
            }
            m_i[gh] = m_new;
        }
    }

    #pragma unroll
    for (int gh = 0; gh < GRP; ++gh) {
        int hq = hq_base + gh;
        if (lane == 0) { s_wmax[warp_id] = m_i[gh]; s_wsum[warp_id] = l_i[gh]; }
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            s_wout[warp_id][c * 128 + lane * 4 + 0] = o_reg[gh][c][0];
            s_wout[warp_id][c * 128 + lane * 4 + 1] = o_reg[gh][c][1];
            s_wout[warp_id][c * 128 + lane * 4 + 2] = o_reg[gh][c][2];
            s_wout[warp_id][c * 128 + lane * 4 + 3] = o_reg[gh][c][3];
        }
        __syncthreads();
        if (tid < D_DIM) {
            float mg = -1e30f;
            for (int w = 0; w < 8; ++w) if (s_wsum[w] > 0.0f && s_wmax[w] > mg) mg = s_wmax[w];
            float num = 0.0f, den = 0.0f;
            for (int w = 0; w < 8; ++w) {
                if (s_wsum[w] > 0.0f) {
                    float sc = __expf(s_wmax[w] - mg);
                    den += s_wsum[w] * sc;
                    num += s_wout[w][tid] * sc;
                }
            }
            pO[((size_t)hq * (size_t)n_splits + (size_t)sp) * D_DIM + tid] = num;
            if (tid == 0) {
                pL[(size_t)hq * (size_t)n_splits + (size_t)sp] = den;
                pM[(size_t)hq * (size_t)n_splits + (size_t)sp] = mg;
            }
        }
        __syncthreads();
    }
}

template<int D_DIM>
__global__ void exact_fp16_uva_splitk_part_generic(
    const half* __restrict__ Q,
    const half* __restrict__ K_exact,
    const half* __restrict__ V_exact,
    int Hq, int Hkv, int L, int n_splits, float attn_scale,
    float* __restrict__ pO, float* __restrict__ pL, float* __restrict__ pM
) {
    constexpr int CH = D_DIM / 128;
    const int hq = blockIdx.y, sp = blockIdx.x, hkv = hq / (Hq / Hkv);
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const float inv_sd = (attn_scale > 0.0f) ? attn_scale : rsqrtf((float)D_DIM);
    __shared__ float s_q[D_DIM], s_wmax[8], s_wsum[8], s_wout[8][D_DIM];
    if (tid < D_DIM) s_q[tid] = __half2float(Q[(size_t)hq * D_DIM + tid]);
    __syncthreads();

    float q_r[CH][4];
    #pragma unroll
    for (int c = 0; c < CH; ++c) {
        q_r[c][0] = s_q[c * 128 + lane * 4 + 0];
        q_r[c][1] = s_q[c * 128 + lane * 4 + 1];
        q_r[c][2] = s_q[c * 128 + lane * 4 + 2];
        q_r[c][3] = s_q[c * 128 + lane * 4 + 3];
    }

    const half* Kh = K_exact + (size_t)hkv * (size_t)L * D_DIM;
    const half* Vh = V_exact + (size_t)hkv * (size_t)L * D_DIM;
    const int chunk = (L + n_splits - 1) / n_splits;
    const int t0 = sp * chunk, t1 = min(L, t0 + chunk);

    float m_i = -1e30f, l_i = 0.0f;
    float o[CH][4];
    #pragma unroll
    for (int c = 0; c < CH; ++c) { o[c][0] = 0.0f; o[c][1] = 0.0f; o[c][2] = 0.0f; o[c][3] = 0.0f; }
    for (int t = t0 + warp_id; t < t1; t += 8) {
        const half* kr = Kh + (size_t)t * D_DIM;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            float k0, k1, k2, k3;
            load_half4(kr + c * 128 + lane * 4, k0, k1, k2, k3);
            dot += k0 * q_r[c][0] + k1 * q_r[c][1] + k2 * q_r[c][2] + k3 * q_r[c][3];
        }
        dot = __shfl_sync(0xFFFFFFFF, warp_sum(dot) * inv_sd, 0);
        float m_new = fmaxf(m_i, dot), alpha = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f, w = __expf(dot - m_new);
        l_i = l_i * alpha + w;
        const half* vr = Vh + (size_t)t * D_DIM;
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            float v0, v1, v2, v3;
            load_half4(vr + c * 128 + lane * 4, v0, v1, v2, v3);
            o[c][0] = o[c][0] * alpha + w * v0;
            o[c][1] = o[c][1] * alpha + w * v1;
            o[c][2] = o[c][2] * alpha + w * v2;
            o[c][3] = o[c][3] * alpha + w * v3;
        }
        m_i = m_new;
    }
    if (lane == 0) { s_wmax[warp_id] = m_i; s_wsum[warp_id] = l_i; }
    #pragma unroll
    for (int c = 0; c < CH; ++c) {
        s_wout[warp_id][c * 128 + lane * 4 + 0] = o[c][0];
        s_wout[warp_id][c * 128 + lane * 4 + 1] = o[c][1];
        s_wout[warp_id][c * 128 + lane * 4 + 2] = o[c][2];
        s_wout[warp_id][c * 128 + lane * 4 + 3] = o[c][3];
    }
    __syncthreads();
    if (tid < D_DIM) {
        float mg = -1e30f;
        for (int w = 0; w < 8; ++w) if (s_wsum[w] > 0.0f && s_wmax[w] > mg) mg = s_wmax[w];
        float num = 0.0f, den = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (s_wsum[w] > 0.0f) {
                float sc = __expf(s_wmax[w] - mg);
                den += s_wsum[w] * sc;
                num += s_wout[w][tid] * sc;
            }
        }
        pO[((size_t)hq * (size_t)n_splits + (size_t)sp) * D_DIM + tid] = num;
        if (tid == 0) { pL[(size_t)hq * (size_t)n_splits + (size_t)sp] = den; pM[(size_t)hq * (size_t)n_splits + (size_t)sp] = mg; }
    }
}

} // namespace

struct V3Workspace {
    torch::Tensor qbit, head_meta, seed_O, seed_Z, spike_idx, spike_sc, n_spikes, n_spikes_kept, n_s1;
    torch::Tensor part_O, part_Z, O_out, stats_out, lse_out;
    torch::Tensor sk_pO, sk_pL, sk_pM;
    int Hq = 0, D = 0, max_chunks = 0;
};
static V3Workspace g_v3;

static void ensure_v3(int Hq, int D, int n_chunks, torch::Device dev) {
    if (g_v3.Hq >= Hq && g_v3.D == D && g_v3.max_chunks >= n_chunks && g_v3.qbit.defined() && g_v3.qbit.device() == dev) return;
    int mc = max(n_chunks, max(g_v3.max_chunks, 64));
    int mhq = max(Hq, max(g_v3.Hq, 64));
    auto opt_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto opt_i32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    auto opt_f16 = torch::TensorOptions().dtype(torch::kFloat16).device(dev);
    auto opt_u8  = torch::TensorOptions().dtype(torch::kUInt8).device(dev);
    g_v3.qbit          = torch::empty({mhq, BP_QBITS, D / 32}, opt_i32);
    g_v3.head_meta     = torch::empty({(int64_t)(mhq * sizeof(V3HeadMeta))}, opt_u8);
    g_v3.seed_O        = torch::empty({mhq, D}, opt_f32);
    g_v3.seed_Z        = torch::empty({mhq}, opt_f32);
    g_v3.spike_idx     = torch::empty({mhq, BP_MAX_SPIKES}, opt_i32);
    g_v3.spike_sc      = torch::empty({mhq, BP_MAX_SPIKES}, opt_f32);
    g_v3.n_spikes      = torch::empty({mhq}, opt_i32);
    g_v3.n_spikes_kept = torch::empty({mhq}, opt_i32);
    g_v3.n_s1          = torch::empty({mhq}, opt_i32);
    g_v3.part_O        = torch::empty({mhq, mc, D}, opt_f32);
    g_v3.part_Z        = torch::empty({mhq, mc}, opt_f32);
    g_v3.O_out         = torch::empty({mhq, D}, opt_f16);
    g_v3.stats_out     = torch::empty({mhq, 2}, opt_f32);
    g_v3.lse_out       = torch::empty({mhq}, opt_f32);
    g_v3.sk_pO         = torch::empty({mhq, mc, D}, opt_f32);
    g_v3.sk_pL         = torch::empty({mhq, mc}, opt_f32);
    g_v3.sk_pM         = torch::empty({mhq, mc}, opt_f32);
    g_v3.Hq = mhq; g_v3.D = D; g_v3.max_chunks = mc;
}

template<int GRP>
static void launch_k2_t128(
    dim3 g2, const uint32_t* K0_p, const uint32_t* K1_p, const half* Vb_p,
    const uint32_t* qb_p, const V3HeadMeta* hm_p,
    int Hq, int Hkv, int L, int n_pages, int n_chunks, float kappa, int flat2bit_mode
) {
    bp_v3_fused_popc_splitk_kernel<GRP><<<g2, 256>>>(
        K0_p, K1_p, Vb_p, qb_p, hm_p, Hq, Hkv, L, 128, n_pages, n_chunks, kappa, flat2bit_mode,
        g_v3.spike_idx.data_ptr<int32_t>(), g_v3.spike_sc.data_ptr<float>(),
        g_v3.n_spikes.data_ptr<int32_t>(), g_v3.n_s1.data_ptr<int32_t>(),
        g_v3.part_O.data_ptr<float>(), g_v3.part_Z.data_ptr<float>()
    );
}

template<int GRP>
static void launch_k2_t256(
    dim3 g2, const uint32_t* K0_p, const uint32_t* K1_p, const half* Vb_p,
    const uint32_t* qb_p, const V3HeadMeta* hm_p,
    int Hq, int Hkv, int L, int n_pages, int n_chunks, float kappa, int flat2bit_mode
) {
    bp_v3_fused_popc_splitk_d256_kernel<GRP><<<g2, 256>>>(
        K0_p, K1_p, Vb_p, qb_p, hm_p, Hq, Hkv, L, n_pages, n_chunks, kappa, flat2bit_mode,
        g_v3.spike_idx.data_ptr<int32_t>(), g_v3.spike_sc.data_ptr<float>(),
        g_v3.n_spikes.data_ptr<int32_t>(), g_v3.n_s1.data_ptr<int32_t>(),
        g_v3.part_O.data_ptr<float>(), g_v3.part_Z.data_ptr<float>()
    );
}

static void launch_k2_popc(
    int grp, int D, dim3 g2, const uint32_t* K0_p, const uint32_t* K1_p, const half* Vb_p,
    const uint32_t* qb_p, const V3HeadMeta* hm_p,
    int Hq, int Hkv, int L, int n_pages, int n_chunks, float kappa, int flat2bit_mode
) {
    if (D == 128) {
        if (grp == 7)      launch_k2_t128<7>(g2, K0_p, K1_p, Vb_p, qb_p, hm_p, Hq, Hkv, L, n_pages, n_chunks, kappa, flat2bit_mode);
        else if (grp == 5) launch_k2_t128<5>(g2, K0_p, K1_p, Vb_p, qb_p, hm_p, Hq, Hkv, L, n_pages, n_chunks, kappa, flat2bit_mode);
        else if (grp == 8) launch_k2_t128<8>(g2, K0_p, K1_p, Vb_p, qb_p, hm_p, Hq, Hkv, L, n_pages, n_chunks, kappa, flat2bit_mode);
        else if (grp == 4) launch_k2_t128<4>(g2, K0_p, K1_p, Vb_p, qb_p, hm_p, Hq, Hkv, L, n_pages, n_chunks, kappa, flat2bit_mode);
        else if (grp == 2) launch_k2_t128<2>(g2, K0_p, K1_p, Vb_p, qb_p, hm_p, Hq, Hkv, L, n_pages, n_chunks, kappa, flat2bit_mode);
        else if (grp == 1) launch_k2_t128<1>(g2, K0_p, K1_p, Vb_p, qb_p, hm_p, Hq, Hkv, L, n_pages, n_chunks, kappa, flat2bit_mode);
        else TORCH_CHECK(false, "Unsupported GQA group size for D=128: ", grp);
    } else if (D == 256) {
        if (grp == 2)      launch_k2_t256<2>(g2, K0_p, K1_p, Vb_p, qb_p, hm_p, Hq, Hkv, L, n_pages, n_chunks, kappa, flat2bit_mode);
        else if (grp == 4) launch_k2_t256<4>(g2, K0_p, K1_p, Vb_p, qb_p, hm_p, Hq, Hkv, L, n_pages, n_chunks, kappa, flat2bit_mode);
        else if (grp == 1) launch_k2_t256<1>(g2, K0_p, K1_p, Vb_p, qb_p, hm_p, Hq, Hkv, L, n_pages, n_chunks, kappa, flat2bit_mode);
        else TORCH_CHECK(false, "Unsupported GQA group size for D=256: ", grp);
    } else {
        TORCH_CHECK(false, "D must be 128 or 256, got ", D);
    }
}

static inline bool is_tail_aligned_for_half4(const torch::Tensor& t) {
    if (t.dim() != 3 || t.dtype() != torch::kFloat16) return false;
    if (t.stride(2) != 1) return false;
    if (t.stride(0) < 0 || t.stride(1) < 0) return false;
    if ((t.stride(0) & 3) != 0 || (t.stride(1) & 3) != 0) return false;
    const uintptr_t ptr = reinterpret_cast<uintptr_t>(t.data_ptr<at::Half>());
    return (ptr & 7u) == 0u;
}

static inline torch::Tensor finish_with_tail_from_gv3(
    torch::Tensor Q, torch::Tensor tail_K, torch::Tensor tail_V,
    int Hq, int Hkv, int D, int n_tail, float attn_scale = -1.0f
) {
    TORCH_CHECK(n_tail >= 0, "n_tail must be >= 0, got ", n_tail);
    TORCH_CHECK(Hkv > 0 && Hq > 0 && (Hq % Hkv) == 0, "Invalid head counts: Hq=", Hq, " Hkv=", Hkv);
    if (n_tail == 0) {
        return g_v3.O_out.narrow(0, 0, Hq).clone();
    }
    auto Q_c = Q.contiguous();
    TORCH_CHECK(Q_c.is_cuda() && Q_c.dtype() == torch::kFloat16 && Q_c.dim() == 2, "Q must be 2D CUDA float16");
    TORCH_CHECK(tail_K.dim() == 3 && tail_V.dim() == 3, "tail_K and tail_V must be 3D (Hkv, tail_cap, D)");
    TORCH_CHECK(tail_K.is_cuda() && tail_V.is_cuda(), "tail_K and tail_V must be on CUDA");
    TORCH_CHECK(tail_K.dtype() == torch::kFloat16 && tail_V.dtype() == torch::kFloat16, "tail_K and tail_V must be float16");
    TORCH_CHECK(tail_K.size(0) == Hkv && tail_K.size(2) == D, "tail_K shape mismatch");
    TORCH_CHECK(tail_V.size(0) == Hkv && tail_V.size(2) == D, "tail_V shape mismatch");
    TORCH_CHECK(n_tail <= (int)tail_K.size(1) && n_tail <= (int)tail_V.size(1),
                "n_tail (", n_tail, ") exceeds tail buffer capacity (K=", tail_K.size(1), ", V=", tail_V.size(1), ")");

    torch::Tensor tk = is_tail_aligned_for_half4(tail_K) ? tail_K : tail_K.narrow(1, 0, n_tail).contiguous();
    torch::Tensor tv = is_tail_aligned_for_half4(tail_V) ? tail_V : tail_V.narrow(1, 0, n_tail).contiguous();
    auto out = torch::empty({Hq, D}, torch::TensorOptions().dtype(torch::kFloat16).device(Q_c.device()));
    if (D == 128) {
        merge_online_lse_fp16_kernel<128><<<Hq, 128>>>(
            reinterpret_cast<const half*>(g_v3.O_out.data_ptr<at::Half>()),
            g_v3.lse_out.data_ptr<float>(),
            reinterpret_cast<const half*>(Q_c.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(tk.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(tv.data_ptr<at::Half>()),
            Hq, Hkv, n_tail,
            tk.stride(0), tk.stride(1), tv.stride(0), tv.stride(1),
            attn_scale,
            reinterpret_cast<half*>(out.data_ptr<at::Half>())
        );
    } else {
        merge_online_lse_fp16_kernel<256><<<Hq, 256>>>(
            reinterpret_cast<const half*>(g_v3.O_out.data_ptr<at::Half>()),
            g_v3.lse_out.data_ptr<float>(),
            reinterpret_cast<const half*>(Q_c.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(tk.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(tv.data_ptr<at::Half>()),
            Hq, Hkv, n_tail,
            tk.stride(0), tk.stride(1), tv.stride(0), tv.stride(1),
            attn_scale,
            reinterpret_cast<half*>(out.data_ptr<at::Half>())
        );
    }
    return out;
}

static void bp_v3_decode_core(
    torch::Tensor Q, torch::Tensor K_seed_src, torch::Tensor V_seed_src,
    torch::Tensor K_exact, torch::Tensor V_exact, int is_seed_compact,
    torch::Tensor mu, torch::Tensor s2, torch::Tensor s4,
    torch::Tensor K0_bits, torch::Tensor K1_bits, torch::Tensor V_bar,
    int page_size, float tau_spike, float kappa, int max_exact_cap, int n_chunks,
    int flat2bit_mode, float attn_scale
) {
    auto Q_c = Q.contiguous();
    TORCH_CHECK(Q_c.is_cuda() && Q_c.dtype() == torch::kFloat16 && Q_c.dim() == 2, "Q must be 2D CUDA float16");
    TORCH_CHECK(K_exact.dim() == 3 && V_exact.dim() == 3, "K_exact and V_exact must be 3D");
    TORCH_CHECK(K_exact.dtype() == torch::kFloat16 && V_exact.dtype() == torch::kFloat16, "K_exact and V_exact must be float16");
    TORCH_CHECK(K_exact.is_cuda() || K_exact.is_pinned(), "K_exact must be on CUDA or CUDA-pinned host RAM");
    TORCH_CHECK(V_exact.is_cuda() || V_exact.is_pinned(), "V_exact must be on CUDA or CUDA-pinned host RAM");
    TORCH_CHECK(K_exact.is_contiguous() && V_exact.is_contiguous(), "K_exact and V_exact must be contiguous");
    TORCH_CHECK(K_seed_src.is_contiguous() && V_seed_src.is_contiguous(), "K_seed_src and V_seed_src must be contiguous");
    TORCH_CHECK(mu.is_contiguous() && s2.is_contiguous() && s4.is_contiguous(), "mu, s2, s4 must be contiguous");
    TORCH_CHECK(K0_bits.is_contiguous() && K1_bits.is_contiguous() && V_bar.is_contiguous(), "K0_bits, K1_bits, V_bar must be contiguous");
    const int Hq = Q_c.size(0), D = Q_c.size(1), Hkv = K_exact.size(0), L = K_exact.size(1);
    TORCH_CHECK(L > 0 && Hkv > 0 && Hq > 0 && (Hq % Hkv) == 0, "Invalid shapes: Hq=", Hq, " Hkv=", Hkv, " L=", L);
    TORCH_CHECK(D == 128 || D == 256, "D must be 128 or 256, got ", D);
    TORCH_CHECK(page_size == 64, "BitPlane V3.2 CUDA decode requires page_size == 64, got ", page_size);
    TORCH_CHECK(flat2bit_mode >= 0 && flat2bit_mode <= 3, "flat2bit_mode/ablation_mode must be in {0,1,2,3}, got ", flat2bit_mode);
    if (is_seed_compact) {
        const int n_sink = (L < 4) ? L : 4;
        const int local_start = (L > 64) ? (L - 64) : 0;
        const int ls = (local_start < n_sink) ? n_sink : local_start;
        const int n_seed_exp = n_sink + (L - ls);
        TORCH_CHECK(K_seed_src.size(1) == n_seed_exp && V_seed_src.size(1) == n_seed_exp,
                    "Compact seed KV length mismatch: expected ", n_seed_exp, ", got ", K_seed_src.size(1));
    }
    const int grp = Hq / Hkv, n_pages = L / page_size;
    ensure_v3(Hq, D, n_chunks, Q_c.device());
    V3HeadMeta* hm_p = reinterpret_cast<V3HeadMeta*>(g_v3.head_meta.data_ptr<uint8_t>());
    uint32_t* qb_p   = reinterpret_cast<uint32_t*>(g_v3.qbit.data_ptr<int32_t>());

    if (D == 128) {
        bp_v3_seed_qbit_kernel<128><<<Hq, 256>>>(
            reinterpret_cast<const half*>(Q_c.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(K_seed_src.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(V_seed_src.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(K_exact.data_ptr<at::Half>()),
            mu.data_ptr<float>(), s2.data_ptr<float>(), s4.data_ptr<float>(),
            Hq, Hkv, L, is_seed_compact, tau_spike, kappa, attn_scale, qb_p, hm_p,
            g_v3.seed_O.data_ptr<float>(), g_v3.seed_Z.data_ptr<float>(),
            g_v3.n_spikes.data_ptr<int32_t>(), g_v3.n_s1.data_ptr<int32_t>()
        );
    } else {
        bp_v3_seed_qbit_kernel<256><<<Hq, 256>>>(
            reinterpret_cast<const half*>(Q_c.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(K_seed_src.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(V_seed_src.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(K_exact.data_ptr<at::Half>()),
            mu.data_ptr<float>(), s2.data_ptr<float>(), s4.data_ptr<float>(),
            Hq, Hkv, L, is_seed_compact, tau_spike, kappa, attn_scale, qb_p, hm_p,
            g_v3.seed_O.data_ptr<float>(), g_v3.seed_Z.data_ptr<float>(),
            g_v3.n_spikes.data_ptr<int32_t>(), g_v3.n_s1.data_ptr<int32_t>()
        );
    }
    dim3 g2(n_chunks, Hkv);
    launch_k2_popc(
        grp, D, g2,
        reinterpret_cast<const uint32_t*>(K0_bits.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(K1_bits.data_ptr<int32_t>()),
        reinterpret_cast<const half*>(V_bar.data_ptr<at::Half>()),
        qb_p, hm_p, Hq, Hkv, L, n_pages, n_chunks, kappa, flat2bit_mode
    );
    const int eff_cap = (flat2bit_mode == 1 || flat2bit_mode == 2) ? 0 : max_exact_cap;
    const int use_jc2_demote = (flat2bit_mode == 3) ? 1 : 0;
    if (D == 128) {
        bp_v3_final_reduce_kernel<128><<<Hq, 256>>>(
            reinterpret_cast<const half*>(Q_c.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(K_exact.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(V_exact.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(V_bar.data_ptr<at::Half>()),
            hm_p, g_v3.seed_O.data_ptr<float>(), g_v3.seed_Z.data_ptr<float>(),
            g_v3.part_O.data_ptr<float>(), g_v3.part_Z.data_ptr<float>(),
            g_v3.spike_idx.data_ptr<int32_t>(), g_v3.spike_sc.data_ptr<float>(),
            g_v3.n_spikes.data_ptr<int32_t>(), g_v3.n_s1.data_ptr<int32_t>(),
            Hq, Hkv, L, page_size, n_pages, n_chunks, eff_cap, use_jc2_demote, attn_scale,
            reinterpret_cast<half*>(g_v3.O_out.data_ptr<at::Half>()),
            g_v3.stats_out.data_ptr<float>(), g_v3.lse_out.data_ptr<float>(),
            g_v3.n_spikes_kept.data_ptr<int32_t>()
        );
    } else {
        bp_v3_final_reduce_kernel<256><<<Hq, 256>>>(
            reinterpret_cast<const half*>(Q_c.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(K_exact.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(V_exact.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(V_bar.data_ptr<at::Half>()),
            hm_p, g_v3.seed_O.data_ptr<float>(), g_v3.seed_Z.data_ptr<float>(),
            g_v3.part_O.data_ptr<float>(), g_v3.part_Z.data_ptr<float>(),
            g_v3.spike_idx.data_ptr<int32_t>(), g_v3.spike_sc.data_ptr<float>(),
            g_v3.n_spikes.data_ptr<int32_t>(), g_v3.n_s1.data_ptr<int32_t>(),
            Hq, Hkv, L, page_size, n_pages, n_chunks, eff_cap, use_jc2_demote, attn_scale,
            reinterpret_cast<half*>(g_v3.O_out.data_ptr<at::Half>()),
            g_v3.stats_out.data_ptr<float>(), g_v3.lse_out.data_ptr<float>(),
            g_v3.n_spikes_kept.data_ptr<int32_t>()
        );
    }
}

std::vector<torch::Tensor> build_v3_index_cuda(
    torch::Tensor K_fp16, torch::Tensor V_fp16,
    torch::Tensor mu, torch::Tensor ch_max, torch::Tensor s4, int page_size
) {
    auto K_c = K_fp16.contiguous();
    auto V_c = V_fp16.contiguous();
    auto mu_c = mu.contiguous();
    auto cm_c = ch_max.contiguous();
    auto s4_c = s4.contiguous();
    TORCH_CHECK(K_c.is_cuda() && V_c.is_cuda(), "K_fp16 and V_fp16 must be on CUDA");
    TORCH_CHECK(K_c.dtype() == torch::kFloat16 && V_c.dtype() == torch::kFloat16, "K_fp16 and V_fp16 must be float16");
    const int Hkv = K_c.size(0), L = K_c.size(1), D = K_c.size(2);
    TORCH_CHECK(L > 0 && Hkv > 0, "Invalid KV dimensions");
    TORCH_CHECK(D == 128 || D == 256, "D must be 128 or 256, got ", D);
    TORCH_CHECK(page_size == 64, "BitPlane V3.2 CUDA kernel requires page_size == 64, got ", page_size);
    const int n_pages = L / page_size;
    const int n_words2 = 2 * (D / 32);
    auto opt_i32 = torch::TensorOptions().dtype(torch::kInt32).device(K_c.device());
    auto opt_f16 = torch::TensorOptions().dtype(torch::kFloat16).device(K_c.device());
    auto K0_bits = torch::empty({Hkv, n_words2, L}, opt_i32);
    auto K1_bits = torch::empty({Hkv, n_words2, L}, opt_i32);
    auto V_bar   = torch::empty({Hkv, max(1, n_pages), D}, opt_f16);
    dim3 gk((L + 7) / 8, Hkv);
    if (D == 128) {
        quantize_pack_bitsliced_kv_kernel<128><<<gk, 256>>>(
            reinterpret_cast<const half*>(K_c.data_ptr<at::Half>()),
            mu_c.data_ptr<float>(), cm_c.data_ptr<float>(), s4_c.data_ptr<float>(),
            reinterpret_cast<uint32_t*>(K0_bits.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(K1_bits.data_ptr<int32_t>()),
            Hkv, L
        );
    } else {
        quantize_pack_bitsliced_kv_kernel<256><<<gk, 256>>>(
            reinterpret_cast<const half*>(K_c.data_ptr<at::Half>()),
            mu_c.data_ptr<float>(), cm_c.data_ptr<float>(), s4_c.data_ptr<float>(),
            reinterpret_cast<uint32_t*>(K0_bits.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(K1_bits.data_ptr<int32_t>()),
            Hkv, L
        );
    }
    if (n_pages > 0) {
        dim3 gv((n_pages + 7) / 8, Hkv);
        if (D == 128) {
            build_vbar_kernel<128><<<gv, 256>>>(
                reinterpret_cast<const half*>(V_c.data_ptr<at::Half>()),
                reinterpret_cast<half*>(V_bar.data_ptr<at::Half>()),
                Hkv, L, page_size, n_pages
            );
        } else {
            build_vbar_kernel<256><<<gv, 256>>>(
                reinterpret_cast<const half*>(V_c.data_ptr<at::Half>()),
                reinterpret_cast<half*>(V_bar.data_ptr<at::Half>()),
                Hkv, L, page_size, n_pages
            );
        }
    }
    return {K0_bits, K1_bits, V_bar};
}

std::vector<torch::Tensor> bp_v3_decode_cuda(
    torch::Tensor Q, torch::Tensor K_exact, torch::Tensor V_exact,
    torch::Tensor mu, torch::Tensor s2, torch::Tensor s4,
    torch::Tensor K0_bits, torch::Tensor K1_bits, torch::Tensor V_bar,
    int page_size, float tau_spike, float kappa, int max_exact_cap, int n_chunks, int flat2bit_mode,
    float attn_scale = -1.0f
) {
    const int Hq = Q.size(0);
    bp_v3_decode_core(Q, K_exact, V_exact, K_exact, V_exact, 0, mu, s2, s4, K0_bits, K1_bits, V_bar,
                      page_size, tau_spike, kappa, max_exact_cap, n_chunks, flat2bit_mode, attn_scale);
    return {
        g_v3.O_out.narrow(0, 0, Hq).clone(),
        g_v3.stats_out.narrow(0, 0, Hq).clone(),
        g_v3.lse_out.narrow(0, 0, Hq).clone(),
    };
}

std::vector<torch::Tensor> bp_v3_decode_with_spikes_cuda(
    torch::Tensor Q, torch::Tensor K_exact, torch::Tensor V_exact,
    torch::Tensor mu, torch::Tensor s2, torch::Tensor s4,
    torch::Tensor K0_bits, torch::Tensor K1_bits, torch::Tensor V_bar,
    int page_size, float tau_spike, float kappa, int max_exact_cap, int n_chunks, int flat2bit_mode,
    float attn_scale = -1.0f
) {
    const int Hq = Q.size(0);
    bp_v3_decode_core(Q, K_exact, V_exact, K_exact, V_exact, 0, mu, s2, s4, K0_bits, K1_bits, V_bar,
                      page_size, tau_spike, kappa, max_exact_cap, n_chunks, flat2bit_mode, attn_scale);
    auto n_kept = g_v3.n_spikes_kept.narrow(0, 0, Hq).clone();
    auto n_raw  = g_v3.n_spikes.narrow(0, 0, Hq).clone();
    auto n_s1   = g_v3.n_s1.narrow(0, 0, Hq).clone();
    int max_sp  = n_kept.max().item<int>();
    auto opt_i32 = torch::TensorOptions().dtype(torch::kInt32).device(Q.device());
    torch::Tensor sp_idx;
    if (max_sp > 0) {
        sp_idx = g_v3.spike_idx.narrow(0, 0, Hq).narrow(1, 0, max_sp).clone();
        auto ar = torch::arange(max_sp, opt_i32).unsqueeze(0);
        sp_idx.masked_fill_(ar >= n_kept.unsqueeze(1), -1);
    } else {
        sp_idx = torch::empty({Hq, 0}, opt_i32);
    }
    return {
        g_v3.O_out.narrow(0, 0, Hq).clone(),
        g_v3.stats_out.narrow(0, 0, Hq).clone(),
        g_v3.lse_out.narrow(0, 0, Hq).clone(),
        sp_idx,
        n_kept,
        n_raw,
        n_s1,
    };
}

torch::Tensor bp_v3_decode_fused_tail_cuda(
    torch::Tensor Q, torch::Tensor K_exact, torch::Tensor V_exact,
    torch::Tensor mu, torch::Tensor s2, torch::Tensor s4,
    torch::Tensor K0_bits, torch::Tensor K1_bits, torch::Tensor V_bar,
    int page_size, float tau_spike, float kappa, int max_exact_cap, int n_chunks, int flat2bit_mode,
    torch::Tensor tail_K, torch::Tensor tail_V, int n_tail,
    float attn_scale = -1.0f
) {
    const int Hq = Q.size(0), D = Q.size(1), Hkv = K_exact.size(0);
    bp_v3_decode_core(Q, K_exact, V_exact, K_exact, V_exact, 0, mu, s2, s4, K0_bits, K1_bits, V_bar,
                      page_size, tau_spike, kappa, max_exact_cap, n_chunks, flat2bit_mode, attn_scale);
    return finish_with_tail_from_gv3(Q, tail_K, tail_V, Hq, Hkv, D, n_tail, attn_scale);
}

std::vector<torch::Tensor> bp_v3_decode_offload_uva_cuda(
    torch::Tensor Q, torch::Tensor K_seed_gpu, torch::Tensor V_seed_gpu,
    torch::Tensor K_host_pin, torch::Tensor V_host_pin,
    torch::Tensor mu, torch::Tensor s2, torch::Tensor s4,
    torch::Tensor K0_bits, torch::Tensor K1_bits, torch::Tensor V_bar,
    int page_size, float tau_spike, float kappa, int max_exact_cap, int n_chunks,
    float attn_scale = -1.0f
) {
    const int Hq = Q.size(0);
    bp_v3_decode_core(Q, K_seed_gpu, V_seed_gpu, K_host_pin, V_host_pin, 1, mu, s2, s4, K0_bits, K1_bits, V_bar,
                      page_size, tau_spike, kappa, max_exact_cap, n_chunks, 0, attn_scale);
    return {
        g_v3.O_out.narrow(0, 0, Hq).clone(),
        g_v3.stats_out.narrow(0, 0, Hq).clone(),
        g_v3.lse_out.narrow(0, 0, Hq).clone(),
    };
}

std::vector<torch::Tensor> bp_v3_decode_uva_fused_tail_cuda(
    torch::Tensor Q, torch::Tensor K_seed_gpu, torch::Tensor V_seed_gpu,
    torch::Tensor K_host_pin, torch::Tensor V_host_pin,
    torch::Tensor mu, torch::Tensor s2, torch::Tensor s4,
    torch::Tensor K0_bits, torch::Tensor K1_bits, torch::Tensor V_bar,
    int page_size, float tau_spike, float kappa, int max_exact_cap, int n_chunks,
    torch::Tensor tail_K, torch::Tensor tail_V, int n_tail,
    float attn_scale = -1.0f
) {
    const int Hq = Q.size(0), D = Q.size(1), Hkv = K_host_pin.size(0);
    bp_v3_decode_core(Q, K_seed_gpu, V_seed_gpu, K_host_pin, V_host_pin, 1, mu, s2, s4, K0_bits, K1_bits, V_bar,
                      page_size, tau_spike, kappa, max_exact_cap, n_chunks, 0, attn_scale);
    auto out = finish_with_tail_from_gv3(Q, tail_K, tail_V, Hq, Hkv, D, n_tail, attn_scale);
    return {out, g_v3.stats_out.narrow(0, 0, Hq).clone()};
}

torch::Tensor merge_online_lse_cuda(
    torch::Tensor O_pre, torch::Tensor lse_pre, torch::Tensor Q,
    torch::Tensor tail_K, torch::Tensor tail_V, int n_tail,
    float attn_scale = -1.0f
) {
    auto Q_c = Q.contiguous();
    TORCH_CHECK(Q_c.is_cuda() && Q_c.dtype() == torch::kFloat16 && Q_c.dim() == 2, "Q must be 2D CUDA float16");
    const int Hq = Q_c.size(0), D = Q_c.size(1);
    TORCH_CHECK(D == 128 || D == 256, "D must be 128 or 256, got ", D);
    TORCH_CHECK(n_tail >= 0, "n_tail must be >= 0, got ", n_tail);
    auto O_p = (O_pre.dtype() == torch::kFloat16) ? O_pre.contiguous() : O_pre.to(torch::kFloat16).contiguous();
    TORCH_CHECK(O_p.dim() == 2 && O_p.size(0) == Hq && O_p.size(1) == D, "O_pre shape mismatch");
    if (n_tail == 0) {
        return O_p.clone();
    }
    TORCH_CHECK(tail_K.dim() == 3 && tail_V.dim() == 3, "tail_K and tail_V must be 3D (Hkv, tail_cap, D)");
    TORCH_CHECK(tail_K.is_cuda() && tail_V.is_cuda(), "tail_K and tail_V must be on CUDA");
    TORCH_CHECK(tail_K.dtype() == torch::kFloat16 && tail_V.dtype() == torch::kFloat16, "tail_K and tail_V must be float16");
    const int Hkv = tail_K.size(0);
    TORCH_CHECK(Hkv > 0 && Hq > 0 && (Hq % Hkv) == 0, "Invalid head counts: Hq=", Hq, " Hkv=", Hkv);
    TORCH_CHECK(tail_K.size(2) == D && tail_V.size(0) == Hkv && tail_V.size(2) == D, "tail_K/tail_V shape mismatch");
    TORCH_CHECK(n_tail <= (int)tail_K.size(1) && n_tail <= (int)tail_V.size(1),
                "n_tail (", n_tail, ") exceeds tail buffer capacity (K=", tail_K.size(1), ", V=", tail_V.size(1), ")");
    auto lse_p = (lse_pre.dtype() == torch::kFloat32) ? lse_pre.contiguous() : lse_pre.to(torch::kFloat32).contiguous();
    TORCH_CHECK(lse_p.numel() >= Hq, "lse_pre size mismatch");

    torch::Tensor tk = is_tail_aligned_for_half4(tail_K) ? tail_K : tail_K.narrow(1, 0, n_tail).contiguous();
    torch::Tensor tv = is_tail_aligned_for_half4(tail_V) ? tail_V : tail_V.narrow(1, 0, n_tail).contiguous();
    auto out = torch::empty({Hq, D}, torch::TensorOptions().dtype(torch::kFloat16).device(Q_c.device()));
    if (D == 128) {
        merge_online_lse_fp16_kernel<128><<<Hq, 128>>>(
            reinterpret_cast<const half*>(O_p.data_ptr<at::Half>()),
            lse_p.data_ptr<float>(),
            reinterpret_cast<const half*>(Q_c.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(tk.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(tv.data_ptr<at::Half>()),
            Hq, Hkv, n_tail,
            tk.stride(0), tk.stride(1), tv.stride(0), tv.stride(1),
            attn_scale,
            reinterpret_cast<half*>(out.data_ptr<at::Half>())
        );
    } else {
        merge_online_lse_fp16_kernel<256><<<Hq, 256>>>(
            reinterpret_cast<const half*>(O_p.data_ptr<at::Half>()),
            lse_p.data_ptr<float>(),
            reinterpret_cast<const half*>(Q_c.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(tk.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(tv.data_ptr<at::Half>()),
            Hq, Hkv, n_tail,
            tk.stride(0), tk.stride(1), tv.stride(0), tv.stride(1),
            attn_scale,
            reinterpret_cast<half*>(out.data_ptr<at::Half>())
        );
    }
    return out;
}

static void quest_splitk_core(
    torch::Tensor Q, torch::Tensor K_exact, torch::Tensor V_exact,
    torch::Tensor Kmin, torch::Tensor Kmax, int P, int k_pages, int n_splits,
    float attn_scale
) {
    auto Q_c = Q.contiguous();
    auto Kmin_c = Kmin.contiguous();
    auto Kmax_c = Kmax.contiguous();
    TORCH_CHECK(Q_c.is_cuda() && Q_c.dtype() == torch::kFloat16 && Q_c.dim() == 2, "Q must be 2D CUDA float16");
    TORCH_CHECK(K_exact.is_cuda() || K_exact.is_pinned(), "K_exact must be on CUDA or CUDA-pinned host RAM");
    TORCH_CHECK(V_exact.is_cuda() || V_exact.is_pinned(), "V_exact must be on CUDA or CUDA-pinned host RAM");
    TORCH_CHECK(K_exact.is_contiguous() && V_exact.is_contiguous(), "K_exact and V_exact must be contiguous");
    TORCH_CHECK(Kmin_c.is_cuda() && Kmax_c.is_cuda(), "Kmin and Kmax must be on CUDA");
    const int Hq = Q_c.size(0), D = Q_c.size(1), Hkv = K_exact.size(0), L = K_exact.size(1), n_pages = Kmin_c.size(1);
    TORCH_CHECK(L > 0 && Hkv > 0 && Hq > 0 && (Hq % Hkv) == 0, "Invalid shapes");
    TORCH_CHECK(D == 128 || D == 256, "D must be 128 or 256, got ", D);
    const int eff_kp = max(0, min(k_pages, n_pages));
    int sp = max(1, min(n_splits, max(1, eff_kp)));
    ensure_v3(Hq, D, max(sp, 64), Q_c.device());
    auto pscores = torch::empty({Hq, max(1, n_pages)}, torch::TensorOptions().dtype(torch::kFloat32).device(Q_c.device()));
    if (n_pages > 0) {
        const int grp = Hq / Hkv;
        const half* q_p = reinterpret_cast<const half*>(Q_c.data_ptr<at::Half>());
        const half* kmn_p = reinterpret_cast<const half*>(Kmin_c.data_ptr<at::Half>());
        const half* kmx_p = reinterpret_cast<const half*>(Kmax_c.data_ptr<at::Half>());
        float* ps_p = pscores.data_ptr<float>();
        dim3 g1_kv((n_pages + 7) / 8, Hkv);
        if (D == 128) {
            if (grp == 7)      quest_page_score_fp16_gqa_kernel<7, 128><<<g1_kv, 256>>>(q_p, kmn_p, kmx_p, ps_p, Hq, Hkv, n_pages);
            else if (grp == 4) quest_page_score_fp16_gqa_kernel<4, 128><<<g1_kv, 256>>>(q_p, kmn_p, kmx_p, ps_p, Hq, Hkv, n_pages);
            else if (grp == 8) quest_page_score_fp16_gqa_kernel<8, 128><<<g1_kv, 256>>>(q_p, kmn_p, kmx_p, ps_p, Hq, Hkv, n_pages);
            else if (grp == 5) quest_page_score_fp16_gqa_kernel<5, 128><<<g1_kv, 256>>>(q_p, kmn_p, kmx_p, ps_p, Hq, Hkv, n_pages);
            else if (grp == 2) quest_page_score_fp16_gqa_kernel<2, 128><<<g1_kv, 256>>>(q_p, kmn_p, kmx_p, ps_p, Hq, Hkv, n_pages);
            else if (grp == 1) quest_page_score_fp16_gqa_kernel<1, 128><<<g1_kv, 256>>>(q_p, kmn_p, kmx_p, ps_p, Hq, Hkv, n_pages);
            else {
                dim3 g1_q((n_pages + 7) / 8, Hq);
                quest_page_score_fp16_kernel<<<g1_q, 256>>>(q_p, kmn_p, kmx_p, ps_p, Hq, Hkv, n_pages, D);
            }
        } else {
            if (grp == 2)      quest_page_score_fp16_gqa_kernel<2, 256><<<g1_kv, 256>>>(q_p, kmn_p, kmx_p, ps_p, Hq, Hkv, n_pages);
            else if (grp == 4) quest_page_score_fp16_gqa_kernel<4, 256><<<g1_kv, 256>>>(q_p, kmn_p, kmx_p, ps_p, Hq, Hkv, n_pages);
            else if (grp == 1) quest_page_score_fp16_gqa_kernel<1, 256><<<g1_kv, 256>>>(q_p, kmn_p, kmx_p, ps_p, Hq, Hkv, n_pages);
            else {
                dim3 g1_q((n_pages + 7) / 8, Hq);
                quest_page_score_fp16_kernel<<<g1_q, 256>>>(q_p, kmn_p, kmx_p, ps_p, Hq, Hkv, n_pages, D);
            }
        }
    }
    torch::Tensor topk_idx;
    if (eff_kp <= 0) {
        topk_idx = torch::empty({Hq, 0}, torch::TensorOptions().dtype(torch::kInt32).device(Q_c.device()));
    } else if (eff_kp >= n_pages) {
        topk_idx = torch::arange(0, n_pages, torch::TensorOptions().dtype(torch::kInt32).device(Q_c.device())).unsqueeze(0).expand({Hq, n_pages}).contiguous();
    } else {
        // Exact 5-pass O(n_pages) radix top-k directly outputting int32 (eliminates torch::argsort cliff & int64 cast)
        topk_idx = torch::empty({Hq, eff_kp}, torch::TensorOptions().dtype(torch::kInt32).device(Q_c.device()));
        select_topk_radix_fp32_kernel<<<Hq, 512>>>(
            pscores.data_ptr<float>(), n_pages, eff_kp, topk_idx.data_ptr<int32_t>()
        );
    }
    dim3 g2(sp, Hq);
    if (D == 128) {
        quest_sparse_attn_splitk_part<128><<<g2, 256>>>(
            reinterpret_cast<const half*>(Q_c.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(K_exact.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(V_exact.data_ptr<at::Half>()),
            topk_idx.data_ptr<int32_t>(), Hq, Hkv, L, P, eff_kp, n_pages, sp, attn_scale,
            g_v3.sk_pO.data_ptr<float>(), g_v3.sk_pL.data_ptr<float>(), g_v3.sk_pM.data_ptr<float>()
        );
    } else {
        quest_sparse_attn_splitk_part<256><<<g2, 256>>>(
            reinterpret_cast<const half*>(Q_c.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(K_exact.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(V_exact.data_ptr<at::Half>()),
            topk_idx.data_ptr<int32_t>(), Hq, Hkv, L, P, eff_kp, n_pages, sp, attn_scale,
            g_v3.sk_pO.data_ptr<float>(), g_v3.sk_pL.data_ptr<float>(), g_v3.sk_pM.data_ptr<float>()
        );
    }
    quest_splitk_combine_lse<<<Hq, D>>>(
        g_v3.sk_pO.data_ptr<float>(), g_v3.sk_pL.data_ptr<float>(), g_v3.sk_pM.data_ptr<float>(),
        Hq, D, sp, reinterpret_cast<half*>(g_v3.O_out.data_ptr<at::Half>()), g_v3.lse_out.data_ptr<float>()
    );
}

std::vector<torch::Tensor> quest_splitk_fp16_cuda(
    torch::Tensor Q, torch::Tensor K_exact, torch::Tensor V_exact,
    torch::Tensor Kmin, torch::Tensor Kmax, int P, int k_pages, int n_splits,
    float attn_scale = -1.0f
) {
    const int Hq = Q.size(0);
    quest_splitk_core(Q, K_exact, V_exact, Kmin, Kmax, P, k_pages, n_splits, attn_scale);
    return {g_v3.O_out.narrow(0, 0, Hq).clone(), g_v3.lse_out.narrow(0, 0, Hq).clone()};
}

torch::Tensor quest_splitk_fp16_fused_tail_cuda(
    torch::Tensor Q, torch::Tensor K_exact, torch::Tensor V_exact,
    torch::Tensor Kmin, torch::Tensor Kmax, int P, int k_pages, int n_splits,
    torch::Tensor tail_K, torch::Tensor tail_V, int n_tail,
    float attn_scale = -1.0f
) {
    const int Hq = Q.size(0), D = Q.size(1), Hkv = K_exact.size(0);
    quest_splitk_core(Q, K_exact, V_exact, Kmin, Kmax, P, k_pages, n_splits, attn_scale);
    return finish_with_tail_from_gv3(Q, tail_K, tail_V, Hq, Hkv, D, n_tail, attn_scale);
}

static void shadowkv_svd_core(
    torch::Tensor Q, torch::Tensor K_exact, torch::Tensor V_exact,
    torch::Tensor K_lr, torch::Tensor V_r,
    int n_sink, int n_local, float sparse_frac, int n_splits,
    float attn_scale
) {
    auto Q_c = Q.contiguous();
    TORCH_CHECK(Q_c.is_cuda() && Q_c.dtype() == torch::kFloat16 && Q_c.dim() == 2, "Q must be 2D CUDA float16");
    TORCH_CHECK(K_exact.is_cuda() || K_exact.is_pinned(), "K_exact must be on CUDA or CUDA-pinned host RAM");
    TORCH_CHECK(V_exact.is_cuda() || V_exact.is_pinned(), "V_exact must be on CUDA or CUDA-pinned host RAM");
    TORCH_CHECK(K_exact.is_contiguous() && V_exact.is_contiguous(), "K_exact and V_exact must be contiguous");
    TORCH_CHECK(K_lr.is_cuda() && V_r.is_cuda(), "K_lr and V_r must be on CUDA");
    const int Hq = Q_c.size(0), D = Q_c.size(1), Hkv = K_exact.size(0), L = K_exact.size(1);
    TORCH_CHECK(L > 0 && Hkv > 0 && Hq > 0 && (Hq % Hkv) == 0, "Invalid shapes");
    TORCH_CHECK(D == 128 || D == 256, "D must be 128 or 256, got ", D);
    const int grp = Hq / Hkv;
    const int eff_sink = min(n_sink, L);
    const int local_start = max(eff_sink, L - n_local);
    const int mid_len = max(0, local_start - eff_sink);
    const int k_sparse = (mid_len > 0) ? max(1, min(mid_len, (int)llround((double)L * (double)sparse_frac))) : 0;

    auto Q_g = Q_c.view({Hkv, grp, D});
    auto Q_lr = torch::bmm(Q_g, V_r.transpose(1, 2));
    auto sc_lr = torch::bmm(Q_lr, K_lr.transpose(1, 2)).view({Hq, L}).contiguous();

    torch::Tensor top_idx;
    if (k_sparse <= 0) {
        top_idx = torch::empty({Hq, 0}, torch::TensorOptions().dtype(torch::kInt32).device(Q_c.device()));
    } else if (k_sparse >= mid_len) {
        top_idx = torch::arange(eff_sink, local_start, torch::TensorOptions().dtype(torch::kInt32).device(Q_c.device())).unsqueeze(0).expand({Hq, mid_len}).contiguous();
    } else {
        // Exact 3-pass O(L) radix top-k over [eff_sink, local_start) directly outputting int32
        // (eliminates torch::argsort cliff at L>=128K, 2x fill_(-inf) launches, and int64->int32 cast)
        top_idx = torch::empty({Hq, k_sparse}, torch::TensorOptions().dtype(torch::kInt32).device(Q_c.device()));
        select_topk_radix_fp16_kernel<<<Hq, 512>>>(
            reinterpret_cast<const half*>(sc_lr.data_ptr<at::Half>()),
            L, eff_sink, local_start, k_sparse, top_idx.data_ptr<int32_t>()
        );
    }

    int total_tok = eff_sink + k_sparse + (L - local_start);
    int sp = max(1, min(n_splits, max(1, total_tok / 64)));
    ensure_v3(Hq, D, max(sp, 64), Q_c.device());
    dim3 g2(sp, Hq);
    if (D == 128) {
        shadowkv_sparse_attn_splitk_part<128><<<g2, 256>>>(
            reinterpret_cast<const half*>(Q_c.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(K_exact.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(V_exact.data_ptr<at::Half>()),
            top_idx.data_ptr<int32_t>(), Hq, Hkv, L, eff_sink, k_sparse, local_start, sp, attn_scale,
            g_v3.sk_pO.data_ptr<float>(), g_v3.sk_pL.data_ptr<float>(), g_v3.sk_pM.data_ptr<float>()
        );
    } else {
        shadowkv_sparse_attn_splitk_part<256><<<g2, 256>>>(
            reinterpret_cast<const half*>(Q_c.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(K_exact.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(V_exact.data_ptr<at::Half>()),
            top_idx.data_ptr<int32_t>(), Hq, Hkv, L, eff_sink, k_sparse, local_start, sp, attn_scale,
            g_v3.sk_pO.data_ptr<float>(), g_v3.sk_pL.data_ptr<float>(), g_v3.sk_pM.data_ptr<float>()
        );
    }
    quest_splitk_combine_lse<<<Hq, D>>>(
        g_v3.sk_pO.data_ptr<float>(), g_v3.sk_pL.data_ptr<float>(), g_v3.sk_pM.data_ptr<float>(),
        Hq, D, sp, reinterpret_cast<half*>(g_v3.O_out.data_ptr<at::Half>()), g_v3.lse_out.data_ptr<float>()
    );
}

std::vector<torch::Tensor> shadowkv_svd_decode_cuda(
    torch::Tensor Q, torch::Tensor K_exact, torch::Tensor V_exact,
    torch::Tensor K_lr, torch::Tensor V_r,
    int n_sink, int n_local, float sparse_frac, int n_splits,
    float attn_scale = -1.0f
) {
    const int Hq = Q.size(0);
    shadowkv_svd_core(Q, K_exact, V_exact, K_lr, V_r, n_sink, n_local, sparse_frac, n_splits, attn_scale);
    return {g_v3.O_out.narrow(0, 0, Hq).clone(), g_v3.lse_out.narrow(0, 0, Hq).clone()};
}

torch::Tensor shadowkv_svd_decode_fused_tail_cuda(
    torch::Tensor Q, torch::Tensor K_exact, torch::Tensor V_exact,
    torch::Tensor K_lr, torch::Tensor V_r,
    int n_sink, int n_local, float sparse_frac, int n_splits,
    torch::Tensor tail_K, torch::Tensor tail_V, int n_tail,
    float attn_scale = -1.0f
) {
    const int Hq = Q.size(0), D = Q.size(1), Hkv = K_exact.size(0);
    shadowkv_svd_core(Q, K_exact, V_exact, K_lr, V_r, n_sink, n_local, sparse_frac, n_splits, attn_scale);
    return finish_with_tail_from_gv3(Q, tail_K, tail_V, Hq, Hkv, D, n_tail, attn_scale);
}

template<int GRP, int D_DIM>
static void launch_exact_uva_gqa(
    dim3 g, const half* Q_p, const half* K_p, const half* V_p,
    int Hq, int Hkv, int L, int sp, float attn_scale
) {
    exact_fp16_uva_splitk_part_gqa<GRP, D_DIM><<<g, 256>>>(
        Q_p, K_p, V_p, Hq, Hkv, L, sp, attn_scale,
        g_v3.sk_pO.data_ptr<float>(), g_v3.sk_pL.data_ptr<float>(), g_v3.sk_pM.data_ptr<float>()
    );
}

static void exact_fp16_uva_core(
    torch::Tensor Q, torch::Tensor K_pin, torch::Tensor V_pin,
    int n_splits, float attn_scale
) {
    auto Q_c = Q.contiguous();
    TORCH_CHECK(Q_c.is_cuda() && Q_c.dtype() == torch::kFloat16 && Q_c.dim() == 2, "Q must be 2D CUDA float16");
    TORCH_CHECK(K_pin.dim() == 3 && V_pin.dim() == 3, "K_pin and V_pin must be 3D (Hkv, L, D)");
    TORCH_CHECK(K_pin.dtype() == torch::kFloat16 && V_pin.dtype() == torch::kFloat16, "K_pin and V_pin must be float16");
    TORCH_CHECK(K_pin.is_cuda() || K_pin.is_pinned(), "K_pin must be on CUDA or CUDA-pinned host RAM");
    TORCH_CHECK(V_pin.is_cuda() || V_pin.is_pinned(), "V_pin must be on CUDA or CUDA-pinned host RAM");
    TORCH_CHECK(K_pin.is_contiguous() && V_pin.is_contiguous(), "K_pin and V_pin must be contiguous");
    const int Hq = Q_c.size(0), D = Q_c.size(1), Hkv = K_pin.size(0), L = K_pin.size(1);
    TORCH_CHECK(L > 0 && Hkv > 0 && Hq > 0 && (Hq % Hkv) == 0, "Invalid shapes");
    TORCH_CHECK(D == 128 || D == 256, "D must be 128 or 256, got ", D);
    TORCH_CHECK(V_pin.size(0) == Hkv && V_pin.size(1) == L && V_pin.size(2) == D, "V_pin shape mismatch");
    const int grp = Hq / Hkv;
    int sp = max(1, min(n_splits, max(1, (L + 63) / 64)));
    ensure_v3(Hq, D, max(sp, 64), Q_c.device());

    const half* Q_p = reinterpret_cast<const half*>(Q_c.data_ptr<at::Half>());
    const half* K_p = reinterpret_cast<const half*>(K_pin.data_ptr<at::Half>());
    const half* V_p = reinterpret_cast<const half*>(V_pin.data_ptr<at::Half>());
    dim3 g_kv(sp, Hkv);
    dim3 g_q(sp, Hq);

    if (D == 128) {
        if (grp == 7)      launch_exact_uva_gqa<7, 128>(g_kv, Q_p, K_p, V_p, Hq, Hkv, L, sp, attn_scale);
        else if (grp == 5) launch_exact_uva_gqa<5, 128>(g_kv, Q_p, K_p, V_p, Hq, Hkv, L, sp, attn_scale);
        else if (grp == 8) launch_exact_uva_gqa<8, 128>(g_kv, Q_p, K_p, V_p, Hq, Hkv, L, sp, attn_scale);
        else if (grp == 4) launch_exact_uva_gqa<4, 128>(g_kv, Q_p, K_p, V_p, Hq, Hkv, L, sp, attn_scale);
        else if (grp == 2) launch_exact_uva_gqa<2, 128>(g_kv, Q_p, K_p, V_p, Hq, Hkv, L, sp, attn_scale);
        else if (grp == 1) launch_exact_uva_gqa<1, 128>(g_kv, Q_p, K_p, V_p, Hq, Hkv, L, sp, attn_scale);
        else exact_fp16_uva_splitk_part_generic<128><<<g_q, 256>>>(
            Q_p, K_p, V_p, Hq, Hkv, L, sp, attn_scale,
            g_v3.sk_pO.data_ptr<float>(), g_v3.sk_pL.data_ptr<float>(), g_v3.sk_pM.data_ptr<float>()
        );
    } else {
        if (grp == 2)      launch_exact_uva_gqa<2, 256>(g_kv, Q_p, K_p, V_p, Hq, Hkv, L, sp, attn_scale);
        else if (grp == 4) launch_exact_uva_gqa<4, 256>(g_kv, Q_p, K_p, V_p, Hq, Hkv, L, sp, attn_scale);
        else if (grp == 1) launch_exact_uva_gqa<1, 256>(g_kv, Q_p, K_p, V_p, Hq, Hkv, L, sp, attn_scale);
        else exact_fp16_uva_splitk_part_generic<256><<<g_q, 256>>>(
            Q_p, K_p, V_p, Hq, Hkv, L, sp, attn_scale,
            g_v3.sk_pO.data_ptr<float>(), g_v3.sk_pL.data_ptr<float>(), g_v3.sk_pM.data_ptr<float>()
        );
    }
    quest_splitk_combine_lse<<<Hq, D>>>(
        g_v3.sk_pO.data_ptr<float>(), g_v3.sk_pL.data_ptr<float>(), g_v3.sk_pM.data_ptr<float>(),
        Hq, D, sp, reinterpret_cast<half*>(g_v3.O_out.data_ptr<at::Half>()), g_v3.lse_out.data_ptr<float>()
    );
}

std::vector<torch::Tensor> exact_fp16_uva_cuda(
    torch::Tensor Q, torch::Tensor K_pin, torch::Tensor V_pin,
    int n_splits, float attn_scale = -1.0f
) {
    const int Hq = Q.size(0);
    exact_fp16_uva_core(Q, K_pin, V_pin, n_splits, attn_scale);
    return {g_v3.O_out.narrow(0, 0, Hq).clone(), g_v3.lse_out.narrow(0, 0, Hq).clone()};
}

torch::Tensor exact_fp16_uva_fused_tail_cuda(
    torch::Tensor Q, torch::Tensor K_pin, torch::Tensor V_pin,
    int n_splits, torch::Tensor tail_K, torch::Tensor tail_V, int n_tail,
    float attn_scale = -1.0f
) {
    const int Hq = Q.size(0), D = Q.size(1), Hkv = K_pin.size(0);
    exact_fp16_uva_core(Q, K_pin, V_pin, n_splits, attn_scale);
    return finish_with_tail_from_gv3(Q, tail_K, tail_V, Hq, Hkv, D, n_tail, attn_scale);
}

std::vector<torch::Tensor> build_kivi2_cache_cuda(torch::Tensor K_fp16, torch::Tensor V_fp16, int R_res) {
    auto K_c = K_fp16.contiguous();
    auto V_c = V_fp16.contiguous();
    TORCH_CHECK(K_c.is_cuda() && V_c.is_cuda(), "K_fp16 and V_fp16 must be on CUDA");
    TORCH_CHECK(K_c.dtype() == torch::kFloat16 && V_c.dtype() == torch::kFloat16, "K_fp16 and V_fp16 must be float16");
    const int Hkv = K_c.size(0), L = K_c.size(1), D = K_c.size(2);
    TORCH_CHECK(D == 128 || D == 256, "D must be 128 or 256, got ", D);
    const int L_q = (max(0, L - R_res) / 64) * 64;
    const int n_groups = L_q / 64;
    const int BP = D / 4;
    const int VG = D / 64;
    auto opt_u8  = torch::TensorOptions().dtype(torch::kUInt8).device(K_c.device());
    auto opt_f16 = torch::TensorOptions().dtype(torch::kFloat16).device(K_c.device());
    auto K_q     = torch::empty({Hkv, L_q, BP}, opt_u8);
    auto K_min   = torch::empty({Hkv, n_groups, D}, opt_f16);
    auto K_scale = torch::empty({Hkv, n_groups, D}, opt_f16);
    auto V_q     = torch::empty({Hkv, L_q, BP}, opt_u8);
    auto V_min   = torch::empty({Hkv, L_q, VG}, opt_f16);
    auto V_scale = torch::empty({Hkv, L_q, VG}, opt_f16);
    if (n_groups > 0) {
        dim3 gk(n_groups, Hkv);
        dim3 gv((L_q + 7) / 8, Hkv);
        if (D == 128) {
            kivi_quant_k_kernel<128><<<gk, 128>>>(
                reinterpret_cast<const half*>(K_c.data_ptr<at::Half>()),
                K_q.data_ptr<uint8_t>(),
                reinterpret_cast<half*>(K_min.data_ptr<at::Half>()),
                reinterpret_cast<half*>(K_scale.data_ptr<at::Half>()),
                Hkv, L, L_q, n_groups
            );
            kivi_quant_v_kernel<128><<<gv, 256>>>(
                reinterpret_cast<const half*>(V_c.data_ptr<at::Half>()),
                V_q.data_ptr<uint8_t>(),
                reinterpret_cast<half*>(V_min.data_ptr<at::Half>()),
                reinterpret_cast<half*>(V_scale.data_ptr<at::Half>()),
                Hkv, L, L_q
            );
        } else {
            kivi_quant_k_kernel<256><<<gk, 256>>>(
                reinterpret_cast<const half*>(K_c.data_ptr<at::Half>()),
                K_q.data_ptr<uint8_t>(),
                reinterpret_cast<half*>(K_min.data_ptr<at::Half>()),
                reinterpret_cast<half*>(K_scale.data_ptr<at::Half>()),
                Hkv, L, L_q, n_groups
            );
            kivi_quant_v_kernel<256><<<gv, 256>>>(
                reinterpret_cast<const half*>(V_c.data_ptr<at::Half>()),
                V_q.data_ptr<uint8_t>(),
                reinterpret_cast<half*>(V_min.data_ptr<at::Half>()),
                reinterpret_cast<half*>(V_scale.data_ptr<at::Half>()),
                Hkv, L, L_q
            );
        }
    }
    auto K_res = K_c.narrow(1, L_q, L - L_q).contiguous();
    auto V_res = V_c.narrow(1, L_q, L - L_q).contiguous();
    return {K_q, K_min, K_scale, V_q, V_min, V_scale, K_res, V_res};
}

template<int GRP, int D_DIM>
static void launch_kivi_t(
    dim3 g, torch::Tensor Q,
    torch::Tensor K_q, torch::Tensor K_min, torch::Tensor K_scale,
    torch::Tensor V_q, torch::Tensor V_min, torch::Tensor V_scale,
    int Hq, int Hkv, int L_q, int n_groups, int sp, float attn_scale
) {
    kivi_decode_splitk_part<GRP, D_DIM><<<g, 256>>>(
        reinterpret_cast<const half*>(Q.data_ptr<at::Half>()),
        K_q.data_ptr<uint8_t>(), reinterpret_cast<const half*>(K_min.data_ptr<at::Half>()), reinterpret_cast<const half*>(K_scale.data_ptr<at::Half>()),
        V_q.data_ptr<uint8_t>(), reinterpret_cast<const half*>(V_min.data_ptr<at::Half>()), reinterpret_cast<const half*>(V_scale.data_ptr<at::Half>()),
        Hq, Hkv, L_q, n_groups, sp, attn_scale,
        g_v3.sk_pO.data_ptr<float>(), g_v3.sk_pL.data_ptr<float>(), g_v3.sk_pM.data_ptr<float>()
    );
}

static void kivi2_decode_core(
    torch::Tensor Q,
    torch::Tensor K_q, torch::Tensor K_min, torch::Tensor K_scale,
    torch::Tensor V_q, torch::Tensor V_min, torch::Tensor V_scale,
    torch::Tensor K_res, torch::Tensor V_res,
    int n_splits, float attn_scale
) {
    auto Q_c = Q.contiguous();
    TORCH_CHECK(Q_c.is_cuda() && Q_c.dtype() == torch::kFloat16 && Q_c.dim() == 2, "Q must be 2D CUDA float16");
    TORCH_CHECK(K_q.is_contiguous() && K_min.is_contiguous() && K_scale.is_contiguous(), "KIVI K tensors must be contiguous");
    TORCH_CHECK(V_q.is_contiguous() && V_min.is_contiguous() && V_scale.is_contiguous(), "KIVI V tensors must be contiguous");
    TORCH_CHECK(K_res.is_contiguous() && V_res.is_contiguous(), "KIVI residual tensors must be contiguous");
    const int Hq = Q_c.size(0), D = Q_c.size(1), Hkv = K_q.size(0), L_q = K_q.size(1), n_groups = K_min.size(1), L_res = K_res.size(1);
    TORCH_CHECK(Hkv > 0 && Hq > 0 && (Hq % Hkv) == 0, "Invalid head counts");
    TORCH_CHECK(D == 128 || D == 256, "D must be 128 or 256, got ", D);
    TORCH_CHECK(L_q >= n_groups * 64, "KIVI L_q must be >= n_groups * 64");
    const int grp = Hq / Hkv;
    int sp = max(1, min(n_splits, max(1, n_groups)));
    ensure_v3(Hq, D, max(sp, 64), Q_c.device());
    if (n_groups > 0) {
        dim3 g(sp, Hkv);
        if (D == 128) {
            if (grp == 7)      launch_kivi_t<7, 128>(g, Q_c, K_q, K_min, K_scale, V_q, V_min, V_scale, Hq, Hkv, L_q, n_groups, sp, attn_scale);
            else if (grp == 5) launch_kivi_t<5, 128>(g, Q_c, K_q, K_min, K_scale, V_q, V_min, V_scale, Hq, Hkv, L_q, n_groups, sp, attn_scale);
            else if (grp == 8) launch_kivi_t<8, 128>(g, Q_c, K_q, K_min, K_scale, V_q, V_min, V_scale, Hq, Hkv, L_q, n_groups, sp, attn_scale);
            else if (grp == 4) launch_kivi_t<4, 128>(g, Q_c, K_q, K_min, K_scale, V_q, V_min, V_scale, Hq, Hkv, L_q, n_groups, sp, attn_scale);
            else if (grp == 2) launch_kivi_t<2, 128>(g, Q_c, K_q, K_min, K_scale, V_q, V_min, V_scale, Hq, Hkv, L_q, n_groups, sp, attn_scale);
            else if (grp == 1) launch_kivi_t<1, 128>(g, Q_c, K_q, K_min, K_scale, V_q, V_min, V_scale, Hq, Hkv, L_q, n_groups, sp, attn_scale);
            else TORCH_CHECK(false, "Unsupported GQA group size for KIVI D=128: ", grp);
        } else {
            if (grp == 2)      launch_kivi_t<2, 256>(g, Q_c, K_q, K_min, K_scale, V_q, V_min, V_scale, Hq, Hkv, L_q, n_groups, sp, attn_scale);
            else if (grp == 4) launch_kivi_t<4, 256>(g, Q_c, K_q, K_min, K_scale, V_q, V_min, V_scale, Hq, Hkv, L_q, n_groups, sp, attn_scale);
            else if (grp == 1) launch_kivi_t<1, 256>(g, Q_c, K_q, K_min, K_scale, V_q, V_min, V_scale, Hq, Hkv, L_q, n_groups, sp, attn_scale);
            else TORCH_CHECK(false, "Unsupported GQA group size for KIVI D=256: ", grp);
        }
    } else {
        sp = 0;
    }
    if (D == 128) {
        kivi_combine_residual_kernel<128><<<Hq, 256>>>(
            reinterpret_cast<const half*>(Q_c.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(K_res.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(V_res.data_ptr<at::Half>()),
            g_v3.sk_pO.data_ptr<float>(), g_v3.sk_pL.data_ptr<float>(), g_v3.sk_pM.data_ptr<float>(),
            Hq, Hkv, L_res, sp, attn_scale,
            reinterpret_cast<half*>(g_v3.O_out.data_ptr<at::Half>()), g_v3.lse_out.data_ptr<float>()
        );
    } else {
        kivi_combine_residual_kernel<256><<<Hq, 256>>>(
            reinterpret_cast<const half*>(Q_c.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(K_res.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(V_res.data_ptr<at::Half>()),
            g_v3.sk_pO.data_ptr<float>(), g_v3.sk_pL.data_ptr<float>(), g_v3.sk_pM.data_ptr<float>(),
            Hq, Hkv, L_res, sp, attn_scale,
            reinterpret_cast<half*>(g_v3.O_out.data_ptr<at::Half>()), g_v3.lse_out.data_ptr<float>()
        );
    }
}

std::vector<torch::Tensor> kivi2_decode_splitk_cuda(
    torch::Tensor Q,
    torch::Tensor K_q, torch::Tensor K_min, torch::Tensor K_scale,
    torch::Tensor V_q, torch::Tensor V_min, torch::Tensor V_scale,
    torch::Tensor K_res, torch::Tensor V_res,
    int n_splits, float attn_scale = -1.0f
) {
    const int Hq = Q.size(0);
    kivi2_decode_core(Q, K_q, K_min, K_scale, V_q, V_min, V_scale, K_res, V_res, n_splits, attn_scale);
    return {g_v3.O_out.narrow(0, 0, Hq).clone(), g_v3.lse_out.narrow(0, 0, Hq).clone()};
}

torch::Tensor kivi2_decode_splitk_fused_tail_cuda(
    torch::Tensor Q,
    torch::Tensor K_q, torch::Tensor K_min, torch::Tensor K_scale,
    torch::Tensor V_q, torch::Tensor V_min, torch::Tensor V_scale,
    torch::Tensor K_res, torch::Tensor V_res,
    int n_splits,
    torch::Tensor tail_K, torch::Tensor tail_V, int n_tail,
    float attn_scale = -1.0f
) {
    const int Hq = Q.size(0), D = Q.size(1), Hkv = K_q.size(0);
    kivi2_decode_core(Q, K_q, K_min, K_scale, V_q, V_min, V_scale, K_res, V_res, n_splits, attn_scale);
    return finish_with_tail_from_gv3(Q, tail_K, tail_V, Hq, Hkv, D, n_tail, attn_scale);
}

torch::Tensor bp_v32_audit_scorer_call(torch::Tensor K0_bits, torch::Tensor qb_in, int q_sum3, int L) {
    auto out = torch::empty({L}, torch::TensorOptions().dtype(torch::kInt32).device(K0_bits.device()));
    bp_v32_popc_scorer_0mul_audit<<<(L + 255) / 256, 256>>>(
        reinterpret_cast<const uint32_t*>(K0_bits.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(qb_in.data_ptr<int32_t>()),
        q_sum3, L, out.data_ptr<int32_t>()
    );
    return out;
}

torch::Tensor bp_v32_audit_scorer_call_d256(torch::Tensor K0_bits, torch::Tensor qb_in, int q_sum3, int L) {
    auto out = torch::empty({L}, torch::TensorOptions().dtype(torch::kInt32).device(K0_bits.device()));
    bp_v32_popc_scorer_0mul_audit_d256<<<(L + 255) / 256, 256>>>(
        reinterpret_cast<const uint32_t*>(K0_bits.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(qb_in.data_ptr<int32_t>()),
        q_sum3, L, out.data_ptr<int32_t>()
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("build_v3_index_cuda", &build_v3_index_cuda);
    m.def("bp_v3_decode_cuda", &bp_v3_decode_cuda,
        pybind11::arg("Q"), pybind11::arg("K_exact"), pybind11::arg("V_exact"),
        pybind11::arg("mu"), pybind11::arg("s2"), pybind11::arg("s4"),
        pybind11::arg("K0_bits"), pybind11::arg("K1_bits"), pybind11::arg("V_bar"),
        pybind11::arg("page_size"), pybind11::arg("tau_spike"), pybind11::arg("kappa"),
        pybind11::arg("max_exact_cap"), pybind11::arg("n_chunks"), pybind11::arg("flat2bit_mode"),
        pybind11::arg("attn_scale") = -1.0f);
    m.def("bp_v3_decode_with_spikes_cuda", &bp_v3_decode_with_spikes_cuda,
        pybind11::arg("Q"), pybind11::arg("K_exact"), pybind11::arg("V_exact"),
        pybind11::arg("mu"), pybind11::arg("s2"), pybind11::arg("s4"),
        pybind11::arg("K0_bits"), pybind11::arg("K1_bits"), pybind11::arg("V_bar"),
        pybind11::arg("page_size"), pybind11::arg("tau_spike"), pybind11::arg("kappa"),
        pybind11::arg("max_exact_cap"), pybind11::arg("n_chunks"), pybind11::arg("flat2bit_mode"),
        pybind11::arg("attn_scale") = -1.0f);
    m.def("bp_v3_decode_fused_tail_cuda", &bp_v3_decode_fused_tail_cuda,
        pybind11::arg("Q"), pybind11::arg("K_exact"), pybind11::arg("V_exact"),
        pybind11::arg("mu"), pybind11::arg("s2"), pybind11::arg("s4"),
        pybind11::arg("K0_bits"), pybind11::arg("K1_bits"), pybind11::arg("V_bar"),
        pybind11::arg("page_size"), pybind11::arg("tau_spike"), pybind11::arg("kappa"),
        pybind11::arg("max_exact_cap"), pybind11::arg("n_chunks"), pybind11::arg("flat2bit_mode"),
        pybind11::arg("tail_K"), pybind11::arg("tail_V"), pybind11::arg("n_tail"),
        pybind11::arg("attn_scale") = -1.0f);
    m.def("bp_v3_decode_offload_uva_cuda", &bp_v3_decode_offload_uva_cuda,
        pybind11::arg("Q"), pybind11::arg("K_seed_gpu"), pybind11::arg("V_seed_gpu"),
        pybind11::arg("K_host_pin"), pybind11::arg("V_host_pin"),
        pybind11::arg("mu"), pybind11::arg("s2"), pybind11::arg("s4"),
        pybind11::arg("K0_bits"), pybind11::arg("K1_bits"), pybind11::arg("V_bar"),
        pybind11::arg("page_size"), pybind11::arg("tau_spike"), pybind11::arg("kappa"),
        pybind11::arg("max_exact_cap"), pybind11::arg("n_chunks"),
        pybind11::arg("attn_scale") = -1.0f);
    m.def("bp_v3_decode_uva_fused_tail_cuda", &bp_v3_decode_uva_fused_tail_cuda,
        pybind11::arg("Q"), pybind11::arg("K_seed_gpu"), pybind11::arg("V_seed_gpu"),
        pybind11::arg("K_host_pin"), pybind11::arg("V_host_pin"),
        pybind11::arg("mu"), pybind11::arg("s2"), pybind11::arg("s4"),
        pybind11::arg("K0_bits"), pybind11::arg("K1_bits"), pybind11::arg("V_bar"),
        pybind11::arg("page_size"), pybind11::arg("tau_spike"), pybind11::arg("kappa"),
        pybind11::arg("max_exact_cap"), pybind11::arg("n_chunks"),
        pybind11::arg("tail_K"), pybind11::arg("tail_V"), pybind11::arg("n_tail"),
        pybind11::arg("attn_scale") = -1.0f);
    m.def("merge_online_lse_cuda", &merge_online_lse_cuda,
        pybind11::arg("O_pre"), pybind11::arg("lse_pre"), pybind11::arg("Q"),
        pybind11::arg("tail_K"), pybind11::arg("tail_V"), pybind11::arg("n_tail"),
        pybind11::arg("attn_scale") = -1.0f);
    m.def("quest_splitk_fp16_cuda", &quest_splitk_fp16_cuda,
        pybind11::arg("Q"), pybind11::arg("K_exact"), pybind11::arg("V_exact"),
        pybind11::arg("Kmin"), pybind11::arg("Kmax"),
        pybind11::arg("P"), pybind11::arg("k_pages"), pybind11::arg("n_splits"),
        pybind11::arg("attn_scale") = -1.0f);
    m.def("quest_splitk_fp16_fused_tail_cuda", &quest_splitk_fp16_fused_tail_cuda,
        pybind11::arg("Q"), pybind11::arg("K_exact"), pybind11::arg("V_exact"),
        pybind11::arg("Kmin"), pybind11::arg("Kmax"),
        pybind11::arg("P"), pybind11::arg("k_pages"), pybind11::arg("n_splits"),
        pybind11::arg("tail_K"), pybind11::arg("tail_V"), pybind11::arg("n_tail"),
        pybind11::arg("attn_scale") = -1.0f);
    m.def("shadowkv_svd_decode_cuda", &shadowkv_svd_decode_cuda,
        pybind11::arg("Q"), pybind11::arg("K_exact"), pybind11::arg("V_exact"),
        pybind11::arg("K_lr"), pybind11::arg("V_r"),
        pybind11::arg("n_sink"), pybind11::arg("n_local"),
        pybind11::arg("sparse_frac"), pybind11::arg("n_splits"),
        pybind11::arg("attn_scale") = -1.0f);
    m.def("shadowkv_svd_decode_fused_tail_cuda", &shadowkv_svd_decode_fused_tail_cuda,
        pybind11::arg("Q"), pybind11::arg("K_exact"), pybind11::arg("V_exact"),
        pybind11::arg("K_lr"), pybind11::arg("V_r"),
        pybind11::arg("n_sink"), pybind11::arg("n_local"),
        pybind11::arg("sparse_frac"), pybind11::arg("n_splits"),
        pybind11::arg("tail_K"), pybind11::arg("tail_V"), pybind11::arg("n_tail"),
        pybind11::arg("attn_scale") = -1.0f);
    m.def("exact_fp16_uva_cuda", &exact_fp16_uva_cuda,
        pybind11::arg("Q"), pybind11::arg("K_pin"), pybind11::arg("V_pin"),
        pybind11::arg("n_splits"),
        pybind11::arg("attn_scale") = -1.0f);
    m.def("exact_fp16_uva_fused_tail_cuda", &exact_fp16_uva_fused_tail_cuda,
        pybind11::arg("Q"), pybind11::arg("K_pin"), pybind11::arg("V_pin"),
        pybind11::arg("n_splits"),
        pybind11::arg("tail_K"), pybind11::arg("tail_V"), pybind11::arg("n_tail"),
        pybind11::arg("attn_scale") = -1.0f);
    m.def("build_kivi2_cache_cuda", &build_kivi2_cache_cuda);
    m.def("kivi2_decode_splitk_cuda", &kivi2_decode_splitk_cuda,
        pybind11::arg("Q"),
        pybind11::arg("K_q"), pybind11::arg("K_min"), pybind11::arg("K_scale"),
        pybind11::arg("V_q"), pybind11::arg("V_min"), pybind11::arg("V_scale"),
        pybind11::arg("K_res"), pybind11::arg("V_res"),
        pybind11::arg("n_splits"),
        pybind11::arg("attn_scale") = -1.0f);
    m.def("kivi2_decode_splitk_fused_tail_cuda", &kivi2_decode_splitk_fused_tail_cuda,
        pybind11::arg("Q"),
        pybind11::arg("K_q"), pybind11::arg("K_min"), pybind11::arg("K_scale"),
        pybind11::arg("V_q"), pybind11::arg("V_min"), pybind11::arg("V_scale"),
        pybind11::arg("K_res"), pybind11::arg("V_res"),
        pybind11::arg("n_splits"),
        pybind11::arg("tail_K"), pybind11::arg("tail_V"), pybind11::arg("n_tail"),
        pybind11::arg("attn_scale") = -1.0f);
    m.def("bp_v32_audit_scorer_call", &bp_v32_audit_scorer_call);
    m.def("bp_v32_audit_scorer_call_d256", &bp_v32_audit_scorer_call_d256);
}
