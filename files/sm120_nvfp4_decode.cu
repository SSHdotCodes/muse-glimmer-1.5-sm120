/*
 * Custom SM120 (Blackwell RTX PRO) CUDA C++ fused NVFP4 KV-cache decode kernel
 * for Muse Glimmer 1.5 (Meta QAT unit-global-scale NVFP4 format).
 *
 * Geometry: H_q=32, H_kv=2, G=16, D=128 (D_HALF=64, N_BLK=8), PAGE_SIZE=64.
 * Memory layout (slot-major NHD):
 *   k_buf, v_buf:       [num_slots, H_kv, 64] uint8 (packed e2m1x2: lo=even, hi=odd)
 *   ks_buf, vs_buf:     [num_slots, H_kv,  8] uint8 (bitcast float8_e4m3fn)
 *
 * Features:
 *   - Single-pass 3-stage cp.async ring buffer in shared memory (9 KiB/stage = 27 KiB)
 *     with next-block page-table prefetch via __ldg.
 *   - Native SM120 cvt.rn.f16x2.e2m1x2 + cvt.rn.f16x2.e4m3x2 + mul.rn.f16x2 matching
 *     mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 operand layout directly
 *     (no ke/ko even/odd split).
 *   - Exact FP32 online-softmax accumulation and NaN guards for kv_start >= kv_end
 *     and seq_len < qlen (CUDA graph capture).
 *   - Cooperative warps sharing smem K/V:
 *       qlen=1:  4 warps splitting N=64 (16 KV toks/warp) + smem merge epilogue (128 regs)
 *       qlen=2:  2 warps (1 tok/warp)
 *       qlen=4:  4 warps (1 tok/warp)
 *       qlen=8:  8 warps (1 tok/warp)
 *       qlen=16: 2 CTAs of 8 warps (1 tok/warp, Q_TILE=8) to guarantee <= 65536 regs/CTA
 *                and better SM120 occupancy.
 *
 * Compiled with:
 *   nvcc -shared -Xcompiler -fPIC -O3 -gencode=arch=compute_120a,code=sm_120a
 *   (IEEE fp32 math; --use_fast_math is NOT enabled)
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace {

constexpr int H_Q = 32;
constexpr int H_KV = 2;
constexpr int G = 16;
constexpr int D = 128;
constexpr int D_HALF = 64;
constexpr int N_BLK = 8;
constexpr int BLOCK_N = 64;
constexpr int PAGE_SIZE = 64;
constexpr int STAGES = 3;

// Per-stage shared memory layout (9216 B = 9 KiB/stage, 27 KiB total for 3 stages)
constexpr int SMEM_KP_BYTES = BLOCK_N * D_HALF;  // 4096 B
constexpr int SMEM_VP_BYTES = BLOCK_N * D_HALF;  // 4096 B
constexpr int SMEM_KS_BYTES = BLOCK_N * N_BLK;   //  512 B
constexpr int SMEM_VS_BYTES = BLOCK_N * N_BLK;   //  512 B
constexpr int SMEM_STAGE_BYTES = SMEM_KP_BYTES + SMEM_VP_BYTES + SMEM_KS_BYTES + SMEM_VS_BYTES; // 9216 B
constexpr int SMEM_TOTAL_BYTES = STAGES * SMEM_STAGE_BYTES; // 27648 B

__device__ __forceinline__ uint32_t e2m1x2_to_f16x2(uint8_t packed) {
    uint32_t out;
    uint32_t in = (uint32_t)packed;
    asm volatile(
        "{\n"
        "  .reg .b8 %b;\n"
        "  cvt.u8.u32 %b, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, %b;\n"
        "}\n"
        : "=r"(out)
        : "r"(in)
    );
    return out;
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint8_t s0, uint8_t s1) {
    uint32_t out;
    uint16_t in = (uint16_t)s0 | ((uint16_t)s1 << 8);
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(out) : "h"(in));
    return out;
}

__device__ __forceinline__ uint32_t e2m1x2_dequant_f16x2(uint8_t packed, uint32_t s_f16x2) {
    uint32_t x = e2m1x2_to_f16x2(packed);
    uint32_t out;
    asm volatile("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(out) : "r"(x), "r"(s_f16x2));
    return out;
}

__device__ __forceinline__ uint32_t load_v_pair_f16x2(
    const uint8_t* vp_s, int k0, int byte_d, int is_odd, uint32_t s_f16x2
) {
    uint32_t v0 = e2m1x2_to_f16x2(vp_s[k0 * D_HALF + byte_d]);
    uint32_t v1 = e2m1x2_to_f16x2(vp_s[(k0 + 1) * D_HALF + byte_d]);
    uint32_t sel0 = is_odd ? (v0 >> 16) : (v0 & 0xFFFFu);
    uint32_t sel1 = is_odd ? (v1 & 0xFFFF0000u) : (v1 << 16);
    uint32_t packed = sel0 | sel1;
    uint32_t out;
    asm volatile("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(out) : "r"(packed), "r"(s_f16x2));
    return out;
}

__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h2);
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const float (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

__device__ __forceinline__ void cp_async_cg_16_z(void* smem, const void* gmem, int src_size) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem), "r"(src_size)
    );
}

__device__ __forceinline__ void cp_async_ca_8_z(void* smem, const void* gmem, int src_size) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
        :: "r"(smem_addr), "l"(gmem), "r"(src_size)
    );
}

__device__ __forceinline__ int64_t load_req_idx(const void* req_pool_indices, int rpi_is_i64, int b) {
    if (rpi_is_i64) {
        return reinterpret_cast<const int64_t*>(req_pool_indices)[b];
    }
    return static_cast<int64_t>(reinterpret_cast<const int32_t*>(req_pool_indices)[b]);
}

template <int NUM_WARPS, bool SPLIT_N, int NQ>
__global__ void nvfp4_decode_stage1_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_buf,
    const uint8_t* __restrict__ v_buf,
    const uint8_t* __restrict__ ks_buf,
    const uint8_t* __restrict__ vs_buf,
    const int32_t* __restrict__ req_to_token,
    const void* __restrict__ req_pool_indices,
    int rpi_is_i64,
    const int32_t* __restrict__ seq_lens,
    __nv_bfloat16* __restrict__ mid_o,
    float* __restrict__ mid_lse,
    int64_t q_stride_t,
    int64_t q_stride_h,
    int64_t r2t_stride_r,
    float sm_scale_log2,
    int qlen,
    int num_splits,
    int is_causal_verify
) {
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int N_WARP = SPLIT_N ? (BLOCK_N / NUM_WARPS) : BLOCK_N; // 16 or 64
    constexpr int N_TILES = N_WARP / 8;  // 2 or 8
    constexpr int KT_V = N_TILES / 2;    // 1 or 4

    const int pid_s = blockIdx.x;
    const int pid_bhqt = blockIdx.y;
    const int qt_idx = (NQ > 1) ? (pid_bhqt % NQ) : 0;
    const int pid_bh = (NQ > 1) ? (pid_bhqt / NQ) : pid_bhqt;
    const int b = pid_bh / H_KV;
    const int hkv = pid_bh % H_KV;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;       // 0..7
    const int tid_in_g = lane & 3;   // 0..3

    const int qp = SPLIT_N ? 0 : (qt_idx * NUM_WARPS + warp_id);

    const int seq_len = __ldg(&seq_lens[b]);
    const int num_blocks = (seq_len + BLOCK_N - 1) / BLOCK_N;
    const int bps = (num_blocks + num_splits - 1) / num_splits;
    const int b0 = pid_s * bps;
    const int b1_raw = b0 + bps;
    const int b1 = (b1_raw < num_blocks) ? b1_raw : num_blocks;
    const int kv_start = b0 * BLOCK_N;
    const int kv_end_raw = b1 * BLOCK_N;
    const int kv_end = (kv_end_raw < seq_len) ? kv_end_raw : seq_len;

    if (kv_start >= kv_end) {
        if ((!SPLIT_N || warp_id == 0) && tid_in_g == 0) {
            const int hq0 = hkv * G + gid;
            const int hq1 = hkv * G + gid + 8;
            const int64_t lse0 = (((int64_t)b * qlen + qp) * H_Q + hq0) * num_splits + pid_s;
            const int64_t lse1 = (((int64_t)b * qlen + qp) * H_Q + hq1) * num_splits + pid_s;
            mid_lse[lse0] = -INFINITY;
            mid_lse[lse1] = -INFINITY;
        }
        return;
    }

    __shared__ __align__(16) uint8_t smem[SMEM_TOTAL_BYTES];

    // Load Q into MMA A-fragment registers (8 k-tiles of K=16 covering D=128)
    // Scale Q by sm_scale_log2 in fp16 to match Triton V2/V3 numerics.
    const __half qs = __float2half_rn(sm_scale_log2);
    const int hq0 = hkv * G + gid;
    const int hq1 = hkv * G + gid + 8;
    const __nv_bfloat16* q_row0 = q_ptr + ((int64_t)b * qlen + qp) * q_stride_t + (int64_t)hq0 * q_stride_h;
    const __nv_bfloat16* q_row1 = q_ptr + ((int64_t)b * qlen + qp) * q_stride_t + (int64_t)hq1 * q_stride_h;

    uint32_t q_frag[8][4];
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const int c0 = kt * 16 + 2 * tid_in_g;
        const int c1 = c0 + 8;
        __half2 h_a0 = __hmul2(__halves2half2(__float2half_rn(__bfloat162float(q_row0[c0])),
                                              __float2half_rn(__bfloat162float(q_row0[c0 + 1]))),
                               __half2half2(qs));
        __half2 h_a1 = __hmul2(__halves2half2(__float2half_rn(__bfloat162float(q_row1[c0])),
                                              __float2half_rn(__bfloat162float(q_row1[c0 + 1]))),
                               __half2half2(qs));
        __half2 h_a2 = __hmul2(__halves2half2(__float2half_rn(__bfloat162float(q_row0[c1])),
                                              __float2half_rn(__bfloat162float(q_row0[c1 + 1]))),
                               __half2half2(qs));
        __half2 h_a3 = __hmul2(__halves2half2(__float2half_rn(__bfloat162float(q_row1[c1])),
                                              __float2half_rn(__bfloat162float(q_row1[c1 + 1]))),
                               __half2half2(qs));
        q_frag[kt][0] = *reinterpret_cast<uint32_t*>(&h_a0);
        q_frag[kt][1] = *reinterpret_cast<uint32_t*>(&h_a1);
        q_frag[kt][2] = *reinterpret_cast<uint32_t*>(&h_a2);
        q_frag[kt][3] = *reinterpret_cast<uint32_t*>(&h_a3);
    }

    const int64_t req_idx = load_req_idx(req_pool_indices, rpi_is_i64, b);
    const int32_t* r2t_b = req_to_token + req_idx * r2t_stride_r;

    const int causal_lim = is_causal_verify ? (seq_len - qlen + qp) : (seq_len - 1);
    const int max_full_kv = is_causal_verify ? (seq_len - qlen) : (seq_len - 1);
    const int n_warp_off = SPLIT_N ? (warp_id * N_WARP) : 0;

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    auto issue_stage = [&](int s, int bi, int p0) {
        uint8_t* s_base = smem + s * SMEM_STAGE_BYTES;
        uint8_t* kp_s = s_base;
        uint8_t* vp_s = s_base + SMEM_KP_BYTES;
        uint8_t* ks_s = vp_s + SMEM_VP_BYTES;
        uint8_t* vs_s = ks_s + SMEM_KS_BYTES;
        const int sn = bi * BLOCK_N;
        const int rem = kv_end - sn;
        const int valid_n = (rem < BLOCK_N) ? ((rem > 0) ? rem : 0) : BLOCK_N;

        for (int i = tid; i < 256; i += NUM_THREADS) {
            const int r = i >> 2;
            const int c = i & 3;
            const int sz = (r < valid_n) ? 16 : 0;
            const int64_t row_off = ((int64_t)(p0 + r) * H_KV + hkv) * D_HALF + c * 16;
            cp_async_cg_16_z(kp_s + i * 16, k_buf + row_off, sz);
            cp_async_cg_16_z(vp_s + i * 16, v_buf + row_off, sz);
        }
        for (int r = tid; r < BLOCK_N; r += NUM_THREADS) {
            const int sz = (r < valid_n) ? 8 : 0;
            const int64_t row_off = ((int64_t)(p0 + r) * H_KV + hkv) * N_BLK;
            cp_async_ca_8_z(ks_s + r * N_BLK, ks_buf + row_off, sz);
            cp_async_ca_8_z(vs_s + r * N_BLK, vs_buf + row_off, sz);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int num_iters = b1 - b0;
    const int cur_p0 = __ldg(&r2t_b[b0 * PAGE_SIZE]);
    int next_p0 = (num_iters > 1) ? __ldg(&r2t_b[(b0 + 1) * PAGE_SIZE]) : 0;

    int prefetch_cnt = 0;
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_iters) {
            issue_stage(s, b0 + s, (s == 0) ? cur_p0 : next_p0);
            prefetch_cnt++;
            if (s == 1 && (b0 + 2) < b1) {
                next_p0 = __ldg(&r2t_b[(b0 + 2) * PAGE_SIZE]);
            }
        }
    }

    for (int it = 0; it < num_iters; ++it) {
        const int load_it = it + (STAGES - 1);
        if (load_it < num_iters) {
            const int bi_load = b0 + load_it;
            const int p0_load = next_p0;
            if (bi_load + 1 < b1) {
                next_p0 = __ldg(&r2t_b[(bi_load + 1) * PAGE_SIZE]);
            }
            issue_stage(load_it % STAGES, bi_load, p0_load);
            prefetch_cnt++;
        }

        const int pending_after = prefetch_cnt - 1;
        if (pending_after >= 2) {
            asm volatile("cp.async.wait_group 2;\n");
        } else if (pending_after == 1) {
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        prefetch_cnt--;
        __syncthreads();

        const int stage = it % STAGES;
        const uint8_t* s_base = smem + stage * SMEM_STAGE_BYTES;
        const uint8_t* kp_s = s_base;
        const uint8_t* vp_s = s_base + SMEM_KP_BYTES;
        const uint8_t* ks_s = vp_s + SMEM_VP_BYTES;
        const uint8_t* vs_s = ks_s + SMEM_KS_BYTES;

        // 1. QK^T using native cvt.rn.f16x2.e2m1x2 + mul.rn.f16x2 directly into MMA B fragments
        float qk[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            qk[nt][0] = 0.0f; qk[nt][1] = 0.0f; qk[nt][2] = 0.0f; qk[nt][3] = 0.0f;
            const int n_row = n_warp_off + nt * 8 + gid;
            const uint8_t* kp_row = kp_s + n_row * D_HALF;
            const uint8_t* ks_row = ks_s + n_row * N_BLK;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const uint8_t ks_u8 = ks_row[kt];
                const uint32_t ks_f16x2 = e4m3x2_to_f16x2(ks_u8, ks_u8);
                uint32_t b_frag[2];
                b_frag[0] = e2m1x2_dequant_f16x2(kp_row[kt * 8 + tid_in_g], ks_f16x2);
                b_frag[1] = e2m1x2_dequant_f16x2(kp_row[kt * 8 + tid_in_g + 4], ks_f16x2);
                mma_m16n8k16_f32_f16(qk[nt], q_frag[kt], b_frag, qk[nt]);
            }
        }

        // 2. Causal / tail masking + online softmax (width-4 warp reduction)
        const int sn = (b0 + it) * BLOCK_N;
        const bool need_causal = (is_causal_verify != 0) && (sn + BLOCK_N - 1 > max_full_kv);
        const bool need_tail = (!need_causal) && (sn + BLOCK_N > kv_end);

        float rmax0 = m0, rmax1 = m1;
        if (need_causal || need_tail) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int p_col0 = sn + n_warp_off + nt * 8 + 2 * tid_in_g;
                const int p_col1 = p_col0 + 1;
                if (need_causal) {
                    if (p_col0 > causal_lim) { qk[nt][0] = -INFINITY; qk[nt][2] = -INFINITY; }
                    if (p_col1 > causal_lim) { qk[nt][1] = -INFINITY; qk[nt][3] = -INFINITY; }
                } else {
                    if (p_col0 >= kv_end) { qk[nt][0] = -INFINITY; qk[nt][2] = -INFINITY; }
                    if (p_col1 >= kv_end) { qk[nt][1] = -INFINITY; qk[nt][3] = -INFINITY; }
                }
            }
        }

        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            rmax0 = fmaxf(rmax0, fmaxf(qk[nt][0], qk[nt][1]));
            rmax1 = fmaxf(rmax1, fmaxf(qk[nt][2], qk[nt][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        const float m0_safe = (rmax0 > -1e30f) ? rmax0 : 0.0f;
        const float m1_safe = (rmax1 > -1e30f) ? rmax1 : 0.0f;
        const float al0 = (m0 > -1e30f) ? exp2f(m0 - m0_safe) : 0.0f;
        const float al1 = (m1 > -1e30f) ? exp2f(m1 - m1_safe) : 0.0f;

        float psum0 = 0.0f, psum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            qk[nt][0] = (qk[nt][0] > -1e30f) ? exp2f(qk[nt][0] - m0_safe) : 0.0f;
            qk[nt][1] = (qk[nt][1] > -1e30f) ? exp2f(qk[nt][1] - m0_safe) : 0.0f;
            qk[nt][2] = (qk[nt][2] > -1e30f) ? exp2f(qk[nt][2] - m1_safe) : 0.0f;
            qk[nt][3] = (qk[nt][3] > -1e30f) ? exp2f(qk[nt][3] - m1_safe) : 0.0f;
            psum0 += qk[nt][0] + qk[nt][1];
            psum1 += qk[nt][2] + qk[nt][3];
        }
        psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
        psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
        psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 1);
        psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 2);

        l0 = l0 * al0 + psum0;
        l1 = l1 * al1 + psum1;
        m0 = rmax0;
        m1 = rmax1;

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o[dt][0] *= al0;
            o[dt][1] *= al0;
            o[dt][2] *= al1;
            o[dt][3] *= al1;
        }

        // 3. PV using P directly in MMA A-fragment layout (zero shuffling)
        #pragma unroll
        for (int kt = 0; kt < KT_V; ++kt) {
            uint32_t p_frag[4];
            p_frag[0] = pack_f16x2(qk[2 * kt][0],     qk[2 * kt][1]);
            p_frag[1] = pack_f16x2(qk[2 * kt][2],     qk[2 * kt][3]);
            p_frag[2] = pack_f16x2(qk[2 * kt + 1][0], qk[2 * kt + 1][1]);
            p_frag[3] = pack_f16x2(qk[2 * kt + 1][2], qk[2 * kt + 1][3]);

            const int k0 = n_warp_off + kt * 16 + 2 * tid_in_g;
            const int k1 = k0 + 8;
            const uint8_t* vs_k0  = vs_s + k0 * N_BLK;
            const uint8_t* vs_k0p = vs_s + (k0 + 1) * N_BLK;
            const uint8_t* vs_k1  = vs_s + k1 * N_BLK;
            const uint8_t* vs_k1p = vs_s + (k1 + 1) * N_BLK;

            #pragma unroll
            for (int blk = 0; blk < N_BLK; ++blk) {
                const uint32_t s0_f16x2 = e4m3x2_to_f16x2(vs_k0[blk], vs_k0p[blk]);
                const uint32_t s1_f16x2 = e4m3x2_to_f16x2(vs_k1[blk], vs_k1p[blk]);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int dt = blk * 2 + sub;
                    const int d = dt * 8 + gid;
                    const int byte_d = d >> 1;
                    const int is_odd = d & 1;
                    uint32_t b_frag[2];
                    b_frag[0] = load_v_pair_f16x2(vp_s, k0, byte_d, is_odd, s0_f16x2);
                    b_frag[1] = load_v_pair_f16x2(vp_s, k1, byte_d, is_odd, s1_f16x2);
                    mma_m16n8k16_f32_f16(o[dt], p_frag, b_frag, o[dt]);
                }
            }
        }

        __syncthreads();
    }

    if constexpr (!SPLIT_N) {
        const float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float il1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const int64_t o_base0 = (((int64_t)b * qlen + qp) * H_Q + hq0) * num_splits * D + (int64_t)pid_s * D;
        const int64_t o_base1 = (((int64_t)b * qlen + qp) * H_Q + hq1) * num_splits * D + (int64_t)pid_s * D;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d0 = dt * 8 + 2 * tid_in_g;
            mid_o[o_base0 + d0]     = __float2bfloat16_rn(o[dt][0] * il0);
            mid_o[o_base0 + d0 + 1] = __float2bfloat16_rn(o[dt][1] * il0);
            mid_o[o_base1 + d0]     = __float2bfloat16_rn(o[dt][2] * il1);
            mid_o[o_base1 + d0 + 1] = __float2bfloat16_rn(o[dt][3] * il1);
        }
        if (tid_in_g == 0) {
            const float lse0 = (l0 > 0.0f) ? (m0 + log2f(fmaxf(l0, 1e-30f))) : -INFINITY;
            const float lse1 = (l1 > 0.0f) ? (m1 + log2f(fmaxf(l1, 1e-30f))) : -INFINITY;
            mid_lse[(((int64_t)b * qlen + qp) * H_Q + hq0) * num_splits + pid_s] = lse0;
            mid_lse[(((int64_t)b * qlen + qp) * H_Q + hq1) * num_splits + pid_s] = lse1;
        }
    } else {
        // SPLIT_N (qlen=1, NUM_WARPS=4): merge partial (m, l, O) across 4 warps reusing smem
        // Layout inside dead 27 KiB smem:
        //   float smem_m[4][16] (256 B) at offset 0
        //   float smem_l[4][16] (256 B) at offset 256
        //   float smem_o[4][16][64] (16384 B) at offset 512  (total 16896 B < 27648 B)
        float* smem_m = reinterpret_cast<float*>(smem);
        float* smem_l = smem_m + NUM_WARPS * G;
        float* smem_o = smem_l + NUM_WARPS * G;

        if (tid_in_g == 0) {
            smem_m[warp_id * G + gid]     = m0;
            smem_m[warp_id * G + gid + 8] = m1;
            smem_l[warp_id * G + gid]     = l0;
            smem_l[warp_id * G + gid + 8] = l1;
        }
        __syncthreads();

        float mg0 = -INFINITY, mg1 = -INFINITY;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            mg0 = fmaxf(mg0, smem_m[w * G + gid]);
            mg1 = fmaxf(mg1, smem_m[w * G + gid + 8]);
        }
        const float mg0_safe = (mg0 > -1e30f) ? mg0 : 0.0f;
        const float mg1_safe = (mg1 > -1e30f) ? mg1 : 0.0f;
        const float aw0 = (m0 > -1e30f) ? exp2f(m0 - mg0_safe) : 0.0f;
        const float aw1 = (m1 > -1e30f) ? exp2f(m1 - mg1_safe) : 0.0f;

        float lg0 = 0.0f, lg1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            const float mw0 = smem_m[w * G + gid];
            const float mw1 = smem_m[w * G + gid + 8];
            const float a0 = (mw0 > -1e30f) ? exp2f(mw0 - mg0_safe) : 0.0f;
            const float a1 = (mw1 > -1e30f) ? exp2f(mw1 - mg1_safe) : 0.0f;
            lg0 += smem_l[w * G + gid] * a0;
            lg1 += smem_l[w * G + gid + 8] * a1;
        }

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const int dt = half * 8 + sub;
                const int d0 = sub * 8 + 2 * tid_in_g;
                float* dst0 = smem_o + (warp_id * G + gid) * 64 + d0;
                float* dst1 = smem_o + (warp_id * G + gid + 8) * 64 + d0;
                dst0[0] = o[dt][0] * aw0;
                dst0[1] = o[dt][1] * aw0;
                dst1[0] = o[dt][2] * aw1;
                dst1[1] = o[dt][3] * aw1;
            }
            __syncthreads();

            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int row = warp_id * 4 + ri;
                float mg_r = -INFINITY;
                #pragma unroll
                for (int w = 0; w < NUM_WARPS; ++w) {
                    mg_r = fmaxf(mg_r, smem_m[w * G + row]);
                }
                const float mg_rs = (mg_r > -1e30f) ? mg_r : 0.0f;
                float lg_r = 0.0f;
                #pragma unroll
                for (int w = 0; w < NUM_WARPS; ++w) {
                    const float mw = smem_m[w * G + row];
                    lg_r += smem_l[w * G + row] * ((mw > -1e30f) ? exp2f(mw - mg_rs) : 0.0f);
                }
                const float il_r = (lg_r > 0.0f) ? (1.0f / lg_r) : 0.0f;
                const int hq_r = hkv * G + row;
                const int64_t o_base = ((int64_t)b * H_Q + hq_r) * num_splits * D + (int64_t)pid_s * D;
                const int d_local0 = lane * 2;
                const int d_local1 = lane * 2 + 1;
                float sum0 = 0.0f, sum1 = 0.0f;
                #pragma unroll
                for (int w = 0; w < NUM_WARPS; ++w) {
                    sum0 += smem_o[(w * G + row) * 64 + d_local0];
                    sum1 += smem_o[(w * G + row) * 64 + d_local1];
                }
                mid_o[o_base + half * 64 + d_local0] = __float2bfloat16_rn(sum0 * il_r);
                mid_o[o_base + half * 64 + d_local1] = __float2bfloat16_rn(sum1 * il_r);
            }
            if (half == 0) {
                __syncthreads();
            }
        }

        if (warp_id == 0 && tid_in_g == 0) {
            const float lse0 = (lg0 > 0.0f) ? (mg0 + log2f(fmaxf(lg0, 1e-30f))) : -INFINITY;
            const float lse1 = (lg1 > 0.0f) ? (mg1 + log2f(fmaxf(lg1, 1e-30f))) : -INFINITY;
            mid_lse[((int64_t)b * H_Q + hq0) * num_splits + pid_s] = lse0;
            mid_lse[((int64_t)b * H_Q + hq1) * num_splits + pid_s] = lse1;
        }
    }
}

__global__ void nvfp4_decode_combine_kernel(
    const __nv_bfloat16* __restrict__ mid_o,
    const float* __restrict__ mid_lse,
    __nv_bfloat16* __restrict__ out,
    int num_splits
) {
    const int64_t row = blockIdx.x;
    const int d = threadIdx.x;
    __shared__ float s_w[256];
    __shared__ float s_red[4];

    const float* lse_row = mid_lse + row * num_splits;

    float local_m = -INFINITY;
    for (int s = d; s < num_splits; s += D) {
        local_m = fmaxf(local_m, __ldg(&lse_row[s]));
    }
    const int lane = d & 31;
    const int wid = d >> 5;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        local_m = fmaxf(local_m, __shfl_xor_sync(0xFFFFFFFFu, local_m, mask));
    }
    if (lane == 0) s_red[wid] = local_m;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 4) ? s_red[lane] : -INFINITY;
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
        if (lane == 0) s_red[0] = m;
    }
    __syncthreads();
    const float m_max = s_red[0];
    const float m_safe = (m_max > -1e30f) ? m_max : 0.0f;

    float local_sum = 0.0f;
    for (int s = d; s < num_splits; s += D) {
        const float lv = __ldg(&lse_row[s]);
        const float w = (lv > -1e30f) ? exp2f(lv - m_safe) : 0.0f;
        s_w[s] = w;
        local_sum += w;
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, mask);
    }
    if (lane == 0) s_red[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        float sm = (lane < 4) ? s_red[lane] : 0.0f;
        sm += __shfl_xor_sync(0xFFFFFFFFu, sm, 1);
        sm += __shfl_xor_sync(0xFFFFFFFFu, sm, 2);
        if (lane == 0) s_red[0] = 1.0f / fmaxf(sm, 1e-30f);
    }
    __syncthreads();
    const float inv_sum = s_red[0];

    const __nv_bfloat16* o_row = mid_o + row * num_splits * D + d;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float w = s_w[s];
        if (w > 0.0f) {
            acc += __bfloat162float(o_row[(int64_t)s * D]) * w;
        }
    }
    out[row * D + d] = __float2bfloat16_rn(acc * inv_sum);
}

} // namespace

extern "C" int sm120_nvfp4_decode_stage1_launch(
    const void* q,
    const void* k_buf,
    const void* v_buf,
    const void* ks_buf,
    const void* vs_buf,
    const int32_t* req_to_token,
    const void* req_pool_indices,
    int rpi_is_i64,
    const int32_t* seq_lens,
    void* mid_o,
    float* mid_lse,
    int64_t q_stride_t,
    int64_t q_stride_h,
    int64_t r2t_stride_r,
    float sm_scale_log2,
    int B,
    int qlen,
    int num_splits,
    int is_causal_verify,
    void* stream
) {
    if (B <= 0 || num_splits <= 0 || num_splits > 256) return -1;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    dim3 grid(num_splits, B * H_KV);
    const auto* qp = reinterpret_cast<const __nv_bfloat16*>(q);
    const auto* kp = reinterpret_cast<const uint8_t*>(k_buf);
    const auto* vp = reinterpret_cast<const uint8_t*>(v_buf);
    const auto* ksp = reinterpret_cast<const uint8_t*>(ks_buf);
    const auto* vsp = reinterpret_cast<const uint8_t*>(vs_buf);
    auto* mop = reinterpret_cast<__nv_bfloat16*>(mid_o);

    switch (qlen) {
        case 1:
            nvfp4_decode_stage1_kernel<4, true, 1><<<grid, 128, 0, s>>>(
                qp, kp, vp, ksp, vsp, req_to_token, req_pool_indices, rpi_is_i64,
                seq_lens, mop, mid_lse, q_stride_t, q_stride_h, r2t_stride_r,
                sm_scale_log2, qlen, num_splits, is_causal_verify);
            break;
        case 2:
            nvfp4_decode_stage1_kernel<2, false, 1><<<grid, 64, 0, s>>>(
                qp, kp, vp, ksp, vsp, req_to_token, req_pool_indices, rpi_is_i64,
                seq_lens, mop, mid_lse, q_stride_t, q_stride_h, r2t_stride_r,
                sm_scale_log2, qlen, num_splits, is_causal_verify);
            break;
        case 4:
            nvfp4_decode_stage1_kernel<4, false, 1><<<grid, 128, 0, s>>>(
                qp, kp, vp, ksp, vsp, req_to_token, req_pool_indices, rpi_is_i64,
                seq_lens, mop, mid_lse, q_stride_t, q_stride_h, r2t_stride_r,
                sm_scale_log2, qlen, num_splits, is_causal_verify);
            break;
        case 8:
            nvfp4_decode_stage1_kernel<8, false, 1><<<grid, 256, 0, s>>>(
                qp, kp, vp, ksp, vsp, req_to_token, req_pool_indices, rpi_is_i64,
                seq_lens, mop, mid_lse, q_stride_t, q_stride_h, r2t_stride_r,
                sm_scale_log2, qlen, num_splits, is_causal_verify);
            break;
        case 16: {
            // Q_TILE=8 (2 CTAs of 8 warps = 256 threads) keeps regs/CTA <= 43008 < 65536!
            dim3 grid16(num_splits, B * H_KV * 2);
            nvfp4_decode_stage1_kernel<8, false, 2><<<grid16, 256, 0, s>>>(
                qp, kp, vp, ksp, vsp, req_to_token, req_pool_indices, rpi_is_i64,
                seq_lens, mop, mid_lse, q_stride_t, q_stride_h, r2t_stride_r,
                sm_scale_log2, qlen, num_splits, is_causal_verify);
            break;
        }
        default:
            return -2;
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int sm120_nvfp4_decode_combine_launch(
    const void* mid_o,
    const float* mid_lse,
    void* out,
    int total_rows,
    int num_splits,
    void* stream
) {
    if (total_rows <= 0 || num_splits <= 0 || num_splits > 256) return -1;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    nvfp4_decode_combine_kernel<<<total_rows, D, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(mid_o),
        mid_lse,
        reinterpret_cast<__nv_bfloat16*>(out),
        num_splits
    );
    return static_cast<int>(cudaGetLastError());
}
