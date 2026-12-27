// =================================================================================================
// Precompiled Multi-Arch (sm_80..sm_120) Sub-cuBLAS Tensor-Core CUDA Kernels for CLADON-ESM35
// - 2-Stage cp.async.cg.shared.global Double-Buffered 128x64x32 WMMA (m16n16k16 FP16->FP32) GEMM
// - Pre-RoPE FP16 Head Packing + Ragged-Tile Shared-Memory WMMA Tensor-Core FlashAttention-2
// Zero cuBLAS / Zero PyTorch / Zero libcudart — loaded via dlopen("libcuda.so.1") CUDA Driver API.
// =================================================================================================
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>

using namespace nvcuda;

static constexpr int D_HID      = 480;
static constexpr int D_QKV      = 1440;
static constexpr int D_HEAD     = 24;
static constexpr int D_HEAD_PAD = 32;
static constexpr int N_HEADS    = 20;
static constexpr int D_PROJ     = 256;
static constexpr int D_OUT20    = 20;

__device__ __forceinline__ float exact_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

__device__ __forceinline__ std::uint32_t cvta_smem(const void* ptr) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async16_pred(void* smem_dst, const void* glob_src, bool valid) {
    const std::uint32_t s_addr = cvta_smem(smem_dst);
    const int src_bytes = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(s_addr), "l"(glob_src), "r"(src_bytes)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template<int KEEP>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(KEEP) : "memory");
}

// 1. Token embedding lookup -> FP32 residual stream X [M_pad, 480] (zeros padding rows >= T)
extern "C" __global__ void k_embed_tokens(
    const std::int32_t* __restrict__ tok_ids,
    const float* __restrict__ word_emb_scaled,
    float* __restrict__ out_x,
    int T,
    int M_pad
) {
    const int row = (int)blockIdx.x;
    if (row >= M_pad) return;
    float* dst = out_x + (std::size_t)row * D_HID;
    if (row < T) {
        const int tok = tok_ids[row];
        const float* src = word_emb_scaled + (std::size_t)tok * D_HID;
        for (int d = (int)threadIdx.x; d < D_HID; d += (int)blockDim.x) dst[d] = src[d];
    } else {
        for (int d = (int)threadIdx.x; d < D_HID; d += (int)blockDim.x) dst[d] = 0.0f;
    }
}

// 2. Exact FP32 LayerNorm over D = 480 (blockDim.x = 160 = 5 warps, 3 elements/thread)
extern "C" __global__ void k_layernorm_480(
    const float* x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    __half* __restrict__ out_h,
    float* out_f32,
    int T,
    int M_pad,
    int write_f32
) {
    const int row = (int)blockIdx.x;
    if (row >= M_pad) return;
    const int tid = (int)threadIdx.x;
    __half* yh = out_h + (std::size_t)row * D_HID;
    if (row >= T) {
        yh[tid]       = __float2half_rn(0.0f);
        yh[tid + 160] = __float2half_rn(0.0f);
        yh[tid + 320] = __float2half_rn(0.0f);
        return;
    }

    const float* xr = x + (std::size_t)row * D_HID;
    const float v0 = xr[tid];
    const float v1 = xr[tid + 160];
    const float v2 = xr[tid + 320];
    float s = v0 + v1 + v2;

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) s += __shfl_xor_sync(0xffffffffu, s, mask);

    __shared__ float warp_sum[5];
    __shared__ float s_mean, s_rstd;
    if ((tid & 31) == 0) warp_sum[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
        s_mean = (warp_sum[0] + warp_sum[1] + warp_sum[2] + warp_sum[3] + warp_sum[4]) * (1.0f / 480.0f);
    }
    __syncthreads();

    const float mu = s_mean;
    const float d0 = v0 - mu, d1 = v1 - mu, d2 = v2 - mu;
    float vs = d0 * d0 + d1 * d1 + d2 * d2;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) vs += __shfl_xor_sync(0xffffffffu, vs, mask);
    if ((tid & 31) == 0) warp_sum[tid >> 5] = vs;
    __syncthreads();
    if (tid == 0) {
        const float var = (warp_sum[0] + warp_sum[1] + warp_sum[2] + warp_sum[3] + warp_sum[4]) * (1.0f / 480.0f);
        s_rstd = rsqrtf(var + 1e-5f);
    }
    __syncthreads();

    const float rstd = s_rstd;
    const float y0 = d0 * rstd * gamma[tid]       + beta[tid];
    const float y1 = d1 * rstd * gamma[tid + 160] + beta[tid + 160];
    const float y2 = d2 * rstd * gamma[tid + 320] + beta[tid + 320];

    yh[tid]       = __float2half_rn(y0);
    yh[tid + 160] = __float2half_rn(y1);
    yh[tid + 320] = __float2half_rn(y2);
    if (write_f32) {
        float* yf = out_f32 + (std::size_t)row * D_HID;
        yf[tid]       = y0;
        yf[tid + 160] = y1;
        yf[tid + 320] = y2;
    }
}

// 3. 2-Stage cp.async Double-Buffered 128x64x32 WMMA (m16n16k16, FP16 -> FP32) GEMM with Fused Epilogue
extern "C" __global__ void k_wmma_gemm_epilogue(
    const __half* __restrict__ A_h,
    const __half* __restrict__ W_h,
    const float* __restrict__ bias,
    float* __restrict__ out_f32,
    __half* __restrict__ out_h,
    int T,
    int M_pad,
    int N,
    int K,
    int epilogue_mode,
    int write_f32
) {
    static constexpr int BM = 128;
    static constexpr int BN = 64;
    static constexpr int BK = 32;
    static constexpr int STRIDE_AB = 40;

    __shared__ alignas(16) union {
        struct {
            __half A[2][BM][STRIDE_AB];
            __half B[2][BN][STRIDE_AB];
        } ab;
        float C[BM][BN];
    } smem;

    if (K <= 0 || (K & 31) != 0 || (N & 31) != 0 || (M_pad & 127) != 0) return;
    const int bn = (int)blockIdx.x * BN;
    const int bm = (int)blockIdx.y * BM;
    if (bn >= N || bm >= M_pad) return;

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;   // 0..7
    const int wy   = wid >> 1;   // 0..3 (4 x 32 = 128 M-rows)
    const int wx   = wid & 1;    // 0..1 (2 x 32 =  64 N-cols)

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc00, acc01, acc10, acc11;
    wmma::fill_fragment(acc00, 0.0f);
    wmma::fill_fragment(acc01, 0.0f);
    wmma::fill_fragment(acc10, 0.0f);
    wmma::fill_fragment(acc11, 0.0f);

    const int row_a = tid >> 1;
    const int col_a = (tid & 1) << 4;
    const int row_b = tid >> 2;
    const int col_b = (tid & 3) << 3;
    const bool valid_b = (bn + row_b < N);

    const __half* gA_base = A_h + (std::size_t)(bm + row_a) * K + col_a;
    const __half* gB_base = W_h + (std::size_t)(bn + (valid_b ? row_b : 0)) * K + col_b;

    cp_async16_pred(&smem.ab.A[0][row_a][col_a],     gA_base,     true);
    cp_async16_pred(&smem.ab.A[0][row_a][col_a + 8], gA_base + 8, true);
    cp_async16_pred(&smem.ab.B[0][row_b][col_b],     gB_base,     valid_b);
    cp_async_commit();

    int stage = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int next_k = k0 + BK;
        if (next_k < K) {
            const int ns = stage ^ 1;
            cp_async16_pred(&smem.ab.A[ns][row_a][col_a],     gA_base + next_k,     true);
            cp_async16_pred(&smem.ab.A[ns][row_a][col_a + 8], gA_base + next_k + 8, true);
            cp_async16_pred(&smem.ab.B[ns][row_b][col_b],     gB_base + next_k,     valid_b);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
            wmma::load_matrix_sync(fa0, &smem.ab.A[stage][wy * 32 +  0][ks], STRIDE_AB);
            wmma::load_matrix_sync(fa1, &smem.ab.A[stage][wy * 32 + 16][ks], STRIDE_AB);
            wmma::load_matrix_sync(fb0, &smem.ab.B[stage][wx * 32 +  0][ks], STRIDE_AB);
            wmma::load_matrix_sync(fb1, &smem.ab.B[stage][wx * 32 + 16][ks], STRIDE_AB);
            wmma::mma_sync(acc00, fa0, fb0, acc00);
            wmma::mma_sync(acc01, fa0, fb1, acc01);
            wmma::mma_sync(acc10, fa1, fb0, acc10);
            wmma::mma_sync(acc11, fa1, fb1, acc11);
        }
        __syncthreads();
        stage ^= 1;
    }

    wmma::store_matrix_sync(&smem.C[wy * 32 +  0][wx * 32 +  0], acc00, BN, wmma::mem_row_major);
    wmma::store_matrix_sync(&smem.C[wy * 32 +  0][wx * 32 + 16], acc01, BN, wmma::mem_row_major);
    wmma::store_matrix_sync(&smem.C[wy * 32 + 16][wx * 32 +  0], acc10, BN, wmma::mem_row_major);
    wmma::store_matrix_sync(&smem.C[wy * 32 + 16][wx * 32 + 16], acc11, BN, wmma::mem_row_major);
    __syncthreads();

    const int lane = tid & 31;
    const bool has_hi32 = (bn + 32 < N);
    const float b0 = bias ? bias[bn + lane] : 0.0f;
    const float b1 = (bias && has_hi32) ? bias[bn + 32 + lane] : 0.0f;

    #pragma unroll
    for (int r0 = wid; r0 < BM; r0 += 8) {
        const int grow = bm + r0;
        const int gc0  = bn + lane;
        const float v0 = smem.C[r0][lane] + b0;
        if (epilogue_mode == 0) {
            if (grow < T) {
                out_f32[(std::size_t)grow * N + gc0] = v0;
                if (has_hi32) out_f32[(std::size_t)grow * N + gc0 + 32] = smem.C[r0][lane + 32] + b1;
            }
        } else if (epilogue_mode == 1) {
            if (grow < T) {
                out_f32[(std::size_t)grow * N + gc0] += v0;
                if (has_hi32) out_f32[(std::size_t)grow * N + gc0 + 32] += smem.C[r0][lane + 32] + b1;
            }
        } else {
            const float g0 = (grow < T) ? exact_gelu(v0) : 0.0f;
            out_h[(std::size_t)grow * N + gc0] = __float2half_rn(g0);
            if (write_f32 && grow < T) out_f32[(std::size_t)grow * N + gc0] = g0;
            if (has_hi32) {
                const float g1 = (grow < T) ? exact_gelu(smem.C[r0][lane + 32] + b1) : 0.0f;
                out_h[(std::size_t)grow * N + gc0 + 32] = __float2half_rn(g1);
                if (write_f32 && grow < T) out_f32[(std::size_t)grow * N + gc0 + 32] = g1;
            }
        }
    }
}

// 4a. Single-pass O(T) Exact RoPE + FP16 Head Packing (aliases d_ffn_h [3, 20, M_pad, 32] = M_pad * 1920 halves = 0 extra VRAM!)
extern "C" __global__ void k_rope_pack_qkv_f16(
    const float* __restrict__ qkv,
    const std::int32_t* __restrict__ tok_pos,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __half* __restrict__ qkv_pad_h,
    int T,
    int M_pad
) {
    static constexpr float SCALE = 0.20412414523193150818f;
    const int tok = (int)blockIdx.x;
    if (tok >= T) return;
    const int tid = (int)threadIdx.x;
    const int h   = tid / 12;
    const int d   = tid % 12;
    const int pos = tok_pos[tok];

    const float c  = rope_cos[(std::size_t)pos * 12 + d];
    const float si = rope_sin[(std::size_t)pos * 12 + d];

    const float* row = qkv + (std::size_t)tok * D_QKV;
    const int h_off = h * D_HEAD;

    const float q0 = row[h_off + d],                 q1 = row[h_off + 12 + d];
    const float k0 = row[D_HID + h_off + d],         k1 = row[D_HID + h_off + 12 + d];
    const float v0 = row[2 * D_HID + h_off + d],     v1 = row[2 * D_HID + h_off + 12 + d];

    const std::size_t stride_h = (std::size_t)M_pad * D_HEAD_PAD;
    __half* q_dst = qkv_pad_h + ((std::size_t)(0 * N_HEADS + h) * stride_h) + (std::size_t)tok * D_HEAD_PAD;
    __half* k_dst = qkv_pad_h + ((std::size_t)(1 * N_HEADS + h) * stride_h) + (std::size_t)tok * D_HEAD_PAD;
    __half* v_dst = qkv_pad_h + ((std::size_t)(2 * N_HEADS + h) * stride_h) + (std::size_t)tok * D_HEAD_PAD;

    q_dst[d]      = __float2half_rn((q0 * c - q1 * si) * SCALE);
    q_dst[12 + d] = __float2half_rn((q1 * c + q0 * si) * SCALE);
    k_dst[d]      = __float2half_rn(k0 * c - k1 * si);
    k_dst[12 + d] = __float2half_rn(k1 * c + k0 * si);
    v_dst[d]      = __float2half_rn(v0);
    v_dst[12 + d] = __float2half_rn(v1);

    if (d < 8) {
        const __half hz = __float2half_rn(0.0f);
        q_dst[24 + d] = hz;
        k_dst[24 + d] = hz;
        v_dst[24 + d] = hz;
    }
}

// 4b. Ragged-Tile Shared-Memory WMMA (m16n16k16 FP16->FP32) Tensor-Core FlashAttention-2
extern "C" __global__ void k_flash_attn_wmma_20h(
    const __half* __restrict__ qkv_pad_h,
    const std::int32_t* __restrict__ seg_offs,
    const std::int32_t* __restrict__ q_tiles,
    __half* __restrict__ attn_h,
    int n_q_tiles,
    int M_pad
) {
    static constexpr int BC = 32;
    static constexpr int STRIDE32 = 40;

    __shared__ alignas(16) __half s_K[BC][STRIDE32];
    __shared__ alignas(16) __half s_V[BC][STRIDE32];
    __shared__ alignas(16) float  s_S[4][16][32];
    __shared__ alignas(16) float  s_O[4][16][32];
    __shared__ alignas(16) __half s_P[4][16][STRIDE32];

    const int tile_idx = (int)blockIdx.x;
    if (tile_idx >= n_q_tiles) return;
    const int info   = q_tiles[tile_idx];
    const int seg    = static_cast<int>(static_cast<std::uint32_t>(info) >> 16);
    const int q_base = info & 0xFFFF;
    const int t0     = seg_offs[seg];
    const int S      = seg_offs[seg + 1] - t0;
    const int h      = (int)blockIdx.y;

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const std::size_t stride_h = (std::size_t)M_pad * D_HEAD_PAD;
    const __half* Q_h = qkv_pad_h + ((std::size_t)(0 * N_HEADS + h) * stride_h) + (std::size_t)t0 * D_HEAD_PAD;
    const __half* K_h = qkv_pad_h + ((std::size_t)(1 * N_HEADS + h) * stride_h) + (std::size_t)t0 * D_HEAD_PAD;
    const __half* V_h = qkv_pad_h + ((std::size_t)(2 * N_HEADS + h) * stride_h) + (std::size_t)t0 * D_HEAD_PAD;

    for (int idx = lane; idx < 64; idx += 32) {
        const int r  = idx >> 2;
        const int c8 = (idx & 3) << 3;
        const int qi = q_base + wid * 16 + r;
        uint4 v = {0u, 0u, 0u, 0u};
        if (qi < S) v = *reinterpret_cast<const uint4*>(Q_h + (std::size_t)qi * D_HEAD_PAD + c8);
        *reinterpret_cast<uint4*>(&s_P[wid][r][c8]) = v;
    }
    __syncwarp();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fq0, fq1;
    wmma::load_matrix_sync(fq0, &s_P[wid][0][0],  STRIDE32);
    wmma::load_matrix_sync(fq1, &s_P[wid][0][16], STRIDE32);
    __syncwarp();

    const int r_own    = lane >> 1;
    const int half_col = (lane & 1) << 4;
    #pragma unroll
    for (int c = 0; c < 16; ++c) s_O[wid][r_own][half_col + c] = 0.0f;
    float m_old = -1e30f;
    float l_old = 0.0f;

    const int kr_ld = tid >> 2;
    const int kc_ld = (tid & 3) << 3;

    for (int k_base = 0; k_base < S; k_base += BC) {
        const int kj = k_base + kr_ld;
        uint4 kv_k = {0u, 0u, 0u, 0u};
        uint4 kv_v = {0u, 0u, 0u, 0u};
        if (kj < S) {
            kv_k = *reinterpret_cast<const uint4*>(K_h + (std::size_t)kj * D_HEAD_PAD + kc_ld);
            kv_v = *reinterpret_cast<const uint4*>(V_h + (std::size_t)kj * D_HEAD_PAD + kc_ld);
        }
        *reinterpret_cast<uint4*>(&s_K[kr_ld][kc_ld]) = kv_k;
        *reinterpret_cast<uint4*>(&s_V[kr_ld][kc_ld]) = kv_v;
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs0, fs1;
        wmma::fill_fragment(fs0, 0.0f);
        wmma::fill_fragment(fs1, 0.0f);
        {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fk0_lo, fk0_hi, fk1_lo, fk1_hi;
            wmma::load_matrix_sync(fk0_lo, &s_K[0][0],   STRIDE32);
            wmma::load_matrix_sync(fk0_hi, &s_K[0][16],  STRIDE32);
            wmma::load_matrix_sync(fk1_lo, &s_K[16][0],  STRIDE32);
            wmma::load_matrix_sync(fk1_hi, &s_K[16][16], STRIDE32);
            wmma::mma_sync(fs0, fq0, fk0_lo, fs0);
            wmma::mma_sync(fs0, fq1, fk0_hi, fs0);
            wmma::mma_sync(fs1, fq0, fk1_lo, fs1);
            wmma::mma_sync(fs1, fq1, fk1_hi, fs1);
        }
        wmma::store_matrix_sync(&s_S[wid][0][0],  fs0, 32, wmma::mem_row_major);
        wmma::store_matrix_sync(&s_S[wid][0][16], fs1, 32, wmma::mem_row_major);
        __syncwarp();

        float loc_max = -1e30f;
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int gk = k_base + half_col + c;
            if (gk < S) loc_max = fmaxf(loc_max, s_S[wid][r_own][half_col + c]);
        }
        loc_max = fmaxf(loc_max, __shfl_xor_sync(0xffffffffu, loc_max, 1));
        const float m_new = fmaxf(m_old, loc_max);
        const float alpha = __expf(m_old - m_new);

        float loc_sum = 0.0f;
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            s_O[wid][r_own][half_col + c] *= alpha;
            const int gk = k_base + half_col + c;
            const float p = (gk < S) ? __expf(s_S[wid][r_own][half_col + c] - m_new) : 0.0f;
            loc_sum += p;
            s_P[wid][r_own][half_col + c] = __float2half_rn(p);
        }
        loc_sum += __shfl_xor_sync(0xffffffffu, loc_sum, 1);
        l_old = l_old * alpha + loc_sum;
        m_old = m_new;
        __syncwarp();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo0, fo1;
        wmma::load_matrix_sync(fo0, &s_O[wid][0][0],  32, wmma::mem_row_major);
        wmma::load_matrix_sync(fo1, &s_O[wid][0][16], 32, wmma::mem_row_major);
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp0, fp1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv0_lo, fv0_hi, fv1_lo, fv1_hi;
            wmma::load_matrix_sync(fp0,    &s_P[wid][0][0],  STRIDE32);
            wmma::load_matrix_sync(fp1,    &s_P[wid][0][16], STRIDE32);
            wmma::load_matrix_sync(fv0_lo, &s_V[0][0],       STRIDE32);
            wmma::load_matrix_sync(fv0_hi, &s_V[0][16],      STRIDE32);
            wmma::load_matrix_sync(fv1_lo, &s_V[16][0],      STRIDE32);
            wmma::load_matrix_sync(fv1_hi, &s_V[16][16],     STRIDE32);
            wmma::mma_sync(fo0, fp0, fv0_lo, fo0);
            wmma::mma_sync(fo0, fp1, fv1_lo, fo0);
            wmma::mma_sync(fo1, fp0, fv0_hi, fo1);
            wmma::mma_sync(fo1, fp1, fv1_hi, fo1);
        }
        wmma::store_matrix_sync(&s_O[wid][0][0],  fo0, 32, wmma::mem_row_major);
        wmma::store_matrix_sync(&s_O[wid][0][16], fo1, 32, wmma::mem_row_major);
        __syncthreads();
    }

    const int qi = q_base + wid * 16 + r_own;
    if (qi < S) {
        const float inv_l = (l_old > 0.0f) ? (1.0f / l_old) : 0.0f;
        __half* dst = attn_h + (std::size_t)(t0 + qi) * D_HID + h * D_HEAD;
        const int c_end = (half_col == 0) ? 16 : 8;
        for (int c = 0; c < c_end; ++c) {
            dst[half_col + c] = __float2half_rn(s_O[wid][r_own][half_col + c] * inv_l);
        }
    }
}

// 5. Fused Interior Residue Gather (stripping BOS/EOS) + 20-state 3Di & 20-state PSSM Softmax Heads
extern "C" __global__ void k_gather_and_heads20(
    const float* __restrict__ h_ln_f32,
    const float* __restrict__ p512_f32,
    const std::int32_t* __restrict__ tok_to_res,
    const float* __restrict__ h3_2_w,
    const float* __restrict__ h3_2_b,
    const float* __restrict__ hp_2_w,
    const float* __restrict__ hp_2_b,
    float* __restrict__ out_q3,
    float* __restrict__ out_qp,
    float* __restrict__ out_h_f32,
    __half* __restrict__ out_h_f16,
    int T,
    int want_f16
) {
    const int tok = (int)blockIdx.x;
    if (tok >= T) return;
    const int res_idx = tok_to_res[tok];
    if (res_idx < 0) return;

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* h_src = h_ln_f32 + (std::size_t)tok * D_HID;
    if (want_f16) {
        __half* h_dst16 = out_h_f16 + (std::size_t)res_idx * D_HID;
        for (int d = tid; d < D_HID; d += 128) h_dst16[d] = __float2half_rn(h_src[d]);
    } else {
        float* h_dst32 = out_h_f32 + (std::size_t)res_idx * D_HID;
        for (int d = tid; d < D_HID; d += 128) h_dst32[d] = h_src[d];
    }

    if (wid < 2) {
        const float* p_src = p512_f32 + (std::size_t)tok * (2 * D_PROJ) + (wid * D_PROJ);
        const float* w20   = (wid == 0) ? h3_2_w : hp_2_w;
        const float* b20   = (wid == 0) ? h3_2_b : hp_2_b;
        float* dst20       = ((wid == 0) ? out_q3 : out_qp) + (std::size_t)res_idx * D_OUT20;

        __shared__ float s_p[2][D_PROJ];
        for (int d = lane; d < D_PROJ; d += 32) s_p[wid][d] = p_src[d];
        __syncwarp();

        float logit = -1e30f;
        if (lane < D_OUT20) {
            const float* wc = w20 + (std::size_t)lane * D_PROJ;
            float acc = b20[lane];
            #pragma unroll 8
            for (int d = 0; d < D_PROJ; ++d) acc += s_p[wid][d] * wc[d];
            logit = acc;
        }
        float mx = logit;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, mask));

        const float e = (lane < D_OUT20) ? expf(logit - mx) : 0.0f;
        float esum = e;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) esum += __shfl_xor_sync(0xffffffffu, esum, mask);

        if (lane < D_OUT20) {
            dst20[lane] = e / fmaxf(esum, 1e-20f);
        }
    }
}
