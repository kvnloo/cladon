// =================================================================================================
// Precompiled Multi-Arch (sm_80..sm_120) CUDA Kernels for CLADON Unified Scale-Free MSA Engine
// - Exact FP32 32x32 Register-Tiled Variable-Size Batched GEMM (480-d embeddings, 20-d 3Di & PSSM)
// - Batched Template Column Feature Pooling (Z_tpl, Q3_n/f, QP_tpl, Q_seq_n/f)
// - Parallel Occupancy-Weighted Jacobi-Sinkhorn EBA + 3-mer Gumbel EVT + Multi-Channel + KA Beta
// - 64-Row Strip-Checkpointed Q31.32 (2^-32 nat int64 + FP32 SFU) Anti-Diagonal Wavefront
//   Forward-Backward Bi-Affine Pair-HMM & Two-Stage Template-HMM
// Zero PyTorch / Zero cuBLAS / Zero libcudart — loaded via dlopen("libcuda.so.1") CUDA Driver API.
// =================================================================================================
#include <cstdint>
#include <cmath>

static constexpr std::int64_t Q_NEG_INF = -(1LL << 60);
static constexpr float Q_TO_F32 = 2.3283064365386962890625e-10f; // 2^-32 (exact IEEE binary32)
static constexpr float F32_TO_Q = 4294967296.0f;                 // 2^+32 (exact IEEE binary32)

__device__ __forceinline__ std::int64_t q_from_f32(float x) {
    if (!(x > -1e8f)) return Q_NEG_INF;
    if (!(x < 1e8f)) x = 1e8f;
    return static_cast<std::int64_t>(llroundf(x * F32_TO_Q));
}

__device__ __forceinline__ std::int64_t q_from_f64(double x) {
    if (!(x > -1e8)) return Q_NEG_INF;
    if (!(x < 1e8)) x = 1e8;
    return static_cast<std::int64_t>(llround(x * 4294967296.0));
}

__device__ __forceinline__ std::int64_t q_lse2(std::int64_t a, std::int64_t b) {
    const std::int64_t m = (a >= b) ? a : b;
    const std::int64_t u = (a >= b) ? b : a;
    if (m <= (Q_NEG_INF >> 1)) return Q_NEG_INF;
    const std::int64_t dq = u - m;
    if (dq <= -(22LL << 32)) return m; // exp(-22) = 2.78e-10 < 1 ULP of Q31.32
    const float diff = static_cast<float>(dq) * Q_TO_F32;
    const float inc  = log1pf(__expf(diff));
    return m + static_cast<std::int64_t>(llroundf(inc * F32_TO_Q));
}

__device__ __forceinline__ std::int64_t q_lse3(std::int64_t a, std::int64_t b, std::int64_t c) {
    return q_lse2(q_lse2(a, b), c);
}

__device__ __forceinline__ std::int64_t q_lse4(std::int64_t a, std::int64_t b, std::int64_t c, std::int64_t d) {
    return q_lse2(q_lse2(a, b), q_lse2(c, d));
}

__device__ __forceinline__ std::int64_t q_lse5(std::int64_t a, std::int64_t b, std::int64_t c, std::int64_t d, std::int64_t e) {
    return q_lse2(q_lse4(a, b, c, d), e);
}

// Per-job metadata for batched Pair-HMM (solve_core)
struct GpuPairJob {
    int Lu, Lv;
    int off_u, off_v;       // residue offset inside packed core arrays [0..R_core)
    int emb_u, emb_v;       // residue offset inside bs_emb [0..R_core)
    std::int64_t mat_off;   // element offset into d_C / d_Sn / d_Sf [Lu * Lv]
    std::int64_t work1d_off;// float offset into d_work1d [12 * max(Lu, Lv)]
    std::int64_t ck_off;    // int64 offset into d_ck [2 * n_strips * (4 * Lv + 2)]
    std::int64_t f_off;     // int64 offset into d_ftile [64 * Lv]
    std::int64_t p_off;     // float offset into d_pstrip [64 * Lv]
    int row_meta_off;       // row offset into d_row_off / d_row_len / d_alone_x [Lu]
    int col_meta_off;       // col offset into d_csum0 / d_csum1 / d_alone_y [Lv]
};

// Per-job metadata for batched Template-HMM (place_onto_template)
struct GpuTplJob {
    int M, L;
    int qry_res_off;        // residue offset into packed query batch arrays
    std::int64_t z_tpl_off; // float offset into d_Z_tpl [M * D_emb]
    std::int64_t qseq_off;  // float offset into d_Q_seq [2 * M * A_dim]
    std::int64_t q3_off;    // float offset into d_Q3_tpl [2 * M * 20]
    std::int64_t qp_off;    // float offset into d_QP_tpl [M * 20]
    std::int64_t occ_off;   // double offset into d_occ [M]
    std::int64_t ts_off;    // double offset into d_ts [6 * (M + 1)] (mm, md, dm, dd, i1, i2)
    std::int64_t mat_off;   // element offset into d_C / d_Sn / d_Sf [M * L]
    std::int64_t work1d_off;// float offset into d_work1d [12 * max(M, L)]
    std::int64_t ck_off;    // int64 offset into d_ck [2 * n_strips * 4 * (L + 1)]
    std::int64_t f_off;     // int64 offset into d_ftile [64 * (L + 1)]
    std::int64_t p_off;     // float offset into d_pstrip [64 * L]
    int row_meta_off;       // row offset into d_row_off / d_row_len [M]
    int col_meta_off;       // col offset into d_cm0 / d_cm1 [L]
};

// 1. Batched Variable-Size 32x32 Shared-Memory Register-Tiled FP32 GEMM: C_b [M1 x M2] = A_b [M1 x D] * B_b [M2 x D]^T
// gridDim = (ceil(max_M2 / 32), ceil(max_M1 / 32), B_jobs), blockDim = 256 (16 x 16 threads, 2x2 outputs/thread).
extern "C" __global__ void k_batched_gemm_nt_f32(
    const float* A_all,
    const float* B_all,
    float* C_all,
    const GpuPairJob* pair_jobs,
    const GpuTplJob* tpl_jobs,
    int D,
    int is_tpl
) {
    const int b = (int)blockIdx.z;
    int M1 = 0, M2 = 0;
    const float* A = nullptr;
    const float* B = nullptr;
    float* C = nullptr;
    if (!is_tpl) {
        const GpuPairJob jb = pair_jobs[b];
        M1 = jb.Lu; M2 = jb.Lv;
        if (M1 < 6 || M2 < 6) return;
        A = A_all + (std::size_t)jb.emb_u * D;
        B = B_all + (std::size_t)jb.emb_v * D;
        C = C_all + jb.mat_off;
    } else {
        const GpuTplJob jb = tpl_jobs[b];
        M1 = jb.M; M2 = jb.L;
        if (M1 < 6 || M2 < 6) return;
        A = A_all + jb.z_tpl_off;
        B = B_all + (std::size_t)jb.qry_res_off * D;
        C = C_all + jb.mat_off;
    }

    const int bn = (int)blockIdx.x * 32;
    const int bm = (int)blockIdx.y * 32;
    if (bm >= M1 || bn >= M2) return;

    __shared__ alignas(16) float sA[32][33];
    __shared__ alignas(16) float sB[32][33];

    const int tid = (int)threadIdx.x; // 0..255
    const int ty  = tid >> 4;         // 0..15
    const int tx  = tid & 15;         // 0..15

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

    // 256 threads load 32 x 32 = 1024 floats (4 loads/thread: rows tid>>3 in 0..31, cols (tid&7)*4)
    const int ld_r = tid >> 3;        // 0..31
    const int ld_c = (tid & 7) << 2;  // 0..28 step 4

    for (int k0 = 0; k0 < D; k0 += 32) {
        const int ga = bm + ld_r;
        const int gb = bn + ld_r;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int kd = k0 + ld_c + u;
            sA[ld_r][ld_c + u] = (ga < M1 && kd < D) ? A[(std::size_t)ga * D + kd] : 0.0f;
            sB[ld_r][ld_c + u] = (gb < M2 && kd < D) ? B[(std::size_t)gb * D + kd] : 0.0f;
        }
        __syncthreads();

        const int kl = ((k0 + 32) <= D) ? 32 : (D - k0);
        #pragma unroll 8
        for (int k = 0; k < kl; ++k) {
            const float a0 = sA[ty][k],      a1 = sA[ty + 16][k];
            const float b0 = sB[tx][k],      b1 = sB[tx + 16][k];
            acc00 += a0 * b0; acc01 += a0 * b1;
            acc10 += a1 * b0; acc11 += a1 * b1;
        }
        __syncthreads();
    }

    if (bm + ty < M1) {
        if (bn + tx < M2)      C[(std::size_t)(bm + ty) * M2 + (bn + tx)]      = acc00;
        if (bn + tx + 16 < M2) C[(std::size_t)(bm + ty) * M2 + (bn + tx + 16)] = acc01;
    }
    if (bm + ty + 16 < M1) {
        if (bn + tx < M2)      C[(std::size_t)(bm + ty + 16) * M2 + (bn + tx)]      = acc10;
        if (bn + tx + 16 < M2) C[(std::size_t)(bm + ty + 16) * M2 + (bn + tx + 16)] = acc11;
    }
}

// 2. Batched Template Column Feature Pooling: builds Z_tpl [M, D_emb], Q_seq_n/f [M, A_dim], Q3_n/f [M, 20], QP_tpl [M, 20], occ [M]
// gridDim = (M, B_qry, 1), blockDim = 128 (1 block per (column m, query b) — coalesced 128-lane vector pooling across D_emb = 480!).
extern "C" __global__ void k_tpl_pool_columns(
    const GpuTplJob* tpl_jobs,
    const double* v_all,          // [B_qry * K]
    const int* who_off,           // [M + 1]
    const int* who_k,             // [nnz_who]
    const std::int64_t* who_gr,   // [nnz_who] global residue index in aa_flat / d3 / dp
    const int* who_eloc,          // [nnz_who] local residue index in bs_emb [0..R_core)
    const std::uint8_t* aa_flat,
    const float* bs_emb,          // [R_core * D_emb]
    const float* d3_near,         // [tot_res * 20] or null
    const float* d3_far,          // [tot_res * 20] or null
    const float* dp_scaled,       // [tot_res * 20] or null
    const float* M_seq0,          // [A_dim * A_dim]
    const float* M_seq1,          // [A_dim * A_dim]
    float* Z_tpl_all,
    float* Q_seq_all,
    float* Q3_all,
    float* QP_all,
    double* occ_all,
    int K,
    int M,
    int A_dim,
    int D_emb,
    float w_seq,
    int has_emb,
    int has_3di,
    int has_pssm
) {
    const int m = (int)blockIdx.x;
    const int b = (int)blockIdx.y;
    if (m >= M) return;

    const GpuTplJob jb = tpl_jobs[b];
    const double* v = v_all + (std::size_t)b * K;
    const int tid = (int)threadIdx.x; // 0..127
    const int w0 = who_off[m], w1 = who_off[m + 1];

    __shared__ alignas(16) float s_freq[32];
    __shared__ alignas(16) double s_nrm_warp[4];
    __shared__ double s_inv_nrm;

    if (tid < 32) s_freq[tid] = 0.0f;
    __syncthreads();

    double om = 0.0;
    for (int idx = w0; idx < w1; ++idx) om += v[who_k[idx]];
    if (tid == 0) {
        occ_all[jb.occ_off + m] = om;
    }
    const float inv_o = (float)(1.0 / ((om > 1e-20) ? om : 1e-20));

    // 1. Sequence expected log-odds (threads 0 .. A_dim-1)
    if (tid == 0) {
        for (int idx = w0; idx < w1; ++idx) {
            const std::uint8_t ch = aa_flat[who_gr[idx]];
            if (ch < A_dim) s_freq[ch] += (float)v[who_k[idx]];
        }
        for (int a = 0; a < A_dim; ++a) s_freq[a] *= inv_o;
    }
    __syncthreads();

    if (tid < A_dim) {
        float sn = 0.0f, sf = 0.0f;
        for (int a = 0; a < A_dim; ++a) {
            sn += s_freq[a] * M_seq0[a * A_dim + tid];
            sf += s_freq[a] * M_seq1[a * A_dim + tid];
        }
        float* qsn = Q_seq_all + jb.qseq_off + (std::size_t)m * A_dim;
        float* qsf = Q_seq_all + jb.qseq_off + (std::size_t)(M + m) * A_dim;
        qsn[tid] = (om > 0.0) ? (w_seq * logf(fmaxf(sn, 1e-6f))) : 0.0f;
        qsf[tid] = (om > 0.0) ? (w_seq * logf(fmaxf(sf, 1e-6f))) : 0.0f;
    }

    // 2. 3Di & PSSM 20-dim pooling (threads 0..19)
    if (has_3di && tid < 20) {
        float acc_n = 0.0f, acc_f = 0.0f;
        for (int idx = w0; idx < w1; ++idx) {
            const float vk = (float)v[who_k[idx]];
            const std::int64_t gr = who_gr[idx];
            acc_n += vk * d3_near[(std::size_t)gr * 20 + tid];
            acc_f += vk * d3_far[(std::size_t)gr * 20 + tid];
        }
        Q3_all[jb.q3_off + (std::size_t)m * 20 + tid]       = acc_n * inv_o;
        Q3_all[jb.q3_off + (std::size_t)(M + m) * 20 + tid] = acc_f * inv_o;
    }
    if (has_pssm && tid < 20) {
        float acc_p = 0.0f;
        for (int idx = w0; idx < w1; ++idx) {
            acc_p += (float)v[who_k[idx]] * dp_scaled[(std::size_t)who_gr[idx] * 20 + tid];
        }
        QP_all[jb.qp_off + (std::size_t)m * 20 + tid] = acc_p * inv_o;
    }

    // 3. D_emb (480-dim) pooling + exact double L2 normalization across all 128 threads
    if (has_emb && D_emb > 0) {
        float* zm = Z_tpl_all + jb.z_tpl_off + (std::size_t)m * D_emb;
        double loc_sq = 0.0;
        for (int d = tid; d < D_emb; d += 128) {
            float acc = 0.0f;
            for (int idx = w0; idx < w1; ++idx) {
                acc += (float)v[who_k[idx]] * bs_emb[(std::size_t)who_eloc[idx] * D_emb + d];
            }
            zm[d] = acc;
            loc_sq += (double)acc * (double)acc;
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            loc_sq += __shfl_xor_sync(0xffffffffu, loc_sq, mask);
        }
        if ((tid & 31) == 0) s_nrm_warp[tid >> 5] = loc_sq;
        __syncthreads();
        if (tid == 0) {
            const double nr = s_nrm_warp[0] + s_nrm_warp[1] + s_nrm_warp[2] + s_nrm_warp[3];
            s_inv_nrm = 1.0 / sqrt((nr > 1e-20) ? nr : 1e-20);
        }
        __syncthreads();
        const float h = (float)s_inv_nrm;
        for (int d = tid; d < D_emb; d += 128) zm[d] *= h;
    }
}

// Helper: cooperative block reduction of double across 256 threads
__device__ __forceinline__ double block_sum_f64_256(double val, double* s_warp8) {
    const int tid = (int)threadIdx.x;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) val += __shfl_xor_sync(0xffffffffu, val, mask);
    if ((tid & 31) == 0) s_warp8[tid >> 5] = val;
    __syncthreads();
    double tot = 0.0;
    if (tid < 8) tot = s_warp8[tid];
    #pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, mask);
    if (tid == 0) s_warp8[0] = tot;
    __syncthreads();
    const double res = s_warp8[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ double block_max_f64_256(double val, double* s_warp8) {
    const int tid = (int)threadIdx.x;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) val = fmax(val, __shfl_xor_sync(0xffffffffu, val, mask));
    if ((tid & 31) == 0) s_warp8[tid >> 5] = val;
    __syncthreads();
    double mx = -1e300;
    if (tid < 8) mx = s_warp8[tid];
    #pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) mx = fmax(mx, __shfl_xor_sync(0xffffffffu, mx, mask));
    if (tid == 0) s_warp8[0] = mx;
    __syncthreads();
    const double res = s_warp8[0];
    __syncthreads();
    return res;
}

// Cooperative Karlin-Altschul solve_ka_beta_from_sample across 256 threads (0 sample buffer needed!)
__device__ float device_solve_ka_beta(
    const float* S_mat, int M1, int M2, int ka_div, double* s_warp8, bool em_mode = false
) {
    const int tid = (int)threadIdx.x;
    const int st1 = (M1 / ka_div > 1) ? (M1 / ka_div) : 1;
    const int st2 = (M2 / ka_div > 1) ? (M2 / ka_div) : 1;
    const int n1 = (M1 + st1 - 1) / st1;
    const int n2 = (M2 + st2 - 1) / st2;
    const int tot_grid = n1 * n2;
    const int mn_m = (M1 < M2) ? M1 : M2;
    const double band_thr = fmax(0.08, 4.0 / (double)(mn_m > 0 ? mn_m : 1));
    const double inv_m1 = 1.0 / (double)M1, inv_m2 = 1.0 / (double)M2;
    auto skip_diag = [&](int i, int j) -> bool {
        const double d = fabs((double)i * inv_m1 - (double)j * inv_m2);
        if (em_mode) return (M1 > 20 && M2 > 20 && d < 0.08);
        return d <= band_thr;
    };

    double loc_cnt = 0.0;
    double loc_mx  = -1e300;
    for (int idx = tid; idx < tot_grid; idx += 256) {
        const int i = (idx / n2) * st1;
        const int j = (idx % n2) * st2;
        if (skip_diag(i, j)) continue;
        const double v = (double)S_mat[(std::size_t)i * M2 + j];
        loc_cnt += 1.0;
        if (v > loc_mx) loc_mx = v;
    }
    const double n_samp = block_sum_f64_256(loc_cnt, s_warp8);
    if (n_samp < 4.0) return 1.0f;
    const double mx = block_max_f64_256(loc_mx, s_warp8);

    auto eval_cgf = [&](double b_val) -> double {
        const double shift = b_val * mx;
        double loc_s = 0.0;
        for (int idx = tid; idx < tot_grid; idx += 256) {
            const int i = (idx / n2) * st1;
            const int j = (idx % n2) * st2;
            if (skip_diag(i, j)) continue;
            const double v = (double)S_mat[(std::size_t)i * M2 + j];
            loc_s += exp(b_val * v - shift);
        }
        const double s0 = block_sum_f64_256(loc_s, s_warp8);
        return log(s0 / n_samp) + shift;
    };

    if (eval_cgf(0.15) >= 0.0) return 0.15f;
    if (eval_cgf(4.50) <= 0.0) return 4.50f;
    double lo = 0.15, hi = 4.50;
    for (int it = 0; it < 36; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (eval_cgf(mid) < 0.0) lo = mid;
        else                     hi = mid;
    }
    return (float)(0.5 * (lo + hi));
}

// 3. Parallel Occupancy-Weighted Jacobi-Sinkhorn EBA + 3-mer EVT + Multi-Channel Score + KA Beta
// gridDim = (B_jobs, 1, 1), blockDim = 256
extern "C" __global__ void k_sinkhorn_channels_ka(
    const GpuPairJob* pair_jobs,
    const GpuTplJob* tpl_jobs,
    float* C_all,
    float* Sn_all,
    float* Sf_all,
    float* work1d_all,
    float* out_betas2,          // [B_jobs * 2]: beta0, beta1
    // Pair inputs (when is_tpl == 0):
    const std::uint8_t* aa_core,
    const float* q3_core,
    const float* d3n_core,
    const float* d3f_core,
    const float* qp_core,
    const float* dp_core,
    const float* logM0,
    const float* logM1,
    // Template inputs (when is_tpl == 1):
    const double* occ_all,
    const float* Q_seq_all,
    const float* Q3_tpl_all,
    const float* QP_tpl_all,
    const std::uint8_t* aa_qry,
    const float* q3_qry,
    const float* qp_qry,
    // Scalars:
    int A_dim,
    float w_seq,
    float w_3di,
    float w_emb,
    float w_pssm,
    int has_emb,
    int has_3di,
    int has_pssm,
    int is_tpl
) {
    __shared__ alignas(16) double s_warp8[8];
    __shared__ float s_we_f;

    const int b   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;

    int M1 = 0, M2 = 0;
    float* C  = nullptr;
    float* Sn = nullptr;
    float* Sf = nullptr;
    float* w1d = nullptr;
    const double* wa = nullptr;

    const bool use_tpl = (is_tpl == 1);
    if (!use_tpl) {
        const GpuPairJob jb = pair_jobs[b];
        M1 = jb.Lu; M2 = jb.Lv;
        C   = C_all  + jb.mat_off;
        Sn  = Sn_all + jb.mat_off;
        Sf  = Sf_all + jb.mat_off;
        w1d = work1d_all + jb.work1d_off;
    } else {
        const GpuTplJob jb = tpl_jobs[b];
        M1 = jb.M; M2 = jb.L;
        C   = C_all  + jb.mat_off;
        Sn  = Sn_all + jb.mat_off;
        Sf  = Sf_all + jb.mat_off;
        w1d = work1d_all + jb.work1d_off;
        wa  = occ_all + jb.occ_off;
    }
    if (M1 <= 0 || M2 <= 0) {
        if (tid == 0) { out_betas2[2 * b] = 1.0f; out_betas2[2 * b + 1] = 1.0f; }
        return;
    }

    const int Lmax = (M1 > M2) ? M1 : M2;
    float* rmu   = w1d;
    float* rinv  = w1d + Lmax;
    float* cmu   = w1d + 2 * Lmax;
    float* cinv  = w1d + 3 * Lmax;
    float* rmaxv = w1d + 4 * Lmax;
    float* cmaxv = w1d + 5 * Lmax;
    float* alpha = w1d + 6 * Lmax;
    float* beta  = w1d + 7 * Lmax;
    float* cmx_d = w1d + 8 * Lmax;

    const bool ident_bg = (M1 >= 6 && M2 >= 6);
    const bool use_emb  = (has_emb != 0) && ident_bg;

    if (use_emb) {
        // Total row weight W1
        double loc_w1 = 0.0;
        for (int i = tid; i < M1; i += 256) loc_w1 += wa ? fmax(wa[i], 1e-6) : 1.0;
        const double W1 = fmax(1e-12, block_sum_f64_256(loc_w1, s_warp8));
        const double W2 = (double)M2;

        // Pass 1a: row mean & std
        for (int i = tid; i < M1; i += 256) {
            const float* row = C + (std::size_t)i * M2;
            double rs = 0.0, r2 = 0.0;
            for (int j = 0; j < M2; ++j) { const double v = row[j]; rs += v; r2 += v * v; }
            const double m = rs / W2;
            rmu[i]  = (float)m;
            rinv[i] = (float)(1.0 / sqrt(fmax(1e-6, r2 / W2 - m * m)));
        }
        // Pass 1b: weighted col mean & std
        for (int j = tid; j < M2; j += 256) {
            double cs = 0.0, c2 = 0.0;
            for (int i = 0; i < M1; ++i) {
                const double wi = wa ? fmax(wa[i], 1e-6) : 1.0;
                const double v  = C[(std::size_t)i * M2 + j];
                cs += wi * v; c2 += wi * v * v;
            }
            const double m = cs / W1;
            cmu[j]  = (float)m;
            cinv[j] = (float)(1.0 / sqrt(fmax(1e-6, c2 / W1 - m * m)));
        }
        __syncthreads();

        const std::size_t tot_cells = (std::size_t)M1 * M2;
        for (std::size_t idx = tid; idx < tot_cells; idx += 256) {
            const int i = (int)(idx / M2), j = (int)(idx % M2);
            const float c = C[idx];
            C[idx] = 0.5f * ((c - rmu[i]) * rinv[i] + (c - cmu[j]) * cinv[j]);
        }
        __syncthreads();

        // 1-step Symmetric Jacobi-Sinkhorn (weighted when wa != nullptr)
        const double M_eff = fmax(1.0, fmax(W1, W2));
        const float log_mmax   = (float)log(M_eff);
        const double row_slack = fmax(0.0, W1 - W2);
        const double col_slack = fmax(0.0, W2 - W1);
        const float log_rslack = (row_slack > 1e-9) ? (float)log(row_slack) : -1e30f;
        const float log_cslack = (col_slack > 1e-9) ? (float)log(col_slack) : -1e30f;

        for (int i = tid; i < M1; i += 256) {
            const float* row = C + (std::size_t)i * M2;
            float rmx = (row_slack > 1e-9) ? log_rslack : -1e30f;
            for (int j = 0; j < M2; ++j) if (row[j] > rmx) rmx = row[j];
            rmaxv[i] = rmx;
            double racc = (row_slack > 1e-9) ? exp((double)log_rslack - (double)rmx) : 0.0;
            for (int j = 0; j < M2; ++j) racc += exp((double)row[j] - (double)rmx);
            alpha[i] = 0.5f * (rmx + (float)log(fmax(racc, 1e-30)) - log_mmax);
        }
        for (int j = tid; j < M2; j += 256) {
            float cmx = (col_slack > 1e-9) ? log_cslack : -1e30f;
            for (int i = 0; i < M1; ++i) {
                const float v = C[(std::size_t)i * M2 + j];
                if (v > cmx) cmx = v;
            }
            cmaxv[j] = cmx;
            double cacc = (col_slack > 1e-9) ? exp((double)log_cslack - (double)cmx) : 0.0;
            for (int i = 0; i < M1; ++i) {
                const double wi = wa ? fmax(wa[i], 1e-6) : 1.0;
                cacc += wi * exp((double)C[(std::size_t)i * M2 + j] - (double)cmx);
            }
            beta[j] = 0.5f * (cmx + (float)log(fmax(cacc, 1e-30)) - log_mmax);
        }
        __syncthreads();

        for (std::size_t idx = tid; idx < tot_cells; idx += 256) {
            const int i = (int)(idx / M2), j = (int)(idx % M2);
            C[idx] -= (alpha[i] + beta[j]);
        }
        __syncthreads();

        // Pass 2: occupancy-weighted EBA standardize (exact match to cladon_msa_core.hpp:557!)
        for (int i = tid; i < M1; i += 256) {
            const float* row = C + (std::size_t)i * M2;
            double rs = 0.0, r2 = 0.0;
            for (int j = 0; j < M2; ++j) { const double v = row[j]; rs += v; r2 += v * v; }
            const double m = rs / W2;
            rmu[i]  = (float)m;
            rinv[i] = (float)(1.0 / sqrt(fmax(1e-6, r2 / W2 - m * m)));
        }
        for (int j = tid; j < M2; j += 256) {
            double cs = 0.0, c2 = 0.0;
            for (int i = 0; i < M1; ++i) {
                const double wi = wa ? fmax(wa[i], 1e-6) : 1.0;
                const double v  = C[(std::size_t)i * M2 + j];
                cs += wi * v; c2 += wi * v * v;
            }
            const double m = cs / W1;
            cmu[j]  = (float)m;
            cinv[j] = (float)(1.0 / sqrt(fmax(1e-6, c2 / W1 - m * m)));
        }
        __syncthreads();

        for (std::size_t idx = tid; idx < tot_cells; idx += 256) {
            const int i = (int)(idx / M2), j = (int)(idx % M2);
            const float c = C[idx];
            C[idx] = 0.5f * ((c - rmu[i]) * rinv[i] + (c - cmu[j]) * cinv[j]);
        }
        __syncthreads();

        // 3-mer diagonal Gumbel exceedance weight w_evt
        const bool use_d3 = (M1 >= 3 && M2 >= 3);
        const int d1 = use_d3 ? (M1 - 2) : M1;
        const int d2 = use_d3 ? (M2 - 2) : M2;
        const float tau_r = sqrtf(2.0f * logf((float)(d2 > 2 ? d2 : 2)));
        const float tau_c = sqrtf(2.0f * logf((float)(d1 > 2 ? d1 : 2)));
        static constexpr float INV_RT3 = 0.5773502691896258f;

        double loc_er = 0.0;
        for (int i = tid; i < d1; i += 256) {
            float rmx = -1e30f;
            if (use_d3) {
                const float* r0 = C + (std::size_t)i * M2;
                const float* r1 = C + (std::size_t)(i + 1) * M2;
                const float* r2 = C + (std::size_t)(i + 2) * M2;
                for (int j = 0; j < d2; ++j) {
                    const float v = (r0[j] + r1[j + 1] + r2[j + 2]) * INV_RT3;
                    if (v > rmx) rmx = v;
                }
            } else {
                const float* r0 = C + (std::size_t)i * M2;
                for (int j = 0; j < d2; ++j) if (r0[j] > rmx) rmx = r0[j];
            }
            if (rmx > tau_r) loc_er += (double)(rmx - tau_r);
        }
        const double sum_er = block_sum_f64_256(loc_er, s_warp8);

        double loc_ec = 0.0;
        for (int j = tid; j < d2; j += 256) {
            float cmx = -1e30f;
            if (use_d3) {
                for (int i = 0; i < d1; ++i) {
                    const float v = (C[(std::size_t)i * M2 + j] + C[(std::size_t)(i + 1) * M2 + j + 1] + C[(std::size_t)(i + 2) * M2 + j + 2]) * INV_RT3;
                    if (v > cmx) cmx = v;
                }
            } else {
                for (int i = 0; i < d1; ++i) {
                    const float v = C[(std::size_t)i * M2 + j];
                    if (v > cmx) cmx = v;
                }
            }
            cmx_d[j] = cmx;
            if (cmx > tau_c) loc_ec += (double)(cmx - tau_c);
        }
        const double sum_ec = block_sum_f64_256(loc_ec, s_warp8);
        if (tid == 0) {
            const float w_evt = (M1 >= 2 && M2 >= 2) ? (float)log1p(sum_er / (double)(d1 > 1 ? d1 : 1) + sum_ec / (double)(d2 > 1 ? d2 : 1)) : 1.0f;
            s_we_f = w_emb * w_evt;
        }
        __syncthreads();
    } else {
        if (tid == 0) s_we_f = 0.0f;
        __syncthreads();
    }

    const float we_f = s_we_f;
    const std::size_t tot_cells = (std::size_t)M1 * M2;

    if (!use_tpl) {
        const GpuPairJob jb = pair_jobs[b];
        const std::uint8_t* aau = aa_core + jb.off_u;
        const std::uint8_t* aav = aa_core + jb.off_v;
        const float* q3u  = has_3di  ? (q3_core  + (std::size_t)jb.off_u * 20) : nullptr;
        const float* d3nv = has_3di  ? (d3n_core + (std::size_t)jb.off_v * 20) : nullptr;
        const float* d3fv = has_3di  ? (d3f_core + (std::size_t)jb.off_v * 20) : nullptr;
        const float* qpu  = has_pssm ? (qp_core  + (std::size_t)jb.off_u * 20) : nullptr;
        const float* dpv  = has_pssm ? (dp_core  + (std::size_t)jb.off_v * 20) : nullptr;

        for (std::size_t idx = tid; idx < tot_cells; idx += 256) {
            const int i = (int)(idx / M2), j = (int)(idx % M2);
            float base_v = use_emb ? (we_f * (C[idx] - 0.5f)) : 0.0f;
            if (has_pssm) {
                float d = 0.0f;
                const float* p1 = qpu + (std::size_t)i * 20;
                const float* p2 = dpv + (std::size_t)j * 20;
                #pragma unroll
                for (int s = 0; s < 20; ++s) d += p1[s] * p2[s];
                base_v += w_pssm * logf(fmaxf(d, 1e-12f));
            }
            float vn = base_v, vf = base_v;
            if (w_seq > 0.0f) {
                const std::uint8_t au = aau[i], av = aav[j];
                if (au < A_dim && av < A_dim) {
                    vn += w_seq * logM0[(std::size_t)au * A_dim + av];
                    vf += w_seq * logM1[(std::size_t)au * A_dim + av];
                }
            }
            if (has_3di) {
                float dn = 0.0f, df = 0.0f;
                const float* q1 = q3u  + (std::size_t)i * 20;
                const float* n2 = d3nv + (std::size_t)j * 20;
                const float* f2 = d3fv + (std::size_t)j * 20;
                #pragma unroll
                for (int s = 0; s < 20; ++s) { dn += q1[s] * n2[s]; df += q1[s] * f2[s]; }
                vn += w_3di * logf(fmaxf(dn, 1e-12f));
                vf += w_3di * logf(fmaxf(df, 1e-12f));
            }
            Sn[idx] = vn;
            Sf[idx] = vf;
        }
    } else {
        const GpuTplJob jb = tpl_jobs[b];
        const std::uint8_t* aaq = aa_qry + jb.qry_res_off;
        const float* qsn  = Q_seq_all + jb.qseq_off;
        const float* qsf  = Q_seq_all + jb.qseq_off + (std::size_t)M1 * A_dim;
        const float* q3n  = has_3di  ? (Q3_tpl_all + jb.q3_off) : nullptr;
        const float* q3f  = has_3di  ? (Q3_tpl_all + jb.q3_off + (std::size_t)M1 * 20) : nullptr;
        const float* q3q  = has_3di  ? (q3_qry + (std::size_t)jb.qry_res_off * 20) : nullptr;
        const float* qpt  = has_pssm ? (QP_tpl_all + jb.qp_off) : nullptr;
        const float* qpq  = has_pssm ? (qp_qry + (std::size_t)jb.qry_res_off * 20) : nullptr;

        for (std::size_t idx = tid; idx < tot_cells; idx += 256) {
            const int m = (int)(idx / M2), j = (int)(idx % M2);
            float base_v = use_emb ? (we_f * (C[idx] - 0.5f)) : 0.0f;
            if (has_pssm) {
                float d = 0.0f;
                const float* p1 = qpt + (std::size_t)m * 20;
                const float* p2 = qpq + (std::size_t)j * 20;
                #pragma unroll
                for (int s = 0; s < 20; ++s) d += p1[s] * p2[s];
                base_v += w_pssm * logf(fmaxf(d, 1e-6f));
            }
            float vn = base_v, vf = base_v;
            if (w_seq > 0.0f) {
                const std::uint8_t ch = aaq[j];
                if (ch < A_dim) {
                    vn += qsn[(std::size_t)m * A_dim + ch];
                    vf += qsf[(std::size_t)m * A_dim + ch];
                }
            }
            if (has_3di) {
                float dn = 0.0f, df = 0.0f;
                const float* n1 = q3n + (std::size_t)m * 20;
                const float* f1 = q3f + (std::size_t)m * 20;
                const float* q2 = q3q + (std::size_t)j * 20;
                #pragma unroll
                for (int s = 0; s < 20; ++s) { dn += n1[s] * q2[s]; df += f1[s] * q2[s]; }
                vn += w_3di * logf(fmaxf(dn, 1e-6f));
                vf += w_3di * logf(fmaxf(df, 1e-6f));
            }
            Sn[idx] = vn;
            Sf[idx] = vf;
        }
    }
    __syncthreads();

    const bool em_mode = (is_tpl == 2);
    const bool need_ka = em_mode || (ident_bg && (has_emb || has_3di || has_pssm));
    float b0 = 1.0f, b1 = 1.0f;
    if (need_ka) {
        const int ka_div = (is_tpl != 0) ? 64 : 32;
        b0 = device_solve_ka_beta(Sn, M1, M2, ka_div, s_warp8, em_mode);
        b1 = device_solve_ka_beta(Sf, M1, M2, ka_div, s_warp8, em_mode);
    }
    if (tid == 0) {
        out_betas2[2 * b]     = b0;
        out_betas2[2 * b + 1] = b1;
    }
}

// 4a. Scale-Parallel Two-Sided Strip Checkpointing for Bi-Affine Pair-HMM
// gridDim = (2, B_jobs, 1), blockDim = 64 (sc = blockIdx.x in {0,1}, b = blockIdx.y).
// Sweep 1 (Forward): writes FwdCk[b, sc, s] (4*B + 1 int64s) and out_lz2[2*b + sc].
// Sweep 2 (Backward): writes BwdCk[b, sc, s] (3*B int64s) — 0 Forward replay, 0 atomics!
extern "C" __global__ void k_pair_two_sided_ck(
    const GpuPairJob* jobs,
    const float* Sn_all,
    const float* Sf_all,
    const float* betas2,
    std::int64_t* ck_all,
    float* work1d_all,
    double* out_lz2,
    double o1_in, double o2_in, double m1_in, double m2_in
) {
    static constexpr int STEP = 64;
    __shared__ alignas(16) std::int64_t s_T[3][65];
    __shared__ alignas(16) std::int64_t s_M[2][65];
    __shared__ alignas(16) std::int64_t s_X1[2][65];
    __shared__ alignas(16) std::int64_t s_X2[2][65];

    const int sc = (int)blockIdx.x;
    const int b  = (int)blockIdx.y;
    const int r  = (int)threadIdx.x;
    const GpuPairJob jb = jobs[b];
    const int A = jb.Lu, B = jb.Lv;
    if (A <= 0 || B <= 0) return;

    const double o1 = (o1_in > 1e-300) ? o1_in : 1e-300;
    const double o2 = (o2_in > 1e-300) ? o2_in : 1e-300;
    const double m1 = fmin(fmax(m1_in, 1e-12), 1.0 - 1e-12);
    const double m2 = fmin(fmax(m2_in, 1e-12), 1.0 - 1e-12);
    const std::int64_t q_lo1 = q_from_f64(log(o1)), q_lo2 = q_from_f64(log(o2));
    const std::int64_t q_lm1 = q_from_f64(log(m1)), q_lm2 = q_from_f64(log(m2));
    const std::int64_t q_ls1 = q_from_f64(log(1.0 - m1)), q_ls2 = q_from_f64(log(1.0 - m2));
    const std::int64_t q_lgo = q_from_f64(log(fmax(0.05, 1.0 - 2.0 * (o1_in + o2_in))));

    const float beta = betas2[2 * b + sc];
    const float* S_mat = ((sc == 0) ? Sn_all : Sf_all) + jb.mat_off;

    const int n_strips = (A + STEP - 1) / STEP;
    const std::size_t ck_stride = (std::size_t)(7 * B + 2);
    std::int64_t* ck_sc = ck_all + jb.ck_off + (std::size_t)sc * n_strips * ck_stride;

    // Separate per-scale scratch inside work1d_all (each scale gets 8*(B+4) int64s = 16*(B+4) floats; host allocates 36*(Lmax+8) floats!)
    std::int64_t* bnd = reinterpret_cast<std::int64_t*>(work1d_all + jb.work1d_off) + (std::size_t)sc * 8 * (B + 4);
    std::int64_t* T_top  = bnd + 1;
    std::int64_t* X1_top = bnd + (B + 4);
    std::int64_t* X2_top = bnd + 2 * (B + 4);
    std::int64_t* FP_top = bnd + 3 * (B + 4);
    std::int64_t* BM_bot = bnd + 4 * (B + 4);
    std::int64_t* BX1_bot= bnd + 5 * (B + 4);
    std::int64_t* BX2_bot= bnd + 6 * (B + 4);

    auto t_col_m1 = [&](int row_i) -> std::int64_t {
        if (row_i <= 0) return 0LL;
        return q_lse2(q_ls1 + q_lo1 + (std::int64_t)(row_i - 1) * q_lm1,
                      q_ls2 + q_lo2 + (std::int64_t)(row_i - 1) * q_lm2);
    };

    // Sweep 1: Forward checkpoints
    if (r == 0) T_top[-1] = 0LL;
    for (int j = r; j < B; j += 64) {
        T_top[j]  = q_lse2(q_ls1 + q_lo1 + (std::int64_t)j * q_lm1,
                           q_ls2 + q_lo2 + (std::int64_t)j * q_lm2);
        X1_top[j] = Q_NEG_INF;
        X2_top[j] = Q_NEG_INF;
        FP_top[j] = Q_NEG_INF;
    }
    __syncthreads();

    for (int s = 0; s < n_strips; ++s) {
        const int i0 = s * STEP;
        const int bh = ((i0 + STEP) <= A) ? STEP : (A - i0);
        std::int64_t* ckp = ck_sc + (std::size_t)s * ck_stride;
        if (r == 0) ckp[0] = T_top[-1];
        for (int j = r; j < B; j += 64) {
            ckp[1 + j]         = T_top[j];
            ckp[1 + B + j]     = X1_top[j];
            ckp[1 + 2 * B + j] = X2_top[j];
            ckp[1 + 3 * B + j] = FP_top[j];
        }
        __syncthreads();

        std::int64_t y1_reg = Q_NEG_INF, y2_reg = Q_NEG_INF, m_prev_reg = Q_NEG_INF;
        const int i = i0 + r;
        const int n_steps = B + bh - 1;
        for (int d = 0; d < n_steps; ++d) {
            const int j = d - r;
            const int d0 = d % 3, dm2 = (d + 1) % 3;
            const int c0_2 = d & 1, cm1_2 = c0_2 ^ 1;
            if (r < bh && j >= 0 && j < B) {
                const std::int64_t t_diag = (j == 0) ? t_col_m1(i) : ((r == 0) ? ckp[1 + (j - 1)] : s_T[dm2][r - 1]);
                const std::int64_t m_cur  = q_from_f32(beta * S_mat[(std::size_t)i * B + j]) + t_diag;
                const std::int64_t q_up   = (r == 0) ? ((i0 > 0) ? ckp[1 + 3 * B + j] : Q_NEG_INF) : s_M[cm1_2][r - 1];
                const std::int64_t x1_up  = (r == 0) ? ckp[1 + B + j] : s_X1[cm1_2][r - 1];
                const std::int64_t x2_up  = (r == 0) ? ckp[1 + 2 * B + j] : s_X2[cm1_2][r - 1];
                const std::int64_t x1_cur = q_lse2(q_lo1 + q_up, q_lm1 + x1_up);
                const std::int64_t x2_cur = q_lse2(q_lo2 + q_up, q_lm2 + x2_up);
                if (j > 0) {
                    y1_reg = q_lse2(q_lo1 + m_prev_reg, q_lm1 + y1_reg);
                    y2_reg = q_lse2(q_lo2 + m_prev_reg, q_lm2 + y2_reg);
                } else {
                    y1_reg = Q_NEG_INF; y2_reg = Q_NEG_INF;
                }
                const std::int64_t t_cur = q_lse5(q_lgo + m_cur, q_ls1 + x1_cur, q_ls1 + y1_reg, q_ls2 + x2_cur, q_ls2 + y2_reg);
                m_prev_reg = m_cur;
                s_T[d0][r] = t_cur; s_M[c0_2][r] = m_cur; s_X1[c0_2][r] = x1_cur; s_X2[c0_2][r] = x2_cur;
                if (r == bh - 1) { T_top[j] = t_cur; X1_top[j] = x1_cur; X2_top[j] = x2_cur; FP_top[j] = m_cur; }
                if (i == A - 1 && j == B - 1) {
                    out_lz2[2 * b + sc] = (double)q_lse5(m_cur, x1_cur, x2_cur, y1_reg, y2_reg) * (double)Q_TO_F32;
                }
            }
            __syncthreads();
        }
        if (r == 0) T_top[-1] = t_col_m1(i0 + bh);
        __syncthreads();
    }

    // Sweep 2: Backward checkpoints (0 Forward replay needed!)
    for (int j = r; j < B; j += 64) { BM_bot[j] = BX1_bot[j] = BX2_bot[j] = Q_NEG_INF; }
    __syncthreads();

    for (int s = n_strips - 1; s >= 0; --s) {
        const int i0 = s * STEP;
        const int bh = ((i0 + STEP) <= A) ? STEP : (A - i0);
        const int i  = i0 + r;
        std::int64_t* bck = ck_sc + (std::size_t)s * ck_stride + (1 + 4 * B);
        for (int j = r; j < B; j += 64) {
            bck[j]         = BM_bot[j];
            bck[B + j]     = BX1_bot[j];
            bck[2 * B + j] = BX2_bot[j];
        }
        __syncthreads();

        std::int64_t z1_reg = Q_NEG_INF, z2_reg = Q_NEG_INF;
        const int d_start = (bh - 1) + (B - 1);
        for (int d = d_start; d >= 0; --d) {
            const int j = d - r;
            const int d0 = d % 3, dp2 = (d + 2) % 3;
            const int c0_2 = d & 1, cp1_2 = c0_2 ^ 1;
            if (r < bh && j >= 0 && j < B) {
                std::int64_t u = Q_NEG_INF;
                if (i + 1 < A && j + 1 < B) {
                    const std::int64_t le_next = q_from_f32(beta * S_mat[(std::size_t)(i + 1) * B + (j + 1)]);
                    const std::int64_t bm_next = (r == bh - 1) ? BM_bot[j + 1] : s_T[dp2][r + 1];
                    u = le_next + bm_next;
                }
                std::int64_t bx1_dn = Q_NEG_INF, bx2_dn = Q_NEG_INF;
                if (i + 1 < A) {
                    bx1_dn = (r == bh - 1) ? BX1_bot[j] : s_X1[cp1_2][r + 1];
                    bx2_dn = (r == bh - 1) ? BX2_bot[j] : s_X2[cp1_2][r + 1];
                }
                const bool is_end = (i == A - 1 && j == B - 1);
                const std::int64_t v1  = is_end ? q_lse2(q_ls1 + u, 0LL) : (q_ls1 + u);
                const std::int64_t v2  = is_end ? q_lse2(q_ls2 + u, 0LL) : (q_ls2 + u);
                const std::int64_t nx1 = q_lse2(v1, q_lm1 + bx1_dn);
                const std::int64_t nx2 = q_lse2(v2, q_lm2 + bx2_dn);
                const std::int64_t bm  = q_lse4(q_lgo + u, q_lo1 + q_lse2(bx1_dn, z1_reg), q_lo2 + q_lse2(bx2_dn, z2_reg), is_end ? 0LL : Q_NEG_INF);
                z1_reg = q_lse2(v1, q_lm1 + z1_reg);
                z2_reg = q_lse2(v2, q_lm2 + z2_reg);
                s_T[d0][r] = bm; s_X1[c0_2][r] = nx1; s_X2[c0_2][r] = nx2;
                if (r == 0) { T_top[j] = bm; X1_top[j] = nx1; X2_top[j] = nx2; }
            }
            __syncthreads();
        }
        if (s > 0) {
            for (int j = r; j < B; j += 64) { BM_bot[j] = T_top[j]; BX1_bot[j] = X1_top[j]; BX2_bot[j] = X2_top[j]; }
            __syncthreads();
        }
    }
}

// 4b. All-Strips-Parallel Posterior Mixing & Sparse Compaction for Bi-Affine Pair-HMM
// gridDim = (max_n_strips, B_jobs, 1), blockDim = 64 — ALL strips (s, b) run in parallel across all SMs!
extern "C" __global__ void k_pair_strip_post(
    const GpuPairJob* jobs,
    const float* Sn_all,
    const float* Sf_all,
    const float* betas2,
    const std::int64_t* ck_all,
    const double* lz2_all,
    std::int64_t* ftile_all,  // [tot_mat] int64s (indexed by jb.mat_off + i * B + j)
    float* pstrip_all,        // aliased onto C_all [tot_mat] floats (0 extra VRAM!)
    float* csum2_all,         // [2 * tot_cols] floats
    float* pair_acc4_all,     // [4 * B_jobs] floats: mp0, mp1, es0, es1
    int* row_off_all,
    int* row_len_all,
    float* alone_x_all,
    int* d_nnz_cursor,
    int* d_pool_col,
    float* d_pool_val,
    int pool_cap,
    double o1_in, double o2_in, double m1_in, double m2_in
) {
    static constexpr int STEP = 64;
    __shared__ alignas(16) std::int64_t s_T[3][65];
    __shared__ alignas(16) std::int64_t s_M[2][65];
    __shared__ alignas(16) std::int64_t s_X1[2][65];
    __shared__ alignas(16) std::int64_t s_X2[2][65];
    __shared__ alignas(16) float s_red[64];

    const int s = (int)blockIdx.x;
    const int b = (int)blockIdx.y;
    const int r = (int)threadIdx.x;
    const GpuPairJob jb = jobs[b];
    const int A = jb.Lu, B = jb.Lv;
    const int n_strips = (A + STEP - 1) / STEP;
    if (A <= 0 || B <= 0 || s >= n_strips) return;

    const int i0 = s * STEP;
    const int bh = ((i0 + STEP) <= A) ? STEP : (A - i0);
    const int i  = i0 + r;

    const double o1 = (o1_in > 1e-300) ? o1_in : 1e-300;
    const double o2 = (o2_in > 1e-300) ? o2_in : 1e-300;
    const double m1 = fmin(fmax(m1_in, 1e-12), 1.0 - 1e-12);
    const double m2 = fmin(fmax(m2_in, 1e-12), 1.0 - 1e-12);
    const std::int64_t q_lo1 = q_from_f64(log(o1)), q_lo2 = q_from_f64(log(o2));
    const std::int64_t q_lm1 = q_from_f64(log(m1)), q_lm2 = q_from_f64(log(m2));
    const std::int64_t q_ls1 = q_from_f64(log(1.0 - m1)), q_ls2 = q_from_f64(log(1.0 - m2));
    const std::int64_t q_lgo = q_from_f64(log(fmax(0.05, 1.0 - 2.0 * (o1_in + o2_in))));

    const double lz0 = lz2_all[2 * b], lz1 = lz2_all[2 * b + 1];
    double diff = lz0 - lz1;
    if (diff > 16.0) diff = 16.0;
    if (diff < -16.0) diff = -16.0;
    const float w0 = (float)(1.0 / (1.0 + exp(-diff))), w1 = 1.0f - w0;

    const std::size_t ck_stride = (std::size_t)(7 * B + 2);
    std::int64_t* f_strip = ftile_all  + jb.mat_off + (std::size_t)i0 * B;
    float* p_strip        = pstrip_all + jb.mat_off + (std::size_t)i0 * B;
    float* cs0            = csum2_all  + (std::size_t)2 * jb.col_meta_off;
    float* cs1            = cs0 + B;

    auto t_col_m1 = [&](int row_i) -> std::int64_t {
        if (row_i <= 0) return 0LL;
        return q_lse2(q_ls1 + q_lo1 + (std::int64_t)(row_i - 1) * q_lm1,
                      q_ls2 + q_lo2 + (std::int64_t)(row_i - 1) * q_lm2);
    };

    float al_mix = 0.0f;
    float rmx_sc[2] = {0.0f, 0.0f};
    float exp_sc[2] = {0.0f, 0.0f};

    for (int sc = 0; sc < 2; ++sc) {
        const float beta   = betas2[2 * b + sc];
        const float* S_mat = ((sc == 0) ? Sn_all : Sf_all) + jb.mat_off;
        const std::int64_t* ckp = ck_all + jb.ck_off + ((std::size_t)sc * n_strips + s) * ck_stride;
        const std::int64_t* fck_T  = ckp + 1;
        const std::int64_t* fck_X1 = ckp + 1 + B;
        const std::int64_t* fck_X2 = ckp + 1 + 2 * B;
        const std::int64_t* fck_FP = ckp + 1 + 3 * B;
        const std::int64_t* bck_BM = ckp + 1 + 4 * B;
        const std::int64_t* bck_X1 = ckp + 1 + 5 * B;
        const std::int64_t* bck_X2 = ckp + 1 + 6 * B;

        // 1. Replay Forward across this single 64-row strip
        std::int64_t y1_reg = Q_NEG_INF, y2_reg = Q_NEG_INF, m_prev_reg = Q_NEG_INF;
        const int n_steps = B + bh - 1;
        for (int d = 0; d < n_steps; ++d) {
            const int j = d - r;
            const int d0 = d % 3, dm2 = (d + 1) % 3;
            const int c0_2 = d & 1, cm1_2 = c0_2 ^ 1;
            if (r < bh && j >= 0 && j < B) {
                const std::int64_t t_diag = (j == 0) ? t_col_m1(i) : ((r == 0) ? fck_T[j - 1] : s_T[dm2][r - 1]);
                const std::int64_t m_cur  = q_from_f32(beta * S_mat[(std::size_t)i * B + j]) + t_diag;
                f_strip[(std::size_t)r * B + j] = m_cur;
                const std::int64_t q_up   = (r == 0) ? ((i0 > 0) ? fck_FP[j] : Q_NEG_INF) : s_M[cm1_2][r - 1];
                const std::int64_t x1_up  = (r == 0) ? fck_X1[j] : s_X1[cm1_2][r - 1];
                const std::int64_t x2_up  = (r == 0) ? fck_X2[j] : s_X2[cm1_2][r - 1];
                const std::int64_t x1_cur = q_lse2(q_lo1 + q_up, q_lm1 + x1_up);
                const std::int64_t x2_cur = q_lse2(q_lo2 + q_up, q_lm2 + x2_up);
                if (j > 0) {
                    y1_reg = q_lse2(q_lo1 + m_prev_reg, q_lm1 + y1_reg);
                    y2_reg = q_lse2(q_lo2 + m_prev_reg, q_lm2 + y2_reg);
                } else {
                    y1_reg = Q_NEG_INF; y2_reg = Q_NEG_INF;
                }
                const std::int64_t t_cur = q_lse5(q_lgo + m_cur, q_ls1 + x1_cur, q_ls1 + y1_reg, q_ls2 + x2_cur, q_ls2 + y2_reg);
                m_prev_reg = m_cur;
                s_T[d0][r] = t_cur; s_M[c0_2][r] = m_cur; s_X1[c0_2][r] = x1_cur; s_X2[c0_2][r] = x2_cur;
            }
            __syncthreads();
        }

        // 2. Replay Backward across this single 64-row strip + fuse posterior mixing!
        const std::int64_t lzq = q_from_f64((sc == 0) ? lz0 : lz1);
        float* cs_b = (sc == 0) ? cs0 : cs1;
        std::int64_t z1_reg = Q_NEG_INF, z2_reg = Q_NEG_INF;
        double rsum_all = 0.0, rexp_s = 0.0;
        float rmx = 0.0f;
        int row_cnt = 0;

        const int d_start = (bh - 1) + (B - 1);
        for (int d = d_start; d >= 0; --d) {
            const int j = d - r;
            const int d0 = d % 3, dp2 = (d + 2) % 3;
            const int c0_2 = d & 1, cp1_2 = c0_2 ^ 1;
            if (r < bh && j >= 0 && j < B) {
                std::int64_t u = Q_NEG_INF;
                if (i + 1 < A && j + 1 < B) {
                    const std::int64_t le_next = q_from_f32(beta * S_mat[(std::size_t)(i + 1) * B + (j + 1)]);
                    const std::int64_t bm_next = (r == bh - 1) ? bck_BM[j + 1] : s_T[dp2][r + 1];
                    u = le_next + bm_next;
                }
                std::int64_t bx1_dn = Q_NEG_INF, bx2_dn = Q_NEG_INF;
                if (i + 1 < A) {
                    bx1_dn = (r == bh - 1) ? bck_X1[j] : s_X1[cp1_2][r + 1];
                    bx2_dn = (r == bh - 1) ? bck_X2[j] : s_X2[cp1_2][r + 1];
                }
                const bool is_end = (i == A - 1 && j == B - 1);
                const std::int64_t v1  = is_end ? q_lse2(q_ls1 + u, 0LL) : (q_ls1 + u);
                const std::int64_t v2  = is_end ? q_lse2(q_ls2 + u, 0LL) : (q_ls2 + u);
                const std::int64_t nx1 = q_lse2(v1, q_lm1 + bx1_dn);
                const std::int64_t nx2 = q_lse2(v2, q_lm2 + bx2_dn);
                const std::int64_t bm  = q_lse4(q_lgo + u, q_lo1 + q_lse2(bx1_dn, z1_reg), q_lo2 + q_lse2(bx2_dn, z2_reg), is_end ? 0LL : Q_NEG_INF);
                z1_reg = q_lse2(v1, q_lm1 + z1_reg);
                z2_reg = q_lse2(v2, q_lm2 + z2_reg);
                s_T[d0][r] = bm; s_X1[c0_2][r] = nx1; s_X2[c0_2][r] = nx2;

                const float lp = static_cast<float>(f_strip[(std::size_t)r * B + j] + bm - lzq) * Q_TO_F32;
                const float pv = (lp > -32.0f) ? fminf(fmaxf(__expf(lp), 0.0f), 1.0f) : 0.0f;
                if (pv > 0.0f) {
                    rsum_all += (double)pv;
                    atomicAdd(&cs_b[j], pv);
                }
                if (pv > 1e-5f) {
                    if (pv > rmx) rmx = pv;
                    rexp_s += (double)pv * (double)beta * (double)S_mat[(std::size_t)i * B + j];
                }
                if (sc == 0) {
                    p_strip[(std::size_t)r * B + j] = (pv > 5e-4f) ? pv : 0.0f;
                } else {
                    const float p0_k = p_strip[(std::size_t)r * B + j];
                    const float p1_k = (pv > 5e-4f) ? pv : 0.0f;
                    const float mix  = w0 * p0_k + w1 * p1_k;
                    const float keep = (mix >= 5e-4f) ? mix : 0.0f;
                    p_strip[(std::size_t)r * B + j] = keep;
                    if (keep >= 5e-4f) ++row_cnt;
                }
            }
            __syncthreads();
        }

        if (r < bh) {
            const float al_i = (float)fmin(fmax(1.0 - rsum_all, 0.0), 1.0);
            al_mix += ((sc == 0) ? w0 : w1) * al_i;
            rmx_sc[sc] = rmx;
            exp_sc[sc] = (float)rexp_s;
            if (sc == 1) {
                alone_x_all[jb.row_meta_off + i] = al_mix;
                int out_base = (row_cnt > 0) ? atomicAdd(d_nnz_cursor, row_cnt) : 0;
                if (row_cnt > 0 && out_base + row_cnt <= pool_cap) {
                    row_off_all[jb.row_meta_off + i] = out_base;
                    row_len_all[jb.row_meta_off + i] = row_cnt;
                    int cur = out_base;
                    for (int j = 0; j < B; ++j) {
                        const float kv = p_strip[(std::size_t)r * B + j];
                        if (kv >= 5e-4f) { d_pool_col[cur] = j; d_pool_val[cur] = kv; ++cur; }
                    }
                } else {
                    row_off_all[jb.row_meta_off + i] = 0;
                    row_len_all[jb.row_meta_off + i] = 0;
                }
            }
        }
        __syncthreads();
    }

    auto red64f = [&](float v) -> float {
        s_red[r] = v;
        __syncthreads();
        for (int st = 32; st > 0; st >>= 1) {
            if (r < st) s_red[r] += s_red[r + st];
            __syncthreads();
        }
        const float res = s_red[0];
        __syncthreads();
        return res;
    };
    const float s_mp0 = red64f((r < bh) ? rmx_sc[0] : 0.0f);
    const float s_mp1 = red64f((r < bh) ? rmx_sc[1] : 0.0f);
    const float s_es0 = red64f((r < bh) ? exp_sc[0] : 0.0f);
    const float s_es1 = red64f((r < bh) ? exp_sc[1] : 0.0f);
    if (r == 0) {
        atomicAdd(&pair_acc4_all[4 * b + 0], s_mp0);
        atomicAdd(&pair_acc4_all[4 * b + 1], s_mp1);
        atomicAdd(&pair_acc4_all[4 * b + 2], s_es0);
        atomicAdd(&pair_acc4_all[4 * b + 3], s_es1);
    }
}

// 4c. Finalize Pair-HMM alone_y, out_logz, and out_stats3 across B_jobs
extern "C" __global__ void k_pair_finalize(
    const GpuPairJob* jobs,
    const float* betas2,
    const double* lz2_all,
    const float* csum2_all,
    const float* pair_acc4_all,
    float* alone_y_all,
    double* out_logz,
    float* out_stats3
) {
    const int b = (int)blockIdx.x;
    const int r = (int)threadIdx.x;
    const GpuPairJob jb = jobs[b];
    const int A = jb.Lu, B = jb.Lv;
    const double lz0 = lz2_all[2 * b], lz1 = lz2_all[2 * b + 1];
    double diff = lz0 - lz1;
    if (diff > 16.0) diff = 16.0;
    if (diff < -16.0) diff = -16.0;
    const float w0 = (float)(1.0 / (1.0 + exp(-diff))), w1 = 1.0f - w0;

    const float* cs0 = csum2_all + (std::size_t)2 * jb.col_meta_off;
    const float* cs1 = cs0 + B;
    for (int j = r; j < B; j += 64) {
        const float ay0 = fminf(fmaxf(1.0f - cs0[j], 0.0f), 1.0f);
        const float ay1 = fminf(fmaxf(1.0f - cs1[j], 0.0f), 1.0f);
        alone_y_all[jb.col_meta_off + j] = w0 * ay0 + w1 * ay1;
    }
    if (r == 0) {
        out_logz[b] = (double)w0 * lz0 + (double)w1 * lz1;
        out_stats3[3 * b + 0] = w0 * betas2[2 * b] + w1 * betas2[2 * b + 1];
        const float inv_a  = 1.0f / (float)(A > 1 ? A : 1);
        const int mn_ab    = (A < B) ? A : B;
        const float inv_mn = 1.0f / (float)(mn_ab > 1 ? mn_ab : 1);
        out_stats3[3 * b + 1] = w0 * (pair_acc4_all[4 * b + 0] * inv_a)  + w1 * (pair_acc4_all[4 * b + 1] * inv_a);
        out_stats3[3 * b + 2] = w0 * (pair_acc4_all[4 * b + 2] * inv_mn) + w1 * (pair_acc4_all[4 * b + 3] * inv_mn);
    }
}

// 5a. Scale-Parallel Two-Sided Strip Checkpointing for Two-Stage Template-HMM
// gridDim = (2, B_qry, 1), blockDim = 64 (sc = blockIdx.x in {0,1}, b = blockIdx.y).
extern "C" __global__ void k_tpl_two_sided_ck(
    const GpuTplJob* jobs,
    const float* Sn_all,
    const float* Sf_all,
    const float* betas2,
    const double* ts_all,
    std::int64_t* ck_all,
    float* work1d_all,
    double* out_lz2,
    double e1_in, double e2_in
) {
    static constexpr int STEP = 64;
    __shared__ alignas(16) std::int64_t s_PE[3][65];
    __shared__ alignas(16) std::int64_t s_FD[3][65];

    const int sc = (int)blockIdx.x;
    const int b  = (int)blockIdx.y;
    const int r  = (int)threadIdx.x;
    const GpuTplJob jb = jobs[b];
    const int M = jb.M, L = jb.L;
    if (M <= 0 || L <= 0) return;

    const int W = L + 1;
    const double e1 = fmin(fmax(e1_in, 1e-12), 1.0 - 1e-12);
    const double e2 = fmin(fmax(e2_in, 1e-12), 1.0 - 1e-12);
    const std::int64_t q_le1 = q_from_f64(log(e1)),       q_le2 = q_from_f64(log(e2));
    const std::int64_t q_lq1 = q_from_f64(log(1.0 - e1)), q_lq2 = q_from_f64(log(1.0 - e2));
    auto q_slog = [](double v) -> std::int64_t { return (v > 0.0) ? q_from_f64(log(v)) : Q_NEG_INF; };

    const double* ts_mm = ts_all + jb.ts_off + 0 * (std::size_t)(M + 1);
    const double* ts_md = ts_all + jb.ts_off + 1 * (std::size_t)(M + 1);
    const double* ts_dm = ts_all + jb.ts_off + 2 * (std::size_t)(M + 1);
    const double* ts_dd = ts_all + jb.ts_off + 3 * (std::size_t)(M + 1);
    const double* ts_i1 = ts_all + jb.ts_off + 4 * (std::size_t)(M + 1);
    const double* ts_i2 = ts_all + jb.ts_off + 5 * (std::size_t)(M + 1);

    const float beta   = betas2[2 * b + sc];
    const float* S_mat = ((sc == 0) ? Sn_all : Sf_all) + jb.mat_off;

    const int n_strips = (M + STEP - 1) / STEP;
    const std::size_t ck_stride = (std::size_t)(6 * W);
    std::int64_t* ck_sc = ck_all + jb.ck_off + (std::size_t)sc * n_strips * ck_stride;

    std::int64_t* bnd    = reinterpret_cast<std::int64_t*>(work1d_all + jb.work1d_off) + (std::size_t)sc * 6 * (W + 4);
    std::int64_t* Fm_top = bnd;
    std::int64_t* Fd_top = bnd + (W + 4);
    std::int64_t* F1_top = bnd + 2 * (W + 4);
    std::int64_t* F2_top = bnd + 3 * (W + 4);
    std::int64_t* Bm_bot = bnd + 4 * (W + 4);
    std::int64_t* Bd_bot = bnd + 5 * (W + 4);

    // Sweep 1: Forward checkpoints
    const std::int64_t q_li1_0 = q_slog(ts_i1[0]), q_li2_0 = q_slog(ts_i2[0]);
    for (int j = r; j < W; j += 64) {
        Fm_top[j] = (j == 0) ? 0LL : Q_NEG_INF;
        Fd_top[j] = Q_NEG_INF;
        F1_top[j] = (j == 0) ? Q_NEG_INF : (q_li1_0 + (std::int64_t)(j - 1) * q_le1);
        F2_top[j] = (j == 0) ? Q_NEG_INF : (q_li2_0 + (std::int64_t)(j - 1) * q_le2);
    }
    __syncthreads();

    for (int s = 0; s < n_strips; ++s) {
        const int c0 = s * STEP;
        const int bh = ((c0 + STEP) <= M) ? STEP : (M - c0);
        const int c  = c0 + r;
        std::int64_t* ckp = ck_sc + (std::size_t)s * ck_stride;
        for (int j = r; j < W; j += 64) {
            ckp[j]         = Fm_top[j];
            ckp[W + j]     = Fd_top[j];
            ckp[2 * W + j] = F1_top[j];
            ckp[3 * W + j] = F2_top[j];
        }
        __syncthreads();

        std::int64_t q_lMM = Q_NEG_INF, q_lMD = Q_NEG_INF, q_lDM = Q_NEG_INF, q_lDD = Q_NEG_INF, q_li1_n = Q_NEG_INF, q_li2_n = Q_NEG_INF;
        if (r < bh) {
            q_lMM = q_slog(ts_mm[c]); q_lMD = q_slog(ts_md[c]);
            q_lDM = q_slog(ts_dm[c]); q_lDD = q_slog(ts_dd[c]);
            q_li1_n = q_slog(ts_i1[c + 1]); q_li2_n = q_slog(ts_i2[c + 1]);
        }
        std::int64_t f1_out_prev = Q_NEG_INF, f2_out_prev = Q_NEG_INF, xp_out_prev = Q_NEG_INF;
        const int n_steps = W + bh - 1;
        for (int d = 0; d < n_steps; ++d) {
            const int j  = d - r;
            const int d0 = d % 3, dm1 = (d + 2) % 3, dm2 = (d + 1) % 3;
            if (r < bh && j >= 0 && j < W) {
                const std::int64_t pe_c_j = (r == 0) ? q_lse3(ckp[j], q_lq1 + ckp[2 * W + j], q_lq2 + ckp[3 * W + j]) : s_PE[dm1][r - 1];
                const std::int64_t fd_c_j = (r == 0) ? ckp[W + j] : s_FD[dm1][r - 1];
                std::int64_t nm_j = Q_NEG_INF;
                if (j >= 1) {
                    const std::int64_t pe_c_jm1 = (r == 0) ? q_lse3(ckp[j - 1], q_lq1 + ckp[2 * W + (j - 1)], q_lq2 + ckp[3 * W + (j - 1)]) : s_PE[dm2][r - 1];
                    const std::int64_t fd_c_jm1 = (r == 0) ? ckp[W + (j - 1)] : s_FD[dm2][r - 1];
                    nm_j = q_from_f32(beta * S_mat[(std::size_t)c * L + (j - 1)]) + q_lse2(q_lMM + pe_c_jm1, q_lDM + fd_c_jm1);
                }
                const std::int64_t nd_j = q_lse2(q_lMD + pe_c_j, q_lDD + fd_c_j);
                std::int64_t f1_j = Q_NEG_INF, f2_j = Q_NEG_INF;
                if (j >= 1) {
                    f1_j = q_lse2(q_li1_n + xp_out_prev, q_le1 + f1_out_prev);
                    f2_j = q_lse2(q_li2_n + xp_out_prev, q_le2 + f2_out_prev);
                }
                f1_out_prev = f1_j; f2_out_prev = f2_j; xp_out_prev = q_lse2(nm_j, nd_j);
                s_PE[d0][r] = q_lse3(nm_j, q_lq1 + f1_j, q_lq2 + f2_j);
                s_FD[d0][r] = nd_j;
                if (r == bh - 1) { Fm_top[j] = nm_j; Fd_top[j] = nd_j; F1_top[j] = f1_j; F2_top[j] = f2_j; }
                if (c == M - 1 && j == L) {
                    out_lz2[2 * b + sc] = (double)q_lse4(nm_j, nd_j, f1_j, f2_j) * (double)Q_TO_F32;
                }
            }
            __syncthreads();
        }
    }

    // Sweep 2: Backward checkpoints (0 Forward replay!)
    const std::int64_t q_li1M = q_slog(ts_i1[M]), q_li2M = q_slog(ts_i2[M]);
    for (int j = r; j < W; j += 64) {
        std::int64_t b_init = 0LL;
        if (j < L) {
            b_init = q_lse2(q_li1M + (std::int64_t)(L - 1 - j) * q_le1,
                            q_li2M + (std::int64_t)(L - 1 - j) * q_le2);
        }
        Bm_bot[j] = Bd_bot[j] = b_init;
    }
    __syncthreads();

    for (int s = n_strips - 1; s >= 0; --s) {
        const int c0 = s * STEP;
        const int bh = ((c0 + STEP) <= M) ? STEP : (M - c0);
        const int c  = c0 + r;
        std::int64_t* bck = ck_sc + (std::size_t)s * ck_stride + 4 * W;
        for (int j = r; j < W; j += 64) { bck[j] = Bm_bot[j]; bck[W + j] = Bd_bot[j]; }
        __syncthreads();

        std::int64_t q_lMM = Q_NEG_INF, q_lMD = Q_NEG_INF, q_lDM = Q_NEG_INF, q_lDD = Q_NEG_INF, q_li1 = Q_NEG_INF, q_li2 = Q_NEG_INF;
        if (r < bh) {
            q_lMM = q_slog(ts_mm[c]); q_lMD = q_slog(ts_md[c]);
            q_lDM = q_slog(ts_dm[c]); q_lDD = q_slog(ts_dd[c]);
            q_li1 = q_slog(ts_i1[c]); q_li2 = q_slog(ts_i2[c]);
        }
        std::int64_t b1_next = Q_NEG_INF, b2_next = Q_NEG_INF;
        const int d_start = (bh - 1) + L;
        for (int d = d_start; d >= 0; --d) {
            const int j  = d - r;
            const int d0 = d % 3, dp1 = (d + 1) % 3, dp2 = (d + 2) % 3;
            if (r < bh && j >= 0 && j < W) {
                const std::int64_t bd_j = (r == bh - 1) ? Bd_bot[j] : s_FD[dp1][r + 1];
                std::int64_t go_v = Q_NEG_INF;
                if (j < L) {
                    const std::int64_t bm_jp1 = (r == bh - 1) ? Bm_bot[j + 1] : s_PE[dp2][r + 1];
                    go_v = q_from_f32(beta * S_mat[(std::size_t)c * L + j]) + bm_jp1;
                }
                const std::int64_t x_v  = q_lse2(q_lMM + go_v, q_lMD + bd_j);
                const std::int64_t a1   = q_lse2(q_lq1 + x_v, q_le1 + b1_next);
                const std::int64_t a2   = q_lse2(q_lq2 + x_v, q_le2 + b2_next);
                const std::int64_t in_v = q_lse2(q_li1 + b1_next, q_li2 + b2_next);
                const std::int64_t um_j = q_lse2(x_v, in_v);
                const std::int64_t ud_j = q_lse3(q_lDM + go_v, q_lDD + bd_j, in_v);
                b1_next = a1; b2_next = a2;
                s_PE[d0][r] = um_j; s_FD[d0][r] = ud_j;
                if (r == 0) { Fm_top[j] = um_j; Fd_top[j] = ud_j; }
            }
            __syncthreads();
        }
        if (s > 0) {
            for (int j = r; j < W; j += 64) { Bm_bot[j] = Fm_top[j]; Bd_bot[j] = Fd_top[j]; }
            __syncthreads();
        }
    }
}

// 5b. All-Strips-Parallel Posterior Mixing & Compaction for Two-Stage Template-HMM
// gridDim = (max_n_strips, B_qry, 1), blockDim = 64 — ALL strips (s, b) run in parallel across all SMs!
extern "C" __global__ void k_tpl_strip_post(
    const GpuTplJob* jobs,
    const float* Sn_all,
    const float* Sf_all,
    const float* betas2,
    const double* ts_all,
    const std::int64_t* ck_all,
    const double* lz2_all,
    std::int64_t* ftile_all,  // [tot_ft] int64s (M * W per job)
    float* pstrip_all,        // aliased onto C_all [tot_mat] floats (0 extra VRAM!)
    float* cm2_all,           // [2 * tot_qres] floats
    int* row_off_all,
    int* row_len_all,
    int* d_nnz_cursor,
    int* d_pool_col,
    float* d_pool_val,
    int pool_cap,
    double e1_in, double e2_in
) {
    static constexpr int STEP = 64;
    __shared__ alignas(16) std::int64_t s_PE[3][65];
    __shared__ alignas(16) std::int64_t s_FD[3][65];

    const int s = (int)blockIdx.x;
    const int b = (int)blockIdx.y;
    const int r = (int)threadIdx.x;
    const GpuTplJob jb = jobs[b];
    const int M = jb.M, L = jb.L;
    const int n_strips = (M + STEP - 1) / STEP;
    if (M <= 0 || L <= 0 || s >= n_strips) return;

    const int W  = L + 1;
    const int c0 = s * STEP;
    const int bh = ((c0 + STEP) <= M) ? STEP : (M - c0);
    const int c  = c0 + r;

    const double e1 = fmin(fmax(e1_in, 1e-12), 1.0 - 1e-12);
    const double e2 = fmin(fmax(e2_in, 1e-12), 1.0 - 1e-12);
    const std::int64_t q_le1 = q_from_f64(log(e1)),       q_le2 = q_from_f64(log(e2));
    const std::int64_t q_lq1 = q_from_f64(log(1.0 - e1)), q_lq2 = q_from_f64(log(1.0 - e2));
    auto q_slog = [](double v) -> std::int64_t { return (v > 0.0) ? q_from_f64(log(v)) : Q_NEG_INF; };

    const double* ts_mm = ts_all + jb.ts_off + 0 * (std::size_t)(M + 1);
    const double* ts_md = ts_all + jb.ts_off + 1 * (std::size_t)(M + 1);
    const double* ts_dm = ts_all + jb.ts_off + 2 * (std::size_t)(M + 1);
    const double* ts_dd = ts_all + jb.ts_off + 3 * (std::size_t)(M + 1);
    const double* ts_i1 = ts_all + jb.ts_off + 4 * (std::size_t)(M + 1);
    const double* ts_i2 = ts_all + jb.ts_off + 5 * (std::size_t)(M + 1);

    const double lz0 = lz2_all[2 * b], lz1 = lz2_all[2 * b + 1];
    double diff = lz0 - lz1;
    if (diff > 16.0) diff = 16.0;
    if (diff < -16.0) diff = -16.0;
    const float w0 = (float)(1.0 / (1.0 + exp(-diff))), w1 = 1.0f - w0;

    const std::size_t ck_stride = (std::size_t)(6 * W);
    std::int64_t* f_strip = ftile_all  + jb.f_off   + (std::size_t)c0 * W;
    float* p_strip        = pstrip_all + jb.mat_off + (std::size_t)c0 * L;
    float* cm0            = cm2_all    + (std::size_t)2 * jb.col_meta_off;
    float* cm1            = cm0 + L;

    std::int64_t q_lMM = Q_NEG_INF, q_lMD = Q_NEG_INF, q_lDM = Q_NEG_INF, q_lDD = Q_NEG_INF;
    std::int64_t q_li1 = Q_NEG_INF, q_li2 = Q_NEG_INF, q_li1_n = Q_NEG_INF, q_li2_n = Q_NEG_INF;
    if (r < bh) {
        q_lMM = q_slog(ts_mm[c]); q_lMD = q_slog(ts_md[c]);
        q_lDM = q_slog(ts_dm[c]); q_lDD = q_slog(ts_dd[c]);
        q_li1 = q_slog(ts_i1[c]); q_li2 = q_slog(ts_i2[c]);
        q_li1_n = q_slog(ts_i1[c + 1]); q_li2_n = q_slog(ts_i2[c + 1]);
    }

    for (int sc = 0; sc < 2; ++sc) {
        const float beta   = betas2[2 * b + sc];
        const float* S_mat = ((sc == 0) ? Sn_all : Sf_all) + jb.mat_off;
        const std::int64_t* ckp = ck_all + jb.ck_off + ((std::size_t)sc * n_strips + s) * ck_stride;
        const std::int64_t* fck_Fm = ckp;
        const std::int64_t* fck_Fd = ckp + W;
        const std::int64_t* fck_F1 = ckp + 2 * W;
        const std::int64_t* fck_F2 = ckp + 3 * W;
        const std::int64_t* bck_Bm = ckp + 4 * W;
        const std::int64_t* bck_Bd = ckp + 5 * W;

        std::int64_t f1_out_prev = Q_NEG_INF, f2_out_prev = Q_NEG_INF, xp_out_prev = Q_NEG_INF;
        const int n_steps = W + bh - 1;
        for (int d = 0; d < n_steps; ++d) {
            const int j  = d - r;
            const int d0 = d % 3, dm1 = (d + 2) % 3, dm2 = (d + 1) % 3;
            if (r < bh && j >= 0 && j < W) {
                const std::int64_t pe_c_j = (r == 0) ? q_lse3(fck_Fm[j], q_lq1 + fck_F1[j], q_lq2 + fck_F2[j]) : s_PE[dm1][r - 1];
                const std::int64_t fd_c_j = (r == 0) ? fck_Fd[j] : s_FD[dm1][r - 1];
                std::int64_t nm_j = Q_NEG_INF;
                if (j >= 1) {
                    const std::int64_t pe_c_jm1 = (r == 0) ? q_lse3(fck_Fm[j - 1], q_lq1 + fck_F1[j - 1], q_lq2 + fck_F2[j - 1]) : s_PE[dm2][r - 1];
                    const std::int64_t fd_c_jm1 = (r == 0) ? fck_Fd[j - 1] : s_FD[dm2][r - 1];
                    nm_j = q_from_f32(beta * S_mat[(std::size_t)c * L + (j - 1)]) + q_lse2(q_lMM + pe_c_jm1, q_lDM + fd_c_jm1);
                }
                const std::int64_t nd_j = q_lse2(q_lMD + pe_c_j, q_lDD + fd_c_j);
                f_strip[(std::size_t)r * W + j] = nm_j;
                std::int64_t f1_j = Q_NEG_INF, f2_j = Q_NEG_INF;
                if (j >= 1) {
                    f1_j = q_lse2(q_li1_n + xp_out_prev, q_le1 + f1_out_prev);
                    f2_j = q_lse2(q_li2_n + xp_out_prev, q_le2 + f2_out_prev);
                }
                f1_out_prev = f1_j; f2_out_prev = f2_j; xp_out_prev = q_lse2(nm_j, nd_j);
                s_PE[d0][r] = q_lse3(nm_j, q_lq1 + f1_j, q_lq2 + f2_j);
                s_FD[d0][r] = nd_j;
            }
            __syncthreads();
        }

        const std::int64_t lzq = q_from_f64((sc == 0) ? lz0 : lz1);
        float* cm_b = (sc == 0) ? cm0 : cm1;
        std::int64_t b1_next = Q_NEG_INF, b2_next = Q_NEG_INF;
        int row_cnt = 0;

        const int d_start = (bh - 1) + L;
        for (int d = d_start; d >= 0; --d) {
            const int j  = d - r;
            const int d0 = d % 3, dp1 = (d + 1) % 3, dp2 = (d + 2) % 3;
            if (r < bh && j >= 0 && j < W) {
                const std::int64_t bm_j = (r == bh - 1) ? bck_Bm[j] : s_PE[dp1][r + 1];
                const std::int64_t bd_j = (r == bh - 1) ? bck_Bd[j] : s_FD[dp1][r + 1];
                if (j >= 1) {
                    const float lp = static_cast<float>(f_strip[(std::size_t)r * W + j] + bm_j - lzq) * Q_TO_F32;
                    const float pv = (lp > -32.0f) ? fminf(fmaxf(__expf(lp), 0.0f), 1.0f) : 0.0f;
                    if (pv > 0.0f) atomicAdd(&cm_b[j - 1], pv);
                    if (sc == 0) {
                        p_strip[(std::size_t)r * L + (j - 1)] = (pv > 1e-3f) ? pv : 0.0f;
                    } else {
                        const float p0_k = p_strip[(std::size_t)r * L + (j - 1)];
                        const float p1_k = (pv > 1e-3f) ? pv : 0.0f;
                        const float mix  = w0 * p0_k + w1 * p1_k;
                        p_strip[(std::size_t)r * L + (j - 1)] = mix;
                        if (mix > 0.0f) ++row_cnt;
                    }
                }
                std::int64_t go_v = Q_NEG_INF;
                if (j < L) {
                    const std::int64_t bm_jp1 = (r == bh - 1) ? bck_Bm[j + 1] : s_PE[dp2][r + 1];
                    go_v = q_from_f32(beta * S_mat[(std::size_t)c * L + j]) + bm_jp1;
                }
                const std::int64_t x_v  = q_lse2(q_lMM + go_v, q_lMD + bd_j);
                const std::int64_t a1   = q_lse2(q_lq1 + x_v, q_le1 + b1_next);
                const std::int64_t a2   = q_lse2(q_lq2 + x_v, q_le2 + b2_next);
                const std::int64_t in_v = q_lse2(q_li1 + b1_next, q_li2 + b2_next);
                s_PE[d0][r] = q_lse2(x_v, in_v);
                s_FD[d0][r] = q_lse3(q_lDM + go_v, q_lDD + bd_j, in_v);
                b1_next = a1; b2_next = a2;
            }
            __syncthreads();
        }

        if (sc == 1 && r < bh) {
            int out_base = (row_cnt > 0) ? atomicAdd(d_nnz_cursor, row_cnt) : 0;
            if (row_cnt > 0 && out_base + row_cnt <= pool_cap) {
                row_off_all[jb.row_meta_off + c] = out_base;
                row_len_all[jb.row_meta_off + c] = row_cnt;
                int cur = out_base;
                for (int j0 = 0; j0 < L; ++j0) {
                    const float kv = p_strip[(std::size_t)r * L + j0];
                    if (kv > 0.0f) { d_pool_col[cur] = j0; d_pool_val[cur] = kv; ++cur; }
                }
            } else {
                row_off_all[jb.row_meta_off + c] = 0;
                row_len_all[jb.row_meta_off + c] = 0;
            }
        }
        __syncthreads();
    }
}

// 5c. Finalize Template-HMM cm_mix across B_qry
extern "C" __global__ void k_tpl_finalize(
    const GpuTplJob* jobs,
    const double* lz2_all,
    const float* cm2_all,
    float* cm_mix_all
) {
    const int b = (int)blockIdx.x;
    const int r = (int)threadIdx.x;
    const GpuTplJob jb = jobs[b];
    const int L = jb.L;
    const double lz0 = lz2_all[2 * b], lz1 = lz2_all[2 * b + 1];
    double diff = lz0 - lz1;
    if (diff > 16.0) diff = 16.0;
    if (diff < -16.0) diff = -16.0;
    const float w0 = (float)(1.0 / (1.0 + exp(-diff))), w1 = 1.0f - w0;
    const float* cm0 = cm2_all + (std::size_t)2 * jb.col_meta_off;
    const float* cm1 = cm0 + L;
    for (int j = r; j < L; j += 64) {
        cm_mix_all[jb.col_meta_off + j] = w0 * cm0[j] + w1 * cm1[j];
    }
}

// 6. Batched GPU Backbone EM Gap-Parameter Estimator (fit_em_gaps_on_backbone)
// Exact Q31.32 5-state Bi-Affine Pair-HMM transition expectations (c_mm, c_mg1, c_g1g1, c_g1m, c_mg2, c_g2g2, c_g2m, mean_max_p)
// matching cladon_msa_core.hpp:run_biaffine_pair_hmm_checkpointed across all <=16 backbone EM edges simultaneously!
extern "C" __global__ void k_em_pair_q32(
    const GpuPairJob* jobs,
    const int* sc_pick,       // [B_em]: 0 -> Sn_all, 1 -> Sf_all
    const float* Sn_all,
    const float* Sf_all,
    const float* betas2,
    std::int64_t* ck_all,     // [n_strips * 5 * (B + 1)] per edge
    std::int64_t* ftile5_all, // [64 * 5 * (B + 1)] per edge
    float* work1d_all,        // [12 * (B + 4) int64s] per edge
    double* out_em8,          // [B_em * 8]: mm, mg1, g1g1, g1m, mg2, g2g2, g2m, mean_max_p
    float d1_in, float d2_in, float e1_in, float e2_in
) {
    static constexpr int STEP = 64;
    __shared__ alignas(16) std::int64_t s_M[3][65];
    __shared__ alignas(16) std::int64_t s_I1[3][65];
    __shared__ alignas(16) std::int64_t s_D1[3][65];
    __shared__ alignas(16) std::int64_t s_I2[3][65];
    __shared__ alignas(16) std::int64_t s_D2[3][65];
    __shared__ alignas(16) double s_red[64];
    __shared__ std::int64_t s_lzq;

    const int b  = (int)blockIdx.x;
    const int r  = (int)threadIdx.x;
    const GpuPairJob jb = jobs[b];
    const int L1 = jb.Lu, L2 = jb.Lv;
    if (L1 <= 0 || L2 <= 0) return;

    const int W = L2 + 1;
    const float d1 = fminf(fmaxf(d1_in, 1e-5f), 0.24f);
    const float d2 = fminf(fmaxf(d2_in, 1e-6f), 0.12f);
    const float e1 = fminf(fmaxf(e1_in, 0.02f), 0.985f);
    const float e2 = fminf(fmaxf(e2_in, 0.50f), 0.995f);
    const std::int64_t q_ld1  = q_from_f32(logf(d1)),       q_ld2  = q_from_f32(logf(d2));
    const std::int64_t q_le1  = q_from_f32(logf(e1)),       q_lq1  = q_from_f32(logf(1.0f - e1));
    const std::int64_t q_le2  = q_from_f32(logf(e2)),       q_lq2  = q_from_f32(logf(1.0f - e2));
    const std::int64_t q_lmm  = q_from_f32(logf(fmaxf(0.05f, 1.0f - 2.0f * (d1 + d2))));

    const int sc = sc_pick[b];
    const float beta   = betas2[2 * b + sc];
    const float* S_mat = ((sc == 0) ? Sn_all : Sf_all) + jb.mat_off;

    const int n_strips = (L1 + STEP - 1) / STEP;
    const std::size_t ck_stride = (std::size_t)(5 * W);
    std::int64_t* ck_base = ck_all + jb.ck_off;
    std::int64_t* ft5     = ftile5_all + jb.f_off;

    std::int64_t* bnd = reinterpret_cast<std::int64_t*>(work1d_all + jb.work1d_off);
    std::int64_t* fM_top  = bnd;
    std::int64_t* fI1_top = bnd + W;
    std::int64_t* fD1_top = bnd + 2 * W;
    std::int64_t* fI2_top = bnd + 3 * W;
    std::int64_t* fD2_top = bnd + 4 * W;
    std::int64_t* bM_bot  = bnd + 5 * W;
    std::int64_t* bI1_bot = bnd + 6 * W;
    std::int64_t* bD1_bot = bnd + 7 * W;
    std::int64_t* bI2_bot = bnd + 8 * W;
    std::int64_t* bD2_bot = bnd + 9 * W;

    auto replay_em_fwd = [&](int s, int i0, int bh, bool save_ck, bool store_ft) {
        std::int64_t* ckp = ck_base + (std::size_t)s * ck_stride;
        if (save_ck) {
            for (int j = r; j < W; j += 64) {
                ckp[j] = fM_top[j]; ckp[W + j] = fI1_top[j]; ckp[2 * W + j] = fD1_top[j];
                ckp[3 * W + j] = fI2_top[j]; ckp[4 * W + j] = fD2_top[j];
            }
        } else {
            for (int j = r; j < W; j += 64) {
                fM_top[j] = ckp[j]; fI1_top[j] = ckp[W + j]; fD1_top[j] = ckp[2 * W + j];
                fI2_top[j] = ckp[3 * W + j]; fD2_top[j] = ckp[4 * W + j];
            }
        }
        __syncthreads();

        const int i1b = i0 + r + 1; // 1-based row in 1..L1
        std::int64_t leftM = Q_NEG_INF, leftD1 = Q_NEG_INF, leftD2 = Q_NEG_INF;
        const int n_steps = W + bh - 1;
        for (int d = 0; d < n_steps; ++d) {
            const int j  = d - r; // 1-based col in 0..L2
            const int d0 = d % 3, dm1 = (d + 2) % 3, dm2 = (d + 1) % 3;
            if (r < bh && j >= 0 && j < W) {
                std::int64_t m_j = Q_NEG_INF, i1_j = Q_NEG_INF, d1_j = Q_NEG_INF, i2_j = Q_NEG_INF, d2_j = Q_NEG_INF;
                if (j == 0) {
                    i1_j = q_ld1 + (std::int64_t)(i1b - 1) * q_le1;
                    i2_j = q_ld2 + (std::int64_t)(i1b - 1) * q_le2;
                } else {
                    const std::int64_t pm_d  = (r == 0) ? ckp[j - 1]         : s_M[dm2][r - 1];
                    const std::int64_t pi1_d = (r == 0) ? ckp[W + (j - 1)]   : s_I1[dm2][r - 1];
                    const std::int64_t pd1_d = (r == 0) ? ckp[2 * W + (j - 1)] : s_D1[dm2][r - 1];
                    const std::int64_t pi2_d = (r == 0) ? ckp[3 * W + (j - 1)] : s_I2[dm2][r - 1];
                    const std::int64_t pd2_d = (r == 0) ? ckp[4 * W + (j - 1)] : s_D2[dm2][r - 1];
                    const std::int64_t q_ls  = q_from_f32(beta * S_mat[(std::size_t)(i1b - 1) * L2 + (j - 1)]);
                    m_j = q_ls + q_lse5(pm_d + q_lmm, pi1_d + q_lq1, pd1_d + q_lq1, pi2_d + q_lq2, pd2_d + q_lq2);

                    const std::int64_t pm_u  = (r == 0) ? ckp[j]         : s_M[dm1][r - 1];
                    const std::int64_t pi1_u = (r == 0) ? ckp[W + j]     : s_I1[dm1][r - 1];
                    const std::int64_t pi2_u = (r == 0) ? ckp[3 * W + j] : s_I2[dm1][r - 1];
                    i1_j = q_lse2(pm_u + q_ld1, pi1_u + q_le1);
                    i2_j = q_lse2(pm_u + q_ld2, pi2_u + q_le2);
                    d1_j = q_lse2(leftM + q_ld1, leftD1 + q_le1);
                    d2_j = q_lse2(leftM + q_ld2, leftD2 + q_le2);
                }
                leftM = m_j; leftD1 = d1_j; leftD2 = d2_j;
                s_M[d0][r] = m_j; s_I1[d0][r] = i1_j; s_D1[d0][r] = d1_j; s_I2[d0][r] = i2_j; s_D2[d0][r] = d2_j;
                if (store_ft) {
                    const std::size_t base5 = ((std::size_t)r * W + j) * 5;
                    ft5[base5 + 0] = m_j; ft5[base5 + 1] = i1_j; ft5[base5 + 2] = d1_j; ft5[base5 + 3] = i2_j; ft5[base5 + 4] = d2_j;
                }
                if (save_ck && r == bh - 1) {
                    fM_top[j] = m_j; fI1_top[j] = i1_j; fD1_top[j] = d1_j; fI2_top[j] = i2_j; fD2_top[j] = d2_j;
                }
                if (save_ck && i1b == L1 && j == L2) {
                    s_lzq = q_lse5(m_j, i1_j, d1_j, i2_j, d2_j);
                }
            }
            __syncthreads();
        }
    };

    // Row 0 initialization
    for (int j = r; j < W; j += 64) {
        fM_top[j]  = (j == 0) ? 0LL : Q_NEG_INF;
        fI1_top[j] = Q_NEG_INF;
        fI2_top[j] = Q_NEG_INF;
        fD1_top[j] = (j == 0) ? Q_NEG_INF : (q_ld1 + (std::int64_t)(j - 1) * q_le1);
        fD2_top[j] = (j == 0) ? Q_NEG_INF : (q_ld2 + (std::int64_t)(j - 1) * q_le2);
    }
    __syncthreads();
    for (int s = 0; s < n_strips; ++s) {
        const int i0 = s * STEP, bh = ((i0 + STEP) <= L1) ? STEP : (L1 - i0);
        replay_em_fwd(s, i0, bh, true, false);
    }

    // Terminal row L1 backward initialization (cladon_msa_core.hpp:1549-1554!)
    for (int j = r; j < W; j += 64) {
        if (j == L2) {
            bM_bot[j] = bI1_bot[j] = bD1_bot[j] = bI2_bot[j] = bD2_bot[j] = 0LL;
        } else {
            const std::int64_t bd1 = (std::int64_t)(L2 - j) * q_le1;
            const std::int64_t bd2 = (std::int64_t)(L2 - j) * q_le2;
            bM_bot[j]  = q_lse2(q_ld1 + (std::int64_t)(L2 - 1 - j) * q_le1,
                                q_ld2 + (std::int64_t)(L2 - 1 - j) * q_le2);
            bD1_bot[j] = bd1;
            bD2_bot[j] = bd2;
            bI1_bot[j] = Q_NEG_INF;
            bI2_bot[j] = Q_NEG_INF;
        }
    }
    __syncthreads();

    double c_mm = 0.0, c_mg1 = 0.0, c_g1g1 = 0.0, c_g1m = 0.0, c_mg2 = 0.0, c_g2g2 = 0.0, c_g2m = 0.0, sum_mp = 0.0;
    const std::int64_t lzq = s_lzq;
    auto exp_q = [&](std::int64_t vq) -> double {
        const std::int64_t dq = vq - lzq;
        if (dq <= -(40LL << 32)) return 0.0;
        const float xf = fminf(0.0f, static_cast<float>(dq) * Q_TO_F32);
        return (double)__expf(xf);
    };

    for (int s = n_strips - 1; s >= 0; --s) {
        const int i0 = s * STEP, bh = ((i0 + STEP) <= L1) ? STEP : (L1 - i0);
        const int i1b = i0 + r + 1;
        replay_em_fwd(s, i0, bh, false, true);

        // Note: on row i1b == L1, b*_nxt IS the terminal row initialized above (so row L1 only extracts match posteriors, 0 further transitions!).
        // On rows i1b < L1, step backward from row (i1b + 1) -> row i1b and accumulate transition counts!
        std::int64_t bd1_right = Q_NEG_INF, bd2_right = Q_NEG_INF;
        float rmx = 0.0f;

        const int d_start = (bh - 1) + L2;
        for (int d = d_start; d >= 0; --d) {
            const int j  = d - r;
            const int d0 = d % 3, dp1 = (d + 1) % 3, dp2 = (d + 2) % 3;
            if (r < bh && j >= 0 && j < W) {
                std::int64_t bm_nxt_j;
                const std::size_t base5 = ((std::size_t)r * W + j) * 5;
                const std::int64_t fm = ft5[base5 + 0], fi1 = ft5[base5 + 1], fd1 = ft5[base5 + 2], fi2 = ft5[base5 + 3], fd2 = ft5[base5 + 4];

                if (i1b == L1) {
                    // Row L1: bM for row L1 IS the terminal bM_bot[j]!
                    bm_nxt_j = bM_bot[j];
                    s_M[d0][r]  = bM_bot[j];
                    s_I1[d0][r] = bI1_bot[j];
                    s_D1[d0][r] = bD1_bot[j];
                    s_I2[d0][r] = bI2_bot[j];
                    s_D2[d0][r] = bD2_bot[j];
                    if (r == 0) {
                        fM_top[j] = bM_bot[j]; fI1_top[j] = bI1_bot[j]; fD1_top[j] = bD1_bot[j];
                        fI2_top[j] = bI2_bot[j]; fD2_top[j] = bD2_bot[j];
                    }
                } else {
                    // First extract match posterior on row (i1b + 1)? Wait: on row i1b < L1, row i1b's own match posterior uses bM_nxt (which is row i1b's state, computed right now as bm_cur)!
                    // Wait: verify cladon_msa_core.hpp:1595 & 1629 & 1642:
                    // At i < L1: loop computes bM_cur[j] from bM_nxt (which holds row i+1!), swaps bM_nxt <-> bM_cur (line 1629), and THEN line 1642 uses bM_nxt[j] (which is bM_cur[j] of row i!!)!
                    // At i == L1: the `if (i < L1)` block is SKIPPED, so line 1642 uses the initial terminal bM_nxt[j]!
                    const std::int64_t up_i1 = (r == bh - 1) ? bI1_bot[j] : s_I1[dp1][r + 1];
                    const std::int64_t up_i2 = (r == bh - 1) ? bI2_bot[j] : s_I2[dp1][r + 1];
                    std::int64_t bm_cur = Q_NEG_INF, bi1_cur = Q_NEG_INF, bd1_cur = Q_NEG_INF, bi2_cur = Q_NEG_INF, bd2_cur = Q_NEG_INF;
                    if (j == L2) {
                        bm_cur  = q_lse2(q_ld1 + up_i1, q_ld2 + up_i2);
                        bi1_cur = q_le1 + up_i1;
                        bi2_cur = q_le2 + up_i2;
                    } else {
                        const std::int64_t bm_dn_diag = (r == bh - 1) ? bM_bot[j + 1] : s_M[dp2][r + 1];
                        const std::int64_t m_diag = q_from_f32(beta * S_mat[(std::size_t)i1b * L2 + j]) + bm_dn_diag;
                        bm_cur  = q_lse5(q_lmm + m_diag, q_ld1 + up_i1, q_ld1 + bd1_right, q_ld2 + up_i2, q_ld2 + bd2_right);
                        bi1_cur = q_lse2(q_lq1 + m_diag, q_le1 + up_i1);
                        bd1_cur = q_lse2(q_lq1 + m_diag, q_le1 + bd1_right);
                        bi2_cur = q_lse2(q_lq2 + m_diag, q_le2 + up_i2);
                        bd2_cur = q_lse2(q_lq2 + m_diag, q_le2 + bd2_right);

                        if (j >= 1) {
                        if (fm > (Q_NEG_INF >> 1)) {
                            c_mm  += exp_q(fm + q_lmm + m_diag);
                            c_mg1 += exp_q(fm + q_ld1 + up_i1) + exp_q(fm + q_ld1 + bd1_right);
                            c_mg2 += exp_q(fm + q_ld2 + up_i2) + exp_q(fm + q_ld2 + bd2_right);
                        }
                        if (fi1 > (Q_NEG_INF >> 1)) {
                            c_g1g1 += exp_q(fi1 + q_le1 + up_i1);
                            c_g1m  += exp_q(fi1 + q_lq1 + m_diag);
                        }
                        if (fd1 > (Q_NEG_INF >> 1)) {
                            c_g1g1 += exp_q(fd1 + q_le1 + bd1_right);
                            c_g1m  += exp_q(fd1 + q_lq1 + m_diag);
                        }
                        if (fi2 > (Q_NEG_INF >> 1)) {
                            c_g2g2 += exp_q(fi2 + q_le2 + up_i2);
                            c_g2m  += exp_q(fi2 + q_lq2 + m_diag);
                        }
                        if (fd2 > (Q_NEG_INF >> 1)) {
                            c_g2g2 += exp_q(fd2 + q_le2 + bd2_right);
                            c_g2m  += exp_q(fd2 + q_lq2 + m_diag);
                        }
                        }
                    }
                    bd1_right = bd1_cur;
                    bd2_right = bd2_cur;
                    bm_nxt_j  = bm_cur;
                    s_M[d0][r] = bm_cur; s_I1[d0][r] = bi1_cur; s_D1[d0][r] = bd1_cur; s_I2[d0][r] = bi2_cur; s_D2[d0][r] = bd2_cur;
                    if (r == 0) {
                        fM_top[j] = bm_cur; fI1_top[j] = bi1_cur; fD1_top[j] = bd1_cur; fI2_top[j] = bi2_cur; fD2_top[j] = bd2_cur;
                    }
                }

                if (j >= 1) {
                    const float lp = static_cast<float>(fm + bm_nxt_j - lzq) * Q_TO_F32;
                    if (lp > -14.0f) {
                        const float p = __expf(lp);
                        if (p > 1e-5f && p > rmx) rmx = p;
                    }
                }
            }
            __syncthreads();
        }
        if (r < bh) sum_mp += (double)rmx;
        if (s > 0) {
            for (int j = r; j < W; j += 64) {
                bM_bot[j] = fM_top[j]; bI1_bot[j] = fI1_top[j]; bD1_bot[j] = fD1_top[j];
                bI2_bot[j] = fI2_top[j]; bD2_bot[j] = fD2_top[j];
            }
        }
        __syncthreads();
    }

    auto red64d = [&](double v) -> double {
        s_red[r] = v;
        __syncthreads();
        for (int st = 32; st > 0; st >>= 1) {
            if (r < st) s_red[r] += s_red[r + st];
            __syncthreads();
        }
        const double res = s_red[0];
        __syncthreads();
        return res;
    };
    const double t0 = red64d(c_mm),   t1 = red64d(c_mg1),  t2 = red64d(c_g1g1), t3 = red64d(c_g1m);
    const double t4 = red64d(c_mg2),  t5 = red64d(c_g2g2), t6 = red64d(c_g2m),  t7 = red64d(sum_mp);
    if (r == 0) {
        out_em8[8 * b + 0] = t0; out_em8[8 * b + 1] = t1; out_em8[8 * b + 2] = t2; out_em8[8 * b + 3] = t3;
        out_em8[8 * b + 4] = t4; out_em8[8 * b + 5] = t5; out_em8[8 * b + 6] = t6;
        out_em8[8 * b + 7] = t7 / (double)(L1 > 1 ? L1 : 1);
    }
}
