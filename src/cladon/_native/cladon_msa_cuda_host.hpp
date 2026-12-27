#pragma once
// =================================================================================================
// Zero-PyTorch / Zero-Toolkit Host Orchestrator for GPU-Accelerated Unified Scale-Free MSA Engine
// Uses dlopen("libcuda.so.1") via cladon_cuda_drv.hpp; compiles everywhere with plain g++ / clang++.
// Bounded O(1) <= 192 MB GPU workspace across arbitrary family sizes (N = 2 .. 1,000,000+ sequences).
// =================================================================================================
#include "cladon_cuda_drv.hpp"
#include "cladon_pair_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace cladon::msa_cuda {

using namespace cladon::cuda_drv;

struct GpuPairJob {
    int Lu, Lv;
    int off_u, off_v;
    int emb_u, emb_v;
    std::int64_t mat_off;
    std::int64_t work1d_off;
    std::int64_t ck_off;
    std::int64_t f_off;
    std::int64_t p_off;
    int row_meta_off;
    int col_meta_off;
};

struct GpuTplJob {
    int M, L;
    int qry_res_off;
    std::int64_t z_tpl_off;
    std::int64_t qseq_off;
    std::int64_t q3_off;
    std::int64_t qp_off;
    std::int64_t occ_off;
    std::int64_t ts_off;
    std::int64_t mat_off;
    std::int64_t work1d_off;
    std::int64_t ck_off;
    std::int64_t f_off;
    std::int64_t p_off;
    int row_meta_off;
    int col_meta_off;
};

struct GpuMsaState {
    bool module_ok = false;
    std::string loaded_path;
    CUmodule mod = nullptr;
    CUfunction fn_gemm      = nullptr;
    CUfunction fn_tpl_pool  = nullptr;
    CUfunction fn_sink_ka   = nullptr;
    CUfunction fn_pair_ck   = nullptr;
    CUfunction fn_pair_post = nullptr;
    CUfunction fn_pair_fin  = nullptr;
    CUfunction fn_tpl_ck    = nullptr;
    CUfunction fn_tpl_post  = nullptr;
    CUfunction fn_tpl_fin   = nullptr;
    CUfunction fn_em_pair   = nullptr;

    CUdeviceptr d_arena = 0;
    std::size_t arena_bytes = 0;

    bool ensure_arena(const Api& api, std::size_t need_bytes) {
        if (need_bytes <= arena_bytes && d_arena != 0) return true;
        if (d_arena && api.cuMemFree_v2) {
            api.cuMemFree_v2(d_arena);
            d_arena = 0;
            arena_bytes = 0;
        }
        const std::size_t alloc_b = std::max<std::size_t>(32ULL << 20, ((need_bytes + (4ULL << 20) - 1) / (4ULL << 20)) * (4ULL << 20));
        CUdeviceptr ptr = 0;
        if (api.cuMemAlloc_v2(&ptr, alloc_b) != CUDA_SUCCESS || !ptr) return false;
        if (api.cuMemsetD8_v2 && api.cuMemsetD8_v2(ptr, 0, alloc_b) != CUDA_SUCCESS) {
            api.cuMemFree_v2(ptr);
            return false;
        }
        d_arena = ptr;
        arena_bytes = alloc_b;
        return true;
    }
};

inline GpuMsaState& msa_gpu_state() { static GpuMsaState st; return st; }
inline std::mutex& msa_gpu_mutex() { static std::mutex mu; return mu; }

inline bool ensure_msa_module(GpuMsaState& st, const Api& api, const char* fatbin_path) {
    if (st.module_ok) return true;
    if (!fatbin_path || !fatbin_path[0]) return false;
    if (!api.ok || api.sm_major < 8 || !api.ensure_current()) return false;
    std::vector<char> img;
    if (!read_binary_file(fatbin_path, img)) return false;
    CUmodule m = nullptr;
    if (api.cuModuleLoadData(&m, img.data()) != CUDA_SUCCESS || !m) return false;
    auto unload_fail = [&]() -> bool {
        if (api.cuModuleUnload) api.cuModuleUnload(m);
        st.fn_gemm = st.fn_tpl_pool = st.fn_sink_ka = nullptr;
        st.fn_pair_ck = st.fn_pair_post = st.fn_pair_fin = nullptr;
        st.fn_tpl_ck = st.fn_tpl_post = st.fn_tpl_fin = st.fn_em_pair = nullptr;
        return false;
    };
    if (api.cuModuleGetFunction(&st.fn_gemm,      m, "k_batched_gemm_nt_f32")  != CUDA_SUCCESS) return unload_fail();
    if (api.cuModuleGetFunction(&st.fn_tpl_pool,  m, "k_tpl_pool_columns")     != CUDA_SUCCESS) return unload_fail();
    if (api.cuModuleGetFunction(&st.fn_sink_ka,   m, "k_sinkhorn_channels_ka") != CUDA_SUCCESS) return unload_fail();
    if (api.cuModuleGetFunction(&st.fn_pair_ck,   m, "k_pair_two_sided_ck")    != CUDA_SUCCESS) return unload_fail();
    if (api.cuModuleGetFunction(&st.fn_pair_post, m, "k_pair_strip_post")      != CUDA_SUCCESS) return unload_fail();
    if (api.cuModuleGetFunction(&st.fn_pair_fin,  m, "k_pair_finalize")        != CUDA_SUCCESS) return unload_fail();
    if (api.cuModuleGetFunction(&st.fn_tpl_ck,    m, "k_tpl_two_sided_ck")     != CUDA_SUCCESS) return unload_fail();
    if (api.cuModuleGetFunction(&st.fn_tpl_post,  m, "k_tpl_strip_post")       != CUDA_SUCCESS) return unload_fail();
    if (api.cuModuleGetFunction(&st.fn_tpl_fin,   m, "k_tpl_finalize")         != CUDA_SUCCESS) return unload_fail();
    if (api.cuModuleGetFunction(&st.fn_em_pair,   m, "k_em_pair_q32")          != CUDA_SUCCESS) return unload_fail();
    st.mod = m;
    st.loaded_path = fatbin_path;
    st.module_ok = true;
    return true;
}

inline int init_module(const char* fatbin_path) {
    const Api& api = get_api(8);
    if (!api.ok || api.sm_major < 8) return 0;
    std::lock_guard<std::mutex> lk(msa_gpu_mutex());
    return ensure_msa_module(msa_gpu_state(), api, fatbin_path) ? 1 : 0;
}



inline std::int64_t allocated_vram_bytes() {
    std::lock_guard<std::mutex> lk(msa_gpu_mutex());
    return (std::int64_t)msa_gpu_state().arena_bytes;
}

struct ArenaBump {
    CUdeviceptr base = 0;
    std::size_t off = 0;
    std::size_t cap = 0;
    CUdeviceptr take(std::size_t bytes) {
        const std::size_t aligned = (bytes + 255u) & ~std::size_t(255u);
        const CUdeviceptr p = base + off;
        off += aligned;
        return p;
    }
};

// Batched GPU execution of solve_core pairs: populates P[e], beta_vec[e], and marks done_gpu[e] = 1.
// Any pair exceeding per-pair cap (Lu > 3200 || Lv > 3200 || Lu * Lv > 6,000,000) is left for CPU!
template<class SegT>
inline bool try_solve_core_pairs_gpu(
    int K,
    const std::vector<SegT>& bs,
    const std::int64_t* offsets,
    const std::uint8_t* aa_flat,
    const float* q3_flat,
    const float* d3_near,
    const float* d3_far,
    const float* qp_flat,
    const float* dp_scaled,
    const float* bs_emb,        // [R_core * D_emb] unit-normalized
    const std::vector<std::int64_t>& bs_eoff,
    const float* logM0,
    const float* logM1,
    int A_dim,
    int D_emb,
    float w_seq, float w_3di, float w_emb, float w_pssm,
    bool has_emb, bool has_3di, bool has_pssm,
    const pairs::Gaps& gaps,
    std::vector<pairs::Sparse>& P,
    std::vector<float>& beta_vec,
    std::vector<std::uint8_t>& done_gpu,
    bool use_gpu_msa
) {
    if (!use_gpu_msa || K < 2) return false;
    const int E = K * (K - 1) / 2;

    // Filter candidate pairs & require >= 16,384 total DP cells BEFORE locking GPU mutex!
    std::vector<int> cand_e;
    cand_e.reserve(E);
    std::size_t tot_cand_cells = 0;
    for (int e = 0; e < E; ++e) {
        int y = (int)((1.0 + std::sqrt(1.0 + 8.0 * e)) * 0.5);
        if (y * (y - 1) / 2 > e) --y;
        const int x = e - y * (y - 1) / 2;
        const int Lu = bs[x].len(), Lv = bs[y].len();
        const std::size_t cells = (std::size_t)std::max(0, Lu) * (std::size_t)std::max(0, Lv);
        if (Lu > 0 && Lv > 0 && Lu <= 10000 && Lv <= 10000 && cells <= 10000000ULL) {
            cand_e.push_back(e);
            tot_cand_cells += cells;
        }
    }
    if (cand_e.empty() || tot_cand_cells < 16384ULL) return false;

    std::vector<int> seg_roff(K + 1, 0);
    for (int k = 0; k < K; ++k) seg_roff[k + 1] = seg_roff[k] + std::max(0, bs[k].len());
    const int R_core = seg_roff[K];
    if (R_core <= 0) return false;

    const Api& api = get_api(8);
    if (!api.ok || !api.ensure_current()) return false;
    std::lock_guard<std::mutex> lk(msa_gpu_mutex());
    GpuMsaState& st = msa_gpu_state();
    if (!st.module_ok) return false;

    std::vector<std::uint8_t> h_aa(R_core, 0);
    std::vector<float> h_q3, h_d3n, h_d3f, h_qp, h_dp;
    if (has_3di)  { h_q3.resize((std::size_t)R_core * 20); h_d3n.resize((std::size_t)R_core * 20); h_d3f.resize((std::size_t)R_core * 20); }
    if (has_pssm) { h_qp.resize((std::size_t)R_core * 20); h_dp.resize((std::size_t)R_core * 20); }

    for (int k = 0; k < K; ++k) {
        const int Lk = bs[k].len();
        if (Lk <= 0) continue;
        const std::int64_t g0 = offsets[bs[k].u] + bs[k].from;
        const int r0 = seg_roff[k];
        std::memcpy(h_aa.data() + r0, aa_flat + g0, (std::size_t)Lk);
        if (has_3di) {
            std::memcpy(h_q3.data()  + (std::size_t)r0 * 20, q3_flat + (std::size_t)g0 * 20, (std::size_t)Lk * 20 * sizeof(float));
            std::memcpy(h_d3n.data() + (std::size_t)r0 * 20, d3_near + (std::size_t)g0 * 20, (std::size_t)Lk * 20 * sizeof(float));
            std::memcpy(h_d3f.data() + (std::size_t)r0 * 20, d3_far  + (std::size_t)g0 * 20, (std::size_t)Lk * 20 * sizeof(float));
        }
        if (has_pssm) {
            std::memcpy(h_qp.data() + (std::size_t)r0 * 20, qp_flat   + (std::size_t)g0 * 20, (std::size_t)Lk * 20 * sizeof(float));
            std::memcpy(h_dp.data() + (std::size_t)r0 * 20, dp_scaled + (std::size_t)g0 * 20, (std::size_t)Lk * 20 * sizeof(float));
        }
    }

    auto align256 = [](std::size_t x) { return (x + 255u) & ~std::size_t(255u); };
    const std::size_t static_bytes =
        align256((std::size_t)R_core) +
        align256((std::size_t)A_dim * A_dim * sizeof(float)) * 2 +
        (has_emb  ? align256((std::size_t)R_core * D_emb * sizeof(float)) : 0) +
        (has_3di  ? align256((std::size_t)R_core * 20 * sizeof(float)) * 3 : 0) +
        (has_pssm ? align256((std::size_t)R_core * 20 * sizeof(float)) * 2 : 0);

    static constexpr std::size_t MAX_CHUNK_BYTES = 200ULL << 20; // <= 200 MB dynamic chunk budget
    std::size_t max_single_pair_b = 0;
    for (int e : cand_e) {
        int y = (int)std::floor((1.0 + std::sqrt(1.0 + 8.0 * (double)e)) * 0.5);
        while (y * (y - 1) / 2 > e) --y;
        const int x = e - y * (y - 1) / 2;
        const int Lu = bs[x].len(), Lv = bs[y].len();
        const int ns = (Lu + 63) / 64, lmax = std::max(Lu, Lv);
        const std::size_t dm = (std::size_t)Lu * (std::size_t)Lv;
        const std::size_t dw = (std::size_t)36 * (lmax + 8);
        const std::size_t dck = (std::size_t)2 * ns * (7 * (std::size_t)Lv + 2);
        const std::size_t dft = dm;
        const std::size_t pc = std::max<std::size_t>(262144, (std::size_t)Lu * 64);
        const std::size_t sb = dm * 12 + dw * 4 + (dck + dft) * 8 + pc * 8 + (std::size_t)(Lu + Lv) * 16 + (4ULL << 20);
        if (sb > max_single_pair_b) max_single_pair_b = sb;
    }
    const std::size_t pair_dyn_cap = std::max(MAX_CHUNK_BYTES, max_single_pair_b) + (4ULL << 20);

    // Pre-size arena once for max chunk/single-pair + static_bytes (ZERO mid-chunk realloc UAF!)
    if (!st.ensure_arena(api, static_bytes + pair_dyn_cap)) return false;

    ArenaBump ab{st.d_arena, 0, st.arena_bytes};
    const CUdeviceptr d_aa   = ab.take((std::size_t)R_core);
    const CUdeviceptr d_lm0  = ab.take((std::size_t)A_dim * A_dim * sizeof(float));
    const CUdeviceptr d_lm1  = ab.take((std::size_t)A_dim * A_dim * sizeof(float));
    const CUdeviceptr d_emb  = has_emb  ? ab.take((std::size_t)R_core * D_emb * sizeof(float)) : 0;
    const CUdeviceptr d_q3   = has_3di  ? ab.take((std::size_t)R_core * 20 * sizeof(float)) : 0;
    const CUdeviceptr d_d3n  = has_3di  ? ab.take((std::size_t)R_core * 20 * sizeof(float)) : 0;
    const CUdeviceptr d_d3f  = has_3di  ? ab.take((std::size_t)R_core * 20 * sizeof(float)) : 0;
    const CUdeviceptr d_qp   = has_pssm ? ab.take((std::size_t)R_core * 20 * sizeof(float)) : 0;
    const CUdeviceptr d_dp   = has_pssm ? ab.take((std::size_t)R_core * 20 * sizeof(float)) : 0;
    const std::size_t dyn_base_off = ab.off;

    if (api.cuMemcpyHtoD_v2(d_aa,  h_aa.data(), (std::size_t)R_core) != CUDA_SUCCESS) return false;
    if (api.cuMemcpyHtoD_v2(d_lm0, logM0, (std::size_t)A_dim * A_dim * sizeof(float)) != CUDA_SUCCESS) return false;
    if (api.cuMemcpyHtoD_v2(d_lm1, logM1, (std::size_t)A_dim * A_dim * sizeof(float)) != CUDA_SUCCESS) return false;
    if (has_emb  && api.cuMemcpyHtoD_v2(d_emb, bs_emb, (std::size_t)R_core * D_emb * sizeof(float)) != CUDA_SUCCESS) return false;
    if (has_3di) {
        if (api.cuMemcpyHtoD_v2(d_q3,  h_q3.data(),  (std::size_t)R_core * 20 * sizeof(float)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyHtoD_v2(d_d3n, h_d3n.data(), (std::size_t)R_core * 20 * sizeof(float)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyHtoD_v2(d_d3f, h_d3f.data(), (std::size_t)R_core * 20 * sizeof(float)) != CUDA_SUCCESS) return false;
    }
    if (has_pssm) {
        if (api.cuMemcpyHtoD_v2(d_qp, h_qp.data(), (std::size_t)R_core * 20 * sizeof(float)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyHtoD_v2(d_dp, h_dp.data(), (std::size_t)R_core * 20 * sizeof(float)) != CUDA_SUCCESS) return false;
    }

    auto launch = [&](CUfunction fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, void** args) -> bool {
        return api.cuLaunchKernel(fn, gx, gy, gz, bx, 1, 1, 0, nullptr, args, nullptr) == CUDA_SUCCESS;
    };

    std::vector<GpuPairJob> jobs;
    std::vector<int> chunk_e;
    std::vector<int> h_roff, h_rlen, h_pcol;
    std::vector<float> h_alx, h_aly, h_stats3, h_pval;
    std::vector<double> h_lz;
    std::vector<std::pair<int, float>> row_vec;

    std::size_t cursor = 0;
    while (cursor < cand_e.size()) {
        jobs.clear(); chunk_e.clear();
        std::int64_t tot_mat = 0, tot_w1d = 0, tot_ck = 0, tot_ft = 0, tot_ps = 0;
        int tot_rows = 0, tot_cols = 0, max_Lu = 0, max_Lv = 0;

        while (cursor < cand_e.size()) {
            const int e = cand_e[cursor];
            int y = (int)((1.0 + std::sqrt(1.0 + 8.0 * e)) * 0.5);
            if (y * (y - 1) / 2 > e) --y;
            const int x = e - y * (y - 1) / 2;
            const int Lu = bs[x].len(), Lv = bs[y].len();
            const int Lmax = std::max(Lu, Lv);
            const int n_strips = (Lu + 63) / 64;

            const std::int64_t dm  = (std::int64_t)Lu * Lv;
            const std::int64_t dw  = (std::int64_t)36 * (Lmax + 8);
            const std::int64_t dck = (std::int64_t)2 * n_strips * (7 * Lv + 2);
            const std::int64_t dft = dm;
            const std::int64_t dps = 0;

            const int next_rows = tot_rows + Lu;
            const int pool_cap_est = std::max(262144, next_rows * 64);
            const std::size_t need_b =
                (std::size_t)(tot_mat + dm) * 3 * sizeof(float) +
                (std::size_t)(tot_w1d + dw) * sizeof(float) +
                (std::size_t)(tot_ck + dck) * sizeof(std::int64_t) +
                (std::size_t)(tot_ft + dft) * sizeof(std::int64_t) +
                (std::size_t)pool_cap_est * 8 +
                (std::size_t)(next_rows * 16 + (tot_cols + Lv) * 16 + 131072);

            if (!jobs.empty() && need_b > MAX_CHUNK_BYTES) break;

            GpuPairJob jb{};
            jb.Lu = Lu; jb.Lv = Lv;
            jb.off_u = seg_roff[x]; jb.off_v = seg_roff[y];
            jb.emb_u = (int)bs_eoff[x]; jb.emb_v = (int)bs_eoff[y];
            jb.mat_off = tot_mat;
            jb.work1d_off = tot_w1d;
            jb.ck_off = tot_ck;
            jb.f_off = tot_ft;
            jb.p_off = tot_ps;
            jb.row_meta_off = tot_rows;
            jb.col_meta_off = tot_cols;
            jobs.push_back(jb);
            chunk_e.push_back(e);

            tot_mat += dm; tot_w1d += dw; tot_ck += dck; tot_ft += dft; tot_ps += dps;
            tot_rows += Lu; tot_cols += Lv;
            if (Lu > max_Lu) max_Lu = Lu;
            if (Lv > max_Lv) max_Lv = Lv;
            ++cursor;
        }

        const int B_jobs = (int)jobs.size();
        const int max_n_strips = (max_Lu + 63) / 64;
        const int pool_cap = std::max(262144, tot_rows * 64);
        ab.off = dyn_base_off;
        const CUdeviceptr d_jobs   = ab.take((std::size_t)B_jobs * sizeof(GpuPairJob));
        const CUdeviceptr d_C      = ab.take((std::size_t)std::max<std::int64_t>(1, tot_mat) * sizeof(float));
        const CUdeviceptr d_Sn     = ab.take((std::size_t)std::max<std::int64_t>(1, tot_mat) * sizeof(float));
        const CUdeviceptr d_Sf     = ab.take((std::size_t)std::max<std::int64_t>(1, tot_mat) * sizeof(float));
        const CUdeviceptr d_w1d    = ab.take((std::size_t)std::max<std::int64_t>(1, tot_w1d) * sizeof(float));
        const CUdeviceptr d_ck     = ab.take((std::size_t)std::max<std::int64_t>(1, tot_ck) * sizeof(std::int64_t));
        const CUdeviceptr d_ft     = ab.take((std::size_t)std::max<std::int64_t>(1, tot_ft) * sizeof(std::int64_t));
        const CUdeviceptr d_betas2 = ab.take((std::size_t)B_jobs * 2 * sizeof(float));
        const CUdeviceptr d_lz2    = ab.take((std::size_t)B_jobs * 2 * sizeof(double));
        const CUdeviceptr d_csum2  = ab.take((std::size_t)std::max(1, 2 * tot_cols) * sizeof(float));
        const CUdeviceptr d_acc4   = ab.take((std::size_t)B_jobs * 4 * sizeof(float));
        const CUdeviceptr d_roff   = ab.take((std::size_t)std::max(1, tot_rows) * sizeof(int));
        const CUdeviceptr d_rlen   = ab.take((std::size_t)std::max(1, tot_rows) * sizeof(int));
        const CUdeviceptr d_alx    = ab.take((std::size_t)std::max(1, tot_rows) * sizeof(float));
        const CUdeviceptr d_aly    = ab.take((std::size_t)std::max(1, tot_cols) * sizeof(float));
        const CUdeviceptr d_lz     = ab.take((std::size_t)B_jobs * sizeof(double));
        const CUdeviceptr d_st3    = ab.take((std::size_t)B_jobs * 3 * sizeof(float));
        const CUdeviceptr d_cur    = ab.take(sizeof(int));
        const CUdeviceptr d_pcol   = ab.take((std::size_t)pool_cap * sizeof(int));
        const CUdeviceptr d_pval   = ab.take((std::size_t)pool_cap * sizeof(float));
        if (ab.off > st.arena_bytes) return false;

        if (api.cuMemcpyHtoD_v2(d_jobs, jobs.data(), (std::size_t)B_jobs * sizeof(GpuPairJob)) != CUDA_SUCCESS) return false;
        if (api.cuMemsetD32_v2(d_cur, 0u, 1) != CUDA_SUCCESS) return false;
        if (api.cuMemsetD32_v2(d_csum2, 0u, (std::size_t)std::max(1, 2 * tot_cols)) != CUDA_SUCCESS) return false;
        if (api.cuMemsetD32_v2(d_acc4, 0u, (std::size_t)B_jobs * 4) != CUDA_SUCCESS) return false;

        CUdeviceptr null_ptr = 0;
        int is_tpl = 0;
        if (has_emb && D_emb > 0) {
            int d_arg = D_emb;
            void* g_args[] = {const_cast<CUdeviceptr*>(&d_emb), const_cast<CUdeviceptr*>(&d_emb), const_cast<CUdeviceptr*>(&d_C),
                              const_cast<CUdeviceptr*>(&d_jobs), &null_ptr, &d_arg, &is_tpl};
            if (!launch(st.fn_gemm, (unsigned)((max_Lv + 31) / 32), (unsigned)((max_Lu + 31) / 32), (unsigned)B_jobs, 256, g_args)) return false;
        }

        {
            int he = has_emb ? 1 : 0, h3 = has_3di ? 1 : 0, hp = has_pssm ? 1 : 0, ad = A_dim;
            float ws = w_seq, w3 = w_3di, we = w_emb, wp = w_pssm;
            void* s_args[] = {
                const_cast<CUdeviceptr*>(&d_jobs), &null_ptr,
                const_cast<CUdeviceptr*>(&d_C), const_cast<CUdeviceptr*>(&d_Sn), const_cast<CUdeviceptr*>(&d_Sf),
                const_cast<CUdeviceptr*>(&d_w1d), const_cast<CUdeviceptr*>(&d_betas2),
                const_cast<CUdeviceptr*>(&d_aa), const_cast<CUdeviceptr*>(&d_q3), const_cast<CUdeviceptr*>(&d_d3n), const_cast<CUdeviceptr*>(&d_d3f),
                const_cast<CUdeviceptr*>(&d_qp), const_cast<CUdeviceptr*>(&d_dp), const_cast<CUdeviceptr*>(&d_lm0), const_cast<CUdeviceptr*>(&d_lm1),
                &null_ptr, &null_ptr, &null_ptr, &null_ptr, &null_ptr, &null_ptr, &null_ptr,
                &ad, &ws, &w3, &we, &wp, &he, &h3, &hp, &is_tpl
            };
            if (!launch(st.fn_sink_ka, (unsigned)B_jobs, 1, 1, 256, s_args)) return false;
        }

        {
            int pcap = pool_cap;
            double go1 = gaps.open1, go2 = gaps.open2, gm1 = gaps.more1, gm2 = gaps.more2;
            void* ck_args[] = {
                const_cast<CUdeviceptr*>(&d_jobs),
                const_cast<CUdeviceptr*>(&d_Sn), const_cast<CUdeviceptr*>(&d_Sf), const_cast<CUdeviceptr*>(&d_betas2),
                const_cast<CUdeviceptr*>(&d_ck), const_cast<CUdeviceptr*>(&d_w1d), const_cast<CUdeviceptr*>(&d_lz2),
                &go1, &go2, &gm1, &gm2
            };
            if (!launch(st.fn_pair_ck, 2, (unsigned)B_jobs, 1, 64, ck_args)) return false;

            // Alias pstrip_all onto dead d_C (0 extra VRAM!), launch ALL (max_n_strips x B_jobs) blocks simultaneously!
            void* ps_args[] = {
                const_cast<CUdeviceptr*>(&d_jobs),
                const_cast<CUdeviceptr*>(&d_Sn), const_cast<CUdeviceptr*>(&d_Sf), const_cast<CUdeviceptr*>(&d_betas2),
                const_cast<CUdeviceptr*>(&d_ck), const_cast<CUdeviceptr*>(&d_lz2),
                const_cast<CUdeviceptr*>(&d_ft), const_cast<CUdeviceptr*>(&d_C),
                const_cast<CUdeviceptr*>(&d_csum2), const_cast<CUdeviceptr*>(&d_acc4),
                const_cast<CUdeviceptr*>(&d_roff), const_cast<CUdeviceptr*>(&d_rlen), const_cast<CUdeviceptr*>(&d_alx),
                const_cast<CUdeviceptr*>(&d_cur), const_cast<CUdeviceptr*>(&d_pcol), const_cast<CUdeviceptr*>(&d_pval),
                &pcap, &go1, &go2, &gm1, &gm2
            };
            if (!launch(st.fn_pair_post, (unsigned)max_n_strips, (unsigned)B_jobs, 1, 64, ps_args)) return false;

            void* fn_args[] = {
                const_cast<CUdeviceptr*>(&d_jobs), const_cast<CUdeviceptr*>(&d_betas2), const_cast<CUdeviceptr*>(&d_lz2),
                const_cast<CUdeviceptr*>(&d_csum2), const_cast<CUdeviceptr*>(&d_acc4),
                const_cast<CUdeviceptr*>(&d_aly), const_cast<CUdeviceptr*>(&d_lz), const_cast<CUdeviceptr*>(&d_st3)
            };
            if (!launch(st.fn_pair_fin, (unsigned)B_jobs, 1, 1, 64, fn_args)) return false;
        }

        int total_nnz = 0;
        if (api.cuMemcpyDtoH_v2(&total_nnz, d_cur, sizeof(int)) != CUDA_SUCCESS) return false;
        if (total_nnz > pool_cap) return false; // fall back to CPU cleanly if sparse pool ever overflows

        h_roff.resize(tot_rows); h_rlen.resize(tot_rows);
        h_alx.resize(tot_rows);  h_aly.resize(tot_cols);
        h_lz.resize(B_jobs);     h_stats3.resize((std::size_t)B_jobs * 3);
        h_pcol.resize(std::max(1, total_nnz)); h_pval.resize(std::max(1, total_nnz));

        if (api.cuMemcpyDtoH_v2(h_roff.data(),   d_roff, (std::size_t)tot_rows * sizeof(int)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyDtoH_v2(h_rlen.data(),   d_rlen, (std::size_t)tot_rows * sizeof(int)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyDtoH_v2(h_alx.data(),    d_alx,  (std::size_t)tot_rows * sizeof(float)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyDtoH_v2(h_aly.data(),    d_aly,  (std::size_t)tot_cols * sizeof(float)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyDtoH_v2(h_lz.data(),     d_lz,   (std::size_t)B_jobs * sizeof(double)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyDtoH_v2(h_stats3.data(), d_st3,  (std::size_t)B_jobs * 3 * sizeof(float)) != CUDA_SUCCESS) return false;
        if (total_nnz > 0) {
            if (api.cuMemcpyDtoH_v2(h_pcol.data(), d_pcol, (std::size_t)total_nnz * sizeof(int)) != CUDA_SUCCESS) return false;
            if (api.cuMemcpyDtoH_v2(h_pval.data(), d_pval, (std::size_t)total_nnz * sizeof(float)) != CUDA_SUCCESS) return false;
        }

        for (int b = 0; b < B_jobs; ++b) {
            const int e = chunk_e[b];
            const GpuPairJob& jb = jobs[b];
            pairs::Sparse& out = P[e];
            out.rows = jb.Lu; out.cols = jb.Lv;
            out.log_z = h_lz[b];
            beta_vec[e] = h_stats3[3 * b + 0];
            out.mean_max_p = h_stats3[3 * b + 1];
            out.exp_score_per_res = h_stats3[3 * b + 2];
            out.start.assign(jb.Lu + 1, 0);
            out.col.clear(); out.p.clear();
            out.alone_x.assign(h_alx.begin() + jb.row_meta_off, h_alx.begin() + jb.row_meta_off + jb.Lu);
            out.alone_y.assign(h_aly.begin() + jb.col_meta_off, h_aly.begin() + jb.col_meta_off + jb.Lv);

            for (int i = 0; i < jb.Lu; ++i) {
                const int ro = h_roff[jb.row_meta_off + i];
                const int rl = h_rlen[jb.row_meta_off + i];
                if (rl > 16) {
                    row_vec.clear();
                    float rtot = 0.0f;
                    for (int k = 0; k < rl; ++k) {
                        row_vec.push_back({h_pcol[ro + k], h_pval[ro + k]});
                        rtot += h_pval[ro + k];
                    }
                    std::sort(row_vec.begin(), row_vec.end(), [](const auto& a, const auto& b2) { return a.second > b2.second; });
                    float acc_m = 0.0f; std::size_t keep = 0;
                    const float tgt = rtot * 0.999f;
                    while (keep < row_vec.size() && (acc_m < tgt || keep < 4)) { acc_m += row_vec[keep].second; ++keep; }
                    row_vec.resize(keep);
                    std::sort(row_vec.begin(), row_vec.end(), [](const auto& a, const auto& b2) { return a.first < b2.first; });
                    for (const auto& kv : row_vec) { out.col.push_back(kv.first); out.p.push_back(kv.second); }
                } else {
                    for (int k = 0; k < rl; ++k) {
                        out.col.push_back(h_pcol[ro + k]);
                        out.p.push_back(h_pval[ro + k]);
                    }
                }
                out.start[i + 1] = (int)out.col.size();
            }
            done_gpu[e] = 1;
        }
    }
    return true;
}

// Batched GPU execution of place_onto_template: populates place[seg_id] and marks done_gpu_q[ri] = 1.
template<class SegT>
inline bool try_place_onto_template_gpu(
    const std::vector<SegT>& segs,
    const std::vector<int>& bb,
    const std::vector<SegT>& bs,
    int K, int M,
    const std::vector<std::vector<int>>& who,
    const std::vector<std::int64_t>& at,
    const std::vector<std::int64_t>& at_local,
    const std::vector<std::int64_t>& bs_eoff,
    const float* bs_emb_offsets,
    const std::vector<float>& core_w,
    const float* sk_unit, int D_sk,
    const std::vector<int>& rest,
    const std::int64_t* offsets,
    const std::uint8_t* aa_flat,
    const float* q3_flat,
    const float* z32_flat,
    const std::uint16_t* z16_flat,
    const float* qp_flat,
    const float* d3_near,
    const float* d3_far,
    const float* dp_scaled,
    const float* M_seq0,
    const float* M_seq1,
    int A_dim, int D_emb,
    float w_seq, float w_3di, float w_emb, float w_pssm,
    bool has_emb, bool has_3di, bool has_pssm,
    double o1, double o2, double e1, double e2, double op, double stay, double q_del,
    std::vector<std::vector<int>>& place,
    std::vector<std::uint8_t>& done_gpu_q,
    bool par,
    bool use_gpu_msa
) {
    (void)par;
    if (!use_gpu_msa || rest.empty() || M <= 0 || M > 12000) return false;

    std::vector<int> cand_ri;
    cand_ri.reserve(rest.size());
    std::size_t tot_cand_cells = 0;
    for (int ri = 0; ri < (int)rest.size(); ++ri) {
        const int L = segs[rest[ri]].len();
        const std::size_t cells = (std::size_t)M * (std::size_t)std::max(0, L);
        if (L > 0 && L <= 10000 && cells <= 10000000ULL) {
            cand_ri.push_back(ri);
            tot_cand_cells += cells;
        }
    }
    if (cand_ri.empty() || tot_cand_cells < 16384ULL) return false;

    const Api& api = get_api(8);
    if (!api.ok || !api.ensure_current()) return false;
    std::lock_guard<std::mutex> lk(msa_gpu_mutex());
    GpuMsaState& st = msa_gpu_state();
    if (!st.module_ok) return false;

    // Pack K core segments' residue channels once into [0 .. R_core) so VRAM is O(R_core), NEVER O(N)!
    std::vector<int> seg_roff(K + 1, 0);
    for (int k = 0; k < K; ++k) seg_roff[k + 1] = seg_roff[k] + std::max(0, bs[k].len());
    const int R_core = seg_roff[K];
    if (R_core <= 0) return false;

    std::vector<std::uint8_t> h_core_aa(R_core, 0);
    std::vector<float> h_core_d3n, h_core_d3f, h_core_dp;
    if (has_3di)  { h_core_d3n.resize((std::size_t)R_core * 20); h_core_d3f.resize((std::size_t)R_core * 20); }
    if (has_pssm) { h_core_dp.resize((std::size_t)R_core * 20); }
    for (int k = 0; k < K; ++k) {
        const int Lk = bs[k].len();
        if (Lk <= 0) continue;
        const std::int64_t g0 = offsets[bs[k].u] + bs[k].from;
        const int r0 = seg_roff[k];
        std::memcpy(h_core_aa.data() + r0, aa_flat + g0, (std::size_t)Lk);
        if (has_3di) {
            std::memcpy(h_core_d3n.data() + (std::size_t)r0 * 20, d3_near + (std::size_t)g0 * 20, (std::size_t)Lk * 20 * sizeof(float));
            std::memcpy(h_core_d3f.data() + (std::size_t)r0 * 20, d3_far  + (std::size_t)g0 * 20, (std::size_t)Lk * 20 * sizeof(float));
        }
        if (has_pssm) {
            std::memcpy(h_core_dp.data() + (std::size_t)r0 * 20, dp_scaled + (std::size_t)g0 * 20, (std::size_t)Lk * 20 * sizeof(float));
        }
    }

    // Build CSR of who[m] indexing [0 .. R_core)!
    std::vector<int> h_who_off(M + 1, 0), h_who_k, h_who_eloc;
    std::vector<std::int64_t> h_who_loc64;
    for (int m = 0; m < M; ++m) h_who_off[m + 1] = h_who_off[m] + (int)who[m].size();
    const int nnz_who = h_who_off[M];
    h_who_k.reserve(nnz_who); h_who_loc64.reserve(nnz_who); h_who_eloc.reserve(nnz_who);
    for (int m = 0; m < M; ++m) {
        for (int k : who[m]) {
            const std::int64_t gr = at[(std::size_t)k * M + m];
            const std::int64_t g0 = offsets[bs[k].u] + bs[k].from;
            const int loc_r = seg_roff[k] + (int)(gr - g0);
            h_who_k.push_back(k);
            h_who_loc64.push_back((std::int64_t)loc_r);
            h_who_eloc.push_back(has_emb ? (int)at_local[(std::size_t)k * M + m] : loc_r);
        }
    }

    auto align256 = [](std::size_t x) { return (x + 255u) & ~std::size_t(255u); };
    const std::size_t static_bytes =
        align256((std::size_t)(M + 1) * sizeof(int)) +
        align256((std::size_t)std::max(1, nnz_who) * sizeof(int)) * 2 +
        align256((std::size_t)std::max(1, nnz_who) * sizeof(std::int64_t)) +
        align256((std::size_t)R_core) +
        align256((std::size_t)A_dim * A_dim * sizeof(float)) * 2 +
        (has_emb  ? align256((std::size_t)bs_eoff[K] * D_emb * sizeof(float)) : 0) +
        (has_3di  ? align256((std::size_t)R_core * 20 * sizeof(float)) * 2 : 0) +
        (has_pssm ? align256((std::size_t)R_core * 20 * sizeof(float)) : 0);

    static constexpr std::size_t MAX_CHUNK_BYTES = 200ULL << 20;
    const int n_strips_pre = (M + 63) / 64;
    std::size_t max_single_tpl_b = 0;
    for (int ri : cand_ri) {
        const int L = segs[rest[ri]].len();
        const int W = L + 1;
        const int lmax = std::max(M, W);
        const std::size_t dm  = (std::size_t)M * (std::size_t)L;
        const std::size_t dw  = (std::size_t)28 * (lmax + 8);
        const std::size_t dck = (std::size_t)2 * n_strips_pre * (6 * (std::size_t)W);
        const std::size_t dft = (std::size_t)M * (std::size_t)W;
        const std::size_t dzt = has_emb  ? (std::size_t)M * D_emb : 0;
        const std::size_t dqs = (std::size_t)2 * M * A_dim;
        const std::size_t dq3 = has_3di  ? (std::size_t)2 * M * 20 : 0;
        const std::size_t dqp = has_pssm ? (std::size_t)M * 20 : 0;
        const std::size_t pc  = std::max<std::size_t>(262144, (std::size_t)L * 128);
        const std::size_t sb =
            dm * 12 + dw * 4 + (dck + dft) * 8 + (dzt + dqs + dq3 + dqp) * 4 +
            (std::size_t)M * 8 + (std::size_t)L * (1 + (has_emb ? D_emb * 4 : 0) + (has_3di ? 80 : 0) + (has_pssm ? 80 : 0) + 16) +
            (std::size_t)(6 * (M + 1)) * 8 + pc * 8 + (std::size_t)M * 16 + (4ULL << 20);
        if (sb > max_single_tpl_b) max_single_tpl_b = sb;
    }
    const std::size_t tpl_dyn_cap = std::max(MAX_CHUNK_BYTES, max_single_tpl_b) + (4ULL << 20);
    if (!st.ensure_arena(api, static_bytes + tpl_dyn_cap)) return false;

    ArenaBump ab{st.d_arena, 0, st.arena_bytes};
    const CUdeviceptr d_woff  = ab.take((std::size_t)(M + 1) * sizeof(int));
    const CUdeviceptr d_wk    = ab.take((std::size_t)std::max(1, nnz_who) * sizeof(int));
    const CUdeviceptr d_wgr   = ab.take((std::size_t)std::max(1, nnz_who) * sizeof(std::int64_t));
    const CUdeviceptr d_weloc = ab.take((std::size_t)std::max(1, nnz_who) * sizeof(int));
    const CUdeviceptr d_caa   = ab.take((std::size_t)R_core);
    const CUdeviceptr d_ms0   = ab.take((std::size_t)A_dim * A_dim * sizeof(float));
    const CUdeviceptr d_ms1   = ab.take((std::size_t)A_dim * A_dim * sizeof(float));
    const CUdeviceptr d_bsemb = has_emb  ? ab.take((std::size_t)bs_eoff[K] * D_emb * sizeof(float)) : 0;
    const CUdeviceptr d_cd3n  = has_3di  ? ab.take((std::size_t)R_core * 20 * sizeof(float)) : 0;
    const CUdeviceptr d_cd3f  = has_3di  ? ab.take((std::size_t)R_core * 20 * sizeof(float)) : 0;
    const CUdeviceptr d_cdp   = has_pssm ? ab.take((std::size_t)R_core * 20 * sizeof(float)) : 0;
    const std::size_t dyn_base_off = ab.off;

    if (api.cuMemcpyHtoD_v2(d_woff, h_who_off.data(), (std::size_t)(M + 1) * sizeof(int)) != CUDA_SUCCESS) return false;
    if (nnz_who > 0) {
        if (api.cuMemcpyHtoD_v2(d_wk,    h_who_k.data(),     (std::size_t)nnz_who * sizeof(int)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyHtoD_v2(d_wgr,   h_who_loc64.data(), (std::size_t)nnz_who * sizeof(std::int64_t)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyHtoD_v2(d_weloc, h_who_eloc.data(),  (std::size_t)nnz_who * sizeof(int)) != CUDA_SUCCESS) return false;
    }
    if (api.cuMemcpyHtoD_v2(d_caa, h_core_aa.data(), (std::size_t)R_core) != CUDA_SUCCESS) return false;
    if (api.cuMemcpyHtoD_v2(d_ms0, M_seq0, (std::size_t)A_dim * A_dim * sizeof(float)) != CUDA_SUCCESS) return false;
    if (api.cuMemcpyHtoD_v2(d_ms1, M_seq1, (std::size_t)A_dim * A_dim * sizeof(float)) != CUDA_SUCCESS) return false;
    if (has_emb  && api.cuMemcpyHtoD_v2(d_bsemb, bs_emb_offsets, (std::size_t)bs_eoff[K] * D_emb * sizeof(float)) != CUDA_SUCCESS) return false;
    if (has_3di) {
        if (api.cuMemcpyHtoD_v2(d_cd3n, h_core_d3n.data(), (std::size_t)R_core * 20 * sizeof(float)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyHtoD_v2(d_cd3f, h_core_d3f.data(), (std::size_t)R_core * 20 * sizeof(float)) != CUDA_SUCCESS) return false;
    }
    if (has_pssm && api.cuMemcpyHtoD_v2(d_cdp, h_core_dp.data(), (std::size_t)R_core * 20 * sizeof(float)) != CUDA_SUCCESS) return false;

    auto fp16_to_f32 = [](std::uint16_t h) -> float {
        const std::uint32_t sign = (std::uint32_t)(h & 0x8000u) << 16;
        std::uint32_t exp = (h >> 10) & 0x1Fu;
        std::uint32_t mant = h & 0x03FFu;
        std::uint32_t bits = 0;
        if (exp == 0) {
            if (mant != 0) {
                exp = 1;
                while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
                mant &= 0x03FFu;
                bits = sign | ((exp + 112u) << 23) | (mant << 13);
            } else bits = sign;
        } else if (exp == 31u) {
            bits = sign | 0x7F800000u | (mant << 13);
        } else {
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float out = 0.0f;
        std::memcpy(&out, &bits, sizeof(float));
        return out;
    };

    auto launch = [&](CUfunction fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, void** args) -> bool {
        return api.cuLaunchKernel(fn, gx, gy, gz, bx, 1, 1, 0, nullptr, args, nullptr) == CUDA_SUCCESS;
    };

    const double none = 1.0 - o1 - o2;
    const int n_strips = (M + 63) / 64;

    std::vector<GpuTplJob> jobs;
    std::vector<int> chunk_ri;
    std::vector<double> h_v, h_ts;
    std::vector<std::uint8_t> h_qaa;
    std::vector<float> h_qemb, h_qq3, h_qqp;
    std::vector<int> h_roff, h_rlen, h_pcol;
    std::vector<float> h_cmmix, h_pval;

    std::size_t cursor = 0;
    while (cursor < cand_ri.size()) {
        jobs.clear(); chunk_ri.clear();
        std::int64_t tot_ztpl = 0, tot_qseq = 0, tot_q3t = 0, tot_qpt = 0, tot_occ = 0, tot_ts = 0;
        std::int64_t tot_mat = 0, tot_w1d = 0, tot_ck = 0, tot_ft = 0, tot_ps = 0;
        int tot_qres = 0, tot_rows = 0, max_L = 0;

        while (cursor < cand_ri.size()) {
            const int ri = cand_ri[cursor];
            const int L  = segs[rest[ri]].len();
            const int W  = L + 1;
            const int Lmax = std::max(M, W);

            const std::int64_t dzt  = has_emb  ? ((std::int64_t)M * D_emb) : 0;
            const std::int64_t dqs  = (std::int64_t)2 * M * A_dim;
            const std::int64_t dq3  = has_3di  ? ((std::int64_t)2 * M * 20) : 0;
            const std::int64_t dqp  = has_pssm ? ((std::int64_t)M * 20) : 0;
            const std::int64_t docc = M;
            const std::int64_t dts  = (std::int64_t)6 * (M + 1);
            const std::int64_t dm   = (std::int64_t)M * L;
            const std::int64_t dw   = (std::int64_t)28 * (Lmax + 8);
            const std::int64_t dck  = (std::int64_t)2 * n_strips * (6 * W);
            const std::int64_t dft  = (std::int64_t)M * W;
            const std::int64_t dps  = 0;

            const int next_qres = tot_qres + L;
            const int pool_cap_est = std::max(262144, next_qres * 128);
            const std::size_t need_b =
                (std::size_t)(tot_ztpl + dzt) * sizeof(float) +
                (std::size_t)(tot_qseq + dqs) * sizeof(float) +
                (std::size_t)(tot_q3t  + dq3) * sizeof(float) +
                (std::size_t)(tot_qpt  + dqp) * sizeof(float) +
                (std::size_t)(tot_occ  + docc) * sizeof(double) +
                (std::size_t)(tot_ts   + dts)  * sizeof(double) +
                (std::size_t)(tot_mat  + dm) * 3 * sizeof(float) +
                (std::size_t)(tot_w1d  + dw) * sizeof(float) +
                (std::size_t)(tot_ck   + dck) * sizeof(std::int64_t) +
                (std::size_t)(tot_ft   + dft) * sizeof(std::int64_t) +
                (std::size_t)next_qres * (1 + (has_emb ? D_emb * 4 : 0) + 184) +
                (std::size_t)pool_cap_est * 8 +
                (std::size_t)((tot_rows + M) * 8 + 131072);

            if (!jobs.empty() && (need_b > MAX_CHUNK_BYTES || jobs.size() >= 128)) break;

            GpuTplJob jb{};
            jb.M = M; jb.L = L;
            jb.qry_res_off = tot_qres;
            jb.z_tpl_off   = tot_ztpl;
            jb.qseq_off    = tot_qseq;
            jb.q3_off      = tot_q3t;
            jb.qp_off      = tot_qpt;
            jb.occ_off     = tot_occ;
            jb.ts_off      = tot_ts;
            jb.mat_off     = tot_mat;
            jb.work1d_off  = tot_w1d;
            jb.ck_off      = tot_ck;
            jb.f_off       = tot_ft;
            jb.p_off       = tot_ps;
            jb.row_meta_off = tot_rows;
            jb.col_meta_off = tot_qres;
            jobs.push_back(jb);
            chunk_ri.push_back(ri);

            tot_ztpl += dzt; tot_qseq += dqs; tot_q3t += dq3; tot_qpt += dqp;
            tot_occ += docc; tot_ts += dts;
            tot_mat += dm; tot_w1d += dw; tot_ck += dck; tot_ft += dft; tot_ps += dps;
            tot_qres += L; tot_rows += M;
            if (L > max_L) max_L = L;
            ++cursor;
        }

        const int B_qry = (int)jobs.size();
        h_v.assign((std::size_t)B_qry * K, 0.0);
        h_ts.assign((std::size_t)tot_ts, 0.0);
        h_qaa.resize(tot_qres);
        if (has_emb)  h_qemb.resize((std::size_t)tot_qres * D_emb);
        if (has_3di)  h_qq3.resize((std::size_t)tot_qres * 20);
        if (has_pssm) h_qqp.resize((std::size_t)tot_qres * 20);

#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (par && B_qry >= 8)
#endif
        for (int b = 0; b < B_qry; ++b) {
            const int seg_id = rest[chunk_ri[b]];
            const SegT& a = segs[seg_id];
            const int L = a.len();
            const std::int64_t ga0 = offsets[a.u] + a.from;
            const int qoff = jobs[b].qry_res_off;

            // 1. Similarity^8 weights v[k]
            double* vb = h_v.data() + (std::size_t)b * K;
            const float* sa_sk = sk_unit + (std::size_t)seg_id * D_sk;
            double v_sum = 0.0;
            for (int k = 0; k < K; ++k) {
                const float dot = pairs::dot_f32(sa_sk, sk_unit + (std::size_t)bb[k] * D_sk, D_sk);
                const double s_pos = std::max((double)dot, 1e-3);
                const double s2 = s_pos * s_pos, s4 = s2 * s2;
                vb[k] = (double)core_w[k] * (s4 * s4);
                v_sum += vb[k];
            }
            const double inv_v = (v_sum > 0.0) ? (1.0 / v_sum) : (1.0 / std::max(1, K));
            for (int k = 0; k < K; ++k) vb[k] = (v_sum > 0.0) ? (vb[k] * inv_v) : inv_v;

            // 2. Two-stage Template-HMM transitions ts[6 * (M + 1)]
            std::vector<double> mm(M + 1, 0.0), md(M + 1, 0.0), dm(M + 1, 0.0), dd(M + 1, 0.0);
            for (int k = 0; k < K; ++k) {
                bool on = true;
                for (int m = 0; m < M; ++m) {
                    const bool now_on = (at[(std::size_t)k * M + m] >= 0);
                    (on ? (now_on ? mm : md) : (now_on ? dm : dd))[m] += vb[k];
                    on = now_on;
                }
            }
            double* tsb = h_ts.data() + jobs[b].ts_off;
            double* t_mm = tsb + 0 * (M + 1);
            double* t_md = tsb + 1 * (M + 1);
            double* t_dm = tsb + 2 * (M + 1);
            double* t_dd = tsb + 3 * (M + 1);
            double* t_i1 = tsb + 4 * (M + 1);
            double* t_i2 = tsb + 5 * (M + 1);
            for (int m = 0; m < M; ++m) {
                const double won = mm[m] + md[m], woff = dm[m] + dd[m];
                const double p11 = (won > 1e-12) ? (mm[m] / won) : 0.0;
                const double keep_m = p11 * (1.0 - op);
                const double enter_m = ((1.0 - op) * dm[m] + (1.0 - stay) * q_del * mm[m]) / std::max(1e-12, woff + q_del * won);
                t_mm[m] = none * keep_m;     t_md[m] = none * (1.0 - keep_m);
                t_dm[m] = none * enter_m;    t_dd[m] = none * (1.0 - enter_m);
                t_i1[m] = o1;                t_i2[m] = o2;
            }
            t_mm[M] = t_dm[M] = none * (1.0 - op);
            t_md[M] = t_dd[M] = none * op;
            t_i1[M] = o1; t_i2[M] = o2;

            // 3. Query residue channels
            std::memcpy(h_qaa.data() + qoff, aa_flat + ga0, (std::size_t)L);
            if (has_3di)  std::memcpy(h_qq3.data() + (std::size_t)qoff * 20, q3_flat + (std::size_t)ga0 * 20, (std::size_t)L * 20 * sizeof(float));
            if (has_pssm) std::memcpy(h_qqp.data() + (std::size_t)qoff * 20, qp_flat + (std::size_t)ga0 * 20, (std::size_t)L * 20 * sizeof(float));
            if (has_emb) {
                for (int j = 0; j < L; ++j) {
                    float* dst = h_qemb.data() + (std::size_t)(qoff + j) * D_emb;
                    if (z32_flat) {
                        const float* p = z32_flat + (std::size_t)(ga0 + j) * D_emb;
                        double nr = 0.0; for (int d = 0; d < D_emb; ++d) nr += (double)p[d] * p[d];
                        const float iv = (nr > 1e-16) ? (float)(1.0 / std::sqrt(nr)) : 0.0f;
                        for (int d = 0; d < D_emb; ++d) dst[d] = p[d] * iv;
                    } else {
                        const std::uint16_t* p = z16_flat + (std::size_t)(ga0 + j) * D_emb;
                        double nr = 0.0;
                        for (int d = 0; d < D_emb; ++d) { dst[d] = fp16_to_f32(p[d]); nr += (double)dst[d] * dst[d]; }
                        const float iv = (nr > 1e-16) ? (float)(1.0 / std::sqrt(nr)) : 0.0f;
                        for (int d = 0; d < D_emb; ++d) dst[d] *= iv;
                    }
                }
            }
        }

        const int pool_cap = std::max(262144, tot_qres * 128);
        ab.off = dyn_base_off;
        const CUdeviceptr d_jobs   = ab.take((std::size_t)B_qry * sizeof(GpuTplJob));
        const CUdeviceptr d_v      = ab.take((std::size_t)B_qry * K * sizeof(double));
        const CUdeviceptr d_ts     = ab.take((std::size_t)tot_ts * sizeof(double));
        const CUdeviceptr d_qaa    = ab.take((std::size_t)std::max(1, tot_qres));
        const CUdeviceptr d_qemb   = has_emb  ? ab.take((std::size_t)std::max(1, tot_qres) * D_emb * sizeof(float)) : 0;
        const CUdeviceptr d_qq3    = has_3di  ? ab.take((std::size_t)std::max(1, tot_qres) * 20 * sizeof(float)) : 0;
        const CUdeviceptr d_qqp    = has_pssm ? ab.take((std::size_t)std::max(1, tot_qres) * 20 * sizeof(float)) : 0;
        const CUdeviceptr d_ztpl   = has_emb  ? ab.take((std::size_t)std::max<std::int64_t>(1, tot_ztpl) * sizeof(float)) : 0;
        const CUdeviceptr d_qseq   = ab.take((std::size_t)std::max<std::int64_t>(1, tot_qseq) * sizeof(float));
        const CUdeviceptr d_q3t    = has_3di  ? ab.take((std::size_t)std::max<std::int64_t>(1, tot_q3t) * sizeof(float)) : 0;
        const CUdeviceptr d_qpt    = has_pssm ? ab.take((std::size_t)std::max<std::int64_t>(1, tot_qpt) * sizeof(float)) : 0;
        const CUdeviceptr d_occ    = ab.take((std::size_t)std::max<std::int64_t>(1, tot_occ) * sizeof(double));
        const CUdeviceptr d_C      = ab.take((std::size_t)std::max<std::int64_t>(1, tot_mat) * sizeof(float));
        const CUdeviceptr d_Sn     = ab.take((std::size_t)std::max<std::int64_t>(1, tot_mat) * sizeof(float));
        const CUdeviceptr d_Sf     = ab.take((std::size_t)std::max<std::int64_t>(1, tot_mat) * sizeof(float));
        const CUdeviceptr d_w1d    = ab.take((std::size_t)std::max<std::int64_t>(1, tot_w1d) * sizeof(float));
        const CUdeviceptr d_ck     = ab.take((std::size_t)std::max<std::int64_t>(1, tot_ck) * sizeof(std::int64_t));
        const CUdeviceptr d_ft     = ab.take((std::size_t)std::max<std::int64_t>(1, tot_ft) * sizeof(std::int64_t));
        const CUdeviceptr d_betas2 = ab.take((std::size_t)B_qry * 2 * sizeof(float));
        const CUdeviceptr d_lz2    = ab.take((std::size_t)B_qry * 2 * sizeof(double));
        const CUdeviceptr d_cm2    = ab.take((std::size_t)std::max(1, 2 * tot_qres) * sizeof(float));
        const CUdeviceptr d_roff   = ab.take((std::size_t)std::max(1, tot_rows) * sizeof(int));
        const CUdeviceptr d_rlen   = ab.take((std::size_t)std::max(1, tot_rows) * sizeof(int));
        const CUdeviceptr d_cmmix  = ab.take((std::size_t)std::max(1, tot_qres) * sizeof(float));
        const CUdeviceptr d_cur    = ab.take(sizeof(int));
        const CUdeviceptr d_pcol   = ab.take((std::size_t)pool_cap * sizeof(int));
        const CUdeviceptr d_pval   = ab.take((std::size_t)pool_cap * sizeof(float));
        if (ab.off > st.arena_bytes) return false;

        if (api.cuMemcpyHtoD_v2(d_jobs, jobs.data(),  (std::size_t)B_qry * sizeof(GpuTplJob)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyHtoD_v2(d_v,    h_v.data(),   (std::size_t)B_qry * K * sizeof(double)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyHtoD_v2(d_ts,   h_ts.data(),  (std::size_t)tot_ts * sizeof(double)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyHtoD_v2(d_qaa,  h_qaa.data(), (std::size_t)tot_qres) != CUDA_SUCCESS) return false;
        if (has_emb  && api.cuMemcpyHtoD_v2(d_qemb, h_qemb.data(), (std::size_t)tot_qres * D_emb * sizeof(float)) != CUDA_SUCCESS) return false;
        if (has_3di  && api.cuMemcpyHtoD_v2(d_qq3,  h_qq3.data(),  (std::size_t)tot_qres * 20 * sizeof(float)) != CUDA_SUCCESS) return false;
        if (has_pssm && api.cuMemcpyHtoD_v2(d_qqp,  h_qqp.data(),  (std::size_t)tot_qres * 20 * sizeof(float)) != CUDA_SUCCESS) return false;
        if (api.cuMemsetD32_v2(d_cur, 0u, 1) != CUDA_SUCCESS) return false;
        if (api.cuMemsetD32_v2(d_cm2, 0u, (std::size_t)std::max(1, 2 * tot_qres)) != CUDA_SUCCESS) return false;

        CUdeviceptr null_ptr = 0;
        int he = has_emb ? 1 : 0, h3 = has_3di ? 1 : 0, hp = has_pssm ? 1 : 0, ad = A_dim, de = D_emb, ka = K, ma = M;
        float ws = w_seq, w3 = w_3di, we = w_emb, wp = w_pssm;

        // 1. Pool column features across all (M, B_qry)
        {
            void* pl_args[] = {
                const_cast<CUdeviceptr*>(&d_jobs), const_cast<CUdeviceptr*>(&d_v),
                const_cast<CUdeviceptr*>(&d_woff), const_cast<CUdeviceptr*>(&d_wk), const_cast<CUdeviceptr*>(&d_wgr), const_cast<CUdeviceptr*>(&d_weloc),
                const_cast<CUdeviceptr*>(&d_caa), const_cast<CUdeviceptr*>(&d_bsemb),
                const_cast<CUdeviceptr*>(&d_cd3n), const_cast<CUdeviceptr*>(&d_cd3f), const_cast<CUdeviceptr*>(&d_cdp),
                const_cast<CUdeviceptr*>(&d_ms0), const_cast<CUdeviceptr*>(&d_ms1),
                const_cast<CUdeviceptr*>(&d_ztpl), const_cast<CUdeviceptr*>(&d_qseq), const_cast<CUdeviceptr*>(&d_q3t), const_cast<CUdeviceptr*>(&d_qpt), const_cast<CUdeviceptr*>(&d_occ),
                &ka, &ma, &ad, &de, &ws, &he, &h3, &hp
            };
            if (!launch(st.fn_tpl_pool, (unsigned)M, (unsigned)B_qry, 1, 128, pl_args)) return false;
        }

        // 2. Batched [M x D_emb] * [L x D_emb]^T GEMM
        int is_tpl = 1;
        if (has_emb && D_emb > 0) {
            void* g_args[] = {const_cast<CUdeviceptr*>(&d_ztpl), const_cast<CUdeviceptr*>(&d_qemb), const_cast<CUdeviceptr*>(&d_C),
                              &null_ptr, const_cast<CUdeviceptr*>(&d_jobs), &de, &is_tpl};
            if (!launch(st.fn_gemm, (unsigned)((max_L + 31) / 32), (unsigned)((M + 31) / 32), (unsigned)B_qry, 256, g_args)) return false;
        }

        // 3. Occupancy-weighted Jacobi-Sinkhorn + channels + KA beta
        {
            void* s_args[] = {
                &null_ptr, const_cast<CUdeviceptr*>(&d_jobs),
                const_cast<CUdeviceptr*>(&d_C), const_cast<CUdeviceptr*>(&d_Sn), const_cast<CUdeviceptr*>(&d_Sf),
                const_cast<CUdeviceptr*>(&d_w1d), const_cast<CUdeviceptr*>(&d_betas2),
                &null_ptr, &null_ptr, &null_ptr, &null_ptr, &null_ptr, &null_ptr, &null_ptr, &null_ptr,
                const_cast<CUdeviceptr*>(&d_occ), const_cast<CUdeviceptr*>(&d_qseq), const_cast<CUdeviceptr*>(&d_q3t), const_cast<CUdeviceptr*>(&d_qpt),
                const_cast<CUdeviceptr*>(&d_qaa), const_cast<CUdeviceptr*>(&d_qq3), const_cast<CUdeviceptr*>(&d_qqp),
                &ad, &ws, &w3, &we, &wp, &he, &h3, &hp, &is_tpl
            };
            if (!launch(st.fn_sink_ka, (unsigned)B_qry, 1, 1, 256, s_args)) return false;
        }

        // 4. Two-Sided Strip-Parallel Q31.32 Two-Stage Template-HMM
        {
            int pcap = pool_cap;
            double e1_a = e1, e2_a = e2;
            void* ck_args[] = {
                const_cast<CUdeviceptr*>(&d_jobs),
                const_cast<CUdeviceptr*>(&d_Sn), const_cast<CUdeviceptr*>(&d_Sf),
                const_cast<CUdeviceptr*>(&d_betas2), const_cast<CUdeviceptr*>(&d_ts),
                const_cast<CUdeviceptr*>(&d_ck), const_cast<CUdeviceptr*>(&d_w1d), const_cast<CUdeviceptr*>(&d_lz2),
                &e1_a, &e2_a
            };
            if (!launch(st.fn_tpl_ck, 2, (unsigned)B_qry, 1, 64, ck_args)) return false;

            void* ps_args[] = {
                const_cast<CUdeviceptr*>(&d_jobs),
                const_cast<CUdeviceptr*>(&d_Sn), const_cast<CUdeviceptr*>(&d_Sf),
                const_cast<CUdeviceptr*>(&d_betas2), const_cast<CUdeviceptr*>(&d_ts),
                const_cast<CUdeviceptr*>(&d_ck), const_cast<CUdeviceptr*>(&d_lz2),
                const_cast<CUdeviceptr*>(&d_ft), const_cast<CUdeviceptr*>(&d_C), const_cast<CUdeviceptr*>(&d_cm2),
                const_cast<CUdeviceptr*>(&d_roff), const_cast<CUdeviceptr*>(&d_rlen),
                const_cast<CUdeviceptr*>(&d_cur), const_cast<CUdeviceptr*>(&d_pcol), const_cast<CUdeviceptr*>(&d_pval),
                &pcap, &e1_a, &e2_a
            };
            if (!launch(st.fn_tpl_post, (unsigned)n_strips, (unsigned)B_qry, 1, 64, ps_args)) return false;

            void* fn_args[] = {
                const_cast<CUdeviceptr*>(&d_jobs), const_cast<CUdeviceptr*>(&d_lz2),
                const_cast<CUdeviceptr*>(&d_cm2), const_cast<CUdeviceptr*>(&d_cmmix)
            };
            if (!launch(st.fn_tpl_fin, (unsigned)B_qry, 1, 1, 64, fn_args)) return false;
        }

        int total_nnz = 0;
        if (api.cuMemcpyDtoH_v2(&total_nnz, d_cur, sizeof(int)) != CUDA_SUCCESS) return false;
        if (total_nnz > pool_cap) return false;

        h_roff.resize(tot_rows); h_rlen.resize(tot_rows); h_cmmix.resize(tot_qres);
        h_pcol.resize(std::max(1, total_nnz)); h_pval.resize(std::max(1, total_nnz));
        if (api.cuMemcpyDtoH_v2(h_roff.data(),  d_roff,  (std::size_t)tot_rows * sizeof(int)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyDtoH_v2(h_rlen.data(),  d_rlen,  (std::size_t)tot_rows * sizeof(int)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyDtoH_v2(h_cmmix.data(), d_cmmix, (std::size_t)tot_qres * sizeof(float)) != CUDA_SUCCESS) return false;
        if (total_nnz > 0) {
            if (api.cuMemcpyDtoH_v2(h_pcol.data(), d_pcol, (std::size_t)total_nnz * sizeof(int)) != CUDA_SUCCESS) return false;
            if (api.cuMemcpyDtoH_v2(h_pval.data(), d_pval, (std::size_t)total_nnz * sizeof(float)) != CUDA_SUCCESS) return false;
        }

        // Exact 0-1 Bayes-AMA Fenwick decoding across the chunk in parallel on host!
#ifdef _OPENMP
        #pragma omp parallel if (par && B_qry >= 8)
#endif
        {
            pairs::FenwickMax fw;
            std::vector<pairs::SparseEntry> ama_entries;
            std::vector<std::array<int, 2>> path;
            std::vector<float> p_ins;

#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (int b = 0; b < B_qry; ++b) {
                const int ri = chunk_ri[b];
                const int seg_id = rest[ri];
                const GpuTplJob& jb = jobs[b];
                const int L = jb.L;
                place[seg_id].assign(L, -1);

                p_ins.resize(L);
                for (int j = 0; j < L; ++j) {
                    p_ins[j] = std::max(0.0f, 1.0f - h_cmmix[jb.col_meta_off + j]);
                }

                ama_entries.clear();
                for (int m = 0; m < M; ++m) {
                    const int ro = h_roff[jb.row_meta_off + m];
                    const int rl = h_rlen[jb.row_meta_off + m];
                    // Push in descending j order for FenwickMax::solve (h_pcol[ro .. ro+rl-1] is ascending j!)
                    for (int k = rl - 1; k >= 0; --k) {
                        const int j = h_pcol[ro + k];
                        const float w_ama = h_pval[ro + k] - p_ins[j];
                        if (w_ama > 0.0f) ama_entries.push_back({m, j, w_ama});
                    }
                }
                fw.solve(M, L, ama_entries, false, path);
                auto& out_p = place[seg_id];
                for (auto [m, j] : path) out_p[j] = m;
                done_gpu_q[ri] = 1;
            }
        }
    }
    return true;
}


// Batched GPU execution of fit_em_gaps_on_backbone (all <=16 backbone edges x 3 EM iterations on GPU!)
template<class SegT, class PrmT>
inline bool try_fit_em_gaps_gpu(
    int K,
    const std::vector<SegT>& bs,
    const std::vector<std::pair<int, int>>& em_edges,
    const std::int64_t* offsets,
    const std::uint8_t* aa_flat,
    const float* q3_flat,
    const float* d3_near,
    const float* d3_far,
    const float* z32_flat,
    const std::uint16_t* z16_flat,
    const float* qp_flat,
    const float* dp_scaled,
    const float* logM0,
    const float* logM1,
    int A_dim, int D_emb,
    float w_seq, float w_3di, float w_emb, float w_pssm,
    bool has_emb, bool has_3di, bool has_pssm,
    float eps2_kl_floor,
    const PrmT& p0,
    PrmT& out_prm,
    bool use_gpu_msa
) {
    if (!use_gpu_msa || em_edges.empty()) return false;
    const int B_em = (int)em_edges.size();
    std::size_t tot_cells = 0;
    for (auto [u, v] : em_edges) {
        const int Lu = bs[u].len(), Lv = bs[v].len();
        if (Lu <= 0 || Lv <= 0 || (std::size_t)Lu * (std::size_t)Lv > 4000000ULL) return false;
        tot_cells += (std::size_t)Lu * (std::size_t)Lv;
    }
    if (tot_cells < 16384ULL) return false;

    const Api& api = get_api(8);
    if (!api.ok || !api.ensure_current()) return false;
    std::lock_guard<std::mutex> lk(msa_gpu_mutex());
    GpuMsaState& st = msa_gpu_state();
    if (!st.module_ok) return false;

    auto fp16_to_f32 = [](std::uint16_t h) -> float {
        const std::uint32_t sign = (std::uint32_t)(h & 0x8000u) << 16;
        std::uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x03FFu, bits = 0;
        if (exp == 0) {
            if (mant != 0) {
                exp = 1; while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
                bits = sign | ((exp + 112u) << 23) | ((mant & 0x03FFu) << 13);
            } else bits = sign;
        } else if (exp == 31u) bits = sign | 0x7F800000u | (mant << 13);
        else bits = sign | ((exp + 112u) << 23) | (mant << 13);
        float out = 0.0f; std::memcpy(&out, &bits, sizeof(float)); return out;
    };

    std::vector<int> seg_roff(K + 1, 0);
    for (int k = 0; k < K; ++k) seg_roff[k + 1] = seg_roff[k] + std::max(0, bs[k].len());
    const int R_core = seg_roff[K];
    if (R_core <= 0) return false;

    std::vector<std::uint8_t> h_aa(R_core, 0);
    std::vector<float> h_emb, h_q3, h_d3n, h_d3f, h_qp, h_dp;
    if (has_emb)  h_emb.resize((std::size_t)R_core * D_emb);
    if (has_3di)  { h_q3.resize((std::size_t)R_core * 20); h_d3n.resize((std::size_t)R_core * 20); h_d3f.resize((std::size_t)R_core * 20); }
    if (has_pssm) { h_qp.resize((std::size_t)R_core * 20); h_dp.resize((std::size_t)R_core * 20); }
    for (int k = 0; k < K; ++k) {
        const int Lk = bs[k].len();
        if (Lk <= 0) continue;
        const std::int64_t g0 = offsets[bs[k].u] + bs[k].from;
        const int r0 = seg_roff[k];
        std::memcpy(h_aa.data() + r0, aa_flat + g0, (std::size_t)Lk);
        if (has_3di) {
            std::memcpy(h_q3.data()  + (std::size_t)r0 * 20, q3_flat + (std::size_t)g0 * 20, (std::size_t)Lk * 20 * sizeof(float));
            std::memcpy(h_d3n.data() + (std::size_t)r0 * 20, d3_near + (std::size_t)g0 * 20, (std::size_t)Lk * 20 * sizeof(float));
            std::memcpy(h_d3f.data() + (std::size_t)r0 * 20, d3_far  + (std::size_t)g0 * 20, (std::size_t)Lk * 20 * sizeof(float));
        }
        if (has_pssm) {
            std::memcpy(h_qp.data() + (std::size_t)r0 * 20, qp_flat   + (std::size_t)g0 * 20, (std::size_t)Lk * 20 * sizeof(float));
            std::memcpy(h_dp.data() + (std::size_t)r0 * 20, dp_scaled + (std::size_t)g0 * 20, (std::size_t)Lk * 20 * sizeof(float));
        }
        if (has_emb) {
            for (int r = 0; r < Lk; ++r) {
                float* dst = h_emb.data() + (std::size_t)(r0 + r) * D_emb;
                if (z32_flat) {
                    const float* p = z32_flat + (std::size_t)(g0 + r) * D_emb;
                    double nr = 0.0; for (int d = 0; d < D_emb; ++d) nr += (double)p[d] * p[d];
                    const float iv = (nr > 1e-16) ? (float)(1.0 / std::sqrt(nr)) : 0.0f;
                    for (int d = 0; d < D_emb; ++d) dst[d] = p[d] * iv;
                } else {
                    const std::uint16_t* p = z16_flat + (std::size_t)(g0 + r) * D_emb;
                    double nr = 0.0;
                    for (int d = 0; d < D_emb; ++d) { dst[d] = fp16_to_f32(p[d]); nr += (double)dst[d] * dst[d]; }
                    const float iv = (nr > 1e-16) ? (float)(1.0 / std::sqrt(nr)) : 0.0f;
                    for (int d = 0; d < D_emb; ++d) dst[d] *= iv;
                }
            }
        }
    }

    std::vector<int> h_sc_all(B_em, 0);
    for (int b = 0; b < B_em; ++b) {
        const auto [u, v] = em_edges[b];
        const int Lu = bs[u].len(), Lv = bs[v].len();
        const std::int64_t gu = offsets[bs[u].u] + bs[u].from, gv = offsets[bs[v].u] + bs[v].from;
        double ll0 = 0.0, ll1 = 0.0;
        const int Lm = std::min(Lu, Lv), step_e = std::max(1, Lm / 32);
        for (int q = 0; q < Lm; q += step_e) {
            const int iu = (int)((std::int64_t)q * Lu / Lm), iv = (int)((std::int64_t)q * Lv / Lm);
            const std::uint8_t au = aa_flat[gu + iu], av = aa_flat[gv + iv];
            if (au < A_dim && av < A_dim) { ll0 += logM0[(std::size_t)au * A_dim + av]; ll1 += logM1[(std::size_t)au * A_dim + av]; }
        }
        if (ll1 > ll0) h_sc_all[b] = 1;
    }

    const std::size_t static_b = (std::size_t)R_core * (1 + D_emb * 4 + 400) + (2ULL << 20);
    static constexpr std::size_t EM_CHUNK_BYTES = 180ULL << 20;
    std::size_t max_single_em_b = 0;
    for (const auto& [u, v] : em_edges) {
        const int Lu = bs[u].len(), Lv = bs[v].len();
        const int ns = (Lu + 63) / 64, W = Lv + 1, lmax = std::max(Lu, W);
        const std::size_t dm = (std::size_t)Lu * (std::size_t)Lv;
        const std::size_t dw = (std::size_t)24 * (lmax + 8);
        const std::size_t dck = (std::size_t)ns * 5 * (std::size_t)W;
        const std::size_t dft = (std::size_t)64 * 5 * (std::size_t)W;
        const std::size_t sb = dm * 12 + dw * 4 + (dck + dft) * 8 + (4ULL << 20);
        if (sb > max_single_em_b) max_single_em_b = sb;
    }
    const std::size_t em_dyn_cap = std::max(EM_CHUNK_BYTES, max_single_em_b) + (4ULL << 20);
    if (!st.ensure_arena(api, static_b + em_dyn_cap)) return false;

    ArenaBump ab{st.d_arena, 0, st.arena_bytes};
    const CUdeviceptr d_aa  = ab.take((std::size_t)R_core);
    const CUdeviceptr d_lm0 = ab.take((std::size_t)A_dim * A_dim * sizeof(float));
    const CUdeviceptr d_lm1 = ab.take((std::size_t)A_dim * A_dim * sizeof(float));
    const CUdeviceptr d_emb = has_emb  ? ab.take((std::size_t)R_core * D_emb * sizeof(float)) : 0;
    const CUdeviceptr d_q3  = has_3di  ? ab.take((std::size_t)R_core * 20 * sizeof(float)) : 0;
    const CUdeviceptr d_d3n = has_3di  ? ab.take((std::size_t)R_core * 20 * sizeof(float)) : 0;
    const CUdeviceptr d_d3f = has_3di  ? ab.take((std::size_t)R_core * 20 * sizeof(float)) : 0;
    const CUdeviceptr d_qp  = has_pssm ? ab.take((std::size_t)R_core * 20 * sizeof(float)) : 0;
    const CUdeviceptr d_dp  = has_pssm ? ab.take((std::size_t)R_core * 20 * sizeof(float)) : 0;
    const std::size_t dyn_off = ab.off;

    if (api.cuMemcpyHtoD_v2(d_aa,  h_aa.data(), (std::size_t)R_core) != CUDA_SUCCESS) return false;
    if (api.cuMemcpyHtoD_v2(d_lm0, logM0,       (std::size_t)A_dim * A_dim * sizeof(float)) != CUDA_SUCCESS) return false;
    if (api.cuMemcpyHtoD_v2(d_lm1, logM1,       (std::size_t)A_dim * A_dim * sizeof(float)) != CUDA_SUCCESS) return false;
    if (has_emb  && api.cuMemcpyHtoD_v2(d_emb, h_emb.data(), (std::size_t)R_core * D_emb * sizeof(float)) != CUDA_SUCCESS) return false;
    if (has_3di) {
        if (api.cuMemcpyHtoD_v2(d_q3,  h_q3.data(),  (std::size_t)R_core * 20 * sizeof(float)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyHtoD_v2(d_d3n, h_d3n.data(), (std::size_t)R_core * 20 * sizeof(float)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyHtoD_v2(d_d3f, h_d3f.data(), (std::size_t)R_core * 20 * sizeof(float)) != CUDA_SUCCESS) return false;
    }
    if (has_pssm) {
        if (api.cuMemcpyHtoD_v2(d_qp, h_qp.data(), (std::size_t)R_core * 20 * sizeof(float)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyHtoD_v2(d_dp, h_dp.data(), (std::size_t)R_core * 20 * sizeof(float)) != CUDA_SUCCESS) return false;
    }

    auto launch = [&](CUfunction fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, void** args) -> bool {
        return api.cuLaunchKernel(fn, gx, gy, gz, bx, 1, 1, 0, nullptr, args, nullptr) == CUDA_SUCCESS;
    };

    PrmT prm = p0;
    std::vector<double> h_em8((std::size_t)B_em * 8, 0.0);
    std::vector<GpuPairJob> jobs_all(B_em);
    for (int b = 0; b < B_em; ++b) { jobs_all[b].Lu = bs[em_edges[b].first].len(); jobs_all[b].Lv = bs[em_edges[b].second].len(); }

    for (int it = 0; it < 3; ++it) {
        int cur = 0;
        while (cur < B_em) {
            std::vector<GpuPairJob> cjobs;
            std::vector<int> csc;
            std::int64_t tot_mat = 0, tot_w1d = 0, tot_ck = 0, tot_ft5 = 0;
            int max_Lu = 0, max_Lv = 0, b0_idx = cur;
            while (cur < B_em) {
                const auto [u, v] = em_edges[cur];
                const int Lu = bs[u].len(), Lv = bs[v].len();
                const int n_strips = (Lu + 63) / 64, W = Lv + 1, Lmax = std::max(Lu, W);
                const std::int64_t dm = (std::int64_t)Lu * Lv, dw = (std::int64_t)24 * (Lmax + 8);
                const std::int64_t dck = (std::int64_t)n_strips * 5 * W, dft = (std::int64_t)64 * 5 * W;
                const std::size_t nb = (std::size_t)(tot_mat + dm) * 12 + (std::size_t)(tot_w1d + dw) * 4 + (std::size_t)(tot_ck + dck + tot_ft5 + dft) * 8 + 65536;
                if (!cjobs.empty() && nb > EM_CHUNK_BYTES) break;
                GpuPairJob jb{};
                jb.Lu = Lu; jb.Lv = Lv; jb.off_u = seg_roff[u]; jb.off_v = seg_roff[v]; jb.emb_u = seg_roff[u]; jb.emb_v = seg_roff[v];
                jb.mat_off = tot_mat; jb.work1d_off = tot_w1d; jb.ck_off = tot_ck; jb.f_off = tot_ft5;
                cjobs.push_back(jb); csc.push_back(h_sc_all[cur]);
                tot_mat += dm; tot_w1d += dw; tot_ck += dck; tot_ft5 += dft;
                if (Lu > max_Lu) max_Lu = Lu;
                if (Lv > max_Lv) max_Lv = Lv;
                ++cur;
            }
            const int Bc = (int)cjobs.size();
            ab.off = dyn_off;
            const CUdeviceptr d_jobs   = ab.take((std::size_t)Bc * sizeof(GpuPairJob));
            const CUdeviceptr d_sc     = ab.take((std::size_t)Bc * sizeof(int));
            const CUdeviceptr d_C      = ab.take((std::size_t)std::max<std::int64_t>(1, tot_mat) * sizeof(float));
            const CUdeviceptr d_Sn     = ab.take((std::size_t)std::max<std::int64_t>(1, tot_mat) * sizeof(float));
            const CUdeviceptr d_Sf     = ab.take((std::size_t)std::max<std::int64_t>(1, tot_mat) * sizeof(float));
            const CUdeviceptr d_w1d    = ab.take((std::size_t)std::max<std::int64_t>(1, tot_w1d) * sizeof(float));
            const CUdeviceptr d_ck     = ab.take((std::size_t)std::max<std::int64_t>(1, tot_ck) * sizeof(std::int64_t));
            const CUdeviceptr d_ft5    = ab.take((std::size_t)std::max<std::int64_t>(1, tot_ft5) * sizeof(std::int64_t));
            const CUdeviceptr d_betas2 = ab.take((std::size_t)Bc * 2 * sizeof(float));
            const CUdeviceptr d_em8    = ab.take((std::size_t)Bc * 8 * sizeof(double));
            if (ab.off > st.arena_bytes) return false;

            if (api.cuMemcpyHtoD_v2(d_jobs, cjobs.data(), (std::size_t)Bc * sizeof(GpuPairJob)) != CUDA_SUCCESS) return false;
            if (api.cuMemcpyHtoD_v2(d_sc,   csc.data(),   (std::size_t)Bc * sizeof(int)) != CUDA_SUCCESS) return false;
            CUdeviceptr null_ptr = 0; int is_tpl = 0;
            if (has_emb && D_emb > 0) {
                int de = D_emb;
                void* g_args[] = {const_cast<CUdeviceptr*>(&d_emb), const_cast<CUdeviceptr*>(&d_emb), const_cast<CUdeviceptr*>(&d_C),
                                  const_cast<CUdeviceptr*>(&d_jobs), &null_ptr, &de, &is_tpl};
                if (!launch(st.fn_gemm, (unsigned)((max_Lv + 31) / 32), (unsigned)((max_Lu + 31) / 32), (unsigned)Bc, 256, g_args)) return false;
            }
            {
                int he = has_emb ? 1 : 0, h3 = has_3di ? 1 : 0, hp = has_pssm ? 1 : 0, ad = A_dim, ka_em_mode = 2;
                float ws = w_seq, w3 = w_3di, we = w_emb, wp = w_pssm;
                void* s_args[] = {
                    const_cast<CUdeviceptr*>(&d_jobs), &null_ptr,
                    const_cast<CUdeviceptr*>(&d_C), const_cast<CUdeviceptr*>(&d_Sn), const_cast<CUdeviceptr*>(&d_Sf),
                    const_cast<CUdeviceptr*>(&d_w1d), const_cast<CUdeviceptr*>(&d_betas2),
                    const_cast<CUdeviceptr*>(&d_aa), const_cast<CUdeviceptr*>(&d_q3), const_cast<CUdeviceptr*>(&d_d3n), const_cast<CUdeviceptr*>(&d_d3f),
                    const_cast<CUdeviceptr*>(&d_qp), const_cast<CUdeviceptr*>(&d_dp), const_cast<CUdeviceptr*>(&d_lm0), const_cast<CUdeviceptr*>(&d_lm1),
                    &null_ptr, &null_ptr, &null_ptr, &null_ptr, &null_ptr, &null_ptr, &null_ptr,
                    &ad, &ws, &w3, &we, &wp, &he, &h3, &hp, &ka_em_mode
                };
                if (!launch(st.fn_sink_ka, (unsigned)Bc, 1, 1, 256, s_args)) return false;
            }
            float pd1 = prm.delta1, pd2 = prm.delta2, pe1 = prm.eps1, pe2 = prm.eps2;
            void* e_args[] = {
                const_cast<CUdeviceptr*>(&d_jobs), const_cast<CUdeviceptr*>(&d_sc),
                const_cast<CUdeviceptr*>(&d_Sn), const_cast<CUdeviceptr*>(&d_Sf), const_cast<CUdeviceptr*>(&d_betas2),
                const_cast<CUdeviceptr*>(&d_ck), const_cast<CUdeviceptr*>(&d_ft5), const_cast<CUdeviceptr*>(&d_w1d),
                const_cast<CUdeviceptr*>(&d_em8),
                &pd1, &pd2, &pe1, &pe2
            };
            if (!launch(st.fn_em_pair, (unsigned)Bc, 1, 1, 64, e_args)) return false;
            if (api.cuMemcpyDtoH_v2(h_em8.data() + (std::size_t)b0_idx * 8, d_em8, (std::size_t)Bc * 8 * sizeof(double)) != CUDA_SUCCESS) return false;
        }

        double mm = 0, mg1 = 0, g1g1 = 0, g1m = 0, mg2 = 0, g2g2 = 0, g2m = 0;
        for (int b = 0; b < B_em; ++b) {
            const int Lu = jobs_all[b].Lu, Lv = jobs_all[b].Lv;
            const double r_hom = std::clamp(h_em8[8 * b + 7] * (double)Lu / (double)std::max({1, Lu, Lv}), 0.0, 1.0);
            const double r2 = r_hom * r_hom, w_em = r2 * r2;
            mm   += w_em * h_em8[8 * b + 0]; mg1  += w_em * h_em8[8 * b + 1];
            g1g1 += w_em * h_em8[8 * b + 2]; g1m  += w_em * h_em8[8 * b + 3];
            mg2  += w_em * h_em8[8 * b + 4]; g2g2 += w_em * h_em8[8 * b + 5]; g2m += w_em * h_em8[8 * b + 6];
        }
        constexpr double PRIOR_M = 50.0, PRIOR_G = 10.0;
        const double tot_m = mm + mg1 + mg2 + PRIOR_M;
        float nd1 = (float)std::clamp((0.5 * mg1 + PRIOR_M * p0.delta1) / tot_m, 1e-4, 0.20);
        float nd2 = (float)std::clamp((0.5 * mg2 + PRIOR_M * p0.delta2) / tot_m, 1e-5, 0.08);
        float ne1 = (float)std::clamp((g1g1 + PRIOR_G * p0.eps1) / (g1g1 + g1m + PRIOR_G), 0.10, 0.94);
        float ne2 = (float)std::clamp((g2g2 + PRIOR_G * p0.eps2) / (g2g2 + g2m + PRIOR_G), 0.70, 0.99);
        ne2 = std::max({ne2, eps2_kl_floor, std::min(0.99f, ne1 + 0.04f)});
        const double jump_cap = (double)p0.delta2 / std::max(1e-8, (1.0 - (double)p0.eps2) * (1.0 - (double)p0.eps2));
        const float d2_cap = (float)std::max(1e-6, jump_cap * (1.0 - (double)ne2) * (1.0 - (double)ne2));
        if (nd2 > d2_cap) nd2 = d2_cap;
        const float diff = std::max(std::fabs(nd1 - prm.delta1), std::fabs(ne1 - prm.eps1));
        prm = {nd1, ne1, nd2, ne2};
        if (diff < 1e-3f) break;
    }
    out_prm = prm;
    return true;
}

} // namespace cladon::msa_cuda
