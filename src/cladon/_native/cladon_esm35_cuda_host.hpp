#pragma once
// =================================================================================================
// Zero-PyTorch / Zero-Toolkit Host Orchestrator for Sub-cuBLAS Multi-Arch Tensor-Core CLADON-ESM35
// Uses dlopen("libcuda.so.1") via cladon_cuda_drv.hpp; compiles everywhere with plain g++ / clang++.
// O(1) ~121..177 MB GPU VRAM across all family sizes (N = 2 .. 1,000,000+ sequences).
// =================================================================================================
#include "cladon_cuda_drv.hpp"
#include "cladon_esm35_cpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace cladon::esm35_cuda {

using namespace cladon::cuda_drv;
using cladon::esm35_cpu::N_LAYERS;
using cladon::esm35_cpu::D_HID;
using cladon::esm35_cpu::D_QKV;
using cladon::esm35_cpu::D_FFN;
using cladon::esm35_cpu::D_PROJ;
using cladon::esm35_cpu::D_OUT20;
using cladon::esm35_cpu::N_VOCAB;
using cladon::esm35_cpu::MAX_WIN;
using cladon::esm35_cpu::WIN_STRIDE;
using cladon::esm35_cpu::MAX_SEQ;
using cladon::esm35_cpu::AA_TO_ESM;

struct GpuLayerPtrs {
    CUdeviceptr ln1_w = 0, ln1_b = 0, qkv_b = 0, out_b = 0;
    CUdeviceptr ln2_w = 0, ln2_b = 0, fc1_b = 0, fc2_b = 0;
    CUdeviceptr qkv_w = 0, out_w = 0, fc1_w = 0, fc2_w = 0;
};

struct GpuESM35State {
    bool module_ok = false;
    bool weights_ok = false;
    CUmodule mod = nullptr;
    CUfunction fn_embed = nullptr;
    CUfunction fn_ln480 = nullptr;
    CUfunction fn_wmma  = nullptr;
    CUfunction fn_rope  = nullptr;
    CUfunction fn_flash = nullptr;
    CUfunction fn_heads = nullptr;

    // Persistent GPU weights (~67.3 MB total across 2 allocations)
    CUdeviceptr d_f32_all = 0;
    CUdeviceptr d_f16_all = 0;
    std::size_t bytes_weights = 0;

    CUdeviceptr d_word_emb = 0;
    CUdeviceptr d_rope_cos = 0;
    CUdeviceptr d_rope_sin = 0;
    std::array<GpuLayerPtrs, N_LAYERS> layers{};
    CUdeviceptr d_fln_w = 0, d_fln_b = 0;
    CUdeviceptr d_h3p_0_w = 0, d_h3p_0_b = 0;
    CUdeviceptr d_h3_2_w = 0, d_h3_2_b = 0;
    CUdeviceptr d_hp_2_w = 0, d_hp_2_b = 0;

    // Bounded O(1) GPU pack workspace (~53 MB at M=4096, ~107 MB at M=8192)
    int m_cap = 0;
    CUdeviceptr d_work = 0;
    std::size_t bytes_work = 0;
    CUdeviceptr d_tok_ids = 0, d_tok_to_res = 0, d_tok_pos = 0, d_seg_offs = 0, d_q_tiles = 0;
    CUdeviceptr d_x = 0, d_ln_h = 0, d_qkv = 0, d_ffn_h = 0;
    CUdeviceptr d_out_q3 = 0, d_out_qp = 0, d_out_h = 0;

    // Pinned host DMA slab (with pageable std::malloc fallback under tight ulimit -l)
    int pin_cap = 0;
    bool pin_is_cuda = false;
    void* pin_base = nullptr;
    std::int32_t* pin_meta = nullptr; // [5 * M]: tok_ids, tok_to_res, tok_pos, seg_offs, q_tiles
    float* pin_q3 = nullptr;
    float* pin_qp = nullptr;
    float* pin_h  = nullptr;

    void free_work(const Api& api) {
        if (d_work && api.cuMemFree_v2) api.cuMemFree_v2(d_work);
        d_work = 0; bytes_work = 0; m_cap = 0;
        d_tok_ids = d_tok_to_res = d_tok_pos = d_seg_offs = d_q_tiles = 0;
        d_x = d_ln_h = d_qkv = d_ffn_h = d_out_q3 = d_out_qp = d_out_h = 0;
        if (pin_base) {
            if (pin_is_cuda && api.cuMemFreeHost) api.cuMemFreeHost(pin_base);
            else if (!pin_is_cuda) std::free(pin_base);
        }
        pin_base = nullptr; pin_is_cuda = false; pin_cap = 0;
        pin_meta = nullptr; pin_q3 = nullptr; pin_qp = nullptr; pin_h = nullptr;
    }

    bool ensure_work(const Api& api, int m_pad_need) {
        if (m_pad_need <= m_cap && d_work != 0 && pin_base != nullptr) return true;
        free_work(api);
        const int M = std::max(4096, ((m_pad_need + 127) / 128) * 128);
        auto align256 = [](std::size_t x) { return (x + 255u) & ~std::size_t(255u); };

        std::size_t off = 0;
        const std::size_t o_tok  = off; off += align256((std::size_t)M * sizeof(std::int32_t));
        const std::size_t o_t2r  = off; off += align256((std::size_t)M * sizeof(std::int32_t));
        const std::size_t o_tpos = off; off += align256((std::size_t)M * sizeof(std::int32_t));
        const std::size_t o_seg  = off; off += align256((std::size_t)(M + 2) * sizeof(std::int32_t));
        const std::size_t o_qtl  = off; off += align256((std::size_t)(M + 2) * sizeof(std::int32_t));
        const std::size_t o_x    = off; off += align256((std::size_t)M * D_HID * sizeof(float));
        const std::size_t o_lnh  = off; off += align256((std::size_t)M * D_HID * sizeof(std::uint16_t)); // also holds attn_h [M x 480]!
        const std::size_t o_qkv  = off; off += align256((std::size_t)M * D_QKV * sizeof(float));         // also holds p512_f32 [M x 512]!
        const std::size_t o_ffnh = off; off += align256((std::size_t)M * D_FFN * sizeof(std::uint16_t)); // also holds [Q_pad;K_pad;V_pad] [3 x 20 x M x 32] (3*20*32 == 1920 == D_FFN -> 0 extra bytes!)
        const std::size_t o_oq3  = off; off += align256((std::size_t)M * D_OUT20 * sizeof(float));
        const std::size_t o_oqp  = off; off += align256((std::size_t)M * D_OUT20 * sizeof(float));
        const std::size_t o_oh   = off; off += align256((std::size_t)M * D_HID * sizeof(float));

        CUdeviceptr base = 0;
        if (api.cuMemAlloc_v2(&base, off) != CUDA_SUCCESS || !base) return false;
        if (api.cuMemsetD8_v2(base, 0, off) != CUDA_SUCCESS) {
            api.cuMemFree_v2(base);
            return false;
        }

        const std::size_t p_meta_bytes = align256((std::size_t)(5 * (M + 2)) * sizeof(std::int32_t));
        const std::size_t p_q3_bytes   = align256((std::size_t)M * D_OUT20 * sizeof(float));
        const std::size_t p_qp_bytes   = align256((std::size_t)M * D_OUT20 * sizeof(float));
        const std::size_t p_h_bytes    = align256((std::size_t)M * D_HID * sizeof(float));
        const std::size_t pin_tot      = p_meta_bytes + p_q3_bytes + p_qp_bytes + p_h_bytes;
        void* pbase = nullptr;
        bool is_cu_pin = false;
        if (api.cuMemHostAlloc && api.cuMemHostAlloc(&pbase, pin_tot, 0u) == CUDA_SUCCESS && pbase) {
            is_cu_pin = true;
        } else {
            pbase = std::malloc(pin_tot);
            if (!pbase) {
                api.cuMemFree_v2(base);
                return false;
            }
        }
        char* pb = static_cast<char*>(pbase);
        pin_base    = pbase;
        pin_is_cuda = is_cu_pin;
        pin_cap  = M;
        pin_meta = reinterpret_cast<std::int32_t*>(pb);
        pin_q3   = reinterpret_cast<float*>(pb + p_meta_bytes);
        pin_qp   = reinterpret_cast<float*>(pb + p_meta_bytes + p_q3_bytes);
        pin_h    = reinterpret_cast<float*>(pb + p_meta_bytes + p_q3_bytes + p_qp_bytes);

        d_work       = base;
        bytes_work   = off;
        m_cap        = M;
        d_tok_ids    = base + o_tok;
        d_tok_to_res = base + o_t2r;
        d_tok_pos    = base + o_tpos;
        d_seg_offs   = base + o_seg;
        d_q_tiles    = base + o_qtl;
        d_x          = base + o_x;
        d_ln_h       = base + o_lnh;
        d_qkv        = base + o_qkv;
        d_ffn_h      = base + o_ffnh;
        d_out_q3     = base + o_oq3;
        d_out_qp     = base + o_oqp;
        d_out_h      = base + o_oh;
        return true;
    }
};

inline GpuESM35State& gpu_state() { static GpuESM35State st; return st; }
inline std::mutex& gpu_mutex() { static std::mutex mu; return mu; }

inline bool ensure_module_loaded(GpuESM35State& st, const Api& api, const char* fatbin_path) {
    if (st.module_ok) return true;
    if (!api.ok || api.sm_major < 8 || !api.ensure_current()) return false;
    std::vector<char> img;
    if (!read_binary_file(fatbin_path, img)) return false;
    CUmodule mod = nullptr;
    if (api.cuModuleLoadData(&mod, img.data()) != CUDA_SUCCESS || !mod) return false;
    auto fail_unload = [&]() {
        if (api.cuModuleUnload) api.cuModuleUnload(mod);
        return false;
    };
    if (api.cuModuleGetFunction(&st.fn_embed, mod, "k_embed_tokens")        != CUDA_SUCCESS) return fail_unload();
    if (api.cuModuleGetFunction(&st.fn_ln480, mod, "k_layernorm_480")       != CUDA_SUCCESS) return fail_unload();
    if (api.cuModuleGetFunction(&st.fn_wmma,  mod, "k_wmma_gemm_epilogue")  != CUDA_SUCCESS) return fail_unload();
    if (api.cuModuleGetFunction(&st.fn_rope,  mod, "k_rope_pack_qkv_f16")   != CUDA_SUCCESS) return fail_unload();
    if (api.cuModuleGetFunction(&st.fn_flash, mod, "k_flash_attn_wmma_20h") != CUDA_SUCCESS) return fail_unload();
    if (api.cuModuleGetFunction(&st.fn_heads, mod, "k_gather_and_heads20")  != CUDA_SUCCESS) return fail_unload();
    st.mod = mod;
    st.module_ok = true;
    return true;
}

inline int cuda_available(const char* fatbin_path) {
    const Api& api = get_api(8);
    if (!api.ok || api.sm_major < 8) return 0;
    std::lock_guard<std::mutex> lk(gpu_mutex());
    return ensure_module_loaded(gpu_state(), api, fatbin_path) ? 1 : 0;
}

inline int init_weights(
    const char* fatbin_path,
    const float* f32_blob, std::int64_t n_f32,
    const std::uint16_t* f16_blob, std::int64_t n_f16
) {
    static constexpr std::int64_t EXPECT_F32 = 102484, EXPECT_F16 = 33423360;
    if (!f32_blob || !f16_blob || n_f32 != EXPECT_F32 || n_f16 != EXPECT_F16) return -1;
    const Api& api = get_api(8);
    if (!api.ok || api.sm_major < 8 || !api.ensure_current()) return -2;

    std::lock_guard<std::mutex> lk(gpu_mutex());
    GpuESM35State& st = gpu_state();
    if (!ensure_module_loaded(st, api, fatbin_path)) return -3;
    if (st.weights_ok) {
        if (st.d_f32_all) { api.cuMemFree_v2(st.d_f32_all); st.d_f32_all = 0; }
        if (st.d_f16_all) { api.cuMemFree_v2(st.d_f16_all); st.d_f16_all = 0; }
        st.bytes_weights = 0;
        st.weights_ok = false;
    }

    std::int64_t p32 = 0, p16 = 0;
    auto take32 = [&](int cnt) { const float* r = f32_blob + p32; p32 += cnt; return r; };
    auto skip16 = [&](int cnt) { const std::size_t off = (std::size_t)p16 * sizeof(std::uint16_t); p16 += cnt; return off; };

    std::vector<float> host_f32;
    host_f32.reserve(130000);
    auto push_f32 = [&](const float* src, int cnt) -> std::size_t {
        const std::size_t byte_off = host_f32.size() * sizeof(float);
        host_f32.insert(host_f32.end(), src, src + cnt);
        return byte_off;
    };

    const float* w_emb = take32(N_VOCAB * D_HID);
    std::vector<float> w_scaled(N_VOCAB * D_HID);
    for (int i = 0; i < N_VOCAB * D_HID; ++i) w_scaled[i] = w_emb[i] * 0.88f;
    const std::size_t off_wemb = push_f32(w_scaled.data(), N_VOCAB * D_HID);

    const float* inv_freq = take32(12);
    std::vector<float> rcos(MAX_SEQ * 12), rsin(MAX_SEQ * 12);
    for (int s = 0; s < MAX_SEQ; ++s) {
        for (int k = 0; k < 12; ++k) {
            const float ang = (float)s * inv_freq[k];
            rcos[(std::size_t)s * 12 + k] = std::cos(ang);
            rsin[(std::size_t)s * 12 + k] = std::sin(ang);
        }
    }
    const std::size_t off_rcos = push_f32(rcos.data(), MAX_SEQ * 12);
    const std::size_t off_rsin = push_f32(rsin.data(), MAX_SEQ * 12);

    struct LOff { std::size_t ln1w, ln1b, qkvb, outb, ln2w, ln2b, fc1b, fc2b, qkvw, outw, fc1w, fc2w; };
    std::array<LOff, N_LAYERS> lo{};
    for (int l = 0; l < N_LAYERS; ++l) {
        lo[l].ln1w = push_f32(take32(D_HID), D_HID);
        lo[l].ln1b = push_f32(take32(D_HID), D_HID);
        lo[l].qkvb = push_f32(take32(D_QKV), D_QKV);
        lo[l].outb = push_f32(take32(D_HID), D_HID);
        lo[l].ln2w = push_f32(take32(D_HID), D_HID);
        lo[l].ln2b = push_f32(take32(D_HID), D_HID);
        lo[l].fc1b = push_f32(take32(D_FFN), D_FFN);
        lo[l].fc2b = push_f32(take32(D_HID), D_HID);
        lo[l].qkvw = skip16(D_QKV * D_HID);
        lo[l].outw = skip16(D_HID * D_HID);
        lo[l].fc1w = skip16(D_FFN * D_HID);
        lo[l].fc2w = skip16(D_HID * D_FFN);
    }

    const std::size_t off_flnw = push_f32(take32(D_HID), D_HID);
    const std::size_t off_flnb = push_f32(take32(D_HID), D_HID);

    const float* h30b = take32(D_PROJ);
    const float* h32w = take32(D_OUT20 * D_PROJ);
    const float* h32b = take32(D_OUT20);
    const float* hp0b = take32(D_PROJ);
    const float* hp2w = take32(D_OUT20 * D_PROJ);
    const float* hp2b = take32(D_OUT20);

    std::vector<float> h3p_0_b(2 * D_PROJ);
    std::memcpy(h3p_0_b.data(),          h30b, D_PROJ * sizeof(float));
    std::memcpy(h3p_0_b.data() + D_PROJ, hp0b, D_PROJ * sizeof(float));
    const std::size_t off_h3p0b = push_f32(h3p_0_b.data(), 2 * D_PROJ);
    const std::size_t off_h32w  = push_f32(h32w, D_OUT20 * D_PROJ);
    const std::size_t off_h32b  = push_f32(h32b, D_OUT20);
    const std::size_t off_hp2w  = push_f32(hp2w, D_OUT20 * D_PROJ);
    const std::size_t off_hp2b  = push_f32(hp2b, D_OUT20);

    const std::size_t off_h3p0w = skip16(D_PROJ * D_HID);
    (void)skip16(D_PROJ * D_HID);
    if (p32 != EXPECT_F32 || p16 != EXPECT_F16) return -4;

    const std::size_t b32 = host_f32.size() * sizeof(float);
    const std::size_t b16 = (std::size_t)EXPECT_F16 * sizeof(std::uint16_t);
    if (api.cuMemAlloc_v2(&st.d_f32_all, b32) != CUDA_SUCCESS) return -5;
    if (api.cuMemAlloc_v2(&st.d_f16_all, b16) != CUDA_SUCCESS) {
        api.cuMemFree_v2(st.d_f32_all); st.d_f32_all = 0; return -5;
    }
    if (api.cuMemcpyHtoD_v2(st.d_f32_all, host_f32.data(), b32) != CUDA_SUCCESS ||
        api.cuMemcpyHtoD_v2(st.d_f16_all, f16_blob, b16) != CUDA_SUCCESS) {
        api.cuMemFree_v2(st.d_f32_all); api.cuMemFree_v2(st.d_f16_all);
        st.d_f32_all = 0; st.d_f16_all = 0; return -6;
    }
    st.bytes_weights = b32 + b16;

    st.d_word_emb = st.d_f32_all + off_wemb;
    st.d_rope_cos = st.d_f32_all + off_rcos;
    st.d_rope_sin = st.d_f32_all + off_rsin;
    for (int l = 0; l < N_LAYERS; ++l) {
        st.layers[l] = {
            st.d_f32_all + lo[l].ln1w, st.d_f32_all + lo[l].ln1b,
            st.d_f32_all + lo[l].qkvb, st.d_f32_all + lo[l].outb,
            st.d_f32_all + lo[l].ln2w, st.d_f32_all + lo[l].ln2b,
            st.d_f32_all + lo[l].fc1b, st.d_f32_all + lo[l].fc2b,
            st.d_f16_all + lo[l].qkvw, st.d_f16_all + lo[l].outw,
            st.d_f16_all + lo[l].fc1w, st.d_f16_all + lo[l].fc2w
        };
    }
    st.d_fln_w   = st.d_f32_all + off_flnw;
    st.d_fln_b   = st.d_f32_all + off_flnb;
    st.d_h3p_0_w = st.d_f16_all + off_h3p0w;
    st.d_h3p_0_b = st.d_f32_all + off_h3p0b;
    st.d_h3_2_w  = st.d_f32_all + off_h32w;
    st.d_h3_2_b  = st.d_f32_all + off_h32b;
    st.d_hp_2_w  = st.d_f32_all + off_hp2w;
    st.d_hp_2_b  = st.d_f32_all + off_hp2b;

    st.weights_ok = true;
    return 0;
}

inline bool launch_pack_on_gpu(
    const Api& api,
    GpuESM35State& st,
    const std::int32_t* h_tok_ids,
    const std::int32_t* h_tok_to_res,
    const std::int32_t* h_tok_pos,
    const std::int32_t* h_seg_offs,
    const std::int32_t* h_q_tiles,
    int T,
    int n_segs,
    int n_q_tiles,
    int n_res_pack,
    int want_f16
) {
    const int M_pad = ((T + 127) / 128) * 128;
    if (!st.ensure_work(api, M_pad)) return false;

    // Stage metadata through pinned host memory for fast PCIe DMA!
    std::int32_t* pm_tok = st.pin_meta;
    std::int32_t* pm_t2r = pm_tok + st.m_cap;
    std::int32_t* pm_pos = pm_t2r + st.m_cap;
    std::int32_t* pm_seg = pm_pos + st.m_cap;
    std::int32_t* pm_qtl = pm_seg + (st.m_cap + 2);
    std::memcpy(pm_tok, h_tok_ids,    (std::size_t)T * sizeof(std::int32_t));
    std::memcpy(pm_t2r, h_tok_to_res, (std::size_t)T * sizeof(std::int32_t));
    std::memcpy(pm_pos, h_tok_pos,    (std::size_t)T * sizeof(std::int32_t));
    std::memcpy(pm_seg, h_seg_offs,   (std::size_t)(n_segs + 1) * sizeof(std::int32_t));
    std::memcpy(pm_qtl, h_q_tiles,    (std::size_t)n_q_tiles * sizeof(std::int32_t));

    if (api.cuMemcpyHtoD_v2(st.d_tok_ids,    pm_tok, (std::size_t)T * sizeof(std::int32_t)) != CUDA_SUCCESS) return false;
    if (api.cuMemcpyHtoD_v2(st.d_tok_to_res, pm_t2r, (std::size_t)T * sizeof(std::int32_t)) != CUDA_SUCCESS) return false;
    if (api.cuMemcpyHtoD_v2(st.d_tok_pos,    pm_pos, (std::size_t)T * sizeof(std::int32_t)) != CUDA_SUCCESS) return false;
    if (api.cuMemcpyHtoD_v2(st.d_seg_offs,   pm_seg, (std::size_t)(n_segs + 1) * sizeof(std::int32_t)) != CUDA_SUCCESS) return false;
    if (api.cuMemcpyHtoD_v2(st.d_q_tiles,    pm_qtl, (std::size_t)n_q_tiles * sizeof(std::int32_t)) != CUDA_SUCCESS) return false;

    auto launch = [&](CUfunction fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, void** args) -> bool {
        return api.cuLaunchKernel(fn, gx, gy, gz, bx, 1, 1, 0, nullptr, args, nullptr) == CUDA_SUCCESS;
    };

    // 1. Token embeddings -> d_x [M_pad, 480]
    {
        int t_arg = T, m_arg = M_pad;
        void* args[] = {&st.d_tok_ids, &st.d_word_emb, &st.d_x, &t_arg, &m_arg};
        if (!launch(st.fn_embed, (unsigned)M_pad, 1, 1, 160, args)) return false;
    }

    auto run_ln = [&](CUdeviceptr lw, CUdeviceptr lb, int write_f32, CUdeviceptr out_f32_ptr) -> bool {
        int t_arg = T, m_arg = M_pad, wf = write_f32;
        void* args[] = {&st.d_x, &lw, &lb, &st.d_ln_h, &out_f32_ptr, &t_arg, &m_arg, &wf};
        return launch(st.fn_ln480, (unsigned)M_pad, 1, 1, 160, args);
    };

    auto run_wmma = [&](CUdeviceptr A_h, CUdeviceptr W_h, CUdeviceptr bias,
                        CUdeviceptr out_f32, CUdeviceptr out_h,
                        int N_out, int K_in, int mode, int wf) -> bool {
        int t_arg = T, m_arg = M_pad, n_arg = N_out, k_arg = K_in, md = mode, w_arg = wf;
        void* args[] = {&A_h, &W_h, &bias, &out_f32, &out_h, &t_arg, &m_arg, &n_arg, &k_arg, &md, &w_arg};
        return launch(st.fn_wmma, (unsigned)((N_out + 63) / 64), (unsigned)(M_pad / 128), 1, 256, args);
    };

    CUdeviceptr zero_ptr = 0;

    // 2. 12 Transformer Layers
    for (int l = 0; l < N_LAYERS; ++l) {
        const GpuLayerPtrs& L = st.layers[l];
        if (!run_ln(L.ln1_w, L.ln1_b, 0, zero_ptr)) return false;
        if (!run_wmma(st.d_ln_h, L.qkv_w, L.qkv_b, st.d_qkv, zero_ptr, D_QKV, D_HID, 0, 0)) return false;

        // Pre-RoPE FP16 pack into d_ffn_h [3, 20, M_pad, 32] (0 extra VRAM!), then WMMA FlashAttention-2 -> d_ln_h [M_pad, 480]!
        {
            int t_arg = T, m_arg = M_pad;
            void* r_args[] = {&st.d_qkv, &st.d_tok_pos, &st.d_rope_cos, &st.d_rope_sin, &st.d_ffn_h, &t_arg, &m_arg};
            if (!launch(st.fn_rope, (unsigned)T, 1, 1, 240, r_args)) return false;

            int nq_arg = n_q_tiles;
            void* f_args[] = {&st.d_ffn_h, &st.d_seg_offs, &st.d_q_tiles, &st.d_ln_h, &nq_arg, &m_arg};
            if (!launch(st.fn_flash, (unsigned)n_q_tiles, 20u, 1, 128, f_args)) return false;
        }

        // out_proj reads attn_h from st.d_ln_h + residual -> d_x
        if (!run_wmma(st.d_ln_h, L.out_w, L.out_b, st.d_x, zero_ptr, D_HID, D_HID, 1, 0)) return false;
        if (!run_ln(L.ln2_w, L.ln2_b, 0, zero_ptr)) return false;
        // fc1 + GELU -> d_ffn_h [M_pad, 1920]
        if (!run_wmma(st.d_ln_h, L.fc1_w, L.fc1_b, zero_ptr, st.d_ffn_h, D_FFN, D_HID, 2, 0)) return false;
        // fc2 + residual -> d_x [M_pad, 480]
        if (!run_wmma(st.d_ffn_h, L.fc2_w, L.fc2_b, st.d_x, zero_ptr, D_HID, D_FFN, 1, 0)) return false;
    }

    // 3. Final LayerNorm -> non-overlapping d_h_ln slice in upper half of st.d_qkv (+0 B VRAM)
    CUdeviceptr d_h_ln = st.d_qkv + (std::size_t)st.m_cap * (2 * D_PROJ) * sizeof(float);
    if (!run_ln(st.d_fln_w, st.d_fln_b, 1, d_h_ln)) return false;

    // 4. Fused [512 x 480] bottleneck WMMA + GELU -> FP32 stored in st.d_qkv [0 .. M_pad*512)
    if (!run_wmma(st.d_ln_h, st.d_h3p_0_w, st.d_h3p_0_b, st.d_qkv, st.d_ffn_h, 2 * D_PROJ, D_HID, 2, 1)) return false;

    // 5. Gather interior tokens + compute 20-class 3Di & PSSM softmax heads (distinct non-aliasing oh_f32/oh_f16)
    {
        int t_arg = T, wf16 = want_f16;
        CUdeviceptr oh_f32 = want_f16 ? zero_ptr : st.d_out_h;
        CUdeviceptr oh_f16 = want_f16 ? st.d_out_h : zero_ptr;
        void* args[] = {
            &d_h_ln, &st.d_qkv, &st.d_tok_to_res,
            &st.d_h3_2_w, &st.d_h3_2_b, &st.d_hp_2_w, &st.d_hp_2_b,
            &st.d_out_q3, &st.d_out_qp, &oh_f32, &oh_f16,
            &t_arg, &wf16
        };
        if (!launch(st.fn_heads, (unsigned)T, 1, 1, 128, args)) return false;
    }

    // 6. Download contiguous pack outputs into pinned host slab
    if (n_res_pack > 0) {
        if (api.cuMemcpyDtoH_v2(st.pin_q3, st.d_out_q3, (std::size_t)n_res_pack * D_OUT20 * sizeof(float)) != CUDA_SUCCESS) return false;
        if (api.cuMemcpyDtoH_v2(st.pin_qp, st.d_out_qp, (std::size_t)n_res_pack * D_OUT20 * sizeof(float)) != CUDA_SUCCESS) return false;
        if (want_f16) {
            if (api.cuMemcpyDtoH_v2(st.pin_h, st.d_out_h, (std::size_t)n_res_pack * D_HID * sizeof(std::uint16_t)) != CUDA_SUCCESS) return false;
        } else {
            if (api.cuMemcpyDtoH_v2(st.pin_h, st.d_out_h, (std::size_t)n_res_pack * D_HID * sizeof(float)) != CUDA_SUCCESS) return false;
        }
    }
    return true;
}

inline int encode_batch(
    int N,
    const std::int64_t* offsets,
    const std::uint8_t* aa_flat,
    float* out_q3,
    float* out_h_f32,
    std::uint16_t* out_h_f16,
    float* out_qp
) {
    if (N <= 0) return 0;
    if (!offsets) return -2;
    if (offsets[0] < 0) return -3;
    for (int u = 0; u < N; ++u) {
        if (offsets[u + 1] < offsets[u]) return -3;
    }
    if (offsets[N] == 0) return 0;
    if (!aa_flat || !out_q3 || !out_qp || (!out_h_f32 && !out_h_f16)) return -2;

    const Api& api = get_api(8);
    if (!api.ok || !api.ensure_current()) return -1;

    std::lock_guard<std::mutex> lk(gpu_mutex());
    GpuESM35State& st = gpu_state();
    if (!st.module_ok || !st.weights_ok) return -1;

    const int want_f16 = (out_h_f32 == nullptr && out_h_f16 != nullptr) ? 1 : 0;

    std::vector<int> short_ids, long_ids;
    short_ids.reserve(N);
    std::int64_t tot_short_tok = 0;
    for (int u = 0; u < N; ++u) {
        const std::int64_t L = offsets[u + 1] - offsets[u];
        if (L <= 0) continue;
        if (L <= MAX_WIN) { short_ids.push_back(u); tot_short_tok += (L + 2); }
        else long_ids.push_back(u);
    }
    std::stable_sort(short_ids.begin(), short_ids.end(), [&](int a, int b) {
        return (offsets[a + 1] - offsets[a]) < (offsets[b + 1] - offsets[b]);
    });

    // Keep small-family VRAM at 121 MB (4096) and expand to 8192 (~177 MB VRAM, 4.8x < PyTorch 850 MB) on large-N batches!
    const int target_gpu_tok = (tot_short_tok > 8192) ? 8192 : 4096;
    std::vector<std::int32_t> tok_ids, tok_to_res, tok_pos, seg_offs, q_tiles;
    std::vector<int> pack_seqs;

    std::size_t idx = 0;
    while (idx < short_ids.size()) {
        tok_ids.clear(); tok_to_res.clear(); tok_pos.clear(); seg_offs.clear(); q_tiles.clear(); pack_seqs.clear();
        seg_offs.push_back(0);
        int cur_tok = 0, cur_res = 0;
        while (idx < short_ids.size()) {
            const int u = short_ids[idx];
            const int L = (int)(offsets[u + 1] - offsets[u]);
            const int S = L + 2;
            if (cur_tok > 0 && cur_tok + S > target_gpu_tok) break;
            const int seg_id = (int)pack_seqs.size();
            pack_seqs.push_back(u);
            for (int qb = 0; qb < S; qb += 64) q_tiles.push_back((seg_id << 16) | qb);

            tok_ids.push_back(0); tok_to_res.push_back(-1); tok_pos.push_back(0);
            const std::int64_t g0 = offsets[u];
            for (int r = 0; r < L; ++r) {
                const std::uint8_t a = aa_flat[g0 + r];
                tok_ids.push_back((std::int32_t)AA_TO_ESM[a < 20 ? a : 20]);
                tok_to_res.push_back(cur_res++);
                tok_pos.push_back(1 + r);
            }
            tok_ids.push_back(2); tok_to_res.push_back(-1); tok_pos.push_back(L + 1);
            cur_tok += S;
            seg_offs.push_back(cur_tok);
            ++idx;
        }

        if (!launch_pack_on_gpu(
                api, st, tok_ids.data(), tok_to_res.data(), tok_pos.data(), seg_offs.data(), q_tiles.data(),
                cur_tok, (int)pack_seqs.size(), (int)q_tiles.size(), cur_res, want_f16)) {
            return -3;
        }

        int r_cursor = 0;
        const std::uint16_t* pin_h16 = reinterpret_cast<const std::uint16_t*>(st.pin_h);
        for (int u : pack_seqs) {
            const std::int64_t g0 = offsets[u];
            const int L = (int)(offsets[u + 1] - g0);
            std::memcpy(out_q3 + (std::size_t)g0 * D_OUT20, st.pin_q3 + (std::size_t)r_cursor * D_OUT20, (std::size_t)L * D_OUT20 * sizeof(float));
            std::memcpy(out_qp + (std::size_t)g0 * D_OUT20, st.pin_qp + (std::size_t)r_cursor * D_OUT20, (std::size_t)L * D_OUT20 * sizeof(float));
            if (want_f16) {
                std::memcpy(out_h_f16 + (std::size_t)g0 * D_HID, pin_h16 + (std::size_t)r_cursor * D_HID, (std::size_t)L * D_HID * sizeof(std::uint16_t));
            } else {
                std::memcpy(out_h_f32 + (std::size_t)g0 * D_HID, st.pin_h + (std::size_t)r_cursor * D_HID, (std::size_t)L * D_HID * sizeof(float));
            }
            r_cursor += L;
        }
    }

    if (!long_ids.empty()) {
        std::vector<float> q3_acc, qp_acc, h_acc, w_acc;
        for (int u : long_ids) {
            const std::int64_t st_u = offsets[u];
            const int L = (int)(offsets[u + 1] - st_u);
            q3_acc.assign((std::size_t)L * D_OUT20, 0.0f);
            qp_acc.assign((std::size_t)L * D_OUT20, 0.0f);
            h_acc.assign((std::size_t)L * D_HID, 0.0f);
            w_acc.assign((std::size_t)L, 0.0f);

            struct WinSpec { int pos, end, wl, r_off; };
            std::vector<WinSpec> wins;
            tok_ids.clear(); tok_to_res.clear(); tok_pos.clear(); seg_offs.clear(); q_tiles.clear();
            seg_offs.push_back(0);
            int cur_tok = 0, cur_res = 0;

            auto flush_wins = [&]() -> bool {
                if (wins.empty()) return true;
                if (!launch_pack_on_gpu(
                        api, st, tok_ids.data(), tok_to_res.data(), tok_pos.data(), seg_offs.data(), q_tiles.data(),
                        cur_tok, (int)wins.size(), (int)q_tiles.size(), cur_res, 0)) {
                    return false;
                }
                for (const auto& w : wins) {
                    const float denom = std::max(1.0f, (float)(w.wl - 1));
                    for (int r = 0; r < w.wl; ++r) {
                        const float dl = (w.pos > 0) ? ((float)r / denom) : 1.0f;
                        const float dr = (w.end < L) ? ((float)(w.wl - 1 - r) / denom) : 1.0f;
                        const float wt = std::min(1.0f, std::max(0.1f, 2.0f * std::min(dl, dr)));
                        w_acc[w.pos + r] += wt;
                        for (int c = 0; c < D_OUT20; ++c) {
                            q3_acc[(std::size_t)(w.pos + r) * D_OUT20 + c] += wt * st.pin_q3[(std::size_t)(w.r_off + r) * D_OUT20 + c];
                            qp_acc[(std::size_t)(w.pos + r) * D_OUT20 + c] += wt * st.pin_qp[(std::size_t)(w.r_off + r) * D_OUT20 + c];
                        }
                        float* hd = h_acc.data() + (std::size_t)(w.pos + r) * D_HID;
                        const float* hs = st.pin_h + (std::size_t)(w.r_off + r) * D_HID;
                        for (int d = 0; d < D_HID; ++d) hd[d] += wt * hs[d];
                    }
                }
                wins.clear(); tok_ids.clear(); tok_to_res.clear(); tok_pos.clear(); seg_offs.clear(); q_tiles.clear();
                seg_offs.push_back(0); cur_tok = 0; cur_res = 0;
                return true;
            };

            int pos = 0;
            while (pos < L) {
                const int end = std::min(L, pos + MAX_WIN), wl = end - pos, S = wl + 2;
                if (cur_tok > 0 && cur_tok + S > 4096) {
                    if (!flush_wins()) return -4;
                }
                const int seg_id = (int)wins.size();
                wins.push_back({pos, end, wl, cur_res});
                for (int qb = 0; qb < S; qb += 64) q_tiles.push_back((seg_id << 16) | qb);

                tok_ids.push_back(0); tok_to_res.push_back(-1); tok_pos.push_back(0);
                for (int r = 0; r < wl; ++r) {
                    const std::uint8_t a = aa_flat[st_u + pos + r];
                    tok_ids.push_back((std::int32_t)AA_TO_ESM[a < 20 ? a : 20]);
                    tok_to_res.push_back(cur_res++);
                    tok_pos.push_back(1 + r);
                }
                tok_ids.push_back(2); tok_to_res.push_back(-1); tok_pos.push_back(wl + 1);
                cur_tok += S;
                seg_offs.push_back(cur_tok);
                if (end == L) break;
                pos += WIN_STRIDE;
            }
            if (!flush_wins()) return -4;

            for (int r = 0; r < L; ++r) {
                const float inv_w = 1.0f / std::max(w_acc[r], 1e-6f);
                for (int c = 0; c < D_OUT20; ++c) {
                    out_q3[(std::size_t)(st_u + r) * D_OUT20 + c] = q3_acc[(std::size_t)r * D_OUT20 + c] * inv_w;
                    out_qp[(std::size_t)(st_u + r) * D_OUT20 + c] = qp_acc[(std::size_t)r * D_OUT20 + c] * inv_w;
                }
                if (want_f16) {
                    std::uint16_t* hd16 = out_h_f16 + (std::size_t)(st_u + r) * D_HID;
                    const float* hs = h_acc.data() + (std::size_t)r * D_HID;
                    for (int d = 0; d < D_HID; ++d) hd16[d] = cladon::esm35_cpu::fp32_to_fp16_scalar(hs[d] * inv_w);
                } else {
                    float* hd = out_h_f32 + (std::size_t)(st_u + r) * D_HID;
                    const float* hs = h_acc.data() + (std::size_t)r * D_HID;
                    for (int d = 0; d < D_HID; ++d) hd[d] = hs[d] * inv_w;
                }
            }
        }
    }
    return 0;
}

inline std::int64_t allocated_vram_bytes() {
    std::lock_guard<std::mutex> lk(gpu_mutex());
    const GpuESM35State& st = gpu_state();
    return (std::int64_t)(st.bytes_weights + st.bytes_work);
}

} // namespace cladon::esm35_cuda
