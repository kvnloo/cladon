// =================================================================================================
// Zero-Toolkit C++20 CUDA Driver API Backend for CLADON v1.15.0+ TreeEngine<S>
// Compiles with plain g++ / clang++ (zero nvcc, zero CUDA headers) and loads precompiled multi-arch
// ../data/cladon_phylo_cuda.fatbin via dlopen("libcuda.so.1").
// =================================================================================================
#include "cladon_cuda.hpp"
#include "cladon_cuda_drv.hpp"

#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>

#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace cladon {
namespace pathml {
namespace device {

static_assert(sizeof(LaunchCtx<4>) == sizeof(LaunchCtx<20>));

using namespace cladon::cuda_drv;

struct TEKernels {
    bool loaded = false;
    CUmodule mod = nullptr;
    CUfunction sweep4 = nullptr, sweep20 = nullptr;
    CUfunction reg4_tt = nullptr, reg4_ft = nullptr, reg4_ff = nullptr;
    CUfunction reg20_tt = nullptr, reg20_ft = nullptr, reg20_ff = nullptr;
    CUfunction swp4_tt = nullptr, swp4_ft = nullptr, swp4_ff = nullptr;
    CUfunction swp20_tt = nullptr, swp20_ft = nullptr, swp20_ff = nullptr;
    CUfunction close1 = nullptr, close3 = nullptr, close5 = nullptr;
    CUfunction logs = nullptr;
    CUfunction root4 = nullptr, root20 = nullptr;
    CUfunction down4 = nullptr, down20 = nullptr;
    CUfunction bare4 = nullptr, bare20 = nullptr, bare_fin = nullptr;
    CUfunction resamp = nullptr, red_close = nullptr, red_whole = nullptr;
};

static std::string locate_phylo_fatbin() {
    if (const char* env_p = std::getenv("CLADON_PHYLO_FATBIN"); env_p && env_p[0]) return std::string(env_p);
#if defined(__linux__)
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&free_memory), &info) != 0 && info.dli_fname) {
        std::filesystem::path so_path(info.dli_fname);
        return (so_path.parent_path().parent_path() / "data" / "cladon_phylo_cuda.fatbin").string();
    }
#endif
    return "";
}

static void check_cu(const Api& api, CUresult st) {
    if (st == CUDA_SUCCESS) return;
    const std::string msg = "CUDA tree driver: " + api.err_str(st);
    if (st == CUDA_ERROR_OUT_OF_MEMORY || st == CUDA_ERROR_NO_DEVICE ||
        st == CUDA_ERROR_INVALID_DEVICE || st == CUDA_ERROR_NOT_INITIALIZED ||
        st == CUDA_ERROR_STUB_LIBRARY || st == CUDA_ERROR_INSUFFICIENT_DRIVER ||
        st == CUDA_ERROR_DEVICE_UNAVAILABLE || st == CUDA_ERROR_INVALID_IMAGE ||
        st == CUDA_ERROR_NO_BINARY_FOR_GPU || st == CUDA_ERROR_JIT_COMPILER_NOT_FOUND ||
        st == CUDA_ERROR_UNSUPPORTED_PTX_VERSION || st == CUDA_ERROR_OPERATING_SYSTEM ||
        st == CUDA_ERROR_NOT_PERMITTED || st == CUDA_ERROR_NOT_SUPPORTED ||
        st == CUDA_ERROR_SYSTEM_NOT_READY || st == CUDA_ERROR_SYSTEM_DRIVER_MISMATCH ||
        st == CUDA_ERROR_COMPAT_NOT_SUPPORTED || st == CUDA_ERROR_MPS_CONNECTION_FAILED) {
        throw Unavailable(msg);
    }
    throw std::runtime_error(msg);
}

static const Api& require_te(TEKernels*& out_k) {
    const Api& api = get_api(8);
    if (!api.ok || api.sm_major < 8 || !api.ensure_current()) {
        throw Unavailable("CUDA driver (sm_80+) unavailable");
    }
    static TEKernels k;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (!k.loaded) {
        const std::string fb = locate_phylo_fatbin();
        std::vector<char> img;
        if (!read_binary_file(fb.c_str(), img)) throw Unavailable("CUDA tree fatbin missing: " + fb);
        CUmodule mod = nullptr;
        CUresult st_ld = api.cuModuleLoadData(&mod, img.data());
        if (st_ld != CUDA_SUCCESS || !mod) {
            throw Unavailable("CUDA tree fatbin load failed: " + api.err_str(st_ld));
        }
        auto gf = [&](CUfunction& fn, const char* nm) {
            CUresult st_gf = api.cuModuleGetFunction(&fn, mod, nm);
            if (st_gf != CUDA_SUCCESS) {
                if (api.cuModuleUnload) api.cuModuleUnload(mod);
                throw Unavailable(std::string("CUDA tree symbol missing (") + nm + "): " + api.err_str(st_gf));
            }
        };
        gf(k.sweep4,    "te_sweep_4");      gf(k.sweep20,   "te_sweep_20");
        gf(k.reg4_tt,   "te_reg_4_tt");     gf(k.reg4_ft,   "te_reg_4_ft");     gf(k.reg4_ff,   "te_reg_4_ff");
        gf(k.reg20_tt,  "te_reg_20_tt");    gf(k.reg20_ft,  "te_reg_20_ft");    gf(k.reg20_ff,  "te_reg_20_ff");
        gf(k.swp4_tt,   "te_swp_4_tt");     gf(k.swp4_ft,   "te_swp_4_ft");     gf(k.swp4_ff,   "te_swp_4_ff");
        gf(k.swp20_tt,  "te_swp_20_tt");    gf(k.swp20_ft,  "te_swp_20_ft");    gf(k.swp20_ff,  "te_swp_20_ff");
        gf(k.close1,    "te_close_1");      gf(k.close3,    "te_close_3");      gf(k.close5,    "te_close_5");
        gf(k.logs,      "te_logs");
        gf(k.root4,     "te_root_4");       gf(k.root20,    "te_root_20");
        gf(k.down4,     "te_down_4");       gf(k.down20,    "te_down_20");
        gf(k.bare4,     "te_bare_4");       gf(k.bare20,    "te_bare_20");       gf(k.bare_fin,  "te_bare_fin");
        gf(k.resamp,    "te_resamp");       gf(k.red_close, "te_red_close_f64"); gf(k.red_whole, "te_red_whole_f64");
        k.mod = mod;
        k.loaded = true;
    }
    out_k = &k;
    return api;
}

static void launch_2d(const Api& api, CUfunction fn, unsigned gx, unsigned gy, unsigned bx, void** args) {
    if (gx == 0 || gy == 0) return;
    check_cu(api, api.cuLaunchKernel(fn, gx, gy, 1, bx, 1, 1, 0, nullptr, args, nullptr));
}

void check(int code) {
    if (code == 0) return;
    const Api& api = get_api(8);
    check_cu(api, (CUresult)code);
}

void* allocate(size_t bytes) {
    if (!bytes) return nullptr;
    TEKernels* k = nullptr;
    const Api& api = require_te(k);
    CUdeviceptr d = 0;
    check_cu(api, api.cuMemAlloc_v2(&d, bytes));
    return reinterpret_cast<void*>((std::uintptr_t)d);
}

void release(void* p) noexcept {
    if (!p) return;
    const Api& api = get_api(8);
    if (api.ok && api.ensure_current() && api.cuMemFree_v2) {
        api.cuMemFree_v2((CUdeviceptr)(std::uintptr_t)p);
    }
}

void copy_to_device(void* dst, const void* src, size_t bytes) {
    if (!bytes) return;
    TEKernels* k = nullptr;
    const Api& api = require_te(k);
    check_cu(api, api.cuMemcpyHtoD_v2((CUdeviceptr)(std::uintptr_t)dst, src, bytes));
}

void copy_to_host(void* dst, const void* src, size_t bytes) {
    if (!bytes) return;
    TEKernels* k = nullptr;
    const Api& api = require_te(k);
    check_cu(api, api.cuMemcpyDtoH_v2(dst, (CUdeviceptr)(std::uintptr_t)src, bytes));
}

void zero_device(void* dst, size_t bytes) {
    if (!bytes) return;
    TEKernels* k = nullptr;
    const Api& api = require_te(k);
    check_cu(api, api.cuMemsetD8_v2((CUdeviceptr)(std::uintptr_t)dst, 0u, bytes));
}

void sync() {
    TEKernels* k = nullptr;
    const Api& api = require_te(k);
    check_cu(api, api.cuCtxSynchronize());
}

size_t free_memory() {
    TEKernels* k = nullptr;
    const Api& api = require_te(k);
    std::size_t f = 0, t = 0;
    check_cu(api, api.cuMemGetInfo_v2(&f, &t));
    return f;
}

template<int S>
void launch_sweep_level(const LaunchCtx<S>& ctx, int r, const int* level_nodes, int count, bool ignore_mask) {
    if (count <= 0 || ctx.pitch <= 0) return;
    TEKernels* k = nullptr;
    const Api& api = require_te(k);
    LaunchCtx<S> c = ctx;
    int ig = ignore_mask ? 1 : 0;
    void* args[] = {&c, &r, &level_nodes, &count, &ig};
    launch_2d(api, (S == 4) ? k->sweep4 : k->sweep20, (unsigned)((ctx.pitch + 255) / 256), (unsigned)count, 256, args);
}
template void launch_sweep_level<4>(const LaunchCtx<4>&, int, const int*, int, bool);
template void launch_sweep_level<20>(const LaunchCtx<20>&, int, const int*, int, bool);

template<int S, bool FIRST, bool SLOPES>
void launch_regrafts(
    const LaunchCtx<S>& ctx, int r,
    const CuGroup* groups, int n_groups,
    const CuMove* moves, const int* way_br, const int* way_side,
    float* ref_f, int32_t* ref_e, int max_depth,
    float* site_out, float* gap_out
) {
    if (n_groups <= 0 || ctx.pitch <= 0) return;
    TEKernels* k = nullptr;
    const Api& api = require_te(k);
    LaunchCtx<S> c = ctx;
    const int ref_slots = n_groups < 256 ? n_groups : 256;
    CUfunction fn = nullptr;
    if constexpr (S == 4) fn = FIRST ? k->reg4_tt : (SLOPES ? k->reg4_ft : k->reg4_ff);
    else                  fn = FIRST ? k->reg20_tt : (SLOPES ? k->reg20_ft : k->reg20_ff);
    void* args[] = {&c, &r, &groups, &n_groups, &moves, &way_br, &way_side, &ref_f, &ref_e, &max_depth, &site_out, &gap_out};
    launch_2d(api, fn, (unsigned)((ctx.pitch + 255) / 256), (unsigned)ref_slots, 256, args);
}
template void launch_regrafts<4, true, true>(const LaunchCtx<4>&, int, const CuGroup*, int, const CuMove*, const int*, const int*, float*, int32_t*, int, float*, float*);
template void launch_regrafts<4, false, true>(const LaunchCtx<4>&, int, const CuGroup*, int, const CuMove*, const int*, const int*, float*, int32_t*, int, float*, float*);
template void launch_regrafts<4, false, false>(const LaunchCtx<4>&, int, const CuGroup*, int, const CuMove*, const int*, const int*, float*, int32_t*, int, float*, float*);
template void launch_regrafts<20, true, true>(const LaunchCtx<20>&, int, const CuGroup*, int, const CuMove*, const int*, const int*, float*, int32_t*, int, float*, float*);
template void launch_regrafts<20, false, true>(const LaunchCtx<20>&, int, const CuGroup*, int, const CuMove*, const int*, const int*, float*, int32_t*, int, float*, float*);
template void launch_regrafts<20, false, false>(const LaunchCtx<20>&, int, const CuGroup*, int, const CuMove*, const int*, const int*, float*, int32_t*, int, float*, float*);

template<int S, bool FIRST, bool SLOPES>
void launch_interchanges(
    const LaunchCtx<S>& ctx, int r,
    const CuGroup* groups, int n_groups,
    const CuSwap* swaps, float* site_out
) {
    if (n_groups <= 0 || ctx.pitch <= 0) return;
    TEKernels* k = nullptr;
    const Api& api = require_te(k);
    LaunchCtx<S> c = ctx;
    CUfunction fn = nullptr;
    if constexpr (S == 4) fn = FIRST ? k->swp4_tt : (SLOPES ? k->swp4_ft : k->swp4_ff);
    else                  fn = FIRST ? k->swp20_tt : (SLOPES ? k->swp20_ft : k->swp20_ff);
    void* args[] = {&c, &r, &groups, &n_groups, &swaps, &site_out};
    launch_2d(api, fn, (unsigned)((ctx.pitch + 255) / 256), (unsigned)n_groups, 256, args);
}
template void launch_interchanges<4, true, true>(const LaunchCtx<4>&, int, const CuGroup*, int, const CuSwap*, float*);
template void launch_interchanges<4, false, true>(const LaunchCtx<4>&, int, const CuGroup*, int, const CuSwap*, float*);
template void launch_interchanges<4, false, false>(const LaunchCtx<4>&, int, const CuGroup*, int, const CuSwap*, float*);
template void launch_interchanges<20, true, true>(const LaunchCtx<20>&, int, const CuGroup*, int, const CuSwap*, float*);
template void launch_interchanges<20, false, true>(const LaunchCtx<20>&, int, const CuGroup*, int, const CuSwap*, float*);
template void launch_interchanges<20, false, false>(const LaunchCtx<20>&, int, const CuGroup*, int, const CuSwap*, float*);

template<int D>
void launch_close_blocks(const float* site_vals, const float* count_at_b0, int span, int n_cands, float* sums_out) {
    if (span <= 0 || n_cands <= 0) return;
    TEKernels* k = nullptr;
    const Api& api = require_te(k);
    const int total_hw = span * n_cands;
    CUfunction fn = (D == 1) ? k->close1 : ((D == 3) ? k->close3 : k->close5);
    void* args[] = {&site_vals, &count_at_b0, &span, &n_cands, &sums_out};
    launch_2d(api, fn, (unsigned)((total_hw + 15) / 16), 1, 256, args);
}
template void launch_close_blocks<1>(const float*, const float*, int, int, float*);
template void launch_close_blocks<3>(const float*, const float*, int, int, float*);
template void launch_close_blocks<5>(const float*, const float*, int, int, float*);

void launch_logs(float* site_vals, int pitch, int n_cands) {
    const std::size_t n = (std::size_t)pitch * n_cands;
    if (!n) return;
    TEKernels* k = nullptr;
    const Api& api = require_te(k);
    std::size_t nf = n;
    void* args[] = {&site_vals, &nf};
    launch_2d(api, k->logs, (unsigned)((n + 255) / 256), 1, 256, args);
}

template<int S>
void launch_root_like(const LaunchCtx<S>& ctx, int r, const CuEdge& root_e, float* like_out, int32_t* shift_out) {
    if (ctx.pitch <= 0) return;
    TEKernels* k = nullptr;
    const Api& api = require_te(k);
    LaunchCtx<S> c = ctx;
    CuEdge re = root_e;
    void* args[] = {&c, &r, &re, &like_out, &shift_out};
    launch_2d(api, (S == 4) ? k->root4 : k->root20, (unsigned)((ctx.pitch + 255) / 256), 1, 256, args);
}
template void launch_root_like<4>(const LaunchCtx<4>&, int, const CuEdge&, float*, int32_t*);
template void launch_root_like<20>(const LaunchCtx<20>&, int, const CuEdge&, float*, int32_t*);

template<int S>
void launch_down_eval(const LaunchCtx<S>& ctx, int r, const CuEdge* edges, int E, float* slope_out, float* joint_out) {
    if (ctx.span <= 0 || E <= 0) return;
    TEKernels* k = nullptr;
    const Api& api = require_te(k);
    LaunchCtx<S> c = ctx;
    const int total_hw = ctx.span * E;
    void* args[] = {&c, &r, &edges, &E, &slope_out, &joint_out};
    launch_2d(api, (S == 4) ? k->down4 : k->down20, (unsigned)((total_hw + 15) / 16), 1, 256, args);
}
template void launch_down_eval<4>(const LaunchCtx<4>&, int, const CuEdge*, int, float*, float*);
template void launch_down_eval<20>(const LaunchCtx<20>&, int, const CuEdge*, int, float*, float*);

template<int S>
void launch_bare(const LaunchCtx<S>& ctx, int r, const int* e_pos, const int* in_pos4, int n_edges, float* site_out) {
    if (n_edges <= 0 || ctx.pitch <= 0) return;
    TEKernels* k = nullptr;
    const Api& api = require_te(k);
    LaunchCtx<S> c = ctx;
    void* args[] = {&c, &r, &e_pos, &in_pos4, &n_edges, &site_out};
    launch_2d(api, (S == 4) ? k->bare4 : k->bare20, (unsigned)((ctx.pitch + 255) / 256), (unsigned)n_edges, 256, args);
}
template void launch_bare<4>(const LaunchCtx<4>&, int, const int*, const int*, int, float*);
template void launch_bare<20>(const LaunchCtx<20>&, int, const int*, const int*, int, float*);

void launch_bare_finish(const float* site_in, int pitch, int n_edges, float* out_vals) {
    if (n_edges <= 0 || pitch <= 0) return;
    TEKernels* k = nullptr;
    const Api& api = require_te(k);
    void* args[] = {&site_in, &pitch, &n_edges, &out_vals};
    launch_2d(api, k->bare_fin, (unsigned)((pitch + 255) / 256), (unsigned)n_edges, 256, args);
}

void launch_resample_sum(
    const float* x, int P, int first, int size, int rows,
    const int* place, const uint8_t* rare, const int* freq,
    int width, int draws, bool accumulate, float* y
) {
    if (rows <= 0 || width <= 0) return;
    TEKernels* k = nullptr;
    const Api& api = require_te(k);
    int acc_i = accumulate ? 1 : 0;
    void* args[] = {&x, &P, &first, &size, &rows, &place, &rare, &freq, &width, &draws, &acc_i, &y};
    launch_2d(api, k->resamp, (unsigned)((width + 127) / 128), (unsigned)rows, 128, args);
}

void launch_reduce_close_f64(const float* sums, int span, int n_cands, int n_fields, double* out) {
    const std::size_t total = (std::size_t)n_cands * n_fields;
    if (!total || span <= 0) return;
    TEKernels* k = nullptr;
    const Api& api = require_te(k);
    void* args[] = {&sums, &span, &n_cands, &n_fields, &out};
    launch_2d(api, k->red_close, (unsigned)((total + 255) / 256), 1, 256, args);
}

void launch_reduce_whole_f64(const float* in, int span, int E, int stride, int r, int acc_span, double* out) {
    const std::size_t total = (std::size_t)E * stride;
    if (!total || span <= 0) return;
    TEKernels* k = nullptr;
    const Api& api = require_te(k);
    void* args[] = {&in, &span, &E, &stride, &r, &acc_span, &out};
    launch_2d(api, k->red_whole, (unsigned)((total + 255) / 256), 1, 256, args);
}

} // namespace device
} // namespace pathml
} // namespace cladon
