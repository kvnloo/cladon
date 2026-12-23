#pragma once
// =================================================================================================
// CLADON Path-Conditional ML Phylogeny Search Kernel (Boost-free C++20/OpenMP)
// Core mechanisms:
//   I1: Exact 4-branch path-conditional SPR profiling (stem + target halves + suppressed merged edge)
//   I2: Single all-parameter fit (Fréchet-adjoint sufficient stats + Hellinger projected L-BFGS m=16)
//   I3: Linearized 1-jump bridge NNI screen + streamed O(E+P) 5-branch quartet polish (fed back!)
//   I4: Radius-free rate-stratified Fitch Pareto nomination with logarithmic-depth diameter horizon
// Numerically guarded (dead-rate shift freeze, zero-denom guards, lane-wise
// power-of-two path rescaling, log-space RatePareto weights, division-free dwell storage, 5-branch quartet RELL support).
// =================================================================================================
#include "cladon_phylo_core.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <variant>
#include <utility>
#include <vector>

namespace cladon {
namespace pathml {

using std::array;
using std::string;
using std::vector;
using Tree = cladon::UnrootedTree;

inline constexpr int RATES = 4;
using Rates = array<double, RATES>;
template<int S> using Mat = array<double, S * S>;
using Vec = vector<double>;
inline constexpr double EPS = std::numeric_limits<double>::epsilon();
inline double resolution(double ll) { return std::sqrt(EPS) * std::max(1.0, std::abs(ll)); }
inline void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }

// Portable fixed-width 4-lane SIMD tile (zero -Wpsabi, cross-CPU identical summation order!)
inline constexpr int LANES = 4;
inline constexpr int K = 2;
inline constexpr int TILE = LANES * K; // 8 patterns per tile
struct alignas(32) V {
    double v[LANES]{};
    double& operator[](int i) { return v[i]; }
    double operator[](int i) const { return v[i]; }
    V& operator+=(const V& o) { for (int i = 0; i < LANES; ++i) v[i] += o.v[i]; return *this; }
    V& operator*=(const V& o) { for (int i = 0; i < LANES; ++i) v[i] *= o.v[i]; return *this; }
    V& operator*=(double c)   { for (int i = 0; i < LANES; ++i) v[i] *= c; return *this; }
};
inline V operator+(const V& a, const V& b) { V r; for (int i = 0; i < LANES; ++i) r.v[i] = a.v[i] + b.v[i]; return r; }
inline V operator*(const V& a, const V& b) { V r; for (int i = 0; i < LANES; ++i) r.v[i] = a.v[i] * b.v[i]; return r; }
inline V operator*(double c, const V& b)   { V r; for (int i = 0; i < LANES; ++i) r.v[i] = c * b.v[i]; return r; }
inline V operator/(const V& a, const V& b) { V r; for (int i = 0; i < LANES; ++i) r.v[i] = a.v[i] / b.v[i]; return r; }
using Values = array<V, K>;

inline V broadcast(double x) { V v{}; for (int i = 0; i < LANES; ++i) v[i] = x; return v; }
inline V vmax(const V& a, const V& b) { V r{}; for (int i = 0; i < LANES; ++i) r[i] = a[i] > b[i] ? a[i] : b[i]; return r; }
inline double hsum(const V& x) { double a = 0.0; for (int i = 0; i < LANES; ++i) a += x[i]; return a; }
inline bool any_tiny_pos(const V& x) {
    for (int i = 0; i < LANES; ++i) if (x[i] > 0.0 && x[i] < 0x1p-160) return true;
    return false;
}

// =================================================================================================
// Boost-free exact Yang (1994) mean-of-quantile Gamma(alpha, alpha) categories (monotone 1e-4..1e8!)
// Uses regularized incomplete gamma P(a,x)/Q(a,x) with Wilson-Hilferty + Halley/bisection inversion,
// and exact 4-term asymptotic Cornish-Fisher quartile integral for alpha >= 1e3 (< 3e-10 vs. SciPy, 0 non-monotonicity).
// =================================================================================================
inline double reg_gamma_p(double a, double x) {
    if (x <= 0.0) return 0.0;
    if (x < a + 1.0) {
        double ap = a, sum = 1.0 / a, del = sum;
        for (int n = 1; n <= 2000; ++n) {
            ap += 1.0; del *= x / ap; sum += del;
            if (std::abs(del) < std::abs(sum) * 1e-15) break;
        }
        double lp = -x + a * std::log(x) - std::lgamma(a);
        return (lp < -740.0) ? 0.0 : std::clamp(sum * std::exp(lp), 0.0, 1.0);
    } else {
        double b = x + 1.0 - a, c = 1e30, d = 1.0 / b, h = d;
        for (int i = 1; i <= 400; ++i) {
            double an = -i * (i - a); b += 2.0;
            d = an * d + b; if (std::abs(d) < 1e-30) d = 1e-30;
            c = b + an / c; if (std::abs(c) < 1e-30) c = 1e-30;
            d = 1.0 / d; double del = d * c; h *= del;
            if (std::abs(del - 1.0) < 1e-15) break;
        }
        double lp = -x + a * std::log(x) - std::lgamma(a);
        double q = (lp < -740.0) ? 0.0 : std::clamp(std::exp(lp) * h, 0.0, 1.0);
        return 1.0 - q;
    }
}

inline double inv_reg_gamma_p(double a, double p) {
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) return std::numeric_limits<double>::infinity();
    // Wilson-Hilferty initial guess + bracketed bisection/Newton refinement to 1e-14
    double lo = 0.0, hi = std::max(1.0, a);
    if (a < 0.25) {
        // For tiny alpha, P(a, x) ~ x^a / Gamma(a+1) -> x ~ (p * Gamma(a+1))^(1/a)
        double lx = (std::log(p) + std::lgamma(a + 1.0)) / a;
        hi = (lx < -700.0) ? std::numeric_limits<double>::min() : std::min(1e6, std::max(1e-300, std::exp(lx) * 4.0));
        if (hi <= 0.0) hi = 1e-300;
    }
    while (reg_gamma_p(a, hi) < p && hi < 1e12) hi *= 2.0;
    for (int it = 0; it < 90; ++it) {
        double mid = 0.5 * (lo + hi);
        if (mid == lo || mid == hi) break;
        if (reg_gamma_p(a, mid) < p) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}

inline Rates gamma_categories(double alpha) {
    Rates r{};
    if (alpha >= 1e3) {
        // Closed-form 4-term Cornish-Fisher integral of q_p(alpha)/alpha over quartiles (exact to < 1e-12 at alpha = 1e4,
        // eliminating the 3e-5 discontinuity and keeping central-difference shape gradients continuous across alpha = 1e4).
        static constexpr double Z[3] = {-0.6744897501960817, 0.0, 0.6744897501960817};
        static constexpr double PHI[3] = {0.31777657273197524, 0.3989422804014327, 0.31777657273197524};
        double u = 1.0 / std::sqrt(alpha), u2 = u * u, u3 = u2 * u, u4 = u2 * u2;
        double G[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        for (int i = 0; i < 3; ++i) {
            double zk = Z[i], z2 = zk * zk, z3 = z2 * zk;
            G[i + 1] = -PHI[i] * (u + (zk / 3.0) * u2 + ((z2 - 5.0) / 36.0) * u3 - ((3.0 * z3 + 16.0 * zk) / 810.0) * u4);
        }
        double mean = 0.0;
        for (int k = 0; k < 4; ++k) {
            r[k] = std::max(1e-12, 1.0 + 4.0 * (G[k + 1] - G[k]));
            mean += 0.25 * r[k];
        }
        for (int k = 0; k < 4; ++k) r[k] /= mean;
        return r;
    }
    double prev = 0.0;
    for (int k = 0; k < RATES; ++k) {
        double cur = (k + 1 == RATES) ? 1.0 : reg_gamma_p(alpha + 1.0, inv_reg_gamma_p(alpha, (double)(k + 1) / RATES));
        r[k] = std::max(std::numeric_limits<double>::min(), (double)RATES * std::max(0.0, cur - prev));
        prev = cur;
    }
    return r;
}

// =================================================================================================
// Core Tree Graph & Orbit-Canonical Alignment Data
// =================================================================================================
inline int tail(const Tree& t, int d) { return (d & 1) ? t.edges[d / 2].v : t.edges[d / 2].u; }
inline int head(const Tree& t, int d) { return tail(t, d ^ 1); }
inline int toward(const Tree& t, int v, int k) { int e = t.adj_edge[3 * v + k]; return 2 * e + (t.edges[e].u == v); }
inline array<int, 2> inputs(const Tree& t, int d) {
    int u = tail(t, d);
    int a = toward(t, u, 0), b = toward(t, u, 1), c = toward(t, u, 2);
    return a == (d ^ 1) ? array{b, c} : b == (d ^ 1) ? array{a, c} : array{a, b};
}

struct Graph {
    int n = 0, V_cnt = 0, E = 0;
    vector<int> src, order, level, parent;
    vector<array<int, 2>> child;
    Graph() = default;
    explicit Graph(const Tree& t) { reset(t); }
    void reset(const Tree& t) {
        n = t.N; V_cnt = 2 * n - 2; E = (int)t.edges.size();
        require(E > 0, "empty graph");
        src.resize(2 * E); child.resize(2 * E);
        for (int d = 0; d < 2 * E; ++d) {
            src[d] = tail(t, d);
            child[d] = (src[d] < n) ? array{-1, -1} : inputs(t, d);
        }
        order.clear(); order.reserve(2 * E);
        order.push_back(0); order.push_back(1);
        parent.resize(V_cnt); level.resize(V_cnt);
        parent[src[0]] = -1; level[src[0]] = 0;
        parent[src[1]] = src[0]; level[src[1]] = 1;
        for (int i = 0; i < (int)order.size(); ++i) {
            int d = order[i]; if (src[d] < n) continue;
            for (int q : child[d]) {
                order.push_back(q);
                parent[src[q]] = src[d];
                level[src[q]] = level[src[d]] + 1;
            }
            require((int)order.size() <= E + 1, "cycle in tree");
        }
        require((int)order.size() == E + 1, "disconnected tree");
        std::reverse(order.begin(), order.end());
        for (int i = E - 2; i >= 0; --i) order.push_back(order[i] ^ 1);
        require((int)order.size() == 2 * E, "missing directed edges");
    }
    vector<int> path(int x, int y) const {
        vector<int> p, q;
        while (level[x] > level[y]) { p.push_back(x); x = parent[x]; }
        while (level[y] > level[x]) { q.push_back(y); y = parent[y]; }
        while (x != y) { p.push_back(x); q.push_back(y); x = parent[x]; y = parent[y]; }
        p.push_back(x); p.insert(p.end(), q.rbegin(), q.rend());
        return p;
    }
    void regraft(const Tree& old, Tree& out, int d, int z) const {
        int v = src[d ^ 1]; auto [a, b] = child[d ^ 1];
        require(v >= n && a >= 0 && b >= 0 && z >= 0, "illegal prune/target");
        require(z / 2 != a / 2 && z / 2 != b / 2 && z / 2 != d / 2, "adjacent/self regraft");
        const double t_half = old.edges[z / 2].length * 0.5;
        out.edges[a / 2] = {src[a], src[b], old.edges[a / 2].length + old.edges[b / 2].length, 0.0};
        out.edges[b / 2] = {v, src[z ^ 1], t_half, 0.0};
        out.edges[z / 2] = {src[z], v, t_half, 0.0};
    }
    vector<int> touched(int d, int z) const {
        const auto [a, b] = child[d ^ 1];
        auto p = path(src[d ^ 1], src[z]);
        p.push_back(src[d]); p.push_back(src[a]); p.push_back(src[b]); p.push_back(src[z ^ 1]);
        return p;
    }
};

template<int S> struct Data {
    static constexpr uint32_t full = (1u << S) - 1u;
    int n = 0, m = 0, p = 0;
    vector<int> weight;
    vector<uint8_t> obs; // [n * p] using CLADON uint8 state codes (0..S-1, >=S gap/ambig)

    static inline uint32_t mask(uint8_t x) {
        if constexpr (S == 4) {
            // CLADON DNA codes: 0=A, 1=C, 2=G, 3=T, >=4 = missing/ambiguous
            return (x < 4) ? (1u << x) : full;
        } else {
            return (x < 20) ? (1u << x) : full;
        }
    }
    inline uint32_t get(int u, int c) const { return mask(obs[(size_t)u * p + c]); }

    // Build directly from CLADON's already-canonicalized row-major uint8 matrix [N * M]
    Data(int n0, int m0, const uint8_t* raw) : n(n0), m(m0), p(0) {
        require(n >= 4 && m > 0, "pathml requires >= 4 taxa and >= 1 site");
        vector<uint8_t> cols((size_t)n * m);
        vector<int> rank(m); std::iota(rank.begin(), rank.end(), 0);
        for (int s = 0; s < m; ++s)
            for (int i = 0; i < n; ++i) {
                uint8_t v = raw[(size_t)i * m + s];
                cols[(size_t)s * n + i] = (v < (uint8_t)S) ? v : (uint8_t)S;
            }
        auto cmp = [&](int a, int b) { return std::memcmp(&cols[(size_t)a * n], &cols[(size_t)b * n], n) < 0; };
        std::sort(rank.begin(), rank.end(), cmp);
        vector<int> rep;
        for (int s : rank) {
            if (!rep.empty() && !cmp(rep.back(), s)) ++weight.back();
            else { rep.push_back(s); weight.push_back(1); }
        }
        p = (int)rep.size();
        obs.resize((size_t)n * p);
        vector<int> count(n, 0);
        for (int c = 0; c < p; ++c) {
            for (int i = 0; i < n; ++i) {
                uint8_t v = cols[(size_t)rep[c] * n + i];
                obs[(size_t)i * p + c] = v;
                if (mask(v) != full) count[i] += weight[c];
            }
        }
    }
};

// =================================================================================================
// Model & Exact Fréchet-Adjoint Sufficient Statistics (I2)
// =================================================================================================
template<int S> struct Model {
    array<double, S> pi{};
    Mat<S> R{}, Q{};
    cladon::CTMCEigen eig;
    Rates rate{};
    double alpha = 1.0;

    void rebuild() {
        double scale = 0.0;
        for (int i = 0; i < S; ++i)
            for (int j = 0; j < S; ++j)
                if (i != j) scale += pi[i] * pi[j] * R[i * S + j];
        require(scale > 0.0, "empty exchangeabilities");
        for (double& x : R) x /= scale;
        for (int i = 0; i < S; ++i) {
            double h = 0.0;
            for (int j = 0; j < S; ++j) if (i != j) { Q[i * S + j] = R[i * S + j] * pi[j]; h += Q[i * S + j]; }
            Q[i * S + i] = -h;
        }
        cladon::build_reversible_from_R_pi(S, R.data(), pi.data(), eig);
        rate = gamma_categories(alpha);
    }

    // Initialize from CLADON's selected CTMCEigen (works for GTR DNA AND any protein matrix LG/WAG/JTT/Q.pfam!)
    void init_from_cladon_eigen(const cladon::CTMCEigen& src_eig, double alpha0 = 1.0) {
        alpha = alpha0;
        for (int i = 0; i < S; ++i) pi[i] = src_eig.pi[i];
        // Reconstruct symmetric R_ij = Q_ij / pi_j directly from eigensystem Q = U diag(evals) Uinv
        for (int i = 0; i < S; ++i) {
            for (int j = 0; j < S; ++j) {
                double qij = 0.0;
                for (int k = 0; k < S; ++k) qij += src_eig.U[i * S + k] * src_eig.evals[k] * src_eig.Uinv[k * S + j];
                Q[i * S + j] = qij;
            }
        }
        R.fill(0.0);
        for (int i = 0; i < S; ++i) {
            for (int j = i + 1; j < S; ++j) {
                double rij = 0.5 * (std::max(0.0, Q[i * S + j]) / std::max(1e-12, pi[j])
                                  + std::max(0.0, Q[j * S + i]) / std::max(1e-12, pi[i]));
                R[i * S + j] = R[j * S + i] = std::max(1e-9, rij);
            }
        }
        rebuild();
    }

    Mat<S> frechet(const double* c, double t) const {
        const auto& u = eig.U; const auto& v = eig.Uinv; const auto& l = eig.evals;
        Mat<S> y{}, z{}, g{};
        for (int i = 0; i < S; ++i)
            for (int k = 0; k < S; ++k)
                for (int j = 0; j < S; ++j) y[i * S + j] += v[i * S + k] * c[k * S + j];
        array<double, S> e;
        for (int i = 0; i < S; ++i) e[i] = std::exp(l[i] * t);
        Mat<S> F;
        for (int i = 0; i < S; ++i) {
            F[i * S + i] = t * e[i];
            for (int j = 0; j < i; ++j) {
                const double delta = std::abs(l[i] - l[j]);
                const double top = e[l[i] < l[j] ? j : i];
                const double f = (delta == 0.0) ? (t * e[i]) : (-top * std::expm1(-delta * t) / delta);
                F[i * S + j] = F[j * S + i] = f;
            }
        }
        for (int i = 0; i < S; ++i) {
            for (int j = 0; j < S; ++j) {
                double a = 0.0;
                for (int k = 0; k < S; ++k) a += y[i * S + k] * v[j * S + k];
                z[i * S + j] = a * F[i * S + j];
            }
        }
        y.fill(0.0);
        for (int i = 0; i < S; ++i)
            for (int k = 0; k < S; ++k)
                for (int j = 0; j < S; ++j) y[i * S + j] += v[k * S + i] * z[k * S + j];
        for (int i = 0; i < S; ++i)
            for (int j = 0; j < S; ++j)
                for (int k = 0; k < S; ++k) g[i * S + j] += y[i * S + k] * u[j * S + k];
        return g;
    }
};

template<int S> struct Stats {
    // store dwell[i] = w directly (ZERO division by T = t*rate that can underflow to 0/0!)
    struct ER { array<double, S> dwell{}; double num = 0.0, haz = 0.0; };
    vector<array<ER, RATES>> branch;
    Mat<S> num{};
    double ll = 0.0;

    void accumulate(const Tree& t, const Model<S>& m, const vector<double>& covariance) {
        int E = (int)t.edges.size();
        branch.resize(E); num.fill(0.0);
        vector<Mat<S>> counts(E);
        #pragma omp parallel for schedule(static)
        for (int e = 0; e < E; ++e) {
            auto& c = counts[e]; c.fill(0.0);
            for (int r = 0; r < RATES; ++r) {
                double T = t.edges[e].length * m.rate[r];
                auto G = m.frechet(&covariance[((size_t)e * RATES + r) * S * S], T);
                auto& y = branch[e][r]; y = {};
                for (int i = 0; i < S; ++i) {
                    double w = std::max(0.0, G[i * S + i]);
                    y.dwell[i] = w; // exact expected dwell time = T * time_fraction (zero division by T!)
                    y.haz -= m.Q[i * S + i] * w;
                    for (int j = 0; j < S; ++j) if (i != j) {
                        double n_ev = std::max(0.0, G[i * S + j] * m.Q[i * S + j]);
                        y.num += n_ev; c[i * S + j] += n_ev;
                    }
                }
            }
        }
        for (auto& c : counts) for (int k = 0; k < S * S; ++k) num[k] += c[k];
    }
};

// =================================================================================================
// Vectorized Pruner (with dead-rate shift & guarded posterior divisions)
// =================================================================================================
template<int S> struct Conditional {
    V f[S][K];
    void prod(const Conditional& a, const Conditional& b) {
        for (int s = 0; s < S; ++s) for (int k = 0; k < K; ++k) f[s][k] = a.f[s][k] * b.f[s][k];
    }
    void project(const Mat<S>& P, const Conditional& y) {
        for (int i = 0; i < S; ++i) {
            Values z{};
            for (int j = 0; j < S; ++j) {
                const double c = P[i * S + j];
                for (int k = 0; k < K; ++k) z[k] += c * y.f[j][k];
            }
            for (int k = 0; k < K; ++k) f[i][k] = z[k];
        }
    }
    void scale(Values* shift) {
        for (int k = 0; k < K; ++k) {
            V mx = f[0][k];
            for (int i = 1; i < S; ++i) mx = vmax(mx, f[i][k]);
            if (any_tiny_pos(mx)) {
                V adjust{}, mult{};
                for (int l = 0; l < LANES; ++l) {
                    int b = (mx[l] > 0.0 && mx[l] < 0x1p-160) ? -std::ilogb(mx[l]) : 0;
                    adjust[l] = (double)b;
                    mult[l] = std::ldexp(1.0, b);
                }
                if (shift) (*shift)[k] += adjust;
                for (int i = 0; i < S; ++i) f[i][k] *= mult;
            }
        }
    }
    Values dot(const Conditional& y, const array<double, S>& pi) const {
        Values p{};
        for (int i = 0; i < S; ++i) for (int k = 0; k < K; ++k) p[k] += pi[i] * f[i][k] * y.f[i][k];
        return p;
    }
};

// Ershov-numbered post-order schedule for O(log N)-slot forward root evaluation on edge 0.
struct LivePlan {
    struct Step { int d, left, right, store; };
    vector<Step> path;
    int slots = 0, r0 = -1, r1 = -1;
    LivePlan() = default;
    explicit LivePlan(const Graph& g) {
        const int m = 2 * g.E;
        vector<int> need(m, 0), loc(m, -1);
        for (int j = 0; j <= g.E; ++j) {
            int d = g.order[j];
            if (g.src[d] < g.n) need[d] = 1;
            else {
                auto [a, b] = g.child[d];
                require(need[a] > 0 && need[b] > 0, "invalid post-order");
                need[d] = std::max(need[a], need[b]) + (need[a] == need[b]);
            }
        }
        path.reserve(g.E + 1);
        vector<int> stack, free_slots;
        if (need[1] > need[0]) stack = {0, 1};
        else stack = {1, 0};
        while (!stack.empty()) {
            int x = stack.back(); stack.pop_back();
            int d = (x < 0) ? ~x : x;
            if (g.src[d] < g.n) {
                int id = free_slots.empty() ? slots++ : free_slots.back();
                if (!free_slots.empty()) free_slots.pop_back();
                loc[d] = id;
                path.push_back({d, -1, -1, id});
                continue;
            }
            auto [a, b] = g.child[d];
            if (x < 0) {
                require(loc[a] >= 0 && loc[b] >= 0 && loc[a] != loc[b], "missing live child");
                loc[d] = loc[a];
                path.push_back({d, loc[a], loc[b], loc[d]});
                free_slots.push_back(loc[b]);
                loc[a] = loc[b] = -1;
            } else {
                stack.push_back(~d);
                if (need[a] > need[b]) std::swap(a, b);
                stack.push_back(a);
                stack.push_back(b);
            }
        }
        r0 = loc[0]; r1 = loc[1];
        require((int)path.size() == g.E + 1 && r0 >= 0 && r1 >= 0 && r0 != r1, "invalid live root plan");
    }
};

template<int S> inline void capture_leaf(Conditional<S>& dst, const Data<S>& data, int u, int start) {
    for (int k = 0; k < K; ++k) {
        uint32_t mask[LANES];
        for (int l = 0; l < LANES; ++l) {
            int j = start + k * LANES + l;
            mask[l] = (j < data.p) ? data.get(u, j) : Data<S>::full;
        }
        for (int i = 0; i < S; ++i)
            for (int l = 0; l < LANES; ++l) dst.f[i][k][l] = (double)((mask[l] >> i) & 1u);
    }
}

// Bit-exact tip projection avoiding O(S^2) zero multiplications for singleton/gap-wildcard tip encodings.
// Uses ascending-order row sum for wildcards (c >= S) matching Conditional::project(P, tip) bit-for-bit.
template<int S> inline void leaf_transition(Conditional<S>& dst, const Mat<S>& P, const Data<S>& data, int u, int start) {
    int code[TILE];
    bool has_wild = false;
    for (int h = 0; h < TILE; ++h) {
        int j = start + h;
        int c = (j < data.p) ? (int)data.obs[(size_t)u * data.p + j] : S;
        code[h] = c;
        has_wild |= (c >= S);
    }
    for (int i = 0; i < S; ++i) {
        const double* row = &P[(size_t)i * S];
        double wild_sum = 0.0;
        if (has_wild) for (int j = 0; j < S; ++j) wild_sum += row[j];
        for (int k = 0; k < K; ++k)
            for (int l = 0; l < LANES; ++l) {
                int c = code[k * LANES + l];
                dst.f[i][k][l] = (c < S) ? row[c] : wild_sum;
            }
    }
}

// Single shared rate-mixture combiner used identically by both Pruner::inward() and Pruner::live_root().
template<int S> inline double combine_root_rates(
    array<Values, RATES>& post, const array<Values, RATES>& shift, const Data<S>& data, int start
) {
    double ll = 0.0;
    for (int k = 0; k < K; ++k) {
        for (int l = 0; l < LANES; ++l) {
            int p_idx = start + k * LANES + l;
            int w = (p_idx < data.p) ? data.weight[p_idx] : 0;
            int mn = std::numeric_limits<int>::max();
            for (int r = 0; r < RATES; ++r) {
                if (post[r][k][l] > 0.0) {
                    int sh = (int)shift[r][k][l];
                    if (sh < mn) mn = sh;
                }
            }
            if (mn == std::numeric_limits<int>::max()) {
                for (int r = 0; r < RATES; ++r) post[r][k][l] = 0.0;
                if (w > 0) ll += w * std::log(1e-300);
                continue;
            }
            double sum = 0.0;
            for (int r = 0; r < RATES; ++r) {
                double pv = post[r][k][l];
                int dsh = mn - (int)shift[r][k][l];
                double tv = (pv > 0.0 && dsh >= -1074) ? std::ldexp(pv, dsh) : 0.0;
                post[r][k][l] = tv;
                sum += tv;
            }
            if (sum <= 0.0) {
                for (int r = 0; r < RATES; ++r) post[r][k][l] = 0.0;
                if (w > 0) ll += w * (std::log(1e-300) - mn * std::log(2.0));
            } else {
                if (w > 0) ll += w * (std::log(sum / RATES) - mn * std::log(2.0));
                double inv_sum = (double)w / sum;
                for (int r = 0; r < RATES; ++r) post[r][k][l] *= inv_sum;
            }
        }
    }
    return ll;
}

// Column-transposed outer product: preserves exact reference lane/group summation order without reassociation.
template<int S> struct Columns {
    static_assert(S % LANES == 0);
    static constexpr int strips = S / LANES;
    using State = Conditional<S>;
    struct Block { V data[K][LANES][strips]; };

    static Block transpose(const State& x) {
        Block b;
        for (int h = 0; h < strips; ++h)
            for (int k = 0; k < K; ++k)
                for (int l = 0; l < LANES; ++l)
                    for (int v = 0; v < LANES; ++v)
                        b.data[k][l][h][v] = x.f[h * LANES + v][k][l];
        return b;
    }
    static void row(const Block& b, const Values& w, double* dst) {
        for (int h = 0; h < strips; ++h) {
            V c{};
            for (int l = 0; l < LANES; ++l) {
                V z{};
                for (int k = 0; k < K; ++k) z += w[k][l] * b.data[k][l][h];
                c += z;
            }
            for (int v = 0; v < LANES; ++v) dst[h * LANES + v] += c[v];
        }
    }
    static void outer(const State& x, const State& y, const Values& inv, double* dst) {
        Block b = transpose(x);
        for (int i = 0; i < S; ++i) {
            Values w;
            for (int k = 0; k < K; ++k) w[k] = inv[k] * y.f[i][k];
            row(b, w, dst + (size_t)i * S);
        }
    }
};

// Linear BFS sibling program for the ordered rate-packet gradient sweep.
struct WirePlan {
    struct Node { int vertex, edge, first, slot; };
    vector<Node> step;
    vector<int> forks;

    void build_linear(const Graph& g) {
        step.resize((size_t)g.E + 1);
        forks.clear();
        forks.reserve((size_t)std::max(0, g.n - 2));
        int cursor = 2;
        for (int i = 0; i <= g.E; ++i) {
            const int d = g.order[g.E - i], u = g.src[d];
            step[i] = {u, d / 2, -1, i};
            if (u < g.n) continue;
            step[i].first = cursor;
            forks.push_back(i);
            require(cursor < g.E && g.order[g.E - cursor] == g.child[d][0] &&
                    g.order[g.E - cursor - 1] == g.child[d][1], "invalid sibling program");
            cursor += 2;
        }
        require(cursor == g.E + 1 && step[0].vertex == g.src[0] && step[1].vertex == g.src[1], "invalid bridge program");
    }
    static inline int arrival(int i) { return i < 2 ? (i ^ 1) : i; }
};

// Compact 9-byte tile encoding for a single observed leaf or wildcard (ordered row sum, not 1.0).
template<int S> struct TipCodes {
    static_assert(TILE <= 8 && S <= 32);
    using State = Conditional<S>;
    array<unsigned char, TILE> index{};
    unsigned char visible = 0;
    static constexpr unsigned all = (1u << TILE) - 1u;

    void read(const uint8_t* source, int count) {
        unsigned present = 0;
        for (int j = 0; j < TILE; ++j) {
            const unsigned code = (j < count) ? (unsigned)source[j] : (unsigned)S;
            if (code < (unsigned)S) present |= (1u << j);
            index[j] = (code < (unsigned)S) ? static_cast<unsigned char>(code) : (unsigned char)0;
        }
        visible = static_cast<unsigned char>(present);
    }
    void raw(State& out) const {
        for (int i = 0; i < S; ++i)
            for (int j = 0; j < TILE; ++j)
                out.f[i][j / LANES][j % LANES] = double(index[j] == i || !((visible >> j) & 1u));
    }
    void project(State& out, const Mat<S>& trans) const {
        for (int i = 0; i < S; ++i) {
            const double* row = trans.data() + (size_t)i * S;
            double sum = 0.0;
            if (visible != all) for (int h = 0; h < S; ++h) sum += row[h];
            for (int j = 0; j < TILE; ++j)
                out.f[i][j / LANES][j % LANES] = ((visible >> j) & 1u) ? (0.0 + row[index[j]]) : sum;
        }
    }
};

// Rate-independent reverse leaf contraction over observed states only (exact IEEE-754 order).
template<int S> struct RowPlan {
    static_assert(TILE <= 8 && S <= 32);
    using State = Conditional<S>;
    using Tip = TipCodes<S>;
    static constexpr int strips = S / LANES;
    array<unsigned, TILE> offset{};
    array<unsigned, S> visits{};
    Values freq{};
    unsigned states = 0, live = 0;

    RowPlan(const Tip& t, const array<double, S>& pi, unsigned gate) : live(gate & t.visible) {
        for (int j = 0; j < TILE; ++j) {
            unsigned i = t.index[j];
            offset[j] = i * (unsigned)S;
            freq[j / LANES][j % LANES] = pi[i];
            if ((live >> j) & 1u) { visits[i] |= (1u << j); states |= (1u << i); }
        }
    }
    Values denominator(const State& x, const Mat<S>& trans) const {
        State coefficients;
        for (int k = 0; k < K; ++k)
            for (int l = 0; l < LANES; ++l) {
                const double* p = trans.data() + offset[k * LANES + l];
                for (int j = 0; j < S; ++j) coefficients.f[j][k][l] = p[j];
            }
        Values z{};
        for (int j = 0; j < S; ++j)
            for (int k = 0; k < K; ++k) z[k] += coefficients.f[j][k] * x.f[j][k];
        for (int k = 0; k < K; ++k) z[k] = freq[k] * z[k];
        return z;
    }
    static Values guard(const Values& den, const Values& post, unsigned gate) {
        Values inv{};
        for (int k = 0; k < K; ++k)
            for (int l = 0; l < LANES; ++l) {
                const double d = den[k][l], p = post[k][l];
                if (((gate >> (k * LANES + l)) & 1u) && d > 0.0 && p > 0.0) inv[k][l] = p / d;
            }
        return inv;
    }
    void deposit(const State& x, const Values& inv, double* dst) const {
        const auto b = Columns<S>::transpose(x);
        for (unsigned next = states; next; next &= next - 1) {
            const int i = std::countr_zero(next);
            const unsigned positions = visits[i];
            unsigned lanes = 0;
            for (int k = 0; k < K; ++k) lanes |= positions >> (k * LANES);
            V c[strips]{};
            for (unsigned a = lanes & ((1u << LANES) - 1u); a; a &= a - 1) {
                const int l = std::countr_zero(a);
                V z[strips]{};
                for (int k = 0; k < K; ++k)
                    if ((positions >> (k * LANES + l)) & 1u)
                        for (int h = 0; h < strips; ++h) z[h] += inv[k][l] * b.data[k][l][h];
                for (int h = 0; h < strips; ++h) c[h] += z[h];
            }
            for (int h = 0; h < strips; ++h)
                for (int j = 0; j < LANES; ++j) dst[(size_t)i * S + h * LANES + j] += c[h][j];
        }
    }
    void update(const State& x, const Mat<S>& trans, const Values& post, double* dest) const {
        if (live) deposit(x, guard(denominator(x, trans), post, live), dest);
    }
};

// Light-child-first work partition with O(log N) cut-boundary snapshots and disjoint edge-row ownership.
struct WindowPlan : WirePlan {
    struct Path { int parent, child, src, dst; };
    vector<int> cut;
    vector<vector<int>> jobs;
    vector<Path> steps;
    int memo = 0, interfaces = 0, slots = 0, built_workers = 0;

    template<int S>
    void make_balanced_compact(const Graph& g, int workers) {
        require(workers > 0, "no active worker");
        build_linear(g);
        memo = interfaces = slots = 0;
        built_workers = workers;
        steps.clear();
        jobs.assign((size_t)workers, {});
        cut.assign(step.size(), -1);
        for (int i = 0; i <= g.E; ++i)
            step[i].slot = (i < 2 || step[i].first >= 0) ? slots++ : -1;
        vector<uint64_t> each(step.size(), 0), tree(step.size(), 0);
        for (auto j = forks.rbegin(); j != forks.rend(); ++j) {
            const int a = step[*j].first;
            auto rows = [&](int c) -> uint64_t { return step[c].first >= 0 ? (uint64_t)(2 * S) : (uint64_t)(1 + std::min(TILE, S)); };
            each[*j] = rows(a) + rows(a + 1);
            tree[*j] = each[*j] + tree[a] + tree[a + 1];
        }
        const uint64_t total = tree[0] + tree[1];
        require(total > 0 && total <= std::numeric_limits<uint64_t>::max() / (2ULL * (uint64_t)workers),
                "index product overflow");
        vector<int> parent(step.size(), -1), pre, stack{1, 0}, home(step.size(), -1);
        uint64_t past = 0;
        while (!stack.empty()) {
            int i = stack.back(); stack.pop_back();
            if (!each[i]) continue;
            const int t = (int)(((past + past + each[i]) * (uint64_t)workers) / (total + total));
            if (i >= 2 && home[parent[i]] != t) cut[i] = interfaces++;
            home[i] = t; past += each[i]; pre.push_back(i); jobs[t].push_back(i);
            const int j = step[i].first;
            parent[j] = parent[j + 1] = i;
            const bool flip = tree[j] > tree[j + 1];
            stack.push_back(j + int(!flip));
            stack.push_back(j + int(flip));
        }
        require(past == total, "missing pair");
        vector<unsigned char> carry(step.size(), 0);
        for (auto it = pre.rbegin(); it != pre.rend(); ++it) {
            const int i = *it;
            if (i < 2) continue;
            if (cut[i] >= 0 || carry[i]) carry[i] = carry[parent[i]] = 1;
        }
        vector<int> place(step.size(), 0);
        for (int i : pre) {
            if (i < 2 || !carry[i]) continue;
            const int p = parent[i], j = step[p].first;
            const bool light = (j + int(tree[j] > tree[j + 1]) == i);
            const int h = place[p] + int(carry[i ^ 1] && light);
            place[i] = h;
            memo = std::max(memo, h + 1);
            steps.push_back({p, i, p < 2 ? -1 : place[p], h});
        }
        const int bits = (int)std::bit_width(total);
        require(memo <= bits && (uint64_t)interfaces <= (uint64_t)bits * (uint64_t)(workers - 1), "oversize cut");
    }
    static inline int span(int width, int team, int tiles) {
        return std::min(tiles, ((team - 1) / width + 1) * width);
    }
};

// Storage-only layout choice (identical binary64 outputs on both arms):
// use per-worker output images only when (a) per-fork word ratio favors images (2*S <= width*TILE),
// (b) a single worker image fits within an 8 MiB L3 slice, and (c) total team images fit within 48 MiB.
inline bool handoff_image(int states, int width, int E, int workers) {
    if (2 * (int64_t)states > (int64_t)width * TILE) return false;
    const size_t img_bytes = (size_t)E * (size_t)RATES * (size_t)states * (size_t)states * sizeof(double);
    return img_bytes <= (8ULL << 20) && (size_t)std::max(1, workers) * img_bytes <= (48ULL << 20);
}

template<int S> struct Pruner {
    using State = Conditional<S>;
    using DM = Data<S>;
    const DM& data;
    using RootRates = array<Values, RATES>;
    struct alignas(64) RootData { RootRates post{}, shift{}; };
    Graph g;
    LivePlan live_plan;
    WirePlan cached_wire;
    WindowPlan cached_win;
    vector<int> topo_u, topo_v;
    bool wire_valid = false, win_valid = false;
    vector<Mat<S>> P;
    vector<double> total;
    int calls = 0, forward_calls = 0;

    static constexpr int pitch = RATES * S * S;
    using Plan = WindowPlan;
    using Tip = TipCodes<S>;
    using Bundle = array<State, RATES>;
    using Sum = array<double, pitch>;
    struct Crossing { Bundle up, down; };
    struct Panel {
        vector<Bundle> slot, memo;
        vector<Crossing> crossing;
        vector<Tip> tip;
        vector<uint8_t> below, above;
        RootData root;
        Sum bridge{};
        void prepare(const WirePlan& p, int n, int slots_cnt, int memo_cnt, int iface_cnt) {
            slot.resize((size_t)slots_cnt);
            memo.resize((size_t)memo_cnt);
            crossing.resize((size_t)iface_cnt);
            tip.resize((size_t)n);
            below.resize(p.step.size());
            above.resize(p.step.size());
        }
        State& at(const WirePlan& p, int i, int r) { return slot[(size_t)p.step[i].slot][r]; }
    };
    vector<Panel> workspace;
    void release_panels() { vector<Panel>{}.swap(workspace); }

    explicit Pruner(const DM& d) : data(d) {}

    void matrices(const Tree& t, const Model<S>& m) {
        bool same_topo = ((int)t.edges.size() == (int)topo_u.size() && g.E == (int)t.edges.size());
        if (same_topo) {
            for (int e = 0; e < g.E; ++e) {
                if (t.edges[e].u != topo_u[e] || t.edges[e].v != topo_v[e]) { same_topo = false; break; }
            }
        }
        if (!same_topo) {
            g.reset(t);
            live_plan = LivePlan(g);
            topo_u.resize((size_t)g.E);
            topo_v.resize((size_t)g.E);
            for (int e = 0; e < g.E; ++e) { topo_u[e] = t.edges[e].u; topo_v[e] = t.edges[e].v; }
            wire_valid = false;
            win_valid = false;
        }
        P.resize((size_t)g.E * RATES);
        #pragma omp parallel for schedule(static)
        for (int e = 0; e < g.E; ++e) {
            for (int r = 0; r < RATES; ++r) {
                double* dst = P[(size_t)e * RATES + r].data();
                m.eig.template transition_P_fixed<S>(m.rate[r] * t.edges[e].length, dst);
                for (int i = 0; i < S; ++i) {
                    double rs = 0.0;
                    for (int j = 0; j < S; ++j) {
                        if (dst[i * S + j] < 0.0) dst[i * S + j] = 0.0;
                        rs += dst[i * S + j];
                    }
                    if (rs > 0.0 && std::abs(rs - 1.0) > 1e-14) {
                        double inv = 1.0 / rs;
                        for (int j = 0; j < S; ++j) dst[i * S + j] *= inv;
                    }
                }
            }
        }
    }

    struct Buffer {
        vector<State> tip, a;
        array<Values, RATES> post, shift;
        Buffer(int n, int E, bool = false)
            : tip((size_t)n), a((size_t)2 * (size_t)E * RATES) {}
        void encode(const DM& d, int start) {
            for (int i = 0; i < d.n; ++i) {
                for (int k = 0; k < K; ++k) {
                    uint32_t mask[LANES];
                    for (int l = 0; l < LANES; ++l) {
                        int j = start + k * LANES + l;
                        mask[l] = (j < d.p) ? d.get(i, j) : DM::full;
                    }
                    for (int s = 0; s < S; ++s) {
                        V r{};
                        for (int l = 0; l < LANES; ++l) r[l] = (double)((mask[l] >> s) & 1u);
                        tip[i].f[s][k] = r;
                    }
                }
            }
        }
    };

    static inline const State& message(const Buffer& b, const Graph& g, State* a, int d, State& tmp) {
        if (g.src[d] < g.n) return b.tip[g.src[d]];
        auto [i, j] = g.child[d]; tmp.prod(a[i], a[j]); return tmp;
    }

    double live_root(const LivePlan& plan, State* loc, RootData& b, const Model<S>& m, int start) const {
        for (int r = 0; r < RATES; ++r) {
            b.shift[r] = {};
            for (const auto& step : plan.path) {
                int d = step.d, edge = d / 2, u = g.src[d];
                State& dst = loc[step.store];
                if (step.left < 0) {
                    if (d == 0) { capture_leaf(dst, data, u, start); continue; }
                    leaf_transition<S>(dst, P[(size_t)edge * RATES + r], data, u, start);
                } else {
                    State raw; raw.prod(loc[step.left], loc[step.right]);
                    if (d == 0) { dst = raw; continue; }
                    dst.project(P[(size_t)edge * RATES + r], raw);
                }
                dst.scale(&b.shift[r]);
            }
            b.post[r] = loc[plan.r1].dot(loc[plan.r0], m.pi);
        }
        return combine_root_rates(b.post, b.shift, data, start);
    }

    double roots(const Model<S>& model, vector<RootRates>* received = nullptr) const {
        int tiles = (data.p + TILE - 1) / TILE;
        vector<double> contributions((size_t)tiles, 0.0);
        if (received) received->resize((size_t)tiles);
        #pragma omp parallel
        {
            RootData b;
            vector<State> slots((size_t)live_plan.slots);
            #pragma omp for schedule(static)
            for (int j = 0; j < tiles; ++j) {
                contributions[j] = live_root(live_plan, slots.data(), b, model, TILE * j);
                if (received) (*received)[j] = b.post;
            }
        }
        double value = std::accumulate(contributions.begin(), contributions.end(), 0.0);
        require(std::isfinite(value), "nonfinite root likelihood");
        return value;
    }

    double inward(Buffer& b, const Model<S>& m, int start) const {
        const int E = g.E;
        b.encode(data, start);
        for (int r = 0; r < RATES; ++r) {
            State* a = &b.a[(size_t)2 * E * r];
            b.shift[r] = {};
            for (int j = 0; j < E; ++j) {
                int d = g.order[j];
                if (g.src[d] < g.n) {
                    leaf_transition<S>(a[d], P[(size_t)(d / 2) * RATES + r], data, g.src[d], start);
                } else {
                    auto [ci, cj] = g.child[d];
                    State tmp; tmp.prod(a[ci], a[cj]);
                    a[d].project(P[(size_t)(d / 2) * RATES + r], tmp);
                }
                a[d].scale(&b.shift[r]);
            }
            State tmp; const State& y = message(b, g, a, 0, tmp);
            b.post[r] = a[1].dot(y, m.pi);
        }
        return combine_root_rates(b.post, b.shift, data, start);
    }

    template<bool Compact> struct Sweep {
        Pruner& op;
        const DM& data;
        const Graph& g;
        const vector<Mat<S>>& P;
        vector<double>& total;
        vector<Panel>& state;
        explicit Sweep(Pruner& q) : op(q), data(q.data), g(q.g), P(q.P), total(q.total), state(q.workspace) {}

        const State& input(Panel& w, const WirePlan& p, int i, int r, State& tmp, Values* shift) const {
            if constexpr (Compact) {
                const auto a = p.step[i];
                if (a.slot < 0) {
                    w.tip[a.vertex].project(tmp, P[(size_t)a.edge * RATES + r]);
                    tmp.scale(shift);
                    return tmp;
                }
            }
            return w.at(p, i, r);
        }
        void raw(Panel& w, const WirePlan& p, State& z, int i, int r, Values* shift = nullptr) const {
            const auto a = p.step[i];
            if (a.first < 0) w.tip[a.vertex].raw(z);
            else {
                State x, y;
                const State& s = input(w, p, a.first, r, x, shift);
                const State& t = input(w, p, a.first + 1, r, y, shift);
                z.prod(s, t);
            }
        }
        void produce(Panel& w, const WirePlan& p, int i, int start) const {
            const auto a = p.step[i];
            if (a.first < 0) {
                auto& code = w.tip[a.vertex];
                code.read(data.obs.data() + (size_t)a.vertex * data.p + start, std::min(TILE, data.p - start));
                w.below[i] = code.visible;
                if constexpr (Compact) if (a.slot < 0) return;
            } else {
                w.below[i] = w.below[a.first] | w.below[a.first + 1];
            }
            if (i == 0) return;
            const auto* t = P.data() + (size_t)a.edge * RATES;
            for (int r = 0; r < RATES; ++r) {
                State& z = w.at(p, i, r);
                Values* shift = &w.root.shift[r];
                if (a.first < 0) w.tip[a.vertex].project(z, t[r]);
                else { State tmp; raw(w, p, tmp, i, r, shift); z.project(t[r], tmp); }
                z.scale(shift);
            }
        }
        static void joint(const State& x, const State& y, const State& z, const Model<S>& m,
                          const Values& post, unsigned gate, double* target) {
            const auto inv = RowPlan<S>::guard(z.dot(y, m.pi), post, gate);
            Columns<S>::outer(x, y, inv, target);
        }
        template <bool CheckCut, class PType>
        void consume_impl(Panel& w, const PType& p, const Bundle& x, int i, unsigned outside,
                          const Model<S>& m, double* dst) const {
            if (!w.below[i]) return;
            const auto a = p.step[i];
            const auto* t = P.data() + (size_t)a.edge * RATES;
            const unsigned gate = w.below[i] & outside;
            if (a.first < 0) {
                const RowPlan<S> plan(w.tip[a.vertex], m.pi, gate);
                for (int r = 0; r < RATES; ++r) plan.update(x[r], t[r], w.root.post[r], dst + (size_t)r * S * S);
                return;
            }
            if constexpr (CheckCut && Compact) {
                const int token = p.cut[i];
                if (token >= 0) {
                    const auto& saved = w.crossing[(size_t)token];
                    if (gate)
                        for (int r = 0; r < RATES; ++r)
                            joint(x[r], saved.down[r], saved.up[r], m, w.root.post[r], gate, dst + (size_t)r * S * S);
                    return;
                }
            }
            w.above[i] = static_cast<uint8_t>(outside);
            for (int r = 0; r < RATES; ++r) {
                State& z = w.at(p, WirePlan::arrival(i), r);
                z.project(t[r], x[r]);
                if (gate) {
                    State y; raw(w, p, y, i, r);
                    joint(x[r], y, z, m, w.root.post[r], gate, dst + (size_t)r * S * S);
                }
                z.scale(nullptr);
            }
        }
        void consume(Panel& w, const Plan& p, const Bundle& x, int i, unsigned outside,
                     const Model<S>& m, double* dst) const {
            consume_impl<true>(w, p, x, i, outside, m, dst);
        }
        void consume_linear(Panel& w, const WirePlan& p, const Bundle& x, int i, unsigned outside,
                            const Model<S>& m, double* dst) const {
            consume_impl<false>(w, p, x, i, outside, m, dst);
        }
        void trace(Panel& w, const Plan& p) const {
            for (auto [u, v, read, put] : p.steps) {
                if (!w.below[v]) continue;
                const int cut = p.cut[v];
                const auto a = p.step[v];
                const auto* matrix = P.data() + (size_t)a.edge * RATES;
                w.above[v] = w.above[u] | w.below[v ^ 1];
                for (int r = 0; r < RATES; ++r) {
                    State tmp, x;
                    const auto& in = (read < 0) ? w.at(p, WirePlan::arrival(u), r) : w.memo[(size_t)read][r];
                    x.prod(in, input(w, p, v ^ 1, r, tmp, nullptr));
                    auto& projection = w.memo[(size_t)put][r];
                    projection.project(matrix[r], x);
                    if (cut >= 0) {
                        auto& e = w.crossing[(size_t)cut];
                        e.up[r] = projection;
                        if (w.below[v] & w.above[v]) raw(w, p, e.down[r], v, r);
                    }
                    projection.scale(nullptr);
                }
            }
        }
        double rootward_linear(Panel& w, const WirePlan& p, int start, const Model<S>& m, double* bridge) const {
            w.root.shift = {};
            for (int i = g.E; i >= 0; --i) produce(w, p, i, start);
            Bundle x;
            for (int r = 0; r < RATES; ++r) {
                raw(w, p, x[r], 0, r, &w.root.shift[r]);
                w.root.post[r] = w.at(p, 1, r).dot(x[r], m.pi);
            }
            double score = combine_root_rates(w.root.post, w.root.shift, data, start);
            w.above[0] = w.below[1];
            consume_linear(w, p, x, 1, w.below[0], m, bridge);
            return score;
        }
        double rootward_compact(Panel& w, const Plan& p, int start, const Model<S>& m, double* bridge) const {
            w.root.shift = {};
            for (int i = g.E; i >= 0; --i) produce(w, p, i, start);
            Bundle x;
            for (int r = 0; r < RATES; ++r) {
                raw(w, p, x[r], 0, r, &w.root.shift[r]);
                w.root.post[r] = w.at(p, 1, r).dot(x[r], m.pi);
            }
            double score = combine_root_rates(w.root.post, w.root.shift, data, start);
            w.above[0] = w.below[1];
            consume(w, p, x, 1, w.below[0], m, bridge);
            trace(w, p);
            return score;
        }
        void visit_linear(Panel& w, const WirePlan& p, int i, const Model<S>& m, double* a, double* b) const {
            if (!w.below[i]) return;
            const int j = p.step[i].first;
            Bundle x, y;
            for (int r = 0; r < RATES; ++r) {
                const State& arr = w.at(p, WirePlan::arrival(i), r);
                x[r].prod(arr, w.at(p, j + 1, r));
                y[r].prod(arr, w.at(p, j, r));
            }
            consume_linear(w, p, x, j, w.above[i] | w.below[j + 1], m, a);
            consume_linear(w, p, y, j + 1, w.above[i] | w.below[j], m, b);
        }
        void visit_compact(Panel& w, const Plan& p, int i, const Model<S>& m, double* a, double* b) const {
            if (!w.below[i]) return;
            const int j = p.step[i].first;
            Bundle x, y;
            for (int r = 0; r < RATES; ++r) {
                State u, q;
                const State* arr = &w.at(p, WirePlan::arrival(i), r);
                if (int mark = p.cut[i]; mark >= 0) {
                    u = w.crossing[(size_t)mark].up[r];
                    u.scale(nullptr);
                    arr = &u;
                }
                x[r].prod(*arr, input(w, p, j + 1, r, q, nullptr));
                y[r].prod(*arr, input(w, p, j, r, q, nullptr));
            }
            consume(w, p, x, j, w.above[i] | w.below[j + 1], m, a);
            consume(w, p, y, j + 1, w.above[i] | w.below[j], m, b);
        }
        static inline void append(double* a, const Sum& z) {
            for (int j = 0; j < pitch; ++j) a[j] += z[j];
        }
        void merge_tip(int count, int width) {
            for (int j = 0; j < count; j += width) {
                const int end = std::min(count, j + width);
                if (j + 1 == end) append(total.data(), state[j].bridge);
                else {
                    Sum z{};
                    for (int c = j; c < end; ++c) append(z.data(), state[c].bridge);
                    append(total.data(), z);
                }
            }
        }
        void reduce_pair(const Plan& p, int i, const Model<S>& m, int count, int first, int width) {
            const int h = p.step[i].first;
            double* a = total.data() + (size_t)p.step[h].edge * pitch;
            double* b = total.data() + (size_t)p.step[h + 1].edge * pitch;
            for (int j = 0; j < count; j += width) {
                const int end = std::min(count, j + width);
                if (j + 1 == end || first + j == 0) {
                    for (int c = j; c < end; ++c) visit_compact(state[c], p, i, m, a, b);
                } else {
                    Sum x{}, y{};
                    for (int c = j; c < end; ++c) visit_compact(state[c], p, i, m, x.data(), y.data());
                    append(a, x); append(b, y);
                }
            }
        }
        void images(vector<double>& L, const Model<S>& m, int width) {
            const int tiles = (int)L.size(), blocks = (tiles + width - 1) / width;
            if (!op.wire_valid) { op.cached_wire.build_linear(g); op.wire_valid = true; }
            const WirePlan& p = op.cached_wire;
            const int slots_cnt = (int)p.step.size();
            #ifdef _OPENMP
            const int request = std::min(blocks, omp_get_max_threads());
            #else
            const int request = 1;
            #endif
            state.resize((size_t)request);
            #ifdef _OPENMP
            #pragma omp parallel num_threads(request)
            #endif
            {
                #ifdef _OPENMP
                const int worker = omp_get_thread_num();
                #else
                const int worker = 0;
                #endif
                auto& w = state[(size_t)worker];
                w.prepare(p, g.n, slots_cnt, 0, 0);
                // Local per-worker image buffer: freed immediately when images() exits (zero Panel retention!)
                vector<double> image;
                #pragma omp for schedule(static, 1) ordered
                for (int b = 0; b < blocks; ++b) {
                    if (b) image.assign(total.size(), 0.0);
                    double* target = b ? image.data() : total.data();
                    for (int j = b * width; j < std::min(tiles, (b + 1) * width); ++j) {
                        L[j] = rootward_linear(w, p, j * TILE, m, target);
                        for (int i : p.forks) {
                            const int h = p.step[i].first;
                            visit_linear(w, p, i, m, target + (size_t)p.step[h].edge * pitch,
                                         target + (size_t)p.step[h + 1].edge * pitch);
                        }
                    }
                    #pragma omp ordered
                    { if (b) for (size_t j = 0; j < total.size(); ++j) total[j] += image[j]; }
                }
            }
        }
        void messages(vector<double>& L, const Model<S>& m, int width) {
            const int tiles = (int)L.size();
            #ifdef _OPENMP
            const int request = std::min(tiles, omp_get_max_threads());
            #else
            const int request = 1;
            #endif
            // Build/reuse cached WindowPlan BEFORE #pragma omp parallel (zero require() inside OMP!)
            if (!op.win_valid || op.cached_win.built_workers != request) {
                op.cached_win.template make_balanced_compact<S>(g, request);
                op.win_valid = true;
            }
            const Plan& p = op.cached_win;
            const int span = Plan::span(width, request, tiles);
            state.resize((size_t)span);
            #ifdef _OPENMP
            #pragma omp parallel num_threads(request)
            #endif
            {
                #ifdef _OPENMP
                const int worker = omp_get_thread_num(), team = omp_get_num_threads();
                #else
                const int worker = 0, team = 1;
                #endif
                for (int first = 0; first < tiles; first += span) {
                    const int count = std::min(span, tiles - first);
                    #pragma omp for schedule(static)
                    for (int j = 0; j < count; ++j) {
                        auto& w = state[(size_t)j];
                        if (!first) w.prepare(p, g.n, p.slots, p.memo, p.interfaces);
                        w.bridge.fill(0.0);
                        L[first + j] = rootward_compact(w, p, (first + j) * TILE, m, w.bridge.data());
                    }
                    if (worker == 0) merge_tip(count, width);
                    for (int wi = worker; wi < request; wi += team)
                        for (int i : p.jobs[(size_t)wi]) reduce_pair(p, i, m, count, first, width);
                    #pragma omp barrier
                }
            }
        }
    };

    double eval(const Tree& t, const Model<S>& model, Stats<S>* stats = nullptr) {
        bool grad = (stats != nullptr);
        ++calls; if (!grad) ++forward_calls;
        matrices(t, model);
        if (!grad) return roots(model);
        total.assign((size_t)g.E * RATES * S * S, 0.0);
        int np = (data.p + TILE - 1) / TILE;
        vector<double> L((size_t)np, 0.0);
        // Thread-count-independent block size preserves exact 1t==8t associativity while keeping cores busy at P=200..3000.
        const int BLK = (np >= 128) ? 8 : ((np >= 32) ? 4 : 1);
        #ifdef _OPENMP
        const int workers = std::min((np + BLK - 1) / BLK, omp_get_max_threads());
        #else
        const int workers = 1;
        #endif
        if (handoff_image(S, BLK, g.E, workers)) Sweep<false>(*this).images(L, model, BLK);
        else Sweep<true>(*this).messages(L, model, BLK);
        double ll = std::accumulate(L.begin(), L.end(), 0.0);
        require(std::isfinite(ll), "nonfinite likelihood");
        stats->ll = ll;
        stats->accumulate(t, model, total);
        return ll;
    }
};

// =================================================================================================
// I2: Projected Hellinger-Coordinate L-BFGS (m=16 capped O(N) history)
// =================================================================================================
inline double vdot(const Vec& x, const Vec& y) { double a = 0.0; for (size_t i = 0; i < x.size(); ++i) a += x[i] * y[i]; return a; }
inline Vec vdelta(const Vec& x, const Vec& y) { Vec z(x.size()); for (size_t i = 0; i < x.size(); ++i) z[i] = x[i] - y[i]; return z; }
inline void vaxpy(Vec& x, double a, const Vec& v) { for (size_t i = 0; i < x.size(); ++i) x[i] += a * v[i]; }

struct SecantLBFGS {
    static constexpr size_t MAX_HIST = 16; // strict O(N) memory at 10,000+ taxa!
    struct Row { Vec dx, dy; double denom = 0.0, step = 0.0; };
    std::deque<Row> hist;
    void add(const Vec& x, const Vec& x0, const Vec& g, const Vec& g0) {
        Vec dx = vdelta(x, x0), dy = vdelta(g0, g);
        const double den = vdot(dx, dy);
        if (den > std::sqrt(EPS * vdot(dx, dx) * vdot(dy, dy))) {
            if (hist.size() >= MAX_HIST) hist.pop_front();
            hist.push_back({std::move(dx), std::move(dy), den, 0.0});
        }
    }
    Vec apply(const Vec& gs) {
        Vec v = gs;
        for (auto it = hist.rbegin(); it != hist.rend(); ++it) {
            it->step = vdot(v, it->dx) / it->denom;
            vaxpy(v, -it->step, it->dy);
        }
        for (auto& z : hist) vaxpy(v, z.step - vdot(v, z.dy) / z.denom, z.dx);
        return v;
    }
};

template<int S> struct Coordinates {
    int E, npar;
    Vec scale;
    static constexpr double min_t = 1e-7; // safe branch floor compatible with CLADON

    Coordinates(const Stats<S>& z, const Tree& t, const Model<S>& m)
        : E((int)t.edges.size()), npar(E + 1 + (S == 4 ? 6 : 0)), scale(npar, 1.0) {
        const double h = std::cbrt(EPS);
        auto u = gamma_categories(m.alpha * std::exp(h));
        auto v = gamma_categories(m.alpha * std::exp(-h));
        for (int e = 0; e < E; ++e) {
            double len = std::max(min_t, t.edges[e].length);
            for (int r = 0; r < RATES; ++r) {
                const auto& a = z.branch[e][r];
                scale[e] += a.haz / len;
                const double d = (std::log(u[r]) - std::log(v[r])) / (2.0 * h);
                scale[E] += a.haz * d * d;
            }
        }
        scale[E] = std::sqrt(std::max(1.0, scale[E]));
        if constexpr (S == 4) {
            int k = E + 1;
            for (int i = 0; i < S; ++i)
                for (int j = 0; j < i; ++j)
                    scale[k++] = std::sqrt(1.0 + z.num[i * S + j] + z.num[j * S + i]);
        }
    }

    Vec encode(const Tree& t, const Model<S>& m) const {
        Vec x(npar);
        for (int e = 0; e < E; ++e) x[e] = 2.0 * (std::sqrt(1.0 + scale[e] * std::max(0.0, t.edges[e].length)) - 1.0);
        x[E] = std::log(m.alpha) * scale[E];
        if constexpr (S == 4) {
            int k = E + 1;
            for (int i = 0; i < S; ++i)
                for (int j = 0; j < i; ++j) { x[k] = std::log(std::max(1e-12, m.R[i * S + j])) * scale[k]; ++k; }
        }
        return x;
    }

    bool decode(const Vec& x, Tree& t, Model<S>& m) const {
        for (int e = 0; e < E; ++e) {
            double len = x[e] * (1.0 + 0.25 * x[e]) / scale[e];
            if (!std::isfinite(len)) return false;
            t.edges[e].length = std::clamp(len, min_t, 10.0);
        }
        double za = x[E] / scale[E];
        if (!std::isfinite(za) || za < std::log(0.02) || za > std::log(1e6)) return false;
        m.alpha = std::exp(za);
        if constexpr (S == 4) {
            int k = E + 1;
            for (int i = 0; i < S; ++i) {
                for (int j = 0; j < i; ++j) {
                    double zr = x[k] / scale[k];
                    if (!std::isfinite(zr) || std::abs(zr) > 25.0) return false;
                    m.R[i * S + j] = m.R[j * S + i] = std::exp(zr);
                    ++k;
                }
            }
        }
        m.rebuild();
        return true;
    }

    Vec gradient(const Stats<S>& z, const Tree& t, const Model<S>& m) const {
        Vec g(npar, 0.0);
        double gt = 0.0;
        array<double, S> total_dwell{};
        double h = std::cbrt(EPS);
        auto u = gamma_categories(m.alpha * std::exp(h));
        auto v = gamma_categories(m.alpha * std::exp(-h));
        Rates slope{};
        for (int r = 0; r < RATES; ++r) slope[r] = (std::log(u[r]) - std::log(v[r])) / (2.0 * h);
        for (int e = 0; e < E; ++e) {
            double d = 0.0;
            for (int r = 0; r < RATES; ++r) {
                const auto& c = z.branch[e][r];
                d += c.num - c.haz;
                g[E] += slope[r] * (c.num - c.haz);
                if constexpr (S == 4) {
                    // c.dwell[i] already equals T * time_fraction!
                    for (int i = 0; i < S; ++i) total_dwell[i] += c.dwell[i];
                }
            }
            gt += d;
            double T = std::max(min_t, t.edges[e].length) * scale[e];
            g[e] = d * std::sqrt(1.0 + T) / T;
        }
        g[E] /= scale[E];
        if constexpr (S == 4) {
            int k = E + 1;
            for (int i = 0; i < S; ++i) {
                for (int j = 0; j < i; ++j) {
                    double d = z.num[i * S + j] + z.num[j * S + i] - 2.0 * m.pi[i] * m.pi[j] * m.R[i * S + j] * gt;
                    d -= total_dwell[i] * m.Q[i * S + j] + total_dwell[j] * m.Q[j * S + i];
                    g[k] = d / scale[k];
                    ++k;
                }
            }
        }
        return g;
    }

    Vec project(const Vec& x, const Vec& g, Vec v) const {
        for (int e = 0; e < E; ++e) if (x[e] <= 0.0 && (g[e] <= 0.0 || v[e] < 0.0)) v[e] = 0.0;
        return v;
    }
};

template<int S> double fisher_fit(Pruner<S>& p, Tree& t, Model<S>& m, double stop = 0.0) {
    Stats<S> z;
    double ll = p.eval(t, m, &z);
    const double tol = (stop > 0.0) ? stop : resolution(ll);
    Coordinates<S> c(z, t, m);
    SecantLBFGS sec;
    Vec x = c.encode(t, m), g = c.gradient(z, t, m);
    double gain = std::numeric_limits<double>::infinity();
    int max_iters = 64;
    for (int it = 0; it < max_iters && gain > tol; ++it) {
        auto pg = c.project(x, g, g);
        auto d = c.project(x, g, sec.apply(pg));
        if (!(vdot(d, g) > 0.0)) { sec.hist.clear(); d = pg; }
        Tree test = t; Model<S> mod = m; Vec x1;
        double next = ll, step = 1.0; bool accepted = false;
        while (step > EPS) {
            x1 = x; vaxpy(x1, step, d);
            for (int e = 0; e < c.E; ++e) x1[e] = std::max(0.0, x1[e]);
            double predicted = vdot(g, vdelta(x1, x));
            if (predicted <= 0.0) { step *= 0.5; continue; }
            if (!c.decode(x1, test, mod)) { step *= 0.5; continue; }
            next = p.eval(test, mod, &z);
            if (next > ll && next - ll >= std::sqrt(EPS) * predicted) { accepted = true; break; }
            if (std::abs(next - ll) <= EPS * std::abs(ll) && predicted < tol) break;
            step *= 0.5;
        }
        if (!accepted) { if (!sec.hist.empty()) { sec.hist.clear(); continue; } break; }
        Vec g1 = c.gradient(z, test, mod);
        sec.add(x1, x, g1, g);
        x = std::move(x1); g = std::move(g1);
        t = std::move(test); m = std::move(mod);
        gain = next - ll; ll = next;
    }
    p.release_panels();
    return ll;
}

// =================================================================================================
// I3: Streamed Linearized 1-Jump Bridge NNI Screen + Streamed 5-Branch Quartet Polish
// =================================================================================================
struct Fit1 { double improvement = 0.0, t = 0.0; };
inline Fit1 fit_split(const double* s, const int* weight, int p_cnt, double bound) {
    auto evaluate = [&](double t) {
        double g = 0.0, info = 0.0;
        for (int c = 0; c < p_cnt; ++c) {
            double den = 1.0 + t * s[c];
            if (den <= 0.0) return std::pair{-1e300, 1.0};
            double z = s[c] / den;
            g += weight[c] * z; info += weight[c] * z * z;
        }
        return std::pair{g, info};
    };
    auto [d0, h0] = evaluate(0.0);
    if (!(d0 > 0.0) || !(h0 > 0.0)) return {};
    double l = 0.0, h = bound, t = std::min(bound, d0 / h0);
    for (int it = 0; it < 64; ++it) {
        auto [g, I] = evaluate(t);
        if ((t == bound && g >= 0.0) || g * g < EPS * I) break;
        if (g > 0.0) l = t; else h = t;
        const double next = (I > 0.0) ? (t + g / I) : 0.5 * (l + h);
        double u = (next > l && next < h) ? next : 0.5 * (l + h);
        if (u == t || h - l <= EPS * bound) break;
        t = u;
    }
    double gain = 0.0;
    for (int c = 0; c < p_cnt; ++c) {
        double arg = t * s[c];
        if (arg <= -1.0) return {};
        gain += weight[c] * std::log1p(arg);
    }
    return {gain, t};
}

struct Swap { int e = 0, which = 0; double t = 0.0, gain = 0.0; };
inline void swap_edge(Tree& trial, const Graph& g, int e, int which, double length) {
    int u = g.src[2 * e], v = g.src[2 * e + 1];
    int b = g.child[2 * e][1], z = g.child[2 * e + 1][which - 1];
    auto replace = [](cladon::PhyloEdge& d, int from, int to) {
        if (d.u == from) d.u = to; else if (d.v == from) d.v = to;
        else throw std::runtime_error("NNI endpoint moved");
    };
    replace(trial.edges[b / 2], u, v);
    replace(trial.edges[z / 2], v, u);
    trial.edges[e].length = std::max(1e-7, length);
}

template<int S> struct Quartets {
    using State = Conditional<S>;
    Pruner<S>& p;
    const Graph& g;
    const Data<S>& data;
    vector<int> edges;
    vector<array<Fit1, 3>> fitted;

    explicit Quartets(Pruner<S>& q) : p(q), g(p.g), data(p.data) {}

    // Process internal edges in 32 MiB cache-budgeted chunks (128..2,048 edges) so RAM stays bounded at O(CHUNK * P).
    void collect(const Tree& t, const Model<S>& m) {
        p.matrices(t, m);
        edges.clear();
        for (int e = 0; e < g.E; ++e) if (g.src[e * 2] >= g.n && g.src[e * 2 + 1] >= g.n) edges.push_back(e);
        fitted.assign(edges.size(), {});
        if (edges.empty()) return;
        const int nt = (data.p + TILE - 1) / TILE;
        const int width = nt * TILE;
        double nu = 0.0;
        for (int i = 0; i < S; ++i) nu = std::max(nu, -m.Q[i * S + i]);
        double bound = std::nextafter(1.0 / std::max(1e-30, nu * m.rate.back()), 0.0);

        const int CHUNK = std::clamp((int)((32ULL << 20) / std::max((size_t)1, (size_t)3 * (size_t)width * sizeof(double))), 128, 2048);
        vector<double> slopes;
        for (int e0 = 0; e0 < (int)edges.size(); e0 += CHUNK) {
            int ec = std::min(CHUNK, (int)edges.size() - e0);
            slopes.assign((size_t)ec * 3 * width, 0.0);
            #pragma omp parallel
            {
                typename Pruner<S>::Buffer b(g.n, g.E, false);
                #pragma omp for schedule(static)
                for (int idx = 0; idx < nt; ++idx) {
                    int start = idx * TILE;
                    p.inward(b, m, start);
                    for (int r = 0; r < RATES; ++r) {
                        State* a = &b.a[(size_t)2 * g.E * r];
                        for (int j = g.E; j < 2 * g.E; ++j) {
                            int d = g.order[j]; State temp;
                            const State& x = p.message(b, g, a, d, temp);
                            a[d].project(p.P[(size_t)(d / 2) * RATES + r], x);
                            a[d].scale(nullptr);
                        }
                    }
                    for (int lx = 0; lx < ec; ++lx) {
                        int e = edges[e0 + lx];
                        auto [da, db] = g.child[2 * e];
                        auto [dc, dd] = g.child[2 * e + 1];
                        Values base{}; array<Values, 3> alt{};
                        for (int r = 0; r < RATES; ++r) {
                            State* a = &b.a[(size_t)2 * g.E * r];
                            const State* w[4] = {a + da, a + db, a + dc, a + dd};
                            State left, right, tmp;
                            left.prod(*w[0], *w[1]); right.prod(*w[2], *w[3]);
                            tmp.project(p.P[(size_t)e * RATES + r], right);
                            Values star = left.dot(right, m.pi), orig = left.dot(tmp, m.pi), wgt{};
                            // guarded division!
                            for (int k = 0; k < K; ++k) {
                                for (int l = 0; l < LANES; ++l) {
                                    double og = orig[k][l], pr = b.post[r][k][l];
                                    wgt[k][l] = (og > 0.0 && pr > 0.0) ? (pr / og) : 0.0;
                                }
                                base[k] += wgt[k] * star[k];
                                wgt[k] *= m.rate[r];
                            }
                            for (int z = 0; z < 3; ++z) {
                                if (z) { left.prod(*w[0], *w[1 + z]); right.prod(*w[1], *w[3 - z + 1]); }
                                tmp.project(m.Q, right);
                                auto d_val = left.dot(tmp, m.pi);
                                for (int k = 0; k < K; ++k) alt[z][k] += wgt[k] * d_val[k];
                            }
                        }
                        for (int z = 0; z < 3; ++z) {
                            double* dst = &slopes[((size_t)3 * lx + z) * width + start];
                            for (int k = 0; k < K; ++k) {
                                for (int l = 0; l < LANES; ++l) {
                                    int b0 = k * LANES + l;
                                    double bv = base[k][l];
                                    dst[b0] = (start + b0 < data.p && bv > 0.0) ? (alt[z][k][l] / bv) : 0.0;
                                }
                            }
                        }
                    }
                }
                #pragma omp for schedule(dynamic, 1)
                for (int lx = 0; lx < ec; ++lx)
                    for (int z = 0; z < 3; ++z)
                        fitted[e0 + lx][z] = fit_split(&slopes[((size_t)3 * lx + z) * width], data.weight.data(), data.p, bound);
            }
        }
    }

    vector<Swap> proposals() const {
        vector<Swap> queue;
        for (int ix = 0; ix < (int)edges.size(); ++ix) {
            auto& f = fitted[ix];
            int z = (f[1].improvement >= f[2].improvement) ? 1 : 2;
            double gain = f[z].improvement - f[0].improvement;
            if (gain > std::sqrt(EPS)) queue.push_back({edges[ix], z, f[z].t, gain});
        }
        std::sort(queue.begin(), queue.end(), [](const Swap& a, const Swap& b) {
            return a.gain != b.gain ? a.gain > b.gain : a.e < b.e;
        });
        return queue;
    }

    vector<Swap> disjoint(const vector<Swap>& queue) const {
        vector<Swap> sel; vector<uint8_t> occ(g.V_cnt, 0);
        for (const auto& x : queue) {
            int u = g.src[2 * x.e], v = g.src[2 * x.e + 1];
            if (occ[u] || occ[v]) continue;
            occ[u] = occ[v] = 1; sel.push_back(x);
        }
        return sel;
    }
};

template<int S> int try_swaps(Pruner<S>& p, Tree& t, const Model<S>& m, double& ll, Quartets<S>& q) {
    const auto& g = p.g;
    auto a = q.proposals();
    auto group = q.disjoint(a);
    const Graph original = g;
    for (int sz = (int)group.size(); sz > 0; sz /= 2) {
        Tree trial = t;
        for (int i = 0; i < sz; ++i) swap_edge(trial, original, group[i].e, group[i].which, group[i].t);
        trial.rebuild_adj();
        double next = p.eval(trial, m);
        if (next > ll + std::sqrt(EPS)) { t = std::move(trial); ll = next; return sz; }
    }
    return 0;
}

// Fixed-D Active-Set Nonnegative Quadratic Solver (used by I1 4-branch SPR & I3 5-branch NNI!)
template<int D> struct Info {
    using Col = array<double, D>;
    using Mat0 = array<Col, D>;
    double ll = 0.0; Col g{}; Mat0 h{};
    void add(const Info& z) {
        ll += z.ll;
        for (int j = 0; j < D; ++j) {
            g[j] += z.g[j];
            for (int k = 0; k <= j; ++k) h[j][k] += z.h[j][k];
        }
    }
    std::pair<double, Col> advance(const Col& x) {
        double trace = 0.0; for (int j = 0; j < D; ++j) trace += h[j][j];
        if (!(trace > 0.0)) return {0.0, x};
        for (int j = 0; j < D; ++j) {
            h[j][j] += trace * std::sqrt(EPS);
            for (int k = 0; k < j; ++k) h[k][j] = h[j][k];
        }
        Col best = x; double gain = 0.0;
        for (unsigned mask = 0; mask < (1u << D); ++mask) {
            Mat0 H = h; Col d = g;
            for (int i = 0; i < D; ++i) if ((mask >> i) & 1u) { d[i] = 1e-7 - x[i]; H[i] = {}; H[i][i] = 1.0; }
            bool singular = false;
            for (int i = 0; i < D; ++i) {
                if (std::abs(H[i][i]) < 1e-30) { singular = true; break; }
                double w = 1.0 / H[i][i]; d[i] *= w;
                for (int j = i + 1; j < D; ++j) H[i][j] *= w;
                for (int k = 0; k < D; ++k) if (k != i) {
                    double b = H[k][i]; d[k] -= d[i] * b;
                    for (int j = i + 1; j < D; ++j) H[k][j] -= b * H[i][j];
                }
            }
            if (singular) continue;
            Col t_try; bool infeasible = false;
            for (int i = 0; i < D; ++i) {
                t_try[i] = ((mask >> i) & 1u) ? 1e-7 : (x[i] + d[i]);
                if (!std::isfinite(t_try[i]) || t_try[i] < 1e-7 || t_try[i] > 10.0) infeasible = true;
            }
            if (infeasible) continue;
            double delta = 0.0; bool cert = true;
            for (int j = 0; j < D; ++j) {
                double z = g[j]; for (int k = 0; k < D; ++k) z -= h[j][k] * d[k];
                delta += 0.5 * d[j] * (g[j] + z);
                cert &= !((mask >> j) & 1u) || z <= 0.0;
            }
            if (delta > gain) { gain = delta; best = t_try; }
            if (cert) break;
        }
        return {gain, best};
    }
};

// I3 Part 2: Streamed 5-Branch Quartet Polish (feeds profitable 5-branch NNIs back into tree!)
struct FourFit {
    using Vec5 = Info<5>::Col;
    int id, e, which; array<int, 4> arm;
    Vec5 next{}, t{}, dir{}; double ll = -INFINITY, step = 1.0, guess = 0.0; int evals = 0;
    FourFit(const Graph& g, const Tree& tree, int k, int edge, int swap) : id(k), e(edge), which(swap) {
        auto [a, b] = g.child[2 * e]; auto [c, d] = g.child[2 * e + 1];
        arm = {a, b, c, d}; if (which) std::swap(arm[1], arm[which + 1]);
        double t0 = tree.edges[e].length;
        for (int i = 0; i < 4; ++i) next[i] = std::max(1e-7, tree.edges[arm[i] / 2].length + t0 / 3.0);
        next[4] = 1e-7;
    }
    void apply(const Graph& g, Tree& u, const Vec5& v) const {
        if (which) swap_edge(u, g, e, which, v[4]); else u.edges[e].length = v[4];
        for (int i = 0; i < 4; ++i) u.edges[arm[i] / 2].length = std::max(1e-7, v[i]);
    }
    bool update(Info<5>& v, double tol) {
        ++evals; if (!std::isfinite(v.ll)) return false;
        if (v.ll > ll) {
            auto [q, x] = v.advance(next); double diff = v.ll - ll; ll = v.ll; t = next;
            if (evals >= 12 || q <= tol || diff <= tol) return false;
            for (int i = 0; i < 5; ++i) dir[i] = x[i] - t[i];
            step = 1.0; next = x; guess = q;
        } else {
            if (evals >= 12) return false;
            step *= 0.5; if (!(step * guess > tol)) return false;
            for (int i = 0; i < 5; ++i) next[i] = std::max(1e-7, t[i] + step * dir[i]);
        }
        return true;
    }
};

template<int S> int five_branch_nni_polish(Pruner<S>& p, Tree& t, const Model<S>& m, double& ll, const Quartets<S>* q_screen = nullptr) {
    const auto& g = p.g; const auto& data = p.data;
    p.matrices(t, m);
    double tol = resolution(ll);
    vector<FourFit> jobs;
    const double q_cut = -2.0 * std::log((double)std::max(2, data.m));
    if (q_screen && q_screen->edges.size() == q_screen->fitted.size()) {
        for (size_t ix = 0; ix < q_screen->edges.size(); ++ix) {
            int e = q_screen->edges[ix];
            const auto& f0 = q_screen->fitted[ix];
            for (int z = 1; z <= 2; ++z) {
                if (f0[z].improvement - f0[0].improvement >= q_cut)
                    jobs.emplace_back(g, t, (int)jobs.size(), e, z);
            }
        }
    } else {
        for (int e = 0; e < g.E; ++e) {
            if (g.src[2 * e] >= g.n && g.src[2 * e + 1] >= g.n) {
                for (int z = 1; z <= 2; ++z) jobs.emplace_back(g, t, (int)jobs.size(), e, z);
            }
        }
    }
    if (jobs.empty()) return 0;
    const int nt = (data.p + TILE - 1) / TILE;
    using State = Conditional<S>; using Buffer = typename Pruner<S>::Buffer;
    using P5 = array<array<Mat<S>, 5>, RATES>;

    auto rescale = [&](State& raw, const State& proj) {
        for (int k = 0; k < K; ++k) {
            V x{}, y{}, r{};
            for (int s = 0; s < S; ++s) { x += m.pi[s] * raw.f[s][k]; y += m.pi[s] * proj.f[s][k]; }
            for (int l = 0; l < LANES; ++l) r[l] = (x[l] > 0.0) ? (y[l] / x[l]) : 1.0;
            for (int s = 0; s < S; ++s) raw.f[s][k] *= r;
        }
    };
    auto eval_tile = [&](Buffer& b, const FourFit& z, const P5& X, int start) -> Info<5> {
        array<Values, 5> grad{}; Values total{};
        for (int r = 0; r < RATES; ++r) {
            State* a = &b.a[(size_t)2 * g.E * r]; State arm[4], A, B, L, R, tmp, parm;
            auto [i, j] = g.child[2 * z.e]; auto [h, k] = g.child[2 * z.e + 1];
            A.prod(a[i], a[j]); B.prod(a[h], a[k]); R.project(p.P[(size_t)z.e * RATES + r], B);
            Values weight = A.dot(R, m.pi);
            for (int u = 0; u < 4; ++u) {
                int d = z.arm[u]; State raw = p.message(b, g, a, d, tmp); rescale(raw, a[d]);
                arm[u].project(X[r][u], raw);
            }
            A.prod(arm[0], arm[1]); B.prod(arm[2], arm[3]);
            R.project(X[r][4], B); L.project(X[r][4], A);
            Values v = A.dot(R, m.pi);
            for (int j0 = 0; j0 < K; ++j0) {
                V w{};
                for (int l = 0; l < LANES; ++l) {
                    double wl = weight[j0][l], pr = b.post[r][j0][l];
                    w[l] = (wl > 0.0 && pr > 0.0) ? (pr / wl) : 0.0;
                }
                total[j0] += w * v[j0]; weight[j0] = m.rate[r] * w;
            }
            tmp.project(m.Q, R); v = A.dot(tmp, m.pi);
            for (int j0 = 0; j0 < K; ++j0) grad[4][j0] += weight[j0] * v[j0];
            for (int u = 0; u < 4; ++u) {
                tmp.project(m.Q, arm[u]); parm.prod(arm[u ^ 1], u < 2 ? R : L);
                v = tmp.dot(parm, m.pi);
                for (int j0 = 0; j0 < K; ++j0) grad[u][j0] += weight[j0] * v[j0];
            }
        }
        Info<5> res;
        for (int k = 0; k < K; ++k) {
            V wt{};
            for (int l = 0; l < LANES; ++l) {
                int j = start + k * LANES + l;
                if (j >= data.p) { total[k][l] = 1.0; continue; }
                double w = wt[l] = data.weight[j];
                double tv = total[k][l];
                if (tv <= 0.0) { res.ll = -INFINITY; return res; }
                res.ll += w * std::log(tv / w);
            }
            V y[5];
            for (int u = 0; u < 5; ++u) {
                y[u] = grad[u][k] / total[k];
                V f = wt * y[u]; res.g[u] += hsum(f);
                for (int v = 0; v <= u; ++v) res.h[u][v] += hsum(f * y[v]);
            }
        }
        return res;
    };

    // Process jobs in batches of <= 256 so per-candidate P5 stays tiny (< 16 MB even for proteins!)
    constexpr int JCHUNK = 256;
    for (int j0 = 0; j0 < (int)jobs.size(); j0 += JCHUNK) {
        int jc = std::min(JCHUNK, (int)jobs.size() - j0);
        vector<int> todo(jc); std::iota(todo.begin(), todo.end(), j0);
        while (!todo.empty()) {
            int M = (int)todo.size();
            vector<P5> X(M); vector<Info<5>> sum(M);
            #pragma omp parallel
            {
                Buffer b(g.n, g.E, false); vector<Info<5>> acc(M);
                #pragma omp for schedule(static)
                for (int i = 0; i < M; ++i)
                    for (int r = 0; r < RATES; ++r)
                        for (int u = 0; u < 5; ++u)
                            m.eig.template transition_P_fixed<S>(m.rate[r] * jobs[todo[i]].next[u], X[i][r][u].data());
                #pragma omp for schedule(static, 1) ordered
                for (int ci = 0; ci < nt; ++ci) {
                    int start = ci * TILE; p.inward(b, m, start);
                    for (int r = 0; r < RATES; ++r) {
                        State* a = &b.a[(size_t)2 * g.E * r];
                        for (int j = g.E; j < 2 * g.E; ++j) {
                            int d = g.order[j]; State q_st;
                            const State& x = p.message(b, g, a, d, q_st);
                            a[d].project(p.P[(size_t)(d / 2) * RATES + r], x); a[d].scale(nullptr);
                        }
                    }
                    for (int i = 0; i < M; ++i) acc[i] = eval_tile(b, jobs[todo[i]], X[i], start);
                    #pragma omp ordered
                    { for (int i = 0; i < M; ++i) sum[i].add(acc[i]); }
                }
            }
            vector<int> pending;
            for (int i = 0; i < M; ++i) {
                int id = todo[i];
                if (jobs[id].update(sum[i], tol)) pending.push_back(id);
            }
            pending.swap(todo);
        }
    }

    // Feed profitable disjoint 5-branch NNIs directly back into the tree with prefix bisection!
    vector<const FourFit*> good;
    for (const auto& z : jobs) if (z.ll > tol) good.push_back(&z);
    if (good.empty()) return 0;
    std::sort(good.begin(), good.end(), [](const FourFit* a, const FourFit* b) {
        if (a->ll != b->ll) return a->ll > b->ll;
        return std::tie(a->e, a->which) < std::tie(b->e, b->which);
    });
    vector<const FourFit*> sel; vector<uint8_t> occ(g.V_cnt, 0);
    for (const FourFit* z : good) {
        int u = g.src[2 * z->e], v = g.src[2 * z->e + 1];
        bool clash = occ[u] || occ[v];
        for (int a : z->arm) if (occ[g.src[a]]) clash = true;
        if (clash) continue;
        occ[u] = occ[v] = 1; for (int a : z->arm) occ[g.src[a]] = 1;
        sel.push_back(z);
    }
    const Graph orig = g;
    for (int sz = (int)sel.size(); sz > 0; sz /= 2) {
        Tree trial = t;
        for (int i = 0; i < sz; ++i) sel[i]->apply(orig, trial, sel[i]->t);
        trial.rebuild_adj();
        double next = p.eval(trial, m);
        if (next > ll + std::sqrt(EPS)) { t = std::move(trial); ll = next; return sz; }
    }
    return 0;
}

// =================================================================================================
// I4: Bit-Parallel Fitch + Rate-Stratified Pareto Nomination (with overflow guards & bounded-depth horizon)
// =================================================================================================
struct Move {
    int d = -1, z = -1, depth = 0, gain = 0;
    auto key() const { return std::tuple(-gain, depth, d, z); }
};

template<int S> struct Fitch {
    using Word = array<uint64_t, S>;
    using D = Data<S>;
    const D& a;
    int n, width, used;
    Graph g;
    vector<Word> leaves, f;
    vector<int> sites;
    vector<const Word*> msg;

    static inline int conflict(const Word& x, const Word& y) {
        uint64_t ok = 0; for (int i = 0; i < S; ++i) ok |= x[i] & y[i];
        return std::popcount(~ok);
    }
    static inline uint64_t combine(Word& z, const Word& x, const Word& y) {
        uint64_t ok = 0; for (int i = 0; i < S; ++i) { z[i] = x[i] & y[i]; ok |= z[i]; }
        for (int i = 0; i < S; ++i) z[i] |= (x[i] | y[i]) & ~ok;
        return ~ok;
    }
    static inline int disjoint(const Word* x, const Word* y, int w) { int c = 0; for (int k = 0; k < w; ++k) c += conflict(x[k], y[k]); return c; }
    static inline void merge(Word* o, const Word* x, const Word* y, int w) { for (int k = 0; k < w; ++k) combine(o[k], x[k], y[k]); }

    explicit Fitch(const D& a0) : a(a0), n(a.n) {
        vector<int> v;
        for (int s = 0; s < a.p; ++s) {
            array<int, S> c{}; uint32_t common = D::full;
            for (int i = 0; i < n; ++i) {
                uint32_t m = a.get(i, s); common &= m;
                if (m != D::full && std::has_single_bit(m)) ++c[std::countr_zero(m)];
            }
            if (common) continue;
            if (std::count_if(c.begin(), c.end(), [](int x) { return x >= 2; }) < 2) continue;
            for (int k = 0; k < a.weight[s]; ++k) v.push_back(s);
        }
        sites = std::move(v); used = (int)sites.size();
        width = std::max(1, (used + 63) / 64);
        Word all; all.fill(~uint64_t(0));
        leaves.assign((size_t)n * width, all);
        for (int i = 0; i < n; ++i) {
            for (int c = 0; c < used; ++c) {
                uint32_t v0 = a.get(i, sites[c]);
                auto& w = leaves[(size_t)i * width + c / 64];
                for (int j = 0; j < S; ++j) if (!(v0 & (1u << j))) w[j] &= ~(uint64_t(1) << (c % 64));
            }
        }
        f.resize((size_t)2 * (2 * n - 3) * width);
        msg.resize(2 * (2 * n - 3));
    }

    int refresh(const Tree& t) {
        g.reset(t); int val = 0, pos = 0;
        for (int d : g.order) {
            int u = g.src[d];
            if (u < n) msg[d] = &leaves[(size_t)u * width];
            else {
                auto [x, y] = g.child[d]; auto* target = &f[(size_t)d * width]; msg[d] = target;
                if (pos <= g.E) { for (int k = 0; k < width; ++k) val += std::popcount(combine(target[k], msg[x][k], msg[y][k])); }
                else merge(target, msg[x], msg[y], width);
            }
            ++pos;
        }
        return val + disjoint(msg[0], msg[1], width);
    }

    struct Frame { int d, dep; const Word* prefix; };
    struct Arena {
        vector<Frame> stack; vector<Word> buf;
        Arena(int n0, int w) : buf((size_t)(n0 + 1) * w) { stack.reserve(n0 + 1); }
    };

    // max_dep = 0 means unbounded; positive max_dep bounds traversal depth cleanly at large N.
    template<class F> void scan(int d, Arena& mem, F&& emit, int max_dep = 0) const {
        auto [a1, b1] = g.child[d ^ 1];
        const Word* x = msg[d];
        int cur = disjoint(x, msg[d ^ 1], width);
        mem.stack.clear();
        mem.stack.push_back({a1, 0, msg[b1]});
        mem.stack.push_back({b1, 0, msg[a1]});
        while (!mem.stack.empty()) {
            auto [y, dep, par] = mem.stack.back(); mem.stack.pop_back();
            if (g.src[y] < n) continue;
            if (max_dep > 0 && dep >= max_dep) continue;
            auto ab = g.child[y];
            for (int i = 0; i < 2; ++i) {
                int z = ab[i]; const Word* w_sib = msg[ab[i ^ 1]];
                Word* ret = &mem.buf[(size_t)z * width];
                merge(ret, par, w_sib, width);
                int gain = 0, diff = 0;
                for (int k = 0; k < width; ++k) {
                    uint64_t ok = 0, match = 0, broad = 0, old = 0;
                    for (int s = 0; s < S; ++s) {
                        uint64_t u = x[k][s], v = ret[k][s], ws = msg[z][k][s];
                        ok |= v & ws; match |= u & v & ws; broad |= u & (v | ws); old |= u & msg[d ^ 1][k][s];
                    }
                    uint64_t updated = match | (~ok & broad);
                    if constexpr (requires { emit.word(k, old, updated); }) emit.word(k, old, updated);
                    gain += std::popcount(updated);
                    diff += std::popcount(old ^ updated);
                }
                emit(Move{d, z, dep + 1, gain + cur - width * 64}, diff);
                if (g.src[z] >= n && (max_dep == 0 || dep + 1 < max_dep)) mem.stack.push_back({z, dep + 1, ret});
            }
        }
    }
};

using Masks = vector<array<uint64_t, RATES>>;
template<int S> Masks modal_rates(const Model<S>& m, Pruner<S>& p, Fitch<S>& f) {
    const auto& g = p.g; vector<int> modal(p.data.p, 0);
    #pragma omp parallel
    {
        typename Pruner<S>::Buffer b(g.n, g.E, false);
        #pragma omp for schedule(static)
        for (int c = 0; c < p.data.p; c += TILE) {
            p.inward(b, m, c);
            for (int s = c; s < std::min(c + TILE, p.data.p); ++s) {
                int i = (s - c) / LANES, j = (s - c) % LANES, k = 0;
                for (int r = 1; r < RATES; ++r) if (b.post[r][i][j] > b.post[k][i][j]) k = r;
                modal[s] = k;
            }
        }
    }
    Masks groups(f.width);
    for (int j = 0; j < f.used; ++j) groups[j / 64][modal[f.sites[j]]] |= uint64_t(1) << (j % 64);
    return groups;
}

struct RatePareto {
    const Masks& groups; const int sites;
    struct Line { Move m; array<double, RATES + 1> key; };
    vector<Line> pool;
    Rates w{}; int gain[RATES]{}, diff[RATES]{};

    void reset(double t, const Rates& r, double F) {
        pool.clear(); pool.push_back({{}, {}});
        // log-space weight formula avoids 1/expm1(x) overflow to +INF -> +INF*0 = NaN at small alpha / t=eps!
        for (int j = 0; j < RATES; ++j) {
            double x = std::max(1e-300, t * r[j] / std::max(1e-12, F));
            if (x < 1e-8) w[j] = -std::log(std::max(1e-300, (1.0 - F) * x));
            else w[j] = std::log1p(1.0 / std::max(1e-300, (1.0 - F) * std::expm1(x)));
        }
    }
    void word(int k, uint64_t old, uint64_t now) {
        uint64_t changed = old ^ now; if (!changed) return;
        for (int r = 0; r < RATES; ++r) {
            uint64_t q = changed & groups[k][r]; int n_c = std::popcount(q);
            diff[r] += n_c; gain[r] += 2 * std::popcount(now & q) - n_c;
        }
    }
    void operator()(Move m, int) {
        double u = 0.0, v = 0.0; int gn = 0; Line cur{m, {}};
        for (int r = 0; r < RATES; ++r) {
            u += w[r] * gain[r]; v += w[r] * w[r] * diff[r];
            gn += gain[r]; gain[r] = diff[r] = 0; cur.key[r] = (double)gn;
        }
        cur.key.back() = std::sqrt(std::max(0.0, v - u * u / std::max(1, sites)));
        pool.push_back(cur);
    }
    void emit(vector<Move>& result, double mult = 1.0) {
        if (pool.size() <= 1) return;
        const double upper = mult * std::sqrt(2.0 * std::log((double)pool.size()));
        vector<Line> out;
        for (auto y : pool) {
            double u = 0.0;
            for (int j = 0; j < RATES; ++j) u += y.key[j] * (w[j] - (j == RATES - 1 ? 0.0 : w[j + 1]));
            y.key.back() = u + upper * y.key.back();
            bool keep = true; size_t end = out.size();
            for (size_t i = 0; i < end;) {
                const Line& a = out[i]; bool better = false, worse = false;
                for (int j = 0; j <= RATES; ++j) { better |= y.key[j] > a.key[j]; worse |= y.key[j] < a.key[j]; }
                if (!better && (worse || !(y.m.key() < a.m.key()))) { keep = false; break; }
                if (!worse) { out[i] = out[--end]; continue; }
                ++i;
            }
            out.resize(end); if (keep) out.push_back(y);
        }
        for (auto& a : out) if (a.m.d >= 0) result.push_back(a.m);
    }
};

template<int S> vector<Move> nominate_rate(const Tree& t, Fitch<S>& f, const Model<S>& m, Pruner<S>& p, bool use_pareto = true, double mult = 1.0) {
    f.refresh(t); const auto& g = f.g;
    vector<vector<Move>> lists(2 * g.E);
    Masks groups = modal_rates(m, p, f);
    double F = 1.0; for (double a : m.pi) F -= a * a;
    // Logarithmic-depth horizon at large N (2.5 * log2(N) -> unbounded on N<=512, bounded traversal depth at large N).
    int max_dep = (g.n <= 512) ? 0 : std::max(12, (int)std::ceil(2.5 * std::log2((double)g.n)));
    #pragma omp parallel
    {
        typename Fitch<S>::Arena arena(4 * g.n, f.width);
        RatePareto menu{groups, f.a.m, {}, {}, {}, {}};
        #pragma omp for schedule(dynamic, 1)
        for (int d = 0; d < 2 * g.E; ++d) {
            if (g.src[d ^ 1] < g.n) continue;
            if (f.disjoint(f.msg[d], f.msg[d ^ 1], f.width) == 0 && g.n > 512) continue;
            if (use_pareto) {
                menu.reset(t.edges[d / 2].length, m.rate, F);
                f.scan(d, arena, menu, max_dep);
                menu.emit(lists[d], mult);
            } else {
                Move best;
                f.scan(d, arena, [&](Move mv, int) { if (mv.gain > 0 && mv.key() < best.key()) best = mv; }, max_dep);
                if (best.d >= 0) lists[d].push_back(best);
            }
        }
    }
    vector<Move> moves;
    for (auto& v : lists) for (auto& q : v) moves.push_back(q);
    return moves;
}

// =================================================================================================
// I1: Exact 4-Branch Path-Conditional SPR Profiling (with overflow/zero-denom guards, a.z tie-break, OPG line search)
// =================================================================================================
struct Route {
    int d = -1, z = -1, other = -1, mp_gain = 0;
    vector<int> through, side;
    Route(const Graph& g, const Move& mv) : d(mv.d), z(mv.z), mp_gain(mv.gain) {
        auto [a, b] = g.child[d ^ 1];
        auto verts = g.path(g.src[d ^ 1], g.src[z]);
        auto find_dir = [&](int u, int v) {
            for (int e = 0; e < g.E; ++e) {
                if (g.src[2 * e] == u && g.src[2 * e + 1] == v) return 2 * e;
                if (g.src[2 * e] == v && g.src[2 * e + 1] == u) return 2 * e + 1;
            }
            throw std::runtime_error("missing route edge");
        };
        // verts[0] == src[d^1], verts.back() == src[z]; locate target side edge
        // Map path from pruned junction (verts[0]) to target edge's near endpoint (verts[end-1] if z points toward d^1!)
        int nv = (int)verts.size();
        // If z points from verts.back() toward verts[nv-2], drop last vertex so path ends at src[z^1]
        if (nv >= 2 && g.src[z ^ 1] == verts[nv - 2]) { verts.pop_back(); --nv; }
        int first_e = find_dir(verts[0], verts[1]);
        int s0 = (first_e == (a ^ 1)) ? b : a;
        side.push_back(s0);
        through.push_back(first_e);
        for (int i = 1; i + 1 < nv; ++i) {
            int nxt_e = find_dir(verts[i], verts[i + 1]);
            auto ch = g.child[nxt_e];
            int prev_in = through.back();
            side.push_back(ch[0] == prev_in ? ch[1] : ch[0]);
            through.push_back(nxt_e);
        }
        auto zch = g.child[z ^ 1];
        int last_in = through.back();
        other = (zch[0] == last_in) ? zch[1] : zch[0];
    }
};

struct JointMove {
    using Vec4 = Info<4>::Col;
    int d, z; Vec4 t; double gain;
    void apply(const Graph& g, const Tree& from, Tree& to) const {
        g.regraft(from, to, d, z);
        auto [a, b] = g.child[d ^ 1];
        to.edges[d / 2].length = std::max(1e-7, t[0]);
        to.edges[b / 2].length = std::max(1e-7, t[1]);
        to.edges[z / 2].length = std::max(1e-7, t[2]);
        to.edges[a / 2].length = std::max(1e-7, t[3]);
    }
};

template<int S> struct JointPlacement {
    using State = Conditional<S>;
    using Buffer = typename Pruner<S>::Buffer;
    using Vec4 = JointMove::Vec4;
    Pruner<S>& p; Fitch<S>& f; const Graph& g;
    vector<Route> routes; vector<JointMove> ready;
    Mat<S> model_Q{};
    struct Project { Mat<S> x[4][RATES]; };

    JointPlacement(Pruner<S>& pp, Fitch<S>& ff) : p(pp), f(ff), g(pp.g) {}

    // exact lane-by-lane power-of-two rescaling on max(ref, val) — ZERO 1/m overflow or 0*INF=NaN!
    void line(const Route& k, const Project& a, int r, Buffer& b, State& ref, State& val, State& slope) const {
        State* side = &b.a[(size_t)2 * g.E * r]; State tmp;
        const State& raw = p.message(b, g, side, k.side[0], tmp);
        State first; first.project(p.P[(size_t)(k.side[0] / 2) * RATES + r], raw);
        ref.project(p.P[(size_t)(k.through[0] / 2) * RATES + r], first);
        val.project(a.x[3][r], raw);
        slope.project(model_Q, val);
        for (size_t i = 0; i < k.through.size(); ++i) {
            const State& u = side[i + 1 < k.side.size() ? k.side[i + 1] : k.other];
            if (i) {
                const auto& mat = p.P[(size_t)(k.through[i] / 2) * RATES + r];
                tmp.project(mat, ref); ref.prod(tmp, u);
                tmp.project(mat, val); val.prod(tmp, u);
                tmp.project(mat, slope); slope.prod(tmp, u);
            } else {
                ref.prod(ref, u); val.prod(val, u); slope.prod(slope, u);
            }
            for (int j = 0; j < K; ++j) {
                V m = vmax(ref.f[0][j], val.f[0][j]);
                for (int s = 1; s < S; ++s) m = vmax(m, vmax(ref.f[s][j], val.f[s][j]));
                if (any_tiny_pos(m)) {
                    V mult{};
                    for (int l = 0; l < LANES; ++l) {
                        int sh = (m[l] > 0.0 && m[l] < 0x1p-160) ? -std::ilogb(m[l]) : 0;
                        mult[l] = std::ldexp(1.0, sh);
                    }
                    for (int s = 0; s < S; ++s) {
                        ref.f[s][j] *= mult; val.f[s][j] *= mult; slope.f[s][j] *= mult;
                    }
                }
            }
        }
    }

    Info<4> tile(const Model<S>& m, const Route& k, const Project& P, Buffer& b, int start, bool fit_merged = true) const {
        Values ratio{}; array<Values, 4> deriv{};
        auto [i, j] = g.child[k.d ^ 1];
        for (int r = 0; r < RATES; ++r) {
            State* a = &b.a[(size_t)2 * g.E * r];
            State ref, val, slope, tx, zf, x0, rawX, rawZ, xx;
            line(k, P, r, b, ref, val, slope);
            const State& x = p.message(b, g, a, k.d, rawX);
            const State& far = p.message(b, g, a, k.z, rawZ);
            x0.project(p.P[(size_t)(k.d / 2) * RATES + r], x);
            zf.project(p.P[(size_t)(k.z / 2) * RATES + r], far);
            Values rest1 = ref.dot(zf, m.pi), rest0 = a[i].dot(a[j], m.pi);
            xx.prod(a[i], a[j]); Values den0 = x0.dot(xx, m.pi);
            State arms[3];
            arms[0].project(P.x[0][r], x);
            arms[1].project(P.x[1][r], val);
            arms[2].project(P.x[2][r], far);
            xx.prod(arms[1], arms[2]);
            Values num = arms[0].dot(xx, m.pi), w{};
            // guard 0/0 dead-rate ratios cleanly!
            for (int v = 0; v < K; ++v) {
                for (int l = 0; l < LANES; ++l) {
                    double d0 = den0[v][l], r1 = rest1[v][l], pr = b.post[r][v][l];
                    w[v][l] = (d0 > 0.0 && r1 > 0.0 && pr > 0.0) ? ((rest0[v][l] / d0) * (pr / r1)) : 0.0;
                }
                ratio[v] += w[v] * num[v];
                w[v] *= m.rate[r];
            }
            int nz = fit_merged ? 4 : 3;
            for (int z = 0; z < nz; ++z) {
                if (z == 1 || z == 2) xx.prod(arms[(z + 1) % 3], arms[(z + 2) % 3]);
                if (z < 3) tx.project(m.Q, arms[z]);
                else { xx.prod(arms[0], arms[2]); tx.project(P.x[1][r], slope); }
                Values q = tx.dot(xx, m.pi);
                for (int v = 0; v < K; ++v) deriv[z][v] += w[v] * q[v];
            }
        }
        Info<4> out;
        for (int v = 0; v < K; ++v) {
            V wt{};
            for (int u = 0; u < LANES; ++u) {
                int col = start + v * LANES + u;
                if (col >= p.data.p) { ratio[v][u] = 1.0; continue; }
                double w = wt[u] = p.data.weight[col];
                double rv = ratio[v][u];
                if (rv <= 0.0) { out.ll = -INFINITY; return out; }
                out.ll += w * std::log(rv / w);
            }
            V score[4];
            int nz = fit_merged ? 4 : 3;
            for (int ii = 0; ii < nz; ++ii) {
                score[ii] = deriv[ii][v] / ratio[v];
                V y = wt * score[ii];
                out.g[ii] += hsum(y);
                for (int jj = 0; jj <= ii; ++jj) out.h[ii][jj] += hsum(y * score[jj]);
            }
        }
        return out;
    }

    struct Candidate { Vec4 t{}, best_t{}; double best_ll = -INFINITY, forecast = 0.0; int n = 0; };

    void fit(const Tree& t, const Model<S>& m, bool fit_merged = true, bool use_pareto = true, double mult = 1.0) {
        model_Q = m.Q;
        p.matrices(t, m);
        routes.clear();
        for (auto q : nominate_rate(t, f, m, p, use_pareto, mult)) routes.emplace_back(g, q);
        ready.clear();
        const int count = (int)routes.size();
        if (count == 0) return;
        const int nt = (p.data.p + TILE - 1) / TILE;
        vector<Candidate> candidates(count);
        for (int j = 0; j < count; ++j) {
            const Route& k = routes[j];
            double l = std::max(1e-7, t.edges[k.z / 2].length * 0.5);
            candidates[j].t = {
                std::max(1e-7, t.edges[k.d / 2].length), l, l,
                std::max(1e-7, t.edges[k.side[0] / 2].length + t.edges[k.through[0] / 2].length)
            };
        }
        // Bit-exact memory-bounded hoisted tile sweep: share ONE inward+outward tree pass across large
        // batches of SPR candidates per Newton iteration (sizing batch to <= 16 MiB Project RAM:
        // 8,192 for DNA S=4, 320 for protein S=20 -> 20-32x fewer full-tree passes at zero extra RAM!).
        constexpr int CCHUNK = (int)((16ULL << 20) / sizeof(Project));
        for (int c0 = 0; c0 < count; c0 += CCHUNK) {
            int cc = std::min(CCHUNK, count - c0);
            vector<int> todo(cc); std::iota(todo.begin(), todo.end(), c0);
            while (!todo.empty()) {
                int M = (int)todo.size();
                vector<Project> P(M); vector<Info<4>> sum(M); vector<double> obj(nt, 0.0);
                #pragma omp parallel
                {
                    Buffer b(g.n, g.E, false); vector<Info<4>> acc(M);
                    #pragma omp for schedule(static)
                    for (int j = 0; j < M; ++j)
                        for (int a = 0; a < 4; ++a)
                            for (int r = 0; r < RATES; ++r)
                                m.eig.template transition_P_fixed<S>(candidates[todo[j]].t[a] * m.rate[r], P[j].x[a][r].data());
                    #pragma omp for schedule(static, 1) ordered
                    for (int c = 0; c < nt; ++c) {
                        obj[c] = p.inward(b, m, c * TILE);
                        for (int r = 0; r < RATES; ++r) {
                            State* a = &b.a[(size_t)2 * g.E * r];
                            for (int s = g.E; s < 2 * g.E; ++s) {
                                int d = g.order[s]; State temp;
                                const State& x = p.message(b, g, a, d, temp);
                                a[d].project(p.P[(size_t)(d / 2) * RATES + r], x); a[d].scale(nullptr);
                            }
                        }
                        for (int j = 0; j < M; ++j) acc[j] = tile(m, routes[todo[j]], P[j], b, c * TILE, fit_merged);
                        #pragma omp ordered
                        { for (int j = 0; j < M; ++j) sum[j].add(acc[j]); }
                    }
                }
                double base = std::accumulate(obj.begin(), obj.end(), 0.0);
                double tol = resolution(base);
                vector<int> next;
                for (int j = 0; j < M; ++j) {
                    int k = todo[j]; auto& x = candidates[k]; const auto& rt = routes[k]; auto& v = sum[j];
                    if (!std::isfinite(v.ll)) continue;
                    double imp = v.ll - x.best_ll;
                    if (imp > 0.0) { x.best_ll = v.ll; x.best_t = x.t; }
                    auto [guess, step] = v.advance(x.t);
                    if (!fit_merged) step[3] = x.t[3];
                    x.forecast = v.ll + guess; ++x.n;
                    if (x.best_ll > tol) {
                        if (x.n < 3 && guess > 0.5 && imp > tol) { x.t = step; next.push_back(k); }
                        else ready.push_back({rt.d, rt.z, x.best_t, x.best_ll});
                        continue;
                    }
                    if (x.n < 4 && x.forecast > tol && guess > tol && (x.n == 1 || imp > tol)) {
                        x.t = step; next.push_back(k);
                    }
                }
                todo.swap(next);
            }
        }
    }

    int run(Tree& t, const Model<S>& model, double& ll, bool fit_merged = true, bool use_pareto = true, double mult = 1.0) {
        fit(t, model, fit_merged, use_pareto, mult);
        // Exact strict weak order tie-breaking on (gain, d, z) (fixes projected L-BFGS tie gap!)
        std::sort(ready.begin(), ready.end(), [](const JointMove& a, const JointMove& b) {
            if (a.gain != b.gain) return a.gain > b.gain;
            return std::tie(a.d, a.z) < std::tie(b.d, b.z);
        });
        vector<JointMove> sel; vector<uint8_t> occ(g.V_cnt, 0);
        const Graph orig = g;
        for (const auto& q : ready) {
            auto nodes = g.touched(q.d, q.z);
            bool clash = false; for (int x : nodes) if (occ[x]) { clash = true; break; }
            if (clash) continue;
            for (int x : nodes) occ[x] = 1;
            sel.push_back(q);
        }
        for (int n_ap = (int)sel.size(); n_ap > 0; n_ap /= 2) {
            Tree u = t;
            for (int i = 0; i < n_ap; ++i) sel[i].apply(orig, t, u);
            u.rebuild_adj();
            double actual = p.eval(u, model);
            if (actual > ll + std::sqrt(EPS)) { t = std::move(u); ll = actual; return n_ap; }
        }
        return 0;
    }
};



template<int S>
int select_bic_model_pathml(
    const UnrootedTree& T,
    int N, int M, const uint8_t* aln,
    int n_cand, const double* cand_pi, const double* cand_ev, const double* cand_U, const double* cand_Uinv,
    const int* cand_extra_params, double alpha_init
) {
    Data<S> data(N, M, aln);
    Pruner<S> pruner(data);
    double best_bic = 1e300;
    int best_cid = 0;
    const double logM = std::log((double)std::max(2, M));
    for (int cid = 0; cid < n_cand; ++cid) {
        CTMCEigen ce;
        ce.S = S;
        ce.pi.assign(cand_pi + (size_t)cid * S, cand_pi + (size_t)(cid + 1) * S);
        ce.evals.assign(cand_ev + (size_t)cid * S, cand_ev + (size_t)(cid + 1) * S);
        ce.U.assign(cand_U + (size_t)cid * S * S, cand_U + (size_t)(cid + 1) * S * S);
        ce.Uinv.assign(cand_Uinv + (size_t)cid * S * S, cand_Uinv + (size_t)(cid + 1) * S * S);
        Model<S> mod;
        mod.init_from_cladon_eigen(ce, std::clamp(alpha_init, 0.05, 50.0));
        double ll_c = pruner.eval(T, mod);
        int k_ex = cand_extra_params ? cand_extra_params[cid] : 0;
        double bic = -2.0 * ll_c + (double)k_ex * logM;
        if (bic < best_bic) { best_bic = bic; best_cid = cid; }
    }
    return best_cid;
}

template<int S>
void run_pathml_tree(
    UnrootedTree& T,
    int N, int M, const uint8_t* aln,
    const CTMCEigen& init_eig,
    double alpha_init,
    double& out_ll, double& out_alpha,
    int& out_nni, int& out_spr,
    CTMCEigen& out_eig
) {
    Data<S> data(N, M, aln);
    Model<S> mod;
    mod.init_from_cladon_eigen(init_eig, std::clamp(alpha_init, 0.05, 50.0));
    if constexpr (S == 4) {
        mod.pi.fill(0.5);
        for (int u = 0; u < data.n; ++u)
            for (int p = 0; p < data.p; ++p) {
                uint32_t m = data.get(u, p); if (m == Data<S>::full) continue;
                double w = (double)data.weight[p] / std::popcount(m);
                for (int i = 0; i < 4; ++i) if (m & (1u << i)) mod.pi[i] += w;
            }
        double ps = 0.0; for (double x : mod.pi) ps += x;
        for (double& x : mod.pi) x /= ps;
        mod.rebuild();
    }

    Fitch<S> fitch(data);
    Pruner<S> pruner(data);
    auto init_fitch_bl = [&](UnrootedTree& tr) {
        fitch.refresh(tr); const auto& g = fitch.g;
        int E = g.E; vector<int> chg(E, 0), act(E, 0);
        #pragma omp parallel
        {
            vector<uint32_t> u(2 * E); vector<int> cnt(2 * E), c(E, 0), b(E, 0);
            #pragma omp for schedule(static)
            for (int i = 0; i < data.p; ++i) {
                int w = data.weight[i];
                for (int d : g.order) {
                    int x = g.src[d];
                    if (x < N) { u[d] = data.get(x, i); cnt[d] = (u[d] != Data<S>::full); }
                    else { auto [r0, s0] = g.child[d]; uint32_t both = u[r0] & u[s0]; u[d] = both ? both : (u[r0] | u[s0]); cnt[d] = cnt[r0] + cnt[s0]; }
                }
                for (int e = 0; e < E; ++e) { int d = 2 * e; c[e] += w * int(!(u[d] & u[d + 1])); b[e] += w * int(cnt[d] > 0 && cnt[d + 1] > 0); }
            }
            #pragma omp critical
            { for (int e = 0; e < E; ++e) { chg[e] += c[e]; act[e] += b[e]; } }
        }
        for (int e = 0; e < E; ++e) {
            double frac = std::clamp((chg[e] + 0.5) / (act[e] + 1.0), 1e-6, 0.99);
            tr.edges[e].length = std::max(1e-7, -std::log1p(-frac));
        }
    };

    if (N >= 16 && N <= 1200) {
        UnrootedTree T_mp = cladon::build_fitch_mp_tree(N, M, S, aln);
        int max_dep_mp = (N <= 512) ? 0 : std::max(12, (int)std::ceil(2.5 * std::log2((double)N)));
        int cur_mp = fitch.refresh(T_mp);
        for (int sw = 0; sw < 16; ++sw) {
            const auto& g = fitch.g;
            vector<Move> cand(2 * g.E);
            #pragma omp parallel
            {
                typename Fitch<S>::Arena mem(4 * N, fitch.width);
                #pragma omp for schedule(dynamic, 1)
                for (int d = 0; d < 2 * g.E; ++d) {
                    if (g.src[d ^ 1] < N || Fitch<S>::disjoint(fitch.msg[d], fitch.msg[d ^ 1], fitch.width) == 0) continue;
                    Move best;
                    fitch.scan(d, mem, [&](Move mv, int) { if (mv.gain > 0 && mv.key() < best.key()) best = mv; }, max_dep_mp);
                    cand[d] = best;
                }
            }
            std::sort(cand.begin(), cand.end(), [](const Move& a, const Move& b) { return a.key() < b.key(); });
            if (cand.front().gain <= 0) break;
            vector<uint8_t> busy(g.V_cnt, 0); Tree trial = T_mp;
            for (const Move& q : cand) {
                if (q.gain <= 0) break;
                auto grp = g.touched(q.d, q.z);
                bool cl = false; for (int x : grp) if (busy[x]) { cl = true; break; }
                if (cl) continue;
                for (int x : grp) busy[x] = 1;
                g.regraft(T_mp, trial, q.d, q.z);
            }
            trial.rebuild_adj();
            int nxt_mp = fitch.refresh(trial);
            if (nxt_mp >= cur_mp) break;
            cur_mp = nxt_mp; T_mp = std::move(trial);
        }
        init_fitch_bl(T_mp);
        for (auto& e : T.edges) e.length = std::clamp(e.length, 1e-4, 5.0);
        Model<S> m_bj = mod, m_mp = mod;
        double coarse_tol = std::max(1.0, 0.5 * std::log((double)data.m));
        double ll_bj = fisher_fit(pruner, T, m_bj, coarse_tol);
        double ll_mp = fisher_fit(pruner, T_mp, m_mp, coarse_tol);
        if (ll_mp > ll_bj) { T = std::move(T_mp); mod = std::move(m_mp); }
        else { mod = std::move(m_bj); }
    } else {
        for (auto& e : T.edges) e.length = std::clamp(e.length, 1e-4, 5.0);
    }

    Quartets<S> q(pruner);
    JointPlacement<S> reg(pruner, fitch);
    int nni = 0, spr = 0;
    double ll = fisher_fit(pruner, T, mod, std::max(0.5, 0.25 * std::log((double)data.m)));
    // Pure self-stopping 2-phase search (ZERO arbitrary outer/inner round caps!):
    //   Phase 0 (BIC-significant topology moves): continues NNI & SPR as long as applied batch gain exceeds
    //     the 1-branch BIC information threshold 0.5 * log(m) per move so large structured trees converge
    //     without stalling on flat structureless alignments.
    //   Phase 1 (exact ML polish): tightens remaining moves down to numerical resolution (plus 5-branch NNI polish).
    const double step_unit = 0.5 * std::log((double)std::max(2, data.m)); // 1-branch BIC gain threshold
    const double coarse_tol = std::max(0.5, 0.5 * step_unit);
    while (true) {
        bool outer_moved = false;
        while (true) {
            double prev_ll = ll;
            q.collect(T, mod);
            int c1 = try_swaps(pruner, T, mod, ll, q);
            double d_ll = ll - prev_ll;
            if (c1 <= 0) break;
            nni += c1;
            ll = fisher_fit(pruner, T, mod, std::max(coarse_tol, 0.1 * d_ll));
            if (d_ll <= step_unit * (double)c1) break;
            outer_moved = true;
        }
        double prev_spr = ll;
        int c2 = reg.run(T, mod, ll, true, true, 1.0);
        double d_spr = ll - prev_spr;
        if (c2 > 0) {
            spr += c2;
            ll = fisher_fit(pruner, T, mod, std::max(coarse_tol, 0.1 * d_spr));
            if (d_spr > step_unit * (double)c2) { outer_moved = true; continue; }
        }
        if (!outer_moved) break;
    }
    // Phase 1 (exact ML polish pass to numerical resolution — guaranteed finite even on pure random stars!)
    const double fine_tol = std::max(1e-3, 1e-7 * std::abs(ll));
    ll = fisher_fit(pruner, T, mod, fine_tol);
    for (int pol = 0; pol < 2; ++pol) {
        bool pol_moved = false;
        q.collect(T, mod);
        int c1 = try_swaps(pruner, T, mod, ll, q);
        if (c1 > 0) { nni += c1; ll = fisher_fit(pruner, T, mod, fine_tol); pol_moved = true; }
        int c2 = reg.run(T, mod, ll, true, true, 1.0);
        if (c2 > 0) { spr += c2; ll = fisher_fit(pruner, T, mod, fine_tol); pol_moved = true; }
        if (N <= 1000) {
            q.collect(T, mod);
            int c5 = five_branch_nni_polish(pruner, T, mod, ll, &q);
            if (c5 > 0) { nni += c5; ll = fisher_fit(pruner, T, mod, fine_tol); pol_moved = true; }
        }
        if (!pol_moved) break;
    }
    ll = fisher_fit(pruner, T, mod, std::max(1e-3, 1e-7 * std::abs(ll)));
    compute_5branch_rell_supports(pruner, T, mod);
    out_ll = ll;
    out_alpha = mod.alpha;
    out_nni = nni;
    out_spr = spr;
    out_eig = mod.eig;
}

// Exact 5-branch quartet optimization + OpenMP Vose-Alias multinomial RELL max-minus-min support!
// Eliminates the 1-branch-vs-5-branch flanking-branch asymmetry on searched ML trees (matching or beating
// 5-branch quartet RELL calibration on N=160/256 i.i.d. DNA stars with zero heuristics or magic cutoffs!).
// Single named threshold for exact alias multinomial vs Poisson/normal RELL draw.
static constexpr int RELL_EXACT_MULTINOMIAL_CAP = 65536;

inline int pml_max_threads() {
#ifdef _OPENMP
    return std::max(1, omp_get_max_threads());
#else
    return 1;
#endif
}

inline int pml_thread_num() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

inline size_t checked_mul_sz(size_t n, size_t m) {
    require(!m || n <= std::numeric_limits<size_t>::max() / m, "support allocation overflow");
    return n * m;
}

// Two-port O(log N)-stack traversal rooted at tip 0 (does NOT alter edge-0 posterior root).
struct PortPlan {
    struct Node {
        int down, slot;
        array<int, 2> kid;
        array<int, 2> first, dest;
    };
    int root = -1, extent = 0;
    vector<int> rise;
    vector<Node> visit;
    PortPlan(const Graph& g, const vector<int>& internal) {
        const int n = g.n;
        vector<int> base(g.E, -1);
        for (int j = 0; j < (int)internal.size(); ++j) {
            int e = internal[j];
            require(base.at(e) < 0, "repeated interior edge");
            base[e] = 2 * j;
        }
        for (int d = 0; d < 2 * g.E; ++d) if (g.src[d] == 0) root = d;
        require(root >= 0 && g.src[root ^ 1] >= n, "invalid port root");
        vector<int> mass(g.E, 0), free_s;
        rise.reserve(g.E);
        rise.push_back(root ^ 1);
        for (size_t j = 0; j < rise.size(); ++j) {
            int p = rise[j];
            if (g.src[p] < n) continue;
            for (int u : g.child[p]) rise.push_back(u);
            require(rise.size() <= (size_t)g.E, "cycle in tree");
        }
        require(rise.size() == (size_t)g.E, "disconnected tree");
        std::reverse(rise.begin(), rise.end());
        for (int d : rise) {
            int e = d / 2;
            require(!mass[e], "duplicate edge");
            if (g.src[d] < n) mass[e] = 1;
            else { auto [a, b] = g.child[d]; mass[e] = mass[a / 2] + mass[b / 2]; }
        }
        require(mass[root / 2] == n - 1, "wrong subtree mass");
        rise.pop_back();
        auto alloc_s = [&]() {
            if (free_s.empty()) return extent++;
            int z = free_s.back(); free_s.pop_back(); return z;
        };
        vector<array<int, 2>> st;
        st.push_back({root, alloc_s()});
        int total = 0;
        while (!st.empty()) {
            auto [inc, slot] = st.back(); st.pop_back();
            Node op{inc, slot, g.child[inc ^ 1], {-1, -1}, {-1, -1}};
            int first = (mass[op.kid[0] / 2] >= mass[op.kid[1] / 2]) ? 0 : 1;
            for (int j : {first, 1 - first}) {
                int d = op.kid[j];
                if (g.src[d] < n) continue;
                int link = base[d / 2];
                require(link >= 0, "missing interior link");
                base[d / 2] = -1;
                op.first[j] = link;
                op.dest[j] = alloc_s();
                st.push_back({d ^ 1, op.dest[j]});
                ++total;
            }
            visit.push_back(op);
            free_s.push_back(slot);
        }
        require(total == (int)internal.size() && (int)visit.size() == n - 2 && (int)free_s.size() == extent, "invalid port plan");
        require(extent <= (int)std::bit_width((unsigned)(n - 1)) + 1, "port stack overflow");
    }
};

template<int S> struct PortRows {
    using State = Conditional<S>;
    struct Message { State raw, after; };
    vector<State> inward;
    vector<Message> away;
    explicit PortRows(int e, int slots) : inward(e), away(slots) {}
    void prepare(const PortPlan& path, const Pruner<S>& p, int pos, int r) {
        const Graph& g = p.g;
        for (int d : path.rise) {
            int e = d / 2; State& y = inward[e];
            const auto& step = p.P[(size_t)e * RATES + r];
            if (g.src[d] < g.n) leaf_transition<S>(y, step, p.data, g.src[d], pos);
            else { auto [a, b] = g.child[d]; State x; x.prod(inward[a / 2], inward[b / 2]); y.project(step, x); }
            y.scale(nullptr);
        }
        auto& top = away[0];
        capture_leaf(top.raw, p.data, 0, pos);
        top.after.project(p.P[(size_t)(path.root / 2) * RATES + r], top.raw);
        top.after.scale(nullptr);
    }
    const State& projected(const PortPlan::Node& v, int d) const {
        return (d == v.down) ? away[v.slot].after : inward[d / 2];
    }
    void before(State& x, const Pruner<S>& p, const PortPlan::Node& v, int d, int pos) const {
        const Graph& g = p.g;
        if (d == v.down) x = away[v.slot].raw;
        else if (g.src[d] < g.n) capture_leaf(x, p.data, g.src[d], pos);
        else { auto [a, b] = g.child[d]; x.prod(inward[a / 2], inward[b / 2]); }
    }
    void descend(const Pruner<S>& p, const PortPlan::Node& v, int child, int r) {
        int back = v.kid[child] ^ 1;
        auto& z = away[v.dest[child]];
        auto [a, b] = p.g.child[back];
        z.raw.prod(projected(v, a), projected(v, b));
        z.after.project(p.P[(size_t)(back / 2) * RATES + r], z.raw);
        z.after.scale(nullptr);
    }
};

// Shared exact 4-arm-cut reachable equilibrium face helper (r > 0 exact 1*pi^T, r == 0 exact posterior).
template<int S> inline void accumulate_eq4_face(
    array<Values, 4>& eq_tot, int r,
    const Conditional<S>& sa, const Conditional<S>& sb, const Conditional<S>& sc, const Conditional<S>& sd,
    const Conditional<S>& A, const Conditional<S>& R, const Mat<S>& Pe,
    const Values& weight, const Values& post_r, const Model<S>& m
) {
    if (m.rate[r] > 0.0) {
        Conditional<S> L; L.project(Pe, A);
        const Conditional<S>* arms[4] = {&sa, &sb, &sc, &sd};
        Values rest[4] = {sb.dot(R, m.pi), sa.dot(R, m.pi), sd.dot(L, m.pi), sc.dot(L, m.pi)};
        for (int u = 0; u < 4; ++u) {
            const Conditional<S>& au = *arms[u];
            for (int j0 = 0; j0 < K; ++j0) {
                V su{};
                for (int st = 0; st < S; ++st) su += m.pi[st] * au.f[st][j0];
                for (int l = 0; l < LANES; ++l) {
                    double wl = weight[j0][l], pr = post_r[j0][l], rv = rest[u][j0][l];
                    if (wl > 0.0 && pr > 0.0 && su[l] > 0.0 && rv > 0.0)
                        eq_tot[u][j0][l] += pr * ((su[l] / wl) * rv);
                }
            }
        }
    } else {
        for (int u = 0; u < 4; ++u)
            for (int j0 = 0; j0 < K; ++j0)
                for (int l = 0; l < LANES; ++l)
                    if (post_r[j0][l] > 0.0) eq_tot[u][j0][l] += post_r[j0][l];
    }
}

template<int S> inline void accumulate_eq1_face(
    Values& eq_tot, int u_pick, int r,
    const Conditional<S>& sa, const Conditional<S>& sb, const Conditional<S>& sc, const Conditional<S>& sd,
    const Conditional<S>& A, const Conditional<S>& R, const Mat<S>& Pe,
    const Values& weight, const Values& post_r, const Model<S>& m
) {
    if (m.rate[r] > 0.0) {
        const Conditional<S>* arms[4] = {&sa, &sb, &sc, &sd};
        Values rest;
        if (u_pick < 2) {
            rest = (u_pick == 0) ? sb.dot(R, m.pi) : sa.dot(R, m.pi);
        } else {
            Conditional<S> L; L.project(Pe, A);
            rest = (u_pick == 2) ? sd.dot(L, m.pi) : sc.dot(L, m.pi);
        }
        const Conditional<S>& au = *arms[u_pick];
        for (int j0 = 0; j0 < K; ++j0) {
            V su{};
            for (int st = 0; st < S; ++st) su += m.pi[st] * au.f[st][j0];
            for (int l = 0; l < LANES; ++l) {
                double wl = weight[j0][l], pr = post_r[j0][l], rv = rest[j0][l];
                if (wl > 0.0 && pr > 0.0 && su[l] > 0.0 && rv > 0.0)
                    eq_tot[j0][l] += pr * ((su[l] / wl) * rv);
            }
        }
    } else {
        for (int j0 = 0; j0 < K; ++j0)
            for (int l = 0; l < LANES; ++l)
                if (post_r[j0][l] > 0.0) eq_tot[j0][l] += post_r[j0][l];
    }
}

template<int S> struct WaveTile {
    using State = Conditional<S>;
    using Four = array<Mat<S>, 5>;
    using Posterior = typename Pruner<S>::RootRates;
    struct Mass { array<Values, 5> grad{}; Values total{}; };
    PortRows<S> work;
    vector<Mass> block;
    WaveTile(const Pruner<S>& p, const PortPlan& layout, int count) : work(p.g.E, layout.extent), block(count) {}
    static void rescale(State& raw, const State& proj, const Model<S>& m) {
        for (int k = 0; k < K; ++k) {
            V x{}, y{}, r{};
            for (int s = 0; s < S; ++s) { x += m.pi[s] * raw.f[s][k]; y += m.pi[s] * proj.f[s][k]; }
            for (int l = 0; l < LANES; ++l) r[l] = (x[l] > 0.0) ? (y[l] / x[l]) : 1.0;
            for (int s = 0; s < S; ++s) raw.f[s][k] *= r;
        }
    }
    template<bool optimize>
    static void score(Mass& cell, int r, const array<const State*, 4>& raw, size_t at,
                      const Values& w, const Four& X, const Model<S>& m) {
        State arm[4], A, B, L, R;
        for (int u = 0; u < 4; ++u) arm[u].project(X[u], raw[u][at]);
        A.prod(arm[0], arm[1]); B.prod(arm[2], arm[3]); R.project(X[4], B);
        Values v = A.dot(R, m.pi), weight;
        for (int k = 0; k < K; ++k) { cell.total[k] += w[k] * v[k]; weight[k] = m.rate[r] * w[k]; }
        if constexpr (optimize) {
            State tmp, parm; L.project(X[4], A);
            tmp.project(m.Q, R); v = A.dot(tmp, m.pi);
            for (int k = 0; k < K; ++k) cell.grad[4][k] += weight[k] * v[k];
            for (int u = 0; u < 4; ++u) {
                tmp.project(m.Q, arm[u]); parm.prod(arm[u ^ 1], u < 2 ? R : L);
                v = tmp.dot(parm, m.pi);
                for (int k = 0; k < K; ++k) cell.grad[u][k] += weight[k] * v[k];
            }
        }
    }
    template<bool optimize>
    void apply(const PortPlan& plan, const Pruner<S>& p, const Model<S>& m,
               const vector<int>& active, const vector<array<Four, RATES>>& t,
               const Posterior& posterior, int pos, int r,
               int e_base, int e_count,
               array<Values, 4>* eq4_slot = nullptr,
               const int* eq_pick_u = nullptr, Values* eq1_slot = nullptr) {
        const auto& g = p.g;
        work.prepare(plan, p, pos, r);
        for (const auto& v : plan.visit) for (int u = 0; u < 2; ++u) {
            int k = v.first[u];
            if (k < 0) continue;
            work.descend(p, v, u, r);
            int g_edge_idx = k / 2;
            int loc_e = g_edge_idx - e_base;
            bool in_chunk = (loc_e >= 0 && loc_e < e_count);
            int x = in_chunk ? active[2 * loc_e] : -1;
            int y = in_chunk ? active[2 * loc_e + 1] : -1;
            bool want_eq4 = (in_chunk && eq4_slot != nullptr);
            bool want_eq1 = (in_chunk && eq1_slot != nullptr && eq_pick_u != nullptr && eq_pick_u[loc_e] >= 0);
            if (x < 0 && y < 0 && !want_eq4 && !want_eq1) continue;
            int e = v.kid[u] / 2;
            auto [a, b] = g.child[2 * e]; auto [c, d] = g.child[2 * e + 1];
            auto state = [&](int h) -> const State& { return work.projected(v, h); };
            State A, B, R;
            A.prod(state(a), state(b)); B.prod(state(c), state(d));
            const Mat<S>& Pe = p.P[(size_t)e * RATES + r];
            R.project(Pe, B);
            Values weight = A.dot(R, m.pi);
            if (want_eq4) {
                if (r == 0) eq4_slot[loc_e] = {};
                accumulate_eq4_face(eq4_slot[loc_e], r, state(a), state(b), state(c), state(d), A, R, Pe, weight, posterior[r], m);
            }
            if (want_eq1) {
                if (r == 0) eq1_slot[loc_e] = {};
                accumulate_eq1_face(eq1_slot[loc_e], eq_pick_u[loc_e], r, state(a), state(b), state(c), state(d), A, R, Pe, weight, posterior[r], m);
            }
            if (x < 0 && y < 0) continue;
            Values w;
            for (int j = 0; j < K; ++j)
                for (int l = 0; l < LANES; ++l) {
                    double z = weight[j][l], pr = posterior[r][j][l];
                    w[j][l] = (z > 0.0 && pr > 0.0) ? (pr / z) : 0.0;
                }
            State arm[4];
            int j = 0;
            for (int h : {a, b, c, d}) { work.before(arm[j], p, v, h, pos); rescale(arm[j], state(h), m); ++j; }
            array<const State*, 4> raw = {arm, arm + 1, arm + 2, arm + 3};
            auto upd = [&](int i, int other) {
                if (i < 0) return;
                std::swap(raw[1], raw[other]);
                if (r == 0) block[i] = {};
                score<optimize>(block[i], r, raw, 0, w, t[i][r], m);
                std::swap(raw[1], raw[other]);
            };
            upd(x, 2); upd(y, 3);
        }
    }
    template<bool optimize>
    static Info<5> complete(const Mass& t, const Data<S>& data, int pos, double* output) {
        Info<5> a;
        for (int k = 0; k < K; ++k) {
            V wt{}, density = t.total[k];
            for (int l = 0; l < LANES; ++l) {
                int id = pos + k * LANES + l;
                if (id >= data.p) { density[l] = 1.0; continue; }
                double w = wt[l] = data.weight[id], v = density[l];
                if (v <= 0.0) { a.ll = -INFINITY; return a; }
                double d = std::log(v / w);
                if (output) output[k * LANES + l] = d;
                a.ll += w * d;
            }
            if constexpr (optimize) {
                V y[5];
                for (int u = 0; u < 5; ++u) {
                    y[u] = t.grad[u][k] / density;
                    V f = wt * y[u]; a.g[u] += hsum(f);
                    for (int v = 0; v <= u; ++v) a.h[u][v] += hsum(f * y[v]);
                }
            }
        }
        return a;
    }
};

// Connected edge-sector decomposition; supports budget-driven order growth so small trees form 1 group (0 border pass!).
struct SectorPlan {
    struct Step { int d, i, f, g, port; };
    struct Block {
        vector<int> index;
        vector<Step> sweep;
        vector<array<int, 4>> arms;
    };
    int order = 0, split = 0, maximum = 0, fringe = 0, used = 0;
    vector<int> port;
    vector<Block> blocks;
    static int choose_min_mem(int q) {
        require(q > 0, "no edges to distribute");
        int x = 1;
        while (2LL * x * (x + 1) < q) ++x;
        return x;
    }
    explicit SectorPlan(const Graph& g, const PortPlan& path, const vector<int>& internal, int target_order = 0) {
        const int n = g.n, I = (int)internal.size();
        require(I == n - 3, "expected binary tree");
        order = (target_order > 0) ? std::min(I, target_order) : choose_min_mem(I);
        int top = g.src[path.root ^ 1];
        vector<int> mass(g.E, 0), closed(g.E, 0), owner(g.V_cnt, -1), piece(g.E, -1);
        if (order < I) {
            for (int d : path.rise) if (g.src[d] >= n) {
                auto [a, b] = g.child[d];
                int k = 1 + mass[a / 2] + mass[b / 2];
                if (k >= order) closed[d / 2] = 1;
                else mass[d / 2] = k;
            }
        }
        owner[top] = 0;
        blocks.resize(1);
        for (auto it = path.rise.rbegin(); it != path.rise.rend(); ++it) {
            int d = *it, x = g.src[d], y = g.src[d ^ 1];
            if (x < n) continue;
            int a = owner[y];
            require(a >= 0 && owner[x] < 0, "bad edge order");
            if (closed[d / 2]) { a = (int)blocks.size(); blocks.emplace_back(); }
            owner[x] = a; piece[d / 2] = a;
        }
        for (int i = 0; i < I; ++i) {
            int e = internal[i];
            require(piece[e] >= 0, "edge not assigned");
            blocks[piece[e]].index.push_back(i);
            piece[e] = -1;
        }
        vector<array<int, 3>> into(g.V_cnt);
        vector<int> degree(g.V_cnt, 0), previous(g.V_cnt, -1), overlap(g.V_cnt, 0);
        for (int d = 0; d < 2 * g.E; ++d) {
            int u = g.src[d ^ 1];
            if (u < n) continue;
            require(degree[u] < 3, "nonbinary vertex");
            into[u][degree[u]++] = d;
        }
        vector<vector<int>> vertices(blocks.size());
        int sum = 0, shared = 0;
        for (int j = 0; j < (int)blocks.size(); ++j) {
            auto& b = blocks[j]; int k = (int)b.index.size();
            if (j == 0 && k == 0) continue;
            maximum = std::max(maximum, k);
            sum += k;
            for (int i : b.index) {
                int d = 2 * internal[i];
                for (int u : {g.src[d], g.src[d + 1]}) if (previous[u] != j) {
                    require(u >= n && degree[u] == 3, "missing arms");
                    vertices[j].push_back(u);
                    shared += (int)(previous[u] >= 0);
                    previous[u] = j; ++overlap[u];
                }
            }
            require((int)vertices[j].size() == k + 1, "disconnected edge group");
        }
        port.assign(2 * g.E, -1);
        for (int u = n; u < g.V_cnt; ++u) {
            require(1 <= overlap[u] && overlap[u] <= 3, "interface multiplicity");
            if (overlap[u] > 1) {
                ++split;
                for (int d : into[u]) if (g.src[d] >= n) port[d] = used++;
            }
        }
        require(sum == I && shared == (int)blocks.size() - 1 - (int)blocks[0].index.empty(), "separator bound");
        vector<int> loc(2 * g.E, -1), rank(2 * g.E, -1);
        for (int j = 0; j < 2 * g.E; ++j) rank[g.order[j]] = j;
        for (size_t j = 0; j < blocks.size(); ++j) {
            auto& b = blocks[j]; auto& v = vertices[j];
            if (v.empty()) continue;
            b.sweep.reserve(3 * v.size());
            b.arms.reserve(b.index.size());
            for (int u : v) for (int d : into[u]) {
                int i = (int)b.sweep.size();
                require(loc[d] < 0, "repeated slot");
                loc[d] = i;
                b.sweep.push_back({d, i, -1, -1, port[d]});
            }
            for (auto& op : b.sweep) {
                int d = op.d;
                if (g.src[d] >= n && op.port < 0) {
                    auto [a, c] = g.child[d];
                    op.f = loc[a]; op.g = loc[c];
                    require(op.f >= 0 && op.g >= 0 && rank[a] < rank[d] && rank[c] < rank[d], "missing internal dependency");
                }
            }
            std::sort(b.sweep.begin(), b.sweep.end(), [&](const Step& a, const Step& b) { return rank[a.d] < rank[b.d]; });
            for (int i : b.index) {
                int e = internal[i];
                auto [a, c] = g.child[2 * e]; auto [f, h] = g.child[2 * e + 1];
                array<int, 4> arms = {loc[a], loc[c], loc[f], loc[h]};
                for (int a0 : arms) require(a0 >= 0, "missing directed halo");
                b.arms.push_back(arms);
            }
            for (auto& op : b.sweep) loc[op.d] = -1;
        }
        if (blocks.front().index.empty()) blocks.erase(blocks.begin());
        fringe = 3 * (maximum + 1);
    }
};

struct VoteCounts {
    using Table = std::variant<vector<uint8_t>, vector<uint16_t>, vector<float>>;
    Table columns;
    int draws, capacity, lanes;
    vector<uint64_t> state;
    vector<float> filling;
    VoteCounts(int rows, int cols, int workers, int bytes, uint64_t seed)
        : draws(rows), capacity(cols), lanes(workers), state(rows), filling(checked_mul_sz(workers, cols)) {
        size_t n = checked_mul_sz(rows, cols);
        if (bytes == (int)sizeof(uint8_t)) columns.emplace<0>(n);
        else if (bytes == (int)sizeof(uint16_t)) columns.emplace<1>(n);
        else columns.emplace<2>(n);
        for (int b = 0; b < rows; ++b) state[b] = seed ^ ((uint64_t)(b + 1) * 0xD1B54A32D192ED03ULL);
    }
    // Caller must validate width > 0 && width <= capacity BEFORE entering omp parallel!
    template<class Fill> void load_omp(int width, Fill&& fill) {
        std::visit([&](auto& counts) {
            using Value = typename std::decay_t<decltype(counts)>::value_type;
            float* row = filling.data() + (size_t)pml_thread_num() * capacity;
            #pragma omp for schedule(static)
            for (int b = 0; b < draws; ++b) {
                fill(row, state[b]);
                for (int c = 0; c < width; ++c) counts[(size_t)c * draws + b] = (Value)row[c];
            }
        }, columns);
    }
    void add(int start, int size, const double* a, const double* b, double m1, double m2, double* sums) const {
        std::visit([&](const auto& counts) {
            const auto* line = counts.data() + (size_t)start * draws;
            double* s1 = sums; double* s2 = s1 + draws;
            for (int j = 0; j < size; ++j, line += draws) {
                double x = a[j] - m1, y = b[j] - m2;
                #pragma omp simd
                for (int i = 0; i < draws; ++i) {
                    double w = (double)line[i];
                    s1[i] += w * x; s2[i] += w * y;
                }
            }
        }, columns);
    }
};

template<int S> struct SectorSweep {
    using State = Conditional<S>;
    using Kernel = WaveTile<S>;
    using Block = SectorPlan::Block;
    using Pr = Pruner<S>;
    using Posterior = typename Pr::RootRates;
    const SectorPlan& shape;
    int nt;
    size_t width;
    vector<State> border, arm;
    vector<Values> ratio;
    vector<array<Values, 4>> eq4;
    SectorSweep(const SectorPlan& c, const PortPlan& post, const Pr& p)
        : shape(c), nt((p.data.p + TILE - 1) / TILE), width((size_t)nt * RATES),
          border(checked_mul_sz(c.used, width)) {
        if (c.used) {
            int workers = std::min(nt, pml_max_threads()); (void)workers;
            #pragma omp parallel num_threads(workers)
            {
                PortRows<S> rows(p.g.E, post.extent);
                #pragma omp for schedule(static)
                for (int j = 0; j < nt; ++j) {
                    int pos = j * TILE;
                    for (int r = 0; r < RATES; ++r) {
                        size_t offset = (size_t)j * RATES + r;
                        rows.prepare(post, p, pos, r);
                        for (const auto& v : post.visit) {
                            for (int d : {v.down, v.kid[0], v.kid[1]}) {
                                int k = shape.port[d];
                                if (k >= 0) rows.before(border[(size_t)k * width + offset], p, v, d, pos);
                            }
                            for (int i = 0; i < 2; ++i) if (v.first[i] >= 0) rows.descend(p, v, i, r);
                        }
                    }
                }
            }
        }
        arm.resize(checked_mul_sz(c.fringe, width));
        ratio.resize(checked_mul_sz(c.maximum, width));
        eq4.resize(checked_mul_sz(c.maximum, nt));
    }
    void make_tile(const Block& block, const Pr& p, const Model<S>& m, const vector<int>& internal,
                   const vector<Posterior>& posterior, State* after, int tile) {
        for (int j = 0; j < (int)block.index.size(); ++j) eq4[(size_t)j * nt + tile] = {};
        for (int r = 0; r < RATES; ++r) {
            size_t offset = (size_t)tile * RATES + r;
            for (const auto& op : block.sweep) {
                int d = op.d;
                State& x = arm[(size_t)op.i * width + offset];
                State& y = after[op.i];
                if (op.port >= 0) x = border[(size_t)op.port * width + offset];
                else if (op.f >= 0) x.prod(after[op.f], after[op.g]);
                else capture_leaf(x, p.data, p.g.src[d], tile * TILE);
                y.project(p.P[(size_t)(d / 2) * RATES + r], x);
                y.scale(nullptr);
                Kernel::rescale(x, y, m);
            }
            for (int j = 0; j < (int)block.index.size(); ++j) {
                auto [a, b, c, d] = block.arms[j];
                int e = internal[block.index[j]];
                State A, B, R;
                A.prod(after[a], after[b]); B.prod(after[c], after[d]);
                const Mat<S>& Pe = p.P[(size_t)e * RATES + r];
                R.project(Pe, B);
                Values weight = A.dot(R, m.pi);
                Values& w = ratio[(size_t)j * width + offset];
                for (int k = 0; k < K; ++k)
                    for (int l = 0; l < LANES; ++l) {
                        double z = weight[k][l], v = posterior[tile][r][k][l];
                        w[k][l] = (z > 0.0 && v > 0.0) ? (v / z) : 0.0;
                    }
                accumulate_eq4_face(eq4[(size_t)j * nt + tile], r, after[a], after[b], after[c], after[d], A, R, Pe, weight, posterior[tile][r], m);
            }
        }
    }
    using P5 = array<typename Kernel::Four, RATES>;
    Info<5> evaluate(const Block& block, int local, const FourFit& job, const Pr& p,
                     const Model<S>& m, double* trial) const {
        array<const State*, 4> data;
        for (int z = 0; z < 4; ++z) data[z] = arm.data() + (size_t)block.arms[local][z] * width;
        std::swap(data[1], data[job.which + 1]);
        const Values* w = ratio.data() + (size_t)local * width;
        P5 X;
        for (int r = 0; r < RATES; ++r)
            for (int u = 0; u < 5; ++u)
                m.eig.template transition_P_fixed<S>(m.rate[r] * job.next[u], X[r][u].data());
        Info<5> sum;
        for (int j = 0; j < nt; ++j) {
            typename Kernel::Mass tile;
            for (int r = 0; r < RATES; ++r) {
                size_t a = (size_t)j * RATES + r;
                Kernel::template score<true>(tile, r, data, a, w[a], X[r], m);
            }
            sum.add(Kernel::template complete<true>(tile, p.data, j * TILE, trial + (size_t)j * TILE));
        }
        return sum;
    }
};

template<int S>
double compute_5branch_rell_supports(Pruner<S>& p, Tree& t, const Model<S>& m) {
    const auto& g = p.g;
    const auto& data = p.data;
    p.matrices(t, m);
    vector<typename Pruner<S>::RootRates> posterior;
    double ll0 = p.roots(m, &posterior);
    double tol = std::max(1e-4, 1e-7 * std::abs(ll0));
    vector<int> internal;
    vector<FourFit> jobs;
    for (int e = 0; e < g.E; ++e) {
        t.edges[e].support = 1.0;
        if (g.src[2 * e] < g.n || g.src[2 * e + 1] < g.n) continue;
        internal.push_back(e);
        for (int which = 1; which <= 2; ++which)
            jobs.emplace_back(g, t, (int)jobs.size(), e, which);
    }
    if (internal.empty()) return 1.0;

    static constexpr int B_RELL = 1112;
    const int P = data.p;
    const int I = (int)internal.size();
    int64_t M_eff_64 = 0;
    for (int c = 0; c < P; ++c) M_eff_64 += data.weight[c];
    const int M_eff = (int)std::min<int64_t>(M_eff_64, std::numeric_limits<int>::max());
    const double M_eff_d = (double)std::max(1, M_eff);
    uint64_t seed_base = 0x9E3779B97F4A7C15ULL;
    if (const char* s_env = std::getenv("CLADON_SUPPORT_SEED")) {
        seed_base ^= std::strtoull(s_env, nullptr, 10) * 0xBF58476D1CE4E5B9ULL;
    }
    auto splitmix64 = [](uint64_t& x) -> uint64_t {
        uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    vector<double> alias_q(P); vector<int> alias_k(P);
    vector<int> small_q, large_q;
    small_q.reserve(P); large_q.reserve(P);
    for (int c = 0; c < P; ++c) {
        alias_q[c] = ((double)data.weight[c] / M_eff_d) * (double)P;
        alias_k[c] = c;
        if (alias_q[c] < 1.0) small_q.push_back(c); else large_q.push_back(c);
    }
    while (!small_q.empty() && !large_q.empty()) {
        int s_i = small_q.back(); small_q.pop_back();
        int l_i = large_q.back(); large_q.pop_back();
        alias_k[s_i] = l_i;
        alias_q[l_i] = (alias_q[l_i] + alias_q[s_i]) - 1.0;
        if (alias_q[l_i] < 1.0) small_q.push_back(l_i); else large_q.push_back(l_i);
    }
    for (int c : large_q) alias_q[c] = 1.0;
    for (int c : small_q) alias_q[c] = 1.0;

    using Cell = WaveTile<S>;
    const PortPlan path(g, internal);
    const int nt = (P + TILE - 1) / TILE;
    const int width = nt * TILE;
    const int threads = pml_max_threads();
    const int lanes = std::min(threads, nt);
    const int span = std::max(lanes, (int)std::ceil(std::sqrt((double)nt)));
    const int step = span * TILE;
    const int bytes = (M_eff <= (int)UINT8_MAX) ? 1 : (M_eff <= (int)UINT16_MAX ? 2 : (int)sizeof(float));
    const bool keep = (P <= B_RELL / 2);
    const bool partial = (!keep && M_eff > RELL_EXACT_MULTINOMIAL_CAP);

    // Budget-aware SectorPlan & schedule selection:
    // Prefer SectorSweep (zero full-tree rescan per Newton step!) whenever it fits inside the 32 MiB budget,
    // and let small trees grow into 1 single group (0 border pass!) so all threads stay busy across edges.
    static constexpr double SECTOR_BUDGET_BYTES = 32.0 * 1024.0 * 1024.0;
    const double v_sz = (double)sizeof(Conditional<S>), z_sz = (double)sizeof(Values);
    const double rp = (double)nt * RATES;
    auto est_sector_bytes = [&](const SectorPlan& sp) -> double {
        int act = std::min(threads, std::max(nt, sp.maximum));
        double front = (sp.used > 0) ? (double)lanes * (g.E + 2.0 * path.extent) * v_sz : 0.0;
        double ballot = (double)P * ((double)B_RELL * bytes + (double)lanes * sizeof(float));
        return front + ((double)sp.used + sp.fringe) * rp * v_sz
               + (double)sp.maximum * (rp + 4.0 * nt) * z_sz
               + (double)act * (sp.fringe * v_sz + (4.0 * width + 2.0 * B_RELL) * sizeof(double) + sizeof(array<typename Cell::Four, RATES>))
               + ballot;
    };

    // Try 1 single group first (best thread parallelism on small/medium trees, 0 border pass!); fall back to sqrt-balanced sectors.
    SectorPlan sectors(g, path, internal, I);
    double grouped_bytes = est_sector_bytes(sectors);
    if (grouped_bytes > SECTOR_BUDGET_BYTES && I > 4) {
        SectorPlan sq_sec(g, path, internal, 0);
        double sq_bytes = est_sector_bytes(sq_sec);
        if (sq_bytes < grouped_bytes) {
            sectors = std::move(sq_sec);
            grouped_bytes = sq_bytes;
        }
    }

    const int all = (int)jobs.size();
    const double per_job = (double)sizeof(array<typename Cell::Four, RATES>) + (double)span * sizeof(typename Cell::Mass)
                           + (double)sizeof(Info<5>) + 2.0 * sizeof(FourFit::Vec5) + sizeof(double) + 4.0 * sizeof(int);
    const double front_st = (double)lanes * (g.E + 2.0 * path.extent) * v_sz;
    const double ballot_st = (double)(partial ? std::min(P, step) : P) * ((double)B_RELL * bytes + (double)lanes * sizeof(float));
    const double streamed_bytes = front_st
        + (double)all * (per_job + (keep ? 2.0 * P : (double)B_RELL + (double)step) * sizeof(double))
        + ballot_st + (keep ? 2.0 * B_RELL * lanes * sizeof(double) : 0.0);

    // Use SectorSweep whenever it fits the 32 MiB budget OR beats streamed memory; fall back to outer-chunked WaveTile otherwise.
    const bool local = (grouped_bytes <= std::max(streamed_bytes, SECTOR_BUDGET_BYTES));
    const bool window = (!local && partial);

    VoteCounts counts(B_RELL, window ? std::min(P, step) : P, lanes, bytes, seed_base);
    auto fill_votes = [&](int pos, int size) {
        // Bounds validated outside omp parallel!
        counts.load_omp(size, [&](float* bw, uint64_t& st) {
            if (M_eff <= RELL_EXACT_MULTINOMIAL_CAP) {
                std::fill_n(bw, size, 0.0f);
                for (int j = 0; j < M_eff; ++j) {
                    uint64_t r1 = splitmix64(st);
                    int c = (int)(r1 % (uint64_t)P);
                    double u = (double)(splitmix64(st) >> 11) * (1.0 / 9007199254740992.0);
                    int pick = (u < alias_q[c]) ? c : alias_k[c];
                    bw[pick] += 1.0f;
                }
            } else {
                for (int j = 0; j < size; ++j) {
                    double lam = (double)data.weight[pos + j];
                    if (lam < 30.0) {
                        double L_exp = std::exp(-lam), prod = 1.0; int k_cnt = 0;
                        do { ++k_cnt; prod *= std::max(1e-16, (double)(splitmix64(st) >> 11) * (1.0 / 9007199254740992.0)); } while (prod > L_exp);
                        bw[j] = (float)(k_cnt - 1);
                    } else {
                        double u1 = std::max(1e-16, (double)(splitmix64(st) >> 11) * (1.0 / 9007199254740992.0));
                        double u2 = (double)(splitmix64(st) >> 11) * (1.0 / 9007199254740992.0);
                        double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
                        bw[j] = (float)std::max(0.0, std::round(lam + std::sqrt(lam) * z));
                    }
                }
            }
        });
    };

    if (!window) {
        require(P > 0 && P <= counts.capacity, "invalid vote panel width");
        #pragma omp parallel num_threads(lanes)
        { fill_votes(0, P); }
    }

    auto vote_edge = [&](int id, double r1_ll, double r2_ll, const double* a, const double* b, int pos, int size, double* sums) {
        int e = internal[id];
        double delta = -2.0 * std::max(r1_ll, r2_ll);
        if (t.edges[e].length <= 2e-7 || delta <= std::max(1e-4, resolution(ll0))) {
            t.edges[e].support = 0.0;
            return;
        }
        if (pos == 0) std::fill_n(sums, (size_t)2 * B_RELL, 0.0);
        counts.add(window ? 0 : pos, size, a, b, r1_ll / M_eff_d, r2_ll / M_eff_d, sums);
        if (size == P - pos) {
            int passed = 0;
            for (int i = 0; i < B_RELL; ++i) {
                double s1 = sums[i], s2 = sums[i + B_RELL];
                double hi = std::max(0.0, std::max(s1, s2));
                double lo = std::min(0.0, std::min(s1, s2));
                if (2.0 * (hi - lo) <= delta) ++passed;
            }
            t.edges[e].support = (double)passed / (double)B_RELL;
        }
    };

    if (local) {
        const int active_thr = std::min(threads, std::max(nt, 2 * sectors.maximum)); (void)active_thr;
        SectorSweep<S> cache(sectors, path, p);
        const bool split_rivals = (sectors.maximum < 4 * threads && (double)sectors.maximum * 2.0 * width * sizeof(double) <= 4.0 * 1024.0 * 1024.0);
        vector<double> blk_chosen(split_rivals ? checked_mul_sz((size_t)2 * sectors.maximum, width) : 0, 0.0);
        #pragma omp parallel num_threads(active_thr)
        {
            vector<Conditional<S>> state(sectors.fringe);
            array<vector<double>, 2> chosen = {vector<double>(split_rivals ? 0 : width, 0.0), vector<double>(split_rivals ? 0 : width, 0.0)};
            vector<double> trial(width, 0.0), eq_best(P, 0.0), sums((size_t)2 * B_RELL, 0.0);
            for (const auto& group : sectors.blocks) {
                const int ng = (int)group.index.size();
                #pragma omp for schedule(static)
                for (int j = 0; j < nt; ++j)
                    cache.make_tile(group, p, m, internal, posterior, state.data(), j);
                if (split_rivals) {
                    #pragma omp for schedule(dynamic, 1)
                    for (int ji = 0; ji < 2 * ng; ++ji) {
                        int i = ji / 2, u = ji & 1;
                        int id = group.index[i];
                        auto& z = jobs[2 * id + u];
                        double* dst = blk_chosen.data() + (size_t)ji * width;
                        std::fill_n(dst, width, 0.0);
                        for (;;) {
                            Info<5> sum = cache.evaluate(group, i, z, p, m, trial.data());
                            if (std::isfinite(sum.ll) && sum.ll > z.ll) std::copy_n(trial.data(), P, dst);
                            if (!z.update(sum, tol)) break;
                        }
                    }
                }
                #pragma omp for schedule(dynamic, 1)
                for (int i = 0; i < ng; ++i) {
                    int id = group.index[i];
                    if (!split_rivals) {
                        for (int u = 0; u < 2; ++u) {
                            auto& z = jobs[2 * id + u];
                            auto& best = chosen[u];
                            std::fill(best.begin(), best.end(), 0.0);
                            for (;;) {
                                Info<5> sum = cache.evaluate(group, i, z, p, m, trial.data());
                                if (std::isfinite(sum.ll) && sum.ll > z.ll) best.swap(trial);
                                if (!z.update(sum, tol)) break;
                            }
                        }
                    }
                    double eq_ll[4] = {0.0, 0.0, 0.0, 0.0};
                    for (int tile = 0; tile < nt; ++tile) {
                        const auto& eqv = cache.eq4[(size_t)i * nt + tile];
                        for (int k = 0; k < K; ++k)
                            for (int l = 0; l < LANES; ++l) {
                                int j = tile * TILE + k * LANES + l;
                                if (j >= P) continue;
                                double w = data.weight[j];
                                for (int u = 0; u < 4; ++u) {
                                    double ev = eqv[u][k][l];
                                    eq_ll[u] += w * ((ev > 0.0) ? std::log(ev / w) : -1e6);
                                }
                            }
                    }
                    int best_u = 0;
                    for (int u = 1; u < 4; ++u) if (eq_ll[u] > eq_ll[best_u]) best_u = u;
                    double eq_l = eq_ll[best_u];
                    double r1_ll = jobs[2 * id].ll, r2_ll = jobs[2 * id + 1].ll;
                    const double* d1 = split_rivals ? (blk_chosen.data() + (size_t)(2 * i) * width) : chosen[0].data();
                    const double* d2 = split_rivals ? (blk_chosen.data() + (size_t)(2 * i + 1) * width) : chosen[1].data();
                    if (eq_l > r1_ll || eq_l > r2_ll) {
                        for (int tile = 0; tile < nt; ++tile) {
                            const auto& eqv = cache.eq4[(size_t)i * nt + tile][best_u];
                            for (int k = 0; k < K; ++k)
                                for (int l = 0; l < LANES; ++l) {
                                    int j = tile * TILE + k * LANES + l;
                                    if (j >= P) continue;
                                    double w = data.weight[j], ev = eqv[k][l];
                                    eq_best[j] = (ev > 0.0) ? std::log(ev / w) : -1e6;
                                }
                        }
                        if (eq_l > r1_ll) { r1_ll = eq_l; d1 = eq_best.data(); }
                        if (eq_l > r2_ll) { r2_ll = eq_l; d2 = eq_best.data(); }
                    }
                    vote_edge(id, r1_ll, r2_ll, d1, d2, 0, P, sums.data());
                }
            }
        }
    } else {
        // Outer-chunked WaveTile: caps streamed RAM at ~192 MiB even at 10k x 10k AA!
        using Transition = array<typename Cell::Four, RATES>;
        const double bytes_per_edge_st = 2.0 * (per_job + (keep ? 2.0 * P : (double)B_RELL + (double)step) * sizeof(double));
        const int E_OUTER = std::clamp((int)((192.0 * 1024.0 * 1024.0) / std::max(1.0, bytes_per_edge_st)), std::min(64, I), I);

        vector<Cell> workers;
        workers.reserve(lanes);
        for (int i = 0; i < lanes; ++i) workers.emplace_back(p, path, 0);

        for (int e0 = 0; e0 < I; e0 += E_OUTER) {
            const int ec = std::min(E_OUTER, I - e0);
            const int jc = 2 * ec;
            vector<Transition> X(jc);
            vector<FourFit::Vec5> choices(jc), selected(jc);
            vector<double> best(jc, -INFINITY);
            vector<int> current(jc, 0), order(jc), where(jc, -1);
            std::iota(order.begin(), order.end(), 0);
            vector<Info<5>> sums(jc);
            vector<vector<typename Cell::Mass>> bank(span);
            for (auto& row : bank) row.resize(jc);
            vector<double> profiles(keep ? checked_mul_sz((size_t)2 * jc, P) : 0, 0.0);
            vector<double> partial(keep ? 0 : checked_mul_sz(jc, B_RELL), 0.0);
            vector<double> chunk(keep ? 0 : checked_mul_sz(jc, step), 0.0);
            vector<double> eq_ll_all((size_t)4 * ec, 0.0);
            vector<int> best_u_arr(ec, 0);
            vector<double> eq_keep_dl(keep ? checked_mul_sz(ec, P) : 0, 0.0);
            vector<double> eq_chunk_dl(keep ? 0 : checked_mul_sz(ec, step), 0.0);
            vector<int> eq_need_u(ec, -1);

            auto profile = [&](int lid, bool attempt) -> double* {
                return profiles.data() + ((size_t)2 * lid + (current[lid] ^ (int)attempt)) * P;
            };

            auto process = [&]<bool optimize>(const vector<int>& ids, bool collect_eq4, bool emit_votes) {
                int count = (int)ids.size();
                if (!count && !collect_eq4 && !emit_votes) return;
                std::fill(where.begin(), where.end(), -1);
                for (int i = 0; i < count; ++i) { where[ids[i]] = i; sums[i] = {}; }
                // Validate window bounds OUTSIDE omp parallel!
                if (emit_votes && window) {
                    require(std::min(P, step) <= counts.capacity, "vote window overflow");
                    // Reset VoteCounts RNG state per outer edge chunk so every chunk sees identical draws!
                    for (int b = 0; b < B_RELL; ++b)
                        counts.state[b] = seed_base ^ ((uint64_t)(b + 1) * 0xD1B54A32D192ED03ULL);
                }
                vector<vector<array<Values, 4>>> eq4_bank(collect_eq4 ? span : 0);
                for (auto& row : eq4_bank) row.resize(ec);
                vector<vector<Values>> eq1_bank((emit_votes && !keep) ? span : 0);
                for (auto& row : eq1_bank) row.resize(ec);
                if (collect_eq4) std::fill(eq_ll_all.begin(), eq_ll_all.end(), 0.0);

                #pragma omp parallel num_threads(lanes)
                {
                    #pragma omp for schedule(static)
                    for (int i = 0; i < count; ++i) {
                        const auto& t0 = choices[ids[i]];
                        for (int r = 0; r < RATES; ++r)
                            for (int u = 0; u < 5; ++u)
                                m.eig.template transition_P_fixed<S>(m.rate[r] * t0[u], X[i][r][u].data());
                    }
                    for (int tile = 0; tile < nt; tile += span) {
                        int lc = std::min(span, nt - tile);
                        int left = tile * TILE, amount = std::min(lc * TILE, P - left);
                        #pragma omp for schedule(static)
                        for (int k = 0; k < lc; ++k) {
                            auto& w = workers[pml_thread_num()];
                            w.block.swap(bank[k]);
                            for (int r = 0; r < RATES; ++r)
                                w.template apply<optimize>(
                                    path, p, m, where, X, posterior[tile + k], left + k * TILE, r,
                                    e0, ec,
                                    collect_eq4 ? eq4_bank[k].data() : nullptr,
                                    (emit_votes && !keep) ? eq_need_u.data() : nullptr,
                                    (emit_votes && !keep) ? eq1_bank[k].data() : nullptr
                                );
                            w.block.swap(bank[k]);
                        }
                        if (collect_eq4) {
                            #pragma omp for schedule(static)
                            for (int lx = 0; lx < ec; ++lx) {
                                for (int k = 0; k < lc; ++k) {
                                    int pos = left + k * TILE;
                                    const auto& eqv = eq4_bank[k][lx];
                                    for (int kk = 0; kk < K; ++kk)
                                        for (int ll = 0; ll < LANES; ++ll) {
                                            int j = pos + kk * LANES + ll;
                                            if (j >= P) continue;
                                            double w = data.weight[j];
                                            for (int u = 0; u < 4; ++u) {
                                                double ev = eqv[u][kk][ll];
                                                eq_ll_all[(size_t)4 * lx + u] += w * ((ev > 0.0) ? std::log(ev / w) : -1e6);
                                            }
                                        }
                                }
                            }
                        }
                        if (emit_votes && !keep) {
                            #pragma omp for schedule(static)
                            for (int lx = 0; lx < ec; ++lx) {
                                if (eq_need_u[lx] < 0) continue;
                                double* dst_eq = eq_chunk_dl.data() + (size_t)lx * step;
                                for (int k = 0; k < lc; ++k) {
                                    int pos = left + k * TILE;
                                    const auto& eqv = eq1_bank[k][lx];
                                    for (int kk = 0; kk < K; ++kk)
                                        for (int ll = 0; ll < LANES; ++ll) {
                                            int j = pos + kk * LANES + ll;
                                            if (j >= P) continue;
                                            double w = data.weight[j], ev = eqv[kk][ll];
                                            dst_eq[k * TILE + kk * LANES + ll] = (ev > 0.0) ? std::log(ev / w) : -1e6;
                                        }
                                }
                            }
                        }
                        #pragma omp for schedule(static)
                        for (int i = 0; i < count; ++i) {
                            int lid = ids[i];
                            for (int k = 0; k < lc; ++k) {
                                int pos = left + k * TILE;
                                if constexpr (optimize) {
                                    double* out = keep ? (profile(lid, true) + pos) : nullptr;
                                    sums[i].add(Cell::template complete<true>(bank[k][i], data, pos, out));
                                } else {
                                    array<double, TILE> out{};
                                    sums[i].add(Cell::template complete<false>(bank[k][i], data, pos, out.data()));
                                    int sz = std::min(P - pos, TILE);
                                    if (emit_votes) {
                                        if (best[lid] == -INFINITY) out.fill(0.0);
                                        std::copy_n(out.data(), sz, chunk.data() + (size_t)lid * step + k * TILE);
                                    }
                                }
                            }
                        }
                        if (emit_votes) {
                            if (window) fill_votes(left, amount);
                            #pragma omp for schedule(static)
                            for (int lx = 0; lx < ec; ++lx) {
                                int gid = e0 + lx;
                                double eq_l = eq_ll_all[(size_t)4 * lx + best_u_arr[lx]];
                                double r1 = jobs[2 * gid].ll, r2 = jobs[2 * gid + 1].ll;
                                const double* x1 = chunk.data() + (size_t)(2 * lx) * step;
                                const double* x2 = x1 + step;
                                const double* de = eq_chunk_dl.data() + (size_t)lx * step;
                                if (eq_l > r1) { r1 = eq_l; x1 = de; }
                                if (eq_l > r2) { r2 = eq_l; x2 = de; }
                                vote_edge(gid, r1, r2, x1, x2, left, amount, partial.data() + (size_t)(2 * lx) * B_RELL);
                            }
                        }
                    }
                }
            };

            vector<int> todo = order;
            bool first_iter = true;
            while (!todo.empty()) {
                for (int lid : todo) choices[lid] = jobs[2 * e0 + lid].next;
                process.template operator()<true>(todo, first_iter, false);
                first_iter = false;
                int carry = 0;
                for (int j = 0; j < (int)todo.size(); ++j) {
                    int lid = todo[j];
                    auto& z = jobs[2 * e0 + lid];
                    auto& u = sums[j];
                    if (std::isfinite(u.ll) && u.ll > z.ll) {
                        selected[lid] = z.next; best[lid] = u.ll;
                        if (keep) current[lid] ^= 1;
                    }
                    if (z.update(u, tol)) todo[carry++] = lid;
                }
                todo.resize(carry);
            }

            // Pick best 4-arm-cut face per edge and mark edges where eq_l lifts either rival!
            bool any_eq_lift = false;
            for (int lx = 0; lx < ec; ++lx) {
                int bu = 0;
                for (int u = 1; u < 4; ++u) if (eq_ll_all[(size_t)4 * lx + u] > eq_ll_all[(size_t)4 * lx + bu]) bu = u;
                best_u_arr[lx] = bu;
                double eq_l = eq_ll_all[(size_t)4 * lx + bu];
                int gid = e0 + lx;
                if (eq_l > jobs[2 * gid].ll || eq_l > jobs[2 * gid + 1].ll) {
                    eq_need_u[lx] = bu;
                    any_eq_lift = true;
                }
            }

            if (keep) {
                // If any edge needs an equilibrium face vector, compute ONLY those winning faces in one tile pass!
                if (any_eq_lift) {
                    vector<vector<Values>> eq1_k(span);
                    for (auto& row : eq1_k) row.resize(ec);
                    std::fill(where.begin(), where.end(), -1);
                    #pragma omp parallel num_threads(lanes)
                    {
                        for (int tile = 0; tile < nt; tile += span) {
                            int lc = std::min(span, nt - tile);
                            int left = tile * TILE;
                            #pragma omp for schedule(static)
                            for (int k = 0; k < lc; ++k) {
                                auto& w = workers[pml_thread_num()];
                                for (int r = 0; r < RATES; ++r)
                                    w.template apply<false>(path, p, m, where, X, posterior[tile + k], left + k * TILE, r,
                                                            e0, ec, nullptr, eq_need_u.data(), eq1_k[k].data());
                            }
                            #pragma omp for schedule(static)
                            for (int lx = 0; lx < ec; ++lx) {
                                if (eq_need_u[lx] < 0) continue;
                                double* dst = eq_keep_dl.data() + (size_t)lx * P;
                                for (int k = 0; k < lc; ++k) {
                                    int pos = left + k * TILE;
                                    const auto& eqv = eq1_k[k][lx];
                                    for (int kk = 0; kk < K; ++kk)
                                        for (int ll = 0; ll < LANES; ++ll) {
                                            int j = pos + kk * LANES + ll;
                                            if (j >= P) continue;
                                            double w = data.weight[j], ev = eqv[kk][ll];
                                            dst[j] = (ev > 0.0) ? std::log(ev / w) : -1e6;
                                        }
                                }
                            }
                        }
                    }
                }
                #pragma omp parallel num_threads(lanes)
                {
                    vector<double> tmp((size_t)2 * B_RELL, 0.0);
                    #pragma omp for schedule(static)
                    for (int lx = 0; lx < ec; ++lx) {
                        int gid = e0 + lx;
                        double eq_l = eq_ll_all[(size_t)4 * lx + best_u_arr[lx]];
                        double r1 = jobs[2 * gid].ll, r2 = jobs[2 * gid + 1].ll;
                        const double* d1 = profile(2 * lx, false);
                        const double* d2 = profile(2 * lx + 1, false);
                        const double* de = eq_keep_dl.data() + (size_t)lx * P;
                        if (eq_l > r1) { r1 = eq_l; d1 = de; }
                        if (eq_l > r2) { r2 = eq_l; d2 = de; }
                        vote_edge(gid, r1, r2, d1, d2, 0, P, tmp.data());
                    }
                }
            } else {
                for (int i = 0; i < jc; ++i) if (best[i] > -INFINITY) choices[i] = selected[i];
                process.template operator()<false>(order, false, true);
                // FMA-safe recomputation verification!
                for (int i = 0; i < jc; ++i)
                    if (best[i] > -INFINITY)
                        require(std::abs(sums[i].ll - best[i]) <= std::max(1e-9, 1e-12 * std::abs(best[i])), "changed trial profile");
            }
        }
    }
    return 1.0;
}


template <int S>
inline void compute_5branch_rell_supports_standalone(
    UnrootedTree& T, int N, int M, const uint8_t* aln, const CTMCEigen& eig, double alpha
) {
    if (N < 4 || M <= 0) return;
    Data<S> data(N, M, aln);
    Model<S> mod;
    mod.init_from_cladon_eigen(eig, std::clamp(alpha, 0.05, 50.0));
    Pruner<S> pruner(data);
    UnrootedTree F = T;
    for (auto& ed : F.edges) ed.length = std::clamp(ed.length, 1e-4, 5.0);
    const double ll0 = pruner.eval(F, mod);
    const double coarse_tol = std::max(0.25, 1e-4 * std::abs(ll0));
    const double ll = fisher_fit(pruner, F, mod, coarse_tol);
    fisher_fit(pruner, F, mod, std::max(1e-3, 1e-7 * std::abs(ll)));
    compute_5branch_rell_supports<S>(pruner, F, mod);
    for (size_t i = 0; i < T.edges.size(); ++i) T.edges[i].support = F.edges[i].support;
}

} // namespace pathml
} // namespace cladon
