/*
 * Extended gather experiments (KERNEL=intrinsic, ISA=avx512 or sve), driven by
 * main.c's --fma/--loads/--order/--distinct/--chain options. Without one of
 * these options main.c runs its default N/mask sweep and nothing here is used.
 *
 * All experiments run on an L1-resident data array of E elements (--elems,
 * default 2048) with full (unmasked) gathers and a fixed slot unroll of
 * EXT_SU gathers per loop iteration. One "slot" is one gather (one VL-wide
 * index vector); one pass is P = E / VL slots. Every kernel is timed with the
 * unhalted-core-cycle counter (cycles.c); the reported value is the minimum
 * over EXT_TRIALS trials of cycles per pass, divided by P for cycles per gather.
 *
 * Index pattern ("blocks"): slot b, lane l uses element
 *     e(b, l) = (j * s) % E + (j * s) / E,   j = b * VL + l,  s = --stride
 * a permutation of 0..E-1 (E % s == 0) that puts the lanes of one gather s
 * elements apart (s = 16 SP / 8 DP: one cache line per lane; s = 1: the VL
 * lanes are contiguous) and makes all P blocks of one pass disjoint.
 *
 *   --fma N    G    : idx load + gather + add (the gather-alone reference)
 *              F    : N FMAs per slot only (FMA-alone reference)
 *              GF_i : G + N FMAs on separate accumulators (independent)
 *              GF_d : G + N FMAs acc_k = fma(gathered, c, acc_k) (dependent)
 *              The FMAs rotate over EXT_NCH accumulators across the 16 slots of
 *              one iteration, so the chain latency per slot (4*N/EXT_NCH)
 *              stays below the FMA throughput cost.
 *   --loads N  G, L (N vector loads per slot from a separate 4 KiB L1 buffer
 *              into a dead register, inline asm), GL = G + the N loads.
 *   --order a  RMW gathers from A and scatters (gathered + 1) to B (separate
 *              array); same indices, all blocks of a pass disjoint.
 *   --order b  RMW on A only; all blocks of a pass disjoint (consecutive slots
 *              never touch the same elements).
 *   --order c  RMW on A only; slot i reuses the block of slot i - d (--dist d),
 *              i.e. the gather of slot i reads what the scatter of slot i - d
 *              wrote.
 *              Reported with G (gather+add alone) and S (scatter alone) on the
 *              same indices and the same target array.
 *   --distinct K  gather only; slot b reads cache line b % (E/LW) (LW elements
 *              per 64 B line), lane l reads element l % K of that line
 *              (--shuffle: a random lane-to-element assignment over K values).
 *   --chain    latency chain: the gathered data are the next slot's indices.
 *              int: vpgatherdd (SP) / vpgatherqq (DP) on x86, ld1w/ld1d gather
 *              (integer) on SVE; fp: the FP gather (vgatherdps/vgatherqpd,
 *              ld1w/ld1d) with the result reinterpreted as indices.
 */
#if defined(KERNEL_INTRINSIC) && (defined(ISA_avx512) || defined(ISA_sve))

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

#if defined(ISA_avx512)
#include <immintrin.h>
#else
#include <arm_sve.h>
#endif

extern "C" {
#include <cycles.h>
#include <allocate.h>
}

#if defined(DATA_TYPE_SP)
typedef float real_t;
typedef int32_t ireal_t;   // integer of the same width (chain data)
#else
typedef double real_t;
typedef int64_t ireal_t;
#endif

#define EXT_SU 16          // slots (gathers) per loop iteration
#define EXT_TRIALS 7
#if defined(ISA_avx512)
#define EXT_NCH 12         // FMA accumulators: 2 FMA ports x 4 cy latency = 8 needed
#else
#define EXT_NCH 24         // Neoverse V2: 4 FP pipes x 4 cy latency = 16 needed
#endif
#define EXT_LOADBUF 4096   // bytes, --loads buffer

#define AI __attribute__((always_inline)) inline

// ---------------------------------------------------------------------------
// ISA/type traits
// ---------------------------------------------------------------------------
#if defined(ISA_avx512)
#if defined(DATA_TYPE_SP)
struct VT {
    typedef __m512 V; typedef __m512i I; typedef __m512i C;   // C: chain index vector
    typedef int P;   // dummy predicate
    static AI P ptrue() { return 0; }
    static AI int vl() { return 16; }
    static AI I ld_idx(P, const int* p) { return _mm512_loadu_si512((const void*)p); }
    static AI V gather(P, const real_t* b, I i) { return _mm512_i32gather_ps(i, b, 4); }
    static AI void scatter(P, real_t* b, I i, V v) { _mm512_i32scatter_ps(b, i, v, 4); }
    static AI V fma(P, V acc, V a, V b) { return _mm512_fmadd_ps(a, b, acc); }
    static AI V add(P, V a, V b) { return _mm512_add_ps(a, b); }
    static AI V set1(real_t x) { return _mm512_set1_ps(x); }
    static AI real_t hsum(P, V a) { return _mm512_reduce_add_ps(a); }
    static AI C ld_chain(P, const ireal_t* p) { return _mm512_loadu_si512((const void*)p); }
    static AI C chain_int(P, const ireal_t* b, C i) { return _mm512_i32gather_epi32(i, b, 4); }
    static AI C chain_fp(P, const real_t* b, C i) { return _mm512_castps_si512(_mm512_i32gather_ps(i, b, 4)); }
    static AI ireal_t chain_lane0(C c) { return _mm_cvtsi128_si32(_mm512_castsi512_si128(c)); }
    static const char* fname() { return "vgatherdps zmm / vscatterdps zmm"; }
    static const char* cname_int() { return "vpgatherdd zmm"; }
    static const char* cname_fp() { return "vgatherdps zmm"; }
};
#else
struct VT {
    typedef __m512d V; typedef __m256i I; typedef __m512i C;
    typedef int P;
    static AI P ptrue() { return 0; }
    static AI int vl() { return 8; }
    static AI I ld_idx(P, const int* p) { return _mm256_loadu_si256((const __m256i*)p); }
    static AI V gather(P, const real_t* b, I i) { return _mm512_i32gather_pd(i, b, 8); }
    static AI void scatter(P, real_t* b, I i, V v) { _mm512_i32scatter_pd(b, i, v, 8); }
    static AI V fma(P, V acc, V a, V b) { return _mm512_fmadd_pd(a, b, acc); }
    static AI V add(P, V a, V b) { return _mm512_add_pd(a, b); }
    static AI V set1(real_t x) { return _mm512_set1_pd(x); }
    static AI real_t hsum(P, V a) { return _mm512_reduce_add_pd(a); }
    static AI C ld_chain(P, const ireal_t* p) { return _mm512_loadu_si512((const void*)p); }
    static AI C chain_int(P, const ireal_t* b, C i) { return _mm512_i64gather_epi64(i, b, 8); }
    static AI C chain_fp(P, const real_t* b, C i) { return _mm512_castpd_si512(_mm512_i64gather_pd(i, b, 8)); }
    static AI ireal_t chain_lane0(C c) { return _mm_cvtsi128_si64(_mm512_castsi512_si128(c)); }
    static const char* fname() { return "vgatherdpd zmm / vscatterdpd zmm"; }
    static const char* cname_int() { return "vpgatherqq zmm"; }
    static const char* cname_fp() { return "vgatherqpd zmm"; }
};
#endif
#define LOAD_ASM(p, off) __asm__ volatile("vmovups %c1(%0), %%zmm31" :: "r"(p), "i"(off) : "xmm31")
#define LOAD_STEP 64
#else // ISA_sve
#if defined(DATA_TYPE_SP)
struct VT {
    typedef svfloat32_t V; typedef svint32_t I; typedef svint32_t C;
    typedef svbool_t P;
    static AI P ptrue() { return svptrue_b32(); }
    static AI int vl() { return (int) svcntw(); }
    static AI I ld_idx(P p, const int* q) { return svld1_s32(p, q); }
    static AI V gather(P p, const real_t* b, I i) { return svld1_gather_s32index_f32(p, b, i); }
    static AI void scatter(P p, real_t* b, I i, V v) { svst1_scatter_s32index_f32(p, b, i, v); }
    static AI V fma(P p, V acc, V a, V b) { return svmla_f32_x(p, acc, a, b); }
    static AI V add(P p, V a, V b) { return svadd_f32_x(p, a, b); }
    static AI V set1(real_t x) { return svdup_n_f32(x); }
    static AI real_t hsum(P p, V a) { return svaddv_f32(p, a); }
    static AI C ld_chain(P p, const ireal_t* q) { return svld1_s32(p, q); }
    static AI C chain_int(P p, const ireal_t* b, C i) { return svld1_gather_s32index_s32(p, b, i); }
    static AI C chain_fp(P p, const real_t* b, C i) { return svreinterpret_s32_f32(svld1_gather_s32index_f32(p, b, i)); }
    static AI ireal_t chain_lane0(C c) { return svlasta_s32(svpfalse_b(), c); }
    static const char* fname() { return "ld1w gather z.s / st1w scatter z.s"; }
    static const char* cname_int() { return "ld1w gather z.s (int)"; }
    static const char* cname_fp() { return "ld1w gather z.s (fp)"; }
};
#else
struct VT {
    typedef svfloat64_t V; typedef svint64_t I; typedef svint64_t C;
    typedef svbool_t P;
    static AI P ptrue() { return svptrue_b64(); }
    static AI int vl() { return (int) svcntd(); }
    static AI I ld_idx(P p, const int* q) { return svld1sw_s64(p, q); }
    static AI V gather(P p, const real_t* b, I i) { return svld1_gather_s64index_f64(p, b, i); }
    static AI void scatter(P p, real_t* b, I i, V v) { svst1_scatter_s64index_f64(p, b, i, v); }
    static AI V fma(P p, V acc, V a, V b) { return svmla_f64_x(p, acc, a, b); }
    static AI V add(P p, V a, V b) { return svadd_f64_x(p, a, b); }
    static AI V set1(real_t x) { return svdup_n_f64(x); }
    static AI real_t hsum(P p, V a) { return svaddv_f64(p, a); }
    static AI C ld_chain(P p, const ireal_t* q) { return svld1_s64(p, q); }
    static AI C chain_int(P p, const ireal_t* b, C i) { return svld1_gather_s64index_s64(p, b, i); }
    static AI C chain_fp(P p, const real_t* b, C i) { return svreinterpret_s64_f64(svld1_gather_s64index_f64(p, b, i)); }
    static AI ireal_t chain_lane0(C c) { return svlasta_s64(svpfalse_b(), c); }
    static const char* fname() { return "ld1d gather z.d / st1d scatter z.d"; }
    static const char* cname_int() { return "ld1d gather z.d (int)"; }
    static const char* cname_fp() { return "ld1d gather z.d (fp)"; }
};
#endif
// SVE LDR (vector, unpredicated), imm in units of the vector length.
#define LOAD_ASM(p, off) __asm__ volatile("ldr z31, [%0, #%c1, mul vl]" :: "r"(p), "i"(off) : "v31")
#define LOAD_STEP 1
#endif

typedef VT::V V;
typedef VT::I I;
typedef VT::C C;
typedef VT::P P;

// compile-time loop
template <class F, int... Is>
static AI void sfor_impl(F&& f, std::integer_sequence<int, Is...>) {
    (f(std::integral_constant<int, Is>{}), ...);
}
template <int N, class F>
static AI void sfor(F&& f) { sfor_impl(f, std::make_integer_sequence<int, N>{}); }

// Named accumulator bank (SVE vectors are sizeless and cannot live in arrays).
#define ACC_DECL(k) V a##k = VT::set1((real_t)(1.0 + 0.001 * k));
#define ACC_CASE(k) else if constexpr (K == k) { a##k = VT::fma(pg, a##k, x, y); }
#define ACC_SUM(k) s = VT::add(pg, s, a##k);
#define ACC_LIST(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) \
                    X(12) X(13) X(14) X(15) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23)

static volatile real_t g_sink;

// G / F / GF kernels: GATHER: idx load + gather + add per slot; NF FMAs per
// slot (DEP: multiplicand is the gathered vector); NL dead loads per slot.
template <bool GATHER, int NF, bool DEP, int NL>
__attribute__((noinline)) static void k_gfl(const real_t* A, const int* idx, int P_, const real_t* W) {
    const P pg = VT::ptrue();
    const int vl = VT::vl();
    ACC_LIST(ACC_DECL)
    V ag = VT::set1(0);
    const V c1 = VT::set1((real_t)0.999), c2 = VT::set1((real_t)1e-3);
    for (int b = 0; b < P_; b += EXT_SU) {
        const int* ib = idx + (size_t)b * vl;
        sfor<EXT_SU>([&](auto uc) __attribute__((always_inline)) {
            constexpr int u = decltype(uc)::value;
            V g = c1;
            if constexpr (GATHER) {
                const I vi = VT::ld_idx(pg, ib + u * vl);
                g = VT::gather(pg, A, vi);
                ag = VT::add(pg, ag, g);
            }
            if constexpr (NL > 0) {
                sfor<NL>([&](auto jc) __attribute__((always_inline)) {
                    constexpr int j = decltype(jc)::value;
                    LOAD_ASM(W, (((u * NL + j) % 64) * LOAD_STEP));
                });
            }
            sfor<NF>([&](auto jc) __attribute__((always_inline)) {
                constexpr int K = (u * NF + decltype(jc)::value) % EXT_NCH;
                const V x = (DEP && GATHER) ? g : c1;
                const V y = c2;
                if constexpr (false) {}
                ACC_LIST(ACC_CASE)
            });
        });
    }
    V s = ag;
    ACC_LIST(ACC_SUM)
    g_sink = VT::hsum(pg, s);
}

// Scatter-alone (RMW=false) and gather + add + scatter (RMW=true).
template <bool RMW>
__attribute__((noinline)) static void k_sc(const real_t* A, real_t* B, const int* idx, int P_) {
    const P pg = VT::ptrue();
    const int vl = VT::vl();
    const V one = VT::set1((real_t)1.0);
    for (int b = 0; b < P_; b += EXT_SU) {
        const int* ib = idx + (size_t)b * vl;
        sfor<EXT_SU>([&](auto uc) __attribute__((always_inline)) {
            constexpr int u = decltype(uc)::value;
            const I vi = VT::ld_idx(pg, ib + u * vl);
            if constexpr (RMW) {
                const V v = VT::add(pg, VT::gather(pg, A, vi), one);
                VT::scatter(pg, B, vi, v);
            } else {
                VT::scatter(pg, B, vi, one);
            }
        });
    }
}

// Latency chain: the gathered data are the next gather's indices.
template <bool FP>
__attribute__((noinline)) static void k_chain(const ireal_t* D, int P_) {
    const P pg = VT::ptrue();
    C c = VT::ld_chain(pg, D + P_ * VT::vl());  // start vector e(0, l), stored after the data
    for (int b = 0; b < P_; b += EXT_SU) {
        sfor<EXT_SU>([&](auto) __attribute__((always_inline)) {
            if constexpr (FP) c = VT::chain_fp(pg, (const real_t*)D, c);
            else c = VT::chain_int(pg, D, c);
        });
    }
    g_sink = (real_t) VT::chain_lane0(c);
}

// ---------------------------------------------------------------------------
// Runtime dispatch over the supported N values
// ---------------------------------------------------------------------------
typedef void (*kfn_t)(const real_t*, const int*, int, const real_t*);

#define NLIST(X) X(0) X(1) X(2) X(3) X(4) X(6) X(8) X(12) X(16) X(24) X(32)
template <bool GATHER, bool DEP>
static kfn_t pick_fma(int n) {
    switch (n) {
#define CASE_F(n_) case n_: return &k_gfl<GATHER, n_, DEP, 0>;
        NLIST(CASE_F)
#undef CASE_F
    }
    return nullptr;
}
template <bool GATHER>
static kfn_t pick_load(int n) {
    switch (n) {
#define CASE_L(n_) case n_: return &k_gfl<GATHER, 0, false, n_>;
        NLIST(CASE_L)
#undef CASE_L
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------
template <class F>
static double measure(F&& f) {
    for (int w = 0; w < 50; ++w) f();
    // calibrate the repetition count to ~20 ms per trial (cycles at ~2-4 GHz)
    long long rep = 100;
    cycles_start();
    for (long long r = 0; r < rep; ++r) f();
    long long c = cycles_stop();
    if (c > 0) {
        rep = (long long)(rep * 5e7 / (double)c);
        if (rep < 10) rep = 10;
    } else {
        rep = 20000;
    }
    double best = 1e300;
    for (int t = 0; t < EXT_TRIALS; ++t) {
        cycles_start();
        for (long long r = 0; r < rep; ++r) f();
        c = cycles_stop();
        if (c < 0) return 0.0 / 0.0;
        const double cpp = (double)c / (double)rep;
        if (cpp < best) best = cpp;
    }
    return best;
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------
#include "gather_ext.h"

static int elem_block(long b, int l, int vl, int E, int s) {
    const long j = b * vl + l;
    return (int)((j * s) % E + (j * s) / E);
}

extern "C" int gather_ext_run(const ext_opts_t* o) {
    const int vl = VT::vl();
    const int E = o->elems;
    const int s = o->stride;
    const int LW = 64 / (int)sizeof(real_t);
    if (E % (vl * EXT_SU) != 0 || E % s != 0 || s < 1) {
        fprintf(stderr, "Error: --elems (%d) must be a multiple of VL*%d (%d) and of --stride (%d)\n",
                E, EXT_SU, vl * EXT_SU, s);
        return EXIT_FAILURE;
    }
    const int P_ = E / vl;   // slots per pass
    if (!cycles_init()) {
        fprintf(stderr, "Error: perf_event_open failed (perf_event_paranoid?); the ext modes need the cycle counter\n");
        return EXIT_FAILURE;
    }

    // A and B in one allocation; B starts E + pad elements after A, with a
    // byte offset of 2 KiB + 64 B modulo 4 KiB so that A[e] and B[e] do not
    // 4K-alias.
    const int pad = (2048 + 64) / (int)sizeof(real_t);
    real_t* buf = (real_t*) allocate(64, (size_t)(2 * E + pad + 2 * vl) * sizeof(real_t));
    real_t* A = buf;
    real_t* B = buf + E + pad;
    real_t* W = (real_t*) allocate(64, EXT_LOADBUF + 64 * 64);
    int* idx = (int*) allocate(64, (size_t)E * sizeof(int));
    for (int i = 0; i < 2 * E + pad + 2 * vl; ++i) buf[i] = (real_t)1.0;
    for (int i = 0; i < (EXT_LOADBUF + 64 * 64) / (int)sizeof(real_t); ++i) W[i] = (real_t)1.0;

    auto fill_blocks = [&](int period) {
        for (int b = 0; b < P_; ++b)
            for (int l = 0; l < vl; ++l)
                idx[(size_t)b * vl + l] = elem_block(period > 0 ? b % period : b, l, vl, E, s);
    };

    printf("ISA,Kernel,DataType,Vector Width (elems),Elems,Stride (elems),Slots/pass,Unroll(slots),FMA chains,Instr\n");
    printf("%s,%s,%s,%d,%d,%d,%d,%d,%d,%s\n\n",
#if defined(ISA_avx512)
           "avx512",
#else
           "sve",
#endif
           "intrinsic-ext",
#if defined(DATA_TYPE_SP)
           "SP",
#else
           "DP",
#endif
           vl, E, s, P_, EXT_SU, EXT_NCH, VT::fname());

    int rc = EXIT_SUCCESS;
    if (o->fma >= 0) {
        kfn_t g = pick_fma<true, false>(0), f = pick_fma<false, false>(o->fma),
              gi = pick_fma<true, false>(o->fma), gd = pick_fma<true, true>(o->fma);
        if (!f) { fprintf(stderr, "Error: --fma must be one of 0 1 2 3 4 6 8 12 16 24 32\n"); return EXIT_FAILURE; }
        fill_blocks(0);
        const double G = measure([&] { g(A, idx, P_, W); }) / P_;
        const double F = measure([&] { f(A, idx, P_, W); }) / P_;
        const double GI = measure([&] { gi(A, idx, P_, W); }) / P_;
        const double GD = measure([&] { gd(A, idx, P_, W); }) / P_;
        const double mn = G < F ? G : F;
        printf("%10s,%6s,%12s,%12s,%12s,%12s,%12s,%12s,%12s\n", "Test", "N", "G(cy/g)", "F(cy/g)",
               "GF_ind", "GF_dep", "hid_ind", "hid_dep", "cy/pass_ind");
        printf("%10s,%6d,%12.4f,%12.4f,%12.4f,%12.4f,%12.4f,%12.4f,%12.2f\n", "fma", o->fma, G, F, GI, GD,
               mn > 0 ? (G + F - GI) / mn : 0.0 / 0.0, mn > 0 ? (G + F - GD) / mn : 0.0 / 0.0, GI * P_);
    } else if (o->loads >= 0) {
        kfn_t g = pick_load<true>(0), l = pick_load<false>(o->loads), gl = pick_load<true>(o->loads);
        if (!l) { fprintf(stderr, "Error: --loads must be one of 0 1 2 3 4 6 8 12 16 24 32\n"); return EXIT_FAILURE; }
        fill_blocks(0);
        const double G = measure([&] { g(A, idx, P_, W); }) / P_;
        const double L = measure([&] { l(A, idx, P_, W); }) / P_;
        const double GL = measure([&] { gl(A, idx, P_, W); }) / P_;
        const double mn = G < L ? G : L;
        printf("%10s,%6s,%12s,%12s,%12s,%12s,%12s\n", "Test", "N", "G(cy/g)", "L(cy/g)", "GL", "hid", "cy/pass");
        printf("%10s,%6d,%12.4f,%12.4f,%12.4f,%12.4f,%12.2f\n", "loads", o->loads, G, L, GL,
               mn > 0 ? (G + L - GL) / mn : 0.0 / 0.0, GL * P_);
    } else if (o->order) {
        const char ord = o->order;
        const int d = (ord == 'c') ? o->dist : 0;
        if (ord == 'c' && (d < 1 || d > P_)) {
            fprintf(stderr, "Error: --order c needs --dist between 1 and %d\n", P_);
            return EXIT_FAILURE;
        }
        fill_blocks(d);
        real_t* T = (ord == 'a') ? B : A;   // scatter target
        kfn_t g = pick_fma<true, false>(0);
        const double G = measure([&] { g(A, idx, P_, W); }) / P_;
        const double S = measure([&] { k_sc<false>(A, T, idx, P_); }) / P_;
        const double R = measure([&] { k_sc<true>(A, T, idx, P_); }) / P_;
        printf("%10s,%6s,%6s,%12s,%12s,%12s,%12s,%12s\n", "Test", "Order", "Dist", "G(cy/g)", "S(cy/g)",
               "RMW(cy/g)", "G+S", "RMW/(G+S)");
        printf("%10s,%6c,%6d,%12.4f,%12.4f,%12.4f,%12.4f,%12.4f\n", "order", ord, d, G, S, R, G + S, R / (G + S));
    } else if (o->distinct > 0) {
        const int K = o->distinct;
        if (K > vl || K > LW) {
            fprintf(stderr, "Error: --distinct must be between 1 and %d\n", vl < LW ? vl : LW);
            return EXIT_FAILURE;
        }
        srand(12345);
        const int nlines = E / LW;
        int pick[64];
        for (int b = 0; b < P_; ++b) {
            for (int l = 0; l < vl; ++l) pick[l] = l % K;
            if (o->shuffle) {
                for (int l = vl - 1; l > 0; --l) { int r = rand() % (l + 1); std::swap(pick[l], pick[r]); }
            }
            for (int l = 0; l < vl; ++l) idx[(size_t)b * vl + l] = (b % nlines) * LW + pick[l];
        }
        kfn_t g = pick_fma<true, false>(0);
        const double G = measure([&] { g(A, idx, P_, W); }) / P_;
        printf("%10s,%6s,%8s,%12s,%12s\n", "Test", "K", "Shuffle", "G(cy/g)", "cy/pass");
        printf("%10s,%6d,%8d,%12.4f,%12.2f\n", "distinct", K, o->shuffle, G, G * P_);
    } else if (o->chain) {
        // D: E integers (same width as real_t), D[e(b, l)] = e(b + 1, l), then the start vector e(0, l).
        ireal_t* D = (ireal_t*) allocate(64, (size_t)(E + vl) * sizeof(ireal_t));
        for (int b = 0; b < P_; ++b)
            for (int l = 0; l < vl; ++l)
                D[elem_block(b, l, vl, E, s)] = elem_block((b + 1) % P_, l, vl, E, s);
        for (int l = 0; l < vl; ++l) D[E + l] = elem_block(0, l, vl, E, s);
        const double CI = measure([&] { k_chain<false>(D, P_); }) / P_;
        // FP view: the same bits read through the FP gather
        const double CF = measure([&] { k_chain<true>(D, P_); }) / P_;
        printf("%10s,%24s,%12s,%24s,%12s\n", "Test", "Instr(int)", "lat(cy)", "Instr(fp)", "lat(cy)");
        printf("%10s,%24s,%12.4f,%24s,%12.4f\n", "chain", VT::cname_int(), CI, VT::cname_fp(), CF);
        free(D);
    } else {
        rc = EXIT_FAILURE;
    }
    free(buf); free(W); free(idx);
    return rc;
}

#else // not intrinsic or avx2: no ext modes
#include <cstdio>
#include <cstdlib>
#include "gather_ext.h"
extern "C" int gather_ext_run(const ext_opts_t*) {
    fprintf(stderr, "Error: --fma/--loads/--order/--distinct/--chain need KERNEL=intrinsic and ISA=avx512 or sve\n");
    return EXIT_FAILURE;
}
#endif
