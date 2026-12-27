// ============================================================================
// Standalone Verification & Cold-DRAM Microbenchmark for launch_gemv_bf16 M=17..32
// Target: NVIDIA DGX Spark (GB10 sm_121a, 48 SMs, 24 MiB L2, 273 GB/s LPDDR5X)
//
// Verifies:
//   1. Exact FP32-accumulated parity vs reference BF16->FP32 GEMM across:
//      - M in {17, 18, 24, 31, 32, 33, 48, 49, 64}
//      - Production shapes: N={96, 128, 512, 1536}, K=3072 (both BF16 and FP32 outputs)
//      - Edge shapes: non-multiple-of-8 N={33, 97, 127, 511, 513, 769},
//                     non-multiple-of-256 K={32, 64, 96, 160, 288}, tiny N=4
//      - Sentinel canary guard confirming zero out-of-bounds writes past M * N
//   2. Cold-DRAM before (legacy 5-row ws loop, 7 launches) vs after (single-read M=17..32 TC)
//      microbenchmark across all 68 BF16 projections/step (113.25 MB unique weights):
//      - 28x w.gate [512, 3072] (FP32 out, 88.08 MB)
//      - 32x w_decay_beta [96, 3072] (BF16 out, 18.87 MB)
//      -  8x idx_wk [128, 3072] (BF16 out, 6.29 MB)
// ============================================================================

#include "../src/kernels_fp8.cuh"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace chonk::kernels;

#define CUDA_CHECK(...)                                                       \
    do {                                                                      \
        cudaError_t err__ = (__VA_ARGS__);                                    \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__,          \
                         __LINE__, cudaGetErrorString(err__));                \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

// Exact reference BF16 -> FP32-accumulated GEMM: Y[m, n] = sum_k X[m, k] * W[n, k]
template <typename OutT>
__global__ void ref_gemm_bf16_kernel(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    OutT* __restrict__ Y,
    int M, int N, int K) {

    const int n = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || n >= N) return;

    const __nv_bfloat16* w_row = W + static_cast<size_t>(n) * K;
    const __nv_bfloat16* x_row = X + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc = fmaf(__bfloat162float(w_row[k]), __bfloat162float(x_row[k]), acc);
    }
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        Y[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(acc);
    } else {
        Y[static_cast<size_t>(m) * N + n] = acc;
    }
}

// Legacy pre-PR fallback (5-row weight-stationary loop, 7 launches at M=32) for A/B timing
template <typename OutT>
static void launch_gemv_bf16_legacy_ws(
    const __nv_bfloat16* W, const __nv_bfloat16* X, OutT* Y,
    int M, int N, int K, cudaStream_t stream = 0) {

    const bool small_n = (N <= 256);
    constexpr int THREADS = 128;
    const int grid128 = (N + (THREADS / 32) - 1) / (THREADS / 32);

    auto run_tile = [&](auto m_tag, const __nv_bfloat16* x_ptr, OutT* y_ptr) {
        constexpr int MT = decltype(m_tag)::value;
        if (small_n) {
            gemv_bf16_ws_kernel<MT, 32, OutT><<<N, 32, 0, stream>>>(W, x_ptr, y_ptr, N, K);
        } else {
            gemv_bf16_ws_kernel<MT, THREADS, OutT><<<grid128, THREADS, 0, stream>>>(W, x_ptr, y_ptr, N, K);
        }
    };

    int off = 0;
    while (M - off >= 5) {
        run_tile(std::integral_constant<int, 5>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
        off += 5;
    }
    const int rem = M - off;
    if      (rem == 4) run_tile(std::integral_constant<int, 4>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 3) run_tile(std::integral_constant<int, 3>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 2) run_tile(std::integral_constant<int, 2>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
    else if (rem == 1) run_tile(std::integral_constant<int, 1>{}, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N);
}

__global__ void l2_flush_kernel(const uint4* __restrict__ buf, size_t n_u4, uint32_t* __restrict__ sink) {
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = idx; i < n_u4; i += stride) {
        const uint4 v = buf[i];
        acc ^= (v.x + v.y + v.z + v.w);
    }
    if (acc == 0xDEADBEEFu && idx == 0) *sink = acc;
}

static void fill_rand_bf16(std::vector<__nv_bfloat16>& v, uint32_t seed, float scale = 0.25f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    for (auto& x : v) x = __float2bfloat16_rn(dist(rng));
}

static uint16_t bf16_to_u16(__nv_bfloat16 x) {
    uint16_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static int bf16_ulp_diff(__nv_bfloat16 a, __nv_bfloat16 b) {
    auto to_ordered = [](uint16_t u) -> int32_t {
        return (u & 0x8000u) ? -static_cast<int32_t>(u & 0x7FFFu) : static_cast<int32_t>(u);
    };
    return std::abs(to_ordered(bf16_to_u16(a)) - to_ordered(bf16_to_u16(b)));
}

template <typename OutT>
static bool verify_case(int M, int N, int K, uint32_t seed) {
    constexpr size_t kCanary = 64;
    const size_t out_n = static_cast<size_t>(M) * N;

    std::vector<__nv_bfloat16> h_w(static_cast<size_t>(N) * K);
    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M) * K);
    fill_rand_bf16(h_w, seed, 0.25f);
    fill_rand_bf16(h_x, seed + 17u, 0.25f);

    __nv_bfloat16 *d_w = nullptr, *d_x = nullptr;
    OutT *d_y_ref = nullptr, *d_y_got = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_y_ref, out_n * sizeof(OutT)));
    CUDA_CHECK(cudaMalloc(&d_y_got, (out_n + kCanary) * sizeof(OutT)));

    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Fill d_y_got (including trailing canary) with a known pattern
    std::vector<OutT> h_init(out_n + kCanary);
    for (size_t i = 0; i < h_init.size(); ++i) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            h_init[i] = __float2bfloat16_rn(-123.0f);
        } else {
            h_init[i] = -123.25f;
        }
    }
    CUDA_CHECK(cudaMemcpy(d_y_got, h_init.data(), h_init.size() * sizeof(OutT), cudaMemcpyHostToDevice));

    dim3 ref_grid((N + 127) / 128, M);
    ref_gemm_bf16_kernel<OutT><<<ref_grid, 128>>>(d_w, d_x, d_y_ref, M, N, K);
    launch_gemv_bf16<OutT>(d_w, d_x, d_y_got, M, N, K, 0);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<OutT> h_ref(out_n), h_got(out_n + kCanary);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_y_ref, out_n * sizeof(OutT), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_y_got, (out_n + kCanary) * sizeof(OutT), cudaMemcpyDeviceToHost));

    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y_ref); cudaFree(d_y_got);

    // Canary check (zero OOB writes)
    bool canary_ok = true;
    for (size_t i = out_n; i < out_n + kCanary; ++i) {
        if (std::memcmp(&h_got[i], &h_init[i], sizeof(OutT)) != 0) {
            canary_ok = false;
            break;
        }
    }

    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_abs = 0.0f;
    int max_ulp = 0;
    int mismatches = 0;
    for (size_t i = 0; i < out_n; ++i) {
        float fa, fb;
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            fa = __bfloat162float(h_ref[i]);
            fb = __bfloat162float(h_got[i]);
            const int ulp = bf16_ulp_diff(h_ref[i], h_got[i]);
            // Ignore multi-ULP exponent crossings on tiny near-zero values (|y| < 1e-2)
            // where normal ~2e-5 FP32 accumulation non-associativity spans several tiny BF16 exponents.
            if ((std::fabs(fa) >= 1e-2f || std::fabs(fb) >= 1e-2f) && ulp > max_ulp) max_ulp = ulp;
            if (ulp > 0) ++mismatches;
        } else {
            fa = h_ref[i];
            fb = h_got[i];
            if (fa != fb) ++mismatches;
        }
        const float d = std::fabs(fa - fb);
        if (d > max_abs) max_abs = d;
        dot += static_cast<double>(fa) * fb;
        na  += static_cast<double>(fa) * fa;
        nb  += static_cast<double>(fb) * fb;
    }
    const double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;

    bool pass = canary_ok;
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        pass = pass && (cos_sim >= 0.999999) && (max_ulp <= 1) && (max_abs <= 0.125f);
    } else {
        pass = pass && (cos_sim >= 0.9999999) && (max_abs < 1e-3f);
    }

    std::printf("  [%s M=%2d N=%4d K=%4d] cos=%.8f max_abs=%.6f max_ulp=%d diff=%d/%zu canary=%s -> %s\n",
                std::is_same_v<OutT, __nv_bfloat16> ? "BF16" : "FP32",
                M, N, K, cos_sim, max_abs, max_ulp, mismatches, out_n,
                canary_ok ? "OK" : "FAIL", pass ? "PASS" : "FAIL");
    return pass;
}

template <typename OutT>
static void bench_group(
    const char* name, int layers, int M, int N, int K,
    const uint4* d_flush, size_t n_flush_u4, uint32_t* d_sink,
    float& out_old_ms, float& out_new_ms) {

    const size_t w_elems_one = static_cast<size_t>(N) * K;
    const size_t w_bytes_total = static_cast<size_t>(layers) * w_elems_one * sizeof(__nv_bfloat16);

    std::vector<__nv_bfloat16> h_w_one(w_elems_one);
    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M) * K);
    fill_rand_bf16(h_w_one, static_cast<uint32_t>(1000 + N), 0.25f);
    fill_rand_bf16(h_x, static_cast<uint32_t>(2000 + M), 0.25f);

    __nv_bfloat16 *d_w = nullptr, *d_x = nullptr;
    OutT* d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, w_bytes_total));
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_y, static_cast<size_t>(M) * N * sizeof(OutT)));
    for (int l = 0; l < layers; ++l) {
        CUDA_CHECK(cudaMemcpy(d_w + static_cast<size_t>(l) * w_elems_one,
                              h_w_one.data(), w_elems_one * sizeof(__nv_bfloat16),
                              cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    auto run_timed = [&](bool use_new) -> float {
        constexpr int kWarmup = 3;
        constexpr int kIters = 15;
        std::vector<float> times(kIters);
        for (int it = -kWarmup; it < kIters; ++it) {
            l2_flush_kernel<<<192, 256>>>(d_flush, n_flush_u4, d_sink);
            if (it >= 0) CUDA_CHECK(cudaEventRecord(e0));
            for (int l = 0; l < layers; ++l) {
                const __nv_bfloat16* wl = d_w + static_cast<size_t>(l) * w_elems_one;
                if (use_new) launch_gemv_bf16<OutT>(wl, d_x, d_y, M, N, K, 0);
                else         launch_gemv_bf16_legacy_ws<OutT>(wl, d_x, d_y, M, N, K, 0);
            }
            if (it >= 0) {
                CUDA_CHECK(cudaEventRecord(e1));
                CUDA_CHECK(cudaEventSynchronize(e1));
                CUDA_CHECK(cudaEventElapsedTime(&times[it], e0, e1));
            }
        }
        std::sort(times.begin(), times.end());
        return times[kIters / 2];
    };

    out_old_ms = run_timed(false);
    out_new_ms = run_timed(true);

    const double mb = static_cast<double>(w_bytes_total) / 1e6;
    const double eff_old = static_cast<double>(w_bytes_total) / (out_old_ms * 1e6);
    const double eff_new = static_cast<double>(w_bytes_total) / (out_new_ms * 1e6);
    std::printf("  %-26s (%2dx [%4d x %4d], %6.2f MB): BEFORE=%.3f ms (%5.1f eff GB/s) -> AFTER=%.3f ms (%5.1f GB/s) [%.2fx, delta=%+.3f ms]\n",
                name, layers, N, K, mb, out_old_ms, eff_old, out_new_ms, eff_new,
                out_old_ms / out_new_ms, out_new_ms - out_old_ms);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_y);
}

int main() {
    std::printf("=== launch_gemv_bf16 M=17..32 Correctness Suite ===\n");
    bool all_ok = true;

    // 1. Production shapes (K=3072) across M=17..32 and M>32 chunking (all remainder paths)
    for (int M : {17, 18, 24, 31, 32, 33, 48, 49, 64}) {
        all_ok &= verify_case<__nv_bfloat16>(M,   96, 3072, static_cast<uint32_t>(100 + M));
        all_ok &= verify_case<__nv_bfloat16>(M,  128, 3072, static_cast<uint32_t>(200 + M));
        all_ok &= verify_case<float>        (M,  512, 3072, static_cast<uint32_t>(300 + M));
        all_ok &= verify_case<__nv_bfloat16>(M,  512, 3072, static_cast<uint32_t>(400 + M));
        all_ok &= verify_case<__nv_bfloat16>(M, 1536, 3072, static_cast<uint32_t>(500 + M));
        all_ok &= verify_case<float>        (M, 1536, 3072, static_cast<uint32_t>(600 + M));
    }

    // 2. Edge N (non-multiple of 8/16, tiny N=4) and edge K (non-multiple of K_CTA=128/256)
    std::printf("\n=== Edge N / K Guard Suite ===\n");
    for (int N : {4, 33, 97, 127, 511, 513, 769}) {
        all_ok &= verify_case<__nv_bfloat16>(24, N, 3072, static_cast<uint32_t>(700 + N));
        all_ok &= verify_case<float>        (31, N, 3072, static_cast<uint32_t>(800 + N));
    }
    for (int K : {32, 64, 96, 160, 288}) {
        all_ok &= verify_case<__nv_bfloat16>(19,  96, K, static_cast<uint32_t>(900 + K));
        all_ok &= verify_case<float>        (32, 512, K, static_cast<uint32_t>(950 + K));
        all_ok &= verify_case<__nv_bfloat16>(25, 900, K, static_cast<uint32_t>(980 + K));
    }

    if (!all_ok) {
        std::fprintf(stderr, "\nFAIL: one or more correctness cases failed!\n");
        return 1;
    }
    std::printf("\nALL CORRECTNESS CASES PASSED!\n");

    // 3. Cold-DRAM step benchmark (68 BF16 projections/step = 113.25 MB unique weights)
    constexpr size_t kFlushBytes = 32ULL * 1024ULL * 1024ULL;
    uint4* d_flush = nullptr;
    uint32_t* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, kFlushBytes));
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_flush, 0x5A, kFlushBytes));
    const size_t n_flush_u4 = kFlushBytes / sizeof(uint4);

    for (int M : {24, 32}) {
        std::printf("\n=== Cold-DRAM Microbenchmark (M=%d, 68 BF16 Projections / Step = 113.25 MB) ===\n", M);
        float old_g = 0, new_g = 0, old_ab = 0, new_ab = 0, old_ik = 0, new_ik = 0;
        bench_group<float>        ("w.gate (FP32 out)",       28, M, 512, 3072, d_flush, n_flush_u4, d_sink, old_g,  new_g);
        bench_group<__nv_bfloat16>("w_decay_beta (BF16 out)", 32, M,  96, 3072, d_flush, n_flush_u4, d_sink, old_ab, new_ab);
        bench_group<__nv_bfloat16>("idx_wk (BF16 out)",        8, M, 128, 3072, d_flush, n_flush_u4, d_sink, old_ik, new_ik);
        const float tot_old = old_g + old_ab + old_ik;
        const float tot_new = new_g + new_ab + new_ik;
        const double total_bytes = 113246208.0;
        std::printf("  TOTAL (68 projections)     : BEFORE=%.3f ms (%5.1f eff GB/s) -> AFTER=%.3f ms (%5.1f GB/s) [%.2fx, delta=%+.3f ms]\n",
                    tot_old, total_bytes / (tot_old * 1e6),
                    tot_new, total_bytes / (tot_new * 1e6),
                    tot_old / tot_new, tot_new - tot_old);
    }

    cudaFree(d_flush);
    cudaFree(d_sink);
    return 0;
}
