// tests/test_router_bias_fix.cu — Standalone CUDA regression test for:
//   1. MoE Router Split-K=3 PTX weak-memory global RAW fence
//      (`moe_router_topk10_and_dedup_v10_kernel` and
//       `moe_router_topk10_and_adaptive_dedup_v10_list_kernel`, GATE_SK=3).
//   2. Cross-sequence Think-Guard logit bias alignment across 16-row LM-head
//      chunks when `off % V_per != 0` (notably `M > 16 && V_per == 3`,
//      `B = 6..16`).
//
// Build & verify on GB10 (sm_121a):
//   make test_router_bias_fix && ./build/test_router_bias_fix
//   compute-sanitizer --tool racecheck ./build/test_router_bias_fix

#include "kernels_misc.cuh"
#include "kernels_moe_v10_fast.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace chonk::kernels;

#define CUDA_CHECK(call)                                                                                \
    do {                                                                                                \
        cudaError_t _e = (call);                                                                        \
        if (_e != cudaSuccess) {                                                                        \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                               \
        }                                                                                               \
    } while (0)

static float pseudo_rand(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return (static_cast<float>((state >> 8) & 0xFFFFu) / 32768.0f) - 1.0f;
}

static void cpu_router_topk10_ref(
    const std::vector<float>& sk0,
    const std::vector<float>& sk1,
    const std::vector<float>& sk2,
    const std::vector<float>& biases,
    int M,
    int N_gate,
    float routed_scale,
    bool sort_topk_desc,
    std::vector<int32_t>& out_ids,
    std::vector<float>& out_w) {

    out_ids.assign(static_cast<size_t>(M) * 10, -1);
    out_w.assign(static_cast<size_t>(M) * 10, 0.0f);

    for (int m = 0; m < M; ++m) {
        std::vector<int> idx(static_cast<size_t>(N_gate));
        std::vector<float> sig(static_cast<size_t>(N_gate));
        std::vector<float> key(static_cast<size_t>(N_gate));
        for (int e = 0; e < N_gate; ++e) {
            const size_t off = static_cast<size_t>(m) * N_gate + static_cast<size_t>(e);
            const float r = sk0[off] + sk1[off] + sk2[off];
            const float s = 1.0f / (1.0f + std::exp(-r));
            idx[e] = e;
            sig[e] = s;
            key[e] = s + biases[e];
        }
        std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(), [&](int a, int b) {
            if (key[a] != key[b]) return key[a] > key[b];
            return a < b;
        });

        int32_t ids[10];
        float ws[10];
        float denom = 0.0f;
        for (int k = 0; k < 10; ++k) {
            ids[k] = idx[k];
            ws[k] = sig[idx[k]];
            denom += ws[k];
        }
        if (sort_topk_desc) {
            for (int i = 1; i < 10; ++i) {
                const int32_t ki = ids[i];
                const float kv = ws[i];
                int j = i - 1;
                while (j >= 0 && ws[j] < kv) {
                    ids[j + 1] = ids[j];
                    ws[j + 1] = ws[j];
                    --j;
                }
                ids[j + 1] = ki;
                ws[j + 1] = kv;
            }
        }
        const float scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
        for (int k = 0; k < 10; ++k) {
            out_ids[static_cast<size_t>(m) * 10 + k] = ids[k];
            out_w[static_cast<size_t>(m) * 10 + k] = ws[k] * scale;
        }
    }
}

static bool test_moe_router_gate_sk3_fence() {
    std::printf("[Test 1] MoE Router GATE_SK=3 global RAW fence & exactness...\n");
    constexpr int N_gate = 512;
    constexpr int kMaxM = 16;
    constexpr int kMaxU = kMaxM * 10;
    constexpr float routed_scale = 3.16f;

    float* d_y_gate = nullptr;
    float* d_bias = nullptr;
    int32_t* d_topk_ids = nullptr;
    float* d_topk_w = nullptr;
    int32_t* d_num_unique = nullptr;
    int32_t* d_u_exp = nullptr;
    uint8_t* d_u_mask = nullptr;
    int32_t* d_u_cnt = nullptr;
    int32_t* d_u_toks = nullptr;
    int32_t* d_u_slots = nullptr;
    float* d_u_rws = nullptr;

    CUDA_CHECK(cudaMalloc(&d_y_gate, static_cast<size_t>(kMaxM) * N_gate * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias, static_cast<size_t>(N_gate) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_topk_ids, static_cast<size_t>(kMaxM) * 10 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_w, static_cast<size_t>(kMaxM) * 10 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_num_unique, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp, static_cast<size_t>(kMaxU) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_mask, static_cast<size_t>(kMaxU) * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_u_cnt, static_cast<size_t>(kMaxU) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_toks, static_cast<size_t>(kMaxU) * kMaxM * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slots, static_cast<size_t>(kMaxU) * kMaxM * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rws, static_cast<size_t>(kMaxU) * kMaxM * sizeof(float)));

    uint32_t rng = 0x13572468u;
    std::vector<float> h_bias(N_gate);
    for (int e = 0; e < N_gate; ++e) h_bias[e] = pseudo_rand(rng) * 0.25f;
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice));

    bool all_ok = true;
    const int test_ms[] = {4, 8, 12, 16};
    for (int m_idx = 0; m_idx < 4; ++m_idx) {
        const int M = test_ms[m_idx];
        std::vector<float> h_sk0(static_cast<size_t>(M) * N_gate);
        std::vector<float> h_sk1(static_cast<size_t>(M) * N_gate);
        std::vector<float> h_sk2(static_cast<size_t>(M) * N_gate);
        // Make sk1 + sk2 strongly oppose sk0 on non-zero lanes so any stale read of lg_row fails loudly.
        for (int m = 0; m < M; ++m) {
            for (int e = 0; e < N_gate; ++e) {
                const size_t off = static_cast<size_t>(m) * N_gate + static_cast<size_t>(e);
                const float base = pseudo_rand(rng) * 2.0f;
                h_sk0[off] = ((e & 31) != 0) ? -3.0f : base;
                h_sk1[off] = ((e & 31) != 0) ? (2.0f + 0.5f * base) : pseudo_rand(rng) * 0.5f;
                h_sk2[off] = ((e & 31) != 0) ? (2.5f + 0.5f * base) : pseudo_rand(rng) * 0.5f;
            }
        }

        std::vector<int32_t> ref_ids_unsorted, ref_ids_sorted;
        std::vector<float> ref_w_unsorted, ref_w_sorted;
        cpu_router_topk10_ref(h_sk0, h_sk1, h_sk2, h_bias, M, N_gate, routed_scale, false, ref_ids_unsorted, ref_w_unsorted);
        cpu_router_topk10_ref(h_sk0, h_sk1, h_sk2, h_bias, M, N_gate, routed_scale, true, ref_ids_sorted, ref_w_sorted);

        CUDA_CHECK(cudaMemcpyToSymbol(
            moe_v10_fast::g_v10f_gate_sk1, h_sk1.data(), h_sk1.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpyToSymbol(
            moe_v10_fast::g_v10f_gate_sk2, h_sk2.data(), h_sk2.size() * sizeof(float)));

        auto verify_outputs = [&](const char* label, bool sorted) {
            std::vector<int32_t> got_ids(static_cast<size_t>(M) * 10);
            std::vector<float> got_w(static_cast<size_t>(M) * 10);
            CUDA_CHECK(cudaMemcpy(got_ids.data(), d_topk_ids, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_w.data(), d_topk_w, got_w.size() * sizeof(float), cudaMemcpyDeviceToHost));

            const auto& exp_ids = sorted ? ref_ids_sorted : ref_ids_unsorted;
            const auto& exp_w = sorted ? ref_w_sorted : ref_w_unsorted;
            int id_mismatches = 0;
            float max_w_err = 0.0f;
            for (size_t i = 0; i < got_ids.size(); ++i) {
                if (got_ids[i] != exp_ids[i]) ++id_mismatches;
                max_w_err = std::fmax(max_w_err, std::fabs(got_w[i] - exp_w[i]));
            }
            const bool ok = (id_mismatches == 0 && max_w_err <= 1e-5f);
            if (!ok) {
                std::fprintf(stderr, "  FAIL %s (M=%d): id_mismatches=%d max_w_err=%.6g\n",
                             label, M, id_mismatches, max_w_err);
                all_ok = false;
            }
        };

        for (int iter = 0; iter < 4; ++iter) {
            // (a) Mask-dedup path (M <= 8)
            if (M <= 8) {
                for (int s = 0; s < 2; ++s) {
                    const bool sorted = (s == 1);
                    CUDA_CHECK(cudaMemcpy(d_y_gate, h_sk0.data(), h_sk0.size() * sizeof(float), cudaMemcpyHostToDevice));
                    CUDA_CHECK((launch_moe_router_topk10_and_dedup_v10_mask<8, 3>(
                        d_y_gate, d_bias, d_topk_ids, d_topk_w,
                        d_num_unique, d_u_exp, d_u_mask, d_u_slots, d_u_rws,
                        M, N_gate, routed_scale, sorted, false, nullptr)));
                    CUDA_CHECK(cudaDeviceSynchronize());
                    verify_outputs(sorted ? "mask_sorted" : "mask_unsorted", sorted);
                }
            }

            // (b) List-dedup path (M = 4..16)
            for (int s = 0; s < 2; ++s) {
                const bool sorted = (s == 1);
                CUDA_CHECK(cudaMemcpy(d_y_gate, h_sk0.data(), h_sk0.size() * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_CHECK((launch_moe_router_topk10_and_dedup_v10_list<3>(
                    d_y_gate, d_bias, d_topk_ids, d_topk_w,
                    d_num_unique, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
                    M, kMaxM, N_gate, routed_scale, sorted, false, nullptr)));
                CUDA_CHECK(cudaDeviceSynchronize());
                verify_outputs(sorted ? "list_sorted" : "list_unsorted", sorted);
            }

            // (c) Adaptive batch-union list-dedup path (M = 4..16, always descending sorted)
            CUDA_CHECK(cudaMemcpy(d_y_gate, h_sk0.data(), h_sk0.size() * sizeof(float), cudaMemcpyHostToDevice));
            moe_v10_fast::moe_router_topk10_and_adaptive_dedup_v10_list_kernel<3><<<1, 256>>>(
                d_y_gate, d_bias, d_topk_ids, d_topk_w,
                d_num_unique, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
                kMaxM, routed_scale, N_gate, M,
                10, 0.0f, 0.0f, 0.0f, 0u);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            verify_outputs("adaptive_list", true);
        }
    }

    CUDA_CHECK(cudaFree(d_y_gate));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_topk_ids));
    CUDA_CHECK(cudaFree(d_topk_w));
    CUDA_CHECK(cudaFree(d_num_unique));
    CUDA_CHECK(cudaFree(d_u_exp));
    CUDA_CHECK(cudaFree(d_u_mask));
    CUDA_CHECK(cudaFree(d_u_cnt));
    CUDA_CHECK(cudaFree(d_u_toks));
    CUDA_CHECK(cudaFree(d_u_slots));
    CUDA_CHECK(cudaFree(d_u_rws));

    std::printf("  [Test 1] %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok;
}

static bool test_chunked_think_guard_bias_alignment() {
    std::printf("[Test 2] Chunked Think-Guard logit bias alignment (V_per=1..4, B=6..16)...\n");
    constexpr int V = 2048;
    constexpr int D = 3072;
    constexpr int K = 64;
    constexpr int kMaxB = 16;
    constexpr int kMaxM = kMaxB * 4;

    uint8_t* d_W = nullptr;
    uint8_t* d_S = nullptr;
    __nv_bfloat16* d_h = nullptr;
    int32_t* d_cands = nullptr;
    int32_t* d_btok = nullptr;
    float* d_bval = nullptr;
    uint64_t* d_best = nullptr;

    CUDA_CHECK(cudaMalloc(&d_W, static_cast<size_t>(V) * D));
    CUDA_CHECK(cudaMalloc(&d_S, static_cast<size_t>(V) * (D / 32)));
    CUDA_CHECK(cudaMalloc(&d_h, static_cast<size_t>(kMaxM) * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_cands, static_cast<size_t>(kMaxM) * K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_btok, static_cast<size_t>(kMaxB) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bval, static_cast<size_t>(kMaxB) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_best, static_cast<size_t>(kMaxM) * sizeof(uint64_t)));

    uint32_t rng = 0xCAFEBABEu;
    std::vector<uint8_t> h_W(static_cast<size_t>(V) * D);
    for (size_t i = 0; i < h_W.size(); ++i) {
        rng = rng * 1664525u + 1013904223u;
        h_W[i] = static_cast<uint8_t>((rng >> 16) & 0x3Fu);
    }
    std::vector<uint8_t> h_S(static_cast<size_t>(V) * (D / 32), 124u);
    std::vector<__nv_bfloat16> h_h(static_cast<size_t>(kMaxM) * D);
    for (size_t i = 0; i < h_h.size(); ++i) {
        h_h[i] = __float2bfloat16_rn(pseudo_rand(rng) * 0.5f);
    }

    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S, h_S.data(), h_S.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_h, h_h.data(), h_h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    bool all_ok = true;
    const int vpers[] = {1, 2, 3, 4};
    const int bs[] = {6, 7, 8, 11, 12, 16};

    for (int vi = 0; vi < 4; ++vi) {
        const int V_per = vpers[vi];
        for (int bi = 0; bi < 6; ++bi) {
            const int B = bs[bi];
            const int M = B * V_per;

            // Initial candidates strictly in [0, V - 64), never colliding with bias tokens [V - B .. V - 1].
            std::vector<int32_t> h_cands_init(static_cast<size_t>(M) * K);
            for (int row = 0; row < M; ++row) {
                for (int k = 0; k < K; ++k) {
                    h_cands_init[static_cast<size_t>(row) * K + k] = (row * 17 + k * 7) % (V - 64);
                }
            }

            auto run_chunked = [&](const std::vector<int32_t>& bt, const std::vector<float>& bv,
                                   std::vector<int32_t>& out_toks, std::vector<int32_t>& out_cands) {
                CUDA_CHECK(cudaMemcpy(d_cands, h_cands_init.data(), h_cands_init.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_btok, bt.data(), static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_bval, bv.data(), static_cast<size_t>(B) * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemset(d_best, 0, static_cast<size_t>(M) * sizeof(uint64_t)));

                for (int off = 0; off < M; off += 16) {
                    const int chunk = std::min(16, M - off);
                    launch_ensure_bias_tok_in_cands_k64(
                        d_cands + static_cast<size_t>(off) * K, d_btok,
                        chunk, V, K, V_per, nullptr, off);
                    launch_rescore_candidates_fp8_batch_v9(
                        d_W, d_S, d_h + static_cast<size_t>(off) * D,
                        d_cands + static_cast<size_t>(off) * K,
                        d_best + off, d_btok, d_bval,
                        chunk, V, K, V_per, nullptr, nullptr, off);
                }
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<uint64_t> h_best(static_cast<size_t>(M));
                CUDA_CHECK(cudaMemcpy(h_best.data(), d_best, static_cast<size_t>(M) * sizeof(uint64_t), cudaMemcpyDeviceToHost));
                out_cands.resize(h_cands_init.size());
                CUDA_CHECK(cudaMemcpy(out_cands.data(), d_cands, out_cands.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                out_toks.resize(static_cast<size_t>(M));
                for (int row = 0; row < M; ++row) {
                    out_toks[row] = V - 1 - static_cast<int32_t>(h_best[row] & 0xFFFFFFFFULL);
                }
            };

            // Baseline: all bias disabled
            std::vector<int32_t> bt_off(static_cast<size_t>(B), -1);
            std::vector<float> bv_off(static_cast<size_t>(B), 0.0f);
            std::vector<int32_t> toks_off, cands_off;
            run_chunked(bt_off, bv_off, toks_off, cands_off);

            // Mode A: odd sequences get unique bias token V-1-b (+1000.0f); even sequences unbiased (-1)
            std::vector<int32_t> bt_alt(static_cast<size_t>(B), -1);
            std::vector<float> bv_alt(static_cast<size_t>(B), 0.0f);
            for (int b = 0; b < B; ++b) {
                if (b & 1) {
                    bt_alt[b] = V - 1 - b;
                    bv_alt[b] = 1000.0f;
                }
            }
            std::vector<int32_t> toks_alt, cands_alt;
            run_chunked(bt_alt, bv_alt, toks_alt, cands_alt);

            for (int row = 0; row < M; ++row) {
                const int b = row / V_per;
                const int32_t exp_cand_last = (b & 1) ? (V - 1 - b) : h_cands_init[static_cast<size_t>(row) * K + (K - 1)];
                const int32_t exp_tok = (b & 1) ? (V - 1 - b) : toks_off[row];
                if (cands_alt[static_cast<size_t>(row) * K + (K - 1)] != exp_cand_last || toks_alt[row] != exp_tok) {
                    std::fprintf(stderr,
                                 "  FAIL Mode A (V_per=%d B=%d row=%d seq=%d): cand[K-1]=%d (exp %d), best=%d (exp %d)\n",
                                 V_per, B, row, b,
                                 cands_alt[static_cast<size_t>(row) * K + (K - 1)], exp_cand_last,
                                 toks_alt[row], exp_tok);
                    all_ok = false;
                }
            }

            // Mode B: EVERY sequence gets a distinct unique bias token V-1-b (+1000.0f)
            std::vector<int32_t> bt_all(static_cast<size_t>(B));
            std::vector<float> bv_all(static_cast<size_t>(B), 1000.0f);
            for (int b = 0; b < B; ++b) bt_all[b] = V - 1 - b;
            std::vector<int32_t> toks_all, cands_all;
            run_chunked(bt_all, bv_all, toks_all, cands_all);

            for (int row = 0; row < M; ++row) {
                const int b = row / V_per;
                const int32_t exp_tok = V - 1 - b;
                if (cands_all[static_cast<size_t>(row) * K + (K - 1)] != exp_tok || toks_all[row] != exp_tok) {
                    std::fprintf(stderr,
                                 "  FAIL Mode B (V_per=%d B=%d row=%d seq=%d): cand[K-1]=%d best=%d (exp %d)\n",
                                 V_per, B, row, b,
                                 cands_all[static_cast<size_t>(row) * K + (K - 1)], toks_all[row], exp_tok);
                    all_ok = false;
                }
            }
        }
    }

    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_S));
    CUDA_CHECK(cudaFree(d_h));
    CUDA_CHECK(cudaFree(d_cands));
    CUDA_CHECK(cudaFree(d_btok));
    CUDA_CHECK(cudaFree(d_bval));
    CUDA_CHECK(cudaFree(d_best));

    std::printf("  [Test 2] %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok;
}

int main() {
    const bool ok1 = test_moe_router_gate_sk3_fence();
    const bool ok2 = test_chunked_think_guard_bias_alignment();
    if (!ok1 || !ok2) {
        std::fprintf(stderr, "test_router_bias_fix: FAILED\n");
        return 1;
    }
    std::printf("test_router_bias_fix: ALL PASS\n");
    return 0;
}
