#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif
#include <vector>

#include "combat_net.hpp"
#include "unified_obs_v2.hpp"

namespace sts2 {

// Exact PyTorch nn.RMSNorm(D, eps=1e-6) over M contiguous rows of length D.
static inline void rmsnorm_batch(
    const float* X, int32_t M, int32_t D,
    const float* W, float* Y, float eps = 1e-6f) noexcept
{
    const float inv_d = 1.0f / static_cast<float>(D);
    for (int32_t m = 0; m < M; ++m) {
        const float* x = X + static_cast<size_t>(m) * D;
        float* y = Y + static_cast<size_t>(m) * D;
        float sum_sq = 0.0f;
#if defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
        int32_t j = 0;
        for (; j + 7 < D; j += 8) {
            __m256 v = _mm256_loadu_ps(x + j);
            acc = _mm256_fmadd_ps(v, v, acc);
        }
        sum_sq = hsum256(acc);
        for (; j < D; ++j) sum_sq += x[j] * x[j];
        const float inv_rms = 1.0f / std::sqrt(sum_sq * inv_d + eps);
        const __m256 vinv = _mm256_set1_ps(inv_rms);
        j = 0;
        for (; j + 7 < D; j += 8) {
            __m256 v = _mm256_loadu_ps(x + j);
            __m256 w = _mm256_loadu_ps(W + j);
            _mm256_storeu_ps(y + j, _mm256_mul_ps(_mm256_mul_ps(v, vinv), w));
        }
        for (; j < D; ++j) y[j] = x[j] * inv_rms * W[j];
#else
        for (int32_t j = 0; j < D; ++j) sum_sq += x[j] * x[j];
        const float inv_rms = 1.0f / std::sqrt(sum_sq * inv_d + eps);
        for (int32_t j = 0; j < D; ++j) y[j] = x[j] * inv_rms * W[j];
#endif
    }
}

static inline float exact_silu_scalar(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

static inline void silu_inplace(float* X, int32_t N) noexcept {
#if defined(__AVX2__)
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone = _mm256_set1_ps(1.0f);
    int32_t i = 0;
    for (; i + 7 < N; i += 8) {
        __m256 x = _mm256_loadu_ps(X + i);
        __m256 e = fast_exp_avx2(_mm256_sub_ps(vzero, x));
        __m256 y = _mm256_div_ps(x, _mm256_add_ps(vone, e));
        _mm256_storeu_ps(X + i, y);
    }
    for (; i < N; ++i) X[i] = exact_silu_scalar(X[i]);
#else
    for (int32_t i = 0; i < N; ++i) X[i] = exact_silu_scalar(X[i]);
#endif
}

// SwiGLU activation: gate_up [M, 2 * d_ff] -> out [M, d_ff] = silu(gate) * up
static inline void swiglu_batch(
    const float* gate_up, int32_t M, int32_t d_ff, float* out) noexcept
{
#if defined(__AVX2__)
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone = _mm256_set1_ps(1.0f);
    for (int32_t m = 0; m < M; ++m) {
        const float* g = gate_up + static_cast<size_t>(m) * (2 * d_ff);
        const float* u = g + d_ff;
        float* o = out + static_cast<size_t>(m) * d_ff;
        int32_t j = 0;
        for (; j + 7 < d_ff; j += 8) {
            __m256 vg = _mm256_loadu_ps(g + j);
            __m256 vu = _mm256_loadu_ps(u + j);
            __m256 e = fast_exp_avx2(_mm256_sub_ps(vzero, vg));
            __m256 sg = _mm256_div_ps(vg, _mm256_add_ps(vone, e));
            _mm256_storeu_ps(o + j, _mm256_mul_ps(sg, vu));
        }
        for (; j < d_ff; ++j) o[j] = exact_silu_scalar(g[j]) * u[j];
    }
#else
    for (int32_t m = 0; m < M; ++m) {
        const float* g = gate_up + static_cast<size_t>(m) * (2 * d_ff);
        const float* u = g + d_ff;
        float* o = out + static_cast<size_t>(m) * d_ff;
        for (int32_t j = 0; j < d_ff; ++j) o[j] = exact_silu_scalar(g[j]) * u[j];
    }
#endif
}

struct E2Ev2Block {
    std::vector<float> norm1_w;
    std::vector<float> norm2_w;

    // Exact FP32 path (used when !use_int8)
    PackedLinearF32 qkv_f32;
    PackedLinearF32 proj_f32;
    PackedLinearF32 gate_up_f32;
    PackedLinearF32 down_f32;

    // Optional Hybrid INT8 AVX-VNNI/AVX2 path (used when use_int8)
    PackedLinearI8 qkv_i8;
    PackedLinearI8 proj_i8;
    PackedLinearI8 gate_up_i8;
    PackedLinearI8 down_i8;
};

struct E2Ev2PointerScorer {
    PackedLinearF32 fc1;
    std::vector<float> norm1_w;
    PackedLinearF32 fc2;
    PackedLinearF32 out;
};

struct E2Ev2ValueHead {
    PackedLinearF32 fc0;
    std::vector<float> norm1_w;
    PackedLinearF32 fc3;
};

struct E2Ev2Config {
    int32_t version = 24;
    int32_t d_model = 256;
    int32_t n_heads = 8;
    int32_t n_layers = 6;
    int32_t d_ff = 576;
    int32_t d_sem = 64;
    int32_t global_f = E2E_V2_GLOBAL_F;
    int32_t global_tokens = E2E_V2_GLOBAL_TOKENS;
    int32_t max_tokens = E2E_V2_MAX_TOKENS;
    int32_t token_f = E2E_V2_TOKEN_F;
    int32_t relic_bits = E2E_V2_RELIC_BITS;
    int32_t max_cands = E2E_V2_MAX_CANDS;
    int32_t cand_f = E2E_V2_CAND_F;
    int32_t entity_vocab = E2E_V2_ENTITY_VOCAB;
    int32_t token_type_vocab = E2E_V2_TOKEN_TYPE_VOCAB;
    int32_t cand_sem_vocab = E2E_V2_CAND_SEM_VOCAB;
    int32_t mile_bins = 41;
    int32_t combat_bins = 41;
    float   mile_min = -1.0f;
    float   mile_max = 8.0f;
    float   combat_min = -2.0f;
    float   combat_max = 2.0f;
};

// Zero-allocation persistent scratch workspace for E2Ev2Net (one per thread / handle).
struct E2Ev2NetScratch {
    int32_t max_batch = 0;
    int32_t cap_toks = 0;
    int32_t cap_cands = 0;
    int32_t cap_d = 0;
    int32_t cap_dff = 0;

    AlignedFloatBuf g_in, g_mid, g_out;
    AlignedFloatBuf feat_in, feat_mid, feat_out;
    AlignedFloatBuf seq, norm_buf, qkv, attn_out, ff_gu, ff_act;
    AlignedU8Buf    q_u8;
    AlignedFloatBuf q_scale, q_min;

    AlignedFloatBuf mq_kv, mq_y, mq_proj, mq_out;
    AlignedFloatBuf ptr_c_in, ptr_c_h1, ptr_c_h2, ptr_c_out;
    AlignedFloatBuf ptr_m_in, ptr_m_h1, ptr_m_h2, ptr_m_out;
    AlignedFloatBuf v_in, v_mid, v_out;

    std::vector<int32_t> leaf_tok_off, leaf_tok_cnt;
    std::vector<int32_t> orig_to_comp;
    std::vector<int32_t> active_e_b, active_e_t;
    std::vector<int32_t> c_cand_b, c_cand_c;
    std::vector<int32_t> m_cand_b, m_cand_c;

    void ensure(int32_t B, int32_t total_toks, int32_t total_cands, const E2Ev2Config& cfg) {
        const int32_t D = cfg.d_model;
        const int32_t DFF = cfg.d_ff;
        const int32_t S = cfg.global_tokens + cfg.max_tokens;
        const int32_t g_in_dim = cfg.global_f + cfg.relic_bits;
        const int32_t scorer_in = 3 * D + cfg.d_sem + cfg.cand_f;
        const int32_t max_bins = std::max(cfg.mile_bins, cfg.combat_bins);

        const bool dims_changed = (D != cap_d || DFF != cap_dff);

        if (B > max_batch || dims_changed) {
            max_batch = std::max(max_batch, B);
            g_in.resize(static_cast<size_t>(max_batch) * g_in_dim);
            g_mid.resize(static_cast<size_t>(max_batch) * 2 * D);
            g_out.resize(static_cast<size_t>(max_batch) * cfg.global_tokens * D);

            mq_y.resize(static_cast<size_t>(max_batch) * 5 * D);
            mq_proj.resize(static_cast<size_t>(max_batch) * 5 * D);
            mq_out.resize(static_cast<size_t>(max_batch) * 5 * D);

            v_in.resize(static_cast<size_t>(max_batch) * 2 * D);
            v_mid.resize(static_cast<size_t>(max_batch) * D);
            v_out.resize(static_cast<size_t>(max_batch) * max_bins);

            leaf_tok_off.resize(static_cast<size_t>(max_batch) + 1);
            leaf_tok_cnt.resize(static_cast<size_t>(max_batch));
            orig_to_comp.resize(static_cast<size_t>(max_batch) * S);
        }

        const int32_t need_toks = std::max(total_toks, 1);
        if (need_toks > cap_toks || dims_changed) {
            cap_toks = std::max(cap_toks, need_toks);
            feat_in.resize(static_cast<size_t>(cap_toks) * cfg.token_f);
            feat_mid.resize(static_cast<size_t>(cap_toks) * D);
            feat_out.resize(static_cast<size_t>(cap_toks) * D);

            seq.resize(static_cast<size_t>(cap_toks) * D);
            norm_buf.resize(static_cast<size_t>(cap_toks) * D);
            qkv.resize(static_cast<size_t>(cap_toks) * 3 * D);
            attn_out.resize(static_cast<size_t>(cap_toks) * D);
            ff_gu.resize(static_cast<size_t>(cap_toks) * 2 * DFF);
            ff_act.resize(static_cast<size_t>(cap_toks) * DFF);
            mq_kv.resize(static_cast<size_t>(cap_toks) * 2 * D);

            const int32_t max_k = std::max(D, DFF);
            q_u8.resize(static_cast<size_t>(cap_toks) * max_k);
            q_scale.resize(static_cast<size_t>(cap_toks));
            q_min.resize(static_cast<size_t>(cap_toks));

            active_e_b.resize(static_cast<size_t>(cap_toks));
            active_e_t.resize(static_cast<size_t>(cap_toks));
        }

        const int32_t need_cands = std::max(total_cands, 1);
        if (need_cands > cap_cands || dims_changed) {
            cap_cands = std::max(cap_cands, need_cands);
            ptr_c_in.resize(static_cast<size_t>(cap_cands) * scorer_in);
            ptr_c_h1.resize(static_cast<size_t>(cap_cands) * D);
            ptr_c_h2.resize(static_cast<size_t>(cap_cands) * (D / 2));
            ptr_c_out.resize(static_cast<size_t>(cap_cands));

            ptr_m_in.resize(static_cast<size_t>(cap_cands) * scorer_in);
            ptr_m_h1.resize(static_cast<size_t>(cap_cands) * D);
            ptr_m_h2.resize(static_cast<size_t>(cap_cands) * (D / 2));
            ptr_m_out.resize(static_cast<size_t>(cap_cands));

            c_cand_b.resize(static_cast<size_t>(cap_cands));
            c_cand_c.resize(static_cast<size_t>(cap_cands));
            m_cand_b.resize(static_cast<size_t>(cap_cands));
            m_cand_c.resize(static_cast<size_t>(cap_cands));
        }

        cap_d = D;
        cap_dff = DFF;
    }
};

// Native C++20 AVX2/AVX-VNNI Inference Engine for E2Ev2EntityTransformer (STSN v24).
// - Zero external dependencies, bit-exact active-token compaction (2x-4x speedup vs padded 96-token eval).
// - Supports both lossless exact FP32 mode (max diff < 1e-4 vs PyTorch) and fast Hybrid INT8 mode.
struct E2Ev2Net {
    E2Ev2Config cfg;
    int32_t head_dim = 32;
    bool use_int8 = false;
    bool loaded = false;

    // Global stem
    PackedLinearF32 global_fc0;
    std::vector<float> global_norm1_w;
    PackedLinearF32 global_fc3;

    // Entity stem
    std::vector<float> entity_emb;
    std::vector<float> type_emb;
    PackedLinearF32 feat_fc0;
    std::vector<float> feat_norm1_w;
    PackedLinearF32 feat_fc3;
    std::vector<float> token_norm_w;

    // Transformer blocks + final norm
    std::vector<E2Ev2Block> blocks;
    std::vector<float> final_norm_w;

    // Multi-Query Cross-Attention Pooling (5 learned queries)
    std::vector<float> mq_queries;   // [5, d]
    std::vector<float> mq_q_precomp; // [5, d] = q_proj(queries)
    PackedLinearF32 mq_kv_proj;
    PackedLinearF32 mq_out_proj;
    std::vector<float> mq_norm_w;

    // Candidate pointer scorers
    std::vector<float> cand_sem_emb; // [cand_sem_vocab, d_sem]
    E2Ev2PointerScorer combat_scorer;
    E2Ev2PointerScorer macro_scorer;

    // 3 Decoupled Value Heads + distributional supports
    E2Ev2ValueHead v_win_head;
    E2Ev2ValueHead v_mile_head;
    E2Ev2ValueHead v_combat_head;
    std::vector<float> mile_support;
    std::vector<float> combat_support;

    static bool read_tensor_exact(FILE* fp, std::vector<float>& out, size_t expected_numel) {
        uint32_t n = 0;
        if (std::fread(&n, 4, 1, fp) != 1) return false;
        if (static_cast<size_t>(n) != expected_numel) return false;
        out.resize(n);
        if (n > 0 && std::fread(out.data(), 4, n, fp) != n) return false;
        return true;
    }

    bool load_from_file(const char* path, bool quantize_blocks_int8 = false) {
        loaded = false;
        if (!path) return false;
        FILE* fp = fopen_utf8(path, "rb");
        if (!fp) return false;

        auto fail = [&]() -> bool {
            std::fclose(fp);
            loaded = false;
            return false;
        };

        char magic[4] = {};
        if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "STSN", 4) != 0) return fail();

        uint32_t hdr_u32[18] = {};
        float hdr_f32[4] = {};
        if (std::fread(hdr_u32, sizeof(uint32_t), 18, fp) != 18) return fail();
        if (std::fread(hdr_f32, sizeof(float), 4, fp) != 4) return fail();

        cfg.version          = static_cast<int32_t>(hdr_u32[0]);
        cfg.d_model          = static_cast<int32_t>(hdr_u32[1]);
        cfg.n_heads          = static_cast<int32_t>(hdr_u32[2]);
        cfg.n_layers         = static_cast<int32_t>(hdr_u32[3]);
        cfg.d_ff             = static_cast<int32_t>(hdr_u32[4]);
        cfg.d_sem            = static_cast<int32_t>(hdr_u32[5]);
        cfg.global_f         = static_cast<int32_t>(hdr_u32[6]);
        cfg.global_tokens    = static_cast<int32_t>(hdr_u32[7]);
        cfg.max_tokens       = static_cast<int32_t>(hdr_u32[8]);
        cfg.token_f          = static_cast<int32_t>(hdr_u32[9]);
        cfg.relic_bits       = static_cast<int32_t>(hdr_u32[10]);
        cfg.max_cands        = static_cast<int32_t>(hdr_u32[11]);
        cfg.cand_f           = static_cast<int32_t>(hdr_u32[12]);
        cfg.entity_vocab     = static_cast<int32_t>(hdr_u32[13]);
        cfg.token_type_vocab = static_cast<int32_t>(hdr_u32[14]);
        cfg.cand_sem_vocab   = static_cast<int32_t>(hdr_u32[15]);
        cfg.mile_bins        = static_cast<int32_t>(hdr_u32[16]);
        cfg.combat_bins      = static_cast<int32_t>(hdr_u32[17]);
        cfg.mile_min         = hdr_f32[0];
        cfg.mile_max         = hdr_f32[1];
        cfg.combat_min       = hdr_f32[2];
        cfg.combat_max       = hdr_f32[3];

        if (cfg.version != 24 || cfg.d_model <= 0 || (cfg.d_model % 2) != 0 ||
            cfg.n_heads <= 0 || (cfg.d_model % cfg.n_heads) != 0 ||
            cfg.n_layers <= 0 || cfg.global_f != E2E_V2_GLOBAL_F ||
            cfg.global_tokens != E2E_V2_GLOBAL_TOKENS || cfg.max_tokens != E2E_V2_MAX_TOKENS ||
            cfg.token_f != E2E_V2_TOKEN_F || cfg.relic_bits != E2E_V2_RELIC_BITS ||
            cfg.max_cands != E2E_V2_MAX_CANDS || cfg.cand_f != E2E_V2_CAND_F ||
            cfg.mile_bins <= 0 || cfg.combat_bins <= 0) {
            return fail();
        }
        head_dim = cfg.d_model / cfg.n_heads;

        // INT8 requires K % 32 == 0 and N % 4 == 0 for all block projections
        const bool can_i8 = ((cfg.d_model % 32) == 0) && ((cfg.d_ff % 32) == 0);
        use_int8 = quantize_blocks_int8 && can_i8;

        const int32_t D = cfg.d_model;
        const int32_t DFF = cfg.d_ff;
        const int32_t DSEM = cfg.d_sem;
        const int32_t G_IN = cfg.global_f + cfg.relic_bits;
        const int32_t SCORER_IN = 3 * D + DSEM + cfg.cand_f;

        std::vector<float> w, b;
        std::vector<float> zeros_d(static_cast<size_t>(D), 0.0f);
        std::vector<float> zeros_3d(static_cast<size_t>(3 * D), 0.0f);
        std::vector<float> zeros_2dff(static_cast<size_t>(2 * DFF), 0.0f);

        auto load_f32 = [&](PackedLinearF32& lin, int32_t k_in, int32_t n_out, bool has_bias) -> bool {
            if (!read_tensor_exact(fp, w, static_cast<size_t>(n_out) * k_in)) return false;
            if (has_bias) {
                if (!read_tensor_exact(fp, b, static_cast<size_t>(n_out))) return false;
                lin.build(w.data(), b.data(), k_in, n_out);
            } else {
                lin.build(w.data(), nullptr, k_in, n_out);
            }
            return true;
        };

        // 1. Global stem
        if (!load_f32(global_fc0, G_IN, 2 * D, true)) return fail();
        if (!read_tensor_exact(fp, global_norm1_w, static_cast<size_t>(2 * D))) return fail();
        if (!load_f32(global_fc3, 2 * D, D * cfg.global_tokens, true)) return fail();

        // 2. Entity stem
        if (!read_tensor_exact(fp, entity_emb, static_cast<size_t>(cfg.entity_vocab) * D)) return fail();
        if (!read_tensor_exact(fp, type_emb, static_cast<size_t>(cfg.token_type_vocab) * D)) return fail();
        if (!load_f32(feat_fc0, cfg.token_f, D, true)) return fail();
        if (!read_tensor_exact(fp, feat_norm1_w, static_cast<size_t>(D))) return fail();
        if (!load_f32(feat_fc3, D, D, true)) return fail();
        if (!read_tensor_exact(fp, token_norm_w, static_cast<size_t>(D))) return fail();

        // 3. Transformer blocks
        blocks.resize(static_cast<size_t>(cfg.n_layers));
        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            auto& blk = blocks[static_cast<size_t>(l)];
            if (!read_tensor_exact(fp, blk.norm1_w, static_cast<size_t>(D))) return fail();

            if (!read_tensor_exact(fp, w, static_cast<size_t>(3 * D) * D)) return fail();
            if (use_int8) blk.qkv_i8.build(w.data(), zeros_3d.data(), D, 3 * D);
            else blk.qkv_f32.build(w.data(), nullptr, D, 3 * D);

            if (!read_tensor_exact(fp, w, static_cast<size_t>(D) * D)) return fail();
            if (use_int8) blk.proj_i8.build(w.data(), zeros_d.data(), D, D);
            else blk.proj_f32.build(w.data(), nullptr, D, D);

            if (!read_tensor_exact(fp, blk.norm2_w, static_cast<size_t>(D))) return fail();

            if (!read_tensor_exact(fp, w, static_cast<size_t>(2 * DFF) * D)) return fail();
            if (use_int8) blk.gate_up_i8.build(w.data(), zeros_2dff.data(), D, 2 * DFF);
            else blk.gate_up_f32.build(w.data(), nullptr, D, 2 * DFF);

            if (!read_tensor_exact(fp, w, static_cast<size_t>(D) * DFF)) return fail();
            if (use_int8) blk.down_i8.build(w.data(), zeros_d.data(), DFF, D);
            else blk.down_f32.build(w.data(), nullptr, DFF, D);
        }

        // 4. Final norm
        if (!read_tensor_exact(fp, final_norm_w, static_cast<size_t>(D))) return fail();

        // 5. Multi-Query Cross-Attention Pooling (precompute q_proj(queries) once!)
        if (!read_tensor_exact(fp, mq_queries, static_cast<size_t>(5) * D)) return fail();
        PackedLinearF32 mq_q_proj;
        if (!load_f32(mq_q_proj, D, D, false)) return fail();
        mq_q_precomp.resize(static_cast<size_t>(5) * D);
        run_linear_f32_mt<false, false>(mq_queries.data(), 5, mq_q_proj, mq_q_precomp.data(), D, false);

        if (!load_f32(mq_kv_proj, D, 2 * D, false)) return fail();
        if (!load_f32(mq_out_proj, D, D, false)) return fail();
        if (!read_tensor_exact(fp, mq_norm_w, static_cast<size_t>(D))) return fail();

        // 6. Candidate pointer scorers
        if (!read_tensor_exact(fp, cand_sem_emb, static_cast<size_t>(cfg.cand_sem_vocab) * DSEM)) return fail();
        auto load_scorer = [&](E2Ev2PointerScorer& sc) -> bool {
            if (!load_f32(sc.fc1, SCORER_IN, D, true)) return false;
            if (!read_tensor_exact(fp, sc.norm1_w, static_cast<size_t>(D))) return false;
            if (!load_f32(sc.fc2, D, D / 2, true)) return false;
            if (!load_f32(sc.out, D / 2, 1, true)) return false;
            return true;
        };
        if (!load_scorer(combat_scorer)) return fail();
        if (!load_scorer(macro_scorer)) return fail();

        // 7. 3 Decoupled Value Heads
        auto load_vhead = [&](E2Ev2ValueHead& vh, int32_t out_dim) -> bool {
            if (!load_f32(vh.fc0, 2 * D, D, true)) return false;
            if (!read_tensor_exact(fp, vh.norm1_w, static_cast<size_t>(D))) return false;
            if (!load_f32(vh.fc3, D, out_dim, true)) return false;
            return true;
        };
        if (!load_vhead(v_win_head, 1)) return fail();
        if (!load_vhead(v_mile_head, cfg.mile_bins)) return fail();
        if (!load_vhead(v_combat_head, cfg.combat_bins)) return fail();

        std::fclose(fp);

        // Precompute TwoHot value supports (exact linspace)
        mile_support.resize(static_cast<size_t>(cfg.mile_bins));
        for (int32_t i = 0; i < cfg.mile_bins; ++i) {
            float t = (cfg.mile_bins > 1) ? (static_cast<float>(i) / static_cast<float>(cfg.mile_bins - 1)) : 0.0f;
            mile_support[static_cast<size_t>(i)] = cfg.mile_min + t * (cfg.mile_max - cfg.mile_min);
        }
        combat_support.resize(static_cast<size_t>(cfg.combat_bins));
        for (int32_t i = 0; i < cfg.combat_bins; ++i) {
            float t = (cfg.combat_bins > 1) ? (static_cast<float>(i) / static_cast<float>(cfg.combat_bins - 1)) : 0.0f;
            combat_support[static_cast<size_t>(i)] = cfg.combat_min + t * (cfg.combat_max - cfg.combat_min);
        }

        loaded = true;
        return true;
    }

    // Batched forward pass over B observations matching E2Ev2EntityTransformer::forward + expected_values.
    // Outputs:
    //   out_logits:   float[B * max_cands] (-1e9f for invalid candidates)
    //   out_v_win:    float[B] (probability in (0, 1) = sigmoid(v_win_logit))
    //   out_v_mile:   float[B] (expected milestone return)
    //   out_v_combat: float[B] (expected combat value)
    // Optional: out_v_win_logit (float[B], may be nullptr)
    void forward_batch(
        int32_t B,
        const float* globals,         // [B, global_f]
        const int32_t* tok_types,     // [B, max_tokens]
        const int32_t* tok_eids,      // [B, max_tokens]
        const float* tok_feats,       // [B, max_tokens, token_f]
        const float* relics,          // [B, relic_bits]
        const uint8_t* cand_mask,     // [B, max_cands]
        const int16_t* cand_src,      // [B, max_cands]
        const int16_t* cand_dst,      // [B, max_cands]
        const int16_t* cand_sem,      // [B, max_cands]
        const float* cand_feats,      // [B, max_cands, cand_f]
        const uint8_t* is_macro,      // [B]
        float* out_logits,            // [B, max_cands]
        float* out_v_win,             // [B]
        float* out_v_mile,            // [B]
        float* out_v_combat,          // [B]
        E2Ev2NetScratch& sc,
        bool use_mt = true,
        float* out_v_win_logit = nullptr) const
    {
        if (!loaded || B <= 0) return;

        const int32_t D = cfg.d_model;
        const int32_t H = cfg.n_heads;
        const int32_t HD = head_dim;
        const int32_t DFF = cfg.d_ff;
        const int32_t DSEM = cfg.d_sem;
        const int32_t T_MAX = cfg.max_tokens;
        const int32_t G_TOK = cfg.global_tokens;
        const int32_t S_FULL = G_TOK + T_MAX;
        const int32_t M_CAND = cfg.max_cands;
        const int32_t G_IN = cfg.global_f + cfg.relic_bits;
        const int32_t SCORER_IN = 3 * D + DSEM + cfg.cand_f;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

        // 1. Count active tokens & active candidates for exact zero-waste compaction
        int32_t total_toks = 0;
        int32_t total_e_toks = 0;
        int32_t total_c_cands = 0;
        int32_t total_m_cands = 0;
        for (int32_t b = 0; b < B; ++b) {
            total_toks += G_TOK;
            const int32_t* tt = tok_types + static_cast<size_t>(b) * T_MAX;
            for (int32_t t = 0; t < T_MAX; ++t) {
                if (tt[t] != 0) {
                    total_toks++;
                    total_e_toks++;
                }
            }
            const uint8_t* cm = cand_mask + static_cast<size_t>(b) * M_CAND;
            const bool macro = (is_macro[b] != 0);
            for (int32_t c = 0; c < M_CAND; ++c) {
                if (cm[c] != 0) {
                    if (macro) total_m_cands++;
                    else total_c_cands++;
                }
            }
        }
        sc.ensure(B, total_toks, std::max(total_c_cands, total_m_cands), cfg);

        // 2. Build compaction maps & gather global/entity stem inputs
        int32_t tok_cur = 0;
        int32_t e_cur = 0;
        for (int32_t b = 0; b < B; ++b) {
            // Global input = concat(globals[b], relics[b])
            float* gi = sc.g_in.data() + static_cast<size_t>(b) * G_IN;
            std::memcpy(gi, globals + static_cast<size_t>(b) * cfg.global_f, sizeof(float) * cfg.global_f);
            std::memcpy(gi + cfg.global_f, relics + static_cast<size_t>(b) * cfg.relic_bits, sizeof(float) * cfg.relic_bits);

            sc.leaf_tok_off[b] = tok_cur;
            int32_t* o2c = sc.orig_to_comp.data() + static_cast<size_t>(b) * S_FULL;
            std::memset(o2c, 0, sizeof(int32_t) * S_FULL);
            for (int32_t g = 0; g < G_TOK; ++g) o2c[g] = g;
            int32_t local_cnt = G_TOK;

            const int32_t* tt = tok_types + static_cast<size_t>(b) * T_MAX;
            const float* tf_b = tok_feats + static_cast<size_t>(b) * T_MAX * cfg.token_f;
            for (int32_t t = 0; t < T_MAX; ++t) {
                if (tt[t] != 0) {
                    o2c[G_TOK + t] = local_cnt++;
                    sc.active_e_b[e_cur] = b;
                    sc.active_e_t[e_cur] = t;
                    std::memcpy(
                        sc.feat_in.data() + static_cast<size_t>(e_cur) * cfg.token_f,
                        tf_b + static_cast<size_t>(t) * cfg.token_f,
                        sizeof(float) * cfg.token_f);
                    e_cur++;
                }
            }
            sc.leaf_tok_cnt[b] = local_cnt;
            tok_cur += local_cnt;
        }
        sc.leaf_tok_off[B] = tok_cur;

        // 3. Global stem: Linear -> RMSNorm -> SiLU -> Linear
        run_linear_f32_mt<false, false>(sc.g_in.data(), B, global_fc0, sc.g_mid.data(), 2 * D, use_mt);
        rmsnorm_batch(sc.g_mid.data(), B, 2 * D, global_norm1_w.data(), sc.g_mid.data());
        silu_inplace(sc.g_mid.data(), B * 2 * D);
        run_linear_f32_mt<false, false>(sc.g_mid.data(), B, global_fc3, sc.g_out.data(), G_TOK * D, use_mt);

        // 4. Entity stem: feat_enc(Linear -> RMSNorm -> SiLU -> Linear) + entity_emb + type_emb -> token_norm
        if (total_e_toks > 0) {
            run_linear_f32_mt<false, false>(sc.feat_in.data(), total_e_toks, feat_fc0, sc.feat_mid.data(), D, use_mt);
            rmsnorm_batch(sc.feat_mid.data(), total_e_toks, D, feat_norm1_w.data(), sc.feat_mid.data());
            silu_inplace(sc.feat_mid.data(), total_e_toks * D);
            run_linear_f32_mt<false, false>(sc.feat_mid.data(), total_e_toks, feat_fc3, sc.feat_out.data(), D, use_mt);
        }

        // Assemble compacted sequence `sc.seq [total_toks, D]`
        for (int32_t b = 0; b < B; ++b) {
            const int32_t off = sc.leaf_tok_off[b];
            std::memcpy(
                sc.seq.data() + static_cast<size_t>(off) * D,
                sc.g_out.data() + static_cast<size_t>(b) * G_TOK * D,
                sizeof(float) * G_TOK * D);
        }
        for (int32_t idx = 0; idx < total_e_toks; ++idx) {
            const int32_t b = sc.active_e_b[idx];
            const int32_t t = sc.active_e_t[idx];
            const int32_t eid = std::clamp<int32_t>(tok_eids[static_cast<size_t>(b) * T_MAX + t], 0, cfg.entity_vocab - 1);
            const int32_t tid = std::clamp<int32_t>(tok_types[static_cast<size_t>(b) * T_MAX + t], 0, cfg.token_type_vocab - 1);
            const int32_t local_pos = sc.orig_to_comp[static_cast<size_t>(b) * S_FULL + G_TOK + t];
            float* dst = sc.seq.data() + static_cast<size_t>(sc.leaf_tok_off[b] + local_pos) * D;
            const float* ee = entity_emb.data() + static_cast<size_t>(eid) * D;
            const float* te = type_emb.data() + static_cast<size_t>(tid) * D;
            const float* fe = sc.feat_out.data() + static_cast<size_t>(idx) * D;
            for (int32_t j = 0; j < D; ++j) dst[j] = ee[j] + te[j] + fe[j];
            rmsnorm_batch(dst, 1, D, token_norm_w.data(), dst);
        }

        // 5. L Transformer Pre-LN RMSNorm + SDPA + SwiGLU blocks
        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            const auto& blk = blocks[static_cast<size_t>(l)];

            // 5a. Pre-norm + QKV projection
            rmsnorm_batch(sc.seq.data(), total_toks, D, blk.norm1_w.data(), sc.norm_buf.data());
            if (use_int8) {
                quantize_rows_u8_avx2(sc.norm_buf.data(), total_toks, D, sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data());
                run_linear_i8_mt<false, false>(sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data(), total_toks, blk.qkv_i8, sc.qkv.data(), 3 * D, use_mt);
            } else {
                run_linear_f32_mt<false, false>(sc.norm_buf.data(), total_toks, blk.qkv_f32, sc.qkv.data(), 3 * D, use_mt);
            }

            // 5b. Exact Multi-Head Self-Attention over compacted active tokens per batch item
            auto run_attn_b = [&](int32_t b) {
                const int32_t off = sc.leaf_tok_off[b];
                const int32_t cnt = sc.leaf_tok_cnt[b];
                const float* qkv_b = sc.qkv.data() + static_cast<size_t>(off) * (3 * D);
                float* ao_b = sc.attn_out.data() + static_cast<size_t>(off) * D;

                float scores[E2E_V2_SEQ_LEN];
                for (int32_t h = 0; h < H; ++h) {
                    const int32_t h_off = h * HD;
                    for (int32_t i = 0; i < cnt; ++i) {
                        const float* qi = qkv_b + static_cast<size_t>(i) * (3 * D) + h_off;
                        float max_s = -1e30f;
                        for (int32_t j = 0; j < cnt; ++j) {
                            const float* kj = qkv_b + static_cast<size_t>(j) * (3 * D) + D + h_off;
                            float dot = 0.0f;
#if defined(__AVX2__)
                            __m256 vacc = _mm256_setzero_ps();
                            int32_t d = 0;
                            for (; d + 7 < HD; d += 8) {
                                vacc = _mm256_fmadd_ps(_mm256_loadu_ps(qi + d), _mm256_loadu_ps(kj + d), vacc);
                            }
                            dot = hsum256(vacc);
                            for (; d < HD; ++d) dot += qi[d] * kj[d];
#else
                            for (int32_t d = 0; d < HD; ++d) dot += qi[d] * kj[d];
#endif
                            float s = dot * attn_scale;
                            scores[j] = s;
                            if (s > max_s) max_s = s;
                        }
                        float sum_e = 0.0f;
                        for (int32_t j = 0; j < cnt; ++j) {
                            float e = std::exp(scores[j] - max_s);
                            scores[j] = e;
                            sum_e += e;
                        }
                        const float inv_e = 1.0f / sum_e;
                        float* out_i = ao_b + static_cast<size_t>(i) * D + h_off;
                        std::memset(out_i, 0, sizeof(float) * HD);
                        for (int32_t j = 0; j < cnt; ++j) {
                            const float w = scores[j] * inv_e;
                            const float* vj = qkv_b + static_cast<size_t>(j) * (3 * D) + 2 * D + h_off;
#if defined(__AVX2__)
                            const __m256 vw = _mm256_set1_ps(w);
                            int32_t d = 0;
                            for (; d + 7 < HD; d += 8) {
                                __m256 cur = _mm256_loadu_ps(out_i + d);
                                cur = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj + d), cur);
                                _mm256_storeu_ps(out_i + d, cur);
                            }
                            for (; d < HD; ++d) out_i[d] += w * vj[d];
#else
                            for (int32_t d = 0; d < HD; ++d) out_i[d] += w * vj[d];
#endif
                        }
                    }
                }
            };
            if (use_mt && B >= 4) {
                get_gemm_pool().run(B, run_attn_b);
            } else {
                for (int32_t b = 0; b < B; ++b) run_attn_b(b);
            }

            // 5c. Output projection + residual into sc.seq
            if (use_int8) {
                quantize_rows_u8_avx2(sc.attn_out.data(), total_toks, D, sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data());
                run_linear_i8_mt<true, false>(sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data(), total_toks, blk.proj_i8, sc.seq.data(), D, use_mt);
            } else {
                run_linear_f32_mt<true, false>(sc.attn_out.data(), total_toks, blk.proj_f32, sc.seq.data(), D, use_mt);
            }

            // 5d. Pre-norm + SwiGLU FFN + residual into sc.seq
            rmsnorm_batch(sc.seq.data(), total_toks, D, blk.norm2_w.data(), sc.norm_buf.data());
            if (use_int8) {
                quantize_rows_u8_avx2(sc.norm_buf.data(), total_toks, D, sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data());
                run_linear_i8_mt<false, false>(sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data(), total_toks, blk.gate_up_i8, sc.ff_gu.data(), 2 * DFF, use_mt);
                swiglu_batch(sc.ff_gu.data(), total_toks, DFF, sc.ff_act.data());
                quantize_rows_u8_avx2(sc.ff_act.data(), total_toks, DFF, sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data());
                run_linear_i8_mt<true, false>(sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data(), total_toks, blk.down_i8, sc.seq.data(), D, use_mt);
            } else {
                run_linear_f32_mt<false, false>(sc.norm_buf.data(), total_toks, blk.gate_up_f32, sc.ff_gu.data(), 2 * DFF, use_mt);
                swiglu_batch(sc.ff_gu.data(), total_toks, DFF, sc.ff_act.data());
                run_linear_f32_mt<true, false>(sc.ff_act.data(), total_toks, blk.down_f32, sc.seq.data(), D, use_mt);
            }
        }

        // 6. Final RMSNorm
        rmsnorm_batch(sc.seq.data(), total_toks, D, final_norm_w.data(), sc.seq.data());

        // 7. Multi-Query Cross-Attention Pooling (5 learned queries attending over compacted tokens)
        run_linear_f32_mt<false, false>(sc.seq.data(), total_toks, mq_kv_proj, sc.mq_kv.data(), 2 * D, use_mt);
        auto run_mq_b = [&](int32_t b) {
            const int32_t off = sc.leaf_tok_off[b];
            const int32_t cnt = sc.leaf_tok_cnt[b];
            const float* kv_b = sc.mq_kv.data() + static_cast<size_t>(off) * (2 * D);
            float* y_b = sc.mq_y.data() + static_cast<size_t>(b) * (5 * D);

            float scores[E2E_V2_SEQ_LEN];
            for (int32_t h = 0; h < H; ++h) {
                const int32_t h_off = h * HD;
                for (int32_t qi_idx = 0; qi_idx < 5; ++qi_idx) {
                    const float* qi = mq_q_precomp.data() + static_cast<size_t>(qi_idx) * D + h_off;
                    float max_s = -1e30f;
                    for (int32_t j = 0; j < cnt; ++j) {
                        const float* kj = kv_b + static_cast<size_t>(j) * (2 * D) + h_off;
                        float dot = 0.0f;
                        for (int32_t d = 0; d < HD; ++d) dot += qi[d] * kj[d];
                        float s = dot * attn_scale;
                        scores[j] = s;
                        if (s > max_s) max_s = s;
                    }
                    float sum_e = 0.0f;
                    for (int32_t j = 0; j < cnt; ++j) {
                        float e = std::exp(scores[j] - max_s);
                        scores[j] = e;
                        sum_e += e;
                    }
                    const float inv_e = 1.0f / sum_e;
                    float* out_q = y_b + static_cast<size_t>(qi_idx) * D + h_off;
                    std::memset(out_q, 0, sizeof(float) * HD);
                    for (int32_t j = 0; j < cnt; ++j) {
                        const float w = scores[j] * inv_e;
                        const float* vj = kv_b + static_cast<size_t>(j) * (2 * D) + D + h_off;
                        for (int32_t d = 0; d < HD; ++d) out_q[d] += w * vj[d];
                    }
                }
            }
        };
        if (use_mt && B >= 4) {
            get_gemm_pool().run(B, run_mq_b);
        } else {
            for (int32_t b = 0; b < B; ++b) run_mq_b(b);
        }
        run_linear_f32_mt<false, false>(sc.mq_y.data(), B * 5, mq_out_proj, sc.mq_proj.data(), D, use_mt);
        for (int32_t b = 0; b < B; ++b) {
            float* dst = sc.mq_proj.data() + static_cast<size_t>(b) * (5 * D);
            for (int32_t k = 0; k < 5 * D; ++k) dst[k] += mq_queries[static_cast<size_t>(k)];
        }
        rmsnorm_batch(sc.mq_proj.data(), B * 5, D, mq_norm_w.data(), sc.mq_out.data());

        // 8. Entity-Conditioned Candidate Pointer Scoring (separate Combat vs Macro batches)
        for (int32_t i = 0; i < B * M_CAND; ++i) out_logits[i] = -1e9f;

        int32_t c_cnt = 0;
        int32_t m_cnt = 0;
        for (int32_t b = 0; b < B; ++b) {
            const bool macro = (is_macro[b] != 0);
            const float* g_pol = sc.mq_out.data() + static_cast<size_t>(b * 5 + (macro ? 1 : 0)) * D;
            const int32_t off = sc.leaf_tok_off[b];
            const int32_t* o2c = sc.orig_to_comp.data() + static_cast<size_t>(b) * S_FULL;

            const uint8_t* cm = cand_mask + static_cast<size_t>(b) * M_CAND;
            const int16_t* cs = cand_src + static_cast<size_t>(b) * M_CAND;
            const int16_t* cd = cand_dst + static_cast<size_t>(b) * M_CAND;
            const int16_t* csem = cand_sem + static_cast<size_t>(b) * M_CAND;
            const float* cf_b = cand_feats + static_cast<size_t>(b) * M_CAND * cfg.cand_f;

            for (int32_t c = 0; c < M_CAND; ++c) {
                if (cm[c] == 0) continue;
                const int32_t s_orig = std::clamp<int32_t>(cs[c], 0, S_FULL - 1);
                const int32_t d_orig = std::clamp<int32_t>(cd[c], 0, S_FULL - 1);
                const int32_t s_comp = o2c[s_orig];
                const int32_t d_comp = o2c[d_orig];
                const int32_t sem_id = std::clamp<int32_t>(csem[c], 0, cfg.cand_sem_vocab - 1);

                const float* h_src = sc.seq.data() + static_cast<size_t>(off + s_comp) * D;
                const float* h_dst = sc.seq.data() + static_cast<size_t>(off + d_comp) * D;
                const float* e_sem = cand_sem_emb.data() + static_cast<size_t>(sem_id) * DSEM;
                const float* cf = cf_b + static_cast<size_t>(c) * cfg.cand_f;

                float* dst_row = nullptr;
                if (macro) {
                    sc.m_cand_b[m_cnt] = b;
                    sc.m_cand_c[m_cnt] = c;
                    dst_row = sc.ptr_m_in.data() + static_cast<size_t>(m_cnt++) * SCORER_IN;
                } else {
                    sc.c_cand_b[c_cnt] = b;
                    sc.c_cand_c[c_cnt] = c;
                    dst_row = sc.ptr_c_in.data() + static_cast<size_t>(c_cnt++) * SCORER_IN;
                }
                std::memcpy(dst_row, g_pol, sizeof(float) * D);
                std::memcpy(dst_row + D, h_src, sizeof(float) * D);
                std::memcpy(dst_row + 2 * D, h_dst, sizeof(float) * D);
                std::memcpy(dst_row + 3 * D, e_sem, sizeof(float) * DSEM);
                std::memcpy(dst_row + 3 * D + DSEM, cf, sizeof(float) * cfg.cand_f);
            }
        }

        auto eval_scorer = [&](const E2Ev2PointerScorer& scorer, int32_t n_rows,
                               const float* in_buf, float* h1_buf, float* h2_buf, float* out_buf,
                               const int32_t* row_b, const int32_t* row_c) {
            if (n_rows <= 0) return;
            run_linear_f32_mt<false, false>(in_buf, n_rows, scorer.fc1, h1_buf, D, use_mt);
            rmsnorm_batch(h1_buf, n_rows, D, scorer.norm1_w.data(), h1_buf);
            silu_inplace(h1_buf, n_rows * D);
            run_linear_f32_mt<false, false>(h1_buf, n_rows, scorer.fc2, h2_buf, D / 2, use_mt);
            silu_inplace(h2_buf, n_rows * (D / 2));
            run_linear_f32_mt<false, false>(h2_buf, n_rows, scorer.out, out_buf, 1, false);
            for (int32_t r = 0; r < n_rows; ++r) {
                out_logits[static_cast<size_t>(row_b[r]) * M_CAND + row_c[r]] = out_buf[r];
            }
        };
        eval_scorer(combat_scorer, c_cnt, sc.ptr_c_in.data(), sc.ptr_c_h1.data(), sc.ptr_c_h2.data(), sc.ptr_c_out.data(),
                    sc.c_cand_b.data(), sc.c_cand_c.data());
        eval_scorer(macro_scorer, m_cnt, sc.ptr_m_in.data(), sc.ptr_m_h1.data(), sc.ptr_m_h2.data(), sc.ptr_m_out.data(),
                    sc.m_cand_b.data(), sc.m_cand_c.data());

        // 9. 3 Decoupled Value Heads
        // 9a. V_win: concat(q_val_win [2], g0 [0]) -> scalar logit -> sigmoid
        for (int32_t b = 0; b < B; ++b) {
            float* dst = sc.v_in.data() + static_cast<size_t>(b) * (2 * D);
            std::memcpy(dst, sc.mq_out.data() + static_cast<size_t>(b * 5 + 2) * D, sizeof(float) * D);
            std::memcpy(dst + D, sc.seq.data() + static_cast<size_t>(sc.leaf_tok_off[b] + 0) * D, sizeof(float) * D);
        }
        run_linear_f32_mt<false, false>(sc.v_in.data(), B, v_win_head.fc0, sc.v_mid.data(), D, use_mt);
        rmsnorm_batch(sc.v_mid.data(), B, D, v_win_head.norm1_w.data(), sc.v_mid.data());
        silu_inplace(sc.v_mid.data(), B * D);
        run_linear_f32_mt<false, false>(sc.v_mid.data(), B, v_win_head.fc3, sc.v_out.data(), 1, false);
        for (int32_t b = 0; b < B; ++b) {
            float lg = sc.v_out.data()[b];
            if (out_v_win_logit) out_v_win_logit[b] = lg;
            if (out_v_win) out_v_win[b] = 1.0f / (1.0f + std::exp(-lg));
        }

        // Helper for TwoHot distributional value head
        auto eval_twohot = [&](const E2Ev2ValueHead& vh, int32_t q_idx, int32_t g_idx,
                               int32_t n_bins, const float* support, float* out_val) {
            if (!out_val) return;
            for (int32_t b = 0; b < B; ++b) {
                float* dst = sc.v_in.data() + static_cast<size_t>(b) * (2 * D);
                std::memcpy(dst, sc.mq_out.data() + static_cast<size_t>(b * 5 + q_idx) * D, sizeof(float) * D);
                std::memcpy(dst + D, sc.seq.data() + static_cast<size_t>(sc.leaf_tok_off[b] + g_idx) * D, sizeof(float) * D);
            }
            run_linear_f32_mt<false, false>(sc.v_in.data(), B, vh.fc0, sc.v_mid.data(), D, use_mt);
            rmsnorm_batch(sc.v_mid.data(), B, D, vh.norm1_w.data(), sc.v_mid.data());
            silu_inplace(sc.v_mid.data(), B * D);
            run_linear_f32_mt<false, false>(sc.v_mid.data(), B, vh.fc3, sc.v_out.data(), n_bins, false);
            for (int32_t b = 0; b < B; ++b) {
                const float* row = sc.v_out.data() + static_cast<size_t>(b) * n_bins;
                float max_v = row[0];
                for (int32_t k = 1; k < n_bins; ++k) if (row[k] > max_v) max_v = row[k];
                float sum_e = 0.0f;
                float exp_val = 0.0f;
                for (int32_t k = 0; k < n_bins; ++k) {
                    float e = std::exp(row[k] - max_v);
                    sum_e += e;
                    exp_val += e * support[k];
                }
                out_val[b] = exp_val / sum_e;
            }
        };

        // 9b. V_mile: concat(q_val_mile [3], g0 [0])
        eval_twohot(v_mile_head, 3, 0, cfg.mile_bins, mile_support.data(), out_v_mile);
        // 9c. V_combat: concat(q_val_combat [4], g1 [1])
        eval_twohot(v_combat_head, 4, 1, cfg.combat_bins, combat_support.data(), out_v_combat);
    }
};

} // namespace sts2
