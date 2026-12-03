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

#include "nn_e2e_v2_infer.hpp"
#include "unified_obs_v3.hpp"

namespace sts2 {

struct E2Ev3Config {
    int32_t version = 25;
    int32_t d_model = 384;
    int32_t n_heads = 6;
    int32_t n_layers = 6;
    int32_t d_ff = 864;
    int32_t d_sem = 64;
    int32_t global_f = E2E_V3_GLOBAL_F;
    int32_t global_tokens = E2E_V3_GLOBAL_TOKENS;
    int32_t pooled_slots = E2E_V3_POOLED_SLOTS;
    int32_t max_active = E2E_V3_MAX_ACTIVE;
    int32_t token_f = E2E_V3_TOKEN_F;
    int32_t relic_bits = E2E_V3_RELIC_BITS;
    int32_t max_deck_bag = E2E_V3_MAX_DECK_BAG;
    int32_t max_relic_bag = E2E_V3_MAX_RELIC_BAG;
    int32_t max_powers = E2E_V3_MAX_POWERS;
    int32_t max_enemies = E2E_V3_MAX_ENEMIES;
    int32_t power_vocab = E2E_V3_POWER_VOCAB;
    int32_t max_cands = E2E_V3_MAX_CANDS;
    int32_t cand_f = E2E_V3_CAND_F;
    int32_t entity_vocab = E2E_V3_ENTITY_VOCAB;
    int32_t token_type_vocab = E2E_V3_TOKEN_TYPE_VOCAB;
    int32_t cand_sem_vocab = E2E_V3_CAND_SEM_VOCAB;
    int32_t mile_bins = 41;
    int32_t combat_bins = 41;
    uint32_t flags = 0x1Fu;
    float   mile_min = -1.0f;
    float   mile_max = 8.0f;
    float   combat_min = -2.0f;
    float   combat_max = 2.0f;

    bool use_power_attach() const noexcept    { return (flags & (1u << 0)) != 0; }
    bool use_boss_preview() const noexcept    { return (flags & (1u << 1)) != 0; }
    bool use_pile_split() const noexcept      { return (flags & (1u << 2)) != 0; }
    bool use_conseq_1ply() const noexcept     { return (flags & (1u << 3)) != 0; }
    bool use_pos_equivariant() const noexcept { return (flags & (1u << 4)) != 0; }
};

struct E2Ev3NetScratch {
    int32_t max_batch = 0;
    int32_t cap_toks = 0;
    int32_t cap_cands = 0;
    int32_t cap_d = 0;
    int32_t cap_dff = 0;
    int32_t cap_dsem = 0;
    int32_t cap_bins = 0;

    AlignedFloatBuf g_in, g_mid, g_out;
    AlignedFloatBuf feat_in, feat_mid, feat_out;
    AlignedFloatBuf seq, norm_buf, qkv, attn_out, ff_gu, ff_act;
    AlignedU8Buf    q_u8;
    AlignedFloatBuf q_scale, q_min;

    AlignedFloatBuf mq_kv, mq_y, mq_proj, mq_out;
    AlignedFloatBuf ptr_c_in, ptr_c_h1, ptr_c_h2, ptr_c_out;
    AlignedFloatBuf ptr_m_in, ptr_m_h1, ptr_m_h2, ptr_m_out;
    AlignedFloatBuf v_in, v_mid, v_out;

    // Per-batch scratch for PowerAttachment & Pooled bags
    AlignedFloatBuf pwr_tmp;     // [max_active * D] per-item scratch when B==1, or [B * max_active * D]
    AlignedFloatBuf pool_accum;  // [5 * D]

    std::vector<int32_t> leaf_tok_off, leaf_tok_cnt;
    std::vector<int32_t> orig_to_comp;
    std::vector<int32_t> active_e_b, active_e_t;
    std::vector<int32_t> c_cand_b, c_cand_c;
    std::vector<int32_t> m_cand_b, m_cand_c;

    void ensure(int32_t B, int32_t total_toks, int32_t total_cands, const E2Ev3Config& cfg) {
        const int32_t D = cfg.d_model;
        const int32_t DFF = cfg.d_ff;
        const int32_t DSEM = cfg.d_sem;
        const int32_t S = cfg.global_tokens + cfg.pooled_slots + cfg.max_active;
        const int32_t g_in_dim = cfg.global_f + cfg.relic_bits;
        const int32_t scorer_in = 3 * D + DSEM + cfg.cand_f;
        const int32_t max_bins = std::max(cfg.mile_bins, cfg.combat_bins);
        const bool dims_changed = (D != cap_d || DFF != cap_dff || DSEM != cap_dsem || max_bins != cap_bins);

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

            pwr_tmp.resize(static_cast<size_t>(max_batch) * cfg.max_active * D);
            pool_accum.resize(static_cast<size_t>(cfg.pooled_slots) * D);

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
        cap_dsem = DSEM;
        cap_bins = max_bins;
    }
};

// Native C++20 AVX2/AVX-VNNI Inference Engine for E2Ev3EntityTransformer (STSN v25).
// Supports all v3 presets (d=256/384/512, 6L, T=48 native mean-pooled bags + full 304 PowerAttachment).
// Value heads are pre-sliced to has_priv=0 (Strict No-S/L, zero privileged encoder overhead).
struct E2Ev3Net {
    E2Ev3Config cfg;
    int32_t head_dim = 64;
    bool use_int8 = false;
    bool loaded = false;

    // 1. Global stem + global_norm
    PackedLinearF32 global_fc0;
    std::vector<float> global_norm1_w;
    PackedLinearF32 global_fc3;
    std::vector<float> global_norm_w;

    // 2. Active Entity stem
    std::vector<float> entity_emb;
    std::vector<float> type_emb;
    PackedLinearF32 feat_fc0;
    std::vector<float> feat_norm1_w;
    PackedLinearF32 feat_fc3;
    std::vector<float> token_norm_w;

    // 3. 5 Mean-Pooled Bag Slots
    std::vector<float> deck_upg_emb;    // [2, d]
    std::vector<float> deck_ench_emb;   // [24, d]
    std::vector<float> pool_slot_emb;   // [5, d]
    std::vector<float> pool_count_w;    // [d]
    std::vector<float> pool_count_b;    // [d]
    std::vector<float> pool_norm_w;     // [d]

    // 4. Optional PowerAttachmentEncoder (304 PowerIds)
    std::vector<float> power_id_emb;    // [power_vocab, d]
    std::vector<float> power_amt_w;     // [2*d, 3]
    std::vector<float> power_amt_b;     // [2*d]

    // 5. Optional non-equivariant positional embeddings (baseline ablation only)
    std::vector<float> seq_pos_emb;     // [seq_len, d]
    std::vector<float> cand_pos_emb;    // [max_cands, d_sem]

    // 6. Transformer blocks + final norm
    std::vector<E2Ev2Block> blocks;
    std::vector<float> final_norm_w;

    // 7. Multi-Query Cross-Attention Pooling (5 learned queries)
    std::vector<float> mq_queries;      // [5, d]
    std::vector<float> mq_q_precomp;    // [5, d] = q_proj(queries)
    PackedLinearF32 mq_kv_proj;
    PackedLinearF32 mq_out_proj;
    std::vector<float> mq_norm_w;

    // 8. Candidate pointer scorers
    std::vector<float> cand_sem_emb;    // [cand_sem_vocab, d_sem]
    E2Ev2PointerScorer combat_scorer;
    E2Ev2PointerScorer macro_scorer;

    // 9. 3 Decoupled Value Heads (fc0 pre-sliced to [d, 2*d] -> exact has_priv=0)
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

        uint32_t hdr_u32[25] = {};
        float hdr_f32[4] = {};
        if (std::fread(hdr_u32, sizeof(uint32_t), 25, fp) != 25) return fail();
        if (std::fread(hdr_f32, sizeof(float), 4, fp) != 4) return fail();

        cfg.version          = static_cast<int32_t>(hdr_u32[0]);
        cfg.d_model          = static_cast<int32_t>(hdr_u32[1]);
        cfg.n_heads          = static_cast<int32_t>(hdr_u32[2]);
        cfg.n_layers         = static_cast<int32_t>(hdr_u32[3]);
        cfg.d_ff             = static_cast<int32_t>(hdr_u32[4]);
        cfg.d_sem            = static_cast<int32_t>(hdr_u32[5]);
        cfg.global_f         = static_cast<int32_t>(hdr_u32[6]);
        cfg.global_tokens    = static_cast<int32_t>(hdr_u32[7]);
        cfg.pooled_slots     = static_cast<int32_t>(hdr_u32[8]);
        cfg.max_active       = static_cast<int32_t>(hdr_u32[9]);
        cfg.token_f          = static_cast<int32_t>(hdr_u32[10]);
        cfg.relic_bits       = static_cast<int32_t>(hdr_u32[11]);
        cfg.max_deck_bag     = static_cast<int32_t>(hdr_u32[12]);
        cfg.max_relic_bag    = static_cast<int32_t>(hdr_u32[13]);
        cfg.max_powers       = static_cast<int32_t>(hdr_u32[14]);
        cfg.max_enemies      = static_cast<int32_t>(hdr_u32[15]);
        cfg.power_vocab      = static_cast<int32_t>(hdr_u32[16]);
        cfg.max_cands        = static_cast<int32_t>(hdr_u32[17]);
        cfg.cand_f           = static_cast<int32_t>(hdr_u32[18]);
        cfg.entity_vocab     = static_cast<int32_t>(hdr_u32[19]);
        cfg.token_type_vocab = static_cast<int32_t>(hdr_u32[20]);
        cfg.cand_sem_vocab   = static_cast<int32_t>(hdr_u32[21]);
        cfg.mile_bins        = static_cast<int32_t>(hdr_u32[22]);
        cfg.combat_bins      = static_cast<int32_t>(hdr_u32[23]);
        cfg.flags            = hdr_u32[24];
        cfg.mile_min         = hdr_f32[0];
        cfg.mile_max         = hdr_f32[1];
        cfg.combat_min       = hdr_f32[2];
        cfg.combat_max       = hdr_f32[3];

        // Strict schema & buffer-bound validation (supports both v3.0 128/192 and v3.1 160/208 checkpoints!)
        const int32_t seq_len = cfg.global_tokens + cfg.pooled_slots + cfg.max_active;
        const bool ok_global_f = (cfg.global_f == E2E_V3_GLOBAL_F || cfg.global_f == E2E_V2_GLOBAL_F);
        const bool ok_relic_b  = (cfg.relic_bits == E2E_V3_RELIC_BITS || cfg.relic_bits == E2E_V2_RELIC_BITS);
        if (cfg.version != 25 || cfg.d_model <= 0 || (cfg.d_model % 2) != 0 ||
            cfg.n_heads <= 0 || (cfg.d_model % cfg.n_heads) != 0 || cfg.n_layers <= 0 ||
            !ok_global_f || cfg.global_tokens != E2E_V3_GLOBAL_TOKENS ||
            cfg.pooled_slots != E2E_V3_POOLED_SLOTS || cfg.max_active != E2E_V3_MAX_ACTIVE ||
            seq_len != E2E_V3_SEQ_LEN || cfg.token_f != E2E_V3_TOKEN_F ||
            !ok_relic_b || cfg.max_deck_bag != E2E_V3_MAX_DECK_BAG ||
            cfg.max_relic_bag != E2E_V3_MAX_RELIC_BAG || cfg.max_powers != E2E_V3_MAX_POWERS ||
            cfg.max_enemies != E2E_V3_MAX_ENEMIES || cfg.max_cands != E2E_V3_MAX_CANDS ||
            cfg.cand_f != E2E_V3_CAND_F || cfg.mile_bins <= 0 || cfg.combat_bins <= 0) {
            return fail();
        }
        head_dim = cfg.d_model / cfg.n_heads;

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

        // 1. Global stem + global_norm
        if (!load_f32(global_fc0, G_IN, 2 * D, true)) return fail();
        if (!read_tensor_exact(fp, global_norm1_w, static_cast<size_t>(2 * D))) return fail();
        if (!load_f32(global_fc3, 2 * D, D * cfg.global_tokens, true)) return fail();
        if (!read_tensor_exact(fp, global_norm_w, static_cast<size_t>(D))) return fail();

        // 2. Active Entity stem
        if (!read_tensor_exact(fp, entity_emb, static_cast<size_t>(cfg.entity_vocab) * D)) return fail();
        if (!read_tensor_exact(fp, type_emb, static_cast<size_t>(cfg.token_type_vocab) * D)) return fail();
        if (!load_f32(feat_fc0, cfg.token_f, D, true)) return fail();
        if (!read_tensor_exact(fp, feat_norm1_w, static_cast<size_t>(D))) return fail();
        if (!load_f32(feat_fc3, D, D, true)) return fail();
        if (!read_tensor_exact(fp, token_norm_w, static_cast<size_t>(D))) return fail();

        // 3. 5 Mean-Pooled Bag Slots
        if (!read_tensor_exact(fp, deck_upg_emb, static_cast<size_t>(2) * D)) return fail();
        if (!read_tensor_exact(fp, deck_ench_emb, static_cast<size_t>(24) * D)) return fail();
        if (!read_tensor_exact(fp, pool_slot_emb, static_cast<size_t>(cfg.pooled_slots) * D)) return fail();
        if (!read_tensor_exact(fp, pool_count_w, static_cast<size_t>(D))) return fail();
        if (!read_tensor_exact(fp, pool_count_b, static_cast<size_t>(D))) return fail();
        if (!read_tensor_exact(fp, pool_norm_w, static_cast<size_t>(D))) return fail();

        // 4. Optional PowerAttachmentEncoder
        if (cfg.use_power_attach()) {
            if (!read_tensor_exact(fp, power_id_emb, static_cast<size_t>(cfg.power_vocab) * D)) return fail();
            if (!read_tensor_exact(fp, power_amt_w, static_cast<size_t>(2 * D) * 3)) return fail();
            if (!read_tensor_exact(fp, power_amt_b, static_cast<size_t>(2 * D))) return fail();
        } else {
            power_id_emb.clear();
            power_amt_w.clear();
            power_amt_b.clear();
        }

        // 5. Optional non-equivariant positional embeddings
        if (!cfg.use_pos_equivariant()) {
            if (!read_tensor_exact(fp, seq_pos_emb, static_cast<size_t>(seq_len) * D)) return fail();
            if (!read_tensor_exact(fp, cand_pos_emb, static_cast<size_t>(cfg.max_cands) * DSEM)) return fail();
        } else {
            seq_pos_emb.clear();
            cand_pos_emb.clear();
        }

        // 6. Transformer blocks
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

        // 7. Final norm
        if (!read_tensor_exact(fp, final_norm_w, static_cast<size_t>(D))) return fail();

        // 8. Multi-Query Cross-Attention Pooling (precompute q_proj(queries) once!)
        if (!read_tensor_exact(fp, mq_queries, static_cast<size_t>(5) * D)) return fail();
        PackedLinearF32 mq_q_proj;
        if (!load_f32(mq_q_proj, D, D, false)) return fail();
        mq_q_precomp.resize(static_cast<size_t>(5) * D);
        run_linear_f32_mt<false, false>(mq_queries.data(), 5, mq_q_proj, mq_q_precomp.data(), D, false);

        if (!load_f32(mq_kv_proj, D, 2 * D, false)) return fail();
        if (!load_f32(mq_out_proj, D, D, false)) return fail();
        if (!read_tensor_exact(fp, mq_norm_w, static_cast<size_t>(D))) return fail();

        // 9. Candidate pointer scorers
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

        // 10. 3 Decoupled Value Heads (exact has_priv=0 sliced fc0)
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

    // Helper: accumulate FiLM-modulated PowerAttachmentEncoder sum over P power slots into dst[0..D-1]
    inline void accum_power_attachment(
        const int16_t* ids, const int16_t* amts, int32_t P, float* dst) const noexcept
    {
        const int32_t D = cfg.d_model;
        const float* pw = power_amt_w.data();
        const float* pb = power_amt_b.data();
        for (int32_t pi = 0; pi < P; ++pi) {
            int32_t id = std::clamp<int32_t>(ids[pi], 0, cfg.power_vocab - 1);
            if (id == 0) continue;
            float af = static_cast<float>(amts[pi]);
            float f0 = (af > 0.0f) ? 1.0f : ((af < 0.0f) ? -1.0f : 0.0f);
            float f1 = std::log1p(std::fabs(af));
            float f2 = std::clamp(af * 0.1f, -5.0f, 5.0f);
            const float* pe = power_id_emb.data() + static_cast<size_t>(id) * D;
            for (int32_t j = 0; j < D; ++j) {
                const float* wg = pw + static_cast<size_t>(j) * 3;
                const float* ws = pw + static_cast<size_t>(D + j) * 3;
                float gate = wg[0] * f0 + wg[1] * f1 + wg[2] * f2 + pb[j];
                float shift = ws[0] * f0 + ws[1] * f1 + ws[2] * f2 + pb[D + j];
                dst[j] += pe[j] * (1.0f + std::tanh(gate)) + shift;
            }
        }
    }

    // Batched forward pass matching E2Ev3EntityTransformer::forward(..., has_priv=0) + expected_values!
    void forward_batch(
        int32_t B,
        const float* globals,         // [B, 128]
        const float* relics,          // [B, 192]
        const int32_t* act_types,     // [B, 41]
        const int32_t* act_eids,      // [B, 41]
        const float* act_feats,       // [B, 41, 24]
        const int32_t* deck_eids,     // [B, 48]
        const uint8_t* deck_counts,   // [B, 48, 3]
        const uint8_t* deck_meta,     // [B, 48, 2]
        const int32_t* relic_eids,    // [B, 40]
        const int16_t* p_pwr_ids,     // [B, 20]
        const int16_t* p_pwr_amts,    // [B, 20]
        const uint8_t* e_pwr_tok,     // [B, 6]
        const int16_t* e_pwr_ids,     // [B, 6, 20]
        const int16_t* e_pwr_amts,    // [B, 6, 20]
        const uint8_t* cand_mask,     // [B, 64]
        const int16_t* cand_src,      // [B, 64]
        const int16_t* cand_dst,      // [B, 64]
        const int16_t* cand_sem,      // [B, 64]
        const float* cand_feats,      // [B, 64, 16]
        const uint8_t* is_macro,      // [B]
        float* out_logits,            // [B, 64]
        float* out_v_win,             // [B]
        float* out_v_mile,            // [B]
        float* out_v_combat,          // [B]
        E2Ev3NetScratch& sc,
        bool use_mt = true,
        float* out_v_win_logit = nullptr) const
    {
        if (!loaded || B <= 0) return;

        const int32_t D = cfg.d_model;
        const int32_t H = cfg.n_heads;
        const int32_t HD = head_dim;
        const int32_t DFF = cfg.d_ff;
        const int32_t DSEM = cfg.d_sem;
        const int32_t G_TOK = cfg.global_tokens;   // 2
        const int32_t P_SLOTS = cfg.pooled_slots;  // 5
        const int32_t A_MAX = cfg.max_active;      // 41
        const int32_t S_FULL = G_TOK + P_SLOTS + A_MAX; // 48
        const int32_t M_CAND = cfg.max_cands;      // 64
        const int32_t G_IN = cfg.global_f + cfg.relic_bits;
        const int32_t SCORER_IN = 3 * D + DSEM + cfg.cand_f;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

        const bool use_pwr = cfg.use_power_attach();
        const bool use_boss = cfg.use_boss_preview();
        const bool use_psplit = cfg.use_pile_split();
        const bool use_1ply = cfg.use_conseq_1ply();
        const bool use_equiv = cfg.use_pos_equivariant();

        // 1. Count active tokens (2 global + valid pooled slots + valid active tokens) & candidates
        int32_t total_toks = 0;
        int32_t total_a_toks = 0;
        int32_t total_c_cands = 0;
        int32_t total_m_cands = 0;
        for (int32_t b = 0; b < B; ++b) {
            total_toks += G_TOK;
            const bool macro = (is_macro[b] != 0);

            // Check which of the 5 pooled slots have count > 0.5
            float w_sum[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const uint8_t* dc_b = deck_counts + static_cast<size_t>(b) * cfg.max_deck_bag * 3;
            for (int32_t i = 0; i < cfg.max_deck_bag; ++i) {
                float c0 = static_cast<float>(dc_b[i * 3 + 0]);
                float c1 = static_cast<float>(dc_b[i * 3 + 1]);
                float c2 = static_cast<float>(dc_b[i * 3 + 2]);
                if (!macro && use_psplit) {
                    w_sum[0] += c0;
                    w_sum[1] += c1;
                    w_sum[2] += c2;
                }
                w_sum[3] += (c0 + c1 + c2);
            }
            const int32_t* re_b = relic_eids + static_cast<size_t>(b) * cfg.max_relic_bag;
            for (int32_t i = 0; i < cfg.max_relic_bag; ++i) {
                if (re_b[i] != 0) w_sum[4] += 1.0f;
            }
            for (int32_t s = 0; s < P_SLOTS; ++s) {
                if (w_sum[s] > 0.5f) total_toks++;
            }

            const int32_t* at_b = act_types + static_cast<size_t>(b) * A_MAX;
            for (int32_t t = 0; t < A_MAX; ++t) {
                int32_t tt = at_b[t];
                if (tt != 0 && (use_boss || tt != 10)) {
                    total_toks++;
                    total_a_toks++;
                }
            }

            const uint8_t* cm = cand_mask + static_cast<size_t>(b) * M_CAND;
            for (int32_t c = 0; c < M_CAND; ++c) {
                if (cm[c] != 0) {
                    if (macro) total_m_cands++;
                    else total_c_cands++;
                }
            }
        }
        sc.ensure(B, total_toks, std::max(total_c_cands, total_m_cands), cfg);

        // 2. Build compaction maps, gather global inputs, gather active feat_enc inputs
        int32_t tok_cur = 0;
        int32_t a_cur = 0;
        for (int32_t b = 0; b < B; ++b) {
            const bool macro = (is_macro[b] != 0);
            float* gi = sc.g_in.data() + static_cast<size_t>(b) * G_IN;
            std::memcpy(gi, globals + static_cast<size_t>(b) * cfg.global_f, sizeof(float) * cfg.global_f);
            if (!use_psplit && !macro) {
                std::memset(gi + 104, 0, sizeof(float) * 12);
            }
            std::memcpy(gi + cfg.global_f, relics + static_cast<size_t>(b) * cfg.relic_bits, sizeof(float) * cfg.relic_bits);

            sc.leaf_tok_off[b] = tok_cur;
            int32_t* o2c = sc.orig_to_comp.data() + static_cast<size_t>(b) * S_FULL;
            std::memset(o2c, 0, sizeof(int32_t) * S_FULL);
            for (int32_t g = 0; g < G_TOK; ++g) o2c[g] = g;
            int32_t local_cnt = G_TOK;

            // Assign compacted indices to non-empty pooled slots [2..6]
            float w_sum[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const uint8_t* dc_b = deck_counts + static_cast<size_t>(b) * cfg.max_deck_bag * 3;
            for (int32_t i = 0; i < cfg.max_deck_bag; ++i) {
                float c0 = static_cast<float>(dc_b[i * 3 + 0]);
                float c1 = static_cast<float>(dc_b[i * 3 + 1]);
                float c2 = static_cast<float>(dc_b[i * 3 + 2]);
                if (!macro && use_psplit) {
                    w_sum[0] += c0;
                    w_sum[1] += c1;
                    w_sum[2] += c2;
                }
                w_sum[3] += (c0 + c1 + c2);
            }
            const int32_t* re_b = relic_eids + static_cast<size_t>(b) * cfg.max_relic_bag;
            for (int32_t i = 0; i < cfg.max_relic_bag; ++i) {
                if (re_b[i] != 0) w_sum[4] += 1.0f;
            }
            for (int32_t s = 0; s < P_SLOTS; ++s) {
                if (w_sum[s] > 0.5f) {
                    o2c[G_TOK + s] = local_cnt++;
                }
            }

            // Assign compacted indices to valid active tokens [7..47]
            const int32_t* at_b = act_types + static_cast<size_t>(b) * A_MAX;
            const float* af_b = act_feats + static_cast<size_t>(b) * A_MAX * cfg.token_f;
            for (int32_t t = 0; t < A_MAX; ++t) {
                int32_t tt = at_b[t];
                if (tt != 0 && (use_boss || tt != 10)) {
                    o2c[G_TOK + P_SLOTS + t] = local_cnt++;
                    sc.active_e_b[a_cur] = b;
                    sc.active_e_t[a_cur] = t;
                    std::memcpy(
                        sc.feat_in.data() + static_cast<size_t>(a_cur) * cfg.token_f,
                        af_b + static_cast<size_t>(t) * cfg.token_f,
                        sizeof(float) * cfg.token_f);
                    a_cur++;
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

        // 4. Active entity feat_enc: Linear -> RMSNorm -> SiLU -> Linear
        if (total_a_toks > 0) {
            run_linear_f32_mt<false, false>(sc.feat_in.data(), total_a_toks, feat_fc0, sc.feat_mid.data(), D, use_mt);
            rmsnorm_batch(sc.feat_mid.data(), total_a_toks, D, feat_norm1_w.data(), sc.feat_mid.data());
            silu_inplace(sc.feat_mid.data(), total_a_toks * D);
            run_linear_f32_mt<false, false>(sc.feat_mid.data(), total_a_toks, feat_fc3, sc.feat_out.data(), D, use_mt);
        }

        // 5. Assemble compacted sequence: Global (+ Player Powers) + 5 Pooled Bags + Active (+ Enemy Powers)
        if (use_pwr) {
            std::memset(sc.pwr_tmp.data(), 0, sizeof(float) * static_cast<size_t>(B) * A_MAX * D);
        }

        for (int32_t b = 0; b < B; ++b) {
            const bool macro = (is_macro[b] != 0);
            const int32_t off = sc.leaf_tok_off[b];
            const int32_t* o2c = sc.orig_to_comp.data() + static_cast<size_t>(b) * S_FULL;

            // 5a. Global tokens [0, 1] + Player PowerAttachment -> global_norm
            float* g0_dst = sc.seq.data() + static_cast<size_t>(off + 0) * D;
            float* g1_dst = sc.seq.data() + static_cast<size_t>(off + 1) * D;
            std::memcpy(g0_dst, sc.g_out.data() + static_cast<size_t>(b * G_TOK + 0) * D, sizeof(float) * D);
            std::memcpy(g1_dst, sc.g_out.data() + static_cast<size_t>(b * G_TOK + 1) * D, sizeof(float) * D);

            if (use_pwr) {
                accum_power_attachment(
                    p_pwr_ids + static_cast<size_t>(b) * cfg.max_powers,
                    p_pwr_amts + static_cast<size_t>(b) * cfg.max_powers,
                    cfg.max_powers, g0_dst);

                // Also precompute Enemy PowerAttachments onto their active token slots
                const uint8_t* et_b = e_pwr_tok + static_cast<size_t>(b) * cfg.max_enemies;
                const int16_t* ei_b = e_pwr_ids + static_cast<size_t>(b) * cfg.max_enemies * cfg.max_powers;
                const int16_t* ea_b = e_pwr_amts + static_cast<size_t>(b) * cfg.max_enemies * cfg.max_powers;
                float* pwr_b = sc.pwr_tmp.data() + static_cast<size_t>(b) * A_MAX * D;
                for (int32_t m = 0; m < cfg.max_enemies; ++m) {
                    if (et_b[m] < static_cast<uint8_t>(A_MAX)) {
                        accum_power_attachment(
                            ei_b + static_cast<size_t>(m) * cfg.max_powers,
                            ea_b + static_cast<size_t>(m) * cfg.max_powers,
                            cfg.max_powers,
                            pwr_b + static_cast<size_t>(et_b[m]) * D);
                    }
                }
            }
            rmsnorm_batch(g0_dst, 1, D, global_norm_w.data(), g0_dst);
            rmsnorm_batch(g1_dst, 1, D, global_norm_w.data(), g1_dst);
            if (!use_equiv) {
                const float* sp0 = seq_pos_emb.data() + 0 * D;
                const float* sp1 = seq_pos_emb.data() + 1 * D;
                for (int32_t j = 0; j < D; ++j) { g0_dst[j] += sp0[j]; g1_dst[j] += sp1[j]; }
            }

            // 5b. 5 Mean-Pooled Bag Slots [2..6]
            float* pa = sc.pool_accum.data();
            std::memset(pa, 0, sizeof(float) * static_cast<size_t>(P_SLOTS) * D);
            float w_sum[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            const int32_t* de_b = deck_eids + static_cast<size_t>(b) * cfg.max_deck_bag;
            const uint8_t* dc_b = deck_counts + static_cast<size_t>(b) * cfg.max_deck_bag * 3;
            const uint8_t* dm_b = deck_meta + static_cast<size_t>(b) * cfg.max_deck_bag * 2;
            for (int32_t i = 0; i < cfg.max_deck_bag; ++i) {
                float c0 = static_cast<float>(dc_b[i * 3 + 0]);
                float c1 = static_cast<float>(dc_b[i * 3 + 1]);
                float c2 = static_cast<float>(dc_b[i * 3 + 2]);
                float wf = c0 + c1 + c2;
                if (wf == 0.0f) continue;

                int32_t eid = std::clamp<int32_t>(de_b[i], 0, cfg.entity_vocab - 1);
                int32_t upg = std::clamp<int32_t>(dm_b[i * 2 + 0], 0, 1);
                int32_t enc = std::clamp<int32_t>(dm_b[i * 2 + 1], 0, 23);
                const float* ee = entity_emb.data() + static_cast<size_t>(eid) * D;
                const float* ue = deck_upg_emb.data() + static_cast<size_t>(upg) * D;
                const float* ce = deck_ench_emb.data() + static_cast<size_t>(enc) * D;

                float* p3 = pa + 3 * D;
                w_sum[3] += wf;
                if (!macro && use_psplit) {
                    w_sum[0] += c0;
                    w_sum[1] += c1;
                    w_sum[2] += c2;
                    float* p0 = pa + 0 * D;
                    float* p1 = pa + 1 * D;
                    float* p2 = pa + 2 * D;
                    for (int32_t j = 0; j < D; ++j) {
                        float v = ee[j] + ue[j] + ce[j];
                        if (c0 > 0.0f) p0[j] += c0 * v;
                        if (c1 > 0.0f) p1[j] += c1 * v;
                        if (c2 > 0.0f) p2[j] += c2 * v;
                        p3[j] += wf * v;
                    }
                } else {
                    for (int32_t j = 0; j < D; ++j) {
                        p3[j] += wf * (ee[j] + ue[j] + ce[j]);
                    }
                }
            }

            const int32_t* re_b = relic_eids + static_cast<size_t>(b) * cfg.max_relic_bag;
            float* p4 = pa + 4 * D;
            for (int32_t i = 0; i < cfg.max_relic_bag; ++i) {
                if (re_b[i] == 0) continue;
                int32_t eid = std::clamp<int32_t>(re_b[i], 0, cfg.entity_vocab - 1);
                const float* ee = entity_emb.data() + static_cast<size_t>(eid) * D;
                w_sum[4] += 1.0f;
                for (int32_t j = 0; j < D; ++j) p4[j] += ee[j];
            }

            for (int32_t s = 0; s < P_SLOTS; ++s) {
                if (w_sum[s] <= 0.5f) continue;
                const int32_t local_pos = o2c[G_TOK + s];
                float* dst = sc.seq.data() + static_cast<size_t>(off + local_pos) * D;
                const float* src_p = pa + static_cast<size_t>(s) * D;
                const float inv_w = 1.0f / std::max(w_sum[s], 1e-6f);
                const float lcnt = std::log1p(w_sum[s]);
                const float* se = pool_slot_emb.data() + static_cast<size_t>(s) * D;
                for (int32_t j = 0; j < D; ++j) {
                    dst[j] = src_p[j] * inv_w + se[j] + (pool_count_w[j] * lcnt + pool_count_b[j]);
                }
                rmsnorm_batch(dst, 1, D, pool_norm_w.data(), dst);
                if (!use_equiv) {
                    const float* sp = seq_pos_emb.data() + static_cast<size_t>(G_TOK + s) * D;
                    for (int32_t j = 0; j < D; ++j) dst[j] += sp[j];
                }
            }
        }

        // 5c. Active entity tokens [7..47]
        for (int32_t idx = 0; idx < total_a_toks; ++idx) {
            const int32_t b = sc.active_e_b[idx];
            const int32_t t = sc.active_e_t[idx];
            const int32_t eid = std::clamp<int32_t>(act_eids[static_cast<size_t>(b) * A_MAX + t], 0, cfg.entity_vocab - 1);
            const int32_t tid = std::clamp<int32_t>(act_types[static_cast<size_t>(b) * A_MAX + t], 0, cfg.token_type_vocab - 1);
            const int32_t orig_pos = G_TOK + P_SLOTS + t;
            const int32_t local_pos = sc.orig_to_comp[static_cast<size_t>(b) * S_FULL + orig_pos];
            float* dst = sc.seq.data() + static_cast<size_t>(sc.leaf_tok_off[b] + local_pos) * D;
            const float* ee = entity_emb.data() + static_cast<size_t>(eid) * D;
            const float* te = type_emb.data() + static_cast<size_t>(tid) * D;
            const float* fe = sc.feat_out.data() + static_cast<size_t>(idx) * D;
            if (use_pwr) {
                const float* ep = sc.pwr_tmp.data() + (static_cast<size_t>(b) * A_MAX + t) * D;
                for (int32_t j = 0; j < D; ++j) dst[j] = ee[j] + te[j] + fe[j] + ep[j];
            } else {
                for (int32_t j = 0; j < D; ++j) dst[j] = ee[j] + te[j] + fe[j];
            }
            rmsnorm_batch(dst, 1, D, token_norm_w.data(), dst);
            if (!use_equiv) {
                const float* sp = seq_pos_emb.data() + static_cast<size_t>(orig_pos) * D;
                for (int32_t j = 0; j < D; ++j) dst[j] += sp[j];
            }
        }

        // 6. L Transformer Pre-LN RMSNorm + SDPA + SwiGLU blocks (native T <= 48!)
        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            const auto& blk = blocks[static_cast<size_t>(l)];

            rmsnorm_batch(sc.seq.data(), total_toks, D, blk.norm1_w.data(), sc.norm_buf.data());
            if (use_int8) {
                quantize_rows_u8_avx2(sc.norm_buf.data(), total_toks, D, sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data());
                run_linear_i8_mt<false, false>(sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data(), total_toks, blk.qkv_i8, sc.qkv.data(), 3 * D, use_mt);
            } else {
                run_linear_f32_mt<false, false>(sc.norm_buf.data(), total_toks, blk.qkv_f32, sc.qkv.data(), 3 * D, use_mt);
            }

            auto run_attn_b = [&](int32_t b) {
                const int32_t off = sc.leaf_tok_off[b];
                const int32_t cnt = sc.leaf_tok_cnt[b];
                const float* qkv_b = sc.qkv.data() + static_cast<size_t>(off) * (3 * D);
                float* ao_b = sc.attn_out.data() + static_cast<size_t>(off) * D;

                float scores[E2E_V3_SEQ_LEN];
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

            if (use_int8) {
                quantize_rows_u8_avx2(sc.attn_out.data(), total_toks, D, sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data());
                run_linear_i8_mt<true, false>(sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data(), total_toks, blk.proj_i8, sc.seq.data(), D, use_mt);
            } else {
                run_linear_f32_mt<true, false>(sc.attn_out.data(), total_toks, blk.proj_f32, sc.seq.data(), D, use_mt);
            }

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

        // 7. Final RMSNorm
        rmsnorm_batch(sc.seq.data(), total_toks, D, final_norm_w.data(), sc.seq.data());

        // 8. Multi-Query Cross-Attention Pooling (5 learned queries)
        run_linear_f32_mt<false, false>(sc.seq.data(), total_toks, mq_kv_proj, sc.mq_kv.data(), 2 * D, use_mt);
        auto run_mq_b = [&](int32_t b) {
            const int32_t off = sc.leaf_tok_off[b];
            const int32_t cnt = sc.leaf_tok_cnt[b];
            const float* kv_b = sc.mq_kv.data() + static_cast<size_t>(off) * (2 * D);
            float* y_b = sc.mq_y.data() + static_cast<size_t>(b) * (5 * D);

            float scores[E2E_V3_SEQ_LEN];
            for (int32_t h = 0; h < H; ++h) {
                const int32_t h_off = h * HD;
                for (int32_t qi_idx = 0; qi_idx < 5; ++qi_idx) {
                    const float* qi = mq_q_precomp.data() + static_cast<size_t>(qi_idx) * D + h_off;
                    float max_s = -1e30f;
                    for (int32_t j = 0; j < cnt; ++j) {
                        const float* kj = kv_b + static_cast<size_t>(j) * (2 * D) + h_off;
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
                    float* out_q = y_b + static_cast<size_t>(qi_idx) * D + h_off;
                    std::memset(out_q, 0, sizeof(float) * HD);
                    for (int32_t j = 0; j < cnt; ++j) {
                        const float w = scores[j] * inv_e;
                        const float* vj = kv_b + static_cast<size_t>(j) * (2 * D) + D + h_off;
#if defined(__AVX2__)
                        const __m256 vw = _mm256_set1_ps(w);
                        int32_t d = 0;
                        for (; d + 7 < HD; d += 8) {
                            __m256 cur = _mm256_loadu_ps(out_q + d);
                            cur = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj + d), cur);
                            _mm256_storeu_ps(out_q + d, cur);
                        }
                        for (; d < HD; ++d) out_q[d] += w * vj[d];
#else
                        for (int32_t d = 0; d < HD; ++d) out_q[d] += w * vj[d];
#endif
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

        // 9. Entity-Conditioned Candidate Pointer Scoring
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
                if (!use_equiv) {
                    const float* cp = cand_pos_emb.data() + static_cast<size_t>(c) * DSEM;
                    for (int32_t j = 0; j < DSEM; ++j) dst_row[3 * D + j] = e_sem[j] + cp[j];
                } else {
                    std::memcpy(dst_row + 3 * D, e_sem, sizeof(float) * DSEM);
                }
                if (!use_1ply && !macro) {
                    std::memset(dst_row + 3 * D + DSEM, 0, sizeof(float) * cfg.cand_f);
                } else {
                    std::memcpy(dst_row + 3 * D + DSEM, cf, sizeof(float) * cfg.cand_f);
                }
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

        // 10. 3 Decoupled Value Heads (exact has_priv=0 sliced fc0)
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

        eval_twohot(v_mile_head, 3, 0, cfg.mile_bins, mile_support.data(), out_v_mile);
        eval_twohot(v_combat_head, 4, 1, cfg.combat_bins, combat_support.data(), out_v_combat);
    }
};

} // namespace sts2
