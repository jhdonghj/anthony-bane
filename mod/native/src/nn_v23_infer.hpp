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

#include "obs_encoder.hpp"
#include "combat_net.hpp"

namespace sts2 {

// Persistent 64-byte aligned scratch workspace for CombatNetV23 (zero heap allocations per eval).
// Safe for 24-thread C++ IS-MCTS when each thread owns a scratch (or uses thread_local in forward()).
struct CombatNetV23Scratch {
    int32_t max_batch = 0;

    // Core 17-token backbone buffers
    AlignedFloatBuf hand_in, enemy_in;
    AlignedFloatBuf global_out, hand_out, enemy_out;
    AlignedFloatBuf seq, norm_buf, qkv, attn_out, ff_mid;
    AlignedU8Buf    q_u8;
    AlignedFloatBuf q_scale, q_min;

    AlignedFloatBuf cls_buf, active_h, active_e;
    AlignedFloatBuf hq, hunary, ek, k_self, end_out, extra_out, val_mid;

    // 128-dim Relic gate + Pile bag + Cross-attention buffers
    AlignedFloatBuf relic_in, relic_mid, relic_out;
    AlignedFloatBuf draw_pool, disc_pool, draw_tok, disc_tok;
    AlignedFloatBuf pile_kv_in, pile_k, pile_v;
    AlignedFloatBuf pile_q_in, pile_q, pile_ao, pile_xout;

    // v2.3 Cost-conditioned Potion module buffers (MAX_POTIONS = 5)
    AlignedFloatBuf pot_in, pot_tok, pot_mean, pot_cls_delta;
    AlignedFloatBuf pot_cls_in, pot_from_cls, pot_ctx, pot_q, pot_unary;

    // v2.3 Modal Choice buffers (choice_mode_proj, hand choice head, non-hand candidate-card head)
    AlignedFloatBuf cm_in, cm_delta;
    AlignedFloatBuf choice_in, choice_mid, choice_out;
    AlignedFloatBuf cc_cls_in, cc_q, cc_in, cc_mid, cc_tok, cc_unary;

    // Compact indexing metadata
    std::vector<int32_t> leaf_tok_off, leaf_tok_cnt, leaf_h_cnt, leaf_e_cnt;
    std::vector<int32_t> h_slot_idx, e_slot_idx;
    std::vector<int32_t> relic_batch_idx;
    std::vector<uint8_t> has_draw, has_disc;
    std::vector<int32_t> draw_row, disc_row, draw_kv_idx, disc_kv_idx;
    std::vector<int32_t> leaf_q_off, leaf_xattn_off;
    std::vector<int32_t> leaf_p_cnt, p_slot_idx, pot_batch_idx;
    std::vector<int32_t> cm_batch_idx;
    std::vector<int32_t> ch_batch_idx, ch_slot_idx;
    std::vector<uint8_t> ch_is_remove;
    std::vector<int32_t> cc_batch_idx;

    void ensure(int32_t B, int32_t D) {
        if (B <= max_batch) return;
        max_batch = B;
        const int32_t max_toks = B * (1 + MAX_HAND + MAX_ENEMIES); // B * 17

        hand_in.resize(static_cast<size_t>(B) * MAX_HAND * (64 + OBS_HAND_F));
        enemy_in.resize(static_cast<size_t>(B) * MAX_ENEMIES * (64 + OBS_ENEMY_F));
        global_out.resize(static_cast<size_t>(B) * D);
        hand_out.resize(static_cast<size_t>(B) * MAX_HAND * D);
        enemy_out.resize(static_cast<size_t>(B) * MAX_ENEMIES * D);

        seq.resize(static_cast<size_t>(max_toks) * D);
        norm_buf.resize(static_cast<size_t>(max_toks) * D);
        qkv.resize(static_cast<size_t>(max_toks) * 3 * D);
        attn_out.resize(static_cast<size_t>(max_toks) * D);
        ff_mid.resize(static_cast<size_t>(max_toks) * 4 * D);
        q_u8.resize(static_cast<size_t>(max_toks) * 4 * D);
        q_scale.resize(max_toks);
        q_min.resize(max_toks);

        cls_buf.resize(static_cast<size_t>(B) * D);
        active_h.resize(static_cast<size_t>(B) * MAX_HAND * D);
        active_e.resize(static_cast<size_t>(B) * MAX_ENEMIES * D);
        hq.resize(static_cast<size_t>(B) * MAX_HAND * D);
        hunary.resize(static_cast<size_t>(B) * MAX_HAND);
        ek.resize(static_cast<size_t>(B) * MAX_ENEMIES * D);
        k_self.resize(static_cast<size_t>(B) * D);
        end_out.resize(B);
        extra_out.resize(static_cast<size_t>(B) * 39);
        val_mid.resize(static_cast<size_t>(B) * D);

        relic_in.resize(static_cast<size_t>(B) * RELIC_OBS_DIM_V23);
        relic_mid.resize(static_cast<size_t>(B) * 128);
        relic_out.resize(static_cast<size_t>(B) * D);

        draw_pool.resize(static_cast<size_t>(B) * 256);
        disc_pool.resize(static_cast<size_t>(B) * 256);
        draw_tok.resize(static_cast<size_t>(B) * D);
        disc_tok.resize(static_cast<size_t>(B) * D);
        pile_kv_in.resize(static_cast<size_t>(B) * 2 * D);
        pile_k.resize(static_cast<size_t>(B) * 2 * D);
        pile_v.resize(static_cast<size_t>(B) * 2 * D);
        pile_q_in.resize(static_cast<size_t>(max_toks) * D);
        pile_q.resize(static_cast<size_t>(max_toks) * D);
        pile_ao.resize(static_cast<size_t>(max_toks) * D);
        pile_xout.resize(static_cast<size_t>(max_toks) * D);

        pot_in.resize(static_cast<size_t>(B) * MAX_POTIONS * (32 + POTION_OBS_F));
        pot_tok.resize(static_cast<size_t>(B) * MAX_POTIONS * D);
        pot_mean.resize(static_cast<size_t>(B) * D);
        pot_cls_delta.resize(static_cast<size_t>(B) * D);
        pot_cls_in.resize(static_cast<size_t>(B) * D);
        pot_from_cls.resize(static_cast<size_t>(B) * D);
        pot_ctx.resize(static_cast<size_t>(B) * MAX_POTIONS * D);
        pot_q.resize(static_cast<size_t>(B) * MAX_POTIONS * D);
        pot_unary.resize(static_cast<size_t>(B) * MAX_POTIONS);

        cm_in.resize(static_cast<size_t>(B) * NUM_CHOICE_MODES);
        cm_delta.resize(static_cast<size_t>(B) * D);
        choice_in.resize(static_cast<size_t>(B) * MAX_HAND * 2 * D);
        choice_mid.resize(static_cast<size_t>(B) * MAX_HAND * D);
        choice_out.resize(static_cast<size_t>(B) * MAX_HAND * 2);

        cc_cls_in.resize(static_cast<size_t>(B) * D);
        cc_q.resize(static_cast<size_t>(B) * D);
        cc_in.resize(static_cast<size_t>(B) * MAX_CHOICE_CANDS * (64 + 14 + 1));
        cc_mid.resize(static_cast<size_t>(B) * MAX_CHOICE_CANDS * D);
        cc_tok.resize(static_cast<size_t>(B) * MAX_CHOICE_CANDS * D);
        cc_unary.resize(static_cast<size_t>(B) * MAX_CHOICE_CANDS);

        leaf_tok_off.resize(B + 1);
        leaf_tok_cnt.resize(B);
        leaf_h_cnt.resize(B);
        leaf_e_cnt.resize(B);
        h_slot_idx.resize(static_cast<size_t>(B) * MAX_HAND);
        e_slot_idx.resize(static_cast<size_t>(B) * MAX_ENEMIES);
        relic_batch_idx.resize(B);
        has_draw.resize(B);
        has_disc.resize(B);
        draw_row.resize(B);
        disc_row.resize(B);
        draw_kv_idx.resize(B);
        disc_kv_idx.resize(B);
        leaf_q_off.resize(B);
        leaf_xattn_off.resize(B);
        leaf_p_cnt.resize(B);
        p_slot_idx.resize(static_cast<size_t>(B) * MAX_POTIONS);
        pot_batch_idx.resize(B);
        cm_batch_idx.resize(B);
        ch_batch_idx.resize(static_cast<size_t>(B) * MAX_HAND);
        ch_slot_idx.resize(static_cast<size_t>(B) * MAX_HAND);
        ch_is_remove.resize(static_cast<size_t>(B) * MAX_HAND);
        cc_batch_idx.resize(B);
    }
};

// Native C++20 AVX-VNNI / AVX2 Hybrid INT8/FP32 Inference Engine for CombatAgentV23 (STSN v23).
// - 4 Transformer layers + pile_xattn Q/Out: per-channel INT8 weights x dynamic per-token UINT8 activations
//   using hardware _mm256_dpbusd_epi32 (~3.5MB fits in L2 cache, <0.25ms/eval single-threaded).
// - All token projections, 128-dim relic gate, pile bag LUT, 5-slot potion module, modal choice heads,
//   bilinear policy heads, and value head: exact FP32 (zero quantization drift on policy/value heads).
struct CombatNetV23 {
    int32_t version = 23;
    int32_t d_model = 256;
    int32_t nhead = 8;
    int32_t head_dim = 32;
    int32_t ff_dim = 1024;
    int32_t num_layers = 4;
    int32_t num_cards = 0;
    int32_t num_monsters = 0;

    // v2.2-inherited extension dimensions
    int32_t static_card_f = 14;
    int32_t relic_obs_dim = RELIC_OBS_DIM_V23; // 128
    int32_t pile_emb_dim = 32;

    // v2.3 extension dimensions
    int32_t num_potions = 0;
    int32_t potion_emb_dim = 32;
    int32_t potion_obs_f = POTION_OBS_F;       // 4
    int32_t num_choice_modes = NUM_CHOICE_MODES; // 11
    int32_t max_choice_cands = MAX_CHOICE_CANDS; // 16

    // Core backbone & base heads
    std::vector<float> card_emb, mon_emb, type_emb;
    PackedLinearF32 hand_proj, enemy_proj, global_proj;
    std::vector<CombatNetLayer> layers;
    std::vector<float> norm_w, norm_b;
    PackedLinearF32 end_head, hand_q, enemy_k, hand_unary, extra_head, val0, val2;

    // 128-dim Relic + Ascension + Live Power gate (bias-free)
    PackedLinearF32 relic_proj0, relic_proj2;
    float relic_gate_tanh = 0.0f;

    // Frozen static_card_meta (retained for choice_cand_proj) + precomputed exact FP32 pile bag LUT
    std::vector<float> static_card_meta;
    AlignedFloatBuf pile_card_lut; // [(num_cards * 2), 128]
    PackedLinearF32 draw_tok_proj, disc_tok_proj;
    std::vector<float> draw_tok_ln_w, draw_tok_ln_b;
    std::vector<float> disc_tok_ln_w, disc_tok_ln_b;
    std::vector<float> pile_type_emb;

    // Post-encoder residual gated pile cross-attention
    std::vector<float> pile_q_norm_w, pile_q_norm_b;
    PackedLinearI8  pile_xattn_q;
    PackedLinearF32 pile_xattn_k, pile_xattn_v;
    PackedLinearI8  pile_xattn_out;
    float pile_gate_tanh[3] = {0.0f, 0.0f, 0.0f};

    // 2-Channel equivariant hand-token choice head
    PackedLinearF32 choice_hand_0, choice_hand_2;

    // v2.3 Cost-conditioned potion token module & 5-slot bilinear potion head
    std::vector<float> potion_emb;
    PackedLinearF32 potion_proj;
    PackedLinearF32 potion_cls_gate; // bias-free
    bool potion_cls_gate_nonzero = false;
    PackedLinearF32 potion_from_cls;
    std::vector<float> potion_ctx_norm_w, potion_ctx_norm_b;
    PackedLinearF32 potion_q, potion_unary;

    // v2.3 Modal choice mode injection + non-hand equivariant candidate-card head
    PackedLinearF32 choice_mode_proj; // bias-free
    bool choice_mode_proj_nonzero = false;
    PackedLinearF32 choice_cand_proj0, choice_cand_proj2;
    PackedLinearF32 choice_cand_q, choice_cand_unary;

    bool loaded = false;

    static bool read_tensor_exact(FILE* fp, std::vector<float>& out, size_t expected_numel) {
        uint32_t n = 0;
        if (std::fread(&n, 4, 1, fp) != 1) return false;
        if (static_cast<size_t>(n) != expected_numel) return false;
        out.resize(n);
        if (n > 0 && std::fread(out.data(), 4, n, fp) != n) return false;
        return true;
    }

    static bool any_nonzero(const std::vector<float>& v) noexcept {
        for (float x : v) {
            if (x != 0.0f) return true;
        }
        return false;
    }

    static inline float exact_gelu_scalar(float x) noexcept {
        return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475f));
    }

    bool load_bin(const char* path) { return load_from_file(path); }

    bool load_from_file(const char* path) {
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
        uint32_t hdr[6] = {};
        if (std::fread(magic, 1, 4, fp) != 4 ||
            magic[0] != 'S' || magic[1] != 'T' || magic[2] != 'S' || magic[3] != 'N') {
            return fail();
        }
        if (std::fread(hdr, 4, 6, fp) != 6 || hdr[0] != 23u) {
            return fail();
        }

        version      = static_cast<int32_t>(hdr[0]);
        d_model      = static_cast<int32_t>(hdr[1]);
        nhead        = static_cast<int32_t>(hdr[2]);
        num_layers   = static_cast<int32_t>(hdr[3]);
        num_cards    = static_cast<int32_t>(hdr[4]);
        num_monsters = static_cast<int32_t>(hdr[5]);

        if (d_model <= 0 || (d_model % 32) != 0 || nhead <= 0 || (d_model % nhead) != 0 ||
            num_layers <= 0 || num_cards <= 0 || num_monsters <= 0) {
            return fail();
        }
        head_dim = d_model / nhead;
        ff_dim   = d_model * 4;
        if ((head_dim % 8) != 0) return fail();

        std::vector<float> w, b;
        auto load_f32 = [&](PackedLinearF32& dst, int32_t k_in, int32_t n_out) -> bool {
            if (!read_tensor_exact(fp, w, static_cast<size_t>(n_out) * k_in)) return false;
            if (!read_tensor_exact(fp, b, static_cast<size_t>(n_out))) return false;
            dst.build(w.data(), b.data(), k_in, n_out);
            return true;
        };
        auto load_f32_nobias = [&](PackedLinearF32& dst, int32_t k_in, int32_t n_out, bool* nz_out = nullptr) -> bool {
            if (!read_tensor_exact(fp, w, static_cast<size_t>(n_out) * k_in)) return false;
            if (nz_out) *nz_out = any_nonzero(w);
            dst.build(w.data(), nullptr, k_in, n_out);
            return true;
        };
        auto load_i8 = [&](PackedLinearI8& dst, int32_t k_in, int32_t n_out) -> bool {
            if (!read_tensor_exact(fp, w, static_cast<size_t>(n_out) * k_in)) return false;
            if (!read_tensor_exact(fp, b, static_cast<size_t>(n_out))) return false;
            dst.build(w.data(), b.data(), k_in, n_out);
            return true;
        };

        // --- Block 1: Core Backbone & Base Heads ---
        if (!read_tensor_exact(fp, card_emb, static_cast<size_t>(num_cards) * 64) ||
            !read_tensor_exact(fp, mon_emb, static_cast<size_t>(num_monsters) * 64) ||
            !load_f32(hand_proj, 64 + OBS_HAND_F, d_model) ||
            !load_f32(enemy_proj, 64 + OBS_ENEMY_F, d_model) ||
            !load_f32(global_proj, OBS_GLOBAL_F, d_model) ||
            !read_tensor_exact(fp, type_emb, static_cast<size_t>(3) * d_model)) {
            return fail();
        }

        layers.resize(num_layers);
        for (int32_t i = 0; i < num_layers; ++i) {
            auto& L = layers[i];
            if (!read_tensor_exact(fp, L.norm1_w, d_model) ||
                !read_tensor_exact(fp, L.norm1_b, d_model) ||
                !load_i8(L.in_proj, d_model, 3 * d_model) ||
                !load_i8(L.out_proj, d_model, d_model) ||
                !read_tensor_exact(fp, L.norm2_w, d_model) ||
                !read_tensor_exact(fp, L.norm2_b, d_model) ||
                !load_i8(L.lin1, d_model, ff_dim) ||
                !load_i8(L.lin2, ff_dim, d_model)) {
                return fail();
            }
        }

        if (!read_tensor_exact(fp, norm_w, d_model) ||
            !read_tensor_exact(fp, norm_b, d_model) ||
            !load_f32(end_head, d_model, 1) ||
            !load_f32(hand_q, d_model, d_model) ||
            !load_f32(enemy_k, d_model, d_model) ||
            !load_f32(hand_unary, d_model, 1) ||
            !load_f32(extra_head, d_model, 39) ||
            !load_f32(val0, d_model, d_model) ||
            !load_f32(val2, d_model, 1)) {
            return fail();
        }

        // --- Block 2: v2.2-Inherited Extension Block (RELIC_OBS_DIM_V23 = 128) ---
        uint32_t ext22_hdr[3] = {};
        if (std::fread(ext22_hdr, 4, 3, fp) != 3) return fail();
        static_card_f = static_cast<int32_t>(ext22_hdr[0]);
        relic_obs_dim = static_cast<int32_t>(ext22_hdr[1]);
        pile_emb_dim  = static_cast<int32_t>(ext22_hdr[2]);
        if (static_card_f != 14 || relic_obs_dim != RELIC_OBS_DIM_V23 || pile_emb_dim != 32) {
            return fail();
        }

        std::vector<float> rg, pc_emb, pc_w, pc_b, xw, xb, pg;
        const int32_t in_dim_p = pile_emb_dim + 1 + static_card_f; // 47
        if (!load_f32_nobias(relic_proj0, relic_obs_dim, 128) ||
            !load_f32_nobias(relic_proj2, 128, d_model) ||
            !read_tensor_exact(fp, rg, 1) ||
            !read_tensor_exact(fp, static_card_meta, static_cast<size_t>(num_cards) * static_card_f) ||
            !read_tensor_exact(fp, pc_emb, static_cast<size_t>(num_cards) * pile_emb_dim) ||
            !read_tensor_exact(fp, pc_w, static_cast<size_t>(128) * in_dim_p) ||
            !read_tensor_exact(fp, pc_b, 128) ||
            !load_f32(draw_tok_proj, 256, d_model) ||
            !read_tensor_exact(fp, draw_tok_ln_w, d_model) ||
            !read_tensor_exact(fp, draw_tok_ln_b, d_model) ||
            !load_f32(disc_tok_proj, 256, d_model) ||
            !read_tensor_exact(fp, disc_tok_ln_w, d_model) ||
            !read_tensor_exact(fp, disc_tok_ln_b, d_model) ||
            !read_tensor_exact(fp, pile_type_emb, static_cast<size_t>(2) * d_model) ||
            !read_tensor_exact(fp, pile_q_norm_w, d_model) ||
            !read_tensor_exact(fp, pile_q_norm_b, d_model) ||
            !read_tensor_exact(fp, xw, static_cast<size_t>(3) * d_model * d_model) ||
            !read_tensor_exact(fp, xb, static_cast<size_t>(3) * d_model) ||
            !load_i8(pile_xattn_out, d_model, d_model) ||
            !read_tensor_exact(fp, pg, 3) ||
            !load_f32(choice_hand_0, 2 * d_model, d_model) ||
            !load_f32(choice_hand_2, d_model, 2)) {
            return fail();
        }

        relic_gate_tanh = std::tanh(rg[0]);
        for (int k = 0; k < 3; ++k) pile_gate_tanh[k] = std::tanh(pg[k]);

        const size_t dd = static_cast<size_t>(d_model) * d_model;
        pile_xattn_q.build(xw.data(),          xb.data(),              d_model, d_model);
        pile_xattn_k.build(xw.data() + dd,     xb.data() + d_model,    d_model, d_model);
        pile_xattn_v.build(xw.data() + 2 * dd, xb.data() + 2 * d_model, d_model, d_model);

        // Precompute exact FP32 LUT for pile_card_proj(cat([pile_card_emb(32), upg(1), static_card_meta(14)])) -> GELU
        pile_card_lut.resize(static_cast<size_t>(num_cards) * 2 * 128);
        float in47[47];
        for (int32_t cid = 0; cid < num_cards; ++cid) {
            std::memcpy(in47, pc_emb.data() + static_cast<size_t>(cid) * pile_emb_dim, pile_emb_dim * sizeof(float));
            std::memcpy(in47 + pile_emb_dim + 1, static_card_meta.data() + static_cast<size_t>(cid) * static_card_f, static_card_f * sizeof(float));
            for (int32_t upg = 0; upg < 2; ++upg) {
                in47[pile_emb_dim] = static_cast<float>(upg);
                float* dst = pile_card_lut.data() + static_cast<size_t>(cid * 2 + upg) * 128;
                for (int32_t o = 0; o < 128; ++o) {
                    const float* row = pc_w.data() + static_cast<size_t>(o) * in_dim_p;
                    float s = pc_b[o];
                    for (int32_t k = 0; k < in_dim_p; ++k) s += row[k] * in47[k];
                    dst[o] = exact_gelu_scalar(s);
                }
            }
        }

        // --- Block 3: v2.3 Potions + Equivariant Modal Choice Block ---
        uint32_t ext23_hdr[5] = {};
        if (std::fread(ext23_hdr, 4, 5, fp) != 5) return fail();
        num_potions      = static_cast<int32_t>(ext23_hdr[0]);
        potion_emb_dim   = static_cast<int32_t>(ext23_hdr[1]);
        potion_obs_f     = static_cast<int32_t>(ext23_hdr[2]);
        num_choice_modes = static_cast<int32_t>(ext23_hdr[3]);
        max_choice_cands = static_cast<int32_t>(ext23_hdr[4]);

        if (num_potions <= 0 || potion_emb_dim != 32 || potion_obs_f != POTION_OBS_F ||
            num_choice_modes != NUM_CHOICE_MODES ||
            max_choice_cands <= 0 || max_choice_cands > MAX_CHOICE_CANDS) {
            return fail();
        }

        const int32_t cc_in_dim = 64 + static_card_f + 1; // 79
        if (!read_tensor_exact(fp, potion_emb, static_cast<size_t>(num_potions) * potion_emb_dim) ||
            !load_f32(potion_proj, potion_emb_dim + potion_obs_f, d_model) ||
            !load_f32_nobias(potion_cls_gate, d_model, d_model, &potion_cls_gate_nonzero) ||
            !load_f32(potion_from_cls, d_model, d_model) ||
            !read_tensor_exact(fp, potion_ctx_norm_w, d_model) ||
            !read_tensor_exact(fp, potion_ctx_norm_b, d_model) ||
            !load_f32(potion_q, d_model, d_model) ||
            !load_f32(potion_unary, d_model, 1) ||
            !load_f32_nobias(choice_mode_proj, num_choice_modes, d_model, &choice_mode_proj_nonzero) ||
            !load_f32(choice_cand_proj0, cc_in_dim, d_model) ||
            !load_f32(choice_cand_proj2, d_model, d_model) ||
            !load_f32(choice_cand_q, d_model, d_model) ||
            !load_f32(choice_cand_unary, d_model, 1)) {
            return fail();
        }

        std::fclose(fp);
        loaded = true;
        return true;
    }

    // Single-state convenience API (100% thread-safe for 24-thread C++ IS-MCTS via thread_local scratch).
    // Encodes strict No-S/L v2.3 observations directly from `s` via obs_encoder.hpp and computes 112 logits + value.
    void forward(
        const CombatState& s,
        float* out_logits_112,
        float& out_value,
        uint8_t* out_mask_112 = nullptr,
        bool dedup_hand = true,
        bool use_mt = false) const
    {
        if (!loaded) {
            if (out_logits_112) {
                for (int i = 0; i < MAX_ACTIONS_V23; ++i) out_logits_112[i] = 0.0f;
            }
            out_value = 0.0f;
            if (out_mask_112) std::memset(out_mask_112, 0, MAX_ACTIONS_V23);
            return;
        }

        int32_t hand_ids[MAX_HAND];
        float   hand_feats[MAX_HAND * OBS_HAND_F];
        int32_t enemy_ids[MAX_ENEMIES];
        float   enemy_feats[MAX_ENEMIES * OBS_ENEMY_F];
        float   globals[OBS_GLOBAL_F];
        // Padded local mask: encode_obs() writes up to mask[79 + MAX_CHOICE_CANDS - 1] (= 126 when MAX_CHOICE_CANDS=48),
        // which would overflow a 112-byte mask buffer! Encode into safe_mask, clamp non-hand choices to cc_lim, then copy 112B.
        constexpr int kSafeMaskLen = (MAX_ACTIONS_V23 > (79 + MAX_CHOICE_CANDS)) ? MAX_ACTIONS_V23 : (79 + MAX_CHOICE_CANDS);
        uint8_t safe_mask[kSafeMaskLen + 8] = {};

        int32_t draw_ids[MAX_PILE_OBS];
        uint8_t draw_upg[MAX_PILE_OBS];
        int32_t disc_ids[MAX_PILE_OBS];
        uint8_t disc_upg[MAX_PILE_OBS];
        float   relic_obs[RELIC_OBS_DIM_V23];
        int32_t potion_ids[MAX_POTIONS];
        float   potion_feats[MAX_POTIONS * POTION_OBS_F];
        int32_t choice_card_ids[MAX_CHOICE_CANDS];
        uint8_t choice_card_upg[MAX_CHOICE_CANDS];
        float   choice_mode_oh[NUM_CHOICE_MODES];

        encode_obs(s, hand_ids, hand_feats, enemy_ids, enemy_feats, globals, safe_mask, dedup_hand);
        encode_mask_v23_extra(s, safe_mask, dedup_hand);
        if (s.choice.mode != CHOICE_NONE && !is_hand_choice_mode(s.choice.mode)) {
            const int32_t cc_lim = std::min<int32_t>(std::min<int32_t>(MAX_CHOICE_CANDS, max_choice_cands), 16);
            if (79 + cc_lim < MAX_ACTIONS_V23) {
                std::memset(safe_mask + 79 + cc_lim, 0, static_cast<size_t>(MAX_ACTIONS_V23 - (79 + cc_lim)));
            }
        }
        if (out_mask_112) {
            std::memcpy(out_mask_112, safe_mask, MAX_ACTIONS_V23);
        }
        encode_pile_obs(s, MAX_PILE_OBS, draw_ids, draw_upg, disc_ids, disc_upg);
        encode_relics_obs_v23(s, relic_obs);
        encode_potions_v23(s, potion_ids, potion_feats);
        encode_choice_obs_v23(s, choice_card_ids, choice_card_upg, choice_mode_oh);

        thread_local CombatNetV23Scratch tl_scratch;
        forward_batch(
            1,
            hand_ids, hand_feats,
            enemy_ids, enemy_feats,
            globals,
            draw_ids, draw_upg,
            disc_ids, disc_upg,
            relic_obs,
            potion_ids, potion_feats,
            choice_card_ids, choice_card_upg, choice_mode_oh,
            out_logits_112, &out_value,
            tl_scratch,
            use_mt,
            MAX_PILE_OBS);
    }

    // Batched active-token AVX-VNNI / AVX2 forward pass matching CombatAgentV23.forward(...) layer-for-layer.
    // Outputs `B * MAX_ACTIONS_V23` (B * 112) logits and `B` values.
    // Note: pass use_mt = false when calling from multiple outer worker threads concurrently!
    void forward_batch(
        int32_t B,
        const int32_t* hand_ids, const float* hand_feats,
        const int32_t* enemy_ids, const float* enemy_feats,
        const float* globals,
        const int32_t* draw_ids, const uint8_t* draw_upg,
        const int32_t* disc_ids, const uint8_t* disc_upg,
        const float* relic_obs,
        const int32_t* potion_ids, const float* potion_feats,
        const int32_t* choice_card_ids, const uint8_t* choice_card_upg,
        const float* choice_mode_oh,
        float* out_logits_112, float* out_values,
        CombatNetV23Scratch& sc,
        bool use_mt = false,
        int32_t max_pile_obs = MAX_PILE_OBS) const
    {
        if (B <= 0 || !loaded) return;
        const int32_t D = d_model;
        sc.ensure(B, D);

        // =====================================================================
        // 1. Compact active tokens [global, present hand, alive enemies]
        // =====================================================================
        int32_t n_act_h = 0, n_act_e = 0, total_toks = 0;
        for (int32_t b = 0; b < B; ++b) {
            sc.leaf_tok_off[b] = total_toks;
            int32_t cnt = 1; // global token is always present
            int32_t hc = 0, ec = 0;

            const int32_t* hid = hand_ids + static_cast<size_t>(b) * MAX_HAND;
            const float* hf = hand_feats + static_cast<size_t>(b) * MAX_HAND * OBS_HAND_F;
            for (int32_t i = 0; i < MAX_HAND; ++i) {
                if (hf[i * OBS_HAND_F] >= 0.5f) {
                    int32_t cid = std::clamp<int32_t>(hid[i], 0, num_cards - 1);
                    float* dst = sc.hand_in.data() + static_cast<size_t>(n_act_h) * (64 + OBS_HAND_F);
                    std::memcpy(dst, card_emb.data() + static_cast<size_t>(cid) * 64, 64 * sizeof(float));
                    std::memcpy(dst + 64, hf + i * OBS_HAND_F, OBS_HAND_F * sizeof(float));
                    sc.h_slot_idx[b * MAX_HAND + i] = n_act_h++;
                    hc++;
                    cnt++;
                } else {
                    sc.h_slot_idx[b * MAX_HAND + i] = -1;
                }
            }

            const int32_t* eid = enemy_ids + static_cast<size_t>(b) * MAX_ENEMIES;
            const float* ef = enemy_feats + static_cast<size_t>(b) * MAX_ENEMIES * OBS_ENEMY_F;
            for (int32_t t = 0; t < MAX_ENEMIES; ++t) {
                if (ef[t * OBS_ENEMY_F] >= 0.5f) {
                    int32_t mid = std::clamp<int32_t>(eid[t], 0, num_monsters - 1);
                    float* dst = sc.enemy_in.data() + static_cast<size_t>(n_act_e) * (64 + OBS_ENEMY_F);
                    std::memcpy(dst, mon_emb.data() + static_cast<size_t>(mid) * 64, 64 * sizeof(float));
                    std::memcpy(dst + 64, ef + t * OBS_ENEMY_F, OBS_ENEMY_F * sizeof(float));
                    sc.e_slot_idx[b * MAX_ENEMIES + t] = n_act_e++;
                    ec++;
                    cnt++;
                } else {
                    sc.e_slot_idx[b * MAX_ENEMIES + t] = -1;
                }
            }

            sc.leaf_h_cnt[b] = hc;
            sc.leaf_e_cnt[b] = ec;
            sc.leaf_tok_cnt[b] = cnt;
            total_toks += cnt;
        }
        sc.leaf_tok_off[B] = total_toks;

        // =====================================================================
        // 2. Exact FP32 Token Projections + 128-dim Relic Residual Gate
        // =====================================================================
        run_linear_f32_mt<false, false>(globals, B, global_proj, sc.global_out.data(), D, false);
        if (n_act_h > 0) run_linear_f32_mt<false, false>(sc.hand_in.data(), n_act_h, hand_proj, sc.hand_out.data(), D, use_mt);
        if (n_act_e > 0) run_linear_f32_mt<false, false>(sc.enemy_in.data(), n_act_e, enemy_proj, sc.enemy_out.data(), D, false);

        // Bias-free 128-dim relic MLP: strictly 0 when relic_obs == 0 or tanh(relic_gate) == 0
        if (relic_obs != nullptr && std::fabs(relic_gate_tanh) > 1e-8f) {
            int32_t n_rel = 0;
            for (int32_t b = 0; b < B; ++b) {
                const float* ro = relic_obs + static_cast<size_t>(b) * RELIC_OBS_DIM_V23;
                bool any_nz = false;
                for (int32_t k = 0; k < RELIC_OBS_DIM_V23; ++k) {
                    if (ro[k] != 0.0f) { any_nz = true; break; }
                }
                if (any_nz) {
                    std::memcpy(sc.relic_in.data() + static_cast<size_t>(n_rel) * RELIC_OBS_DIM_V23,
                                ro, RELIC_OBS_DIM_V23 * sizeof(float));
                    sc.relic_batch_idx[n_rel++] = b;
                }
            }
            if (n_rel > 0) {
                run_linear_f32_mt<false, true>(sc.relic_in.data(), n_rel, relic_proj0, sc.relic_mid.data(), 128, false);
                run_linear_f32_mt<false, false>(sc.relic_mid.data(), n_rel, relic_proj2, sc.relic_out.data(), D, false);
#if defined(__AVX2__)
                const __m256 vrg = _mm256_set1_ps(relic_gate_tanh);
                for (int32_t r = 0; r < n_rel; ++r) {
                    float* dst = sc.global_out.data() + static_cast<size_t>(sc.relic_batch_idx[r]) * D;
                    const float* src = sc.relic_out.data() + static_cast<size_t>(r) * D;
                    for (int32_t k = 0; k < D; k += 8) {
                        _mm256_storeu_ps(dst + k, _mm256_fmadd_ps(vrg, _mm256_loadu_ps(src + k), _mm256_loadu_ps(dst + k)));
                    }
                }
#else
                for (int32_t r = 0; r < n_rel; ++r) {
                    float* dst = sc.global_out.data() + static_cast<size_t>(sc.relic_batch_idx[r]) * D;
                    const float* src = sc.relic_out.data() + static_cast<size_t>(r) * D;
                    for (int32_t k = 0; k < D; ++k) dst[k] += relic_gate_tanh * src[k];
                }
#endif
            }
        }

        // Pack sequence [g_tok + type_emb[2], active h_tok + type_emb[0], active e_tok + type_emb[1]]
        const float* te_h = type_emb.data();
        const float* te_e = type_emb.data() + D;
        const float* te_g = type_emb.data() + 2 * D;
        for (int32_t b = 0; b < B; ++b) {
            int32_t pos = sc.leaf_tok_off[b];
            auto copy_add = [&](float* dst, const float* src, const float* te) {
#if defined(__AVX2__)
                for (int32_t k = 0; k < D; k += 8) {
                    _mm256_storeu_ps(dst + k, _mm256_add_ps(_mm256_loadu_ps(src + k), _mm256_loadu_ps(te + k)));
                }
#else
                for (int32_t k = 0; k < D; ++k) dst[k] = src[k] + te[k];
#endif
            };
            copy_add(sc.seq.data() + static_cast<size_t>(pos++) * D, sc.global_out.data() + static_cast<size_t>(b) * D, te_g);
            for (int32_t i = 0; i < MAX_HAND; ++i) {
                int32_t hi = sc.h_slot_idx[b * MAX_HAND + i];
                if (hi >= 0) copy_add(sc.seq.data() + static_cast<size_t>(pos++) * D, sc.hand_out.data() + static_cast<size_t>(hi) * D, te_h);
            }
            for (int32_t t = 0; t < MAX_ENEMIES; ++t) {
                int32_t ei = sc.e_slot_idx[b * MAX_ENEMIES + t];
                if (ei >= 0) copy_add(sc.seq.data() + static_cast<size_t>(pos++) * D, sc.enemy_out.data() + static_cast<size_t>(ei) * D, te_e);
            }
        }

        // =====================================================================
        // 3. 4-Layer Pre-LN Set-Attention Transformer (AVX-VNNI INT8 GEMMs)
        // =====================================================================
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        for (int32_t li = 0; li < num_layers; ++li) {
            const auto& L = layers[li];

            layernorm_batch_avx2(sc.seq.data(), total_toks, D, L.norm1_w.data(), L.norm1_b.data(), sc.norm_buf.data());
            quantize_rows_u8_avx2(sc.norm_buf.data(), total_toks, D, sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data());
            run_linear_i8_mt<false, false>(sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data(), total_toks, L.in_proj, sc.qkv.data(), 3 * D, use_mt);

            auto run_attn_leaf = [&](int32_t b) {
                const int32_t off = sc.leaf_tok_off[b];
                const int32_t S = sc.leaf_tok_cnt[b];
                const float* qkv_b = sc.qkv.data() + static_cast<size_t>(off) * 3 * D;
                float* ao_b = sc.attn_out.data() + static_cast<size_t>(off) * D;
                float scores[1 + MAX_HAND + MAX_ENEMIES];

                for (int32_t h = 0; h < nhead; ++h) {
                    const int32_t ho = h * head_dim;
                    for (int32_t qi = 0; qi < S; ++qi) {
                        const float* q = qkv_b + static_cast<size_t>(qi) * 3 * D + ho;
                        float max_s = -1e30f;
                        for (int32_t ki = 0; ki < S; ++ki) {
                            const float* k = qkv_b + static_cast<size_t>(ki) * 3 * D + D + ho;
                            float s = dot_avx2(q, k, head_dim) * attn_scale;
                            scores[ki] = s;
                            if (s > max_s) max_s = s;
                        }
                        float sum_e = 0.0f;
                        for (int32_t ki = 0; ki < S; ++ki) {
                            float e = std::exp(scores[ki] - max_s);
                            scores[ki] = e;
                            sum_e += e;
                        }
                        const float inv_s = 1.0f / sum_e;
                        float* dst = ao_b + static_cast<size_t>(qi) * D + ho;
#if defined(__AVX2__)
                        if (head_dim == 32) {
                            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                            for (int32_t ki = 0; ki < S; ++ki) {
                                __m256 w = _mm256_set1_ps(scores[ki] * inv_s);
                                const float* v = qkv_b + static_cast<size_t>(ki) * 3 * D + 2 * D + ho;
                                a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(v + 0), a0);
                                a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(v + 8), a1);
                                a2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(v + 16), a2);
                                a3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(v + 24), a3);
                            }
                            _mm256_storeu_ps(dst + 0, a0);
                            _mm256_storeu_ps(dst + 8, a1);
                            _mm256_storeu_ps(dst + 16, a2);
                            _mm256_storeu_ps(dst + 24, a3);
                        } else {
                            for (int32_t j = 0; j < head_dim; j += 8) _mm256_storeu_ps(dst + j, _mm256_setzero_ps());
                            for (int32_t ki = 0; ki < S; ++ki) {
                                __m256 w = _mm256_set1_ps(scores[ki] * inv_s);
                                const float* v = qkv_b + static_cast<size_t>(ki) * 3 * D + 2 * D + ho;
                                for (int32_t j = 0; j < head_dim; j += 8) {
                                    _mm256_storeu_ps(dst + j, _mm256_fmadd_ps(w, _mm256_loadu_ps(v + j), _mm256_loadu_ps(dst + j)));
                                }
                            }
                        }
#else
                        for (int32_t j = 0; j < head_dim; ++j) dst[j] = 0.0f;
                        for (int32_t ki = 0; ki < S; ++ki) {
                            float w = scores[ki] * inv_s;
                            const float* v = qkv_b + static_cast<size_t>(ki) * 3 * D + 2 * D + ho;
                            for (int32_t j = 0; j < head_dim; ++j) dst[j] += w * v[j];
                        }
#endif
                    }
                }
            };
            if (use_mt && B >= 4) get_gemm_pool().run(B, run_attn_leaf);
            else for (int32_t b = 0; b < B; ++b) run_attn_leaf(b);

            quantize_rows_u8_avx2(sc.attn_out.data(), total_toks, D, sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data());
            run_linear_i8_mt<true, false>(sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data(), total_toks, L.out_proj, sc.seq.data(), D, use_mt);

            layernorm_batch_avx2(sc.seq.data(), total_toks, D, L.norm2_w.data(), L.norm2_b.data(), sc.norm_buf.data());
            quantize_rows_u8_avx2(sc.norm_buf.data(), total_toks, D, sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data());
            run_linear_i8_mt<false, true>(sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data(), total_toks, L.lin1, sc.ff_mid.data(), ff_dim, use_mt);

            quantize_rows_u8_avx2(sc.ff_mid.data(), total_toks, ff_dim, sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data());
            run_linear_i8_mt<true, false>(sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data(), total_toks, L.lin2, sc.seq.data(), D, use_mt);
        }

        // =====================================================================
        // 4. Decoupled Draw/Discard Pile Bag Encoder + Residual Gated Cross-Attn
        // =====================================================================
        if ((draw_ids != nullptr || disc_ids != nullptr) && max_pile_obs > 0) {
            const float* lut = pile_card_lut.data();
            auto pool_pile_bag = [&](const int32_t* ids, const uint8_t* upgs, float* dst256) -> bool {
                int32_t cnt = 0;
                float* mean_dst = dst256;
                float* max_dst  = dst256 + 128;
#if defined(__AVX2__)
                const __m256 vzero = _mm256_setzero_ps();
                const __m256 vneg  = _mm256_set1_ps(-1e4f);
                for (int32_t j = 0; j < 128; j += 8) {
                    _mm256_storeu_ps(mean_dst + j, vzero);
                    _mm256_storeu_ps(max_dst + j, vneg);
                }
                for (int32_t p = 0; p < max_pile_obs; ++p) {
                    int32_t cid = ids[p];
                    if (cid <= 0) continue;
                    if (cid >= num_cards) cid = num_cards - 1;
                    int32_t u = (upgs && upgs[p] != 0) ? 1 : 0;
                    const float* x = lut + static_cast<size_t>(cid * 2 + u) * 128;
                    for (int32_t j = 0; j < 128; j += 8) {
                        __m256 vx = _mm256_load_ps(x + j);
                        _mm256_storeu_ps(mean_dst + j, _mm256_add_ps(_mm256_loadu_ps(mean_dst + j), vx));
                        _mm256_storeu_ps(max_dst + j,  _mm256_max_ps(_mm256_loadu_ps(max_dst + j), vx));
                    }
                    cnt++;
                }
                if (cnt == 0) return false;
                const __m256 vinv = _mm256_set1_ps(1.0f / static_cast<float>(cnt));
                for (int32_t j = 0; j < 128; j += 8) {
                    _mm256_storeu_ps(mean_dst + j, _mm256_mul_ps(_mm256_loadu_ps(mean_dst + j), vinv));
                }
#else
                for (int32_t j = 0; j < 128; ++j) { mean_dst[j] = 0.0f; max_dst[j] = -1e4f; }
                for (int32_t p = 0; p < max_pile_obs; ++p) {
                    int32_t cid = ids[p];
                    if (cid <= 0) continue;
                    if (cid >= num_cards) cid = num_cards - 1;
                    int32_t u = (upgs && upgs[p] != 0) ? 1 : 0;
                    const float* x = lut + static_cast<size_t>(cid * 2 + u) * 128;
                    for (int32_t j = 0; j < 128; ++j) {
                        mean_dst[j] += x[j];
                        if (x[j] > max_dst[j]) max_dst[j] = x[j];
                    }
                    cnt++;
                }
                if (cnt == 0) return false;
                float inv = 1.0f / static_cast<float>(cnt);
                for (int32_t j = 0; j < 128; ++j) mean_dst[j] *= inv;
#endif
                return true;
            };

            int32_t n_draw = 0, n_disc = 0;
            for (int32_t b = 0; b < B; ++b) {
                sc.has_draw[b] = 0;
                sc.draw_row[b] = -1;
                if (draw_ids) {
                    if (pool_pile_bag(draw_ids + static_cast<size_t>(b) * max_pile_obs,
                                      draw_upg ? (draw_upg + static_cast<size_t>(b) * max_pile_obs) : nullptr,
                                      sc.draw_pool.data() + static_cast<size_t>(n_draw) * 256)) {
                        sc.has_draw[b] = 1;
                        sc.draw_row[b] = n_draw++;
                    }
                }
                sc.has_disc[b] = 0;
                sc.disc_row[b] = -1;
                if (disc_ids) {
                    if (pool_pile_bag(disc_ids + static_cast<size_t>(b) * max_pile_obs,
                                      disc_upg ? (disc_upg + static_cast<size_t>(b) * max_pile_obs) : nullptr,
                                      sc.disc_pool.data() + static_cast<size_t>(n_disc) * 256)) {
                        sc.has_disc[b] = 1;
                        sc.disc_row[b] = n_disc++;
                    }
                }
            }

            if (n_draw + n_disc > 0) {
                if (n_draw > 0) {
                    run_linear_f32_mt<false, false>(sc.draw_pool.data(), n_draw, draw_tok_proj, sc.draw_tok.data(), D, false);
                    layernorm_batch_avx2(sc.draw_tok.data(), n_draw, D, draw_tok_ln_w.data(), draw_tok_ln_b.data(), sc.draw_tok.data());
                    const float* pte0 = pile_type_emb.data();
                    for (int32_t r = 0; r < n_draw; ++r) {
                        float* dst = sc.draw_tok.data() + static_cast<size_t>(r) * D;
#if defined(__AVX2__)
                        for (int32_t k = 0; k < D; k += 8) {
                            _mm256_storeu_ps(dst + k, _mm256_add_ps(_mm256_loadu_ps(dst + k), _mm256_loadu_ps(pte0 + k)));
                        }
#else
                        for (int32_t k = 0; k < D; ++k) dst[k] += pte0[k];
#endif
                    }
                }
                if (n_disc > 0) {
                    run_linear_f32_mt<false, false>(sc.disc_pool.data(), n_disc, disc_tok_proj, sc.disc_tok.data(), D, false);
                    layernorm_batch_avx2(sc.disc_tok.data(), n_disc, D, disc_tok_ln_w.data(), disc_tok_ln_b.data(), sc.disc_tok.data());
                    const float* pte1 = pile_type_emb.data() + D;
                    for (int32_t r = 0; r < n_disc; ++r) {
                        float* dst = sc.disc_tok.data() + static_cast<size_t>(r) * D;
#if defined(__AVX2__)
                        for (int32_t k = 0; k < D; k += 8) {
                            _mm256_storeu_ps(dst + k, _mm256_add_ps(_mm256_loadu_ps(dst + k), _mm256_loadu_ps(pte1 + k)));
                        }
#else
                        for (int32_t k = 0; k < D; ++k) dst[k] += pte1[k];
#endif
                    }
                }

                int32_t n_kv_tot = 0;
                for (int32_t b = 0; b < B; ++b) {
                    if (sc.has_draw[b]) {
                        sc.draw_kv_idx[b] = n_kv_tot;
                        std::memcpy(sc.pile_kv_in.data() + static_cast<size_t>(n_kv_tot++) * D,
                                    sc.draw_tok.data() + static_cast<size_t>(sc.draw_row[b]) * D,
                                    D * sizeof(float));
                    } else {
                        sc.draw_kv_idx[b] = -1;
                    }
                    if (sc.has_disc[b]) {
                        sc.disc_kv_idx[b] = n_kv_tot;
                        std::memcpy(sc.pile_kv_in.data() + static_cast<size_t>(n_kv_tot++) * D,
                                    sc.disc_tok.data() + static_cast<size_t>(sc.disc_row[b]) * D,
                                    D * sizeof(float));
                    } else {
                        sc.disc_kv_idx[b] = -1;
                    }
                }
                run_linear_f32_mt<false, false>(sc.pile_kv_in.data(), n_kv_tot, pile_xattn_k, sc.pile_k.data(), D, false);
                run_linear_f32_mt<false, false>(sc.pile_kv_in.data(), n_kv_tot, pile_xattn_v, sc.pile_v.data(), D, false);

                // Separate 2-KV leaves (need Q + 2-way softmax) from 1-KV leaves (exact shortcut: softmax=[1.0] -> ao=V[0])
                int32_t n_q2_toks = 0;
                int32_t n_ao_toks = 0;
                for (int32_t b = 0; b < B; ++b) {
                    if (sc.has_draw[b] && sc.has_disc[b]) {
                        const int32_t off = sc.leaf_tok_off[b];
                        const int32_t S = sc.leaf_tok_cnt[b];
                        sc.leaf_q_off[b] = n_q2_toks;
                        sc.leaf_xattn_off[b] = n_ao_toks;
                        layernorm_batch_avx2(
                            sc.seq.data() + static_cast<size_t>(off) * D, S, D,
                            pile_q_norm_w.data(), pile_q_norm_b.data(),
                            sc.pile_q_in.data() + static_cast<size_t>(n_q2_toks) * D);
                        n_q2_toks += S;
                        n_ao_toks += S;
                    } else if (sc.has_draw[b] || sc.has_disc[b]) {
                        sc.leaf_q_off[b] = -1;
                        sc.leaf_xattn_off[b] = n_ao_toks;
                        int32_t kvi = sc.has_draw[b] ? sc.draw_kv_idx[b] : sc.disc_kv_idx[b];
                        std::memcpy(sc.pile_ao.data() + static_cast<size_t>(n_ao_toks) * D,
                                    sc.pile_v.data() + static_cast<size_t>(kvi) * D,
                                    D * sizeof(float));
                        n_ao_toks += 1;
                    } else {
                        sc.leaf_q_off[b] = -1;
                        sc.leaf_xattn_off[b] = -1;
                    }
                }

                if (n_q2_toks > 0) {
                    quantize_rows_u8_avx2(sc.pile_q_in.data(), n_q2_toks, D, sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data());
                    run_linear_i8_mt<false, false>(sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data(), n_q2_toks, pile_xattn_q, sc.pile_q.data(), D, use_mt);

                    for (int32_t b = 0; b < B; ++b) {
                        const int32_t qoff = sc.leaf_q_off[b];
                        if (qoff < 0) continue;
                        const int32_t aoff = sc.leaf_xattn_off[b];
                        const int32_t S = sc.leaf_tok_cnt[b];
                        const float* k0 = sc.pile_k.data() + static_cast<size_t>(sc.draw_kv_idx[b]) * D;
                        const float* k1 = sc.pile_k.data() + static_cast<size_t>(sc.disc_kv_idx[b]) * D;
                        const float* v0 = sc.pile_v.data() + static_cast<size_t>(sc.draw_kv_idx[b]) * D;
                        const float* v1 = sc.pile_v.data() + static_cast<size_t>(sc.disc_kv_idx[b]) * D;

                        for (int32_t h = 0; h < nhead; ++h) {
                            const int32_t ho = h * head_dim;
                            for (int32_t qi = 0; qi < S; ++qi) {
                                const float* q = sc.pile_q.data() + static_cast<size_t>(qoff + qi) * D + ho;
                                float s0 = dot_avx2(q, k0 + ho, head_dim) * attn_scale;
                                float s1 = dot_avx2(q, k1 + ho, head_dim) * attn_scale;
                                float ms = std::max(s0, s1);
                                float e0 = std::exp(s0 - ms);
                                float e1 = std::exp(s1 - ms);
                                float inv = 1.0f / (e0 + e1);
                                float* dst = sc.pile_ao.data() + static_cast<size_t>(aoff + qi) * D + ho;
#if defined(__AVX2__)
                                __m256 w0 = _mm256_set1_ps(e0 * inv);
                                __m256 w1 = _mm256_set1_ps(e1 * inv);
                                for (int32_t j = 0; j < head_dim; j += 8) {
                                    _mm256_storeu_ps(
                                        dst + j,
                                        _mm256_fmadd_ps(w0, _mm256_loadu_ps(v0 + ho + j),
                                                        _mm256_mul_ps(w1, _mm256_loadu_ps(v1 + ho + j))));
                                }
#else
                                float w0 = e0 * inv, w1 = e1 * inv;
                                for (int32_t j = 0; j < head_dim; ++j) dst[j] = w0 * v0[ho + j] + w1 * v1[ho + j];
#endif
                            }
                        }
                    }
                }

                if (n_ao_toks > 0) {
                    quantize_rows_u8_avx2(sc.pile_ao.data(), n_ao_toks, D, sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data());
                    run_linear_i8_mt<false, false>(sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data(), n_ao_toks, pile_xattn_out, sc.pile_xout.data(), D, use_mt);

#if defined(__AVX2__)
                    const __m256 vg0 = _mm256_set1_ps(pile_gate_tanh[0]);
                    const __m256 vg1 = _mm256_set1_ps(pile_gate_tanh[1]);
                    const __m256 vg2 = _mm256_set1_ps(pile_gate_tanh[2]);
                    for (int32_t b = 0; b < B; ++b) {
                        const int32_t aoff = sc.leaf_xattn_off[b];
                        if (aoff < 0) continue;
                        const bool per_tok = (sc.leaf_q_off[b] >= 0);
                        const int32_t off = sc.leaf_tok_off[b];
                        const int32_t hc = sc.leaf_h_cnt[b];
                        const int32_t S = sc.leaf_tok_cnt[b];
                        for (int32_t ti = 0; ti < S; ++ti) {
                            const __m256 vg = (ti == 0) ? vg0 : ((ti <= hc) ? vg1 : vg2);
                            float* dst = sc.seq.data() + static_cast<size_t>(off + ti) * D;
                            const float* src = sc.pile_xout.data() + static_cast<size_t>(aoff + (per_tok ? ti : 0)) * D;
                            for (int32_t k = 0; k < D; k += 8) {
                                _mm256_storeu_ps(dst + k, _mm256_fmadd_ps(vg, _mm256_loadu_ps(src + k), _mm256_loadu_ps(dst + k)));
                            }
                        }
                    }
#else
                    for (int32_t b = 0; b < B; ++b) {
                        const int32_t aoff = sc.leaf_xattn_off[b];
                        if (aoff < 0) continue;
                        const bool per_tok = (sc.leaf_q_off[b] >= 0);
                        const int32_t off = sc.leaf_tok_off[b];
                        const int32_t hc = sc.leaf_h_cnt[b];
                        const int32_t S = sc.leaf_tok_cnt[b];
                        for (int32_t ti = 0; ti < S; ++ti) {
                            const float vg = (ti == 0) ? pile_gate_tanh[0] : ((ti <= hc) ? pile_gate_tanh[1] : pile_gate_tanh[2]);
                            float* dst = sc.seq.data() + static_cast<size_t>(off + ti) * D;
                            const float* src = sc.pile_xout.data() + static_cast<size_t>(aoff + (per_tok ? ti : 0)) * D;
                            for (int32_t k = 0; k < D; ++k) dst[k] += vg * src[k];
                        }
                    }
#endif
                }
            }
        }

        // =====================================================================
        // 5. Final LayerNorm -> Split cls, h_out, e_out
        // =====================================================================
        layernorm_batch_avx2(sc.seq.data(), total_toks, D, norm_w.data(), norm_b.data(), sc.norm_buf.data());

        for (int32_t b = 0; b < B; ++b) {
            int32_t pos = sc.leaf_tok_off[b];
            std::memcpy(sc.cls_buf.data() + static_cast<size_t>(b) * D,
                        sc.norm_buf.data() + static_cast<size_t>(pos++) * D, D * sizeof(float));
            for (int32_t i = 0; i < MAX_HAND; ++i) {
                int32_t hi = sc.h_slot_idx[b * MAX_HAND + i];
                if (hi >= 0) {
                    std::memcpy(sc.active_h.data() + static_cast<size_t>(hi) * D,
                                sc.norm_buf.data() + static_cast<size_t>(pos++) * D, D * sizeof(float));
                }
            }
            for (int32_t t = 0; t < MAX_ENEMIES; ++t) {
                int32_t ei = sc.e_slot_idx[b * MAX_ENEMIES + t];
                if (ei >= 0) {
                    std::memcpy(sc.active_e.data() + static_cast<size_t>(ei) * D,
                                sc.norm_buf.data() + static_cast<size_t>(pos++) * D, D * sizeof(float));
                }
            }
        }

        // =====================================================================
        // 6. v2.3 Cost-Conditioned Potion Token Encoder & Gated Summary into cls
        //    (Strictly 0.0 shift when belt is empty!)
        // =====================================================================
        int32_t n_pres_p = 0;
        int32_t n_p_batch = 0;
        for (int32_t b = 0; b < B; ++b) {
            int32_t pcnt = 0;
            if (potion_ids != nullptr && potion_feats != nullptr) {
                const int32_t* pid = potion_ids + static_cast<size_t>(b) * MAX_POTIONS;
                const float* pf = potion_feats + static_cast<size_t>(b) * MAX_POTIONS * POTION_OBS_F;
                for (int32_t sl = 0; sl < MAX_POTIONS; ++sl) {
                    if (pf[sl * POTION_OBS_F] > 0.5f) {
                        int32_t p = std::clamp<int32_t>(pid[sl], 0, num_potions - 1);
                        float* dst = sc.pot_in.data() + static_cast<size_t>(n_pres_p) * (32 + POTION_OBS_F);
                        std::memcpy(dst, potion_emb.data() + static_cast<size_t>(p) * 32, 32 * sizeof(float));
                        std::memcpy(dst + 32, pf + sl * POTION_OBS_F, POTION_OBS_F * sizeof(float));
                        sc.p_slot_idx[b * MAX_POTIONS + sl] = n_pres_p++;
                        pcnt++;
                    } else {
                        sc.p_slot_idx[b * MAX_POTIONS + sl] = -1;
                    }
                }
            } else {
                for (int32_t sl = 0; sl < MAX_POTIONS; ++sl) sc.p_slot_idx[b * MAX_POTIONS + sl] = -1;
            }
            sc.leaf_p_cnt[b] = pcnt;
            if (pcnt > 0) sc.pot_batch_idx[n_p_batch++] = b;
        }

        if (n_pres_p > 0) {
            run_linear_f32_mt<false, false>(sc.pot_in.data(), n_pres_p, potion_proj, sc.pot_tok.data(), D, false);

            if (potion_cls_gate_nonzero) {
                for (int32_t r = 0; r < n_p_batch; ++r) {
                    const int32_t b = sc.pot_batch_idx[r];
                    const float inv_cnt = 1.0f / static_cast<float>(sc.leaf_p_cnt[b]);
                    float* pm = sc.pot_mean.data() + static_cast<size_t>(r) * D;
                    std::memset(pm, 0, D * sizeof(float));
                    for (int32_t sl = 0; sl < MAX_POTIONS; ++sl) {
                        int32_t pi = sc.p_slot_idx[b * MAX_POTIONS + sl];
                        if (pi < 0) continue;
                        const float* pt = sc.pot_tok.data() + static_cast<size_t>(pi) * D;
#if defined(__AVX2__)
                        for (int32_t k = 0; k < D; k += 8) {
                            _mm256_storeu_ps(pm + k, _mm256_add_ps(_mm256_loadu_ps(pm + k), _mm256_loadu_ps(pt + k)));
                        }
#else
                        for (int32_t k = 0; k < D; ++k) pm[k] += pt[k];
#endif
                    }
#if defined(__AVX2__)
                    const __m256 vinv = _mm256_set1_ps(inv_cnt);
                    for (int32_t k = 0; k < D; k += 8) {
                        _mm256_storeu_ps(pm + k, _mm256_mul_ps(_mm256_loadu_ps(pm + k), vinv));
                    }
#else
                    for (int32_t k = 0; k < D; ++k) pm[k] *= inv_cnt;
#endif
                }
                run_linear_f32_mt<false, false>(sc.pot_mean.data(), n_p_batch, potion_cls_gate, sc.pot_cls_delta.data(), D, false);
                for (int32_t r = 0; r < n_p_batch; ++r) {
                    float* dst = sc.cls_buf.data() + static_cast<size_t>(sc.pot_batch_idx[r]) * D;
                    const float* src = sc.pot_cls_delta.data() + static_cast<size_t>(r) * D;
#if defined(__AVX2__)
                    for (int32_t k = 0; k < D; k += 8) {
                        _mm256_storeu_ps(dst + k, _mm256_add_ps(_mm256_loadu_ps(dst + k), _mm256_loadu_ps(src + k)));
                    }
#else
                    for (int32_t k = 0; k < D; ++k) dst[k] += src[k];
#endif
                }
            }
        }

        // =====================================================================
        // 7. v2.3 Modal Choice Mode Injection into cls
        //    (Strictly 0.0 shift during CHOICE_NONE!)
        // =====================================================================
        if (choice_mode_oh != nullptr && choice_mode_proj_nonzero) {
            int32_t n_cm = 0;
            for (int32_t b = 0; b < B; ++b) {
                const float* cm = choice_mode_oh + static_cast<size_t>(b) * NUM_CHOICE_MODES;
                float sum_non_none = 0.0f;
                for (int32_t k = 1; k < NUM_CHOICE_MODES; ++k) sum_non_none += cm[k];
                if (sum_non_none > 0.5f) {
                    std::memcpy(sc.cm_in.data() + static_cast<size_t>(n_cm) * NUM_CHOICE_MODES,
                                cm, NUM_CHOICE_MODES * sizeof(float));
                    sc.cm_batch_idx[n_cm++] = b;
                }
            }
            if (n_cm > 0) {
                run_linear_f32_mt<false, false>(sc.cm_in.data(), n_cm, choice_mode_proj, sc.cm_delta.data(), D, false);
                for (int32_t r = 0; r < n_cm; ++r) {
                    float* dst = sc.cls_buf.data() + static_cast<size_t>(sc.cm_batch_idx[r]) * D;
                    const float* src = sc.cm_delta.data() + static_cast<size_t>(r) * D;
#if defined(__AVX2__)
                    for (int32_t k = 0; k < D; k += 8) {
                        _mm256_storeu_ps(dst + k, _mm256_add_ps(_mm256_loadu_ps(dst + k), _mm256_loadu_ps(src + k)));
                    }
#else
                    for (int32_t k = 0; k < D; ++k) dst[k] += src[k];
#endif
                }
            }
        }

        // =====================================================================
        // 8. Exact FP32 Policy Heads + Value Head (post-potion & post-choice cls!)
        // =====================================================================
        run_linear_f32_mt<false, false>(sc.cls_buf.data(), B, end_head, sc.end_out.data(), 1, false);
        run_linear_f32_mt<false, false>(sc.cls_buf.data(), B, extra_head, sc.extra_out.data(), 39, false);
        run_linear_f32_mt<false, false>(sc.cls_buf.data(), B, enemy_k, sc.k_self.data(), D, false);

        if (n_act_h > 0) {
            run_linear_f32_mt<false, false>(sc.active_h.data(), n_act_h, hand_q, sc.hq.data(), D, use_mt);
            run_linear_f32_mt<false, false>(sc.active_h.data(), n_act_h, hand_unary, sc.hunary.data(), 1, false);
        }
        if (n_act_e > 0) {
            run_linear_f32_mt<false, false>(sc.active_e.data(), n_act_e, enemy_k, sc.ek.data(), D, false);
        }

        // Potion context & query projections (only for present potion slots!)
        if (n_pres_p > 0) {
            for (int32_t r = 0; r < n_p_batch; ++r) {
                std::memcpy(sc.pot_cls_in.data() + static_cast<size_t>(r) * D,
                            sc.cls_buf.data() + static_cast<size_t>(sc.pot_batch_idx[r]) * D,
                            D * sizeof(float));
            }
            run_linear_f32_mt<false, false>(sc.pot_cls_in.data(), n_p_batch, potion_from_cls, sc.pot_from_cls.data(), D, false);

            for (int32_t r = 0; r < n_p_batch; ++r) {
                const int32_t b = sc.pot_batch_idx[r];
                const float* pfc = sc.pot_from_cls.data() + static_cast<size_t>(r) * D;
                for (int32_t sl = 0; sl < MAX_POTIONS; ++sl) {
                    int32_t pi = sc.p_slot_idx[b * MAX_POTIONS + sl];
                    if (pi < 0) continue;
                    const float* pt = sc.pot_tok.data() + static_cast<size_t>(pi) * D;
                    float* pc = sc.pot_ctx.data() + static_cast<size_t>(pi) * D;
#if defined(__AVX2__)
                    for (int32_t k = 0; k < D; k += 8) {
                        _mm256_storeu_ps(pc + k, _mm256_add_ps(_mm256_loadu_ps(pt + k), _mm256_loadu_ps(pfc + k)));
                    }
#else
                    for (int32_t k = 0; k < D; ++k) pc[k] = pt[k] + pfc[k];
#endif
                }
            }
            layernorm_batch_avx2(sc.pot_ctx.data(), n_pres_p, D, potion_ctx_norm_w.data(), potion_ctx_norm_b.data(), sc.pot_ctx.data());
            run_linear_f32_mt<false, false>(sc.pot_ctx.data(), n_pres_p, potion_q, sc.pot_q.data(), D, false);
            run_linear_f32_mt<false, false>(sc.pot_ctx.data(), n_pres_p, potion_unary, sc.pot_unary.data(), 1, false);
        }

        // Value Head: Linear(D, D) -> SiLU -> Linear(D, 1)
        run_linear_f32_mt<false, false>(sc.cls_buf.data(), B, val0, sc.val_mid.data(), D, false);
        const int32_t vtot = B * D;
        float* vm = sc.val_mid.data();
        for (int32_t i = 0; i < vtot; ++i) {
            vm[i] = vm[i] / (1.0f + std::exp(-vm[i]));
        }
        run_linear_f32_mt<false, false>(sc.val_mid.data(), B, val2, out_values, 1, false);

        // =====================================================================
        // 9. Pack 112 Action Logits:
        //    [0]      : End Turn
        //    [1..60]  : Hand[0..9] x Enemy[0..5] (w/ self/AoE k_self decoupling)
        //    [61..78] : Potion[0..2] x Enemy[0..5] (w/ self/AoE k_self decoupling)
        //    [79..94] : Choice16 (default extra_all[18..33], overridden below)
        //    [95..99] : Tail5 (extra_all[34..38])
        //    [100..111]: Potion[3..4] x Enemy[0..5] (w/ self/AoE k_self decoupling)
        // =====================================================================
        const float pair_scale = 1.0f / std::sqrt(static_cast<float>(D));
        for (int32_t b = 0; b < B; ++b) {
            float* lg = out_logits_112 + static_cast<size_t>(b) * MAX_ACTIONS_V23;
            lg[0] = sc.end_out.data()[b];

            const float* ks = sc.k_self.data() + static_cast<size_t>(b) * D;
            const float* hf = hand_feats + static_cast<size_t>(b) * MAX_HAND * OBS_HAND_F;

            // Actions 1..60: Hand x Enemy
            for (int32_t i = 0; i < MAX_HAND; ++i) {
                int32_t hi = sc.h_slot_idx[b * MAX_HAND + i];
                if (hi < 0) {
                    for (int32_t t = 0; t < MAX_ENEMIES; ++t) lg[1 + i * MAX_ENEMIES + t] = -1e9f;
                    continue;
                }
                const float* qi = sc.hq.data() + static_cast<size_t>(hi) * D;
                const float hu = sc.hunary.data()[hi];
                const bool is_single = (hf[i * OBS_HAND_F + 10] > 0.5f);
                for (int32_t t = 0; t < MAX_ENEMIES; ++t) {
                    if (t == 0 && !is_single) {
                        lg[1 + i * MAX_ENEMIES + 0] = dot_avx2(qi, ks, D) * pair_scale + hu;
                    } else {
                        int32_t ei = sc.e_slot_idx[b * MAX_ENEMIES + t];
                        if (ei >= 0) {
                            const float* kt = sc.ek.data() + static_cast<size_t>(ei) * D;
                            lg[1 + i * MAX_ENEMIES + t] = dot_avx2(qi, kt, D) * pair_scale + hu;
                        } else {
                            lg[1 + i * MAX_ENEMIES + t] = -1e9f;
                        }
                    }
                }
            }

            // Actions 61..78 (slots 0..2) and 100..111 (slots 3..4): Bilinear Potion x Enemy
            const float* pf = potion_feats ? (potion_feats + static_cast<size_t>(b) * MAX_POTIONS * POTION_OBS_F) : nullptr;
            for (int32_t sl = 0; sl < MAX_POTIONS; ++sl) {
                const int32_t base = (sl < 3) ? (61 + sl * MAX_ENEMIES) : (MAX_ACTIONS + (sl - 3) * MAX_ENEMIES);
                int32_t pi = sc.p_slot_idx[b * MAX_POTIONS + sl];
                if (pi < 0) {
                    for (int32_t t = 0; t < MAX_ENEMIES; ++t) lg[base + t] = -1e9f;
                    continue;
                }
                const float* pq = sc.pot_q.data() + static_cast<size_t>(pi) * D;
                const float pu = sc.pot_unary.data()[pi];
                const bool is_p_enemy = (pf != nullptr && pf[sl * POTION_OBS_F + 1] > 0.5f);
                for (int32_t t = 0; t < MAX_ENEMIES; ++t) {
                    if (t == 0 && !is_p_enemy) {
                        lg[base + 0] = dot_avx2(pq, ks, D) * pair_scale + pu;
                    } else {
                        int32_t ei = sc.e_slot_idx[b * MAX_ENEMIES + t];
                        if (ei >= 0) {
                            const float* kt = sc.ek.data() + static_cast<size_t>(ei) * D;
                            lg[base + t] = dot_avx2(pq, kt, D) * pair_scale + pu;
                        } else {
                            lg[base + t] = -1e9f;
                        }
                    }
                }
            }

            // Actions 79..99 default from extra_all[18..38] (21 floats: 79..94 choice16 + 95..99 tail5)
            std::memcpy(lg + 79, sc.extra_out.data() + static_cast<size_t>(b) * 39 + 18, 21 * sizeof(float));
        }

        // =====================================================================
        // 10. 2-Channel Equivariant Hand-Token Choice Head (Actions 79..88; Done=89 stays extra_all[28])
        // =====================================================================
        {
            int32_t n_ch = 0;
            for (int32_t b = 0; b < B; ++b) {
                bool is_remove = false;
                bool is_buff = false;
                if (choice_mode_oh != nullptr) {
                    const float* cm = choice_mode_oh + static_cast<size_t>(b) * NUM_CHOICE_MODES;
                    is_remove = (cm[1] > 0.5f) || (cm[5] > 0.5f) || (cm[6] > 0.5f);
                    is_buff   = (cm[2] > 0.5f) || (cm[8] > 0.5f);
                } else {
                    float g62 = globals[static_cast<size_t>(b) * OBS_GLOBAL_F + 62];
                    is_remove = (g62 > 0.5f);
                    is_buff   = (g62 < -0.5f);
                }
                if (!is_remove && !is_buff) continue;

                float* lg = out_logits_112 + static_cast<size_t>(b) * MAX_ACTIONS_V23;
                const float* cls_b = sc.cls_buf.data() + static_cast<size_t>(b) * D;
                for (int32_t i = 0; i < MAX_HAND; ++i) {
                    int32_t hi = sc.h_slot_idx[b * MAX_HAND + i];
                    if (hi >= 0) {
                        float* dst = sc.choice_in.data() + static_cast<size_t>(n_ch) * 2 * D;
                        std::memcpy(dst, sc.active_h.data() + static_cast<size_t>(hi) * D, D * sizeof(float));
                        std::memcpy(dst + D, cls_b, D * sizeof(float));
                        sc.ch_batch_idx[n_ch] = b;
                        sc.ch_slot_idx[n_ch] = i;
                        sc.ch_is_remove[n_ch] = is_remove ? 1 : 0;
                        n_ch++;
                    } else {
                        lg[79 + i] = -1e9f;
                    }
                }
            }
            if (n_ch > 0) {
                run_linear_f32_mt<false, true>(sc.choice_in.data(), n_ch, choice_hand_0, sc.choice_mid.data(), D, false);
                run_linear_f32_mt<false, false>(sc.choice_mid.data(), n_ch, choice_hand_2, sc.choice_out.data(), 2, false);
                for (int32_t c = 0; c < n_ch; ++c) {
                    int32_t b = sc.ch_batch_idx[c];
                    int32_t i = sc.ch_slot_idx[c];
                    int32_t ch = sc.ch_is_remove[c] ? 0 : 1;
                    out_logits_112[static_cast<size_t>(b) * MAX_ACTIONS_V23 + 79 + i] =
                        sc.choice_out.data()[static_cast<size_t>(c) * 2 + ch];
                }
            }
        }

        // =====================================================================
        // 11. Non-Hand Equivariant Candidate-Card Choice Head (Actions 79..94)
        //     Modes: Headbutt(3), LiquidMemories(7), DropletPrecog(9), Discover(10)
        // =====================================================================
        if (choice_card_ids != nullptr && choice_card_upg != nullptr && choice_mode_oh != nullptr) {
            int32_t n_cc_batch = 0;
            const int32_t cc_in_dim = 64 + static_card_f + 1; // 79
            // Actions 79..94 hold up to 16 non-hand choice candidates; cap at 16 so out_logits_112
            // never overflows or overwrites Potion slots 3..4 (100..111) when MAX_CHOICE_CANDS == 48!
            const int32_t cc_lim = std::min<int32_t>(std::min<int32_t>(MAX_CHOICE_CANDS, max_choice_cands), 16);
            for (int32_t b = 0; b < B; ++b) {
                const float* cm = choice_mode_oh + static_cast<size_t>(b) * NUM_CHOICE_MODES;
                const bool use_cand = (cm[3] > 0.5f) || (cm[7] > 0.5f) || (cm[9] > 0.5f) || (cm[10] > 0.5f);
                if (!use_cand) continue;

                std::memcpy(sc.cc_cls_in.data() + static_cast<size_t>(n_cc_batch) * D,
                            sc.cls_buf.data() + static_cast<size_t>(b) * D,
                            D * sizeof(float));

                const int32_t* cids = choice_card_ids + static_cast<size_t>(b) * MAX_CHOICE_CANDS;
                const uint8_t* cupgs = choice_card_upg + static_cast<size_t>(b) * MAX_CHOICE_CANDS;
                for (int32_t k = 0; k < cc_lim; ++k) {
                    int32_t cid = std::clamp<int32_t>(cids[k], 0, num_cards - 1);
                    float* dst = sc.cc_in.data() + static_cast<size_t>(n_cc_batch * cc_lim + k) * cc_in_dim;
                    // Exact CombatAgentV23 concat order: [card_emb(64), static_card_meta(14), upg(1)]
                    std::memcpy(dst, card_emb.data() + static_cast<size_t>(cid) * 64, 64 * sizeof(float));
                    std::memcpy(dst + 64, static_card_meta.data() + static_cast<size_t>(cid) * static_card_f,
                                static_card_f * sizeof(float));
                    dst[64 + static_card_f] = static_cast<float>(cupgs[k]);
                }
                sc.cc_batch_idx[n_cc_batch++] = b;
            }
            if (n_cc_batch > 0 && cc_lim > 0) {
                const int32_t n_cc_toks = n_cc_batch * cc_lim;
                run_linear_f32_mt<false, false>(sc.cc_cls_in.data(), n_cc_batch, choice_cand_q, sc.cc_q.data(), D, false);
                run_linear_f32_mt<false, true>(sc.cc_in.data(), n_cc_toks, choice_cand_proj0, sc.cc_mid.data(), D, false);
                run_linear_f32_mt<false, false>(sc.cc_mid.data(), n_cc_toks, choice_cand_proj2, sc.cc_tok.data(), D, false);
                run_linear_f32_mt<false, false>(sc.cc_tok.data(), n_cc_toks, choice_cand_unary, sc.cc_unary.data(), 1, false);

                for (int32_t r = 0; r < n_cc_batch; ++r) {
                    const int32_t b = sc.cc_batch_idx[r];
                    float* lg = out_logits_112 + static_cast<size_t>(b) * MAX_ACTIONS_V23;
                    const float* q_r = sc.cc_q.data() + static_cast<size_t>(r) * D;
                    for (int32_t k = 0; k < cc_lim; ++k) {
                        const int32_t idx = r * cc_lim + k;
                        const float* tok_k = sc.cc_tok.data() + static_cast<size_t>(idx) * D;
                        lg[79 + k] = dot_avx2(tok_k, q_r, D) * pair_scale + sc.cc_unary.data()[idx];
                    }
                }
            }
        }
    }
};

} // namespace sts2
