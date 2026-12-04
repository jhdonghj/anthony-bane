#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include "../src/search_c_api.cpp"

// ============================================================================
// Built-in C++ Unit Tests (8 Comprehensive Checks)
// Returns 0 on ALL PASS, else bitmask of failed checks.
// ============================================================================
namespace {

struct TestObsPackV3 {
    int cap;
    std::vector<float> globals, relic_bits, act_feats, cand_feats;
    std::vector<int32_t> act_types, act_eids, deck_eids, relic_eids;
    std::vector<uint8_t> deck_counts, deck_meta, e_pwr_tok, cand_mask, is_macro;
    std::vector<int16_t> p_pwr_ids, p_pwr_amts, e_pwr_ids, e_pwr_amts, cand_src, cand_dst, cand_sem;
    std::vector<float> priv_globals, priv_tok_feats;
    std::vector<int32_t> priv_tok_types, priv_tok_eids;
    std::vector<uint8_t> is_combat_end;
    std::vector<float> leaf_hp_frac;

    explicit TestObsPackV3(int c) : cap(c) {
        globals.assign(static_cast<size_t>(c) * OBS_GLOBAL_F, 0.0f);
        relic_bits.assign(static_cast<size_t>(c) * OBS_RELIC_BITS, 0.0f);
        act_types.assign(static_cast<size_t>(c) * OBS_MAX_ACTIVE, 0);
        act_eids.assign(static_cast<size_t>(c) * OBS_MAX_ACTIVE, 0);
        act_feats.assign(static_cast<size_t>(c) * OBS_MAX_ACTIVE * OBS_TOKEN_F, 0.0f);
        deck_eids.assign(static_cast<size_t>(c) * OBS_MAX_DECK_BAG, 0);
        deck_counts.assign(static_cast<size_t>(c) * OBS_MAX_DECK_BAG * 3, 0);
        deck_meta.assign(static_cast<size_t>(c) * OBS_MAX_DECK_BAG * 2, 0);
        relic_eids.assign(static_cast<size_t>(c) * OBS_MAX_RELIC_BAG, 0);
        p_pwr_ids.assign(static_cast<size_t>(c) * OBS_MAX_POWERS, 0);
        p_pwr_amts.assign(static_cast<size_t>(c) * OBS_MAX_POWERS, 0);
        e_pwr_tok.assign(static_cast<size_t>(c) * OBS_MAX_ENEMIES, 255);
        e_pwr_ids.assign(static_cast<size_t>(c) * OBS_MAX_ENEMIES * OBS_MAX_POWERS, 0);
        e_pwr_amts.assign(static_cast<size_t>(c) * OBS_MAX_ENEMIES * OBS_MAX_POWERS, 0);
        cand_mask.assign(static_cast<size_t>(c) * OBS_MAX_CANDS, 0);
        cand_src.assign(static_cast<size_t>(c) * OBS_MAX_CANDS, 0);
        cand_dst.assign(static_cast<size_t>(c) * OBS_MAX_CANDS, 0);
        cand_sem.assign(static_cast<size_t>(c) * OBS_MAX_CANDS, 0);
        cand_feats.assign(static_cast<size_t>(c) * OBS_MAX_CANDS * OBS_CAND_F, 0.0f);
        is_macro.assign(static_cast<size_t>(c), 0);
        priv_globals.assign(static_cast<size_t>(c) * PRIV_GLOBAL_F, 0.0f);
        priv_tok_types.assign(static_cast<size_t>(c) * PRIV_MAX_TOKENS, 0);
        priv_tok_eids.assign(static_cast<size_t>(c) * PRIV_MAX_TOKENS, 0);
        priv_tok_feats.assign(static_cast<size_t>(c) * PRIV_MAX_TOKENS * PRIV_TOK_F, 0.0f);
        is_combat_end.assign(static_cast<size_t>(c), 0);
        leaf_hp_frac.assign(static_cast<size_t>(c), 0.0f);
    }

    bool public_eq(const TestObsPackV3& o) const {
        return globals == o.globals && relic_bits == o.relic_bits &&
               act_types == o.act_types && act_eids == o.act_eids && act_feats == o.act_feats &&
               deck_eids == o.deck_eids && deck_counts == o.deck_counts && deck_meta == o.deck_meta &&
               relic_eids == o.relic_eids && p_pwr_ids == o.p_pwr_ids && p_pwr_amts == o.p_pwr_amts &&
               e_pwr_tok == o.e_pwr_tok && e_pwr_ids == o.e_pwr_ids && e_pwr_amts == o.e_pwr_amts &&
               cand_mask == o.cand_mask && cand_src == o.cand_src && cand_dst == o.cand_dst &&
               cand_sem == o.cand_sem && cand_feats == o.cand_feats && is_macro == o.is_macro;
    }

    bool priv_eq(const TestObsPackV3& o) const {
        return priv_globals == o.priv_globals && priv_tok_types == o.priv_tok_types &&
               priv_tok_eids == o.priv_tok_eids && priv_tok_feats == o.priv_tok_feats;
    }
};

} // namespace

static int32_t run_search_unit_tests(int32_t* out_passed, int32_t* out_total) {
    int passed = 0, total = 0;
    int32_t fail_mask = 0;
    auto check = [&](int bit, bool cond) {
        total++;
        if (cond) passed++;
        else fail_mask |= (1 << bit);
    };

    // Test 0: Strict No-S/L Determinization (all 17 RNGs replaced, draw pile shuffled, multiset preserved,
    //         public obs invariant, AND bit-exact canonical invariance of determinized state + priv obs!)
    {
        RunState src{};
        run_reset(src, 123456ULL, 10, 0.0f);
        start_run_combat(src, 9, 0);
        auto& p = src.combat.player;
        p.draw.clear();
        for (int i = 0; i < 16; ++i) {
            CardInstance ci{};
            ci.id = kDraftIcUncommon[i];
            p.draw.push_back(ci);
        }
        p.powers.set(PowerId::BLUR_POWER, 3);
        p.powers.set(PowerId::STRENGTH_POWER, -2);
        src.combat.enemies[0].powers.set(PowerId::CURL_UP_POWER, 6);

        // Permute hidden draw pile AND corrupt all 17 hidden RNG streams in src_perm
        RunState src_perm = src;
        std::reverse(src_perm.combat.player.draw.cards, src_perm.combat.player.draw.cards + 16);
        src_perm.map_rng.seed(999001ULL);
        src_perm.encounter_rng.seed(999002ULL);
        src_perm.reward_rng.seed(999003ULL);
        src_perm.shop_rng.seed(999004ULL);
        src_perm.event_rng.seed(999005ULL);
        src_perm.combat_seed_rng.seed(999006ULL);
        src_perm.combat.shuffle_rng.seed(999007ULL);
        src_perm.combat.combat_rng.seed(999008ULL);
        src_perm.combat.monster_ai_rng.seed(999009ULL);
        src_perm.combat.target_rng.seed(999010ULL);
        src_perm.combat.card_select_rng.seed(999011ULL);
        for (int e = 0; e < MAX_ENEMIES; ++e) {
            src_perm.combat.enemies[e].ai_rng.seed(999100ULL + static_cast<uint64_t>(e));
        }

        RunState d1{}, d2{}, d1_perm{};
        run_clone_determinized_strict_v3(src, d1, 11111ULL);
        run_clone_determinized_strict_v3(src, d2, 22222ULL);
        run_clone_determinized_strict_v3(src_perm, d1_perm, 11111ULL);

        auto rng_diff = [](const Rng& a, const Rng& b) {
            return std::memcmp(&a, &b, sizeof(Rng)) != 0;
        };
        bool all_17_rngs_changed =
            rng_diff(src.map_rng, d1.map_rng) &&
            rng_diff(src.encounter_rng, d1.encounter_rng) &&
            rng_diff(src.reward_rng, d1.reward_rng) &&
            rng_diff(src.shop_rng, d1.shop_rng) &&
            rng_diff(src.event_rng, d1.event_rng) &&
            rng_diff(src.combat_seed_rng, d1.combat_seed_rng) &&
            rng_diff(src.combat.shuffle_rng, d1.combat.shuffle_rng) &&
            rng_diff(src.combat.combat_rng, d1.combat.combat_rng) &&
            rng_diff(src.combat.monster_ai_rng, d1.combat.monster_ai_rng) &&
            rng_diff(src.combat.target_rng, d1.combat.target_rng) &&
            rng_diff(src.combat.card_select_rng, d1.combat.card_select_rng) &&
            rng_diff(d1.combat.combat_rng, d2.combat.combat_rng);
        for (int e = 0; e < MAX_ENEMIES; ++e) {
            all_17_rngs_changed = all_17_rngs_changed &&
                rng_diff(src.combat.enemies[e].ai_rng, d1.combat.enemies[e].ai_rng) &&
                rng_diff(d1.combat.enemies[e].ai_rng, d2.combat.enemies[e].ai_rng);
        }

        int diff_pos_1 = 0, diff_pos_12 = 0;
        for (int i = 0; i < 16; ++i) {
            if (src.combat.player.draw.cards[i].id != d1.combat.player.draw.cards[i].id) diff_pos_1++;
            if (d1.combat.player.draw.cards[i].id != d2.combat.player.draw.cards[i].id) diff_pos_12++;
        }

        // Exact bit-identical determinized state despite permuted hidden draw pile & mutated 17 RNGs!
        bool canonical_bit_exact = (std::memcmp(&d1, &d1_perm, sizeof(RunState)) == 0);

        // Public obs bit-identical between src, src_perm, and d1; priv obs bit-identical between d1 and d1_perm (and differs from src!)
        TestObsPackV3 o_src(1), o_d1(1), o_d1p(1);
        int32_t ea1[OBS_MAX_CANDS], ea2[OBS_MAX_CANDS], ea3[OBS_MAX_CANDS];
        auto enc = [](const RunState& st, TestObsPackV3& o, int32_t* ea) {
            encode_obs(
                st, o.globals.data(), o.relic_bits.data(),
                o.act_types.data(), o.act_eids.data(), o.act_feats.data(),
                o.deck_eids.data(), o.deck_counts.data(), o.deck_meta.data(), o.relic_eids.data(),
                o.p_pwr_ids.data(), o.p_pwr_amts.data(),
                o.e_pwr_tok.data(), o.e_pwr_ids.data(), o.e_pwr_amts.data(),
                o.cand_mask.data(), o.cand_src.data(), o.cand_dst.data(), o.cand_sem.data(), o.cand_feats.data(),
                ea, o.is_macro.data(),
                o.priv_globals.data(), o.priv_tok_types.data(), o.priv_tok_eids.data(), o.priv_tok_feats.data());
        };
        enc(src, o_src, ea1);
        enc(d1, o_d1, ea2);
        enc(d1_perm, o_d1p, ea3);

        bool pub_inv = o_src.public_eq(o_d1) && o_d1.public_eq(o_d1p);
        bool priv_inv = o_d1.priv_eq(o_d1p) && !o_src.priv_eq(o_d1);

        check(0, all_17_rngs_changed && diff_pos_1 >= 8 && diff_pos_12 >= 8 &&
                 canonical_bit_exact && pub_inv && priv_inv);
    }

    // Test 1: CHOICE_DROPLET_PRECOG determinization remaps candidate indices cleanly (incl. duplicates)
    {
        RunState src{};
        run_reset(src, 223456ULL, 10, 0.0f);
        start_run_combat(src, 9, 0);
        auto& p = src.combat.player;
        p.draw.clear();
        for (int i = 0; i < 12; ++i) {
            CardInstance ci{};
            ci.id = (i < 3) ? CardId::STRIKE_IRONCLAD : kDraftIcUncommon[i];
            p.draw.push_back(ci);
        }
        src.combat.choice.mode = CHOICE_DROPLET_PRECOG;
        src.combat.choice.num_candidates = 12;
        for (int i = 0; i < 12; ++i) src.combat.choice.candidates[i] = static_cast<uint8_t>(i);

        RunState dst{};
        run_clone_determinized_strict_v3(src, dst, 987654ULL);
        int shuffled = 0;
        bool exact_remap = true;
        uint8_t seen[12] = {};
        for (int k = 0; k < 12; ++k) {
            if (dst.combat.player.draw.cards[k].id != src.combat.player.draw.cards[k].id) shuffled++;
            uint8_t mapped_idx = dst.combat.choice.candidates[k];
            if (mapped_idx >= 12 || seen[mapped_idx] ||
                dst.combat.player.draw.cards[mapped_idx].id != src.combat.player.draw.cards[k].id) {
                exact_remap = false;
            } else {
                seen[mapped_idx] = 1;
            }
        }
        check(1, shuffled >= 6 && exact_remap);
    }

    // Test 2: PIMC-MCTS rescues a lethal blunder AND is bit-invariant to hidden draw order under leaf_priv=1!
    {
        auto run_lethal = [&](bool permute_hidden, int32_t emit_priv, int32_t& out_c, float& out_q, uint8_t& out_f,
                              std::vector<int32_t>& captured_priv_eids) -> bool {
            SearchVecEnvV3* v = s3_vec_create(1, 333ULL, 10);
            RunState& r = v->envs[0];
            start_run_combat(r, 9, 0);
            auto& s = r.combat;
            auto& p = s.player;
            p.hp = 10; p.max_hp = 80; p.block = 0; p.energy = 2;
            p.powers.clear();
            p.powers.set(PowerId::DISINTEGRATION_POWER, 50);
            p.hand.clear();
            CardInstance st{}; st.id = CardId::STRIKE_IRONCLAD; st.cost_override = 1;
            p.hand.push_back(st);
            p.hand.push_back(st);
            p.draw.clear();
            for (int i = 0; i < 10; ++i) {
                CardInstance dc{}; dc.id = kDraftIcUncommon[i];
                p.draw.push_back(dc);
            }
            if (permute_hidden) {
                std::reverse(p.draw.cards, p.draw.cards + p.draw.count);
                s.shuffle_rng.seed(555555ULL);
                s.combat_rng.seed(666666ULL);
                r.reward_rng.seed(777777ULL);
            }
            s.num_enemies = 1;
            s.enemies[0].alive = 1; s.enemies[0].hp = 12; s.enemies[0].max_hp = 50; s.enemies[0].block = 0;
            s.enemies[0].powers.clear();
            s.enemies[0].intent_type = INTENT_ATTACK; s.enemies[0].intent_dmg = 99; s.enemies[0].intent_hits = 1;

            TestObsPackV3 root_obs(1);
            uint8_t nleg = 0;
            int32_t env0 = 0;
            s3_vec_get_obs_subset(
                v, &env0, 1,
                root_obs.globals.data(), root_obs.relic_bits.data(),
                root_obs.act_types.data(), root_obs.act_eids.data(), root_obs.act_feats.data(),
                root_obs.deck_eids.data(), root_obs.deck_counts.data(), root_obs.deck_meta.data(), root_obs.relic_eids.data(),
                root_obs.p_pwr_ids.data(), root_obs.p_pwr_amts.data(),
                root_obs.e_pwr_tok.data(), root_obs.e_pwr_ids.data(), root_obs.e_pwr_amts.data(),
                root_obs.cand_mask.data(), root_obs.cand_src.data(), root_obs.cand_dst.data(),
                root_obs.cand_sem.data(), root_obs.cand_feats.data(), root_obs.is_macro.data(),
                &nleg, nullptr, nullptr, nullptr, nullptr, nullptr);

            int c_end = -1, c_strike = -1;
            for (int c = 0; c < OBS_MAX_CANDS; ++c) {
                if (!root_obs.cand_mask[c]) continue;
                if (v->cur_cand_env_acts[c] == 0) c_end = c;
                else c_strike = c;
            }
            std::vector<float> root_lg(OBS_MAX_CANDS, -1e9f);
            if (c_end >= 0) root_lg[c_end] = 2.0f;
            if (c_strike >= 0) root_lg[c_strike] = 0.0f;
            float root_v = 0.5f;

            s3_search_configure(v, 4, 8, 1.0f, 0.02f, 0.0f, 0.05f, 1, 1.0f, 0.0f, 0.0f, 0.9995f, 0, 0.0f);
            s3_search_init_roots(v, &env0, 1, root_lg.data(), &root_v, 7777ULL);

            TestObsPackV3 lobs(4);
            captured_priv_eids.clear();
            for (int sim = 0; sim < 8; ++sim) {
                int32_t bc = s3_search_select_leaves(
                    v, emit_priv,
                    lobs.globals.data(), lobs.relic_bits.data(),
                    lobs.act_types.data(), lobs.act_eids.data(), lobs.act_feats.data(),
                    lobs.deck_eids.data(), lobs.deck_counts.data(), lobs.deck_meta.data(), lobs.relic_eids.data(),
                    lobs.p_pwr_ids.data(), lobs.p_pwr_amts.data(),
                    lobs.e_pwr_tok.data(), lobs.e_pwr_ids.data(), lobs.e_pwr_amts.data(),
                    lobs.cand_mask.data(), lobs.cand_src.data(), lobs.cand_dst.data(),
                    lobs.cand_sem.data(), lobs.cand_feats.data(), lobs.is_macro.data(),
                    lobs.priv_globals.data(), lobs.priv_tok_types.data(), lobs.priv_tok_eids.data(), lobs.priv_tok_feats.data(),
                    lobs.is_combat_end.data(), lobs.leaf_hp_frac.data());
                if (bc > 0) {
                    captured_priv_eids.insert(
                        captured_priv_eids.end(),
                        lobs.priv_tok_eids.begin(),
                        lobs.priv_tok_eids.begin() + static_cast<size_t>(bc) * PRIV_MAX_TOKENS);
                    std::vector<float> l_logits(static_cast<size_t>(bc) * OBS_MAX_CANDS, 0.0f);
                    std::vector<float> l_vals(static_cast<size_t>(bc), 0.5f);
                    for (int b = 0; b < bc; ++b) {
                        // Make leaf value slightly depend on priv_tok_eids when emit_priv=1 to prove zero leakage!
                        if (emit_priv && !lobs.is_combat_end[b]) {
                            l_vals[b] = 0.5f + 1e-5f * static_cast<float>(lobs.priv_tok_eids[b * PRIV_MAX_TOKENS] % 17);
                        } else if (lobs.is_combat_end[b]) {
                            l_vals[b] = 0.8f;
                        }
                    }
                    s3_search_expand_and_backprop(v, bc, l_logits.data(), l_vals.data());
                }
            }
            s3_search_get_actions(v, &out_c, &out_q, &out_f);
            bool ok = (c_strike >= 0 && out_c == c_strike && out_f == 1 && out_q > 0.45f);
            s3_vec_destroy(v);
            return ok;
        };

        int32_t c0 = -1, c1 = -1, c2 = -1;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
        uint8_t f0 = 0, f1 = 0, f2 = 0;
        std::vector<int32_t> pe0, pe1, pe2;
        bool ok0 = run_lethal(false, 0, c0, q0, f0, pe0);
        bool ok1 = run_lethal(false, 1, c1, q1, f1, pe1);
        bool ok2 = run_lethal(true,  1, c2, q2, f2, pe2);
        // Must rescue in all 3 cases, AND hidden-permuted run with leaf_priv=1 must be BIT-IDENTICAL to unpermuted!
        bool no_sl_priv = (c1 == c2 && q1 == q2 && f1 == f2 && pe1 == pe2 && !pe1.empty());
        check(2, ok0 && ok1 && ok2 && no_sl_priv);
    }

    // Test 3: Bit-Exact Reproducibility of Multi-Env Batched MCTS (8 envs, W=4, K=8, emit_priv=1)
    {
        auto run_batch = [&](std::vector<int32_t>& out_c, std::vector<float>& out_q, std::vector<uint8_t>& out_f) {
            constexpr int N = 8, W = 4, K = 8;
            SearchVecEnvV3* v = s3_vec_create(N, 8888ULL, 10);
            std::vector<int32_t> ids(N);
            for (int i = 0; i < N; ++i) {
                ids[i] = i;
                start_run_combat(v->envs[i], 9 + (i % 4), 0);
            }
            TestObsPackV3 robs(N);
            s3_vec_get_obs_subset(
                v, ids.data(), N,
                robs.globals.data(), robs.relic_bits.data(),
                robs.act_types.data(), robs.act_eids.data(), robs.act_feats.data(),
                robs.deck_eids.data(), robs.deck_counts.data(), robs.deck_meta.data(), robs.relic_eids.data(),
                robs.p_pwr_ids.data(), robs.p_pwr_amts.data(),
                robs.e_pwr_tok.data(), robs.e_pwr_ids.data(), robs.e_pwr_amts.data(),
                robs.cand_mask.data(), robs.cand_src.data(), robs.cand_dst.data(),
                robs.cand_sem.data(), robs.cand_feats.data(), robs.is_macro.data(),
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);

            std::vector<float> r_lg(N * OBS_MAX_CANDS, 0.0f);
            std::vector<float> r_v(N, 0.6f);
            for (int i = 0; i < N; ++i) {
                for (int c = 0; c < OBS_MAX_CANDS; ++c) {
                    r_lg[i * OBS_MAX_CANDS + c] = robs.cand_mask[i * OBS_MAX_CANDS + c]
                        ? (0.1f * static_cast<float>((c * 7 + i * 3) % 11)) : -1e9f;
                }
            }
            s3_search_configure(v, W, K, 1.0f, 0.03f, 0.0f, 0.05f, 1, 1.0f, 0.0f, 0.0f, 0.9995f, 2, 0.005f);
            s3_search_init_roots(v, ids.data(), N, r_lg.data(), r_v.data(), 424242ULL);

            TestObsPackV3 lobs(N * W);
            for (int sim = 0; sim < K; ++sim) {
                int32_t bc = s3_search_select_leaves(
                    v, 1,
                    lobs.globals.data(), lobs.relic_bits.data(),
                    lobs.act_types.data(), lobs.act_eids.data(), lobs.act_feats.data(),
                    lobs.deck_eids.data(), lobs.deck_counts.data(), lobs.deck_meta.data(), lobs.relic_eids.data(),
                    lobs.p_pwr_ids.data(), lobs.p_pwr_amts.data(),
                    lobs.e_pwr_tok.data(), lobs.e_pwr_ids.data(), lobs.e_pwr_amts.data(),
                    lobs.cand_mask.data(), lobs.cand_src.data(), lobs.cand_dst.data(),
                    lobs.cand_sem.data(), lobs.cand_feats.data(), lobs.is_macro.data(),
                    lobs.priv_globals.data(), lobs.priv_tok_types.data(), lobs.priv_tok_eids.data(), lobs.priv_tok_feats.data(),
                    lobs.is_combat_end.data(), lobs.leaf_hp_frac.data());
                if (bc > 0) {
                    std::vector<float> l_lg(static_cast<size_t>(bc) * OBS_MAX_CANDS, 0.0f);
                    std::vector<float> l_v(static_cast<size_t>(bc), 0.0f);
                    for (int b = 0; b < bc; ++b) {
                        float v_syn = 0.5f + 0.3f * lobs.leaf_hp_frac[b]
                            + 0.05f * lobs.priv_globals[b * PRIV_GLOBAL_F + 6];
                        l_v[b] = std::clamp(v_syn, 0.01f, 0.99f);
                        for (int c = 0; c < OBS_MAX_CANDS; ++c) {
                            l_lg[b * OBS_MAX_CANDS + c] = 0.05f * static_cast<float>((c + b) % 9);
                        }
                    }
                    s3_search_expand_and_backprop(v, bc, l_lg.data(), l_v.data());
                }
            }
            out_c.resize(N); out_q.resize(N); out_f.resize(N);
            s3_search_get_actions(v, out_c.data(), out_q.data(), out_f.data());
            s3_vec_destroy(v);
        };

        std::vector<int32_t> cA, cB;
        std::vector<float> qA, qB;
        std::vector<uint8_t> fA, fB;
        run_batch(cA, qA, fA);
        run_batch(cB, qB, fB);
        check(3, cA == cB && qA == qB && fA == fB);
    }

    // Test 4: Multi-world Q averaging & select_mode == 2 order-independence (no double-margin bug)
    {
        SearchVecEnvV3* v = s3_vec_create(1, 444ULL, 10);
        s3_search_configure(v, 4, 16, 1.0f, 0.03f, 0.0f, 0.05f, 1, 1.0f, 0.0f, 0.0f, 0.9995f, 2, 0.005f);
        v->active_n_search = 1;
        v->ensure_search_buffers(1);
        v->search_env_ids[0] = 0;
        v->search_greedy_cands[0] = 0;
        // Across 4 worlds: c0 has vis=40, Q=0.500; c1 has vis=20, Q=0.506; c2 has vis=20, Q=0.515 (avg of 0.43 & 0.60!)
        for (int w = 0; w < 4; ++w) {
            WorldTreeV3& tr = v->trees[w];
            tr.nodes.clear();
            tr.edges.clear();
            SearchNodeV3 root{};
            root.expanded = 1;
            root.init_v = 0.500f;
            root.visits = 20;
            root.edge_offset = 0;
            root.num_edges = 3;
            tr.nodes.push_back(root);
            SearchEdgeV3 e0{}; e0.cand_idx = 0; e0.prior = 0.5f; e0.visits = 10; e0.value_sum = 5.000f;
            SearchEdgeV3 e1{}; e1.cand_idx = 1; e1.prior = 0.3f; e1.visits = 5;  e1.value_sum = 2.530f;
            SearchEdgeV3 e2{}; e2.cand_idx = 2; e2.prior = 0.2f; e2.visits = 5;  e2.value_sum = (w < 2) ? 2.150f : 3.000f;
            tr.edges.push_back(e0);
            tr.edges.push_back(e1);
            tr.edges.push_back(e2);
        }
        int32_t chosen = -1;
        float best_q = 0.0f;
        uint8_t flipped = 0;
        s3_search_get_actions(v, &chosen, &best_q, &flipped);
        // Expected Q(c2) = (2*2.15 + 2*3.00) / 20 = 10.30 / 20 = 0.515
        bool ok_m2 = (chosen == 2 && flipped == 1 && std::fabs(best_q - 0.515f) < 1e-4f);
        s3_vec_destroy(v);
        check(4, ok_m2);
    }

    // Test 5: Combat terminal win/loss alignment (Act 3 Boss 1 -> Boss 2 combat_end_leaf + zero priv on combat_end + Boss 2 run win = 1.0)
    {
        SearchVecEnvV3* v = s3_vec_create(2, 666ULL, 10);
        // Env 0: Act 3 Boss 1 (boss_stage=0) -> 1 Strike kills -> combat_end_leaf -> Boss 2!
        {
            RunState& r = v->envs[0];
            enter_act(r, 3);
            r.current_room_type = MPT_BOSS;
            r.boss_stage = 0;
            int enc = pick_act_encounter(r, 2);
            start_run_combat(r, enc, 2);
            auto& s = r.combat;
            auto& p = s.player;
            p.hp = 60; p.max_hp = 80; p.energy = 3;
            p.hand.clear();
            CardInstance st{}; st.id = CardId::STRIKE_IRONCLAD; st.cost_override = 1;
            p.hand.push_back(st);
            for (int i = 0; i < s.num_enemies; ++i) {
                if (i == 0) { s.enemies[i].alive = 1; s.enemies[i].hp = 1; s.enemies[i].block = 0; s.enemies[i].powers.clear(); }
                else { s.enemies[i].alive = 0; s.enemies[i].hp = 0; }
            }
        }
        // Env 1: Act 3 Boss 2 (boss_stage=1) -> 1 Strike wins full run -> done=1, won=1, step_reward=1.0!
        {
            RunState& r = v->envs[1];
            enter_act(r, 3);
            r.current_room_type = MPT_BOSS;
            r.boss_stage = 1;
            int enc = pick_act_encounter(r, 2);
            start_run_combat(r, enc, 2);
            auto& s = r.combat;
            auto& p = s.player;
            p.hp = 60; p.max_hp = 80; p.energy = 3;
            p.hand.clear();
            CardInstance st{}; st.id = CardId::STRIKE_IRONCLAD; st.cost_override = 1;
            p.hand.push_back(st);
            for (int i = 0; i < s.num_enemies; ++i) {
                if (i == 0) { s.enemies[i].alive = 1; s.enemies[i].hp = 1; s.enemies[i].block = 0; s.enemies[i].powers.clear(); }
                else { s.enemies[i].alive = 0; s.enemies[i].hp = 0; }
            }
        }

        int32_t ids[2] = {0, 1};
        TestObsPackV3 robs(2);
        s3_vec_get_obs_subset(
            v, ids, 2,
            robs.globals.data(), robs.relic_bits.data(),
            robs.act_types.data(), robs.act_eids.data(), robs.act_feats.data(),
            robs.deck_eids.data(), robs.deck_counts.data(), robs.deck_meta.data(), robs.relic_eids.data(),
            robs.p_pwr_ids.data(), robs.p_pwr_amts.data(),
            robs.e_pwr_tok.data(), robs.e_pwr_ids.data(), robs.e_pwr_amts.data(),
            robs.cand_mask.data(), robs.cand_src.data(), robs.cand_dst.data(),
            robs.cand_sem.data(), robs.cand_feats.data(), robs.is_macro.data(),
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);

        std::vector<float> r_lg(2 * OBS_MAX_CANDS, -1e9f);
        for (int e = 0; e < 2; ++e) {
            for (int c = 0; c < OBS_MAX_CANDS; ++c) {
                if (robs.cand_mask[e * OBS_MAX_CANDS + c] && v->cur_cand_env_acts[e * OBS_MAX_CANDS + c] != 0) {
                    r_lg[e * OBS_MAX_CANDS + c] = 5.0f;
                    break;
                }
            }
        }
        float r_v[2] = {0.5f, 0.5f};

        s3_search_configure(v, 4, 4, 1.0f, 0.03f, 0.0f, 0.05f, 1, 1.0f, 0.0f, 0.0f, 0.9995f, 0, 0.0f);
        s3_search_init_roots(v, ids, 2, r_lg.data(), r_v, 9999ULL);

        TestObsPackV3 lobs(8);
        // Pre-fill priv_globals with sentinel 99.0f to verify combat_end_leaf zeros it!
        std::fill(lobs.priv_globals.begin(), lobs.priv_globals.end(), 99.0f);

        int32_t bc = s3_search_select_leaves(
            v, 1,
            lobs.globals.data(), lobs.relic_bits.data(),
            lobs.act_types.data(), lobs.act_eids.data(), lobs.act_feats.data(),
            lobs.deck_eids.data(), lobs.deck_counts.data(), lobs.deck_meta.data(), lobs.relic_eids.data(),
            lobs.p_pwr_ids.data(), lobs.p_pwr_amts.data(),
            lobs.e_pwr_tok.data(), lobs.e_pwr_ids.data(), lobs.e_pwr_amts.data(),
            lobs.cand_mask.data(), lobs.cand_src.data(), lobs.cand_dst.data(),
            lobs.cand_sem.data(), lobs.cand_feats.data(), lobs.is_macro.data(),
            lobs.priv_globals.data(), lobs.priv_tok_types.data(), lobs.priv_tok_eids.data(), lobs.priv_tok_feats.data(),
            lobs.is_combat_end.data(), lobs.leaf_hp_frac.data());

        // Env 0 (trees 0..3) produces 4 combat_end_leafs; Env 1 (trees 4..7) immediately hits done=1, won=1 terminal!
        bool ok_term = (bc == 4);
        for (int b = 0; b < bc; ++b) {
            if (v->leaf_tree_idx[b] != b) ok_term = false;
            if (lobs.is_combat_end[b] != 1) ok_term = false;
            if (lobs.priv_globals[b * PRIV_GLOBAL_F] != 0.0f) ok_term = false; // MUST be zeroed!
            const WorldTreeV3& tr = v->trees[b];
            const SearchNodeV3& leaf = tr.nodes[tr.pending_leaf];
            if (!leaf.combat_end_leaf || leaf.state.boss_stage != 1 || leaf.state.phase != PHASE_COMBAT) ok_term = false;
            if (std::fabs(tr.edges[leaf.parent_edge].step_reward) > 1e-6f) ok_term = false; // zero-shaping!
        }
        // Env 1 trees 4..7 must have backed up exact 1.0f run-win reward!
        for (int t = 4; t < 8; ++t) {
            const WorldTreeV3& tr = v->trees[t];
            if (tr.nodes.size() < 2) { ok_term = false; break; }
            const SearchNodeV3& leaf = tr.nodes[1];
            const SearchEdgeV3& pe = tr.edges[leaf.parent_edge];
            if (!leaf.terminal || !leaf.state.done || !leaf.state.won) ok_term = false;
            if (std::fabs(pe.step_reward - 1.0f) > 1e-6f || pe.visits != 1 || std::fabs(pe.value_sum - 1.0f) > 1e-6f) ok_term = false;
        }
        // Expand Env 0 combat_end_leafs -> must become cached terminals (no Boss 2 expansion!)
        std::vector<float> l_lg(static_cast<size_t>(bc) * OBS_MAX_CANDS, 0.0f);
        std::vector<float> l_v(static_cast<size_t>(bc), 0.72f);
        s3_search_expand_and_backprop(v, bc, l_lg.data(), l_v.data());
        for (int b = 0; b < bc; ++b) {
            const SearchNodeV3& leaf = v->trees[b].nodes[1];
            if (!leaf.terminal || leaf.num_edges != 0 || std::fabs(leaf.terminal_val - 0.72f) > 1e-5f) ok_term = false;
        }
        s3_vec_destroy(v);
        check(5, ok_term);
    }

    // Test 6: Native T=48 Power-Entity Attachment & [0..47] pointer bounds in packed leaves
    {
        SearchVecEnvV3* v = s3_vec_create(1, 777ULL, 10);
        RunState& r = v->envs[0];
        start_run_combat(r, 1, 0); // Multi-enemy
        r.combat.player.powers.set(PowerId::BLUR_POWER, 4);
        r.combat.player.powers.set(PowerId::STRENGTH_POWER, -3);
        r.combat.enemies[0].powers.set(PowerId::CURL_UP_POWER, 8);
        r.combat.player.energy = 3;
        r.combat.player.hand.clear();
        CardInstance def{}; def.id = CardId::DEFEND_IRONCLAD; def.cost_override = 1;
        r.combat.player.hand.push_back(def);

        int32_t env0 = 0;
        TestObsPackV3 robs(1);
        s3_vec_get_obs_subset(
            v, &env0, 1,
            robs.globals.data(), robs.relic_bits.data(),
            robs.act_types.data(), robs.act_eids.data(), robs.act_feats.data(),
            robs.deck_eids.data(), robs.deck_counts.data(), robs.deck_meta.data(), robs.relic_eids.data(),
            robs.p_pwr_ids.data(), robs.p_pwr_amts.data(),
            robs.e_pwr_tok.data(), robs.e_pwr_ids.data(), robs.e_pwr_amts.data(),
            robs.cand_mask.data(), robs.cand_src.data(), robs.cand_dst.data(),
            robs.cand_sem.data(), robs.cand_feats.data(), robs.is_macro.data(),
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);

        std::vector<float> r_lg(OBS_MAX_CANDS, -1e9f);
        for (int c = 0; c < OBS_MAX_CANDS; ++c) {
            if (robs.cand_mask[c] && v->cur_cand_env_acts[c] != 0) { r_lg[c] = 5.0f; break; }
        }
        float r_v = 0.5f;
        s3_search_configure(v, 2, 2, 1.0f, 0.03f, 0.0f, 0.05f, 1, 1.0f, 0.0f, 0.0f, 0.9995f, 0, 0.0f);
        s3_search_init_roots(v, &env0, 1, r_lg.data(), &r_v, 1111ULL);

        TestObsPackV3 lobs(2);
        int32_t bc = s3_search_select_leaves(
            v, 0,
            lobs.globals.data(), lobs.relic_bits.data(),
            lobs.act_types.data(), lobs.act_eids.data(), lobs.act_feats.data(),
            lobs.deck_eids.data(), lobs.deck_counts.data(), lobs.deck_meta.data(), lobs.relic_eids.data(),
            lobs.p_pwr_ids.data(), lobs.p_pwr_amts.data(),
            lobs.e_pwr_tok.data(), lobs.e_pwr_ids.data(), lobs.e_pwr_amts.data(),
            lobs.cand_mask.data(), lobs.cand_src.data(), lobs.cand_dst.data(),
            lobs.cand_sem.data(), lobs.cand_feats.data(), lobs.is_macro.data(),
            nullptr, nullptr, nullptr, nullptr,
            lobs.is_combat_end.data(), lobs.leaf_hp_frac.data());

        bool ok_v3 = (bc > 0);
        bool saw_blur = false, saw_neg_str = false, saw_curl = false;
        for (int b = 0; b < bc; ++b) {
            for (int c = 0; c < OBS_MAX_CANDS; ++c) {
                if (!lobs.cand_mask[b * OBS_MAX_CANDS + c]) continue;
                int16_t cs = lobs.cand_src[b * OBS_MAX_CANDS + c];
                int16_t cd = lobs.cand_dst[b * OBS_MAX_CANDS + c];
                if (cs < 0 || cs >= OBS_SEQ_LEN || cd < 0 || cd >= OBS_SEQ_LEN) ok_v3 = false;
            }
            for (int pi = 0; pi < OBS_MAX_POWERS; ++pi) {
                int16_t pid = lobs.p_pwr_ids[b * OBS_MAX_POWERS + pi];
                int16_t amt = lobs.p_pwr_amts[b * OBS_MAX_POWERS + pi];
                if (pid == static_cast<int16_t>(PowerId::BLUR_POWER) && amt == 4) saw_blur = true;
                if (pid == static_cast<int16_t>(PowerId::STRENGTH_POWER) && amt == -3) saw_neg_str = true;
            }
            for (int ei = 0; ei < OBS_MAX_ENEMIES; ++ei) {
                if (lobs.e_pwr_tok[b * OBS_MAX_ENEMIES + ei] >= OBS_MAX_ACTIVE) continue;
                for (int pi = 0; pi < OBS_MAX_POWERS; ++pi) {
                    size_t off = (static_cast<size_t>(b) * OBS_MAX_ENEMIES + ei) * OBS_MAX_POWERS + pi;
                    if (lobs.e_pwr_ids[off] == static_cast<int16_t>(PowerId::CURL_UP_POWER) && lobs.e_pwr_amts[off] == 8) {
                        saw_curl = true;
                    }
                }
            }
        }
        s3_vec_destroy(v);
        check(6, ok_v3 && saw_blur && saw_neg_str && saw_curl);
    }

    // Test 7: Edge cases — n_search=0, draw.count=0, draw.count=1, null priv ptrs with emit_leaf_priv=1
    {
        SearchVecEnvV3* v = s3_vec_create(1, 555ULL, 10);
        RunState& r = v->envs[0];
        start_run_combat(r, 9, 0);
        r.combat.player.draw.clear();
        RunState d0{}, d1{};
        run_clone_determinized_strict_v3(r, d0, 1001ULL);
        CardInstance ci{}; ci.id = CardId::STRIKE_IRONCLAD;
        r.combat.player.draw.push_back(ci);
        run_clone_determinized_strict_v3(r, d1, 1002ULL);
        s3_search_init_roots(v, nullptr, 0, nullptr, nullptr, 1234ULL);
        int32_t bc0 = s3_search_select_leaves(
            v, 1,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        bool ok_edge = (d0.combat.player.draw.count == 0 && d1.combat.player.draw.count == 1 &&
                        d1.combat.player.draw.cards[0].id == CardId::STRIKE_IRONCLAD && bc0 == 0);
        s3_vec_destroy(v);
        check(7, ok_edge);
    }

    // Test 8: Within-World Zobrist DAG TT merges `Strike->Defend` and `Defend->Strike` to EXACT same node,
    //         zero backup cycles, AND bit-exact reproducibility!
    {
        auto run_tt_case = [&](int32_t& out_c, float& out_q, uint64_t& out_hits, bool& out_exact_merge, bool& out_cycle_free) {
            SearchVecEnvV3* v = s3_vec_create(1, 9001ULL, 10);
            RunState& r = v->envs[0];
            start_run_combat(r, 9, 0);
            auto& s = r.combat;
            auto& p = s.player;
            p.hp = 60; p.max_hp = 80; p.block = 0; p.energy = 2;
            p.powers.clear();
            p.hand.clear();
            CardInstance st{}; st.id = CardId::STRIKE_IRONCLAD; st.cost_override = 1;
            CardInstance df{}; df.id = CardId::DEFEND_IRONCLAD; df.cost_override = 1;
            p.hand.push_back(st);
            p.hand.push_back(df);
            p.draw.clear();
            for (int i = 0; i < 6; ++i) { CardInstance dc{}; dc.id = CardId::STRIKE_IRONCLAD; p.draw.push_back(dc); }
            s.num_enemies = 1;
            s.enemies[0].alive = 1; s.enemies[0].hp = 40; s.enemies[0].max_hp = 40; s.enemies[0].block = 0;
            s.enemies[0].powers.clear();
            s.enemies[0].intent_type = INTENT_ATTACK; s.enemies[0].intent_dmg = 8; s.enemies[0].intent_hits = 1;

            int32_t env0 = 0;
            TestObsPackV3 robs(1);
            s3_vec_get_obs_subset(
                v, &env0, 1,
                robs.globals.data(), robs.relic_bits.data(),
                robs.act_types.data(), robs.act_eids.data(), robs.act_feats.data(),
                robs.deck_eids.data(), robs.deck_counts.data(), robs.deck_meta.data(), robs.relic_eids.data(),
                robs.p_pwr_ids.data(), robs.p_pwr_amts.data(),
                robs.e_pwr_tok.data(), robs.e_pwr_ids.data(), robs.e_pwr_amts.data(),
                robs.cand_mask.data(), robs.cand_src.data(), robs.cand_dst.data(),
                robs.cand_sem.data(), robs.cand_feats.data(), robs.is_macro.data(),
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);

            std::vector<float> r_lg(OBS_MAX_CANDS, -1e9f);
            for (int c = 0; c < OBS_MAX_CANDS; ++c) {
                if (!robs.cand_mask[c]) continue;
                int32_t ea = v->cur_cand_env_acts[c];
                // Equal high priors on Strike & Defend, low on EndTurn so BOTH Strike->Defend and Defend->Strike expand!
                r_lg[c] = (ea == 0) ? -4.0f : 2.0f;
            }
            float r_v = 0.6f;

            s3_search_configure(v, 2, 16, 1.5f, 0.0f, 0.0f, 0.05f, 1, 1.0f, 0.0f, 0.0f, 0.9995f, 0, 0.0f);
            s3_search_configure_hybrid(v, /*use_tt=*/1, /*use_lethal=*/0, /*use_loop_ff=*/0, 0.0f, 0, 384, 8);
            s3_search_reset_stats(v);
            s3_search_init_roots(v, &env0, 1, r_lg.data(), &r_v, 13579ULL);

            TestObsPackV3 lobs(2);
            for (int sim = 0; sim < 16; ++sim) {
                int32_t bc = s3_search_select_leaves(
                    v, 0,
                    lobs.globals.data(), lobs.relic_bits.data(),
                    lobs.act_types.data(), lobs.act_eids.data(), lobs.act_feats.data(),
                    lobs.deck_eids.data(), lobs.deck_counts.data(), lobs.deck_meta.data(), lobs.relic_eids.data(),
                    lobs.p_pwr_ids.data(), lobs.p_pwr_amts.data(),
                    lobs.e_pwr_tok.data(), lobs.e_pwr_ids.data(), lobs.e_pwr_amts.data(),
                    lobs.cand_mask.data(), lobs.cand_src.data(), lobs.cand_dst.data(),
                    lobs.cand_sem.data(), lobs.cand_feats.data(), lobs.is_macro.data(),
                    nullptr, nullptr, nullptr, nullptr,
                    lobs.is_combat_end.data(), lobs.leaf_hp_frac.data());
                if (bc > 0) {
                    std::vector<float> l_lg(static_cast<size_t>(bc) * OBS_MAX_CANDS, -1e9f);
                    std::vector<float> l_v(static_cast<size_t>(bc), 0.65f);
                    for (int b = 0; b < bc; ++b) {
                        for (int c = 0; c < OBS_MAX_CANDS; ++c) {
                            if (!lobs.cand_mask[b * OBS_MAX_CANDS + c]) continue;
                            int32_t ea = v->leaf_cand_env_acts[b * OBS_MAX_CANDS + c];
                            l_lg[b * OBS_MAX_CANDS + c] = (ea == 0) ? -3.0f : 2.0f;
                        }
                    }
                    s3_search_expand_and_backprop(v, bc, l_lg.data(), l_v.data());
                }
            }
            uint8_t fl = 0;
            s3_search_get_actions(v, &out_c, &out_q, &fl);
            uint64_t st8[8] = {};
            s3_search_get_stats(v, st8);
            out_hits = st8[1];

            // Verify Strike->Defend and Defend->Strike point to the EXACT SAME child node index in tree 0!
            const WorldTreeV3& tr = v->trees[0];
            int32_t n_strike = -1, n_defend = -1;
            const SearchNodeV3& root = tr.nodes[0];
            for (int k = 0; k < root.num_edges; ++k) {
                const SearchEdgeV3& ed = tr.edges[root.edge_offset + k];
                if (ed.env_act == 1 + 0 * 6 + 0) n_strike = ed.child;
                if (ed.env_act == 1 + 1 * 6 + 0) n_defend = ed.child;
            }
            int32_t c_sd = -1, c_ds = -1;
            if (n_strike >= 0 && tr.nodes[n_strike].expanded) {
                const SearchNodeV3& ns = tr.nodes[n_strike];
                for (int k = 0; k < ns.num_edges; ++k) {
                    const SearchEdgeV3& ed = tr.edges[ns.edge_offset + k];
                    if (ed.env_act != 0 && ed.child >= 0) { c_sd = ed.child; break; }
                }
            }
            if (n_defend >= 0 && tr.nodes[n_defend].expanded) {
                const SearchNodeV3& nd = tr.nodes[n_defend];
                for (int k = 0; k < nd.num_edges; ++k) {
                    const SearchEdgeV3& ed = tr.edges[nd.edge_offset + k];
                    if (ed.env_act != 0 && ed.child >= 0) { c_ds = ed.child; break; }
                }
            }
            out_exact_merge = (c_sd >= 0 && c_sd == c_ds);
            // Verify root visits == 1 (init) + 16 (sims) == 17 (zero cycles / zero double-backprops!)
            out_cycle_free = (tr.nodes[0].visits == 17);
            s3_vec_destroy(v);
        };

        int32_t c1 = -1, c2 = -1;
        float q1 = 0.0f, q2 = 0.0f;
        uint64_t h1 = 0, h2 = 0;
        bool m1 = false, m2 = false, cf1 = false, cf2 = false;
        run_tt_case(c1, q1, h1, m1, cf1);
        run_tt_case(c2, q2, h2, m2, cf2);
        check(8, m1 && m2 && cf1 && cf2 && h1 > 0 && h1 == h2 && c1 == c2 && q1 == q2);
    }

    // Test 9: Heal-Preserving Deterministic 1-Turn Exact Lethal Solver (Multi-card, Juggernaut,
    //         NOT_YET/FEED heal preservation, Strict No-S/L no-draw/no-random, Thorns & Revive safety!)
    {
        bool ok_lethal = true;
        auto make_base = []() {
            RunState r{};
            run_reset(r, 9101ULL, 10, 0.0f);
            start_run_combat(r, 9, 0);
            auto& s = r.combat;
            auto& p = s.player;
            p.hp = 50; p.max_hp = 80; p.block = 0; p.energy = 4;
            p.powers.clear();
            p.hand.clear();
            p.draw.clear();
            p.discard.clear();
            p.exhaust.clear();
            p.relic_mask = 0; p.relic_mask2 = 0; p.relic_flags = 0; p.relic_count = 0;
            s.num_enemies = 1;
            s.enemies[0].alive = 1; s.enemies[0].hp = 25; s.enemies[0].max_hp = 50; s.enemies[0].block = 0;
            s.enemies[0].powers.clear(); s.enemies[0].flags = 0; s.enemies[0].flags2 = 0;
            return r;
        };

        // 9a: Bash -> Strike -> Strike (8 + 9 + 9 = 26 >= 25; Strike first only deals 6+6+8 = 20 < 25!)
        {
            RunState r = make_base();
            CardInstance st{}; st.id = CardId::STRIKE_IRONCLAD; st.cost_override = 1;
            CardInstance ba{}; ba.id = CardId::BASH; ba.cost_override = 2;
            r.combat.player.hand.push_back(st);
            r.combat.player.hand.push_back(st);
            r.combat.player.hand.push_back(ba);
            int32_t act = solve_deterministic_lethal_1turn(r, 384, 12);
            if (act != (1 + 2 * 6 + 0)) ok_lethal = false; // MUST play Bash (hand_idx=2) first!
        }

        // 9b: Juggernaut + 0-cost Defends on 1 enemy (Juggernaut=6 dmg per block -> 2x Defend = 12 >= 11!)
        {
            RunState r = make_base();
            r.combat.player.energy = 2;
            r.combat.enemies[0].hp = 11;
            CardInstance jug{}; jug.id = CardId::JUGGERNAUT; jug.cost_override = 2;
            CardInstance df{}; df.id = CardId::DEFEND_IRONCLAD; df.cost_override = 0;
            r.combat.player.hand.push_back(df);
            r.combat.player.hand.push_back(jug);
            r.combat.player.hand.push_back(df);
            int32_t act = solve_deterministic_lethal_1turn(r, 384, 12);
            if (act != (1 + 1 * 6 + 0)) ok_lethal = false; // MUST play Juggernaut (hand_idx=1) first!
        }

        // 9c-1: Heal preservation (NOT_YET +10 HP before Strike kills 6 HP enemy!)
        {
            RunState r = make_base();
            r.combat.player.hp = 50; r.combat.player.max_hp = 80; r.combat.player.energy = 3;
            r.combat.enemies[0].hp = 6;
            CardInstance st{}; st.id = CardId::STRIKE_IRONCLAD; st.cost_override = 1;
            CardInstance ny{}; ny.id = CardId::NOT_YET; ny.cost_override = 2;
            r.combat.player.hand.push_back(st);
            r.combat.player.hand.push_back(ny);
            int32_t act = solve_deterministic_lethal_1turn(r, 384, 12);
            if (act != (1 + 1 * 6 + 0)) ok_lethal = false; // MUST play NOT_YET (hand_idx=1) BEFORE Strike!
        }

        // 9c-2: FEED preservation (prefer FEED +3 MaxHP over Strike when both kill!)
        {
            RunState r = make_base();
            r.combat.player.hp = 60; r.combat.player.max_hp = 80; r.combat.player.energy = 2;
            r.combat.enemies[0].hp = 6;
            CardInstance st{}; st.id = CardId::STRIKE_IRONCLAD; st.cost_override = 1;
            CardInstance fd{}; fd.id = CardId::FEED; fd.cost_override = 1;
            r.combat.player.hand.push_back(st);
            r.combat.player.hand.push_back(fd);
            int32_t act = solve_deterministic_lethal_1turn(r, 384, 12);
            if (act != (1 + 1 * 6 + 0)) ok_lethal = false; // MUST play FEED (hand_idx=1), NOT Strike!
        }

        // 9d-1: Strict No-S/L — MUST NOT peek at draw pile (Pommel Strike 9 dmg + hidden Anger 6 dmg vs 12 HP)!
        {
            RunState r = make_base();
            r.combat.player.energy = 2;
            r.combat.enemies[0].hp = 12;
            CardInstance ps{}; ps.id = CardId::POMMEL_STRIKE; ps.cost_override = 1;
            CardInstance an{}; an.id = CardId::ANGER; an.cost_override = 0;
            r.combat.player.hand.push_back(ps);
            r.combat.player.draw.push_back(an);
            int32_t act = solve_deterministic_lethal_1turn(r, 384, 12);
            if (act != -1) ok_lethal = false;
        }

        // 9d-2: Strict No-S/L — MUST NOT assume lucky random target (Sword Boomerang vs 2 enemies)!
        {
            RunState r = make_base();
            r.combat.player.energy = 1;
            r.combat.num_enemies = 2;
            r.combat.enemies[0].alive = 1; r.combat.enemies[0].hp = 3; r.combat.enemies[0].max_hp = 20;
            r.combat.enemies[1].alive = 1; r.combat.enemies[1].hp = 3; r.combat.enemies[1].max_hp = 20;
            r.combat.enemies[1].powers.clear(); r.combat.enemies[1].flags = 0;
            CardInstance sb{}; sb.id = CardId::SWORD_BOOMERANG; sb.cost_override = 1;
            r.combat.player.hand.push_back(sb);
            int32_t act = solve_deterministic_lethal_1turn(r, 384, 12);
            if (act != -1) ok_lethal = false;
        }

        // 9e-1: Thorns safety — MUST NOT trigger if player dies to THORNS_POWER!
        {
            RunState r = make_base();
            r.combat.player.hp = 3; r.combat.player.block = 0; r.combat.player.energy = 1;
            r.combat.enemies[0].hp = 6;
            r.combat.enemies[0].powers.set(PowerId::THORNS_POWER, 5);
            CardInstance st{}; st.id = CardId::STRIKE_IRONCLAD; st.cost_override = 1;
            r.combat.player.hand.push_back(st);
            int32_t act = solve_deterministic_lethal_1turn(r, 384, 12);
            if (act != -1) ok_lethal = false;
        }

        // 9e-2: Reviving enemy safety — ADAPTABLE_POWER (Test Subject phase 0 revives instead of ending combat!)
        {
            RunState r = make_base();
            r.combat.player.energy = 1;
            r.combat.enemies[0].id = MonsterId::TEST_SUBJECT;
            r.combat.enemies[0].hp = 5; r.combat.enemies[0].phase = 0;
            r.combat.enemies[0].powers.set(PowerId::ADAPTABLE_POWER, 1);
            CardInstance st{}; st.id = CardId::STRIKE_IRONCLAD; st.cost_override = 1;
            r.combat.player.hand.push_back(st);
            int32_t act = solve_deterministic_lethal_1turn(r, 384, 12);
            if (act != -1) ok_lethal = false;
        }

        check(9, ok_lethal);
    }

    // Test 10: Within-World Productive Infinite-Loop / Cycle Fast-Forward Detector
    //          (Triggers cleanly on genuine 0-cost Flash-of-Steel loop; NEVER false-triggers
    //           when energy drops, HP drops, or anti-infinite mechanics are active!)
    {
        auto run_loop_case = [&](int mode, uint64_t& out_ff_hits, bool& out_saw_combat_end) {
            SearchVecEnvV3* v = s3_vec_create(1, 9201ULL, 10);
            RunState& r = v->envs[0];
            start_run_combat(r, 9, 0);
            auto& s = r.combat;
            auto& p = s.player;
            p.hp = 60; p.max_hp = 80; p.block = 0; p.energy = 3;
            p.powers.clear();
            p.hand.clear(); p.draw.clear(); p.discard.clear(); p.exhaust.clear();
            p.relic_mask = 0; p.relic_mask2 = 0; p.relic_flags = 0; p.relic_count = 0;
            s.num_enemies = 1;
            s.enemies[0].alive = 1; s.enemies[0].hp = 200; s.enemies[0].max_hp = 200; s.enemies[0].block = 0;
            s.enemies[0].powers.clear(); s.enemies[0].flags = 0; s.enemies[0].flags2 = 0;

            CardInstance c1{}, c2{};
            if (mode == 1 || mode == 8) {
                // Energy-dropping Pommel Strike x2 (1E each -> NOT an infinite even if Nunchaku wraps once!)
                c1.id = CardId::POMMEL_STRIKE; c1.cost_override = 1;
                c2.id = CardId::POMMEL_STRIKE; c2.cost_override = 1;
                if (mode == 8) {
                    p.relic_mask |= RF_NUNCHAKU;
                    p.nunchaku_ctr = 9;
                }
            } else if (mode == 7) {
                // Fire Potion deals 20 dmg without changing hand/draw/discard -> MUST NOT trigger Loop FF!
                c1.id = CardId::DEFEND_IRONCLAD; c1.cost_override = 1;
                c2.id = CardId::DEFEND_IRONCLAD; c2.cost_override = 1;
                p.potions[0] = PotionId::FIRE_POTION;
                s.potions_enabled = 1;
            } else {
                // Genuine 0-cost draw loop: Flash of Steel x2!
                c1.id = CardId::FLASH_OF_STEEL; c1.cost_override = 0;
                c2.id = CardId::FLASH_OF_STEEL; c2.cost_override = 0;
                if (mode == 2) {
                    // HP-dropping CORRUPTED enchant (-2 HP per play -> NOT safe infinite!)
                    apply_enchantment_on_card(c1, EnchantId::CORRUPTED, 1);
                    apply_enchantment_on_card(c2, EnchantId::CORRUPTED, 1);
                }
            }
            p.hand.push_back(c1);
            p.hand.push_back(c2);
            if (mode == 3) p.relic_mask2 |= RF2_VELVET_CHOKER;
            if (mode == 4) s.enemies[0].powers.set(PowerId::WITHERING_PRESENCE_POWER, 6);
            if (mode == 5) s.enemies[0].powers.set(PowerId::THORNS_POWER, 2);
            if (mode == 6) s.enemies[0].powers.set(PowerId::HARDENED_SHELL_POWER, 20);

            int32_t env0 = 0;
            TestObsPackV3 robs(1);
            s3_vec_get_obs_subset(
                v, &env0, 1,
                robs.globals.data(), robs.relic_bits.data(),
                robs.act_types.data(), robs.act_eids.data(), robs.act_feats.data(),
                robs.deck_eids.data(), robs.deck_counts.data(), robs.deck_meta.data(), robs.relic_eids.data(),
                robs.p_pwr_ids.data(), robs.p_pwr_amts.data(),
                robs.e_pwr_tok.data(), robs.e_pwr_ids.data(), robs.e_pwr_amts.data(),
                robs.cand_mask.data(), robs.cand_src.data(), robs.cand_dst.data(),
                robs.cand_sem.data(), robs.cand_feats.data(), robs.is_macro.data(),
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);

            std::vector<float> r_lg(OBS_MAX_CANDS, -1e9f);
            for (int c = 0; c < OBS_MAX_CANDS; ++c) {
                if (!robs.cand_mask[c]) continue;
                int32_t ea = v->cur_cand_env_acts[c];
                if (mode == 7) {
                    r_lg[c] = (ea >= 61 && ea <= 78) ? 8.0f : -5.0f; // Force Fire Potion!
                } else {
                    r_lg[c] = (ea == 0) ? -8.0f : 5.0f;
                }
            }
            float r_v = 0.5f;

            s3_search_configure(v, 1, 8, 0.5f, 0.0f, 0.0f, 0.05f, 1, 1.0f, 0.0f, 0.0f, 0.9995f, 0, 0.0f);
            s3_search_configure_hybrid(v, /*use_tt=*/1, /*use_lethal=*/0, /*use_loop_ff=*/1, 0.0f, 0, 384, 8);
            s3_search_reset_stats(v);
            s3_search_init_roots(v, &env0, 1, r_lg.data(), &r_v, 24680ULL);

            out_saw_combat_end = false;
            TestObsPackV3 lobs(1);
            for (int sim = 0; sim < 8; ++sim) {
                int32_t bc = s3_search_select_leaves(
                    v, 0,
                    lobs.globals.data(), lobs.relic_bits.data(),
                    lobs.act_types.data(), lobs.act_eids.data(), lobs.act_feats.data(),
                    lobs.deck_eids.data(), lobs.deck_counts.data(), lobs.deck_meta.data(), lobs.relic_eids.data(),
                    lobs.p_pwr_ids.data(), lobs.p_pwr_amts.data(),
                    lobs.e_pwr_tok.data(), lobs.e_pwr_ids.data(), lobs.e_pwr_amts.data(),
                    lobs.cand_mask.data(), lobs.cand_src.data(), lobs.cand_dst.data(),
                    lobs.cand_sem.data(), lobs.cand_feats.data(), lobs.is_macro.data(),
                    nullptr, nullptr, nullptr, nullptr,
                    lobs.is_combat_end.data(), lobs.leaf_hp_frac.data());
                if (bc > 0) {
                    if (lobs.is_combat_end[0]) out_saw_combat_end = true;
                    std::vector<float> l_lg(OBS_MAX_CANDS, -1e9f);
                    for (int c = 0; c < OBS_MAX_CANDS; ++c) {
                        if (!lobs.cand_mask[c]) continue;
                        l_lg[c] = (v->leaf_cand_env_acts[c] == 0) ? -8.0f : 5.0f;
                    }
                    float lv = lobs.is_combat_end[0] ? 0.90f : 0.55f;
                    s3_search_expand_and_backprop(v, bc, l_lg.data(), &lv);
                }
            }
            int32_t oc = 0; float oq = 0.0f; uint8_t of = 0;
            s3_search_get_actions(v, &oc, &oq, &of);
            uint64_t st8[8] = {};
            s3_search_get_stats(v, st8);
            out_ff_hits = st8[4];
            s3_vec_destroy(v);
        };

        uint64_t h0 = 0, h1 = 0, h2 = 0, h3 = 0, h4 = 0, h5 = 0, h6 = 0, h7 = 0, h8 = 0;
        bool ce0 = false, ce_dummy = false;
        run_loop_case(0, h0, ce0);       // Genuine Flash of Steel x2 infinite -> MUST trigger + combat_end_leaf!
        run_loop_case(1, h1, ce_dummy);  // Energy drops -> MUST NOT trigger
        run_loop_case(2, h2, ce_dummy);  // HP drops (Corrupted) -> MUST NOT trigger
        run_loop_case(3, h3, ce_dummy);  // Velvet Choker -> MUST NOT trigger
        run_loop_case(4, h4, ce_dummy);  // Aeonglass Withering -> MUST NOT trigger
        run_loop_case(5, h5, ce_dummy);  // Thorns -> MUST NOT trigger
        run_loop_case(6, h6, ce_dummy);  // Hardened Shell cap -> MUST NOT trigger
        run_loop_case(7, h7, ce_dummy);  // Fire Potion (unchanged piles) -> MUST NOT trigger!
        run_loop_case(8, h8, ce_dummy);  // Nunchaku 9->0 wrap -> MUST NOT trigger!
        check(10, h0 > 0 && ce0 && h1 == 0 && h2 == 0 && h3 == 0 && h4 == 0 && h5 == 0 && h6 == 0 && h7 == 0 && h8 == 0);
    }

    // Test 11: TurnBeam Strict No-S/L + Eligibility Guards & Micro-TieBreak Pure Tie-Breaking Safety
    {
        bool ok_tb_mt = true;

        // 11a: TurnBeam bit-exact invariance under hidden draw reversal + 17 RNG mutations,
        //      AND declines when draw card is present or Boss fight has usable combat potion!
        auto run_tb = [&](bool permute_hidden, bool add_draw_card, bool add_boss_potion,
                          uint8_t& out_elig, int32_t& out_act, float& out_q, std::vector<int32_t>& out_priv) {
            SearchVecEnvV3* v = s3_vec_create(1, 9301ULL, 10);
            RunState& r = v->envs[0];
            start_run_combat(r, 9, 0);
            if (add_boss_potion) r.current_room_type = MPT_BOSS;
            auto& s = r.combat;
            auto& p = s.player;
            p.hp = 60; p.max_hp = 80; p.block = 0; p.energy = 3;
            p.powers.clear();
            p.hand.clear(); p.draw.clear(); p.discard.clear();
            p.potions[0] = add_boss_potion ? PotionId::FIRE_POTION : PotionId::NONE;
            p.potions[1] = PotionId::NONE; p.potions[2] = PotionId::NONE;
            s.potions_enabled = 1;
            CardInstance ba{}; ba.id = CardId::BASH; ba.cost_override = 2;
            CardInstance st{}; st.id = CardId::STRIKE_IRONCLAD; st.cost_override = 1;
            CardInstance ps{}; ps.id = CardId::POMMEL_STRIKE; ps.cost_override = 1;
            p.hand.push_back(ba);
            p.hand.push_back(add_draw_card ? ps : st);
            for (int i = 0; i < 8; ++i) { CardInstance dc{}; dc.id = kDraftIcUncommon[i]; p.draw.push_back(dc); }
            if (permute_hidden) {
                std::reverse(p.draw.cards, p.draw.cards + p.draw.count);
                s.shuffle_rng.seed(111ULL); s.combat_rng.seed(222ULL); r.reward_rng.seed(333ULL);
                for (int e = 0; e < MAX_ENEMIES; ++e) s.enemies[e].ai_rng.seed(400ULL + static_cast<uint64_t>(e));
            }
            s.num_enemies = 1;
            s.enemies[0].alive = 1; s.enemies[0].hp = 50; s.enemies[0].max_hp = 50; s.enemies[0].block = 0;
            s.enemies[0].powers.clear(); s.enemies[0].intent_type = INTENT_ATTACK; s.enemies[0].intent_dmg = 8; s.enemies[0].intent_hits = 1;

            int32_t env0 = 0;
            TestObsPackV3 robs(1);
            s3_vec_get_obs_subset(
                v, &env0, 1,
                robs.globals.data(), robs.relic_bits.data(),
                robs.act_types.data(), robs.act_eids.data(), robs.act_feats.data(),
                robs.deck_eids.data(), robs.deck_counts.data(), robs.deck_meta.data(), robs.relic_eids.data(),
                robs.p_pwr_ids.data(), robs.p_pwr_amts.data(),
                robs.e_pwr_tok.data(), robs.e_pwr_ids.data(), robs.e_pwr_amts.data(),
                robs.cand_mask.data(), robs.cand_src.data(), robs.cand_dst.data(),
                robs.cand_sem.data(), robs.cand_feats.data(), robs.is_macro.data(),
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);

            s3_search_configure(v, 4, 8, 1.0f, 0.03f, 0.0f, 0.05f, 1, 1.0f, 0.0f, 0.0f, 0.9995f, 2, 0.005f);
            s3_search_configure_hybrid(v, 1, 1, 1, 0.0f, /*use_turn_beam=*/1, 384, 8);
            int32_t greedy_c = 0;
            TestObsPackV3 lobs(64);
            int32_t bc = s3_turn_beam_select_leaves(
                v, &env0, 1, &greedy_c, 77777ULL, /*emit_leaf_priv=*/1, 64,
                lobs.globals.data(), lobs.relic_bits.data(),
                lobs.act_types.data(), lobs.act_eids.data(), lobs.act_feats.data(),
                lobs.deck_eids.data(), lobs.deck_counts.data(), lobs.deck_meta.data(), lobs.relic_eids.data(),
                lobs.p_pwr_ids.data(), lobs.p_pwr_amts.data(),
                lobs.e_pwr_tok.data(), lobs.e_pwr_ids.data(), lobs.e_pwr_amts.data(),
                lobs.cand_mask.data(), lobs.cand_src.data(), lobs.cand_dst.data(),
                lobs.cand_sem.data(), lobs.cand_feats.data(), lobs.is_macro.data(),
                lobs.priv_globals.data(), lobs.priv_tok_types.data(), lobs.priv_tok_eids.data(), lobs.priv_tok_feats.data(),
                lobs.is_combat_end.data(), lobs.leaf_hp_frac.data(), &out_elig);
            out_priv.assign(lobs.priv_tok_eids.begin(), lobs.priv_tok_eids.begin() + static_cast<size_t>(bc) * PRIV_MAX_TOKENS);
            std::vector<float> l_vals(static_cast<size_t>(std::max<int32_t>(1, bc)), 0.5f);
            for (int b = 0; b < bc; ++b) {
                // Value favors lower enemy HP (which globals/act_feats encode, or directly from slot eot_states!)
                const TurnBeamEnvSlotV3& sl = v->tb_slots[v->tb_leaf_slot[b]];
                const RunState& est = sl.eot_states[v->tb_leaf_cw[b]];
                l_vals[b] = 1.0f - static_cast<float>(sum_alive_enemy_hp(est.combat)) / 100.0f;
            }
            uint8_t fl = 0;
            s3_turn_beam_get_actions(v, bc, l_vals.data(), &out_act, &out_q, &fl);
            s3_vec_destroy(v);
        };

        uint8_t eA = 0, eB = 0, eDraw = 1, ePot = 1;
        int32_t aA = -1, aB = -1, aDummy = -1;
        float qA = 0.0f, qB = 0.0f, qDummy = 0.0f;
        std::vector<int32_t> pA, pB, pDummy;
        run_tb(false, false, false, eA, aA, qA, pA);
        run_tb(true,  false, false, eB, aB, qB, pB);
        run_tb(false, true,  false, eDraw, aDummy, qDummy, pDummy);
        run_tb(false, false, true,  ePot,  aDummy, qDummy, pDummy);
        if (!(eA == 1 && eB == 1 && aA == aB && qA == qB && pA == pB && !pA.empty())) ok_tb_mt = false;
        if (!(eDraw == 0 && ePot == 0)) ok_tb_mt = false;

        // 11b: Micro-TieBreak breaks exact Q-tie toward Bash over Strike, NEVER overrides delta Q = 0.02!
        {
            SearchVecEnvV3* v = s3_vec_create(1, 9302ULL, 10);
            RunState& r = v->envs[0];
            start_run_combat(r, 9, 0);
            r.combat.player.energy = 3;
            r.combat.player.hand.clear();
            CardInstance st{}; st.id = CardId::STRIKE_IRONCLAD; st.cost_override = 1;
            CardInstance ba{}; ba.id = CardId::BASH; ba.cost_override = 2;
            r.combat.player.hand.push_back(st);
            r.combat.player.hand.push_back(ba);
            r.combat.num_enemies = 1;
            r.combat.enemies[0].alive = 1; r.combat.enemies[0].hp = 40; r.combat.enemies[0].powers.clear();
            int32_t env0 = 0;
            TestObsPackV3 robs(1);
            s3_vec_get_obs_subset(
                v, &env0, 1,
                robs.globals.data(), robs.relic_bits.data(),
                robs.act_types.data(), robs.act_eids.data(), robs.act_feats.data(),
                robs.deck_eids.data(), robs.deck_counts.data(), robs.deck_meta.data(), robs.relic_eids.data(),
                robs.p_pwr_ids.data(), robs.p_pwr_amts.data(),
                robs.e_pwr_tok.data(), robs.e_pwr_ids.data(), robs.e_pwr_amts.data(),
                robs.cand_mask.data(), robs.cand_src.data(), robs.cand_dst.data(),
                robs.cand_sem.data(), robs.cand_feats.data(), robs.is_macro.data(),
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
            int c_st = find_cand_for_env_act(v->cur_cand_masks.data(), v->cur_cand_env_acts.data(), 1 + 0 * 6 + 0);
            int c_ba = find_cand_for_env_act(v->cur_cand_masks.data(), v->cur_cand_env_acts.data(), 1 + 1 * 6 + 0);
            s3_search_configure(v, 2, 16, 1.0f, 0.03f, 0.0f, 0.05f, 1, 1.0f, 0.0f, 0.0f, 0.9995f, 2, 0.005f);
            s3_search_configure_hybrid(v, 0, 0, 0, /*micro_tiebreak=*/0.001f, 0, 384, 8);
            v->active_n_search = 1;
            v->ensure_search_buffers(1);
            v->search_env_ids[0] = 0;
            v->search_greedy_cands[0] = static_cast<uint8_t>(c_st);
            compute_root_micro_scores(r, v->cur_cand_masks.data(), v->cur_cand_env_acts.data(), v->search_micro_scores.data());

            // Case 1: Q tie (Strike Q=0.6000, Bash Q=0.6000) -> MUST pick Bash!
            for (int w = 0; w < 2; ++w) {
                WorldTreeV3& tr = v->trees[w];
                tr.nodes.clear(); tr.edges.clear();
                SearchNodeV3 root{}; root.expanded = 1; root.init_v = 0.6f; root.visits = 20; root.edge_offset = 0; root.num_edges = 2;
                tr.nodes.push_back(root);
                SearchEdgeV3 e0{}; e0.cand_idx = static_cast<uint8_t>(c_st); e0.visits = 12; e0.value_sum = 7.200f;
                SearchEdgeV3 e1{}; e1.cand_idx = static_cast<uint8_t>(c_ba); e1.visits = 8;  e1.value_sum = 4.800f;
                tr.edges.push_back(e0); tr.edges.push_back(e1);
            }
            int32_t pick_tie = -1; float q_tie = 0.0f; uint8_t f_tie = 0;
            s3_search_get_actions(v, &pick_tie, &q_tie, &f_tie);
            if (pick_tie != c_ba) ok_tb_mt = false;

            // Case 2: Clear Q gap (Strike Q=0.6200, Bash Q=0.6000) -> MUST keep Strike!
            for (int w = 0; w < 2; ++w) {
                v->trees[w].edges[0].value_sum = 7.440f; // 0.6200 * 12
            }
            int32_t pick_gap = -1; float q_gap = 0.0f; uint8_t f_gap = 0;
            s3_search_get_actions(v, &pick_gap, &q_gap, &f_gap);
            if (pick_gap != c_st) ok_tb_mt = false;

            s3_vec_destroy(v);
        }

        check(11, ok_tb_mt);
    }

    // Test 12: Canonical Duplicate-Card Edge Deduplication (merges 3 identical hand-choice cards into 1 edge,
    //          sums prior & raw_probs accurately, and preserves highest-logit cand_idx!)
    {
        SearchVecEnvV3* v = s3_vec_create(1, 9401ULL, 10);
        RunState& r = v->envs[0];
        start_run_combat(r, 9, 0);
        r.combat.player.energy = 3;
        r.combat.player.hand.clear();
        CardInstance st{}; st.id = CardId::STRIKE_IRONCLAD; st.cost_override = 1;
        CardInstance df{}; df.id = CardId::DEFEND_IRONCLAD; df.cost_override = 1;
        r.combat.player.hand.push_back(st); // h=0
        r.combat.player.hand.push_back(st); // h=1
        r.combat.player.hand.push_back(st); // h=2
        r.combat.player.hand.push_back(df); // h=3
        r.combat.num_enemies = 1;
        r.combat.enemies[0].alive = 1; r.combat.enemies[0].hp = 40; r.combat.enemies[0].powers.clear();
        // Enter a hand-choice mode (e.g., BURNING_PACT exhaust choice) where encode_e2e_v2_obs emits all 4 hand slots!
        r.combat.choice.mode = CHOICE_EXHAUST_HAND;
        r.combat.choice.num_candidates = 4;
        for (int i = 0; i < 4; ++i) r.combat.choice.candidates[i] = static_cast<uint8_t>(i);

        int32_t env0 = 0;
        TestObsPackV3 robs(1);
        s3_vec_get_obs_subset(
            v, &env0, 1,
            robs.globals.data(), robs.relic_bits.data(),
            robs.act_types.data(), robs.act_eids.data(), robs.act_feats.data(),
            robs.deck_eids.data(), robs.deck_counts.data(), robs.deck_meta.data(), robs.relic_eids.data(),
            robs.p_pwr_ids.data(), robs.p_pwr_amts.data(),
            robs.e_pwr_tok.data(), robs.e_pwr_ids.data(), robs.e_pwr_amts.data(),
            robs.cand_mask.data(), robs.cand_src.data(), robs.cand_dst.data(),
            robs.cand_sem.data(), robs.cand_feats.data(), robs.is_macro.data(),
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);

        int c_s0 = find_cand_for_env_act(v->cur_cand_masks.data(), v->cur_cand_env_acts.data(), ACT_EXT_CHOICE_START + 0);
        int c_s1 = find_cand_for_env_act(v->cur_cand_masks.data(), v->cur_cand_env_acts.data(), ACT_EXT_CHOICE_START + 1);
        int c_s2 = find_cand_for_env_act(v->cur_cand_masks.data(), v->cur_cand_env_acts.data(), ACT_EXT_CHOICE_START + 2);
        int c_df = find_cand_for_env_act(v->cur_cand_masks.data(), v->cur_cand_env_acts.data(), ACT_EXT_CHOICE_START + 3);

        bool ok_dedup = (c_s0 >= 0 && c_s1 >= 0 && c_s2 >= 0 && c_df >= 0);
        if (ok_dedup) {
            std::vector<float> r_lg(OBS_MAX_CANDS, -1e9f);
            // Make c_s2 the highest-logit Strike copy; each Strike has ~equal logit vs Defend
            r_lg[c_s0] = 1.0f;
            r_lg[c_s1] = 1.0f;
            r_lg[c_s2] = 1.05f;
            r_lg[c_df] = 1.0f;
            float r_v = 0.6f;

            s3_search_configure(v, 2, 4, 1.0f, 0.25f, 0.35f, 0.05f, 1, 1.0f, 0.0f, 0.0f, 0.9995f, 4, 0.008f);
            s3_search_init_roots(v, &env0, 1, r_lg.data(), &r_v, 11111ULL);

            const WorldTreeV3& tr = v->trees[0];
            const SearchNodeV3& root = tr.nodes[0];
            // Must have EXACTLY 2 deduplicated edges: 1 canonical Strike + 1 Defend!
            ok_dedup = (root.num_edges == 2);
            float p_sum = 0.0f;
            bool saw_s2 = false;
            float strike_prior = 0.0f;
            for (int k = 0; k < root.num_edges; ++k) {
                const SearchEdgeV3& ed = tr.edges[root.edge_offset + k];
                p_sum += ed.prior;
                if (ed.cand_idx == c_s2) { saw_s2 = true; strike_prior = ed.prior; }
            }
            // Summed Strike probability should be ~0.753 (3 Strikes vs 1 Defend), and raw_probs[c_s2] must match!
            const float raw_s2 = v->search_raw_probs[c_s2];
            ok_dedup = ok_dedup && saw_s2 && std::fabs(p_sum - 1.0f) < 1e-4f &&
                       strike_prior > 0.74f && strike_prior < 0.77f &&
                       std::fabs(raw_s2 - strike_prior) < 1e-4f;
        }
        s3_vec_destroy(v);
        check(12, ok_dedup);
    }

    // Test 13: Simpson's Paradox Immunity in Multi-World Aggregation (both select_mode=2 and select_mode=4)
    {
        auto run_simpson = [](int32_t sel_mode, float sel_param) -> bool {
            SearchVecEnvV3* v = s3_vec_create(1, 9501ULL, 10);
            s3_search_configure(v, 4, 16, 1.0f, 0.25f, 0.35f, 0.05f, 1, 1.0f, 0.0f, 0.0f, 0.9995f, sel_mode, sel_param);
            v->active_n_search = 1;
            v->ensure_search_buffers(1);
            v->search_env_ids[0] = 0;
            v->search_greedy_cands[0] = 0;
            std::fill(v->search_raw_probs.begin(), v->search_raw_probs.end(), 0.0f);
            v->search_raw_probs[0] = 0.60f;
            v->search_raw_probs[1] = 0.40f;

            // Easy worlds w=0,1 (V~0.90): c0=0.91 > c1=0.88. Hard worlds w=2,3 (V~0.20): c0=0.20, c1 unvisited!
            // Old raw pooling: Q_raw(c0)=0.484 < Q_raw(c1)=0.880 (CATASTROPHIC SIMPSON'S PARADOX FLIP!).
            // World-centered aggregation: q_centered(c0)=0.554 > q_centered(c1)=0.530 -> MUST pick c0!
            for (int w = 0; w < 4; ++w) {
                WorldTreeV3& tr = v->trees[w];
                tr.nodes.clear(); tr.edges.clear();
                SearchNodeV3 root{};
                root.expanded = 1; root.init_v = 0.55f; root.visits = 16; root.edge_offset = 0; root.num_edges = 2;
                tr.nodes.push_back(root);
                SearchEdgeV3 e0{}, e1{};
                e0.cand_idx = 0; e0.prior = 0.60f;
                e1.cand_idx = 1; e1.prior = 0.40f;
                if (w < 2) {
                    e0.visits = 10; e0.value_sum = 9.10f; // Q = 0.91
                    e1.visits = 5;  e1.value_sum = 4.40f; // Q = 0.88
                } else {
                    e0.visits = 15; e0.value_sum = 3.00f; // Q = 0.20
                    e1.visits = 0;  e1.value_sum = 0.00f; // unvisited
                }
                tr.edges.push_back(e0);
                tr.edges.push_back(e1);
            }
            int32_t chosen = -1; float bq = 0.0f; uint8_t fl = 1;
            s3_search_get_actions(v, &chosen, &bq, &fl);
            s3_vec_destroy(v);
            return (chosen == 0 && fl == 0 && bq > 0.54f && bq < 0.57f);
        };
        check(13, run_simpson(2, 0.005f) && run_simpson(4, 0.008f));
    }

    // Test 14: Prior-Scaled Root FPU + KL Prior Safeguard (select_mode=4):
    //          (14a) Rejects noisy +0.01 flip on p=0.999;
    //          (14b) Rescues genuine lethal blunder (+0.70 Q jump) even on p=0.999;
    //          (14c) Prior-scaled root FPU keeps p=0.999 greedy ahead of unvisited p=0.0001 when Q=init_v-0.02!
    {
        bool ok_14 = true;
        // 14a & 14b: KL safeguard
        auto run_kl = [](float q0, float q1) -> int32_t {
            SearchVecEnvV3* v = s3_vec_create(1, 9601ULL, 10);
            s3_search_configure(v, 4, 16, 1.0f, 0.25f, 0.40f, 0.05f, 1, 1.0f, 0.0f, 0.0f, 0.9995f, 4, 0.008f);
            v->active_n_search = 1;
            v->ensure_search_buffers(1);
            v->search_env_ids[0] = 0;
            v->search_greedy_cands[0] = 0;
            std::fill(v->search_raw_probs.begin(), v->search_raw_probs.end(), 0.0f);
            v->search_raw_probs[0] = 0.999f;
            v->search_raw_probs[1] = 0.001f;
            for (int w = 0; w < 4; ++w) {
                WorldTreeV3& tr = v->trees[w];
                tr.nodes.clear(); tr.edges.clear();
                SearchNodeV3 root{};
                root.expanded = 1; root.init_v = 0.50f; root.visits = 16; root.edge_offset = 0; root.num_edges = 2;
                tr.nodes.push_back(root);
                SearchEdgeV3 e0{}; e0.cand_idx = 0; e0.prior = 0.999f; e0.visits = 10; e0.value_sum = 10.0f * q0;
                SearchEdgeV3 e1{}; e1.cand_idx = 1; e1.prior = 0.001f; e1.visits = 6;  e1.value_sum = 6.0f * q1;
                tr.edges.push_back(e0);
                tr.edges.push_back(e1);
            }
            int32_t ch = -1; float bq = 0.0f; uint8_t fl = 0;
            s3_search_get_actions(v, &ch, &bq, &fl);
            s3_vec_destroy(v);
            return ch;
        };
        if (run_kl(0.50f, 0.51f) != 0) ok_14 = false; // 14a: reject noisy +0.01 flip
        if (run_kl(0.00f, 0.70f) != 1) ok_14 = false; // 14b: rescue genuine +0.70 blunder

        // 14c: Prior-scaled root FPU
        {
            WorldTreeV3 tr{};
            SearchNodeV3 root{};
            root.expanded = 1; root.init_v = 0.88f; root.visits = 4; root.edge_offset = 0; root.num_edges = 2;
            tr.nodes.push_back(root);
            tr.q_min = 0.86f; tr.q_max = 0.88f;
            SearchEdgeV3 e0{}; e0.cand_idx = 0; e0.prior = 0.999f; e0.visits = 3; e0.value_sum = 3.0f * 0.86f;
            SearchEdgeV3 e1{}; e1.cand_idx = 1; e1.prior = 0.0001f; e1.visits = 0; e1.value_sum = 0.0f;
            tr.edges.push_back(e0);
            tr.edges.push_back(e1);
            SearchConfigV3 cfg{};
            cfg.c_puct = 1.0f; cfg.fpu_root_reduction = 0.40f; cfg.q_scale_floor = 0.05f; cfg.use_q_norm = 1;
            const int32_t picked = pick_puct_edge_v3(tr, 0, cfg, nullptr);
            if (picked != 0) ok_14 = false; // Must NOT jump to unvisited p=0.0001 action!
        }

        check(14, ok_14);
    }

    // Test 15: select_mode == 5 (Visit-Argmax + Prior-Aware Shrunk-Q Consensus Override):
    //          (15a) Blocks shallow lower-visit +0.02 horizon-delay Q-override on p=0.999 visit-argmax;
    //          (15b) Preserves genuine rescue that won Visit Argmax (even with p=0.05 vs p=0.90!);
    //          (15c) Allows clean +0.02 Q-override on an even 55/45 split!
    {
        auto run_m5 = [](float p0, float p1, int32_t n0, float q0, int32_t n1, float q1) -> int32_t {
            SearchVecEnvV3* v = s3_vec_create(1, 9701ULL, 10);
            s3_search_configure(v, 4, 16, 1.0f, 0.20f, 0.35f, 0.05f, 1, 1.0f, 0.0f, 0.0f, 0.9995f, 5, 0.008f);
            v->active_n_search = 1;
            v->ensure_search_buffers(1);
            v->search_env_ids[0] = 0;
            v->search_greedy_cands[0] = 0;
            std::fill(v->search_raw_probs.begin(), v->search_raw_probs.end(), 0.0f);
            v->search_raw_probs[0] = p0;
            v->search_raw_probs[1] = p1;
            for (int w = 0; w < 4; ++w) {
                WorldTreeV3& tr = v->trees[w];
                tr.nodes.clear(); tr.edges.clear();
                SearchNodeV3 root{};
                root.expanded = 1; root.init_v = 0.50f; root.visits = n0 + n1; root.edge_offset = 0; root.num_edges = 2;
                tr.nodes.push_back(root);
                SearchEdgeV3 e0{}; e0.cand_idx = 0; e0.prior = p0; e0.visits = n0; e0.value_sum = static_cast<float>(n0) * q0;
                SearchEdgeV3 e1{}; e1.cand_idx = 1; e1.prior = p1; e1.visits = n1; e1.value_sum = static_cast<float>(n1) * q1;
                tr.edges.push_back(e0);
                tr.edges.push_back(e1);
            }
            int32_t ch = -1; float bq = 0.0f; uint8_t fl = 0;
            s3_search_get_actions(v, &ch, &bq, &fl);
            s3_vec_destroy(v);
            return ch;
        };
        bool ok_15 = true;
        if (run_m5(0.999f, 0.001f, 12, 0.50f, 4, 0.52f) != 0) ok_15 = false; // 15a: block shallow horizon-delay override
        if (run_m5(0.900f, 0.050f, 4,  0.50f, 12, 0.515f) != 1) ok_15 = false; // 15b: preserve visit-argmax rescue!
        if (run_m5(0.550f, 0.450f, 9,  0.50f, 7, 0.525f) != 1) ok_15 = false; // 15c: allow clean Q-override on close split
        check(15, ok_15);
    }

    // Test 16: World-Calibrated Root FPU under severe V_pub vs V_priv drop (reproduces env=11 QUEEN crash):
    //          (16a) V_pub=0.61, Q(p=0.9999)=0.21 -> unvisited p=0.0001 must NEVER be picked even at fpu_red=0.10!
    //          (16b) V_pub=0.61, Q(p=0.70)=0.21 -> genuine split p=0.30 MUST still be explored at visits=4!
    {
        bool ok_16 = true;
        {
            WorldTreeV3 tr{};
            SearchNodeV3 root{};
            root.expanded = 1; root.init_v = 0.61f; root.visits = 5; root.edge_offset = 0; root.num_edges = 2;
            tr.nodes.push_back(root);
            tr.q_min = 0.20f; tr.q_max = 0.22f;
            SearchEdgeV3 e0{}; e0.cand_idx = 0; e0.prior = 0.9999f; e0.visits = 4; e0.value_sum = 4.0f * 0.21f;
            SearchEdgeV3 e1{}; e1.cand_idx = 1; e1.prior = 0.0001f; e1.visits = 0; e1.value_sum = 0.0f;
            tr.edges.push_back(e0);
            tr.edges.push_back(e1);
            SearchConfigV3 cfg{};
            cfg.c_puct = 1.0f; cfg.fpu_root_reduction = 0.10f; cfg.q_scale_floor = 0.05f; cfg.use_q_norm = 1;
            if (pick_puct_edge_v3(tr, 0, cfg, nullptr) != 0) ok_16 = false;
        }
        {
            WorldTreeV3 tr{};
            SearchNodeV3 root{};
            root.expanded = 1; root.init_v = 0.61f; root.visits = 5; root.edge_offset = 0; root.num_edges = 2;
            tr.nodes.push_back(root);
            tr.q_min = 0.20f; tr.q_max = 0.22f;
            SearchEdgeV3 e0{}; e0.cand_idx = 0; e0.prior = 0.70f; e0.visits = 4; e0.value_sum = 4.0f * 0.21f;
            SearchEdgeV3 e1{}; e1.cand_idx = 1; e1.prior = 0.30f; e1.visits = 0; e1.value_sum = 0.0f;
            tr.edges.push_back(e0);
            tr.edges.push_back(e1);
            SearchConfigV3 cfg{};
            cfg.c_puct = 1.0f; cfg.fpu_root_reduction = 0.15f; cfg.q_scale_floor = 0.05f; cfg.use_q_norm = 1;
            if (pick_puct_edge_v3(tr, 0, cfg, nullptr) != 1) ok_16 = false;
        }
        check(16, ok_16);
    }

    // Test 17: Pure-NN Secondary aux_hp Tie-Break (lexicographic within primary Q noise band):
    //          (17a) Within band (Q_win 0.951 vs 0.950) -> picks higher post-combat HP (0.82 vs 0.70)!
    //          (17b) Outside band (Q_win 0.951 vs 0.920) -> NEVER sacrifices real win rate for HP!
    {
        auto run_hp_tb = [](float q0, float hp0, float q1, float hp1) -> int32_t {
            SearchVecEnvV3* v = s3_vec_create(1, 9801ULL, 10);
            s3_search_configure(v, 4, 16, 1.0f, 0.15f, 0.20f, 0.05f, 1, 1.0f, 0.0f, 0.0f, 0.9995f, 2, 0.005f);
            s3_search_configure_hp_tiebreak(v, 0.004f, 0.005f, 0.0f);
            v->active_n_search = 1;
            v->ensure_search_buffers(1);
            v->search_env_ids[0] = 0;
            v->search_greedy_cands[0] = 0;
            std::fill(v->search_raw_probs.begin(), v->search_raw_probs.end(), 0.0f);
            v->search_raw_probs[0] = 0.55f;
            v->search_raw_probs[1] = 0.45f;
            for (int w = 0; w < 4; ++w) {
                WorldTreeV3& tr = v->trees[w];
                tr.nodes.clear(); tr.edges.clear();
                SearchNodeV3 root{};
                root.expanded = 1; root.init_v = q0; root.visits = 16; root.edge_offset = 0; root.num_edges = 2;
                tr.nodes.push_back(root);
                SearchEdgeV3 e0{}; e0.cand_idx = 0; e0.prior = 0.55f; e0.visits = 9; e0.value_sum = 9.0f * q0; e0.hp_sum = 9.0f * hp0;
                SearchEdgeV3 e1{}; e1.cand_idx = 1; e1.prior = 0.45f; e1.visits = 7; e1.value_sum = 7.0f * q1; e1.hp_sum = 7.0f * hp1;
                tr.edges.push_back(e0);
                tr.edges.push_back(e1);
            }
            int32_t ch = -1; float bq = 0.0f; uint8_t fl = 0;
            s3_search_get_actions(v, &ch, &bq, &fl);
            s3_vec_destroy(v);
            return ch;
        };
        bool ok_17 = true;
        if (run_hp_tb(0.951f, 0.70f, 0.950f, 0.82f) != 1) ok_17 = false; // 17a: tie-break picks +0.12 HP
        if (run_hp_tb(0.951f, 0.70f, 0.920f, 0.95f) != 0) ok_17 = false; // 17b: NEVER trades 3.1% WR for HP
        check(17, ok_17);
    }

    // Test 18: Meta-Preserving Lethal Solver Guards (Alchemize bailout + HandOfGreed fatal preference)
    {
        bool ok_18 = true;
        // 18a: Alchemize in hand + open potion slot (non-final fight) -> MUST bail out (-1)
        RunState r{};
        run_reset(r, 888111ULL, 10, 0.0f, CHAR_SILENT);
        start_run_combat(r, 9, 0);
        r.act = 2; r.current_room_type = MPT_MONSTER;
        r.combat.player.energy = 3;
        r.combat.player.potion_slots = 3;
        r.combat.player.potions[0] = PotionId::NONE;
        r.combat.player.potions[1] = PotionId::NONE;
        r.combat.player.potions[2] = PotionId::NONE;
        r.combat.player.hand.clear();
        CardInstance c_strike{}; c_strike.id = CardId::STRIKE_SILENT;
        CardInstance c_alch{};   c_alch.id = CardId::ALCHEMIZE;
        r.combat.player.hand.push_back(c_strike);
        r.combat.player.hand.push_back(c_alch);
        r.combat.num_enemies = 1;
        r.combat.enemies[0].alive = 1; r.combat.enemies[0].hp = 5; r.combat.enemies[0].block = 0; r.combat.enemies[0].flags = 0;
        if (solve_deterministic_lethal_1turn(r, 128, 8) != -1) ok_18 = false;

        // 18b: Same state but ALL potion slots full -> lethal solver proceeds and kills with Strike (act=1)
        r.combat.player.potions[0] = PotionId::FIRE_POTION;
        r.combat.player.potions[1] = PotionId::FIRE_POTION;
        r.combat.player.potions[2] = PotionId::FIRE_POTION;
        if (solve_deterministic_lethal_1turn(r, 128, 8) != 1) ok_18 = false;

        // 18c: Open potion slot on Act 3 Final Boss 2 -> no future fights, so lethal solver proceeds!
        r.combat.player.potions[0] = PotionId::NONE;
        r.act = 3; r.current_room_type = MPT_BOSS; r.map.has_second_boss = 1; r.boss_stage = 1;
        if (solve_deterministic_lethal_1turn(r, 128, 8) != 1) ok_18 = false;

        // 18d: HandOfGreed vs Strike lethal -> prefers HandOfGreed (hand_idx=1 -> act = 1 + 1*6 + 0 = 7) for +20 gold!
        r.act = 2; r.current_room_type = MPT_MONSTER; r.boss_stage = 0;
        r.combat.player.energy = 3;
        r.combat.player.hand.clear();
        CardInstance c_hog{}; c_hog.id = CardId::HAND_OF_GREED;
        r.combat.player.hand.push_back(c_strike);
        r.combat.player.hand.push_back(c_hog);
        r.combat.enemies[0].hp = 5;
        if (solve_deterministic_lethal_1turn(r, 128, 8) != 7) ok_18 = false;

        check(18, ok_18);
    }

    if (out_passed) *out_passed = passed;
    if (out_total)  *out_total  = total;
    return fail_mask;
}


int main() {
    int32_t passed = 0, total = 0;
    int32_t fail_mask = run_search_unit_tests(&passed, &total);
    std::printf("test_search_unit: %d/%d passed (fail_mask=0x%x)\n", passed, total, fail_mask);
    return (fail_mask == 0 && passed == total) ? 0 : 1;
}
