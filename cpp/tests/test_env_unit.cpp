#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include "sts2/env/vec_env.hpp"

using namespace sts2;

static int32_t run_env_unit_tests(int32_t* out_passed, int32_t* out_total) {
    int passed = 0, total = 0;
    int32_t fail_mask = 0;
    auto chk = [&](bool cond) {
        if (cond) passed++;
        else fail_mask |= (1 << total);
        total++;
    };

    // Test 1: Native T=48 schema & valid cand_src/cand_dst bounds in [0..47]
    {
        RunState r;
        run_reset(r, 4242, 10, 0.0f);
        start_run_combat(r, 1, 0); // Multi-enemy THE_KIN_BOSS
        r.combat.player.powers.set(PowerId::BLUR_POWER, 5);
        r.combat.player.powers.set(PowerId::STRENGTH_POWER, -2);
        r.combat.enemies[0].powers.set(PowerId::CURL_UP_POWER, 7);

        float globals[OBS_GLOBAL_F], rbits[OBS_RELIC_BITS];
        int32_t at[OBS_MAX_ACTIVE], ae[OBS_MAX_ACTIVE];
        float af[OBS_MAX_ACTIVE * OBS_TOKEN_F];
        int32_t de[OBS_MAX_DECK_BAG], re[OBS_MAX_RELIC_BAG];
        uint8_t dc[OBS_MAX_DECK_BAG * 3], dm[OBS_MAX_DECK_BAG * 2];
        int16_t pids[OBS_MAX_POWERS], pamts[OBS_MAX_POWERS];
        uint8_t etok[OBS_MAX_ENEMIES];
        int16_t eids[OBS_MAX_ENEMIES * OBS_MAX_POWERS], eamts[OBS_MAX_ENEMIES * OBS_MAX_POWERS];
        uint8_t cm[OBS_MAX_CANDS], im = 0;
        int16_t cs[OBS_MAX_CANDS], cd[OBS_MAX_CANDS], csem[OBS_MAX_CANDS];
        float cf[OBS_MAX_CANDS * OBS_CAND_F];
        int32_t cenv[OBS_MAX_CANDS];
        float pg[PRIV_GLOBAL_F], ptf[PRIV_MAX_TOKENS * PRIV_TOK_F];
        int32_t ptt[PRIV_MAX_TOKENS], pte[PRIV_MAX_TOKENS];

        RunState r_before = r;
        encode_obs(
            r, globals, rbits, at, ae, af, de, dc, dm, re,
            pids, pamts, etok, eids, eamts,
            cm, cs, cd, csem, cf, cenv, &im, pg, ptt, pte, ptf
        );

        // Read-only guarantee: RunState bit-identical after obs + privileged encoding!
        bool readonly_ok = (std::memcmp(&r, &r_before, sizeof(RunState)) == 0);
        chk(readonly_ok);

        // All legal candidate pointers strictly within [0, 47] and point to active tokens or globals
        bool ptrs_ok = true;
        int n_cands = 0;
        for (int c = 0; c < OBS_MAX_CANDS; ++c) {
            if (!cm[c]) continue;
            n_cands++;
            if (cs[c] < 0 || cs[c] >= OBS_SEQ_LEN || cd[c] < 0 || cd[c] >= OBS_SEQ_LEN) ptrs_ok = false;
        }
        chk(ptrs_ok && n_cands >= 2 && im == 0);

        // Player powers (including negative Strength and non-hardcoded Blur) present
        bool found_met = false, found_neg_str = false;
        for (int p = 0; p < OBS_MAX_POWERS; ++p) {
            if (pids[p] == static_cast<int16_t>(PowerId::BLUR_POWER) && pamts[p] == 5) found_met = true;
            if (pids[p] == static_cast<int16_t>(PowerId::STRENGTH_POWER) && pamts[p] == -2) found_neg_str = true;
        }
        chk(found_met && found_neg_str);

        // Enemy 0 Curl Up power attached to an active TOK_ENEMY token
        bool found_curl = false;
        if (etok[0] < OBS_MAX_ACTIVE && at[etok[0]] == TOK_ENEMY) {
            for (int p = 0; p < OBS_MAX_POWERS; ++p) {
                if (eids[p] == static_cast<int16_t>(PowerId::CURL_UP_POWER) && eamts[p] == 7) found_curl = true;
            }
        }
        chk(found_curl);

        // Privileged next-draw tokens populated in combat
        chk(pg[0] > 0.5f && ptt[0] == PTOK_DRAW_NEXT && pte[0] > 0);
    }

    // Test 2: Zero truncation of Deck & Relic bags and Boss Preview present in active tokens
    {
        RunState r;
        run_reset(r, 999, 10, 0.0f);
        bool has_boss_tok = false;
        float globals[OBS_GLOBAL_F], rbits[OBS_RELIC_BITS];
        int32_t at[OBS_MAX_ACTIVE], ae[OBS_MAX_ACTIVE];
        float af[OBS_MAX_ACTIVE * OBS_TOKEN_F];
        int32_t de[OBS_MAX_DECK_BAG], re[OBS_MAX_RELIC_BAG];
        uint8_t dc[OBS_MAX_DECK_BAG * 3], dm[OBS_MAX_DECK_BAG * 2];
        int16_t pids[OBS_MAX_POWERS], pamts[OBS_MAX_POWERS];
        uint8_t etok[OBS_MAX_ENEMIES];
        int16_t eids[OBS_MAX_ENEMIES * OBS_MAX_POWERS], eamts[OBS_MAX_ENEMIES * OBS_MAX_POWERS];
        uint8_t cm[OBS_MAX_CANDS], im = 0;
        int16_t cs[OBS_MAX_CANDS], cd[OBS_MAX_CANDS], csem[OBS_MAX_CANDS];
        float cf[OBS_MAX_CANDS * OBS_CAND_F];
        int32_t cenv[OBS_MAX_CANDS];
        encode_obs(
            r, globals, rbits, at, ae, af, de, dc, dm, re,
            pids, pamts, etok, eids, eamts,
            cm, cs, cd, csem, cf, cenv, &im, nullptr, nullptr, nullptr, nullptr
        );
        for (int k = 0; k < OBS_MAX_ACTIVE; ++k) {
            if (at[k] == TOK_BOSS_PREVIEW) has_boss_tok = true;
        }
        int total_deck_cards = 0;
        for (int k = 0; k < OBS_MAX_DECK_BAG; ++k) total_deck_cards += dc[k * 3 + 0];
        chk(has_boss_tok && total_deck_cards == r.deck_count && re[0] > 0);
    }

    // Test 3 (Bug 1 regression): Privileged upcoming relic tokens map catalog_idx -> kRelicCatalog[cat_idx].id & distinct!
    {
        bool all_ok = true;
        for (int sd = 1; sd <= 32; ++sd) {
            RunState r;
            run_reset(r, 10000ULL + sd * 97ULL, 10, 0.0f);
            RunState r_ref = r;
            uint16_t c0 = roll_relic_from_bag(r_ref, r_ref.reward_rng, 0, false);
            if (c0 < kNumRelicCatalog) run_mark_catalog_relic(r_ref, c0);
            uint16_t c1 = roll_relic_from_bag(r_ref, r_ref.reward_rng, 0, false);

            float pg[PRIV_GLOBAL_F], ptf[PRIV_MAX_TOKENS * PRIV_TOK_F];
            int32_t ptt[PRIV_MAX_TOKENS], pte[PRIV_MAX_TOKENS];
            encode_privileged_state(r, pg, ptt, pte, ptf);
            if (c0 < kNumRelicCatalog && pte[14] != ent_relic(kRelicCatalog[c0].id)) all_ok = false;
            if (c1 < kNumRelicCatalog && pte[15] != ent_relic(kRelicCatalog[c1].id)) all_ok = false;
            if (c0 < kNumRelicCatalog && c1 < kNumRelicCatalog && pte[14] == pte[15]) all_ok = false;
        }
        chk(all_ok);
    }

    // Test 4 (Bug 3 regression): PHASE_DECK_SELECT overflow (>41 active tokens w/ 5 potions + 40 distinct cards)
    // must NEVER drop TOK_BOSS_PREVIEW and must prioritize actionable TOK_DECK_SELECT over non-actionable potions!
    {
        RunState r;
        run_reset(r, 2026, 10, 0.0f);
        r.potion_slots = 5;
        r.potions[0] = PotionId::FIRE_POTION;
        r.potions[1] = PotionId::BLOCK_POTION;
        r.potions[2] = PotionId::STRENGTH_POTION;
        r.potions[3] = PotionId::DEXTERITY_POTION;
        r.potions[4] = PotionId::ENERGY_POTION;
        run_recount_potions(r);
        r.deck_count = 0;
        for (int i = 1; i <= 40; ++i) {
            run_add_card(r, static_cast<CardId>(i), 0);
        }
        enter_deck_select(r, DSEL_DUPLICATE, 1, PHASE_MAP);

        float globals[OBS_GLOBAL_F], rbits[OBS_RELIC_BITS];
        int32_t at[OBS_MAX_ACTIVE], ae[OBS_MAX_ACTIVE];
        float af[OBS_MAX_ACTIVE * OBS_TOKEN_F];
        int32_t de[OBS_MAX_DECK_BAG], re[OBS_MAX_RELIC_BAG];
        uint8_t dc[OBS_MAX_DECK_BAG * 3], dm[OBS_MAX_DECK_BAG * 2];
        int16_t pids[OBS_MAX_POWERS], pamts[OBS_MAX_POWERS];
        uint8_t etok[OBS_MAX_ENEMIES];
        int16_t eids[OBS_MAX_ENEMIES * OBS_MAX_POWERS], eamts[OBS_MAX_ENEMIES * OBS_MAX_POWERS];
        uint8_t cm[OBS_MAX_CANDS], im = 0;
        int16_t cs[OBS_MAX_CANDS], cd[OBS_MAX_CANDS], csem[OBS_MAX_CANDS];
        float cf[OBS_MAX_CANDS * OBS_CAND_F];
        int32_t cenv[OBS_MAX_CANDS];
        encode_obs(
            r, globals, rbits, at, ae, af, de, dc, dm, re,
            pids, pamts, etok, eids, eamts,
            cm, cs, cd, csem, cf, cenv, &im, nullptr, nullptr, nullptr, nullptr
        );
        bool has_boss = false;
        int valid_dsel_cands = 0;
        for (int k = 0; k < OBS_MAX_ACTIVE; ++k) {
            if (at[k] == TOK_BOSS_PREVIEW) has_boss = true;
        }
        for (int c = 0; c < OBS_MAX_CANDS; ++c) {
            if (!cm[c]) continue;
            int ai = cs[c] - (OBS_GLOBAL_TOKENS + OBS_POOLED_SLOTS);
            if (ai >= 0 && ai < OBS_MAX_ACTIVE && at[ai] == TOK_DECK_SELECT) valid_dsel_cands++;
        }
        chk(has_boss && valid_dsel_cands >= 39);
    }

    // Test 5 (E2E v3.1 Round-8 full-coverage schema verification):
    //   160 globals / 208 relic_bits (ERF) / 1408 entity_vocab (TOK_EVENT_CTX) / 36 cand_sem (Rest Kindle/Clone/Hatch)
    //   + Crab signed facing + FurCoat map mark + RelicTrader dst_tok pointer!
    {
        float globals[OBS_GLOBAL_F], rbits[OBS_RELIC_BITS];
        int32_t at[OBS_MAX_ACTIVE], ae[OBS_MAX_ACTIVE];
        float af[OBS_MAX_ACTIVE * OBS_TOKEN_F];
        int32_t de[OBS_MAX_DECK_BAG], re[OBS_MAX_RELIC_BAG];
        uint8_t dc[OBS_MAX_DECK_BAG * 3], dm[OBS_MAX_DECK_BAG * 2];
        int16_t pids[OBS_MAX_POWERS], pamts[OBS_MAX_POWERS];
        uint8_t etok[OBS_MAX_ENEMIES];
        int16_t eids[OBS_MAX_ENEMIES * OBS_MAX_POWERS], eamts[OBS_MAX_ENEMIES * OBS_MAX_POWERS];
        uint8_t cm[OBS_MAX_CANDS], im = 0;
        int16_t cs[OBS_MAX_CANDS], cd[OBS_MAX_CANDS], csem[OBS_MAX_CANDS];
        float cf[OBS_MAX_CANDS * OBS_CAND_F];
        int32_t cenv[OBS_MAX_CANDS];

        // 5a. Crab SURROUNDED_POWER signed facing + EventRelicFlags bits [192..207]
        RunState r;
        run_reset(r, 7777, 10, 0.0f);
        start_run_combat(r, 1, 0);
        r.combat.player.powers.set(PowerId::SURROUNDED_POWER, 1);
        r.combat.player.facing_enemy = 0;
        r.combat.player.event_relic_mask = ERF_THUMBSCREW | ERF_FAKE_SNECKO_EYE;
        r.combat.player.paels_legion_cd = 2;
        encode_obs(r, globals, rbits, at, ae, af, de, dc, dm, re,
                          pids, pamts, etok, eids, eamts, cm, cs, cd, csem, cf, cenv, &im,
                          nullptr, nullptr, nullptr, nullptr);
        bool sur_pos = false;
        for (int p = 0; p < OBS_MAX_POWERS; ++p) {
            if (pids[p] == static_cast<int16_t>(PowerId::SURROUNDED_POWER) && pamts[p] == 1) sur_pos = true;
        }
        bool erf_ok = (rbits[192 + 1] > 0.5f) && (rbits[192 + 14] > 0.5f) && (globals[128] > 0.5f) && (globals[129] > 0.9f);
        r.combat.player.facing_enemy = 1;
        encode_obs(r, globals, rbits, at, ae, af, de, dc, dm, re,
                          pids, pamts, etok, eids, eamts, cm, cs, cd, csem, cf, cenv, &im,
                          nullptr, nullptr, nullptr, nullptr);
        bool sur_neg = false;
        for (int p = 0; p < OBS_MAX_POWERS; ++p) {
            if (pids[p] == static_cast<int16_t>(PowerId::SURROUNDED_POWER) && pamts[p] == -1) sur_neg = true;
        }
        chk(sur_pos && sur_neg && erf_ok && globals[128] < -0.5f);

        // 5b. Rest Site distinct CSEM_REST_KINDLE / CSEM_REST_CLONE / CSEM_REST_HATCH
        RunState rr;
        run_reset(rr, 8888, 10, 0.0f);
        rr.phase = PHASE_REST_SITE;
        rr.rest_used_mask = 0;
        rr.combat_relic_hi |= RF2_PUMPKIN_CANDLE;
        rr.pumpkin_candle_left = 3;
        rr.deck[0].enchant_id = static_cast<uint8_t>(EnchantId::CLONE);
        run_add_card(rr, CardId::BYRDONIS_EGG, 0);
        encode_obs(rr, globals, rbits, at, ae, af, de, dc, dm, re,
                          pids, pamts, etok, eids, eamts, cm, cs, cd, csem, cf, cenv, &im,
                          nullptr, nullptr, nullptr, nullptr);
        bool has_k = false, has_cl = false, has_h = false;
        for (int c = 0; c < OBS_MAX_CANDS; ++c) {
            if (!cm[c]) continue;
            if (csem[c] == CSEM_REST_KINDLE) has_k = true;
            if (csem[c] == CSEM_REST_CLONE)  has_cl = true;
            if (csem[c] == CSEM_REST_HATCH)  has_h = true;
        }
        chk(has_k && has_cl && has_h);

        // 5c. RelicTrader TOK_EVENT_CTX + dst_tok sacrifice relic pointer + FurCoat map mark
        RunState re_st;
        run_reset(re_st, 9999, 10, 0.0f);
        re_st.phase = PHASE_EVENT;
        re_st.cur_event_id = 49; // RelicTrader
        re_st.num_event_opts = 1;
        re_st.event_opts[0] = {1, EVFX_GAIN_RELIC, 0, 0, 0, 10, CardId::NONE, CardId::NONE, 0, 0, 0, 0};
        re_st.event_give_relic_cat[0] = 20;
        encode_obs(re_st, globals, rbits, at, ae, af, de, dc, dm, re,
                          pids, pamts, etok, eids, eamts, cm, cs, cd, csem, cf, cenv, &im,
                          nullptr, nullptr, nullptr, nullptr);
        bool has_ev_ctx = false, has_dst_rel = false;
        for (int k = 0; k < OBS_MAX_ACTIVE; ++k) {
            if (at[k] == TOK_EVENT_CTX && ae[k] == ent_event(49)) has_ev_ctx = true;
        }
        for (int c = 0; c < OBS_MAX_CANDS; ++c) {
            if (cm[c] && csem[c] == CSEM_EVENT_OPT && cd[c] >= (OBS_GLOBAL_TOKENS + OBS_POOLED_SLOTS)) {
                int di = cd[c] - (OBS_GLOBAL_TOKENS + OBS_POOLED_SLOTS);
                if (di < OBS_MAX_ACTIVE && ae[di] == ent_relic(kRelicCatalog[20].id)) has_dst_rel = true;
            }
        }
        // FurCoat map mark
        RunState rm;
        run_reset(rm, 5555, 10, 0.0f);
        rm.phase = PHASE_MAP;
        rm.fur_coat_act = rm.act;
        int nr = rm.map.cur_row + 1;
        uint8_t next_m = rm.map.get_next_col_mask(false);
        int fc_col = next_m ? __builtin_ctz(next_m) : 3;
        if (nr < MAX_MAP_ROWS) rm.fur_coat_marked[nr] |= static_cast<uint8_t>(1u << fc_col);
        encode_obs(rm, globals, rbits, at, ae, af, de, dc, dm, re,
                          pids, pamts, etok, eids, eamts, cm, cs, cd, csem, cf, cenv, &im,
                          nullptr, nullptr, nullptr, nullptr);
        bool has_fc_mark = false;
        for (int c = 0; c < OBS_MAX_CANDS; ++c) {
            if (cm[c] && csem[c] == CSEM_MAP_MOVE && cf[c * OBS_CAND_F + 11] > 0.5f) has_fc_mark = true;
        }
        chk(has_ev_ctx && has_dst_rel && has_fc_mark && globals[139] > 0.5f);
    }

    if (out_passed) *out_passed = passed;
    if (out_total)  *out_total  = total;
    return fail_mask;
}

int main() {
    int32_t passed = 0, total = 0;
    int32_t fail_mask = run_env_unit_tests(&passed, &total);
    std::printf("test_env_unit: %d/%d passed (fail_mask=0x%x)\n", passed, total, fail_mask);
    return (fail_mask == 0 && passed == total) ? 0 : 1;
}
