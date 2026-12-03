#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "run_engine.hpp"

namespace sts2 {

// Unified End-to-End Entity Transformer Observation Schema
// Strictly No-S/L: zero draw-order leakage, zero hidden RNG state exposure.
constexpr int E2E_GLOBAL_F     = 128;
constexpr int E2E_MAX_TOKENS   = 64;
constexpr int E2E_TOKEN_F      = 24;
constexpr int E2E_RELIC_BITS   = 192; // 64 combat_lo + 64 combat_hi + 64 macro_mask
constexpr int E2E_ENTITY_VOCAB = 1280;

enum E2ETokenType : int32_t {
    TOK_PAD         = 0,
    TOK_HAND_CARD   = 1,
    TOK_ENEMY       = 2,
    TOK_POTION      = 3,
    TOK_RELIC       = 4,
    TOK_PILE_CARD   = 5, // Sorted multiset of Draw/Discard (combat) or Master Deck (macro)
    TOK_MAP_NODE    = 6, // Next-row reachable 2D DAG nodes
    TOK_OFFER       = 7, // Card Reward / Shop / Event / Ancient / Rest / Treasure / Potion Reward option
    TOK_DECK_SELECT = 8, // Canonical deck selection group (Smith / Remove / Transform / Enchant)
};

// Unified Entity ID Vocabulary Offsets
constexpr int32_t ENT_OFF_CARD    = 0;    // 1..719
constexpr int32_t ENT_OFF_MONSTER = 720;  // 721..827
constexpr int32_t ENT_OFF_POTION  = 828;  // 829..897
constexpr int32_t ENT_OFF_RELIC   = 898;  // 899..1214
constexpr int32_t ENT_OFF_MAP_PT  = 1215; // 1215..1223
constexpr int32_t ENT_OFF_ENCHANT = 1225; // 1225..1247
constexpr int32_t ENT_OFF_FX      = 1248; // 1248..1279

inline int32_t ent_card(CardId id) noexcept {
    int32_t v = static_cast<int32_t>(id);
    return (v > 0 && v <= NUM_CARDS) ? (ENT_OFF_CARD + v) : 0;
}
inline int32_t ent_monster(MonsterId id) noexcept {
    int32_t v = static_cast<int32_t>(id);
    return (v > 0 && v <= NUM_MONSTERS) ? (ENT_OFF_MONSTER + v) : 0;
}
inline int32_t ent_potion(PotionId id) noexcept {
    int32_t v = static_cast<int32_t>(id);
    return (v > 0 && v <= NUM_POTIONS) ? (ENT_OFF_POTION + v) : 0;
}
inline int32_t ent_relic(RelicId id) noexcept {
    int32_t v = static_cast<int32_t>(id);
    return (v > 0 && v <= NUM_RELICS) ? (ENT_OFF_RELIC + v) : 0;
}

// Pack complete RunState into flat contiguous GPU-ready tensors:
//   globals:     float[E2E_GLOBAL_F]
//   tok_types:   int32[E2E_MAX_TOKENS]
//   tok_eids:    int32[E2E_MAX_TOKENS]
//   tok_feats:   float[E2E_MAX_TOKENS * E2E_TOKEN_F]
//   relic_bits:  float[E2E_RELIC_BITS]
//   action_mask: uint8[E2E_MAX_ACTIONS]
//   is_macro:    uint8* (1 if macro step, 0 if combat step)
inline void encode_e2e_obs(
    const RunState& r,
    float* globals,
    int32_t* tok_types,
    int32_t* tok_eids,
    float* tok_feats,
    float* relic_bits,
    uint8_t* action_mask,
    uint8_t* is_macro_out) noexcept
{
    std::memset(globals,    0, sizeof(float)   * E2E_GLOBAL_F);
    std::memset(tok_types,  0, sizeof(int32_t) * E2E_MAX_TOKENS);
    std::memset(tok_eids,   0, sizeof(int32_t) * E2E_MAX_TOKENS);
    std::memset(tok_feats,  0, sizeof(float)   * E2E_MAX_TOKENS * E2E_TOKEN_F);
    std::memset(relic_bits, 0, sizeof(float)   * E2E_RELIC_BITS);

    compute_e2e_action_mask(r, action_mask);
    const bool in_combat = (r.phase == PHASE_COMBAT && !r.done);
    if (is_macro_out) *is_macro_out = in_combat ? 0 : 1;

    // -------------------------------------------------------------------------
    // 1. 192-bit full Relic Vector (64 combat_lo + 64 combat_hi + 64 macro_mask)
    // -------------------------------------------------------------------------
    const uint64_t rlo = r.combat_relic_lo;
    const uint64_t rhi = r.combat_relic_hi;
    const uint64_t rma = r.macro_relic_mask;
    if (rlo) {
        uint64_t m = rlo;
        while (m) { int b = __builtin_ctzll(m); m &= (m - 1); relic_bits[b] = 1.0f; }
    }
    if (rhi) {
        uint64_t m = rhi;
        while (m) { int b = __builtin_ctzll(m); m &= (m - 1); relic_bits[64 + b] = 1.0f; }
    }
    if (rma) {
        uint64_t m = rma;
        while (m) { int b = __builtin_ctzll(m); m &= (m - 1); relic_bits[128 + b] = 1.0f; }
    }

    // -------------------------------------------------------------------------
    // 2. Global Features (E2E_GLOBAL_F = 128)
    // -------------------------------------------------------------------------
    if (r.phase < 12) globals[r.phase] = 1.0f;
    if (r.biome < 4)  globals[12 + r.biome] = 1.0f;

    const int16_t cur_hp  = in_combat ? r.combat.player.hp : r.hp;
    const int16_t cur_mhp = in_combat ? r.combat.player.max_hp : r.max_hp;
    const int rows_left   = std::max(0, r.map.final_row() - static_cast<int>(r.map.cur_row));

    globals[16] = static_cast<float>(r.act) / 3.0f;
    globals[17] = static_cast<float>(r.floor) / 50.0f;
    globals[18] = static_cast<float>(r.map.cur_row) / 17.0f;
    globals[19] = static_cast<float>(rows_left) / 17.0f;
    globals[20] = static_cast<float>(r.ascension) / 10.0f;
    globals[21] = static_cast<float>(cur_hp) / 100.0f;
    globals[22] = cur_mhp > 0 ? static_cast<float>(cur_hp) / static_cast<float>(cur_mhp) : 0.0f;
    globals[23] = static_cast<float>(cur_mhp) / 100.0f;
    globals[24] = static_cast<float>(r.gold) / 300.0f;
    globals[25] = static_cast<float>(r.removals_used) / 5.0f;
    globals[26] = static_cast<float>(r.potion_slots) / 5.0f;
    globals[27] = static_cast<float>(in_combat ? r.combat.player.potions_held_count : r.potions_held) / 5.0f;
    globals[28] = static_cast<float>(r.deck_count) / 40.0f;
    globals[29] = static_cast<float>(r.base_max_energy) / 5.0f;
    globals[30] = static_cast<float>(r.elites_killed) / 10.0f;
    globals[31] = static_cast<float>(r.winged_boots_charges) / 3.0f;

    globals[32] = r.card_rare_offset;
    globals[33] = r.unk_monster_odds;
    globals[34] = r.unk_treasure_odds;
    globals[35] = r.unk_shop_odds;
    globals[36] = r.potion_drop_odds;
    globals[37] = static_cast<float>(r.shop.remove_price) / 200.0f;
    globals[38] = static_cast<float>(r.girya_lifts) / 3.0f;
    globals[39] = static_cast<float>(r.joss_paper_ctr) / 5.0f;

    // 2D Map Lookahead from current node
    const int mr = std::clamp<int>(r.map.cur_row, 0, MAX_MAP_ROWS - 1);
    const int mc = std::clamp<int>(r.map.cur_col, 0, MAP_WIDTH - 1);
    globals[40] = static_cast<float>(r.map.max_elites_ahead[mr][mc]) / 6.0f;
    globals[41] = static_cast<float>(r.map.max_rests_ahead[mr][mc]) / 6.0f;
    globals[42] = static_cast<float>(r.map.max_shops_ahead[mr][mc]) / 3.0f;
    globals[43] = static_cast<float>(r.map.max_unknowns_ahead[mr][mc]) / 10.0f;
    globals[44] = static_cast<float>(r.map.dist_to_rest[mr][mc]) / 10.0f;
    globals[45] = static_cast<float>(r.map.dist_to_shop[mr][mc]) / 10.0f;
    globals[46] = static_cast<float>(r.map.dist_to_elite[mr][mc]) / 10.0f;
    globals[47] = r.map.has_second_boss ? 1.0f : 0.0f;

    // Master Deck composition statistics (strictly permutation-invariant!)
    {
        int atk = 0, skl = 0, pwr = 0, bad = 0, upg = 0, ench = 0, strikes = 0, cost_sum = 0;
        for (int i = 0; i < r.deck_count; ++i) {
            const MasterCard& c = r.deck[i];
            const CardMeta cm = get_card_meta(c.id);
            if (cm.type == CT_ATTACK) atk++;
            else if (cm.type == CT_SKILL) skl++;
            else if (cm.type == CT_POWER) pwr++;
            else bad++;
            if (c.upgraded) upg++;
            if (c.enchant_id != 0) ench++;
            if (cm.meta_flags & CMF_STRIKE) strikes++;
            int cc = cm.cost;
            if (c.upgraded && (cm.meta_flags & CMF_UPG_COST1)) cc = std::max(0, cc - 1);
            cost_sum += std::max(0, cc);
        }
        float inv = r.deck_count > 0 ? 1.0f / static_cast<float>(r.deck_count) : 0.0f;
        globals[48] = atk * inv;
        globals[49] = skl * inv;
        globals[50] = pwr * inv;
        globals[51] = bad * inv;
        globals[52] = (cost_sum * inv) / 3.0f;
        globals[53] = upg * inv;
        globals[54] = ench * inv;
        globals[55] = static_cast<float>(strikes) / 10.0f;
    }

    globals[114] = static_cast<float>(r.deck_sel_enchant_id) / 22.0f;
    globals[115] = static_cast<float>(r.deck_sel_enchant_amt) / 10.0f;
    globals[116] = static_cast<float>(r.deck_sel_purpose) / 6.0f;
    globals[117] = static_cast<float>(r.deck_sel_remaining) / 4.0f;
    globals[118] = static_cast<float>(r.boss_stage);
    globals[119] = static_cast<float>(r.cur_event_id) / 107.0f;

    // -------------------------------------------------------------------------
    // 3. Entity Token Stream (E2E_MAX_TOKENS = 64)
    // -------------------------------------------------------------------------
    int tok_cursor = 0;
    auto push_token = [&](E2ETokenType tt, int32_t eid) -> float* {
        if (tok_cursor >= E2E_MAX_TOKENS) return nullptr;
        tok_types[tok_cursor] = static_cast<int32_t>(tt);
        tok_eids[tok_cursor]  = eid;
        float* f = tok_feats + tok_cursor * E2E_TOKEN_F;
        tok_cursor++;
        return f;
    };

    if (in_combat) {
        const auto& s = r.combat;
        const auto& p = s.player;
        static constexpr PowerMap kEmptyPm{};

        // Single-pass player power scan
        int16_t p_str = 0, p_dex = 0, p_vuln = 0, p_weak = 0, p_frail = 0, p_art = 0;
        int16_t p_disint = 0, p_constrict = 0, p_gigant = 0, p_corrupt = 0;
        int16_t p_free_atk = 0, p_dampen = 0, p_tangled = 0;
        for (int pi = 0; pi < p.powers.count; ++pi) {
            const PowerSlot& ps = p.powers.slots[pi];
            switch (ps.id) {
                case PowerId::STRENGTH_POWER:       p_str = ps.amount; globals[72] = ps.amount / 10.0f; break;
                case PowerId::DEXTERITY_POWER:      p_dex = ps.amount; globals[73] = ps.amount / 10.0f; break;
                case PowerId::VULNERABLE_POWER:     p_vuln = ps.amount; globals[74] = ps.amount / 5.0f; break;
                case PowerId::WEAK_POWER:           p_weak = ps.amount; globals[75] = ps.amount / 5.0f; break;
                case PowerId::FRAIL_POWER:          p_frail = ps.amount; globals[76] = ps.amount / 5.0f; break;
                case PowerId::ARTIFACT_POWER:       p_art = ps.amount; globals[77] = ps.amount / 3.0f; break;
                case PowerId::BARRICADE_POWER:      globals[78] = ps.amount > 0 ? 1.0f : 0.0f; break;
                case PowerId::CORRUPTION_POWER:     p_corrupt = ps.amount; globals[79] = ps.amount > 0 ? 1.0f : 0.0f; break;
                case PowerId::DEMON_FORM_POWER:     globals[80] = ps.amount / 5.0f; break;
                case PowerId::FEEL_NO_PAIN_POWER:   globals[81] = ps.amount / 10.0f; break;
                case PowerId::DARK_EMBRACE_POWER:   globals[82] = ps.amount / 3.0f; break;
                case PowerId::JUGGERNAUT_POWER:     globals[83] = ps.amount / 10.0f; break;
                case PowerId::RAGE_POWER:           globals[84] = ps.amount / 10.0f; break;
                case PowerId::ONE_TWO_PUNCH_POWER:  globals[85] = ps.amount / 3.0f; break;
                case PowerId::FLAME_BARRIER_POWER:  globals[86] = ps.amount / 10.0f; break;
                case PowerId::PLATING_POWER:        globals[87] = ps.amount / 10.0f; break;
                case PowerId::RUPTURE_POWER:        globals[88] = ps.amount / 5.0f; break;
                case PowerId::CRUELTY_POWER:        globals[89] = ps.amount / 50.0f; break;
                case PowerId::COLOSSUS_POWER:       globals[90] = ps.amount / 3.0f; break;
                case PowerId::NO_DRAW_POWER:        globals[91] = ps.amount > 0 ? 1.0f : 0.0f; break;
                case PowerId::FREE_ATTACK_POWER:    p_free_atk = ps.amount; globals[92] = ps.amount / 3.0f; break;
                case PowerId::VICIOUS_POWER:        globals[93] = ps.amount / 3.0f; break;
                case PowerId::UNMOVABLE_POWER:      globals[94] = ps.amount / 3.0f; break;
                case PowerId::PYRE_POWER:           globals[95] = ps.amount / 3.0f; break;
                case PowerId::CRIMSON_MANTLE_POWER: globals[96] = ps.amount / 10.0f; break;
                case PowerId::INFERNO_POWER:        globals[97] = ps.amount / 10.0f; break;
                case PowerId::BUFFER_POWER:         globals[98] = ps.amount / 3.0f; break;
                case PowerId::THORNS_POWER:         globals[99] = ps.amount / 10.0f; break;
                case PowerId::REGEN_POWER:          globals[100] = ps.amount / 10.0f; break;
                case PowerId::DUPLICATION_POWER:    globals[101] = ps.amount / 3.0f; break;
                case PowerId::GIGANTIFICATION_POWER:p_gigant = ps.amount; globals[102] = ps.amount / 3.0f; break;
                case PowerId::VIGOR_POWER:          globals[103] = ps.amount / 10.0f; break;
                case PowerId::DISINTEGRATION_POWER: p_disint = ps.amount; break;
                case PowerId::CONSTRICT_POWER:      p_constrict = ps.amount; break;
                case PowerId::DAMPEN_POWER:         p_dampen = ps.amount; break;
                case PowerId::TANGLED_POWER:        p_tangled = ps.amount; break;
                default: break;
            }
        }
        (void)p_str; (void)p_dex; (void)p_vuln; (void)p_weak; (void)p_frail; (void)p_art;
        const bool has_corrupt_b = (p_corrupt > 0);
        const bool has_free_atk_b = (p_free_atk > 0);
        const bool dampened_b = (p_dampen > 0);

        // Hand card tokens (up to 10)
        int32_t hand_eot_dmg = 0;
        for (int i = 0; i < p.hand.count && i < MAX_HAND; ++i) {
            const CardInstance& c = p.hand.cards[i];
            CardMeta m = get_card_meta(c.id);
            m.type = get_effective_card_type(c, m);
            m.target = get_effective_card_target(c, m);
            const bool upg = (c.flags & CF_UPGRADED) != 0;
            const int8_t cost = get_card_cost_fast(s, c, m, m.type, has_corrupt_b, has_free_atk_b, dampened_b, p_tangled);
            int32_t base_dmg = upg ? m.upg_dmg : m.base_dmg;
            if (c.id == CardId::MAD_SCIENCE && (c.misc & 0x4000)) {
                base_dmg = (m.type == CT_ATTACK) ? (c.misc & 0xFF) : 0;
            } else if (m.type == CT_ATTACK) {
                base_dmg += c.misc;
            }
            if (c.id == CardId::BODY_SLAM) base_dmg = p.block;
            else if (c.id == CardId::ASHEN_STRIKE) base_dmg += (upg ? 4 : 3) * p.exhaust.count;
            else if (c.id == CardId::PERFECTED_STRIKE) base_dmg += (upg ? 3 : 2) * count_strikes_in_combat(s, false);
            else if (c.id == CardId::MIND_BLAST) base_dmg = p.draw.count;

            int16_t base_blk = upg ? m.upg_blk : m.base_blk;
            if (c.id == CardId::MAD_SCIENCE) {
                base_blk = (c.misc & 0x4000) ? ((m.type == CT_SKILL) ? static_cast<int16_t>(c.misc & 0xFF) : 0) : 0;
            }
            if (c.id == CardId::STACK) base_blk = static_cast<int16_t>(base_blk + p.discard.count);
            const int16_t magic = upg ? m.upg_magic : m.base_magic;

            double enc_dmg = (m.type == CT_ATTACK) ? calc_enchant_attack_base(base_dmg, c) : 0.0;
            int32_t single_dmg = (m.type == CT_ATTACK && enc_dmg > 0.0)
                ? calc_attack_damage_f(enc_dmg, p.powers, kEmptyPm, true, false, 0, false, false, false, p_gigant > 0)
                : 0;
            int32_t est_hits = 1;
            if (c.id == CardId::FIEND_FIRE) est_hits = std::max<int32_t>(1, p.hand.count - 1);
            else if (c.id == CardId::WHIRLWIND || c.id == CardId::VOLLEY) est_hits = std::max<int32_t>(0, p.energy) + ((p.relic_mask & RF_CHEMICAL_X) ? 2 : 0);
            else if (c.id == CardId::TWIN_STRIKE || c.id == CardId::FIGHT_ME || c.id == CardId::THRASH ||
                     c.id == CardId::MAUL || c.id == CardId::RIP_AND_TEAR) est_hits = 2;
            else if (c.id == CardId::MAD_SCIENCE && (c.misc & 0x4000) && ((c.misc >> 10) & 0xF) == 2) est_hits = 3;
            else if (c.id == CardId::CONFLAGRATION || c.id == CardId::SWORD_BOOMERANG ||
                     c.id == CardId::EXTERMINATE || c.id == CardId::PECK || c.id == CardId::MY_SHINIES) est_hits = magic;
            else if (c.id == CardId::TEAR_ASUNDER) est_hits = 1 + static_cast<int32_t>(p.times_damaged_combat);
            else if (c.id == CardId::SPITE) est_hits = p.lost_hp_this_turn ? magic : 1;
            int32_t ench_play_mult =
                (c.enchant_id == static_cast<uint8_t>(EnchantId::SPIRAL) ||
                 (c.enchant_id == static_cast<uint8_t>(EnchantId::GLAM) && !(c.enchant_flags & CEF_USED))) ? 2 : 1;
            if (p.soldiers_stew_stacks > 0 && is_strike_card(c.id)) {
                ench_play_mult += static_cast<int32_t>(p.soldiers_stew_stacks);
            }
            int32_t eff_dmg = single_dmg * est_hits * ench_play_mult;

            int32_t eff_blk = 0;
            if (c.id == CardId::ENTRENCH) {
                eff_blk = p.block;
            } else if (c.id == CardId::FISTICUFFS) {
                eff_blk = calc_card_block(s, single_dmg + calc_enchant_block_add(c), false);
            } else if (base_blk > 0 && c.id != CardId::OFFERING && c.id != CardId::DRUM_OF_BATTLE && c.id != CardId::MAUL) {
                eff_blk = calc_card_block(s, base_blk + calc_enchant_block_add(c), is_defend_card(c.id));
            }
            if (c.enchant_id == static_cast<uint8_t>(EnchantId::ADROIT) && c.enchant_amt > 0) {
                eff_blk += calc_card_block(s, static_cast<int32_t>(c.enchant_amt), is_defend_card(c.id));
            }
            eff_blk *= ench_play_mult;

            if (c.id == CardId::BURN) hand_eot_dmg += upg ? 4 : 2;
            else if (c.id == CardId::WITHER) hand_eot_dmg += 3 * (1 + static_cast<int32_t>(p.aeonglass_intensity));
            else if (c.id == CardId::INFECTION) hand_eot_dmg += 3;
            else if (c.id == CardId::TOXIC) hand_eot_dmg += 5;
            else if (c.id == CardId::BECKON) hand_eot_dmg += 6;
            else if (c.id == CardId::BAD_LUCK) hand_eot_dmg += 13;
            else if (c.id == CardId::DECAY) hand_eot_dmg += 2;
            else if (c.id == CardId::REGRET) hand_eot_dmg += p.hand.count;

            float* f = push_token(TOK_HAND_CARD, ent_card(c.id));
            if (f) {
                f[0]  = 1.0f;
                f[1]  = static_cast<float>(i) / 10.0f; // hand slot index
                f[2]  = upg ? 1.0f : 0.0f;
                f[3]  = static_cast<float>(cost) / 5.0f;
                f[4]  = static_cast<float>(eff_dmg) / 30.0f;
                f[5]  = static_cast<float>(eff_blk) / 30.0f;
                f[6]  = static_cast<float>(upg ? m.upg_magic : m.base_magic) / 10.0f;
                f[7]  = (m.type == CT_ATTACK) ? 1.0f : 0.0f;
                f[8]  = (m.type == CT_SKILL)  ? 1.0f : 0.0f;
                f[9]  = (m.type == CT_POWER)  ? 1.0f : 0.0f;
                f[10] = (m.type == CT_STATUS || m.type == CT_CURSE) ? 1.0f : 0.0f;
                f[11] = (m.target == TT_ANY_ENEMY) ? 1.0f : 0.0f;
                f[12] = (m.target == TT_ALL_ENEMY) ? 1.0f : 0.0f;
                f[13] = ((m.meta_flags & CMF_EXHAUST) || (c.flags & CF_EXHAUST) || (m.type == CT_SKILL && p_corrupt > 0)) ? 1.0f : 0.0f;
                f[14] = ((m.meta_flags & CMF_ETHEREAL) || (c.flags & CF_ETHEREAL)) ? 1.0f : 0.0f;
                f[15] = ((m.meta_flags & CMF_RETAIN) || (c.flags & CF_RETAIN)) ? 1.0f : 0.0f;
                f[16] = static_cast<float>(c.enchant_id) / 22.0f;
                f[17] = static_cast<float>(c.enchant_amt) / 10.0f;
                f[18] = (c.afflictions != 0) ? 1.0f : 0.0f;
                bool playable = false;
                for (int t = 0; t < MAX_ENEMIES; ++t) if (action_mask[1 + i * 6 + t]) { playable = true; break; }
                f[19] = playable ? 1.0f : 0.0f;
                f[20] = (s.choice.mode != CHOICE_NONE && is_hand_choice_mode(s.choice.mode) && action_mask[79 + i]) ? 1.0f : 0.0f;
            }
        }

        // Non-hand combat choice candidate tokens (Discover / Headbutt / LiquidMemories / DropletOfPrecognition)!
        if (s.choice.mode != CHOICE_NONE && !is_hand_choice_mode(s.choice.mode)) {
            const uint8_t mode = s.choice.mode;
            for (int k = 0; k < s.choice.num_candidates && k < MAX_CHOICE_CANDS; ++k) {
                CardId cid = CardId::NONE;
                uint8_t upg = 0;
                uint8_t eid = 0;
                int8_t ccost = 0;
                int16_t cmisc = 0;
                if (mode == CHOICE_DISCOVER_CARD && k < 3) {
                    cid = s.choice.discover_ids[k];
                    upg = (s.choice.pending_exhaust & 1) ? 1 : 0; // bit0: Toolbox+Bellows / Abundance upgrades chosen card
                    if (s.choice.pending_draw == 0) {
                        ccost = 0; // Potion discover: free this turn
                    } else if (cid != CardId::NONE) {
                        CardInstance tmp_c{};
                        tmp_c.id = cid;
                        tmp_c.cost_override = -1;
                        if (upg) tmp_c.flags |= CF_UPGRADED;
                        ccost = get_card_cost_in_combat(s, tmp_c);
                    }
                } else if (mode == CHOICE_HEADBUTT_DISCARD || mode == CHOICE_LIQUID_MEMORIES) {
                    uint8_t dslot = s.choice.candidates[k];
                    if (dslot < p.discard.count) {
                        const auto& dc = p.discard.cards[dslot];
                        cid = dc.id;
                        upg = (dc.flags & CF_UPGRADED) ? 1 : 0;
                        eid = dc.enchant_id;
                        cmisc = dc.misc;
                        ccost = (mode == CHOICE_LIQUID_MEMORIES) ? 0 : get_card_cost_in_combat(s, dc);
                    }
                } else if (mode == CHOICE_DROPLET_PRECOG) {
                    uint8_t drslot = s.choice.candidates[k];
                    if (drslot < p.draw.count) {
                        const auto& dc = p.draw.cards[drslot];
                        cid = dc.id;
                        upg = (dc.flags & CF_UPGRADED) ? 1 : 0;
                        eid = dc.enchant_id;
                        cmisc = dc.misc;
                        ccost = get_card_cost_in_combat(s, dc);
                    }
                }
                if (cid == CardId::NONE) continue;
                const CardMeta cm = get_card_meta(cid);
                CardInstance tmp_meta_c{};
                tmp_meta_c.id = cid;
                tmp_meta_c.misc = cmisc;
                const CardType ct = get_effective_card_type(tmp_meta_c, cm);
                const int32_t cdmg = (cid == CardId::MAD_SCIENCE && (cmisc & 0x4000))
                    ? ((ct == CT_ATTACK) ? (cmisc & 0xFF) : 0)
                    : (upg ? cm.upg_dmg : cm.base_dmg);
                const int32_t cblk = (cid == CardId::MAD_SCIENCE && (cmisc & 0x4000))
                    ? ((ct == CT_SKILL) ? (cmisc & 0xFF) : 0)
                    : (upg ? cm.upg_blk : cm.base_blk);
                float* f = push_token(TOK_OFFER, ent_card(cid));
                if (f) {
                    f[0] = 1.0f;
                    f[1] = static_cast<float>(k) / 16.0f;
                    f[2] = upg ? 1.0f : 0.0f;
                    f[3] = static_cast<float>(ccost) / 5.0f;
                    f[4] = static_cast<float>(cdmg) / 30.0f;
                    f[5] = static_cast<float>(cblk) / 30.0f;
                    f[6] = static_cast<float>(mode) / 10.0f;
                    f[7] = (ct == CT_ATTACK) ? 1.0f : 0.0f;
                    f[8] = (ct == CT_SKILL)  ? 1.0f : 0.0f;
                    f[9] = static_cast<float>(79 + k) / static_cast<float>(E2E_MAX_ACTIONS);
                    f[10] = static_cast<float>(eid) / 22.0f;
                }
            }
        }

        // Enemy tokens (up to 6) + exact incoming threat calculation
        int32_t total_incoming = p_disint + p_constrict + p.pending_steam_dmg + hand_eot_dmg;
        for (int i = 0; i < s.num_enemies && i < MAX_ENEMIES; ++i) {
            const EnemyState& e = s.enemies[i];
            if (!e.alive) continue;
            int32_t eff_idmg = (e.intent_hits > 0 && e.intent_dmg > 0)
                ? calc_attack_damage(e.intent_dmg, e.powers, p.powers, false, true)
                : 0;
            total_incoming += eff_idmg * e.intent_hits;
            int16_t e_str = 0, e_vuln = 0, e_weak = 0, e_art = 0, e_thorns = 0, e_plate = 0, e_scale = 0;
            for (int pi = 0; pi < e.powers.count; ++pi) {
                const PowerSlot& ps = e.powers.slots[pi];
                switch (ps.id) {
                    case PowerId::STRENGTH_POWER:   e_str = ps.amount; break;
                    case PowerId::VULNERABLE_POWER: e_vuln = ps.amount; break;
                    case PowerId::WEAK_POWER:       e_weak = ps.amount; break;
                    case PowerId::ARTIFACT_POWER:   e_art = ps.amount; break;
                    case PowerId::THORNS_POWER:     e_thorns = ps.amount; break;
                    case PowerId::PLATING_POWER:    e_plate = ps.amount; break;
                    case PowerId::RITUAL_POWER:
                    case PowerId::TERRITORIAL_POWER:
                    case PowerId::HIGH_VOLTAGE_POWER:
                    case PowerId::ENRAGE_POWER:     e_scale = static_cast<int16_t>(e_scale + ps.amount); break;
                    default: break;
                }
            }
            float* f = push_token(TOK_ENEMY, ent_monster(e.id));
            if (f) {
                f[0]  = 1.0f;
                f[1]  = static_cast<float>(i) / 6.0f;
                f[2]  = static_cast<float>(e.hp) / 100.0f;
                f[3]  = e.max_hp > 0 ? static_cast<float>(e.hp) / static_cast<float>(e.max_hp) : 0.0f;
                f[4]  = static_cast<float>(e.block) / 30.0f;
                f[5]  = static_cast<float>(eff_idmg) / 30.0f;
                f[6]  = static_cast<float>(e.intent_hits) / 4.0f;
                f[7]  = static_cast<float>(eff_idmg * e.intent_hits) / 40.0f;
                f[8]  = (e.intent_type == INTENT_ATTACK || e.intent_type == INTENT_ATTACK_BUFF ||
                         e.intent_type == INTENT_ATTACK_DEBUFF || e.intent_type == INTENT_ATTACK_DEFEND) ? 1.0f : 0.0f;
                f[9]  = (e.intent_type == INTENT_BUFF || e.intent_type == INTENT_ATTACK_BUFF) ? 1.0f : 0.0f;
                f[10] = (e.intent_type == INTENT_DEBUFF || e.intent_type == INTENT_ATTACK_DEBUFF) ? 1.0f : 0.0f;
                f[11] = (e.intent_type == INTENT_DEFEND || e.intent_type == INTENT_ATTACK_DEFEND) ? 1.0f : 0.0f;
                f[12] = static_cast<float>(e_str) / 10.0f;
                f[13] = static_cast<float>(e_vuln) / 5.0f;
                f[14] = static_cast<float>(e_weak) / 5.0f;
                f[15] = static_cast<float>(e_art) / 3.0f;
                f[16] = static_cast<float>(e_thorns) / 10.0f;
                f[17] = static_cast<float>(e_plate) / 15.0f;
                f[18] = static_cast<float>(e_scale) / 5.0f;
            }
        }

        // Fill combat globals (56..71 + 104..115 + 120..127)
        int32_t unblocked = std::max<int32_t>(0, total_incoming - p.block);
        globals[56] = static_cast<float>(p.energy) / 5.0f;
        globals[57] = static_cast<float>(p.max_energy) / 5.0f;
        globals[58] = static_cast<float>(p.block) / 30.0f;
        globals[59] = static_cast<float>(s.round_num) / 20.0f;
        globals[60] = static_cast<float>(p.cards_played_turn) / 10.0f;
        globals[61] = static_cast<float>(p.attacks_played_turn) / 10.0f;
        globals[62] = static_cast<float>(total_incoming) / 40.0f;
        globals[63] = static_cast<float>(unblocked) / 40.0f;
        globals[64] = std::min(2.0f, static_cast<float>(unblocked) / static_cast<float>(std::max<int16_t>(1, p.hp)));
        globals[65] = static_cast<float>(p.draw.count) / 30.0f;
        globals[66] = static_cast<float>(p.discard.count) / 30.0f;
        globals[67] = static_cast<float>(p.exhaust.count) / 30.0f;
        globals[68] = p.exhausted_this_turn ? 1.0f : 0.0f;
        globals[69] = p.lost_hp_this_turn ? 1.0f : 0.0f;
        globals[70] = static_cast<float>(s.choice.mode) / 10.0f;
        globals[71] = 1.0f;

        auto sum_pile = [&](const CardPile<MAX_PILE>& pile, float* out6) {
            int atk = 0, skl = 0, pwr = 0, bad = 0, upg = 0, csum = 0;
            for (int i = 0; i < pile.count; ++i) {
                const CardInstance& ci = pile.cards[i];
                const CardMeta cm = get_card_meta(ci.id);
                if (cm.type == CT_ATTACK) atk++;
                else if (cm.type == CT_SKILL) skl++;
                else if (cm.type == CT_POWER) pwr++;
                else bad++;
                if (ci.flags & CF_UPGRADED) upg++;
                const CardType eff_t = get_effective_card_type(ci, cm);
                csum += std::max<int>(0, get_card_cost_fast(s, ci, cm, eff_t, has_corrupt_b, has_free_atk_b, dampened_b, p_tangled));
            }
            float inv = pile.count > 0 ? 1.0f / static_cast<float>(pile.count) : 0.0f;
            out6[0] = atk * inv; out6[1] = skl * inv; out6[2] = pwr * inv;
            out6[3] = bad * inv; out6[4] = (csum * inv) / 3.0f; out6[5] = upg * inv;
        };
        sum_pile(p.draw, globals + 104);
        sum_pile(p.discard, globals + 110);

        globals[120] = static_cast<float>(p.nunchaku_ctr) / 10.0f;
        globals[121] = static_cast<float>(p.pen_nib_ctr) / 10.0f;
        globals[122] = static_cast<float>(p.happy_flower_ctr) / 3.0f;
        globals[123] = (p.attacks_played_turn == 0 && (rlo & RF_ART_OF_WAR)) ? 1.0f : 0.0f;
        globals[124] = (p.cards_played_turn <= 3 && (rlo & RF_POCKETWATCH)) ? 1.0f : 0.0f;
        globals[125] = static_cast<float>(p.pendulum_ctr) / 3.0f;
        globals[126] = static_cast<float>(p.tuning_fork_ctr) / 10.0f;
        globals[127] = static_cast<float>(p.iron_club_ctr) / 4.0f;
    } else {
        // Macro phase: emit phase-specific choice tokens!
        switch (r.phase) {
            case PHASE_MAP: {
                int next_r = r.map.cur_row + 1;
                uint8_t cm = r.map.get_next_col_mask(r.winged_boots_charges > 0);
                uint8_t nat = r.map.get_next_col_mask(false);
                for (int c = 0; c < MAP_WIDTH; ++c) {
                    if (!(cm & (1u << c))) continue;
                    uint8_t pt = (next_r < MAX_MAP_ROWS) ? r.map.point_type[next_r][c] : MPT_BOSS;
                    float* f = push_token(TOK_MAP_NODE, ENT_OFF_MAP_PT + pt);
                    if (f) {
                        f[0]  = 1.0f;
                        f[1]  = static_cast<float>(c) / 6.0f;
                        f[2]  = static_cast<float>(pt) / 8.0f;
                        f[3]  = (pt == MPT_MONSTER) ? 1.0f : 0.0f;
                        f[4]  = (pt == MPT_ELITE) ? 1.0f : 0.0f;
                        f[5]  = (pt == MPT_REST_SITE) ? 1.0f : 0.0f;
                        f[6]  = (pt == MPT_SHOP) ? 1.0f : 0.0f;
                        f[7]  = (pt == MPT_UNKNOWN) ? 1.0f : 0.0f;
                        f[8]  = (pt == MPT_TREASURE) ? 1.0f : 0.0f;
                        f[9]  = (pt == MPT_BOSS) ? 1.0f : 0.0f;
                        if (next_r < MAX_MAP_ROWS) {
                            f[10] = static_cast<float>(r.map.max_elites_ahead[next_r][c]) / 6.0f;
                            f[11] = static_cast<float>(r.map.max_rests_ahead[next_r][c]) / 6.0f;
                            f[12] = static_cast<float>(r.map.max_shops_ahead[next_r][c]) / 3.0f;
                            f[13] = static_cast<float>(r.map.max_unknowns_ahead[next_r][c]) / 10.0f;
                            f[14] = static_cast<float>(r.map.dist_to_rest[next_r][c]) / 10.0f;
                            f[15] = static_cast<float>(r.map.dist_to_shop[next_r][c]) / 10.0f;
                            f[16] = static_cast<float>(r.map.dist_to_elite[next_r][c]) / 10.0f;
                        }
                        f[17] = (nat & (1u << c)) ? 0.0f : 1.0f; // costs WingedBoots charge
                        f[18] = static_cast<float>(E2E_ACT_MAP_START + c) / static_cast<float>(E2E_MAX_ACTIONS);
                    }
                }
                break;
            }
            case PHASE_CARD_REWARD: {
                for (int i = 0; i < r.num_card_offers; ++i) {
                    const CardOffer& co = r.card_offers[i];
                    const CardMeta cm = get_card_meta(co.id);
                    float* f = push_token(TOK_OFFER, ent_card(co.id));
                    if (f) {
                        f[0] = 1.0f;
                        f[1] = static_cast<float>(i) / 4.0f;
                        f[2] = co.upgraded ? 1.0f : 0.0f;
                        f[3] = static_cast<float>(cm.cost) / 5.0f;
                        f[4] = static_cast<float>(co.upgraded ? cm.upg_dmg : cm.base_dmg) / 30.0f;
                        f[5] = static_cast<float>(co.upgraded ? cm.upg_blk : cm.base_blk) / 30.0f;
                        f[6] = static_cast<float>(co.rarity) / 4.0f;
                        f[7] = (cm.type == CT_ATTACK) ? 1.0f : 0.0f;
                        f[8] = (cm.type == CT_SKILL) ? 1.0f : 0.0f;
                        f[9] = (cm.type == CT_POWER) ? 1.0f : 0.0f;
                        f[10] = static_cast<float>(co.enchant_id) / 22.0f;
                        f[11] = static_cast<float>(E2E_ACT_OPT_START + i) / static_cast<float>(E2E_MAX_ACTIONS);
                    }
                }
                break;
            }
            case PHASE_SHOP: {
                for (int i = 0; i < 7; ++i) {
                    const auto& sc = r.shop.cards[i];
                    if (sc.sold) continue;
                    const CardMeta cm = get_card_meta(sc.id);
                    float* f = push_token(TOK_OFFER, ent_card(sc.id));
                    if (f) {
                        f[0] = 1.0f; f[1] = static_cast<float>(i) / 14.0f;
                        f[2] = static_cast<float>(sc.price) / 200.0f;
                        f[3] = (r.gold >= sc.price) ? 1.0f : 0.0f;
                        f[4] = sc.on_sale ? 1.0f : 0.0f;
                        f[5] = sc.upgraded ? 1.0f : 0.0f;
                        f[6] = static_cast<float>(cm.cost) / 5.0f;
                        f[7] = static_cast<float>(sc.rarity) / 4.0f;
                        f[8] = sc.is_colorless ? 1.0f : 0.0f;
                        f[9] = static_cast<float>(E2E_ACT_SHOP_START + i) / static_cast<float>(E2E_MAX_ACTIONS);
                        f[10] = static_cast<float>(sc.enchant_id) / 22.0f;
                    }
                }
                for (int i = 0; i < 3; ++i) {
                    const auto& sr = r.shop.relics[i];
                    if (sr.sold || sr.catalog_idx >= kNumRelicCatalog) continue;
                    float* f = push_token(TOK_OFFER, ent_relic(kRelicCatalog[sr.catalog_idx].id));
                    if (f) {
                        f[0] = 1.0f; f[1] = static_cast<float>(7 + i) / 14.0f;
                        f[2] = static_cast<float>(sr.price) / 200.0f;
                        f[3] = (r.gold >= sr.price) ? 1.0f : 0.0f;
                        f[4] = static_cast<float>(kRelicCatalog[sr.catalog_idx].rarity) / 7.0f;
                        f[9] = static_cast<float>(E2E_ACT_SHOP_START + 7 + i) / static_cast<float>(E2E_MAX_ACTIONS);
                    }
                }
                for (int i = 0; i < 3; ++i) {
                    const auto& sp = r.shop.potions[i];
                    if (sp.sold) continue;
                    float* f = push_token(TOK_OFFER, ent_potion(sp.id));
                    if (f) {
                        f[0] = 1.0f; f[1] = static_cast<float>(10 + i) / 14.0f;
                        f[2] = static_cast<float>(sp.price) / 200.0f;
                        f[3] = (r.gold >= sp.price && r.potions_held < r.potion_slots) ? 1.0f : 0.0f;
                        f[4] = static_cast<float>(sp.rarity) / 4.0f;
                        f[9] = static_cast<float>(E2E_ACT_SHOP_START + 10 + i) / static_cast<float>(E2E_MAX_ACTIONS);
                    }
                }
                break;
            }
            case PHASE_ANCIENT:
            case PHASE_EVENT: {
                for (int i = 0; i < r.num_event_opts; ++i) {
                    const EventOptionDef& o = r.event_opts[i];
                    int32_t eid = ENT_OFF_FX + o.effect_kind;
                    if (o.effect_kind == EVFX_GAIN_RELIC && o.relic_cat_idx < kNumRelicCatalog) {
                        eid = ent_relic(kRelicCatalog[o.relic_cat_idx].id);
                    } else if (o.effect_kind == EVFX_ENCHANT_SELECT && o.enchant_id > 0) {
                        eid = ENT_OFF_ENCHANT + o.enchant_id;
                    } else if (o.card_id != CardId::NONE) {
                        eid = ent_card(o.card_id);
                    }
                    float* f = push_token(TOK_OFFER, eid);
                    if (f) {
                        f[0] = o.enabled ? 1.0f : 0.0f;
                        f[1] = static_cast<float>(i) / 6.0f;
                        f[2] = static_cast<float>(o.effect_kind) / 16.0f;
                        f[3] = static_cast<float>(o.hp_delta) / 30.0f;
                        f[4] = static_cast<float>(o.max_hp_delta) / 20.0f;
                        f[5] = static_cast<float>(o.gold_delta) / 200.0f;
                        f[6] = (o.curse_id != CardId::NONE) ? 1.0f : 0.0f;
                        f[7] = static_cast<float>(o.enchant_id) / 22.0f;
                        f[8] = static_cast<float>(o.enchant_amt) / 10.0f;
                        f[9] = static_cast<float>(E2E_ACT_OPT_START + i) / static_cast<float>(E2E_MAX_ACTIONS);
                    }
                }
                break;
            }
            case PHASE_REST_SITE: {
                for (int i = 0; i < 6; ++i) {
                    if (!action_mask[E2E_ACT_OPT_START + i]) continue;
                    float* f = push_token(TOK_OFFER, ENT_OFF_FX + 16 + i);
                    if (f) {
                        f[0] = 1.0f; f[1] = static_cast<float>(i) / 6.0f;
                        f[2] = (i == 0) ? (static_cast<float>(r.max_hp) * 0.30f / 30.0f) : 0.0f;
                        f[9] = static_cast<float>(E2E_ACT_OPT_START + i) / static_cast<float>(E2E_MAX_ACTIONS);
                    }
                }
                break;
            }
            case PHASE_TREASURE:
            case PHASE_RELIC_REWARD: {
                if (r.offered_relic_cat < kNumRelicCatalog) {
                    float* f = push_token(TOK_OFFER, ent_relic(kRelicCatalog[r.offered_relic_cat].id));
                    if (f) {
                        f[0] = 1.0f;
                        f[4] = static_cast<float>(kRelicCatalog[r.offered_relic_cat].rarity) / 7.0f;
                        f[9] = static_cast<float>(E2E_ACT_OPT_START) / static_cast<float>(E2E_MAX_ACTIONS);
                    }
                }
                break;
            }
            case PHASE_POTION_REWARD: {
                if (r.offered_potion != PotionId::NONE) {
                    float* f = push_token(TOK_OFFER, ent_potion(r.offered_potion));
                    if (f) {
                        f[0] = 1.0f;
                        f[9] = static_cast<float>(E2E_ACT_POT_REW_START + 1) / static_cast<float>(E2E_MAX_ACTIONS);
                    }
                }
                break;
            }
            case PHASE_DECK_SELECT: {
                // When enchanting, emit a dedicated enchantment identity token so Entity Transformer knows WHICH enchantment!
                if (r.deck_sel_purpose == DSEL_ENCHANT && r.deck_sel_enchant_id > 0) {
                    float* ef = push_token(TOK_OFFER, ENT_OFF_ENCHANT + r.deck_sel_enchant_id);
                    if (ef) {
                        ef[0] = 1.0f;
                        ef[7] = static_cast<float>(r.deck_sel_enchant_id) / 22.0f;
                        ef[8] = static_cast<float>(r.deck_sel_enchant_amt) / 10.0f;
                    }
                }
                // Emit ALL legal canonical deck groups (up to MAX_DECK_GROUPS = 44, zero truncation!)
                for (int g = 0; g < r.num_deck_groups && g < MAX_DECK_GROUPS; ++g) {
                    const auto& dg = r.deck_groups[g];
                    const CardMeta cm = get_card_meta(dg.id);
                    float* f = push_token(TOK_DECK_SELECT, ent_card(dg.id));
                    if (f) {
                        f[0] = 1.0f;
                        f[1] = static_cast<float>(g) / 44.0f;
                        f[2] = dg.upgraded ? 1.0f : 0.0f;
                        f[3] = static_cast<float>(dg.count) / 5.0f;
                        f[4] = static_cast<float>(cm.cost) / 5.0f;
                        f[5] = static_cast<float>(dg.upgraded ? cm.upg_dmg : cm.base_dmg) / 30.0f;
                        f[6] = static_cast<float>(dg.upgraded ? cm.upg_blk : cm.base_blk) / 30.0f;
                        f[7] = static_cast<float>(dg.enchant_id) / 22.0f;
                        f[8] = static_cast<float>(r.deck_sel_purpose) / 6.0f;
                        f[9] = static_cast<float>(E2E_ACT_DECK_START + g) / static_cast<float>(E2E_MAX_ACTIONS);
                        f[10] = static_cast<float>(r.deck_sel_enchant_id) / 22.0f;
                        f[11] = static_cast<float>(r.deck_sel_enchant_amt) / 10.0f;
                    }
                }
                break;
            }
            default: break;
        }
    }

    // Potion belt tokens (up to 5)
    for (int i = 0; i < r.potion_slots && i < MAX_POTIONS; ++i) {
        PotionId pid = in_combat ? r.combat.player.potions[i] : r.potions[i];
        if (pid == PotionId::NONE) continue;
        float* f = push_token(TOK_POTION, ent_potion(pid));
        if (f) {
            f[0] = 1.0f;
            f[1] = static_cast<float>(i) / 5.0f;
            const PotionMeta pm = get_potion_meta(pid);
            f[2] = (pm.target == TT_ANY_ENEMY) ? 1.0f : 0.0f;
            f[3] = pm.usable_in_combat ? 1.0f : 0.0f;
        }
    }

    // Active Relic tokens (up to 12 most recently acquired / important relics; full 192-bit vector is in relic_bits!)
    int rel_start = std::max(0, static_cast<int>(r.num_relics) - 12);
    for (int i = rel_start; i < r.num_relics && tok_cursor < E2E_MAX_TOKENS - 16; ++i) {
        float* f = push_token(TOK_RELIC, ent_relic(r.relic_ids[i]));
        if (f) { f[0] = 1.0f; f[1] = static_cast<float>(i) / 20.0f; }
    }

    // Remaining token slots: Strictly permutation-invariant canonical multiset of Draw Pile (in combat) or Master Deck (macro)!
    int rem_slots = E2E_MAX_TOKENS - tok_cursor;
    if (rem_slots > 0) {
        struct BagKey {
            uint32_t key; // (CardId << 9) | (upg << 8) | ench_id
            uint8_t  cnt;
        };
        BagKey bag[MAX_PILE];
        int nb = 0;
        auto add_to_bag = [&](CardId cid, uint8_t upg, uint8_t eid) {
            if (cid == CardId::NONE) return;
            uint32_t k = (static_cast<uint32_t>(cid) << 9) | (static_cast<uint32_t>(upg & 1u) << 8) | eid;
            for (int j = 0; j < nb; ++j) {
                if (bag[j].key == k) { bag[j].cnt++; return; }
            }
            if (nb < MAX_PILE) bag[nb++] = {k, 1};
        };
        if (in_combat) {
            for (int i = 0; i < r.combat.player.draw.count; ++i) {
                const auto& c = r.combat.player.draw.cards[i];
                add_to_bag(c.id, (c.flags & CF_UPGRADED) ? 1 : 0, c.enchant_id);
            }
        } else {
            for (int i = 0; i < r.deck_count; ++i) {
                add_to_bag(r.deck[i].id, r.deck[i].upgraded, r.deck[i].enchant_id);
            }
        }
        if (nb <= 32) {
            for (int i = 1; i < nb; ++i) {
                BagKey bk = bag[i];
                int j = i - 1;
                while (j >= 0 && bag[j].key > bk.key) {
                    bag[j + 1] = bag[j];
                    --j;
                }
                bag[j + 1] = bk;
            }
        } else {
            std::sort(bag, bag + nb, [](const BagKey& a, const BagKey& b) { return a.key < b.key; });
        }
        int emit = std::min(nb, rem_slots);
        for (int i = 0; i < emit; ++i) {
            CardId cid = static_cast<CardId>(bag[i].key >> 9);
            uint8_t upg = static_cast<uint8_t>((bag[i].key >> 8) & 1u);
            uint8_t eid = static_cast<uint8_t>(bag[i].key & 0xFFu);
            const CardMeta cm = get_card_meta(cid);
            float* f = push_token(TOK_PILE_CARD, ent_card(cid));
            if (f) {
                f[0] = 1.0f;
                f[1] = static_cast<float>(bag[i].cnt) / 5.0f;
                f[2] = upg ? 1.0f : 0.0f;
                f[3] = static_cast<float>(cm.cost) / 5.0f;
                f[4] = (cm.type == CT_ATTACK) ? 1.0f : 0.0f;
                f[5] = (cm.type == CT_SKILL) ? 1.0f : 0.0f;
                f[6] = (cm.type == CT_POWER) ? 1.0f : 0.0f;
                f[7] = static_cast<float>(eid) / 22.0f;
            }
        }
    }
}

} // namespace sts2
