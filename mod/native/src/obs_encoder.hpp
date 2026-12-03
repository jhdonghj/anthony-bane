#pragma once
#include <cmath>
#include <cstring>
#include <algorithm>
#include "engine.hpp"

namespace sts2 {

// Encode strict No-S/L observation into caller-provided flat buffers:
//   hand_ids:    int32[MAX_HAND]
//   hand_feats:  float[MAX_HAND * OBS_HAND_F]
//   enemy_ids:   int32[MAX_ENEMIES]
//   enemy_feats: float[MAX_ENEMIES * OBS_ENEMY_F]
//   globals:     float[OBS_GLOBAL_F]
//   mask:        uint8[MAX_ACTIONS]  (1=legal, 0=illegal)
//
// CRITICAL INVARIANT (No-S/L):
//   Draw pile is ONLY read via permutation-invariant aggregates (count & sums).
//   Re-ordering draw.cards or changing RNG seeds MUST leave every single output byte identical.
inline void encode_obs(
    const CombatState& s,
    int32_t* hand_ids,
    float* hand_feats,
    int32_t* enemy_ids,
    float* enemy_feats,
    float* globals,
    uint8_t* mask,
    bool dedup_hand = true) noexcept
{
    std::memset(hand_ids,    0, sizeof(int32_t) * MAX_HAND);
    std::memset(hand_feats,  0, sizeof(float)   * MAX_HAND * OBS_HAND_F);
    std::memset(enemy_ids,   0, sizeof(int32_t) * MAX_ENEMIES);
    std::memset(enemy_feats, 0, sizeof(float)   * MAX_ENEMIES * OBS_ENEMY_F);
    std::memset(globals,     0, sizeof(float)   * OBS_GLOBAL_F);
    std::memset(mask,        0, sizeof(uint8_t) * MAX_ACTIONS);

    const auto& p = s.player;
    // Single-pass extraction of all player powers used by obs_encoder (replaces ~30 linear PowerMap::get scans!)
    int16_t p_str = 0, p_dex = 0, p_vuln = 0, p_weak = 0, p_frail = 0, p_art = 0;
    int16_t p_disint = 0, p_constrict = 0, p_ringing = 0, p_sloth = 0, p_smoggy = 0, p_gigant = 0;
    int16_t p_barricade = 0, p_corruption = 0, p_demon_form = 0, p_fnp = 0, p_dark_emb = 0;
    int16_t p_jugg = 0, p_rage = 0, p_otp = 0, p_flame_b = 0, p_plating = 0, p_rupture = 0;
    int16_t p_cruelty = 0, p_colossus = 0, p_no_draw = 0, p_free_atk = 0, p_vicious = 0;
    int16_t p_unmov = 0, p_pyre = 0, p_crimson = 0, p_inferno = 0, p_dampen = 0, p_tangled = 0;
    for (int pi = 0; pi < p.powers.count; ++pi) {
        const PowerSlot& ps = p.powers.slots[pi];
        switch (ps.id) {
            case PowerId::STRENGTH_POWER:       p_str = ps.amount; break;
            case PowerId::DEXTERITY_POWER:      p_dex = ps.amount; break;
            case PowerId::VULNERABLE_POWER:     p_vuln = ps.amount; break;
            case PowerId::WEAK_POWER:           p_weak = ps.amount; break;
            case PowerId::FRAIL_POWER:          p_frail = ps.amount; break;
            case PowerId::ARTIFACT_POWER:       p_art = ps.amount; break;
            case PowerId::DISINTEGRATION_POWER: p_disint = ps.amount; break;
            case PowerId::CONSTRICT_POWER:      p_constrict = ps.amount; break;
            case PowerId::RINGING_POWER:        p_ringing = ps.amount; break;
            case PowerId::SLOTH_POWER:          p_sloth = ps.amount; break;
            case PowerId::SMOGGY_POWER:         p_smoggy = ps.amount; break;
            case PowerId::GIGANTIFICATION_POWER:p_gigant = ps.amount; break;
            case PowerId::BARRICADE_POWER:      p_barricade = ps.amount; break;
            case PowerId::CORRUPTION_POWER:     p_corruption = ps.amount; break;
            case PowerId::DEMON_FORM_POWER:     p_demon_form = ps.amount; break;
            case PowerId::FEEL_NO_PAIN_POWER:   p_fnp = ps.amount; break;
            case PowerId::DARK_EMBRACE_POWER:   p_dark_emb = ps.amount; break;
            case PowerId::JUGGERNAUT_POWER:     p_jugg = ps.amount; break;
            case PowerId::RAGE_POWER:           p_rage = ps.amount; break;
            case PowerId::ONE_TWO_PUNCH_POWER:  p_otp = ps.amount; break;
            case PowerId::FLAME_BARRIER_POWER:  p_flame_b = ps.amount; break;
            case PowerId::PLATING_POWER:        p_plating = ps.amount; break;
            case PowerId::RUPTURE_POWER:        p_rupture = ps.amount; break;
            case PowerId::CRUELTY_POWER:        p_cruelty = ps.amount; break;
            case PowerId::COLOSSUS_POWER:       p_colossus = ps.amount; break;
            case PowerId::NO_DRAW_POWER:        p_no_draw = ps.amount; break;
            case PowerId::FREE_ATTACK_POWER:    p_free_atk = ps.amount; break;
            case PowerId::VICIOUS_POWER:        p_vicious = ps.amount; break;
            case PowerId::UNMOVABLE_POWER:      p_unmov = ps.amount; break;
            case PowerId::PYRE_POWER:           p_pyre = ps.amount; break;
            case PowerId::CRIMSON_MANTLE_POWER: p_crimson = ps.amount; break;
            case PowerId::INFERNO_POWER:        p_inferno = ps.amount; break;
            case PowerId::DAMPEN_POWER:         p_dampen = ps.amount; break;
            case PowerId::TANGLED_POWER:        p_tangled = ps.amount; break;
            default: break;
        }
    }
    const bool has_corruption = p_corruption > 0;
    const bool has_free_atk_b = p_free_atk > 0;
    const bool dampened_b     = p_dampen > 0;
    static constexpr PowerMap kEmptyPm{};

    // 1. Hand tokens
    bool hand_has_enthralled = false;
    bool hand_has_normality = false;
    for (int i = 0; i < p.hand.count && i < MAX_HAND; ++i) {
        if (p.hand.cards[i].id == CardId::ENTHRALLED) hand_has_enthralled = true;
        else if (p.hand.cards[i].id == CardId::NORMALITY) hand_has_normality = true;
    }
    for (int i = 0; i < p.hand.count && i < MAX_HAND; ++i) {
        const CardInstance& c = p.hand.cards[i];
        CardMeta m = get_card_meta(c.id);
        m.type = get_effective_card_type(c, m);
        m.target = get_effective_card_target(c, m);
        const bool upg = (c.flags & CF_UPGRADED) != 0;
        const int8_t cost = get_card_cost_fast(s, c, m, m.type, has_corruption, has_free_atk_b, dampened_b, p_tangled);
        int32_t base_dmg = (upg ? m.upg_dmg : m.base_dmg);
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
            if (c.misc & 0x4000) base_blk = (m.type == CT_SKILL) ? static_cast<int16_t>(c.misc & 0xFF) : 0;
            else base_blk = 0;
        }
        if (c.id == CardId::STACK) base_blk = static_cast<int16_t>(base_blk + p.discard.count);
        const int16_t magic    = upg ? m.upg_magic : m.base_magic;

        const double enc_base_dmg = (m.type == CT_ATTACK) ? calc_enchant_attack_base(base_dmg, c) : 0.0;
        const bool gigant_on = (m.type == CT_ATTACK && p_gigant > 0);
        int32_t single_dmg = (m.type == CT_ATTACK && enc_base_dmg > 0.0)
            ? calc_attack_damage_f(enc_base_dmg, p.powers, kEmptyPm, true, false, 0, false, false, false, gigant_on)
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

        bool upg_no_exhaust = (upg && ((m.meta_flags & CMF_UPG_NO_EXHAUST) != 0)) ||
                              (c.enchant_id == static_cast<uint8_t>(EnchantId::SOULS_POWER));
        bool will_exhaust = (c.enchant_id == static_cast<uint8_t>(EnchantId::GOOPY)) ||
                            (!upg_no_exhaust && (((m.meta_flags & CMF_EXHAUST) != 0) || ((c.flags & CF_EXHAUST) != 0))) ||
                            (m.type == CT_SKILL && has_corruption);
        bool upg_no_ethereal = upg && ((m.meta_flags & CMF_UPG_NO_ETHEREAL) != 0);
        bool is_ethereal = !upg_no_ethereal && (((c.flags & CF_ETHEREAL) != 0) || ((m.meta_flags & CMF_ETHEREAL) != 0));
        bool is_retain = ((c.flags & CF_RETAIN) != 0) || ((m.meta_flags & CMF_RETAIN) != 0) ||
                         (upg && ((m.meta_flags & CMF_UPG_RETAIN) != 0)) ||
                         (c.enchant_id == static_cast<uint8_t>(EnchantId::STEADY)) ||
                         (c.enchant_id == static_cast<uint8_t>(EnchantId::ROYALLY_APPROVED));
        bool clash_ok = (c.id != CardId::CLASH);
        if (!clash_ok) {
            clash_ok = true;
            for (int j = 0; j < p.hand.count; ++j) {
                if (get_card_meta(p.hand.cards[j].id).type != CT_ATTACK) { clash_ok = false; break; }
            }
        }

        hand_ids[i] = (m.type != CT_NONE) ? static_cast<int32_t>(c.id) : 0;
        float* f = hand_feats + i * OBS_HAND_F;
        f[0]  = 1.0f; // present
        f[1]  = upg ? 1.0f : 0.0f;
        f[2]  = static_cast<float>(cost) / 5.0f;
        f[3]  = static_cast<float>(eff_dmg) / 30.0f;
        f[4]  = static_cast<float>(eff_blk) / 30.0f;
        f[5]  = static_cast<float>(magic) / 10.0f;
        f[6]  = (m.type == CT_ATTACK) ? 1.0f : 0.0f;
        f[7]  = (m.type == CT_SKILL)  ? 1.0f : 0.0f;
        f[8]  = (m.type == CT_POWER)  ? 1.0f : 0.0f;
        f[9]  = (m.type == CT_STATUS || m.type == CT_CURSE) ? 1.0f : 0.0f;
        f[10] = (m.target == TT_ANY_ENEMY) ? 1.0f : 0.0f;
        f[11] = (m.target == TT_ALL_ENEMY) ? 1.0f : 0.0f;
        f[12] = will_exhaust ? 1.0f : 0.0f;
        f[13] = is_ethereal ? 1.0f : 0.0f;
        f[14] = is_retain ? 1.0f : 0.0f;
        bool limit_blocked = false;
        if (hand_has_enthralled && c.id != CardId::ENTHRALLED) limit_blocked = true;
        if (hand_has_normality && p.cards_played_turn >= 3) limit_blocked = true;
        if ((p.relic_mask2 & RF2_VELVET_CHOKER) && p.cards_played_turn >= 6) limit_blocked = true;
        if (p_ringing > 0 && p.cards_played_turn >= 1) limit_blocked = true;
        if (p_sloth > 0 && p.cards_played_turn >= p_sloth) limit_blocked = true;
        if (((c.flags & CF_BOUND) || (c.afflictions & AFF_BOUND)) && p.bound_played_turn >= 1) limit_blocked = true;
        if (m.type == CT_SKILL) {
            if ((c.afflictions & AFF_SMOG) || (p_smoggy > 0 && p.skills_played_turn >= p_smoggy)) limit_blocked = true;
        }
        f[15] = (!limit_blocked && cost <= p.energy && is_card_playable_type(c.id, m.type) && clash_ok) ? 1.0f : 0.0f;
    }

    // 2. Enemy tokens + aggregate incoming threat
    int32_t total_incoming_dmg = 0;
    for (int i = 0; i < s.num_enemies && i < MAX_ENEMIES; ++i) {
        const EnemyState& e = s.enemies[i];
        if (!e.alive) continue;
        enemy_ids[i] = static_cast<int32_t>(e.id);
        float* f = enemy_feats + i * OBS_ENEMY_F;
        int32_t eff_intent_dmg = (e.intent_hits > 0 && e.intent_dmg > 0)
            ? calc_attack_damage(e.intent_dmg, e.powers, p.powers, false, true)
            : 0;
        total_incoming_dmg += eff_intent_dmg * e.intent_hits;
        f[0]  = 1.0f; // alive
        f[1]  = static_cast<float>(e.hp) / 100.0f;
        f[2]  = e.max_hp > 0 ? static_cast<float>(e.hp) / static_cast<float>(e.max_hp) : 0.0f;
        f[3]  = static_cast<float>(e.block) / 30.0f;
        f[4]  = static_cast<float>(eff_intent_dmg) / 30.0f;
        f[5]  = static_cast<float>(e.intent_hits) / 4.0f;
        f[6]  = static_cast<float>(eff_intent_dmg * e.intent_hits) / 40.0f;
        f[7]  = (e.intent_type == INTENT_ATTACK || e.intent_type == INTENT_ATTACK_BUFF ||
                 e.intent_type == INTENT_ATTACK_DEBUFF || e.intent_type == INTENT_ATTACK_DEFEND) ? 1.0f : 0.0f;
        f[8]  = (e.intent_type == INTENT_BUFF || e.intent_type == INTENT_ATTACK_BUFF) ? 1.0f : 0.0f;
        f[9]  = (e.intent_type == INTENT_DEBUFF || e.intent_type == INTENT_ATTACK_DEBUFF) ? 1.0f : 0.0f;
        f[10] = (e.intent_type == INTENT_DEFEND || e.intent_type == INTENT_ATTACK_DEFEND) ? 1.0f : 0.0f;
        int16_t e_str = 0, e_vuln = 0, e_weak = 0, e_art = 0;
        int16_t e_scale = 0, e_thorns = 0, e_plating = 0, e_wither = 0, e_sandpit = 0;
        for (int pi = 0; pi < e.powers.count; ++pi) {
            const PowerSlot& ps = e.powers.slots[pi];
            switch (ps.id) {
                case PowerId::STRENGTH_POWER:           e_str = ps.amount; break;
                case PowerId::VULNERABLE_POWER:         e_vuln = ps.amount; break;
                case PowerId::WEAK_POWER:               e_weak = ps.amount; break;
                case PowerId::ARTIFACT_POWER:           e_art = ps.amount; break;
                case PowerId::RITUAL_POWER:
                case PowerId::TERRITORIAL_POWER:
                case PowerId::HIGH_VOLTAGE_POWER:
                case PowerId::ENRAGE_POWER:             e_scale = static_cast<int16_t>(e_scale + ps.amount); break;
                case PowerId::THORNS_POWER:             e_thorns = ps.amount; break;
                case PowerId::PLATING_POWER:            e_plating = ps.amount; break;
                case PowerId::WITHERING_PRESENCE_POWER: e_wither = ps.amount; break;
                case PowerId::SANDPIT_POWER:            e_sandpit = ps.amount; break;
                default: break;
            }
        }
        f[11] = static_cast<float>(e_str) / 10.0f;
        f[12] = static_cast<float>(e_vuln) / 5.0f;
        f[13] = static_cast<float>(e_weak) / 5.0f;
        f[14] = static_cast<float>(e_art) / 3.0f;
        f[15] = (static_cast<float>(e_scale) * 2.0f +
                 static_cast<float>(e_thorns) +
                 static_cast<float>(e_plating) * 0.5f +
                 (e_wither > 0 ? 3.0f : 0.0f) +
                 (e_sandpit > 0 ? 4.0f : 0.0f)) / 10.0f;
    }

    // Add guaranteed end-of-turn debuff & hand-status damage into total_incoming_dmg!
    total_incoming_dmg += p_disint;
    total_incoming_dmg += p_constrict;
    total_incoming_dmg += p.pending_steam_dmg;
    for (int i = 0; i < p.hand.count && i < MAX_HAND; ++i) {
        const CardInstance& hc = p.hand.cards[i];
        if (hc.id == CardId::BURN) total_incoming_dmg += (hc.flags & CF_UPGRADED) ? 4 : 2;
        else if (hc.id == CardId::WITHER) total_incoming_dmg += 3 * (1 + static_cast<int32_t>(p.aeonglass_intensity));
        else if (hc.id == CardId::INFECTION) total_incoming_dmg += 3;
        else if (hc.id == CardId::TOXIC) total_incoming_dmg += 5;
        else if (hc.id == CardId::BECKON) total_incoming_dmg += 6;
        else if (hc.id == CardId::BAD_LUCK) total_incoming_dmg += 13;
        else if (hc.id == CardId::DECAY) total_incoming_dmg += 2;
        else if (hc.id == CardId::REGRET) total_incoming_dmg += p.hand.count;
    }

    // 3. Globals (player state + strictly permutation-invariant pile summaries + Ironclad powers)
    globals[0]  = static_cast<float>(p.hp) / 100.0f;
    globals[1]  = p.max_hp > 0 ? static_cast<float>(p.hp) / static_cast<float>(p.max_hp) : 0.0f;
    globals[2]  = static_cast<float>(p.max_hp) / 100.0f;
    globals[3]  = static_cast<float>(p.block) / 30.0f;
    globals[4]  = static_cast<float>(p.energy) / 5.0f;
    globals[5]  = static_cast<float>(p.max_energy) / 5.0f;
    globals[6]  = static_cast<float>(s.round_num) / 20.0f;
    globals[7]  = static_cast<float>(p.cards_played_turn) / 10.0f;
    globals[8]  = static_cast<float>(p.attacks_played_turn) / 10.0f;
    globals[9]  = static_cast<float>(p_str) / 10.0f;
    globals[10] = static_cast<float>(p_dex) / 10.0f;
    globals[11] = static_cast<float>(p_vuln) / 5.0f;
    globals[12] = static_cast<float>(p_weak) / 5.0f;
    globals[13] = static_cast<float>(p_frail) / 5.0f;
    globals[14] = static_cast<float>(p_art) / 3.0f;
    globals[15] = p.has_relic(RelicId::BURNING_BLOOD) ? 1.0f : 0.0f;

    auto summarize_pile = [&s, has_corruption, has_free_atk_b, dampened_b, p_tangled](const auto& pile, float* out) {
        out[0] = static_cast<float>(pile.count) / 30.0f;
        int atk = 0, skl = 0, pwr = 0, bad = 0, cost_sum = 0, upg_cnt = 0;
        for (int i = 0; i < pile.count; ++i) {
            const CardInstance& ci = pile.cards[i];
            const CardMeta m = get_card_meta(ci.id);
            if (m.type == CT_ATTACK) atk++;
            else if (m.type == CT_SKILL) skl++;
            else if (m.type == CT_POWER) pwr++;
            else bad++;
            const CardType eff_t = get_effective_card_type(ci, m);
            cost_sum += std::max<int>(0, get_card_cost_fast(s, ci, m, eff_t, has_corruption, has_free_atk_b, dampened_b, p_tangled));
            if (ci.flags & CF_UPGRADED) upg_cnt++;
        }
        float inv = pile.count > 0 ? 1.0f / static_cast<float>(pile.count) : 0.0f;
        out[1] = atk * inv;
        out[2] = skl * inv;
        out[3] = pwr * inv;
        out[4] = bad * inv;
        out[5] = (cost_sum * inv) / 3.0f;
        out[6] = upg_cnt * inv;
    };
    summarize_pile(p.draw,    globals + 16);
    summarize_pile(p.discard, globals + 24);
    summarize_pile(p.exhaust, globals + 32);

    // Explicit incoming threat & lethal awareness features (using unused slots 23, 31, 39)
    int32_t unblocked_incoming = std::max<int32_t>(0, total_incoming_dmg - p.block);
    globals[23] = static_cast<float>(total_incoming_dmg) / 40.0f;
    globals[31] = static_cast<float>(unblocked_incoming) / 40.0f;
    globals[39] = std::min<float>(2.0f, static_cast<float>(unblocked_incoming) / static_cast<float>(std::max<int16_t>(1, p.hp)));

    // Full Ironclad power & turn-flag features (indices 40..63, mirrored in LiveObsEncoder.cs!)
    globals[40] = p_barricade > 0 ? 1.0f : 0.0f;
    globals[41] = has_corruption ? 1.0f : 0.0f;
    globals[42] = static_cast<float>(p_demon_form) / 5.0f;
    globals[43] = static_cast<float>(p_fnp) / 10.0f;
    globals[44] = static_cast<float>(p_dark_emb) / 3.0f;
    globals[45] = static_cast<float>(p_jugg) / 10.0f;
    globals[46] = static_cast<float>(p_rage) / 10.0f;
    globals[47] = static_cast<float>(p_otp) / 3.0f;
    globals[48] = static_cast<float>(p_flame_b) / 10.0f;
    globals[49] = static_cast<float>(p_plating) / 10.0f;
    globals[50] = static_cast<float>(p_rupture) / 5.0f;
    globals[51] = static_cast<float>(p_cruelty) / 50.0f;
    globals[52] = static_cast<float>(p_colossus) / 3.0f;
    globals[53] = p_no_draw > 0 ? 1.0f : 0.0f;
    globals[54] = static_cast<float>(p_free_atk) / 3.0f;
    globals[55] = static_cast<float>(p_vicious) / 3.0f;
    globals[56] = static_cast<float>(p_unmov) / 3.0f;
    globals[57] = static_cast<float>(p_pyre) / 3.0f;
    globals[58] = static_cast<float>(p_crimson) / 10.0f;
    globals[59] = static_cast<float>(p_inferno) / 10.0f;
    globals[60] = p.exhausted_this_turn ? 1.0f : 0.0f;
    globals[61] = p.lost_hp_this_turn ? 1.0f : 0.0f;
    globals[62] = (s.choice.mode == CHOICE_EXHAUST_HAND) ? 1.0f : ((s.choice.mode == CHOICE_UPGRADE_HAND) ? -1.0f : 0.0f);
    globals[63] = (s.choice.mode == CHOICE_HEADBUTT_DISCARD) ? 1.0f : 0.0f;

    // 4. Legal action mask
    if (!s.done) {
        if (s.choice.mode != CHOICE_NONE) {
            if (is_hand_choice_mode(s.choice.mode)) {
                for (int k = 0; k < s.choice.num_candidates && k < MAX_CHOICE_CANDS; ++k) {
                    const uint8_t cand = s.choice.candidates[k];
                    if (cand == 0xFF) {
                        mask[79 + MAX_HAND] = 1; // Fixed action 89 = Done sentinel for Ashwater/GamblersBrew
                    } else if (cand < MAX_HAND) {
                        mask[79 + cand] = 1; // Direct 1-to-1 hand slot alignment!
                    }
                }
            } else {
                for (int k = 0; k < s.choice.num_candidates && k < MAX_CHOICE_CANDS; ++k) {
                    mask[79 + k] = 1;
                }
            }
        } else {
            mask[0] = 1; // End Turn always legal in play phase
            for (int i = 0; i < p.hand.count && i < MAX_HAND; ++i) {
                if (dedup_hand) {
                    const CardInstance& ci = p.hand.cards[i];
                    bool dup = false;
                    for (int j = 0; j < i; ++j) {
                        const CardInstance& cj = p.hand.cards[j];
                        if (cj.id == ci.id && cj.flags == ci.flags &&
                            cj.cost_override == ci.cost_override &&
                            cj.cost_delta_turn == ci.cost_delta_turn &&
                            cj.cost_delta_until_played == ci.cost_delta_until_played &&
                            cj.misc == ci.misc &&
                            cj.enchant_id == ci.enchant_id &&
                            cj.enchant_amt == ci.enchant_amt &&
                            cj.enchant_flags == ci.enchant_flags &&
                            cj.enchant_extra == ci.enchant_extra) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;
                }
                const CardInstance& ci = p.hand.cards[i];
                if (!can_play_card_untargeted(s, i)) continue;
                const TargetType tt = get_effective_card_target(ci, get_card_meta(ci.id));
                if (tt == TT_ANY_ENEMY) {
                    const int ne = std::min<int>(s.num_enemies, MAX_ENEMIES);
                    for (int t = 0; t < ne; ++t) {
                        if (s.enemies[t].alive && !(s.enemies[t].flags & EF_REVIVING)) {
                            mask[1 + i * 6 + t] = 1;
                        }
                    }
                } else {
                    mask[1 + i * 6] = 1;
                }
            }
            // Potion actions 61..78 (ONLY unmasked when potions_enabled == 1; 100% masked for v2.2!)
            if (s.potions_enabled) {
                const int max_act_slots = std::min<int>(3, p.potion_slots);
                for (int sl = 0; sl < max_act_slots; ++sl) {
                    if (p.potions[sl] == PotionId::NONE) continue;
                    if (dedup_hand) {
                        bool dup = false;
                        for (int sj = 0; sj < sl; ++sj) {
                            if (p.potions[sj] == p.potions[sl] &&
                                std::fabs(p.potion_costs[sj] - p.potion_costs[sl]) <= 1e-4f) {
                                dup = true;
                                break;
                            }
                        }
                        if (dup) continue;
                    }
                    for (int t = 0; t < MAX_ENEMIES; ++t) {
                        if (can_use_potion(s, sl, t)) {
                            mask[61 + sl * 6 + t] = 1;
                        }
                    }
                }
            }
        }
    }
}

// Unified Configurable Combat Reward System (Single Source of Truth for PPO, MCTS Distill, and Live MOD)
// Champion v9 defaults (empirically selected across 19 controlled 8M-step PPO ablations on 512-run 45-floor A1-A3):
//   - Direct incremental Markovian HP penalty (zero terminal refund -> clean Markovian V(s))
//   - Blended HP denominator 0.5*(start_hp + max_hp) + convex risk-aversion (quad=0.6)
//   - Strict HP-first hierarchy (hp=2.8 vs enemy_dmg=0.10, enemy_kill=0.15 -> 28x HP priority)
//   - Featherlight End-Turn-only anti-stall (turn=0.002, 0 on card plays) + gamma=0.999 / gae_lambda=0.97
struct RewardConfig {
    int32_t mode = 1;            // 0 = legacy Phi(done)=0 potential; 1 = direct incremental Markovian (zero terminal refund!)
    float win_reward = 2.0f;     // Terminal win bonus (+R_win)
    float loss_penalty = 2.0f;   // Terminal loss penalty (-R_loss, positive magnitude)
    float loss_dmg_coef = 0.25f; // Partial credit on loss for enemy HP depleted
    float hp_weight = 2.8f;      // Primary HP-saving weight (mode=1: step-level; mode=0: terminal)
    float hp_phi_weight = 0.0f;  // Mode=0: Phi HP-loss weight; Mode=1: optional extra terminal HP weight (0=pure Markovian)
    float hp_cap = 0.70f;        // Mode=0 only: clamp on terminal ratio_lost
    float hp_denom_mode = 0.5f;  // 0.0 = start_hp (min 20), 1.0 = max_hp (min 40), 0.5 = 0.5*(start+max)
    float hp_quad = 0.6f;        // Nonlinearity on positive HP loss: raw + hp_quad * raw^2 (convex blowout aversion!)
    float heal_weight = 0.7f;    // Reward multiplier for net HP healed ABOVE target_hp (Reaper/Feed/etc.)
    float enemy_dmg_w = 0.10f;   // Dense enemy damage % progress (strictly subordinate to hp_weight!)
    float enemy_kill_w = 0.15f;  // Dense multi-enemy kill bonus (dead_cnt / num_enemies, multi-enemy only)
    float turn_penalty = 0.002f; // Featherlight anti-stall penalty ONLY on End Turn (act==0) when fight continues
    float shaping_gamma = 0.999f;// Discount factor used in potential shaping
    float flee_penalty = 0.40f;  // Lock 2: terminal penalty if player fled combat
};

inline RewardConfig& global_reward_config() noexcept {
    static RewardConfig cfg{};
    return cfg;
}

inline float compute_hp_denom(const CombatState& s, float denom_mode) noexcept {
    float ds = static_cast<float>(std::max<int16_t>(20, s.start_hp));
    if (denom_mode <= 0.01f) return ds;
    float dm = static_cast<float>(std::max<int16_t>(40, s.player.max_hp));
    if (denom_mode >= 0.99f) return dm;
    return (1.0f - denom_mode) * ds + denom_mode * dm;
}

inline float compute_signed_hp_loss_ratio(const CombatState& s, float denom_mode = 0.0f) noexcept {
    int32_t target_hp = static_cast<int32_t>(s.start_hp);
    if (s.done && s.won) {
        int32_t heal_bonus = 0;
        if (s.player.has_relic(RelicId::BURNING_BLOOD)) heal_bonus += 6;
        if (s.player.relic_mask & RF_BLACK_BLOOD) heal_bonus += 12;
        if (heal_bonus > 0) {
            target_hp = std::min<int32_t>(static_cast<int32_t>(s.player.max_hp), target_hp + heal_bonus);
        }
    }
    int32_t net_lost = target_hp - static_cast<int32_t>(s.player.hp);
    float denom = compute_hp_denom(s, denom_mode);
    return std::clamp(static_cast<float>(net_lost) / denom, -0.5f, 1.5f);
}

inline float compute_net_hp_loss_ratio(const CombatState& s) noexcept {
    return std::max(0.0f, compute_signed_hp_loss_ratio(s, global_reward_config().hp_denom_mode));
}

inline float compute_hp_cost(const CombatState& s, const RewardConfig& cfg) noexcept {
    float r = compute_signed_hp_loss_ratio(s, cfg.hp_denom_mode);
    if (r >= 0.0f) {
        return cfg.hp_weight * (r + cfg.hp_quad * r * r);
    }
    return cfg.hp_weight * cfg.heal_weight * r;
}

inline float compute_enemy_dead_frac(const CombatState& s) noexcept {
    if (s.num_enemies <= 1) return 0.0f;
    int alive_cnt = 0;
    for (int i = 0; i < s.num_enemies; ++i) {
        if (s.enemies[i].alive) alive_cnt++;
    }
    return static_cast<float>(s.num_enemies - alive_cnt) / static_cast<float>(s.num_enemies);
}

inline float compute_enemy_progress(const CombatState& s, const RewardConfig& cfg) noexcept {
    float dmg = (s.done && s.won) ? 1.0f : compute_enemy_dmg_pct(s);
    float dead = (s.done && s.won) ? (s.num_enemies > 1 ? 1.0f : 0.0f) : compute_enemy_dead_frac(s);
    return cfg.enemy_dmg_w * dmg + cfg.enemy_kill_w * dead;
}

inline float compute_combat_phi(const CombatState& s) noexcept {
    const RewardConfig& cfg = global_reward_config();
    if (s.done) return 0.0f;
    float dead_frac = compute_enemy_dead_frac(s);
    float hp_r = std::max(0.0f, compute_signed_hp_loss_ratio(s, cfg.hp_denom_mode));
    return cfg.enemy_dmg_w * compute_enemy_dmg_pct(s) + cfg.enemy_kill_w * dead_frac - cfg.hp_phi_weight * hp_r;
}

// 6 Anti-Reward-Hacking Locks for Combat Potions (Terminal-Only Settlement):
//   Lock 1: Per-slot potion_costs clamped to [0.0, 1.5] in combat reward units (strictly < 4.0 death swing)
//   Lock 2: Belt Delta = min(0.0f, end_potion_value - start_potion_value) (zero positive arbitrage on EntropicBrew!)
//   Lock 3: Caller supplies explicit per-slot costs (0.0 on Act 3 Boss, DP-randomized in training)
//   Lock 4: 1.0x Belt Delta on Win, 0.05x tie-breaker on Death
//   Lock 5: ZERO intermediate step reward while !s.done (100% PPO + IS-MCTS Value consistency)
//   Lock 6: 0.0f exact identity when start_potion_value == 0 && end_potion_value == 0 && !s.fled
inline float compute_potion_terminal_adjustment(const CombatState& s, const RewardConfig& cfg) noexcept {
    const float end_pot = compute_belt_value(s);
    const float belt_delta = std::min(0.0f, end_pot - s.start_potion_value);
    float adj = 0.0f;
    if (belt_delta != 0.0f) {
        adj += s.won ? belt_delta : (0.05f * belt_delta);
    }
    if (s.fled) {
        adj -= cfg.flee_penalty;
    }
    return adj;
}

inline float compute_terminal_reward(const CombatState& s) noexcept {
    const RewardConfig& cfg = global_reward_config();
    if (!s.done) return 0.0f;
    const float pot_adj = compute_potion_terminal_adjustment(s, cfg);
    if (!s.won) {
        return -cfg.loss_penalty + cfg.loss_dmg_coef * compute_enemy_dmg_pct(s) + pot_adj;
    }
    if (cfg.mode == 0) {
        float ratio_lost = std::clamp(compute_net_hp_loss_ratio(s), 0.0f, 1.0f);
        return cfg.win_reward - cfg.hp_weight * std::min(ratio_lost, cfg.hp_cap) + pot_adj;
    }
    // Mode 1: HP cost already paid incrementally on exact step; optional extra terminal HP weight if hp_phi_weight > 0
    float extra_hp = (cfg.hp_phi_weight > 0.0f) ? (cfg.hp_phi_weight * std::clamp(compute_net_hp_loss_ratio(s), 0.0f, 1.0f)) : 0.0f;
    return cfg.win_reward - extra_hp + pot_adj;
}

struct RewardSnapshot {
    float phi = 0.0f;
    float hp_cost = 0.0f;
    float enemy_prog = 0.0f;
};

inline RewardSnapshot capture_reward_snapshot(const CombatState& s) noexcept {
    const RewardConfig& cfg = global_reward_config();
    RewardSnapshot snap{};
    if (cfg.mode == 0) {
        snap.phi = compute_combat_phi(s);
    } else {
        snap.hp_cost = compute_hp_cost(s, cfg);
        snap.enemy_prog = compute_enemy_progress(s, cfg);
    }
    return snap;
}

inline float compute_transition_reward(
    const RewardSnapshot& before,
    const CombatState& after,
    int32_t action,
    float gamma_override = -1.0f,
    bool use_shaping = true) noexcept
{
    const RewardConfig& cfg = global_reward_config();
    float g = (gamma_override > 0.0f) ? gamma_override : cfg.shaping_gamma;
    if (cfg.mode == 0) {
        float shaping = use_shaping ? (g * compute_combat_phi(after) - before.phi) : 0.0f;
        float turn_pen = (!after.done && action == 0) ? cfg.turn_penalty : 0.0f;
        return after.done ? (compute_terminal_reward(after) + shaping) : (shaping - turn_pen);
    }
    // Mode 1: Direct Incremental Markovian Reward (zero terminal refund -> clean Markovian V(s)!)
    float r = 0.0f;
    if (use_shaping) {
        float hp_after = compute_hp_cost(after, cfg);
        float ep_after = compute_enemy_progress(after, cfg);
        r += -(hp_after - before.hp_cost) + (ep_after - before.enemy_prog);
    }
    if (!after.done && action == 0 && cfg.turn_penalty > 0.0f) {
        r -= cfg.turn_penalty;
    }
    if (after.done) {
        r += compute_terminal_reward(after);
    }
    return r;
}

// Shared v2.2 / v2.3 observation encoders (Single Source of Truth for sim_core, VectorEnv, and IS-MCTS)
constexpr int MAX_PILE_OBS = 32;
constexpr int RELIC_OBS_DIM = 32;
constexpr int RELIC_OBS_DIM_V23 = 128;
constexpr int NUM_COMBAT_RELIC_FLAGS = 24;
constexpr int POTION_OBS_F = 4;

// Micro v2.3 Extra Legal Action Mask (Actions 100..111 = Potion slots 3..4 x Enemy 0..5 for POTION_BELT):
// Call immediately after encode_obs(..., mask_112, dedup_hand) when mask buffer has MAX_ACTIONS_V23 (112) bytes.
inline void encode_mask_v23_extra(
    const CombatState& s,
    uint8_t* mask_112,
    bool dedup_hand = true) noexcept
{
    std::memset(mask_112 + MAX_ACTIONS, 0, sizeof(uint8_t) * (MAX_ACTIONS_V23 - MAX_ACTIONS));
    if (s.done || s.choice.mode != CHOICE_NONE || !s.potions_enabled) return;
    const auto& p = s.player;
    const int n_slots = std::min<int>(MAX_POTIONS, p.potion_slots);
    for (int sl = 3; sl < n_slots; ++sl) {
        if (p.potions[sl] == PotionId::NONE) continue;
        if (dedup_hand) {
            bool dup = false;
            for (int sj = 0; sj < sl; ++sj) {
                if (p.potions[sj] == p.potions[sl] &&
                    std::fabs(p.potion_costs[sj] - p.potion_costs[sl]) <= 1e-4f) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
        }
        for (int t = 0; t < MAX_ENEMIES; ++t) {
            if (can_use_potion(s, sl, t)) {
                mask_112[MAX_ACTIONS + (sl - 3) * MAX_ENEMIES + t] = 1;
            }
        }
    }
}

// Micro v2.3 Equivariant Modal Choice Candidate & Mode Encoder (strictly No-S/L!):
//   choice_card_ids: int32[16]  (CardId of each candidate; hand choices at hand_slot 0..9; non-hand at k 0..15)
//   choice_card_upg: uint8[16]  (CF_UPGRADED flag for each candidate)
//   choice_mode_oh:  float[11]  (one-hot of ChoiceMode 0..10)
inline void encode_choice_obs_v23(
    const CombatState& s,
    int32_t* choice_card_ids,
    uint8_t* choice_card_upg,
    float* choice_mode_oh) noexcept
{
    std::memset(choice_card_ids, 0, sizeof(int32_t) * MAX_CHOICE_CANDS);
    std::memset(choice_card_upg, 0, sizeof(uint8_t) * MAX_CHOICE_CANDS);
    std::memset(choice_mode_oh,  0, sizeof(float)   * NUM_CHOICE_MODES);

    const uint8_t mode = (s.choice.mode < NUM_CHOICE_MODES) ? s.choice.mode : 0;
    choice_mode_oh[mode] = 1.0f;
    if (mode == CHOICE_NONE) return;

    const auto& p = s.player;
    if (mode == CHOICE_DISCOVER_CARD) {
        const uint8_t disc_upg = (s.choice.pending_exhaust & 1) ? 1 : 0; // bit0: Toolbox+Bellows / Abundance upgrades chosen card
        for (int k = 0; k < s.choice.num_candidates && k < 3; ++k) {
            choice_card_ids[k] = static_cast<int32_t>(s.choice.discover_ids[k]);
            choice_card_upg[k] = disc_upg;
        }
    } else if (mode == CHOICE_HEADBUTT_DISCARD || mode == CHOICE_LIQUID_MEMORIES) {
        for (int k = 0; k < s.choice.num_candidates && k < MAX_CHOICE_CANDS; ++k) {
            const uint8_t dslot = s.choice.candidates[k];
            if (dslot < p.discard.count) {
                const CardInstance& c = p.discard.cards[dslot];
                choice_card_ids[k] = static_cast<int32_t>(c.id);
                choice_card_upg[k] = (c.flags & CF_UPGRADED) ? 1 : 0;
            }
        }
    } else if (mode == CHOICE_DROPLET_PRECOG) {
        // Already canonically sorted by (id, upg, cost, misc, enchant) in use_potion -> strictly No-S/L invariant!
        for (int k = 0; k < s.choice.num_candidates && k < MAX_CHOICE_CANDS; ++k) {
            const uint8_t drslot = s.choice.candidates[k];
            if (drslot < p.draw.count) {
                const CardInstance& c = p.draw.cards[drslot];
                choice_card_ids[k] = static_cast<int32_t>(c.id);
                choice_card_upg[k] = (c.flags & CF_UPGRADED) ? 1 : 0;
            }
        }
    } else if (is_hand_choice_mode(mode)) {
        for (int k = 0; k < s.choice.num_candidates && k < MAX_CHOICE_CANDS; ++k) {
            const uint8_t hslot = s.choice.candidates[k];
            if (hslot < p.hand.count && hslot < MAX_HAND) {
                const CardInstance& c = p.hand.cards[hslot];
                choice_card_ids[hslot] = static_cast<int32_t>(c.id);
                choice_card_upg[hslot] = (c.flags & CF_UPGRADED) ? 1 : 0;
            }
        }
    }
}

// Micro v2.3 Potion Belt Encoder (strictly No-S/L, public belt state only):
//   potion_ids:   int32[MAX_POTIONS]
//   potion_feats: float[MAX_POTIONS * 4] -> [present, is_enemy_target, normalized_cost, is_usable]
inline void encode_potions_v23(
    const CombatState& s,
    int32_t* potion_ids,
    float* potion_feats) noexcept
{
    std::memset(potion_ids, 0, sizeof(int32_t) * MAX_POTIONS);
    std::memset(potion_feats, 0, sizeof(float) * MAX_POTIONS * POTION_OBS_F);
    const auto& p = s.player;
    const int n_slots = std::min<int>(p.potion_slots, MAX_POTIONS);
    bool any_enemy_targetable = false;
    for (int i = 0; i < s.num_enemies; ++i) {
        if (s.enemies[i].alive && !(s.enemies[i].flags & EF_REVIVING)) {
            any_enemy_targetable = true;
            break;
        }
    }
    for (int i = 0; i < n_slots; ++i) {
        const PotionId pid = p.potions[i];
        if (pid == PotionId::NONE) continue;
        const PotionMeta pm = get_potion_meta(pid);
        potion_ids[i] = static_cast<int32_t>(pid);
        float* f = potion_feats + i * POTION_OBS_F;
        f[0] = 1.0f;
        f[1] = (pm.target == TT_ANY_ENEMY) ? 1.0f : 0.0f;
        f[2] = std::clamp(p.potion_costs[i], 0.0f, MAX_POTION_COST) / MAX_POTION_COST;
        bool usable = pm.usable_in_combat && !s.done &&
                      (pm.target != TT_ANY_ENEMY || any_enemy_targetable);
        f[3] = usable ? 1.0f : 0.0f;
    }
}

// Strictly No-S/L Draw & Discard pile multiset encoder.
// Sorts each pile by canonical key ((card_id << 1) | upgraded) before writing,
// guaranteeing 100% bit-exact permutation invariance (ZERO draw-order leakage!).
inline void encode_sorted_pile_bag(
    const CardPile<MAX_PILE>& pile,
    int32_t max_pile,
    int32_t* out_ids,
    uint8_t* out_upg) noexcept
{
    uint32_t keys[MAX_PILE];
    int cnt = 0;
    const int pcnt = std::min<int>(pile.count, MAX_PILE);
    for (int i = 0; i < pcnt; ++i) {
        const CardInstance& c = pile.cards[i];
        int32_t cid = static_cast<int32_t>(c.id);
        if (cid <= 0) continue;
        uint32_t upg = (c.flags & CF_UPGRADED) ? 1u : 0u;
        keys[cnt++] = (static_cast<uint32_t>(cid) << 1) | upg;
    }
    if (cnt == 0) {
        std::memset(out_ids, 0, sizeof(int32_t) * max_pile);
        std::memset(out_upg, 0, sizeof(uint8_t) * max_pile);
        return;
    }
    if (cnt <= 32) {
        // Fast stack insertion sort for small piles (zero recursion, bit-exact with std::sort)
        for (int i = 1; i < cnt; ++i) {
            uint32_t key = keys[i];
            int j = i - 1;
            while (j >= 0 && keys[j] > key) {
                keys[j + 1] = keys[j];
                --j;
            }
            keys[j + 1] = key;
        }
    } else {
        std::sort(keys, keys + cnt);
    }

    int32_t written = 0;
    if (cnt <= max_pile) {
        for (int i = 0; i < cnt; ++i) {
            out_ids[i] = static_cast<int32_t>(keys[i] >> 1);
            out_upg[i] = static_cast<uint8_t>(keys[i] & 1u);
        }
        written = cnt;
    } else {
        // Deterministic stride subsample of sorted multiset preserves composition for >max_pile decks
        for (int i = 0; i < max_pile; ++i) {
            int idx = (i * cnt) / max_pile;
            out_ids[i] = static_cast<int32_t>(keys[idx] >> 1);
            out_upg[i] = static_cast<uint8_t>(keys[idx] & 1u);
        }
        written = max_pile;
    }
    if (written < max_pile) {
        std::memset(out_ids + written, 0, sizeof(int32_t) * (max_pile - written));
        std::memset(out_upg + written, 0, sizeof(uint8_t) * (max_pile - written));
    }
}

inline void encode_pile_obs(
    const CombatState& s,
    int32_t max_pile,
    int32_t* draw_ids, uint8_t* draw_upg,
    int32_t* disc_ids, uint8_t* disc_upg) noexcept
{
    if (max_pile <= 0) return;
    encode_sorted_pile_bag(s.player.draw, max_pile, draw_ids, draw_upg);
    encode_sorted_pile_bag(s.player.discard, max_pile, disc_ids, disc_upg);
}

inline void encode_relic_obs(const CombatState& s, float* out) noexcept {
    std::memset(out, 0, sizeof(float) * RELIC_OBS_DIM);
    const auto& p = s.player;
    const uint32_t rm = static_cast<uint32_t>(p.relic_mask & 0x00FFFFFFULL);
    if (rm == 0) return;

    for (int b = 0; b < NUM_COMBAT_RELIC_FLAGS; ++b) {
        out[b] = (rm & (1u << b)) ? 1.0f : 0.0f;
    }
    if (rm & RF_NUNCHAKU) {
        out[24] = static_cast<float>(p.nunchaku_ctr) / 10.0f;
        out[25] = (p.nunchaku_ctr == 9) ? 1.0f : 0.0f;
    }
    if (rm & RF_PEN_NIB) {
        out[26] = static_cast<float>(p.pen_nib_ctr) / 10.0f;
        out[27] = (p.pen_nib_ctr == 9) ? 1.0f : 0.0f;
    }
    if (rm & RF_HAPPY_FLOWER) {
        out[28] = static_cast<float>(p.happy_flower_ctr) / 3.0f;
    }
    if ((rm & RF_ART_OF_WAR) && p.attacks_played_turn == 0) {
        out[29] = 1.0f;
    }
    if ((rm & RF_POCKETWATCH) && p.cards_played_turn <= 3) {
        out[30] = 1.0f;
    }
    if (rm & (RF_ORNAMENTAL_FAN | RF_KUNAI | RF_SHURIKEN)) {
        out[31] = static_cast<float>(p.attacks_played_turn % 3) / 3.0f;
    } else if (rm & RF_LETTER_OPENER) {
        out[31] = static_cast<float>(p.skills_played_turn % 3) / 3.0f;
    }
}

// Micro v2.3 128-dim Relic + Ascension + Live Potion/Relic Power Encoder (strictly No-S/L):
//   out[0..31]   : BIT-IDENTICAL to v2.2 encode_relic_obs(s, out)
//   out[32..71]  : 40 floats for relic_mask bits 24..63
//   out[72..106] : 35 floats for relic_mask2 bits 0..34
//   out[107..110]: pendulum_ctr/3, tuning_fork_ctr/10, iron_club_ctr/4, kusarigama_ctr/3
//   out[111]     : ascension / 10.0f
//   out[112..127]: 16 live potion/relic power & status features (Buffer, Thorns, Regen, Duplication,
//                  Gigantification, Clarity, Radiance, RetainHand, Blur, Confused, Intangible,
//                  BlockNextTurn, SoldiersStew, Vigor, max enemy Demise, max enemy Shrink)
inline void encode_relics_obs_v23(const CombatState& s, float* out) noexcept {
    encode_relic_obs(s, out);
    const auto& p = s.player;
    const uint64_t m1 = p.relic_mask;
    for (int k = 0; k < 40; ++k) {
        out[32 + k] = ((m1 >> (24 + k)) & 1ULL) ? 1.0f : 0.0f;
    }
    const uint64_t m2 = p.relic_mask2;
    for (int k = 0; k < 35; ++k) {
        out[72 + k] = ((m2 >> k) & 1ULL) ? 1.0f : 0.0f;
    }
    out[107] = static_cast<float>(p.pendulum_ctr) / 3.0f;
    out[108] = static_cast<float>(p.tuning_fork_ctr) / 10.0f;
    out[109] = static_cast<float>(p.iron_club_ctr) / 4.0f;
    out[110] = static_cast<float>(p.kusarigama_ctr) / 3.0f;
    out[111] = static_cast<float>(s.ascension) / 10.0f;

    int16_t v_buf = 0, v_thr = 0, v_reg = 0, v_dup = 0, v_gig = 0, v_clr = 0, v_rad = 0;
    int16_t v_ret = 0, v_blr = 0, v_cnf = 0, v_int = 0, v_bnt = 0, v_vig = 0;
    for (int pi = 0; pi < p.powers.count; ++pi) {
        const PowerSlot& ps = p.powers.slots[pi];
        switch (ps.id) {
            case PowerId::BUFFER_POWER:          v_buf = ps.amount; break;
            case PowerId::THORNS_POWER:          v_thr = ps.amount; break;
            case PowerId::REGEN_POWER:           v_reg = ps.amount; break;
            case PowerId::DUPLICATION_POWER:     v_dup = ps.amount; break;
            case PowerId::GIGANTIFICATION_POWER: v_gig = ps.amount; break;
            case PowerId::CLARITY_POWER:         v_clr = ps.amount; break;
            case PowerId::RADIANCE_POWER:        v_rad = ps.amount; break;
            case PowerId::RETAIN_HAND_POWER:     v_ret = ps.amount; break;
            case PowerId::BLUR_POWER:            v_blr = ps.amount; break;
            case PowerId::CONFUSED_POWER:        v_cnf = ps.amount; break;
            case PowerId::INTANGIBLE_POWER:      v_int = ps.amount; break;
            case PowerId::BLOCK_NEXT_TURN_POWER: v_bnt = ps.amount; break;
            case PowerId::VIGOR_POWER:           v_vig = ps.amount; break;
            default: break;
        }
    }
    out[112] = static_cast<float>(v_buf) / 3.0f;
    out[113] = static_cast<float>(v_thr) / 10.0f;
    out[114] = static_cast<float>(v_reg) / 10.0f;
    out[115] = static_cast<float>(v_dup) / 3.0f;
    out[116] = static_cast<float>(v_gig) / 3.0f;
    out[117] = static_cast<float>(v_clr) / 3.0f;
    out[118] = static_cast<float>(v_rad) / 3.0f;
    out[119] = static_cast<float>(v_ret) / 3.0f;
    out[120] = static_cast<float>(v_blr) / 3.0f;
    out[121] = (v_cnf > 0) ? 1.0f : 0.0f;
    out[122] = static_cast<float>(v_int) / 3.0f;
    out[123] = static_cast<float>(v_bnt) / 20.0f;
    out[124] = static_cast<float>(p.soldiers_stew_stacks) / 3.0f;
    out[125] = static_cast<float>(v_vig) / 10.0f;
    int16_t max_demise = 0;
    int16_t max_shrink = 0;
    for (int i = 0; i < s.num_enemies && i < MAX_ENEMIES; ++i) {
        if (!s.enemies[i].alive) continue;
        max_demise = std::max<int16_t>(max_demise, s.enemies[i].powers.get(PowerId::DEMISE_POWER));
        max_shrink = std::max<int16_t>(max_shrink, s.enemies[i].powers.get(PowerId::SHRINK_POWER));
    }
    out[126] = static_cast<float>(max_demise) / 20.0f;
    out[127] = static_cast<float>(max_shrink) / 5.0f;
}

// Deterministically apply an explicit CombatRelicFlags bitmask to a freshly initialized CombatState
inline void apply_combat_relic_mask(CombatState& s, uint32_t mask, uint64_t sd) noexcept {
    if (mask == 0) return;
    Rng r;
    r.seed(sd ^ 0xA24BAED4963EE407ULL);
    auto& p = s.player;
    p.relic_mask = mask;
    if (mask & RF_NUNCHAKU) {
        p.nunchaku_ctr = static_cast<uint8_t>(r.next_int(10)); // 0..9
    }
    if (mask & RF_PEN_NIB) {
        p.pen_nib_ctr = static_cast<uint8_t>(r.next_int(10)); // 0..9
    }
    if (mask & RF_HAPPY_FLOWER) {
        p.happy_flower_ctr = static_cast<uint8_t>(r.next_int(3)); // 0..2
        if (p.happy_flower_ctr == 0) {
            p.energy = static_cast<int8_t>(std::min<int32_t>(99, static_cast<int32_t>(p.energy) + 1));
        }
    }
    if (mask & RF_BLACK_BLOOD) {
        // Black Blood replaces starter Burning Blood so heal is +12, not +18
        if (p.relic_count == 1 && p.relics[0] == RelicId::BURNING_BLOOD) {
            p.relic_count = 0;
            p.relics[0] = RelicId::NONE;
        }
    }
}

// Act-realistic combat relic injection (shared Single Source of Truth for VectorEnv & BatchedMctsEval)
inline void maybe_inject_combat_relics(CombatState& s, float relic_prob, uint64_t sd) noexcept {
    if (relic_prob <= 0.0f) return;
    Rng r;
    r.seed(sd ^ 0x517CC1B727220A95ULL);
    // Act-realistic relic scaling: preserves clean no-relic Act 1 distribution (~87.5% no-relic at prob=0.50)
    // while giving rich Act 2 (50%, 1-2 relics) and Act 3 (70%, 1-3 relics) combat relic exposure (~44% overall).
    float eff_prob = relic_prob;
    int max_k = 3;
    if (s.act_num == 1) {
        eff_prob = relic_prob * 0.25f;
        max_k = 1;
    } else if (s.act_num == 2) {
        eff_prob = relic_prob;
        max_k = 2;
    } else if (s.act_num >= 3) {
        eff_prob = std::min(0.85f, relic_prob * 1.40f);
        max_k = 3;
    }
    int thresh = static_cast<int>(eff_prob * 10000.0f + 0.5f);
    if (r.next_int(10000) >= thresh) return;

    int k = 1 + r.next_int(max_k); // Act 1: 1, Act 2: 1..2, Act 3: 1..3 combat relics
    uint32_t mask = 0;
    for (int j = 0; j < k; ++j) {
        int bit = r.next_int(NUM_COMBAT_RELIC_FLAGS);
        for (int t = 0; t < NUM_COMBAT_RELIC_FLAGS; ++t) {
            int cand = (bit + t) % NUM_COMBAT_RELIC_FLAGS;
            if ((mask & (1u << cand)) == 0) {
                mask |= (1u << cand);
                break;
            }
        }
    }
    auto& p = s.player;
    p.relic_mask = mask;
    if (mask & RF_NUNCHAKU) {
        p.nunchaku_ctr = static_cast<uint8_t>(r.next_int(10)); // 0..9
    }
    if (mask & RF_PEN_NIB) {
        p.pen_nib_ctr = static_cast<uint8_t>(r.next_int(10)); // 0..9
    }
    if (mask & RF_HAPPY_FLOWER) {
        p.happy_flower_ctr = static_cast<uint8_t>(r.next_int(3)); // 0..2
        if (p.happy_flower_ctr == 0) {
            p.energy = static_cast<int8_t>(std::min<int32_t>(99, static_cast<int32_t>(p.energy) + 1));
        }
    }
    if (mask & RF_BLACK_BLOOD) {
        // Black Blood replaces starter Burning Blood so heal is +12, not +18
        if (p.relic_count == 1 && p.relics[0] == RelicId::BURNING_BLOOD) {
            p.relic_count = 0;
            p.relics[0] = RelicId::NONE;
        }
    }
}

} // namespace sts2
