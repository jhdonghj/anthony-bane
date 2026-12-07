#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include "sts2/obs/schema.hpp"

namespace sts2 {

inline MonsterId primary_monster_of_enc(int enc_idx, int& out_n_en, int& out_tot_hp) noexcept {
    out_n_en = 0;
    out_tot_hp = 0;
    if (enc_idx < 0 || enc_idx >= kNumExactEncounters) return MonsterId::NONE;
    const ExactEncounterDef& ed = kExactEncounters[enc_idx];
    out_n_en = ed.num_enemies;
    if (ed.num_enemies == 0) return MonsterId::NONE;
    out_tot_hp = ed.num_enemies * 60;
    return static_cast<MonsterId>(ed.monster_ids[ed.num_enemies - 1]);
}

// Read-only extraction of privileged state z_t from RunState (NEVER mutates r!)
inline void encode_privileged_state(
    const RunState& r,
    float* priv_globals,       // float[PRIV_GLOBAL_F]
    int32_t* priv_tok_types,   // int32[PRIV_MAX_TOKENS]
    int32_t* priv_tok_eids,    // int32[PRIV_MAX_TOKENS]
    float* priv_tok_feats      // float[PRIV_MAX_TOKENS * PRIV_TOK_F]
) noexcept {
    std::memset(priv_globals,   0, sizeof(float)   * PRIV_GLOBAL_F);
    std::memset(priv_tok_types, 0, sizeof(int32_t) * PRIV_MAX_TOKENS);
    std::memset(priv_tok_eids,  0, sizeof(int32_t) * PRIV_MAX_TOKENS);
    std::memset(priv_tok_feats, 0, sizeof(float)   * PRIV_MAX_TOKENS * PRIV_TOK_F);

    const bool in_combat = (r.phase == PHASE_COMBAT && !r.done);
    priv_globals[0] = in_combat ? 1.0f : 0.0f;

    // 1. Combat privileged info: EXACT next 10 cards to be drawn (across deterministic reshuffle!)
    if (in_combat) {
        CombatState s_copy = r.combat;
        const int draw_before_shuf = s_copy.player.draw.count;
        priv_globals[1] = static_cast<float>(draw_before_shuf) / 20.0f;

        int top5_atk = 0, top5_skl = 0, top5_pwr = 0, top5_bad = 0;
        int top5_dmg = 0, top5_blk = 0, top5_cost = 0, top5_draw = 0;
        int top10_pwr = 0, top10_blk = 0, top10_bad = 0;

        int filled = 0;
        bool crossed_shuffle = false;
        while (filled < 10) {
            if (s_copy.player.draw.count == 0) {
                if (s_copy.player.discard.count == 0) break;
                shuffle_discard_into_draw(s_copy);
                crossed_shuffle = true;
                if (s_copy.player.draw.count == 0) break;
            }
            CardInstance c = s_copy.player.draw.pop_front();
            const CardMeta cm = get_card_meta(c.id);
            const CardType ct = get_effective_card_type(c, cm);
            const bool upg = (c.flags & CF_UPGRADED) != 0;
            int8_t cost = get_card_cost_in_combat(s_copy, c, /*apply_hand_overrides=*/false);
            int32_t dmg = (c.id == CardId::MAD_SCIENCE && (c.misc & 0x4000))
                ? ((ct == CT_ATTACK) ? (c.misc & 0xFF) : 0)
                : (upg ? cm.upg_dmg : cm.base_dmg);
            if (c.id == CardId::SOVEREIGN_BLADE || c.id == CardId::KINGLY_PUNCH || c.id == CardId::CLAW) {
                dmg += std::max<int32_t>(0, c.misc);
            }
            const int32_t blk = (c.id == CardId::MAD_SCIENCE && (c.misc & 0x4000))
                ? ((ct == CT_SKILL) ? (c.misc & 0xFF) : 0)
                : ((upg ? cm.upg_blk : cm.base_blk) + ((c.id == CardId::GENETIC_ALGORITHM) ? std::max<int32_t>(0, c.misc) : 0));
            const bool is_bad = (ct == CT_STATUS || ct == CT_CURSE);

            priv_tok_types[filled] = PTOK_DRAW_NEXT;
            priv_tok_eids[filled]  = ent_card(c.id);
            float* tf = priv_tok_feats + filled * PRIV_TOK_F;
            tf[0]  = static_cast<float>(filled) / 10.0f;     // Exact draw order position
            tf[1]  = (filled < 5) ? 1.0f : 0.0f;             // In immediate next hand (top 5)
            tf[2]  = crossed_shuffle ? 1.0f : 0.0f;          // After upcoming reshuffle
            tf[3]  = static_cast<float>(std::max<int>(0, cost)) / 4.0f;
            tf[4]  = upg ? 1.0f : 0.0f;
            tf[5]  = (ct == CT_ATTACK) ? 1.0f : 0.0f;
            tf[6]  = (ct == CT_SKILL) ? 1.0f : 0.0f;
            tf[7]  = (ct == CT_POWER) ? 1.0f : 0.0f;
            tf[8]  = is_bad ? 1.0f : 0.0f;
            tf[9]  = static_cast<float>(dmg) / 25.0f;
            tf[10] = static_cast<float>(blk) / 25.0f;
            tf[11] = (c.enchant_id != 0) ? 1.0f : 0.0f;

            if (filled < 5) {
                if (ct == CT_ATTACK) top5_atk++;
                else if (ct == CT_SKILL) top5_skl++;
                else if (ct == CT_POWER) top5_pwr++;
                else top5_bad++;
                top5_dmg += dmg;
                top5_blk += blk;
                top5_cost += std::max<int>(0, cost);
                if (c.id == CardId::BATTLE_TRANCE || c.id == CardId::OFFERING ||
                    c.id == CardId::POMMEL_STRIKE || c.id == CardId::SHRUG_IT_OFF ||
                    c.id == CardId::BURNING_PACT || c.id == CardId::DARK_EMBRACE ||
                    c.id == CardId::ACROBATICS || c.id == CardId::BACKFLIP ||
                    c.id == CardId::ADRENALINE || c.id == CardId::EXPERTISE ||
                    c.id == CardId::PREPARED || c.id == CardId::ESCAPE_PLAN ||
                    c.id == CardId::DAGGER_THROW || c.id == CardId::PREDATOR ||
                    c.id == CardId::REFLEX || c.id == CardId::CALCULATED_GAMBLE ||
                    c.id == CardId::KI_CHANT || c.id == CardId::WAH_CHO_KI ||
                    c.id == CardId::RUMMAGE || c.id == CardId::ENCORE ||
                    c.id == CardId::WREST || c.id == CardId::KI_HOP ||
                    c.id == CardId::DEEP_STRETCH || c.id == CardId::TRICK_SHOT ||
                    c.id == CardId::JOY || c.id == CardId::WHEEL_OF_FORTUNE ||
                    c.id == CardId::THE_HIGH_PRIESTESS || c.id == CardId::THE_HERMIT ||
                    c.id == CardId::THE_SUN || c.id == CardId::STEADY_CADENCE ||
                    c.id == CardId::SOUL || c.id == CardId::PARSE ||
                    c.id == CardId::SCOURGE || c.id == CardId::FETCH ||
                    c.id == CardId::NEUROSURGE ||
                    c.id == CardId::BIG_BANG || c.id == CardId::DECISIONS_DECISIONS ||
                    c.id == CardId::GLIMMER || c.id == CardId::GLOW ||
                    c.id == CardId::PHOTON_CUT || c.id == CardId::PROPHESIZE ||
                    c.id == CardId::MINION_STRIKE || c.id == CardId::SPOILS_OF_BATTLE ||
                    c.id == CardId::COMPILE_DRIVER || c.id == CardId::COOLHEADED ||
                    c.id == CardId::FTL || c.id == CardId::MODDED ||
                    c.id == CardId::OVERCLOCK || c.id == CardId::REBOOT ||
                    c.id == CardId::SCRAPE || c.id == CardId::SKIM ||
                    c.id == CardId::SWEEPING_BEAM || c.id == CardId::ROCKET_PUNCH) {
                    top5_draw++;
                }
            }
            if (ct == CT_POWER) top10_pwr++;
            top10_blk += blk;
            if (is_bad) top10_bad++;
            filled++;
        }

        priv_globals[2]  = static_cast<float>(top5_atk) / 5.0f;
        priv_globals[3]  = static_cast<float>(top5_skl) / 5.0f;
        priv_globals[4]  = static_cast<float>(top5_pwr) / 5.0f;
        priv_globals[5]  = static_cast<float>(top5_bad) / 5.0f;
        priv_globals[6]  = static_cast<float>(top5_dmg) / 60.0f;
        priv_globals[7]  = static_cast<float>(top5_blk) / 60.0f;
        priv_globals[8]  = static_cast<float>(top5_cost) / 10.0f;
        priv_globals[9]  = static_cast<float>(top5_draw) / 3.0f;
        priv_globals[10] = static_cast<float>(top10_pwr) / 5.0f;
        priv_globals[11] = static_cast<float>(top10_blk) / 100.0f;
        priv_globals[12] = static_cast<float>(top10_bad) / 5.0f;

        // Hidden enemy internal AI phase (move_state & counter) for up to 4 alive enemies
        int alive_e = 0;
        for (int ei = 0; ei < r.combat.num_enemies && ei < MAX_ENEMIES && alive_e < 4; ++ei) {
            const EnemyState& e = r.combat.enemies[ei];
            if (!e.alive) continue;
            priv_globals[13 + alive_e * 2]     = static_cast<float>(e.move_state) / 6.0f;
            priv_globals[13 + alive_e * 2 + 1] = static_cast<float>(e.counter) / 10.0f;
            alive_e++;
        }
    }

    // 2. Macro / Run-level privileged info via single reused stack copy (ZERO mutation of r!)
    RunState r_tmp = r;
    int next_mon_enc = pick_act_encounter(r_tmp, 0);
    int n_mon = 0, hp_mon = 0;
    MonsterId mon_mid = primary_monster_of_enc(next_mon_enc, n_mon, hp_mon);
    priv_tok_types[10] = PTOK_NEXT_MON;
    priv_tok_eids[10]  = ent_monster(mon_mid);
    priv_tok_feats[10 * PRIV_TOK_F + 0] = static_cast<float>(n_mon) / 5.0f;
    priv_tok_feats[10 * PRIV_TOK_F + 1] = static_cast<float>(hp_mon) / 250.0f;
    priv_globals[21] = static_cast<float>(n_mon) / 5.0f;
    priv_globals[22] = static_cast<float>(hp_mon) / 250.0f;

    r_tmp = r;
    int next_eli_enc = pick_act_encounter(r_tmp, 1);
    int n_eli = 0, hp_eli = 0;
    MonsterId eli_mid = primary_monster_of_enc(next_eli_enc, n_eli, hp_eli);
    priv_tok_types[11] = PTOK_NEXT_ELITE;
    priv_tok_eids[11]  = ent_monster(eli_mid);
    priv_tok_feats[11 * PRIV_TOK_F + 0] = static_cast<float>(n_eli) / 5.0f;
    priv_tok_feats[11 * PRIV_TOK_F + 1] = static_cast<float>(hp_eli) / 350.0f;
    priv_globals[23] = static_cast<float>(n_eli) / 5.0f;
    priv_globals[24] = static_cast<float>(hp_eli) / 350.0f;

    MonsterId b1 = get_act_boss_monster_id(r.biome, r.act_boss_idx[0]);
    MonsterId b2 = (r.act == 3 && r.map.has_second_boss)
        ? get_act_boss_monster_id(r.biome, r.act_boss_idx[1])
        : MonsterId::NONE;
    priv_tok_types[12] = PTOK_BOSS1;
    priv_tok_eids[12]  = ent_monster(b1);
    if (b2 != MonsterId::NONE) {
        priv_tok_types[13] = PTOK_BOSS2;
        priv_tok_eids[13]  = ent_monster(b2);
    }

    r_tmp = r;
    for (int k = 0; k < 2; ++k) {
        uint16_t cat_idx = roll_relic_from_bag(r_tmp, r_tmp.reward_rng, 0, false);
        if (is_valid_relic_cat(cat_idx)) {
            priv_tok_types[14 + k] = PTOK_NEXT_RELIC;
            priv_tok_eids[14 + k]  = ent_relic(get_catalog_relic_id(cat_idx));
            priv_tok_feats[(14 + k) * PRIV_TOK_F + 0] = static_cast<float>(k);
            priv_tok_feats[(14 + k) * PRIV_TOK_F + 1] = static_cast<float>(get_catalog_relic_rarity(cat_idx)) / 7.0f;
            run_mark_catalog_relic(r_tmp, cat_idx);
        }
    }

    Rng ev_rng = r.event_rng;
    const bool allow_mon = !(r.macro_relic_mask & MRF_JUZU_BRACELET);
    const float u_unk = ev_rng.next_float();
    float cum = 0.0f;
    uint8_t next_unk = MPT_UNKNOWN;
    if (allow_mon && r.unk_monster_odds >= 0.0f) {
        cum += r.unk_monster_odds;
        if (u_unk <= cum) next_unk = MPT_MONSTER;
    }
    if (next_unk == MPT_UNKNOWN && r.unk_treasure_odds >= 0.0f) {
        cum += r.unk_treasure_odds;
        if (u_unk <= cum) next_unk = MPT_TREASURE;
    }
    if (next_unk == MPT_UNKNOWN && r.unk_shop_odds >= 0.0f) {
        cum += r.unk_shop_odds;
        if (u_unk <= cum) next_unk = MPT_SHOP;
    }
    priv_globals[25] = (next_unk == MPT_MONSTER)  ? 1.0f : 0.0f;
    priv_globals[26] = (next_unk == MPT_TREASURE) ? 1.0f : 0.0f;
    priv_globals[27] = (next_unk == MPT_SHOP)     ? 1.0f : 0.0f;

    r_tmp = r;
    int n_rare = 0, n_unc = 0;
    for (int k = 0; k < 3; ++k) {
        uint8_t rar = roll_card_rarity(r_tmp, 0, r_tmp.reward_rng);
        if (rar == 4) n_rare++;
        else if (rar == 3) n_unc++;
    }
    priv_globals[28] = static_cast<float>(n_rare) / 3.0f;
    priv_globals[29] = static_cast<float>(n_unc) / 3.0f;
    priv_globals[30] = static_cast<float>(r.act) / 3.0f;
    priv_globals[31] = static_cast<float>(r.boss_stage);
}

} // namespace sts2
