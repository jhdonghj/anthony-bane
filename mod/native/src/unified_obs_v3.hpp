#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "unified_obs_v2.hpp"

namespace sts2 {

// ============================================================================
// E2E v3: Native T=48 Avg-Pooled Entity Transformer + Full 304 Power-Entity
// Attachment + 1-Bit Privileged Critic State (Strict No-S/L Separation)
// ============================================================================
// Native Transformer Sequence Layout (T = 48 = 3 * 16, Tensor-Core optimal!):
//   [0, 1]     : 2 Global summary tokens (0=Player/Self + Player Powers, 1=Context)
//   [2..6]     : 5 Mean-Pooled Bag Slots (2=Draw, 3=Discard, 4=Exhaust, 5=FullDeck, 6=Relics)
//   [7..47]    : 41 Active Entity tokens (Enemies + Enemy Powers, Hand, Potions, Offers, Map, Boss Preview)
// Candidate pointer indices `cand_src_tok` / `cand_dst_tok` are emitted DIRECTLY in [0..47]!

constexpr int E2E_V3_GLOBAL_F          = E2E_V2_GLOBAL_F + 32;    // 160 (v3.1: +32 Round-5..8 counters & Crab facing!)
constexpr int E2E_V3_GLOBAL_TOKENS     = 2;
constexpr int E2E_V3_POOLED_SLOTS      = 5;
constexpr int E2E_V3_MAX_ACTIVE        = 41;
constexpr int E2E_V3_SEQ_LEN           = E2E_V3_GLOBAL_TOKENS + E2E_V3_POOLED_SLOTS + E2E_V3_MAX_ACTIVE; // 48
constexpr int E2E_V3_TOKEN_F           = E2E_V2_TOKEN_F;          // 24
constexpr int E2E_V3_RELIC_BITS        = E2E_V2_RELIC_BITS + 16;  // 208 (192 base + 16 EventRelicFlags!)
constexpr int E2E_V3_MAX_DECK_BAG      = 48;                      // Distinct (CardId, upg, ench) bags (zero truncation!)
constexpr int E2E_V3_MAX_RELIC_BAG     = 40;                      // All held relics canonically sorted
constexpr int E2E_V3_MAX_POWERS        = MAX_POWERS;              // 20 (zero power truncation!)
constexpr int E2E_V3_MAX_ENEMIES       = MAX_ENEMIES;             // 6
constexpr int E2E_V3_POWER_VOCAB       = 320;                     // NUM_POWERS=304 (padded to multiple of 16)
constexpr int E2E_V3_MAX_CANDS         = E2E_V2_MAX_CANDS;        // 64
constexpr int E2E_V3_CAND_F            = E2E_V2_CAND_F;           // 16
constexpr int E2E_V3_ENTITY_VOCAB      = E2E_V2_ENTITY_VOCAB;     // 1408 (incl. 128 Event/Ancient context IDs!)
constexpr int E2E_V3_TOKEN_TYPE_VOCAB  = E2E_V2_TOKEN_TYPE_VOCAB; // 16
constexpr int E2E_V3_CAND_SEM_VOCAB    = E2E_V2_CAND_SEM_VOCAB;   // 36 (incl. Rest Kindle/Clone/Hatch!)

// Training-only Privileged Critic State (NEVER passed to Policy or Eval/MCTS!)
constexpr int E2E_V3_PRIV_GLOBAL_F     = 32;
constexpr int E2E_V3_PRIV_MAX_TOKENS   = 16;
constexpr int E2E_V3_PRIV_TOK_F        = 12;
constexpr int E2E_V3_PRIV_TYPE_VOCAB   = 8;

enum E2Ev3PrivTokType : int32_t {
    V3_PTOK_PAD        = 0,
    V3_PTOK_DRAW_NEXT  = 1, // Exact upcoming draw cards (0..9, across reshuffle!)
    V3_PTOK_NEXT_MON   = 2, // Exact next Monster encounter primary enemy
    V3_PTOK_NEXT_ELITE = 3, // Exact next Elite encounter primary enemy
    V3_PTOK_BOSS1      = 4, // Current Act Boss 1
    V3_PTOK_BOSS2      = 5, // Act 3 DoubleBoss 2nd boss
    V3_PTOK_NEXT_RELIC = 6, // Exact next 2 relics from reward bag
};

inline MonsterId v3_primary_monster_of_enc(int enc_idx, int& out_n_en, int& out_tot_hp) noexcept {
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
inline void encode_privileged_state_v3(
    const RunState& r,
    float* priv_globals,       // float[E2E_V3_PRIV_GLOBAL_F]
    int32_t* priv_tok_types,   // int32[E2E_V3_PRIV_MAX_TOKENS]
    int32_t* priv_tok_eids,    // int32[E2E_V3_PRIV_MAX_TOKENS]
    float* priv_tok_feats      // float[E2E_V3_PRIV_MAX_TOKENS * E2E_V3_PRIV_TOK_F]
) noexcept {
    std::memset(priv_globals,   0, sizeof(float)   * E2E_V3_PRIV_GLOBAL_F);
    std::memset(priv_tok_types, 0, sizeof(int32_t) * E2E_V3_PRIV_MAX_TOKENS);
    std::memset(priv_tok_eids,  0, sizeof(int32_t) * E2E_V3_PRIV_MAX_TOKENS);
    std::memset(priv_tok_feats, 0, sizeof(float)   * E2E_V3_PRIV_MAX_TOKENS * E2E_V3_PRIV_TOK_F);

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
            int8_t cost = cm.cost;
            if (upg && (cm.meta_flags & CMF_UPG_COST1)) cost = std::max<int8_t>(0, static_cast<int8_t>(cost - 1));
            if (c.cost_override >= 0) cost = c.cost_override;
            const int32_t dmg = (c.id == CardId::MAD_SCIENCE && (c.misc & 0x4000))
                ? ((ct == CT_ATTACK) ? (c.misc & 0xFF) : 0)
                : (upg ? cm.upg_dmg : cm.base_dmg);
            const int32_t blk = (c.id == CardId::MAD_SCIENCE && (c.misc & 0x4000))
                ? ((ct == CT_SKILL) ? (c.misc & 0xFF) : 0)
                : (upg ? cm.upg_blk : cm.base_blk);
            const bool is_bad = (ct == CT_STATUS || ct == CT_CURSE);

            priv_tok_types[filled] = V3_PTOK_DRAW_NEXT;
            priv_tok_eids[filled]  = v2_ent_card(c.id);
            float* tf = priv_tok_feats + filled * E2E_V3_PRIV_TOK_F;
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
                    c.id == CardId::BURNING_PACT || c.id == CardId::DARK_EMBRACE) {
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
    MonsterId mon_mid = v3_primary_monster_of_enc(next_mon_enc, n_mon, hp_mon);
    priv_tok_types[10] = V3_PTOK_NEXT_MON;
    priv_tok_eids[10]  = v2_ent_monster(mon_mid);
    priv_tok_feats[10 * E2E_V3_PRIV_TOK_F + 0] = static_cast<float>(n_mon) / 5.0f;
    priv_tok_feats[10 * E2E_V3_PRIV_TOK_F + 1] = static_cast<float>(hp_mon) / 250.0f;
    priv_globals[21] = static_cast<float>(n_mon) / 5.0f;
    priv_globals[22] = static_cast<float>(hp_mon) / 250.0f;

    r_tmp = r;
    int next_eli_enc = pick_act_encounter(r_tmp, 1);
    int n_eli = 0, hp_eli = 0;
    MonsterId eli_mid = v3_primary_monster_of_enc(next_eli_enc, n_eli, hp_eli);
    priv_tok_types[11] = V3_PTOK_NEXT_ELITE;
    priv_tok_eids[11]  = v2_ent_monster(eli_mid);
    priv_tok_feats[11 * E2E_V3_PRIV_TOK_F + 0] = static_cast<float>(n_eli) / 5.0f;
    priv_tok_feats[11 * E2E_V3_PRIV_TOK_F + 1] = static_cast<float>(hp_eli) / 350.0f;
    priv_globals[23] = static_cast<float>(n_eli) / 5.0f;
    priv_globals[24] = static_cast<float>(hp_eli) / 350.0f;

    MonsterId b1 = get_act_boss_monster_id(r.biome, r.act_boss_idx[0]);
    MonsterId b2 = (r.act == 3 && r.map.has_second_boss)
        ? get_act_boss_monster_id(r.biome, r.act_boss_idx[1])
        : MonsterId::NONE;
    priv_tok_types[12] = V3_PTOK_BOSS1;
    priv_tok_eids[12]  = v2_ent_monster(b1);
    if (b2 != MonsterId::NONE) {
        priv_tok_types[13] = V3_PTOK_BOSS2;
        priv_tok_eids[13]  = v2_ent_monster(b2);
    }

    r_tmp = r;
    for (int k = 0; k < 2; ++k) {
        uint16_t cat_idx = roll_relic_from_bag(r_tmp, r_tmp.reward_rng, 0, false);
        if (cat_idx < kNumRelicCatalog) {
            priv_tok_types[14 + k] = V3_PTOK_NEXT_RELIC;
            priv_tok_eids[14 + k]  = v2_ent_relic(kRelicCatalog[cat_idx].id);
            priv_tok_feats[(14 + k) * E2E_V3_PRIV_TOK_F + 0] = static_cast<float>(k);
            priv_tok_feats[(14 + k) * E2E_V3_PRIV_TOK_F + 1] = static_cast<float>(kRelicCatalog[cat_idx].rarity) / 7.0f;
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

// ============================================================================
// E2E v3 Native T=48 Observation + Full 304 Power Attachment + Optional Priv
// ============================================================================
inline void encode_e2e_v3_obs(
    const RunState& r,
    float* globals,             // float[128]
    float* relic_bits,          // float[192]
    int32_t* act_types,         // int32[41]
    int32_t* act_eids,          // int32[41]
    float* act_feats,           // float[41 * 24]
    int32_t* deck_eids,         // int32[48]
    uint8_t* deck_counts,       // uint8[48 * 3]  ([draw/master, discard, exhaust])
    uint8_t* deck_meta,         // uint8[48 * 2]  ([upgraded, enchant_id])
    int32_t* relic_eids,        // int32[40]
    int16_t* p_pwr_ids,         // int16[20]
    int16_t* p_pwr_amts,        // int16[20]
    uint8_t* e_pwr_tok,         // uint8[6]       (active slot 0..40 of alive enemy m, 255=empty)
    int16_t* e_pwr_ids,         // int16[6 * 20]
    int16_t* e_pwr_amts,        // int16[6 * 20]
    uint8_t* cand_mask,         // uint8[64]
    int16_t* cand_src_tok,      // int16[64]      (DIRECTLY in [0..47] Transformer seq space!)
    int16_t* cand_dst_tok,      // int16[64]      (DIRECTLY in [0..47] Transformer seq space!)
    int16_t* cand_sem_type,     // int16[64]
    float* cand_feats,          // float[64 * 16]
    int32_t* cand_env_act_id,   // int32[64]
    uint8_t* is_macro_out,      // uint8[1]
    // Optional privileged state pointers (pass nullptr during Eval/MCTS for strict No-S/L!)
    float* priv_globals,        // float[32] or nullptr
    int32_t* priv_tok_types,    // int32[16] or nullptr
    int32_t* priv_tok_eids,     // int32[16] or nullptr
    float* priv_tok_feats       // float[16 * 12] or nullptr
) noexcept {
    // 1. Run exact battle-tested v2 encoder into compact stack buffers
    int32_t v2_types[E2E_V2_MAX_TOKENS];
    int32_t v2_eids[E2E_V2_MAX_TOKENS];
    float   v2_feats[E2E_V2_MAX_TOKENS * E2E_V2_TOKEN_F];
    int16_t v2_src[E2E_V2_MAX_CANDS];
    int16_t v2_dst[E2E_V2_MAX_CANDS];

    encode_e2e_v2_obs(
        r, globals, v2_types, v2_eids, v2_feats, relic_bits,
        cand_mask, v2_src, v2_dst, cand_sem_type, cand_feats,
        cand_env_act_id, is_macro_out
    );

    // 1b. E2E v3.1 extended globals[128..159] (32 slots) + EventRelicFlags relic_bits[192..207] (16 bits)
    std::memset(globals + E2E_V2_GLOBAL_F, 0, sizeof(float) * (E2E_V3_GLOBAL_F - E2E_V2_GLOBAL_F));
    std::memset(relic_bits + E2E_V2_RELIC_BITS, 0, sizeof(float) * (E2E_V3_RELIC_BITS - E2E_V2_RELIC_BITS));
    {
        const uint16_t erf = run_compute_event_relic_mask(r);
        if (erf) {
            uint16_t m = erf;
            while (m) {
                int b = __builtin_ctz(static_cast<unsigned>(m));
                m = static_cast<uint16_t>(m & (m - 1));
                relic_bits[E2E_V2_RELIC_BITS + b] = 1.0f;
            }
        }
        const bool in_c = (r.phase == PHASE_COMBAT && !r.done);
        const auto& cp = r.combat.player;
        bool has_foul = false;
        const int n_ps = std::min<int>(r.potion_slots, MAX_POTIONS);
        for (int i = 0; i < n_ps; ++i) {
            PotionId pid = in_c ? cp.potions[i] : r.potions[i];
            if (pid == PotionId::FOUL_POTION) { has_foul = true; break; }
        }
        if (in_c) {
            if (cp.powers.get(PowerId::SURROUNDED_POWER) > 0) {
                globals[128] = (cp.facing_enemy == 0) ? 1.0f : -1.0f; // +1=facing Left(Crusher), -1=facing Right(Rocket)
            }
            globals[129] = static_cast<float>(cp.paels_legion_cd) / 2.0f;
            globals[130] = static_cast<float>(cp.pollinous_core_ctr) / 4.0f;
            globals[131] = static_cast<float>(cp.fake_happy_flower_ctr) / 5.0f;
            globals[133] = (cp.relic_flags2 & RRF2_PAELS_EYE_USD) ? 1.0f : 0.0f;
            globals[134] = (cp.relic_flags2 & RRF2_MUSIC_BOX_USD) ? 1.0f : 0.0f;
            globals[135] = (cp.relic_flags2 & RRF2_LAVA_LAMP_BROKEN) ? 1.0f : 0.0f;
            globals[136] = static_cast<float>(r.combat.debt_gold_lost) / 100.0f;
            globals[137] = static_cast<float>(cp.manual_cards_played_turn) / 5.0f;
            globals[159] = (r.combat.choice.mode != CHOICE_NONE)
                ? (static_cast<float>(r.combat.choice.pending_exhaust & 0x7u) / 4.0f)
                : 0.0f;
        } else {
            globals[130] = static_cast<float>(r.pollinous_core_ctr) / 4.0f;
            globals[131] = static_cast<float>(r.fake_happy_flower_ctr) / 5.0f;
            globals[159] = static_cast<float>(r.pending_spec_relic_cnt + r.pending_spec_pot_cnt + r.pending_spec_card_cnt) / 6.0f;
        }
        globals[132] = r.fake_tea_set_ready ? 1.0f : 0.0f;
        globals[138] = r.in_fake_shop ? 1.0f : 0.0f;
        globals[139] = (r.fur_coat_act == r.act) ? 1.0f : 0.0f;
        globals[140] = static_cast<float>(r.sword_of_stone_elites) / 5.0f;
        globals[141] = static_cast<float>(r.pumpkin_candle_left) / 5.0f;
        globals[142] = static_cast<float>(r.bone_tea_left) / 3.0f;
        globals[143] = static_cast<float>(r.ember_tea_left) / 5.0f;
        globals[144] = static_cast<float>(r.tea_discourtesy_left) / 2.0f;
        globals[145] = static_cast<float>(r.paels_wing_sacrifices) / 2.0f;
        globals[146] = static_cast<float>(r.glass_eye_left) / 5.0f;
        globals[147] = static_cast<float>(r.paels_tooth_count) / 5.0f;
        globals[148] = static_cast<float>(r.wongo_ticket_combats_left) / 5.0f;
        globals[149] = static_cast<float>(r.toy_box_wax_count) / 5.0f;
        globals[150] = static_cast<float>(r.toy_box_wax_melted) / 5.0f;
        globals[151] = static_cast<float>(r.toy_box_combats_seen) / 15.0f;
        globals[152] = (r.golden_compass_act == r.act) ? 1.0f : 0.0f;
        globals[153] = static_cast<float>(r.event_page_step) / 4.0f;
        globals[154] = static_cast<float>(r.endless_conveyor_grabs) / 5.0f;
        globals[155] = static_cast<float>(r.event_combat_tag) / 7.0f;
        globals[156] = run_has_card(r, CardId::LANTERN_KEY) ? 1.0f : 0.0f;
        globals[157] = has_foul ? 1.0f : 0.0f;
        globals[158] = (r.combat_relic_hi & RF2_HISTORY_COURSE) ? 1.0f : 0.0f;
    }

    // 2. Compact active entity tokens (excluding TOK2_RELIC=4 and TOK2_DECK_PILE=5) into [0..40]
    //    and build exact v2_seq [0..95] -> v3_seq [0..47] pointer remapping table!
    std::memset(act_types,  0, sizeof(int32_t) * E2E_V3_MAX_ACTIVE);
    std::memset(act_eids,   0, sizeof(int32_t) * E2E_V3_MAX_ACTIVE);
    std::memset(act_feats,  0, sizeof(float)   * E2E_V3_MAX_ACTIVE * E2E_V3_TOKEN_F);
    std::memset(deck_eids,  0, sizeof(int32_t) * E2E_V3_MAX_DECK_BAG);
    std::memset(deck_counts,0, sizeof(uint8_t) * E2E_V3_MAX_DECK_BAG * 3);
    std::memset(deck_meta,  0, sizeof(uint8_t) * E2E_V3_MAX_DECK_BAG * 2);
    std::memset(relic_eids, 0, sizeof(int32_t) * E2E_V3_MAX_RELIC_BAG);
    std::memset(p_pwr_ids,  0, sizeof(int16_t) * E2E_V3_MAX_POWERS);
    std::memset(p_pwr_amts, 0, sizeof(int16_t) * E2E_V3_MAX_POWERS);
    std::memset(e_pwr_tok,  255, sizeof(uint8_t) * E2E_V3_MAX_ENEMIES);
    std::memset(e_pwr_ids,  0, sizeof(int16_t) * E2E_V3_MAX_ENEMIES * E2E_V3_MAX_POWERS);
    std::memset(e_pwr_amts, 0, sizeof(int16_t) * E2E_V3_MAX_ENEMIES * E2E_V3_MAX_POWERS);

    int16_t seq_remap[E2E_V2_SEQ_LEN];
    std::memset(seq_remap, 0, sizeof(seq_remap));
    seq_remap[0] = 0;
    seq_remap[1] = 1;

    const bool in_combat = (r.phase == PHASE_COMBAT && !r.done);
    int act_cnt = 0;
    int enemy_cursor = 0;
    int alive_scan = 0;

    auto emit_active_from_v2 = [&](int k) {
        if (act_cnt >= E2E_V3_MAX_ACTIVE) return;
        int32_t tt = v2_types[k];
        act_types[act_cnt] = tt;
        act_eids[act_cnt]  = v2_eids[k];
        std::memcpy(
            act_feats + act_cnt * E2E_V3_TOKEN_F,
            v2_feats  + k * E2E_V2_TOKEN_F,
            sizeof(float) * E2E_V3_TOKEN_F
        );
        seq_remap[E2E_V2_GLOBAL_TOKENS + k] = static_cast<int16_t>(E2E_V3_GLOBAL_TOKENS + E2E_V3_POOLED_SLOTS + act_cnt);

        // Attach ALL Enemy powers directly to this exact Enemy active token (100% permutation-equivariant!)
        if (in_combat && tt == TOK2_ENEMY && enemy_cursor < E2E_V3_MAX_ENEMIES) {
            while (alive_scan < r.combat.num_enemies && alive_scan < MAX_ENEMIES && !r.combat.enemies[alive_scan].alive) {
                alive_scan++;
            }
            if (alive_scan < r.combat.num_enemies && alive_scan < MAX_ENEMIES) {
                const EnemyState& e = r.combat.enemies[alive_scan];
                e_pwr_tok[enemy_cursor] = static_cast<uint8_t>(act_cnt);
                int np = std::min<int>(e.powers.count, E2E_V3_MAX_POWERS);
                int16_t* ids_dst = e_pwr_ids + enemy_cursor * E2E_V3_MAX_POWERS;
                int16_t* amt_dst = e_pwr_amts + enemy_cursor * E2E_V3_MAX_POWERS;
                for (int pi = 0; pi < np; ++pi) {
                    uint16_t pid = static_cast<uint16_t>(e.powers.slots[pi].id);
                    if (pid > 0 && pid < NUM_POWERS) {
                        ids_dst[pi] = static_cast<int16_t>(pid);
                        amt_dst[pi] = e.powers.slots[pi].amount;
                    }
                }
                alive_scan++;
                enemy_cursor++;
            }
        }
        act_cnt++;
    };

    int total_active = 0;
    for (int k = 0; k < E2E_V2_MAX_TOKENS; ++k) {
        int32_t tt = v2_types[k];
        if (tt != TOK2_PAD && tt != TOK2_RELIC && tt != TOK2_DECK_PILE) total_active++;
    }

    if (total_active <= E2E_V3_MAX_ACTIVE) {
        // Fast path (>99.9% of states): bit-identical single-pass compaction
        for (int k = 0; k < E2E_V2_MAX_TOKENS; ++k) {
            int32_t tt = v2_types[k];
            if (tt == TOK2_PAD || tt == TOK2_RELIC || tt == TOK2_DECK_PILE) continue;
            emit_active_from_v2(k);
        }
    } else {
        // Overflow-safe prioritized compaction (e.g. PHASE_DECK_SELECT w/ 36-44 groups or huge Headbutt discard):
        // Guarantee Boss Preview and actionable entity/candidate tokens are NEVER crowded out by non-actionable potions/previews!
        const bool pot_actionable = in_combat || phase_allows_ooc_potion(r.phase) || (r.phase == PHASE_POTION_REWARD);
        for (int k = 0; k < E2E_V2_MAX_TOKENS && act_cnt < E2E_V3_MAX_ACTIVE; ++k) {
            if (v2_types[k] == TOK2_BOSS_PREVIEW) emit_active_from_v2(k);
        }
        for (int k = 0; k < E2E_V2_MAX_TOKENS && act_cnt < E2E_V3_MAX_ACTIVE; ++k) {
            int32_t tt = v2_types[k];
            if (tt == TOK2_PAD || tt == TOK2_RELIC || tt == TOK2_DECK_PILE || tt == TOK2_BOSS_PREVIEW || tt == TOK2_MAP_PREVIEW) continue;
            if (tt == TOK2_POTION && !pot_actionable) continue;
            emit_active_from_v2(k);
        }
        for (int k = 0; k < E2E_V2_MAX_TOKENS && act_cnt < E2E_V3_MAX_ACTIVE; ++k) {
            int32_t tt = v2_types[k];
            if (tt == TOK2_MAP_PREVIEW || (tt == TOK2_POTION && !pot_actionable)) {
                emit_active_from_v2(k);
            }
        }
    }

    // Remap candidate src/dst pointers directly into native [0..47] space!
    for (int c = 0; c < E2E_V3_MAX_CANDS; ++c) {
        if (!cand_mask[c]) {
            cand_src_tok[c] = 0;
            cand_dst_tok[c] = 0;
        } else {
            int s = std::clamp<int>(v2_src[c], 0, E2E_V2_SEQ_LEN - 1);
            int d = std::clamp<int>(v2_dst[c], 0, E2E_V2_SEQ_LEN - 1);
            cand_src_tok[c] = seq_remap[s];
            cand_dst_tok[c] = seq_remap[d];
        }
    }

    // 3. Attach ALL Player Powers (zero truncation, full 304 PowerId vocabulary!)
    if (in_combat) {
        const PowerMap& pm = r.combat.player.powers;
        int np = std::min<int>(pm.count, E2E_V3_MAX_POWERS);
        for (int pi = 0; pi < np; ++pi) {
            uint16_t pid = static_cast<uint16_t>(pm.slots[pi].id);
            if (pid > 0 && pid < NUM_POWERS) {
                p_pwr_ids[pi]  = static_cast<int16_t>(pid);
                if (pm.slots[pi].id == PowerId::SURROUNDED_POWER) {
                    // Signed facing encoding: +1 = facing Left (Crusher), -1 = facing Right (Rocket)
                    p_pwr_amts[pi] = (r.combat.player.facing_enemy == 0) ? 1 : -1;
                } else {
                    p_pwr_amts[pi] = pm.slots[pi].amount;
                }
            }
        }
    }

    // 4. All Held Relics Bag (canonically sorted -> strictly permutation-invariant, ZERO truncation up to 40!)
    {
        RelicId sorted_rel[MAX_RUN_RELICS];
        int nr = std::min<int>(r.num_relics, MAX_RUN_RELICS);
        for (int i = 0; i < nr; ++i) sorted_rel[i] = r.relic_ids[i];
        std::sort(sorted_rel, sorted_rel + nr, [](RelicId a, RelicId b) {
            return static_cast<uint16_t>(a) < static_cast<uint16_t>(b);
        });
        int out_r = 0;
        for (int i = 0; i < nr && out_r < E2E_V3_MAX_RELIC_BAG; ++i) {
            if (sorted_rel[i] == RelicId::NONE) continue;
            relic_eids[out_r++] = v2_ent_relic(sorted_rel[i]);
        }
    }

    // 5. Full Deck / Draw / Discard / Exhaust Bag (canonically sorted -> strictly permutation-invariant, ZERO truncation!)
    {
        struct PileEntryV3 {
            uint32_t key; // (CardId << 9) | (upg << 8) | ench_id
            uint16_t c0;  // draw (combat) or master deck (macro)
            uint16_t c1;  // discard (combat)
            uint16_t c2;  // exhaust (combat)
        };
        PileEntryV3 bag[MAX_PILE * 2];
        int nb = 0;
        auto add_card = [&](CardId cid, uint8_t upg, uint8_t eid, int p_idx) {
            if (cid == CardId::NONE) return;
            uint32_t k = (static_cast<uint32_t>(cid) << 9) | (static_cast<uint32_t>(upg & 1u) << 8) | eid;
            for (int j = 0; j < nb; ++j) {
                if (bag[j].key == k) {
                    if (p_idx == 0) bag[j].c0++;
                    else if (p_idx == 1) bag[j].c1++;
                    else bag[j].c2++;
                    return;
                }
            }
            if (nb < MAX_PILE * 2) {
                bag[nb++] = {
                    k,
                    static_cast<uint16_t>(p_idx == 0 ? 1 : 0),
                    static_cast<uint16_t>(p_idx == 1 ? 1 : 0),
                    static_cast<uint16_t>(p_idx == 2 ? 1 : 0)
                };
            }
        };

        if (in_combat) {
            const auto& p = r.combat.player;
            for (int i = 0; i < p.draw.count; ++i) {
                const auto& c = p.draw.cards[i];
                add_card(c.id, (c.flags & CF_UPGRADED) ? 1 : 0, c.enchant_id, 0);
            }
            for (int i = 0; i < p.discard.count; ++i) {
                const auto& c = p.discard.cards[i];
                add_card(c.id, (c.flags & CF_UPGRADED) ? 1 : 0, c.enchant_id, 1);
            }
            for (int i = 0; i < p.exhaust.count; ++i) {
                const auto& c = p.exhaust.cards[i];
                add_card(c.id, (c.flags & CF_UPGRADED) ? 1 : 0, c.enchant_id, 2);
            }
        } else {
            for (int i = 0; i < r.deck_count; ++i) {
                add_card(r.deck[i].id, r.deck[i].upgraded, r.deck[i].enchant_id, 0);
            }
        }

        std::sort(bag, bag + nb, [](const PileEntryV3& a, const PileEntryV3& b) { return a.key < b.key; });
        int emit = std::min(nb, E2E_V3_MAX_DECK_BAG);
        for (int i = 0; i < emit; ++i) {
            CardId cid = static_cast<CardId>(bag[i].key >> 9);
            uint8_t upg = static_cast<uint8_t>((bag[i].key >> 8) & 1u);
            uint8_t eid = static_cast<uint8_t>(bag[i].key & 0xFFu);
            deck_eids[i] = v2_ent_card(cid);
            deck_counts[i * 3 + 0] = static_cast<uint8_t>(std::min<uint16_t>(255, bag[i].c0));
            deck_counts[i * 3 + 1] = static_cast<uint8_t>(std::min<uint16_t>(255, bag[i].c1));
            deck_counts[i * 3 + 2] = static_cast<uint8_t>(std::min<uint16_t>(255, bag[i].c2));
            deck_meta[i * 2 + 0] = upg;
            deck_meta[i * 2 + 1] = eid;
        }
    }

    // 6. Optional Privileged State (strictly skipped if pointers are null!)
    if (priv_globals && priv_tok_types && priv_tok_eids && priv_tok_feats) {
        encode_privileged_state_v3(r, priv_globals, priv_tok_types, priv_tok_eids, priv_tok_feats);
    }
}

} // namespace sts2
