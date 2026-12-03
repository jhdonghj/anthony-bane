#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "run_engine.hpp"

namespace sts2 {

// ============================================================================
// E2E v2 (Beyond-AlphaDefect): 100% Position-Independent / Permutation-Equivariant
// Entity Transformer Observation + Dynamic Legal Candidate Action Schema
// ============================================================================
// Total Transformer sequence length = E2E_V2_GLOBAL_TOKENS (2) + E2E_V2_MAX_TOKENS (94) = 96 (multiple of 8!)
constexpr int E2E_V2_GLOBAL_F          = 128;
constexpr int E2E_V2_GLOBAL_TOKENS     = 2;
constexpr int E2E_V2_MAX_TOKENS        = 94;
constexpr int E2E_V2_SEQ_LEN           = E2E_V2_GLOBAL_TOKENS + E2E_V2_MAX_TOKENS; // 96
constexpr int E2E_V2_TOKEN_F           = 24;
constexpr int E2E_V2_RELIC_BITS        = 192;
constexpr int E2E_V2_MAX_CANDS         = 64;
constexpr int E2E_V2_CAND_F            = 16;
constexpr int E2E_V2_ENTITY_VOCAB      = 1408; // 0=PAD, cards, monsters, potions, relics, map, enchants, fx, events(1280..1407)
constexpr int E2E_V2_TOKEN_TYPE_VOCAB  = 16;
constexpr int E2E_V2_CAND_SEM_VOCAB    = 36;

// Extended internal environment action IDs for run_step_v2 (NEVER exposed to NN!)
constexpr int32_t E2E_V2_ACT_DECK_START        = 200; // 200..259 (up to 60 canonical deck groups)
constexpr int32_t E2E_V2_ACT_CHOICE_START      = 300; // 300..363 (up to 64 un-truncated combat choices)
constexpr int32_t E2E_V2_ACT_OOC_DRINK_START   = 400; // 400..404 (out-of-combat drink potion slot 0..4)
constexpr int32_t E2E_V2_ACT_OOC_DISCARD_START = 405; // 405..409 (out-of-combat discard potion slot 0..4)
constexpr int32_t E2E_V2_ACT_REST_HATCH        = 410; // Rest Site Hatch option (ByrdonisEgg -> ByrdSwoop)
constexpr int32_t E2E_V2_ACT_CARD_REROLL       = 411; // Card Reward Reroll option (Driftwood)
constexpr int32_t E2E_V2_ACT_DECK_SKIP         = 412; // Cancelable Deck Select Finish/Skip (Claws 0..6)

enum E2Ev2TokenType : int32_t {
    TOK2_PAD          = 0,
    TOK2_HAND_CARD    = 1,  // Individual hand cards (up to 10, exact dynamic costs/afflictions/enchants)
    TOK2_ENEMY        = 2,  // Alive enemies (up to 6)
    TOK2_POTION       = 3,  // Held potions (up to 5)
    TOK2_RELIC        = 4,  // ALL held relics (zero 12-relic truncation!)
    TOK2_DECK_PILE    = 5,  // Merged Draw/Discard/Exhaust (combat) or Master Deck (macro) w/ 3 log counts
    TOK2_MAP_NODE     = 6,  // Next-row reachable 2D DAG nodes (selectable in PHASE_MAP)
    TOK2_MAP_PREVIEW  = 7,  // 2-3 row lookahead 2D DAG preview nodes
    TOK2_OFFER        = 8,  // Card Reward / Shop / Event / Ancient / Rest / Treasure / Potion / Combat Choice
    TOK2_DECK_SELECT  = 9,  // Canonical deck selection group (Smith / Remove / Transform / Dup / Enchant)
    TOK2_BOSS_PREVIEW = 10, // Current-Act Boss MonsterId (+ Act 3 DoubleBoss 2nd Boss!)
    TOK2_EVENT_CTX    = 11, // Current Event / Ancient / FakeShop identity + multi-page context token
};

enum E2Ev2CandSemType : int32_t {
    CSEM_PAD                 = 0,
    CSEM_END_TURN            = 1,
    CSEM_PLAY_CARD_SELF      = 2,
    CSEM_PLAY_CARD_TARGET    = 3,
    CSEM_USE_POTION_SELF     = 4,
    CSEM_USE_POTION_TARGET   = 5,
    CSEM_COMBAT_CHOICE       = 6,
    CSEM_COMBAT_CHOICE_DONE  = 7,
    CSEM_MAP_MOVE            = 8,
    CSEM_EVENT_OPT           = 9,
    CSEM_CARD_REWARD_TAKE    = 10,
    CSEM_CARD_REWARD_SKIP    = 11,
    CSEM_SHOP_BUY_CARD       = 12,
    CSEM_SHOP_BUY_RELIC      = 13,
    CSEM_SHOP_BUY_POTION     = 14,
    CSEM_SHOP_REMOVE         = 15,
    CSEM_SHOP_LEAVE          = 16,
    CSEM_REST_HEAL           = 17,
    CSEM_REST_SMITH          = 18,
    CSEM_REST_LIFT           = 19,
    CSEM_REST_DIG            = 20,
    CSEM_REST_COOK           = 21,
    CSEM_REST_LEAVE          = 22,
    CSEM_RELIC_TAKE          = 23,
    CSEM_RELIC_SKIP          = 24,
    CSEM_POT_REW_TAKE        = 25,
    CSEM_POT_REW_REPLACE     = 26,
    CSEM_POT_REW_SKIP        = 27,
    CSEM_DECK_SELECT         = 28,
    CSEM_OOC_POTION_DRINK    = 29,
    CSEM_OOC_POTION_DISCARD  = 30,
    CSEM_REST_KINDLE         = 31, // PumpkinCandle Kindle (+5 lit combats)
    CSEM_REST_CLONE          = 32, // Clone-enchanted card duplicate at Rest Site
    CSEM_REST_HATCH          = 33, // ByrdonisEgg Hatch -> ByrdSwoop
    CSEM_CARD_REWARD_REROLL  = 34, // Driftwood: reroll card reward once
    CSEM_DECK_SELECT_SKIP    = 35, // Claws (0..6): stop selecting / confirm
};

// Shared Unified Entity ID Vocabulary Offsets (strictly non-overlapping!)
constexpr int32_t V2_ENT_OFF_CARD    = 0;    // 1..719
constexpr int32_t V2_ENT_OFF_MONSTER = 720;  // 721..827
constexpr int32_t V2_ENT_OFF_POTION  = 828;  // 829..897
constexpr int32_t V2_ENT_OFF_RELIC   = 898;  // 899..1214
constexpr int32_t V2_ENT_OFF_MAP_PT  = 1215; // 1215..1223
constexpr int32_t V2_ENT_OFF_ENCHANT = 1225; // 1225..1247
constexpr int32_t V2_ENT_OFF_FX      = 1248; // 1248..1279
constexpr int32_t V2_ENT_OFF_EVENT   = 1280; // 1280..1407 (cur_event_id 0..107, 120=FakeShop)

inline int32_t v2_ent_card(CardId id) noexcept {
    int32_t v = static_cast<int32_t>(id);
    return (v > 0 && v <= NUM_CARDS) ? (V2_ENT_OFF_CARD + v) : 0;
}
inline int32_t v2_ent_monster(MonsterId id) noexcept {
    int32_t v = static_cast<int32_t>(id);
    return (v > 0 && v <= NUM_MONSTERS) ? (V2_ENT_OFF_MONSTER + v) : 0;
}
inline int32_t v2_ent_potion(PotionId id) noexcept {
    int32_t v = static_cast<int32_t>(id);
    return (v > 0 && v <= NUM_POTIONS) ? (V2_ENT_OFF_POTION + v) : 0;
}
inline int32_t v2_ent_relic(RelicId id) noexcept {
    int32_t v = static_cast<int32_t>(id);
    return (v > 0 && v <= NUM_RELICS) ? (V2_ENT_OFF_RELIC + v) : 0;
}
inline int32_t v2_ent_event(uint8_t ev_id) noexcept {
    return V2_ENT_OFF_EVENT + std::min<int32_t>(127, static_cast<int32_t>(ev_id));
}

inline uint16_t run_compute_event_relic_mask(const RunState& r) noexcept {
    if (r.phase == PHASE_COMBAT && !r.done) return r.combat.player.event_relic_mask;
    uint16_t erf = 0;
    if (run_has_catalog_relic(r, kCatIdx_OBSIDIAN_VICE))        erf |= ERF_OBSIDIAN_VICE;
    if (run_has_catalog_relic(r, kCatIdx_THUMBSCREW))           erf |= ERF_THUMBSCREW;
    if (run_has_catalog_relic(r, kCatIdx_TORMENTOUS_COLLAR))    erf |= ERF_TORMENTOUS_COLLAR;
    if (run_has_catalog_relic(r, kCatIdx_DAUGHTER_OF_THE_WIND)) erf |= ERF_DAUGHTER_OF_THE_WIND;
    if (run_has_catalog_relic(r, kCatIdx_MR_STRUGGLES))         erf |= ERF_MR_STRUGGLES;
    if (run_has_catalog_relic(r, kCatIdx_LOST_WISP))            erf |= ERF_LOST_WISP;
    if (run_has_catalog_relic(r, kCatIdx_FORGOTTEN_SOUL))       erf |= ERF_FORGOTTEN_SOUL;
    if (run_has_catalog_relic(r, kCatIdx_MIGHTY_WINGS))         erf |= ERF_MIGHTY_WINGS;
    if (r.bone_tea_left > 0)                                    erf |= ERF_BONE_TEA_ACTIVE;
    if (r.ember_tea_left > 0)                                   erf |= ERF_EMBER_TEA_ACTIVE;
    if (r.tea_discourtesy_left > 0)                             erf |= ERF_TEA_DISCOURTESY;
    if (run_has_catalog_relic(r, kCatIdx_FAKE_ANCHOR))          erf |= ERF_FAKE_ANCHOR;
    if (run_has_catalog_relic(r, kCatIdx_FAKE_BLOOD_VIAL))      erf |= ERF_FAKE_BLOOD_VIAL;
    if (run_has_catalog_relic(r, kCatIdx_FAKE_ORICHALCUM))      erf |= ERF_FAKE_ORICHALCUM;
    if (run_has_catalog_relic(r, kCatIdx_FAKE_SNECKO_EYE))      erf |= ERF_FAKE_SNECKO_EYE;
    if (run_has_catalog_relic(r, kCatIdx_FAKE_STRIKE_DUMMY))    erf |= ERF_FAKE_STRIKE_DUMMY;
    return erf;
}

inline bool is_potion_usable_ooc(PotionId pid, const RunState& r) noexcept {
    if (pid == PotionId::BLOOD_POTION || pid == PotionId::AMBERGRIS) return r.hp < r.max_hp;
    if (pid == PotionId::FRUIT_JUICE) return true;
    if (pid == PotionId::ENTROPIC_BREW) return !(r.combat_relic_hi & RF2_SOZU);
    return false;
}

inline bool phase_allows_ooc_potion(uint8_t phase) noexcept {
    return phase == PHASE_MAP || phase == PHASE_SHOP || phase == PHASE_REST_SITE;
}

// Lookup primary boss MonsterId for a given biome + boss index in kBiomeEncounters
inline MonsterId get_act_boss_monster_id(uint8_t biome, uint8_t boss_idx) noexcept {
    const BiomeEncounterPool& bp = kBiomeEncounters[biome < 4 ? biome : 0];
    int enc = static_cast<int>(bp.boss[boss_idx % std::max<uint8_t>(1, bp.num_boss)]);
    if (enc < 0 || enc >= kNumExactEncounters) return MonsterId::NONE;
    const ExactEncounterDef& ed = kExactEncounters[enc];
    if (ed.num_enemies == 0) return MonsterId::NONE;
    // Primary boss is always last slot in multi-part bosses (THE_KIN_BOSS->KIN_PRIEST, QUEEN_BOSS->QUEEN, KAISER_CRAB->ROCKET)
    return static_cast<MonsterId>(ed.monster_ids[ed.num_enemies - 1]);
}

// Helper: does this card apply Vulnerable / Weak to target(s)? (exact STS2 v0.114.0 cards!)
inline bool card_applies_weak_1ply(CardId cid, const CardInstance& c) noexcept {
    if (c.enchant_id == static_cast<uint8_t>(EnchantId::INKY)) return true;
    switch (cid) {
        case CardId::UPPERCUT:
        case CardId::SUPPRESS:
        case CardId::SHOCKWAVE:
        case CardId::METEOR_SHOWER:
            return true;
        default:
            return false;
    }
}

inline bool card_applies_vuln_1ply(CardId cid) noexcept {
    switch (cid) {
        case CardId::BASH:
        case CardId::UPPERCUT:
        case CardId::THUNDERCLAP:
        case CardId::SHOCKWAVE:
        case CardId::BULLY:
        case CardId::MOLTEN_FIST:
        case CardId::SQUASH:
        case CardId::TAUNT:
        case CardId::TREMBLE:
        case CardId::DOMINATE:
        case CardId::METEOR_SHOWER:
            return true;
        default:
            return false;
    }
}

inline int32_t card_energy_gain_1ply(const CardInstance& c, bool upg) noexcept {
    int32_t gain = 0;
    if (c.id == CardId::BLOODLETTING) gain += upg ? 3 : 2;
    else if (c.id == CardId::OFFERING) gain += 2;
    else if (c.id == CardId::BRIGHTEST_FLAME || c.id == CardId::LUMINESCE || c.id == CardId::PRODUCTION) gain += upg ? 3 : 2;
    else if (c.id == CardId::FORGOTTEN_RITUAL) gain += upg ? 4 : 3;
    if (c.enchant_id == static_cast<uint8_t>(EnchantId::SOWN) && !(c.enchant_flags & CEF_USED)) {
        gain += static_cast<int32_t>(c.enchant_amt);
    }
    return gain;
}

// Exact 1-ply combat consequence calculation for (card_i, enemy_j) or untargeted card_i
struct CardConseq1Ply {
    int32_t total_dmg = 0;       // Post-modifier damage (including Vulnerable/Intangible/PenNib/Gigant/multi-hit/enchants)
    int32_t hp_dmg = 0;          // Exact HP damage penetrating block
    float   kills_target = 0.0f; // 1.0 if target dies (or fraction of enemies killed for AoE)
    float   kills_all = 0.0f;    // 1.0 if ALL alive enemies die
    int32_t inc_reduction = 0;   // Exact reduction in turn-end unblocked incoming damage
    int32_t net_energy = 0;      // Energy gained minus card cost (+ Nunchaku trigger)
    float   trig_pen_nib = 0.0f;
    float   trig_nunchaku = 0.0f;
    float   breaks_aow = 0.0f;
    float   breaks_pw = 0.0f;
    float   trig_ctr_relic = 0.0f;
    int32_t eff_blk = 0;
    float   vuln_applied = 0.0f;
    float   hp_frac_removed = 0.0f;
};

inline CardConseq1Ply compute_card_conseq_1ply(
    const CombatState& s,
    const CardInstance& c,
    const CardMeta& m,
    int8_t cost,
    int32_t base_dmg,
    int32_t est_hits,
    int32_t ench_play_mult,
    int32_t eff_blk,
    bool will_exhaust,
    int target_idx, // >= 0 for TT_ANY_ENEMY, -1 for untargeted/AoE/random
    const int32_t enemy_incoming[MAX_ENEMIES],
    int32_t total_incoming,
    int alive_count,
    bool p_gigant) noexcept
{
    CardConseq1Ply out{};
    const auto& p = s.player;
    const uint64_t rlo = p.relic_mask;
    const uint64_t rhi = p.relic_mask2;
    const bool is_atk = (m.type == CT_ATTACK);
    const bool is_skl = (m.type == CT_SKILL);
    const bool has_phrog = (rlo & RF_PAPER_PHROG) != 0;
    const bool pen_nib_now = is_atk && (rlo & RF_PEN_NIB) && (p.pen_nib_ctr == 9);
    const bool nunchaku_now = is_atk && (rlo & RF_NUNCHAKU) && (p.nunchaku_ctr == 9);

    out.trig_pen_nib = pen_nib_now ? 1.0f : 0.0f;
    out.trig_nunchaku = nunchaku_now ? 1.0f : 0.0f;
    out.breaks_aow = (is_atk && (rlo & RF_ART_OF_WAR) && p.attacks_played_turn == 0) ? 1.0f : 0.0f;
    out.breaks_pw = ((rlo & RF_POCKETWATCH) && p.cards_played_turn == 3) ? 1.0f : 0.0f;

    bool trig_ctr = false;
    if ((rhi & RF2_IRON_CLUB) && p.iron_club_ctr == 3) trig_ctr = true;
    if (is_skl && (rlo & RF_TUNING_FORK) && p.tuning_fork_ctr == 9) trig_ctr = true;
    if (is_atk && (rlo & RF_KUSARIGAMA) && p.kusarigama_ctr == 2) trig_ctr = true;
    if (is_atk && (rlo & (RF_KUNAI | RF_SHURIKEN | RF_ORNAMENTAL_FAN)) && ((p.attacks_played_turn % 3) == 2)) trig_ctr = true;
    if (is_skl && (rlo & RF_LETTER_OPENER) && ((p.skills_played_turn % 3) == 2)) trig_ctr = true;
    if ((rhi & RF2_PAELS_LEGION) && p.paels_legion_cd == 0 && eff_blk > 0) trig_ctr = true;
    out.trig_ctr_relic = trig_ctr ? 1.0f : 0.0f;

    // Effective block gained including Rage, FeelNoPain, OrnamentalFan, TuningFork
    int32_t blk_gain = eff_blk;
    if (is_atk) {
        int16_t rage = p.powers.get(PowerId::RAGE_POWER);
        if (rage > 0) blk_gain += rage;
        if (p.event_relic_mask & ERF_DAUGHTER_OF_THE_WIND) blk_gain += 1;
        if ((rlo & RF_ORNAMENTAL_FAN) && ((p.attacks_played_turn % 3) == 2)) blk_gain += 4;
    }
    if (is_skl && (rlo & RF_TUNING_FORK) && p.tuning_fork_ctr == 9) blk_gain += 7;
    if (will_exhaust) {
        int16_t fnp = p.powers.get(PowerId::FEEL_NO_PAIN_POWER);
        if (fnp > 0) blk_gain += fnp;
    }
    out.eff_blk = blk_gain;

    // Net energy change
    const bool upg = (c.flags & CF_UPGRADED) != 0;
    int32_t paid = (m.meta_flags & CMF_XCOST) ? std::max<int32_t>(0, p.energy) : std::max<int32_t>(0, cost);
    int32_t e_gain = card_energy_gain_1ply(c, upg) + (nunchaku_now ? 1 : 0);
    out.net_energy = e_gain - paid;

    // Exact per-enemy damage calculation (with target's Vulnerable/Slow/Soar/Flutter/Intangible/Block + atk relics + Bully!)
    const int32_t strike_bonus = (is_atk && is_strike_card(c.id))
        ? (((rlo & RF_STRIKE_DUMMY) ? 3 : 0) + ((p.event_relic_mask & ERF_FAKE_STRIKE_DUMMY) ? 1 : 0))
        : 0;
    const int32_t cannon_bonus = (is_atk && upg && (rlo & RF_MINIATURE_CANNON)) ? 3 : 0;
    const int32_t lighter_bonus = (is_atk && c.enchant_id != 0 && (rhi & RF2_MYSTIC_LIGHTER)) ? 9 : 0;
    const double atk_relic_bonus = static_cast<double>(strike_bonus + cannon_bonus + lighter_bonus);
    const double enc_dmg = is_atk ? (calc_enchant_attack_base(base_dmg, c) + atk_relic_bonus) : 0.0;
    const int32_t total_hits = std::max<int32_t>(0, est_hits * ench_play_mult);
    const bool applies_weak = card_applies_weak_1ply(c.id, c);
    const bool applies_vuln = card_applies_vuln_1ply(c.id);

    const bool has_boot = (rhi & RF2_THE_BOOT) != 0;
    const bool has_hand_drill = (rhi & RF2_HAND_DRILL) != 0;

    auto eval_enemy_hit = [&](int ei, int32_t& dmg_out, int32_t& hpdmg_out, bool& killed_out, int32_t& inc_red_out, bool& drill_vuln_out) {
        dmg_out = 0; hpdmg_out = 0; killed_out = false; inc_red_out = 0; drill_vuln_out = false;
        if (ei < 0 || ei >= s.num_enemies) return;
        const EnemyState& e = s.enemies[ei];
        if (!e.alive || (e.flags & EF_REVIVING)) return;
        double target_enc_dmg = enc_dmg;
        if (is_atk && c.id == CardId::BULLY) {
            int32_t e_vuln = std::max<int32_t>(0, e.powers.get(PowerId::VULNERABLE_POWER));
            if (e_vuln > 0) {
                int32_t bully_base = base_dmg + e_vuln * (upg ? 3 : 2);
                target_enc_dmg = calc_enchant_attack_base(bully_base, c) + atk_relic_bonus;
            }
        }
        if (is_atk && target_enc_dmg > 0.0 && total_hits > 0) {
            int32_t per_hit = calc_attack_damage_f(
                target_enc_dmg, p.powers, e.powers,
                true, false, p.cards_played_turn, false,
                has_phrog, pen_nib_now, p_gigant);
            if (e.powers.get(PowerId::INTANGIBLE_POWER) > 0 && per_hit > 1) per_hit = 1;
            int32_t non_pen = per_hit;
            if (pen_nib_now && ench_play_mult > 1 && est_hits > 0) {
                non_pen = calc_attack_damage_f(
                    target_enc_dmg, p.powers, e.powers,
                    true, false, p.cards_played_turn, false,
                    has_phrog, false, p_gigant);
                if (e.powers.get(PowerId::INTANGIBLE_POWER) > 0 && non_pen > 1) non_pen = 1;
            }
            // Exact hit-by-hit Block + TheBoot (1..4 unblocked -> 5) + HandDrill (block break -> 2 Vuln)
            int32_t cur_blk = e.block;
            int32_t raw_hp = 0;
            int32_t tot_d = 0;
            for (int h = 0; h < total_hits; ++h) {
                int32_t hdmg = (pen_nib_now && ench_play_mult > 1 && h >= est_hits) ? non_pen : per_hit;
                tot_d += hdmg;
                int32_t absorbed = std::min(cur_blk, hdmg);
                int32_t rem = hdmg - absorbed;
                if (cur_blk > 0 && absorbed == cur_blk && has_hand_drill && e.powers.get(PowerId::ARTIFACT_POWER) == 0) {
                    drill_vuln_out = true;
                }
                cur_blk -= absorbed;
                if (has_boot && rem > 0 && rem < 5) rem = 5;
                raw_hp += rem;
            }
            dmg_out = tot_d;
            // Note: Hardened Shell cap (20/turn) if present
            if (e.powers.get(PowerId::HARDENED_SHELL_POWER) > 0) {
                int32_t rem_cap = std::max<int32_t>(0, 20 - static_cast<int32_t>(e.hp_lost_this_turn));
                hpdmg_out = std::min(raw_hp, rem_cap);
            } else {
                hpdmg_out = raw_hp;
            }
            if (!(e.flags & EF_ABOUT_TO_BLOW) && hpdmg_out >= e.hp) {
                killed_out = true;
                inc_red_out += enemy_incoming[ei];
            }
        }
        // If not killed and card applies Weak to an attacking enemy without Artifact/Weak
        if (!killed_out && applies_weak && enemy_incoming[ei] > 0 &&
            e.powers.get(PowerId::WEAK_POWER) == 0 && e.powers.get(PowerId::ARTIFACT_POWER) == 0) {
            inc_red_out += enemy_incoming[ei] / 4; // 25% incoming reduction
        }
    };

    int32_t inc_saved_from_enemies = 0;
    int killed_cnt = 0;
    if (target_idx >= 0) {
        int32_t d = 0, hd = 0, ir = 0;
        bool k = false, dv = false;
        eval_enemy_hit(target_idx, d, hd, k, ir, dv);
        out.total_dmg = d;
        out.hp_dmg = hd;
        out.kills_target = k ? 1.0f : 0.0f;
        killed_cnt = k ? 1 : 0;
        inc_saved_from_enemies = ir;
        const EnemyState& te = s.enemies[target_idx];
        out.hp_frac_removed = (te.hp > 0) ? std::min(1.0f, static_cast<float>(hd) / static_cast<float>(te.hp)) : 0.0f;
        if ((applies_vuln && te.powers.get(PowerId::ARTIFACT_POWER) == 0) || dv) out.vuln_applied = 1.0f;
        // Exact sts2.dll SurroundedPower (Kaiser Crab): targeting an enemy changes facing -> 1.5x backstab delta!
        if (p.powers.get(PowerId::SURROUNDED_POWER) > 0 && !k) {
            int8_t after_facing = surrounded_enemy_side(te, target_idx);
            if (p.facing_enemy != after_facing) {
                for (int ei = 0; ei < s.num_enemies && ei < MAX_ENEMIES; ++ei) {
                    const EnemyState& oe = s.enemies[ei];
                    if (!oe.alive || oe.intent_hits <= 0 || oe.intent_dmg <= 0) continue;
                    bool after_back = (surrounded_enemy_side(oe, ei) != after_facing);
                    int32_t after_inc = calc_attack_damage(oe.intent_dmg, oe.powers, p.powers, false, true, 0, after_back) * oe.intent_hits;
                    inc_saved_from_enemies += (enemy_incoming[ei] - after_inc);
                }
            }
        }
    } else if (m.target == TT_ALL_ENEMY) {
        int32_t tot_ehp = 0;
        for (int ei = 0; ei < s.num_enemies && ei < MAX_ENEMIES; ++ei) {
            if (!s.enemies[ei].alive || (s.enemies[ei].flags & EF_REVIVING)) continue;
            tot_ehp += s.enemies[ei].hp;
            int32_t d = 0, hd = 0, ir = 0;
            bool k = false, dv = false;
            eval_enemy_hit(ei, d, hd, k, ir, dv);
            out.total_dmg += d;
            out.hp_dmg += hd;
            if (k) killed_cnt++;
            inc_saved_from_enemies += ir;
            if ((applies_vuln && s.enemies[ei].powers.get(PowerId::ARTIFACT_POWER) == 0) || dv) out.vuln_applied = 1.0f;
        }
        out.kills_target = (alive_count > 0) ? (static_cast<float>(killed_cnt) / static_cast<float>(alive_count)) : 0.0f;
        out.hp_frac_removed = (tot_ehp > 0) ? std::min(1.0f, static_cast<float>(out.hp_dmg) / static_cast<float>(tot_ehp)) : 0.0f;
    } else if (m.target == TT_RANDOM && is_atk && enc_dmg > 0.0 && total_hits > 0 && alive_count > 0) {
        // Expected damage averaged across alive targets (strictly permutation-invariant!)
        int64_t sum_d = 0, sum_hd = 0;
        int32_t tot_ehp = 0;
        for (int ei = 0; ei < s.num_enemies && ei < MAX_ENEMIES; ++ei) {
            if (!s.enemies[ei].alive || (s.enemies[ei].flags & EF_REVIVING)) continue;
            tot_ehp += s.enemies[ei].hp;
            int32_t d = 0, hd = 0, ir = 0;
            bool k = false, dv = false;
            eval_enemy_hit(ei, d, hd, k, ir, dv);
            sum_d += d;
            sum_hd += hd;
            if (dv) out.vuln_applied = 1.0f;
        }
        out.total_dmg = static_cast<int32_t>(sum_d / alive_count);
        out.hp_dmg = static_cast<int32_t>(sum_hd / alive_count);
        out.hp_frac_removed = (tot_ehp > 0) ? std::min(1.0f, static_cast<float>(out.hp_dmg) / static_cast<float>(tot_ehp)) : 0.0f;
    }

    // Extra relic-triggered damage: LostWisp (8 AOE unpowered on Power) & ForgottenSoul (1 random unpowered on Exhaust)
    if (m.type == CT_POWER && (p.event_relic_mask & ERF_LOST_WISP) && alive_count > 0) {
        int32_t tot_ehp = 0;
        for (int ei = 0; ei < s.num_enemies && ei < MAX_ENEMIES; ++ei) {
            const EnemyState& e = s.enemies[ei];
            if (!e.alive || (e.flags & EF_REVIVING)) continue;
            tot_ehp += e.hp;
            int32_t wd = (e.powers.get(PowerId::INTANGIBLE_POWER) > 0) ? 1 : 8;
            int32_t whd = std::max<int32_t>(0, wd - static_cast<int32_t>(e.block));
            out.total_dmg += wd;
            out.hp_dmg += whd;
            if (!(e.flags & EF_ABOUT_TO_BLOW) && whd >= e.hp) {
                killed_cnt++;
                inc_saved_from_enemies += enemy_incoming[ei];
            }
        }
        out.kills_target = std::max(out.kills_target, static_cast<float>(killed_cnt) / static_cast<float>(alive_count));
        if (tot_ehp > 0) out.hp_frac_removed = std::min(1.0f, std::max(out.hp_frac_removed, static_cast<float>(out.hp_dmg) / static_cast<float>(tot_ehp)));
    }
    if (will_exhaust && (p.event_relic_mask & ERF_FORGOTTEN_SOUL) && alive_count > 0) {
        out.total_dmg += 1;
        out.hp_dmg += 1;
    }

    out.kills_all = (alive_count > 0 && killed_cnt >= alive_count) ? 1.0f : 0.0f;

    // Exact reduction in turn-end unblocked incoming damage:
    // unblocked_before = max(0, total_incoming - p.block)
    // unblocked_after  = max(0, (total_incoming - inc_saved_from_enemies) - (p.block + blk_gain))
    int32_t unblk_before = std::max<int32_t>(0, total_incoming - static_cast<int32_t>(p.block));
    int32_t new_incoming = std::max<int32_t>(0, total_incoming - inc_saved_from_enemies);
    int32_t unblk_after  = std::max<int32_t>(0, new_incoming - (static_cast<int32_t>(p.block) + blk_gain));
    out.inc_reduction = unblk_before - unblk_after;
    return out;
}

// ============================================================================
// E2E v2 Observation + Dynamic Legal Candidate Encoder
// ============================================================================
// Strictly No-S/L, 100% Position-Independent / Permutation-Equivariant!
inline void encode_e2e_v2_obs(
    const RunState& r,
    float* globals,             // float[E2E_V2_GLOBAL_F]
    int32_t* tok_types,         // int32[E2E_V2_MAX_TOKENS]
    int32_t* tok_eids,          // int32[E2E_V2_MAX_TOKENS]
    float* tok_feats,           // float[E2E_V2_MAX_TOKENS * E2E_V2_TOKEN_F]
    float* relic_bits,          // float[E2E_V2_RELIC_BITS]
    uint8_t* cand_mask,         // uint8[E2E_V2_MAX_CANDS]
    int16_t* cand_src_tok,      // int16[E2E_V2_MAX_CANDS]  (0=Global/Self, 2+k = entity token k)
    int16_t* cand_dst_tok,      // int16[E2E_V2_MAX_CANDS]  (0=Global/Self, 2+k = entity token k)
    int16_t* cand_sem_type,     // int16[E2E_V2_MAX_CANDS]
    float* cand_feats,          // float[E2E_V2_MAX_CANDS * E2E_V2_CAND_F]
    int32_t* cand_env_act_id,   // int32[E2E_V2_MAX_CANDS]  (internal env action id, NEVER fed to NN!)
    uint8_t* is_macro_out) noexcept
{
    std::memset(globals,         0, sizeof(float)   * E2E_V2_GLOBAL_F);
    std::memset(tok_types,       0, sizeof(int32_t) * E2E_V2_MAX_TOKENS);
    std::memset(tok_eids,        0, sizeof(int32_t) * E2E_V2_MAX_TOKENS);
    std::memset(tok_feats,       0, sizeof(float)   * E2E_V2_MAX_TOKENS * E2E_V2_TOKEN_F);
    std::memset(relic_bits,      0, sizeof(float)   * E2E_V2_RELIC_BITS);
    std::memset(cand_mask,       0, sizeof(uint8_t) * E2E_V2_MAX_CANDS);
    std::memset(cand_src_tok,    0, sizeof(int16_t) * E2E_V2_MAX_CANDS);
    std::memset(cand_dst_tok,    0, sizeof(int16_t) * E2E_V2_MAX_CANDS);
    std::memset(cand_sem_type,   0, sizeof(int16_t) * E2E_V2_MAX_CANDS);
    std::memset(cand_feats,      0, sizeof(float)   * E2E_V2_MAX_CANDS * E2E_V2_CAND_F);
    std::memset(cand_env_act_id, 0, sizeof(int32_t) * E2E_V2_MAX_CANDS);

    const bool in_combat = (r.phase == PHASE_COMBAT && !r.done);
    if (is_macro_out) *is_macro_out = in_combat ? 0 : 1;

    // -------------------------------------------------------------------------
    // 1. 192-bit full Relic Vector (permutation-invariant!)
    // -------------------------------------------------------------------------
    const uint64_t rlo = r.combat_relic_lo;
    const uint64_t rhi = r.combat_relic_hi;
    const uint64_t rma = r.macro_relic_mask;
    if (rlo) { uint64_t m = rlo; while (m) { int b = __builtin_ctzll(m); m &= (m - 1); relic_bits[b] = 1.0f; } }
    if (rhi) { uint64_t m = rhi; while (m) { int b = __builtin_ctzll(m); m &= (m - 1); relic_bits[64 + b] = 1.0f; } }
    if (rma) { uint64_t m = rma; while (m) { int b = __builtin_ctzll(m); m &= (m - 1); relic_bits[128 + b] = 1.0f; } }

    // -------------------------------------------------------------------------
    // 2. Global Features (E2E_V2_GLOBAL_F = 128, strictly permutation-invariant!)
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
    globals[37] = (r.phase == PHASE_SHOP && !r.in_fake_shop) ? (static_cast<float>(r.shop.remove_price) / 200.0f) : 0.0f;
    globals[38] = static_cast<float>(r.girya_lifts) / 3.0f;
    globals[39] = static_cast<float>(r.joss_paper_ctr) / 5.0f;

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

    // Master Deck aggregate stats (strictly permutation-invariant!)
    {
        int atk = 0, skl = 0, pwr = 0, bad = 0, upg = 0, ench = 0, strikes = 0, cost_sum = 0;
        for (int i = 0; i < r.deck_count; ++i) {
            const MasterCard& c = r.deck[i];
            const CardMeta cm = get_card_meta(c.id);
            const CardType ct = get_master_card_type(c);
            if (ct == CT_ATTACK) atk++;
            else if (ct == CT_SKILL) skl++;
            else if (ct == CT_POWER) pwr++;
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
    // Token & Candidate push helpers
    // -------------------------------------------------------------------------
    int tok_cursor = 0;
    auto push_token = [&](E2Ev2TokenType tt, int32_t eid, int16_t* out_seq_idx = nullptr) -> float* {
        if (tok_cursor >= E2E_V2_MAX_TOKENS) {
            if (out_seq_idx) *out_seq_idx = 0; // Fallback to global token if full
            return nullptr;
        }
        tok_types[tok_cursor] = static_cast<int32_t>(tt);
        tok_eids[tok_cursor]  = eid;
        float* f = tok_feats + tok_cursor * E2E_V2_TOKEN_F;
        if (out_seq_idx) *out_seq_idx = static_cast<int16_t>(E2E_V2_GLOBAL_TOKENS + tok_cursor);
        tok_cursor++;
        return f;
    };

    int cand_cursor = 0;
    auto push_cand = [&](int16_t src_seq, int16_t dst_seq, E2Ev2CandSemType sem, int32_t env_act) -> float* {
        if (cand_cursor >= E2E_V2_MAX_CANDS) return nullptr;
        cand_mask[cand_cursor]       = 1;
        cand_src_tok[cand_cursor]    = src_seq;
        cand_dst_tok[cand_cursor]    = dst_seq;
        cand_sem_type[cand_cursor]   = static_cast<int16_t>(sem);
        cand_env_act_id[cand_cursor] = env_act;
        float* cf = cand_feats + cand_cursor * E2E_V2_CAND_F;
        cand_cursor++;
        return cf;
    };

    // Potion belt tokens (emitted early so both Combat potions and Macro OOC drink/discard/replace can point to them!)
    int16_t potion_seq_idx[MAX_POTIONS] = {};
    const int n_pot_slots = std::min<int>(r.potion_slots, MAX_POTIONS);
    const uint8_t cur_pots_held = in_combat ? r.combat.player.potions_held_count : r.potions_held;
    for (int i = 0; i < n_pot_slots; ++i) {
        PotionId pid = in_combat ? r.combat.player.potions[i] : r.potions[i];
        if (pid == PotionId::NONE) continue;
        float* f = push_token(TOK2_POTION, v2_ent_potion(pid), &potion_seq_idx[i]);
        if (f) {
            const PotionMeta pm = get_potion_meta(pid);
            f[0] = 1.0f;
            // ZERO slot index! Strictly semantic potion features:
            f[1] = (pm.target == TT_ANY_ENEMY) ? 1.0f : 0.0f;
            f[2] = pm.usable_in_combat ? 1.0f : 0.0f;
            f[3] = is_potion_usable_ooc(pid, r) ? 1.0f : 0.0f;
            f[4] = (pid == PotionId::BLOOD_POTION) ? 1.0f : 0.0f;
            f[5] = (pid == PotionId::FRUIT_JUICE) ? 1.0f : 0.0f;
            f[6] = (pid == PotionId::ENTROPIC_BREW) ? 1.0f : 0.0f;
            f[7] = (pid == PotionId::FAIRY_IN_A_BOTTLE) ? 1.0f : 0.0f;
            f[8] = (cur_pots_held >= r.potion_slots) ? 1.0f : 0.0f;
        }
    }

    // -------------------------------------------------------------------------
    // 3. Phase-Specific Candidate-Referenced Tokens & Legal Candidate Actions
    // -------------------------------------------------------------------------
    if (r.done || r.phase == PHASE_DONE) {
        push_cand(0, 0, CSEM_END_TURN, 0);
    } else if (in_combat) {
        const auto& s = r.combat;
        const auto& p = s.player;
        static constexpr PowerMap kEmptyPm{};

        // Single-pass player powers
        int16_t p_disint = 0, p_constrict = 0, p_gigant = 0, p_corrupt = 0;
        int16_t p_free_atk = 0, p_dampen = 0, p_tangled = 0;
        for (int pi = 0; pi < p.powers.count; ++pi) {
            const PowerSlot& ps = p.powers.slots[pi];
            switch (ps.id) {
                case PowerId::STRENGTH_POWER:       globals[72] = ps.amount / 10.0f; break;
                case PowerId::DEXTERITY_POWER:      globals[73] = ps.amount / 10.0f; break;
                case PowerId::VULNERABLE_POWER:     globals[74] = ps.amount / 5.0f; break;
                case PowerId::WEAK_POWER:           globals[75] = ps.amount / 5.0f; break;
                case PowerId::FRAIL_POWER:          globals[76] = ps.amount / 5.0f; break;
                case PowerId::ARTIFACT_POWER:       globals[77] = ps.amount / 3.0f; break;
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
        const bool has_corrupt_b  = (p_corrupt > 0);
        const bool has_free_atk_b = (p_free_atk > 0);
        const bool dampened_b     = (p_dampen > 0);
        const bool p_gigant_b     = (p_gigant > 0);

        // Emit Enemy tokens first (up to 6) + exact incoming damage per enemy
        int16_t enemy_seq_idx[MAX_ENEMIES] = {};
        int32_t enemy_incoming[MAX_ENEMIES] = {};
        int alive_targetable_cnt = 0;
        int32_t sum_enemy_incoming = 0;
        for (int i = 0; i < s.num_enemies && i < MAX_ENEMIES; ++i) {
            const EnemyState& e = s.enemies[i];
            if (!e.alive) continue;
            if (!(e.flags & EF_REVIVING)) alive_targetable_cnt++;
            bool back_atk = false;
            if (p.powers.get(PowerId::SURROUNDED_POWER) > 0) {
                back_atk = (surrounded_enemy_side(e, i) != p.facing_enemy);
            }
            int32_t eff_idmg = (e.intent_hits > 0 && e.intent_dmg > 0)
                ? calc_attack_damage(e.intent_dmg, e.powers, p.powers, false, true, 0, back_atk)
                : 0;
            enemy_incoming[i] = eff_idmg * e.intent_hits;
            sum_enemy_incoming += enemy_incoming[i];

            int16_t e_str = 0, e_vuln = 0, e_weak = 0, e_art = 0, e_thorns = 0, e_plate = 0, e_scale = 0;
            int16_t e_intang = 0, e_slow = 0, e_half = 0;
            for (int pi = 0; pi < e.powers.count; ++pi) {
                const PowerSlot& ps = e.powers.slots[pi];
                switch (ps.id) {
                    case PowerId::STRENGTH_POWER:   e_str = ps.amount; break;
                    case PowerId::VULNERABLE_POWER: e_vuln = ps.amount; break;
                    case PowerId::WEAK_POWER:       e_weak = ps.amount; break;
                    case PowerId::ARTIFACT_POWER:   e_art = ps.amount; break;
                    case PowerId::THORNS_POWER:     e_thorns = ps.amount; break;
                    case PowerId::PLATING_POWER:    e_plate = ps.amount; break;
                    case PowerId::INTANGIBLE_POWER: e_intang = ps.amount; break;
                    case PowerId::SLOW_POWER:       e_slow = ps.amount; break;
                    case PowerId::SOAR_POWER:
                    case PowerId::FLUTTER_POWER:    e_half = 1; break;
                    case PowerId::RITUAL_POWER:
                    case PowerId::TERRITORIAL_POWER:
                    case PowerId::HIGH_VOLTAGE_POWER:
                    case PowerId::ENRAGE_POWER:     e_scale = static_cast<int16_t>(e_scale + ps.amount); break;
                    default: break;
                }
            }
            float* f = push_token(TOK2_ENEMY, v2_ent_monster(e.id), &enemy_seq_idx[i]);
            if (f) {
                f[0]  = 1.0f;
                // ZERO slot index! Strictly enemy combat state features:
                f[1]  = (e.flags & EF_REVIVING) ? 0.0f : 1.0f; // targetable indicator
                f[2]  = static_cast<float>(e.hp) / 100.0f;
                f[3]  = e.max_hp > 0 ? static_cast<float>(e.hp) / static_cast<float>(e.max_hp) : 0.0f;
                f[4]  = static_cast<float>(e.block) / 30.0f;
                f[5]  = static_cast<float>(eff_idmg) / 30.0f;
                f[6]  = static_cast<float>(e.intent_hits) / 4.0f;
                f[7]  = static_cast<float>(enemy_incoming[i]) / 40.0f;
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
                f[19] = (e_intang > 0) ? 1.0f : 0.0f;
                f[20] = (e_slow > 0) ? 1.0f : 0.0f;
                f[21] = (e_half > 0) ? 1.0f : 0.0f;
                f[22] = (e.flags & EF_ABOUT_TO_BLOW) ? 1.0f : 0.0f;
                f[23] = e.stunned ? 1.0f : 0.0f;
            }
        }

        // Emit Hand Card tokens (up to 10, individually — preserving dynamic per-card costs/afflictions/enchants!)
        int16_t hand_seq_idx[MAX_HAND] = {};
        CardMeta hand_meta[MAX_HAND];
        int8_t  hand_cost[MAX_HAND] = {};
        int32_t hand_base_dmg[MAX_HAND] = {};
        int32_t hand_est_hits[MAX_HAND] = {};
        int32_t hand_play_mult[MAX_HAND] = {};
        int32_t hand_eff_blk[MAX_HAND] = {};
        bool    hand_exhausts[MAX_HAND] = {};
        int32_t hand_eot_dmg = 0;

        for (int i = 0; i < p.hand.count && i < MAX_HAND; ++i) {
            const CardInstance& c = p.hand.cards[i];
            CardMeta m = get_card_meta(c.id);
            m.type = get_effective_card_type(c, m);
            m.target = get_effective_card_target(c, m);
            hand_meta[i] = m;
            const bool upg = (c.flags & CF_UPGRADED) != 0;
            const int8_t cost = get_card_cost_fast(s, c, m, m.type, has_corrupt_b, has_free_atk_b, dampened_b, p_tangled);
            hand_cost[i] = cost;

            int32_t base_dmg = upg ? m.upg_dmg : m.base_dmg;
            if (c.id == CardId::DINGY_DAGGER) {
                base_dmg = dingy_dagger_damage(c);
            } else if (c.id == CardId::MAD_SCIENCE && (c.misc & 0x4000)) {
                base_dmg = (m.type == CT_ATTACK) ? (c.misc & 0xFF) : 0;
            } else if (m.type == CT_ATTACK) {
                base_dmg += c.misc;
            }
            if (c.id == CardId::BODY_SLAM) base_dmg = p.block;
            else if (c.id == CardId::ASHEN_STRIKE) base_dmg += (upg ? 4 : 3) * p.exhaust.count;
            else if (c.id == CardId::PERFECTED_STRIKE) base_dmg += (upg ? 3 : 2) * count_strikes_in_combat(s, false);
            else if (c.id == CardId::MIND_BLAST) base_dmg = p.draw.count;
            hand_base_dmg[i] = base_dmg;

            int16_t base_blk = upg ? m.upg_blk : m.base_blk;
            if (c.id == CardId::MAD_SCIENCE) {
                base_blk = (c.misc & 0x4000) ? ((m.type == CT_SKILL) ? static_cast<int16_t>(c.misc & 0xFF) : 0) : 0;
            }
            if (c.id == CardId::STACK) base_blk = static_cast<int16_t>(base_blk + p.discard.count);
            const int16_t magic = upg ? m.upg_magic : m.base_magic;

            const int32_t h_strike_b = (m.type == CT_ATTACK && is_strike_card(c.id))
                ? (((rlo & RF_STRIKE_DUMMY) ? 3 : 0) + ((p.event_relic_mask & ERF_FAKE_STRIKE_DUMMY) ? 1 : 0))
                : 0;
            const int32_t h_cannon_b = (m.type == CT_ATTACK && upg && (rlo & RF_MINIATURE_CANNON)) ? 3 : 0;
            const int32_t h_lighter_b = (m.type == CT_ATTACK && c.enchant_id != 0 && (rhi & RF2_MYSTIC_LIGHTER)) ? 9 : 0;
            double enc_dmg = (m.type == CT_ATTACK)
                ? (calc_enchant_attack_base(base_dmg, c) + static_cast<double>(h_strike_b + h_cannon_b + h_lighter_b))
                : 0.0;
            int32_t single_dmg = (m.type == CT_ATTACK && enc_dmg > 0.0)
                ? calc_attack_damage_f(enc_dmg, p.powers, kEmptyPm, true, false, 0, false, false, false, p_gigant_b)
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
            if (est_hits > 1 && (p.event_relic_mask & ERF_THUMBSCREW)) est_hits += 1;
            hand_est_hits[i] = est_hits;

            int32_t ench_play_mult = 1 + static_cast<int32_t>((c.enchant_flags & CEF_REPLAY_MASK) >> CEF_REPLAY_SHIFT);
            if (c.enchant_id == static_cast<uint8_t>(EnchantId::SPIRAL) ||
                (c.enchant_id == static_cast<uint8_t>(EnchantId::GLAM) && !(c.enchant_flags & CEF_USED))) {
                ench_play_mult += 1;
            }
            if (p.soldiers_stew_stacks > 0 && is_strike_card(c.id)) {
                ench_play_mult += static_cast<int32_t>(p.soldiers_stew_stacks);
            }
            hand_play_mult[i] = ench_play_mult;
            int32_t eff_dmg = single_dmg * est_hits * ench_play_mult;

            int32_t eff_blk = 0;
            if (c.id == CardId::ENTRENCH) {
                eff_blk = p.block;
                if ((rlo & RF_VAMBRACE) && !(p.relic_flags & RRF_VAMBRACE_USD)) eff_blk *= 2;
                if ((rhi & RF2_PAELS_LEGION) && p.paels_legion_cd == 0) eff_blk *= 2;
            } else if (c.id == CardId::FISTICUFFS) {
                eff_blk = calc_card_block(s, single_dmg + calc_enchant_block_add(c), false);
            } else if (base_blk > 0 && c.id != CardId::OFFERING && c.id != CardId::DRUM_OF_BATTLE && c.id != CardId::MAUL) {
                eff_blk = calc_card_block(s, base_blk + calc_enchant_block_add(c), is_defend_card(c.id));
            }
            if (c.enchant_id == static_cast<uint8_t>(EnchantId::ADROIT) && c.enchant_amt > 0) {
                eff_blk += calc_card_block(s, static_cast<int32_t>(c.enchant_amt), is_defend_card(c.id));
            }
            eff_blk *= ench_play_mult;
            hand_eff_blk[i] = eff_blk;

            bool will_exh = ((m.meta_flags & CMF_EXHAUST) || (c.flags & CF_EXHAUST) || (m.type == CT_SKILL && p_corrupt > 0)) &&
                            (c.enchant_id != static_cast<uint8_t>(EnchantId::SOULS_POWER));
            hand_exhausts[i] = will_exh;

            int32_t eot_c = 0;
            if (c.id == CardId::BURN) eot_c = upg ? 4 : 2;
            else if (c.id == CardId::WITHER) eot_c = 3 * (1 + static_cast<int32_t>(p.aeonglass_intensity));
            else if (c.id == CardId::INFECTION) eot_c = 3;
            else if (c.id == CardId::TOXIC) eot_c = 5;
            else if (c.id == CardId::BECKON) eot_c = 6;
            else if (c.id == CardId::BAD_LUCK) eot_c = 13;
            else if (c.id == CardId::DECAY) eot_c = 2;
            else if (c.id == CardId::REGRET) eot_c = p.hand.count;
            hand_eot_dmg += eot_c;

            bool playable = (s.choice.mode == CHOICE_NONE) && can_play_card_untargeted(s, i);
            bool choice_elig = false;
            if (s.choice.mode != CHOICE_NONE && is_hand_choice_mode(s.choice.mode)) {
                for (int k = 0; k < s.choice.num_candidates && k < MAX_CHOICE_CANDS; ++k) {
                    if (s.choice.candidates[k] == static_cast<uint8_t>(i)) { choice_elig = true; break; }
                }
            }

            float* f = push_token(TOK2_HAND_CARD, v2_ent_card(c.id), &hand_seq_idx[i]);
            if (f) {
                f[0]  = 1.0f;
                // ZERO slot index! f[1] = playable/cost-modified indicator instead of i/10!
                f[1]  = (c.flags & (CF_FREE_TURN | CF_FREE_COMBAT)) ? 1.0f : 0.0f;
                f[2]  = upg ? 1.0f : 0.0f;
                f[3]  = static_cast<float>(cost) / 5.0f;
                f[4]  = static_cast<float>(eff_dmg) / 30.0f;
                f[5]  = static_cast<float>(eff_blk) / 30.0f;
                f[6]  = static_cast<float>(magic) / 10.0f;
                f[7]  = (m.type == CT_ATTACK) ? 1.0f : 0.0f;
                f[8]  = (m.type == CT_SKILL)  ? 1.0f : 0.0f;
                f[9]  = (m.type == CT_POWER)  ? 1.0f : 0.0f;
                f[10] = (m.type == CT_STATUS || m.type == CT_CURSE) ? 1.0f : 0.0f;
                f[11] = (m.target == TT_ANY_ENEMY) ? 1.0f : 0.0f;
                f[12] = (m.target == TT_ALL_ENEMY) ? 1.0f : 0.0f;
                f[13] = will_exh ? 1.0f : 0.0f;
                f[14] = ((m.meta_flags & CMF_ETHEREAL) || (c.flags & CF_ETHEREAL)) ? 1.0f : 0.0f;
                f[15] = ((m.meta_flags & CMF_RETAIN) || (c.flags & CF_RETAIN)) ? 1.0f : 0.0f;
                f[16] = static_cast<float>(c.enchant_id) / 22.0f;
                f[17] = static_cast<float>(c.enchant_amt) / 10.0f;
                f[18] = (c.afflictions != 0) ? 1.0f : 0.0f;
                f[19] = playable ? 1.0f : 0.0f;
                f[20] = choice_elig ? 1.0f : 0.0f;
                f[21] = static_cast<float>(std::max<int32_t>(0, hand_play_mult[i] - 1)) / 3.0f; // Extra replays (HiddenGem/Spiral/Glam/SoldiersStew)
                f[22] = static_cast<float>(eot_c) / 15.0f;
                f[23] = (m.meta_flags & CMF_XCOST) ? 1.0f : 0.0f;
            }
        }

        const int32_t total_incoming = p_disint + p_constrict + p.pending_steam_dmg + hand_eot_dmg + sum_enemy_incoming;
        const int32_t unblocked = std::max<int32_t>(0, total_incoming - p.block);

        // Fill combat globals (56..71 + 104..115 + 120..127)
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
                const CardType eff_t = get_effective_card_type(ci, cm);
                if (eff_t == CT_ATTACK) atk++;
                else if (eff_t == CT_SKILL) skl++;
                else if (eff_t == CT_POWER) pwr++;
                else bad++;
                if (ci.flags & CF_UPGRADED) upg++;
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

        // Build Combat Legal Candidate Actions!
        if (s.choice.mode != CHOICE_NONE) {
            const uint8_t mode = s.choice.mode;
            if (is_hand_choice_mode(mode)) {
                for (int k = 0; k < s.choice.num_candidates && k < MAX_CHOICE_CANDS; ++k) {
                    uint8_t cand = s.choice.candidates[k];
                    if (cand == 0xFF) {
                        float* cf = push_cand(0, 0, CSEM_COMBAT_CHOICE_DONE, E2E_V2_ACT_CHOICE_START + MAX_HAND);
                        if (cf) { cf[0] = 1.0f; cf[1] = static_cast<float>(mode) / 10.0f; }
                    } else if (cand < p.hand.count && cand < MAX_HAND) {
                        float* cf = push_cand(hand_seq_idx[cand], 0, CSEM_COMBAT_CHOICE, E2E_V2_ACT_CHOICE_START + cand);
                        if (cf) {
                            cf[0] = 1.0f;
                            cf[1] = static_cast<float>(mode) / 10.0f;
                            cf[2] = static_cast<float>(hand_cost[cand]) / 5.0f;
                            cf[3] = (p.hand.cards[cand].flags & CF_UPGRADED) ? 1.0f : 0.0f;
                        }
                    }
                }
            } else if (mode == CHOICE_KNOWLEDGE_CURSE) {
                for (int k = 0; k < 2; ++k) {
                    int16_t oseq = 0;
                    int32_t eid = V2_ENT_OFF_FX + 24 + (k == 0 ? 0 : (1 + s.choice.pending_curse_rank));
                    float* f = push_token(TOK2_OFFER, eid, &oseq);
                    if (f) {
                        f[0] = 1.0f;
                        f[1] = (k == 0) ? static_cast<float>(6 + s.choice.pending_curse_rank) / 10.0f : 0.0f;
                        f[2] = (k == 1) ? static_cast<float>(1 + s.choice.pending_curse_rank) / 3.0f : 0.0f;
                        f[6] = static_cast<float>(mode) / 10.0f;
                    }
                    float* cf = push_cand(oseq, 0, CSEM_COMBAT_CHOICE, E2E_V2_ACT_CHOICE_START + k);
                    if (cf) {
                        cf[0] = (k == 0) ? static_cast<float>(6 + s.choice.pending_curse_rank) / 10.0f : 0.0f;
                        cf[1] = (k == 1) ? 1.0f : 0.0f;
                    }
                }
            } else {
                // Non-hand card choices: DISCOVER / HEADBUTT / LIQUID_MEMORIES / DROPLET_PRECOG (un-truncated up to MAX_CHOICE_CANDS!)
                // Deduplicate identical (id, upg, enchant_id, enchant_amt, cost, misc) cards in discard/draw so even huge piles show every distinct card!
                struct SeenChoice { CardId id; uint8_t upg; uint8_t eid; uint8_t eamt; int8_t cost; int16_t misc; };
                SeenChoice seen[MAX_CHOICE_CANDS];
                int n_seen = 0;
                for (int k = 0; k < s.choice.num_candidates && k < MAX_CHOICE_CANDS; ++k) {
                    CardId cid = CardId::NONE;
                    uint8_t upg = 0, eid = 0, eamt = 0;
                    int8_t ccost = 0;
                    int16_t cmisc = 0;
                    if (mode == CHOICE_DISCOVER_CARD && k < 3) {
                        cid = s.choice.discover_ids[k];
                        upg = (s.choice.pending_exhaust & 1) ? 1 : 0; // bit0: Toolbox+Bellows / Abundance upgrades chosen card!
                        if (s.choice.pending_draw == 0) {
                            ccost = 0; // Potion discover: free this turn
                        } else if (cid != CardId::NONE) {
                            // Toolbox discover: normal combat cost (accounting for Bellows upgrade / Corruption / etc.)
                            const CardMeta dcm = get_card_meta(cid);
                            CardInstance tmp_c{};
                            tmp_c.id = cid;
                            tmp_c.cost_override = -1;
                            if (upg) tmp_c.flags |= CF_UPGRADED;
                            ccost = get_card_cost_fast(s, tmp_c, dcm, get_effective_card_type(tmp_c, dcm), has_corrupt_b, has_free_atk_b, dampened_b, p_tangled);
                        }
                    } else if (mode == CHOICE_HEADBUTT_DISCARD || mode == CHOICE_LIQUID_MEMORIES) {
                        uint8_t dslot = s.choice.candidates[k];
                        if (dslot < p.discard.count) {
                            const auto& dc = p.discard.cards[dslot];
                            cid = dc.id; upg = (dc.flags & CF_UPGRADED) ? 1 : 0; eid = dc.enchant_id; eamt = dc.enchant_amt; cmisc = dc.misc;
                            const CardMeta dcm = get_card_meta(cid);
                            ccost = (mode == CHOICE_LIQUID_MEMORIES) ? 0
                                : get_card_cost_fast(s, dc, dcm, get_effective_card_type(dc, dcm), has_corrupt_b, has_free_atk_b, dampened_b, p_tangled);
                        }
                    } else if (mode == CHOICE_DROPLET_PRECOG) {
                        uint8_t drslot = s.choice.candidates[k];
                        if (drslot < p.draw.count) {
                            const auto& dc = p.draw.cards[drslot];
                            cid = dc.id; upg = (dc.flags & CF_UPGRADED) ? 1 : 0; eid = dc.enchant_id; eamt = dc.enchant_amt; cmisc = dc.misc;
                            const CardMeta dcm = get_card_meta(cid);
                            ccost = get_card_cost_fast(s, dc, dcm, get_effective_card_type(dc, dcm), has_corrupt_b, has_free_atk_b, dampened_b, p_tangled);
                        }
                    }
                    if (cid == CardId::NONE) continue;
                    bool dup = false;
                    if (mode != CHOICE_DISCOVER_CARD) {
                        for (int j = 0; j < n_seen; ++j) {
                            if (seen[j].id == cid && seen[j].upg == upg && seen[j].eid == eid &&
                                seen[j].eamt == eamt && seen[j].cost == ccost && seen[j].misc == cmisc) { dup = true; break; }
                        }
                    }
                    if (dup) continue;
                    if (n_seen < MAX_CHOICE_CANDS) seen[n_seen++] = {cid, upg, eid, eamt, ccost, cmisc};

                    const CardMeta cm = get_card_meta(cid);
                    CardInstance tmp_meta_c{};
                    tmp_meta_c.id = cid;
                    tmp_meta_c.misc = cmisc;
                    const CardType eff_ct = get_effective_card_type(tmp_meta_c, cm);
                    int32_t cdmg = (cid == CardId::MAD_SCIENCE && (cmisc & 0x4000))
                        ? ((eff_ct == CT_ATTACK) ? (cmisc & 0xFF) : 0)
                        : ((upg ? cm.upg_dmg : cm.base_dmg) + ((eff_ct == CT_ATTACK && cid != CardId::MAD_SCIENCE) ? cmisc : 0));
                    int32_t cblk = (cid == CardId::MAD_SCIENCE && (cmisc & 0x4000))
                        ? ((eff_ct == CT_SKILL) ? (cmisc & 0xFF) : 0)
                        : (upg ? cm.upg_blk : cm.base_blk);
                    int16_t oseq = 0;
                    float* f = push_token(TOK2_OFFER, v2_ent_card(cid), &oseq);
                    if (f) {
                        f[0] = 1.0f;
                        // ZERO choice index! Pure semantic card attributes:
                        f[2] = upg ? 1.0f : 0.0f;
                        f[3] = static_cast<float>(ccost) / 5.0f;
                        f[4] = static_cast<float>(cdmg) / 30.0f;
                        f[5] = static_cast<float>(cblk) / 30.0f;
                        f[6] = static_cast<float>(mode) / 10.0f;
                        f[7] = (eff_ct == CT_ATTACK) ? 1.0f : 0.0f;
                        f[8] = (eff_ct == CT_SKILL)  ? 1.0f : 0.0f;
                        f[9] = (eff_ct == CT_POWER)  ? 1.0f : 0.0f;
                        f[10] = static_cast<float>(eid) / 22.0f;
                        f[11] = static_cast<float>(eamt) / 10.0f;
                    }
                    float* cf = push_cand(oseq, 0, CSEM_COMBAT_CHOICE, E2E_V2_ACT_CHOICE_START + k);
                    if (cf) {
                        cf[0] = static_cast<float>(cdmg) / 30.0f;
                        cf[1] = static_cast<float>(cblk) / 30.0f;
                        cf[2] = static_cast<float>(ccost) / 5.0f;
                        cf[3] = upg ? 1.0f : 0.0f;
                    }
                }
            }
        } else {
            // Normal combat turn: End Turn + Playable Cards + Usable Potions
            {
                float* cf = push_cand(0, 0, CSEM_END_TURN, 0);
                if (cf) {
                    int32_t ori_blk = (((rlo & RF_ORICHALCUM) && p.block == 0) ? 6 : 0)
                                    + (((p.event_relic_mask & ERF_FAKE_ORICHALCUM) && p.block == 0) ? 3 : 0);
                    int32_t eot_unblk = std::max<int32_t>(0, total_incoming - (static_cast<int32_t>(p.block) + ori_blk));
                    cf[4]  = -static_cast<float>(eot_unblk) / 30.0f;
                    cf[5]  = static_cast<float>(p.energy) / 5.0f;
                    cf[8]  = ((rlo & RF_ART_OF_WAR) && p.attacks_played_turn == 0) ? 1.0f : 0.0f;
                    cf[9]  = ((rlo & RF_POCKETWATCH) && p.cards_played_turn <= 3) ? 1.0f : 0.0f;
                    cf[10] = (ori_blk > 0) ? 1.0f : 0.0f;
                }
            }

            // Playable hand cards (deduplicate identical hand cards for candidate list; permutation-invariant!)
            for (int i = 0; i < p.hand.count && i < MAX_HAND; ++i) {
                const CardInstance& ci = p.hand.cards[i];
                bool dup = false;
                for (int j = 0; j < i; ++j) {
                    const CardInstance& cj = p.hand.cards[j];
                    if (cj.id == ci.id && cj.flags == ci.flags &&
                        cj.cost_override == ci.cost_override &&
                        cj.cost_delta_turn == ci.cost_delta_turn &&
                        cj.cost_delta_until_played == ci.cost_delta_until_played &&
                        cj.misc == ci.misc && cj.enchant_id == ci.enchant_id &&
                        cj.enchant_amt == ci.enchant_amt && cj.enchant_flags == ci.enchant_flags &&
                        cj.enchant_extra == ci.enchant_extra && cj.afflictions == ci.afflictions) {
                        dup = true; break;
                    }
                }
                if (dup) continue;
                if (!can_play_card_untargeted(s, i)) continue;

                const CardMeta& cm = hand_meta[i];
                auto fill_card_cf = [&](float* cf, const CardConseq1Ply& cq) {
                    if (!cf) return;
                    cf[0]  = static_cast<float>(cq.total_dmg) / 30.0f;
                    cf[1]  = static_cast<float>(cq.hp_dmg) / 30.0f;
                    cf[2]  = cq.kills_target;
                    cf[3]  = cq.kills_all;
                    cf[4]  = static_cast<float>(cq.inc_reduction) / 30.0f;
                    cf[5]  = static_cast<float>(cq.net_energy) / 5.0f;
                    cf[6]  = cq.trig_pen_nib;
                    cf[7]  = cq.trig_nunchaku;
                    cf[8]  = cq.breaks_aow;
                    cf[9]  = cq.breaks_pw;
                    cf[10] = cq.trig_ctr_relic;
                    cf[11] = static_cast<float>(cq.eff_blk) / 30.0f;
                    cf[12] = static_cast<float>(hand_cost[i]) / 5.0f;
                    cf[13] = hand_exhausts[i] ? 1.0f : 0.0f;
                    cf[14] = cq.vuln_applied;
                    cf[15] = cq.hp_frac_removed;
                };

                if (cm.target == TT_ANY_ENEMY) {
                    int ne = std::min<int>(s.num_enemies, MAX_ENEMIES);
                    for (int t = 0; t < ne; ++t) {
                        if (!s.enemies[t].alive || (s.enemies[t].flags & EF_REVIVING)) continue;
                        CardConseq1Ply cq = compute_card_conseq_1ply(
                            s, ci, cm, hand_cost[i], hand_base_dmg[i], hand_est_hits[i],
                            hand_play_mult[i], hand_eff_blk[i], hand_exhausts[i], t,
                            enemy_incoming, total_incoming, alive_targetable_cnt, p_gigant_b);
                        float* cf = push_cand(hand_seq_idx[i], enemy_seq_idx[t], CSEM_PLAY_CARD_TARGET, 1 + i * 6 + t);
                        fill_card_cf(cf, cq);
                    }
                } else {
                    CardConseq1Ply cq = compute_card_conseq_1ply(
                        s, ci, cm, hand_cost[i], hand_base_dmg[i], hand_est_hits[i],
                        hand_play_mult[i], hand_eff_blk[i], hand_exhausts[i], -1,
                        enemy_incoming, total_incoming, alive_targetable_cnt, p_gigant_b);
                    float* cf = push_cand(hand_seq_idx[i], 0, CSEM_PLAY_CARD_SELF, 1 + i * 6);
                    fill_card_cf(cf, cq);
                }
            }

            // Usable Combat Potions (deduplicate identical potions in belt for candidate list!)
            if (s.potions_enabled) {
                const float room_imp = (r.current_room_type == MPT_BOSS) ? 1.0f : ((r.current_room_type == MPT_ELITE) ? 0.5f : 0.0f);
                for (int sl = 0; sl < n_pot_slots; ++sl) {
                    PotionId pid = p.potions[sl];
                    if (pid == PotionId::NONE) continue;
                    bool dup_p = false;
                    for (int j = 0; j < sl; ++j) if (p.potions[j] == pid) { dup_p = true; break; }
                    if (dup_p) continue;
                    const PotionMeta pm = get_potion_meta(pid);
                    if (!pm.usable_in_combat) continue;
                    int base_act = (sl < 3) ? (61 + sl * 6) : (100 + (sl - 3) * 6);

                    if (pm.target == TT_ANY_ENEMY) {
                        for (int t = 0; t < s.num_enemies && t < MAX_ENEMIES; ++t) {
                            if (!can_use_potion(s, sl, t)) continue;
                            float* cf = push_cand(potion_seq_idx[sl], enemy_seq_idx[t], CSEM_USE_POTION_TARGET, base_act + t);
                            if (cf) {
                                const EnemyState& e = s.enemies[t];
                                int32_t raw_d = (pid == PotionId::FIRE_POTION) ? 20 : ((pid == PotionId::POTION_SHAPED_ROCK) ? 15 : 0);
                                if (raw_d > 0 && e.powers.get(PowerId::INTANGIBLE_POWER) > 0) raw_d = 1;
                                int32_t hd = std::max<int32_t>(0, raw_d - static_cast<int32_t>(e.block));
                                bool kills = (raw_d > 0 && !(e.flags & EF_ABOUT_TO_BLOW) && hd >= e.hp);
                                int32_t ir = 0;
                                if (kills) ir = enemy_incoming[t];
                                else if (pid == PotionId::WEAK_POTION && e.powers.get(PowerId::WEAK_POWER) == 0 && e.powers.get(PowerId::ARTIFACT_POWER) == 0)
                                    ir = enemy_incoming[t] / 4;
                                // Exact sts2.dll SurroundedPower: targeted potion turns player to face target!
                                if (p.powers.get(PowerId::SURROUNDED_POWER) > 0 && !kills) {
                                    int8_t after_facing = surrounded_enemy_side(e, t);
                                    if (p.facing_enemy != after_facing) {
                                        for (int ei = 0; ei < s.num_enemies && ei < MAX_ENEMIES; ++ei) {
                                            const EnemyState& oe = s.enemies[ei];
                                            if (!oe.alive || oe.intent_hits <= 0 || oe.intent_dmg <= 0) continue;
                                            bool after_back = (surrounded_enemy_side(oe, ei) != after_facing);
                                            int32_t after_inc = calc_attack_damage(oe.intent_dmg, oe.powers, p.powers, false, true, 0, after_back) * oe.intent_hits;
                                            ir += (enemy_incoming[ei] - after_inc);
                                        }
                                    }
                                }
                                int32_t u0 = std::max<int32_t>(0, total_incoming - p.block);
                                int32_t u1 = std::max<int32_t>(0, std::max<int32_t>(0, total_incoming - ir) - p.block);
                                cf[0] = static_cast<float>(raw_d) / 30.0f;
                                cf[1] = static_cast<float>(hd) / 30.0f;
                                cf[2] = kills ? 1.0f : 0.0f;
                                cf[3] = (kills && alive_targetable_cnt == 1) ? 1.0f : 0.0f;
                                cf[4] = static_cast<float>(u0 - u1) / 30.0f;
                                cf[11] = room_imp;
                                cf[12] = static_cast<float>(cur_pots_held) / static_cast<float>(std::max<int>(1, r.potion_slots));
                                cf[14] = (pid == PotionId::VULNERABLE_POTION && e.powers.get(PowerId::ARTIFACT_POWER) == 0) ? 1.0f : 0.0f;
                                cf[15] = (e.hp > 0) ? std::min(1.0f, static_cast<float>(hd) / static_cast<float>(e.hp)) : 0.0f;
                            }
                        }
                    } else if (can_use_potion(s, sl, 0)) {
                        float* cf = push_cand(potion_seq_idx[sl], 0, CSEM_USE_POTION_SELF, base_act);
                        if (cf) {
                            int32_t aoe_d = (pid == PotionId::EXPLOSIVE_AMPOULE) ? 10 : ((pid == PotionId::FOUL_POTION) ? 12 : 0);
                            int32_t tot_d = 0, tot_hd = 0, kills = 0, ir = 0;
                            if (aoe_d > 0) {
                                for (int ei = 0; ei < s.num_enemies && ei < MAX_ENEMIES; ++ei) {
                                    if (!s.enemies[ei].alive || (s.enemies[ei].flags & EF_REVIVING)) continue;
                                    int32_t d = (s.enemies[ei].powers.get(PowerId::INTANGIBLE_POWER) > 0) ? 1 : aoe_d;
                                    int32_t hd = std::max<int32_t>(0, d - static_cast<int32_t>(s.enemies[ei].block));
                                    tot_d += d; tot_hd += hd;
                                    if (!(s.enemies[ei].flags & EF_ABOUT_TO_BLOW) && hd >= s.enemies[ei].hp) { kills++; ir += enemy_incoming[ei]; }
                                }
                            }
                            int32_t p_blk = (pid == PotionId::BLOCK_POTION) ? 12 :
                                            (pid == PotionId::SHIP_IN_A_BOTTLE) ? 10 :
                                            (pid == PotionId::FORTIFIER) ? (p.block * 2) : 0;
                            if (pid == PotionId::SHACKLING_POTION) {
                                for (int ei = 0; ei < s.num_enemies && ei < MAX_ENEMIES; ++ei) {
                                    if (s.enemies[ei].alive && s.enemies[ei].intent_hits > 0 && s.enemies[ei].powers.get(PowerId::ARTIFACT_POWER) == 0)
                                        ir += std::min<int32_t>(enemy_incoming[ei], 7 * s.enemies[ei].intent_hits);
                                }
                            }
                            int32_t u0 = std::max<int32_t>(0, total_incoming - p.block);
                            int32_t u1 = std::max<int32_t>(0, std::max<int32_t>(0, total_incoming - ir) - (p.block + p_blk));
                            int32_t e_gain = (pid == PotionId::ENERGY_POTION) ? 2 :
                                             ((pid == PotionId::CURE_ALL || pid == PotionId::RADIANT_TINCTURE) ? 1 : 0);
                            cf[0] = static_cast<float>(tot_d) / 30.0f;
                            cf[1] = static_cast<float>(tot_hd) / 30.0f;
                            cf[2] = (alive_targetable_cnt > 0) ? (static_cast<float>(kills) / static_cast<float>(alive_targetable_cnt)) : 0.0f;
                            cf[3] = (alive_targetable_cnt > 0 && kills >= alive_targetable_cnt) ? 1.0f : 0.0f;
                            cf[4] = static_cast<float>(u0 - u1) / 30.0f;
                            cf[5] = static_cast<float>(e_gain) / 5.0f;
                            cf[11] = room_imp;
                            cf[12] = static_cast<float>(cur_pots_held) / static_cast<float>(std::max<int>(1, r.potion_slots));
                        }
                    }
                }
            }
        }
    } else {
        // =====================================================================
        // MACRO PHASES: Strictly position-independent offer tokens & candidates!
        // =====================================================================
        switch (r.phase) {
            case PHASE_MAP: {
                int next_r = r.map.cur_row + 1;
                uint8_t cm = r.map.get_next_col_mask(r.winged_boots_charges > 0);
                uint8_t nat = r.map.get_next_col_mask(false);
                if (cm == 0) cm = static_cast<uint8_t>(1u << 3);
                const bool fc_active = (r.fur_coat_act == r.act);
                auto count_fc_ahead = [&](int start_row, int start_col) noexcept -> int {
                    if (!fc_active || start_row >= MAX_MAP_ROWS) return 0;
                    int cnt = (r.fur_coat_marked[start_row] & (1u << start_col)) ? 1 : 0;
                    uint8_t reach_m = static_cast<uint8_t>(1u << start_col);
                    for (int rr = start_row; rr < r.map.boss_row() && rr + 1 < MAX_MAP_ROWS && rr < start_row + 3; ++rr) {
                        uint8_t nxt = 0;
                        uint8_t cur = reach_m;
                        while (cur) {
                            int cc = __builtin_ctz(cur);
                            cur &= static_cast<uint8_t>(cur - 1);
                            nxt |= r.map.child_mask[rr][cc];
                        }
                        reach_m = nxt;
                        cnt += __builtin_popcount(static_cast<unsigned>(reach_m & r.fur_coat_marked[rr + 1]));
                    }
                    return cnt;
                };
                for (int c = 0; c < MAP_WIDTH; ++c) {
                    if (!(cm & (1u << c))) continue;
                    uint8_t pt = (next_r < MAX_MAP_ROWS) ? r.map.point_type[next_r][c] : MPT_BOSS;
                    int16_t mseq = 0;
                    float* f = push_token(TOK2_MAP_NODE, V2_ENT_OFF_MAP_PT + pt, &mseq);
                    bool wb_jump = !(nat & (1u << c));
                    bool is_fc = fc_active && (next_r < MAX_MAP_ROWS) && ((r.fur_coat_marked[next_r] & (1u << c)) != 0);
                    int fc_ahead = fc_active ? count_fc_ahead(next_r, c) : 0;
                    if (f) {
                        f[0]  = 1.0f;
                        f[1]  = static_cast<float>(c - r.map.cur_col) / 6.0f; // relative 2D DAG geometry
                        f[2]  = 1.0f / 3.0f; // depth = 1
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
                            f[18] = static_cast<float>(__builtin_popcount(r.map.child_mask[next_r][c])) / 4.0f;
                        }
                        f[17] = wb_jump ? 1.0f : 0.0f;
                        f[19] = static_cast<float>(c) / 6.0f; // 2D map column coordinate
                        f[20] = is_fc ? 1.0f : 0.0f;          // FurCoat 1-HP marked node!
                        f[21] = static_cast<float>(std::min(4, fc_ahead)) / 4.0f;
                    }
                    float* cf = push_cand(mseq, 0, CSEM_MAP_MOVE, E2E_ACT_MAP_START + c);
                    if (cf) {
                        cf[0] = wb_jump ? 1.0f : 0.0f;
                        cf[1] = (pt == MPT_ELITE) ? 1.0f : 0.0f;
                        cf[2] = (pt == MPT_REST_SITE) ? 1.0f : 0.0f;
                        cf[3] = (pt == MPT_SHOP) ? 1.0f : 0.0f;
                        cf[4] = (pt == MPT_MONSTER) ? 1.0f : 0.0f;
                        cf[5] = (pt == MPT_UNKNOWN) ? 1.0f : 0.0f;
                        cf[6] = (pt == MPT_BOSS) ? 1.0f : 0.0f;
                        if (next_r < MAX_MAP_ROWS) {
                            cf[7]  = static_cast<float>(r.map.max_elites_ahead[next_r][c]) / 6.0f;
                            cf[8]  = static_cast<float>(r.map.max_rests_ahead[next_r][c]) / 6.0f;
                            cf[9]  = static_cast<float>(r.map.dist_to_rest[next_r][c]) / 10.0f;
                            cf[10] = static_cast<float>(r.map.dist_to_elite[next_r][c]) / 10.0f;
                        }
                        cf[11] = is_fc ? 1.0f : 0.0f;
                        cf[12] = static_cast<float>(std::min(4, fc_ahead)) / 4.0f;
                    }
                }
                break;
            }
            case PHASE_CARD_REWARD: {
                for (int i = 0; i < r.num_card_offers && i < MAX_CARD_REWARD_OPTS; ++i) {
                    const CardOffer& co = r.card_offers[i];
                    const CardMeta cm = get_card_meta(co.id);
                    int16_t oseq = 0;
                    float* f = push_token(TOK2_OFFER, v2_ent_card(co.id), &oseq);
                    if (f) {
                        f[0] = 1.0f;
                        // ZERO offer index!
                        f[2] = co.upgraded ? 1.0f : 0.0f;
                        f[3] = static_cast<float>(cm.cost) / 5.0f;
                        f[4] = static_cast<float>(co.upgraded ? cm.upg_dmg : cm.base_dmg) / 30.0f;
                        f[5] = static_cast<float>(co.upgraded ? cm.upg_blk : cm.base_blk) / 30.0f;
                        f[6] = static_cast<float>(co.rarity) / 4.0f;
                        f[7] = (cm.type == CT_ATTACK) ? 1.0f : 0.0f;
                        f[8] = (cm.type == CT_SKILL) ? 1.0f : 0.0f;
                        f[9] = (cm.type == CT_POWER) ? 1.0f : 0.0f;
                        f[10] = static_cast<float>(co.enchant_id) / 22.0f;
                        f[11] = static_cast<float>(co.enchant_amt) / 10.0f;
                    }
                    float* cf = push_cand(oseq, 0, CSEM_CARD_REWARD_TAKE, E2E_ACT_OPT_START + i);
                    if (cf) {
                        cf[0] = co.upgraded ? 1.0f : 0.0f;
                        cf[1] = static_cast<float>(co.rarity) / 4.0f;
                        cf[2] = static_cast<float>(cm.cost) / 5.0f;
                        cf[3] = (co.enchant_id != 0) ? 1.0f : 0.0f;
                    }
                }
                if (r.card_reward_can_reroll && (r.macro_relic_mask & MRF_DRIFTWOOD)) {
                    float* cf = push_cand(0, 0, CSEM_CARD_REWARD_REROLL, E2E_V2_ACT_CARD_REROLL);
                    if (cf) cf[0] = 1.0f;
                }
                if (r.card_reward_is_select != 1 || r.num_card_offers == 0) {
                    push_cand(0, 0, CSEM_CARD_REWARD_SKIP, E2E_ACT_OPT_START + 4);
                }
                break;
            }
            case PHASE_SHOP: {
                if (r.in_fake_shop) {
                    if (float* ef = push_token(TOK2_EVENT_CTX, v2_ent_event(120))) {
                        ef[0] = 1.0f;
                        ef[3] = 1.0f; // FakeMerchant shop context
                    }
                    for (int i = 0; i < 6; ++i) {
                        if (r.fake_shop_sold[i] || r.fake_shop_cats[i] >= kNumRelicCatalog) continue;
                        const int16_t price = r.fake_shop_prices[i];
                        const bool can_buy = (r.gold >= price);
                        int16_t oseq = 0;
                        float* f = push_token(TOK2_OFFER, v2_ent_relic(kRelicCatalog[r.fake_shop_cats[i]].id), &oseq);
                        if (f) {
                            f[0] = 1.0f;
                            f[2] = static_cast<float>(price) / 200.0f;
                            f[3] = can_buy ? 1.0f : 0.0f;
                            f[4] = static_cast<float>(kRelicCatalog[r.fake_shop_cats[i]].rarity) / 7.0f;
                            f[5] = 1.0f; // FakeMerchant shop relic marker
                        }
                        if (can_buy) {
                            float* cf = push_cand(oseq, 0, CSEM_SHOP_BUY_RELIC, E2E_ACT_SHOP_START + i);
                            if (cf) {
                                cf[0] = static_cast<float>(price) / 200.0f;
                                cf[1] = static_cast<float>(r.gold - price) / 300.0f;
                                cf[2] = static_cast<float>(kRelicCatalog[r.fake_shop_cats[i]].rarity) / 7.0f;
                                cf[3] = 1.0f; // FakeMerchant shop relic marker
                            }
                        }
                    }
                    push_cand(0, 0, CSEM_SHOP_LEAVE, E2E_ACT_SHOP_START + 14);
                    break;
                }
                for (int i = 0; i < 7; ++i) {
                    const auto& sc = r.shop.cards[i];
                    if (sc.sold) continue;
                    const CardMeta cm = get_card_meta(sc.id);
                    const bool can_buy = (r.gold >= sc.price && r.deck_count < MAX_MASTER_DECK);
                    int16_t oseq = 0;
                    float* f = push_token(TOK2_OFFER, v2_ent_card(sc.id), &oseq);
                    if (f) {
                        f[0] = 1.0f;
                        f[2] = static_cast<float>(sc.price) / 200.0f;
                        f[3] = can_buy ? 1.0f : 0.0f;
                        f[4] = sc.on_sale ? 1.0f : 0.0f;
                        f[5] = sc.upgraded ? 1.0f : 0.0f;
                        f[6] = static_cast<float>(cm.cost) / 5.0f;
                        f[7] = static_cast<float>(sc.rarity) / 4.0f;
                        f[8] = sc.is_colorless ? 1.0f : 0.0f;
                        f[10] = static_cast<float>(sc.enchant_id) / 22.0f;
                        f[11] = (cm.type == CT_ATTACK) ? 1.0f : 0.0f;
                        f[12] = (cm.type == CT_SKILL) ? 1.0f : 0.0f;
                        f[13] = (cm.type == CT_POWER) ? 1.0f : 0.0f;
                    }
                    if (can_buy) {
                        float* cf = push_cand(oseq, 0, CSEM_SHOP_BUY_CARD, E2E_ACT_SHOP_START + i);
                        if (cf) {
                            cf[0] = static_cast<float>(sc.price) / 200.0f;
                            cf[1] = static_cast<float>(r.gold - sc.price) / 300.0f;
                            cf[2] = sc.on_sale ? 1.0f : 0.0f;
                            cf[3] = sc.upgraded ? 1.0f : 0.0f;
                        }
                    }
                }
                for (int i = 0; i < 3; ++i) {
                    const auto& sr = r.shop.relics[i];
                    if (sr.sold || sr.catalog_idx >= kNumRelicCatalog) continue;
                    const bool can_buy = (r.gold >= sr.price);
                    int16_t oseq = 0;
                    float* f = push_token(TOK2_OFFER, v2_ent_relic(kRelicCatalog[sr.catalog_idx].id), &oseq);
                    if (f) {
                        f[0] = 1.0f;
                        f[2] = static_cast<float>(sr.price) / 200.0f;
                        f[3] = can_buy ? 1.0f : 0.0f;
                        f[4] = static_cast<float>(kRelicCatalog[sr.catalog_idx].rarity) / 7.0f;
                    }
                    if (can_buy) {
                        float* cf = push_cand(oseq, 0, CSEM_SHOP_BUY_RELIC, E2E_ACT_SHOP_START + 7 + i);
                        if (cf) {
                            cf[0] = static_cast<float>(sr.price) / 200.0f;
                            cf[1] = static_cast<float>(r.gold - sr.price) / 300.0f;
                            cf[2] = static_cast<float>(kRelicCatalog[sr.catalog_idx].rarity) / 7.0f;
                        }
                    }
                }
                for (int i = 0; i < 3; ++i) {
                    const auto& sp = r.shop.potions[i];
                    if (sp.sold) continue;
                    const bool can_buy = (!(r.combat_relic_hi & RF2_SOZU) && r.potions_held < r.potion_slots && r.gold >= sp.price);
                    int16_t oseq = 0;
                    float* f = push_token(TOK2_OFFER, v2_ent_potion(sp.id), &oseq);
                    if (f) {
                        f[0] = 1.0f;
                        f[2] = static_cast<float>(sp.price) / 200.0f;
                        f[3] = can_buy ? 1.0f : 0.0f;
                        f[4] = static_cast<float>(sp.rarity) / 4.0f;
                    }
                    if (can_buy) {
                        float* cf = push_cand(oseq, 0, CSEM_SHOP_BUY_POTION, E2E_ACT_SHOP_START + 10 + i);
                        if (cf) {
                            cf[0] = static_cast<float>(sp.price) / 200.0f;
                            cf[1] = static_cast<float>(r.gold - sp.price) / 300.0f;
                            cf[2] = static_cast<float>(sp.rarity) / 4.0f;
                        }
                    }
                }
                if (!r.shop.remove_used_here && r.gold >= r.shop.remove_price && r.deck_count > 1 && run_has_removable_card(r)) {
                    float* cf = push_cand(0, 0, CSEM_SHOP_REMOVE, E2E_ACT_SHOP_START + 13);
                    if (cf) {
                        cf[0] = static_cast<float>(r.shop.remove_price) / 200.0f;
                        cf[1] = static_cast<float>(r.gold - r.shop.remove_price) / 300.0f;
                    }
                }
                push_cand(0, 0, CSEM_SHOP_LEAVE, E2E_ACT_SHOP_START + 14);
                break;
            }
            case PHASE_ANCIENT:
            case PHASE_EVENT: {
                // Dedicated Event / Ancient context token (distinct d_model embedding per event & Ancient!)
                if (float* ef = push_token(TOK2_EVENT_CTX, v2_ent_event(r.cur_event_id))) {
                    ef[0] = 1.0f;
                    ef[1] = static_cast<float>(r.event_page_step) / 4.0f;
                    ef[2] = static_cast<float>(r.endless_conveyor_grabs) / 5.0f;
                    ef[3] = (r.phase == PHASE_ANCIENT) ? 1.0f : 0.0f;
                    ef[4] = static_cast<float>(r.event_combat_tag) / 7.0f;
                }
                bool any_enabled = false;
                for (int i = 0; i < r.num_event_opts && i < MAX_EVENT_OPTS; ++i) {
                    const EventOptionDef& o = r.event_opts[i];
                    int32_t eid = V2_ENT_OFF_FX + o.effect_kind;
                    const bool is_future_pot = (r.phase == PHASE_EVENT && r.cur_event_id == 54 && i < 3 &&
                        r.future_pot_slot[i] < MAX_POTIONS && r.potions[r.future_pot_slot[i]] != PotionId::NONE);
                    if (is_future_pot) {
                        eid = v2_ent_potion(r.potions[r.future_pot_slot[i]]);
                    } else if ((o.effect_kind == EVFX_GAIN_RELIC || o.effect_kind == EVFX_EVENT_COMBAT) && o.relic_cat_idx < kNumRelicCatalog) {
                        eid = v2_ent_relic(kRelicCatalog[o.relic_cat_idx].id);
                    } else if (o.effect_kind == EVFX_ENCHANT_SELECT && o.enchant_id > 0) {
                        eid = V2_ENT_OFF_ENCHANT + o.enchant_id;
                    } else if (o.card_id != CardId::NONE) {
                        eid = v2_ent_card(o.card_id);
                    }
                    int16_t oseq = 0;
                    float* f = push_token(TOK2_OFFER, eid, &oseq);
                    if (f) {
                        f[0] = o.enabled ? 1.0f : 0.0f;
                        // ZERO option index!
                        f[2] = static_cast<float>(o.effect_kind) / 16.0f;
                        f[3] = static_cast<float>(o.hp_delta) / 30.0f;
                        f[4] = static_cast<float>(o.max_hp_delta) / 20.0f;
                        f[5] = static_cast<float>(o.gold_delta) / 200.0f;
                        f[6] = (o.curse_id != CardId::NONE) ? 1.0f : 0.0f;
                        f[7] = static_cast<float>(o.enchant_id) / 22.0f;
                        f[8] = static_cast<float>(o.enchant_amt) / 10.0f;
                        f[9] = static_cast<float>(o.param) / 5.0f;
                        f[10] = static_cast<float>(o.sub_param) / 5.0f;
                        if (is_future_pot) {
                            f[12] = static_cast<float>(r.future_pot_rar[i]) / 4.0f;
                            f[13] = (r.future_pot_type[i] == CT_ATTACK) ? 1.0f : 0.0f;
                            f[14] = (r.future_pot_type[i] == CT_SKILL) ? 1.0f : 0.0f;
                            f[15] = (r.future_pot_type[i] == CT_POWER) ? 1.0f : 0.0f;
                        }
                    }
                    // Bind sacrificed relic (RelicTrader / Ranwid) or specific Curse CardId to cand_dst_tok!
                    int16_t dst_seq = 0;
                    if (r.phase == PHASE_EVENT && (r.cur_event_id == 49 || r.cur_event_id == 39) &&
                        i < 3 && r.event_give_relic_cat[i] < kNumRelicCatalog) {
                        float* df = push_token(TOK2_OFFER, v2_ent_relic(kRelicCatalog[r.event_give_relic_cat[i]].id), &dst_seq);
                        if (df) {
                            df[0] = 1.0f;
                            df[4] = static_cast<float>(kRelicCatalog[r.event_give_relic_cat[i]].rarity) / 7.0f;
                            df[11] = 1.0f; // Sacrifice / cost token marker
                        }
                    } else if (o.curse_id != CardId::NONE) {
                        float* df = push_token(TOK2_OFFER, v2_ent_card(o.curse_id), &dst_seq);
                        if (df) {
                            df[0] = 1.0f;
                            df[6] = 1.0f;  // Curse cost marker
                            df[11] = 1.0f; // Sacrifice / cost token marker
                        }
                    }
                    if (o.enabled) {
                        any_enabled = true;
                        float* cf = push_cand(oseq, dst_seq, CSEM_EVENT_OPT, E2E_ACT_OPT_START + i);
                        if (cf) {
                            cf[0] = static_cast<float>(o.hp_delta) / 30.0f;
                            cf[1] = static_cast<float>(o.max_hp_delta) / 20.0f;
                            cf[2] = static_cast<float>(o.gold_delta) / 200.0f;
                            cf[3] = (o.curse_id != CardId::NONE) ? 1.0f : 0.0f;
                            cf[4] = static_cast<float>(o.effect_kind) / 16.0f;
                            if (is_future_pot) {
                                cf[5] = static_cast<float>(r.future_pot_rar[i]) / 4.0f;
                                cf[6] = (r.future_pot_type[i] == CT_ATTACK) ? 1.0f : 0.0f;
                                cf[7] = (r.future_pot_type[i] == CT_SKILL) ? 1.0f : 0.0f;
                                cf[8] = (r.future_pot_type[i] == CT_POWER) ? 1.0f : 0.0f;
                            } else {
                                cf[5] = static_cast<float>(o.param) / 5.0f;
                                cf[6] = static_cast<float>(o.sub_param) / 5.0f;
                                cf[7] = (dst_seq != 0) ? 1.0f : 0.0f;
                            }
                        }
                    }
                }
                if (!any_enabled) push_cand(0, 0, CSEM_EVENT_OPT, E2E_ACT_OPT_START + 0);
                break;
            }
            case PHASE_REST_SITE: {
                bool has_upg = false;
                for (int i = 0; i < r.deck_count; ++i) if (is_card_upgradable_master(r.deck[i])) { has_upg = true; break; }
                int n_rem = 0;
                for (int i = 0; i < r.deck_count; ++i) if (is_card_removable_master(r.deck[i])) n_rem++;

                if (!(r.rest_used_mask & 1u)) {
                    int32_t heal_amt = static_cast<int32_t>(std::floor(static_cast<double>(r.max_hp) * Sts2MacroConstants::kRestHealFrac));
                    if (r.macro_relic_mask & MRF_REGAL_PILLOW) heal_amt += 15;
                    int32_t actual_heal = std::min<int32_t>(heal_amt, std::max<int32_t>(0, r.max_hp - r.hp));
                    float* cf = push_cand(0, 0, CSEM_REST_HEAL, E2E_ACT_OPT_START + 0);
                    if (cf) { cf[0] = static_cast<float>(actual_heal) / 30.0f; cf[1] = static_cast<float>(r.hp) / static_cast<float>(std::max<int16_t>(1, r.max_hp)); }
                }
                if (!(r.rest_used_mask & 2u) && has_upg) {
                    push_cand(0, 0, CSEM_REST_SMITH, E2E_ACT_OPT_START + 1);
                }
                if (!(r.rest_used_mask & 4u) && (r.combat_relic_hi & RF2_GIRYA) && r.girya_lifts < 3) {
                    float* cf = push_cand(0, 0, CSEM_REST_LIFT, E2E_ACT_OPT_START + 2);
                    if (cf) cf[0] = static_cast<float>(r.girya_lifts) / 3.0f;
                }
                if (!(r.rest_used_mask & 8u) && (r.macro_relic_mask & MRF_SHOVEL)) {
                    push_cand(0, 0, CSEM_REST_DIG, E2E_ACT_OPT_START + 3);
                }
                if (!(r.rest_used_mask & 16u) && (r.macro_relic_mask & MRF_MEAT_CLEAVER) && n_rem >= 2) {
                    push_cand(0, 0, CSEM_REST_COOK, E2E_ACT_OPT_START + 4);
                }
                if (!(r.rest_used_mask & 32u) && (r.combat_relic_hi & RF2_PUMPKIN_CANDLE)) {
                    float* cf = push_cand(0, 0, CSEM_REST_KINDLE, E2E_ACT_OPT_START + 6);
                    if (cf) cf[0] = static_cast<float>(r.pumpkin_candle_left) / 5.0f;
                }
                int n_clone = 0, n_egg = 0;
                for (int i = 0; i < r.deck_count; ++i) {
                    if (r.deck[i].enchant_id == static_cast<uint8_t>(EnchantId::CLONE)) n_clone++;
                    if (r.deck[i].id == CardId::BYRDONIS_EGG) n_egg++;
                }
                if (!(r.rest_used_mask & 64u) && n_clone > 0) {
                    float* cf = push_cand(0, 0, CSEM_REST_CLONE, E2E_ACT_OPT_START + 7);
                    if (cf) cf[0] = static_cast<float>(n_clone) / 4.0f;
                }
                if (!(r.rest_used_mask & 128u) && n_egg > 0) {
                    float* cf = push_cand(0, 0, CSEM_REST_HATCH, E2E_V2_ACT_REST_HATCH);
                    if (cf) cf[0] = 1.0f;
                }
                if (r.rest_used_mask != 0) {
                    push_cand(0, 0, CSEM_REST_LEAVE, E2E_ACT_OPT_START + 5);
                }
                break;
            }
            case PHASE_TREASURE:
            case PHASE_RELIC_REWARD: {
                int16_t oseq = 0;
                if (r.offered_relic_cat < kNumRelicCatalog) {
                    float* f = push_token(TOK2_OFFER, v2_ent_relic(kRelicCatalog[r.offered_relic_cat].id), &oseq);
                    if (f) {
                        f[0] = 1.0f;
                        f[4] = static_cast<float>(kRelicCatalog[r.offered_relic_cat].rarity) / 7.0f;
                    }
                }
                push_cand(oseq, 0, CSEM_RELIC_TAKE, E2E_ACT_OPT_START + 0);
                push_cand(oseq, 0, CSEM_RELIC_SKIP, E2E_ACT_OPT_START + 1);
                break;
            }
            case PHASE_POTION_REWARD: {
                int16_t oseq = 0;
                if (r.offered_potion != PotionId::NONE) {
                    float* f = push_token(TOK2_OFFER, v2_ent_potion(r.offered_potion), &oseq);
                    if (f) {
                        const PotionMeta pm = get_potion_meta(r.offered_potion);
                        f[0] = 1.0f;
                        f[1] = (pm.target == TT_ANY_ENEMY) ? 1.0f : 0.0f;
                        f[2] = pm.usable_in_combat ? 1.0f : 0.0f;
                        f[3] = is_potion_usable_ooc(r.offered_potion, r) ? 1.0f : 0.0f;
                    }
                }
                push_cand(oseq, 0, CSEM_POT_REW_SKIP, E2E_ACT_POT_REW_START + 0);
                int empty_slot = -1;
                for (int i = 0; i < n_pot_slots; ++i) {
                    if (r.potions[i] == PotionId::NONE) { empty_slot = i; break; }
                }
                if (empty_slot >= 0) {
                    push_cand(oseq, 0, CSEM_POT_REW_TAKE, E2E_ACT_POT_REW_START + 1 + empty_slot);
                } else {
                    // Belt full: candidate for replacing each distinct held potion (dst_tok = held potion!)
                    for (int i = 0; i < n_pot_slots; ++i) {
                        bool dup_p = false;
                        for (int j = 0; j < i; ++j) if (r.potions[j] == r.potions[i]) { dup_p = true; break; }
                        if (dup_p) continue;
                        push_cand(oseq, potion_seq_idx[i], CSEM_POT_REW_REPLACE, E2E_ACT_POT_REW_START + 1 + i);
                    }
                }
                break;
            }
            case PHASE_DECK_SELECT: {
                if (r.deck_sel_purpose == DSEL_ENCHANT && r.deck_sel_enchant_id > 0) {
                    float* ef = push_token(TOK2_OFFER, V2_ENT_OFF_ENCHANT + r.deck_sel_enchant_id);
                    if (ef) {
                        ef[0] = 1.0f;
                        ef[7] = static_cast<float>(r.deck_sel_enchant_id) / 22.0f;
                        ef[8] = static_cast<float>(r.deck_sel_enchant_amt) / 10.0f;
                    }
                }
                for (int g = 0; g < r.num_deck_groups && g < MAX_DECK_GROUPS; ++g) {
                    const auto& dg = r.deck_groups[g];
                    const CardMeta cm = get_card_meta(dg.id);
                    const int16_t dmisc = (dg.first_deck_idx < r.deck_count) ? r.deck[dg.first_deck_idx].misc : 0;
                    const CardType eff_ct = (dg.first_deck_idx < r.deck_count) ? get_master_card_type(r.deck[dg.first_deck_idx]) : cm.type;
                    const int32_t ddmg = (dg.id == CardId::MAD_SCIENCE && (dmisc & 0x4000))
                        ? ((eff_ct == CT_ATTACK) ? (dmisc & 0xFF) : 0)
                        : (dg.upgraded ? cm.upg_dmg : cm.base_dmg);
                    const int32_t dblk = (dg.id == CardId::MAD_SCIENCE && (dmisc & 0x4000))
                        ? ((eff_ct == CT_SKILL) ? (dmisc & 0xFF) : 0)
                        : (dg.upgraded ? cm.upg_blk : cm.base_blk);
                    int16_t dseq = 0;
                    float* f = push_token(TOK2_DECK_SELECT, v2_ent_card(dg.id), &dseq);
                    if (f) {
                        f[0] = 1.0f;
                        // ZERO group index!
                        f[2] = dg.upgraded ? 1.0f : 0.0f;
                        f[3] = std::log1p(static_cast<float>(dg.count));
                        f[4] = static_cast<float>(cm.cost) / 5.0f;
                        f[5] = static_cast<float>(ddmg) / 30.0f;
                        f[6] = static_cast<float>(dblk) / 30.0f;
                        f[7] = static_cast<float>(dg.enchant_id) / 22.0f;
                        f[8] = static_cast<float>(r.deck_sel_purpose) / 6.0f;
                        f[10] = static_cast<float>(r.deck_sel_enchant_id) / 22.0f;
                        f[11] = static_cast<float>(r.deck_sel_enchant_amt) / 10.0f;
                        f[12] = (eff_ct == CT_ATTACK) ? 1.0f : 0.0f;
                        f[13] = (eff_ct == CT_SKILL) ? 1.0f : 0.0f;
                        f[14] = (eff_ct == CT_POWER) ? 1.0f : 0.0f;
                    }
                    float* cf = push_cand(dseq, 0, CSEM_DECK_SELECT, E2E_V2_ACT_DECK_START + g);
                    if (cf) {
                        cf[0] = dg.upgraded ? 1.0f : 0.0f;
                        cf[1] = std::log1p(static_cast<float>(dg.count));
                        cf[2] = static_cast<float>(cm.cost) / 5.0f;
                        cf[3] = static_cast<float>(r.deck_sel_purpose) / 6.0f;
                    }
                }
                if (r.deck_sel_purpose == DSEL_CLAWS_MAUL) {
                    float* cf = push_cand(0, 0, CSEM_DECK_SELECT_SKIP, E2E_V2_ACT_DECK_SKIP);
                    if (cf) cf[0] = static_cast<float>(r.deck_sel_remaining) / 6.0f;
                }
                if (r.num_deck_groups == 0 && r.deck_sel_purpose != DSEL_CLAWS_MAUL) {
                    push_cand(0, 0, CSEM_DECK_SELECT, E2E_V2_ACT_DECK_START + 0);
                }
                break;
            }
            default:
                push_cand(0, 0, CSEM_END_TURN, 0);
                break;
        }

        // Out-of-Combat Potion Drink & Discard candidates (in PHASE_MAP / PHASE_SHOP / PHASE_REST_SITE!)
        if (phase_allows_ooc_potion(r.phase)) {
            bool has_affordable_shop_pot = false;
            if (r.phase == PHASE_SHOP && !r.in_fake_shop && !(r.combat_relic_hi & RF2_SOZU)) {
                for (int sp = 0; sp < 3; ++sp) {
                    if (!r.shop.potions[sp].sold && r.gold >= r.shop.potions[sp].price) {
                        has_affordable_shop_pot = true; break;
                    }
                }
            }
            for (int sl = 0; sl < n_pot_slots; ++sl) {
                PotionId pid = r.potions[sl];
                if (pid == PotionId::NONE) continue;
                bool dup_p = false;
                for (int j = 0; j < sl; ++j) if (r.potions[j] == pid) { dup_p = true; break; }
                if (dup_p) continue;
                if (is_potion_usable_ooc(pid, r)) {
                    float* cf = push_cand(potion_seq_idx[sl], 0, CSEM_OOC_POTION_DRINK, E2E_V2_ACT_OOC_DRINK_START + sl);
                    if (cf) {
                        cf[0] = (pid == PotionId::BLOOD_POTION) ? (static_cast<float>(std::min<int32_t>(r.max_hp - r.hp, std::max<int32_t>(1, r.max_hp / 5))) / 30.0f) : 0.0f;
                        cf[1] = (pid == PotionId::FRUIT_JUICE) ? 1.0f : 0.0f;
                        cf[2] = (pid == PotionId::ENTROPIC_BREW) ? 1.0f : 0.0f;
                    }
                }
                // Discard potion candidate (allows freeing full belt in Shop/Map/Rest; -0.1 milestone penalty!)
                float* cf = push_cand(potion_seq_idx[sl], 0, CSEM_OOC_POTION_DISCARD, E2E_V2_ACT_OOC_DISCARD_START + sl);
                if (cf) {
                    cf[0] = (r.potions_held >= r.potion_slots) ? 1.0f : 0.0f;
                    cf[1] = has_affordable_shop_pot ? 1.0f : 0.0f;
                    cf[2] = (r.phase == PHASE_SHOP) ? 1.0f : 0.0f;
                }
            }
        }
    }

    // Safety guarantee: at least 1 legal candidate always exists
    if (cand_cursor == 0) {
        push_cand(0, 0, CSEM_END_TURN, 0);
    }

    // -------------------------------------------------------------------------
    // 4. Context Tokens: Boss Preview + 2D Map 2-3 Row Lookahead + ALL Relics + Merged 3-Pile Deck
    // -------------------------------------------------------------------------

    // 4a. Explicit Current-Act Boss Preview Token(s) (+ Act 3 DoubleBoss 2nd Boss!)
    {
        int n_boss_toks = r.map.has_second_boss ? 2 : 1;
        for (int b = 0; b < n_boss_toks; ++b) {
            MonsterId bmid = get_act_boss_monster_id(r.biome, r.act_boss_idx[b]);
            if (bmid == MonsterId::NONE) continue;
            float* f = push_token(TOK2_BOSS_PREVIEW, v2_ent_monster(bmid));
            if (f) {
                f[0] = 1.0f;
                f[1] = static_cast<float>(b); // 0=primary boss, 1=second boss (A10 Act 3 DoubleBoss)
                f[2] = static_cast<float>(rows_left) / 17.0f;
                f[3] = (r.boss_stage == b) ? 1.0f : 0.0f;
                f[4] = static_cast<float>(r.act) / 3.0f;
                f[5] = static_cast<float>(r.ascension) / 10.0f;
            }
        }
    }

    // 4b. 2D Map 2-3 Row Lookahead Preview Nodes (in Macro phases when on the map / routing!)
    if (!in_combat && r.phase != PHASE_DECK_SELECT && r.map.cur_row < r.map.boss_row()) {
        // BFS 2-3 rows ahead from current node (depth 1 already emitted in PHASE_MAP as TOK2_MAP_NODE!)
        uint8_t reach[4] = {};
        reach[0] = static_cast<uint8_t>(1u << mc);
        uint8_t d1_mask = r.map.get_next_col_mask(r.winged_boots_charges > 0);
        reach[1] = d1_mask;
        for (int d = 1; d < 3; ++d) {
            int row_d = r.map.cur_row + d;
            if (row_d >= r.map.boss_row()) break;
            uint8_t next_m = 0;
            uint8_t cur_m = reach[d];
            while (cur_m) {
                int c = __builtin_ctz(cur_m);
                cur_m &= static_cast<uint8_t>(cur_m - 1);
                if (row_d + 1 == r.map.boss_row()) {
                    next_m |= static_cast<uint8_t>(1u << (MAP_WIDTH / 2));
                } else if (row_d < MAX_MAP_ROWS) {
                    next_m |= r.map.child_mask[row_d][c];
                }
            }
            reach[d + 1] = next_m;
        }
        int start_d = (r.phase == PHASE_MAP) ? 2 : 1;
        int end_d   = (r.phase == PHASE_MAP) ? 3 : 2;
        for (int d = start_d; d <= end_d; ++d) {
            int row_d = r.map.cur_row + d;
            if (row_d > r.map.boss_row() || row_d >= MAX_MAP_ROWS) break;
            uint8_t m = reach[d];
            for (int c = 0; c < MAP_WIDTH; ++c) {
                if (!(m & (1u << c))) continue;
                uint8_t pt = (row_d == r.map.boss_row()) ? MPT_BOSS : r.map.point_type[row_d][c];
                float* f = push_token(TOK2_MAP_PREVIEW, V2_ENT_OFF_MAP_PT + pt);
                if (f) {
                    f[0]  = 1.0f;
                    f[1]  = static_cast<float>(c - r.map.cur_col) / 6.0f;
                    f[2]  = static_cast<float>(d) / 3.0f;
                    f[3]  = (pt == MPT_MONSTER) ? 1.0f : 0.0f;
                    f[4]  = (pt == MPT_ELITE) ? 1.0f : 0.0f;
                    f[5]  = (pt == MPT_REST_SITE) ? 1.0f : 0.0f;
                    f[6]  = (pt == MPT_SHOP) ? 1.0f : 0.0f;
                    f[7]  = (pt == MPT_UNKNOWN) ? 1.0f : 0.0f;
                    f[8]  = (pt == MPT_TREASURE) ? 1.0f : 0.0f;
                    f[9]  = (pt == MPT_BOSS) ? 1.0f : 0.0f;
                    f[10] = static_cast<float>(r.map.max_elites_ahead[row_d][c]) / 6.0f;
                    f[11] = static_cast<float>(r.map.max_rests_ahead[row_d][c]) / 6.0f;
                    f[12] = static_cast<float>(r.map.max_shops_ahead[row_d][c]) / 3.0f;
                    f[13] = static_cast<float>(r.map.max_unknowns_ahead[row_d][c]) / 10.0f;
                    f[14] = static_cast<float>(r.map.dist_to_rest[row_d][c]) / 10.0f;
                    f[15] = static_cast<float>(r.map.dist_to_shop[row_d][c]) / 10.0f;
                    f[16] = static_cast<float>(r.map.dist_to_elite[row_d][c]) / 10.0f;
                    f[18] = static_cast<float>(__builtin_popcount(r.map.child_mask[row_d][c])) / 4.0f;
                    f[19] = static_cast<float>(c) / 6.0f;
                    f[20] = (r.fur_coat_act == r.act && (r.fur_coat_marked[row_d] & (1u << c))) ? 1.0f : 0.0f;
                }
            }
        }
    }

    // 4c. ALL Held Relics emitted as TOK2_RELIC (ZERO 12-relic truncation! Sorted canonically -> permutation-invariant!)
    {
        RelicId sorted_rel[MAX_RUN_RELICS];
        int nr = std::min<int>(r.num_relics, MAX_RUN_RELICS);
        for (int i = 0; i < nr; ++i) sorted_rel[i] = r.relic_ids[i];
        std::sort(sorted_rel, sorted_rel + nr, [](RelicId a, RelicId b) {
            return static_cast<uint16_t>(a) < static_cast<uint16_t>(b);
        });
        for (int i = 0; i < nr; ++i) {
            if (sorted_rel[i] == RelicId::NONE) continue;
            float* f = push_token(TOK2_RELIC, v2_ent_relic(sorted_rel[i]));
            if (f) {
                f[0] = 1.0f;
                // ZERO acquisition-order index!
            }
        }
    }

    // 4d. Remaining slots: Merged Draw / Discard / Exhaust (combat) or Master Deck (macro)
    //     per distinct (CardId, upgraded, enchant_id) carrying 3 log-scaled counts [log1p(draw), log1p(discard), log1p(exhaust)]!
    int rem_slots = E2E_V2_MAX_TOKENS - tok_cursor;
    if (rem_slots > 0) {
        struct PileEntry {
            uint32_t key; // (CardId << 9) | (upg << 8) | ench_id
            uint16_t cnt_draw;
            uint16_t cnt_discard;
            uint16_t cnt_exhaust;
        };
        PileEntry bag[MAX_PILE * 2];
        int nb = 0;
        auto add_card_to_bag = [&](CardId cid, uint8_t upg, uint8_t eid, int pile_id /*0=draw/master,1=discard,2=exhaust*/) {
            if (cid == CardId::NONE) return;
            uint32_t k = (static_cast<uint32_t>(cid) << 9) | (static_cast<uint32_t>(upg & 1u) << 8) | eid;
            for (int j = 0; j < nb; ++j) {
                if (bag[j].key == k) {
                    if (pile_id == 0) bag[j].cnt_draw++;
                    else if (pile_id == 1) bag[j].cnt_discard++;
                    else bag[j].cnt_exhaust++;
                    return;
                }
            }
            if (nb < MAX_PILE * 2) {
                bag[nb++] = {k,
                    static_cast<uint16_t>(pile_id == 0 ? 1 : 0),
                    static_cast<uint16_t>(pile_id == 1 ? 1 : 0),
                    static_cast<uint16_t>(pile_id == 2 ? 1 : 0)};
            }
        };

        if (in_combat) {
            const auto& p = r.combat.player;
            for (int i = 0; i < p.draw.count; ++i) {
                const auto& c = p.draw.cards[i];
                add_card_to_bag(c.id, (c.flags & CF_UPGRADED) ? 1 : 0, c.enchant_id, 0);
            }
            for (int i = 0; i < p.discard.count; ++i) {
                const auto& c = p.discard.cards[i];
                add_card_to_bag(c.id, (c.flags & CF_UPGRADED) ? 1 : 0, c.enchant_id, 1);
            }
            for (int i = 0; i < p.exhaust.count; ++i) {
                const auto& c = p.exhaust.cards[i];
                add_card_to_bag(c.id, (c.flags & CF_UPGRADED) ? 1 : 0, c.enchant_id, 2);
            }
        } else {
            for (int i = 0; i < r.deck_count; ++i) {
                add_card_to_bag(r.deck[i].id, r.deck[i].upgraded, r.deck[i].enchant_id, 0);
            }
        }

        std::sort(bag, bag + nb, [](const PileEntry& a, const PileEntry& b) { return a.key < b.key; });
        int emit = std::min(nb, rem_slots);
        for (int i = 0; i < emit; ++i) {
            CardId cid = static_cast<CardId>(bag[i].key >> 9);
            uint8_t upg = static_cast<uint8_t>((bag[i].key >> 8) & 1u);
            uint8_t eid = static_cast<uint8_t>(bag[i].key & 0xFFu);
            const CardMeta cm = get_card_meta(cid);
            float* f = push_token(TOK2_DECK_PILE, v2_ent_card(cid));
            if (f) {
                f[0]  = 1.0f;
                f[1]  = std::log1p(static_cast<float>(bag[i].cnt_draw));
                f[2]  = std::log1p(static_cast<float>(bag[i].cnt_discard));
                f[3]  = std::log1p(static_cast<float>(bag[i].cnt_exhaust));
                f[4]  = upg ? 1.0f : 0.0f;
                f[5]  = static_cast<float>(cm.cost) / 5.0f;
                f[6]  = static_cast<float>(upg ? cm.upg_dmg : cm.base_dmg) / 30.0f;
                f[7]  = static_cast<float>(upg ? cm.upg_blk : cm.base_blk) / 30.0f;
                f[8]  = (cm.type == CT_ATTACK) ? 1.0f : 0.0f;
                f[9]  = (cm.type == CT_SKILL) ? 1.0f : 0.0f;
                f[10] = (cm.type == CT_POWER) ? 1.0f : 0.0f;
                f[11] = (cm.type == CT_STATUS || cm.type == CT_CURSE) ? 1.0f : 0.0f;
                f[12] = static_cast<float>(eid) / 22.0f;
                f[13] = in_combat ? 1.0f : 0.0f;
                f[14] = static_cast<float>(bag[i].cnt_draw + bag[i].cnt_discard + bag[i].cnt_exhaust) / 10.0f;
            }
        }
    }
}

// ============================================================================
// E2E v2 Unified Step Function (supports OOC potions, extended DeckSelect/Choices,
// consecutive DoubleBoss Practice, and AlphaDefect Milestone vs Pure Win rewards!)
// ============================================================================
struct StepResultV2 {
    float   rew_win = 0.0f;     // STRICTLY pure 0/1 terminal win reward (full runs only!)
    float   rew_mile = 0.0f;    // AlphaDefect milestone reward (fed ONLY to V_mile / A_mile!)
    uint8_t combat_ended = 0;   // 1 if a combat fight ended on this step (fight boundary for Semi-MDP GAE!)
    uint8_t combat_won = 0;     // 1 if that ended combat was won
};

inline StepResultV2 run_step_v2(RunState& r, int32_t env_action) noexcept {
    StepResultV2 res{};
    if (r.done || r.phase == PHASE_DONE) return res;

    const uint8_t prev_act = r.act;
    const uint8_t prev_floor = r.floor;
    const uint8_t prev_boss_stage = r.boss_stage;
    const uint8_t prev_phase = r.phase;

    // 1. Out-of-Combat Potion Drink / Discard (Map / Shop / Rest)
    if (env_action >= E2E_V2_ACT_OOC_DRINK_START && env_action < E2E_V2_ACT_OOC_DRINK_START + MAX_POTIONS) {
        r.total_steps++;
        r.last_step_was_macro = 1;
        r.macro_steps++;
        int sl = env_action - E2E_V2_ACT_OOC_DRINK_START;
        if (phase_allows_ooc_potion(r.phase) && sl >= 0 && sl < r.potion_slots && sl < MAX_POTIONS) {
            PotionId pid = r.potions[sl];
            if (is_potion_usable_ooc(pid, r)) {
                r.potions[sl] = PotionId::NONE;
                run_recount_potions(r);
                if (pid == PotionId::BLOOD_POTION) {
                    int32_t heal_amt = std::max<int32_t>(1, (static_cast<int32_t>(r.max_hp) * 20) / 100);
                    run_heal(r, heal_amt);
                } else if (pid == PotionId::AMBERGRIS) {
                    int32_t heal_amt = std::max<int32_t>(1, static_cast<int32_t>(r.max_hp) / 2);
                    run_heal(r, heal_amt);
                } else if (pid == PotionId::FRUIT_JUICE) {
                    run_gain_max_hp(r, 5);
                } else if (pid == PotionId::ENTROPIC_BREW && !(r.combat_relic_hi & RF2_SOZU)) {
                    for (int i = 0; i < r.potion_slots && i < MAX_POTIONS; ++i) {
                        if (r.potions[i] == PotionId::NONE) {
                            r.potions[i] = roll_ooc_potion_rng(r.reward_rng);
                        }
                    }
                    run_recount_potions(r);
                }
            }
        }
        return res;
    }

    if (env_action >= E2E_V2_ACT_OOC_DISCARD_START && env_action < E2E_V2_ACT_OOC_DISCARD_START + MAX_POTIONS) {
        r.total_steps++;
        r.last_step_was_macro = 1;
        r.macro_steps++;
        int sl = env_action - E2E_V2_ACT_OOC_DISCARD_START;
        if (phase_allows_ooc_potion(r.phase) && sl >= 0 && sl < r.potion_slots && sl < MAX_POTIONS &&
            r.potions[sl] != PotionId::NONE) {
            r.potions[sl] = PotionId::NONE;
            run_recount_potions(r);
            if (!r.is_combat_practice) res.rew_mile -= 0.1f; // Wasteful discard penalty ONLY on V_mile!
        }
        return res;
    }

    if (r.phase == PHASE_REST_SITE && env_action == E2E_V2_ACT_REST_HATCH) {
        // Exact sts2.dll RestSiteDecision.Hatch / Byrdpip.AfterObtained: transforms every ByrdonisEgg -> ByrdSwoop!
        r.total_steps++;
        r.last_step_was_macro = 1;
        r.macro_steps++;
        const bool multi = (r.macro_relic_mask & MRF_MINIATURE_TENT) != 0;
        r.rest_used_mask |= 128u;
        for (int i = 0; i < r.deck_count; ++i) {
            if (r.deck[i].id == CardId::BYRDONIS_EGG) {
                r.deck[i].id = CardId::BYRD_SWOOP;
                r.deck[i].upgraded = 0;
            }
        }
        if (!multi) advance_after_rewards(r);
        return res;
    }

    if (r.phase == PHASE_CARD_REWARD && env_action == E2E_V2_ACT_CARD_REROLL) {
        // Exact sts2.dll Driftwood: once per CardReward, reroll all card offers in-place!
        r.total_steps++;
        r.last_step_was_macro = 1;
        r.macro_steps++;
        reroll_current_card_reward(r);
        return res;
    }

    if (r.phase == PHASE_DECK_SELECT && env_action == E2E_V2_ACT_DECK_SKIP) {
        // Cancelable Deck Select confirm/skip (Claws 0..6 transform)
        r.total_steps++;
        r.last_step_was_macro = 1;
        r.macro_steps++;
        r.deck_sel_purpose = DSEL_NONE;
        r.deck_sel_remaining = 0;
        flush_post_dsel_card(r);
        if (r.return_phase == PHASE_MAP || r.reward_return_phase == PHASE_SHOP) advance_after_rewards(r);
        else r.phase = r.return_phase;
        return res;
    }

    // 2. Extended Deck Select (>= 200)
    if (r.phase == PHASE_DECK_SELECT && env_action >= E2E_V2_ACT_DECK_START && env_action < E2E_V2_ACT_DECK_START + MAX_DECK_GROUPS) {
        r.total_steps++;
        r.last_step_was_macro = 1;
        r.macro_steps++;
        int g = std::clamp(env_action - E2E_V2_ACT_DECK_START, 0, std::max(0, static_cast<int>(r.num_deck_groups) - 1));
        if (r.num_deck_groups > 0) {
            int didx = r.deck_groups[g].first_deck_idx;
            if (didx < r.deck_count) {
                switch (r.deck_sel_purpose) {
                    case DSEL_UPGRADE:       upgrade_master_card_in_place(r.deck[didx]); break;
                    case DSEL_REMOVE:        run_remove_deck_idx(r, didx); break;
                    case DSEL_TRANSFORM: {
                        CardId new_id = roll_transformed_card(r.deck[didx], r.reward_rng);
                        run_transform_deck_idx(r, didx, new_id, 0);
                        break;
                    }
                    case DSEL_TRANSFORM_UPG: {
                        CardId new_id = roll_transformed_card(r.deck[didx], r.reward_rng);
                        uint8_t upg = (get_card_meta(new_id).type == CT_CURSE) ? 0 : 1;
                        run_transform_deck_idx(r, didx, new_id, upg);
                        break;
                    }
                    case DSEL_DUPLICATE: {
                        MasterCard mc = r.deck[didx];
                        run_add_card(r, mc.id, mc.upgraded, mc.enchant_id, mc.enchant_amt, mc.misc);
                        break;
                    }
                    case DSEL_ENCHANT:
                        r.deck[didx].enchant_id = r.deck_sel_enchant_id;
                        r.deck[didx].enchant_amt = r.deck_sel_enchant_amt;
                        break;
                    case DSEL_CLAWS_MAUL:
                        run_transform_deck_to_maul_claws(r, didx);
                        break;
                    default: break;
                }
            }
        }
        if (r.deck_sel_remaining > 1) {
            r.deck_sel_remaining--;
            if (!build_deck_select_groups(r, r.deck_sel_purpose, r.deck_sel_enchant_id)) {
                r.deck_sel_purpose = DSEL_NONE;
                flush_post_dsel_card(r);
                if (r.return_phase == PHASE_MAP || r.reward_return_phase == PHASE_SHOP) advance_after_rewards(r);
                else r.phase = r.return_phase;
            }
        } else {
            r.deck_sel_purpose = DSEL_NONE;
            flush_post_dsel_card(r);
            if (r.return_phase == PHASE_MAP || r.reward_return_phase == PHASE_SHOP) advance_after_rewards(r);
            else r.phase = r.return_phase;
        }
    } else if (r.phase == PHASE_COMBAT) {
        // 3. Combat Step (handles un-truncated choices 300..363 + consecutive DoubleBoss practice!)
        r.total_steps++;
        if (r.total_steps > 25000) {
            r.done = 1; r.won = 0; r.phase = PHASE_DONE;
            res.combat_ended = 1;
            return res;
        }
        r.last_step_was_macro = 0;
        r.combat_steps++;
        bool ok = false;
        if (r.combat.choice.mode != CHOICE_NONE && env_action >= E2E_V2_ACT_CHOICE_START) {
            ok = step_choice_action(r.combat, env_action - E2E_V2_ACT_CHOICE_START);
        } else {
            int32_t cact = std::clamp(env_action, 0, MAX_ACTIONS_V23 - 1);
            ok = step_action(r.combat, cact);
        }
        if (!ok && !r.combat.done) {
            if (r.combat.choice.mode != CHOICE_NONE) step_first_legal_choice(r.combat);
            else end_player_turn(r.combat);
        }
        if (r.combat.done) {
            res.combat_ended = 1;
            res.combat_won = r.combat.won;
            // Pool 3 Consecutive Act 3 DoubleBoss Practice (is_combat_practice == 2 -> Boss 1 won -> transition directly to Boss 2!)
            if (r.is_combat_practice == 2 && r.combat.won) {
                r.hp = r.combat.player.hp;
                r.max_hp = r.combat.player.max_hp;
                r.joss_paper_ctr = r.combat.player.joss_paper_ctr;
                if (r.combat.player.relic_flags & RRF_LIZARD_TAIL_USD) r.has_lizard_tail_used = 1;
                for (int i = 0; i < r.potion_slots && i < MAX_POTIONS; ++i) r.potions[i] = r.combat.player.potions[i];
                run_recount_potions(r);
                if (r.combat_relic_hi & RF2_SEAL_OF_GOLD) {
                    int32_t drain = 3 * static_cast<int32_t>(r.combat.seal_gold_spent);
                    r.gold = static_cast<int16_t>(std::max<int32_t>(0, static_cast<int32_t>(r.gold) - drain));
                }
                r.boss_stage = 1;
                r.map.cur_row = static_cast<int8_t>(r.map.second_boss_row());
                r.map.cur_col = MAP_WIDTH / 2;
                r.floor++;
                r.is_combat_practice = 1; // After Boss 2 ends, settle_finished_combat finishes the practice episode!
                int enc2 = pick_act_encounter(r, 2);
                start_run_combat(r, enc2, 2);
            } else {
                settle_finished_combat(r);
            }
        }
    } else {
        // 4. All other Macro actions (Map / Ancient / Event / CardReward / Shop / Rest / Treasure / Relic / PotionReward)
        run_step(r, env_action);
    }

    // 5. Compute AlphaDefect Milestone Rewards vs Pure Win Reward (FULL RUNS ONLY!)
    if (!r.is_combat_practice) {
        if (r.done && r.won) {
            res.rew_win = 1.0f;
            res.rew_mile += 4.0f;
        }
        if (r.floor > prev_floor) {
            res.rew_mile += 0.02f * static_cast<float>(r.floor - prev_floor);
        }
        // Act 1 Boss cleared (Act 1 -> Act 2)
        if (prev_act == 1 && r.act == 2) {
            res.rew_mile += 0.10f;
        }
        // Act 2 Boss cleared (Act 2 -> Act 3)
        if (prev_act == 2 && r.act == 3) {
            res.rew_mile += 0.50f;
        }
        // Act 3 Boss 1 cleared (boss_stage 0 -> 1 in Act 3 DoubleBoss!)
        if (prev_act == 3 && r.act == 3 && prev_boss_stage == 0 && r.boss_stage == 1 && prev_phase == PHASE_COMBAT) {
            res.rew_mile += 1.50f;
        }
    }

    return res;
}

} // namespace sts2
