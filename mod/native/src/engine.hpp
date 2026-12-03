#pragma once
#include <cmath>
#include <algorithm>
#include <functional>
#include "state.hpp"
#include "cards_ironclad.hpp"
#include "generated_monsters.hpp"
#include "generated_encounters_a10.hpp"
#include "deck_generator.hpp"

namespace sts2 {

// Backward-compatible alias for all callers
static constexpr int kNumExtractedEncounters = kNumExactEncounters;

// Forward declarations for mutually recursive triggers (Hellraiser / DarkEmbrace / Vicious / AutoPlay)
inline void draw_cards(CombatState& s, int count, bool from_hand_draw = false, int depth = 0) noexcept;
inline int8_t surrounded_enemy_side(const EnemyState& e, int idx) noexcept {
    if (e.powers.get(PowerId::BACK_ATTACK_LEFT_POWER) > 0) return 0;  // Left
    if (e.powers.get(PowerId::BACK_ATTACK_RIGHT_POWER) > 0) return 1; // Right
    return static_cast<int8_t>(idx);
}

inline void execute_card_play(CombatState& s, CardInstance c, int target_idx, bool is_auto_play, bool force_exhaust, int x_energy, int depth = 0, int paid_cost = -1, bool is_dupe = false) noexcept;
inline int calc_auto_play_x(const CombatState& s, const CardInstance& c) noexcept {
    const CardMeta m = get_card_meta(c.id);
    if (m.meta_flags & CMF_XCOST) {
        return static_cast<int>(s.player.energy) + ((s.player.relic_mask & RF_CHEMICAL_X) ? 2 : 0);
    }
    return 0;
}
inline void finish_enemy_turn_after(CombatState& s, int start_enemy_idx) noexcept;
inline bool can_play_card(const CombatState& s, int hand_idx, int target_idx) noexcept;
inline void update_red_skull(CombatState& s) noexcept;
inline void heal_player(CombatState& s, int32_t amt) noexcept;
inline bool try_fairy_in_a_bottle(CombatState& s) noexcept;
inline bool try_lizard_tail(CombatState& s) noexcept;
inline PotionId roll_combat_potion(CombatState& s) noexcept;
inline void sync_potions_held_and_belt_buckle(CombatState& s, bool allow_buckle_trigger = true) noexcept;
inline void check_unceasing_top(CombatState& s, int depth = 0) noexcept;
inline void pick_3_distinct_discover_cards(CombatState& s, const CardId* pool, int pool_n, CardId out_ids[3]) noexcept;
inline CardInstance make_generated_card(CombatState& s, CardId cid, bool free_this_turn) noexcept;

inline bool is_debuff_power(PowerId pid) noexcept {
    switch (pid) {
        case PowerId::VULNERABLE_POWER:
        case PowerId::WEAK_POWER:
        case PowerId::FRAIL_POWER:
        case PowerId::MANGLE_POWER:
        case PowerId::DARK_SHACKLES_POWER:
        case PowerId::NO_DRAW_POWER:
        case PowerId::CHAINS_OF_BINDING_POWER:
        case PowerId::CONSTRICT_POWER:
        case PowerId::DAMPEN_POWER:
        case PowerId::DISINTEGRATION_POWER:
        case PowerId::HEX_POWER:
        case PowerId::MIND_ROT_POWER:
        case PowerId::RINGING_POWER:
        case PowerId::SHRINK_POWER:
        case PowerId::SLOTH_POWER:
        case PowerId::SMOGGY_POWER:
        case PowerId::TAINTED_POWER:
        case PowerId::TANGLED_POWER:
        case PowerId::TENDER_POWER:
        case PowerId::WASTE_AWAY_POWER:
        case PowerId::SURROUNDED_POWER:
        case PowerId::NO_BLOCK_POWER:
        case PowerId::WRAITH_FORM_POWER:
        case PowerId::THE_GAMBIT_POWER:
        case PowerId::BIASED_COGNITION_POWER:
        case PowerId::DEMISE_POWER:
        case PowerId::SHACKLING_POTION_POWER:
        // 27 additional STS2 v0.114.0 PowerType.Debuff powers
        case PowerId::CONFUSED_POWER:
        case PowerId::POISON_POWER:
        case PowerId::SLOW_POWER:
        case PowerId::DOOM_POWER:
        case PowerId::STRANGLE_POWER:
        case PowerId::DEBILITATE_POWER:
        case PowerId::NO_ENERGY_GAIN_POWER:
        case PowerId::BORROWED_TIME_POWER:
        case PowerId::AMNESIA_POWER:
        case PowerId::IMBALANCED_POWER:
        case PowerId::KNOCKDOWN_POWER:
        case PowerId::TAG_TEAM_POWER:
        case PowerId::PLOW_POWER:
        case PowerId::SHRIEK_POWER:
        case PowerId::CONQUEROR_POWER:
        case PowerId::FLANKING_POWER:
        case PowerId::OBLIVION_POWER:
        case PowerId::NEUROSURGE_POWER:
        case PowerId::MAGIC_BOMB_POWER:
        case PowerId::ENCORE_POWER:
        case PowerId::SIC_EM_POWER:
        case PowerId::DISLIKE_YOU_POWER:
        case PowerId::HANG_POWER:
        case PowerId::YOU_ARE_MINE_POWER:
        case PowerId::AEONGLASS_DOMINION_POWER:
        case PowerId::INSATIABLE_DOMINION_POWER:
        case PowerId::LAGAVULIN_MATRIARCH_DOMINION_POWER:
            return true;
        default:
            return false;
    }
}

inline bool is_single_stack_power(PowerId pid) noexcept {
    return pid == PowerId::BARRICADE_POWER ||
           pid == PowerId::CORRUPTION_POWER ||
           pid == PowerId::HELLRAISER_POWER ||
           pid == PowerId::NO_DRAW_POWER ||
           pid == PowerId::SMOGGY_POWER ||
           pid == PowerId::RINGING_POWER ||
           pid == PowerId::BURROWED_POWER ||
           pid == PowerId::SOAR_POWER ||
           pid == PowerId::NEMESIS_POWER ||
           pid == PowerId::SURROUNDED_POWER ||
           pid == PowerId::THE_GAMBIT_POWER ||
           pid == PowerId::CONFUSED_POWER;
}

inline bool apply_power_ex(
    CombatState& s,
    PowerMap& pm,
    PowerId pid,
    int16_t amount,
    bool applied_by_player,
    bool skip_next_tick = false,
    int depth = 0) noexcept
{
    if (amount == 0) return false;
    bool is_debuff = (is_debuff_power(pid) && amount != 0) ||
                     ((pid == PowerId::STRENGTH_POWER || pid == PowerId::DEXTERITY_POWER) && amount < 0);
    if (is_debuff) {
        int16_t art = pm.get(PowerId::ARTIFACT_POWER);
        if (art > 0) {
            pm.set(PowerId::ARTIFACT_POWER, static_cast<int16_t>(art - 1));
            return false;
        }
        // UnsettlingLamp (sts2.dll): first CARD each combat that applies a debuff to an enemy
        // doubles ALL debuffs applied by that card (not relics/potions; finishes on AfterCardPlayed)!
        if (applied_by_player && (&pm != &s.player.powers) &&
            (s.player.relic_mask2 & RF2_UNSETTLING_LAMP) &&
            (s.player.relic_flags2 & RRF2_IN_CARD_PLAY) &&
            !(s.player.relic_flags2 & RRF2_UNSETTLING_LAMP_USD) &&
            !is_single_stack_power(pid)) {
            s.player.relic_flags2 |= RRF2_UNSETTLING_LAMP_ACT;
            amount = static_cast<int16_t>(amount * 2);
        }
    }

    auto maybe_double_player_str = [&](int16_t str_amt) noexcept -> int16_t {
        if (&pm == &s.player.powers && str_amt > 0 &&
            (s.player.relic_mask & RF_RUINED_HELMET) && !(s.player.relic_flags & RRF_RUINED_HELM_USD)) {
            s.player.relic_flags |= RRF_RUINED_HELM_USD;
            return static_cast<int16_t>(str_amt * 2);
        }
        return str_amt;
    };

    if (pid == PowerId::SETUP_STRIKE_POWER || pid == PowerId::FEEDING_FRENZY_POWER ||
        pid == PowerId::REPTILE_TRINKET_POWER || pid == PowerId::FLEX_POTION_POWER) {
        pm.add(PowerId::STRENGTH_POWER, maybe_double_player_str(amount));
        pm.add(pid, amount);
    } else if (pid == PowerId::SPEED_POTION_POWER) {
        pm.add(PowerId::DEXTERITY_POWER, amount);
        pm.add(pid, amount);
    } else if (pid == PowerId::MANGLE_POWER || pid == PowerId::SHACKLING_POTION_POWER || pid == PowerId::DARK_SHACKLES_POWER) {
        pm.add(PowerId::STRENGTH_POWER, static_cast<int16_t>(-amount));
        pm.add(pid, amount);
    } else if (pid == PowerId::STRENGTH_POWER) {
        pm.add(PowerId::STRENGTH_POWER, maybe_double_player_str(amount));
    } else if (is_single_stack_power(pid)) {
        pm.set(pid, 1);
    } else {
        pm.add(pid, amount, skip_next_tick && is_debuff_power(pid));
    }

    // ViciousPower: whenever player applies Vulnerable, draw cards
    if (applied_by_player && pid == PowerId::VULNERABLE_POWER && amount > 0) {
        int16_t vic = s.player.powers.get(PowerId::VICIOUS_POWER);
        if (vic > 0 && depth < 12) {
            draw_cards(s, vic, false, depth + 1);
        }
    }
    return true;
}

// Legacy shorthand for non-player / init power application
inline void apply_power(PowerMap& pm, PowerId pid, int16_t amount, bool skip_next_tick = false) noexcept {
    if (amount == 0) return;
    bool is_debuff = (is_debuff_power(pid) && amount != 0) ||
                     ((pid == PowerId::STRENGTH_POWER || pid == PowerId::DEXTERITY_POWER) && amount < 0);
    if (is_debuff) {
        int16_t art = pm.get(PowerId::ARTIFACT_POWER);
        if (art > 0) {
            pm.set(PowerId::ARTIFACT_POWER, static_cast<int16_t>(art - 1));
            return;
        }
    }
    if (is_single_stack_power(pid)) pm.set(pid, 1);
    else pm.add(pid, amount, skip_next_tick && is_debuff_power(pid));
}

// Enchantment damage hook (runs BEFORE Strength/Vigor/Relics/Weak/Vuln, matching sts2.dll Hook.ModifyDamage!)
inline double calc_enchant_attack_base(int32_t raw_dmg, const CardInstance& c) noexcept {
    if (c.enchant_id == 0) return static_cast<double>(raw_dmg);
    double d = static_cast<double>(raw_dmg);
    switch (static_cast<EnchantId>(c.enchant_id)) {
        case EnchantId::SHARP:
            d += static_cast<double>(c.enchant_amt);
            break;
        case EnchantId::VIGOROUS:
            if (!(c.enchant_flags & CEF_USED)) d += static_cast<double>(c.enchant_amt);
            break;
        case EnchantId::MOMENTUM:
            d += static_cast<double>(c.enchant_extra);
            break;
        case EnchantId::TEZCATARAS_EMBER:
            d += 3.0;
            break;
        case EnchantId::CORRUPTED:
            d *= 1.5;
            break;
        case EnchantId::INSTINCT:
            d *= 2.0;
            break;
        default:
            break;
    }
    return d;
}

// Enchantment additive block hook (runs BEFORE Dexterity/Fasten/Frail/Unmovable/Vambrace, matching Hook.ModifyBlock!)
inline int32_t calc_enchant_block_add(const CardInstance& c) noexcept {
    switch (static_cast<EnchantId>(c.enchant_id)) {
        case EnchantId::NIMBLE:
            return static_cast<int32_t>(c.enchant_amt);
        case EnchantId::GOOPY:
            return std::max<int32_t>(0, static_cast<int32_t>(c.enchant_amt) - 1);
        default:
            return 0;
    }
}

// Exact STS2 Decimal-aligned damage calculation (PoweredAttack):
// ((base -> EnchantAdd -> EnchantMult) + Strength + Vigor + Tainted) * (Weak ? 0.75) * (Shrink ? 0.70)
// * (Slow ? 1+0.1*cards_before) * (Soar ? 0.50) * (Flutter ? 0.50) * (Vulnerable ? 1.5 + Cruelty/100)
// * (Colossus ? 0.5) * (BackAttack ? 1.5)
// Single floor with +1e-9 epsilon eliminates all 16 IEEE-754 double vs C# Decimal truncation mismatches!
inline int32_t calc_attack_damage_f(
    double base_dmg,
    const PowerMap& attacker,
    const PowerMap& defender,
    bool attacker_is_player = true,
    bool defender_is_player = false,
    uint16_t player_cards_played_turn = 0,
    bool back_attack = false,
    bool has_paper_phrog = false,
    bool pen_nib_double = false,
    bool gigant_triple = false) noexcept
{
    int32_t extra = attacker.get(PowerId::STRENGTH_POWER) + attacker.get(PowerId::VIGOR_POWER);
    if (!attacker_is_player && defender_is_player) {
        extra += defender.get(PowerId::TAINTED_POWER);
    }
    double dmg = base_dmg + static_cast<double>(extra);
    if (attacker.get(PowerId::WEAK_POWER) > 0) {
        double w_mult = 0.75;
        if (attacker.get(PowerId::DEBILITATE_POWER) > 0) w_mult -= (1.0 - w_mult); // 0.75 -> 0.50
        dmg *= w_mult;
    }
    if (attacker.get(PowerId::SHRINK_POWER) != 0) dmg *= 0.70;
    if (attacker_is_player && defender.get(PowerId::SLOW_POWER) > 0 && player_cards_played_turn > 0) {
        dmg *= (1.0 + 0.1 * static_cast<double>(player_cards_played_turn));
    }
    if (attacker_is_player && defender.get(PowerId::SOAR_POWER) > 0) dmg *= 0.50;
    if (attacker_is_player && defender.get(PowerId::FLUTTER_POWER) > 0) dmg *= 0.50;
    if (defender.get(PowerId::VULNERABLE_POWER) > 0) {
        double v_mult = 1.5;
        if (attacker_is_player) {
            if (has_paper_phrog) v_mult += 0.25;
            int16_t cruelty = attacker.get(PowerId::CRUELTY_POWER);
            if (cruelty > 0) v_mult += static_cast<double>(cruelty) / 100.0;
        }
        if (defender.get(PowerId::DEBILITATE_POWER) > 0) v_mult += (v_mult - 1.0); // 1.50 -> 2.00
        dmg *= v_mult;
    }
    if (attacker_is_player && pen_nib_double) {
        dmg *= 2.0;
    }
    if (attacker_is_player && gigant_triple) {
        dmg *= 3.0;
    }
    if (defender_is_player &&
        defender.get(PowerId::COLOSSUS_POWER) > 0 &&
        attacker.get(PowerId::VULNERABLE_POWER) > 0)
    {
        dmg *= 0.5;
    }
    if (back_attack) dmg *= 1.5;
    int32_t out = static_cast<int32_t>(std::floor(dmg + 1e-9));
    return out < 0 ? 0 : out;
}

inline int32_t calc_attack_damage(
    int32_t base_dmg,
    const PowerMap& attacker,
    const PowerMap& defender,
    bool attacker_is_player = true,
    bool defender_is_player = false,
    uint16_t player_cards_played_turn = 0,
    bool back_attack = false,
    bool has_paper_phrog = false,
    bool pen_nib_double = false,
    bool gigant_triple = false) noexcept
{
    return calc_attack_damage_f(
        static_cast<double>(base_dmg), attacker, defender,
        attacker_is_player, defender_is_player, player_cards_played_turn,
        back_attack, has_paper_phrog, pen_nib_double, gigant_triple);
}

inline int32_t calc_card_block(const CombatState& s, int32_t base_blk, bool is_defend = false) noexcept {
    const auto& owner = s.player.powers;
    if (owner.get(PowerId::NO_BLOCK_POWER) > 0) return 0;
    int32_t extra_blk = owner.get(PowerId::DEXTERITY_POWER) + (is_defend ? owner.get(PowerId::FASTEN_POWER) : 0);
    double blk = static_cast<double>(base_blk + extra_blk);
    if (owner.get(PowerId::FRAIL_POWER) > 0) blk *= 0.75;
    int16_t unmov = owner.get(PowerId::UNMOVABLE_POWER);
    if (unmov > 0 && s.player.block_cards_this_turn < unmov) {
        blk *= 2.0;
    }
    if ((s.player.relic_mask2 & RF2_PAELS_LEGION) && s.player.paels_legion_cd == 0) {
        blk *= 2.0;
    }
    if ((s.player.relic_mask & RF_VAMBRACE) && !(s.player.relic_flags & RRF_VAMBRACE_USD)) {
        blk *= 2.0;
    }
    int32_t out = static_cast<int32_t>(std::floor(blk + 1e-9));
    return out < 0 ? 0 : out;
}

inline int pick_random_alive_enemy(CombatState& s) noexcept {
    int alive[MAX_ENEMIES];
    int cnt = 0;
    for (int i = 0; i < s.num_enemies; ++i) {
        if (s.enemies[i].alive) alive[cnt++] = i;
    }
    if (cnt == 0) return -1;
    // Note: sts2 Rng.NextItem always calls NextInt(count) even when count==1!
    return alive[s.target_rng.next_int(cnt)];
}

// Include exact 102-monster & 80-encounter engine right after forward decls
#include "exact_monsters_engine.hpp"

// Returns true ONLY if kill is "Fatal" (for Feed Max-HP trigger: false on Minion, Adaptable, SteamEruption, non-final Reattach, Illusion!)
// Sets `*out_target_died = true` whenever the original enemy at slot `ei` reached 0 HP (even if a replacement spawned into slot `ei`!)
inline bool deal_damage_to_enemy_ex(CombatState& s, int ei, int32_t dmg, bool is_attack = true, bool* out_target_died = nullptr, bool unblockable = false, int32_t* out_total_dmg = nullptr) noexcept {
    if (out_total_dmg) *out_total_dmg = 0;
    if (ei < 0 || ei >= s.num_enemies) return false;
    EnemyState& e = s.enemies[ei];
    if (!e.alive || (e.flags & EF_REVIVING)) return false;
    // CurlUp triggers on ANY powered Attack hit (even if 0 dmg or fully blocked), NOT non-attack damage!
    if (is_attack) e.hit_this_turn |= 4;
    if (dmg <= 0) return false;
    if (e.powers.get(PowerId::INTANGIBLE_POWER) > 0 && dmg > 1) dmg = 1;

    int16_t block_before = e.block;
    int32_t blocked = unblockable ? 0 : std::min<int32_t>(e.block, dmg);
    e.block = static_cast<int16_t>(e.block - blocked);
    int32_t hp_loss = dmg - blocked;

    // HandDrill (TrashHeap Forgotten relic): breaking enemy Block applies 2 Vulnerable (relic-sourced, NOT card-sourced -> never triggers UnsettlingLamp!)
    if (block_before > 0 && e.block == 0 && (s.player.relic_mask2 & RF2_HAND_DRILL)) {
        uint8_t saved_in_play = s.player.relic_flags2 & RRF2_IN_CARD_PLAY;
        s.player.relic_flags2 &= static_cast<uint8_t>(~RRF2_IN_CARD_PLAY);
        apply_power_ex(s, e.powers, PowerId::VULNERABLE_POWER, 2, true);
        s.player.relic_flags2 |= saved_in_play;
    }
    // BurrowedPower (Tunneler): breaking block stuns Tunneler (nextMoveId = "BITE_MOVE" = 0) and removes BurrowedPower!
    if (block_before > 0 && e.block == 0 && e.powers.get(PowerId::BURROWED_POWER) > 0) {
        e.powers.set(PowerId::BURROWED_POWER, 0);
        e.move_state = 0; // BITE_MOVE per BurrowedPower.cs:33!
        e.stunned = 1;
        e.intent_type = INTENT_UNKNOWN; e.intent_dmg = 0; e.intent_hits = 0;
    }

    // PersonalHivePower (Entomancer): whenever hit by an Attack, insert Dazed at random Draw position!
    if (is_attack) {
        int16_t hive = e.powers.get(PowerId::PERSONAL_HIVE_POWER);
        for (int k = 0; k < hive && s.player.draw.count < MAX_PILE; ++k) {
            insert_card_into_draw_random(s, make_status_card(s, CardId::DAZED));
        }
    }

    // WaterfallGiant in ABOUT_TO_BLOW stays hittable at 9999 HP for HandDrill/MightyWings/PersonalHive, but never dies again!
    if (e.flags & EF_ABOUT_TO_BLOW) {
        if (is_attack && hp_loss > 0 && hp_loss < 5 && (s.player.relic_mask2 & RF2_THE_BOOT)) {
            hp_loss = 5;
        }
        if (is_attack && (blocked + hp_loss) >= 30 && (s.player.event_relic_mask & ERF_MIGHTY_WINGS)) {
            apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, 2, true);
        }
        if (out_total_dmg) *out_total_dmg = blocked + hp_loss;
        return false;
    }

    // Exact sts2.dll hook order:
    // 1. ModifyHpLostBeforeOstyLate: HardToKillPower, HardenedShellPower
    // 2. ModifyHpLostAfterOsty: SlipperyPower
    // 3. ModifyHpLostAfterOstyLate: TheBoot (1..4 -> 5)
    // 4. AfterDamageGiven: MightyWings (TotalDamage = Blocked + min(hp_loss, e.hp) >= 30 -> +2 STR)
    bool slippery_triggered = false;
    if (hp_loss > 0) {
        // HardToKillPower (Exoskeleton): cap single-hit HP loss!
        int16_t htk = e.powers.get(PowerId::HARD_TO_KILL_POWER);
        if (htk > 0 && hp_loss > htk) hp_loss = htk;
        // HardenedShellPower (Skulking Colony): cap total HP loss per side-turn (ALL damage sources!)
        int16_t hsh = e.powers.get(PowerId::HARDENED_SHELL_POWER);
        if (hsh > 0) {
            int32_t rem = std::max<int32_t>(0, static_cast<int32_t>(hsh) - static_cast<int32_t>(e.hp_lost_this_turn));
            if (hp_loss > rem) hp_loss = rem;
        }
        // SlipperyPower (Vantom / Inklets): reduce HP loss >= 1 to 1 (decrements in AfterDamageReceived if UnblockedDamage >= 1)
        int16_t slip = e.powers.get(PowerId::SLIPPERY_POWER);
        if (slip > 0 && hp_loss >= 1) {
            if (hp_loss > 1) hp_loss = 1;
            slippery_triggered = true;
        }
        // TheBoot (ModifyHpLostAfterOstyLate): unblocked powered attack damage 1..4 boosted to 5!
        if (is_attack && hp_loss >= 1 && hp_loss < 5 && (s.player.relic_mask2 & RF2_THE_BOOT)) {
            hp_loss = 5;
        }
    }
    if (out_total_dmg) *out_total_dmg = blocked + hp_loss;
    // MightyWings (AfterDamageGiven): TotalDamage = BlockedDamage + UnblockedDamage (excludes Overkill!) >= 30 -> +2 STR!
    if (is_attack && (s.player.event_relic_mask & ERF_MIGHTY_WINGS)) {
        const int32_t eff_unblocked = std::min<int32_t>(hp_loss, static_cast<int32_t>(e.hp));
        if (blocked + eff_unblocked >= 30) {
            apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, 2, true);
        }
    }
    if (slippery_triggered && hp_loss >= 1) {
        int16_t slip = e.powers.get(PowerId::SLIPPERY_POWER);
        if (slip > 0) e.powers.set(PowerId::SLIPPERY_POWER, static_cast<int16_t>(slip - 1));
    }

    if (hp_loss > 0) {
        // Mark deferred AfterAttack / AfterCardPlayed triggers (Skittish fires AFTER multi-hit cards!)
        if (hp_loss > 0) {
            if (is_attack) e.hit_this_turn |= 2; // bit 1 = unblocked attack hit during this card

            // FlutterPower (ThievingHopper): decrement per unblocked attack hit; at 0 stun (advancing nextState)!
            if (is_attack) {
                int16_t flt = e.powers.get(PowerId::FLUTTER_POWER);
                if (flt > 0) {
                    flt--;
                    e.powers.set(PowerId::FLUTTER_POWER, flt);
                    if (flt == 0) {
                        if (const ExactMonsterDef* md = get_exact_monster_def(e.id, s.ascension)) {
                            if (e.move_state < md->num_moves) {
                                uint8_t nxt = md->moves[e.move_state].follow_up_node;
                                if (nxt < md->num_moves) e.move_state = nxt;
                            }
                        }
                        e.stunned = 1;
                        e.intent_type = INTENT_UNKNOWN; e.intent_dmg = 0; e.intent_hits = 0;
                    }
                }
            }
            // AsleepPower (Lagavulin Matriarch): waking on HP loss removes Plating(12) + CreatureCmd.Stun(WakeUpMove, "SLASH_MOVE"=1)!
            if (e.powers.get(PowerId::ASLEEP_POWER) > 0) {
                e.powers.set(PowerId::ASLEEP_POWER, 0);
                e.powers.set(PowerId::PLATING_POWER, 0);
                e.move_state = 1; // SLASH_MOVE per LagavulinMatriarch.cs:27 & AsleepPower.cs!
                e.stunned = 1;
                e.intent_type = INTENT_UNKNOWN; e.intent_dmg = 0; e.intent_hits = 0;
            }
            // SlumberPower (Slumbering Beetle): decrement on HP loss; at 0 stun (nextMove="ROLL_OUT_MOVE"=1) & remove Plating!
            int16_t slm = e.powers.get(PowerId::SLUMBER_POWER);
            if (slm > 0) {
                slm--;
                e.powers.set(PowerId::SLUMBER_POWER, slm);
                if (slm == 0) {
                    e.powers.set(PowerId::PLATING_POWER, 0);
                    e.move_state = 1; // ROLL_OUT_MOVE per SlumberPower.cs:29!
                    e.stunned = 1;
                    e.intent_type = INTENT_UNKNOWN; e.intent_dmg = 0; e.intent_hits = 0;
                }
            }
        }

        e.hp_lost_this_turn = static_cast<int16_t>(std::min<int32_t>(9999, e.hp_lost_this_turn + hp_loss));
        e.hp = static_cast<int16_t>(std::max<int32_t>(0, e.hp - hp_loss));

        // PlowPower (Ceremonial Beast): at <= 150 (A0) / 160 (A9+) HP, removes Plow+STR+temp-STR-loss and forces STUN_MOVE (-> BEAST_CRY Phase 2)!
        int16_t plow = e.powers.get(PowerId::PLOW_POWER);
        if (plow > 0 && e.hp > 0 && e.hp <= plow) {
            e.powers.set(PowerId::STRENGTH_POWER, 0);
            e.powers.set(PowerId::MANGLE_POWER, 0);
            e.powers.set(PowerId::SHACKLING_POTION_POWER, 0);
            e.powers.set(PowerId::DARK_SHACKLES_POWER, 0);
            e.powers.set(PowerId::PLOW_POWER, 0);
            if (const ExactMonsterDef* md = get_exact_monster_def(e.id, s.ascension)) {
                int stun_mv = find_move_by_intent_and_dmg(*md, INTENT_UNKNOWN, 0);
                if (stun_mv >= 0) force_enemy_move(e, *md, stun_mv, s.ascension);
                else e.stunned = 1;
            } else {
                e.stunned = 1;
            }
        }
        // ShriekPower (Terror Eel): at <= 70 (A0) / 75 (A8+) HP, forces STUN_MOVE (-> TERROR_MOVE 99 Vuln)!
        int16_t shrk = e.powers.get(PowerId::SHRIEK_POWER);
        if (shrk > 0 && e.hp > 0 && e.hp <= shrk) {
            e.powers.set(PowerId::SHRIEK_POWER, 0);
            if (const ExactMonsterDef* md = get_exact_monster_def(e.id, s.ascension)) {
                int stun_mv = find_move_by_intent_and_dmg(*md, INTENT_UNKNOWN, 0);
                if (stun_mv >= 0) force_enemy_move(e, *md, stun_mv, s.ascension);
                else e.stunned = 1;
            } else {
                e.stunned = 1;
            }
        }

        if (e.hp <= 0) {
            // 1. WaterfallGiant SteamEruptionPower: stays alive at ABOUT_TO_BLOW_MOVE; clears ALL powers EXCEPT SteamEruption!
            int16_t steam = e.powers.get(PowerId::STEAM_ERUPTION_POWER);
            if (steam > 0) {
                e.flags |= EF_ABOUT_TO_BLOW;
                e.saved_steam_dmg = steam;
                e.hp = 9999;
                e.max_hp = 9999;
                e.block = 0;
                e.powers.clear();
                e.powers.set(PowerId::STEAM_ERUPTION_POWER, steam);
                if (const ExactMonsterDef* md = get_exact_monster_def(e.id, s.ascension)) {
                    int ab_mv = find_move_by_special(*md, MS_WATERFALL_ABOUT_TO_BLOW);
                    if (ab_mv >= 0) force_enemy_move(e, *md, ab_mv, s.ascension);
                }
                if ((s.player.relic_mask & RF_GREMLIN_HORN) && s.player.hp > 0) {
                    s.player.energy = static_cast<int8_t>(std::min<int32_t>(99, s.player.energy + 1));
                    draw_cards(s, 1, false, 0);
                }
                return false;
            }
            if (out_target_died) *out_target_died = true;

            // 2. TestSubject AdaptablePower: 1-turn untargetable RESPAWN_MOVE (Phase 1 100/111 -> Phase 2 200/212 -> Phase 3 300/313)!
            if (e.powers.get(PowerId::ADAPTABLE_POWER) > 0 && e.phase < 2) {
                e.alive = 0;
                e.flags |= EF_REVIVING;
                e.hp = 0;
                e.block = 0;
                // STS2: only AdaptablePower has ShouldPowerBeRemovedAfterOwnerDeath => false (Enrage is cleared!)
                e.powers.clear();
                e.powers.set(PowerId::ADAPTABLE_POWER, 1);
                if (const ExactMonsterDef* md = get_exact_monster_def(e.id, s.ascension)) {
                    int resp_mv = find_move_by_special(*md, MS_TEST_SUBJECT_RESPAWN);
                    if (resp_mv >= 0) force_enemy_move(e, *md, resp_mv, s.ascension);
                }
                if ((s.player.relic_mask & RF_GREMLIN_HORN) && s.player.hp > 0) {
                    s.player.energy = static_cast<int8_t>(std::min<int32_t>(99, s.player.energy + 1));
                    draw_cards(s, 1, false, 0);
                }
                return false;
            }

            MonsterId dead_id = e.id;
            int16_t reatt = e.powers.get(PowerId::REATTACH_POWER);
            int16_t illus = e.powers.get(PowerId::ILLUSION_POWER);
            int16_t infst = e.powers.get(PowerId::INFESTED_POWER);
            int16_t stock = e.powers.get(PowerId::STOCK_POWER);
            int16_t surp  = e.powers.get(PowerId::SURPRISE_POWER);
            int16_t stolen = e.stolen_stat;
            bool was_minion = (e.powers.get(PowerId::MINION_POWER) > 0);
            bool was_leader = !was_minion;

            e.alive = 0;
            e.hp = 0;
            e.block = 0;

            // Check if any OTHER enemy is still alive (for Decimillipede Reattach & Illusion revive)
            bool other_alive = false;
            for (int j = 0; j < s.num_enemies; ++j) {
                if (j != ei && s.enemies[j].alive) { other_alive = true; break; }
            }

            // 3. Decimillipede ReattachPower: stays dead for 1 turn (DEAD_MOVE) -> REATTACH_MOVE (25 HP); clears ALL other powers!
            if (reatt > 0 && other_alive) {
                e.flags2 |= EF2_DEAD_SEGMENT;
                e.flags &= static_cast<uint8_t>(~EF_PERFORMED_CUR);
                e.move_state = 3; // DEAD_MOVE
                e.intent_type = INTENT_UNKNOWN;
                e.intent_dmg = 0;
                e.intent_hits = 0;
                e.revive_timer = 2;
                e.powers.clear();
                e.powers.set(PowerId::REATTACH_POWER, reatt);
                if ((s.player.relic_mask & RF_GREMLIN_HORN) && s.player.hp > 0) {
                    s.player.energy = static_cast<int8_t>(std::min<int32_t>(99, s.player.energy + 1));
                    draw_cards(s, 1, false, 0);
                }
                return false; // Feed ONLY triggers on last segment!
            }

            // 4. IllusionPower (IllusionPower.cs:37-45): revives next Enemy turn preserving buffs & ITemporaryPower (Mangle/Shackling),
            //    while clearing all non-temporary Debuffs (Vuln, Weak, Frail, Demise, Debilitate, Poison, Strangle, Slow, Shrink, Constrict)!
            if (illus > 0 && other_alive) {
                e.flags |= EF_REVIVING;
                e.powers.set(PowerId::VULNERABLE_POWER, 0);
                e.powers.set(PowerId::WEAK_POWER, 0);
                e.powers.set(PowerId::FRAIL_POWER, 0);
                e.powers.set(PowerId::DEMISE_POWER, 0);
                e.powers.set(PowerId::DEBILITATE_POWER, 0);
                e.powers.set(PowerId::POISON_POWER, 0);
                e.powers.set(PowerId::STRANGLE_POWER, 0);
                e.powers.set(PowerId::SLOW_POWER, 0);
                e.powers.set(PowerId::SHRINK_POWER, 0);
                e.powers.set(PowerId::CONSTRICT_POWER, 0);
                if ((s.player.relic_mask & RF_GREMLIN_HORN) && s.player.hp > 0) {
                    s.player.energy = static_cast<int8_t>(std::min<int32_t>(99, s.player.energy + 1));
                    draw_cards(s, 1, false, 0);
                }
                return false;
            }

            bool had_swipe = e.powers.get(PowerId::SWIPE_POWER) > 0;
            e.powers.clear();

            // ThievingHopper SwipePower: return stolen card to Hand (or Discard if full) on death!
            if (had_swipe && e.stolen_card.id != CardId::NONE) {
                if (s.player.hand.count < MAX_HAND) s.player.hand.push_back(e.stolen_card);
                else if (s.player.discard.count < MAX_PILE) s.player.discard.push_back(e.stolen_card);
                e.stolen_card = CardInstance{};
            }

            // 5. On-death caster debuff cleanup & stat restoration (100% exact sts2.dll!)
            if (dead_id == MonsterId::SPECTRAL_KNIGHT) {
                s.player.powers.set(PowerId::HEX_POWER, 0);
                clear_affliction_all_piles(s, AFF_HEXED);
            } else if (dead_id == MonsterId::MAGI_KNIGHT) {
                s.player.powers.set(PowerId::DAMPEN_POWER, 0);
                auto restore_dampen = [](auto& pile) {
                    for (int i = 0; i < pile.count; ++i) {
                        if (pile.cards[i].enchant_flags & CEF_DAMPENED_UPG) {
                            pile.cards[i].flags |= CF_UPGRADED;
                            pile.cards[i].enchant_flags &= static_cast<uint8_t>(~CEF_DAMPENED_UPG);
                        }
                    }
                };
                restore_dampen(s.player.hand);
                restore_dampen(s.player.draw);
                restore_dampen(s.player.discard);
                restore_dampen(s.player.exhaust);
            } else if (dead_id == MonsterId::SLITHERING_STRANGLER) {
                s.player.powers.set(PowerId::CONSTRICT_POWER, 0);
            } else if (dead_id == MonsterId::SHRINKER_BEETLE) {
                s.player.powers.set(PowerId::SHRINK_POWER, 0);
            } else if (dead_id == MonsterId::THE_LOST && stolen > 0) {
                apply_power(s.player.powers, PowerId::STRENGTH_POWER, stolen);
            } else if (dead_id == MonsterId::THE_FORGOTTEN && stolen > 0) {
                apply_power(s.player.powers, PowerId::DEXTERITY_POWER, stolen);
            } else if (dead_id == MonsterId::TORCH_HEAD_AMALGAM) {
                // Queen Phase 2 trigger: set EF2_AMALGAM_DIED; if Queen is on BURN_BRIGHT, immediately switch to ENRAGE!
                for (int j = 0; j < s.num_enemies; ++j) {
                    if (s.enemies[j].alive && s.enemies[j].id == MonsterId::QUEEN) {
                        s.enemies[j].flags2 |= EF2_AMALGAM_DIED;
                        if (const ExactMonsterDef* qmd = get_exact_monster_def(MonsterId::QUEEN, s.ascension)) {
                            if (s.enemies[j].move_state < qmd->num_moves &&
                                qmd->moves[s.enemies[j].move_state].special_move == MS_QUEEN_BURN_BRIGHT) {
                                // Find ENRAGE_MOVE (self_str == 2, intent == INTENT_BUFF)
                                for (int k = 0; k < qmd->num_moves; ++k) {
                                    if (qmd->moves[k].intent_type == INTENT_BUFF && qmd->moves[k].self_str > 0) {
                                        force_enemy_move(s.enemies[j], *qmd, k, s.ascension);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 6. Death-Spawners: Infested (4 real stunned Wrigglers), Stock (Axebot 70/80->80/90->90/100), Surprise (Sneaky+FatGremlin)
            if (infst > 0) {
                for (int k = 0; k < 4; ++k) {
                    // StartStunned = true -> keep INTENT_UNKNOWN (SPAWNED_MOVE), do NOT overwrite intent!
                    spawn_exact_enemy(s, MonsterId::WRIGGLER, static_cast<uint8_t>(k), -1, -1, false, /*start_stunned=*/true, false);
                }
            }
            if (stock > 0) {
                int16_t next_stock = static_cast<int16_t>(stock - 1);
                uint8_t resp_cnt = static_cast<uint8_t>(2 - next_stock);
                int16_t next_hp = static_cast<int16_t>((s.ascension >= 8 ? 80 : 70) + 10 * resp_cnt);
                int ai = spawn_exact_enemy(s, MonsterId::AXEBOT, 0, ei, next_hp, false, false, false);
                if (ai >= 0) {
                    s.enemies[ai].powers.set(PowerId::STOCK_POWER, next_stock);
                    s.enemies[ai].counter = resp_cnt;
                    s.enemies[ai].flags2 &= static_cast<uint8_t>(~EF2_NEEDS_FIRST_ROLL);
                    if (!s.player.is_player_turn) s.enemies[ai].flags2 |= EF2_STUN_RESUME;
                    if (const ExactMonsterDef* amd = get_exact_monster_def(MonsterId::AXEBOT, s.ascension)) {
                        int boot_mv = find_move_by_special(*amd, MS_AXEBOT_BOOT_UP);
                        if (boot_mv >= 0) force_enemy_move(s.enemies[ai], *amd, boot_mv, s.ascension);
                    }
                }
            }
            if (surp > 0) {
                // SurprisePower.cs:34-35: rolls FatGremlin HP FIRST (CreateCreature), then adds SneakyGremlin FIRST, then FatGremlin SECOND!
                // Both already have SPAWNED_MOVE as move[0] (-> TACKLE_MOVE / FLEE_MOVE), so place directly on move[0]!
                int16_t fat_hp = roll_unique_monster_hp(s, MonsterId::FAT_GREMLIN);
                int s1 = spawn_exact_enemy(s, MonsterId::SNEAKY_GREMLIN, 0, -1, -1, false, false, false);
                if (s1 >= 0) {
                    s.enemies[s1].flags2 &= static_cast<uint8_t>(~EF2_NEEDS_FIRST_ROLL);
                    if (!s.player.is_player_turn) s.enemies[s1].flags2 |= EF2_STUN_RESUME;
                    s.enemies[s1].move_state = 0;
                    sync_exact_enemy_intent(s.enemies[s1], s.ascension);
                }
                int s2 = spawn_exact_enemy(s, MonsterId::FAT_GREMLIN, 1, -1, fat_hp, false, false, false);
                if (s2 >= 0) {
                    s.enemies[s2].flags2 &= static_cast<uint8_t>(~EF2_NEEDS_FIRST_ROLL);
                    if (!s.player.is_player_turn) s.enemies[s2].flags2 |= EF2_STUN_RESUME;
                    s.enemies[s2].move_state = 0;
                    sync_exact_enemy_intent(s.enemies[s2], s.ascension);
                }
            }

            // 7. On-ally-death reactions: CrabRage (+6 STR, +99 Block + auto-face!), Ravenous (+STR & Stun), Minion abandon!
            bool any_leader_alive = false;
            for (int j = 0; j < s.num_enemies; ++j) {
                if (!s.enemies[j].alive) continue;
                if (s.enemies[j].powers.get(PowerId::MINION_POWER) <= 0) any_leader_alive = true;
                if (s.enemies[j].powers.get(PowerId::CRAB_RAGE_POWER) > 0) {
                    apply_power(s.enemies[j].powers, PowerId::STRENGTH_POWER, 6); // Exact +6 STR (CrabRagePower.cs:416)!
                    s.enemies[j].block = static_cast<int16_t>(std::min<int32_t>(999, s.enemies[j].block + 99));
                    s.enemies[j].powers.set(PowerId::CRAB_RAGE_POWER, 0);
                    s.player.facing_enemy = surrounded_enemy_side(s.enemies[j], j); // Auto-face survivor (SurroundedPower.cs:38-44)!
                }
                int16_t rav = s.enemies[j].powers.get(PowerId::RAVENOUS_POWER);
                if (rav > 0) {
                    apply_power(s.enemies[j].powers, PowerId::STRENGTH_POWER, rav);
                    s.enemies[j].stunned = 1;
                    s.enemies[j].intent_type = INTENT_UNKNOWN;
                    s.enemies[j].intent_dmg = 0;
                    s.enemies[j].intent_hits = 0;
                }
            }
            if (was_leader && !any_leader_alive) {
                for (int j = 0; j < s.num_enemies; ++j) {
                    if (s.enemies[j].powers.get(PowerId::MINION_POWER) > 0) {
                        s.enemies[j].alive = 0;
                        s.enemies[j].hp = 0;
                        s.enemies[j].flags &= static_cast<uint8_t>(~EF_REVIVING);
                        s.enemies[j].powers.clear();
                    }
                }
            }
            // If ALL enemies are dead (no live & no reviving), clear dead-segment flags so combat ends!
            bool any_active = false;
            for (int j = 0; j < s.num_enemies; ++j) {
                if (s.enemies[j].alive || (s.enemies[j].flags & EF_REVIVING)) { any_active = true; break; }
            }
            if (!any_active) {
                for (int j = 0; j < s.num_enemies; ++j) {
                    s.enemies[j].flags2 &= static_cast<uint8_t>(~EF2_DEAD_SEGMENT);
                    s.enemies[j].revive_timer = 0;
                }
            } else if ((s.player.relic_mask & RF_GREMLIN_HORN) && s.player.hp > 0) {
                s.player.energy = static_cast<int8_t>(std::min<int32_t>(99, s.player.energy + 1));
                draw_cards(s, 1, false, 0);
            }
            return !was_minion; // MinionPower.ShouldOwnerDeathTriggerFatal() => false!
        }
    }
    return false;
}

// Snapshot alive enemies BEFORE non-attack AoE damage so death-spawners (PhrogParasite/Axebot/GremlinMerc)
// cannot be hit by the same AoE wave that killed their host!
inline void deal_aoe_non_attack_damage(CombatState& s, int32_t dmg, bool unblockable = false) noexcept {
    int snap_n = std::min<int>(s.num_enemies, MAX_ENEMIES);
    uint8_t snap_alive[MAX_ENEMIES] = {};
    for (int i = 0; i < snap_n; ++i) {
        if (s.enemies[i].alive) snap_alive[i] = 1;
    }
    for (int i = 0; i < snap_n && !s.done; ++i) {
        if (snap_alive[i] && s.enemies[i].alive) {
            deal_damage_to_enemy_ex(s, i, dmg, /*is_attack=*/false, nullptr, unblockable);
        }
    }
}

inline void gain_player_block(CombatState& s, int32_t amt, bool is_card_block = false) noexcept {
    if (amt <= 0) return;
    s.player.block = static_cast<int16_t>(std::min<int32_t>(9999, s.player.block + amt));
    (void)is_card_block;
    int16_t jug = s.player.powers.get(PowerId::JUGGERNAUT_POWER);
    if (jug > 0) {
        int ei = pick_random_alive_enemy(s);
        if (ei >= 0) {
            deal_damage_to_enemy_ex(s, ei, jug, /*is_attack=*/false);
        }
    }
}

inline void update_red_skull(CombatState& s) noexcept {
    auto& p = s.player;
    if (!(p.relic_mask & RF_RED_SKULL) || p.hp <= 0) return;
    bool below_half = (p.hp <= (p.max_hp / 2));
    bool is_active = (p.relic_flags & RRF_RED_SKULL_ACTIVE) != 0;
    if (below_half && !is_active) {
        p.relic_flags |= RRF_RED_SKULL_ACTIVE;
        apply_power_ex(s, p.powers, PowerId::STRENGTH_POWER, 3, true);
    } else if (!below_half && is_active) {
        p.relic_flags &= static_cast<uint16_t>(~RRF_RED_SKULL_ACTIVE);
        p.powers.add(PowerId::STRENGTH_POWER, -3);
    }
}

inline void heal_player(CombatState& s, int32_t amt) noexcept {
    if (amt <= 0 || s.player.hp <= 0) return;
    s.player.hp = static_cast<int16_t>(std::min<int32_t>(s.player.max_hp, static_cast<int32_t>(s.player.hp) + amt));
    update_red_skull(s);
}

inline bool try_lizard_tail(CombatState& s) noexcept {
    auto& p = s.player;
    if (p.hp <= 0 && (p.relic_mask & RF_LIZARD_TAIL) && !(p.relic_flags & RRF_LIZARD_TAIL_USD)) {
        p.relic_flags |= RRF_LIZARD_TAIL_USD;
        p.hp = static_cast<int16_t>(std::max<int32_t>(1, p.max_hp / 2));
        update_red_skull(s);
        return true;
    }
    return false;
}

inline void check_unceasing_top(CombatState& s, int depth) noexcept {
    auto& p = s.player;
    if (!s.done && p.is_player_turn && s.choice.mode == CHOICE_NONE &&
        (p.relic_mask & RF_UNCEASING_TOP) && p.hand.count == 0 &&
        (p.draw.count + p.discard.count) > 0 && depth < 12) {
        draw_cards(s, 1, false, depth + 1);
    }
}

inline void deal_damage_to_player(
    CombatState& s,
    int32_t dmg,
    bool unblockable = false,
    bool is_powered_attack = true,
    EnemyState* attacker = nullptr,
    int16_t* rupture_deferred = nullptr) noexcept
{
    auto& p = s.player;
    // ThornsPower (BeforeDamageReceived): fires BEFORE attack damage, even if dmg == 0!
    if (is_powered_attack && attacker != nullptr && attacker->alive) {
        int a_idx = static_cast<int>(attacker - s.enemies);
        if (a_idx >= 0 && a_idx < s.num_enemies) {
            int16_t th = p.powers.get(PowerId::THORNS_POWER);
            if (th > 0) {
                deal_damage_to_enemy_ex(s, a_idx, th, /*is_attack=*/false);
            }
        }
    }
    if (dmg > 0) {
        if (p.powers.get(PowerId::INTANGIBLE_POWER) > 0 && dmg > 1) dmg = 1;
        int32_t hp_loss = dmg;
        if (!unblockable) {
            int32_t blocked = std::min<int32_t>(p.block, dmg);
            p.block = static_cast<int16_t>(p.block - blocked);
            hp_loss = dmg - blocked;
        }
        if (hp_loss > 0 && (p.relic_mask & RF_TUNGSTEN_ROD)) {
            hp_loss = std::max<int32_t>(0, hp_loss - 1);
        }
        if (hp_loss > 0 && (p.relic_mask & RF_BEATING_REMNANT)) {
            int32_t rem_cap = std::max<int32_t>(0, 20 - static_cast<int32_t>(p.hp_lost_dmg_turn));
            if (hp_loss > rem_cap) hp_loss = rem_cap;
        }
        // BufferPower (LuckyTonic): prevents next HP loss from damage, consumes 1 stack!
        if (hp_loss > 0) {
            int16_t buf = p.powers.get(PowerId::BUFFER_POWER);
            if (buf > 0) {
                p.powers.set(PowerId::BUFFER_POWER, static_cast<int16_t>(buf - 1));
                hp_loss = 0;
            }
        }
        if (hp_loss > 0) {
            int32_t actual = std::min<int32_t>(p.hp, hp_loss);
            p.hp = static_cast<int16_t>(p.hp - actual);
            s.hp_lost_raw = static_cast<int16_t>(s.hp_lost_raw + actual);
            p.hp_lost_dmg_turn = static_cast<uint16_t>(std::min<int32_t>(9999, static_cast<int32_t>(p.hp_lost_dmg_turn) + actual));
            p.lost_hp_this_turn = 1;
            p.times_damaged_combat++;
            // LavaLamp (sts2.dll AfterDamageReceived): breaks on UnblockedDamage > 0 && !ValueProp.Unblockable
            if (!unblockable && actual > 0) {
                p.relic_flags2 |= RRF2_LAVA_LAMP_BROKEN;
            }

            // TheGambitPower: taking unblocked powered attack damage kills the player immediately!
            if (is_powered_attack && p.powers.get(PowerId::THE_GAMBIT_POWER) > 0) {
                p.powers.set(PowerId::THE_GAMBIT_POWER, 0);
                p.hp = 0;
            }

            if (p.hp <= 0) {
                if (!try_fairy_in_a_bottle(s)) {
                    try_lizard_tail(s);
                }
            }
            update_red_skull(s);

            if (p.hp > 0) {
                if (p.relic_mask & RF_SELF_FORMING_CLAY) {
                    p.powers.add(PowerId::SELF_FORMING_CLAY_POWER, 3);
                }
                if (p.is_player_turn && (p.relic_mask & RF_DEMON_TONGUE) && !(p.relic_flags & RRF_DEMON_TONGUE_USD) && actual > 0) {
                    p.relic_flags |= RRF_DEMON_TONGUE_USD;
                    heal_player(s, actual);
                }
                if (!s.done && (p.relic_mask & RF_CENTENNIAL_PUZZLE) && !(p.relic_flags & RRF_CENTENNIAL_USD)) {
                    p.relic_flags |= RRF_CENTENNIAL_USD;
                    draw_cards(s, 3, false, 0);
                }
            }

            if (p.is_player_turn && p.hp > 0) {
                int16_t rup = p.powers.get(PowerId::RUPTURE_POWER);
                if (rup > 0) {
                    if (rupture_deferred != nullptr) {
                        *rupture_deferred = static_cast<int16_t>(*rupture_deferred + rup);
                    } else {
                        apply_power_ex(s, p.powers, PowerId::STRENGTH_POWER, rup, true);
                    }
                }
                int16_t inf = p.powers.get(PowerId::INFERNO_POWER);
                if (inf > 0) {
                    deal_aoe_non_attack_damage(s, inf);
                }
            }
        }
    }
    // FlameBarrierPower (AfterDamageReceived): fires even on 0-dmg powered enemy attacks!
    if (is_powered_attack && attacker != nullptr && attacker->alive) {
        int a_idx = static_cast<int>(attacker - s.enemies);
        if (a_idx >= 0 && a_idx < s.num_enemies) {
            int16_t fb = p.powers.get(PowerId::FLAME_BARRIER_POWER);
            if (fb > 0) {
                deal_damage_to_enemy_ex(s, a_idx, fb, /*is_attack=*/false);
            }
        }
    }
}

inline void exhaust_card(CombatState& s, CardInstance c, bool caused_by_ethereal = false, int depth = 0) noexcept {
    c.cost_delta_turn = 0;
    c.cost_delta_until_played = 0;
    c.flags &= static_cast<uint8_t>(~CF_FREE_TURN);
    s.player.exhaust.push_back(c);
    s.player.exhausted_this_turn = 1;

    int16_t fnp = s.player.powers.get(PowerId::FEEL_NO_PAIN_POWER);
    if (fnp > 0) {
        gain_player_block(s, fnp, false);
    }
    int16_t de = s.player.powers.get(PowerId::DARK_EMBRACE_POWER);
    if (de > 0 && !caused_by_ethereal && depth < 12) {
        draw_cards(s, de, false, depth + 1);
    }
    if (c.id == CardId::DRUM_OF_BATTLE) {
        bool upg = (c.flags & CF_UPGRADED) != 0;
        int play_mult = 1 + static_cast<int>((c.enchant_flags & CEF_REPLAY_MASK) >> CEF_REPLAY_SHIFT);
        if (c.enchant_id == static_cast<uint8_t>(EnchantId::SPIRAL) ||
            (c.enchant_id == static_cast<uint8_t>(EnchantId::GLAM) && !(c.enchant_flags & CEF_USED))) {
            play_mult += 1;
        }
        int16_t dup = s.player.powers.get(PowerId::DUPLICATION_POWER);
        if (dup > 0) {
            play_mult += 1;
            s.player.powers.set(PowerId::DUPLICATION_POWER, static_cast<int16_t>(dup - 1));
        }
        s.player.energy = static_cast<int8_t>(std::min<int>(99, s.player.energy + (upg ? 3 : 2) * play_mult));
    }
    if ((s.player.relic_mask & RF_CHARONS_ASHES) && !s.done && depth < 12) {
        deal_aoe_non_attack_damage(s, 3);
    }
    // BurningSticks: first time each combat you Exhaust a Skill -> add a copy into your Hand!
    if ((s.player.relic_mask2 & RF2_BURNING_STICKS) &&
        !(s.player.relic_flags2 & RRF2_BURNING_STICKS_USD) && !s.done) {
        const CardMeta cm = get_card_meta(c.id);
        if (get_effective_card_type(c, cm) == CT_SKILL) {
            s.player.relic_flags2 |= RRF2_BURNING_STICKS_USD;
            CardInstance copy = c;
            copy.sort_key = s.next_sort_key++;
            if (s.player.hand.count < MAX_HAND) s.player.hand.push_back(copy);
            else if (s.player.discard.count < MAX_PILE) s.player.discard.push_back(copy);
        }
    }
    // ForgottenSoul (sts2.dll): whenever you Exhaust a card -> deal 1 unpowered dmg to random enemy!
    if ((s.player.event_relic_mask & ERF_FORGOTTEN_SOUL) && !s.done) {
        int rt = pick_random_alive_enemy(s);
        if (rt >= 0) deal_damage_to_enemy_ex(s, rt, 1, /*is_attack=*/false);
    }
    // JossPaper (sts2.dll): every 5 cards Exhausted -> draw 1 card!
    // Ethereal exhausts defer draw until AfterSideTurnEnd (after end-of-turn hand discard).
    if ((s.player.relic_mask2 & RF2_JOSS_PAPER) && !s.done && depth < 12) {
        if (s.player.joss_paper_ctr < 250) s.player.joss_paper_ctr++;
        if (!caused_by_ethereal && s.player.joss_paper_ctr >= 5) {
            s.player.joss_paper_ctr = static_cast<uint8_t>(s.player.joss_paper_ctr - 5);
            draw_cards(s, 1, false, depth + 1);
        }
    }
}

inline int count_strikes_in_combat(const CombatState& s, bool playing_is_strike) noexcept {
    // Exact sts2.dll PerfectedStrike.cs: counts CardTag.Strike across ALL piles (Hand + Draw + Discard + Exhaust + Play)!
    int cnt = playing_is_strike ? 1 : 0;
    for (int i = 0; i < s.player.hand.count; ++i)
        if (is_strike_card(s.player.hand.cards[i].id)) cnt++;
    for (int i = 0; i < s.player.draw.count; ++i)
        if (is_strike_card(s.player.draw.cards[i].id)) cnt++;
    for (int i = 0; i < s.player.discard.count; ++i)
        if (is_strike_card(s.player.discard.cards[i].id)) cnt++;
    for (int i = 0; i < s.player.exhaust.count; ++i)
        if (is_strike_card(s.player.exhaust.cards[i].id)) cnt++;
    return cnt;
}

inline int32_t dingy_dagger_damage(const CardInstance& c) noexcept {
    // DingyDagger.cs:24,35: unlimited upgrades (+3 + CurrentUpgradeLevel -> 7, 11, 16, 22, 29, 37...)!
    int32_t lvl = (c.misc > 0) ? static_cast<int32_t>(c.misc) : ((c.flags & CF_UPGRADED) ? 1 : 0);
    return 7 + 3 * lvl + (lvl * (lvl + 1)) / 2;
}

inline bool is_card_upgradable(const CardInstance& c) noexcept {
    if (c.id == CardId::DINGY_DAGGER) return true;
    if (c.flags & CF_UPGRADED) return false;
    const CardMeta m = get_card_meta(c.id);
    return m.type != CT_STATUS && m.type != CT_CURSE && c.id != CardId::NONE;
}

inline void upgrade_card_in_place(CardInstance& c) noexcept {
    if (!is_card_upgradable(c)) return;
    if (c.id == CardId::DINGY_DAGGER) {
        if (c.misc == 0 && (c.flags & CF_UPGRADED)) c.misc = 1;
        if (c.misc < 100) c.misc++;
        c.flags |= CF_UPGRADED;
        return;
    }
    c.flags |= CF_UPGRADED;
    const CardMeta m = get_card_meta(c.id);
    if (m.meta_flags & CMF_UPG_INNATE) c.flags |= CF_INNATE;
    if (m.meta_flags & CMF_UPG_RETAIN) c.flags |= CF_RETAIN;
    if (m.meta_flags & CMF_UPG_NO_EXHAUST) c.flags &= static_cast<uint8_t>(~CF_EXHAUST);
    if (m.meta_flags & CMF_UPG_NO_ETHEREAL) c.flags &= static_cast<uint8_t>(~CF_ETHEREAL);
}

// Exact STS2 CardPileCmd.Shuffle:
// Merges discard into draw, sorts by (id, sort_key) (StableShuffle), then UnstableShuffle(shuffle_rng).
inline void shuffle_discard_into_draw(CombatState& s) noexcept {
    auto& p = s.player;
    if (p.discard.count == 0) return;
    for (int i = 0; i < p.discard.count; ++i) {
        p.draw.push_back(p.discard.cards[i]);
    }
    p.discard.clear();
    // StableShuffle: exact replica of sts2 CardModel.CompareTo:
    //   (id, is_upgraded, resolved_energy_cost, misc_dynamic_var, sort_key)
    std::stable_sort(p.draw.cards, p.draw.cards + p.draw.count,
              [&s](const CardInstance& a, const CardInstance& b) {
                  if (a.id != b.id) return static_cast<uint16_t>(a.id) < static_cast<uint16_t>(b.id);
                  uint8_t ua = (a.flags & CF_UPGRADED) ? 1 : 0;
                  uint8_t ub = (b.flags & CF_UPGRADED) ? 1 : 0;
                  if (ua != ub) return ua < ub;
                  int8_t ca = get_card_cost_in_combat(s, a);
                  int8_t cb = get_card_cost_in_combat(s, b);
                  if (ca != cb) return ca < cb;
                  if (a.misc != b.misc) return a.misc < b.misc;
                  return a.sort_key < b.sort_key;
              });
    s.shuffle_rng.unstable_shuffle(p.draw.cards, p.draw.count);

    // PerfectFit (ModifyShuffleOrder, non-initial shuffle): place PerfectFit cards on TOP of draw pile (index 0!)
    bool any_pf = false;
    for (int i = 0; i < p.draw.count; ++i) {
        if (p.draw.cards[i].enchant_id == static_cast<uint8_t>(EnchantId::PERFECT_FIT)) {
            any_pf = true;
            break;
        }
    }
    if (any_pf) {
        std::stable_partition(p.draw.cards, p.draw.cards + p.draw.count,
            [](const CardInstance& c) { return c.enchant_id == static_cast<uint8_t>(EnchantId::PERFECT_FIT); });
    }

    // TheAbacus (AfterShuffle): gain 6 unpowered Block
    if (p.relic_mask2 & RF2_THE_ABACUS) {
        gain_player_block(s, 6, false);
    }

    // Exact sts2.dll BiiigHug (AfterShuffle): generate 1 Soot into Draw pile at random position!
    if ((p.relic_mask2 & RF2_BIIIG_HUG) && p.draw.count < MAX_PILE) {
        insert_card_into_draw_random(s, make_status_card(s, CardId::SOOT));
    }

    // StratagemPower (AfterShuffle): move `strat` cards from Draw into Hand
    int16_t strat = p.powers.get(PowerId::STRATAGEM_POWER);
    for (int k = 0; k < strat && p.draw.count > 0 && p.hand.count < MAX_HAND; ++k) {
        CardInstance sc = p.draw.pop_front();
        p.hand.push_back(sc);
    }
}

inline bool check_combat_end(CombatState& s) noexcept {
    if (s.done) return true;
    if (s.player.hp <= 0) {
        if (try_fairy_in_a_bottle(s) || try_lizard_tail(s)) {
            return false;
        }
        s.done = 1;
        s.won = 0;
        return true;
    }
    bool any_active = false;
    for (int i = 0; i < s.num_enemies; ++i) {
        if (s.enemies[i].alive || (s.enemies[i].flags & (EF_REVIVING | EF_ABOUT_TO_BLOW))) {
            any_active = true;
            break;
        }
    }
    if (!any_active) {
        s.done = 1;
        s.won = 1;
        if (s.player.hp > 0) {
            int32_t heal_amt = 0;
            if ((s.player.relic_mask & RF_MEAT_ON_THE_BONE) && s.player.hp <= (s.player.max_hp / 2)) heal_amt += 12;
            if (s.player.has_relic(RelicId::BURNING_BLOOD)) heal_amt += 6;
            if (s.player.relic_mask & RF_BLACK_BLOOD) heal_amt += 12;
            if (heal_amt > 0) {
                s.player.hp = static_cast<int16_t>(std::min<int32_t>(s.player.max_hp, s.player.hp + heal_amt));
            }
        }
        return true;
    }
    return false;
}

// Shared single-card draw core used by BOTH draw_cards() and draw_one_card_return_type() (Pillage)
// Guarantees 100% parity for Confused/Slither, Hex, Ringing, Void -1E, Automation, Hellraiser, and ChainsOfBinding!
inline CardType draw_single_card_core(CombatState& s, int depth) noexcept {
    auto& p = s.player;
    if (p.hand.count >= MAX_HAND) return CT_NONE;
    if (p.draw.count == 0) {
        if (p.discard.count == 0) return CT_NONE;
        shuffle_discard_into_draw(s);
    }
    if (p.draw.count == 0) return CT_NONE;
    CardInstance c = p.draw.pop_front();
    const CardMeta dm = get_card_meta(c.id);
    const CardType dt = get_effective_card_type(c, dm);
    // SneckoEye / ConfusedPower OR Slither enchantment: randomize drawn card cost 0..3
    if (p.powers.get(PowerId::CONFUSED_POWER) > 0 ||
        c.enchant_id == static_cast<uint8_t>(EnchantId::SLITHER)) {
        if (!(dm.meta_flags & CMF_XCOST) && is_card_playable_type(c.id, dt)) {
            c.cost_override = static_cast<int8_t>(s.combat_rng.next_int(4));
        }
    }
    // Spectral Knight HexPower & RingingPower: apply afflictions on draw
    if (p.powers.get(PowerId::HEX_POWER) > 0) {
        c.afflictions |= AFF_HEXED;
    }
    if (p.powers.get(PowerId::RINGING_POWER) > 0) {
        c.afflictions |= AFF_RINGING;
    }
    p.hand.push_back(c);
    if (c.id == CardId::VOID_ID && p.energy > 0) {
        p.energy = static_cast<int8_t>(p.energy - 1);
    }

    // AutomationPower: every 10 cards drawn -> gain `amount` Energy!
    for (int pk = 0; pk < p.powers.count; ++pk) {
        if (p.powers.slots[pk].id == PowerId::AUTOMATION_POWER && p.powers.slots[pk].amount > 0) {
            if (p.powers.slots[pk].skip_next_tick == 0) p.powers.slots[pk].skip_next_tick = 10;
            p.powers.slots[pk].skip_next_tick--;
            if (p.powers.slots[pk].skip_next_tick == 0) {
                p.energy = static_cast<int8_t>(std::min<int>(99, p.energy + p.powers.slots[pk].amount));
                p.powers.slots[pk].skip_next_tick = 10;
            }
            break;
        }
    }

    // HellraiserPower (AfterCardDrawnEarly) runs BEFORE ChainsOfBinding (AfterCardDrawn),
    // but ChainsOfBinding STILL runs in Hook.AfterCardDrawn on that drawn card!
    if (p.powers.get(PowerId::HELLRAISER_POWER) > 0 && is_strike_card(c.id) && !s.done && depth < 9) {
        CardInstance auto_c = p.hand.remove_at(p.hand.count - 1);
        const uint16_t sk = auto_c.sort_key;
        const TargetType atgt = get_effective_card_target(auto_c, get_card_meta(auto_c.id));
        int tgt = (atgt == TT_ANY_ENEMY) ? pick_random_alive_enemy(s) : 0;
        if (tgt >= 0) {
            execute_card_play(s, auto_c, tgt, /*is_auto_play=*/true, /*force_exhaust=*/false, calc_auto_play_x(s, auto_c), depth + 1);
            check_combat_end(s);
        } else {
            p.discard.push_back(auto_c);
        }
        // ChainsOfBindingPower.AfterCardDrawn still binds the drawn card (consuming 1 bind slot this turn!)
        if (!s.done && p.bound_cards_remaining > 0) {
            auto mark_bound_by_sk = [sk](auto& pile) -> bool {
                for (int i = pile.count - 1; i >= 0; --i) {
                    if (pile.cards[i].sort_key == sk) {
                        if (pile.cards[i].afflictions == 0) {
                            pile.cards[i].flags |= CF_BOUND;
                            pile.cards[i].afflictions |= AFF_BOUND;
                            return true;
                        }
                        return false;
                    }
                }
                return false;
            };
            if (mark_bound_by_sk(p.discard) || mark_bound_by_sk(p.draw) || mark_bound_by_sk(p.exhaust) || mark_bound_by_sk(p.hand)) {
                p.bound_cards_remaining--;
            }
        }
        return dt;
    }

    // Queen ChainsOfBindingPower (AfterCardDrawn): first N un-afflicted cards drawn each turn are Afflicted with Bound!
    if (p.bound_cards_remaining > 0 && p.hand.count > 0 && p.hand.cards[p.hand.count - 1].afflictions == 0) {
        p.hand.cards[p.hand.count - 1].flags |= CF_BOUND;
        p.hand.cards[p.hand.count - 1].afflictions |= AFF_BOUND;
        p.bound_cards_remaining--;
    }
    return dt;
}

inline void draw_cards(CombatState& s, int count, bool from_hand_draw, int depth) noexcept {
    auto& p = s.player;
    // Exact sts2.dll Fiddle.ShouldDraw: blocks non-hand draws ONLY during player's turn (allows enemy-turn CentennialPuzzle!)
    if (!from_hand_draw && (p.powers.get(PowerId::NO_DRAW_POWER) > 0 || ((p.relic_mask2 & RF2_FIDDLE) && p.is_player_turn))) return;
    for (int i = 0; i < count; ++i) {
        if (draw_single_card_core(s, depth) == CT_NONE) break;
        if (s.done) break;
    }
}

// Helper for Pillage: draw 1 card and return its effective type (CT_NONE if nothing drawn)
inline CardType draw_one_card_return_type(CombatState& s, int depth) noexcept {
    auto& p = s.player;
    if (p.powers.get(PowerId::NO_DRAW_POWER) > 0 || ((p.relic_mask2 & RF2_FIDDLE) && p.is_player_turn)) return CT_NONE;
    return draw_single_card_core(s, depth);
}

// ---------- Monster Move State Machines (verified against decompiled sts2.dll) ----------

inline void set_enemy_intent_from_state(EnemyState& e, uint8_t asc) noexcept {
    const bool deadly = asc >= 9;
    switch (e.id) {
        case MonsterId::FUZZY_WURM_CRAWLER: {
            int16_t dmg = deadly ? 6 : 4;
            if (e.move_state == 0 || e.move_state == 2) {
                e.intent_type = INTENT_ATTACK; e.intent_dmg = dmg; e.intent_hits = 1;
            } else {
                e.intent_type = INTENT_BUFF; e.intent_dmg = 0; e.intent_hits = 0;
            }
            break;
        }
        case MonsterId::CUBEX_CONSTRUCT: {
            int16_t blast = deadly ? 8 : 7;
            int16_t expel = deadly ? 6 : 5;
            if (e.move_state == 0) {
                e.intent_type = INTENT_BUFF; e.intent_dmg = 0; e.intent_hits = 0;
            } else if (e.move_state == 1 || e.move_state == 2) {
                e.intent_type = INTENT_ATTACK_BUFF; e.intent_dmg = blast; e.intent_hits = 1;
            } else {
                e.intent_type = INTENT_ATTACK; e.intent_dmg = expel; e.intent_hits = 2;
            }
            break;
        }
        case MonsterId::FLYCONID: {
            int16_t spore = deadly ? 9 : 8;
            int16_t smash = deadly ? 12 : 11;
            if (e.move_state == 0) {
                e.intent_type = INTENT_DEBUFF; e.intent_dmg = 0; e.intent_hits = 0;
            } else if (e.move_state == 1) {
                e.intent_type = INTENT_ATTACK_DEBUFF; e.intent_dmg = spore; e.intent_hits = 1;
            } else {
                e.intent_type = INTENT_ATTACK; e.intent_dmg = smash; e.intent_hits = 1;
            }
            break;
        }
        case MonsterId::LEAF_SLIME_M: {
            int16_t clump = deadly ? 9 : 8;
            if (e.move_state == 0) {
                e.intent_type = INTENT_DEBUFF; e.intent_dmg = 0; e.intent_hits = 0;
            } else {
                e.intent_type = INTENT_ATTACK; e.intent_dmg = clump; e.intent_hits = 1;
            }
            break;
        }
        case MonsterId::TWIG_SLIME_M: {
            int16_t clump = deadly ? 12 : 11;
            if (e.move_state == 0) {
                e.intent_type = INTENT_DEBUFF; e.intent_dmg = 0; e.intent_hits = 0;
            } else {
                e.intent_type = INTENT_ATTACK; e.intent_dmg = clump; e.intent_hits = 1;
            }
            break;
        }
        default:
            e.intent_type = INTENT_NONE; e.intent_dmg = 0; e.intent_hits = 0;
            break;
    }
}

inline void enemy_roll_next_move(CombatState& s, int enemy_idx, bool is_first_turn) noexcept {
    EnemyState& e = s.enemies[enemy_idx];
    if (!e.alive && !(e.flags & EF_REVIVING) && !(e.flags2 & EF2_DEAD_SEGMENT)) return;
    if (s.use_extracted_enc) {
        exact_roll_next_move(s, enemy_idx, is_first_turn);
        return;
    }
    switch (e.id) {
        case MonsterId::FUZZY_WURM_CRAWLER:
            if (is_first_turn) e.move_state = 0;
            else if (e.move_state == 0) e.move_state = 1;
            else if (e.move_state == 1) e.move_state = 2;
            else e.move_state = 0;
            break;

        case MonsterId::CUBEX_CONSTRUCT:
            if (is_first_turn) e.move_state = 0;
            else if (e.move_state == 0) e.move_state = 1;
            else if (e.move_state == 1) e.move_state = 2;
            else if (e.move_state == 2) e.move_state = 3;
            else e.move_state = 1;
            break;

        case MonsterId::FLYCONID: {
            auto in_recent = [&](uint8_t st, int n_back) {
                int start = std::max(0, static_cast<int>(e.move_log_len) - n_back);
                for (int i = start; i < e.move_log_len; ++i)
                    if (e.move_log[i] == st) return true;
                return false;
            };
            if (is_first_turn) {
                float w1 = 1.0f, w2 = 1.0f;
                float r = s.monster_ai_rng.next_float(w1 + w2);
                e.move_state = (r <= w1) ? 1 : 2;
            } else {
                float w0 = in_recent(0, 3) ? 0.0f : 1.0f;
                float w1 = in_recent(1, 2) ? 0.0f : 1.0f;
                float w2 = in_recent(2, 1) ? 0.0f : 1.0f;
                float r = s.monster_ai_rng.next_float(w0 + w1 + w2);
                if (r <= w0) e.move_state = 0;
                else if (r <= w0 + w1) e.move_state = 1;
                else e.move_state = 2;
            }
            break;
        }
        case MonsterId::LEAF_SLIME_M:
            if (is_first_turn) e.move_state = 0;
            else e.move_state = (e.move_state == 0) ? 1 : 0;
            break;

        case MonsterId::TWIG_SLIME_M: {
            if (is_first_turn) {
                e.move_state = 0;
            } else {
                bool last_sticky = e.move_log_len > 0 && e.move_log[e.move_log_len - 1] == 0;
                bool last2_pounce = e.move_log_len >= 2 &&
                    e.move_log[e.move_log_len - 1] == 1 && e.move_log[e.move_log_len - 2] == 1;
                float w_pounce = last2_pounce ? 0.0f : 1.0f;
                float w_sticky = last_sticky ? 0.0f : 1.0f;
                float r = s.monster_ai_rng.next_float(w_pounce + w_sticky);
                e.move_state = (r <= w_pounce) ? 1 : 0;
            }
            break;
        }
        default:
            break;
    }
    set_enemy_intent_from_state(e, s.ascension);
}

inline bool execute_enemy_move(CombatState& s, int enemy_idx) noexcept {
    if (s.use_extracted_enc) {
        return exact_execute_enemy_move(s, enemy_idx);
    }
    EnemyState& e = s.enemies[enemy_idx];
    if (!e.alive || s.done) return false;
    if (e.move_log_len < 16) e.move_log[e.move_log_len++] = e.move_state;
    else {
        for (int i = 1; i < 16; ++i) e.move_log[i - 1] = e.move_log[i];
        e.move_log[15] = e.move_state;
    }

    if (e.stunned) {
        e.stunned = 0;
        return false;
    }

    auto do_attack = [&](int32_t base_dmg, int hits) {
        for (int h = 0; h < hits && s.player.hp > 0 && e.alive; ++h) {
            int32_t dmg = calc_attack_damage(base_dmg, e.powers, s.player.powers, false, true, 0, false);
            deal_damage_to_player(s, dmg, false, true, &e, nullptr);
        }
    };

    const bool deadly = s.ascension >= 9;
    switch (e.id) {
        case MonsterId::FUZZY_WURM_CRAWLER:
            if (e.move_state == 0 || e.move_state == 2) {
                do_attack(deadly ? 6 : 4, 1);
            } else {
                apply_power(e.powers, PowerId::STRENGTH_POWER, 7);
            }
            break;

        case MonsterId::CUBEX_CONSTRUCT:
            if (e.move_state == 0) {
                apply_power(e.powers, PowerId::STRENGTH_POWER, 2);
            } else if (e.move_state == 1 || e.move_state == 2) {
                do_attack(deadly ? 8 : 7, 1);
                if (s.player.hp > 0 && e.alive) apply_power(e.powers, PowerId::STRENGTH_POWER, 2);
            } else {
                do_attack(deadly ? 6 : 5, 2);
            }
            break;

        case MonsterId::FLYCONID:
            if (e.move_state == 0) {
                apply_power(s.player.powers, PowerId::VULNERABLE_POWER, 2, /*skip_next_tick=*/true);
            } else if (e.move_state == 1) {
                do_attack(deadly ? 9 : 8, 1);
                if (s.player.hp > 0 && e.alive) apply_power(s.player.powers, PowerId::FRAIL_POWER, 2, /*skip_next_tick=*/true);
            } else {
                do_attack(deadly ? 12 : 11, 1);
            }
            break;

        case MonsterId::LEAF_SLIME_M:
            if (e.move_state == 0) {
                for (int k = 0; k < 2; ++k) {
                    CardInstance sl{};
                    sl.id = CardId::SLIMED;
                    sl.sort_key = s.next_sort_key++;
                    sl.cost_override = -1;
                    sl.flags = CF_EXHAUST;
                    s.player.discard.push_back(sl);
                }
            } else {
                do_attack(deadly ? 9 : 8, 1);
            }
            break;

        case MonsterId::TWIG_SLIME_M:
            if (e.move_state == 0) {
                CardInstance sl{};
                sl.id = CardId::SLIMED;
                sl.sort_key = s.next_sort_key++;
                sl.cost_override = -1;
                sl.flags = CF_EXHAUST;
                s.player.discard.push_back(sl);
            } else {
                do_attack(deadly ? 12 : 11, 1);
            }
            break;

        default:
            break;
    }
    return false;
}

inline void tick_down_round_powers(PowerMap& pm) noexcept {
    pm.tick_down_duration(PowerId::VULNERABLE_POWER);
    pm.tick_down_duration(PowerId::WEAK_POWER);
    pm.tick_down_duration(PowerId::FRAIL_POWER);
}

// Start a new player turn
inline void begin_player_turn(CombatState& s, bool is_extra_turn = false) noexcept {
    if (!is_extra_turn) s.round_num++;
    s.player.turn_num++;
    s.player.is_player_turn = 1;

    // AggressionPower (BeforeSideTurnStart): pull up to `amount` random Attacks from Discard -> Hand and upgrade
    // Note: sts2 calls UnstableShuffle(CombatCardSelection) even when discard has 0 Attacks (consuming 1 next_ulong)!
    int16_t agg = s.player.powers.get(PowerId::AGGRESSION_POWER);
    if (agg > 0) {
        int atk_indices[MAX_PILE];
        int atk_cnt = 0;
        for (int i = 0; i < s.player.discard.count; ++i) {
            const CardInstance& dc = s.player.discard.cards[i];
            if (get_effective_card_type(dc, get_card_meta(dc.id)) == CT_ATTACK) {
                atk_indices[atk_cnt++] = i;
            }
        }
        s.card_select_rng.unstable_shuffle(atk_indices, atk_cnt);
        if (atk_cnt > 0) {
            int take = std::min<int>(agg, atk_cnt);
            std::sort(atk_indices, atk_indices + take, std::greater<int>());
            for (int k = 0; k < take && s.player.hand.count < MAX_HAND; ++k) {
                CardInstance c = s.player.discard.remove_at(atk_indices[k]);
                upgrade_card_in_place(c);
                s.player.hand.push_back(c);
            }
        }
    }

    // HistoryCourse: snapshot previous turn's last Attack BEFORE any draw/start-of-turn card triggers!
    const uint16_t hc_prev_atk = s.player.history_last_atk_packed;
    s.player.history_last_atk_packed = 0;

    // Clear block unless BarricadePower or BlurPower is active (SturdyClamp retains up to 10 Block!)
    int16_t blur_pow = s.player.powers.get(PowerId::BLUR_POWER);
    if (s.player.powers.get(PowerId::BARRICADE_POWER) <= 0 && blur_pow <= 0) {
        if (s.player.relic_mask & RF_STURDY_CLAMP) {
            s.player.block = static_cast<int16_t>(std::min<int16_t>(s.player.block, 10));
        } else {
            s.player.block = 0;
        }
    }
    if (blur_pow > 0) {
        s.player.powers.set(PowerId::BLUR_POWER, static_cast<int16_t>(blur_pow - 1));
    }

    // AfterBlockCleared relics: Anchor (T1 +10), FakeAnchor (T1 +4), DiamondDiadem (T1 +20 + 1 Blur), HornCleat (T2 +14), CaptainsWheel (T3 +18), Sai (+7 every turn)
    if ((s.player.relic_mask & (RF_ANCHOR | RF_HORN_CLEAT | RF_CAPTAINS_WHEEL)) ||
        (s.player.relic_mask2 & (RF2_DIAMOND_DIADEM | RF2_SAI)) ||
        (s.player.event_relic_mask & ERF_FAKE_ANCHOR)) {
        if ((s.player.relic_mask & RF_ANCHOR) && s.player.turn_num == 1) {
            gain_player_block(s, 10, false);
            if (check_combat_end(s)) return;
        }
        if ((s.player.event_relic_mask & ERF_FAKE_ANCHOR) && s.player.turn_num == 1) {
            gain_player_block(s, 4, false);
            if (check_combat_end(s)) return;
        }
        if ((s.player.relic_mask2 & RF2_DIAMOND_DIADEM) && s.player.turn_num == 1) {
            gain_player_block(s, 20, false);
            apply_power_ex(s, s.player.powers, PowerId::BLUR_POWER, 1, true);
            if (check_combat_end(s)) return;
        }
        if ((s.player.relic_mask & RF_HORN_CLEAT) && s.player.turn_num == 2) {
            gain_player_block(s, 14, false);
            if (check_combat_end(s)) return;
        }
        if ((s.player.relic_mask & RF_CAPTAINS_WHEEL) && s.player.turn_num == 3) {
            gain_player_block(s, 18, false);
            if (check_combat_end(s)) return;
        }
        if (s.player.relic_mask2 & RF2_SAI) {
            gain_player_block(s, 7, false);
            if (check_combat_end(s)) return;
        }
    }

    // AfterBlockCleared triggers: SelfFormingClayPower, BlockNextTurnPower (Prolong) & ToricToughnessPower
    int16_t sfc = s.player.powers.get(PowerId::SELF_FORMING_CLAY_POWER);
    if (sfc > 0) {
        s.player.powers.set(PowerId::SELF_FORMING_CLAY_POWER, 0);
        gain_player_block(s, sfc, false);
        if (check_combat_end(s)) return;
    }
    int16_t bnt = s.player.powers.get(PowerId::BLOCK_NEXT_TURN_POWER);
    if (bnt > 0) {
        s.player.powers.set(PowerId::BLOCK_NEXT_TURN_POWER, 0);
        gain_player_block(s, bnt, false);
        if (check_combat_end(s)) return;
    }
    if (s.player.next_turn_block > 0) {
        uint8_t ntb = s.player.next_turn_block;
        s.player.next_turn_block = 0;
        gain_player_block(s, ntb, false);
        if (check_combat_end(s)) return;
    }
    for (int pk = 0; pk < s.player.powers.count; ++pk) {
        if (s.player.powers.slots[pk].id == PowerId::TORIC_TOUGHNESS_POWER) {
            int16_t tt_blk = s.player.powers.slots[pk].amount;
            uint8_t tt_rem = s.player.powers.slots[pk].skip_next_tick;
            if (tt_rem <= 1) s.player.powers.set(PowerId::TORIC_TOUGHNESS_POWER, 0);
            else s.player.powers.slots[pk].skip_next_tick = static_cast<uint8_t>(tt_rem - 1);
            if (tt_blk > 0) {
                gain_player_block(s, tt_blk, false);
                if (check_combat_end(s)) return;
            }
            break;
        }
    }

    // Turn 1 Combat-Start Relics (zero overhead when relic masks are all 0!)
    if (s.player.turn_num == 1 && (((s.player.relic_mask | s.player.relic_mask2) != 0) || s.player.event_relic_mask != 0)) {
        auto& p = s.player;
        if (p.relic_mask & RF_STONE_CRACKER) {
            int upg_idx[MAX_PILE];
            int ucnt = 0;
            for (int i = 0; i < p.draw.count; ++i) {
                if (is_card_upgradable(p.draw.cards[i])) upg_idx[ucnt++] = i;
            }
            int take = std::min<int>(2, ucnt);
            for (int k = 0; k < take; ++k) {
                int pick = k + s.card_select_rng.next_int(ucnt - k);
                std::swap(upg_idx[k], upg_idx[pick]);
                upgrade_card_in_place(p.draw.cards[upg_idx[k]]);
            }
        }
        if (p.relic_mask2 & RF2_BLESSED_ANTLER) {
            for (int k = 0; k < 3 && p.draw.count < MAX_PILE; ++k) {
                insert_card_into_draw_random(s, make_status_card(s, CardId::DAZED));
            }
        }
        if ((p.relic_mask2 & RF2_SNECKO_EYE) || (p.event_relic_mask & ERF_FAKE_SNECKO_EYE)) {
            p.powers.set(PowerId::CONFUSED_POWER, 1);
        }
        if (p.relic_mask2 & RF2_JEWELED_MASK) {
            // JeweledMask.cs: prefers non-Innate Power cards first, falling back to Innate Powers if none!
            int pwr_non_inn[MAX_PILE], pwr_inn[MAX_PILE];
            int n_non_inn = 0, n_inn = 0;
            for (int i = 0; i < p.draw.count; ++i) {
                const CardInstance& dc = p.draw.cards[i];
                const CardMeta dcm = get_card_meta(dc.id);
                if (get_effective_card_type(dc, dcm) == CT_POWER) {
                    const bool is_inn = ((dc.flags & CF_INNATE) != 0) || ((dcm.meta_flags & CMF_INNATE) != 0) ||
                                        ((dc.flags & CF_UPGRADED) != 0 && (dcm.meta_flags & CMF_UPG_INNATE) != 0);
                    if (is_inn) pwr_inn[n_inn++] = i;
                    else pwr_non_inn[n_non_inn++] = i;
                }
            }
            const int* pool_arr = (n_non_inn > 0) ? pwr_non_inn : pwr_inn;
            const int pcnt = (n_non_inn > 0) ? n_non_inn : n_inn;
            if (pcnt > 0 && p.hand.count < MAX_HAND) {
                int pick = pool_arr[s.card_select_rng.next_int(pcnt)];
                CardInstance jc = p.draw.remove_at(pick);
                jc.flags |= CF_FREE_COMBAT;
                p.hand.push_back(jc);
            }
        }
        if (p.relic_mask & RF_VAJRA) apply_power_ex(s, p.powers, PowerId::STRENGTH_POWER, 1, true);
        if (p.relic_mask & RF_ODDLY_SMOOTH_STONE) apply_power_ex(s, p.powers, PowerId::DEXTERITY_POWER, 1, true);
        if (p.relic_mask & RF_BRONZE_SCALES) apply_power_ex(s, p.powers, PowerId::THORNS_POWER, 3, true);
        if (p.relic_mask & RF_GORGET) apply_power_ex(s, p.powers, PowerId::PLATING_POWER, 4, true);
        if (p.relic_mask2 & RF2_RINGING_TRIANGLE) apply_power_ex(s, p.powers, PowerId::RETAIN_HAND_POWER, 1, true);
        if ((p.relic_mask2 & RF2_BELT_BUCKLE) && p.potions_held_count == 0 && !(p.relic_flags & RRF_BELT_BUCKLE_ACT)) {
            p.relic_flags |= RRF_BELT_BUCKLE_ACT;
            apply_power_ex(s, p.powers, PowerId::DEXTERITY_POWER, 2, true);
        }
        if ((p.relic_mask2 & RF2_SLING_OF_COURAGE) && (p.relic_flags & RRF_IS_ELITE_ROOM)) {
            apply_power_ex(s, p.powers, PowerId::STRENGTH_POWER, 2, true);
        }
        if (p.relic_mask2 & RF2_SWORD_OF_JADE) {
            apply_power_ex(s, p.powers, PowerId::STRENGTH_POWER, 3, true);
        }
        if (p.relic_mask2 & RF2_ROYAL_POISON) {
            deal_damage_to_player(s, 4, /*unblockable=*/true, /*is_powered_attack=*/false);
            if (check_combat_end(s)) return;
        }
        if ((p.relic_mask & RF_PANTOGRAPH) && (p.relic_flags & RRF_IS_BOSS_ROOM)) {
            heal_player(s, 25);
        }
        if (p.relic_mask & RF_BLOOD_VIAL) {
            heal_player(s, 2);
        }
        if (p.event_relic_mask & ERF_FAKE_BLOOD_VIAL) {
            heal_player(s, 1);
        }
        if (p.relic_mask2 & RF2_BATH_TOWEL) {
            heal_player(s, 8);
        }
        if (p.relic_mask & RF_AKABEKO) {
            apply_power_ex(s, p.powers, PowerId::VIGOR_POWER, 8, true);
        }
        if (p.relic_mask & RF_RED_SKULL) {
            update_red_skull(s);
        }
        if (p.relic_mask2 & RF2_PHILOSOPHERS_STONE) {
            for (int i = 0; i < s.num_enemies; ++i) {
                if (s.enemies[i].alive) apply_power(s.enemies[i].powers, PowerId::STRENGTH_POWER, 1);
            }
        }
        if (p.relic_mask & RF_BAG_OF_MARBLES) {
            for (int i = 0; i < s.num_enemies; ++i) {
                if (s.enemies[i].alive) apply_power_ex(s, s.enemies[i].powers, PowerId::VULNERABLE_POWER, 1, true);
            }
        }
        if (p.relic_mask & RF_RED_MASK) {
            for (int i = 0; i < s.num_enemies; ++i) {
                if (s.enemies[i].alive) apply_power_ex(s, s.enemies[i].powers, PowerId::WEAK_POWER, 1, true);
            }
        }
        if (p.relic_mask & RF_FESTIVE_POPPER) {
            deal_aoe_non_attack_damage(s, 9);
            if (check_combat_end(s)) return;
        }
        // Event combat relics (Turn 1 start): TormentousCollar, EmberTea, TeaOfDiscourtesy
        if ((p.event_relic_mask & ERF_TORMENTOUS_COLLAR) && (p.relic_flags & RRF_IS_ELITE_ROOM)) {
            for (int i = 0; i < s.num_enemies; ++i) {
                if (s.enemies[i].alive) apply_power_ex(s, s.enemies[i].powers, PowerId::WEAK_POWER, 2, true);
            }
        }
        if (p.event_relic_mask & ERF_EMBER_TEA_ACTIVE) {
            apply_power_ex(s, p.powers, PowerId::STRENGTH_POWER, 2, true);
        }
        if (p.event_relic_mask & ERF_TEA_DISCOURTESY) {
            for (int k = 0; k < 2 && p.draw.count < MAX_PILE; ++k) {
                CardInstance dz{};
                dz.id = CardId::DAZED;
                dz.flags = CF_ETHEREAL;
                dz.sort_key = s.next_sort_key++;
                int pos = s.combat_rng.next_int(p.draw.count + 1);
                p.draw.push_back(dz);
                if (pos < p.draw.count - 1) std::swap(p.draw.cards[pos], p.draw.cards[p.draw.count - 1]);
            }
        }
    }

    int32_t eff_max_e = static_cast<int32_t>(s.player.max_energy) + s.player.powers.get(PowerId::PYRE_POWER) - s.player.powers.get(PowerId::WASTE_AWAY_POWER);
    int16_t ent_e = s.player.powers.get(PowerId::ENERGY_NEXT_TURN_POWER);
    if (ent_e > 0) {
        s.player.powers.set(PowerId::ENERGY_NEXT_TURN_POWER, 0);
        eff_max_e += ent_e;
    }
    int16_t rad_e = s.player.powers.get(PowerId::RADIANCE_POWER);
    if (rad_e > 0) {
        s.player.powers.set(PowerId::RADIANCE_POWER, static_cast<int16_t>(rad_e - 1));
        eff_max_e += 1;
    }
    if ((s.player.relic_mask | s.player.relic_mask2) != 0) {
        auto& p = s.player;
        if ((p.relic_mask & RF_ART_OF_WAR) && p.art_of_war_ready) {
            eff_max_e += 1;
            p.art_of_war_ready = 0;
        }
        if (p.relic_mask & RF_HAPPY_FLOWER) {
            p.happy_flower_ctr = static_cast<uint8_t>((p.happy_flower_ctr + 1) % 3);
            if (p.happy_flower_ctr == 0) eff_max_e += 1;
        }
        if (p.relic_mask2 & RF2_FAKE_HAPPY_FLOWER) {
            p.fake_happy_flower_ctr = static_cast<uint8_t>((p.fake_happy_flower_ctr + 1) % 5);
            if (p.fake_happy_flower_ctr == 0) eff_max_e += 1;
        }
        if ((p.relic_mask & RF_LANTERN) && p.turn_num == 1) eff_max_e += 1;
        if ((p.relic_mask & RF_VENERABLE_TEA_SET) && p.turn_num == 1 && (p.relic_flags & RRF_TEA_SET_RDY)) {
            eff_max_e += 2;
            p.relic_flags &= static_cast<uint16_t>(~RRF_TEA_SET_RDY);
        }
        if ((p.relic_mask2 & RF2_FAKE_TEA_SET) && p.turn_num == 1 && p.fake_tea_set_ready) {
            eff_max_e += 1;
            p.fake_tea_set_ready = 0;
        }
        if ((p.relic_mask2 & RF2_VERY_HOT_COCOA) && p.turn_num == 1) eff_max_e += 4;
        if ((p.relic_mask2 & RF2_BOOMING_CONCH) && p.turn_num == 1 && (p.relic_flags & RRF_IS_ELITE_ROOM)) eff_max_e += 1;
        if ((p.relic_mask & RF_CANDELABRA) && p.turn_num == 2) eff_max_e += 2;
        if ((p.relic_mask & RF_CHANDELIER) && p.turn_num == 3) eff_max_e += 3;
        if ((p.relic_mask2 & RF2_PAELS_FLESH) && p.turn_num >= 3) eff_max_e += 1;
        if (p.relic_mask2 & RF2_BREAD) {
            if (p.turn_num == 1) eff_max_e -= 2;
            else eff_max_e += 1;
        }
        if ((p.relic_mask2 & RF2_PUMPKIN_CANDLE) && (p.relic_flags & RRF_PUMPKIN_LIT)) eff_max_e += 1;
        if ((p.relic_mask2 & RF2_SEAL_OF_GOLD) && (p.relic_flags & RRF_SEAL_HAS_GOLD)) {
            eff_max_e += 1;
            if (p.seal_gold_charges > 0) {
                p.seal_gold_charges--;
                if (s.seal_gold_spent < 255) s.seal_gold_spent++;
                if (p.seal_gold_charges == 0) {
                    p.relic_flags &= static_cast<uint16_t>(~RRF_SEAL_HAS_GOLD);
                }
            }
        }
        if ((p.relic_mask2 & RF2_PAELS_TEARS) && (p.relic_flags & RRF_PAELS_TEARS_RDY)) {
            eff_max_e += 2;
            p.relic_flags &= static_cast<uint16_t>(~RRF_PAELS_TEARS_RDY);
        }
    }
    if ((s.player.relic_mask & RF_ICE_CREAM) && s.player.turn_num > 1) {
        s.player.energy = static_cast<int8_t>(std::min<int32_t>(99, static_cast<int32_t>(s.player.energy) + std::max<int32_t>(0, eff_max_e)));
    } else {
        s.player.energy = static_cast<int8_t>(std::max<int32_t>(0, std::min<int32_t>(99, eff_max_e)));
    }
    s.player.cards_played_turn = 0;
    s.player.manual_cards_played_turn = 0;
    s.player.attacks_played_turn = 0;
    s.player.skills_played_turn = 0;
    s.player.bound_played_turn = 0;
    s.player.bound_cards_remaining = static_cast<uint8_t>(std::max<int16_t>(0, s.player.powers.get(PowerId::CHAINS_OF_BINDING_POWER)));
    s.player.tender_lost_turn = 0;
    s.player.exhausted_this_turn = 0;
    s.player.lost_hp_this_turn = 0;
    s.player.block_cards_this_turn = 0;
    s.player.juggling_attacks = 0;
    s.player.kusarigama_ctr = 0;
    s.player.rainbow_mask_turn = 0;
    s.player.hp_lost_dmg_turn = 0;
    if (s.player.paels_legion_cd > 0) s.player.paels_legion_cd--;
    s.player.relic_flags &= static_cast<uint16_t>(~RRF_DEMON_TONGUE_USD);
    s.player.relic_flags2 &= static_cast<uint8_t>(~RRF2_MUSIC_BOX_USD);

    // Reset per-turn enemy trackers & roll next moves in exact Encounter.Slots turn_order (skip move roll on Extra Turn!)
    if (!is_extra_turn) {
        int ord_idx[MAX_ENEMIES];
        int ord_cnt = 0;
        for (int i = 0; i < s.num_enemies; ++i) {
            s.enemies[i].hit_this_turn = 0;
            s.enemies[i].hp_lost_this_turn = 0;
            s.enemies[i].flags2 &= static_cast<uint8_t>(~EF2_SPAWNED_THIS_TURN);
            if (s.enemies[i].alive || (s.enemies[i].flags & EF_REVIVING) || (s.enemies[i].flags2 & EF2_DEAD_SEGMENT)) {
                ord_idx[ord_cnt++] = i;
            }
        }
        std::stable_sort(ord_idx, ord_idx + ord_cnt, [&s](int a, int b) {
            return s.enemies[a].turn_order < s.enemies[b].turn_order;
        });
        for (int k = 0; k < ord_cnt; ++k) {
            int i = ord_idx[k];
            if (s.enemies[i].stunned) {
                s.enemies[i].intent_type = INTENT_UNKNOWN;
                s.enemies[i].intent_dmg = 0;
                s.enemies[i].intent_hits = 0;
            } else {
                enemy_roll_next_move(s, i, s.round_num == 1);
            }
        }
    } else {
        for (int i = 0; i < s.num_enemies; ++i) {
            s.enemies[i].hit_this_turn = 0;
            s.enemies[i].hp_lost_this_turn = 0;
            s.enemies[i].flags2 &= static_cast<uint8_t>(~EF2_SPAWNED_THIS_TURN);
        }
    }

    // BeforeHandDraw triggers: Bolas & ThrummingHatchet return to Hand if played last turn; HelloWorld adds Common card!
    auto pull_returning_cards = [&](auto& pile) {
        for (int i = pile.count - 1; i >= 0; --i) {
            CardId cid = pile.cards[i].id;
            if ((cid == CardId::BOLAS || cid == CardId::THRUMMING_HATCHET) && pile.cards[i].misc > 0) {
                pile.cards[i].misc = 0;
                if (s.player.hand.count < MAX_HAND) {
                    CardInstance rc = pile.remove_at(i);
                    s.player.hand.push_back(rc);
                }
            }
        }
    };
    pull_returning_cards(s.player.discard);
    pull_returning_cards(s.player.draw);
    for (int i = 0; i < s.player.hand.count; ++i) {
        if (s.player.hand.cards[i].id == CardId::BOLAS || s.player.hand.cards[i].id == CardId::THRUMMING_HATCHET)
            s.player.hand.cards[i].misc = 0;
    }
    for (int i = 0; i < s.player.exhaust.count; ++i) {
        if (s.player.exhaust.cards[i].id == CardId::BOLAS || s.player.exhaust.cards[i].id == CardId::THRUMMING_HATCHET)
            s.player.exhaust.cards[i].misc = 0;
    }
    int16_t hello = s.player.powers.get(PowerId::HELLO_WORLD_POWER);
    if (hello > 0) {
        CardId hw_picked[8] = {};
        int n_hw = 0;
        for (int k = 0; k < hello; ++k) {
            CardId gen_id = kIroncladCommonCards[s.combat_rng.next_int(kNumIroncladCommon)];
            for (int t = 0; t < 12; ++t) {
                bool dup = false;
                for (int j = 0; j < n_hw; ++j) if (hw_picked[j] == gen_id) { dup = true; break; }
                if (!dup) break;
                gen_id = kIroncladCommonCards[s.combat_rng.next_int(kNumIroncladCommon)];
            }
            if (n_hw < 8) hw_picked[n_hw++] = gen_id;
            CardInstance gen = make_generated_card(s, gen_id, /*free_this_turn=*/false);
            if (s.player.hand.count < MAX_HAND) s.player.hand.push_back(gen);
            else s.player.discard.push_back(gen);
        }
    }

    // Draw starting hand (5 + DrawCardsNextTurn + ClarityPower + Draw Relics - MindRotPower!)
    int16_t dcnt = s.player.powers.get(PowerId::DRAW_CARDS_NEXT_TURN_POWER);
    if (dcnt > 0) s.player.powers.set(PowerId::DRAW_CARDS_NEXT_TURN_POWER, 0);
    int16_t clar_d = s.player.powers.get(PowerId::CLARITY_POWER);
    if (clar_d > 0) {
        s.player.powers.set(PowerId::CLARITY_POWER, static_cast<int16_t>(clar_d - 1));
        dcnt = static_cast<int16_t>(dcnt + 1);
    }
    int draw_n = std::max<int>(0, 5 + static_cast<int>(dcnt) - static_cast<int>(s.player.powers.get(PowerId::MIND_ROT_POWER)));
    if ((s.player.relic_mask | s.player.relic_mask2) != 0) {
        auto& p = s.player;
        if ((p.relic_mask & RF_POCKETWATCH) && p.pocketwatch_ready) {
            draw_n += 3;
            p.pocketwatch_ready = 0;
        }
        if ((p.relic_mask & RF_BAG_OF_PREPARATION) && p.turn_num == 1) draw_n += 2;
        if ((p.relic_mask2 & RF2_BOOMING_CONCH) && p.turn_num == 1 && (p.relic_flags & RRF_IS_ELITE_ROOM)) draw_n += 2;
        if (p.relic_mask2 & RF2_SNECKO_EYE) draw_n += 2;
        if (p.relic_mask2 & RF2_PAELS_BLOOD) draw_n += 1;
        if (p.relic_mask2 & RF2_FIDDLE) draw_n += 2;
        if (p.relic_mask & RF_PENDULUM) {
            p.pendulum_ctr = static_cast<uint8_t>((p.pendulum_ctr + 1) % 3);
            if (p.pendulum_ctr == 0) draw_n += 1;
        }
        if ((p.relic_mask2 & RF2_BIG_MUSHROOM) && p.turn_num == 1) {
            draw_n = std::max<int>(0, draw_n - 2);
        }
        if (p.relic_mask2 & RF2_POLLINOUS_CORE) {
            p.pollinous_core_ctr = static_cast<uint8_t>((p.pollinous_core_ctr + 1) % 4);
            if (p.pollinous_core_ctr == 0) draw_n += 2;
        }
    }
    // GhostSeed (sts2.dll GhostSeed.CanAffect): Basic Strikes and Defends gain Ethereal for combat!
    if (s.player.turn_num == 1 && (s.player.relic_mask2 & RF2_GHOST_SEED)) {
        auto apply_ghost_seed = [](auto& pile) {
            for (int i = 0; i < pile.count; ++i) {
                if (pile.cards[i].id == CardId::STRIKE_IRONCLAD || pile.cards[i].id == CardId::DEFEND_IRONCLAD) {
                    pile.cards[i].flags |= CF_ETHEREAL;
                }
            }
        };
        apply_ghost_seed(s.player.draw);
        apply_ghost_seed(s.player.hand);
        apply_ghost_seed(s.player.discard);
    }

    // PetrifiedToad (Turn 1): procure a Potion-Shaped Rock if potions_enabled, no Sozu, and empty slot available!
    if (s.player.turn_num == 1 && (s.player.relic_mask2 & RF2_PETRIFIED_TOAD) &&
        !(s.player.relic_mask2 & RF2_SOZU) && s.potions_enabled) {
        const uint8_t lim = std::min<uint8_t>(s.player.potion_slots, MAX_POTIONS);
        for (uint8_t sl = 0; sl < lim; ++sl) {
            if (s.player.potions[sl] == PotionId::NONE) {
                s.player.potions[sl] = PotionId::POTION_SHAPED_ROCK;
                s.player.potion_costs[sl] = 0.0f; // Procured in combat -> zero opportunity cost!
                sync_potions_held_and_belt_buckle(s, true);
                break;
            }
        }
    }

    // Imbued (Turn 1 before hand draw): sort Imbued cards to bottom of draw pile (CombatManager.cs!)
    // Also check Turn 1 Innate count (draws max(draw_n, innate_count)!) and RadiantPearl (BeforeHandDraw)!
    if (s.player.turn_num == 1) {
        if ((s.player.relic_mask2 & RF2_RADIANT_PEARL) && s.player.hand.count < MAX_HAND) {
            CardInstance lum{};
            lum.id = CardId::LUMINESCE;
            lum.sort_key = s.next_sort_key++;
            lum.cost_override = -1;
            lum.flags = CF_EXHAUST | CF_RETAIN;
            s.player.hand.push_back(lum);
        }
        bool any_imbued_draw = false;
        int innate_cnt = 0;
        for (int i = 0; i < s.player.draw.count; ++i) {
            const CardInstance& dc = s.player.draw.cards[i];
            if (dc.enchant_id == static_cast<uint8_t>(EnchantId::IMBUED)) any_imbued_draw = true;
            const CardMeta dcm = get_card_meta(dc.id);
            if ((dc.flags & CF_INNATE) || (dcm.meta_flags & CMF_INNATE) ||
                ((dc.flags & CF_UPGRADED) && (dcm.meta_flags & CMF_UPG_INNATE))) {
                innate_cnt++;
            }
        }
        if (innate_cnt > draw_n) draw_n = std::min<int>(MAX_HAND, innate_cnt);
        if (any_imbued_draw) {
            std::stable_partition(s.player.draw.cards, s.player.draw.cards + s.player.draw.count,
                [](const CardInstance& c) { return c.enchant_id != static_cast<uint8_t>(EnchantId::IMBUED); });
        }
    }

    draw_cards(s, draw_n, /*from_hand_draw=*/true, 0);
    if (check_combat_end(s)) return;

    // AfterHandDraw / AfterPlayerTurnStart relics
    if (((s.player.relic_mask | s.player.relic_mask2) != 0 || s.player.event_relic_mask != 0) && !s.done) {
        auto& p = s.player;
        // Bellows / BoneTea (Turn 1): first hand drawn is Upgraded!
        if (((p.relic_mask2 & RF2_BELLOWS) || (p.event_relic_mask & ERF_BONE_TEA_ACTIVE)) && p.turn_num == 1) {
            for (int i = 0; i < p.hand.count; ++i) {
                upgrade_card_in_place(p.hand.cards[i]);
            }
        }
        // MrStruggles (sts2.dll): AfterPlayerTurnStart deals turn_num unpowered damage to ALL enemies!
        if (p.event_relic_mask & ERF_MR_STRUGGLES) {
            int32_t sdmg = static_cast<int32_t>(p.turn_num);
            deal_aoe_non_attack_damage(s, sdmg);
            if (check_combat_end(s)) return;
        }
        // VexingPuzzlebox (Turn 1): add a random generatable Ironclad card to Hand, free to play this turn!
        if ((p.relic_mask2 & RF2_VEXING_PUZZLEBOX) && p.turn_num == 1 && p.hand.count < MAX_HAND) {
            CardId gen_id = get_ironclad_generatable_card(s.combat_rng.next_int(kNumIroncladGeneratable));
            p.hand.push_back(make_generated_card(s, gen_id, /*free_this_turn=*/true));
        }
        // ChoicesParadox (Turn 1): add a Retain generatable Ironclad card to Hand!
        if ((p.relic_mask2 & RF2_CHOICES_PARADOX) && p.turn_num == 1 && p.hand.count < MAX_HAND) {
            CardId gen_id = get_ironclad_generatable_card(s.combat_rng.next_int(kNumIroncladGeneratable));
            CardInstance gen = make_generated_card(s, gen_id, /*free_this_turn=*/false);
            gen.flags |= CF_RETAIN;
            p.hand.push_back(gen);
        }
        // Toolbox (sts2.dll BeforeHandDraw -> runs before GamblingChip; if Bellows also owned, upgrade chosen card;
        // if GamblingChip also owned, chain CHOICE_GAMBLERS_BREW immediately after Toolbox resolves!)
        if ((p.relic_mask2 & RF2_TOOLBOX) && p.turn_num == 1 && s.choice.mode == CHOICE_NONE) {
            s.choice = ChoiceState{};
            s.choice.mode = CHOICE_DISCOVER_CARD;
            s.choice.pending_draw = 1; // 1 = normal cost (Toolbox), 0 = free this turn (Potions/Discovery/Abundance)
            s.choice.pending_exhaust = (p.relic_mask2 & RF2_BELLOWS) ? 1 : 0; // bit0 = upgrade chosen card
            s.choice.pending_str = (p.relic_mask2 & RF2_GAMBLING_CHIP) ? 1 : 0;
            pick_3_distinct_discover_cards(s, kColorlessGeneratableCards, kNumColorlessGeneratable, s.choice.discover_ids);
            s.choice.num_candidates = 3;
            for (uint8_t k = 0; k < 3; ++k) s.choice.candidates[k] = k;
        }
        // GamblingChip (Turn 1 AfterPlayerTurnStart): discard any number of cards and draw that many
        if ((p.relic_mask2 & RF2_GAMBLING_CHIP) && p.turn_num == 1 && s.choice.mode == CHOICE_NONE && p.hand.count > 0) {
            s.choice = ChoiceState{};
            s.choice.mode = CHOICE_GAMBLERS_BREW;
            s.choice.pending_draw = 0;
            const uint8_t lim = std::min<uint8_t>(p.hand.count, MAX_HAND);
            for (uint8_t k = 0; k < lim; ++k) s.choice.candidates[k] = k;
            s.choice.candidates[lim] = 0xFF;
            s.choice.num_candidates = static_cast<uint8_t>(lim + 1);
        }
        // ToastyMittens (every turn after draw): player chooses 1 card from Hand to exhaust (CHOICE_EXHAUST_HAND) & ALWAYS gains +1 STR!
        if ((p.relic_mask2 & RF2_TOASTY_MITTENS) && !s.done) {
            if (p.hand.count > 0 && s.choice.mode == CHOICE_NONE) {
                s.choice = ChoiceState{};
                s.choice.mode = CHOICE_EXHAUST_HAND;
                s.choice.pending_draw = 0;
                s.choice.pending_str = 1;
                s.choice.pending_card = CardInstance{}; // NONE -> relic-sourced exhaust, no card destination!
                s.choice.num_candidates = static_cast<uint8_t>(std::min<int>(MAX_HAND, p.hand.count));
                for (uint8_t k = 0; k < s.choice.num_candidates; ++k) s.choice.candidates[k] = k;
            } else {
                if (p.hand.count > 0) {
                    int pick = s.combat_rng.next_int(p.hand.count);
                    CardInstance ex = p.hand.remove_at(pick);
                    exhaust_card(s, ex, false, 0);
                }
                if (!s.done) apply_power_ex(s, p.powers, PowerId::STRENGTH_POWER, 1, true);
            }
        }
        if (p.relic_mask2 & RF2_CROSSBOW) {
            // Crossbow.cs:24-35: generatable Ironclad Attack (kIroncladAttackCards excludes Feed/NotYet), via make_generated_card + Discard overflow!
            CardId gen_id = kIroncladAttackCards[s.combat_rng.next_int(kNumIroncladAttacks)];
            CardInstance gen = make_generated_card(s, gen_id, /*free_this_turn=*/true);
            if (p.hand.count < MAX_HAND) p.hand.push_back(gen);
            else p.discard.push_back(gen);
        }
        if (p.relic_mask & RF_MERCURY_HOURGLASS) {
            deal_aoe_non_attack_damage(s, 3);
            if (check_combat_end(s)) return;
        }
        if (p.relic_mask & RF_BRIMSTONE) {
            apply_power_ex(s, p.powers, PowerId::STRENGTH_POWER, 2, true);
            for (int i = 0; i < s.num_enemies; ++i) {
                if (s.enemies[i].alive) apply_power(s.enemies[i].powers, PowerId::STRENGTH_POWER, 1);
            }
        }
        if ((p.relic_mask & RF_SPARKLING_ROUGE) && p.turn_num == 3) {
            apply_power_ex(s, p.powers, PowerId::STRENGTH_POWER, 1, true);
            apply_power_ex(s, p.powers, PowerId::DEXTERITY_POWER, 1, true);
        }
    }

    // RampartPower (LivingShield): AfterSideTurnStart(Player) — runs AFTER MercuryHourglass/MrStruggles and skips Extra Turns!
    if (!is_extra_turn && !s.done) {
        for (int i = 0; i < s.num_enemies; ++i) {
            if (!s.enemies[i].alive) continue;
            int16_t ramp = s.enemies[i].powers.get(PowerId::RAMPART_POWER);
            if (ramp > 0) {
                for (int j = 0; j < s.num_enemies; ++j) {
                    if (s.enemies[j].alive && s.enemies[j].id == MonsterId::TURRET_OPERATOR) {
                        s.enemies[j].block = static_cast<int16_t>(std::min<int32_t>(999, s.enemies[j].block + ramp));
                    }
                }
            }
        }
    }

    // AfterSideTurnStart / AfterPlayerTurnStart triggers
    int16_t demon = s.player.powers.get(PowerId::DEMON_FORM_POWER);
    if (demon > 0) {
        apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, demon, true);
    }

    int16_t prep = s.player.powers.get(PowerId::PREP_TIME_POWER);
    if (prep > 0) {
        apply_power_ex(s, s.player.powers, PowerId::VIGOR_POWER, prep, true);
    }

    int16_t wraith = s.player.powers.get(PowerId::WRAITH_FORM_POWER);
    if (wraith > 0) {
        apply_power_ex(s, s.player.powers, PowerId::DEXTERITY_POWER, static_cast<int16_t>(-wraith), true);
    }

    int16_t plating = s.player.powers.get(PowerId::PLATING_POWER);
    if (plating > 0 && s.player.turn_num > 1) {
        s.player.powers.set(PowerId::PLATING_POWER, static_cast<int16_t>(plating - 1));
    }

    int16_t crimson = s.player.powers.get(PowerId::CRIMSON_MANTLE_POWER);
    if (crimson > 0) {
        if (s.player.crimson_self_dmg > 0) {
            deal_damage_to_player(s, s.player.crimson_self_dmg, /*unblockable=*/true, /*is_powered_attack=*/false);
            if (check_combat_end(s)) return;
        }
        gain_player_block(s, crimson, false);
        if (check_combat_end(s)) return;
    }

    int16_t inferno = s.player.powers.get(PowerId::INFERNO_POWER);
    if (inferno > 0 && s.player.inferno_self_dmg > 0) {
        deal_damage_to_player(s, s.player.inferno_self_dmg, /*unblockable=*/true, /*is_powered_attack=*/false);
        if (check_combat_end(s)) return;
    }

    // RollingBoulderPower: deal current damage to all enemies, then increment by +5 per stack
    for (int pk = 0; pk < s.player.powers.count; ++pk) {
        if (s.player.powers.slots[pk].id == PowerId::ROLLING_BOULDER_POWER && s.player.powers.slots[pk].amount > 0) {
            int16_t rb_dmg = s.player.powers.slots[pk].amount;
            int16_t rb_inc = s.player.powers.slots[pk]._pad > 0 ? static_cast<int16_t>(s.player.powers.slots[pk]._pad) : 5;
            s.player.powers.slots[pk].amount = static_cast<int16_t>(std::min<int32_t>(9999, rb_dmg + rb_inc));
            deal_aoe_non_attack_damage(s, rb_dmg);
            if (check_combat_end(s)) return;
            break;
        }
    }

    // GodByrdPower: deal 30/40 unpowered damage to all enemies at start of next turn and remove
    int16_t gbyrd = s.player.powers.get(PowerId::GOD_BYRD_POWER);
    if (gbyrd > 0) {
        s.player.powers.set(PowerId::GOD_BYRD_POWER, 0);
        deal_aoe_non_attack_damage(s, gbyrd);
        if (check_combat_end(s)) return;
    }

    // EntropyPower: transform up to `entropy` random cards in Hand into random generatable Ironclad cards
    int16_t ent = s.player.powers.get(PowerId::ENTROPY_POWER);
    if (ent > 0 && s.player.hand.count > 0) {
        int n_tr = std::min<int>(ent, s.player.hand.count);
        for (int k = 0; k < n_tr; ++k) {
            int hi = s.card_select_rng.next_int(s.player.hand.count);
            CardId tid = get_ironclad_generatable_card(s.combat_rng.next_int(kNumIroncladGeneratable));
            s.player.hand.cards[hi] = make_generated_card(s, tid, /*free_this_turn=*/false);
        }
    }

    // MayhemPower: auto-play top `mayhem` card(s) of Draw pile
    int16_t mayhem = s.player.powers.get(PowerId::MAYHEM_POWER);
    for (int k = 0; k < mayhem && !s.done; ++k) {
        if (s.player.draw.count == 0 && s.player.discard.count > 0) shuffle_discard_into_draw(s);
        if (s.player.draw.count == 0) break;
        CardInstance top = s.player.draw.pop_front();
        const CardMeta tm = get_card_meta(top.id);
        const TargetType tt = get_effective_card_target(top, tm);
        int rt = (tt == TT_ANY_ENEMY) ? pick_random_alive_enemy(s) : 0;
        if (rt >= 0) {
            execute_card_play(s, top, rt, /*is_auto_play=*/true, /*force_exhaust=*/false, calc_auto_play_x(s, top), 1);
            if (check_combat_end(s)) return;
        } else {
            s.player.discard.push_back(top);
        }
    }

    // HistoryCourse (AfterAutoPrePlayPhaseEntered, Turn >= 2): auto-play dupe of last Attack played prev turn!
    if ((s.player.relic_mask2 & RF2_HISTORY_COURSE) && s.player.turn_num >= 2 && hc_prev_atk != 0 && !s.done) {
        CardId hc_id = static_cast<CardId>(hc_prev_atk & 0x7FFFu);
        bool hc_upg = (hc_prev_atk & 0x8000u) != 0;
        CardInstance dup = make_generated_card(s, hc_id, /*free_this_turn=*/false);
        if (hc_upg) upgrade_card_in_place(dup);
        const CardMeta hm = get_card_meta(dup.id);
        const TargetType ht = get_effective_card_target(dup, hm);
        int rt = (ht == TT_ANY_ENEMY) ? pick_random_alive_enemy(s) : 0;
        if (rt >= 0) {
            execute_card_play(s, dup, rt, /*is_auto_play=*/true, /*force_exhaust=*/false, calc_auto_play_x(s, dup), 1, -1, /*is_dupe=*/true);
            if (check_combat_end(s)) return;
        }
    }

    // Imbued (AfterAutoPrePlayPhaseEntered, Turn 1): auto-play all Imbued cards owned by player for free!
    if (s.player.turn_num == 1 && !s.done) {
        CardInstance imbued_cards[16];
        int imbued_cnt = 0;
        auto pull_imbued = [&](auto& pile) {
            for (int i = 0; i < pile.count && imbued_cnt < 16; ) {
                if (pile.cards[i].enchant_id == static_cast<uint8_t>(EnchantId::IMBUED)) {
                    imbued_cards[imbued_cnt++] = pile.remove_at(i);
                } else {
                    ++i;
                }
            }
        };
        pull_imbued(s.player.draw);
        pull_imbued(s.player.hand);
        pull_imbued(s.player.discard);
        for (int k = 0; k < imbued_cnt && !s.done && s.player.hp > 0; ++k) {
            const CardMeta im = get_card_meta(imbued_cards[k].id);
            const TargetType itgt = get_effective_card_target(imbued_cards[k], im);
            int rt = (itgt == TT_ANY_ENEMY) ? pick_random_alive_enemy(s) : 0;
            if (rt >= 0) {
                execute_card_play(s, imbued_cards[k], rt, /*is_auto_play=*/true, /*force_exhaust=*/false, calc_auto_play_x(s, imbued_cards[k]), 1, -1);
                if (check_combat_end(s)) return;
            } else {
                s.player.discard.push_back(imbued_cards[k]);
            }
        }
    }

    // WhisperingEarring: Turn 1 auto-plays up to 13 playable cards
    if ((s.player.relic_mask2 & RF2_WHISPERING_EARRING) && s.player.turn_num == 1 && !s.done) {
        for (int we = 0; we < 13 && !s.done && s.choice.mode == CHOICE_NONE; ++we) {
            int pick_hi = -1;
            int pick_ti = 0;
            for (int hi = 0; hi < s.player.hand.count; ++hi) {
                const CardInstance& hc = s.player.hand.cards[hi];
                CardMeta hm = get_card_meta(hc.id);
                hm.type = get_effective_card_type(hc, hm);
                hm.target = get_effective_card_target(hc, hm);
                int ti = (hm.target == TT_ANY_ENEMY) ? pick_random_alive_enemy(s) : 0;
                if (ti >= 0 && can_play_card(s, hi, ti)) {
                    pick_hi = hi;
                    pick_ti = ti;
                    break;
                }
            }
            if (pick_hi < 0) break;
            CardInstance pc = s.player.hand.remove_at(pick_hi);
            CardMeta pm = get_card_meta(pc.id);
            pm.type = get_effective_card_type(pc, pm);
            bool is_xc = (pm.meta_flags & CMF_XCOST) != 0;
            int8_t cost = get_card_cost_in_combat(s, pc);
            int x_val = is_xc ? (s.player.energy + ((s.player.relic_mask & RF_CHEMICAL_X) ? 2 : 0)) : 0;
            s.player.energy = static_cast<int8_t>(s.player.energy - cost);
            execute_card_play(s, pc, pick_ti, /*is_auto_play=*/true, /*force_exhaust=*/false, x_val, 1, cost);
            if (check_combat_end(s)) return;
        }
    }
}

inline void end_player_turn(CombatState& s) noexcept {
    if (s.done) return;

    // 1. AutoPostPlay phase: HowlFromBeyond in Exhaust + StampedePower
    // Exact sts2.dll HowlFromBeyond.AfterAutoPostPlayPhaseEntered: removes card from Exhaust and AutoPlays it (lands in Discard!)
    int howl_count_init = 0;
    for (int i = 0; i < s.player.exhaust.count; ++i) {
        if (s.player.exhaust.cards[i].id == CardId::HOWL_FROM_BEYOND) howl_count_init++;
    }
    for (int k = 0; k < howl_count_init && !s.done; ++k) {
        int hidx = -1;
        for (int i = 0; i < s.player.exhaust.count; ++i) {
            if (s.player.exhaust.cards[i].id == CardId::HOWL_FROM_BEYOND) { hidx = i; break; }
        }
        if (hidx < 0) break;
        CardInstance hc = s.player.exhaust.remove_at(hidx);
        execute_card_play(s, hc, 0, /*is_auto_play=*/true, /*force_exhaust=*/false, 0, 1);
        if (check_combat_end(s)) return;
    }

    int16_t stampede = s.player.powers.get(PowerId::STAMPEDE_POWER);
    for (int k = 0; k < stampede && !s.done; ++k) {
        int atk_h[MAX_HAND];
        int atk_c = 0;
        for (int i = 0; i < s.player.hand.count; ++i) {
            const CardInstance& hc = s.player.hand.cards[i];
            if (get_effective_card_type(hc, get_card_meta(hc.id)) == CT_ATTACK) {
                atk_h[atk_c++] = i;
            }
        }
        if (atk_c == 0) break;
        int chosen = atk_h[s.card_select_rng.next_int(atk_c)];
        CardInstance ac = s.player.hand.remove_at(chosen);
        const TargetType atgt = get_effective_card_target(ac, get_card_meta(ac.id));
        int tgt = (atgt == TT_ANY_ENEMY) ? pick_random_alive_enemy(s) : 0;
        if (tgt >= 0) {
            execute_card_play(s, ac, tgt, /*is_auto_play=*/true, /*force_exhaust=*/false, calc_auto_play_x(s, ac), 1);
            if (check_combat_end(s)) return;
        } else {
            s.player.discard.push_back(ac);
        }
    }

    // Exact sts2.dll PaelsEye (BeforeSideTurnEndEarly): first turn per combat ending with 0 cards played ->
    // exhaust snapshotted initial hand (so DarkEmbrace/JossPaper draws don't self-mill!) and take an immediate Extra Turn!
    bool paels_eye_extra_turn = false;
    if ((s.player.relic_mask2 & RF2_PAELS_EYE) &&
        !(s.player.relic_flags2 & RRF2_PAELS_EYE_USD) &&
        s.player.manual_cards_played_turn == 0 &&
        !(s.player.turn_num == 1 && (s.player.relic_mask2 & RF2_WHISPERING_EARRING))) {
        paels_eye_extra_turn = true;
        s.player.relic_flags2 |= RRF2_PAELS_EYE_USD;
        CardInstance pe_snap[MAX_HAND];
        int pe_n = std::min<int>(s.player.hand.count, MAX_HAND);
        for (int i = 0; i < pe_n; ++i) pe_snap[i] = s.player.hand.cards[i];
        s.player.hand.clear();
        for (int i = 0; i < pe_n && !s.done; ++i) {
            exhaust_card(s, pe_snap[i], false, 0);
        }
        if (check_combat_end(s)) return;
    }

    // 2. BeforeSideTurnEndVeryEarly (Orichalcum / FakeOrichalcum check BEFORE Plating!) + BeforeSideTurnEndEarly (Plating, Regen & TheBomb)
    const bool orichalcum_trigger = (s.player.relic_mask & RF_ORICHALCUM) && (s.player.block == 0);
    const bool fake_orichalcum_trigger = (s.player.event_relic_mask & ERF_FAKE_ORICHALCUM) && (s.player.block == 0);
    int16_t regen = s.player.powers.get(PowerId::REGEN_POWER);
    if (regen > 0 && s.player.hp > 0) {
        heal_player(s, regen);
        s.player.powers.set(PowerId::REGEN_POWER, static_cast<int16_t>(regen - 1));
    }
    int16_t plating = s.player.powers.get(PowerId::PLATING_POWER);
    if (plating > 0) {
        gain_player_block(s, plating, false);
        if (check_combat_end(s)) return;
    }
    if (orichalcum_trigger && !s.done) {
        gain_player_block(s, 6, false);
        if (check_combat_end(s)) return;
    }
    if (fake_orichalcum_trigger && !s.done) {
        gain_player_block(s, 3, false);
        if (check_combat_end(s)) return;
    }
    if ((s.player.relic_mask & RF_CLOAK_CLASP) && s.player.hand.count > 0 && !s.done) {
        gain_player_block(s, s.player.hand.count, false);
        if (check_combat_end(s)) return;
    }
    // ObsidianVice (sts2.dll): BeforeSideTurnEnd deals hand.count unpowered dmg to random enemy!
    if ((s.player.event_relic_mask & ERF_OBSIDIAN_VICE) && s.player.hand.count > 0 && !s.done) {
        int rt = pick_random_alive_enemy(s);
        if (rt >= 0) {
            deal_damage_to_enemy_ex(s, rt, s.player.hand.count, /*is_attack=*/false);
            if (check_combat_end(s)) return;
        }
    }
    if ((s.player.relic_mask & RF_RIPPLE_BASIN) && s.player.attacks_played_turn == 0 && !s.done) {
        gain_player_block(s, 4, false);
        if (check_combat_end(s)) return;
    }
    if ((s.player.relic_mask2 & RF2_SCREAMING_FLAGON) && s.player.hand.count == 0 && !s.done) {
        deal_aoe_non_attack_damage(s, 20);
        if (check_combat_end(s)) return;
    }
    if ((s.player.relic_mask & RF_STONE_CALENDAR) && s.player.turn_num == 7 && !s.done) {
        deal_aoe_non_attack_damage(s, 52);
        if (check_combat_end(s)) return;
    }
    for (int pk = 0; pk < s.player.powers.count; ++pk) {
        if (s.player.powers.slots[pk].id == PowerId::THE_BOMB_POWER) {
            uint8_t rem = s.player.powers.slots[pk].skip_next_tick;
            if (rem > 1) {
                s.player.powers.slots[pk].skip_next_tick = static_cast<uint8_t>(rem - 1);
            } else {
                int16_t bomb_dmg = s.player.powers.slots[pk].amount;
                s.player.powers.set(PowerId::THE_BOMB_POWER, 0);
                if (bomb_dmg > 0) {
                    deal_aoe_non_attack_damage(s, bomb_dmg);
                    if (check_combat_end(s)) return;
                }
            }
            break;
        }
    }

    // 3. End-of-turn Status & Curse effects (Burn, Wither, Infection, Toxic, Beckon, Decay, Doubt, Regret, Shame) & discard hand
    // Two-pass design so mid-loop draws (e.g. CentennialPuzzle triggered by Burn/Decay) never corrupt hand compaction!
    const bool retain_all_hand = (s.player.powers.get(PowerId::RETAIN_HAND_POWER) > 0) ||
                                 ((s.player.relic_mask & RF_RUNIC_PYRAMID) != 0);
    const int hand_sz_eot = std::min<int>(s.player.hand.count, MAX_HAND);
    CardInstance eot_snap[MAX_HAND];
    for (int i = 0; i < hand_sz_eot; ++i) {
        eot_snap[i] = s.player.hand.cards[i];
    }
    // Pass 1: resolve EOT Status/Curse triggers strictly over initial EOT hand snapshot
    for (int i = 0; i < hand_sz_eot; ++i) {
        const CardInstance& c = eot_snap[i];
        if (s.player.hp > 0) {
            if (c.id == CardId::BURN) {
                deal_damage_to_player(s, (c.flags & CF_UPGRADED) ? 4 : 2, false, false);
                if (check_combat_end(s)) return;
            } else if (c.id == CardId::WITHER) {
                deal_damage_to_player(s, 3 * (1 + static_cast<int32_t>(s.player.aeonglass_intensity)), false, false);
                if (check_combat_end(s)) return;
            } else if (c.id == CardId::INFECTION) {
                deal_damage_to_player(s, 3, false, false);
                if (check_combat_end(s)) return;
            } else if (c.id == CardId::TOXIC) {
                deal_damage_to_player(s, 5, false, false);
                if (check_combat_end(s)) return;
            } else if (c.id == CardId::BECKON) {
                deal_damage_to_player(s, 6, /*unblockable=*/true, false);
                if (check_combat_end(s)) return;
            } else if (c.id == CardId::BAD_LUCK) {
                deal_damage_to_player(s, 13, /*unblockable=*/true, false);
                if (check_combat_end(s)) return;
            } else if (c.id == CardId::DECAY) {
                deal_damage_to_player(s, 2, false, false);
                if (check_combat_end(s)) return;
            } else if (c.id == CardId::DOUBT) {
                // Exact sts2.dll Doubt.cs: SkipNextDurationTick=true iff not already Weak!
                bool already_weak = s.player.powers.get(PowerId::WEAK_POWER) > 0;
                apply_power(s.player.powers, PowerId::WEAK_POWER, 1, !already_weak);
            } else if (c.id == CardId::REGRET) {
                deal_damage_to_player(s, hand_sz_eot, /*unblockable=*/true, false);
                if (check_combat_end(s)) return;
            } else if (c.id == CardId::SHAME) {
                // Exact sts2.dll Shame.cs: SkipNextDurationTick=true iff not already Frail!
                bool already_frail = s.player.powers.get(PowerId::FRAIL_POWER) > 0;
                apply_power(s.player.powers, PowerId::FRAIL_POWER, 1, !already_frail);
            } else if (c.id == CardId::DEBT) {
                s.debt_gold_lost = static_cast<uint16_t>(std::min<int32_t>(30000, static_cast<int32_t>(s.debt_gold_lost) + 10));
            }
        }
    }
    // Pass 2: snapshot current hand (including any Pass 1 CentennialPuzzle draws), clear hand, and cleanly retain/exhaust/discard!
    const int flush_cnt = std::min<int>(s.player.hand.count, MAX_HAND);
    CardInstance flush_snap[MAX_HAND];
    for (int i = 0; i < flush_cnt; ++i) {
        flush_snap[i] = s.player.hand.cards[i];
    }
    s.player.hand.clear();
    int ethereal_exhausted = 0;
    for (int i = 0; i < flush_cnt; ++i) {
        CardInstance c = flush_snap[i];
        c.flags &= static_cast<uint8_t>(~(CF_BOUND | CF_FREE_TURN));
        c.afflictions &= static_cast<uint8_t>(~(AFF_BOUND | AFF_RINGING | AFF_SMOG | AFF_ENTANGLED));
        c.cost_delta_turn = 0;
        const CardMeta hm = get_card_meta(c.id);
        // SlumberingEssence (BeforeFlush): if still in hand at EOT, reduce cost by 1 until played!
        if (i < hand_sz_eot && c.enchant_id == static_cast<uint8_t>(EnchantId::SLUMBERING_ESSENCE) && !(hm.meta_flags & CMF_XCOST)) {
            c.cost_delta_until_played = static_cast<int8_t>(std::max<int>(-10, static_cast<int>(c.cost_delta_until_played) - 1));
        }
        const bool is_upg = (c.flags & CF_UPGRADED) != 0;
        const bool card_retain = (c.flags & CF_RETAIN) != 0 ||
                                 (hm.meta_flags & CMF_RETAIN) != 0 ||
                                 (is_upg && (hm.meta_flags & CMF_UPG_RETAIN) != 0) ||
                                 (c.enchant_id == static_cast<uint8_t>(EnchantId::STEADY)) ||
                                 (c.enchant_id == static_cast<uint8_t>(EnchantId::ROYALLY_APPROVED));
        const bool upg_no_eth = is_upg && ((hm.meta_flags & CMF_UPG_NO_ETHEREAL) != 0);
        const bool card_ethereal = !upg_no_eth && (((c.flags & CF_ETHEREAL) != 0) || ((hm.meta_flags & CMF_ETHEREAL) != 0));
        // CombatEngine.cs:308-346: Ethereal / Hexed exhausts BEFORE Retain!
        if (card_ethereal || (c.afflictions & AFF_HEXED)) {
            ethereal_exhausted++;
            exhaust_card(s, c, /*caused_by_ethereal=*/true, 0);
            if (check_combat_end(s)) return;
        } else if (card_retain) {
            s.player.hand.push_back(c);
        } else if (retain_all_hand) {
            s.player.hand.push_back(c);
        } else {
            s.player.discard.push_back(c);
        }
    }

    // Exact sts2.dll ChainsOfBindingPower.BeforeSideTurnEnd: clear Bound across ALL piles at end of player turn!
    {
        auto clear_bound_pile = [](auto& pile) {
            for (int i = 0; i < pile.count; ++i) {
                pile.cards[i].flags &= static_cast<uint8_t>(~CF_BOUND);
                pile.cards[i].afflictions &= static_cast<uint8_t>(~AFF_BOUND);
            }
        };
        clear_bound_pile(s.player.hand);
        clear_bound_pile(s.player.draw);
        clear_bound_pile(s.player.discard);
        clear_bound_pile(s.player.exhaust);
    }

    // DarkEmbracePower (sts2.dll AfterSideTurnEnd): resolve deferred ethereal exhaust draws after hand discard!
    {
        int16_t de_eot = s.player.powers.get(PowerId::DARK_EMBRACE_POWER);
        if (de_eot > 0 && ethereal_exhausted > 0 && !s.done) {
            draw_cards(s, static_cast<int>(de_eot) * ethereal_exhausted, false, 0);
            if (check_combat_end(s)) return;
        }
    }

    // JossPaper (sts2.dll AfterSideTurnEnd): resolve deferred ethereal exhaust draws after hand discard!
    if ((s.player.relic_mask2 & RF2_JOSS_PAPER) && s.player.joss_paper_ctr >= 5 && !s.done) {
        int n_draw = s.player.joss_paper_ctr / 5;
        s.player.joss_paper_ctr = static_cast<uint8_t>(s.player.joss_paper_ctr % 5);
        draw_cards(s, n_draw, false, 0);
        if (check_combat_end(s)) return;
    }

    // 3b. End-of-player-turn debuff damages (Knowledge Demon Disintegration, Constrict)
    int16_t disint = s.player.powers.get(PowerId::DISINTEGRATION_POWER);
    if (disint > 0 && !s.done) {
        deal_damage_to_player(s, disint, false, false);
        if (check_combat_end(s)) return;
    }
    int16_t constr = s.player.powers.get(PowerId::CONSTRICT_POWER);
    if (constr > 0 && !s.done) {
        deal_damage_to_player(s, constr, false, false);
        if (check_combat_end(s)) return;
    }
    // Exact sts2.dll ParryingShield.AfterSideTurnEnd: triggers AFTER EOT Status/Curse/Debuff damage!
    if ((s.player.relic_mask & RF_PARRYING_SHIELD) && s.player.block >= 10 && !s.done) {
        int rt = pick_random_alive_enemy(s);
        if (rt >= 0) {
            deal_damage_to_enemy_ex(s, rt, 6, /*is_attack=*/false);
            if (check_combat_end(s)) return;
        }
    }
    // Restore TenderPower temporary -STR/-DEX lost this turn
    if (s.player.tender_lost_turn > 0) {
        s.player.powers.add(PowerId::STRENGTH_POWER, s.player.tender_lost_turn);
        s.player.powers.add(PowerId::DEXTERITY_POWER, s.player.tender_lost_turn);
        s.player.tender_lost_turn = 0;
    }
    // Exact player end-of-turn power cleanups:
    // - TangledPower removes completely (TangledPower.cs:3293)
    // - RingingPower removes completely (RingingPower.cs:2079)
    // - SmoggyPower is permanent (StackType.Single, SmoggyPower.cs:2731 -> DO NOT tick down!)
    // - ShrinkPower(-1) persists until ShrinkerBeetle dies (only positive temporary Shrink ticks down!)
    s.player.powers.set(PowerId::TANGLED_POWER, 0);
    if (s.player.powers.get(PowerId::RINGING_POWER) > 0) {
        s.player.powers.set(PowerId::RINGING_POWER, 0);
        clear_affliction_all_piles(s, AFF_RINGING);
    }
    if (s.player.powers.get(PowerId::SHRINK_POWER) > 0) {
        s.player.powers.tick_down_duration(PowerId::SHRINK_POWER);
    }
    if (s.player.powers.get(PowerId::DEBILITATE_POWER) > 0) {
        s.player.powers.tick_down_duration(PowerId::DEBILITATE_POWER);
    }

    // 4. End of Player turn temporary powers
    s.player.powers.set(PowerId::NO_DRAW_POWER, 0);
    s.player.powers.set(PowerId::RAGE_POWER, 0);
    s.player.powers.set(PowerId::ONE_TWO_PUNCH_POWER, 0);
    s.player.powers.set(PowerId::DUPLICATION_POWER, 0);
    s.player.powers.set(PowerId::REBOUND_POWER, 0);
    int16_t p_ritual = s.player.powers.get(PowerId::RITUAL_POWER);
    if (p_ritual > 0) {
        apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, p_ritual, true);
    }
    int16_t ret_h = s.player.powers.get(PowerId::RETAIN_HAND_POWER);
    if (ret_h > 0) s.player.powers.set(PowerId::RETAIN_HAND_POWER, static_cast<int16_t>(ret_h - 1));
    for (int pk = 0; pk < s.player.powers.count; ++pk) {
        if (s.player.powers.slots[pk].id == PowerId::PANACHE_POWER) {
            s.player.powers.slots[pk].skip_next_tick = 5;
            break;
        }
    }
    int16_t setup_str = s.player.powers.get(PowerId::SETUP_STRIKE_POWER);
    if (setup_str != 0) {
        s.player.powers.set(PowerId::SETUP_STRIKE_POWER, 0);
        apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, static_cast<int16_t>(-setup_str), false);
    }
    int16_t frenzy_str = s.player.powers.get(PowerId::FEEDING_FRENZY_POWER);
    if (frenzy_str != 0) {
        s.player.powers.set(PowerId::FEEDING_FRENZY_POWER, 0);
        apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, static_cast<int16_t>(-frenzy_str), false);
    }
    int16_t reptile_str = s.player.powers.get(PowerId::REPTILE_TRINKET_POWER);
    if (reptile_str != 0) {
        s.player.powers.set(PowerId::REPTILE_TRINKET_POWER, 0);
        apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, static_cast<int16_t>(-reptile_str), false);
    }
    int16_t flex_str = s.player.powers.get(PowerId::FLEX_POTION_POWER);
    if (flex_str != 0) {
        s.player.powers.set(PowerId::FLEX_POTION_POWER, 0);
        apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, static_cast<int16_t>(-flex_str), false);
    }
    int16_t speed_dex = s.player.powers.get(PowerId::SPEED_POTION_POWER);
    if (speed_dex != 0) {
        s.player.powers.set(PowerId::SPEED_POTION_POWER, 0);
        apply_power_ex(s, s.player.powers, PowerId::DEXTERITY_POWER, static_cast<int16_t>(-speed_dex), false);
    }
    if (s.player.relic_mask & (RF_ART_OF_WAR | RF_POCKETWATCH)) {
        if (s.player.relic_mask & RF_ART_OF_WAR) {
            s.player.art_of_war_ready = (s.player.attacks_played_turn == 0) ? 1 : 0;
        }
        if (s.player.relic_mask & RF_POCKETWATCH) {
            s.player.pocketwatch_ready = (s.player.cards_played_turn <= 3) ? 1 : 0;
        }
    }
    if (s.player.relic_mask2 & RF2_PAELS_TEARS) {
        if (s.player.energy > 0) s.player.relic_flags |= RRF_PAELS_TEARS_RDY;
        else s.player.relic_flags &= static_cast<uint16_t>(~RRF_PAELS_TEARS_RDY);
    }

    // PaelsEye / ExtraTurnPower (Ambergris): skip Enemy turn completely and begin player's next turn immediately!
    int16_t extra_t = s.player.powers.get(PowerId::EXTRA_TURN_POWER);
    if ((paels_eye_extra_turn || extra_t > 0) && !s.done) {
        if (!paels_eye_extra_turn && extra_t > 0) {
            s.player.powers.set(PowerId::EXTRA_TURN_POWER, static_cast<int16_t>(extra_t - 1));
        }
        begin_player_turn(s, /*is_extra_turn=*/true);
        return;
    }

    // 5. Start of Enemy turn (BeforeSideTurnStart / AfterSideTurnStartLate for Enemy!)
    // Note: BeatingRemnant (hp_lost_dmg_turn) resets ONLY at Player turn start (BeatingRemnant.cs)!
    s.player.is_player_turn = 0;
    for (int i = 0; i < s.num_enemies; ++i) {
        EnemyState& e = s.enemies[i];
        e.hp_lost_this_turn = 0; // HardenedShell resets at start of EVERY side turn!
        if (!e.alive) continue;
        // BurrowedPower: block persists across turns!
        if (e.powers.get(PowerId::BURROWED_POWER) <= 0) {
            e.block = 0;
        }
        // PlatingPower: decrements at AfterSideTurnStart(Enemy) when RoundNumber > 1!
        int16_t e_plt = e.powers.get(PowerId::PLATING_POWER);
        if (e_plt > 0 && s.round_num > 1) {
            e.powers.set(PowerId::PLATING_POWER, static_cast<int16_t>(e_plt - 1));
        }
        // SandpitPower: decrements at AfterSideTurnStartLate(Enemy) (START of Enemy turn, BEFORE attacks!)
        int16_t sand = e.powers.get(PowerId::SANDPIT_POWER);
        if (sand > 0) {
            sand--;
            e.powers.set(PowerId::SANDPIT_POWER, sand);
            if (sand <= 0) {
                s.player.hp = 0;
                if (check_combat_end(s)) return;
            }
        }
    }

    finish_enemy_turn_after(s, 0);
}

inline void finish_enemy_turn_after(CombatState& s, int start_ord_pos) noexcept {
    // Snapshot acting enemies in exact Encounter.Slots turn_order (skipping any enemy spawned during this Enemy turn!)
    int ord_idx[MAX_ENEMIES];
    int ord_cnt = 0;
    for (int i = 0; i < s.num_enemies; ++i) {
        if (s.enemies[i].flags2 & EF2_SPAWNED_THIS_TURN) continue;
        if (s.enemies[i].alive || (s.enemies[i].flags & EF_REVIVING) || (s.enemies[i].flags2 & EF2_DEAD_SEGMENT)) {
            ord_idx[ord_cnt++] = i;
        }
    }
    std::stable_sort(ord_idx, ord_idx + ord_cnt, [&s](int a, int b) {
        return s.enemies[a].turn_order < s.enemies[b].turn_order;
    });
    for (int k = start_ord_pos; k < ord_cnt; ++k) {
        if (s.done) return;
        int i = ord_idx[k];
        if (s.enemies[i].flags2 & EF2_SPAWNED_THIS_TURN) continue;
        bool paused_for_choice = execute_enemy_move(s, i);
        if (paused_for_choice) {
            s.choice.pending_enemy_idx = static_cast<int8_t>(k);
            return; // Waiting for CHOICE_KNOWLEDGE_CURSE resolution!
        }
        if (check_combat_end(s)) return;
    }

    // 6. End of Enemy turn powers (Plating block gain, Ritual/Territorial/HighVoltage, Intangible, Nemesis, Tainted clear!)
    s.player.powers.set(PowerId::FLAME_BARRIER_POWER, 0);
    s.player.powers.set(PowerId::TAINTED_POWER, 0);
    int16_t col = s.player.powers.get(PowerId::COLOSSUS_POWER);
    if (col > 0) s.player.powers.set(PowerId::COLOSSUS_POWER, static_cast<int16_t>(col - 1));
    int16_t noblk = s.player.powers.get(PowerId::NO_BLOCK_POWER);
    if (noblk > 0) s.player.powers.set(PowerId::NO_BLOCK_POWER, static_cast<int16_t>(noblk - 1));
    int16_t p_int = s.player.powers.get(PowerId::INTANGIBLE_POWER);
    if (p_int > 0) s.player.powers.set(PowerId::INTANGIBLE_POWER, static_cast<int16_t>(p_int - 1));

    tick_down_round_powers(s.player.powers);

    for (int i = 0; i < s.num_enemies; ++i) {
        EnemyState& e = s.enemies[i];
        if (!e.alive) continue;
        // Exact sts2.dll PlatingPower (BeforeSideTurnEndEarly) grants unpowered Block BEFORE SlumberPower (AfterSideTurnEnd) wakes up!
        int16_t e_plt = e.powers.get(PowerId::PLATING_POWER);
        if (e_plt > 0) {
            e.block = static_cast<int16_t>(std::min<int32_t>(999, e.block + e_plt));
        }
        int16_t slm = e.powers.get(PowerId::SLUMBER_POWER);
        if (slm > 0) {
            slm--;
            e.powers.set(PowerId::SLUMBER_POWER, slm);
            if (slm == 0) {
                e.powers.set(PowerId::PLATING_POWER, 0);
            }
        }

        tick_down_round_powers(e.powers);
        // Exact sts2.dll BattlewornDummyTimeLimitPower: countdown each Enemy turn end; at 0 dummy escapes with NO rewards!
        int16_t btl = e.powers.get(PowerId::BATTLEWORN_DUMMY_TIME_LIMIT_POWER);
        if (btl > 0) {
            btl--;
            e.powers.set(PowerId::BATTLEWORN_DUMMY_TIME_LIMIT_POWER, btl);
            if (btl == 0) {
                e.alive = 0;
                e.flags2 |= EF2_ESCAPED;
                s.done = 1;
                s.won = 1;
                s.fled = 2; // Timed out dummy escape (survive w/ 0 rewards)
                return;
            }
        }
        e.powers.set(PowerId::STRANGLE_POWER, 0); // StranglePower.cs: cleared at AfterSideTurnEnd(Enemy)
        int16_t mangle = e.powers.get(PowerId::MANGLE_POWER);
        if (mangle != 0) {
            e.powers.set(PowerId::MANGLE_POWER, 0);
            e.powers.add(PowerId::STRENGTH_POWER, mangle);
        }
        int16_t shack = e.powers.get(PowerId::SHACKLING_POTION_POWER);
        if (shack != 0) {
            e.powers.set(PowerId::SHACKLING_POTION_POWER, 0);
            e.powers.add(PowerId::STRENGTH_POWER, shack);
        }
        int16_t dshack = e.powers.get(PowerId::DARK_SHACKLES_POWER);
        if (dshack != 0) {
            e.powers.set(PowerId::DARK_SHACKLES_POWER, 0);
            e.powers.add(PowerId::STRENGTH_POWER, dshack);
        }
        if (e.powers.get(PowerId::SHRINK_POWER) > 0) {
            e.powers.tick_down_duration(PowerId::SHRINK_POWER);
        }
        if (e.powers.get(PowerId::DEBILITATE_POWER) > 0) {
            e.powers.tick_down_duration(PowerId::DEBILITATE_POWER);
        }
        // DemisePower (PowderedDemise): deals `amount` unblockable unpowered damage at end of enemy turn!
        int16_t demise = e.powers.get(PowerId::DEMISE_POWER);
        if (demise > 0) {
            deal_damage_to_enemy_ex(s, i, demise, /*is_attack=*/false, nullptr, /*unblockable=*/true);
            if (check_combat_end(s)) return;
            if (!e.alive) continue;
        }

        // RitualPower: skips trigger on the same turn it was applied (skip_next_tick)!
        for (int pk = 0; pk < e.powers.count; ++pk) {
            if (e.powers.slots[pk].id == PowerId::RITUAL_POWER) {
                if (e.powers.slots[pk].skip_next_tick) {
                    e.powers.slots[pk].skip_next_tick = 0;
                } else if (e.powers.slots[pk].amount > 0) {
                    apply_power(e.powers, PowerId::STRENGTH_POWER, e.powers.slots[pk].amount);
                }
                break;
            }
        }
        int16_t str_per_turn = e.powers.get(PowerId::TERRITORIAL_POWER)
                             + e.powers.get(PowerId::HIGH_VOLTAGE_POWER);
        if (str_per_turn > 0) {
            apply_power(e.powers, PowerId::STRENGTH_POWER, str_per_turn);
        }

        // HatchPower (ToughEgg): decrements at AfterSideTurnEnd(Enemy) (HatchPower.cs:18-24)!
        int16_t e_hatch = e.powers.get(PowerId::HATCH_POWER);
        if (e_hatch > 0) {
            e.powers.set(PowerId::HATCH_POWER, static_cast<int16_t>(e_hatch - 1));
        }

        // NemesisPower (TestSubject P3): toggles IntangiblePower(1) every other Enemy turn end!
        if (e.powers.get(PowerId::NEMESIS_POWER) > 0) {
            if (e.flags & EF_NEMESIS_TOGGLE) {
                e.flags &= static_cast<uint8_t>(~EF_NEMESIS_TOGGLE);
                e.powers.set(PowerId::INTANGIBLE_POWER, 0);
            } else {
                e.flags |= EF_NEMESIS_TOGGLE;
                e.powers.set(PowerId::INTANGIBLE_POWER, 1);
            }
        } else {
            // Standard IntangiblePower (e.g. SoulFysh FadeMove applies 2 -> ticks 2->1 here, 1->0 next turn!)
            int16_t e_int = e.powers.get(PowerId::INTANGIBLE_POWER);
            if (e_int > 0) {
                e.powers.set(PowerId::INTANGIBLE_POWER, static_cast<int16_t>(e_int - 1));
            }
        }
    }

    if (s.round_num >= 50) {
        s.done = 1;
        s.won = 0;
        return;
    }

    begin_player_turn(s);
}

inline void finish_card_destination(CombatState& s, CardInstance c, bool should_exhaust, int16_t rupture_str, int depth, bool put_on_draw_top = false) noexcept {
    CardMeta meta = get_card_meta(c.id);
    meta.type = get_effective_card_type(c, meta);
    if (rupture_str > 0) {
        apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, rupture_str, true, false, depth);
    }
    if (meta.type == CT_POWER) {
        // Powers leave combat piles
    } else if (should_exhaust) {
        exhaust_card(s, c, false, depth);
    } else if (put_on_draw_top && s.player.draw.count < MAX_PILE) {
        for (int k = s.player.draw.count; k > 0; --k)
            s.player.draw.cards[k] = s.player.draw.cards[k - 1];
        s.player.draw.cards[0] = c;
        s.player.draw.count++;
    } else {
        s.player.discard.push_back(c);
    }
    check_combat_end(s);
}

inline void execute_card_play(
    CombatState& s,
    CardInstance c,
    int target_idx,
    bool is_auto_play,
    bool force_exhaust,
    int x_energy,
    int depth,
    int paid_cost,
    bool is_dupe) noexcept
{
    CardMeta meta = get_card_meta(c.id);
    meta.type = get_effective_card_type(c, meta);
    meta.target = get_effective_card_target(c, meta);
    bool upg = (c.flags & CF_UPGRADED) != 0;
    bool upg_no_exhaust = (upg && ((meta.meta_flags & CMF_UPG_NO_EXHAUST) != 0)) ||
                          (c.enchant_id == static_cast<uint8_t>(EnchantId::SOULS_POWER));

    // Exact sts2.dll AutoPlayCmd.PlayCardsCore (AutoPlayCmd.cs:229-238):
    // AutoPlay STILL respects Unplayable keyword and Hook.ShouldPlay (VelvetChoker, Normality, Bound, Sloth, Ringing, Smoggy)!
    if (is_auto_play) {
        bool blocked = !is_card_playable_type(c.id, meta.type);
        if (!blocked && (s.player.relic_mask2 & RF2_VELVET_CHOKER) && s.player.cards_played_turn >= 6) blocked = true;
        if (!blocked && s.player.cards_played_turn >= 3) {
            for (int i = 0; i < s.player.hand.count; ++i) {
                if (s.player.hand.cards[i].id == CardId::NORMALITY) { blocked = true; break; }
            }
        }
        if (!blocked && ((c.flags & CF_BOUND) || (c.afflictions & AFF_BOUND)) && s.player.bound_played_turn >= 1) blocked = true;
        if (!blocked) {
            int16_t sloth = s.player.powers.get(PowerId::SLOTH_POWER);
            if (sloth > 0 && s.player.cards_played_turn >= sloth) blocked = true;
        }
        if (!blocked && (c.afflictions & AFF_RINGING) && s.player.powers.get(PowerId::RINGING_POWER) > 0 && s.player.cards_played_turn >= 1) blocked = true;
        if (!blocked && meta.type == CT_SKILL) {
            int16_t smoggy = s.player.powers.get(PowerId::SMOGGY_POWER);
            if (smoggy > 0 && s.player.skills_played_turn >= smoggy) blocked = true;
        }
        if (blocked) {
            if (is_dupe) return; // Duplicated card (HistoryCourse) vanishes if blocked by VelvetChoker/Normality/Sloth!
            // MoveToResultPileWithoutPlaying (CardModel.cs:1189-1207): exhaust if force_exhaust or Exhaust keyword, else Discard!
            const bool blocked_exhaust = force_exhaust ||
                                         (!upg_no_exhaust && (((meta.meta_flags & CMF_EXHAUST) != 0) || ((c.flags & CF_EXHAUST) != 0)));
            if (blocked_exhaust) exhaust_card(s, c, false, depth + 1);
            else s.player.discard.push_back(c);
            return;
        }
    }

    // Capture CardPlay.Resources.EnergyValue BEFORE clearing temporary cost deltas (used by IntimidatingHelmet per replay!)
    const int eff_paid = (paid_cost >= 0) ? paid_cost : static_cast<int>(get_card_cost_in_combat(s, c));
    // Reset cost-until-played, turn-or-until-played (SneckoOil), & SetToFreeThisTurn (WhenPlayed!)
    c.cost_delta_until_played = 0;
    c.cost_delta_turn = 0;
    c.flags &= static_cast<uint8_t>(~CF_FREE_TURN);
    // Exact sts2.dll ChainsOfBindingPower: keep Bound affliction on the card until BeforeSideTurnEnd (cannot replay same Bound card if redrawn!)
    if ((c.flags & CF_BOUND) || (c.afflictions & AFF_BOUND)) {
        s.player.bound_played_turn++;
    }
    if (s.player.powers.get(PowerId::SURROUNDED_POWER) > 0 && meta.target == TT_ANY_ENEMY && target_idx >= 0 && target_idx < s.num_enemies) {
        s.player.facing_enemy = surrounded_enemy_side(s.enemies[target_idx], target_idx);
    }

    // EnchantPlayCount (Spiral always +1, Glam +1 on first play in combat) + BaseReplayCount (HiddenGem) + SoldiersStew (Strike-tag +N Replay)
    // run BEFORE OneTwoPunch, DuplicationPower & ThrowingAxe!
    int play_count = 1 + static_cast<int>((c.enchant_flags & CEF_REPLAY_MASK) >> CEF_REPLAY_SHIFT);
    if (c.enchant_id == static_cast<uint8_t>(EnchantId::SPIRAL)) {
        play_count += 1;
    } else if (c.enchant_id == static_cast<uint8_t>(EnchantId::GLAM) && !(c.enchant_flags & CEF_USED)) {
        play_count += 1;
    }
    if (s.player.soldiers_stew_stacks > 0 && is_strike_card(c.id)) {
        play_count += static_cast<int>(s.player.soldiers_stew_stacks);
    }
    if (meta.type == CT_ATTACK) {
        int16_t otp = s.player.powers.get(PowerId::ONE_TWO_PUNCH_POWER);
        if (otp > 0) {
            s.player.powers.set(PowerId::ONE_TWO_PUNCH_POWER, static_cast<int16_t>(otp - 1));
            play_count += 1;
        }
    }
    {
        int16_t dup_p = s.player.powers.get(PowerId::DUPLICATION_POWER);
        if (dup_p > 0) {
            s.player.powers.set(PowerId::DUPLICATION_POWER, static_cast<int16_t>(dup_p - 1));
            play_count += 1;
        }
    }
    if ((s.player.relic_mask2 & RF2_THROWING_AXE) && !(s.player.relic_flags & RRF_THROWING_AXE_USD)) {
        s.player.relic_flags |= RRF_THROWING_AXE_USD;
        play_count += 1;
    }

    bool should_exhaust = force_exhaust ||
                          (c.enchant_id == static_cast<uint8_t>(EnchantId::GOOPY)) ||
                          (!upg_no_exhaust && (((meta.meta_flags & CMF_EXHAUST) != 0) || ((c.flags & CF_EXHAUST) != 0))) ||
                          (meta.type == CT_SKILL && s.player.powers.get(PowerId::CORRUPTION_POWER) > 0);

    // Check ReboundPower & NostalgiaPower BEFORE card play/replay loop starts (CardModel.cs:1295-1329)!
    bool rebound_active = (s.player.powers.get(PowerId::REBOUND_POWER) > 0);
    bool nostalgia_active = (meta.type == CT_ATTACK || meta.type == CT_SKILL) &&
                            (static_cast<int32_t>(s.player.attacks_played_turn + s.player.skills_played_turn) <
                             static_cast<int32_t>(s.player.powers.get(PowerId::NOSTALGIA_POWER)));

    const bool has_paper_phrog = (s.player.relic_mask & RF_PAPER_PHROG) != 0;
    const int32_t strike_bonus = (meta.type == CT_ATTACK && is_strike_card(c.id))
        ? (((s.player.relic_mask & RF_STRIKE_DUMMY) ? 3 : 0) + ((s.player.event_relic_mask & ERF_FAKE_STRIKE_DUMMY) ? 1 : 0))
        : 0;
    const int32_t lighter_bonus = (meta.type == CT_ATTACK && c.enchant_id != 0 && (s.player.relic_mask2 & RF2_MYSTIC_LIGHTER)) ? 9 : 0;
    auto ts_hits = [&](int h) noexcept -> int {
        return (h > 1 && (s.player.event_relic_mask & ERF_THUMBSCREW)) ? (h + 1) : h;
    };

    int16_t rupture_deferred = 0;
    bool entered_choice = false;
    bool target_ti_died = false;

    // UnsettlingLamp RAII scope: tracks card-sourced debuffs across multi-debuff / AoE cards,
    // finalizing RRF2_UNSETTLING_LAMP_USD once the triggering card finishes playing!
    struct UnsettlingLampCardGuard {
        uint8_t& flags2;
        bool prev_in_card;
        bool prev_active;
        explicit UnsettlingLampCardGuard(uint8_t& f) noexcept
            : flags2(f),
              prev_in_card((f & RRF2_IN_CARD_PLAY) != 0),
              prev_active((f & RRF2_UNSETTLING_LAMP_ACT) != 0) {
            flags2 |= RRF2_IN_CARD_PLAY;
            flags2 &= static_cast<uint8_t>(~RRF2_UNSETTLING_LAMP_ACT);
        }
        ~UnsettlingLampCardGuard() noexcept {
            if (flags2 & RRF2_UNSETTLING_LAMP_ACT) {
                flags2 &= static_cast<uint8_t>(~RRF2_UNSETTLING_LAMP_ACT);
                flags2 |= RRF2_UNSETTLING_LAMP_USD;
            }
            if (!prev_in_card) flags2 &= static_cast<uint8_t>(~RRF2_IN_CARD_PLAY);
            if (prev_active) flags2 |= RRF2_UNSETTLING_LAMP_ACT;
        }
    };
    UnsettlingLampCardGuard lamp_guard(s.player.relic_flags2);

    // Exact sts2.dll CardModel.OnPlayWrapper (CardModel.cs:1329-1410):
    // EVERY replay runs BeforeCardPlayed, RecordCardPlayStarted, OnPlay, RecordCardPlayed, and AfterCardPlayed!
    for (int rep = 0; rep < play_count && !s.done && !entered_choice; ++rep) {
        int ti = (meta.target == TT_ANY_ENEMY) ? target_idx : 0;
        if (meta.target == TT_ANY_ENEMY && (ti < 0 || ti >= s.num_enemies)) break;

        // Recompute card stats each replay in case RazorTooth upgraded c on an earlier replay!
        upg = (c.flags & CF_UPGRADED) != 0;
        const int16_t base_dmg = upg ? meta.upg_dmg : meta.base_dmg;
        const int16_t base_blk = upg ? meta.upg_blk : meta.base_blk;
        const int16_t magic    = upg ? meta.upg_magic : meta.base_magic;
        const int32_t cannon_bonus = (meta.type == CT_ATTACK && upg && (s.player.relic_mask & RF_MINIATURE_CANNON)) ? 3 : 0;
        const int32_t atk_relic_bonus = strike_bonus + cannon_bonus + lighter_bonus;

        // BeforeCardPlayed: snapshot enemy StranglePower (so applying Strangle doesn't self-trigger!),
        // decrement FreeAttackPower on EVERY Attack play/replay (FreeAttackPower.cs:24-30), and trigger IntimidatingHelmet!
        int16_t strangle_before[MAX_ENEMIES] = {};
        for (int i = 0; i < s.num_enemies && i < MAX_ENEMIES; ++i) {
            if (s.enemies[i].alive) strangle_before[i] = s.enemies[i].powers.get(PowerId::STRANGLE_POWER);
        }
        if (meta.type == CT_ATTACK) {
            int16_t fa = s.player.powers.get(PowerId::FREE_ATTACK_POWER);
            if (fa > 0) {
                s.player.powers.set(PowerId::FREE_ATTACK_POWER, static_cast<int16_t>(fa - 1));
            }
        }
        if ((s.player.relic_mask & RF_INTIMIDATING_HELMET) && eff_paid >= 2) {
            gain_player_block(s, 4, false);
            if (check_combat_end(s)) return;
        }

        // SlowPower uses cards_played_turn BEFORE this play increments it; GoldAxe uses cards_played_combat BEFORE this play!
        const uint16_t cards_before_play = s.player.cards_played_turn;
        const uint8_t  cards_combat_before = s.player.cards_played_combat;
        s.player.cards_played_turn++;
        if (s.player.cards_played_combat < 255) s.player.cards_played_combat++;
        if (!is_auto_play && s.player.manual_cards_played_turn < 255) s.player.manual_cards_played_turn++;
        if (meta.type == CT_SKILL) s.player.skills_played_turn++;
        bool rep_juggling_trigger = false;
        if (meta.type == CT_ATTACK) {
            s.player.attacks_played_turn++;
            if (s.player.powers.get(PowerId::JUGGLING_POWER) > 0) {
                s.player.juggling_attacks++;
                if (s.player.juggling_attacks == 3) rep_juggling_trigger = true;
            }
        }
        // BeforeCardPlayed: PenNib (10th attack play/replay deals 2x powered attack dmg ONLY for that single play!)
        bool pen_nib_double = false;
        if (meta.type == CT_ATTACK && (s.player.relic_mask & RF_PEN_NIB)) {
            s.player.pen_nib_ctr = static_cast<uint8_t>((s.player.pen_nib_ctr + 1) % 10);
            if (s.player.pen_nib_ctr == 0) pen_nib_double = true;
        }

        const bool gigant_triple = (meta.type == CT_ATTACK && s.player.powers.get(PowerId::GIGANTIFICATION_POWER) > 0);

        // Clear per-card hit flags (bits 1 & 2) before resolving card hits
        for (int i = 0; i < s.num_enemies; ++i) s.enemies[i].hit_this_turn &= 1;

        bool gained_card_block = false;
        auto do_card_block = [&](int32_t raw_blk) {
            int32_t b = calc_card_block(s, raw_blk + calc_enchant_block_add(c), is_defend_card(c.id));
            if (b > 0) {
                gain_player_block(s, b, true);
                gained_card_block = true;
            }
        };

        bool did_attack_hit = false;
        auto do_single_atk = [&](int idx, int32_t raw_dmg, int32_t* out_total_dmg = nullptr) -> bool {
            if (out_total_dmg) *out_total_dmg = 0;
            if (idx < 0 || !s.enemies[idx].alive) return false;
            if (meta.target == TT_ANY_ENEMY && idx == ti && target_ti_died) return false;
            did_attack_hit = true;
            // Enemy ThornsPower (BeforeDamageReceived, cardSource==null -> immediate Rupture!): fires BEFORE attack damage!
            int16_t thorns = s.enemies[idx].powers.get(PowerId::THORNS_POWER);
            if (thorns > 0 && s.player.hp > 0) {
                deal_damage_to_player(s, thorns, false, false, nullptr, nullptr);
                if (s.player.hp <= 0 || !s.enemies[idx].alive) return false;
            }
            int32_t d = calc_attack_damage_f(calc_enchant_attack_base(raw_dmg, c) + static_cast<double>(atk_relic_bonus), s.player.powers, s.enemies[idx].powers, true, false, cards_before_play, false, has_paper_phrog, pen_nib_double, gigant_triple);
            bool hit_died = false;
            bool killed = deal_damage_to_enemy_ex(s, idx, d, /*is_attack=*/true, &hit_died, /*unblockable=*/false, out_total_dmg);
            if (hit_died && meta.target == TT_ANY_ENEMY && idx == ti) target_ti_died = true;
            return killed;
        };

        // Snapshot alive enemies PER HIT (exact AttackCommand.cs:233-289): within a single hit wave,
        // death-spawners (PhrogParasite/Axebot/GremlinMerc) cannot absorb that same hit, while
        // subsequent hits (Whirlwind/Conflagration h>=1) DO re-query newly spawned alive enemies!
        auto do_aoe_atk = [&](int32_t raw_dmg, int hits = 1) {
            if (hits <= 0) return;
            for (int h = 0; h < hits && !s.done; ++h) {
                int snap_n = std::min<int>(s.num_enemies, MAX_ENEMIES);
                uint8_t snap_alive[MAX_ENEMIES] = {};
                bool any_target = false;
                for (int i = 0; i < snap_n; ++i) {
                    if (s.enemies[i].alive) { snap_alive[i] = 1; any_target = true; }
                }
                if (!any_target) break;
                did_attack_hit = true;
                for (int i = 0; i < snap_n && !s.done; ++i) {
                    if (!snap_alive[i] || !s.enemies[i].alive) continue;
                    int16_t thorns = s.enemies[i].powers.get(PowerId::THORNS_POWER);
                    if (thorns > 0 && s.player.hp > 0) {
                        deal_damage_to_player(s, thorns, false, false, nullptr, nullptr);
                        if (s.player.hp <= 0 || !s.enemies[i].alive) { snap_alive[i] = 0; continue; }
                    }
                    int32_t d = calc_attack_damage_f(calc_enchant_attack_base(raw_dmg, c) + static_cast<double>(atk_relic_bonus), s.player.powers, s.enemies[i].powers, true, false, cards_before_play, false, has_paper_phrog, pen_nib_double, gigant_triple);
                    bool hit_died = false;
                    deal_damage_to_enemy_ex(s, i, d, /*is_attack=*/true, &hit_died, /*unblockable=*/false, nullptr);
                    if (hit_died) snap_alive[i] = 0;
                }
            }
        };

        switch (c.id) {
            // ---------- Basic / Token / Status ----------
            case CardId::STRIKE_IRONCLAD:
            case CardId::BLUDGEON:
            case CardId::GIANT_ROCK:
                do_single_atk(ti, base_dmg);
                break;

            case CardId::DEFEND_IRONCLAD:
            case CardId::IMPERVIOUS:
                do_card_block(base_blk);
                break;

            case CardId::LUMINESCE:
                s.player.energy = static_cast<int8_t>(std::min<int32_t>(99, static_cast<int32_t>(s.player.energy) + magic));
                break;

            case CardId::SLIMED:
                draw_cards(s, magic, false, depth + 1);
                should_exhaust = true;
                break;

            case CardId::FRANTIC_ESCAPE:
                c.misc++; // Permanently increases cost by +1
                for (int i = 0; i < s.num_enemies; ++i) {
                    if (s.enemies[i].alive && s.enemies[i].powers.get(PowerId::SANDPIT_POWER) > 0) {
                        s.enemies[i].powers.add(PowerId::SANDPIT_POWER, 1);
                    }
                }
                break;

            case CardId::BECKON:
            case CardId::ENTHRALLED:
                break; // Playable (Beckon=1E avoids 6 HP loss; Enthralled=2E removes forced-play lock)

            case CardId::TOXIC:
            case CardId::DEBRIS:
            case CardId::SPORE_MIND:
                should_exhaust = true;
                break;

            // ---------- Attacks ----------
            case CardId::ANGER: {
                do_single_atk(ti, base_dmg);
                CardInstance copy = c;
                copy.sort_key = s.next_sort_key++;
                s.player.discard.push_back(copy);
                break;
            }
            case CardId::ASHEN_STRIKE: {
                int32_t d = base_dmg + magic * static_cast<int32_t>(s.player.exhaust.count);
                do_single_atk(ti, d);
                break;
            }
            case CardId::BASH:
            case CardId::BREAK_ID: {
                do_single_atk(ti, base_dmg);
                if (!target_ti_died && s.enemies[ti].alive) {
                    apply_power_ex(s, s.enemies[ti].powers, PowerId::VULNERABLE_POWER, magic, true, false, depth);
                }
                break;
            }
            case CardId::BODY_SLAM: {
                do_single_atk(ti, s.player.block);
                break;
            }
            case CardId::BREAKTHROUGH: {
                deal_damage_to_player(s, magic, true, false, nullptr, &rupture_deferred);
                if (s.player.hp > 0) do_aoe_atk(base_dmg, 1);
                break;
            }
            case CardId::BULLY: {
                int32_t vuln = s.enemies[ti].powers.get(PowerId::VULNERABLE_POWER);
                do_single_atk(ti, base_dmg + magic * vuln);
                break;
            }
            case CardId::CINDER: {
                do_single_atk(ti, base_dmg);
                if (s.player.hand.count > 0) {
                    int idx = s.card_select_rng.next_int(s.player.hand.count);
                    CardInstance ex = s.player.hand.remove_at(idx);
                    exhaust_card(s, ex, false, depth + 1);
                }
                break;
            }
            case CardId::CONFLAGRATION: {
                do_aoe_atk(base_dmg, ts_hits(magic));
                break;
            }
            case CardId::DISMANTLE: {
                int hits = ts_hits((s.enemies[ti].powers.get(PowerId::VULNERABLE_POWER) > 0) ? magic : 1);
                for (int h = 0; h < hits && s.enemies[ti].alive; ++h)
                    do_single_atk(ti, base_dmg);
                break;
            }
            case CardId::FEED: {
                bool killed = do_single_atk(ti, base_dmg);
                if (killed) {
                    s.player.max_hp = static_cast<int16_t>(s.player.max_hp + magic);
                    s.player.hp = static_cast<int16_t>(s.player.hp + magic);
                    update_red_skull(s);
                }
                break;
            }
            case CardId::FIEND_FIRE: {
                // Snapshot initial hand sort_keys and exhaust one-by-one while in hand (respects MAX_HAND=10 with DarkEmbrace!)
                uint16_t snap_sk[MAX_HAND];
                int cnt = s.player.hand.count;
                for (int k = 0; k < cnt; ++k) snap_sk[k] = s.player.hand.cards[k].sort_key;
                int ex_cnt = 0;
                for (int k = 0; k < cnt; ++k) {
                    int pos = -1;
                    for (int hi = 0; hi < s.player.hand.count; ++hi) {
                        if (s.player.hand.cards[hi].sort_key == snap_sk[k]) { pos = hi; break; }
                    }
                    if (pos >= 0) {
                        CardInstance ex = s.player.hand.remove_at(pos);
                        exhaust_card(s, ex, false, depth + 1);
                        ex_cnt++;
                    }
                }
                int ff_hits = ts_hits(ex_cnt);
                for (int h = 0; h < ff_hits && s.enemies[ti].alive; ++h)
                    do_single_atk(ti, base_dmg);
                break;
            }
            case CardId::FIGHT_ME: {
                int fm_hits = ts_hits(2);
                for (int h = 0; h < fm_hits && !target_ti_died && s.enemies[ti].alive; ++h)
                    do_single_atk(ti, base_dmg);
                apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, magic, true, false, depth);
                if (!target_ti_died && s.enemies[ti].alive)
                    apply_power_ex(s, s.enemies[ti].powers, PowerId::STRENGTH_POWER, 1, true, false, depth);
                break;
            }
            case CardId::HEADBUTT: {
                do_single_atk(ti, base_dmg);
                if (s.player.discard.count > 0) {
                    if (is_auto_play || rep < play_count - 1) {
                        CardInstance mv = s.player.discard.remove_at(0);
                        // Put on top of draw pile (index 0)
                        if (s.player.draw.count < MAX_PILE) {
                            for (int k = s.player.draw.count; k > 0; --k)
                                s.player.draw.cards[k] = s.player.draw.cards[k - 1];
                            s.player.draw.cards[0] = mv;
                            s.player.draw.count++;
                        }
                    } else {
                        s.choice.mode = CHOICE_HEADBUTT_DISCARD;
                        s.choice.pending_draw = 0;
                        s.choice.pending_str = 0;
                        s.choice.pending_exhaust = should_exhaust ? 1 : 0;
                        s.choice.pending_rupture_str = rupture_deferred;
                        s.choice.pending_card = c;
                        s.choice.num_candidates = static_cast<uint8_t>(std::min<int>(MAX_CHOICE_CANDS, s.player.discard.count));
                        for (uint8_t k = 0; k < s.choice.num_candidates; ++k) s.choice.candidates[k] = k;
                        entered_choice = true;
                    }
                }
                break;
            }
            case CardId::HEMOKINESIS: {
                deal_damage_to_player(s, magic, true, false, nullptr, &rupture_deferred);
                if (s.player.hp > 0) do_single_atk(ti, base_dmg);
                break;
            }
            case CardId::HOWL_FROM_BEYOND: {
                do_aoe_atk(base_dmg, 1);
                break;
            }
            case CardId::IRON_WAVE: {
                do_card_block(base_blk);
                do_single_atk(ti, base_dmg);
                break;
            }
            case CardId::MANGLE: {
                do_single_atk(ti, base_dmg);
                if (!target_ti_died && s.enemies[ti].alive)
                    apply_power_ex(s, s.enemies[ti].powers, PowerId::MANGLE_POWER, magic, true, false, depth);
                break;
            }
            case CardId::MOLTEN_FIST: {
                do_single_atk(ti, base_dmg);
                if (!target_ti_died && s.enemies[ti].alive) {
                    int16_t v = s.enemies[ti].powers.get(PowerId::VULNERABLE_POWER);
                    if (v > 0) apply_power_ex(s, s.enemies[ti].powers, PowerId::VULNERABLE_POWER, v, true, false, depth);
                }
                break;
            }
            case CardId::PACTS_END: {
                if (s.player.exhaust.count >= magic) do_aoe_atk(base_dmg, 1);
                break;
            }
            case CardId::PERFECTED_STRIKE: {
                int strikes = count_strikes_in_combat(s, true);
                do_single_atk(ti, base_dmg + magic * strikes);
                break;
            }
            case CardId::PILLAGE: {
                do_single_atk(ti, base_dmg);
                CardType drawn;
                int pguard = 0;
                do {
                    drawn = draw_one_card_return_type(s, depth + 1);
                } while (drawn == CT_ATTACK && s.player.hand.count < MAX_HAND && !s.done && ++pguard < 25);
                break;
            }
            case CardId::POMMEL_STRIKE: {
                do_single_atk(ti, base_dmg);
                draw_cards(s, magic, false, depth + 1);
                break;
            }
            case CardId::RAMPAGE: {
                do_single_atk(ti, base_dmg + c.misc);
                c.misc = static_cast<int16_t>(c.misc + magic);
                break;
            }
            case CardId::SETUP_STRIKE: {
                do_single_atk(ti, base_dmg);
                apply_power_ex(s, s.player.powers, PowerId::SETUP_STRIKE_POWER, magic, true, false, depth);
                break;
            }
            case CardId::SPITE: {
                int hits = ts_hits(s.player.lost_hp_this_turn ? magic : 1);
                for (int h = 0; h < hits && s.enemies[ti].alive; ++h)
                    do_single_atk(ti, base_dmg);
                break;
            }
            case CardId::STOMP: {
                do_aoe_atk(base_dmg, 1);
                break;
            }
            case CardId::SWORD_BOOMERANG: {
                int sb_hits = ts_hits(magic);
                for (int h = 0; h < sb_hits; ++h) {
                    int rt = pick_random_alive_enemy(s);
                    if (rt < 0) break;
                    do_single_atk(rt, base_dmg);
                }
                break;
            }
            case CardId::TEAR_ASUNDER: {
                int hits = ts_hits(1 + static_cast<int>(s.player.times_damaged_combat));
                for (int h = 0; h < hits && s.enemies[ti].alive; ++h)
                    do_single_atk(ti, base_dmg);
                break;
            }
            case CardId::THRASH: {
                int th_hits = ts_hits(magic);
                for (int h = 0; h < th_hits && s.enemies[ti].alive; ++h)
                    do_single_atk(ti, base_dmg + c.misc);
                // Consume VigorPower immediately after Thrash's AttackCommand (AfterAttack) BEFORE evaluating exhausted Attack!
                if (s.player.powers.get(PowerId::VIGOR_POWER) > 0) {
                    s.player.powers.set(PowerId::VIGOR_POWER, 0);
                }
                // Exhaust random Attack in hand and add its effective damage to Thrash
                int atk_idx[MAX_HAND];
                int atk_cnt = 0;
                for (int i = 0; i < s.player.hand.count; ++i) {
                    const CardInstance& hc = s.player.hand.cards[i];
                    if (get_effective_card_type(hc, get_card_meta(hc.id)) == CT_ATTACK)
                        atk_idx[atk_cnt++] = i;
                }
                if (atk_cnt > 0) {
                    int pick = atk_idx[s.card_select_rng.next_int(atk_cnt)];
                    CardInstance ex = s.player.hand.remove_at(pick);
                    const CardMeta em = get_card_meta(ex.id);
                    bool e_upg = (ex.flags & CF_UPGRADED) != 0;
                    int32_t raw_d = (ex.id == CardId::MAD_SCIENCE && (ex.misc & 0x4000))
                        ? (ex.misc & 0xFF)
                        : ((e_upg ? em.upg_dmg : em.base_dmg) + ex.misc);
                    if (ex.id == CardId::BODY_SLAM) raw_d = s.player.block;
                    else if (ex.id == CardId::DINGY_DAGGER) raw_d = dingy_dagger_damage(ex);
                    else if (ex.id == CardId::ASHEN_STRIKE) raw_d += (e_upg ? 4 : 3) * s.player.exhaust.count;
                    else if (ex.id == CardId::PERFECTED_STRIKE) raw_d += (e_upg ? 3 : 2) * count_strikes_in_combat(s, is_strike_card(ex.id));
                    else if (ex.id == CardId::MIND_BLAST) raw_d = s.player.draw.count;
                    else if (ex.id == CardId::GOLD_AXE) raw_d = std::max<int32_t>(ex.misc, static_cast<int32_t>(s.player.cards_played_combat));
                    int32_t ex_bonus = 0;
                    if ((s.player.relic_mask & RF_STRIKE_DUMMY) && is_strike_card(ex.id)) ex_bonus += 3;
                    if ((s.player.event_relic_mask & ERF_FAKE_STRIKE_DUMMY) && is_strike_card(ex.id)) ex_bonus += 1;
                    if ((s.player.relic_mask & RF_MINIATURE_CANNON) && e_upg) ex_bonus += 3;
                    if ((s.player.relic_mask2 & RF2_MYSTIC_LIGHTER) && ex.enchant_id != 0) ex_bonus += 9;
                    PowerMap empty_pm;
                    int32_t eff = calc_attack_damage_f(calc_enchant_attack_base(raw_d, ex) + static_cast<double>(ex_bonus), s.player.powers, empty_pm, true, false);
                    c.misc = static_cast<int16_t>(c.misc + eff);
                    exhaust_card(s, ex, false, depth + 1);
                }
                break;
            }
            case CardId::THUNDERCLAP: {
                do_aoe_atk(base_dmg, 1);
                for (int i = 0; i < s.num_enemies; ++i) {
                    if (s.enemies[i].alive)
                        apply_power_ex(s, s.enemies[i].powers, PowerId::VULNERABLE_POWER, magic, true, false, depth);
                }
                break;
            }
            case CardId::TWIN_STRIKE: {
                int tw_hits = ts_hits(magic);
                for (int h = 0; h < tw_hits && s.enemies[ti].alive; ++h)
                    do_single_atk(ti, base_dmg);
                break;
            }
            case CardId::UNRELENTING: {
                do_single_atk(ti, base_dmg);
                apply_power_ex(s, s.player.powers, PowerId::FREE_ATTACK_POWER, magic, true, false, depth);
                break;
            }
            case CardId::UPPERCUT: {
                do_single_atk(ti, base_dmg);
                if (!target_ti_died && s.enemies[ti].alive) {
                    apply_power_ex(s, s.enemies[ti].powers, PowerId::WEAK_POWER, magic, true, false, depth);
                    apply_power_ex(s, s.enemies[ti].powers, PowerId::VULNERABLE_POWER, magic, true, false, depth);
                }
                break;
            }
            case CardId::WHIRLWIND: {
                do_aoe_atk(base_dmg, ts_hits(x_energy));
                break;
            }

            // ---------- Skills ----------
            case CardId::ARMAMENTS: {
                do_card_block(base_blk);
                if (upg) {
                    for (int i = 0; i < s.player.hand.count; ++i)
                        upgrade_card_in_place(s.player.hand.cards[i]);
                } else {
                    uint8_t cands[MAX_HAND];
                    uint8_t cnt = 0;
                    for (uint8_t i = 0; i < s.player.hand.count; ++i) {
                        if (is_card_upgradable(s.player.hand.cards[i])) cands[cnt++] = i;
                    }
                    if (cnt > 0) {
                        if (is_auto_play || rep < play_count - 1) {
                            upgrade_card_in_place(s.player.hand.cards[cands[0]]);
                        } else {
                            s.choice.mode = CHOICE_UPGRADE_HAND;
                            s.choice.pending_draw = 0;
                            s.choice.pending_str = 0;
                            s.choice.pending_exhaust = should_exhaust ? 1 : 0;
                            s.choice.pending_rupture_str = rupture_deferred;
                            s.choice.pending_card = c;
                            s.choice.num_candidates = cnt;
                            for (uint8_t k = 0; k < cnt; ++k) s.choice.candidates[k] = cands[k];
                            entered_choice = true;
                        }
                    }
                }
                break;
            }
            case CardId::BATTLE_TRANCE: {
                draw_cards(s, magic, false, depth + 1);
                apply_power_ex(s, s.player.powers, PowerId::NO_DRAW_POWER, 1, true, false, depth);
                break;
            }
            case CardId::BLOODLETTING: {
                deal_damage_to_player(s, base_dmg, true, false, nullptr, &rupture_deferred);
                if (s.player.hp > 0) s.player.energy = static_cast<int8_t>(std::min<int>(99, s.player.energy + magic));
                break;
            }
            case CardId::BLOOD_WALL: {
                deal_damage_to_player(s, base_dmg, true, false, nullptr, &rupture_deferred);
                if (s.player.hp > 0) do_card_block(base_blk);
                break;
            }
            case CardId::BRAND: {
                deal_damage_to_player(s, base_dmg, true, false, nullptr, &rupture_deferred);
                if (s.player.hp > 0) {
                    if (s.player.hand.count > 0) {
                        if (is_auto_play || rep < play_count - 1) {
                            CardInstance ex = s.player.hand.remove_at(0);
                            exhaust_card(s, ex, false, depth + 1);
                            apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, magic, true, false, depth);
                        } else {
                            s.choice.mode = CHOICE_EXHAUST_HAND;
                            s.choice.pending_draw = 0;
                            s.choice.pending_str = static_cast<uint8_t>(magic);
                            s.choice.pending_exhaust = should_exhaust ? 1 : 0;
                            s.choice.pending_rupture_str = rupture_deferred;
                            s.choice.pending_card = c;
                            s.choice.num_candidates = s.player.hand.count;
                            for (uint8_t k = 0; k < s.choice.num_candidates; ++k) s.choice.candidates[k] = k;
                            entered_choice = true;
                        }
                    } else {
                        apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, magic, true, false, depth);
                    }
                }
                break;
            }
            case CardId::BURNING_PACT: {
                if (s.player.hand.count > 0) {
                    if (is_auto_play || rep < play_count - 1) {
                        CardInstance ex = s.player.hand.remove_at(0);
                        exhaust_card(s, ex, false, depth + 1);
                        draw_cards(s, magic, false, depth + 1);
                    } else {
                        s.choice.mode = CHOICE_EXHAUST_HAND;
                        s.choice.pending_draw = static_cast<uint8_t>(magic);
                        s.choice.pending_str = 0;
                        s.choice.pending_exhaust = should_exhaust ? 1 : 0;
                        s.choice.pending_rupture_str = rupture_deferred;
                        s.choice.pending_card = c;
                        s.choice.num_candidates = s.player.hand.count;
                        for (uint8_t k = 0; k < s.choice.num_candidates; ++k) s.choice.candidates[k] = k;
                        entered_choice = true;
                    }
                } else {
                    draw_cards(s, magic, false, depth + 1);
                }
                break;
            }
            case CardId::CASCADE: {
                int num = x_energy + magic;
                if (depth < 8 && num > 0) {
                    CardInstance popped[16];
                    int pcnt = 0;
                    for (int k = 0; k < num && pcnt < 16; ++k) {
                        if (s.player.draw.count == 0) {
                            if (s.player.discard.count == 0) break;
                            shuffle_discard_into_draw(s);
                        }
                        if (s.player.draw.count == 0) break;
                        popped[pcnt++] = s.player.draw.pop_front();
                    }
                    for (int k = 0; k < pcnt && !s.done && s.player.hp > 0; ++k) {
                        const TargetType ptgt = get_effective_card_target(popped[k], get_card_meta(popped[k].id));
                        int rt = (ptgt == TT_ANY_ENEMY) ? pick_random_alive_enemy(s) : 0;
                        execute_card_play(s, popped[k], rt >= 0 ? rt : 0, true, false, calc_auto_play_x(s, popped[k]), depth + 1);
                    }
                }
                break;
            }
            case CardId::COLOSSUS: {
                do_card_block(base_blk);
                apply_power_ex(s, s.player.powers, PowerId::COLOSSUS_POWER, magic, true, false, depth);
                break;
            }
            case CardId::DOMINATE: {
                if (!target_ti_died && s.enemies[ti].alive) {
                    apply_power_ex(s, s.enemies[ti].powers, PowerId::VULNERABLE_POWER, magic, true, false, depth);
                    int16_t v = s.enemies[ti].powers.get(PowerId::VULNERABLE_POWER);
                    if (v > 0) apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, v, true, false, depth);
                }
                break;
            }
            case CardId::DRUM_OF_BATTLE: {
                draw_cards(s, base_blk, false, depth + 1);
                break;
            }
            case CardId::EVIL_EYE: {
                int times = s.player.exhausted_this_turn ? 2 : 1;
                for (int k = 0; k < times; ++k) do_card_block(base_blk);
                break;
            }
            case CardId::EXPECT_A_FIGHT: {
                do_card_block(base_blk);
                for (int i = 0; i < s.player.hand.count; ++i) {
                    const CardInstance& hc = s.player.hand.cards[i];
                    const CardMeta hm = get_card_meta(hc.id);
                    if (get_effective_card_type(hc, hm) == CT_ATTACK && !(hm.meta_flags & CMF_XCOST)) {
                        s.player.hand.cards[i].cost_delta_until_played =
                            static_cast<int8_t>(s.player.hand.cards[i].cost_delta_until_played - magic);
                    }
                }
                break;
            }
            case CardId::FLAME_BARRIER: {
                do_card_block(base_blk);
                apply_power_ex(s, s.player.powers, PowerId::FLAME_BARRIER_POWER, magic, true, false, depth);
                break;
            }
            case CardId::FORGOTTEN_RITUAL: {
                if (s.player.exhausted_this_turn) {
                    s.player.energy = static_cast<int8_t>(std::min<int>(99, s.player.energy + magic));
                }
                break;
            }
            case CardId::HAVOC: {
                if (depth < 8) {
                    if (s.player.draw.count == 0 && s.player.discard.count > 0)
                        shuffle_discard_into_draw(s);
                    if (s.player.draw.count > 0) {
                        CardInstance top = s.player.draw.pop_front();
                        const TargetType tt = get_effective_card_target(top, get_card_meta(top.id));
                        int rt = (tt == TT_ANY_ENEMY) ? pick_random_alive_enemy(s) : 0;
                        execute_card_play(s, top, rt >= 0 ? rt : 0, true, /*force_exhaust=*/true, calc_auto_play_x(s, top), depth + 1);
                    }
                }
                break;
            }
            case CardId::INFERNAL_BLADE: {
                CardId gen_id = kIroncladAttackCards[s.combat_rng.next_int(kNumIroncladAttacks)];
                CardInstance gen = make_generated_card(s, gen_id, /*free_this_turn=*/true);
                if (s.player.hand.count < MAX_HAND) s.player.hand.push_back(gen);
                else s.player.discard.push_back(gen);
                break;
            }
            case CardId::NOT_YET: {
                heal_player(s, magic);
                break;
            }
            case CardId::OFFERING: {
                deal_damage_to_player(s, base_dmg, true, false, nullptr, &rupture_deferred);
                if (s.player.hp > 0) {
                    s.player.energy = static_cast<int8_t>(std::min<int>(99, s.player.energy + base_blk));
                    draw_cards(s, magic, false, depth + 1);
                }
                break;
            }
            case CardId::ONE_TWO_PUNCH: {
                apply_power_ex(s, s.player.powers, PowerId::ONE_TWO_PUNCH_POWER, magic, true, false, depth);
                break;
            }
            case CardId::PRIMAL_FORCE: {
                for (int i = 0; i < s.player.hand.count; ++i) {
                    const CardInstance& hc = s.player.hand.cards[i];
                    if (get_effective_card_type(hc, get_card_meta(hc.id)) == CT_ATTACK) {
                        CardInstance rock{};
                        rock.id = CardId::GIANT_ROCK;
                        rock.sort_key = s.next_sort_key++;
                        rock.cost_override = -1;
                        rock.flags = upg ? CF_UPGRADED : CF_NONE;
                        s.player.hand.cards[i] = rock;
                    }
                }
                break;
            }
            case CardId::RAGE: {
                apply_power_ex(s, s.player.powers, PowerId::RAGE_POWER, magic, true, false, depth);
                break;
            }
            case CardId::SECOND_WIND: {
                uint16_t snap_sk[MAX_HAND];
                int snap_cnt = 0;
                for (int i = 0; i < s.player.hand.count; ++i) {
                    const CardInstance& hc = s.player.hand.cards[i];
                    if (get_effective_card_type(hc, get_card_meta(hc.id)) != CT_ATTACK) {
                        snap_sk[snap_cnt++] = hc.sort_key;
                    }
                }
                for (int k = 0; k < snap_cnt; ++k) {
                    int pos = -1;
                    for (int hi = 0; hi < s.player.hand.count; ++hi) {
                        if (s.player.hand.cards[hi].sort_key == snap_sk[k]) { pos = hi; break; }
                    }
                    if (pos >= 0) {
                        CardInstance ex = s.player.hand.remove_at(pos);
                        exhaust_card(s, ex, false, depth + 1);
                        do_card_block(base_blk);
                    }
                }
                break;
            }
            case CardId::SHRUG_IT_OFF: {
                do_card_block(base_blk);
                draw_cards(s, magic, false, depth + 1);
                break;
            }
            case CardId::STOKE: {
                uint16_t snap_sk[MAX_HAND];
                int cnt = s.player.hand.count;
                for (int k = 0; k < cnt; ++k) snap_sk[k] = s.player.hand.cards[k].sort_key;
                int ex_cnt = 0;
                for (int k = 0; k < cnt; ++k) {
                    int pos = -1;
                    for (int hi = 0; hi < s.player.hand.count; ++hi) {
                        if (s.player.hand.cards[hi].sort_key == snap_sk[k]) { pos = hi; break; }
                    }
                    if (pos >= 0) {
                        CardInstance ex = s.player.hand.remove_at(pos);
                        exhaust_card(s, ex, false, depth + 1);
                        ex_cnt++;
                    }
                }
                for (int k = 0; k < ex_cnt; ++k) {
                    CardId gen_id = get_ironclad_generatable_card(s.combat_rng.next_int(kNumIroncladGeneratable));
                    CardInstance gen = make_generated_card(s, gen_id, /*free_this_turn=*/false);
                    if (upg) upgrade_card_in_place(gen);
                    if (s.player.hand.count < MAX_HAND) s.player.hand.push_back(gen);
                    else s.player.discard.push_back(gen);
                }
                break;
            }
            case CardId::TAUNT: {
                do_card_block(base_blk);
                if (s.enemies[ti].alive)
                    apply_power_ex(s, s.enemies[ti].powers, PowerId::VULNERABLE_POWER, magic, true, false, depth);
                break;
            }
            case CardId::TREMBLE: {
                if (s.enemies[ti].alive)
                    apply_power_ex(s, s.enemies[ti].powers, PowerId::VULNERABLE_POWER, magic, true, false, depth);
                break;
            }
            case CardId::TRUE_GRIT: {
                do_card_block(base_blk);
                if (s.player.hand.count > 0) {
                    if (upg) {
                        if (is_auto_play || rep < play_count - 1) {
                            CardInstance ex = s.player.hand.remove_at(0);
                            exhaust_card(s, ex, false, depth + 1);
                        } else {
                            s.choice.mode = CHOICE_EXHAUST_HAND;
                            s.choice.pending_draw = 0;
                            s.choice.pending_str = 0;
                            s.choice.pending_exhaust = should_exhaust ? 1 : 0;
                            s.choice.pending_rupture_str = rupture_deferred;
                            s.choice.pending_card = c;
                            s.choice.num_candidates = s.player.hand.count;
                            for (uint8_t k = 0; k < s.choice.num_candidates; ++k) s.choice.candidates[k] = k;
                            entered_choice = true;
                        }
                    } else {
                        int pick = s.card_select_rng.next_int(s.player.hand.count);
                        CardInstance ex = s.player.hand.remove_at(pick);
                        exhaust_card(s, ex, false, depth + 1);
                    }
                }
                break;
            }

            // ---------- Powers ----------
            case CardId::AGGRESSION:
                apply_power_ex(s, s.player.powers, PowerId::AGGRESSION_POWER, magic, true, false, depth);
                break;
            case CardId::BARRICADE:
                apply_power_ex(s, s.player.powers, PowerId::BARRICADE_POWER, 1, true, false, depth);
                break;
            case CardId::CORRUPTION:
                apply_power_ex(s, s.player.powers, PowerId::CORRUPTION_POWER, 1, true, false, depth);
                break;
            case CardId::CRIMSON_MANTLE:
                apply_power_ex(s, s.player.powers, PowerId::CRIMSON_MANTLE_POWER, magic, true, false, depth);
                s.player.crimson_self_dmg++;
                break;
            case CardId::CRUELTY:
                apply_power_ex(s, s.player.powers, PowerId::CRUELTY_POWER, magic, true, false, depth);
                break;
            case CardId::DARK_EMBRACE:
                apply_power_ex(s, s.player.powers, PowerId::DARK_EMBRACE_POWER, magic, true, false, depth);
                break;
            case CardId::DEMON_FORM:
                apply_power_ex(s, s.player.powers, PowerId::DEMON_FORM_POWER, magic, true, false, depth);
                break;
            case CardId::FEEL_NO_PAIN:
                apply_power_ex(s, s.player.powers, PowerId::FEEL_NO_PAIN_POWER, magic, true, false, depth);
                break;
            case CardId::HELLRAISER:
                apply_power_ex(s, s.player.powers, PowerId::HELLRAISER_POWER, 1, true, false, depth);
                break;
            case CardId::INFERNO:
                apply_power_ex(s, s.player.powers, PowerId::INFERNO_POWER, magic, true, false, depth);
                s.player.inferno_self_dmg++;
                break;
            case CardId::INFLAME:
                apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, magic, true, false, depth);
                break;
            case CardId::JUGGERNAUT:
                apply_power_ex(s, s.player.powers, PowerId::JUGGERNAUT_POWER, magic, true, false, depth);
                break;
            case CardId::JUGGLING:
                apply_power_ex(s, s.player.powers, PowerId::JUGGLING_POWER, magic, true, false, depth);
                s.player.juggling_attacks = static_cast<uint8_t>(s.player.attacks_played_turn);
                break;
            case CardId::PYRE:
                apply_power_ex(s, s.player.powers, PowerId::PYRE_POWER, magic, true, false, depth);
                break;
            case CardId::RUPTURE:
                apply_power_ex(s, s.player.powers, PowerId::RUPTURE_POWER, magic, true, false, depth);
                break;
            case CardId::STAMPEDE:
                apply_power_ex(s, s.player.powers, PowerId::STAMPEDE_POWER, magic, true, false, depth);
                break;
            case CardId::STONE_ARMOR:
                apply_power_ex(s, s.player.powers, PowerId::PLATING_POWER, magic, true, false, depth);
                break;
            case CardId::UNMOVABLE:
                apply_power_ex(s, s.player.powers, PowerId::UNMOVABLE_POWER, magic, true, false, depth);
                break;
            case CardId::VICIOUS:
                apply_power_ex(s, s.player.powers, PowerId::VICIOUS_POWER, magic, true, false, depth);
                break;

            // ---------- Singleplayer Colorless Cards (54) ----------
            case CardId::ALCHEMIZE: {
                // Exact sts2.dll Alchemize: procure 1 random in-combat potion into first empty slot (respects Sozu + BeltBuckle!)
                if (!(s.player.relic_mask2 & RF2_SOZU)) {
                    const int n_slots = std::min<int>(s.player.potion_slots, MAX_POTIONS);
                    for (int sl = 0; sl < n_slots; ++sl) {
                        if (s.player.potions[sl] == PotionId::NONE) {
                            s.player.potions[sl] = roll_combat_potion(s);
                            s.player.potion_costs[sl] = 0.0f;
                            sync_potions_held_and_belt_buckle(s);
                            break;
                        }
                    }
                }
                break;
            }
            case CardId::HIDDEN_GEM: {
                // Exact sts2.dll HiddenGem: pick 1 random playable Attack/Skill/Power in draw pile with BaseReplayCount < 1 -> +2 (+3 upg) Replay
                int cands[MAX_PILE];
                int nc = 0;
                for (int i = 0; i < s.player.draw.count; ++i) {
                    const CardInstance& dc = s.player.draw.cards[i];
                    const CardMeta dm = get_card_meta(dc.id);
                    if (dm.type != CT_ATTACK && dm.type != CT_SKILL && dm.type != CT_POWER) continue;
                    if (dm.target == TT_NONE) continue;
                    if (((dc.enchant_flags & CEF_REPLAY_MASK) >> CEF_REPLAY_SHIFT) >= 1) continue;
                    cands[nc++] = i;
                }
                if (nc > 0) {
                    int pick = cands[s.card_select_rng.next_int(nc)];
                    uint8_t add_r = upg ? 3u : 2u;
                    uint8_t cur_r = (s.player.draw.cards[pick].enchant_flags & CEF_REPLAY_MASK) >> CEF_REPLAY_SHIFT;
                    uint8_t next_r = static_cast<uint8_t>(std::min<int>(7, static_cast<int>(cur_r) + static_cast<int>(add_r)));
                    s.player.draw.cards[pick].enchant_flags = static_cast<uint8_t>(
                        (s.player.draw.cards[pick].enchant_flags & ~CEF_REPLAY_MASK) | (next_r << CEF_REPLAY_SHIFT));
                }
                break;
            }

            case CardId::ANOINTED: {
                int rare_idx[MAX_PILE];
                int rcnt = 0;
                for (int i = 0; i < s.player.draw.count; ++i) {
                    if (is_rare_card(s.player.draw.cards[i].id)) rare_idx[rcnt++] = i;
                }
                if (rcnt > 0) {
                    s.card_select_rng.unstable_shuffle(rare_idx, rcnt);
                    int take = std::min<int>(rcnt, MAX_HAND - s.player.hand.count);
                    if (take > 0) {
                        std::sort(rare_idx, rare_idx + take, std::greater<int>());
                        for (int k = 0; k < take; ++k) {
                            s.player.hand.push_back(s.player.draw.remove_at(rare_idx[k]));
                        }
                    }
                }
                break;
            }
            case CardId::AUTOMATION: {
                bool found = false;
                for (int pk = 0; pk < s.player.powers.count; ++pk) {
                    if (s.player.powers.slots[pk].id == PowerId::AUTOMATION_POWER) {
                        s.player.powers.slots[pk].amount = static_cast<int16_t>(s.player.powers.slots[pk].amount + magic);
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    s.player.powers.set(PowerId::AUTOMATION_POWER, magic);
                    for (int pk = 0; pk < s.player.powers.count; ++pk) {
                        if (s.player.powers.slots[pk].id == PowerId::AUTOMATION_POWER) {
                            s.player.powers.slots[pk].skip_next_tick = 10;
                            break;
                        }
                    }
                }
                break;
            }
            case CardId::BEAT_DOWN: {
                if (depth < 8) {
                    int atk_idx[MAX_PILE];
                    int acnt = 0;
                    for (int i = 0; i < s.player.discard.count; ++i) {
                        const CardInstance& dc = s.player.discard.cards[i];
                        const CardMeta dm = get_card_meta(dc.id);
                        const CardType dt = get_effective_card_type(dc, dm);
                        if (dt == CT_ATTACK && is_card_playable_type(dc.id, dt)) atk_idx[acnt++] = i;
                    }
                    if (acnt > 0) {
                        s.card_select_rng.unstable_shuffle(atk_idx, acnt);
                        int take = std::min<int>(magic, acnt);
                        std::sort(atk_idx, atk_idx + take, std::greater<int>());
                        CardInstance to_play[8];
                        int pcnt = 0;
                        for (int k = 0; k < take && pcnt < 8; ++k) {
                            to_play[pcnt++] = s.player.discard.remove_at(atk_idx[k]);
                        }
                        for (int k = 0; k < pcnt && !s.done && s.player.hp > 0; ++k) {
                            const TargetType tt = get_effective_card_target(to_play[k], get_card_meta(to_play[k].id));
                            int rt = (tt == TT_ANY_ENEMY) ? pick_random_alive_enemy(s) : 0;
                            if (rt >= 0) execute_card_play(s, to_play[k], rt, true, false, calc_auto_play_x(s, to_play[k]), depth + 1);
                            else s.player.discard.push_back(to_play[k]);
                        }
                    }
                }
                break;
            }
            case CardId::BOLAS:
            case CardId::THRUMMING_HATCHET: {
                do_single_atk(ti, base_dmg);
                c.misc = 1; // Marks card played this turn so BeforeHandDraw returns it to Hand!
                break;
            }
            case CardId::CALAMITY:
                apply_power_ex(s, s.player.powers, PowerId::CALAMITY_POWER, magic, true, false, depth);
                break;

            case CardId::CATASTROPHE: {
                if (depth < 8) {
                    for (int k = 0; k < magic && !s.done && s.player.hp > 0 && s.player.draw.count > 0; ++k) {
                        int play_idx[MAX_PILE];
                        int pcnt = 0;
                        for (int i = 0; i < s.player.draw.count; ++i) {
                            const CardInstance& dc = s.player.draw.cards[i];
                            const CardType dt = get_effective_card_type(dc, get_card_meta(dc.id));
                            if (is_card_playable_type(dc.id, dt))
                                play_idx[pcnt++] = i;
                        }
                        int pick = (pcnt > 0)
                            ? play_idx[s.card_select_rng.next_int(pcnt)]
                            : s.card_select_rng.next_int(s.player.draw.count);
                        CardInstance ac = s.player.draw.remove_at(pick);
                        const TargetType atgt = get_effective_card_target(ac, get_card_meta(ac.id));
                        int rt = (atgt == TT_ANY_ENEMY) ? pick_random_alive_enemy(s) : 0;
                        if (rt >= 0) execute_card_play(s, ac, rt, true, false, calc_auto_play_x(s, ac), depth + 1);
                        else s.player.discard.push_back(ac);
                    }
                }
                break;
            }
            case CardId::DARK_SHACKLES: {
                if (!target_ti_died && s.enemies[ti].alive) {
                    apply_power_ex(s, s.enemies[ti].powers, PowerId::DARK_SHACKLES_POWER, magic, true, false, depth);
                }
                break;
            }
            case CardId::DISCOVERY: {
                if (is_auto_play || rep < play_count - 1) {
                    CardId gen_id = get_ironclad_generatable_card(s.combat_rng.next_int(kNumIroncladGeneratable));
                    CardInstance gen = make_generated_card(s, gen_id, /*free_this_turn=*/true);
                    if (s.player.hand.count < MAX_HAND) s.player.hand.push_back(gen);
                    else s.player.discard.push_back(gen);
                } else {
                    s.choice = ChoiceState{};
                    s.choice.mode = CHOICE_DISCOVER_CARD;
                    s.choice.pending_draw = 0; // 0 = free this turn
                    s.choice.pending_exhaust = should_exhaust ? 2 : 0; // bit0=upgrade picked(0), bit1=pending_card exhausts
                    s.choice.pending_rupture_str = rupture_deferred;
                    s.choice.pending_card = c;
                    int picked = 0;
                    for (int tries = 0; tries < 64 && picked < 3; ++tries) {
                        CardId cand = get_ironclad_generatable_card(s.combat_rng.next_int(kNumIroncladGeneratable));
                        bool dup = false;
                        for (int j = 0; j < picked; ++j) if (s.choice.discover_ids[j] == cand) { dup = true; break; }
                        if (!dup) s.choice.discover_ids[picked++] = cand;
                    }
                    s.choice.num_candidates = 3;
                    for (uint8_t k = 0; k < 3; ++k) s.choice.candidates[k] = k;
                    entered_choice = true;
                }
                break;
            }
            case CardId::DRAMATIC_ENTRANCE: {
                do_aoe_atk(base_dmg, 1);
                break;
            }
            case CardId::ENTROPY:
                apply_power_ex(s, s.player.powers, PowerId::ENTROPY_POWER, magic, true, false, depth);
                break;

            case CardId::EQUILIBRIUM: {
                do_card_block(base_blk);
                apply_power_ex(s, s.player.powers, PowerId::RETAIN_HAND_POWER, magic, true, false, depth);
                break;
            }
            case CardId::ETERNAL_ARMOR:
                apply_power_ex(s, s.player.powers, PowerId::PLATING_POWER, magic, true, false, depth);
                break;

            case CardId::FASTEN:
                apply_power_ex(s, s.player.powers, PowerId::FASTEN_POWER, magic, true, false, depth);
                break;

            case CardId::FINESSE: {
                do_card_block(base_blk);
                draw_cards(s, magic, false, depth + 1);
                break;
            }
            case CardId::FISTICUFFS: {
                if (ti >= 0 && ti < s.num_enemies && s.enemies[ti].alive) {
                    int32_t actual_tot = 0;
                    do_single_atk(ti, base_dmg, &actual_tot);
                    if (s.player.hp > 0 && actual_tot > 0) do_card_block(actual_tot);
                }
                break;
            }
            case CardId::FLASH_OF_STEEL: {
                do_single_atk(ti, base_dmg);
                draw_cards(s, magic, false, depth + 1);
                break;
            }
            case CardId::GOLD_AXE: {
                do_single_atk(ti, std::max<int32_t>(c.misc, static_cast<int32_t>(cards_combat_before)));
                break;
            }
            case CardId::HAND_OF_GREED: {
                bool killed = do_single_atk(ti, base_dmg);
                if (killed) {
                    s.hand_of_greed_gold = static_cast<uint16_t>(std::min<int32_t>(60000, static_cast<int32_t>(s.hand_of_greed_gold) + magic));
                }
                break;
            }
            case CardId::DINGY_DAGGER: {
                do_single_atk(ti, dingy_dagger_damage(c));
                break;
            }
            case CardId::ULTIMATE_STRIKE:
            case CardId::BYRD_SWOOP:
            case CardId::CLASH:
            case CardId::DIVINE_SHOT:
            case CardId::PROTECTOR: {
                do_single_atk(ti, base_dmg);
                break;
            }
            case CardId::MAD_SCIENCE: {
                if ((c.misc & 0x4000) == 0) {
                    do_single_atk(ti, base_dmg);
                } else {
                    const int32_t val = c.misc & 0xFF;
                    const int mtype = (c.misc >> 8) & 0x3;
                    const int rider = (c.misc >> 10) & 0xF;
                    if (mtype == 1) {
                        const int hits = (rider == 2) ? 3 : 1; // Violence = 3 hits
                        for (int h = 0; h < hits && !s.done && !target_ti_died; ++h)
                            do_single_atk(ti, val);
                    } else if (mtype == 2) {
                        do_card_block(val);
                    } else if (mtype == 3) {
                        if (rider == 7) { // Expertise: +2 Str, +2 Dex
                            apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, 2, true, false, depth);
                            apply_power_ex(s, s.player.powers, PowerId::DEXTERITY_POWER, 2, true, false, depth);
                        } else if (rider == 8) {
                            apply_power_ex(s, s.player.powers, PowerId::CURIOUS_POWER, 1, true, false, depth);
                        } else if (rider == 9) {
                            apply_power_ex(s, s.player.powers, PowerId::IMPROVEMENT_POWER, 1, true, false, depth);
                        }
                    }
                    if (!s.done && mtype != 3) {
                        if (rider == 1 && mtype == 1 && !target_ti_died && s.enemies[ti].alive) { // Sapping: 2 Weak, 2 Vuln
                            apply_power_ex(s, s.enemies[ti].powers, PowerId::WEAK_POWER, 2, true, false, depth);
                            apply_power_ex(s, s.enemies[ti].powers, PowerId::VULNERABLE_POWER, 2, true, false, depth);
                        } else if (rider == 3 && mtype == 1 && !target_ti_died && s.enemies[ti].alive) { // Choking: Strangle(6)
                            apply_power_ex(s, s.enemies[ti].powers, PowerId::STRANGLE_POWER, 6, true, false, depth);
                        } else if (rider == 4) { // Energized: +2 Energy
                            s.player.energy = static_cast<int8_t>(std::min<int32_t>(99, s.player.energy + 2));
                        } else if (rider == 5) { // Wisdom: Draw 3
                            draw_cards(s, 3, false, depth + 1);
                        } else if (rider == 6) { // Chaos: 1 random free generatable Ironclad card
                            CardId gen_id = get_ironclad_generatable_card(s.combat_rng.next_int(kNumIroncladGeneratable));
                            CardInstance gen = make_generated_card(s, gen_id, /*free_this_turn=*/true);
                            if (s.player.hand.count < MAX_HAND) s.player.hand.push_back(gen);
                            else s.player.discard.push_back(gen);
                        }
                    }
                }
                break;
            }
            case CardId::IMPATIENCE: {
                bool has_atk = false;
                for (int i = 0; i < s.player.hand.count; ++i) {
                    const CardInstance& hc = s.player.hand.cards[i];
                    if (get_effective_card_type(hc, get_card_meta(hc.id)) == CT_ATTACK) { has_atk = true; break; }
                }
                if (!has_atk) draw_cards(s, magic, false, depth + 1);
                break;
            }
            case CardId::JACK_OF_ALL_TRADES: {
                CardId picked_ids[4] = {};
                int np = 0;
                for (int k = 0; k < magic && k < 4; ++k) {
                    CardId gen_id = CardId::FINESSE;
                    for (int t = 0; t < 24; ++t) {
                        CardId cand = kColorlessGeneratableCards[s.combat_rng.next_int(kNumColorlessGeneratable)];
                        if (cand == CardId::JACK_OF_ALL_TRADES) continue;
                        bool dup = false;
                        for (int j = 0; j < np; ++j) if (picked_ids[j] == cand) { dup = true; break; }
                        if (!dup) { gen_id = cand; break; }
                    }
                    picked_ids[np++] = gen_id;
                    CardInstance gen = make_generated_card(s, gen_id, /*free_this_turn=*/false);
                    if (s.player.hand.count < MAX_HAND) s.player.hand.push_back(gen);
                    else s.player.discard.push_back(gen);
                }
                break;
            }
            case CardId::JACKPOT: {
                do_single_atk(ti, base_dmg);
                for (int k = 0; k < magic; ++k) {
                    CardId gen_id = kIroncladZeroCostCards[s.combat_rng.next_int(kNumIroncladZeroCost)];
                    CardInstance gen = make_generated_card(s, gen_id, /*free_this_turn=*/false);
                    if (upg) upgrade_card_in_place(gen);
                    if (s.player.hand.count < MAX_HAND) s.player.hand.push_back(gen);
                    else s.player.discard.push_back(gen);
                }
                break;
            }
            case CardId::MASTER_OF_STRATEGY: {
                draw_cards(s, magic, false, depth + 1);
                break;
            }
            case CardId::MAYHEM:
                apply_power_ex(s, s.player.powers, PowerId::MAYHEM_POWER, magic, true, false, depth);
                break;

            case CardId::MIND_BLAST: {
                do_single_atk(ti, static_cast<int32_t>(s.player.draw.count));
                break;
            }
            case CardId::MY_SHINIES: {
                // Exact sts2.dll v0.114.0 MyShinies: 2/3 dmg, hits = 1 + Gold / 25!
                int ms_hits = ts_hits(1 + (static_cast<int>(s.player.seal_gold_charges) * 3) / 25);
                for (int h = 0; h < ms_hits && !target_ti_died && s.enemies[ti].alive; ++h)
                    do_single_atk(ti, base_dmg);
                break;
            }
            case CardId::PECK: {
                int pk_hits = ts_hits(magic);
                for (int h = 0; h < pk_hits && !target_ti_died && s.enemies[ti].alive; ++h)
                    do_single_atk(ti, base_dmg);
                break;
            }
            case CardId::NOSTALGIA:
                apply_power_ex(s, s.player.powers, PowerId::NOSTALGIA_POWER, magic, true, false, depth);
                break;

            case CardId::OMNISLICE: {
                if (ti >= 0 && ti < s.num_enemies && s.enemies[ti].alive) {
                    int32_t actual_tot = 0;
                    do_single_atk(ti, base_dmg, &actual_tot);
                    if (actual_tot > 0 && !s.done) {
                        int snap_n = std::min<int>(s.num_enemies, MAX_ENEMIES);
                        uint8_t snap_tm[MAX_ENEMIES] = {};
                        for (int i = 0; i < snap_n; ++i) {
                            if (i != ti && s.enemies[i].alive) snap_tm[i] = 1;
                        }
                        for (int i = 0; i < snap_n && !s.done; ++i) {
                            if (snap_tm[i] && s.enemies[i].alive && s.player.hp > 0) {
                                int16_t thorns = s.enemies[i].powers.get(PowerId::THORNS_POWER);
                                if (thorns > 0) {
                                    deal_damage_to_player(s, thorns, false, false, nullptr, nullptr);
                                    if (s.player.hp <= 0 || !s.enemies[i].alive) continue;
                                }
                                deal_damage_to_enemy_ex(s, i, actual_tot, /*is_attack=*/true);
                            }
                        }
                    }
                }
                break;
            }
            case CardId::PANACHE: {
                bool found = false;
                for (int pk = 0; pk < s.player.powers.count; ++pk) {
                    if (s.player.powers.slots[pk].id == PowerId::PANACHE_POWER) {
                        s.player.powers.slots[pk].amount = static_cast<int16_t>(s.player.powers.slots[pk].amount + magic);
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    s.player.powers.set(PowerId::PANACHE_POWER, magic);
                    for (int pk = 0; pk < s.player.powers.count; ++pk) {
                        if (s.player.powers.slots[pk].id == PowerId::PANACHE_POWER) {
                            s.player.powers.slots[pk].skip_next_tick = 5;
                            break;
                        }
                    }
                }
                break;
            }
            case CardId::PANIC_BUTTON: {
                do_card_block(base_blk);
                apply_power_ex(s, s.player.powers, PowerId::NO_BLOCK_POWER, magic, true, false, depth);
                break;
            }
            case CardId::PREP_TIME:
                apply_power_ex(s, s.player.powers, PowerId::PREP_TIME_POWER, magic, true, false, depth);
                break;

            case CardId::PRODUCTION: {
                s.player.energy = static_cast<int8_t>(std::min<int>(99, s.player.energy + magic));
                break;
            }
            case CardId::PROLONG: {
                if (s.player.block > 0) {
                    apply_power_ex(s, s.player.powers, PowerId::BLOCK_NEXT_TURN_POWER, s.player.block, true, false, depth);
                }
                break;
            }
            case CardId::PROWESS: {
                apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, magic, true, false, depth);
                apply_power_ex(s, s.player.powers, PowerId::DEXTERITY_POWER, magic, true, false, depth);
                break;
            }
            case CardId::PURITY: {
                if (s.player.hand.count > 0) {
                    const int max_picks = std::max<int>(1, magic); // 3 base, 5 upgraded
                    if (is_auto_play || rep < play_count - 1) {
                        int exhausted = 0;
                        for (int k = 0; k < max_picks && s.player.hand.count > 0; ++k) {
                            int pick = -1;
                            for (int i = 0; i < s.player.hand.count; ++i) {
                                CardType ht = get_effective_card_type(s.player.hand.cards[i], get_card_meta(s.player.hand.cards[i].id));
                                if (ht == CT_STATUS || ht == CT_CURSE) { pick = i; break; }
                            }
                            if (pick < 0) break;
                            CardInstance ex = s.player.hand.remove_at(pick);
                            exhaust_card(s, ex, false, depth + 1);
                            exhausted++;
                            if (check_combat_end(s)) break;
                        }
                        if (exhausted == 0 && s.player.hand.count > 0 && !s.done) {
                            CardInstance ex = s.player.hand.remove_at(0);
                            exhaust_card(s, ex, false, depth + 1);
                        }
                    } else {
                        // Multi-select up to 3 (5 upgraded) hand cards, with 0xFF Done sentinel!
                        // Reuses CHOICE_ASHWATER_EXHAUST with pending_str = max_picks and pending_card = c!
                        s.choice = ChoiceState{};
                        s.choice.mode = CHOICE_ASHWATER_EXHAUST;
                        const uint8_t lim = std::min<uint8_t>(s.player.hand.count, MAX_HAND);
                        s.choice.pending_draw = lim; // eligible hand prefix (DarkEmbrace isolation!)
                        s.choice.pending_str = static_cast<uint8_t>(max_picks);
                        s.choice.pending_exhaust = should_exhaust ? 1 : 0;
                        s.choice.pending_rupture_str = rupture_deferred;
                        s.choice.pending_card = c;
                        for (uint8_t k = 0; k < lim; ++k) s.choice.candidates[k] = k;
                        s.choice.candidates[lim] = 0xFF; // Done sentinel (exhaust 0..max_picks cards)
                        s.choice.num_candidates = static_cast<uint8_t>(lim + 1);
                        entered_choice = true;
                    }
                }
                break;
            }
            case CardId::REND: {
                int debuffs = 0;
                const auto& epm = s.enemies[ti].powers;
                for (int pk = 0; pk < epm.count; ++pk) {
                    PowerId pid = epm.slots[pk].id;
                    int16_t amt = epm.slots[pk].amount;
                    if (pid == PowerId::MANGLE_POWER || pid == PowerId::DARK_SHACKLES_POWER) continue;
                    if ((is_debuff_power(pid) && amt != 0) ||
                        ((pid == PowerId::STRENGTH_POWER || pid == PowerId::DEXTERITY_POWER) && amt < 0)) {
                        debuffs++;
                    }
                }
                do_single_atk(ti, base_dmg + magic * debuffs);
                break;
            }
            case CardId::RESTLESSNESS: {
                if (s.player.hand.count == 0) {
                    draw_cards(s, magic, false, depth + 1);
                    s.player.energy = static_cast<int8_t>(std::min<int>(99, s.player.energy + magic));
                }
                break;
            }
            case CardId::ROLLING_BOULDER: {
                bool found = false;
                for (int pk = 0; pk < s.player.powers.count; ++pk) {
                    if (s.player.powers.slots[pk].id == PowerId::ROLLING_BOULDER_POWER) {
                        s.player.powers.slots[pk].amount = static_cast<int16_t>(s.player.powers.slots[pk].amount + magic);
                        s.player.powers.slots[pk]._pad = static_cast<uint8_t>(std::min<int>(250, s.player.powers.slots[pk]._pad + 5));
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    s.player.powers.set(PowerId::ROLLING_BOULDER_POWER, magic);
                    for (int pk = 0; pk < s.player.powers.count; ++pk) {
                        if (s.player.powers.slots[pk].id == PowerId::ROLLING_BOULDER_POWER) {
                            s.player.powers.slots[pk]._pad = 5;
                            break;
                        }
                    }
                }
                break;
            }
            case CardId::SALVO: {
                do_single_atk(ti, base_dmg);
                apply_power_ex(s, s.player.powers, PowerId::RETAIN_HAND_POWER, magic, true, false, depth);
                break;
            }
            case CardId::SCRAWL: {
                int need = MAX_HAND - static_cast<int>(s.player.hand.count);
                if (need > 0) draw_cards(s, need, false, depth + 1);
                break;
            }
            case CardId::SECRET_TECHNIQUE: {
                if (s.player.hand.count < MAX_HAND) {
                    uint8_t cands[MAX_PILE];
                    int cnt = 0;
                    for (uint8_t i = 0; i < s.player.draw.count; ++i) {
                        const CardMeta dm = get_card_meta(s.player.draw.cards[i].id);
                        if (get_effective_card_type(s.player.draw.cards[i], dm) == CT_SKILL) cands[cnt++] = i;
                    }
                    if (cnt > 0) {
                        if (is_auto_play || rep < play_count - 1) {
                            int pick = cands[s.card_select_rng.next_int(cnt)];
                            s.player.hand.push_back(s.player.draw.remove_at(pick));
                        } else {
                            // Strictly No-S/L: sort matching draw indices canonically!
                            std::sort(cands, cands + cnt, [&](uint8_t a, uint8_t b) {
                                const CardInstance& ca = s.player.draw.cards[a];
                                const CardInstance& cb = s.player.draw.cards[b];
                                if (ca.id != cb.id) return static_cast<uint16_t>(ca.id) < static_cast<uint16_t>(cb.id);
                                uint8_t ua = (ca.flags & CF_UPGRADED) ? 1 : 0;
                                uint8_t ub = (cb.flags & CF_UPGRADED) ? 1 : 0;
                                if (ua != ub) return ua < ub;
                                int8_t coa = get_card_cost_in_combat(s, ca);
                                int8_t cob = get_card_cost_in_combat(s, cb);
                                if (coa != cob) return coa < cob;
                                if (ca.misc != cb.misc) return ca.misc < cb.misc;
                                return pack_card_enchant(ca) < pack_card_enchant(cb);
                            });
                            s.choice = ChoiceState{};
                            s.choice.mode = CHOICE_DROPLET_PRECOG;
                            s.choice.pending_exhaust = should_exhaust ? 1 : 0;
                            s.choice.pending_rupture_str = rupture_deferred;
                            s.choice.pending_card = c;
                            uint8_t lim = static_cast<uint8_t>(std::min<int>(16, cnt));
                            for (uint8_t k = 0; k < lim; ++k) s.choice.candidates[k] = cands[k];
                            s.choice.num_candidates = lim;
                            entered_choice = true;
                        }
                    }
                }
                break;
            }
            case CardId::SECRET_WEAPON: {
                if (s.player.hand.count < MAX_HAND) {
                    uint8_t cands[MAX_PILE];
                    int cnt = 0;
                    for (uint8_t i = 0; i < s.player.draw.count; ++i) {
                        const CardMeta dm = get_card_meta(s.player.draw.cards[i].id);
                        if (get_effective_card_type(s.player.draw.cards[i], dm) == CT_ATTACK) cands[cnt++] = i;
                    }
                    if (cnt > 0) {
                        if (is_auto_play || rep < play_count - 1) {
                            int pick = cands[s.card_select_rng.next_int(cnt)];
                            s.player.hand.push_back(s.player.draw.remove_at(pick));
                        } else {
                            std::sort(cands, cands + cnt, [&](uint8_t a, uint8_t b) {
                                const CardInstance& ca = s.player.draw.cards[a];
                                const CardInstance& cb = s.player.draw.cards[b];
                                if (ca.id != cb.id) return static_cast<uint16_t>(ca.id) < static_cast<uint16_t>(cb.id);
                                uint8_t ua = (ca.flags & CF_UPGRADED) ? 1 : 0;
                                uint8_t ub = (cb.flags & CF_UPGRADED) ? 1 : 0;
                                if (ua != ub) return ua < ub;
                                int8_t coa = get_card_cost_in_combat(s, ca);
                                int8_t cob = get_card_cost_in_combat(s, cb);
                                if (coa != cob) return coa < cob;
                                if (ca.misc != cb.misc) return ca.misc < cb.misc;
                                return pack_card_enchant(ca) < pack_card_enchant(cb);
                            });
                            s.choice = ChoiceState{};
                            s.choice.mode = CHOICE_DROPLET_PRECOG;
                            s.choice.pending_exhaust = should_exhaust ? 1 : 0;
                            s.choice.pending_rupture_str = rupture_deferred;
                            s.choice.pending_card = c;
                            uint8_t lim = static_cast<uint8_t>(std::min<int>(16, cnt));
                            for (uint8_t k = 0; k < lim; ++k) s.choice.candidates[k] = cands[k];
                            s.choice.num_candidates = lim;
                            entered_choice = true;
                        }
                    }
                }
                break;
            }
            case CardId::SEEKER_STRIKE: {
                do_single_atk(ti, base_dmg);
                if (!s.done && s.player.draw.count > 0 && s.player.hand.count < MAX_HAND) {
                    if (is_auto_play || rep < play_count - 1) {
                        int pick = s.card_select_rng.next_int(s.player.draw.count);
                        s.player.hand.push_back(s.player.draw.remove_at(pick));
                    } else {
                        // STS2 SeekerStrike: choose 1 of up to `magic` (3) random distinct cards from Draw Pile -> Hand!
                        uint8_t pool[MAX_PILE];
                        const int dcnt = static_cast<int>(s.player.draw.count);
                        for (int i = 0; i < dcnt; ++i) pool[i] = static_cast<uint8_t>(i);
                        const int offer = std::min<int>(std::max<int>(1, magic), dcnt);
                        for (int i = 0; i < offer; ++i) {
                            int j = i + s.card_select_rng.next_int(dcnt - i);
                            std::swap(pool[i], pool[j]);
                        }
                        // Sort offered indices canonically (strict No-S/L!)
                        std::sort(pool, pool + offer, [&](uint8_t a, uint8_t b) {
                            const CardInstance& ca = s.player.draw.cards[a];
                            const CardInstance& cb = s.player.draw.cards[b];
                            if (ca.id != cb.id) return static_cast<uint16_t>(ca.id) < static_cast<uint16_t>(cb.id);
                            uint8_t ua = (ca.flags & CF_UPGRADED) ? 1 : 0;
                            uint8_t ub = (cb.flags & CF_UPGRADED) ? 1 : 0;
                            if (ua != ub) return ua < ub;
                            int8_t coa = get_card_cost_in_combat(s, ca);
                            int8_t cob = get_card_cost_in_combat(s, cb);
                            if (coa != cob) return coa < cob;
                            if (ca.misc != cb.misc) return ca.misc < cb.misc;
                            return pack_card_enchant(ca) < pack_card_enchant(cb);
                        });
                        s.choice = ChoiceState{};
                        s.choice.mode = CHOICE_DROPLET_PRECOG;
                        s.choice.pending_exhaust = should_exhaust ? 1 : 0;
                        s.choice.pending_rupture_str = rupture_deferred;
                        s.choice.pending_card = c;
                        for (uint8_t k = 0; k < offer; ++k) s.choice.candidates[k] = pool[k];
                        s.choice.num_candidates = static_cast<uint8_t>(offer);
                        entered_choice = true;
                    }
                }
                break;
            }
            case CardId::SHOCKWAVE: {
                for (int i = 0; i < s.num_enemies; ++i) {
                    if (s.enemies[i].alive) {
                        apply_power_ex(s, s.enemies[i].powers, PowerId::WEAK_POWER, magic, true, false, depth);
                        apply_power_ex(s, s.enemies[i].powers, PowerId::VULNERABLE_POWER, magic, true, false, depth);
                    }
                }
                break;
            }
            case CardId::SPLASH: {
                if (s.player.hand.count < MAX_HAND) {
                    CardId gen_id = kIroncladAttackCards[s.combat_rng.next_int(kNumIroncladAttacks)];
                    CardInstance gen{};
                    gen.id = gen_id;
                    gen.sort_key = s.next_sort_key++;
                    gen.cost_override = -1;
                    gen.flags = CF_FREE_TURN;
                    if (get_card_meta(gen_id).meta_flags & CMF_EXHAUST) gen.flags |= CF_EXHAUST;
                    if (upg) upgrade_card_in_place(gen);
                    s.player.hand.push_back(gen);
                }
                break;
            }
            case CardId::STRATAGEM:
                apply_power_ex(s, s.player.powers, PowerId::STRATAGEM_POWER, magic, true, false, depth);
                break;

            case CardId::THE_BOMB: {
                bool found = false;
                for (int pk = 0; pk < s.player.powers.count; ++pk) {
                    if (s.player.powers.slots[pk].id == PowerId::THE_BOMB_POWER) {
                        s.player.powers.slots[pk].amount = static_cast<int16_t>(s.player.powers.slots[pk].amount + magic);
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    s.player.powers.set(PowerId::THE_BOMB_POWER, magic);
                    for (int pk = 0; pk < s.player.powers.count; ++pk) {
                        if (s.player.powers.slots[pk].id == PowerId::THE_BOMB_POWER) {
                            s.player.powers.slots[pk].skip_next_tick = 3;
                            break;
                        }
                    }
                }
                break;
            }
            case CardId::THE_GAMBIT: {
                do_card_block(base_blk);
                apply_power_ex(s, s.player.powers, PowerId::THE_GAMBIT_POWER, 1, true, false, depth);
                break;
            }
            case CardId::THINKING_AHEAD: {
                draw_cards(s, magic, false, depth + 1);
                if (s.player.hand.count > 0 && s.player.draw.count < MAX_PILE) {
                    int pick = s.player.hand.count - 1;
                    for (int i = 0; i < s.player.hand.count; ++i) {
                        CardType ht = get_card_meta(s.player.hand.cards[i].id).type;
                        if (ht == CT_STATUS || ht == CT_CURSE) { pick = i; break; }
                    }
                    CardInstance mv = s.player.hand.remove_at(pick);
                    for (int k = s.player.draw.count; k > 0; --k)
                        s.player.draw.cards[k] = s.player.draw.cards[k - 1];
                    s.player.draw.cards[0] = mv;
                    s.player.draw.count++;
                }
                break;
            }
            case CardId::ULTIMATE_DEFEND: {
                do_card_block(base_blk);
                break;
            }
            case CardId::VOLLEY: {
                int vl_hits = ts_hits(x_energy);
                for (int h = 0; h < vl_hits; ++h) {
                    int rt = pick_random_alive_enemy(s);
                    if (rt < 0) break;
                    do_single_atk(rt, base_dmg);
                }
                break;
            }

            // ---------- Singleplayer Ancient Cards (19 new) ----------
            case CardId::ABUNDANCE: {
                if (is_auto_play || rep < play_count - 1) {
                    CardId gen_id = kIroncladPowerCards[s.combat_rng.next_int(kNumIroncladPowers)];
                    CardInstance gen = make_generated_card(s, gen_id, /*free_this_turn=*/true);
                    upgrade_card_in_place(gen);
                    if (s.player.hand.count < MAX_HAND) s.player.hand.push_back(gen);
                    else s.player.discard.push_back(gen);
                } else {
                    s.choice = ChoiceState{};
                    s.choice.mode = CHOICE_DISCOVER_CARD;
                    s.choice.pending_draw = 0; // 0 = free this turn
                    s.choice.pending_exhaust = static_cast<uint8_t>(1 | (should_exhaust ? 2 : 0)); // bit0=upgrade picked(1), bit1=pending_card exhausts
                    s.choice.pending_rupture_str = rupture_deferred;
                    s.choice.pending_card = c;
                    pick_3_distinct_discover_cards(s, kIroncladPowerCards, kNumIroncladPowers, s.choice.discover_ids);
                    s.choice.num_candidates = 3;
                    for (uint8_t k = 0; k < 3; ++k) s.choice.candidates[k] = k;
                    entered_choice = true;
                }
                break;
            }
            case CardId::APOTHEOSIS: {
                for (int i = 0; i < s.player.hand.count; ++i) upgrade_card_in_place(s.player.hand.cards[i]);
                for (int i = 0; i < s.player.draw.count; ++i) upgrade_card_in_place(s.player.draw.cards[i]);
                for (int i = 0; i < s.player.discard.count; ++i) upgrade_card_in_place(s.player.discard.cards[i]);
                for (int i = 0; i < s.player.exhaust.count; ++i) upgrade_card_in_place(s.player.exhaust.cards[i]);
                break;
            }
            case CardId::APPARITION: {
                apply_power_ex(s, s.player.powers, PowerId::INTANGIBLE_POWER, magic, true, false, depth);
                break;
            }
            case CardId::BIASED_COGNITION: {
                apply_power_ex(s, s.player.powers, PowerId::FOCUS_POWER, magic, true, false, depth);
                apply_power_ex(s, s.player.powers, PowerId::BIASED_COGNITION_POWER, 1, true, false, depth);
                break;
            }
            case CardId::BRIGHTEST_FLAME: {
                s.player.energy = static_cast<int8_t>(std::min<int>(99, s.player.energy + magic));
                draw_cards(s, magic, false, depth + 1);
                s.player.max_hp = static_cast<int16_t>(std::max<int>(1, s.player.max_hp - base_dmg));
                if (s.player.hp > s.player.max_hp) s.player.hp = s.player.max_hp;
                break;
            }
            case CardId::FORBIDDEN_GRIMOIRE:
                apply_power_ex(s, s.player.powers, PowerId::FORBIDDEN_GRIMOIRE_POWER, magic, true, false, depth);
                break;
            case CardId::LOST_LUTE:
                apply_power_ex(s, s.player.powers, PowerId::LOST_LUTE_POWER, magic, true, false, depth);
                break;
            case CardId::MAUL: {
                int ml_hits = ts_hits(2);
                for (int h = 0; h < ml_hits && !target_ti_died && s.enemies[ti].alive; ++h)
                    do_single_atk(ti, base_dmg + c.misc);
                c.misc = static_cast<int16_t>(c.misc + magic);
                for (int i = 0; i < s.player.hand.count; ++i)
                    if (s.player.hand.cards[i].id == CardId::MAUL) s.player.hand.cards[i].misc = static_cast<int16_t>(s.player.hand.cards[i].misc + magic);
                for (int i = 0; i < s.player.draw.count; ++i)
                    if (s.player.draw.cards[i].id == CardId::MAUL) s.player.draw.cards[i].misc = static_cast<int16_t>(s.player.draw.cards[i].misc + magic);
                for (int i = 0; i < s.player.discard.count; ++i)
                    if (s.player.discard.cards[i].id == CardId::MAUL) s.player.discard.cards[i].misc = static_cast<int16_t>(s.player.discard.cards[i].misc + magic);
                for (int i = 0; i < s.player.exhaust.count; ++i)
                    if (s.player.exhaust.cards[i].id == CardId::MAUL) s.player.exhaust.cards[i].misc = static_cast<int16_t>(s.player.exhaust.cards[i].misc + magic);
                break;
            }
            case CardId::METEOR_SHOWER: {
                do_aoe_atk(base_dmg, 1);
                for (int i = 0; i < s.num_enemies; ++i) {
                    if (s.enemies[i].alive) {
                        apply_power_ex(s, s.enemies[i].powers, PowerId::WEAK_POWER, magic, true, false, depth);
                        apply_power_ex(s, s.enemies[i].powers, PowerId::VULNERABLE_POWER, magic, true, false, depth);
                    }
                }
                break;
            }
            case CardId::NEOWS_FURY: {
                do_single_atk(ti, base_dmg);
                int take = std::min<int>(magic, std::min<int>(s.player.discard.count, MAX_HAND - s.player.hand.count));
                for (int k = 0; k < take; ++k) {
                    int pick = s.card_select_rng.next_int(s.player.discard.count);
                    s.player.hand.push_back(s.player.discard.remove_at(pick));
                }
                break;
            }
            case CardId::QUADCAST:
                break;
            case CardId::RELAX: {
                do_card_block(base_blk);
                apply_power_ex(s, s.player.powers, PowerId::DRAW_CARDS_NEXT_TURN_POWER, magic, true, false, depth);
                apply_power_ex(s, s.player.powers, PowerId::ENERGY_NEXT_TURN_POWER, magic, true, false, depth);
                break;
            }
            case CardId::SUPPRESS: {
                do_single_atk(ti, base_dmg);
                if (!target_ti_died && s.enemies[ti].alive)
                    apply_power_ex(s, s.enemies[ti].powers, PowerId::WEAK_POWER, magic, true, false, depth);
                break;
            }
            case CardId::THE_SEALED_THRONE:
                apply_power_ex(s, s.player.powers, PowerId::THE_SEALED_THRONE_POWER, magic, true, false, depth);
                break;
            case CardId::WHISTLE: {
                do_single_atk(ti, base_dmg);
                if (!target_ti_died && s.enemies[ti].alive) {
                    s.enemies[ti].stunned = 1;
                    s.enemies[ti].flags2 |= EF2_STUN_RESUME;
                    s.enemies[ti].intent_type = INTENT_UNKNOWN;
                    s.enemies[ti].intent_dmg = 0;
                    s.enemies[ti].intent_hits = 0;
                }
                break;
            }
            case CardId::WISH: {
                if (s.player.draw.count > 0 && s.player.hand.count < MAX_HAND) {
                    if (is_auto_play || rep < play_count - 1) {
                        int pick = s.card_select_rng.next_int(s.player.draw.count);
                        s.player.hand.push_back(s.player.draw.remove_at(pick));
                    } else {
                        uint8_t idx[MAX_PILE];
                        const int dcnt = std::min<int>(s.player.draw.count, MAX_PILE);
                        for (int i = 0; i < dcnt; ++i) idx[i] = static_cast<uint8_t>(i);
                        std::sort(idx, idx + dcnt, [&](uint8_t a, uint8_t b) {
                            const CardInstance& ca = s.player.draw.cards[a];
                            const CardInstance& cb = s.player.draw.cards[b];
                            if (ca.id != cb.id) return static_cast<uint16_t>(ca.id) < static_cast<uint16_t>(cb.id);
                            if (ca.flags != cb.flags) return ca.flags < cb.flags;
                            return ca.enchant_id < cb.enchant_id;
                        });
                        s.choice = ChoiceState{};
                        s.choice.mode = CHOICE_DROPLET_PRECOG;
                        s.choice.pending_exhaust = should_exhaust ? 1 : 0;
                        s.choice.pending_rupture_str = rupture_deferred;
                        s.choice.pending_card = c;
                        const uint8_t lim = static_cast<uint8_t>(std::min<int>(MAX_CHOICE_CANDS, dcnt));
                        for (uint8_t k = 0; k < lim; ++k) s.choice.candidates[k] = idx[k];
                        s.choice.num_candidates = lim;
                        entered_choice = true;
                    }
                }
                break;
            }
            case CardId::WRAITH_FORM: {
                apply_power_ex(s, s.player.powers, PowerId::INTANGIBLE_POWER, magic, true, false, depth);
                apply_power_ex(s, s.player.powers, PowerId::WRAITH_FORM_POWER, 1, true, false, depth);
                break;
            }

            // ---------- Singleplayer Event Cards (23) ----------
            case CardId::CALTROPS:
                apply_power_ex(s, s.player.powers, PowerId::THORNS_POWER, magic, true, false, depth);
                break;

            case CardId::DISTRACTION: {
                CardId gen_id = kIroncladSkillCards[s.combat_rng.next_int(kNumIroncladSkills)];
                CardInstance gen = make_generated_card(s, gen_id, /*free_this_turn=*/true);
                if (s.player.hand.count < MAX_HAND) s.player.hand.push_back(gen);
                else s.player.discard.push_back(gen);
                break;
            }
            case CardId::DUAL_WIELD: {
                int cands[MAX_HAND];
                int cnt = 0;
                for (int i = 0; i < s.player.hand.count; ++i) {
                    CardType ht = get_card_meta(s.player.hand.cards[i].id).type;
                    if (ht == CT_ATTACK || ht == CT_POWER) cands[cnt++] = i;
                }
                if (cnt > 0) {
                    int pick = cands[s.card_select_rng.next_int(cnt)];
                    CardInstance src_c = s.player.hand.cards[pick];
                    for (int k = 0; k < magic && s.player.hand.count < MAX_HAND; ++k) {
                        CardInstance clone = src_c;
                        clone.sort_key = s.next_sort_key++;
                        s.player.hand.push_back(clone);
                    }
                }
                break;
            }
            case CardId::ENLIGHTENMENT: {
                for (int i = 0; i < s.player.hand.count; ++i) {
                    CardInstance& hc = s.player.hand.cards[i];
                    const CardMeta hm = get_card_meta(hc.id);
                    if (hm.meta_flags & CMF_XCOST) continue;
                    int8_t cur_c = get_card_cost_in_combat(s, hc);
                    if (cur_c > 1) {
                        if (upg) {
                            hc.cost_override = 1;
                            hc.cost_delta_turn = 0;
                            hc.cost_delta_until_played = 0;
                        } else {
                            hc.cost_delta_turn = static_cast<int8_t>(hc.cost_delta_turn - (cur_c - 1));
                        }
                    }
                }
                break;
            }
            case CardId::ENTRENCH: {
                // Entrench.cs: ValueProp.Unpowered | ValueProp.Move with cardSource=this ->
                // ignores Dex/Frail/NoBlock (PanicButton+Entrench works!), adds Nimble, and respects Unmovable per-turn cap + Vambrace + PaelsLegion!
                int32_t eb = static_cast<int32_t>(s.player.block) + calc_enchant_block_add(c);
                if (eb > 0) {
                    int16_t unmov = s.player.powers.get(PowerId::UNMOVABLE_POWER);
                    if (unmov > 0 && s.player.block_cards_this_turn < unmov) eb *= 2;
                    if ((s.player.relic_mask & RF_VAMBRACE) && !(s.player.relic_flags & RRF_VAMBRACE_USD)) eb *= 2;
                    if ((s.player.relic_mask2 & RF2_PAELS_LEGION) && s.player.paels_legion_cd == 0) eb *= 2;
                    gain_player_block(s, eb, true);
                    gained_card_block = true;
                }
                break;
            }
            case CardId::EXTERMINATE: {
                do_aoe_atk(base_dmg, ts_hits(magic));
                break;
            }
            case CardId::FEEDING_FRENZY: {
                apply_power_ex(s, s.player.powers, PowerId::FEEDING_FRENZY_POWER, magic, true, false, depth);
                break;
            }
            case CardId::GOD_BYRD: {
                apply_power_ex(s, s.player.powers, PowerId::GOD_BYRD_POWER, magic, true, false, depth);
                break;
            }
            case CardId::HELLO_WORLD: {
                apply_power_ex(s, s.player.powers, PowerId::HELLO_WORLD_POWER, magic, true, false, depth);
                break;
            }
            case CardId::METAMORPHOSIS: {
                for (int k = 0; k < magic && s.player.draw.count < MAX_PILE; ++k) {
                    CardId gen_id = kIroncladAttackCards[s.combat_rng.next_int(kNumIroncladAttacks)];
                    CardInstance gen{};
                    gen.id = gen_id;
                    gen.sort_key = s.next_sort_key++;
                    gen.cost_override = -1;
                    gen.flags = CF_FREE_COMBAT;
                    if (get_card_meta(gen_id).meta_flags & CMF_EXHAUST) gen.flags |= CF_EXHAUST;
                    insert_card_into_draw_random(s, gen);
                }
                break;
            }
            case CardId::MIGHTY_SHIELD: {
                do_card_block(base_blk);
                for (int k = 0; k < magic && s.player.draw.count < MAX_PILE; ++k) {
                    insert_card_into_draw_random(s, make_status_card(s, CardId::DAZED));
                }
                break;
            }
            case CardId::MIGHTY_WEAPON: {
                do_aoe_atk(base_dmg, 1);
                for (int k = 0; k < magic && s.player.draw.count < MAX_PILE; ++k) {
                    insert_card_into_draw_random(s, make_status_card(s, CardId::DAZED));
                }
                break;
            }
            case CardId::OUTMANEUVER: {
                apply_power_ex(s, s.player.powers, PowerId::ENERGY_NEXT_TURN_POWER, magic, true, false, depth);
                break;
            }
            case CardId::REBOUND: {
                do_single_atk(ti, base_dmg);
                apply_power_ex(s, s.player.powers, PowerId::REBOUND_POWER, magic, true, false, depth);
                break;
            }
            case CardId::RIP_AND_TEAR: {
                int rt_hits = ts_hits(magic);
                for (int h = 0; h < rt_hits; ++h) {
                    int rt = pick_random_alive_enemy(s);
                    if (rt < 0) break;
                    do_single_atk(rt, base_dmg);
                }
                break;
            }
            case CardId::SQUASH: {
                do_single_atk(ti, base_dmg);
                if (!target_ti_died && s.enemies[ti].alive)
                    apply_power_ex(s, s.enemies[ti].powers, PowerId::VULNERABLE_POWER, magic, true, false, depth);
                break;
            }
            case CardId::STACK: {
                do_card_block(static_cast<int32_t>(s.player.discard.count) + base_blk);
                break;
            }
            case CardId::TORIC_TOUGHNESS: {
                int32_t gained = calc_card_block(s, base_blk + calc_enchant_block_add(c), false);
                do_card_block(base_blk);
                if (gained > 0) {
                    bool found = false;
                    for (int pk = 0; pk < s.player.powers.count; ++pk) {
                        if (s.player.powers.slots[pk].id == PowerId::TORIC_TOUGHNESS_POWER) {
                            s.player.powers.slots[pk].amount = static_cast<int16_t>(std::min<int32_t>(9999, s.player.powers.slots[pk].amount + gained));
                            s.player.powers.slots[pk].skip_next_tick = static_cast<uint8_t>(magic);
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        s.player.powers.set(PowerId::TORIC_TOUGHNESS_POWER, static_cast<int16_t>(gained));
                        for (int pk = 0; pk < s.player.powers.count; ++pk) {
                            if (s.player.powers.slots[pk].id == PowerId::TORIC_TOUGHNESS_POWER) {
                                s.player.powers.slots[pk].skip_next_tick = static_cast<uint8_t>(magic);
                                break;
                            }
                        }
                    }
                }
                break;
            }

            case CardId::UNDEATH: {
                do_card_block(base_blk);
                CardInstance copy = c;
                copy.sort_key = s.next_sort_key++;
                s.player.discard.push_back(copy);
                break;
            }

            default:
                break;
        }

        // Enchantment.OnPlay (runs immediately after card OnPlay, inside each play iteration!)
        if (c.enchant_id != 0 && !entered_choice && s.player.hp > 0 && !s.done) {
            switch (static_cast<EnchantId>(c.enchant_id)) {
                case EnchantId::ADROIT:
                    do_card_block(static_cast<int32_t>(c.enchant_amt));
                    break;
                case EnchantId::CORRUPTED:
                    deal_damage_to_player(s, 2, /*unblockable=*/true, /*is_powered_attack=*/false, nullptr, &rupture_deferred);
                    break;
                case EnchantId::INKY:
                    if (meta.target == TT_ALL_ENEMY && c.id != CardId::SWORD_BOOMERANG && c.id != CardId::RIP_AND_TEAR &&
                        c.id != CardId::BEAT_DOWN && c.id != CardId::VOLLEY) {
                        for (int i = 0; i < s.num_enemies; ++i) {
                            if (s.enemies[i].alive) {
                                apply_power_ex(s, s.enemies[i].powers, PowerId::WEAK_POWER, 1, true, false, depth);
                            }
                        }
                    } else if (meta.target == TT_ANY_ENEMY && ti >= 0 && ti < s.num_enemies && !target_ti_died && s.enemies[ti].alive) {
                        apply_power_ex(s, s.enemies[ti].powers, PowerId::WEAK_POWER, 1, true, false, depth);
                    }
                    break;
                case EnchantId::MOMENTUM:
                    c.enchant_extra = static_cast<int16_t>(std::min<int32_t>(999, static_cast<int32_t>(c.enchant_extra) + static_cast<int32_t>(c.enchant_amt)));
                    break;
                case EnchantId::SOWN:
                    if (!(c.enchant_flags & CEF_USED)) {
                        s.player.energy = static_cast<int8_t>(std::min<int32_t>(99, static_cast<int32_t>(s.player.energy) + static_cast<int32_t>(c.enchant_amt)));
                    }
                    break;
                case EnchantId::SWIFT:
                    if (!(c.enchant_flags & CEF_USED) && depth < 12) {
                        draw_cards(s, static_cast<int>(c.enchant_amt), false, depth + 1);
                    }
                    break;
                default:
                    break;
            }
        }

        if (gained_card_block) {
            s.player.block_cards_this_turn++;
            if ((s.player.relic_mask2 & RF2_PAELS_LEGION) && s.player.paels_legion_cd == 0) {
                s.player.paels_legion_cd = 2;
            }
            if ((s.player.relic_mask & RF_VAMBRACE) && !(s.player.relic_flags & RRF_VAMBRACE_USD)) {
                s.player.relic_flags |= RRF_VAMBRACE_USD;
            }
        }

        // VigorPower (only consumed when an AttackCommand actually ran!) & GigantificationPower
        if (did_attack_hit && s.player.powers.get(PowerId::VIGOR_POWER) > 0) {
            s.player.powers.set(PowerId::VIGOR_POWER, 0);
        }
        if (gigant_triple) {
            int16_t gig = s.player.powers.get(PowerId::GIGANTIFICATION_POWER);
            if (gig > 0) s.player.powers.set(PowerId::GIGANTIFICATION_POWER, static_cast<int16_t>(gig - 1));
        }

        // Enchantment.AfterCardPlayed (runs BEFORE MusicBox clone so Sown/Swift/Vigorous/Glam are already disabled on the clone!)
        if (c.enchant_id != 0 && !entered_choice) {
            switch (static_cast<EnchantId>(c.enchant_id)) {
                case EnchantId::GLAM:
                case EnchantId::SOWN:
                case EnchantId::SWIFT:
                case EnchantId::VIGOROUS:
                    c.enchant_flags |= CEF_USED;
                    break;
                case EnchantId::GOOPY:
                    if (c.enchant_amt < 250) c.enchant_amt++;
                    break;
                default:
                    break;
            }
        }

        // RagePower, CalamityPower, & MusicBox: AfterCardPlayed triggers on Attacks
        if (meta.type == CT_ATTACK) {
            int16_t rage = s.player.powers.get(PowerId::RAGE_POWER);
            if (rage > 0) gain_player_block(s, rage, false);

            // Exact sts2.dll MusicBox: first Attack played each turn adds an Ethereal clone (preserving original cost!) to Hand
            if ((s.player.relic_mask2 & RF2_MUSIC_BOX) &&
                !(s.player.relic_flags2 & RRF2_MUSIC_BOX_USD) &&
                s.player.hand.count < MAX_HAND) {
                s.player.relic_flags2 |= RRF2_MUSIC_BOX_USD;
                CardInstance copy = c;
                copy.sort_key = s.next_sort_key++;
                copy.flags |= CF_ETHEREAL;
                s.player.hand.push_back(copy);
            }

            int16_t cal = s.player.powers.get(PowerId::CALAMITY_POWER);
            for (int k = 0; k < cal; ++k) {
                CardId gen_id = kIroncladAttackCards[s.combat_rng.next_int(kNumIroncladAttacks)];
                CardInstance gen = make_generated_card(s, gen_id, /*free_this_turn=*/false);
                if (s.player.hand.count < MAX_HAND) s.player.hand.push_back(gen);
                else s.player.discard.push_back(gen);
            }
        }

        // PanachePower: every 5 cards played in a single turn deals `amount` unpowered AoE damage (Panache itself excluded!)
        if (c.id != CardId::PANACHE && !s.done) {
            for (int pk = 0; pk < s.player.powers.count; ++pk) {
                if (s.player.powers.slots[pk].id == PowerId::PANACHE_POWER && s.player.powers.slots[pk].amount > 0) {
                    if (s.player.powers.slots[pk].skip_next_tick == 0) s.player.powers.slots[pk].skip_next_tick = 5;
                    s.player.powers.slots[pk].skip_next_tick--;
                    if (s.player.powers.slots[pk].skip_next_tick == 0) {
                        int16_t pdmg = s.player.powers.slots[pk].amount;
                        s.player.powers.slots[pk].skip_next_tick = 5;
                        deal_aoe_non_attack_damage(s, pdmg);
                    }
                    break;
                }
            }
        }

        // GoldAxe tracking: increment misc on all GoldAxe cards after a card finishes playing
        if (c.id == CardId::GOLD_AXE) c.misc++;
        for (int i = 0; i < s.player.hand.count; ++i)
            if (s.player.hand.cards[i].id == CardId::GOLD_AXE) s.player.hand.cards[i].misc++;
        for (int i = 0; i < s.player.draw.count; ++i)
            if (s.player.draw.cards[i].id == CardId::GOLD_AXE) s.player.draw.cards[i].misc++;
        for (int i = 0; i < s.player.discard.count; ++i)
            if (s.player.discard.cards[i].id == CardId::GOLD_AXE) s.player.discard.cards[i].misc++;

        // Deferred AfterAttack / AfterCardPlayed enemy reactions (SkittishPower & CurlUpPower fire AFTER full multi-hit card!)
        for (int i = 0; i < s.num_enemies; ++i) {
            EnemyState& e = s.enemies[i];
            if (!e.alive) continue;
            // SkittishPower (Phantasmal Gardeners): triggers ONCE per turn AFTER full card attack on unblocked damage!
            if ((e.hit_this_turn & 2) && !(e.hit_this_turn & 1)) {
                int16_t skit = e.powers.get(PowerId::SKITTISH_POWER);
                if (skit > 0) {
                    e.hit_this_turn |= 1;
                    e.block = static_cast<int16_t>(std::min<int32_t>(999, e.block + skit));
                }
            }
            // CurlUpPower: triggers AFTER full card play if enemy took HP loss!
            if (e.hit_this_turn & 4) {
                int16_t curl = e.powers.get(PowerId::CURL_UP_POWER);
                if (curl > 0) {
                    e.block = static_cast<int16_t>(std::min<int32_t>(999, e.block + curl));
                    e.powers.set(PowerId::CURL_UP_POWER, 0);
                }
            }
            e.hit_this_turn &= 1;
        }

        // Boss/Elite AfterCardPlayed reactions (run on EVERY play & replay!):
        // 1. Aeonglass WitheringPresencePower: every 6 card plays/replays -> add Wither directly to Hand!
        for (int i = 0; i < s.num_enemies; ++i) {
            if (!s.enemies[i].alive) continue;
            int16_t wp = s.enemies[i].powers.get(PowerId::WITHERING_PRESENCE_POWER);
            if (wp > 0) {
                s.player.withering_counter++;
                if (s.player.withering_counter >= wp) {
                    s.player.withering_counter = 0;
                    CardInstance wc = make_status_card(s, CardId::WITHER);
                    wc.misc = static_cast<int16_t>(s.player.aeonglass_intensity);
                    if (s.player.hand.count < MAX_HAND) s.player.hand.push_back(wc);
                    else s.player.discard.push_back(wc);
                }
                break;
            }
        }
        // 2. Test Subject EnragePower (+STR on Skill) & Infested Prism VitalSparkPower (TaintedPower on Tainted Skill!)
        if (meta.type == CT_SKILL) {
            for (int i = 0; i < s.num_enemies; ++i) {
                if (!s.enemies[i].alive) continue;
                int16_t enr = s.enemies[i].powers.get(PowerId::ENRAGE_POWER);
                if (enr > 0) apply_power(s.enemies[i].powers, PowerId::STRENGTH_POWER, enr);
                int16_t vs = s.enemies[i].powers.get(PowerId::VITAL_SPARK_POWER);
                if (vs > 0 && (c.afflictions & AFF_TAINTED) && s.player.hp > 0) {
                    apply_power(s.player.powers, PowerId::TAINTED_POWER, vs, false);
                }
            }
        }
        // 2b. GlobeHead GalvanicPower (playing a Galvanized Power deals `galv` blockable unpowered dmg, cardSource==null -> immediate Rupture!)
        if (meta.type == CT_POWER && (c.afflictions & AFF_GALVANIZED)) {
            for (int i = 0; i < s.num_enemies; ++i) {
                if (!s.enemies[i].alive) continue;
                int16_t galv = s.enemies[i].powers.get(PowerId::GALVANIC_POWER);
                if (galv > 0 && s.player.hp > 0) {
                    deal_damage_to_player(s, galv, false, false, nullptr, nullptr);
                }
            }
        }
        // 2c. StranglePower (MadScience Choking): deal snapshotted unblockable unpowered dmg to enemy after each card play/replay!
        for (int i = 0; i < s.num_enemies && i < MAX_ENEMIES && !s.done; ++i) {
            if (strangle_before[i] > 0 && s.enemies[i].alive) {
                deal_damage_to_enemy_ex(s, i, strangle_before[i], /*is_attack=*/false, nullptr, /*unblockable=*/true);
            }
        }
        // 3. TenderPower (TenderPower.cs:22-37): -1 STR & -1 DEX per card played (Artifact-blockable!), always tracks +1 restore at EOT!
        if (s.player.powers.get(PowerId::TENDER_POWER) > 0) {
            apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, -1, false, false, depth);
            apply_power_ex(s, s.player.powers, PowerId::DEXTERITY_POWER, -1, false, false, depth);
            s.player.tender_lost_turn = static_cast<int8_t>(std::min<int>(100, s.player.tender_lost_turn + 1));
        }

        // Flush deferred Rupture Strength at end of EACH play/replay iteration (AfterCardPlayed) unless paused on choice!
        if (rupture_deferred > 0 && !entered_choice && !s.done && s.player.hp > 0) {
            apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, rupture_deferred, true, false, depth);
            rupture_deferred = 0;
        }

        // AfterCardPlayed combat relics (run PER PLAY/REPLAY per CardModel.cs:1387!):
        // DaughterOfTheWind, Nunchaku, OrnamentalFan, Kunai, Shuriken, LetterOpener,
        // Kusarigama, TuningFork, LostWisp, Permafrost, MummifiedHand, GamePiece, IronClub, RainbowRing
        if (!s.done && (((s.player.relic_mask | s.player.relic_mask2) != 0) || s.player.event_relic_mask != 0)) {
            auto& p = s.player;
            if (meta.type == CT_ATTACK) {
                if ((p.relic_mask2 & RF2_HISTORY_COURSE) && !is_dupe) {
                    p.history_last_atk_packed = static_cast<uint16_t>(
                        (static_cast<uint16_t>(c.id) & 0x7FFFu) | ((c.flags & CF_UPGRADED) ? 0x8000u : 0u));
                }
                if (p.event_relic_mask & ERF_DAUGHTER_OF_THE_WIND) {
                    gain_player_block(s, 1, false);
                }
                if (p.relic_mask & RF_NUNCHAKU) {
                    p.nunchaku_ctr = static_cast<uint8_t>((p.nunchaku_ctr + 1) % 10);
                    if (p.nunchaku_ctr == 0) {
                        p.energy = static_cast<int8_t>(std::min<int32_t>(99, p.energy + 1));
                    }
                }
                if ((p.attacks_played_turn % 3) == 0) {
                    if (p.relic_mask & RF_ORNAMENTAL_FAN) {
                        gain_player_block(s, 4, false);
                    }
                    if (p.relic_mask & RF_KUNAI) {
                        apply_power_ex(s, p.powers, PowerId::DEXTERITY_POWER, 1, true, false, depth);
                    }
                    if (p.relic_mask & RF_SHURIKEN) {
                        apply_power_ex(s, p.powers, PowerId::STRENGTH_POWER, 1, true, false, depth);
                    }
                }
                if (p.relic_mask & RF_KUSARIGAMA) {
                    p.kusarigama_ctr++;
                    if (p.kusarigama_ctr >= 3) {
                        p.kusarigama_ctr = 0;
                        int rt = pick_random_alive_enemy(s);
                        if (rt >= 0) deal_damage_to_enemy_ex(s, rt, 6, /*is_attack=*/false);
                    }
                }
            } else if (meta.type == CT_SKILL) {
                if ((p.relic_mask & RF_LETTER_OPENER) && (p.skills_played_turn % 3) == 0) {
                    deal_aoe_non_attack_damage(s, 5);
                }
                if (p.relic_mask & RF_TUNING_FORK) {
                    p.tuning_fork_ctr = static_cast<uint8_t>((p.tuning_fork_ctr + 1) % 10);
                    if (p.tuning_fork_ctr == 0) {
                        gain_player_block(s, 7, false);
                    }
                }
            } else if (meta.type == CT_POWER) {
                if (p.event_relic_mask & ERF_LOST_WISP) {
                    deal_aoe_non_attack_damage(s, 8);
                }
                if ((p.relic_mask & RF_PERMAFROST) && !(p.relic_flags & RRF_PERMAFROST_USD)) {
                    p.relic_flags |= RRF_PERMAFROST_USD;
                    gain_player_block(s, 7, false);
                }
                if ((p.relic_mask & RF_MUMMIFIED_HAND) && p.hand.count > 0) {
                    int cands[MAX_HAND];
                    int ccnt = 0;
                    for (int i = 0; i < p.hand.count; ++i) {
                        const CardInstance& hc = p.hand.cards[i];
                        const CardMeta hm = get_card_meta(hc.id);
                        const CardType ht = get_effective_card_type(hc, hm);
                        if (!(hm.meta_flags & CMF_XCOST) && is_card_playable_type(hc.id, ht) &&
                            get_card_cost_in_combat(s, hc) > 0) {
                            cands[ccnt++] = i;
                        }
                    }
                    if (ccnt > 0) {
                        int pick = cands[s.card_select_rng.next_int(ccnt)];
                        p.hand.cards[pick].flags |= CF_FREE_TURN;
                    }
                }
                if ((p.relic_mask2 & RF2_GAME_PIECE) && !s.done && depth < 12) {
                    draw_cards(s, 1, false, depth + 1);
                }
            }
            if (p.relic_mask2 & RF2_IRON_CLUB) {
                p.iron_club_ctr = static_cast<uint8_t>((p.iron_club_ctr + 1) % 4);
                if (p.iron_club_ctr == 0 && !s.done && depth < 12) {
                    draw_cards(s, 1, false, depth + 1);
                }
            }
            if ((p.relic_mask2 & RF2_RAINBOW_RING) && !(p.rainbow_mask_turn & 8)) {
                if (meta.type == CT_ATTACK) p.rainbow_mask_turn |= 1;
                else if (meta.type == CT_SKILL) p.rainbow_mask_turn |= 2;
                else if (meta.type == CT_POWER) p.rainbow_mask_turn |= 4;
                if ((p.rainbow_mask_turn & 7) == 7) {
                    p.rainbow_mask_turn |= 8;
                    apply_power_ex(s, p.powers, PowerId::STRENGTH_POWER, 1, true, false, depth);
                    apply_power_ex(s, p.powers, PowerId::DEXTERITY_POWER, 1, true, false, depth);
                }
            }
        }

        // RazorTooth: whenever you play an Attack or Skill, Upgrade it for the remainder of combat (applies to subsequent replays!)
        if ((s.player.relic_mask2 & RF2_RAZOR_TOOTH) && (meta.type == CT_ATTACK || meta.type == CT_SKILL)) {
            upgrade_card_in_place(c);
            if (entered_choice && s.choice.pending_card.id != CardId::NONE) {
                upgrade_card_in_place(s.choice.pending_card);
            }
        }

        // JugglingPower: clone 3rd Attack play/replay this turn into Hand (or Discard if Hand full!)
        if (rep_juggling_trigger && !s.done) {
            int16_t jug = s.player.powers.get(PowerId::JUGGLING_POWER);
            for (int k = 0; k < jug; ++k) {
                CardInstance clone = c;
                clone.sort_key = s.next_sort_key++;
                if (s.player.hand.count < MAX_HAND) s.player.hand.push_back(clone);
                else s.player.discard.push_back(clone);
            }
        }

        if (check_combat_end(s)) {
            if (entered_choice) s.choice.mode = CHOICE_NONE;
            return;
        }
        if (entered_choice && is_dupe) {
            // Preserve is_dupe across deferred ChoiceState (e.g. HistoryCourse replaying Headbutt -> dupe must vanish!)
            s.choice.pending_exhaust |= 0x80u;
        }
    }

    if (!entered_choice) {
        if (!is_dupe) {
            bool put_on_draw_top = false;
            if (meta.type != CT_POWER && !should_exhaust) {
                if (rebound_active) {
                    int16_t reb = s.player.powers.get(PowerId::REBOUND_POWER);
                    if (reb > 0) {
                        s.player.powers.set(PowerId::REBOUND_POWER, static_cast<int16_t>(reb - 1));
                        put_on_draw_top = true;
                    }
                }
                if (!put_on_draw_top && nostalgia_active) {
                    put_on_draw_top = true;
                }
            }
            finish_card_destination(s, c, should_exhaust, rupture_deferred, depth, put_on_draw_top);
        }
        check_unceasing_top(s, depth);
    }
}

inline bool can_play_card_untargeted(const CombatState& s, int hand_idx) noexcept {
    if (s.done || s.choice.mode != CHOICE_NONE) return false;
    if (hand_idx < 0 || hand_idx >= s.player.hand.count) return false;
    // VelvetChoker: hard cap 6 cards playable per turn!
    if ((s.player.relic_mask2 & RF2_VELVET_CHOKER) && s.player.cards_played_turn >= 6) return false;
    const CardInstance& c = s.player.hand.cards[hand_idx];
    CardMeta meta = get_card_meta(c.id);
    meta.type = get_effective_card_type(c, meta);
    if (!is_card_playable_type(c.id, meta.type)) return false;
    // Enthralled curse: while Enthralled is in Hand, ONLY Enthralled may be manually played!
    if (c.id != CardId::ENTHRALLED) {
        for (int i = 0; i < s.player.hand.count; ++i) {
            if (s.player.hand.cards[i].id == CardId::ENTHRALLED) return false;
        }
    }
    // Normality curse: while Normality is in Hand, max 3 cards playable this turn!
    if (s.player.cards_played_turn >= 3) {
        for (int i = 0; i < s.player.hand.count; ++i) {
            if (s.player.hand.cards[i].id == CardId::NORMALITY) return false;
        }
    }
    // Clash: only playable if EVERY card in Hand is an Attack!
    if (c.id == CardId::CLASH) {
        for (int i = 0; i < s.player.hand.count; ++i) {
            const CardInstance& hc = s.player.hand.cards[i];
            if (get_effective_card_type(hc, get_card_meta(hc.id)) != CT_ATTACK) return false;
        }
    }
    // Queen Bound affliction: only 1 Bound card can be played each turn!
    if (((c.flags & CF_BOUND) || (c.afflictions & AFF_BOUND)) && s.player.bound_played_turn >= 1) return false;

    // Single-pass scan over player powers (replaces 6 separate linear PowerMap::get calls!)
    bool has_corrupt = false, has_free_atk = false, dampened = false;
    int16_t tangled = 0, ringing = 0, sloth = 0, smoggy = 0;
    for (int pi = 0; pi < s.player.powers.count; ++pi) {
        const PowerSlot& ps = s.player.powers.slots[pi];
        switch (ps.id) {
            case PowerId::CORRUPTION_POWER:  has_corrupt = (ps.amount > 0); break;
            case PowerId::FREE_ATTACK_POWER: has_free_atk = (ps.amount > 0); break;
            case PowerId::DAMPEN_POWER:      dampened = (ps.amount > 0); break;
            case PowerId::TANGLED_POWER:     tangled = ps.amount; break;
            case PowerId::RINGING_POWER:     ringing = ps.amount; break;
            case PowerId::SLOTH_POWER:       sloth = ps.amount; break;
            case PowerId::SMOGGY_POWER:      smoggy = ps.amount; break;
            default: break;
        }
    }
    if (ringing > 0 && s.player.cards_played_turn >= 1) return false;
    if (sloth > 0 && s.player.cards_played_turn >= sloth) return false;
    if (meta.type == CT_SKILL && smoggy > 0 && s.player.skills_played_turn >= smoggy) return false;
    int8_t cost = get_card_cost_fast(s, c, meta, meta.type, has_corrupt, has_free_atk, dampened, tangled);
    return cost <= s.player.energy;
}

inline bool can_play_card(const CombatState& s, int hand_idx, int target_idx) noexcept {
    if (!can_play_card_untargeted(s, hand_idx)) return false;
    const CardInstance& c = s.player.hand.cards[hand_idx];
    const TargetType tt = get_effective_card_target(c, get_card_meta(c.id));
    if (tt == TT_ANY_ENEMY) {
        if (target_idx < 0 || target_idx >= s.num_enemies || !s.enemies[target_idx].alive || (s.enemies[target_idx].flags & EF_REVIVING)) return false;
    } else {
        if (target_idx != 0) return false;
    }
    return true;
}

inline bool play_card(CombatState& s, int hand_idx, int target_idx) noexcept {
    if (!can_play_card(s, hand_idx, target_idx)) return false;

    CardInstance c = s.player.hand.remove_at(hand_idx);
    CardMeta meta = get_card_meta(c.id);
    meta.type = get_effective_card_type(c, meta);
    meta.target = get_effective_card_target(c, meta);
    const bool is_xcost = (meta.meta_flags & CMF_XCOST) != 0;
    const int8_t cost = get_card_cost_in_combat(s, c);

    int x_val = is_xcost ? (s.player.energy + ((s.player.relic_mask & RF_CHEMICAL_X) ? 2 : 0)) : 0;
    s.player.energy = static_cast<int8_t>(s.player.energy - cost);

    execute_card_play(s, c, target_idx, /*is_auto_play=*/false, /*force_exhaust=*/false, x_val, 0, cost);
    return true;
}

// ============================================================================
// STS2 v0.114.0 Exact Combat Potions Engine (NO Sacred Bark!)
// Covers ALL 39 non-modal + 9 modal + 2 event Ironclad/Shared combat potions.
// ============================================================================

constexpr float MAX_POTION_COST = 1.5f;

struct PotionMeta {
    TargetType target;
    bool       usable_in_combat;
    float      default_cost; // Default bootstrap opportunity cost in combat reward units [0.0, 1.5]
};

inline PotionMeta get_potion_meta(PotionId pid) noexcept {
    switch (pid) {
        // Empirically calibrated from 39,168-combat A10 49-Floor TightBelt DP scan (checkpoints/a10_potion_dp_costs.json)
        // Common Combat Potions
        case PotionId::BLOOD_POTION:            return {TT_SELF,      true,  1.35f};
        case PotionId::AMBERGRIS:               return {TT_SELF,      true,  2.00f};
        case PotionId::FIRE_POTION:             return {TT_ANY_ENEMY, true,  0.69f};
        case PotionId::BLOCK_POTION:            return {TT_SELF,      true,  0.96f};
        case PotionId::ENERGY_POTION:           return {TT_SELF,      true,  0.50f};
        case PotionId::STRENGTH_POTION:         return {TT_SELF,      true,  1.25f};
        case PotionId::DEXTERITY_POTION:        return {TT_SELF,      true,  0.70f};
        case PotionId::FLEX_POTION:             return {TT_SELF,      true,  0.45f};
        case PotionId::SPEED_POTION:            return {TT_SELF,      true,  0.45f};
        case PotionId::SWIFT_POTION:            return {TT_SELF,      true,  0.45f};
        case PotionId::WEAK_POTION:             return {TT_ANY_ENEMY, true,  0.76f};
        case PotionId::VULNERABLE_POTION:       return {TT_ANY_ENEMY, true,  0.91f};
        case PotionId::EXPLOSIVE_AMPOULE:       return {TT_ALL_ENEMY, true,  0.55f};
        case PotionId::ATTACK_POTION:           return {TT_SELF,      true,  1.30f};
        case PotionId::SKILL_POTION:            return {TT_SELF,      true,  0.82f};
        case PotionId::POWER_POTION:            return {TT_SELF,      true,  1.35f};
        case PotionId::COLORLESS_POTION:        return {TT_SELF,      true,  1.05f};

        // Uncommon Combat Potions
        case PotionId::BLESSING_OF_THE_FORGE:   return {TT_SELF,      true,  0.55f};
        case PotionId::LIQUID_BRONZE:           return {TT_SELF,      true,  0.72f};
        case PotionId::HEART_OF_IRON:           return {TT_SELF,      true,  1.35f};
        case PotionId::REGEN_POTION:            return {TT_SELF,      true,  1.35f};
        case PotionId::FORTIFIER:               return {TT_SELF,      true,  0.70f};
        case PotionId::DUPLICATOR:              return {TT_SELF,      true,  0.55f};
        case PotionId::FYSH_OIL:                return {TT_SELF,      true,  0.71f};
        case PotionId::CURE_ALL:                return {TT_SELF,      true,  1.04f};
        case PotionId::CLARITY:                 return {TT_SELF,      true,  0.76f};
        case PotionId::POTION_OF_BINDING:       return {TT_ALL_ENEMY, true,  0.93f};
        case PotionId::POWDERED_DEMISE:         return {TT_ANY_ENEMY, true,  1.03f};
        case PotionId::RADIANT_TINCTURE:        return {TT_SELF,      true,  1.30f};
        case PotionId::STABLE_SERUM:            return {TT_SELF,      true,  0.48f};
        case PotionId::ASHWATER:                return {TT_SELF,      true,  0.48f};
        case PotionId::GAMBLERS_BREW:           return {TT_SELF,      true,  0.48f};
        case PotionId::TOUCH_OF_INSANITY:       return {TT_SELF,      true,  1.29f};

        // Rare Combat Potions
        case PotionId::SOLDIERS_STEW:           return {TT_SELF,      true,  1.35f};
        case PotionId::SHACKLING_POTION:        return {TT_ALL_ENEMY, true,  0.96f};
        case PotionId::GIGANTIFICATION_POTION:  return {TT_SELF,      true,  1.33f};
        case PotionId::LUCKY_TONIC:             return {TT_SELF,      true,  0.92f};
        case PotionId::MAZALETHS_GIFT:          return {TT_SELF,      true,  1.35f};
        case PotionId::SHIP_IN_A_BOTTLE:        return {TT_SELF,      true,  1.30f};
        case PotionId::BEETLE_JUICE:            return {TT_ANY_ENEMY, true,  1.11f};
        case PotionId::FAIRY_IN_A_BOTTLE:       return {TT_NONE,      false, 1.35f}; // Auto-trigger only!
        case PotionId::FRUIT_JUICE:             return {TT_SELF,      true,  0.65f};
        case PotionId::SNECKO_OIL:              return {TT_SELF,      true,  1.30f};
        case PotionId::DISTILLED_CHAOS:         return {TT_SELF,      true,  1.35f};
        case PotionId::BOTTLED_POTENTIAL:       return {TT_SELF,      true,  0.50f};
        case PotionId::OROBIC_ACID:             return {TT_SELF,      true,  1.35f};
        case PotionId::ENTROPIC_BREW:           return {TT_SELF,      true,  1.35f};
        case PotionId::LIQUID_MEMORIES:         return {TT_SELF,      true,  0.76f};
        case PotionId::DROPLET_OF_PRECOGNITION: return {TT_SELF,      true,  0.48f};

        // Event / Special Combat Potions
        case PotionId::POTION_SHAPED_ROCK:      return {TT_ANY_ENEMY, true,  0.63f};
        case PotionId::FOUL_POTION:             return {TT_ALL_ENEMY, true,  0.79f};
        case PotionId::GLOWWATER_POTION:        return {TT_SELF,      true,  1.20f};

        default:                                return {TT_NONE,      false, 0.0f};
    }
}

// Valid Ironclad + Shared combat-generatable potion pools by rarity for EntropicBrew / Alchemize
// (PotionFactory.cs:19-28: 65% Common / 25% Uncommon / 10% Rare; excludes FairyInABottle, FruitJuice,
//  RegenPotion [CanBeGeneratedInCombat=false], EntropicBrew, Deprecated, Event-only & other-class potions!)
static constexpr PotionId kCombatPotCommon[] = {
    PotionId::BLOOD_POTION,
    PotionId::FIRE_POTION,
    PotionId::BLOCK_POTION,
    PotionId::ENERGY_POTION,
    PotionId::STRENGTH_POTION,
    PotionId::DEXTERITY_POTION,
    PotionId::FLEX_POTION,
    PotionId::SPEED_POTION,
    PotionId::SWIFT_POTION,
    PotionId::WEAK_POTION,
    PotionId::VULNERABLE_POTION,
    PotionId::EXPLOSIVE_AMPOULE,
    PotionId::ATTACK_POTION,
    PotionId::SKILL_POTION,
    PotionId::POWER_POTION,
    PotionId::COLORLESS_POTION,
};
static constexpr PotionId kCombatPotUncommon[] = {
    PotionId::ASHWATER,
    PotionId::BLESSING_OF_THE_FORGE,
    PotionId::LIQUID_BRONZE,
    PotionId::HEART_OF_IRON,
    PotionId::FORTIFIER,
    PotionId::DUPLICATOR,
    PotionId::FYSH_OIL,
    PotionId::CURE_ALL,
    PotionId::CLARITY,
    PotionId::POTION_OF_BINDING,
    PotionId::POWDERED_DEMISE,
    PotionId::RADIANT_TINCTURE,
    PotionId::STABLE_SERUM,
    PotionId::GAMBLERS_BREW,
    PotionId::TOUCH_OF_INSANITY,
};
static constexpr PotionId kCombatPotRare[] = {
    PotionId::SOLDIERS_STEW,
    PotionId::SHACKLING_POTION,
    PotionId::GIGANTIFICATION_POTION,
    PotionId::LUCKY_TONIC,
    PotionId::MAZALETHS_GIFT,
    PotionId::SHIP_IN_A_BOTTLE,
    PotionId::BEETLE_JUICE,
    PotionId::SNECKO_OIL,
    PotionId::DISTILLED_CHAOS,
    PotionId::BOTTLED_POTENTIAL,
    PotionId::OROBIC_ACID,
    PotionId::LIQUID_MEMORIES,
    PotionId::DROPLET_OF_PRECOGNITION,
};
static constexpr int kNumCombatPotCommon   = static_cast<int>(sizeof(kCombatPotCommon) / sizeof(kCombatPotCommon[0]));
static constexpr int kNumCombatPotUncommon = static_cast<int>(sizeof(kCombatPotUncommon) / sizeof(kCombatPotUncommon[0]));
static constexpr int kNumCombatPotRare     = static_cast<int>(sizeof(kCombatPotRare) / sizeof(kCombatPotRare[0]));

inline PotionId roll_combat_potion_rng(Rng& rng) noexcept {
    int r = rng.next_int(100);
    if (r < 65) return kCombatPotCommon[rng.next_int(kNumCombatPotCommon)];
    if (r < 90) return kCombatPotUncommon[rng.next_int(kNumCombatPotUncommon)];
    return kCombatPotRare[rng.next_int(kNumCombatPotRare)];
}

// Full 48-potion OOC Ironclad+Shared pool (for EntropicBrew both in-combat & OOC per EntropicBrew.cs:25-26!)
static constexpr PotionId kOocPotUncommon[] = {
    PotionId::ASHWATER, PotionId::BLESSING_OF_THE_FORGE, PotionId::LIQUID_BRONZE, PotionId::HEART_OF_IRON,
    PotionId::REGEN_POTION, PotionId::FORTIFIER, PotionId::DUPLICATOR, PotionId::FYSH_OIL,
    PotionId::CURE_ALL, PotionId::CLARITY, PotionId::POTION_OF_BINDING, PotionId::POWDERED_DEMISE,
    PotionId::RADIANT_TINCTURE, PotionId::STABLE_SERUM, PotionId::GAMBLERS_BREW, PotionId::TOUCH_OF_INSANITY,
};
static constexpr PotionId kOocPotRare[] = {
    PotionId::SOLDIERS_STEW, PotionId::SHACKLING_POTION, PotionId::GIGANTIFICATION_POTION, PotionId::LUCKY_TONIC,
    PotionId::MAZALETHS_GIFT, PotionId::SHIP_IN_A_BOTTLE, PotionId::BEETLE_JUICE, PotionId::FAIRY_IN_A_BOTTLE,
    PotionId::FRUIT_JUICE, PotionId::SNECKO_OIL, PotionId::DISTILLED_CHAOS, PotionId::BOTTLED_POTENTIAL,
    PotionId::OROBIC_ACID, PotionId::ENTROPIC_BREW, PotionId::LIQUID_MEMORIES, PotionId::DROPLET_OF_PRECOGNITION,
};
inline PotionId roll_ooc_potion_rng(Rng& rng) noexcept {
    int r = rng.next_int(100);
    if (r < 65) return kCombatPotCommon[rng.next_int(kNumCombatPotCommon)];
    if (r < 90) return kOocPotUncommon[rng.next_int(16)];
    return kOocPotRare[rng.next_int(16)];
}

inline PotionId roll_combat_potion(CombatState& s) noexcept {
    return roll_combat_potion_rng(s.combat_rng);
}

// Flat array of combat-generatable potions (44 potions; excludes RegenPotion) for legacy inject_random_sts2_potions
static constexpr PotionId kEntropicBrewPool[] = {
    PotionId::BLOOD_POTION, PotionId::FIRE_POTION, PotionId::BLOCK_POTION, PotionId::ENERGY_POTION,
    PotionId::STRENGTH_POTION, PotionId::DEXTERITY_POTION, PotionId::FLEX_POTION, PotionId::SPEED_POTION,
    PotionId::SWIFT_POTION, PotionId::WEAK_POTION, PotionId::VULNERABLE_POTION, PotionId::EXPLOSIVE_AMPOULE,
    PotionId::ATTACK_POTION, PotionId::SKILL_POTION, PotionId::POWER_POTION, PotionId::COLORLESS_POTION,
    PotionId::ASHWATER, PotionId::BLESSING_OF_THE_FORGE, PotionId::LIQUID_BRONZE, PotionId::HEART_OF_IRON,
    PotionId::FORTIFIER, PotionId::DUPLICATOR, PotionId::FYSH_OIL, PotionId::CURE_ALL,
    PotionId::CLARITY, PotionId::POTION_OF_BINDING, PotionId::POWDERED_DEMISE, PotionId::RADIANT_TINCTURE,
    PotionId::STABLE_SERUM, PotionId::GAMBLERS_BREW, PotionId::TOUCH_OF_INSANITY,
    PotionId::SOLDIERS_STEW, PotionId::SHACKLING_POTION, PotionId::GIGANTIFICATION_POTION,
    PotionId::LUCKY_TONIC, PotionId::MAZALETHS_GIFT, PotionId::SHIP_IN_A_BOTTLE, PotionId::BEETLE_JUICE,
    PotionId::SNECKO_OIL, PotionId::DISTILLED_CHAOS, PotionId::BOTTLED_POTENTIAL, PotionId::OROBIC_ACID,
    PotionId::LIQUID_MEMORIES, PotionId::DROPLET_OF_PRECOGNITION,
};
static constexpr int kNumEntropicBrewPool = static_cast<int>(sizeof(kEntropicBrewPool) / sizeof(kEntropicBrewPool[0]));

inline float compute_belt_value(const CombatState& s) noexcept {
    const auto& p = s.player;
    const int n_slots = std::min<int>(p.potion_slots, MAX_POTIONS);
    float total = 0.0f;
    for (int i = 0; i < n_slots; ++i) {
        if (p.potions[i] != PotionId::NONE) {
            total += std::clamp(p.potion_costs[i], 0.0f, MAX_POTION_COST);
        }
    }
    return total;
}

inline void sync_potions_held_and_belt_buckle(CombatState& s, bool allow_buckle_trigger) noexcept {
    auto& p = s.player;
    const int n_slots = std::min<int>(p.potion_slots, MAX_POTIONS);
    uint8_t held = 0;
    for (int i = 0; i < n_slots; ++i) {
        if (p.potions[i] != PotionId::NONE) held++;
    }
    p.potions_held_count = held;
    p.potion_count = held;

    if (allow_buckle_trigger && (p.relic_mask2 & RF2_BELT_BUCKLE)) {
        const bool is_active = (p.relic_flags & RRF_BELT_BUCKLE_ACT) != 0;
        if (held == 0 && !is_active) {
            p.relic_flags |= RRF_BELT_BUCKLE_ACT;
            apply_power_ex(s, p.powers, PowerId::DEXTERITY_POWER, 2, true);
        } else if (held > 0 && is_active) {
            p.relic_flags &= static_cast<uint16_t>(~RRF_BELT_BUCKLE_ACT);
            p.powers.add(PowerId::DEXTERITY_POWER, -2);
        }
    }
}

inline void equip_potions(
    CombatState& s,
    int n_potions,
    const uint16_t* ids,
    const float* costs,
    int potion_slots = 3,
    bool enabled = true) noexcept
{
    auto& p = s.player;
    int eff_slots = std::clamp(potion_slots, 1, MAX_POTIONS);
    if (p.relic_mask2 & RF2_POTION_BELT) {
        int belt_min = (s.ascension >= 4) ? 4 : MAX_POTIONS;
        eff_slots = std::max(eff_slots, belt_min);
    }
    p.potion_slots = static_cast<uint8_t>(eff_slots);
    for (int i = 0; i < MAX_POTIONS; ++i) {
        p.potions[i] = PotionId::NONE;
        p.potion_costs[i] = 0.0f;
    }
    const int lim = std::min<int>(n_potions, eff_slots);
    for (int i = 0; i < lim; ++i) {
        PotionId pid = ids ? static_cast<PotionId>(ids[i]) : PotionId::NONE;
        p.potions[i] = pid;
        if (pid != PotionId::NONE) {
            float raw_c = (costs != nullptr) ? costs[i] : get_potion_meta(pid).default_cost;
            p.potion_costs[i] = std::clamp(raw_c, 0.0f, MAX_POTION_COST);
        }
    }
    sync_potions_held_and_belt_buckle(s, /*allow_buckle_trigger=*/true);
    s.potions_enabled = enabled ? 1 : 0;
    s.start_potion_value = compute_belt_value(s);
}

inline bool try_fairy_in_a_bottle(CombatState& s) noexcept {
    auto& p = s.player;
    if (p.hp > 0) return false;
    const int n_slots = std::min<int>(p.potion_slots, MAX_POTIONS);
    for (int i = 0; i < n_slots; ++i) {
        if (p.potions[i] == PotionId::FAIRY_IN_A_BOTTLE) {
            p.potions[i] = PotionId::NONE;
            p.potion_costs[i] = 0.0f;
            if (p.potions_used_combat < 255) p.potions_used_combat++;
            int32_t heal_hp = std::max<int32_t>(1, (static_cast<int32_t>(p.max_hp) * 30) / 100);
            p.hp = static_cast<int16_t>(std::min<int32_t>(p.max_hp, heal_hp));
            update_red_skull(s);
            if (p.relic_mask & RF_REPTILE_TRINKET) {
                apply_power_ex(s, p.powers, PowerId::REPTILE_TRINKET_POWER, 3, true);
            }
            sync_potions_held_and_belt_buckle(s, /*allow_buckle_trigger=*/true);
            return true;
        }
    }
    return false;
}

inline bool can_use_potion(const CombatState& s, int slot, int target_idx) noexcept {
    if (s.done || s.choice.mode != CHOICE_NONE || !s.potions_enabled) return false;
    if (slot < 0 || slot >= s.player.potion_slots || slot >= MAX_POTIONS) return false;
    const PotionId pid = s.player.potions[slot];
    const PotionMeta pm = get_potion_meta(pid);
    if (!pm.usable_in_combat) return false;
    if (pm.target == TT_ANY_ENEMY) {
        if (target_idx < 0 || target_idx >= s.num_enemies || !s.enemies[target_idx].alive || (s.enemies[target_idx].flags & EF_REVIVING)) {
            return false;
        }
    } else {
        if (target_idx != 0) return false;
    }
    return true;
}

inline CardInstance make_generated_card(CombatState& s, CardId cid, bool free_this_turn = true) noexcept {
    CardInstance gen{};
    gen.id = cid;
    gen.sort_key = s.next_sort_key++;
    gen.cost_override = -1;
    if (free_this_turn) gen.flags |= CF_FREE_TURN;
    const CardMeta gm = get_card_meta(cid);
    if (gm.meta_flags & CMF_EXHAUST) gen.flags |= CF_EXHAUST;
    if (gm.meta_flags & CMF_ETHEREAL) gen.flags |= CF_ETHEREAL;
    if (gm.meta_flags & CMF_RETAIN) gen.flags |= CF_RETAIN;
    if (gm.meta_flags & CMF_INNATE) gen.flags |= CF_INNATE;
    // Apply active combat-wide card afflictions to newly generated cards!
    if (s.player.powers.get(PowerId::HEX_POWER) > 0) gen.afflictions |= AFF_HEXED;
    if (s.player.powers.get(PowerId::RINGING_POWER) > 0) gen.afflictions |= AFF_RINGING;
    if (gm.type == CT_POWER) {
        for (int i = 0; i < s.num_enemies; ++i) {
            if (s.enemies[i].alive && s.enemies[i].powers.get(PowerId::GALVANIC_POWER) > 0) {
                gen.afflictions |= AFF_GALVANIZED;
                break;
            }
        }
    } else if (gm.type == CT_SKILL) {
        for (int i = 0; i < s.num_enemies; ++i) {
            if (s.enemies[i].alive && s.enemies[i].powers.get(PowerId::VITAL_SPARK_POWER) > 0) {
                gen.afflictions |= AFF_TAINTED;
                break;
            }
        }
    }
    return gen;
}

inline void pick_3_distinct_discover_cards(
    CombatState& s,
    const CardId* pool,
    int pool_len,
    CardId out_ids[3]) noexcept
{
    int picked = 0;
    for (int tries = 0; tries < 64 && picked < 3 && pool_len > 0; ++tries) {
        CardId cand = pool[s.combat_rng.next_int(pool_len)];
        if (cand == CardId::FEED || cand == CardId::NOT_YET || cand == CardId::HAND_OF_GREED) continue;
        bool dup = false;
        for (int j = 0; j < picked; ++j) {
            if (out_ids[j] == cand) { dup = true; break; }
        }
        if (!dup) out_ids[picked++] = cand;
    }
    for (int i = 0; i < pool_len && picked < 3; ++i) {
        CardId cand = pool[i];
        if (cand == CardId::FEED || cand == CardId::NOT_YET || cand == CardId::HAND_OF_GREED) continue;
        bool dup = false;
        for (int j = 0; j < picked; ++j) {
            if (out_ids[j] == cand) { dup = true; break; }
        }
        if (!dup) out_ids[picked++] = cand;
    }
    while (picked < 3) {
        out_ids[picked++] = (pool_len > 0) ? pool[0] : CardId::STRIKE_IRONCLAD;
    }
}

inline bool use_potion(CombatState& s, int slot, int target_idx) noexcept {
    if (!can_use_potion(s, slot, target_idx)) return false;

    auto& p = s.player;
    const PotionId pid = p.potions[slot];
    const float brew_cost = std::clamp(p.potion_costs[slot], 0.0f, MAX_POTION_COST);
    p.potions[slot] = PotionId::NONE;
    p.potion_costs[slot] = 0.0f;
    if (p.potions_used_combat < 255) p.potions_used_combat++;
    // Exact sts2.dll SurroundedPower::BeforePotionUsed: targeted potion turns player to face target!
    if (p.powers.get(PowerId::SURROUNDED_POWER) > 0 && get_potion_meta(pid).target == TT_ANY_ENEMY &&
        target_idx >= 0 && target_idx < s.num_enemies) {
        p.facing_enemy = surrounded_enemy_side(s.enemies[target_idx], target_idx);
    }

    bool entered_choice = false;

    switch (pid) {
        case PotionId::BLOOD_POTION: {
            int32_t heal_amt = std::max<int32_t>(1, (static_cast<int32_t>(p.max_hp) * 20) / 100);
            heal_player(s, heal_amt);
            break;
        }
        case PotionId::AMBERGRIS: {
            int32_t heal_amt = std::max<int32_t>(1, static_cast<int32_t>(p.max_hp) / 2);
            heal_player(s, heal_amt);
            // Exact sts2.dll Ambergris.cs: in combat also grants ExtraTurnPower(1)!
            apply_power_ex(s, p.powers, PowerId::EXTRA_TURN_POWER, 1, true);
            break;
        }
        case PotionId::SOLDIERS_STEW: {
            // Exact sts2.dll SoldiersStew.cs:21-23: increment BaseReplayCount (+1 Replay) ONLY on Strike cards currently in combat piles!
            auto bump_strikes = [](auto& pile) {
                for (int i = 0; i < pile.count; ++i) {
                    if (is_strike_card(pile.cards[i].id)) {
                        uint8_t cur_rep = (pile.cards[i].enchant_flags & CEF_REPLAY_MASK) >> CEF_REPLAY_SHIFT;
                        if (cur_rep < 7) {
                            pile.cards[i].enchant_flags = static_cast<uint8_t>(
                                (pile.cards[i].enchant_flags & ~CEF_REPLAY_MASK) | ((cur_rep + 1) << CEF_REPLAY_SHIFT));
                        }
                    }
                }
            };
            bump_strikes(p.hand);
            bump_strikes(p.draw);
            bump_strikes(p.discard);
            bump_strikes(p.exhaust);
            break;
        }
        case PotionId::FIRE_POTION: {
            deal_damage_to_enemy_ex(s, target_idx, 20, /*is_attack=*/false);
            break;
        }
        case PotionId::POTION_SHAPED_ROCK: {
            deal_damage_to_enemy_ex(s, target_idx, 15, /*is_attack=*/false);
            break;
        }
        case PotionId::BLOCK_POTION: {
            gain_player_block(s, 12, false);
            break;
        }
        case PotionId::ENERGY_POTION: {
            p.energy = static_cast<int8_t>(std::min<int32_t>(99, static_cast<int32_t>(p.energy) + 2));
            break;
        }
        case PotionId::STRENGTH_POTION: {
            apply_power_ex(s, p.powers, PowerId::STRENGTH_POWER, 2, true);
            break;
        }
        case PotionId::DEXTERITY_POTION: {
            apply_power_ex(s, p.powers, PowerId::DEXTERITY_POWER, 2, true);
            break;
        }
        case PotionId::FLEX_POTION: {
            apply_power_ex(s, p.powers, PowerId::FLEX_POTION_POWER, 5, true);
            break;
        }
        case PotionId::SPEED_POTION: {
            apply_power_ex(s, p.powers, PowerId::SPEED_POTION_POWER, 5, true);
            break;
        }
        case PotionId::SWIFT_POTION: {
            draw_cards(s, 3, false, 0);
            break;
        }
        case PotionId::WEAK_POTION: {
            if (target_idx >= 0 && target_idx < s.num_enemies && s.enemies[target_idx].alive) {
                apply_power_ex(s, s.enemies[target_idx].powers, PowerId::WEAK_POWER, 3, true);
            }
            break;
        }
        case PotionId::VULNERABLE_POTION: {
            if (target_idx >= 0 && target_idx < s.num_enemies && s.enemies[target_idx].alive) {
                apply_power_ex(s, s.enemies[target_idx].powers, PowerId::VULNERABLE_POWER, 3, true);
            }
            break;
        }
        case PotionId::EXPLOSIVE_AMPOULE: {
            deal_aoe_non_attack_damage(s, 10);
            break;
        }
        case PotionId::FOUL_POTION: {
            deal_aoe_non_attack_damage(s, 12);
            // Exact sts2.dll FoulPotion: deals 12 damage to ALL enemies AND the player!
            deal_damage_to_player(s, 12, /*unblockable=*/false, /*is_powered_attack=*/false);
            break;
        }
        case PotionId::GLOWWATER_POTION: {
            // Exact sts2.dll GlowwaterPotion: exhaust snapshotted initial hand (so DarkEmbrace/JossPaper draws don't self-mill!), then draw 10!
            CardInstance gw_snap[MAX_HAND];
            int gw_n = std::min<int>(p.hand.count, MAX_HAND);
            for (int i = 0; i < gw_n; ++i) gw_snap[i] = p.hand.cards[i];
            p.hand.clear();
            for (int i = 0; i < gw_n && !s.done; ++i) {
                exhaust_card(s, gw_snap[i], false, 0);
            }
            if (!s.done) draw_cards(s, 10, /*from_hand_draw=*/false, 0);
            break;
        }
        case PotionId::BLESSING_OF_THE_FORGE: {
            for (int i = 0; i < p.hand.count; ++i) {
                upgrade_card_in_place(p.hand.cards[i]);
            }
            break;
        }
        case PotionId::LIQUID_BRONZE: {
            apply_power_ex(s, p.powers, PowerId::THORNS_POWER, 3, true);
            break;
        }
        case PotionId::HEART_OF_IRON: {
            apply_power_ex(s, p.powers, PowerId::PLATING_POWER, 7, true);
            break;
        }
        case PotionId::REGEN_POTION: {
            apply_power_ex(s, p.powers, PowerId::REGEN_POWER, 5, true);
            break;
        }
        case PotionId::FORTIFIER: {
            if (p.block > 0) gain_player_block(s, static_cast<int32_t>(p.block) * 2, false);
            break;
        }
        case PotionId::DUPLICATOR: {
            apply_power_ex(s, p.powers, PowerId::DUPLICATION_POWER, 1, true);
            break;
        }
        case PotionId::FYSH_OIL: {
            apply_power_ex(s, p.powers, PowerId::STRENGTH_POWER, 1, true);
            apply_power_ex(s, p.powers, PowerId::DEXTERITY_POWER, 1, true);
            break;
        }
        case PotionId::CURE_ALL: {
            p.energy = static_cast<int8_t>(std::min<int32_t>(99, static_cast<int32_t>(p.energy) + 1));
            draw_cards(s, 2, false, 0);
            break;
        }
        case PotionId::CLARITY: {
            draw_cards(s, 1, false, 0);
            apply_power_ex(s, p.powers, PowerId::CLARITY_POWER, 3, true);
            break;
        }
        case PotionId::POTION_OF_BINDING: {
            for (int i = 0; i < s.num_enemies; ++i) {
                if (s.enemies[i].alive) {
                    apply_power_ex(s, s.enemies[i].powers, PowerId::WEAK_POWER, 1, true);
                    apply_power_ex(s, s.enemies[i].powers, PowerId::VULNERABLE_POWER, 1, true);
                }
            }
            break;
        }
        case PotionId::POWDERED_DEMISE: {
            if (target_idx >= 0 && target_idx < s.num_enemies && s.enemies[target_idx].alive) {
                apply_power_ex(s, s.enemies[target_idx].powers, PowerId::DEMISE_POWER, 9, true);
            }
            break;
        }
        case PotionId::RADIANT_TINCTURE: {
            p.energy = static_cast<int8_t>(std::min<int32_t>(99, static_cast<int32_t>(p.energy) + 1));
            apply_power_ex(s, p.powers, PowerId::RADIANCE_POWER, 3, true);
            break;
        }
        case PotionId::STABLE_SERUM: {
            apply_power_ex(s, p.powers, PowerId::RETAIN_HAND_POWER, 2, true);
            break;
        }
        case PotionId::SHACKLING_POTION: {
            for (int i = 0; i < s.num_enemies; ++i) {
                if (s.enemies[i].alive) {
                    apply_power_ex(s, s.enemies[i].powers, PowerId::SHACKLING_POTION_POWER, 7, true);
                }
            }
            break;
        }
        case PotionId::GIGANTIFICATION_POTION: {
            apply_power_ex(s, p.powers, PowerId::GIGANTIFICATION_POWER, 1, true);
            break;
        }
        case PotionId::LUCKY_TONIC: {
            apply_power_ex(s, p.powers, PowerId::BUFFER_POWER, 1, true);
            break;
        }
        case PotionId::MAZALETHS_GIFT: {
            apply_power_ex(s, p.powers, PowerId::RITUAL_POWER, 1, true);
            break;
        }
        case PotionId::SHIP_IN_A_BOTTLE: {
            gain_player_block(s, 10, false);
            apply_power_ex(s, p.powers, PowerId::BLOCK_NEXT_TURN_POWER, 10, true);
            break;
        }
        case PotionId::BEETLE_JUICE: {
            if (target_idx >= 0 && target_idx < s.num_enemies && s.enemies[target_idx].alive) {
                apply_power_ex(s, s.enemies[target_idx].powers, PowerId::SHRINK_POWER, 4, true);
            }
            break;
        }
        case PotionId::FRUIT_JUICE: {
            p.max_hp = static_cast<int16_t>(std::min<int32_t>(9999, static_cast<int32_t>(p.max_hp) + 5));
            p.hp = static_cast<int16_t>(std::min<int32_t>(p.max_hp, static_cast<int32_t>(p.hp) + 5));
            update_red_skull(s);
            break;
        }
        case PotionId::SNECKO_OIL: {
            draw_cards(s, 7, false, 0);
            // Exact sts2.dll SneckoOil.cs: temporary cost override ThisTurnOrUntilPlayed (0..3), computed against
            // card's own base cost (not transient FreeAttack/BrilliantScarf/Corruption=0 overrides!)
            for (int i = 0; i < p.hand.count; ++i) {
                CardInstance& hc = p.hand.cards[i];
                const CardMeta hm = get_card_meta(hc.id);
                const CardType ht = get_effective_card_type(hc, hm);
                if (!(hm.meta_flags & CMF_XCOST) && is_card_playable_type(hc.id, ht)) {
                    hc.flags &= static_cast<uint8_t>(~CF_FREE_TURN);
                    hc.cost_delta_turn = 0;
                    int base_c = (hc.flags & CF_FREE_COMBAT) ? 0
                        : ((hc.cost_override >= 0) ? static_cast<int>(hc.cost_override)
                           : std::max(0, static_cast<int>(hm.cost) - (((hc.flags & CF_UPGRADED) && (hm.meta_flags & CMF_UPG_COST1)) ? 1 : 0)));
                    base_c += static_cast<int>(hc.cost_delta_until_played);
                    int rnd = s.combat_rng.next_int(4);
                    hc.cost_delta_turn = static_cast<int8_t>(rnd - base_c);
                }
            }
            break;
        }
        case PotionId::DISTILLED_CHAOS: {
            // Exact sts2.dll AutoPlayCmd.FromTopOfDrawPile: preload top 3 cards first, then execute each w/ paid_cost=-1!
            CardInstance tops[3];
            int nt = 0;
            for (int k = 0; k < 3; ++k) {
                if (p.draw.count == 0 && p.discard.count > 0) shuffle_discard_into_draw(s);
                if (p.draw.count == 0) break;
                tops[nt++] = p.draw.pop_front();
            }
            for (int k = 0; k < nt && !s.done && p.hp > 0; ++k) {
                const CardMeta tm = get_card_meta(tops[k].id);
                const TargetType tt = get_effective_card_target(tops[k], tm);
                int rt = (tt == TT_ANY_ENEMY) ? pick_random_alive_enemy(s) : 0;
                if (rt >= 0) {
                    execute_card_play(s, tops[k], rt, /*is_auto_play=*/true, /*force_exhaust=*/false, calc_auto_play_x(s, tops[k]), 1, -1);
                    if (check_combat_end(s)) break;
                } else {
                    p.discard.push_back(tops[k]);
                }
            }
            break;
        }
        case PotionId::BOTTLED_POTENTIAL: {
            // Exact sts2.dll BottledPotential.cs:20-27: move BOTH Hand AND Discard into Draw, shuffle, run AfterShuffle, draw 5!
            for (int i = 0; i < p.hand.count; ++i) {
                CardInstance hc = p.hand.cards[i];
                hc.flags &= static_cast<uint8_t>(~CF_FREE_TURN);
                hc.cost_delta_turn = 0;
                p.draw.push_back(hc);
            }
            p.hand.clear();
            for (int i = 0; i < p.discard.count; ++i) {
                p.draw.push_back(p.discard.cards[i]);
            }
            p.discard.clear();
            if (p.draw.count > 1) {
                s.shuffle_rng.unstable_shuffle(p.draw.cards, p.draw.count);
            }
            // BottledPotential triggers AfterShuffle hooks (PerfectFit, TheAbacus, BiiigHug, Stratagem)!
            bool any_pf = false;
            for (int i = 0; i < p.draw.count; ++i) {
                if (p.draw.cards[i].enchant_id == static_cast<uint8_t>(EnchantId::PERFECT_FIT)) { any_pf = true; break; }
            }
            if (any_pf) {
                std::stable_partition(p.draw.cards, p.draw.cards + p.draw.count,
                    [](const CardInstance& c) { return c.enchant_id == static_cast<uint8_t>(EnchantId::PERFECT_FIT); });
            }
            if (p.relic_mask2 & RF2_THE_ABACUS) gain_player_block(s, 6, false);
            if ((p.relic_mask2 & RF2_BIIIG_HUG) && p.draw.count < MAX_PILE) {
                insert_card_into_draw_random(s, make_status_card(s, CardId::SOOT));
            }
            int16_t strat = p.powers.get(PowerId::STRATAGEM_POWER);
            for (int k = 0; k < strat && p.draw.count > 0 && p.hand.count < MAX_HAND; ++k) {
                p.hand.push_back(p.draw.pop_front());
            }
            draw_cards(s, 5, false, 0);
            break;
        }
        case PotionId::OROBIC_ACID: {
            CardId a_id = kIroncladAttackCards[s.combat_rng.next_int(kNumIroncladAttacks)];
            if (a_id == CardId::FEED || a_id == CardId::NOT_YET) a_id = CardId::POMMEL_STRIKE;
            CardId s_id = kIroncladSkillCards[s.combat_rng.next_int(kNumIroncladSkills)];
            CardId p_id = kIroncladPowerCards[s.combat_rng.next_int(kNumIroncladPowers)];
            if (p.hand.count < MAX_HAND) p.hand.push_back(make_generated_card(s, a_id, true));
            if (p.hand.count < MAX_HAND) p.hand.push_back(make_generated_card(s, s_id, true));
            if (p.hand.count < MAX_HAND) p.hand.push_back(make_generated_card(s, p_id, true));
            break;
        }
        case PotionId::ENTROPIC_BREW: {
            if (!(p.relic_mask2 & RF2_SOZU)) {
                const int n_slots = std::min<int>(p.potion_slots, MAX_POTIONS);
                int n_filled = 0;
                for (int i = 0; i < n_slots; ++i) {
                    if (p.potions[i] == PotionId::NONE) n_filled++;
                }
                // Conserve opportunity cost across generated slots so EntropicBrew NEVER manufactures positive belt_delta!
                const float per_slot_cost = (n_filled > 0) ? (brew_cost / static_cast<float>(n_filled)) : 0.0f;
                for (int i = 0; i < n_slots; ++i) {
                    if (p.potions[i] == PotionId::NONE) {
                        PotionId gen_p = roll_ooc_potion_rng(s.combat_rng);
                        p.potions[i] = gen_p;
                        p.potion_costs[i] = per_slot_cost;
                    }
                }
            }
            break;
        }

        // ---------- 9 Modal Combat Potions ----------
        case PotionId::ASHWATER: {
            if (p.hand.count > 0) {
                s.choice = ChoiceState{};
                s.choice.mode = CHOICE_ASHWATER_EXHAUST;
                // Snapshot initial hand prefix length so DarkEmbrace draws appended to back of hand cannot become Ashwater targets!
                const uint8_t init_elig = std::min<uint8_t>(p.hand.count, MAX_HAND);
                s.choice.pending_draw = init_elig;
                for (uint8_t k = 0; k < init_elig; ++k) s.choice.candidates[k] = k;
                s.choice.candidates[init_elig] = 0xFF; // Done sentinel (mapped to fixed action 89!)
                s.choice.num_candidates = static_cast<uint8_t>(init_elig + 1);
                entered_choice = true;
            }
            break;
        }
        case PotionId::GAMBLERS_BREW: {
            if (p.hand.count > 0) {
                s.choice = ChoiceState{};
                s.choice.mode = CHOICE_GAMBLERS_BREW;
                s.choice.pending_draw = 0;
                for (uint8_t k = 0; k < p.hand.count && k < MAX_HAND; ++k) s.choice.candidates[k] = k;
                s.choice.candidates[p.hand.count] = 0xFF; // Done sentinel
                s.choice.num_candidates = static_cast<uint8_t>(p.hand.count + 1);
                entered_choice = true;
            }
            break;
        }
        case PotionId::LIQUID_MEMORIES: {
            if (p.discard.count > 0 && p.hand.count < MAX_HAND) {
                s.choice = ChoiceState{};
                s.choice.mode = CHOICE_LIQUID_MEMORIES;
                uint8_t lim = std::min<uint8_t>(static_cast<uint8_t>(MAX_CHOICE_CANDS), p.discard.count);
                for (uint8_t k = 0; k < lim; ++k) s.choice.candidates[k] = k;
                s.choice.num_candidates = lim;
                entered_choice = true;
            }
            break;
        }
        case PotionId::TOUCH_OF_INSANITY: {
            if (p.hand.count > 0) {
                uint8_t cands[MAX_HAND];
                uint8_t cnt = 0;
                for (uint8_t i = 0; i < p.hand.count && i < MAX_HAND; ++i) {
                    const CardInstance& hc = p.hand.cards[i];
                    const CardMeta hm = get_card_meta(hc.id);
                    const CardType ht = get_effective_card_type(hc, hm);
                    if (!(hm.meta_flags & CMF_XCOST) && is_card_playable_type(hc.id, ht)) {
                        int base_c = (hc.cost_override >= 0) ? hc.cost_override
                                   : ((hc.enchant_id == static_cast<uint8_t>(EnchantId::TEZCATARAS_EMBER)) ? 0
                                      : (((hc.flags & CF_UPGRADED) && (hm.meta_flags & CMF_UPG_COST1)) ? std::max(0, static_cast<int>(hm.cost) - 1) : static_cast<int>(hm.cost)));
                        if (get_card_cost_in_combat(s, hc) > 0 || (base_c > 0 && !(hc.flags & CF_FREE_COMBAT))) {
                            cands[cnt++] = i;
                        }
                    }
                }
                if (cnt > 0) {
                    s.choice = ChoiceState{};
                    s.choice.mode = CHOICE_TOUCH_OF_INSANITY;
                    for (uint8_t k = 0; k < cnt; ++k) s.choice.candidates[k] = cands[k];
                    s.choice.num_candidates = cnt;
                    entered_choice = true;
                }
            }
            break;
        }
        case PotionId::DROPLET_OF_PRECOGNITION: {
            if (p.draw.count > 0 && p.hand.count < MAX_HAND) {
                // Strictly No-S/L: sort draw indices by canonical card key so draw order NEVER leaks!
                uint8_t idx[MAX_PILE];
                const int dcnt = std::min<int>(p.draw.count, MAX_PILE);
                for (int i = 0; i < dcnt; ++i) idx[i] = static_cast<uint8_t>(i);
                std::sort(idx, idx + dcnt, [&](uint8_t a, uint8_t b) {
                    const CardInstance& ca = p.draw.cards[a];
                    const CardInstance& cb = p.draw.cards[b];
                    if (ca.id != cb.id) return static_cast<uint16_t>(ca.id) < static_cast<uint16_t>(cb.id);
                    uint8_t ua = (ca.flags & CF_UPGRADED) ? 1 : 0;
                    uint8_t ub = (cb.flags & CF_UPGRADED) ? 1 : 0;
                    if (ua != ub) return ua < ub;
                    int8_t coa = get_card_cost_in_combat(s, ca);
                    int8_t cob = get_card_cost_in_combat(s, cb);
                    if (coa != cob) return coa < cob;
                    if (ca.misc != cb.misc) return ca.misc < cb.misc;
                    return pack_card_enchant(ca) < pack_card_enchant(cb);
                });
                s.choice = ChoiceState{};
                s.choice.mode = CHOICE_DROPLET_PRECOG;
                uint8_t lim = static_cast<uint8_t>(std::min<int>(MAX_CHOICE_CANDS, dcnt));
                for (uint8_t k = 0; k < lim; ++k) s.choice.candidates[k] = idx[k];
                s.choice.num_candidates = lim;
                entered_choice = true;
            }
            break;
        }
        case PotionId::ATTACK_POTION: {
            s.choice = ChoiceState{};
            s.choice.mode = CHOICE_DISCOVER_CARD;
            pick_3_distinct_discover_cards(s, kIroncladAttackCards, kNumIroncladAttacks, s.choice.discover_ids);
            s.choice.num_candidates = 3;
            for (uint8_t k = 0; k < 3; ++k) s.choice.candidates[k] = k;
            entered_choice = true;
            break;
        }
        case PotionId::SKILL_POTION: {
            s.choice = ChoiceState{};
            s.choice.mode = CHOICE_DISCOVER_CARD;
            pick_3_distinct_discover_cards(s, kIroncladSkillCards, kNumIroncladSkills, s.choice.discover_ids);
            s.choice.num_candidates = 3;
            for (uint8_t k = 0; k < 3; ++k) s.choice.candidates[k] = k;
            entered_choice = true;
            break;
        }
        case PotionId::POWER_POTION: {
            s.choice = ChoiceState{};
            s.choice.mode = CHOICE_DISCOVER_CARD;
            pick_3_distinct_discover_cards(s, kIroncladPowerCards, kNumIroncladPowers, s.choice.discover_ids);
            s.choice.num_candidates = 3;
            for (uint8_t k = 0; k < 3; ++k) s.choice.candidates[k] = k;
            entered_choice = true;
            break;
        }
        case PotionId::COLORLESS_POTION: {
            s.choice = ChoiceState{};
            s.choice.mode = CHOICE_DISCOVER_CARD;
            pick_3_distinct_discover_cards(s, kColorlessGeneratableCards, kNumColorlessGeneratable, s.choice.discover_ids);
            s.choice.num_candidates = 3;
            for (uint8_t k = 0; k < 3; ++k) s.choice.candidates[k] = k;
            entered_choice = true;
            break;
        }
        default:
            break;
    }

    // Relic AfterPotionUsed hooks: ReptileTrinket (+3 temp Str) & BeltBuckle (+2/-2 Dex)
    if (!s.done && p.hp > 0) {
        if (p.relic_mask & RF_REPTILE_TRINKET) {
            apply_power_ex(s, p.powers, PowerId::REPTILE_TRINKET_POWER, 3, true);
        }
        sync_potions_held_and_belt_buckle(s, /*allow_buckle_trigger=*/true);
    } else {
        sync_potions_held_and_belt_buckle(s, /*allow_buckle_trigger=*/false);
    }

    if (check_combat_end(s)) {
        if (entered_choice) s.choice.mode = CHOICE_NONE;
        return true;
    }
    if (!entered_choice) {
        check_unceasing_top(s, 0);
    }
    return true;
}

inline bool step_choice_action(CombatState& s, int choice_arg) noexcept {
    if (s.done || s.choice.mode == CHOICE_NONE) return false;

    int choice_idx = -1;
    if (is_hand_choice_mode(s.choice.mode)) {
        // Hand-based choices map directly to actual hand_slot (0..9) or fixed Done sentinel (MAX_HAND=10 -> action 89)!
        if (choice_arg < 0 || choice_arg > MAX_HAND) return false;
        const uint8_t want_cand = (choice_arg == MAX_HAND) ? static_cast<uint8_t>(0xFF) : static_cast<uint8_t>(choice_arg);
        for (int k = 0; k < s.choice.num_candidates && k < MAX_CHOICE_CANDS; ++k) {
            if (s.choice.candidates[k] == want_cand) {
                choice_idx = k;
                break;
            }
        }
        if (choice_idx < 0) return false;
    } else {
        if (choice_arg < 0 || choice_arg >= s.choice.num_candidates) return false;
        choice_idx = choice_arg;
    }

    ChoiceState ch = s.choice;
    s.choice.mode = CHOICE_NONE;
    s.choice.num_candidates = 0;

    if (ch.mode == CHOICE_KNOWLEDGE_CURSE) {
        // KnowledgeDemon 1-of-2 choice: 0 = Disintegration(6+rank), 1 = MindRot(1) / Sloth(3) / WasteAway(1)
        if (choice_idx == 0) {
            int16_t dmg = static_cast<int16_t>(6 + ch.pending_curse_rank);
            apply_power(s.player.powers, PowerId::DISINTEGRATION_POWER, dmg, false);
        } else {
            if (ch.pending_curse_rank == 0) apply_power(s.player.powers, PowerId::MIND_ROT_POWER, 1, false);
            else if (ch.pending_curse_rank == 1) apply_power(s.player.powers, PowerId::SLOTH_POWER, 3, false);
            else apply_power(s.player.powers, PowerId::WASTE_AWAY_POWER, 1, false);
        }
        finish_enemy_turn_after(s, ch.pending_enemy_idx + 1);
        return true;
    }

    // ---------- Potion-Originated & Multi-Select Modal Choices ----------
    if (ch.mode == CHOICE_ASHWATER_EXHAUST) {
        uint8_t slot = ch.candidates[choice_idx];
        uint8_t rem_elig = ch.pending_draw;
        uint8_t max_picks = ch.pending_str; // 0 = unlimited (Ashwater), >0 = remaining picks (Purity: 3/5)
        if (slot != 0xFF && slot < s.player.hand.count) {
            CardInstance ex = s.player.hand.remove_at(slot);
            if (rem_elig > 0) rem_elig--;
            if (max_picks > 0) max_picks--;
            exhaust_card(s, ex, false, 0);
            rem_elig = std::min<uint8_t>(rem_elig, std::min<uint8_t>(s.player.hand.count, MAX_HAND));
            bool can_pick_more = (ch.pending_str == 0) || (max_picks > 0);
            if (!check_combat_end(s) && rem_elig > 0 && can_pick_more) {
                s.choice = ChoiceState{};
                s.choice.mode = CHOICE_ASHWATER_EXHAUST;
                s.choice.pending_draw = rem_elig;
                s.choice.pending_str = max_picks;
                s.choice.pending_exhaust = ch.pending_exhaust;
                s.choice.pending_rupture_str = ch.pending_rupture_str;
                s.choice.pending_card = ch.pending_card;
                for (uint8_t k = 0; k < rem_elig; ++k) s.choice.candidates[k] = k;
                s.choice.candidates[rem_elig] = 0xFF;
                s.choice.num_candidates = static_cast<uint8_t>(rem_elig + 1);
                return true;
            }
        }
        if (ch.pending_card.id == CardId::NONE) {
            if (!check_combat_end(s)) check_unceasing_top(s, 0);
            return true;
        }
        // Purity finished -> fall through to post-choice card finalization!
    }
    if (ch.mode == CHOICE_GAMBLERS_BREW) {
        uint8_t slot = ch.candidates[choice_idx];
        uint8_t disc_cnt = ch.pending_draw;
        if (slot != 0xFF && slot < s.player.hand.count) {
            CardInstance dc = s.player.hand.remove_at(slot);
            dc.flags &= static_cast<uint8_t>(~CF_FREE_TURN);
            dc.cost_delta_turn = 0;
            s.player.discard.push_back(dc);
            disc_cnt++;
            if (s.player.hand.count > 0) {
                s.choice = ChoiceState{};
                s.choice.mode = CHOICE_GAMBLERS_BREW;
                s.choice.pending_draw = disc_cnt;
                const uint8_t lim = std::min<uint8_t>(s.player.hand.count, MAX_HAND);
                for (uint8_t k = 0; k < lim; ++k) s.choice.candidates[k] = k;
                s.choice.candidates[lim] = 0xFF;
                s.choice.num_candidates = static_cast<uint8_t>(lim + 1);
                return true;
            }
        }
        if (disc_cnt > 0) draw_cards(s, disc_cnt, false, 0);
        if (!check_combat_end(s)) check_unceasing_top(s, 0);
        return true;
    }
    if (ch.mode == CHOICE_LIQUID_MEMORIES) {
        uint8_t dslot = ch.candidates[choice_idx];
        if (dslot < s.player.discard.count && s.player.hand.count < MAX_HAND) {
            CardInstance mv = s.player.discard.remove_at(dslot);
            mv.flags |= CF_FREE_TURN;
            s.player.hand.push_back(mv);
        }
        check_combat_end(s);
        return true;
    }
    if (ch.mode == CHOICE_TOUCH_OF_INSANITY) {
        uint8_t hslot = ch.candidates[choice_idx];
        if (hslot < s.player.hand.count) {
            s.player.hand.cards[hslot].flags |= CF_FREE_COMBAT;
        }
        check_combat_end(s);
        return true;
    }
    if (ch.mode == CHOICE_DROPLET_PRECOG) {
        uint8_t drslot = ch.candidates[choice_idx];
        if (drslot < s.player.draw.count && s.player.hand.count < MAX_HAND) {
            CardInstance mv = s.player.draw.remove_at(drslot);
            s.player.hand.push_back(mv);
        }
        if (ch.pending_card.id == CardId::NONE) {
            check_combat_end(s);
            return true;
        }
        // SecretWeapon / SecretTechnique / SeekerStrike -> fall through to post-choice card finalization!
    }
    if (ch.mode == CHOICE_DISCOVER_CARD) {
        if (choice_idx >= 0 && choice_idx < 3) {
            CardId picked = ch.discover_ids[choice_idx];
            if (picked != CardId::NONE) {
                const bool free_this_turn = (ch.pending_draw == 0); // 0 = Potion/Discovery/Abundance (free), 1 = Toolbox (normal cost)
                CardInstance gen = make_generated_card(s, picked, free_this_turn);
                if (ch.pending_exhaust & 1) {
                    // Toolbox+Bellows OR Abundance: chosen card is upgraded!
                    upgrade_card_in_place(gen);
                }
                if (s.player.hand.count < MAX_HAND) {
                    s.player.hand.push_back(gen);
                } else if (s.player.discard.count < MAX_PILE) {
                    gen.flags &= static_cast<uint8_t>(~CF_FREE_TURN);
                    s.player.discard.push_back(gen);
                }
            }
        }
        if (ch.pending_card.id != CardId::NONE) {
            // Card-sourced Discover (Discovery / Abundance): keep bit1 (exhaust) and bit7 (0x80u is_dupe) intact for finalization!
        } else {
            if (!check_combat_end(s) && ch.pending_str == 1 && s.player.hand.count > 0) {
                // Toolbox + GamblingChip simultaneous ownership: chain GamblingChip right after Toolbox!
                s.choice = ChoiceState{};
                s.choice.mode = CHOICE_GAMBLERS_BREW;
                s.choice.pending_draw = 0;
                const uint8_t lim = std::min<uint8_t>(s.player.hand.count, MAX_HAND);
                for (uint8_t k = 0; k < lim; ++k) s.choice.candidates[k] = k;
                s.choice.candidates[lim] = 0xFF;
                s.choice.num_candidates = static_cast<uint8_t>(lim + 1);
                return true;
            }
            check_combat_end(s);
            return true;
        }
    }

    uint8_t target_slot = ch.candidates[choice_idx];
    if (ch.mode == CHOICE_EXHAUST_HAND) {
        if (target_slot < s.player.hand.count) {
            CardInstance ex = s.player.hand.remove_at(target_slot);
            exhaust_card(s, ex, false, 0);
        }
        if (ch.pending_draw > 0) draw_cards(s, ch.pending_draw, false, 0);
        if (ch.pending_str > 0) apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, ch.pending_str, true);
        if (ch.pending_card.id == CardId::NONE) {
            // Relic-sourced exhaust (ToastyMittens): no card destination!
            if (!check_combat_end(s)) check_unceasing_top(s, 0);
            return true;
        }
    } else if (ch.mode == CHOICE_UPGRADE_HAND) {
        if (target_slot < s.player.hand.count) {
            upgrade_card_in_place(s.player.hand.cards[target_slot]);
        }
    } else if (ch.mode == CHOICE_HEADBUTT_DISCARD) {
        if (target_slot < s.player.discard.count) {
            CardInstance mv = s.player.discard.remove_at(target_slot);
            if (s.player.draw.count < MAX_PILE) {
                for (int k = s.player.draw.count; k > 0; --k)
                    s.player.draw.cards[k] = s.player.draw.cards[k - 1];
                s.player.draw.cards[0] = mv;
                s.player.draw.count++;
            }
        }
    }

    // Post-choice Enchantment.OnPlay & AfterCardPlayed for choice cards (Headbutt, Armaments, BurningPact, Brand, TrueGrit+, Purity)
    if (ch.pending_card.enchant_id != 0 && s.player.hp > 0 && !s.done) {
        CardInstance& pc = ch.pending_card;
        switch (static_cast<EnchantId>(pc.enchant_id)) {
            case EnchantId::ADROIT: {
                // sts2.dll v0.114.0 (#1110): UnmovablePower counts distinct CardPlays (.DistinctBy(e => e.CardPlay)),
                // so a card that already gained block (Armaments / TrueGrit) must NOT increment block_cards_this_turn twice!
                const CardMeta pm = get_card_meta(pc.id);
                const bool card_already_blocked = (pm.base_blk > 0 || pm.upg_blk > 0);
                int32_t b = calc_card_block(s, static_cast<int32_t>(pc.enchant_amt), is_defend_card(pc.id));
                if (b > 0) {
                    gain_player_block(s, b, true);
                    if (!card_already_blocked) {
                        s.player.block_cards_this_turn++;
                    }
                    if ((s.player.relic_mask2 & RF2_PAELS_LEGION) && s.player.paels_legion_cd == 0) {
                        s.player.paels_legion_cd = 2;
                    }
                    if ((s.player.relic_mask & RF_VAMBRACE) && !(s.player.relic_flags & RRF_VAMBRACE_USD)) {
                        s.player.relic_flags |= RRF_VAMBRACE_USD;
                    }
                }
                break;
            }
            case EnchantId::CORRUPTED:
                deal_damage_to_player(s, 2, /*unblockable=*/true, /*is_powered_attack=*/false, nullptr, &ch.pending_rupture_str);
                break;
            case EnchantId::MOMENTUM:
                pc.enchant_extra = static_cast<int16_t>(std::min<int32_t>(999, static_cast<int32_t>(pc.enchant_extra) + static_cast<int32_t>(pc.enchant_amt)));
                break;
            case EnchantId::SOWN:
                if (!(pc.enchant_flags & CEF_USED)) {
                    s.player.energy = static_cast<int8_t>(std::min<int32_t>(99, static_cast<int32_t>(s.player.energy) + static_cast<int32_t>(pc.enchant_amt)));
                }
                pc.enchant_flags |= CEF_USED;
                break;
            case EnchantId::SWIFT:
                if (!(pc.enchant_flags & CEF_USED)) {
                    draw_cards(s, static_cast<int>(pc.enchant_amt), false, 1);
                }
                pc.enchant_flags |= CEF_USED;
                break;
            case EnchantId::GLAM:
            case EnchantId::VIGOROUS:
                pc.enchant_flags |= CEF_USED;
                break;
            case EnchantId::GOOPY:
                if (pc.enchant_amt < 250) pc.enchant_amt++;
                break;
            default:
                break;
        }
    }

    const bool is_dupe_choice = (ch.pending_exhaust & 0x80u) != 0;
    const bool do_exhaust_choice = (ch.mode == CHOICE_DISCOVER_CARD)
        ? ((ch.pending_exhaust & 2u) != 0)
        : ((ch.pending_exhaust & 1u) != 0);
    if (is_dupe_choice) {
        if (ch.pending_rupture_str > 0 && !s.done && s.player.hp > 0) {
            apply_power_ex(s, s.player.powers, PowerId::STRENGTH_POWER, ch.pending_rupture_str, true, false, 0);
        }
    } else {
        bool put_on_draw_top = false;
        {
            const CardMeta pm = get_card_meta(ch.pending_card.id);
            const CardType pt = get_effective_card_type(ch.pending_card, pm);
            if (pt != CT_POWER && !do_exhaust_choice) {
                int16_t reb = s.player.powers.get(PowerId::REBOUND_POWER);
                if (reb > 0) {
                    s.player.powers.set(PowerId::REBOUND_POWER, static_cast<int16_t>(reb - 1));
                    put_on_draw_top = true;
                } else if (pt == CT_ATTACK || pt == CT_SKILL) {
                    int16_t nost = s.player.powers.get(PowerId::NOSTALGIA_POWER);
                    if (nost > 0 && (s.player.attacks_played_turn + s.player.skills_played_turn) <= static_cast<uint16_t>(nost)) {
                        put_on_draw_top = true;
                    }
                }
            }
        }
        finish_card_destination(s, ch.pending_card, do_exhaust_choice, ch.pending_rupture_str, 0, put_on_draw_top);
    }
    check_unceasing_top(s, 0);
    return true;
}

inline bool step_first_legal_choice(CombatState& s) noexcept {
    if (s.done || s.choice.mode == CHOICE_NONE || s.choice.num_candidates == 0) return false;
    if (is_hand_choice_mode(s.choice.mode)) {
        uint8_t c0 = s.choice.candidates[0];
        return step_choice_action(s, (c0 == 0xFF) ? MAX_HAND : static_cast<int>(c0));
    }
    return step_choice_action(s, 0);
}

// Unified action execution:
//   0        = End Turn
//   1..60    = Play card i = (action - 1) / 6, target t = (action - 1) % 6
//   61..78   = Use potion slot = (action - 61) / 6 (0..2), target t = (action - 61) % 6 (0..5)
//   79..94   = Resolve mid-combat Choice (hand choices: 79+hand_slot & 89=Done; non-hand: 79+k)
//   100..111 = Use potion slot = 3 + (action - 100) / 6 (3..4), target t = (action - 100) % 6 (0..5) [v2.3]
inline bool step_action(CombatState& s, int action) noexcept {
    if (s.done) return false;
    if (s.choice.mode != CHOICE_NONE) {
        if (action >= 79 && action < 79 + MAX_CHOICE_CANDS) {
            return step_choice_action(s, action - 79);
        }
        return false;
    }
    if (action == 0) {
        end_player_turn(s);
        return true;
    }
    if (action >= 1 && action <= 60) {
        int hand_idx = (action - 1) / 6;
        int tgt_idx  = (action - 1) % 6;
        return play_card(s, hand_idx, tgt_idx);
    }
    if (action >= 61 && action <= 78) {
        int slot_idx = (action - 61) / 6;
        int tgt_idx  = (action - 61) % 6;
        return use_potion(s, slot_idx, tgt_idx);
    }
    if (action >= 100 && action <= 111) {
        int slot_idx = 3 + (action - 100) / 6;
        int tgt_idx  = (action - 100) % 6;
        return use_potion(s, slot_idx, tgt_idx);
    }
    return false;
}

// Initialize a standalone combat for RL training or fixed-seed evaluation
// Samples extra cards from ALL 85 singleplayer Ironclad cards!
inline void init_standalone_combat(
    CombatState& s,
    uint64_t seed_val,
    int encounter_idx,
    int min_extra_cards = 0,
    int max_extra_cards = 6,
    int min_start_hp = 35,
    int max_start_hp = 80) noexcept
{
    std::memset(&s, 0, sizeof(CombatState));
    s.next_sort_key = 100;
    s.shuffle_rng.seed(seed_val);
    s.combat_rng.seed(seed_val ^ 0xA0761D6478BD642FULL);
    s.monster_ai_rng.seed(seed_val ^ 0xE7037ED1A0B428DBULL);
    s.target_rng.seed(seed_val ^ 0x8EBC6AF09C88C6E3ULL);
    s.card_select_rng.seed(seed_val ^ 0x589965CC75374CC3ULL);

    auto& p = s.player;
    p.max_hp = 80;
    int16_t shp = (min_start_hp < max_start_hp)
        ? static_cast<int16_t>(s.combat_rng.next_int(min_start_hp, max_start_hp + 1))
        : static_cast<int16_t>(min_start_hp);
    p.hp = shp;
    p.max_energy = 3;
    p.potion_slots = 3;
    s.start_hp = shp;
    p.relics[0] = RelicId::BURNING_BLOOD;
    p.relic_count = 1;

    uint16_t sk = 1;
    auto push_deck = [&](CardId cid, bool upg) {
        CardInstance ci{};
        ci.id = cid;
        ci.sort_key = sk++;
        ci.cost_override = -1;
        const CardMeta m = get_card_meta(cid);
        if (m.meta_flags & CMF_EXHAUST) ci.flags |= CF_EXHAUST;
        if (upg) {
            ci.flags |= CF_UPGRADED;
            if (m.meta_flags & CMF_UPG_INNATE) ci.flags |= CF_INNATE;
        }
        p.draw.push_back(ci);
    };

    // Ironclad starter deck: 5 Strikes, 4 Defends, 1 Bash
    for (int i = 0; i < 5; ++i) push_deck(CardId::STRIKE_IRONCLAD, false);
    for (int i = 0; i < 4; ++i) push_deck(CardId::DEFEND_IRONCLAD, false);
    push_deck(CardId::BASH, false);

    // Randomly add 0..N extra cards from ALL 85 singleplayer Ironclad cards!
    int n_extra = (min_extra_cards < max_extra_cards)
        ? s.combat_rng.next_int(min_extra_cards, max_extra_cards + 1)
        : min_extra_cards;
    for (int i = 0; i < n_extra; ++i) {
        CardId cid = kAllIroncladCards[s.combat_rng.next_int(kNumIroncladCards)];
        bool upg = (s.combat_rng.next_int(4) == 0); // 25% upgraded
        push_deck(cid, upg);
    }

    // Initial draw pile shuffle (move Innate cards to top)
    s.shuffle_rng.unstable_shuffle(p.draw.cards, p.draw.count);
    std::stable_partition(p.draw.cards, p.draw.cards + p.draw.count,
                          [](const CardInstance& c) { return (c.flags & CF_INNATE) != 0; });

    // Spawn encounter
    int enc = encounter_idx % 3;
    s.encounter_type = static_cast<uint8_t>(enc);
    if (enc == 0) {
        s.num_enemies = 1;
        EnemyState& e = s.enemies[0];
        e.alive = 1; e.id = MonsterId::FUZZY_WURM_CRAWLER;
        e.max_hp = static_cast<int16_t>(s.combat_rng.next_int(55, 58));
        e.hp = e.max_hp;
    } else if (enc == 1) {
        s.num_enemies = 1;
        EnemyState& e = s.enemies[0];
        e.alive = 1; e.id = MonsterId::CUBEX_CONSTRUCT;
        e.max_hp = 65; e.hp = 65;
        e.block = 13;
        apply_power(e.powers, PowerId::ARTIFACT_POWER, 1);
    } else {
        s.num_enemies = 2;
        EnemyState& e0 = s.enemies[0];
        e0.alive = 1;
        if (s.combat_rng.next_int(2) == 0) {
            e0.id = MonsterId::LEAF_SLIME_M;
            e0.max_hp = static_cast<int16_t>(s.combat_rng.next_int(32, 36));
        } else {
            e0.id = MonsterId::TWIG_SLIME_M;
            e0.max_hp = static_cast<int16_t>(s.combat_rng.next_int(26, 29));
        }
        e0.hp = e0.max_hp;

        EnemyState& e1 = s.enemies[1];
        e1.alive = 1; e1.id = MonsterId::FLYCONID;
        e1.max_hp = static_cast<int16_t>(s.combat_rng.next_int(47, 50));
        e1.hp = e1.max_hp;
    }

    int16_t tot_ehp = 0;
    for (int i = 0; i < s.num_enemies; ++i) tot_ehp = static_cast<int16_t>(tot_ehp + s.enemies[i].max_hp);
    s.enemy_total_max_hp = tot_ehp;

    begin_player_turn(s);
}

inline float compute_enemy_dmg_pct(const CombatState& s) noexcept {
    if (s.enemy_total_max_hp <= 0) return 0.0f;
    int32_t rem = 0;
    for (int i = 0; i < s.num_enemies; ++i) {
        if (s.enemies[i].alive) rem += s.enemies[i].hp;
    }
    return std::clamp(1.0f - static_cast<float>(rem) / static_cast<float>(s.enemy_total_max_hp), 0.0f, 1.0f);
}

// Authentic STS2 v0.114.0 Act-tiered Ancient Energy & Full 99-Combat-Relic Sampler.
// Runs BEFORE initial draw shuffle & begin_player_turn() so every Turn-1 relic hook and Curse downside fires authentically!
inline void roll_authentic_sts2_relics_and_energy(
    CombatState& s,
    uint8_t act,
    uint8_t room_type,
    float relic_prob,
    uint64_t seed_val) noexcept
{
    auto& p = s.player;
    p.max_energy = 3;
    if (room_type == 2) p.relic_flags |= RRF_IS_ELITE_ROOM;
    else if (room_type == 3) p.relic_flags |= RRF_IS_BOSS_ROOM;

    Rng r;
    r.seed(seed_val ^ 0x517CC1B727220A95ULL);

    auto grant_lo = [&](uint64_t bit) noexcept {
        p.relic_mask |= bit;
        if (bit == RF_BLACK_BLOOD && p.relic_count == 1 && p.relics[0] == RelicId::BURNING_BLOOD) {
            p.relic_count = 0;
            p.relics[0] = RelicId::NONE;
        }
    };
    auto grant_hi = [&](uint64_t bit) noexcept {
        p.relic_mask2 |= bit;
        if (bit == RF2_BREAD) p.relic_flags |= RRF_BREAD_ACTIVE;
        if (bit == RF2_POTION_BELT) p.potion_slots = MAX_POTIONS;
        if (bit == RF2_BLOOD_SOAKED_ROSE && p.draw.count < MAX_PILE) {
            CardInstance curse{};
            curse.id = CardId::ENTHRALLED;
            curse.sort_key = s.next_sort_key++;
            curse.cost_override = -1;
            p.draw.push_back(curse);
        }
    };

    // 1. Authentic STS2 Ancient Energy & Relic Roll by Act (decompiled sts2.dll v0.114.0 odds!)
    //    - Act 1 (Neow 100%): 0% unconditional +1E (100% stay 3E!)
    //    - Act 2 (Darv 12.5%, Orobas/Pael/Tezcatara 29.17% each):
    //        12.03% unconditional +1E (with real downside), 17.01% conditional (PaelsFlesh/PumpkinCandle),
    //        7.29% SealOfGold, 63.67% non-energy (>63% stay 3E!)
    //    - Act 3 (Darv 6.25%, Nonupeipe/Tanx/Vakuu 31.25% each):
    //        Act 2 Ancient + 42.71% unconditional Act 3 +1E (always paired with real downside!)
    //        / 57.29% non-energy Act 3 Ancient -> ~50.4% stay 3E, ~44.5% 4E, ~5.1% 5E!
    if (act == 1) {
        if (relic_prob > 0.0f && r.next_int(100) < 25) {
            grant_hi(RF2_BOOMING_CONCH);
        }
    } else if (relic_prob > 0.0f && act >= 2) {
        // Act 2 Ancient roll (applies to both Act 2 and Act 3 runs)
        static constexpr uint64_t kAct2PlusE[] = {
            RF2_VELVET_CHOKER, RF2_PHILOSOPHERS_STONE, RF2_SOZU, RF2_ECTOPLASM, RF2_PRISMATIC_GEM,
        };
        static constexpr uint64_t kAct2NonEHi[] = {
            RF2_VERY_HOT_COCOA, RF2_SNECKO_EYE, RF2_PAELS_BLOOD, RF2_PAELS_TEARS, RF2_RADIANT_PEARL,
        };
        int r_a2 = r.next_int(10000);
        if (r_a2 < 1203) {
            grant_hi(kAct2PlusE[r.next_int(5)]);
            p.max_energy = static_cast<int8_t>(p.max_energy + 1);
        } else if (r_a2 < 2904) {
            if (r.next_int(2) == 0) {
                grant_hi(RF2_PAELS_FLESH);
            } else {
                grant_hi(RF2_PUMPKIN_CANDLE);
                p.relic_flags |= RRF_PUMPKIN_LIT;
            }
        } else if (r_a2 < 3633) {
            grant_hi(RF2_SEAL_OF_GOLD);
            p.relic_flags |= RRF_SEAL_HAS_GOLD;
        } else if (r_a2 < 6800) {
            int pick = r.next_int(7);
            if (pick < 5) grant_hi(kAct2NonEHi[pick]);
            else if (pick == 5) grant_lo(RF_RUNIC_PYRAMID);
            else grant_lo(RF_BLACK_BLOOD);
        }

        // Act 3 Ancient roll (42.71% unconditional +1E w/ real downside, 57.29% non-energy Act 3 Ancient)
        if (act >= 3) {
            static constexpr uint64_t kAct3PlusE[] = {
                RF2_VELVET_CHOKER, RF2_PHILOSOPHERS_STONE, RF2_SPIKED_GAUNTLETS,
                RF2_BLESSED_ANTLER, RF2_BLOOD_SOAKED_ROSE, RF2_WHISPERING_EARRING,
            };
            static constexpr uint64_t kAct3NonE[] = {
                RF2_DIAMOND_DIADEM, RF2_SAI, RF2_IRON_CLUB, RF2_THROWING_AXE,
                RF2_CROSSBOW, RF2_BRILLIANT_SCARF, RF2_JEWELED_MASK, RF2_FIDDLE,
            };
            int r_a3 = r.next_int(10000);
            if (r_a3 < 4271) {
                int start = r.next_int(6);
                uint64_t chosen = kAct3PlusE[start];
                for (int t = 0; t < 6; ++t) {
                    uint64_t cand = kAct3PlusE[(start + t) % 6];
                    if ((p.relic_mask2 & cand) == 0) { chosen = cand; break; }
                }
                if ((p.relic_mask2 & chosen) == 0) {
                    grant_hi(chosen);
                    p.max_energy = static_cast<int8_t>(p.max_energy + 1);
                }
            } else {
                int start = r.next_int(8);
                for (int t = 0; t < 8; ++t) {
                    uint64_t cand = kAct3NonE[(start + t) % 8];
                    if ((p.relic_mask2 & cand) == 0) {
                        grant_hi(cand);
                        break;
                    }
                }
            }
        }
    }

    // 2. Full 99-Combat-Relic Regular Pool Sampling (when relic_prob > 0):
    //    All 71 non-Ancient regular/shared/Ironclad/shop combat relics (62 in relic_mask + 9 in relic_mask2).
    if (relic_prob > 0.0f) {
        static constexpr uint8_t kRegularLoBits[] = {
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
            16, 17, 18, 19, 20, 21, 22,
            24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
            40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
            56, 57, 58, 59, 60, 61, 62, 63,
        };
        static constexpr uint8_t kRegularHiBits[] = {
            0, 1, 2, 3, 4, 5, 6, 7, 34,
        };
        constexpr int kNumLo = static_cast<int>(sizeof(kRegularLoBits) / sizeof(kRegularLoBits[0]));
        constexpr int kNumHi = static_cast<int>(sizeof(kRegularHiBits) / sizeof(kRegularHiBits[0]));
        constexpr int kNumReg = kNumLo + kNumHi; // 71 regular combat relics

        float eff_prob = relic_prob;
        int min_k = 1, max_k = 2;
        if (act == 1) {
            eff_prob = relic_prob * 0.45f;
            min_k = 1; max_k = 2;
        } else if (act == 2) {
            eff_prob = relic_prob;
            min_k = 1; max_k = 3;
        } else {
            eff_prob = std::min(0.95f, relic_prob * 1.40f);
            min_k = 2; max_k = 4;
        }
        int thresh = static_cast<int>(eff_prob * 10000.0f + 0.5f);
        if (r.next_int(10000) < thresh) {
            int k = min_k + r.next_int(max_k - min_k + 1);
            for (int j = 0; j < k; ++j) {
                int start = r.next_int(kNumReg);
                for (int t = 0; t < kNumReg; ++t) {
                    int idx = (start + t) % kNumReg;
                    if (idx < kNumLo) {
                        uint64_t bit = 1ULL << kRegularLoBits[idx];
                        if ((p.relic_mask & bit) == 0) { grant_lo(bit); break; }
                    } else {
                        uint64_t bit = 1ULL << kRegularHiBits[idx - kNumLo];
                        if ((p.relic_mask2 & bit) == 0) { grant_hi(bit); break; }
                    }
                }
            }
        }
    }

    // Initialize persistent cross-combat relic counters cleanly before Turn 1 starts!
    if (p.relic_mask & RF_NUNCHAKU) p.nunchaku_ctr = static_cast<uint8_t>(r.next_int(10));
    if (p.relic_mask & RF_PEN_NIB) p.pen_nib_ctr = static_cast<uint8_t>(r.next_int(10));
    if (p.relic_mask & RF_HAPPY_FLOWER) p.happy_flower_ctr = static_cast<uint8_t>(r.next_int(3));
    if (p.relic_mask & RF_PENDULUM) p.pendulum_ctr = static_cast<uint8_t>(r.next_int(3));
    if (p.relic_mask & RF_TUNING_FORK) p.tuning_fork_ctr = static_cast<uint8_t>(r.next_int(10));
    if (p.relic_mask2 & RF2_IRON_CLUB) p.iron_club_ctr = static_cast<uint8_t>(r.next_int(4));
    if ((p.relic_mask & RF_VENERABLE_TEA_SET) && r.next_int(100) < 35) p.relic_flags |= RRF_TEA_SET_RDY;
}

// Authentic STS2 v0.114.0 random Card Enchantment injection (respects exact card-type eligibility!)
inline void inject_random_sts2_enchantments(CombatState& s, float enchant_prob, uint64_t seed_val) noexcept {
    if (enchant_prob <= 0.0f) return;
    auto& p = s.player;
    if (p.draw.count == 0) return;

    Rng r;
    r.seed(seed_val ^ 0x6C62272E07BB0142ULL);
    int thresh = static_cast<int>(std::clamp(enchant_prob, 0.0f, 1.0f) * 10000.0f + 0.5f);
    if (r.next_int(10000) >= thresh) return;

    const int n_ench = 1 + r.next_int(2); // 1..2 enchanted cards in deck
    for (int k = 0; k < n_ench; ++k) {
        // Pick an un-enchanted playable card in draw pile
        int cands[MAX_PILE];
        int n_cands = 0;
        for (int i = 0; i < p.draw.count; ++i) {
            const CardInstance& c = p.draw.cards[i];
            if (c.enchant_id != 0) continue;
            const CardMeta cm = get_card_meta(c.id);
            if (cm.type == CT_ATTACK || cm.type == CT_SKILL || cm.type == CT_POWER) {
                cands[n_cands++] = i;
            }
        }
        if (n_cands == 0) break;
        CardInstance& card = p.draw.cards[cands[r.next_int(n_cands)]];
        const CardMeta cm = get_card_meta(card.id);
        const bool upg = (card.flags & CF_UPGRADED) != 0;
        const int16_t base_blk = upg ? cm.upg_blk : cm.base_blk;
        const int8_t base_cost = get_card_cost_in_combat(s, card);
        const bool has_exhaust = ((card.flags & CF_EXHAUST) != 0) || ((cm.meta_flags & CMF_EXHAUST) != 0);
        const bool is_basic_sd = (card.id == CardId::STRIKE_IRONCLAD || card.id == CardId::DEFEND_IRONCLAD);

        struct EnchOpt { EnchantId id; uint8_t amt_lo; uint8_t amt_hi; };
        EnchOpt opts[24];
        int n_opts = 0;
        auto add = [&](EnchantId id, uint8_t lo, uint8_t hi) {
            if (n_opts < 24) opts[n_opts++] = {id, lo, hi};
        };

        if (cm.type == CT_ATTACK) {
            add(EnchantId::SHARP, 2, 4);
            add(EnchantId::VIGOROUS, 6, 10);
            add(EnchantId::MOMENTUM, 2, 4);
            add(EnchantId::CORRUPTED, 0, 0);
            add(EnchantId::INSTINCT, 0, 0);
        }
        if ((base_blk > 0 && card.id != CardId::DRUM_OF_BATTLE && card.id != CardId::OFFERING && card.id != CardId::MAUL) ||
            card.id == CardId::FISTICUFFS || card.id == CardId::ENTRENCH) {
            add(EnchantId::NIMBLE, 2, 4);
        }
        if (is_defend_card(card.id)) {
            add(EnchantId::GOOPY, 1, 1);
        }
        if (cm.type == CT_SKILL) {
            add(EnchantId::IMBUED, 0, 0);
        }
        if (has_exhaust) {
            add(EnchantId::SOULS_POWER, 0, 0);
        }
        if (is_basic_sd) {
            add(EnchantId::SPIRAL, 0, 0);
        }
        if (cm.type == CT_ATTACK || cm.type == CT_SKILL) {
            add(EnchantId::ADROIT, 2, 4);
            add(EnchantId::INKY, 0, 0);
            add(EnchantId::GLAM, 0, 0);
            add(EnchantId::SOWN, 1, 1);
            add(EnchantId::SWIFT, 1, 2);
            add(EnchantId::STEADY, 0, 0);
            add(EnchantId::ROYALLY_APPROVED, 0, 0);
            add(EnchantId::TEZCATARAS_EMBER, 0, 0);
        }
        if (base_cost >= 0 && !(cm.meta_flags & CMF_XCOST) && is_card_playable_type(card.id, cm.type)) { // non-X playable card
            add(EnchantId::SLITHER, 0, 0);
        }
        if (base_cost >= 1) {
            add(EnchantId::SLUMBERING_ESSENCE, 0, 0);
        }
        add(EnchantId::PERFECT_FIT, 0, 0);

        if (n_opts > 0) {
            const EnchOpt& pick = opts[r.next_int(n_opts)];
            uint8_t amt = pick.amt_lo;
            if (pick.amt_hi > pick.amt_lo) {
                amt = static_cast<uint8_t>(pick.amt_lo + r.next_int(static_cast<int>(pick.amt_hi - pick.amt_lo + 1)));
            }
            apply_enchantment_on_card(card, pick.id, amt, false, 0);
        }
    }
}

// Authentic STS2 v0.114.0 random Combat Potion Belt injection (with Act 3 Boss 0.0 cost + DP cost jitter!)
inline void inject_random_sts2_potions(
    CombatState& s,
    int act,
    int room_type,
    float potion_prob,
    bool enable_potions,
    float cost_jitter_lo,
    float cost_jitter_hi,
    float zero_cost_prob,
    uint64_t seed_val) noexcept
{
    auto& p = s.player;
    const int base_slots = (s.ascension >= 4)
        ? ((p.relic_mask2 & RF2_POTION_BELT) ? 4 : 2)
        : ((p.relic_mask2 & RF2_POTION_BELT) ? MAX_POTIONS : 3);
    p.potion_slots = static_cast<uint8_t>(base_slots);

    // Clear belt cleanly first
    uint16_t ids[MAX_POTIONS] = {};
    float costs[MAX_POTIONS] = {};
    int filled = 0;

    if (potion_prob > 0.0f && !(p.relic_mask2 & RF2_SOZU)) {
        Rng r;
        r.seed(seed_val ^ 0x94D049BB133111EBULL);
        int thresh = static_cast<int>(std::clamp(potion_prob, 0.0f, 1.0f) * 10000.0f + 0.5f);
        if (r.next_int(10000) < thresh) {
            // Full Ironclad + Shared combat potion pool (kEntropicBrewPool + Fairy + FruitJuice + EntropicBrew)
            static constexpr PotionId kExtraPotions[3] = {
                PotionId::FAIRY_IN_A_BOTTLE, PotionId::FRUIT_JUICE, PotionId::ENTROPIC_BREW
            };
            const int pool_total = kNumEntropicBrewPool + 3;
            const int n_fill = 1 + r.next_int(base_slots); // 1..potion_slots
            const bool is_act3_boss = (act >= 3 && room_type == 3);
            const float j_lo = std::max(0.0f, cost_jitter_lo);
            const float j_hi = std::max(j_lo, cost_jitter_hi);
            const float z_p = std::clamp(zero_cost_prob, 0.0f, 1.0f);

            for (int i = 0; i < n_fill && i < MAX_POTIONS; ++i) {
                int idx = r.next_int(pool_total);
                PotionId pid = (idx < kNumEntropicBrewPool) ? kEntropicBrewPool[idx] : kExtraPotions[idx - kNumEntropicBrewPool];
                ids[i] = static_cast<uint16_t>(pid);
                if (is_act3_boss || (z_p > 0.0f && r.next_float() < z_p)) {
                    costs[i] = 0.0f;
                } else {
                    const PotionMeta pm = get_potion_meta(pid);
                    float jitter = j_lo + r.next_float() * (j_hi - j_lo);
                    costs[i] = std::clamp(pm.default_cost * jitter, 0.0f, MAX_POTION_COST);
                }
                filled++;
            }
        }
    }

    equip_potions(s, filled, ids, costs, base_slots, enable_potions);
}

// Initialize a realistic Act 1 / Act 2 / Act 3 combat using ALL 80 extracted sts2.dll encounters
// + diverse multi-archetype simulated drafting/upgrading/removal decks + authentic STS2 v0.114.0 energy/relics/enchantments/potions!
inline void init_full_act_combat(
    CombatState& s,
    uint64_t seed_val,
    int enc_counter,
    int act_filter = 0,          // 0 = all 80 encounters (Acts 1-3), 1/2/3 = specific Act
    float relic_prob = 0.0f,
    int ascension = 0,
    float enchant_prob = 0.0f,
    float potion_prob = 0.0f,
    bool enable_potions = false,
    float cost_jitter_lo = 0.5f,
    float cost_jitter_hi = 1.5f,
    float zero_cost_prob = 0.15f) noexcept
{
    std::memset(&s, 0, sizeof(CombatState));
    s.ascension = static_cast<uint8_t>(std::clamp(ascension, 0, 10));
    s.next_sort_key = 100;
    s.shuffle_rng.seed(seed_val);
    s.combat_rng.seed(seed_val ^ 0xA0761D6478BD642FULL);
    s.monster_ai_rng.seed(seed_val ^ 0xE7037ED1A0B428DBULL);
    s.target_rng.seed(seed_val ^ 0x8EBC6AF09C88C6E3ULL);
    s.card_select_rng.seed(seed_val ^ 0x589965CC75374CC3ULL);

    // Choose encounter guaranteeing EVERY SINGLE encounter across Act 1, 2, 3 is trained!
    int enc_idx = 0;
    if (act_filter == 1) {
        enc_idx = kAct1Encounters[enc_counter % kNumAct1Encounters];
    } else if (act_filter == 2) {
        enc_idx = kAct2Encounters[enc_counter % kNumAct2Encounters];
    } else if (act_filter == 3) {
        enc_idx = kAct3Encounters[enc_counter % kNumAct3Encounters];
    } else {
        // Balanced across Acts 1/2/3 (every single one of all 80 encounters visited systematically!)
        int act_pick = enc_counter % 3;
        int sub = enc_counter / 3;
        if (act_pick == 0) enc_idx = kAct1Encounters[sub % kNumAct1Encounters];
        else if (act_pick == 1) enc_idx = kAct2Encounters[sub % kNumAct2Encounters];
        else enc_idx = kAct3Encounters[sub % kNumAct3Encounters];
        // Extra 40% Boss/Elite emphasis so tough long fights get deep practice
        if (s.combat_rng.next_int(100) < 40) {
            for (int tries = 0; tries < 10; ++tries) {
                int cand = s.combat_rng.next_int(kNumExactEncounters);
                if (kExactEncounters[cand].room_type >= 2) { enc_idx = cand; break; }
            }
        }
    }

    const ExactEncounterDef& ee = kExactEncounters[enc_idx];
    s.use_extracted_enc = 1;
    s.extracted_enc_idx = static_cast<uint8_t>(enc_idx);
    s.act_num = ee.act;
    s.encounter_type = static_cast<uint8_t>(ee.act - 1); // 0=Act1, 1=Act2, 2=Act3 for per-Act eval tracking!

    auto& p = s.player;
    int max_hp = 80;
    if (ee.act == 2) max_hp = s.combat_rng.next_int(78, 93);
    else if (ee.act == 3) max_hp = s.combat_rng.next_int(80, 105);
    p.max_hp = static_cast<int16_t>(max_hp);

    // Realistic starting HP (higher before Bosses, wider range in mid-act)
    int min_hp = (ee.room_type == 3) ? (max_hp * 55 / 100) : (max_hp * 35 / 100);
    p.hp = static_cast<int16_t>(s.combat_rng.next_int(min_hp, max_hp + 1));
    s.start_hp = p.hp;

    p.max_energy = 3;
    p.relics[0] = RelicId::BURNING_BLOOD;
    p.relic_count = 1;
    p.potion_slots = (s.ascension >= 4) ? 2 : 3;

    // Generate realistic diverse Act 1-3 deck via simulated drafting + skipping + removals + smithing!
    generate_realistic_deck(s, ee.act, ee.room_type);

    // A5 AscendersBane: add ASCENDERS_BANE curse to deck (Ethereal, Unplayable, Eternal — NOT Innate per AscendersBane.cs!)
    if (s.ascension >= 5 && p.draw.count < MAX_PILE) {
        CardInstance ab{};
        ab.id = CardId::ASCENDERS_BANE;
        ab.sort_key = s.next_sort_key++;
        ab.cost_override = -1;
        ab.flags = static_cast<uint8_t>(CF_ETHEREAL);
        p.draw.push_back(ab);
    }

    // Authentic STS2 v0.114.0 Ancient energy relics & full 99-combat-relic sampling (BEFORE shuffle & Turn 1!)
    roll_authentic_sts2_relics_and_energy(s, ee.act, ee.room_type, relic_prob, seed_val);

    // A4 TightBelt: potion_slots = 2 (or 4 with POTION_BELT); A0-A3: 3 (or 5 with POTION_BELT)
    p.potion_slots = (s.ascension >= 4)
        ? ((p.relic_mask2 & RF2_POTION_BELT) ? 4 : 2)
        : ((p.relic_mask2 & RF2_POTION_BELT) ? MAX_POTIONS : 3);

    // Optional authentic STS2 Card Enchantment injection (BEFORE shuffle & Innate partition!)
    if (enchant_prob > 0.0f) {
        inject_random_sts2_enchantments(s, enchant_prob, seed_val);
    }

    // Shuffle initial draw pile with Innate cards on top
    s.shuffle_rng.unstable_shuffle(p.draw.cards, p.draw.count);
    std::stable_partition(p.draw.cards, p.draw.cards + p.draw.count,
                          [](const CardInstance& c) { return (c.flags & CF_INNATE) != 0; });

    // Spawn ALL enemies of this exact STS2 encounter (including 13 random-composition rules, A8/A9 stats, Plating T1 block, afflictions!)
    spawn_exact_encounter(s, enc_idx);
    int16_t tot_ehp = 0;
    for (int i = 0; i < s.num_enemies; ++i) tot_ehp = static_cast<int16_t>(std::min<int32_t>(30000, tot_ehp + s.enemies[i].max_hp));
    s.enemy_total_max_hp = tot_ehp;

    // Optional authentic STS2 Combat Potion Belt injection (BEFORE begin_player_turn so BeltBuckle never leaks +2 Dex onto Turn-1 auto-plays!)
    if (potion_prob > 0.0f || enable_potions) {
        inject_random_sts2_potions(
            s, ee.act, ee.room_type, potion_prob, enable_potions,
            cost_jitter_lo, cost_jitter_hi, zero_cost_prob, seed_val);
    }

    begin_player_turn(s);
}

// Exact Floor-1 A10 Starter-Deck Weak combat initializer (shared by PPO VectorEnv & IS-MCTS v2.3):
// 5 Strike, 4 Defend, 1 Bash (+1 Innate+Ethereal Ascender's Bane when asc >= 5),
// HP 55..80 / 80, 3 Energy, Burning Blood, Act 1 Weak encounter pool!
inline void init_starter_weak_combat_v23(
    CombatState& s,
    uint64_t seed_val,
    int enc_idx,
    int player_hp,
    int ascension) noexcept
{
    std::memset(&s, 0, sizeof(CombatState));
    s.ascension = static_cast<uint8_t>(std::clamp(ascension, 0, 10));
    s.next_sort_key = 100;
    s.shuffle_rng.seed(seed_val);
    s.combat_rng.seed(seed_val ^ 0xA0761D6478BD642FULL);
    s.monster_ai_rng.seed(seed_val ^ 0xE7037ED1A0B428DBULL);
    s.target_rng.seed(seed_val ^ 0x8EBC6AF09C88C6E3ULL);
    s.card_select_rng.seed(seed_val ^ 0x589965CC75374CC3ULL);

    enc_idx = std::clamp(enc_idx, 0, kNumExactEncounters - 1);
    const ExactEncounterDef& ee = kExactEncounters[enc_idx];
    s.use_extracted_enc = 1;
    s.extracted_enc_idx = static_cast<uint8_t>(enc_idx);
    s.act_num = ee.act;
    s.encounter_type = static_cast<uint8_t>(ee.act - 1);

    auto& p = s.player;
    p.max_hp = 80;
    p.hp = static_cast<int16_t>(std::clamp(player_hp, 55, 80));
    s.start_hp = p.hp;
    p.max_energy = 3;
    p.relics[0] = RelicId::BURNING_BLOOD;
    p.relic_count = 1;
    p.potion_slots = (s.ascension >= 4) ? 2 : 3;

    uint16_t sk = 1;
    auto push_starter = [&](CardId cid, uint8_t extra_flags) {
        CardInstance ci{};
        ci.id = cid;
        ci.sort_key = sk++;
        ci.cost_override = -1;
        ci.flags = extra_flags;
        p.draw.push_back(ci);
    };
    for (int k = 0; k < 5; ++k) push_starter(CardId::STRIKE_IRONCLAD, 0);
    for (int k = 0; k < 4; ++k) push_starter(CardId::DEFEND_IRONCLAD, 0);
    push_starter(CardId::BASH, 0);
    if (s.ascension >= 5) {
        push_starter(CardId::ASCENDERS_BANE, static_cast<uint8_t>(CF_ETHEREAL));
    }

    s.shuffle_rng.unstable_shuffle(p.draw.cards, p.draw.count);
    std::stable_partition(
        p.draw.cards, p.draw.cards + p.draw.count,
        [](const CardInstance& c) { return (c.flags & CF_INNATE) != 0; });

    spawn_exact_encounter(s, enc_idx);
    int16_t tot_ehp = 0;
    for (int i = 0; i < s.num_enemies; ++i) {
        tot_ehp = static_cast<int16_t>(std::min<int32_t>(30000, tot_ehp + s.enemies[i].max_hp));
    }
    s.enemy_total_max_hp = tot_ehp;
    begin_player_turn(s);
}

// Initialize a combat with a caller-specified exact deck & encounter index (for DeckEvaluator counterfactual rollouts!)
inline void init_custom_deck_combat(
    CombatState& s,
    uint64_t seed_val,
    int enc_idx,
    int player_hp,
    int player_max_hp,
    int max_energy,
    const int32_t* card_ids,
    const uint8_t* card_upgs,
    int deck_len,
    uint8_t ascension = 0) noexcept
{
    std::memset(&s, 0, sizeof(CombatState));
    s.ascension = std::min<uint8_t>(10, ascension);
    s.next_sort_key = 100;
    s.shuffle_rng.seed(seed_val);
    s.combat_rng.seed(seed_val ^ 0xA0761D6478BD642FULL);
    s.monster_ai_rng.seed(seed_val ^ 0xE7037ED1A0B428DBULL);
    s.target_rng.seed(seed_val ^ 0x8EBC6AF09C88C6E3ULL);
    s.card_select_rng.seed(seed_val ^ 0x589965CC75374CC3ULL);

    enc_idx = std::clamp(enc_idx, 0, kNumExactEncounters - 1);
    const ExactEncounterDef& ee = kExactEncounters[enc_idx];
    s.use_extracted_enc = 1;
    s.extracted_enc_idx = static_cast<uint8_t>(enc_idx);
    s.act_num = ee.act;
    s.encounter_type = static_cast<uint8_t>(ee.act - 1);

    auto& p = s.player;
    p.max_hp = static_cast<int16_t>(std::max(1, player_max_hp));
    p.hp = static_cast<int16_t>(std::clamp(player_hp, 1, static_cast<int>(p.max_hp)));
    s.start_hp = p.hp;
    p.max_energy = static_cast<int8_t>(std::clamp(max_energy, 1, 10));
    p.potion_slots = (s.ascension >= 4) ? 2 : 3;
    p.relics[0] = RelicId::BURNING_BLOOD;
    p.relic_count = 1;

    uint16_t sk = 1;
    int lim = std::min<int>(deck_len, MAX_PILE);
    for (int i = 0; i < lim; ++i) {
        CardId cid = static_cast<CardId>(card_ids[i]);
        CardInstance ci{};
        ci.id = cid;
        ci.sort_key = sk++;
        ci.cost_override = -1;
        const CardMeta m = get_card_meta(cid);
        bool upg = (card_upgs && card_upgs[i]);
        if ((m.meta_flags & CMF_EXHAUST) && !(upg && (m.meta_flags & CMF_UPG_NO_EXHAUST))) ci.flags |= CF_EXHAUST;
        if ((m.meta_flags & CMF_ETHEREAL) && !(upg && (m.meta_flags & CMF_UPG_NO_ETHEREAL))) ci.flags |= CF_ETHEREAL;
        if (m.meta_flags & CMF_INNATE) ci.flags |= CF_INNATE;
        if (m.meta_flags & CMF_RETAIN) ci.flags |= CF_RETAIN;
        if (upg) {
            ci.flags |= CF_UPGRADED;
            if (m.meta_flags & CMF_UPG_INNATE) ci.flags |= CF_INNATE;
            if (m.meta_flags & CMF_UPG_RETAIN) ci.flags |= CF_RETAIN;
        }
        p.draw.push_back(ci);
    }

    s.shuffle_rng.unstable_shuffle(p.draw.cards, p.draw.count);
    std::stable_partition(p.draw.cards, p.draw.cards + p.draw.count,
                          [](const CardInstance& c) { return (c.flags & CF_INNATE) != 0; });

    spawn_exact_encounter(s, enc_idx);
    int16_t tot_ehp = 0;
    for (int i = 0; i < s.num_enemies; ++i) tot_ehp = static_cast<int16_t>(std::min<int32_t>(30000, tot_ehp + s.enemies[i].max_hp));
    s.enemy_total_max_hp = tot_ehp;

    begin_player_turn(s);
}

// Extended custom-deck combat init with full 128-bit CombatRelicFlags + CombatRelicFlags2 + optional packed card enchantments & ascension!
inline void init_custom_deck_combat_ex(
    CombatState& s,
    uint64_t seed_val,
    int enc_idx,
    int player_hp,
    int player_max_hp,
    int max_energy,
    const int32_t* card_ids,
    const uint8_t* card_upgs,
    int deck_len,
    uint64_t relic_lo,
    uint64_t relic_hi,
    uint16_t init_relic_flags = 0,
    uint8_t potions_held = 0,
    const uint16_t* card_enchs = nullptr,
    uint8_t ascension = 0,
    const int16_t* card_miscs = nullptr,
    bool auto_begin_turn = true) noexcept
{
    std::memset(&s, 0, sizeof(CombatState));
    s.ascension = std::min<uint8_t>(10, ascension);
    s.next_sort_key = 100;
    s.shuffle_rng.seed(seed_val);
    s.combat_rng.seed(seed_val ^ 0xA0761D6478BD642FULL);
    s.monster_ai_rng.seed(seed_val ^ 0xE7037ED1A0B428DBULL);
    s.target_rng.seed(seed_val ^ 0x8EBC6AF09C88C6E3ULL);
    s.card_select_rng.seed(seed_val ^ 0x589965CC75374CC3ULL);

    enc_idx = std::clamp(enc_idx, 0, kNumExactEncounters - 1);
    const ExactEncounterDef& ee = kExactEncounters[enc_idx];
    s.use_extracted_enc = 1;
    s.extracted_enc_idx = static_cast<uint8_t>(enc_idx);
    s.act_num = ee.act;
    s.encounter_type = static_cast<uint8_t>(ee.act - 1);

    auto& p = s.player;
    p.max_hp = static_cast<int16_t>(std::max(1, player_max_hp));
    p.hp = static_cast<int16_t>(std::clamp(player_hp, 1, static_cast<int>(p.max_hp)));
    s.start_hp = p.hp;
    p.max_energy = static_cast<int8_t>(std::clamp(max_energy, 1, 10));
    p.relic_mask = relic_lo;
    p.relic_mask2 = relic_hi;
    p.relic_flags = init_relic_flags;
    p.potions_held_count = potions_held;
    p.potion_slots = (s.ascension >= 4)
        ? ((relic_hi & RF2_POTION_BELT) ? 4 : 2)
        : ((relic_hi & RF2_POTION_BELT) ? MAX_POTIONS : 3);
    if (ee.room_type == 2) p.relic_flags |= RRF_IS_ELITE_ROOM;
    else if (ee.room_type == 3) p.relic_flags |= RRF_IS_BOSS_ROOM;
    if (relic_hi & RF2_BREAD) p.relic_flags |= RRF_BREAD_ACTIVE;

    if (relic_lo & RF_BLACK_BLOOD) {
        p.relic_count = 0;
        p.relics[0] = RelicId::NONE;
    } else {
        p.relics[0] = RelicId::BURNING_BLOOD;
        p.relic_count = 1;
    }

    uint16_t sk = 1;
    int lim = std::min<int>(deck_len, MAX_PILE);
    for (int i = 0; i < lim; ++i) {
        CardId cid = static_cast<CardId>(card_ids[i]);
        CardInstance ci{};
        ci.id = cid;
        ci.sort_key = sk++;
        ci.cost_override = -1;
        const CardMeta m = get_card_meta(cid);
        bool upg = (card_upgs && card_upgs[i]);
        if ((m.meta_flags & CMF_EXHAUST) && !(upg && (m.meta_flags & CMF_UPG_NO_EXHAUST))) ci.flags |= CF_EXHAUST;
        if ((m.meta_flags & CMF_ETHEREAL) && !(upg && (m.meta_flags & CMF_UPG_NO_ETHEREAL))) ci.flags |= CF_ETHEREAL;
        if (m.meta_flags & CMF_INNATE) ci.flags |= CF_INNATE;
        if (m.meta_flags & CMF_RETAIN) ci.flags |= CF_RETAIN;
        if (upg) {
            ci.flags |= CF_UPGRADED;
            if (m.meta_flags & CMF_UPG_INNATE) ci.flags |= CF_INNATE;
            if (m.meta_flags & CMF_UPG_RETAIN) ci.flags |= CF_RETAIN;
        }
        if (card_enchs && card_enchs[i] != 0) {
            unpack_card_enchant(ci, card_enchs[i]);
        }
        if (card_miscs && card_miscs[i] != 0) {
            ci.misc = card_miscs[i];
        }
        p.draw.push_back(ci);
    }

    s.shuffle_rng.unstable_shuffle(p.draw.cards, p.draw.count);
    std::stable_partition(p.draw.cards, p.draw.cards + p.draw.count,
                          [](const CardInstance& c) { return (c.flags & CF_INNATE) != 0; });

    spawn_exact_encounter(s, enc_idx);
    int16_t tot_ehp = 0;
    for (int i = 0; i < s.num_enemies; ++i) tot_ehp = static_cast<int16_t>(std::min<int32_t>(30000, tot_ehp + s.enemies[i].max_hp));
    s.enemy_total_max_hp = tot_ehp;

    if (auto_begin_turn) {
        begin_player_turn(s);
    }
}

} // namespace sts2
