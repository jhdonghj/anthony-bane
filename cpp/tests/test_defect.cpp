// Comprehensive C++20 verification suite for The Defect (CHAR_DEFECT = 5, STS2 v0.114.0).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sts2/sim/run_engine.hpp"
#include "sts2/obs/obs_encoder.hpp"
#include "sts2/search/determinize.hpp"
#include "sts2/search/lethal_solver.hpp"
#include "sts2/search/mcts_tree.hpp"

using namespace sts2;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::printf("  [FAIL] %s (line %d)\n", (msg), __LINE__);                               \
            ok = false;                                                                            \
        }                                                                                          \
    } while (0)

static void report(const char* name, bool ok) {
    if (ok) {
        std::printf("[PASS] %s\n", name);
        g_pass++;
    } else {
        std::printf("[FAIL] %s\n", name);
        g_fail++;
    }
}

static CardInstance mk(CardId id, bool upg = false, int16_t misc = 0) {
    CardInstance c{};
    c.id = id;
    c.cost_override = -1;
    c.misc = misc;
    if (upg) c.flags |= CF_UPGRADED;
    const CardMeta m = get_card_meta(id);
    if ((m.meta_flags & CMF_EXHAUST) && !(upg && (m.meta_flags & CMF_UPG_NO_EXHAUST))) c.flags |= CF_EXHAUST;
    if ((m.meta_flags & CMF_ETHEREAL) && !(upg && (m.meta_flags & CMF_UPG_NO_ETHEREAL))) c.flags |= CF_ETHEREAL;
    if ((m.meta_flags & CMF_RETAIN) || (upg && (m.meta_flags & CMF_UPG_RETAIN))) c.flags |= CF_RETAIN;
    if ((m.meta_flags & CMF_INNATE) || (upg && (m.meta_flags & CMF_UPG_INNATE))) c.flags |= CF_INNATE;
    return c;
}

static CombatState mk_defect_combat(
    std::initializer_list<CardInstance> hand,
    std::initializer_list<CardInstance> draw,
    int num_enemies = 1,
    int16_t enemy_hp = 100,
    int8_t energy = 5,
    uint8_t orb_slots = 3,
    uint64_t seed = 12345ULL)
{
    CombatState s{};
    s.combat_rng.seed(seed);
    s.card_select_rng.seed(seed ^ 0x9E3779B97F4A7C15ULL);
    s.round_num = 1;
    s.act_num = 1;
    s.floor_num = 5;
    s.ascension = 10;
    s.next_sort_key = 1;
    auto& p = s.player;
    p.character = CHAR_DEFECT;
    p.hp = 60;
    p.max_hp = 75;
    p.energy = energy;
    p.max_energy = 3;
    p.orb_slot_count = orb_slots;
    p.turn_num = 1;
    p.is_player_turn = 1;
    p.potion_slots = 3;
    s.potions_enabled = 1;
    for (auto c : hand) { c.sort_key = s.next_sort_key++; p.hand.push_back(c); }
    for (auto c : draw) { c.sort_key = s.next_sort_key++; p.draw.push_back(c); }
    s.num_enemies = static_cast<uint8_t>(num_enemies);
    for (int i = 0; i < num_enemies; ++i) {
        auto& e = s.enemies[i];
        e.alive = 1;
        e.id = MonsterId::GREMLIN_MERC;
        e.hp = enemy_hp;
        e.max_hp = enemy_hp;
        e.slot_idx = static_cast<uint8_t>(i);
        e.turn_order = static_cast<uint8_t>(i);
        e.intent_type = INTENT_ATTACK;
        e.intent_dmg = 8;
        e.intent_hits = 1;
    }
    return s;
}

// ============================================================================
// 1. Starter Kit, Pools, Metadata, Relics & Ancients
// ============================================================================
static void test_1_starter_pools_and_metadata() {
    bool ok = true;
    RunState r{};
    run_reset(r, 42ULL, 10, 0.0f, CHAR_DEFECT);
    CHECK(r.character == CHAR_DEFECT, "CHAR_DEFECT set");
    CHECK(r.max_hp == 75 && r.hp == 60, "A10 Defect HP 60/75");
    CHECK(r.gold == 99 && r.base_max_energy == 3, "99g and 3 base energy");
    CHECK(r.defect_relic_mask == DRF_CRACKED_CORE, "Starter relic CRACKED_CORE");
    CHECK(r.deck_count == 11, "A10 starter deck size 11 (10 + AscendersBane)");
    int c_str = 0, c_def = 0, c_zap = 0, c_dual = 0;
    for (int i = 0; i < r.deck_count; ++i) {
        if (r.deck[i].id == CardId::STRIKE_DEFECT) c_str++;
        else if (r.deck[i].id == CardId::DEFEND_DEFECT) c_def++;
        else if (r.deck[i].id == CardId::ZAP) c_zap++;
        else if (r.deck[i].id == CardId::DUALCAST) c_dual++;
    }
    CHECK(c_str == 4 && c_def == 4 && c_zap == 1 && c_dual == 1, "Starter deck 4/4/1/1");

    // A0 HP should be 75/75 and deck size 10
    RunState r0{};
    run_reset(r0, 42ULL, 0, 0.0f, CHAR_DEFECT);
    CHECK(r0.hp == 75 && r0.max_hp == 75 && r0.deck_count == 10, "A0 Defect HP 75/75 and deck size 10");

    // Verify all 86 SP cards + FUEL have valid metadata and support check
    for (int i = 0; i < kNumDefectCards; ++i) {
        CardId cid = kAllDefectCards[i];
        CHECK(is_defect_supported_card(cid), "All 86 Defect SP cards supported");
        CardMeta m = get_card_meta(cid);
        CHECK(m.type == CT_ATTACK || m.type == CT_SKILL || m.type == CT_POWER, "Valid card type");
    }
    CHECK(is_defect_supported_card(CardId::FUEL), "FUEL token supported");
    CHECK(!is_defect_supported_card(CardId::ENERGY_SURGE), "MP ENERGY_SURGE excluded");
    CHECK(!is_defect_supported_card(CardId::HIBERNATE), "MP HIBERNATE excluded");
    CHECK(!is_defect_supported_card(CardId::IGNITION), "MP IGNITION excluded");
    CHECK(!is_defect_supported_card(CardId::IMITATION_LEARNING), "MP IMITATION_LEARNING excluded");
    CHECK(!is_defect_supported_card(CardId::ONE_FOR_ALL), "MP ONE_FOR_ALL excluded");

    // Generatable pools: 28 Atk + 19 Pwr + 33 Skl = 80
    CHECK(kNumDefectGeneratable == 80, "80 generatable Defect cards");
    CHECK(kNum_kDraftDefectCommon == 20 && kNum_kDraftDefectUncommon == 35 && kNum_kDraftDefectRare == 25, "Draft rarity counts 20/35/25");
    CHECK(kNumDefectRelics == 9 && kDefectRelicCatBase == 300 && kNumAllRelicCatalog == 309, "9 Defect relics at 300..308");

    // Ancient / Event transformations: TouchOfOrobas, DustyTome, ArchaicTooth
    RunState ra{};
    run_reset(ra, 101ULL, 10, 0.0f, CHAR_DEFECT);
    run_obtain_relic(ra, kCatIdx_TOUCH_OF_OROBAS);
    CHECK((ra.defect_relic_mask & DRF_CRACKED_CORE) == 0 && (ra.defect_relic_mask & DRF_INFUSED_CORE) != 0,
          "TouchOfOrobas upgrades CrackedCore -> InfusedCore");

    RunState rd{};
    run_reset(rd, 102ULL, 10, 0.0f, CHAR_DEFECT);
    int pre_n = rd.deck_count;
    run_obtain_relic(rd, kCatIdx_DUSTY_TOME);
    CHECK(rd.deck_count == pre_n + 1 && rd.deck[pre_n].id == CardId::BIASED_COGNITION && rd.deck[pre_n].upgraded == 1,
          "DustyTome adds BiasedCognition+");

    RunState rt{};
    run_reset(rt, 103ULL, 10, 0.0f, CHAR_DEFECT);
    run_obtain_relic(rt, kCatIdx_ARCHAIC_TOOTH);
    bool has_quad = false, has_dual = false;
    for (int i = 0; i < rt.deck_count; ++i) {
        if (rt.deck[i].id == CardId::QUADCAST) has_quad = true;
        if (rt.deck[i].id == CardId::DUALCAST) has_dual = true;
    }
    CHECK(has_quad && !has_dual, "ArchaicTooth transforms Dualcast -> Quadcast");

    // Reward pools never leak MP or cross-class cards
    for (int t = 0; t < 150; ++t) {
        populate_card_reward(r, t % 3);
        for (int i = 0; i < r.num_card_offers; ++i) {
            CHECK(is_defect_supported_card(r.card_offers[i].id), "Card reward strictly supported Defect card");
        }
    }
    // Transform of Ancient Defect card goes to colorless pool
    CHECK(is_transform_colorless_source(CardId::BIASED_COGNITION) && is_transform_colorless_source(CardId::QUADCAST),
          "Ancient Defect cards transform into colorless pool");

    report("1. Defect Starter Kit, 86-Card Pools, Metadata & Ancient Parity", ok);
}

// ============================================================================
// 2. Complete 5-Orb Engine (Focus, InfusedCore, GoldPlatedCables, Glass, Dark, Plasma)
// ============================================================================
static void test_2_orb_engine_mechanics() {
    bool ok = true;

    // 2a. Focus clamp >= 0 BEFORE InfusedCore +1 Lightning!
    {
        CombatState s = mk_defect_combat({}, {}, 1, 100, 3, 3);
        s.player.defect_relic_mask |= DRF_INFUSED_CORE;
        s.player.powers.set(PowerId::FOCUS_POWER, -10);
        CHECK(modify_orb_value(s, 3, ORB_LIGHTNING) == 1, "InfusedCore adds +1 AFTER Focus clamp (max(0, 3-10)+1 == 1)");
        CHECK(modify_orb_value(s, 8, ORB_LIGHTNING) == 1, "InfusedCore Evoke with -10 Focus == 1");
        CHECK(modify_orb_value(s, 2, ORB_FROST) == 0, "Frost clamped to 0 under -10 Focus");
        s.player.powers.set(PowerId::FOCUS_POWER, 2);
        CHECK(modify_orb_value(s, 3, ORB_LIGHTNING) == 6, "Lightning passive 3+2+1 == 6 with +2 Focus & InfusedCore");
        CHECK(modify_orb_value(s, 8, ORB_LIGHTNING) == 11, "Lightning evoke 8+2+1 == 11 with +2 Focus & InfusedCore");
    }

    // 2b. GlassOrb: starts at 4, passive deals modify(4) AoE & decays to 3; evoke deals modify(charge)*2 AoE!
    {
        CombatState s = mk_defect_combat({}, {}, 2, 50, 3, 3);
        s.player.powers.set(PowerId::FOCUS_POWER, 2);
        channel_orb(s, ORB_GLASS);
        CHECK(s.player.orb_count == 1 && s.player.orbs[0].type == ORB_GLASS && s.player.orbs[0].charge == 4, "Glass init charge=4");
        trigger_orb_passive(s, 0, -1, false); // 4+2 = 6 AoE, charge -> 3
        CHECK(s.enemies[0].hp == 44 && s.enemies[1].hp == 44 && s.player.orbs[0].charge == 3, "Glass passive deals 6 AoE and decays charge 4->3");
        // Decay all the way to 0: with +2 Focus, even at charge=0, modify_orb_value(0)+2 = 2 > 0!
        s.player.orbs[0].charge = 0;
        trigger_orb_passive(s, 0, -1, false);
        CHECK(s.enemies[0].hp == 42 && s.enemies[1].hp == 42 && s.player.orbs[0].charge == 0, "Glass at base 0 with +2 Focus still deals 2 AoE!");
        // Evoke Glass at charge=3 with +2 Focus -> (3+2)*2 = 10 AoE!
        s.player.orbs[0].charge = 3;
        evoke_orb_at(s, 0, true);
        CHECK(s.enemies[0].hp == 32 && s.enemies[1].hp == 32 && s.player.orb_count == 0, "Glass evoke deals (3+2)*2=10 AoE");
    }

    // 2c. GoldPlatedCables: triggers Orbs[0] passive an extra time ONLY when affected_by_hooks=true (EOT / EmotionChip), NOT Loop/Darkness/TeslaCoil
    {
        CombatState s = mk_defect_combat({mk(CardId::DARKNESS), mk(CardId::TESLA_COIL)}, {}, 1, 100, 5, 3);
        s.player.defect_relic_mask |= DRF_GOLD_PLATED_CABLES;
        channel_orb(s, ORB_DARK); // charge=6
        // Darkness (hooks=false): channels 1 Dark (queue: [Dark(6), Dark(6)]) and triggers ALL Dark passives once (+6 each -> [12, 12])!
        CHECK(play_card(s, 0, 0), "Darkness plays");
        CHECK(s.player.orb_count == 2 && s.player.orbs[0].charge == 12 && s.player.orbs[1].charge == 12,
              "Darkness channels Dark and triggers Dark passives once (hooks=false ignores GoldPlatedCables)");
        // EOT (hooks=true): triggers Orbs[0] Dark passive TWICE (+12 -> 24) and Orbs[1] once (+6 -> 18)!
        trigger_orbs_turn_end(s);
        CHECK(s.player.orbs[0].charge == 24 && s.player.orbs[1].charge == 18,
              "EOT triggers Orbs[0] twice with GoldPlatedCables (12->24) and Orbs[1] once (12->18)");
        // Evoke Dark hits lowest-HP enemy for 24 (NOT modified by Focus again)
        s.player.powers.set(PowerId::FOCUS_POWER, 5);
        evoke_orb_at(s, 0, true);
        CHECK(s.enemies[0].hp == 76, "Dark evoke deals stored 24 dmg without double-applying Focus");
    }

    // 2d. Defect at 0 orb slots (after BulkUp) does NOT auto-add a slot on channel_orb, whereas non-Defect DOES!
    {
        CombatState sd = mk_defect_combat({}, {}, 1, 50, 3, 0);
        channel_orb(sd, ORB_LIGHTNING);
        CHECK(sd.player.orb_slot_count == 0 && sd.player.orb_count == 0, "Defect with 0 orb slots cannot channel");

        CombatState si = mk_defect_combat({}, {}, 1, 50, 3, 0);
        si.player.character = CHAR_IRONCLAD;
        channel_orb(si, ORB_LIGHTNING);
        CHECK(si.player.orb_slot_count == 1 && si.player.orb_count == 1, "Non-Defect with 0 orb slots auto-gains 1 slot");
    }

    // 2e. Plasma start-of-turn +1E, evoke +2E; full-queue channel auto-evokes front orb
    {
        CombatState s = mk_defect_combat({}, {}, 1, 50, 1, 2);
        channel_orb(s, ORB_PLASMA);
        channel_orb(s, ORB_FROST);
        trigger_orbs_turn_start(s);
        CHECK(s.player.energy == 2, "Plasma start-of-turn gives +1E");
        channel_orb(s, ORB_LIGHTNING); // Evokes Plasma (+2E -> 4E), queue now [Frost, Lightning]
        CHECK(s.player.energy == 4 && s.player.orb_count == 2 && s.player.orbs[0].type == ORB_FROST && s.player.orbs[1].type == ORB_LIGHTNING,
              "Full queue auto-evokes front Plasma (+2E) and shifts queue");
    }

    report("2. 5-Orb Engine (Focus/InfusedCore/Glass/GoldPlatedCables/0-Slot/Plasma)", ok);
}

// ============================================================================
// 3. All 9 Defect Relics & 3 Defect Potions
// ============================================================================
static void test_3_relics_and_potions() {
    bool ok = true;

    // 3a. CrackedCore, DataDisk, PowerCell, RunicCapacitor, SymbioticVirus at Turn 1 start
    {
        RunState r{};
        run_reset(r, 777ULL, 10, 0.0f, CHAR_DEFECT);
        r.defect_relic_mask |= DRF_DATA_DISK | DRF_POWER_CELL | DRF_RUNIC_CAPACITOR | DRF_SYMBIOTIC_VIRUS;
        start_run_combat(r, 0, false);
        const auto& p = r.combat.player;
        CHECK(p.powers.get(PowerId::FOCUS_POWER) == 1, "DataDisk grants +1 Focus T1");
        CHECK(p.orb_slot_count == 6, "3 base + 3 RunicCapacitor = 6 orb slots");
        CHECK(p.orb_count == 2 && p.orbs[0].type == ORB_LIGHTNING && p.orbs[1].type == ORB_DARK,
              "CrackedCore (Lightning) + SymbioticVirus (Dark) channeled T1");
        CHECK(p.hand.count >= 5, "PowerCell draws 0-cost cards T1 (or normal hand if none)");
    }

    // 3b. InfusedCore channels 3 Lightning on Turn 1
    {
        RunState r{};
        run_reset(r, 888ULL, 10, 0.0f, CHAR_DEFECT);
        r.defect_relic_mask = DRF_INFUSED_CORE;
        start_run_combat(r, 0, false);
        CHECK(r.combat.player.orb_count == 3 &&
              r.combat.player.orbs[0].type == ORB_LIGHTNING &&
              r.combat.player.orbs[1].type == ORB_LIGHTNING &&
              r.combat.player.orbs[2].type == ORB_LIGHTNING,
              "InfusedCore channels 3 Lightning T1");
    }

    // 3c. Metronome: triggers 30 unpowered AoE damage on exact 7th orb channeled (once per combat)
    {
        CombatState s = mk_defect_combat({}, {}, 2, 100, 3, 10);
        s.player.defect_relic_mask |= DRF_METRONOME;
        for (int i = 0; i < 6; ++i) channel_orb(s, ORB_FROST);
        CHECK(s.enemies[0].hp == 100 && s.enemies[1].hp == 100 && s.player.metronome_orbs_channeled == 6,
              "Metronome does not fire before 7th orb");
        channel_orb(s, ORB_FROST);
        CHECK(s.enemies[0].hp == 70 && s.enemies[1].hp == 70 && s.player.metronome_orbs_channeled == 7,
              "Metronome deals 30 AoE on exact 7th orb");
        channel_orb(s, ORB_FROST);
        CHECK(s.enemies[0].hp == 70 && s.enemies[1].hp == 70, "Metronome fires only once per combat");
    }

    // 3d. EmotionChip: arms when taking unblocked HP damage, triggers all orb passives (with GoldPlatedCables!) next turn start
    {
        CombatState s = mk_defect_combat({}, {mk(CardId::STRIKE_DEFECT), mk(CardId::STRIKE_DEFECT), mk(CardId::STRIKE_DEFECT), mk(CardId::STRIKE_DEFECT), mk(CardId::STRIKE_DEFECT)}, 1, 100, 3, 3);
        s.player.defect_relic_mask |= DRF_EMOTION_CHIP | DRF_GOLD_PLATED_CABLES;
        channel_orb(s, ORB_DARK); // charge=6
        deal_damage_to_player(s, 5); // 5 unblocked damage -> arms EmotionChip!
        CHECK(s.player.hp == 55 && (s.player.defect_turn_flags & DTF_EMOTION_CHIP_RDY) != 0,
              "EmotionChip arms on unblocked HP damage");
        end_player_turn(s);
        // EOT: Dark passive twice (GoldPlatedCables) -> 6+12 = 18;
        // Turn 2 start: EmotionChip triggers Dark passive twice (hooks=true) -> 18+12 = 30!
        CHECK(s.player.orbs[0].charge == 30, "EmotionChip triggers all orb passives (with GoldPlatedCables) on next turn after HP loss");
        CHECK((s.player.defect_turn_flags & DTF_EMOTION_CHIP_RDY) == 0, "EmotionChip flag cleared after firing");
    }

    // 3e. 3 Defect Potions: FOCUS_POTION (+2 Focus), POTION_OF_CAPACITY (+2 Orb Slots), ESSENCE_OF_DARKNESS (channel Dark per slot)
    {
        CombatState s = mk_defect_combat({}, {}, 1, 100, 3, 3);
        s.player.potions[0] = PotionId::FOCUS_POTION;
        s.player.potions[1] = PotionId::POTION_OF_CAPACITY;
        s.player.potions[2] = PotionId::ESSENCE_OF_DARKNESS;
        s.player.potion_count = 3;
        s.player.potions_held_count = 3;
        CHECK(use_potion(s, 0, 0), "FocusPotion usable");
        CHECK(s.player.powers.get(PowerId::FOCUS_POWER) == 2, "FocusPotion grants +2 Focus");
        CHECK(use_potion(s, 1, 0), "PotionOfCapacity usable");
        CHECK(s.player.orb_slot_count == 5, "PotionOfCapacity grants +2 Orb Slots (3->5)");
        CHECK(use_potion(s, 2, 0), "EssenceOfDarkness usable");
        CHECK(s.player.orb_count == 5 && s.player.orbs[0].type == ORB_DARK && s.player.orbs[4].type == ORB_DARK,
              "EssenceOfDarkness channels Dark for each Orb Slot (5)");
    }

    report("3. All 9 Defect Relics & 3 Defect Potions", ok);
}

// ============================================================================
// 4. Key Defect Cards & Powers (EchoForm, Feral, Storm, Subroutine, Hyperbeam, etc.)
// ============================================================================
static void test_4_key_cards_and_powers() {
    bool ok = true;

    // 4a. Hyperbeam: 24 AoE + -3 Focus restored at AfterSideTurnEnd!
    {
        CombatState s = mk_defect_combat({mk(CardId::HYPERBEAM)}, {mk(CardId::STRIKE_DEFECT), mk(CardId::STRIKE_DEFECT), mk(CardId::STRIKE_DEFECT), mk(CardId::STRIKE_DEFECT), mk(CardId::STRIKE_DEFECT)}, 2, 50, 3, 3);
        s.player.powers.set(PowerId::FOCUS_POWER, 2);
        CHECK(play_card(s, 0, 0), "Hyperbeam plays");
        CHECK(s.enemies[0].hp == 26 && s.enemies[1].hp == 26, "Hyperbeam deals 24 AoE");
        CHECK(s.player.powers.get(PowerId::FOCUS_POWER) == -1 && s.player.powers.get(PowerId::HYPERBEAM_FOCUS_DOWN_POWER) == 3,
              "Hyperbeam applies -3 temporary Focus (2 -> -1)");
        end_player_turn(s);
        CHECK(s.player.powers.get(PowerId::FOCUS_POWER) == 2 && s.player.powers.get(PowerId::HYPERBEAM_FOCUS_DOWN_POWER) == 0,
              "Hyperbeam Focus restored to +2 at end of turn!");
    }

    // 4b. Shatter: 7 AoE + evokes ALL orbs TWICE!
    {
        CombatState s = mk_defect_combat({mk(CardId::SHATTER)}, {}, 1, 100, 3, 3);
        channel_orb(s, ORB_LIGHTNING);
        channel_orb(s, ORB_FROST);
        CHECK(play_card(s, 0, 0), "Shatter plays"); // 7 dmg + Lightning evoke twice (8+8=16) + Frost evoke twice (5+5=10 blk)
        CHECK(s.enemies[0].hp == 100 - 7 - 16 && s.player.block == 10 && s.player.orb_count == 0,
              "Shatter deals 7 dmg and evokes every orb TWICE");
    }

    // 4c. Quadcast: evokes front orb 4 times!
    {
        CombatState s = mk_defect_combat({mk(CardId::QUADCAST)}, {}, 1, 100, 3, 3);
        channel_orb(s, ORB_LIGHTNING);
        CHECK(play_card(s, 0, 0), "Quadcast plays"); // 4 * 8 = 32 dmg
        CHECK(s.enemies[0].hp == 68 && s.player.orb_count == 0, "Quadcast evokes front Lightning 4 times (32 dmg)");
    }

    // 4d. HelixDrill: hits once per energy spent BEFORE HelixDrill (excludes own cost)
    {
        CombatState s = mk_defect_combat({mk(CardId::STRIKE_DEFECT), mk(CardId::DEFEND_DEFECT), mk(CardId::HELIX_DRILL)}, {}, 1, 100, 5, 3);
        CHECK(play_card(s, 0, 0), "Strike plays"); // 1E, 6 dmg
        CHECK(play_card(s, 0, 0), "Defend plays"); // 1E
        CHECK(s.player.energy_spent_turn == 2, "energy_spent_turn == 2");
        CHECK(play_card(s, 0, 0), "HelixDrill plays"); // 0E, 2 hits * 3 dmg = 6
        CHECK(s.enemies[0].hp == 100 - 6 - 6, "HelixDrill hits 2x3=6 for 2 prior energy spent");
    }

    // 4e. EchoForm & SignalBoost replay; Storm & Subroutine pre-play check; Synthesis FREE_POWER_POWER
    {
        CombatState s = mk_defect_combat({mk(CardId::ECHO_FORM), mk(CardId::SYNTHESIS), mk(CardId::STORM), mk(CardId::DEFRAGMENT)}, {}, 1, 100, 10, 5);
        CHECK(play_card(s, 0, 0), "EchoForm plays");
        CHECK(s.player.powers.get(PowerId::ECHO_FORM_POWER) == 1 && s.player.first_in_series_plays_turn == 1,
              "EchoForm applied, first_in_series_plays_turn=1");
        CHECK(play_card(s, 0, 0), "Synthesis plays");
        CHECK(s.enemies[0].hp == 86 && s.player.powers.get(PowerId::FREE_POWER_POWER) == 1, "Synthesis deals 14 dmg and grants FREE_POWER_POWER");
        int e_before = s.player.energy;
        CHECK(play_card(s, 0, 0), "Storm plays free via Synthesis");
        CHECK(s.player.energy == e_before && s.player.powers.get(PowerId::FREE_POWER_POWER) == 0 && s.player.orb_count == 0,
              "Storm played free via Synthesis and does NOT self-trigger");
        CHECK(play_card(s, 0, 0), "Defragment plays");
        CHECK(s.player.powers.get(PowerId::FOCUS_POWER) == 1 && s.player.orb_count == 1 && s.player.orbs[0].type == ORB_LIGHTNING,
              "Defragment triggers Storm -> 1 Lightning");
        // Next turn: EchoForm replays first card played!
        s.player.draw.clear();
        for (int k = 0; k < 5; ++k) s.player.draw.push_back(mk(CardId::CLAW));
        end_player_turn(s);
        int16_t hp_before = s.enemies[0].hp;
        CHECK(play_card(s, 0, 0), "Claw replays via EchoForm"); // Claw 3 + 5 = 8 dmg!
        CHECK(s.enemies[0].hp == hp_before - 8, "EchoForm replays first card next turn (Claw 3+5=8 dmg)");
    }

    // 4f. FeralPower: 0-cost attack returns directly to hand, respecting prior 0-cost attacks this turn!
    {
        CombatState s = mk_defect_combat({mk(CardId::CLAW), mk(CardId::FERAL), mk(CardId::CLAW)}, {}, 1, 100, 5, 3);
        CHECK(play_card(s, 0, 0), "Pre-Feral Claw plays");
        CHECK(s.player.feral_zero_atks_turn == 1 && s.player.discard.count == 1, "Pre-Feral 0-cost atk counted");
        CHECK(play_card(s, 0, 0), "Feral plays");
        CHECK(play_card(s, 0, 0), "2nd Claw plays");
        CHECK(s.player.hand.count == 0, "Feral respects prior 0-cost attacks played before Feral was applied");
        s.player.powers.set(PowerId::FERAL_POWER, 2);
        s.player.hand.push_back(mk(CardId::GO_FOR_THE_EYES));
        CHECK(play_card(s, 0, 0), "GoForTheEyes plays under Feral=2");
        CHECK(s.player.hand.count == 1 && s.player.hand.cards[0].id == CardId::GO_FOR_THE_EYES,
              "Feral returns 0-cost Attack directly to hand");
    }

    // 4g. Choice modes: Scavenge (CHOICE_SCAVENGE=33) and Hologram (CHOICE_HOLOGRAM=34)
    {
        CombatState s = mk_defect_combat({mk(CardId::SCAVENGE, true), mk(CardId::STRIKE_DEFECT), mk(CardId::DEFEND_DEFECT)}, {}, 1, 100, 3, 3);
        CHECK(play_card(s, 0, 0), "Scavenge+ plays");
        CHECK(s.choice.mode == CHOICE_SCAVENGE && s.choice.pending_str == 3, "Scavenge+ enters CHOICE_SCAVENGE with +3E");
        CHECK(step_choice_action(s, 0), "Scavenge choice resolves");
        CHECK(s.choice.mode == CHOICE_NONE && s.player.exhaust.count == 1 && s.player.powers.get(PowerId::ENERGY_NEXT_TURN_POWER) == 3,
              "Scavenge+ exhausts chosen card and grants +3 EnergyNextTurn");

        CombatState sh = mk_defect_combat({mk(CardId::HOLOGRAM)}, {}, 1, 100, 3, 3);
        sh.player.discard.push_back(mk(CardId::ZAP));
        sh.player.discard.push_back(mk(CardId::CLAW));
        CHECK(play_card(sh, 0, 0), "Hologram plays");
        CHECK(sh.choice.mode == CHOICE_HOLOGRAM && sh.choice.num_candidates == 2, "Hologram enters CHOICE_HOLOGRAM");
        CHECK(step_choice_action(sh, 1), "Hologram choice resolves"); // Pick Claw
        CHECK(sh.choice.mode == CHOICE_NONE && sh.player.hand.count == 1 && sh.player.hand.cards[0].id == CardId::CLAW && sh.player.block == 3,
              "Hologram returns chosen discard card to hand and gains 3 block");
    }

    // 4h. Status & Token mechanics: Compact -> Fuel, RocketPunch cost reduction on Status gen, Iteration first Status draw, Smokestack, TrashToTreasure
    {
        CombatState s = mk_defect_combat({mk(CardId::COMPACT), mk(CardId::WOUND), mk(CardId::BURN), mk(CardId::ROCKET_PUNCH)}, {}, 1, 100, 5, 3);
        CHECK(play_card(s, 0, 0), "Compact plays");
        int fuel_cnt = 0;
        for (int i = 0; i < s.player.hand.count; ++i) if (s.player.hand.cards[i].id == CardId::FUEL) fuel_cnt++;
        CHECK(fuel_cnt == 2 && s.player.block == 6, "Compact transforms all Status cards in hand into Fuel and gains 6 Block");

        CombatState s2 = mk_defect_combat({mk(CardId::TURBO), mk(CardId::ROCKET_PUNCH)}, {}, 1, 100, 3, 3);
        s2.player.powers.set(PowerId::SMOKESTACK_POWER, 5);
        s2.player.powers.set(PowerId::TRASH_TO_TREASURE_POWER, 1);
        CHECK(play_card(s2, 0, 0), "Turbo plays");
        CHECK(s2.enemies[0].hp == 95 && s2.player.orb_count == 1 && s2.player.hand.cards[0].cost_delta_until_played == -1,
              "Status generation triggers Smokestack, TrashToTreasure, and RocketPunch cost reduction");

        // IterationPower: draws on FIRST Status card drawn per turn only (draw pops front!)
        CombatState s3 = mk_defect_combat({}, {mk(CardId::DAZED), mk(CardId::WOUND), mk(CardId::DEFEND_DEFECT), mk(CardId::STRIKE_DEFECT)}, 1, 100, 3, 3);
        s3.player.powers.set(PowerId::ITERATION_POWER, 2);
        draw_cards(s3, 1); // draws Dazed (front of draw pile) -> Iteration triggers +2 draw -> draws Wound (2nd status, no retrigger!) + Defend!
        CHECK(s3.player.hand.count == 3 && s3.player.status_drawn_turn == 2, "IterationPower triggers only on 1st Status drawn per turn");
    }

    // 4i. GeneticAlgorithm permanent block scaling persists back to RunState master deck!
    {
        RunState r{};
        run_reset(r, 999ULL, 10, 0.0f, CHAR_DEFECT);
        r.deck[r.deck_count++] = {CardId::GENETIC_ALGORITHM, 1, 0, 0, 0}; // GA+ (+4 per play)
        start_run_combat(r, 0, false);
        r.combat.player.hand.clear();
        CardInstance ga = mk(CardId::GENETIC_ALGORITHM, true, 0);
        ga.deck_slot = static_cast<uint8_t>(r.deck_count - 1);
        r.combat.player.hand.push_back(ga);
        r.combat.player.energy = 3;
        r.combat.num_enemies = 1;
        r.combat.enemies[0].alive = 1;
        r.combat.enemies[0].hp = 1;
        r.combat.enemies[0].block = 0;
        CHECK(play_card(r.combat, 0, 0), "GA+ plays");
        r.combat.player.hand.push_back(mk(CardId::STRIKE_DEFECT));
        CHECK(play_card(r.combat, 0, 0), "Strike kills enemy");
        CHECK(r.combat.done && r.combat.won, "Combat won after GA+");
        sync_combat_to_run_counters(r);
        CHECK(r.deck[r.deck_count - 1].misc == 4, "GeneticAlgorithm+ permanent misc (+4) synced back to master deck");
    }

    report("4. Key Defect Cards, Powers, Choices & GeneticAlgorithm Persistence", ok);
}

// ============================================================================
// 5. All 86 SP Defect Cards Playability Fuzz (No Crash / No NaN / No OOB)
// ============================================================================
static void test_5_all_86_cards_playability() {
    bool ok = true;
    for (int i = 0; i < kNumDefectCards; ++i) {
        CardId cid = kAllDefectCards[i];
        for (int upg = 0; upg <= 1; ++upg) {
            CombatState s = mk_defect_combat(
                {mk(cid, upg != 0), mk(CardId::STRIKE_DEFECT), mk(CardId::DEFEND_DEFECT), mk(CardId::WOUND)},
                {mk(CardId::ZAP), mk(CardId::CLAW), mk(CardId::GLACIER), mk(CardId::BALL_LIGHTNING), mk(CardId::COOLHEADED)},
                2, 80, 6, 4, static_cast<uint64_t>(1000 + i * 2 + upg));
            s.player.discard.push_back(mk(CardId::BEAM_CELL));
            s.player.discard.push_back(mk(CardId::LEAP));
            channel_orb(s, ORB_LIGHTNING);
            channel_orb(s, ORB_FROST);
            channel_orb(s, ORB_DARK);
            bool stepped = play_card(s, 0, 0);
            CHECK(stepped, "Every Defect SP card plays cleanly");
            int guard = 0;
            while (s.choice.mode != CHOICE_NONE && !s.done && guard++ < 8) {
                bool ch_ok = step_choice_action(s, 0);
                CHECK(ch_ok, "Choice resolution succeeds");
            }
            CHECK(s.player.orb_count <= MAX_ORBS && s.player.orb_slot_count <= MAX_ORBS, "Orb bounds preserved");
            CHECK(s.player.hand.count <= MAX_HAND, "Hand bounds preserved");
        }
    }
    report("5. All 86 SP Defect Cards (Base + Upgraded) Playability Sweep", ok);
}

// ============================================================================
// 6. Obs Schema Zero-Regression (Chars 0..4 Bit-Identical) & Defect Obs Sanity
// ============================================================================
static void test_6_obs_and_backward_compat() {
    bool ok = true;
    RunState r{};
    run_reset(r, 555ULL, 10, 0.0f, CHAR_DEFECT);
    start_run_combat(r, 0, false);
    channel_orb(r.combat, ORB_FROST);
    channel_orb(r.combat, ORB_DARK);
    channel_orb(r.combat, ORB_GLASS);

    float g[OBS_GLOBAL_F], rel[OBS_RELIC_BITS], af[OBS_MAX_ACTIVE * OBS_TOKEN_F], cf[OBS_MAX_CANDS * OBS_CAND_F];
    int32_t at[OBS_MAX_ACTIVE], ae[OBS_MAX_ACTIVE], de[OBS_MAX_DECK_BAG], re[OBS_MAX_RELIC_BAG], cea[OBS_MAX_CANDS];
    uint8_t dc[OBS_MAX_DECK_BAG * 3], dm[OBS_MAX_DECK_BAG * 2], ept[OBS_MAX_ENEMIES], cm[OBS_MAX_CANDS], is_m[1];
    int16_t ppi[OBS_MAX_POWERS], ppa[OBS_MAX_POWERS], epi[OBS_MAX_ENEMIES * OBS_MAX_POWERS], epa[OBS_MAX_ENEMIES * OBS_MAX_POWERS];
    int16_t cs[OBS_MAX_CANDS], cd[OBS_MAX_CANDS], csem[OBS_MAX_CANDS];

    encode_obs(r, g, rel, at, ae, af, de, dc, dm, re, ppi, ppa, ept, epi, epa, cm, cs, cd, csem, cf, cea, is_m, nullptr, nullptr, nullptr, nullptr);
    CHECK(g[79] == 3.0f, "Defect globals[79] == +3.0f");
    CHECK(rel[12] == 1.0f, "CRACKED_CORE maps to relic_bits[12]");
    bool all_fin = true;
    for (int i = 0; i < OBS_GLOBAL_F; ++i) if (!std::isfinite(g[i])) all_fin = false;
    for (int i = 0; i < OBS_MAX_ACTIVE * OBS_TOKEN_F; ++i) if (!std::isfinite(af[i])) all_fin = false;
    for (int i = 0; i < OBS_MAX_CANDS * OBS_CAND_F; ++i) if (!std::isfinite(cf[i])) all_fin = false;
    CHECK(all_fin, "All Defect obs tensors finite");

    // Verify all 6 characters produce distinct globals[79] tags and non-zero legal actions
    const float exp_tags[6] = {0.0f, 1.0f, -1.0f, 2.0f, -2.0f, 3.0f};
    for (uint8_t ch = 0; ch < 6; ++ch) {
        RunState rc{};
        run_reset(rc, 2000ULL + ch, 10, 0.0f, ch);
        encode_obs(rc, g, rel, at, ae, af, de, dc, dm, re, ppi, ppa, ept, epi, epa, cm, cs, cd, csem, cf, cea, is_m, nullptr, nullptr, nullptr, nullptr);
        CHECK(g[79] == exp_tags[ch], "Distinct character tag in globals[79]");
        int legal = 0;
        for (int c = 0; c < OBS_MAX_CANDS; ++c) legal += cm[c];
        CHECK(legal > 0, "Each character has legal actions");
    }

    // 6b. Pre-training Obs Audit Fixes: overflow-evoke dmg/lethal, self-evoke, Storm/EchoForm/Metronome 1-ply, ConsumingShadow EOT, is_back
    {
        RunState ro{};
        run_reset(ro, 2099ULL, 10, 0.0f, CHAR_DEFECT);
        ro.phase = PHASE_COMBAT;
        ro.combat = mk_defect_combat({mk(CardId::ZAP), mk(CardId::VOLTAIC), mk(CardId::DEFRAGMENT)}, {}, 1, 50, 3, 3);
        ro.combat.player.orb_count = 3;
        ro.combat.player.orbs[0] = OrbSlot{ORB_DARK, 50};
        ro.combat.player.orbs[1] = OrbSlot{ORB_LIGHTNING, 0};
        ro.combat.player.orbs[2] = OrbSlot{ORB_FROST, 0};
        ro.combat.player.powers.set(PowerId::CONSUMING_SHADOW_POWER, 1);
        ro.combat.player.powers.set(PowerId::STORM_POWER, 1);
        ro.combat.player.lightning_channeled_combat = 5;
        ro.combat.enemies[0].intent_dmg = 20;
        ro.combat.enemies[0].intent_hits = 1;
        encode_obs(ro, g, rel, at, ae, af, de, dc, dm, re, ppi, ppa, ept, epi, epa, cm, cs, cd, csem, cf, cea, is_m, nullptr, nullptr, nullptr, nullptr);

        // Zap (hand 0 -> act 1) channels Lightning into full slots -> evokes front Dark(50) -> exact lethal on 50 HP enemy!
        bool found_zap = false, found_def = false, found_end = false;
        for (int c = 0; c < OBS_MAX_CANDS; ++c) {
            if (!cm[c]) continue;
            if (cea[c] == 1) { // Zap
                found_zap = true;
                CHECK(cf[c * OBS_CAND_F + 0] >= 49.5f / 30.0f, "Zap overflow-evoke Dark(50) reports total_dmg >= 50");
                CHECK(cf[c * OBS_CAND_F + 2] == 1.0f && cf[c * OBS_CAND_F + 3] == 1.0f, "Zap overflow-evoke Dark(50) reports kills_target=1 & kills_all=1");
            } else if (cea[c] == 1 + 2 * 6) { // Defragment (CT_POWER) triggers StormPower(1) -> evokes front Dark(50)!
                found_def = true;
                CHECK(cf[c * OBS_CAND_F + 0] >= 49.5f / 30.0f && cf[c * OBS_CAND_F + 3] == 1.0f, "Power card with StormPower previews overflow-evoke Dark(50) lethal");
            } else if (cea[c] == 0) { // End Turn: Frost passive(2) + ConsumingShadow EvokeLast Frost(5) = 7 blk -> unblk = 20 - 7 = 13!
                found_end = true;
                CHECK(std::fabs(cf[c * OBS_CAND_F + 4] - (-13.0f / 30.0f)) < 1e-4f, "CSEM_END_TURN includes ConsumingShadow EOT EvokeLast Frost block");
            }
        }
        CHECK(found_zap && found_def && found_end, "Found Zap, Defragment, and EndTurn candidates");
        CHECK(std::fabs(g[85] - (7.0f / 30.0f)) < 1e-4f, "globals[85] includes Frost passive(2) + ConsumingShadow EvokeLast Frost(5) = 7");

        // Verify Orb is_back (f[17]) set on exactly 1 orb token (back orb = Frost)
        int back_cnt = 0;
        for (int t = 0; t < OBS_MAX_ACTIVE; ++t) {
            if (at[t] == TOK_OFFER && af[t * OBS_TOKEN_F + 14] == 1.0f && af[t * OBS_TOKEN_F + 17] == 1.0f) {
                back_cnt++;
                CHECK(af[t * OBS_TOKEN_F + 6 + ORB_FROST] == 1.0f, "is_back=1 is on back Frost orb");
            }
        }
        CHECK(back_cnt == 1, "Exactly one orb token has is_back=1");

        // Self-evoke test: empty slots (orb_count=0, slots=3), Voltaic(lightning_channeled=5) -> 2 self-evoked Lightning = 16 dmg + Metronome 7th orb 30 AoE!
        ro.combat.player.orb_count = 0;
        ro.combat.player.defect_relic_mask |= DRF_METRONOME;
        ro.combat.player.metronome_orbs_channeled = 4; // +5 >= 7 -> +30 AoE!
        encode_obs(ro, g, rel, at, ae, af, de, dc, dm, re, ppi, ppa, ept, epi, epa, cm, cs, cd, csem, cf, cea, is_m, nullptr, nullptr, nullptr, nullptr);
        bool found_volt = false;
        for (int c = 0; c < OBS_MAX_CANDS; ++c) {
            if (cm[c] && cea[c] == 1 + 1 * 6) { // Voltaic (hand 1)
                found_volt = true;
                CHECK(std::fabs(cf[c * OBS_CAND_F + 0] - (46.0f / 30.0f)) < 1e-4f, "Voltaic self-evoke(2x8=16) + Metronome(30) = 46 dmg");
            }
        }
        CHECK(found_volt, "Found Voltaic candidate");
    }

    report("6. Obs Encoding Sanity & 6-Character Backward Compatibility", ok);
}

// ============================================================================
// 7. Search, Determinization, TT Hash, Lethal Solver & Full Run Rollouts
// ============================================================================
static void test_7_search_lethal_and_rollouts() {
    bool ok = true;

    // 7a. Hash distinguishes orb states & Defect turn counters
    {
        RunState r1{};
        run_reset(r1, 3029ULL, 10, 0.0f, CHAR_DEFECT);
        r1.phase = PHASE_COMBAT;
        r1.combat = mk_defect_combat({}, {}, 1, 50, 3, 3);
        RunState r2 = r1;
        r2.combat.player.energy_spent_turn = 2;
        CHECK(search::hash_combat_state_full(r1) != search::hash_combat_state_full(r2), "Full hash distinguishes energy_spent_turn");
        r2 = r1;
        r2.combat.player.metronome_orbs_channeled = 6;
        CHECK(search::hash_combat_state_full(r1) != search::hash_combat_state_full(r2), "Full hash distinguishes metronome_orbs_channeled");
        r2 = r1;
        r2.combat.player.defect_turn_flags = DTF_EMOTION_CHIP_RDY;
        CHECK(search::hash_combat_state_full(r1) != search::hash_combat_state_full(r2), "Full hash distinguishes defect_turn_flags");
    }

    // 7b. Deterministic 1-Turn Lethal Solver finds Dualcast/Quadcast orb evoke lethal!
    {
        RunState r{};
        run_reset(r, 3030ULL, 10, 0.0f, CHAR_DEFECT);
        r.phase = PHASE_COMBAT;
        r.combat = mk_defect_combat({mk(CardId::DUALCAST), mk(CardId::DEFEND_DEFECT)}, {}, 1, 15, 3, 3);
        channel_orb(r.combat, ORB_LIGHTNING); // Dualcast evokes Lightning twice = 16 dmg >= 15 HP!
        int32_t act = search::solve_deterministic_lethal_1turn(r, 256, 8);
        CHECK(act == 1, "Lethal solver finds Dualcast orb evoke lethal (hand slot 0 -> act=1)");
    }

    // 7c. GeneticAlgorithm meta-scaling preservation in Lethal Solver!
    {
        RunState r{};
        run_reset(r, 3031ULL, 10, 0.0f, CHAR_DEFECT);
        r.phase = PHASE_COMBAT;
        r.combat = mk_defect_combat({mk(CardId::STRIKE_DEFECT), mk(CardId::GENETIC_ALGORITHM)}, {}, 1, 5, 3, 3);
        int32_t act = search::solve_deterministic_lethal_1turn(r, 256, 8);
        CHECK(act == 7, "Lethal solver plays GeneticAlgorithm (hand slot 1 -> act=7) BEFORE killing enemy!");
    }

    // 7d. Round-1 Audit Regressions: FTL loop-guard, Scrape unplayable status discard, Feral Exhaust Attack & nested Uproar, HelixDrill auto-play, FlakCannon lethal
    {
        // (1) FTL must NOT certify false infinite loop when prev.cards_played_turn < 4!
        RunState rf{};
        run_reset(rf, 3032ULL, 10, 0.0f, CHAR_DEFECT);
        rf.phase = PHASE_COMBAT;
        rf.combat = mk_defect_combat({mk(CardId::FTL)}, {}, 1, 200, 3, 3);
        rf.combat.player.discard.push_back(mk(CardId::FTL));
        auto sig0 = search::make_loop_sig(rf);
        CHECK(play_card(rf.combat, 0, 0), "FTL #1 plays & redraws FTL #2");
        auto sig1 = search::make_loop_sig(rf);
        CHECK(!search::is_verified_productive_loop(sig0, sig1, rf.combat), "FTL at cards_played<4 is rejected by loop certifier");

        // (2) Scrape discards Unplayable Statuses (Wound) and respects RF2_FIDDLE
        CombatState ss = mk_defect_combat({mk(CardId::SCRAPE)}, {mk(CardId::WOUND), mk(CardId::CLAW), mk(CardId::DEFEND_DEFECT)}, 1, 100, 3, 3);
        CHECK(play_card(ss, 0, 0), "Scrape plays");
        CHECK(ss.player.hand.count == 1 && ss.player.hand.cards[0].id == CardId::CLAW && ss.player.discard.count == 3,
              "Scrape keeps 0-cost Claw and discards Unplayable Wound + 1-cost Defend");

        // (3) FeralPower returns 0-cost Exhaust Attack (Shiv) to Hand instead of exhausting!
        CombatState sf = mk_defect_combat({mk(CardId::SHIV)}, {}, 1, 100, 3, 3);
        sf.player.powers.set(PowerId::FERAL_POWER, 1);
        CHECK(play_card(sf, 0, 0), "0-cost Exhaust Shiv plays under Feral(1)");
        CHECK(sf.player.hand.count == 1 && sf.player.hand.cards[0].id == CardId::SHIV && sf.player.exhaust.count == 0,
              "FeralPower returns 0-cost Exhaust Attack to Hand");

        // (4) HelixDrill auto-played with cost 2 does NOT subtract eff_paid from energy_spent_turn!
        CombatState sh = mk_defect_combat({mk(CardId::STRIKE_DEFECT)}, {}, 1, 100, 3, 3);
        CHECK(play_card(sh, 0, 0), "Strike spends 1E"); // 6 dmg, energy_spent_turn = 1
        CardInstance hd = mk(CardId::HELIX_DRILL);
        hd.cost_override = 2;
        execute_card_play(sh, hd, 0, /*is_auto_play=*/true, false, 0, 1, -1);
        CHECK(sh.enemies[0].hp == 100 - 6 - 3, "Auto-played cost-2 HelixDrill still hits 1x3 for 1 prior energy spent");

        // (5) FlakCannon with draw-pile statuses is accepted by deterministic 1-turn lethal solver (no draw occurred)!
        RunState rfc{};
        run_reset(rfc, 3033ULL, 10, 0.0f, CHAR_DEFECT);
        rfc.phase = PHASE_COMBAT;
        rfc.combat = mk_defect_combat({mk(CardId::FLAK_CANNON), mk(CardId::WOUND)}, {mk(CardId::DAZED), mk(CardId::STRIKE_DEFECT)}, 1, 14, 3, 3);
        int32_t fl_act = search::solve_deterministic_lethal_1turn(rfc, 256, 8);
        CHECK(fl_act == 1, "Lethal solver accepts FlakCannon exhausting draw-pile Statuses (2x8=16 >= 14 HP)");

        // (6) FlakCannon + DarkEmbrace with 2-card all-Status draw pile MUST be rejected (strict No-S/L)!
        RunState rfd{};
        run_reset(rfd, 3034ULL, 10, 0.0f, CHAR_DEFECT);
        rfd.phase = PHASE_COMBAT;
        rfd.combat = mk_defect_combat({mk(CardId::FLAK_CANNON), mk(CardId::STRIKE_DEFECT)}, {mk(CardId::VOID_ID), mk(CardId::BURN)}, 1, 21, 3, 3);
        rfd.combat.player.powers.set(PowerId::DARK_EMBRACE_POWER, 1);
        int32_t fl_de = search::solve_deterministic_lethal_1turn(rfd, 256, 8);
        CHECK(fl_de < 0, "FlakCannon + DarkEmbrace on 2-card hidden draw pile rejected (zero No-S/L leak)");

        // (7) Reboot on completely empty piles still fires AfterShuffle (TheAbacus +6 Block)!
        CombatState srb = mk_defect_combat({mk(CardId::REBOOT)}, {}, 1, 100, 3, 3);
        srb.player.relic_mask2 |= RF2_THE_ABACUS;
        CHECK(play_card(srb, 0, 0), "Reboot on empty piles plays");
        CHECK(srb.player.block == 6, "Reboot on empty piles still fires AfterShuffle (TheAbacus +6 Block)");

        // (8) Havoc popping sole Burn from 2-card draw pile MUST be rejected by lethal solver (zero No-S/L leak)!
        RunState rhv{};
        run_reset(rhv, 3035ULL, 10, 0.0f, CHAR_IRONCLAD);
        rhv.phase = PHASE_COMBAT;
        rhv.combat = mk_defect_combat({mk(CardId::HAVOC)}, {mk(CardId::BURN), mk(CardId::STRIKE_IRONCLAD)}, 1, 3, 3, 0);
        rhv.combat.player.character = CHAR_IRONCLAD;
        rhv.combat.player.relic_mask |= RF_CHARONS_ASHES;
        CHECK(search::solve_deterministic_lethal_1turn(rhv, 256, 8) < 0,
              "Havoc popping Burn from 2-card hidden draw pile rejected by lethal solver");
    }

    // 7e. 30 full random Defect A10 runs complete cleanly with zero crashes / infinite loops
    {
        int completed = 0;
        Rng rng(20261207ULL);
        for (int ep = 0; ep < 30; ++ep) {
            RunState r{};
            run_reset(r, 10000ULL + ep, 10, 0.0f, CHAR_DEFECT);
            uint8_t cm[OBS_MAX_CANDS];
            int32_t cea[OBS_MAX_CANDS];
            int steps = 0;
            while (!r.done && steps < 4000) {
                float g[OBS_GLOBAL_F], rel[OBS_RELIC_BITS], af[OBS_MAX_ACTIVE * OBS_TOKEN_F], cf[OBS_MAX_CANDS * OBS_CAND_F];
                int32_t at[OBS_MAX_ACTIVE], ae[OBS_MAX_ACTIVE], de[OBS_MAX_DECK_BAG], re[OBS_MAX_RELIC_BAG];
                uint8_t dc[OBS_MAX_DECK_BAG * 3], dm[OBS_MAX_DECK_BAG * 2], ept[OBS_MAX_ENEMIES], is_m[1];
                int16_t ppi[OBS_MAX_POWERS], ppa[OBS_MAX_POWERS], epi[OBS_MAX_ENEMIES * OBS_MAX_POWERS], epa[OBS_MAX_ENEMIES * OBS_MAX_POWERS];
                int16_t cs[OBS_MAX_CANDS], cd[OBS_MAX_CANDS], csem[OBS_MAX_CANDS];
                encode_obs(r, g, rel, at, ae, af, de, dc, dm, re, ppi, ppa, ept, epi, epa, cm, cs, cd, csem, cf, cea, is_m, nullptr, nullptr, nullptr, nullptr);
                int legal_idx[OBS_MAX_CANDS];
                int n_leg = 0;
                for (int c = 0; c < OBS_MAX_CANDS; ++c) if (cm[c]) legal_idx[n_leg++] = c;
                if (n_leg == 0) { ok = false; break; }
                int pick = legal_idx[rng.next_int(n_leg)];
                run_step_ext(r, cea[pick]);
                steps++;
            }
            if (r.done) completed++;
        }
        CHECK(completed == 30, "All 30 random Defect A10 full runs terminated cleanly");
    }

    report("7. Search Hashes, Lethal Solver (Orb + GA Preservation) & 30 Full Runs", ok);
}

int main() {
    test_1_starter_pools_and_metadata();
    test_2_orb_engine_mechanics();
    test_3_relics_and_potions();
    test_4_key_cards_and_powers();
    test_5_all_86_cards_playability();
    test_6_obs_and_backward_compat();
    test_7_search_lethal_and_rollouts();
    std::printf("\n=== Defect Test Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
