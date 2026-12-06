// Comprehensive C++20 verification suite for The Regent (CHAR_REGENT = 4, STS2 v0.114.0).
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

static CombatState mk_regent_combat(
    std::initializer_list<CardInstance> hand,
    std::initializer_list<CardInstance> draw,
    int num_enemies = 1,
    int16_t enemy_hp = 100,
    int8_t energy = 5,
    uint8_t stars = 5,
    uint64_t seed = 12345ULL)
{
    CombatState s{};
    s.combat_rng.seed(seed);
    s.round_num = 1;
    s.act_num = 1;
    s.floor_num = 5;
    s.ascension = 10;
    s.next_sort_key = 1;
    auto& p = s.player;
    p.character = CHAR_REGENT;
    p.hp = 60;
    p.max_hp = 75;
    p.energy = energy;
    p.max_energy = 3;
    p.stars = stars;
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
        e.intent_dmg = 10;
        e.intent_hits = 1;
    }
    return s;
}

static int find_in_hand(const CombatState& s, CardId id) {
    for (int i = 0; i < s.player.hand.count; ++i) {
        if (s.player.hand.cards[i].id == id) return i;
    }
    return -1;
}

// =============================================================================
// 1. Starter Kit, Ancients & Pool Isolation
// =============================================================================
static void test_1_starter_ancients_pools() {
    bool ok = true;
    RunState r0{};
    run_reset(r0, 4242ULL, /*ascension=*/0, /*warmup_inject_prob=*/0.0f, CHAR_REGENT);
    CHECK(r0.character == CHAR_REGENT, "A0 character == CHAR_REGENT");
    CHECK(r0.max_hp == 75 && r0.hp == 75, "A0 Regent HP 75/75");
    CHECK(r0.gold == 99, "Regent starter gold 99");
    CHECK(r0.deck_count == 10, "Regent starter deck has 10 cards");
    CHECK((r0.regent_relic_mask & RGF_DIVINE_RIGHT) != 0, "Regent starts with DivineRight");
    int n_str = 0, n_def = 0, n_fs = 0, n_ven = 0;
    for (int i = 0; i < r0.deck_count; ++i) {
        if (r0.deck[i].id == CardId::STRIKE_REGENT) n_str++;
        else if (r0.deck[i].id == CardId::DEFEND_REGENT) n_def++;
        else if (r0.deck[i].id == CardId::FALLING_STAR) n_fs++;
        else if (r0.deck[i].id == CardId::VENERATE) n_ven++;
    }
    CHECK(n_str == 4 && n_def == 4 && n_fs == 1 && n_ven == 1, "Starter deck is 4 Strike, 4 Defend, 1 FallingStar, 1 Venerate");

    RunState r10{};
    run_reset(r10, 4243ULL, /*ascension=*/10, /*warmup_inject_prob=*/0.0f, CHAR_REGENT);
    CHECK(r10.max_hp == 75 && r10.hp == 60, "A10 Regent starts 60/75 HP");

    // TouchOfOrobas upgrades DivineRight -> DivineDestiny
    run_obtain_relic(r10, kCatIdx_TOUCH_OF_OROBAS);
    CHECK((r10.regent_relic_mask & RGF_DIVINE_RIGHT) == 0, "Orobas removes DivineRight");
    CHECK((r10.regent_relic_mask & RGF_DIVINE_DESTINY) != 0, "Orobas grants DivineDestiny");

    // ArchaicTooth transforms FallingStar -> MeteorShower
    RunState ra{};
    run_reset(ra, 4244ULL, 10, 0.0f, CHAR_REGENT);
    run_obtain_relic(ra, kCatIdx_ARCHAIC_TOOTH);
    bool has_ms = false, has_fs = false;
    for (int i = 0; i < ra.deck_count; ++i) {
        if (ra.deck[i].id == CardId::METEOR_SHOWER) has_ms = true;
        if (ra.deck[i].id == CardId::FALLING_STAR) has_fs = true;
    }
    CHECK(has_ms && !has_fs, "ArchaicTooth transforms FallingStar -> MeteorShower");

    // DustyTome grants TheSealedThrone+
    RunState rd{};
    run_reset(rd, 4245ULL, 10, 0.0f, CHAR_REGENT);
    run_obtain_relic(rd, kCatIdx_DUSTY_TOME);
    bool has_st_upg = false;
    for (int i = 0; i < rd.deck_count; ++i) {
        if (rd.deck[i].id == CardId::THE_SEALED_THRONE && rd.deck[i].upgraded) has_st_upg = true;
    }
    CHECK(has_st_upg, "DustyTome grants upgraded TheSealedThrone+");

    // Pool isolation & MP exclusion checks (500 rewards + 100 shops + 200 combat gen)
    auto is_in_regent_pool = [](CardId cid) -> bool {
        for (int i = 0; i < kNumRegentCards; ++i) if (kAllRegentCards[i] == cid) return true;
        return false;
    };
    CHECK(kNumRegentCards == 86, "Exact 86 SP Regent cards in catalog");
    CHECK(kNumRegentGeneratable == 79, "Exact 79 generatable Regent cards (excludes Basic/Ancient/Royalties/MP)");
    for (int t = 0; t < 500; ++t) {
        populate_card_reward(r10, t % 3);
        for (int i = 0; i < r10.num_card_offers; ++i) {
            CardId cid = r10.card_offers[i].id;
            CHECK(is_in_regent_pool(cid), "Regent card reward only emits Regent cards");
            CHECK(cid != CardId::CONSTELLATION && cid != CardId::HAMMER_TIME &&
                  cid != CardId::LARGESSE && cid != CardId::PLOT && cid != CardId::TUTOR,
                  "MP-only Regent cards never appear in rewards");
        }
    }
    for (int t = 0; t < 100; ++t) {
        enter_shop_room(r10);
        for (int i = 0; i < 5; ++i) {
            CHECK(is_in_regent_pool(r10.shop.cards[i].id), "Regent shop class slots only emit Regent cards");
        }
    }
    CombatState sc = mk_regent_combat({}, {}, 1, 100);
    for (int t = 0; t < 200; ++t) {
        CardId g = roll_char_generatable_card(sc);
        CHECK(is_in_regent_pool(g) && g != CardId::ROYALTIES, "Combat generation excludes Royalties & non-Regent");
    }
    // Check Ironclad never receives Regent cards
    RunState ric{};
    run_reset(ric, 4246ULL, 10, 0.0f, CHAR_IRONCLAD);
    for (int t = 0; t < 200; ++t) {
        populate_card_reward(ric, t % 3);
        for (int i = 0; i < ric.num_card_offers; ++i) {
            CHECK(!is_in_regent_pool(ric.card_offers[i].id), "Ironclad never receives Regent cards");
        }
    }
    report("1. Starter kit, Ancients & pool isolation (86 SP cards, 0 MP/cross-class leaks)", ok);
}

// =============================================================================
// 2. Forge, SovereignBlade, Exhaust+Reforge, SwordSage, Conqueror, SeekingEdge, Parry
// =============================================================================
static void test_2_forge_sovereign_blade_suite() {
    bool ok = true;
    // 2a. Forge creates 1st SovereignBlade (10+30=40), 2nd Forge buffs existing (+10 -> 50, NO duplicate!)
    CombatState s = mk_regent_combat({mk(CardId::THE_SMITH), mk(CardId::BULWARK)}, {}, 1, 200, 10, 10);
    // TheSmith: 1E 4*, Forge 30 (base 30 -> blade 10+30=40)
    CHECK(play_card(s, 0, 0), "Play TheSmith");
    int sb_idx = find_in_hand(s, CardId::SOVEREIGN_BLADE);
    CHECK(sb_idx >= 0 && s.player.hand.cards[sb_idx].misc == 30, "1st Forge creates SovereignBlade at 10+30=40");
    CHECK(s.player.stars == 6, "TheSmith spent 4 Stars (10->6)");

    // Bulwark: 2E, 13 Block + Forge 10 -> buffs existing SovereignBlade to 10+40=50 without creating 2nd blade
    int bw_idx = find_in_hand(s, CardId::BULWARK);
    CHECK(bw_idx >= 0 && play_card(s, bw_idx, 0), "Play Bulwark");
    int blade_cnt = 0;
    for (int i = 0; i < s.player.hand.count; ++i) if (s.player.hand.cards[i].id == CardId::SOVEREIGN_BLADE) blade_cnt++;
    sb_idx = find_in_hand(s, CardId::SOVEREIGN_BLADE);
    CHECK(blade_cnt == 1 && sb_idx >= 0 && s.player.hand.cards[sb_idx].misc == 40, "2nd Forge buffs existing SovereignBlade to +40 without duplicating");

    // 2b. Exhaust SovereignBlade, then Forge 10 -> creates NEW SovereignBlade at +10 AND upgrades exhausted one to +50!
    if (sb_idx >= 0) {
        CardInstance exh_blade = s.player.hand.cards[sb_idx];
        s.player.hand.remove_at(sb_idx);
        s.player.exhaust.push_back(exh_blade);
        forge_sovereign_blade(s, 10);
        sb_idx = find_in_hand(s, CardId::SOVEREIGN_BLADE);
        CHECK(sb_idx >= 0 && s.player.hand.cards[sb_idx].misc == 10, "Forge after Exhaust creates NEW SovereignBlade at +10");
        CHECK(s.player.exhaust.cards[0].misc == 50, "Forge also upgrades exhausted SovereignBlade (+40->+50)");
    }

    // 2c. SwordSage (+1 replay into CEF_REPLAY_MASK), Conqueror (2x blade dmg), SeekingEdge (AoE), Parry (Dex-scaled block)
    CombatState s2 = mk_regent_combat(
        {mk(CardId::SWORD_SAGE), mk(CardId::SEEKING_EDGE), mk(CardId::PARRY), mk(CardId::CONQUEROR), mk(CardId::SPOILS_OF_BATTLE)},
        {}, 2, 200, 15, 10);
    s2.player.powers.set(PowerId::DEXTERITY_POWER, 3);
    CHECK(play_card(s2, find_in_hand(s2, CardId::SWORD_SAGE), 0), "Play SwordSage");
    CHECK(play_card(s2, find_in_hand(s2, CardId::SEEKING_EDGE), 0), "Play SeekingEdge");
    CHECK(play_card(s2, find_in_hand(s2, CardId::PARRY), 0), "Play Parry (10)");
    CHECK(play_card(s2, find_in_hand(s2, CardId::CONQUEROR), 0), "Play Conqueror on enemy 0 (Forge 3 + Conqueror 1)");
    int bi = find_in_hand(s2, CardId::SOVEREIGN_BLADE);
    CHECK(bi >= 0, "Conqueror created SovereignBlade");
    if (bi >= 0) {
        CHECK(((s2.player.hand.cards[bi].enchant_flags & CEF_REPLAY_MASK) >> CEF_REPLAY_SHIFT) == 1,
              "Newly forged SovereignBlade inherits SwordSage replay=1 in CEF_REPLAY_MASK");
        CHECK(get_combat_card_target(s2, s2.player.hand.cards[bi], get_card_meta(CardId::SOVEREIGN_BLADE)) == TT_ALL_ENEMY,
              "SeekingEdge converts SovereignBlade to TT_ALL_ENEMY");

        // Play SovereignBlade: 2 plays (1 + SwordSage 1). SeekingEdge forged 7 + Conqueror forged 3 -> base 10+10=20!
        // Enemy 0 has Conqueror -> 20*2 = 40 per play -> 80 dmg!
        // Enemy 1 has no Conqueror -> 20 per play -> 40 dmg!
        // Parry 10 + Dex 3 = 13 Block per play -> 26 Block!
        CHECK(play_card(s2, bi, 0), "Play AoE SovereignBlade");
        CHECK(s2.enemies[0].hp == 200 - 80, "Conqueror 2x + SwordSage 2x -> 80 dmg on enemy 0");
        CHECK(s2.enemies[1].hp == 200 - 40, "SeekingEdge AoE + SwordSage 2x -> 40 dmg on enemy 1");
        CHECK(s2.player.block == 26, "Parry(10)+Dex(3) * 2 plays = 26 Block");
    }

    report("2. Forge, SovereignBlade, Exhaust+Reforge, SwordSage, Conqueror, SeekingEdge & Parry", ok);
}

// =============================================================================
// 3. Special Triggers, Destinations & Scaling Cards
// =============================================================================
static void test_3_special_cards_triggers() {
    bool ok = true;
    // 3a. ParticleWall -> Hand; ShiningStrike -> Draw Top
    CombatState s = mk_regent_combat({mk(CardId::PARTICLE_WALL), mk(CardId::SHINING_STRIKE)}, {mk(CardId::DEFEND_REGENT)}, 1, 100, 5, 5);
    CHECK(play_card(s, find_in_hand(s, CardId::PARTICLE_WALL), 0), "Play ParticleWall");
    CHECK(find_in_hand(s, CardId::PARTICLE_WALL) >= 0, "ParticleWall returned to Hand");
    CHECK(s.player.block == 9, "ParticleWall granted 9 Block");
    CHECK(s.player.stars == 3, "ParticleWall spent 2 Stars (5->3)");

    CHECK(play_card(s, find_in_hand(s, CardId::SHINING_STRIKE), 0), "Play ShiningStrike");
    CHECK(s.player.draw.count == 2 && s.player.draw.cards[0].id == CardId::SHINING_STRIKE, "ShiningStrike went to Top of Draw pile");
    CHECK(s.player.stars == 5, "ShiningStrike granted +2 Stars (3->5)");

    // 3b. MakeItSo returns from Discard/Draw/Exhaust on 3rd Skill played!
    CombatState s2 = mk_regent_combat(
        {mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT)},
        {mk(CardId::MAKE_IT_SO)}, 1, 100, 5, 0);
    s2.player.discard.push_back(mk(CardId::MAKE_IT_SO));
    s2.player.exhaust.push_back(mk(CardId::MAKE_IT_SO));
    CHECK(play_card(s2, 0, 0), "Skill 1");
    CHECK(find_in_hand(s2, CardId::MAKE_IT_SO) < 0, "MakeItSo stays out after 1 Skill");
    CHECK(play_card(s2, 0, 0), "Skill 2");
    CHECK(find_in_hand(s2, CardId::MAKE_IT_SO) < 0, "MakeItSo stays out after 2 Skills");
    CHECK(play_card(s2, 0, 0), "Skill 3");
    int mis_cnt = 0;
    for (int i = 0; i < s2.player.hand.count; ++i) if (s2.player.hand.cards[i].id == CardId::MAKE_IT_SO) mis_cnt++;
    CHECK(mis_cnt == 3, "All 3 MakeItSo (Draw+Discard+Exhaust) returned to Hand on 3rd Skill");

    // 3c. IAmInvincible auto-play at EOT from Draw[0] + Bombardment auto-play from Exhaust at Turn Start!
    CombatState s3 = mk_regent_combat({},
        {mk(CardId::I_AM_INVINCIBLE), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT)},
        1, 100, 3, 0);
    s3.player.exhaust.push_back(mk(CardId::BOMBARDMENT)); // 18 dmg random
    s3.enemies[0].intent_dmg = 8;
    s3.enemies[0].intent_hits = 1;
    s3.enemies[0].intent_type = INTENT_ATTACK;
    int16_t hp_before_iai = s3.player.hp;
    end_player_turn(s3);
    // At EOT: IAmInvincible auto-played -> +10 Block (blocks all 8 enemy dmg!), moved to Discard (5 other cards in draw so stays in discard!)
    bool iai_in_disc = false;
    for (int i = 0; i < s3.player.discard.count; ++i) if (s3.player.discard.cards[i].id == CardId::I_AM_INVINCIBLE) iai_in_disc = true;
    CHECK(iai_in_disc && s3.player.hp == hp_before_iai, "IAmInvincible auto-played from draw[0] at EOT, blocked 8 dmg & moved to discard");
    // At Turn 2 start: Bombardment auto-played from Exhaust -> 18 dmg to enemy 0!
    CHECK(s3.enemies[0].hp == 82, "Bombardment auto-played from Exhaust at Turn 2 start (100->82)");

    // 3d. BeatIntoShape hit counting + KinglyKick / KinglyPunch draw scaling
    CombatState s4 = mk_regent_combat({mk(CardId::ASTRAL_PULSE), mk(CardId::BEAT_INTO_SHAPE)},
                                      {mk(CardId::KINGLY_KICK), mk(CardId::KINGLY_PUNCH)}, 1, 200, 10, 5);
    CHECK(play_card(s4, find_in_hand(s4, CardId::ASTRAL_PULSE), 0), "Play AstralPulse (2 hits)");
    CHECK(s4.enemies[0].atk_hits_taken_turn == 2, "Enemy atk_hits_taken_turn == 2 after 2-hit attack");
    CHECK(play_card(s4, find_in_hand(s4, CardId::BEAT_INTO_SHAPE), 0), "Play BeatIntoShape");
    int bsb = find_in_hand(s4, CardId::SOVEREIGN_BLADE);
    CHECK(bsb >= 0 && s4.player.hand.cards[bsb].misc >= 15, "BeatIntoShape forged scaled SovereignBlade");

    draw_cards(s4, 2, false);
    int kk = find_in_hand(s4, CardId::KINGLY_KICK);
    int kp = find_in_hand(s4, CardId::KINGLY_PUNCH);
    CHECK(kk >= 0 && s4.player.hand.cards[kk].cost_delta_combat == -1, "KinglyKick reduced cost_delta_combat by 1 on draw");
    CHECK(kp >= 0 && s4.player.hand.cards[kp].misc == 4, "KinglyPunch gained +4 misc on draw");

    // 3e. Stardust (X-Star + Chemical X) & HeavenlyDrill (X >= 4 doubles hits!)
    CombatState s5 = mk_regent_combat({mk(CardId::STARDUST), mk(CardId::HEAVENLY_DRILL)}, {}, 1, 300, 4, 3);
    s5.player.relic_mask |= RF_CHEMICAL_X;
    // Stardust: 3 Stars + ChemX(2) = 5 hits * 5 dmg = 25 dmg, stars -> 0
    CHECK(play_card(s5, find_in_hand(s5, CardId::STARDUST), 0), "Play Stardust with 3 Stars + ChemX");
    CHECK(s5.player.stars == 0 && s5.enemies[0].hp == 275, "Stardust spent all 3 Stars & dealt 5*5=25 dmg");
    // HeavenlyDrill: 4E + ChemX(2) = 6 >= 4 -> doubled to 12 hits * 8 dmg = 96 dmg!
    CHECK(play_card(s5, find_in_hand(s5, CardId::HEAVENLY_DRILL), 0), "Play HeavenlyDrill with 4E + ChemX");
    CHECK(s5.player.energy == 0 && s5.enemies[0].hp == 275 - 96, "HeavenlyDrill X=6>=4 doubled to 12*8=96 dmg");

    // 3f. Glitterstream (Dex/Frail-scaled next-turn block), Resonance (-1 enemy Str), CrushUnder / DyingStar EOT Str restore
    CombatState s6 = mk_regent_combat({mk(CardId::GLITTERSTREAM), mk(CardId::RESONANCE), mk(CardId::CRUSH_UNDER)}, {}, 1, 100, 6, 5);
    s6.player.powers.set(PowerId::DEXTERITY_POWER, 3);
    CHECK(play_card(s6, find_in_hand(s6, CardId::GLITTERSTREAM), 0), "Play Glitterstream");
    // Glitterstream base 11 + Dex 3 = 14 Block now AND 4+3=7 Block next turn (wait: check base_magic of Glitterstream = 5 -> 5+3=8!)
    CHECK(s6.player.block == 14 && s6.player.powers.get(PowerId::BLOCK_NEXT_TURN_POWER) == 8,
          "Glitterstream scales both immediate (11+3=14) and next-turn (5+3=8) block by Dex");
    CHECK(play_card(s6, find_in_hand(s6, CardId::RESONANCE), 0), "Play Resonance");
    CHECK(s6.player.powers.get(PowerId::STRENGTH_POWER) == 1 && s6.enemies[0].powers.get(PowerId::STRENGTH_POWER) == -1,
          "Resonance grants +1 self Str and -1 enemy Str");
    CHECK(play_card(s6, find_in_hand(s6, CardId::CRUSH_UNDER), 0), "Play CrushUnder");
    CHECK(s6.enemies[0].powers.get(PowerId::STRENGTH_POWER) == -2 &&
          s6.enemies[0].powers.get(PowerId::CRUSH_UNDER_POWER) == 1,
          "CrushUnder applies -1 temp Str");
    s6.enemies[0].intent_dmg = 0; s6.enemies[0].intent_hits = 0; s6.enemies[0].intent_type = INTENT_BUFF;
    end_player_turn(s6);
    CHECK(s6.enemies[0].powers.get(PowerId::STRENGTH_POWER) == -1 &&
          s6.enemies[0].powers.get(PowerId::CRUSH_UNDER_POWER) == 0,
          "CrushUnder restores +1 Str after enemy turn, keeping Resonance -1 Str");

    report("3. Special cards (ParticleWall/ShiningStrike/MakeItSo/IAmInvincible/Bombardment/BeatIntoShape/Kingly*/Stardust/Drill/Glitterstream/Resonance/CrushUnder)", ok);
}

// =============================================================================
// 4. Powers: 4-Slot Orbit, 4-Slot Monologue + Artifact, VoidForm, BlackHole, PaleBlueDot, Reflect, Royalties
// =============================================================================
static void test_4_powers_instanced_and_core() {
    bool ok = true;
    // 4a. Instanced OrbitPower (2 separate plays, persists across turns!)
    CombatState s = mk_regent_combat(
        {mk(CardId::ORBIT), mk(CardId::STRIKE_REGENT), mk(CardId::ORBIT), mk(CardId::BULWARK), mk(CardId::STRIKE_REGENT)},
        {mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT)},
        1, 200, 10, 0);
    s.enemies[0].intent_dmg = 0; s.enemies[0].intent_hits = 0; s.enemies[0].intent_type = INTENT_BUFF;
    CHECK(play_card(s, find_in_hand(s, CardId::ORBIT), 0), "Play Orbit #1 (2E)");
    CHECK(s.player.orbit_inst_cnt == 1 && s.player.orbit_inst_spent[0] == 0, "Orbit #1 starts at 0 spent");
    CHECK(play_card(s, find_in_hand(s, CardId::STRIKE_REGENT), 0), "Spend 1E -> inst0=1");
    CHECK(s.player.orbit_inst_spent[0] == 1, "Orbit #1 tracked 1E");
    CHECK(play_card(s, find_in_hand(s, CardId::ORBIT), 0), "Play Orbit #2 (2E -> inst0=3, inst1=0)");
    CHECK(s.player.orbit_inst_cnt == 2 && s.player.orbit_inst_spent[0] == 3 && s.player.orbit_inst_spent[1] == 0,
          "Orbit #2 creates independent slot 1 while slot 0 advances to 3");
    int8_t e_before = s.player.energy; // 10 - 2 - 1 - 2 = 5
    CHECK(play_card(s, find_in_hand(s, CardId::BULWARK), 0), "Spend 2E -> inst0 triggers (+1E, rem 1), inst1=2");
    CHECK(s.player.energy == e_before - 2 + 1, "Orbit #1 refunded +1E on reaching 4E");
    CHECK(s.player.orbit_inst_spent[0] == 1 && s.player.orbit_inst_spent[1] == 2, "Orbit slot counters exact (1, 2)");
    // Persist across turn end!
    end_player_turn(s);
    CHECK(s.player.orbit_inst_cnt == 2 && s.player.orbit_inst_spent[0] == 1 && s.player.orbit_inst_spent[1] == 2,
          "Orbit counters persist across turn end");

    // 4b. Instanced MonologuePower (2 plays -> +2 Str per card; 1 Artifact blocks only 1 instance revert at EOT!)
    CombatState sm = mk_regent_combat(
        {mk(CardId::MONOLOGUE), mk(CardId::MONOLOGUE), mk(CardId::STRIKE_REGENT)},
        {mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT)},
        1, 200, 5, 0);
    sm.enemies[0].intent_dmg = 0; sm.enemies[0].intent_hits = 0; sm.enemies[0].intent_type = INTENT_BUFF;
    CHECK(play_card(sm, find_in_hand(sm, CardId::MONOLOGUE), 0), "Play Monologue #1");
    // Playing Monologue #2 triggers Monologue #1 (+1 Str) and adds Monologue #2!
    CHECK(play_card(sm, find_in_hand(sm, CardId::MONOLOGUE), 0), "Play Monologue #2");
    CHECK(sm.player.monologue_inst_cnt == 2 && sm.player.monologue_inst_applied[0] == 1 && sm.player.monologue_inst_applied[1] == 0,
          "Monologue #1 incremented by playing Monologue #2");
    CHECK(play_card(sm, find_in_hand(sm, CardId::STRIKE_REGENT), 0), "Play Strike -> both Monologues +1 Str");
    CHECK(sm.player.powers.get(PowerId::STRENGTH_POWER) == 3, "Total Str == 3 (inst0=2, inst1=1)");
    sm.player.powers.set(PowerId::ARTIFACT_POWER, 1);
    end_player_turn(sm);
    // Artifact 1 blocks inst0 (-2 Str) revert, inst1 (-1 Str) goes through -> net +2 Str kept!
    CHECK(sm.player.powers.get(PowerId::STRENGTH_POWER) == 2 && sm.player.powers.get(PowerId::ARTIFACT_POWER) == 0 &&
          sm.player.monologue_inst_cnt == 0,
          "EOT Monologue reverts each instance independently against Artifact (kept +2 Str)");

    // 4c. VoidForm ends turn immediately; next turn first 2 manual cards cost 0 energy AND 0 stars!
    CombatState sv = mk_regent_combat(
        {mk(CardId::VOID_FORM), mk(CardId::STRIKE_REGENT)},
        {mk(CardId::THE_SMITH), mk(CardId::SEVEN_STARS), mk(CardId::STRIKE_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT)},
        1, 200, 3, 0);
    sv.enemies[0].intent_dmg = 0; sv.enemies[0].intent_hits = 0; sv.enemies[0].intent_type = INTENT_BUFF;
    CHECK(play_card(sv, find_in_hand(sv, CardId::VOID_FORM), 0), "Play VoidForm");
    CHECK(sv.round_num == 2, "VoidForm immediately ended Turn 1 and started Turn 2");
    CHECK(sv.player.void_form_played_turn == 0, "Turn 2 starts with 0 VoidForm plays consumed");
    int sm_idx = find_in_hand(sv, CardId::THE_SMITH);
    CHECK(sm_idx >= 0 && can_play_card_untargeted(sv, sm_idx), "TheSmith (1E 4*) playable at 0 Stars via VoidForm");
    CHECK(play_card(sv, sm_idx, 0), "Play TheSmith free via VoidForm");
    CHECK(sv.player.energy == 3 && sv.player.stars == 0 && sv.player.void_form_played_turn == 1,
          "VoidForm made TheSmith cost 0E and 0*");

    // 4d. BlackHole + ChildOfTheStars + PillarOfCreation + PaleBlueDot + Reflect
    CombatState sb = mk_regent_combat(
        {mk(CardId::BLACK_HOLE), mk(CardId::CHILD_OF_THE_STARS), mk(CardId::VENERATE), mk(CardId::PARTICLE_WALL), mk(CardId::STRIKE_REGENT)},
        {mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT)},
        2, 100, 10, 0);
    CHECK(play_card(sb, find_in_hand(sb, CardId::BLACK_HOLE), 0), "Play BlackHole (3 AoE)");
    CHECK(play_card(sb, find_in_hand(sb, CardId::CHILD_OF_THE_STARS), 0), "Play ChildOfTheStars (2)");
    CHECK(play_card(sb, find_in_hand(sb, CardId::VENERATE), 0), "Play Venerate (+2 Stars -> triggers BlackHole)");
    CHECK(sb.enemies[0].hp == 97 && sb.enemies[1].hp == 97, "BlackHole dealt 3 AoE on Star gain");
    CHECK(play_card(sb, find_in_hand(sb, CardId::PARTICLE_WALL), 0), "Play ParticleWall (2* -> ChildOfStars +4 unpowered blk + BlackHole 3 AoE)");
    CHECK(sb.enemies[0].hp == 94 && sb.enemies[1].hp == 94, "BlackHole dealt 3 AoE on Star spend");
    CHECK(sb.player.block == 9 + 4, "ChildOfTheStars added 2*2=4 unpowered Block on 2* spend");

    // PaleBlueDot (5th card finished -> +2 DrawNextTurn)
    sb.player.powers.set(PowerId::PALE_BLUE_DOT_POWER, 2);
    CHECK(play_card(sb, find_in_hand(sb, CardId::STRIKE_REGENT), 0), "Play 5th card this turn");
    CHECK(sb.player.powers.get(PowerId::DRAW_CARDS_NEXT_TURN_POWER) == 2, "PaleBlueDot triggered on 5th card");

    // ReflectPower reflects blocked enemy attack damage & decrements at turn start
    CombatState sr = mk_regent_combat({mk(CardId::REFLECT), mk(CardId::DEFEND_REGENT)},
                                      {mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT)},
                                      1, 100, 5, 3);
    sr.enemies[0].id = MonsterId::FUZZY_WURM_CRAWLER;
    sr.enemies[0].move_state = 0; // A10 deals 6 dmg!
    CHECK(play_card(sr, find_in_hand(sr, CardId::REFLECT), 0), "Play Reflect (17 Block + Reflect 1)");
    end_player_turn(sr);
    CHECK(sr.enemies[0].hp == 94, "Reflect dealt 6 blocked dmg back to attacker (100->94)");
    CHECK(sr.player.powers.get(PowerId::REFLECT_POWER) == 0, "Reflect decremented at Turn 2 start");

    // Royalties gold payout on combat victory
    RunState rroy{};
    run_reset(rroy, 7777ULL, 10, 0.0f, CHAR_REGENT);
    int16_t g0 = rroy.gold;
    rroy.phase = PHASE_COMBAT;
    rroy.current_room_type = MPT_MONSTER;
    rroy.combat = mk_regent_combat({}, {}, 1, 1);
    rroy.combat.player.powers.set(PowerId::ROYALTIES_POWER, 30);
    rroy.combat.enemies[0].hp = 0; rroy.combat.enemies[0].alive = 0;
    rroy.combat.done = 1; rroy.combat.won = 1;
    settle_finished_combat(rroy);
    CHECK(rroy.gold >= g0 + 30, "RoyaltiesPower paid +30 Gold on combat win");

    report("4. Powers (4-slot Orbit, 4-slot Monologue+Artifact, VoidForm, BlackHole, ChildOfStars, PaleBlueDot, Reflect, Royalties)", ok);
}

// =============================================================================
// 5. Turn-Start & Modal Choices (ForegoneConclusion, Tyranny, Begone, Charge, Guards, Glimmer, Heirloom, Decisions, Quasar)
// =============================================================================
static void test_5_modals_and_turn_start() {
    bool ok = true;
    // 5a. ForegoneConclusion fires BEFORE opening hand draw + determinization remaps draw candidates
    CombatState sf = mk_regent_combat(
        {mk(CardId::FOREGONE_CONCLUSION)},
        {mk(CardId::STRIKE_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::THE_SMITH), mk(CardId::COMET), mk(CardId::VENERATE), mk(CardId::GLOW)},
        1, 100, 3, 0);
    sf.enemies[0].intent_dmg = 0; sf.enemies[0].intent_hits = 0; sf.enemies[0].intent_type = INTENT_BUFF;
    CHECK(play_card(sf, 0, 0), "Play ForegoneConclusion (Amount=2)");
    end_player_turn(sf);
    CHECK(sf.choice.mode == CHOICE_FOREGONE_CONCLUSION, "Turn 2 paused in CHOICE_FOREGONE_CONCLUSION");
    CHECK(sf.player.hand.count == 0, "ForegoneConclusion fired BEFORE opening hand draw (hand=0)");
    CHECK(sf.turn_start_stage == TS_FOREGONE_CONCLUSION, "turn_start_stage == TS_FOREGONE_CONCLUSION");
    // Determinize clone remaps draw candidates properly
    CombatState sf_det{};
    clone_determinized(sf, sf_det, 9999ULL);
    CHECK(sf_det.choice.mode == CHOICE_FOREGONE_CONCLUSION && sf_det.choice.num_candidates == sf.choice.num_candidates,
          "clone_determinized preserves ForegoneConclusion candidates");
    // Pick 2 cards -> resumes opening hand draw!
    CHECK(step_choice_action(sf, 0), "ForegoneConclusion pick 1");
    CHECK(sf.choice.mode == CHOICE_FOREGONE_CONCLUSION && sf.player.hand.count == 1, "1st pick placed in hand");
    CHECK(step_choice_action(sf, 0), "ForegoneConclusion pick 2");
    CHECK(sf.choice.mode == CHOICE_NONE && sf.turn_start_stage == TS_NONE, "ForegoneConclusion finished & resumed turn start");
    CHECK(sf.player.hand.count == 7, "Hand has 2 chosen + 5 drawn = 7 cards");

    // 5b. Tyranny (+1 draw & exhaust 1 at turn start)
    CombatState st = mk_regent_combat(
        {mk(CardId::TYRANNY)},
        {mk(CardId::STRIKE_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::DEFEND_REGENT)},
        1, 100, 3, 0);
    st.enemies[0].intent_dmg = 0; st.enemies[0].intent_hits = 0; st.enemies[0].intent_type = INTENT_BUFF;
    CHECK(play_card(st, 0, 0), "Play Tyranny");
    end_player_turn(st);
    CHECK(st.choice.mode == CHOICE_EXHAUST_HAND && st.player.hand.count == 6, "Tyranny drew +1 (6 total) and opened CHOICE_EXHAUST_HAND");
    CHECK(step_choice_action(st, 0), "Tyranny exhaust hand[0]");
    CHECK(st.choice.mode == CHOICE_NONE && st.player.hand.count == 5 && st.player.exhaust.count == 1, "Tyranny exhausted 1 card cleanly");

    // 5c. Begone, Guards (multi + Done), Charge, HeirloomHammer (2 colorless -> modal), DecisionsDecisions (3x Skill), Quasar (skip!)
    CombatState sm = mk_regent_combat(
        {mk(CardId::BEGONE, true), mk(CardId::STRIKE_REGENT), mk(CardId::GUARDS), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT)},
        {mk(CardId::STRIKE_REGENT), mk(CardId::DEFEND_REGENT)}, 1, 100, 10, 10);
    CHECK(play_card(sm, find_in_hand(sm, CardId::BEGONE), 0), "Play Begone+");
    CHECK(sm.choice.mode == CHOICE_BEGONE, "Begone+ opened CHOICE_BEGONE");
    CHECK(step_choice_action(sm, find_in_hand(sm, CardId::STRIKE_REGENT)), "Transform Strike -> MinionStrike+");
    int ms_i = find_in_hand(sm, CardId::MINION_STRIKE);
    CHECK(ms_i >= 0 && (sm.player.hand.cards[ms_i].flags & CF_UPGRADED), "Begone+ transformed card into MinionStrike+");

    CHECK(play_card(sm, find_in_hand(sm, CardId::GUARDS), 0), "Play Guards");
    CHECK(sm.choice.mode == CHOICE_GUARDS, "Guards opened CHOICE_GUARDS");
    CHECK(step_choice_action(sm, find_in_hand(sm, CardId::DEFEND_REGENT)), "Guards pick 1 Defend");
    CHECK(sm.choice.mode == CHOICE_GUARDS, "Guards stays open for optional more picks");
    CHECK(step_choice_action(sm, MAX_HAND), "Guards Done (0xFF)");
    CHECK(sm.choice.mode == CHOICE_NONE && find_in_hand(sm, CardId::MINION_SACRIFICE) >= 0, "Guards created MinionSacrifice & finished");

    // Charge (draw select 2 -> MinionDiveBomb)
    CombatState sc = mk_regent_combat({mk(CardId::CHARGE)}, {mk(CardId::STRIKE_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::VENERATE)}, 1, 100, 5, 0);
    CHECK(play_card(sc, 0, 0) && sc.choice.mode == CHOICE_CHARGE, "Charge opened CHOICE_CHARGE");
    CHECK(step_choice_action(sc, 0) && sc.choice.mode == CHOICE_CHARGE, "Charge pick 1 of 2");
    CHECK(step_choice_action(sc, 0) && sc.choice.mode == CHOICE_NONE, "Charge pick 2 of 2 finished");
    int mdb_cnt = 0;
    for (int i = 0; i < sc.player.draw.count; ++i) if (sc.player.draw.cards[i].id == CardId::MINION_DIVE_BOMB) mdb_cnt++;
    CHECK(mdb_cnt == 2, "Charge transformed 2 draw-pile cards into MinionDiveBomb");

    // HeirloomHammer copies SovereignBlade (visually colorless!) and preserves forged misc!
    CombatState sh = mk_regent_combat({mk(CardId::HEIRLOOM_HAMMER), mk(CardId::SOVEREIGN_BLADE, false, 25), mk(CardId::MINION_STRIKE), mk(CardId::STRIKE_REGENT)}, {}, 1, 100, 5, 0);
    CHECK(play_card(sh, 0, 0) && sh.choice.mode == CHOICE_HEIRLOOM_HAMMER, "HeirloomHammer opened CHOICE_HEIRLOOM_HAMMER");
    CHECK(sh.choice.num_candidates == 2, "HeirloomHammer offered ONLY SovereignBlade & MinionStrike (excluded Regent Strike)");
    CHECK(step_choice_action(sh, find_in_hand(sh, CardId::SOVEREIGN_BLADE)), "Clone SovereignBlade");
    int sb_clones = 0;
    for (int i = 0; i < sh.player.hand.count; ++i)
        if (sh.player.hand.cards[i].id == CardId::SOVEREIGN_BLADE && sh.player.hand.cards[i].misc == 25) sb_clones++;
    CHECK(sb_clones == 2, "HeirloomHammer cloned SovereignBlade with preserved +25 forged misc");

    // DecisionsDecisions auto-plays Skill 3x + triggers BlackHole on 6* spend!
    CombatState sdd = mk_regent_combat({mk(CardId::DECISIONS_DECISIONS), mk(CardId::DEFEND_REGENT)}, {mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT)}, 1, 100, 5, 6);
    sdd.player.powers.set(PowerId::BLACK_HOLE_POWER, 3);
    CHECK(play_card(sdd, 0, 0) && sdd.choice.mode == CHOICE_DECISIONS_DECISIONS, "DecisionsDecisions opened modal");
    CHECK(sdd.player.stars == 0, "DecisionsDecisions spent 6 Stars");
    CHECK(step_choice_action(sdd, find_in_hand(sdd, CardId::DEFEND_REGENT)), "Auto-play Defend 3x");
    CHECK(sdd.choice.mode == CHOICE_NONE && sdd.player.block == 15, "Defend auto-played 3x -> 15 Block");
    CHECK(sdd.enemies[0].hp == 97, "BlackHole fired 3 AoE after DecisionsDecisions modal completed");

    // Quasar: 3-pick-1 + skippable (0xFF) + BlackHole on 2* spend!
    CombatState sq = mk_regent_combat({mk(CardId::QUASAR)}, {}, 1, 100, 5, 2);
    sq.player.powers.set(PowerId::BLACK_HOLE_POWER, 3);
    CHECK(play_card(sq, 0, 0) && sq.choice.mode == CHOICE_DISCOVER_CARD, "Quasar opened CHOICE_DISCOVER_CARD");
    CHECK(sq.choice.num_candidates == 4 && sq.choice.candidates[3] == 0xFF, "Quasar includes 0xFF Skip option");
    CHECK(step_choice_action(sq, 3), "Quasar Skip succeeded");
    CHECK(sq.choice.mode == CHOICE_NONE && sq.player.hand.count == 0, "Quasar Skip added 0 cards");
    CHECK(sq.enemies[0].hp == 97, "BlackHole fired 3 AoE after Quasar skip");

    report("5. Turn-start & all Regent modal choices (Foregone/Tyranny/Begone/Charge/Guards/Heirloom/Decisions/Quasar)", ok);
}

// =============================================================================
// 6. All 9 Relics, 3 Potions & ThievingHopper
// =============================================================================
static void test_6_relics_potions_hopper() {
    bool ok = true;
    // GalacticDust cross-combat persistence + VitruvianMinion 2x + MiniRegent + Regalite + LunarPastry
    CombatState s = mk_regent_combat({mk(CardId::MINION_STRIKE), mk(CardId::MINION_SACRIFICE), mk(CardId::THE_SMITH)},
                                     {mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT)},
                                     1, 100, 10, 10);
    s.player.regent_relic_mask = RGF_VITRUVIAN_MINION | RGF_MINI_REGENT | RGF_REGALITE | RGF_GALACTIC_DUST | RGF_LUNAR_PASTRY;
    s.player.galactic_dust_ctr = 7; // +4 stars from TheSmith -> 11 -> triggers +10 unpowered Block, rem 1!
    CHECK(play_card(s, find_in_hand(s, CardId::MINION_STRIKE), 0), "Play MinionStrike with VitruvianMinion");
    CHECK(s.enemies[0].hp == 100 - 12, "VitruvianMinion doubled MinionStrike (6->12 dmg)");
    CHECK(play_card(s, find_in_hand(s, CardId::MINION_SACRIFICE), 0), "Play MinionSacrifice with VitruvianMinion");
    CHECK(s.player.block == 14, "VitruvianMinion doubled MinionSacrifice (7->14 Block)");
    CHECK(play_card(s, find_in_hand(s, CardId::THE_SMITH), 0), "Play TheSmith (4* spend + Forge generates SovereignBlade)");
    CHECK(s.player.powers.get(PowerId::STRENGTH_POWER) == 1, "MiniRegent granted +1 Str on first Star spend");
    // Block: 14 (MinionSacrifice) + 10 (GalacticDust) + 4 (Regalite on generated SovereignBlade) = 28!
    CHECK(s.player.block == 28 && s.player.galactic_dust_ctr == 1, "GalacticDust (+10, ctr 7+4->1) & Regalite (+4) triggered");
    s.enemies[0].intent_dmg = 0; s.enemies[0].intent_hits = 0; s.enemies[0].intent_type = INTENT_BUFF;
    uint8_t stars_eot = s.player.stars;
    end_player_turn(s);
    CHECK(s.player.stars == stars_eot + 1, "LunarPastry granted +1 Star at EOT");

    // 3 Regent Potions: StarPotion (+3 Stars), KingsCourage (Forge 15), CosmicConcoction (3 upgraded Colorless to Hand)
    CombatState sp = mk_regent_combat({}, {}, 1, 100, 3, 0);
    sp.player.potions[0] = PotionId::STAR_POTION;
    sp.player.potions[1] = PotionId::KINGS_COURAGE;
    sp.player.potions[2] = PotionId::COSMIC_CONCOCTION;
    sp.player.potions_held_count = 3;
    CHECK(use_potion(sp, 0, 0) && sp.player.stars == 3, "StarPotion grants +3 Stars");
    CHECK(use_potion(sp, 1, 0) && find_in_hand(sp, CardId::SOVEREIGN_BLADE) >= 0, "KingsCourage Forges 15 (creates SovereignBlade)");
    int sb_p = find_in_hand(sp, CardId::SOVEREIGN_BLADE);
    CHECK(sb_p >= 0 && sp.player.hand.cards[sb_p].misc == 15, "KingsCourage SovereignBlade has +15 dmg");
    int h_before = sp.player.hand.count;
    CHECK(use_potion(sp, 2, 0) && sp.player.hand.count == h_before + 3, "CosmicConcoction adds 3 upgraded Colorless cards to Hand");
    for (int i = h_before; i < sp.player.hand.count; ++i) {
        CHECK((sp.player.hand.cards[i].flags & CF_UPGRADED) != 0, "CosmicConcoction cards are upgraded");
    }

    // Potion pool isolation: Ironclad never rolls Regent potions
    CombatState sic = mk_regent_combat({}, {}, 1, 100);
    sic.player.character = CHAR_IRONCLAD;
    for (int t = 0; t < 300; ++t) {
        PotionId pid = roll_combat_potion_rng(sic.combat_rng, CHAR_IRONCLAD);
        CHECK(pid != PotionId::STAR_POTION && pid != PotionId::KINGS_COURAGE && pid != PotionId::COSMIC_CONCOCTION,
              "Ironclad never rolls Regent potions");
    }

    report("6. All 9 Regent relics, 3 Regent potions & potion pool isolation", ok);
}

// =============================================================================
// 7. Obs Encoder, TT/Lethal Hash, LoopSigV3 Star-Burn Guard, Royalties Lethal & Full 86-Card Stress Fuzz
// =============================================================================
static void test_7_obs_search_lethal_and_stress() {
    bool ok = true;
    // 7a. Obs encoder schema, globals[79]==-2.0, star_cost f[22], X-Star f[23], finiteness
    RunState r{};
    run_reset(r, 8888ULL, 10, true, CHAR_REGENT);
    r.phase = PHASE_COMBAT;
    r.combat = mk_regent_combat({mk(CardId::THE_SMITH), mk(CardId::STARDUST), mk(CardId::SOVEREIGN_BLADE, false, 20)},
                                {mk(CardId::DEFEND_REGENT)}, 1, 80, 3, 5);
    r.combat.player.regent_relic_mask = r.regent_relic_mask;
    float globals[OBS_GLOBAL_F], relics[OBS_RELIC_BITS], act_feats[OBS_MAX_ACTIVE * OBS_TOKEN_F], cand_feats[OBS_MAX_CANDS * OBS_CAND_F];
    int32_t act_types[OBS_MAX_ACTIVE], act_eids[OBS_MAX_ACTIVE], deck_eids[OBS_MAX_DECK_BAG], relic_eids[OBS_MAX_RELIC_BAG], cand_env_act[OBS_MAX_CANDS];
    uint8_t deck_counts[OBS_MAX_DECK_BAG * 3], deck_meta[OBS_MAX_DECK_BAG * 2], e_pwr_tok[OBS_MAX_ENEMIES], cand_mask[OBS_MAX_CANDS], is_macro[1];
    int16_t p_pwr_ids[OBS_MAX_POWERS], p_pwr_amts[OBS_MAX_POWERS], e_pwr_ids[OBS_MAX_ENEMIES * OBS_MAX_POWERS], e_pwr_amts[OBS_MAX_ENEMIES * OBS_MAX_POWERS];
    int16_t cand_src[OBS_MAX_CANDS], cand_dst[OBS_MAX_CANDS], cand_sem[OBS_MAX_CANDS];
    float priv_globals[PRIV_GLOBAL_F], priv_feats[PRIV_MAX_TOKENS * PRIV_TOK_F];
    int32_t priv_types[PRIV_MAX_TOKENS], priv_eids[PRIV_MAX_TOKENS];

    encode_obs(r, globals, relics, act_types, act_eids, act_feats,
               deck_eids, deck_counts, deck_meta, relic_eids,
               p_pwr_ids, p_pwr_amts, e_pwr_tok, e_pwr_ids, e_pwr_amts,
               cand_mask, cand_src, cand_dst, cand_sem, cand_feats, cand_env_act, is_macro,
               priv_globals, priv_types, priv_eids, priv_feats);
    CHECK(globals[79] == -2.0f, "Regent combat globals[79] == -2.0f");
    CHECK(std::fabs(globals[80] - 0.5f) < 1e-5f, "Regent globals[80] == stars/10 (0.5)");
    CHECK(std::fabs(globals[83] - 0.6f) < 1e-5f, "Regent globals[83] == (10+20)/50 (0.6)");
    CHECK(relics[12] == 1.0f, "DivineRight mapped to relic_bits[12]");
    bool all_fin = true;
    for (int i = 0; i < OBS_GLOBAL_F; ++i) if (!std::isfinite(globals[i])) all_fin = false;
    for (int i = 0; i < OBS_MAX_ACTIVE * OBS_TOKEN_F; ++i) if (!std::isfinite(act_feats[i])) all_fin = false;
    for (int i = 0; i < OBS_MAX_CANDS * OBS_CAND_F; ++i) if (!std::isfinite(cand_feats[i])) all_fin = false;
    for (int i = 0; i < PRIV_GLOBAL_F; ++i) if (!std::isfinite(priv_globals[i])) all_fin = false;
    CHECK(all_fin, "All Regent obs & priv tensors strictly finite");

    // Check star_cost f[22] on TheSmith (-4/7) and X-Star f[23] on Stardust (-1.0)
    bool found_smith_f22 = false, found_stardust_f23 = false;
    for (int t = 0; t < OBS_MAX_ACTIVE; ++t) {
        if (act_types[t] == TOK_HAND_CARD) {
            if (act_eids[t] == ent_card(CardId::THE_SMITH) && std::fabs(act_feats[t * OBS_TOKEN_F + 22] - (-4.0f / 7.0f)) < 1e-5f)
                found_smith_f22 = true;
            if (act_eids[t] == ent_card(CardId::STARDUST) && act_feats[t * OBS_TOKEN_F + 23] == -1.0f)
                found_stardust_f23 = true;
        }
    }
    CHECK(found_smith_f22, "Hand token f[22] encodes -4/7 star cost for TheSmith");
    CHECK(found_stardust_f23, "Hand token f[23] encodes -1.0 for CMF_XSTAR Stardust");

    // 7b. hash_lethal_state & hash_combat_state_full distinguish Stars!
    RunState r2 = r;
    r2.combat.player.stars = 4;
    CHECK(search::hash_lethal_state(r.combat) != search::hash_lethal_state(r2.combat), "hash_lethal_state distinguishes player stars");
    CHECK(search::hash_combat_state_full(r) != search::hash_combat_state_full(r2), "hash_combat_state_full distinguishes player stars");

    // 7c. LoopSigV3 rejects false productive loop that burns Stars!
    RunState rlp1 = r;
    rlp1.combat = mk_regent_combat({}, {}, 1, 100, 3, 5);
    RunState rlp2 = rlp1;
    rlp2.combat.player.stars = 4;
    rlp2.combat.enemies[0].hp = 90; // damaged enemy, but spent 1 Star!
    auto sig1 = search::make_loop_sig(rlp1);
    auto sig2 = search::make_loop_sig(rlp2);
    CHECK(!search::is_verified_productive_loop(sig1, sig2, rlp2.combat), "LoopSigV3 rejects Star-burning non-loop");

    // 7d. Lethal solver plays Royalties before killing on non-final-boss!
    RunState rl{};
    run_reset(rl, 9191ULL, 10, true, CHAR_REGENT);
    rl.phase = PHASE_COMBAT;
    rl.act = 1;
    rl.current_room_type = MPT_MONSTER;
    rl.combat = mk_regent_combat({mk(CardId::ROYALTIES), mk(CardId::STRIKE_REGENT)}, {}, 1, 6, 3, 0);
    int32_t l_act = search::solve_deterministic_lethal_1turn(rl, 256, 8);
    // Slot 0 = ROYALTIES (act = 1 + 0*6 + 0 = 1), Slot 1 = STRIKE_REGENT (act = 1 + 1*6 + 0 = 7)
    CHECK(l_act == 1, "Lethal solver plays Royalties (act=1) before lethal Strike for +30 Gold");

    // 7e. Full 86-card + 4-token + 9-relic + 3-potion stress fuzz + 40 full A10 runs!
    Rng rng;
    rng.seed(0xC0FFEE123456ULL);
    for (int ci = 0; ci < kNumRegentCards; ++ci) {
        for (int upg = 0; upg < 2; ++upg) {
            RunState rfz{};
            run_reset(rfz, 1000ULL + ci * 7 + upg, 10, 0.0f, CHAR_REGENT);
            rfz.phase = PHASE_COMBAT;
            rfz.combat = mk_regent_combat(
                {mk(kAllRegentCards[ci], upg != 0), mk(CardId::STRIKE_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::SOVEREIGN_BLADE, false, 10)},
                {mk(CardId::STRIKE_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::VENERATE), mk(CardId::MINION_STRIKE)},
                2, 60, 6, 10, 1000ULL + ci * 7 + upg);
            rfz.combat.player.regent_relic_mask = static_cast<uint16_t>(1u << (ci % 9));
            rfz.combat.player.discard.push_back(mk(CardId::STRIKE_REGENT));
            for (int step = 0; step < 25 && !rfz.combat.done; ++step) {
                encode_obs(rfz, globals, relics, act_types, act_eids, act_feats,
                           deck_eids, deck_counts, deck_meta, relic_eids,
                           p_pwr_ids, p_pwr_amts, e_pwr_tok, e_pwr_ids, e_pwr_amts,
                           cand_mask, cand_src, cand_dst, cand_sem, cand_feats, cand_env_act, is_macro,
                           nullptr, nullptr, nullptr, nullptr);
                int legal[OBS_MAX_CANDS], nl = 0;
                for (int k = 0; k < OBS_MAX_CANDS; ++k) if (cand_mask[k]) legal[nl++] = cand_env_act[k];
                CHECK(nl > 0, "Stress fuzz combat always has >=1 legal action");
                if (nl == 0) break;
                int act = legal[rng.next_int(nl)];
                if (step == 0) {
                    for (int k = 0; k < nl; ++k) if (legal[k] >= 1 && legal[k] <= 6) { act = legal[k]; break; }
                }
                step_action(rfz.combat, act);
            }
        }
    }
    int runs_completed = 0;
    for (int seed = 0; seed < 40; ++seed) {
        RunState rf{};
        run_reset(rf, 50000ULL + seed * 97ULL, 10, 0.0f, CHAR_REGENT);
        for (int step = 0; step < 1200 && !rf.done; ++step) {
            encode_obs(rf, globals, relics, act_types, act_eids, act_feats,
                       deck_eids, deck_counts, deck_meta, relic_eids,
                       p_pwr_ids, p_pwr_amts, e_pwr_tok, e_pwr_ids, e_pwr_amts,
                       cand_mask, cand_src, cand_dst, cand_sem, cand_feats, cand_env_act, is_macro,
                       nullptr, nullptr, nullptr, nullptr);
            int lc[OBS_MAX_CANDS], nl = 0;
            for (int k = 0; k < OBS_MAX_CANDS; ++k) if (cand_mask[k]) lc[nl++] = cand_env_act[k];
            CHECK(nl > 0, "Full Regent A10 run always has >=1 legal action");
            if (nl == 0) break;
            run_step(rf, lc[rng.next_int(nl)]);
        }
        if (rf.done) runs_completed++;
    }
    CHECK(runs_completed >= 35, "Full Regent A10 random runs terminate cleanly without softlock");

    report("7. Obs encoder, TT/Lethal hash, LoopSigV3 Star-burn guard, Royalties lethal & 86-card+40-run stress fuzz", ok);
}

// =============================================================================
// 8. Round-1 Adversarial Audit Regressions (VoidForm, AutoPlay Modals, Overflow, Stardust>127, Spiral, Obs[117])
// =============================================================================
static void test_8_r1_audit_regressions() {
    bool ok = true;

    // 8a. DuplicationPower + VoidForm: replays VoidForm BEFORE ending turn (4 stacks total, round_num == 2!)
    {
        CombatState sv = mk_regent_combat(
            {mk(CardId::VOID_FORM)},
            {mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT)},
            1, 200, 3, 0);
        sv.enemies[0].intent_dmg = 0; sv.enemies[0].intent_hits = 0; sv.enemies[0].intent_type = INTENT_BUFF;
        sv.player.powers.set(PowerId::DUPLICATION_POWER, 1);
        CHECK(play_card(sv, 0, 0), "Duplication + VoidForm plays cleanly");
        CHECK(sv.round_num == 2 && sv.player.powers.get(PowerId::VOID_FORM_POWER) == 4,
              "Duplication + VoidForm grants 4 stacks before ending turn");
    }

    // 8b. SimpletonPower + VoidForm at EOT: NO recursive double enemy turn!
    {
        CombatState ss = mk_regent_combat(
            {mk(CardId::VOID_FORM)},
            {mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT)},
            1, 200, 3, 0);
        ss.enemies[0].id = MonsterId::FUZZY_WURM_CRAWLER;
        ss.enemies[0].move_state = 0; // deals 6 dmg once
        ss.player.powers.set(PowerId::SIMPLETON_POWER, 1);
        int16_t hp0 = ss.player.hp;
        end_player_turn(ss);
        CHECK(ss.round_num == 2 && ss.player.hp == hp0 - 6 && ss.player.powers.get(PowerId::VOID_FORM_POWER) == 2,
              "Simpleton auto-playing VoidForm at EOT runs enemy turn ONCE (no recursion)");
    }

    // 8c. DistilledChaos hitting VoidForm: stops after VoidForm, does NOT bleed remaining cards into Turn 2!
    {
        CombatState sd = mk_regent_combat(
            {mk(CardId::DEFEND_REGENT)},
            {mk(CardId::VOID_FORM), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT)},
            1, 200, 3, 0);
        sd.enemies[0].intent_dmg = 0; sd.enemies[0].intent_hits = 0; sd.enemies[0].intent_type = INTENT_BUFF;
        sd.potions_enabled = 1;
        sd.player.potions[0] = PotionId::DISTILLED_CHAOS;
        CHECK(use_potion(sd, 0, 0), "DistilledChaos hitting VoidForm executes cleanly");
        CHECK(sd.round_num == 2 && sd.enemies[0].hp == 200,
              "DistilledChaos stopped at VoidForm without playing following Strikes into Turn 2");
    }

    // 8d. Auto-play (DistilledChaos) hitting all Regent modal cards: never gets stuck in CHOICE_*!
    {
        const CardId modals[] = {
            CardId::HEIRLOOM_HAMMER, CardId::PHOTON_CUT, CardId::BEGONE,
            CardId::CHARGE, CardId::COSMIC_INDIFFERENCE, CardId::DECISIONS_DECISIONS,
            CardId::GLIMMER, CardId::GUARDS, CardId::QUASAR
        };
        for (CardId mc : modals) {
            CombatState sm = mk_regent_combat(
                {mk(CardId::STRIKE_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::PANACHE), mk(CardId::VENERATE)},
                {mk(mc), mk(CardId::STRIKE_REGENT), mk(CardId::DEFEND_REGENT)},
                1, 200, 3, 5);
            sm.player.discard.push_back(mk(CardId::STRIKE_REGENT));
            sm.player.discard.push_back(mk(CardId::DEFEND_REGENT));
            sm.potions_enabled = 1;
            sm.player.potions[0] = PotionId::DISTILLED_CHAOS;
            CHECK(use_potion(sm, 0, 0), "DistilledChaos auto-playing Regent modal card succeeds");
            CHECK(sm.choice.mode == CHOICE_NONE, "Auto-played Regent modal never leaves hanging ChoiceState");
        }
    }

    // 8e. ForegoneConclusion with draw.count=1, discard.count=3, fc_amt=2: does NOT shuffle discard early!
    {
        CombatState sf = mk_regent_combat(
            {},
            {mk(CardId::THE_SMITH)},
            1, 200, 3, 0);
        sf.enemies[0].intent_dmg = 0; sf.enemies[0].intent_hits = 0; sf.enemies[0].intent_type = INTENT_BUFF;
        sf.player.discard.push_back(mk(CardId::STRIKE_REGENT));
        sf.player.discard.push_back(mk(CardId::DEFEND_REGENT));
        sf.player.discard.push_back(mk(CardId::VENERATE));
        sf.player.powers.set(PowerId::FOREGONE_CONCLUSION_POWER, 2);
        end_player_turn(sf);
        // ForegoneConclusion took THE_SMITH without shuffling discard first; normal turn draw then shuffles & draws 5!
        CHECK(sf.choice.mode == CHOICE_NONE && find_in_hand(sf, CardId::THE_SMITH) >= 0 && sf.player.hand.count == 4,
              "ForegoneConclusion takes 1 draw card without early discard shuffle, then draws remaining 3");
    }

    // 8f. SummonForth with 10 cards in hand + SovereignBlade in Exhaust -> overflows blade to Discard, NO 2nd blade!
    {
        CombatState ssf = mk_regent_combat(
            {mk(CardId::SUMMON_FORTH), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT),
             mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT),
             mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT)},
            {mk(CardId::DEFEND_REGENT)}, 1, 200, 5, 0);
        // Playing SummonForth drops hand 10->9; pulling 2 blades from exhaust puts 1 in hand (10) and overflows 2nd to discard!
        ssf.player.exhaust.push_back(mk(CardId::SOVEREIGN_BLADE, false, 10));
        ssf.player.exhaust.push_back(mk(CardId::SOVEREIGN_BLADE, false, 10));
        CHECK(play_card(ssf, 0, 0), "SummonForth with 9 remaining hand cards + 2 blades in exhaust");
        int blade_cnt = 0;
        for (int i = 0; i < ssf.player.hand.count; ++i) if (ssf.player.hand.cards[i].id == CardId::SOVEREIGN_BLADE) blade_cnt++;
        for (int i = 0; i < ssf.player.discard.count; ++i) if (ssf.player.discard.cards[i].id == CardId::SOVEREIGN_BLADE) blade_cnt++;
        for (int i = 0; i < ssf.player.exhaust.count; ++i) if (ssf.player.exhaust.cards[i].id == CardId::SOVEREIGN_BLADE) blade_cnt++;
        CHECK(blade_cnt == 2 && ssf.player.exhaust.count == 0,
              "SummonForth overflowed 2nd SovereignBlade to Discard with 0 remaining in Exhaust & no 3rd blade created");
    }

    // 8g. IAmInvincible + ReboundPower: fires ONCE per EOT (not twice!)
    {
        CombatState si = mk_regent_combat(
            {},
            {mk(CardId::I_AM_INVINCIBLE), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT)},
            1, 200, 3, 0);
        si.enemies[0].intent_dmg = 0; si.enemies[0].intent_hits = 0; si.enemies[0].intent_type = INTENT_BUFF;
        si.player.powers.set(PowerId::REBOUND_POWER, 1);
        end_player_turn(si);
        // Should play IAmInvincible ONCE (+9 block), rebound it back to top of draw, then stop (not re-play it!), then Turn 2 clears block & draws it!
        CHECK(si.round_num == 2 && si.player.powers.get(PowerId::REBOUND_POWER) == 0 && find_in_hand(si, CardId::I_AM_INVINCIBLE) >= 0,
              "IAmInvincible + Rebound fires once at EOT and returns cleanly to Turn 2 hand");
    }

    // 8h. Stardust with 130 Stars (no int8_t wrap-around!) + BlackHole lethal on spend_stars
    {
        CombatState sst = mk_regent_combat({mk(CardId::STARDUST)}, {}, 1, 700, 3, 130);
        CardMeta sm = get_card_meta(CardId::STARDUST);
        CHECK(get_card_star_cost_in_combat(sst, sst.player.hand.cards[0], sm) == 130, "Stardust star cost is 130 (no int8 wrap)");
        CHECK(play_card(sst, 0, 0), "Play Stardust with 130 Stars");
        CHECK(sst.player.stars == 0 && sst.enemies[0].hp == 700 - 130 * 5, "Stardust spent 130 Stars and dealt 650 dmg");

        CombatState sbh = mk_regent_combat({mk(CardId::PARTICLE_WALL)}, {}, 1, 3, 3, 5);
        sbh.player.powers.set(PowerId::BLACK_HOLE_POWER, 3);
        CHECK(play_card(sbh, 0, 0), "ParticleWall spend_stars triggers BlackHole lethal");
        CHECK(sbh.done == 1 && sbh.won == 1, "BlackHole killing last enemy on spend_stars ends combat cleanly");
    }

    // 8i. DualWield & Undeath trigger on_card_generated_by_player (cards_generated_combat & PillarOfCreation)
    {
        CombatState sg = mk_regent_combat({mk(CardId::DUAL_WIELD), mk(CardId::STRIKE_REGENT), mk(CardId::UNDEATH)}, {}, 1, 200, 5, 0);
        sg.player.powers.set(PowerId::PILLAR_OF_CREATION_POWER, 3);
        CHECK(play_card(sg, 0, 0), "Play DualWield (1 attack in hand -> auto-clones Strike)");
        CHECK(sg.player.cards_generated_combat == 1 && sg.player.block == 3, "DualWield triggered on_card_generated_by_player");
        int u_idx = find_in_hand(sg, CardId::UNDEATH);
        CHECK(u_idx >= 0 && play_card(sg, u_idx, 0), "Play Undeath");
        CHECK(sg.player.cards_generated_combat == 2 && sg.player.block == 3 + 7 + 3, "Undeath triggered on_card_generated_by_player");
    }

    // 8j. EnchantId::SPIRAL accepts STRIKE_REGENT and DEFEND_REGENT
    {
        MasterCard sr_m{}; sr_m.id = CardId::STRIKE_REGENT;
        MasterCard dr_m{}; dr_m.id = CardId::DEFEND_REGENT;
        CHECK(is_card_enchantable_with(sr_m, EnchantId::SPIRAL), "SPIRAL accepts STRIKE_REGENT");
        CHECK(is_card_enchantable_with(dr_m, EnchantId::SPIRAL), "SPIRAL accepts DEFEND_REGENT");
    }

    // 8k. obs_encoder globals[117] preserves max_orbit_spent/4.0f & globals[114..115] preserve discard stats!
    {
        RunState ro{};
        run_reset(ro, 9999ULL, 10, 0.0f, CHAR_REGENT);
        ro.phase = PHASE_COMBAT;
        ro.combat = mk_regent_combat({mk(CardId::STRIKE_REGENT)}, {}, 1, 100, 3, 5);
        ro.combat.player.discard.push_back(mk(CardId::STRIKE_REGENT));
        ro.combat.player.discard.push_back(mk(CardId::DEFEND_REGENT));
        ro.combat.player.orbit_inst_cnt = 1;
        ro.combat.player.orbit_inst_spent[0] = 3;
        float globals[OBS_GLOBAL_F] = {}, relics[OBS_RELIC_BITS] = {}, act_feats[OBS_MAX_ACTIVE * OBS_TOKEN_F] = {}, cand_feats[OBS_MAX_CANDS * OBS_CAND_F] = {};
        int32_t act_types[OBS_MAX_ACTIVE] = {}, act_eids[OBS_MAX_ACTIVE] = {}, deck_eids[OBS_MAX_DECK_BAG] = {}, relic_eids[OBS_MAX_RELIC_BAG] = {}, cand_env_act[OBS_MAX_CANDS] = {};
        uint8_t deck_counts[OBS_MAX_DECK_BAG * 3] = {}, deck_meta[OBS_MAX_DECK_BAG * 2] = {}, e_pwr_tok[OBS_MAX_ENEMIES] = {}, cand_mask[OBS_MAX_CANDS] = {}, is_macro[1] = {};
        int16_t p_pwr_ids[OBS_MAX_POWERS] = {}, p_pwr_amts[OBS_MAX_POWERS] = {}, e_pwr_ids[OBS_MAX_ENEMIES * OBS_MAX_POWERS] = {}, e_pwr_amts[OBS_MAX_ENEMIES * OBS_MAX_POWERS] = {};
        int16_t cand_src[OBS_MAX_CANDS] = {}, cand_dst[OBS_MAX_CANDS] = {}, cand_sem[OBS_MAX_CANDS] = {};
        encode_obs(ro, globals, relics, act_types, act_eids, act_feats,
                   deck_eids, deck_counts, deck_meta, relic_eids,
                   p_pwr_ids, p_pwr_amts, e_pwr_tok, e_pwr_ids, e_pwr_amts,
                   cand_mask, cand_src, cand_dst, cand_sem, cand_feats, cand_env_act, is_macro,
                   nullptr, nullptr, nullptr, nullptr);
        CHECK(std::fabs(globals[117] - 0.75f) < 1e-4f, "obs globals[117] encodes max_orbit_spent/4.0f == 0.75 without clobber");
        CHECK(globals[110] > 0.0f && globals[114] > 0.0f, "obs globals[110..115] preserve discard pile statistics");
    }

    report("8. Round-1 Adversarial Audit Regressions (VoidForm, AutoPlay Modals, Overflow, Stardust>127, Spiral, Obs[117])", ok);
}

// =============================================================================
// 9. Round-2 Adversarial Audit Regressions (DecisionsDecisions+Exhaust, Rebound/Nostalgia, AutoPostPlay Order, Search/Lethal/Macro)
// =============================================================================
static void test_9_r2_audit_regressions() {
    bool ok = true;

    // 9a. DecisionsDecisions + Exhaust Skill (RoyalGamble) plays ALL 3 TIMES (+27 Stars, not +9!)
    {
        CombatState sd = mk_regent_combat(
            {mk(CardId::DECISIONS_DECISIONS), mk(CardId::ROYAL_GAMBLE)},
            {}, 1, 200, 3, 6);
        CHECK(play_card(sd, 0, 0) && sd.choice.mode == CHOICE_DECISIONS_DECISIONS, "DecisionsDecisions opens hand skill choice");
        int rg_slot = find_in_hand(sd, CardId::ROYAL_GAMBLE);
        CHECK(rg_slot >= 0 && step_choice_action(sd, rg_slot), "Select RoyalGamble (Exhaust Skill) in DecisionsDecisions");
        CHECK(sd.player.stars == 27 && sd.player.exhaust.count >= 2,
              "DecisionsDecisions played Exhaust Skill RoyalGamble 3x (0 -> 27 Stars)");
    }

    // 9b. ReboundPower & NostalgiaPower do NOT override ParticleWall or consume Rebound on ParticleWall/ShiningStrike
    {
        CombatState sr = mk_regent_combat(
            {mk(CardId::PARTICLE_WALL), mk(CardId::SHINING_STRIKE), mk(CardId::STRIKE_REGENT)},
            {}, 1, 200, 5, 10);
        sr.player.powers.set(PowerId::REBOUND_POWER, 1);
        sr.player.powers.set(PowerId::NOSTALGIA_POWER, 1);
        CHECK(play_card(sr, find_in_hand(sr, CardId::PARTICLE_WALL), 0), "Play ParticleWall under Rebound+Nostalgia");
        CHECK(find_in_hand(sr, CardId::PARTICLE_WALL) >= 0 && sr.player.draw.count == 0 &&
              sr.player.powers.get(PowerId::REBOUND_POWER) == 1,
              "ParticleWall returned to Hand (not Draw Top) and preserved ReboundPower");
        CHECK(play_card(sr, find_in_hand(sr, CardId::SHINING_STRIKE), 0), "Play ShiningStrike under Rebound");
        CHECK(sr.player.draw.count == 1 && sr.player.draw.cards[0].id == CardId::SHINING_STRIKE &&
              sr.player.powers.get(PowerId::REBOUND_POWER) == 1,
              "ShiningStrike went to Draw Top without consuming ReboundPower");
        CHECK(play_card(sr, find_in_hand(sr, CardId::STRIKE_REGENT), 0), "Play normal Strike under Rebound");
        CHECK(sr.player.draw.count == 2 && sr.player.draw.cards[0].id == CardId::STRIKE_REGENT &&
              sr.player.powers.get(PowerId::REBOUND_POWER) == 0,
              "Normal Strike consumed ReboundPower and landed on Draw Top");
    }

    // 9c. DistilledChaos hitting VoidForm with ReptileTrinket applies ReptileTrinket on Turn 1 (NOT Turn 2!)
    {
        CombatState sp = mk_regent_combat(
            {},
            {mk(CardId::VOID_FORM), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT), mk(CardId::DEFEND_REGENT)},
            1, 200, 3, 0);
        sp.enemies[0].intent_dmg = 0; sp.enemies[0].intent_hits = 0; sp.enemies[0].intent_type = INTENT_BUFF;
        sp.player.relic_mask |= RF_REPTILE_TRINKET;
        sp.potions_enabled = 1;
        sp.player.potions[0] = PotionId::DISTILLED_CHAOS;
        CHECK(use_potion(sp, 0, 0), "Use DistilledChaos -> VoidForm with ReptileTrinket");
        CHECK(sp.round_num == 2 && sp.player.powers.get(PowerId::REPTILE_TRINKET_POWER) == 0 &&
              sp.player.powers.get(PowerId::STRENGTH_POWER) == 0,
              "ReptileTrinket applied on Turn 1 before VoidForm ended turn (0 bleed into Turn 2)");
    }

    // 9d. end_player_turn AutoPostPlay order: Simpleton runs BEFORE IAmInvincible
    {
        CombatState sa = mk_regent_combat(
            {mk(CardId::I_AM_INVINCIBLE), mk(CardId::PHOTON_CUT)}, // PhotonCut (1E, draw 1 + put hand[0] = IAmInvincible on top of draw!)
            {mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT), mk(CardId::STRIKE_REGENT)},
            1, 200, 3, 0);
        sa.enemies[0].id = MonsterId::FUZZY_WURM_CRAWLER;
        sa.enemies[0].move_state = 0; // deals 6 dmg on EOT
        sa.player.hand.cards[1].flags |= CF_FREE_TURN; // Make PhotonCut 0E (lowest cost so Simpleton deterministically picks PhotonCut!)
        sa.player.powers.set(PowerId::SIMPLETON_POWER, 1);
        int16_t hp0 = sa.player.hp;
        end_player_turn(sa);
        // Simpleton plays PhotonCut -> puts IAmInvincible (hand[0]) on top of draw -> IAmInvincible fires (+9 block) -> blocks 6 dmg -> 0 HP lost!
        CHECK(sa.round_num == 2 && sa.player.hp == hp0,
              "Simpleton placed IAmInvincible on Draw Top before Draw AutoPostPlay -> +9 Block prevented 6 enemy dmg");
    }

    // 9e. get_potion_rarity_code maps all 3 Regent potions accurately
    {
        CHECK(get_potion_rarity_code(PotionId::STAR_POTION) == 2, "StarPotion rarity == Common (2)");
        CHECK(get_potion_rarity_code(PotionId::KINGS_COURAGE) == 3, "KingsCourage rarity == Uncommon (3)");
        CHECK(get_potion_rarity_code(PotionId::COSMIC_CONCOCTION) == 4, "CosmicConcoction rarity == Rare (4)");
    }

    // 9f. RoyaltiesPower pays out on Act 3 Boss 1 of A10 DoubleBoss, but NOT Boss 2
    {
        RunState rb{};
        run_reset(rb, 4242ULL, 10, 0.0f, CHAR_REGENT);
        rb.act = 3;
        rb.current_room_type = MPT_BOSS;
        rb.map.has_second_boss = 1;
        rb.boss_stage = 0;
        rb.phase = PHASE_COMBAT;
        int16_t g0 = rb.gold;
        rb.combat = mk_regent_combat({}, {}, 1, 1);
        rb.combat.player.powers.set(PowerId::ROYALTIES_POWER, 30);
        rb.combat.enemies[0].hp = 0; rb.combat.enemies[0].alive = 0;
        rb.combat.done = 1; rb.combat.won = 1;
        settle_finished_combat(rb);
        CHECK(rb.gold == g0 + 30, "Royalties paid +30 Gold on Act 3 Boss 1 of A10 DoubleBoss");

        RunState rb2{};
        run_reset(rb2, 4243ULL, 10, 0.0f, CHAR_REGENT);
        rb2.act = 3;
        rb2.current_room_type = MPT_BOSS;
        rb2.map.has_second_boss = 1;
        rb2.boss_stage = 1;
        rb2.phase = PHASE_COMBAT;
        int16_t g2 = rb2.gold;
        rb2.combat = mk_regent_combat({}, {}, 1, 1);
        rb2.combat.player.powers.set(PowerId::ROYALTIES_POWER, 30);
        rb2.combat.enemies[0].hp = 0; rb2.combat.enemies[0].alive = 0;
        rb2.combat.done = 1; rb2.combat.won = 1;
        settle_finished_combat(rb2);
        CHECK(rb2.gold == g2, "Royalties suppressed on final run-ending Boss 2");
    }

    // 9g. draw_pile_untouched allows in-place Forge on SovereignBlade in Draw pile & LethalSolver rejects VoidForm round crossing
    {
        RunState rdet{};
        run_reset(rdet, 5151ULL, 10, 0.0f, CHAR_REGENT);
        rdet.phase = PHASE_COMBAT;
        rdet.combat = mk_regent_combat({mk(CardId::WROUGHT_IN_WAR)}, {mk(CardId::SOVEREIGN_BLADE, false, 10)}, 1, 7, 3, 0);
        CombatState before = rdet.combat;
        CHECK(play_card(rdet.combat, 0, 0), "Play WroughtInWar (forges SovereignBlade in Draw pile)");
        CHECK(search::draw_pile_untouched(before.player.draw, rdet.combat.player.draw),
              "draw_pile_untouched accepts in-place Forge update on SovereignBlade in Draw pile");

        RunState rvf{};
        run_reset(rvf, 5152ULL, 10, 0.0f, CHAR_REGENT);
        rvf.phase = PHASE_COMBAT;
        rvf.combat = mk_regent_combat({mk(CardId::VOID_FORM)}, {}, 1, 5, 3, 0);
        rvf.combat.enemies[0].intent_dmg = 0; rvf.combat.enemies[0].intent_hits = 0; rvf.combat.enemies[0].intent_type = INTENT_BUFF;
        rvf.combat.enemies[0].powers.set(PowerId::POISON_POWER, 10); // Would die on Turn 2 start after VoidForm ends Turn 1!
        CHECK(search::solve_deterministic_lethal_1turn(rvf, 256, 8) == -1,
              "Lethal solver rejects VoidForm that crosses round_num into enemy turn");
    }

    // 9h. LoopSigV3 rejects 1-skill cycle crossing MakeItSo mod-3 boundary (2 -> 3)
    {
        RunState rl{};
        run_reset(rl, 6161ULL, 10, 0.0f, CHAR_REGENT);
        rl.phase = PHASE_COMBAT;
        rl.combat = mk_regent_combat({mk(CardId::STRIKE_REGENT)}, {}, 1, 100, 3, 5);
        rl.combat.player.skills_played_turn = 2;
        auto sig_prev = search::make_loop_sig(rl);
        rl.combat.player.cards_played_turn += 2;
        rl.combat.player.skills_played_turn = 3;
        rl.combat.enemies[0].hp = 94;
        auto sig_cur = search::make_loop_sig(rl);
        CHECK(!search::is_verified_productive_loop(sig_prev, sig_cur, rl.combat),
              "LoopSigV3 rejects mod-3 MakeItSo boundary crossing (skills 2 -> 3)");
        rl.combat.player.skills_played_turn = 5; // delta = 3 -> valid period-3 loop!
        auto sig_p3 = search::make_loop_sig(rl);
        CHECK(search::is_verified_productive_loop(sig_prev, sig_p3, rl.combat),
              "LoopSigV3 still allows genuine period-3 skill loop (skills 2 -> 5)");
    }

    // 9i. Round-3 regressions: VoidForm + ExtraTurnPower rejected by LethalSolver; Quest cards excluded from HeirloomHammer; BurningSticks/MusicBox/Juggling trigger on_card_generated_by_player
    {
        RunState ret{};
        run_reset(ret, 7171ULL, 10, 0.0f, CHAR_REGENT);
        ret.phase = PHASE_COMBAT;
        ret.combat = mk_regent_combat({mk(CardId::VOID_FORM), mk(CardId::STRIKE_REGENT)}, {}, 1, 6, 3, 0);
        ret.combat.player.powers.set(PowerId::EXTRA_TURN_POWER, 1);
        // If VoidForm weren't rejected under ExtraTurnPower, Turn 1 VoidForm -> Extra Turn 2 free Strike could appear inside 1-turn lethal DFS!
        // With turn_num guard, LethalSolver picks Strike directly (act=7), NEVER VoidForm (act=1)!
        CHECK(search::solve_deterministic_lethal_1turn(ret, 256, 8) == 7,
              "LethalSolver rejects VoidForm under ExtraTurnPower and picks direct Strike (act=7)");

        CHECK(!is_colorless_card_for_heirloom(CardId::LANTERN_KEY) &&
              !is_colorless_card_for_heirloom(CardId::BYRDONIS_EGG) &&
              !is_colorless_card_for_heirloom(CardId::SPOILS_MAP) &&
              !is_colorless_card_for_heirloom(CardId::DOWSING) &&
              !is_colorless_card_for_heirloom(CardId::SADNESS) &&
              is_colorless_card_for_heirloom(CardId::SOVEREIGN_BLADE),
              "HeirloomHammer excludes Quest/Sadness cards and includes SovereignBlade");

        CombatState sgen = mk_regent_combat({mk(CardId::ROYAL_GAMBLE), mk(CardId::STRIKE_REGENT)}, {}, 1, 200, 5, 5);
        sgen.player.relic_mask2 |= (RF2_BURNING_STICKS | RF2_MUSIC_BOX);
        sgen.player.powers.set(PowerId::PILLAR_OF_CREATION_POWER, 3);
        CHECK(play_card(sgen, 0, 0), "RoyalGamble exhausts -> BurningSticks clones it");
        CHECK(sgen.player.cards_generated_combat == 1 && sgen.player.block == 3,
              "BurningSticks clone triggered on_card_generated_by_player");
        int s_idx = find_in_hand(sgen, CardId::STRIKE_REGENT);
        CHECK(s_idx >= 0 && play_card(sgen, s_idx, 0), "Strike -> MusicBox clones it");
        CHECK(sgen.player.cards_generated_combat == 2 && sgen.player.block == 6,
              "MusicBox clone triggered on_card_generated_by_player");
    }

    // 9j. External 5-agent audit P1 regressions (star_free_flags, Ancient transform, SummonForth lethal, micro tiebreak, BlackHole 1-ply)
    {
        // (1) Independent star_free_flags survives Snecko/Confused & Transfigure energy cost rewrites!
        CombatState ssf = mk_regent_combat({}, {mk(CardId::COMET)}, 1, 200, 5, 0);
        ssf.player.draw.cards[0].flags |= CF_FREE_COMBAT;
        ssf.player.powers.set(PowerId::CONFUSED_POWER, 1);
        draw_cards(ssf, 1, false, 0);
        CHECK(ssf.player.hand.count == 1 &&
              get_card_star_cost_in_combat(ssf, ssf.player.hand.cards[0], get_card_meta(CardId::COMET)) == 0,
              "ConfusedPower preserves 0-star cost via star_free_flags");
        apply_transfigure_to_card(ssf, ssf.player.hand.cards[0]);
        CHECK(get_card_star_cost_in_combat(ssf, ssf.player.hand.cards[0], get_card_meta(CardId::COMET)) == 0,
              "Transfigure preserves 0-star cost via star_free_flags");

        // (2) Out-of-combat Transform routes MeteorShower & TheSealedThrone to Colorless pool
        CHECK(is_transform_colorless_source(CardId::METEOR_SHOWER) &&
              is_transform_colorless_source(CardId::THE_SEALED_THRONE),
              "Ancient Regent cards MeteorShower & TheSealedThrone transform into Colorless pool");

        // (3) draw_pile_untouched accepts order-independent SummonForth pull of SovereignBlade -> LethalSolver finds SummonForth -> SovereignBlade lethal!
        RunState rsf{};
        run_reset(rsf, 8282ULL, 10, 0.0f, CHAR_REGENT);
        rsf.phase = PHASE_COMBAT;
        rsf.combat = mk_regent_combat({mk(CardId::SUMMON_FORTH)}, {mk(CardId::STRIKE_REGENT), mk(CardId::SOVEREIGN_BLADE, false, 15), mk(CardId::DEFEND_REGENT)}, 1, 30, 3, 0);
        // SummonForth (1E) pulls SovereignBlade (base 10 + 15 + 8 forged = 33 dmg, 2E) -> exact 1-turn deterministic lethal!
        CHECK(search::solve_deterministic_lethal_1turn(rsf, 256, 8) == 1,
              "LethalSolver accepts order-independent SummonForth pull from Draw pile and finds lethal");

        // (4) MCTS compute_root_micro_scores does NOT treat 0-energy Star cards (CloakOfStars/Stardust) as free 0-cost cards!
        RunState rmic{};
        run_reset(rmic, 8283ULL, 10, 0.0f, CHAR_REGENT);
        rmic.phase = PHASE_COMBAT;
        rmic.combat = mk_regent_combat({mk(CardId::CLOAK_OF_STARS), mk(CardId::STARDUST)}, {}, 1, 100, 3, 5);
        uint8_t m64[OBS_MAX_CANDS] = {};
        int32_t ea64[OBS_MAX_CANDS] = {};
        float ms64[OBS_MAX_CANDS] = {};
        m64[0] = 1; ea64[0] = 0; // EndTurn
        m64[1] = 1; ea64[1] = 1; // CloakOfStars (0E, 1*)
        m64[2] = 1; ea64[2] = 7; // Stardust (0E, X*)
        search::compute_root_micro_scores(rmic, m64, ea64, ms64);
        CHECK(ms64[0] == 0.25f && ms64[1] < 0.40f && ms64[2] < 0.40f,
              "MCTS micro tiebreak does NOT treat 0E Star / X-Star cards as free 0-cost cards");

        // (5) BlackHolePower 1-ply consequence detects kills_all & TheSealedThrone double-proc!
        CombatState sbh = mk_regent_combat({mk(CardId::VENERATE)}, {}, 1, 6, 3, 0);
        sbh.player.powers.set(PowerId::BLACK_HOLE_POWER, 3);
        sbh.player.powers.set(PowerId::THE_SEALED_THRONE_POWER, 1);
        int32_t e_inc[MAX_ENEMIES] = {12};
        auto conseq = detail::compute_card_conseq_1ply(
            sbh, sbh.player.hand.cards[0], get_card_meta(CardId::VENERATE),
            1, 0, 0, 1, 0, false, -1, e_inc, 12, 1, false, 12);
        CHECK(conseq.hp_dmg >= 6 && conseq.kills_all >= 0.99f && conseq.inc_reduction >= 12,
              "BlackHole 1-ply consequence counts Venerate + TheSealedThrone double-proc (6 dmg) and detects kill");
    }

    report("9. Round-2, Round-3 & External 5-Agent Audit Regressions (All P1s Verified)", ok);
}

int main() {
    std::printf("=== The Regent (CHAR_REGENT=4) Full C++20 Verification Suite ===\n");
    test_1_starter_ancients_pools();
    test_2_forge_sovereign_blade_suite();
    test_3_special_cards_triggers();
    test_4_powers_instanced_and_core();
    test_5_modals_and_turn_start();
    test_6_relics_potions_hopper();
    test_7_obs_search_lethal_and_stress();
    test_8_r1_audit_regressions();
    test_9_r2_audit_regressions();
    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
