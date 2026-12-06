// Comprehensive C++20 verification suite for The Regent (STS2 v0.114.0)
// Covers: starter kit, Ancients, Stars, Forge/SovereignBlade, all 9 Relics, all 3 Potions,
// complex Cards & Powers, all Modal Choices, Pool Isolation, Observation Encoding, and Full Run Stress Rollouts.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sts2/obs/obs_encoder.hpp"
#include "sts2/search/determinize.hpp"
#include "sts2/search/lethal_solver.hpp"

using namespace sts2;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("  [FAIL] %s (line %d)\n", msg, __LINE__);         \
            return false;                                                  \
        }                                                                  \
    } while (0)

static void run_test(const char* name, bool (*fn)()) {
    if (fn()) {
        std::printf("[PASS] %s\n", name);
        g_pass++;
    } else {
        std::printf("[FAIL] %s\n", name);
        g_fail++;
    }
}

static CardInstance mk_card(CardId id, bool upg = false, uint8_t ench_id = 0, uint8_t ench_amt = 0) {
    CardInstance c{};
    c.id = id;
    c.cost_override = -1;
    const CardMeta m = get_card_meta(id);
    if ((m.meta_flags & CMF_EXHAUST) && !(upg && (m.meta_flags & CMF_UPG_NO_EXHAUST))) c.flags |= CF_EXHAUST;
    if ((m.meta_flags & CMF_ETHEREAL) && !(upg && (m.meta_flags & CMF_UPG_NO_ETHEREAL))) c.flags |= CF_ETHEREAL;
    if (m.meta_flags & CMF_RETAIN) c.flags |= CF_RETAIN;
    if (m.meta_flags & CMF_INNATE) c.flags |= CF_INNATE;
    if (upg) {
        c.flags |= CF_UPGRADED;
        if (m.meta_flags & CMF_UPG_RETAIN) c.flags |= CF_RETAIN;
        if (m.meta_flags & CMF_UPG_INNATE) c.flags |= CF_INNATE;
    }
    c.enchant_id = ench_id;
    c.enchant_amt = ench_amt;
    return c;
}

static void setup_regent_combat(
    CombatState& s,
    const std::vector<CardInstance>& hand_cards,
    const std::vector<CardInstance>& draw_cards = {},
    int num_enemies = 1,
    int16_t enemy_hp = 100,
    uint16_t regent_relic_mask = 0,
    int8_t energy = 10,
    uint8_t stars = 0)
{
    std::memset(&s, 0, sizeof(CombatState));
    s.shuffle_rng.seed(12345ULL);
    s.combat_rng.seed(23456ULL);
    s.monster_ai_rng.seed(34567ULL);
    s.target_rng.seed(45678ULL);
    s.card_select_rng.seed(56789ULL);
    s.round_num = 1;
    s.potions_enabled = 1;

    auto& p = s.player;
    p.character = CHAR_REGENT;
    p.is_player_turn = 1;
    p.turn_num = 1;
    p.regent_relic_mask = regent_relic_mask;
    p.hp = 75;
    p.max_hp = 75;
    p.energy = energy;
    p.max_energy = energy;
    p.stars = stars;
    p.potion_slots = 3;
    for (int i = 0; i < MAX_POTIONS; ++i) p.potions[i] = PotionId::NONE;

    uint16_t sk = 1;
    for (auto c : hand_cards) {
        c.sort_key = sk++;
        if (c.cost_override == 0 && !(c.flags & CF_FREE_TURN)) c.cost_override = -1;
        p.hand.push_back(c);
    }
    for (auto c : draw_cards) {
        c.sort_key = sk++;
        if (c.cost_override == 0 && !(c.flags & CF_FREE_TURN)) c.cost_override = -1;
        p.draw.push_back(c);
    }

    s.num_enemies = static_cast<uint8_t>(num_enemies);
    for (int i = 0; i < num_enemies; ++i) {
        auto& e = s.enemies[i];
        e.id = MonsterId::TWIG_SLIME_M;
        e.alive = 1;
        e.hp = enemy_hp;
        e.max_hp = enemy_hp;
        e.move_state = 1; // Legacy attack: 11 dmg
        e.intent_type = INTENT_ATTACK;
        e.intent_dmg = 11;
        e.intent_hits = 1;
        e.slot_idx = static_cast<uint8_t>(i);
        e.ai_rng.seed(1000ULL + static_cast<uint64_t>(i));
    }
    s.enemy_total_max_hp = static_cast<int16_t>(num_enemies * enemy_hp);
}

static bool test_1_starter_and_ancients() {
    RunState r0{}, r10{};
    run_reset(r0, 1001ULL, 0, 0.0f, CHAR_REGENT);
    run_reset(r10, 1001ULL, 10, 0.0f, CHAR_REGENT);

    CHECK(r0.character == CHAR_REGENT, "r0.character == CHAR_REGENT");
    CHECK(r0.max_hp == 75 && r0.hp == 75, "A0 Regent starts at 75/75 HP");
    CHECK(r10.max_hp == 75 && r10.hp == 60, "A10 Regent starts at 60/75 HP");
    CHECK(r0.gold == 99 && r0.base_max_energy == 3 && r0.potion_slots == 3, "A0 gold/energy/potions");
    CHECK(r0.deck_count == 10, "A0 Regent starts with 10 cards");
    CHECK(r10.deck_count == 11, "A10 Regent starts with 11 cards (+Ascender's Bane)");
    CHECK(r0.num_relics == 1 && r0.relic_ids[0] == RelicId::DIVINE_RIGHT, "Starts with Divine Right");
    CHECK((r0.regent_relic_mask & RGRF_DIVINE_RIGHT) != 0, "RGRF_DIVINE_RIGHT set");
    CHECK(r0.has_burning_blood == 0 && r0.silent_relic_mask == 0, "No IC/Silent starter relics");

    int ns = 0, nd = 0, nf = 0, nv = 0;
    for (int i = 0; i < r0.deck_count; ++i) {
        if (r0.deck[i].id == CardId::STRIKE_REGENT) ns++;
        else if (r0.deck[i].id == CardId::DEFEND_REGENT) nd++;
        else if (r0.deck[i].id == CardId::FALLING_STAR) nf++;
        else if (r0.deck[i].id == CardId::VENERATE) nv++;
    }
    CHECK(ns == 4 && nd == 4 && nf == 1 && nv == 1, "Starter deck: 4 Strike, 4 Defend, 1 FallingStar, 1 Venerate");

    // TouchOfOrobas: DivineRight -> DivineDestiny
    run_obtain_relic(r0, kCatIdx_TOUCH_OF_OROBAS);
    CHECK((r0.regent_relic_mask & RGRF_DIVINE_DESTINY) != 0, "TouchOfOrobas grants DivineDestiny");
    CHECK((r0.regent_relic_mask & RGRF_DIVINE_RIGHT) == 0, "TouchOfOrobas removes DivineRight");

    // ArchaicTooth: FallingStar -> MeteorShower
    run_obtain_relic(r0, kCatIdx_ARCHAIC_TOOTH);
    bool has_meteor = false, has_falling = false;
    for (int i = 0; i < r0.deck_count; ++i) {
        if (r0.deck[i].id == CardId::METEOR_SHOWER) has_meteor = true;
        if (r0.deck[i].id == CardId::FALLING_STAR) has_falling = true;
    }
    CHECK(has_meteor && !has_falling, "ArchaicTooth transforms FallingStar -> MeteorShower");

    // DustyTome: adds TheSealedThrone+
    run_obtain_relic(r0, kCatIdx_DUSTY_TOME);
    bool has_throne_upg = false;
    for (int i = 0; i < r0.deck_count; ++i) {
        if (r0.deck[i].id == CardId::THE_SEALED_THRONE && r0.deck[i].upgraded) has_throne_upg = true;
    }
    CHECK(has_throne_upg, "DustyTome adds upgraded TheSealedThrone+");

    return true;
}

static bool test_2_stars_and_persistence() {
    CombatState s{};
    setup_regent_combat(s,
        {mk_card(CardId::FALLING_STAR), mk_card(CardId::VENERATE), mk_card(CardId::STARDUST)},
        {mk_card(CardId::STRIKE_REGENT), mk_card(CardId::STRIKE_REGENT), mk_card(CardId::STRIKE_REGENT),
         mk_card(CardId::STRIKE_REGENT), mk_card(CardId::STRIKE_REGENT)},
        1, 100, 0, 5, /*stars=*/1);

    // FallingStar costs 2 Stars -> unplayable at 1 Star
    CHECK(!can_play_card(s, 0, 0), "FallingStar unplayable with 1 Star");
    // Venerate costs 1E, grants 2 Stars -> 3 Stars
    CHECK(play_card(s, 1, 0), "Play Venerate");
    CHECK(s.player.stars == 3, "Venerate gained 2 Stars (1 -> 3)");
    // FallingStar now playable -> spends 2 Stars, deals 8 dmg, applies 1 Vuln & 1 Weak
    CHECK(can_play_card(s, 0, 0), "FallingStar playable with 3 Stars");
    CHECK(play_card(s, 0, 0), "Play FallingStar");
    CHECK(s.player.stars == 1, "FallingStar spent 2 Stars (3 -> 1)");
    CHECK(s.enemies[0].hp == 92, "FallingStar dealt 8 damage");
    CHECK(s.enemies[0].powers.get(PowerId::VULNERABLE_POWER) == 1, "FallingStar applied 1 Vulnerable");
    CHECK(s.enemies[0].powers.get(PowerId::WEAK_POWER) == 1, "FallingStar applied 1 Weak");

    // End turn -> Stars persist into Turn 2!
    end_player_turn(s);
    CHECK(s.player.stars == 1, "Stars persist across turns");

    // Stardust (X*): spends all Stars (give 4 Stars first) and hits 4 times for 5 dmg
    CombatState s2{};
    setup_regent_combat(s2, {mk_card(CardId::STARDUST)}, {}, 1, 100, 0, 3, 4);
    CHECK(play_card(s2, 0, 0), "Play Stardust");
    CHECK(s2.player.stars == 0, "Stardust spent all 4 Stars");
    CHECK(s2.enemies[0].hp == 80, "Stardust dealt 4x5 = 20 damage");

    return true;
}

static bool test_3_forge_and_sovereign_blade_ecosystem() {
    CombatState s{};
    setup_regent_combat(s,
        {mk_card(CardId::WROUGHT_IN_WAR), mk_card(CardId::PARRY), mk_card(CardId::SEEKING_EDGE),
         mk_card(CardId::SWORD_SAGE), mk_card(CardId::CONQUEROR)},
        {}, 2, 150, 0, 15, 0);

    // 1. WroughtInWar deals 7 and Forges 7 -> creates SovereignBlade in hand (base 10 + 7 = 17 dmg)
    CHECK(play_card(s, 0, 0), "Play WroughtInWar");
    CHECK(s.enemies[0].hp == 143, "WroughtInWar dealt 7 dmg");
    int sb_idx = -1;
    for (int i = 0; i < s.player.hand.count; ++i) {
        if (s.player.hand.cards[i].id == CardId::SOVEREIGN_BLADE) sb_idx = i;
    }
    CHECK(sb_idx >= 0 && s.player.hand.cards[sb_idx].misc == 7, "Forge created SovereignBlade with misc=7");

    // 2. Parry (+10 ParryPower), SeekingEdge (Forge 7 -> misc=14, AOE SovereignBlade), SwordSage (+1 replay), Conqueror (2x SovereignBlade dmg on enemy 0 + Forge 3 -> misc=17)
    CHECK(play_card(s, 0, 0), "Play Parry");
    CHECK(play_card(s, 0, 0), "Play SeekingEdge");
    CHECK(play_card(s, 0, 0), "Play SwordSage");
    CHECK(play_card(s, 0, 0), "Play Conqueror on enemy 0");

    // Find SovereignBlade: now misc=17 (total base 27), AOE, 2 replays (1+1 SwordSage), enemy 0 has Conqueror (2x -> 54/hit), enemy 1 takes 27/hit, Parry grants 10 Block per replay (20 total)
    sb_idx = -1;
    for (int i = 0; i < s.player.hand.count; ++i) {
        if (s.player.hand.cards[i].id == CardId::SOVEREIGN_BLADE) sb_idx = i;
    }
    CHECK(sb_idx >= 0 && s.player.hand.cards[sb_idx].misc == 17, "SovereignBlade misc accumulated to 17");
    CHECK(play_card(s, sb_idx, 0), "Play SeekingEdge+Parry+SwordSage SovereignBlade");
    CHECK(s.enemies[0].hp == 143 - 108, "Enemy 0 took 2x(27*2)=108 from Conqueror+SwordSage SovereignBlade");
    CHECK(s.enemies[1].hp == 150 - 54, "Enemy 1 took 2x27=54 from SeekingEdge+SwordSage SovereignBlade");
    CHECK(s.player.block == 20, "Parry granted 10x2=20 Block across 2 replays");

    // 3. BeatIntoShape: scales Forge with prior player attack hits on target this turn
    CombatState s2{};
    setup_regent_combat(s2, {mk_card(CardId::STRIKE_REGENT), mk_card(CardId::BEAT_INTO_SHAPE)}, {}, 1, 100, 0, 10, 0);
    CHECK(play_card(s2, 0, 0), "Play StrikeRegent (1 hit)");
    CHECK(s2.enemies[0].player_atk_hits_turn == 1, "Enemy tracked 1 attack hit this turn");
    CHECK(play_card(s2, 0, 0), "Play BeatIntoShape");
    CHECK(s2.player.hand.count == 1 && s2.player.hand.cards[0].id == CardId::SOVEREIGN_BLADE, "BeatIntoShape forged SovereignBlade");
    CHECK(s2.player.hand.cards[0].misc == 10, "BeatIntoShape forged 5*(1+1)=10");

    return true;
}

static bool test_4_all_9_regent_relics_and_3_potions() {
    // 1. Turn-1 relics: DivineRight (+3*), FencingManual (Forge 10), OrangeDough (+2 Colorless), Regalite (+4 Block once/turn on card gen)
    CombatState s{};
    setup_regent_combat(s, {},
        {mk_card(CardId::STRIKE_REGENT), mk_card(CardId::STRIKE_REGENT), mk_card(CardId::DEFEND_REGENT),
         mk_card(CardId::DEFEND_REGENT), mk_card(CardId::VENERATE)},
        1, 100, RGRF_DIVINE_RIGHT | RGRF_FENCING_MANUAL | RGRF_ORANGE_DOUGH | RGRF_REGALITE | RGRF_LUNAR_PASTRY, 3, 0);
    s.player.turn_num = 0;
    s.round_num = 0;
    begin_player_turn(s);
    CHECK(s.player.stars == 3, "DivineRight T1 +3 Stars");
    CHECK(s.player.block == 4, "Regalite triggered once for +4 Block on FencingManual/OrangeDough card gen");
    CHECK(s.player.hand.count == 8, "5 drawn + 1 SovereignBlade + 2 OrangeDough Colorless = 8 cards");

    // LunarPastry EOT +1 Star
    end_player_turn(s);
    CHECK(s.player.stars == 4, "LunarPastry granted +1 Star at EOT");

    // 2. DivineDestiny (+7* T1)
    CombatState sd{};
    setup_regent_combat(sd, {}, {mk_card(CardId::STRIKE_REGENT)}, 1, 100, RGRF_DIVINE_DESTINY, 3, 0);
    sd.player.turn_num = 0;
    sd.round_num = 0;
    begin_player_turn(sd);
    CHECK(sd.player.stars == 7, "DivineDestiny T1 +7 Stars");

    // 3. MiniRegent (first Star spend/turn -> +1 STR) & GalacticDust (every 10 Stars spent -> +10 Block)
    CombatState sg{};
    setup_regent_combat(sg,
        {mk_card(CardId::COMET), mk_card(CardId::COMET)}, {}, 1, 200,
        RGRF_MINI_REGENT | RGRF_GALACTIC_DUST, 5, 10);
    CHECK(play_card(sg, 0, 0), "Play 1st Comet (5*)");
    CHECK(sg.player.powers.get(PowerId::STRENGTH_POWER) == 1, "MiniRegent granted +1 STR on 1st Star spend");
    CHECK(sg.player.galactic_dust_ctr == 5 && sg.player.block == 0, "GalacticDust ctr=5, no block yet");
    CHECK(play_card(sg, 0, 0), "Play 2nd Comet (5*)");
    CHECK(sg.player.powers.get(PowerId::STRENGTH_POWER) == 1, "MiniRegent only triggers once/turn");
    CHECK(sg.player.galactic_dust_ctr == 0 && sg.player.block == 10, "GalacticDust triggered at 10 Stars -> +10 Block");

    // 4. VitruvianMinion: 2x damage & 2x block on Minion cards
    CombatState sv{};
    setup_regent_combat(sv,
        {mk_card(CardId::MINION_DIVE_BOMB), mk_card(CardId::MINION_SACRIFICE), mk_card(CardId::STRIKE_REGENT)},
        {}, 1, 100, RGRF_VITRUVIAN_MINION, 5, 0);
    CHECK(play_card(sv, 0, 0), "Play MinionDiveBomb");
    CHECK(sv.enemies[0].hp == 100 - 22, "VitruvianMinion doubled MinionDiveBomb (11 -> 22)");
    CHECK(play_card(sv, 0, 0), "Play MinionSacrifice");
    CHECK(sv.player.block == 14, "VitruvianMinion doubled MinionSacrifice (7 -> 14)");
    CHECK(play_card(sv, 0, 0), "Play StrikeRegent (non-Minion)");
    CHECK(sv.enemies[0].hp == 100 - 22 - 6, "Non-Minion StrikeRegent deals normal 6 dmg");

    // 5. All 3 Regent Potions: StarPotion (+3*), KingsCourage (Forge 15), CosmicConcoction (+3 upgraded Colorless)
    CombatState sp{};
    setup_regent_combat(sp, {}, {}, 1, 100, 0, 3, 0);
    sp.player.potions[0] = PotionId::STAR_POTION;
    sp.player.potions[1] = PotionId::KINGS_COURAGE;
    sp.player.potions[2] = PotionId::COSMIC_CONCOCTION;
    sync_potions_held_and_belt_buckle(sp, false);
    CHECK(use_potion(sp, 0, 0) && sp.player.stars == 3, "StarPotion grants +3 Stars");
    CHECK(use_potion(sp, 1, 0) && sp.player.hand.count == 1 && sp.player.hand.cards[0].id == CardId::SOVEREIGN_BLADE && sp.player.hand.cards[0].misc == 15,
          "KingsCourage Forges 15");
    CHECK(use_potion(sp, 2, 0) && sp.player.hand.count == 4, "CosmicConcoction adds 3 Colorless to Hand");
    for (int i = 1; i < 4; ++i) {
        CHECK((sp.player.hand.cards[i].flags & CF_UPGRADED) != 0, "CosmicConcoction cards are Upgraded");
    }
    return true;
}

static bool test_5_complex_cards_and_powers() {
    // 1. HeavenlyDrill: X=4 -> 8 hits (2*X) of 8 dmg = 64!
    {
        CombatState s{};
        setup_regent_combat(s, {mk_card(CardId::HEAVENLY_DRILL)}, {}, 1, 100, 0, 4, 0);
        CHECK(play_card(s, 0, 0), "Play HeavenlyDrill at 4E");
        CHECK(s.enemies[0].hp == 100 - 64, "HeavenlyDrill X=4 dealt 8x8=64 dmg");
    }

    // 2. MakeItSo returns from Discard on 3rd Skill played this turn; LunarBlast hits = skills_played_turn
    {
        CombatState s{};
        setup_regent_combat(s,
            {mk_card(CardId::DEFEND_REGENT), mk_card(CardId::DEFEND_REGENT), mk_card(CardId::DEFEND_REGENT),
             mk_card(CardId::LUNAR_BLAST)},
            {}, 1, 100, 0, 10, 0);
        s.player.discard.push_back(mk_card(CardId::MAKE_IT_SO));
        CHECK(play_card(s, 0, 0) && play_card(s, 0, 0) && play_card(s, 0, 0), "Play 3 Skills");
        CHECK(s.player.hand.count == 2 && s.player.hand.cards[1].id == CardId::MAKE_IT_SO, "MakeItSo returned on 3rd Skill");
        CHECK(play_card(s, 0, 0), "Play LunarBlast after 3 Skills");
        CHECK(s.enemies[0].hp == 100 - 12, "LunarBlast dealt 3x4=12 dmg");
    }

    // 3. Bombardment auto-plays from Exhaust at start of next turn; IAmInvincible auto-plays from top of Draw at EOT!
    {
        CombatState s{};
        setup_regent_combat(s, {mk_card(CardId::BOMBARDMENT)}, {mk_card(CardId::I_AM_INVINCIBLE), mk_card(CardId::STRIKE_REGENT)}, 1, 100, 0, 5, 0);
        CHECK(play_card(s, 0, 0), "Play Bombardment");
        CHECK(s.enemies[0].hp == 82 && s.player.exhaust.count == 1, "Bombardment dealt 18 & exhausted");
        end_player_turn(s);
        // IAmInvincible auto-played at EOT (+10 Block against 11 dmg -> took 1 HP -> 74 HP), then Bombardment auto-played T2 start (-18 enemy HP)
        CHECK(s.player.hp == 74, "IAmInvincible blocked 10 of 11 enemy dmg at EOT");
        CHECK(s.enemies[0].hp == 64, "Bombardment auto-played from Exhaust at T2 start");
        CHECK(s.player.exhaust.count == 1 && s.player.exhaust.cards[0].id == CardId::BOMBARDMENT, "Bombardment stayed in Exhaust");
    }

    // 4. ParticleWall returns to Hand; ShiningStrike returns to top of Draw
    {
        CombatState s{};
        setup_regent_combat(s, {mk_card(CardId::PARTICLE_WALL), mk_card(CardId::SHINING_STRIKE)}, {mk_card(CardId::DEFEND_REGENT)}, 1, 100, 0, 5, 5);
        CHECK(play_card(s, 0, 0), "Play ParticleWall");
        CHECK(s.player.block == 9 && s.player.hand.count == 2 && s.player.hand.cards[1].id == CardId::PARTICLE_WALL, "ParticleWall returned to Hand");
        CHECK(play_card(s, 0, 0), "Play ShiningStrike");
        CHECK(s.player.draw.cards[0].id == CardId::SHINING_STRIKE, "ShiningStrike went to top of Draw");
    }

    // 5. VoidForm ends turn immediately; next turn first 2 cards cost 0 Energy & 0 Stars!
    {
        CombatState s{};
        setup_regent_combat(s, {mk_card(CardId::VOID_FORM)},
            {mk_card(CardId::COMET), mk_card(CardId::DEVASTATE), mk_card(CardId::STRIKE_REGENT)},
            1, 150, 0, 3, 0);
        CHECK(play_card(s, 0, 0), "Play VoidForm");
        CHECK(s.round_num == 2, "VoidForm immediately ended turn -> Round 2");
        CHECK(can_play_card(s, 0, 0), "Comet (5*) is free via VoidForm even at 0 Stars");
        CHECK(play_card(s, 0, 0), "Play Comet free");
        CHECK(play_card(s, 0, 0), "Play Devastate (1E 4*) free");
        CHECK(s.player.energy == 3, "Zero energy spent on first 2 VoidForm cards");
        CHECK(s.enemies[0].hp == 150 - 33 - 52, "Comet (33 + 3 Vuln) + Devastate (35*1.5=52) dealt 85 dmg");
    }

    // 6. Orbit (4E spent -> +1E), BlackHole (gain & spend Stars -> AOE), Monologue (+temp STR, cleared EOT), Reflect (returns blocked dmg)
    {
        CombatState s{};
        setup_regent_combat(s,
            {mk_card(CardId::ORBIT), mk_card(CardId::BLACK_HOLE), mk_card(CardId::MONOLOGUE),
             mk_card(CardId::VENERATE), mk_card(CardId::REFLECT), mk_card(CardId::STRIKE_REGENT)},
            {mk_card(CardId::DEFEND_REGENT)}, 1, 150, 0, 10, 2);
        CHECK(play_card(s, 0, 0), "Play Orbit (2E)");
        CHECK(play_card(s, 0, 0), "Play BlackHole (1E, orbit=1)");
        CHECK(play_card(s, 0, 0), "Play Monologue (0E)");
        // Venerate (1E, orbit=2, gains 2 Stars -> BlackHole 3 dmg, Monologue +1 STR)
        CHECK(play_card(s, 0, 0), "Play Venerate");
        CHECK(s.player.powers.get(PowerId::STRENGTH_POWER) == 1, "Monologue applied +1 temp STR");
        CHECK(s.enemies[0].hp == 150 - 3, "BlackHole dealt 3 on Star gain");
        // Reflect (1E, 3* -> orbit=3, Block 15, BlackHole 3 dmg on Star spend, Monologue +1 STR -> 2)
        CHECK(play_card(s, 0, 0), "Play Reflect");
        CHECK(s.enemies[0].hp == 150 - 6, "BlackHole dealt 3 on Star spend");
        // StrikeRegent (1E -> orbit=4 -> +1E refund!, deals 6+2=8, Monologue +1 STR -> 3)
        int8_t e_before = s.player.energy;
        CHECK(play_card(s, 0, 0), "Play StrikeRegent (triggers Orbit +1E)");
        CHECK(s.player.energy == e_before, "Orbit refunded 1 Energy on 4th Energy spent");
        // End turn: Monologue clears temp STR; enemy attacks for 11 into 15 Block -> Reflect deals 11 back!
        int16_t ehp_before_et = s.enemies[0].hp;
        end_player_turn(s);
        CHECK(s.player.powers.get(PowerId::STRENGTH_POWER) == 0, "Monologue temp STR cleared at EOT");
        CHECK(s.enemies[0].hp == ehp_before_et - 11, "Reflect dealt 11 blocked dmg back to attacker");
    }

    // 7. KinglyKick (-1 cost on draw) & KinglyPunch (+4 dmg on draw)
    {
        CombatState s{};
        setup_regent_combat(s, {}, {mk_card(CardId::KINGLY_KICK), mk_card(CardId::KINGLY_PUNCH)}, 1, 100, 0, 5, 0);
        draw_cards(s, 2, false, 0);
        CHECK(get_card_cost_in_combat(s, s.player.hand.cards[0]) == 3, "KinglyKick cost dropped 4 -> 3 on draw");
        CHECK(play_card(s, 1, 0), "Play KinglyPunch");
        CHECK(s.enemies[0].hp == 100 - 12, "KinglyPunch dealt 8+4=12 dmg after 1 draw");
    }

    // 8. Royalties grants extra gold on combat victory
    {
        RunState r{};
        run_reset(r, 4242ULL, 0, 0.0f, CHAR_REGENT);
        int16_t g0 = r.gold;
        setup_regent_combat(r.combat, {mk_card(CardId::ROYALTIES), mk_card(CardId::DEVASTATE)}, {}, 1, 30, 0, 5, 5);
        r.phase = PHASE_COMBAT;
        CHECK(play_card(r.combat, 0, 0), "Play Royalties");
        CHECK(play_card(r.combat, 0, 0), "Kill enemy with Devastate");
        CHECK(r.combat.done && r.combat.won && r.combat.royalties_gold == 30, "Royalties recorded 30 gold on victory");
        sync_combat_to_run_counters(r);
        CHECK(r.gold == g0 + 30, "Royalties gold synced into RunState gold");
    }

    return true;
}

static bool test_6_modal_choices_and_determinize() {
    // 1. Begone (CHOICE_BEGONE_HAND -> MINION_STRIKE) & Guards (CHOICE_GUARDS_HAND -> MINION_SACRIFICE + Done)
    {
        CombatState s{};
        setup_regent_combat(s,
            {mk_card(CardId::BEGONE, true), mk_card(CardId::STRIKE_REGENT), mk_card(CardId::DEFEND_REGENT)},
            {}, 1, 100, 0, 5, 0);
        CHECK(play_card(s, 0, 0) && s.choice.mode == CHOICE_BEGONE_HAND, "Begone opens CHOICE_BEGONE_HAND");
        CHECK(step_choice_action(s, 0), "Transform hand slot 0");
        CHECK(s.choice.mode == CHOICE_NONE && s.player.hand.cards[0].id == CardId::MINION_STRIKE && (s.player.hand.cards[0].flags & CF_UPGRADED),
              "Begone+ transformed slot 0 into MinionStrike+");

        CombatState sg{};
        setup_regent_combat(sg,
            {mk_card(CardId::GUARDS), mk_card(CardId::STRIKE_REGENT), mk_card(CardId::DEFEND_REGENT)},
            {}, 1, 100, 0, 5, 0);
        CHECK(play_card(sg, 0, 0) && sg.choice.mode == CHOICE_GUARDS_HAND, "Guards opens CHOICE_GUARDS_HAND");
        CHECK(step_choice_action(sg, 0), "Transform slot 0 to MinionSacrifice");
        CHECK(sg.choice.mode == CHOICE_GUARDS_HAND, "Guards stays open for multi-select");
        CHECK(step_choice_action(sg, MAX_HAND), "Finish Guards via Done sentinel");
        CHECK(sg.choice.mode == CHOICE_NONE && sg.player.hand.cards[0].id == CardId::MINION_SACRIFICE && sg.player.hand.cards[1].id == CardId::DEFEND_REGENT,
              "Guards transformed chosen card only");
    }

    // 2. Charge (CHOICE_CHARGE_DRAW) + clone_determinized index safety!
    {
        CombatState s{};
        setup_regent_combat(s, {mk_card(CardId::CHARGE)},
            {mk_card(CardId::STRIKE_REGENT), mk_card(CardId::DEFEND_REGENT), mk_card(CardId::VENERATE)},
            1, 100, 0, 5, 0);
        CHECK(play_card(s, 0, 0) && s.choice.mode == CHOICE_CHARGE_DRAW && s.choice.num_candidates == 3, "Charge opens CHOICE_CHARGE_DRAW");
        CombatState det{};
        clone_determinized(s, det, 99999ULL);
        CHECK(det.choice.mode == CHOICE_CHARGE_DRAW && det.choice.num_candidates == 3, "clone_determinized preserves CHOICE_CHARGE_DRAW");
        CHECK(step_choice_action(det, 0) && det.choice.mode == CHOICE_CHARGE_DRAW, "1st Charge pick");
        CHECK(step_choice_action(det, 0) && det.choice.mode == CHOICE_NONE, "2nd Charge pick completes");
        int dive_cnt = 0;
        for (int i = 0; i < det.player.draw.count; ++i)
            if (det.player.draw.cards[i].id == CardId::MINION_DIVE_BOMB) dive_cnt++;
        CHECK(dive_cnt == 2, "Charge transformed 2 draw cards into MinionDiveBomb");
    }

    // 3. DecisionsDecisions (draw 3, pick Skill -> auto-plays 3 times)
    {
        CombatState s{};
        setup_regent_combat(s, {mk_card(CardId::DECISIONS_DECISIONS)},
            {mk_card(CardId::DEFEND_REGENT), mk_card(CardId::CLOAK_OF_STARS), mk_card(CardId::STRIKE_REGENT)},
            1, 100, 0, 0, 6);
        CHECK(play_card(s, 0, 0) && s.choice.mode == CHOICE_DECISIONS_HAND, "DecisionsDecisions opens CHOICE_DECISIONS_HAND");
        CHECK(s.choice.num_candidates == 2, "Only 2 Skills eligible in hand");
        CHECK(step_choice_action(s, s.choice.candidates[0]), "Pick DefendRegent -> auto-play 3 times");
        CHECK(s.choice.mode == CHOICE_NONE && s.player.block == 15, "DecisionsDecisions played DefendRegent 3x for 15 Block");
    }

    // 4. Quasar (CHOICE_DISCOVER_CARD, normal cost, upgraded if Quasar+) & HeirloomHammer (CHOICE_HEIRLOOM_HAND)
    {
        CombatState s{};
        setup_regent_combat(s, {mk_card(CardId::QUASAR, true)}, {}, 1, 100, 0, 3, 2);
        CHECK(play_card(s, 0, 0) && s.choice.mode == CHOICE_DISCOVER_CARD && s.choice.num_candidates == 3, "Quasar+ opens Discover");
        CHECK(step_choice_action(s, 0) && s.choice.mode == CHOICE_NONE && s.player.hand.count == 1, "Quasar+ added chosen Colorless");
        CHECK((s.player.hand.cards[0].flags & CF_UPGRADED) != 0, "Quasar+ upgraded discovered card");

        CombatState sh{};
        setup_regent_combat(sh, {mk_card(CardId::HEIRLOOM_HAMMER), mk_card(CardId::FLASH_OF_STEEL), mk_card(CardId::PANACHE)}, {}, 1, 100, 0, 5, 0);
        CHECK(play_card(sh, 0, 0) && sh.choice.mode == CHOICE_HEIRLOOM_HAND && sh.choice.num_candidates == 2, "HeirloomHammer opens CHOICE_HEIRLOOM_HAND");
        CHECK(step_choice_action(sh, 0) && sh.choice.mode == CHOICE_NONE && sh.player.hand.count == 3, "HeirloomHammer copied Colorless card");
    }

    // 5. ForegoneConclusion (next turn multi-pick CHOICE_DROPLET_PRECOG) & Tyranny (start of turn CHOICE_EXHAUST_HAND)
    {
        CombatState s{};
        setup_regent_combat(s, {mk_card(CardId::FOREGONE_CONCLUSION), mk_card(CardId::TYRANNY)},
            {mk_card(CardId::STRIKE_REGENT), mk_card(CardId::DEFEND_REGENT), mk_card(CardId::VENERATE),
             mk_card(CardId::FALLING_STAR), mk_card(CardId::GLOW), mk_card(CardId::PATTER),
             mk_card(CardId::BULWARK), mk_card(CardId::COMET)},
            1, 100, 0, 5, 0);
        CHECK(play_card(s, 0, 0) && play_card(s, 0, 0), "Play ForegoneConclusion & Tyranny");
        end_player_turn(s);
        CHECK(s.choice.mode == CHOICE_DROPLET_PRECOG && s.choice.pending_draw == 2, "ForegoneConclusion opens 2-pick CHOICE_DROPLET_PRECOG");
        CHECK(step_choice_action(s, 0) && s.choice.mode == CHOICE_DROPLET_PRECOG, "1st ForegoneConclusion pick");
        CHECK(step_choice_action(s, 0) && s.choice.mode == CHOICE_EXHAUST_HAND, "2nd pick transitions into Tyranny CHOICE_EXHAUST_HAND");
        CHECK(step_choice_action(s, 0) && s.choice.mode == CHOICE_NONE, "Tyranny exhaust resolves cleanly");
        CHECK(s.player.exhaust.count == 1, "Tyranny exhausted 1 card");
    }

    return true;
}

static bool test_7_obs_encoding_and_full_rollouts() {
    // 1. Verify obs encoding & Regent relic bits & Star features
    RunState r{};
    run_reset(r, 7777ULL, 10, 0.0f, CHAR_REGENT);
    float globals[OBS_GLOBAL_F], relics[OBS_RELIC_BITS];
    int32_t act_types[OBS_MAX_ACTIVE], act_eids[OBS_MAX_ACTIVE];
    float act_feats[OBS_MAX_ACTIVE * OBS_TOKEN_F];
    int32_t deck_eids[OBS_MAX_DECK_BAG];
    uint8_t deck_counts[OBS_MAX_DECK_BAG * 3], deck_meta[OBS_MAX_DECK_BAG * 2];
    int32_t relic_eids[OBS_MAX_RELIC_BAG];
    int16_t p_pwr_ids[OBS_MAX_POWERS], p_pwr_amts[OBS_MAX_POWERS];
    uint8_t e_pwr_tok[OBS_MAX_ENEMIES];
    int16_t e_pwr_ids[OBS_MAX_ENEMIES * OBS_MAX_POWERS], e_pwr_amts[OBS_MAX_ENEMIES * OBS_MAX_POWERS];
    uint8_t cand_mask[OBS_MAX_CANDS];
    int16_t cand_src[OBS_MAX_CANDS], cand_dst[OBS_MAX_CANDS], cand_sem[OBS_MAX_CANDS];
    float cand_feats[OBS_MAX_CANDS * OBS_CAND_F];
    int32_t cand_env_acts[OBS_MAX_CANDS];
    uint8_t is_macro = 0;

    auto encode_now = [&](const RunState& rs) -> int {
        encode_obs(
            rs, globals, relics, act_types, act_eids, act_feats,
            deck_eids, deck_counts, deck_meta, relic_eids,
            p_pwr_ids, p_pwr_amts, e_pwr_tok, e_pwr_ids, e_pwr_amts,
            cand_mask, cand_src, cand_dst, cand_sem, cand_feats, cand_env_acts, &is_macro,
            nullptr, nullptr, nullptr, nullptr);
        int cnt = 0;
        for (int i = 0; i < OBS_MAX_CANDS; ++i) if (cand_mask[i]) cnt++;
        return cnt;
    };

    int nc = encode_now(r);
    CHECK(nc > 0, "Initial Regent state has legal candidates");
    CHECK(std::fabs(globals[79] - 2.0f) < 1e-5f, "Regent globals[79] == 2.0f");
    CHECK(relics[12] == 1.0f, "DivineRight encoded in relic_bits[12]");

    // 1b. Verify globals[78] SovereignBlade tracking across Discard/Draw, 1-ply Conqueror+SovereignBlade / CrushUnder / Alignment,
    //     and LethalSolver preserving ROYALTIES + solving Venerate -> Stardust lethal!
    {
        RunState rt{};
        run_reset(rt, 9091ULL, 10, 0.0f, CHAR_REGENT);
        rt.phase = PHASE_COMBAT;
        setup_regent_combat(rt.combat,
            {mk_card(CardId::SOVEREIGN_BLADE), mk_card(CardId::CRUSH_UNDER), mk_card(CardId::ALIGNMENT)},
            {mk_card(CardId::SOVEREIGN_BLADE, true)},
            1, 40, RGRF_DIVINE_RIGHT, 5, 2);
        rt.combat.player.hand.cards[0].misc = 10; // 10 + 10 = 20
        rt.combat.player.draw.cards[0].misc = 25; // 10 + 25 = 35 -> max_sb_dmg = 35 (CMF_UPG_COST1 keeps base dmg=10)
        rt.combat.enemies[0].powers.set(PowerId::CONQUEROR_POWER, 1);
        rt.combat.enemies[0].intent_dmg = 12;
        rt.combat.enemies[0].intent_hits = 1;
        int nrt = encode_now(rt);
        CHECK(nrt >= 4, "Regent 1-ply combat candidates present");
        CHECK(std::fabs(globals[78] - 35.0f / 50.0f) < 1e-4f, "globals[78] encodes max SovereignBlade base+misc dmg across piles");
        bool saw_sb_kill = false, saw_cu_red = false, saw_align_e = false;
        for (int ci = 0; ci < OBS_MAX_CANDS; ++ci) {
            if (!cand_mask[ci]) continue;
            float* cf = cand_feats + ci * OBS_CAND_F;
            if (cand_env_acts[ci] == 1 + 0 * 6) { // SovereignBlade (20 * 2 Conqueror = 40 lethal!)
                saw_sb_kill = (std::fabs(cf[0] - 40.0f / 30.0f) < 1e-3f && cf[2] > 0.9f && cf[3] > 0.9f);
            } else if (cand_env_acts[ci] == 1 + 1 * 6) { // CrushUnder (-6 STR reduces 12 -> 6 incoming)
                saw_cu_red = (std::fabs(cf[4] - 6.0f / 30.0f) < 1e-3f);
            } else if (cand_env_acts[ci] == 1 + 2 * 6) { // Alignment (0E -> +2E)
                saw_align_e = (std::fabs(cf[5] - 2.0f / 5.0f) < 1e-3f);
            }
        }
        CHECK(saw_sb_kill, "1-ply consequence detects Conqueror 2x SovereignBlade lethal (40 dmg)");
        CHECK(saw_cu_red, "1-ply consequence detects CrushUnder -6 STR incoming damage reduction");
        CHECK(saw_align_e, "1-ply consequence detects Alignment +2 net energy");

        // LethalSolver: must play Royalties (act 1) before Venerate (2E -> +2*) + Stardust (2*5=10 dmg >= 10 HP)
        RunState rl{};
        run_reset(rl, 9092ULL, 10, 0.0f, CHAR_REGENT);
        rl.phase = PHASE_COMBAT;
        setup_regent_combat(rl.combat,
            {mk_card(CardId::ROYALTIES), mk_card(CardId::VENERATE), mk_card(CardId::STARDUST)},
            {}, 1, 10, 0, 2, 0);
        for (int ls = 0; ls < 5 && !rl.combat.done; ++ls) {
            int32_t l_act = search::solve_deterministic_lethal_1turn(rl, 256, 8);
            CHECK(l_act > 0, "LethalSolver finds winning step in Venerate + Royalties + Stardust");
            CHECK(step_action(rl.combat, l_act), "Execute LethalSolver step");
        }
        CHECK(rl.combat.done && rl.combat.won && rl.combat.royalties_gold == 30,
              "LethalSolver wins turn 1 while preserving Royalties gold");
    }

    // 1c. Verify Regent macro synergy features in PHASE_CARD_REWARD
    {
        RunState rm{};
        run_reset(rm, 9093ULL, 10, 0.0f, CHAR_REGENT);
        run_add_card(rm, CardId::FURNACE, 1);
        run_add_card(rm, CardId::COMET, 0);
        // Starter kit has Venerate (+2*), FallingStar (2*), Gathering/etc -> add enough cards so deck_count > 20
        while (rm.deck_count < 23) run_add_card(rm, CardId::DEFEND_REGENT, 0);
        rm.phase = PHASE_CARD_REWARD;
        rm.num_card_offers = 2;
        rm.card_offers[0] = {CardId::THE_SMITH, 1, 3, 0, 0};
        rm.card_offers[1] = {CardId::SOLAR_STRIKE, 0, 2, 0, 0};
        rm.card_reward_is_select = 0;
        int nrm = encode_now(rm);
        CHECK(nrm >= 3, "Regent macro card reward has >= 3 candidates");
        CHECK(globals[80] > 0.05f && globals[81] > 0.10f && globals[82] > 0.15f &&
              globals[83] > 0.05f && globals[84] > 0.10f && globals[85] > 0.15f,
              "Regent macro globals[80..85] encode star gen/spend/cost, forge, payoff, bloat");
        bool saw_smith = false, saw_skip = false;
        for (int ci = 0; ci < OBS_MAX_CANDS; ++ci) {
            if (!cand_mask[ci]) continue;
            const float* cf = cand_feats + ci * OBS_CAND_F;
            if (cand_sem[ci] == CSEM_CARD_REWARD_TAKE && cand_env_acts[ci] == E2E_ACT_OPT_START + 0) {
                const int tok_slot = cand_src[ci] - (OBS_GLOBAL_TOKENS + OBS_POOLED_SLOTS);
                const float* tf = (tok_slot >= 0 && tok_slot < OBS_MAX_ACTIVE) ? (act_feats + tok_slot * OBS_TOKEN_F) : nullptr;
                saw_smith = tf &&
                    std::fabs(tf[12] - 4.0f / 7.0f) < 1e-4f &&
                    std::fabs(tf[14] - 16.0f / 15.0f) < 1e-4f &&
                    std::fabs(cf[5] - 4.0f / 7.0f) < 1e-4f &&
                    std::fabs(cf[7] - 16.0f / 15.0f) < 1e-4f &&
                    std::fabs(cf[10] - static_cast<float>(rm.deck_count - 20) / 15.0f) < 1e-4f;
            } else if (cand_sem[ci] == CSEM_CARD_REWARD_SKIP) {
                saw_skip = (cf[0] > 0.15f && cf[1] > 0.30f && cf[2] > 0.10f);
            }
        }
        CHECK(saw_smith, "Regent PHASE_CARD_REWARD TOK_OFFER[12..16] & TAKE[5..10] encode StarCost/Forge/Bloat");
        CHECK(saw_skip, "Regent PHASE_CARD_REWARD SKIP encodes deck bloat, act, and scaling count");
    }

    // 2. Run 100 full random A10 Regent rollouts (verifying zero crashes, zero NaNs, zero deadlocks, strict pool isolation!)
    Rng rng;
    rng.seed(0xC0FFEE123456789ULL);
    int total_steps = 0;
    int combats_seen = 0;
    int max_floor = 0;
    for (int ep = 0; ep < 100; ++ep) {
        RunState run{};
        run_reset(run, 10000ULL + static_cast<uint64_t>(ep), 10, 0.0f, CHAR_REGENT);
        for (int step = 0; step < 600 && !run.done; ++step) {
            int n = encode_now(run);
            CHECK(n > 0, "Every non-terminal Regent state has >= 1 legal candidate");
            for (int i = 0; i < OBS_GLOBAL_F; ++i) CHECK(std::isfinite(globals[i]), "Finite globals");
            for (int i = 0; i < OBS_MAX_CANDS * OBS_CAND_F; ++i) CHECK(std::isfinite(cand_feats[i]), "Finite cand_feats");
            CHECK(std::fabs(globals[79] - 2.0f) < 1e-5f, "Regent globals[79] == 2.0f throughout run");
            if (!is_macro) combats_seen++;

            // Pool isolation: verify no Ironclad or Silent class cards ever enter Regent deck!
            for (int d = 0; d < run.deck_count; ++d) {
                const CardType dt = get_card_meta(run.deck[d].id).type;
                CHECK(dt == CT_CURSE || dt == CT_STATUS || is_regent_supported_card(run.deck[d].id),
                      "Every non-curse/status card in Regent master deck is Regent-supported");
            }
            for (int ri = 0; ri < run.num_relics; ++ri) {
                CHECK(!is_ironclad_class_relic(run.relic_ids[ri]) && !is_silent_class_relic(run.relic_ids[ri]),
                      "No Ironclad/Silent class relics in Regent run");
            }

            int legal_idx[OBS_MAX_CANDS];
            int nl = 0;
            for (int i = 0; i < OBS_MAX_CANDS; ++i) if (cand_mask[i]) legal_idx[nl++] = i;
            int pick = legal_idx[rng.next_int(nl)];
            run_step_ext(run, cand_env_acts[pick]);
            total_steps++;
        }
        if (run.floor > max_floor) max_floor = run.floor;
    }
    std::printf("  (100 A10 Regent rollouts: %d total steps, %d combat steps, max_floor=%d)\n",
                total_steps, combats_seen, max_floor);
    CHECK(combats_seen > 500, "Substantial Regent combat coverage across rollouts");
    return true;
}

int main() {
    std::printf("=== Regent (STS2 v0.114.0) Comprehensive C++20 Verification Suite ===\n");
    run_test("1. Starter Kit & Ancients (TouchOfOrobas, ArchaicTooth, DustyTome)", test_1_starter_and_ancients);
    run_test("2. Star Resource Gating, Persistence & Stardust X*", test_2_stars_and_persistence);
    run_test("3. Forge & SovereignBlade Ecosystem (SeekingEdge/Parry/SwordSage/Conqueror/BeatIntoShape)", test_3_forge_and_sovereign_blade_ecosystem);
    run_test("4. All 9 Regent Relics & All 3 Regent Potions", test_4_all_9_regent_relics_and_3_potions);
    run_test("5. Complex Regent Cards & Powers (HeavenlyDrill/MakeItSo/Bombardment/IAmInvincible/VoidForm/Orbit/BlackHole/Monologue/Reflect/Royalties)", test_5_complex_cards_and_powers);
    run_test("6. All Regent Modal Choices & clone_determinized Safety", test_6_modal_choices_and_determinize);
    run_test("7. Obs Encoding, Pool Isolation & 100 Full A10 Random Rollouts", test_7_obs_encoding_and_full_rollouts);

    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
