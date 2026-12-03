// Comprehensive C++20 verification suite for The Silent (STS2 v0.114.0)
// Covers: starter kit, Ancients, Events, Poison, Shivs, Discard, Sly, Powers, Relics, Potions,
// Pool Isolation, Observation Encoding, Permutation Equivariance, and Lethal Solver.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sts2/obs/obs_encoder.hpp"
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

// Helper: set up a clean Silent combat against 1 or 2 dummy enemies with controlled HP/intent
static void setup_silent_combat(
    CombatState& s,
    const std::vector<CardInstance>& hand_cards,
    const std::vector<CardInstance>& draw_cards = {},
    int num_enemies = 1,
    int16_t enemy_hp = 100,
    uint16_t silent_relic_mask = 0,
    int8_t energy = 10)
{
    std::memset(&s, 0, sizeof(CombatState));
    s.shuffle_rng.seed(12345ULL);
    s.combat_rng.seed(23456ULL);
    s.monster_ai_rng.seed(34567ULL);
    s.target_rng.seed(45678ULL);
    s.card_select_rng.seed(56789ULL);
    s.round_num = 1;
    s.potions_enabled = true;

    auto& p = s.player;
    p.character = CHAR_SILENT;
    p.is_player_turn = 1;
    p.silent_relic_mask = silent_relic_mask;
    p.hp = 70;
    p.max_hp = 70;
    p.energy = energy;
    p.max_energy = energy;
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
        e.id = MonsterId::SNAPPING_JAXFRUIT;
        e.alive = 1;
        e.hp = enemy_hp;
        e.max_hp = enemy_hp;
        e.intent_type = INTENT_ATTACK;
        e.intent_dmg = 20;
        e.intent_hits = 1;
        e.slot_idx = static_cast<uint8_t>(i);
        e.ai_rng.seed(1000ULL + static_cast<uint64_t>(i));
    }
    s.enemy_total_max_hp = static_cast<int16_t>(num_enemies * enemy_hp);
}

static CardInstance mk_card(CardId id, bool upg = false, uint8_t ench_id = 0, uint8_t ench_amt = 0) {
    CardInstance c{};
    c.id = id;
    c.cost_override = -1;
    if (upg) c.flags |= CF_UPGRADED;
    c.enchant_id = ench_id;
    c.enchant_amt = ench_amt;
    return c;
}

static bool test_1_starter_and_ancients() {
    RunState r0{}, r10{};
    run_reset(r0, 1001ULL, 0, 0.0f, CHAR_SILENT);
    run_reset(r10, 1001ULL, 10, 0.0f, CHAR_SILENT);

    CHECK(r0.character == CHAR_SILENT, "r0.character == CHAR_SILENT");
    CHECK(r0.max_hp == 70 && r0.hp == 70, "A0 Silent starts at 70/70 HP");
    CHECK(r0.gold == 99 && r0.base_max_energy == 3 && r0.potion_slots == 3, "A0 gold/energy/potions");
    CHECK(r0.deck_count == 12, "A0 Silent starts with 12 cards");
    CHECK(r0.num_relics == 1 && r0.relic_ids[0] == RelicId::RING_OF_THE_SNAKE, "Starts with Ring of the Snake");
    CHECK((r0.silent_relic_mask & SRF_RING_OF_THE_SNAKE) != 0, "SRF_RING_OF_THE_SNAKE set");
    CHECK(r0.has_burning_blood == 0, "Does NOT have Burning Blood");

    int ns = 0, nd = 0, nn = 0, nsu = 0;
    for (int i = 0; i < r0.deck_count; ++i) {
        if (r0.deck[i].id == CardId::STRIKE_SILENT) ns++;
        else if (r0.deck[i].id == CardId::DEFEND_SILENT) nd++;
        else if (r0.deck[i].id == CardId::NEUTRALIZE) nn++;
        else if (r0.deck[i].id == CardId::SURVIVOR) nsu++;
    }
    CHECK(ns == 5 && nd == 5 && nn == 1 && nsu == 1, "Exact 5 Strike + 5 Defend + 1 Neutralize + 1 Survivor");

    CHECK(r10.max_hp == 70 && r10.hp == 56, "A10 Silent starts at 56/70 HP (80% WearyTraveler)");
    CHECK(r10.potion_slots == 2, "A10 Silent has 2 potion slots");
    CHECK(r10.deck_count == 13 && r10.deck[12].id == CardId::ASCENDERS_BANE, "A10 Silent has Ascender's Bane");

    // Turn 1 draw with RingOfTheSnake: 5 + 2 = 7 cards, Turn 2 draws 5 cards
    start_run_combat(r0, 0, 0);
    CHECK(r0.combat.player.character == CHAR_SILENT, "combat player character synced");
    CHECK(r0.combat.player.hand.count == 7, "RingOfTheSnake draws 7 cards on T1");
    end_player_turn(r0.combat);
    CHECK(r0.combat.player.hand.count == 5, "RingOfTheSnake draws 5 cards on T2");

    // TouchOfOrobas upgrades RingOfTheSnake -> RingOfTheDrake (+2 draw T1..T3, normal T4)
    RunState rd{};
    run_reset(rd, 2002ULL, 0, 0.0f, CHAR_SILENT);
    run_obtain_relic(rd, kCatIdx_TOUCH_OF_OROBAS);
    CHECK((rd.silent_relic_mask & SRF_RING_OF_THE_SNAKE) == 0, "RingOfTheSnake removed by TouchOfOrobas");
    CHECK((rd.silent_relic_mask & SRF_RING_OF_THE_DRAKE) != 0, "RingOfTheDrake granted by TouchOfOrobas");
    start_run_combat(rd, 0, 0);
    CHECK(rd.combat.player.hand.count == 7, "RingOfTheDrake T1 draws 7");
    end_player_turn(rd.combat);
    CHECK(rd.combat.player.hand.count == 7, "RingOfTheDrake T2 draws 7");
    end_player_turn(rd.combat);
    CHECK(rd.combat.player.hand.count == 7, "RingOfTheDrake T3 draws 7");
    end_player_turn(rd.combat);
    CHECK(rd.combat.player.hand.count == 5, "RingOfTheDrake T4 draws 5");

    // DustyTome -> WRAITH_FORM+, ArchaicTooth -> NEUTRALIZE -> SUPPRESS (preserving upgrade!)
    RunState ra{};
    run_reset(ra, 3003ULL, 0, 0.0f, CHAR_SILENT);
    for (int i = 0; i < ra.deck_count; ++i) {
        if (ra.deck[i].id == CardId::NEUTRALIZE) ra.deck[i].upgraded = 1;
    }
    run_obtain_relic(ra, kCatIdx_DUSTY_TOME);
    bool has_wraith_upg = false;
    for (int i = 0; i < ra.deck_count; ++i) {
        if (ra.deck[i].id == CardId::WRAITH_FORM && ra.deck[i].upgraded == 1) has_wraith_upg = true;
    }
    CHECK(has_wraith_upg, "DustyTome grants WRAITH_FORM+ for Silent");

    run_obtain_relic(ra, kCatIdx_ARCHAIC_TOOTH);
    bool has_neut = false, has_supp_upg = false;
    for (int i = 0; i < ra.deck_count; ++i) {
        if (ra.deck[i].id == CardId::NEUTRALIZE) has_neut = true;
        if (ra.deck[i].id == CardId::SUPPRESS && ra.deck[i].upgraded == 1) has_supp_upg = true;
    }
    CHECK(!has_neut && has_supp_upg, "ArchaicTooth transforms NEUTRALIZE+ into SUPPRESS+");

    // Neow's Talisman & Nutritious Soup on Silent Strikes/Defends
    RunState rn{};
    run_reset(rn, 4004ULL, 0, 0.0f, CHAR_SILENT);
    run_obtain_relic(rn, kCatIdx_NEOWS_TALISMAN);
    int upg_s = 0, upg_d = 0;
    for (int i = 0; i < rn.deck_count; ++i) {
        if (rn.deck[i].id == CardId::STRIKE_SILENT && rn.deck[i].upgraded) upg_s++;
        if (rn.deck[i].id == CardId::DEFEND_SILENT && rn.deck[i].upgraded) upg_d++;
    }
    CHECK(upg_s == 1 && upg_d == 1, "NeowsTalisman upgrades 1 Silent Strike & 1 Silent Defend");
    run_obtain_relic(rn, kCatIdx_NUTRITIOUS_SOUP);
    int emb_s = 0;
    for (int i = 0; i < rn.deck_count; ++i) {
        if (rn.deck[i].id == CardId::STRIKE_SILENT &&
            rn.deck[i].enchant_id == static_cast<uint8_t>(EnchantId::TEZCATARAS_EMBER)) emb_s++;
    }
    CHECK(emb_s == 5, "NutritiousSoup enchants all 5 Silent Strikes with TezcatarasEmber");

    return true;
}

static bool test_2_poison_accelerant_snecko_outbreak_mirage() {
    // Test DeadlyPoison + SneckoSkull + Accelerant + Mirage + Outbreak + Poison bypassing Block
    CombatState s{};
    setup_silent_combat(
        s,
        {
            mk_card(CardId::DEADLY_POISON, false), // 5 + 1 (Snecko) = 6 Poison
            mk_card(CardId::ACCELERANT, false),    // +1 extra trigger
            mk_card(CardId::MIRAGE, false),        // Block = total enemy Poison
            mk_card(CardId::OUTBREAK, false),      // +9(+1 Snecko)=10 Poison & trigger!
            mk_card(CardId::BUBBLE_BUBBLE, false), // +9(+1 Snecko)=10 Poison iff already poisoned
        },
        {},
        2, 100, SRF_SNECKO_SKULL, 10);

    s.enemies[0].block = 30;
    CHECK(play_card(s, 0, 0), "play DeadlyPoison on enemy 0");
    CHECK(s.enemies[0].powers.get(PowerId::POISON_POWER) == 6, "DeadlyPoison + SneckoSkull = 6 Poison");
    CHECK(s.enemies[1].powers.get(PowerId::POISON_POWER) == 0, "Enemy 1 still 0 Poison");

    // Hand now: [0]=ACCELERANT, [1]=MIRAGE, [2]=OUTBREAK, [3]=BUBBLE_BUBBLE
    // BubbleBubble on unpoisoned enemy 1 -> 0 Poison
    CHECK(play_card(s, 3, 1), "play BubbleBubble on unpoisoned enemy 1");
    CHECK(s.enemies[1].powers.get(PowerId::POISON_POWER) == 0, "BubbleBubble does nothing if enemy has no Poison");

    // Mirage -> Block = sum enemy Poison = 6
    CHECK(play_card(s, 1, 0), "play Mirage");
    CHECK(s.player.block == 6, "Mirage grants Block equal to sum enemy Poison (6)");

    // Accelerant -> 1 stack
    CHECK(play_card(s, 0, 0), "play Accelerant");
    CHECK(s.player.powers.get(PowerId::ACCELERANT_POWER) == 1, "Accelerant applied");

    // Outbreak: applies 9+1=10 Poison to both enemies (e0=16, e1=10), then triggers Poison WITH Accelerant (2 triggers each!):
    // e0: 16 + 15 = 31 HP dmg (bypassing 30 Block!), remaining Poison = 14
    // e1: 10 + 9 = 19 HP dmg, remaining Poison = 8
    CHECK(play_card(s, 0, 0), "play Outbreak");
    CHECK(s.enemies[0].hp == 100 - 31 && s.enemies[0].block == 30, "Outbreak + Accelerant bypasses Block (e0 HP=69)");
    CHECK(s.enemies[0].powers.get(PowerId::POISON_POWER) == 14, "e0 remaining Poison = 14");
    CHECK(s.enemies[1].hp == 100 - 19, "Outbreak + Accelerant e1 HP=81");
    CHECK(s.enemies[1].powers.get(PowerId::POISON_POWER) == 8, "e1 remaining Poison = 8");

    // End turn -> enemy turn start triggers Poison again (with Accelerant: e0 loses 14+13=27, e1 loses 8+7=15)
    end_player_turn(s);
    CHECK(s.enemies[0].hp == 69 - 27 && s.enemies[0].powers.get(PowerId::POISON_POWER) == 12, "EOT Poison + Accelerant on e0");
    CHECK(s.enemies[1].hp == 81 - 15 && s.enemies[1].powers.get(PowerId::POISON_POWER) == 6, "EOT Poison + Accelerant on e1");

    // Envenom + TwistedFunnel + NoxiousFumes + CorrosiveWave + PoisonPotion
    CombatState s2{};
    setup_silent_combat(
        s2,
        {
            mk_card(CardId::ENVENOM, false),
            mk_card(CardId::STRIKE_SILENT, false),
            mk_card(CardId::STRIKE_SILENT, false),
            mk_card(CardId::CORROSIVE_WAVE, false),
            mk_card(CardId::BACKFLIP, false),
        },
        {mk_card(CardId::DEFEND_SILENT), mk_card(CardId::DEFEND_SILENT), mk_card(CardId::DEFEND_SILENT)},
        1, 100, SRF_TWISTED_FUNNEL, 10);
    s2.player.potions[0] = PotionId::POISON_POTION;
    s2.player.potions_held_count = 1;
    s2.enemies[0].block = 6; // absorbs 1st Strike cleanly -> Envenom must NOT apply Poison!

    CHECK(play_card(s2, 0, 0), "play Envenom");
    CHECK(play_card(s2, 0, 0), "play 1st Strike into 6 Block");
    CHECK(s2.enemies[0].powers.get(PowerId::POISON_POWER) == 0, "Blocked hit applies 0 Envenom Poison");
    CHECK(play_card(s2, 0, 0), "play 2nd Strike into 0 Block");
    CHECK(s2.enemies[0].powers.get(PowerId::POISON_POWER) == 1, "Unblocked hit applies 1 Envenom Poison");

    // CorrosiveWave (2 Poison per draw in STS2 v0.114.0) + Backflip (draws 2) -> +4 Poison
    CHECK(play_card(s2, 0, 0), "play CorrosiveWave");
    CHECK(play_card(s2, 0, 0), "play Backflip");
    CHECK(s2.enemies[0].powers.get(PowerId::POISON_POWER) == 1 + 4, "CorrosiveWave triggers on Backflip draw (+4 Poison)");

    // PoisonPotion -> +6 Poison
    CHECK(use_potion(s2, 0, 0), "use PoisonPotion");
    CHECK(s2.enemies[0].powers.get(PowerId::POISON_POWER) == 11, "PoisonPotion adds 6 Poison");

    return true;
}

static bool test_3_shivs_accuracy_phantom_fan_helical_knifetrap() {
    CombatState s{};
    setup_silent_combat(
        s,
        {
            mk_card(CardId::ACCURACY, false),       // +4 Shiv dmg
            mk_card(CardId::PHANTOM_BLADES, false), // +9 first Shiv dmg + Retain on Shivs
            mk_card(CardId::FAN_OF_KNIVES, false),  // Shivs target ALL enemies!
            mk_card(CardId::BLADE_DANCE, false),    // Exhaust; adds 3 Shivs
            mk_card(CardId::KNIFE_TRAP, false),     // Replays all exhausted Shivs!
        },
        {},
        2, 100, SRF_HELICAL_DART, 10);

    CHECK(play_card(s, 0, 0), "play Accuracy");
    CHECK(play_card(s, 0, 0), "play PhantomBlades");
    CHECK(play_card(s, 0, 0), "play FanOfKnives (adds 4 Shivs!)");
    CHECK(play_card(s, 0, 0), "play BladeDance (adds 3 Shivs!)");
    CHECK(s.player.exhaust.count == 1 && s.player.exhaust.cards[0].id == CardId::BLADE_DANCE, "BladeDance exhausts in STS2");
    CHECK(s.player.hand.count == 8, "Hand has KnifeTrap + 4 (FanOfKnives) + 3 (BladeDance) = 8 cards");

    // Verify FanOfKnives flipped Shiv target to TT_ALL_ENEMY
    const CardInstance& shiv0 = s.player.hand.cards[1];
    CHECK(shiv0.id == CardId::SHIV, "card 1 is SHIV");
    CHECK(get_combat_card_target(s, shiv0, get_card_meta(shiv0.id)) == TT_ALL_ENEMY, "FanOfKnives flips SHIV to TT_ALL_ENEMY");

    // 1st Shiv: 4 (base) + 4 (Accuracy) + 8 (PhantomBlades first Shiv in STS2 v0.114.0) = 16 AoE to BOTH enemies!
    // HelicalDart grants +1 temp Dex!
    CHECK(play_card(s, 1, 0), "play 1st Shiv");
    CHECK(s.enemies[0].hp == 100 - 16 && s.enemies[1].hp == 100 - 16, "1st Shiv hits ALL enemies for 16");
    CHECK(s.player.shivs_played_turn == 1, "shivs_played_turn == 1");
    CHECK(s.player.powers.get(PowerId::DEXTERITY_POWER) == 1, "HelicalDart granted +1 Dex");

    // 2nd Shiv: 4 + 4 = 8 AoE (NO PhantomBlades bonus on 2nd Shiv!)
    CHECK(play_card(s, 1, 0), "play 2nd Shiv");
    CHECK(s.enemies[0].hp == 84 - 8 && s.enemies[1].hp == 84 - 8, "2nd Shiv hits ALL enemies for 8 (no PhantomBlades)");
    CHECK(s.player.powers.get(PowerId::DEXTERITY_POWER) == 2, "HelicalDart granted +2 Dex total");

    // KnifeTrap replays the 2 exhausted Shivs (each 8 AoE -> 16 AoE to both!)
    CHECK(play_card(s, 0, 0), "play KnifeTrap");
    CHECK(s.enemies[0].hp == 76 - 16 && s.enemies[1].hp == 76 - 16, "KnifeTrap replayed 2 exhausted Shivs");

    // 5 Shivs still remain in hand -> End Turn -> PhantomBlades RETAINS Shivs, and HelicalDart temp Dex reverts to 0!
    CHECK(s.player.hand.count == 5 && s.player.hand.cards[0].id == CardId::SHIV, "5 Shivs remain in hand");
    end_player_turn(s);
    CHECK(s.player.powers.get(PowerId::DEXTERITY_POWER) == 0, "HelicalDart temp Dex reverted at EOT");
    bool retained_shiv = false;
    for (int i = 0; i < s.player.hand.count; ++i) {
        if (s.player.hand.cards[i].id == CardId::SHIV) retained_shiv = true;
    }
    CHECK(retained_shiv, "PhantomBlades retained Shiv across EOT");

    // Test NinjaScroll T1 (3 Shivs) & TwistedFunnel T1 (4 Poison) & CunningPotion (3 Shiv+)
    RunState r{};
    run_reset(r, 777ULL, 0, 0.0f, CHAR_SILENT);
    run_obtain_relic(r, kCatIdx_NINJA_SCROLL);
    run_obtain_relic(r, kCatIdx_TWISTED_FUNNEL);
    r.potions[0] = PotionId::CUNNING_POTION;
    run_recount_potions(r);
    start_run_combat(r, 0, 0);
    int shivs_t1 = 0;
    for (int i = 0; i < r.combat.player.hand.count; ++i) {
        if (r.combat.player.hand.cards[i].id == CardId::SHIV) shivs_t1++;
    }
    CHECK(shivs_t1 == 3, "NinjaScroll adds 3 Shivs on Turn 1");
    CHECK(r.combat.enemies[0].powers.get(PowerId::POISON_POWER) == 4, "TwistedFunnel applies 4 Poison on Turn 1");

    // Clear 3 cards from hand then drink CunningPotion -> 3 Shiv+
    r.combat.player.hand.count = 2;
    CHECK(use_potion(r.combat, 0, 0), "use CunningPotion");
    int shiv_upg = 0;
    for (int i = 0; i < r.combat.player.hand.count; ++i) {
        if (r.combat.player.hand.cards[i].id == CardId::SHIV && (r.combat.player.hand.cards[i].flags & CF_UPGRADED)) shiv_upg++;
    }
    CHECK(shiv_upg == 3, "CunningPotion adds 3 upgraded Shivs");

    // UpMySleeve reduces its own cost by 1 each time played
    CombatState su{};
    setup_silent_combat(su, {mk_card(CardId::UP_MY_SLEEVE, false)}, {}, 1, 100, 0, 10);
    CHECK(get_card_cost_in_combat(su, su.player.hand.cards[0]) == 2, "UpMySleeve starts at 2 cost");
    CHECK(play_card(su, 0, 0), "play UpMySleeve");
    CHECK(su.player.discard.count == 1 && su.player.discard.cards[0].id == CardId::UP_MY_SLEEVE, "UpMySleeve in discard");
    CHECK(get_card_cost_in_combat(su, su.player.discard.cards[0]) == 1, "UpMySleeve cost reduced to 1 after play");

    return true;
}

static bool test_4_discard_sly_bandages_tingsha_handtrick_masterplanner() {
    // Survivor discarding Tactician (Sly +1E) + ToughBandages (+3 Block) + Tingsha (3 dmg)
    CombatState s{};
    setup_silent_combat(
        s,
        {
            mk_card(CardId::SURVIVOR, false),  // 1E: 8 Block, discard 1
            mk_card(CardId::TACTICIAN, false), // 3E normally; Sly -> free +1E when discarded!
            mk_card(CardId::REFLEX, false),    // 3E normally; Sly -> free draw 2 when discarded!
            mk_card(CardId::HAND_TRICK, false),// 1E: 7 Block, give 1 non-Sly Skill in hand Sly this turn!
            mk_card(CardId::DEFEND_SILENT, false),
            mk_card(CardId::BACKFLIP, false),
        },
        {mk_card(CardId::DEFEND_SILENT), mk_card(CardId::DEFEND_SILENT), mk_card(CardId::DEFEND_SILENT)},
        1, 100, SRF_TOUGH_BANDAGES | SRF_TINGSHA, 5);

    // 1. Verify Tactician IS playable normally in STS2!
    CHECK(can_play_card_untargeted(s, 1), "Sly card Tactician is playable normally in STS2");

    // 2. Play Survivor (costs 1 -> 4E, +8 Block), opens CHOICE_DISCARD_HAND
    CHECK(play_card(s, 0, 0), "play Survivor");
    CHECK(s.choice.mode == CHOICE_DISCARD_HAND, "Survivor opens CHOICE_DISCARD_HAND");
    CHECK(s.player.energy == 4 && s.player.block == 8, "Survivor 1E & 8 Block");

    // Choose Tactician (now at hand idx 0!)
    CHECK(step_choice_action(s, 0), "discard Tactician via Survivor");
    CHECK(s.choice.mode == CHOICE_NONE, "discard choice completed");
    CHECK(s.player.block == 8 + 3, "ToughBandages granted +3 Block on discard");
    CHECK(s.enemies[0].hp == 100 - 3, "Tingsha dealt 3 dmg on discard");
    CHECK(s.player.energy == 4 + 1, "Sly Tactician auto-played free for +1E (5E)");
    CHECK(s.player.sly_triggered_turn == 1, "sly_triggered_turn == 1");

    // 3. Play HandTrick (now at hand idx 1 -> costs 1 -> 4E, +7 Block), choose between 2 non-Sly Skills (Defend / Backflip)
    CHECK(play_card(s, 1, 0), "play HandTrick");
    CHECK(s.choice.mode == CHOICE_HAND_TRICK_SLY, "HandTrick opens CHOICE_HAND_TRICK_SLY when >=2 non-Sly Skills");
    // Hand now has: [0]=REFLEX (already Sly), [1]=DEFEND_SILENT, [2]=BACKFLIP -> candidates are {1, 2}
    int def_idx = -1;
    for (int i = 0; i < s.player.hand.count; ++i) {
        if (s.player.hand.cards[i].id == CardId::DEFEND_SILENT) def_idx = i;
    }
    CHECK(def_idx >= 0, "Defend still in hand");
    CHECK(step_choice_action(s, def_idx), "apply HandTrick Sly to Defend");
    CHECK((s.player.hand.cards[def_idx].enchant_flags & CEF_SLY_TURN) != 0, "Defend has CEF_SLY_TURN");

    // 4. End turn: EOT hand flush MUST NOT trigger Sly, ToughBandages, or Tingsha, AND MUST clear CEF_SLY_TURN!
    int16_t ehp_before_eot = s.enemies[0].hp;
    end_player_turn(s);
    CHECK(s.enemies[0].hp == ehp_before_eot, "EOT flush did NOT trigger Tingsha or Sly Strike");
    bool found_stale_sly_turn = false;
    auto check_no_sly_turn = [&](const auto& pile) {
        for (int i = 0; i < pile.count; ++i) {
            if (pile.cards[i].enchant_flags & CEF_SLY_TURN) found_stale_sly_turn = true;
        }
    };
    check_no_sly_turn(s.player.hand);
    check_no_sly_turn(s.player.draw);
    check_no_sly_turn(s.player.discard);
    CHECK(!found_stale_sly_turn, "CEF_SLY_TURN cleared across all piles at EOT");

    // 5. CalculatedGamble triggers ToughBandages + Tingsha + Sly (Reflex draws 2) AND Exhausts; upgrade has Retain!
    CombatState sg{};
    setup_silent_combat(
        sg,
        {
            mk_card(CardId::CALCULATED_GAMBLE, true), // 0E Retain Exhaust
            mk_card(CardId::UNTOUCHABLE, false),      // Sly: +9 Block
            mk_card(CardId::STRIKE_SILENT, false),
        },
        {mk_card(CardId::DEFEND_SILENT), mk_card(CardId::DEFEND_SILENT)},
        1, 100, SRF_TOUGH_BANDAGES | SRF_TINGSHA, 3);
    CHECK((get_card_meta(CardId::CALCULATED_GAMBLE).meta_flags & CMF_EXHAUST) != 0, "CalculatedGamble has Exhaust");
    CHECK(play_card(sg, 0, 0), "play CalculatedGamble+");
    CHECK(sg.player.exhaust.count == 1 && sg.player.exhaust.cards[0].id == CardId::CALCULATED_GAMBLE, "CalculatedGamble+ exhausts");
    CHECK(sg.player.block == 2 * 3 + 6, "CalculatedGamble triggered ToughBandages (6) + Sly Untouchable (6) = 12 Block");
    CHECK(sg.enemies[0].hp == 100 - 2 * 3, "CalculatedGamble triggered Tingsha twice (6 dmg)");

    return true;
}

static bool test_5_special_cards_grandfinale_murder_finisher_expose_nightmare_hunt() {
    // 1. GrandFinale: unplayable when draw > 0, playable when draw == 0
    CombatState sgf{};
    setup_silent_combat(sgf, {mk_card(CardId::GRAND_FINALE, false)}, {mk_card(CardId::DEFEND_SILENT)}, 2, 100, 0, 3);
    CHECK(!can_play_card_untargeted(sgf, 0), "GrandFinale unplayable when draw.count > 0");
    draw_cards(sgf, 1);
    CHECK(sgf.player.draw.count == 0, "draw pile now empty");
    CHECK(can_play_card_untargeted(sgf, 0), "GrandFinale playable when draw.count == 0");
    CHECK(play_card(sgf, 0, 0), "play GrandFinale");
    CHECK(sgf.enemies[0].hp == 40 && sgf.enemies[1].hp == 40, "GrandFinale deals 60 AoE to both enemies (STS2 v0.114.0)");

    // 2. Murder (1 + cards_drawn_combat), Finisher (prev attacks), PreciseCut, Pinpoint, Pounce (FreeSkill)
    CombatState sm{};
    setup_silent_combat(
        sm,
        {
            mk_card(CardId::SLICE, false),       // 0E, 6 dmg (atk #1)
            mk_card(CardId::FINISHER, false),    // 1E, 6 dmg x 1 prev atk
            mk_card(CardId::MURDER, false),      // 3E, 1 + cards_drawn_combat
            mk_card(CardId::POUNCE, false),      // 2E, 12 dmg + FreeSkillPower(1)
            mk_card(CardId::LEG_SWEEP, false),   // 2E -> 0E via FreeSkillPower!
            mk_card(CardId::PINPOINT, false),    // 3E -> reduced by skills_played_turn!
        },
        {}, 1, 200, 0, 10);
    sm.player.cards_drawn_combat = 14;
    CHECK(play_card(sm, 0, 0), "play Slice");
    CHECK(sm.enemies[0].hp == 200 - 6, "Slice dealt 6");
    CHECK(play_card(sm, 0, 0), "play Finisher after 1 attack");
    CHECK(sm.enemies[0].hp == 194 - 6, "Finisher hit 1x for 6 (attacks_played_turn-1)");
    CHECK(play_card(sm, 0, 0), "play Murder");
    CHECK(sm.enemies[0].hp == 188 - 15, "Murder dealt 1 + 14 = 15");
    CHECK(play_card(sm, 0, 0), "play Pounce");
    CHECK(sm.player.powers.get(PowerId::FREE_SKILL_POWER) == 1, "Pounce granted FreeSkillPower");
    CHECK(get_card_cost_in_combat(sm, sm.player.hand.cards[0]) == 0, "LegSweep costs 0 with FreeSkillPower");
    CHECK(play_card(sm, 0, 0), "play free LegSweep");
    CHECK(sm.player.powers.get(PowerId::FREE_SKILL_POWER) == 0, "FreeSkillPower consumed");
    CHECK(get_card_cost_in_combat(sm, sm.player.hand.cards[0]) == 2, "Pinpoint cost reduced 3 -> 2 after 1 Skill");

    // 3. Expose strips Block AND Artifact and applies Vulnerable!
    CombatState se{};
    setup_silent_combat(se, {mk_card(CardId::EXPOSE, false)}, {}, 1, 100, 0, 3);
    se.enemies[0].block = 25;
    se.enemies[0].powers.add(PowerId::ARTIFACT_POWER, 2);
    CHECK(play_card(se, 0, 0), "play Expose");
    CHECK(se.enemies[0].block == 0, "Expose stripped enemy Block");
    CHECK(se.enemies[0].powers.get(PowerId::ARTIFACT_POWER) == 0, "Expose stripped enemy Artifact");
    CHECK(se.enemies[0].powers.get(PowerId::VULNERABLE_POWER) == 2, "Expose applied Vulnerable after stripping Artifact");

    // 4. EchoingSlash repeats per kill!
    CombatState ses{};
    setup_silent_combat(ses, {mk_card(CardId::ECHOING_SLASH, false)}, {}, 3, 25, 0, 3);
    ses.enemies[0].hp = 10; // dies on 1st hit (10 AoE) -> triggers 2nd hit (10 AoE)
    ses.enemies[1].hp = 18; // dies on 2nd hit -> triggers 3rd hit (10 AoE)!
    ses.enemies[2].hp = 35; // survives 3 hits -> 35 - 30 = 5 HP!
    CHECK(play_card(ses, 0, 0), "play EchoingSlash");
    CHECK(!ses.enemies[0].alive && !ses.enemies[1].alive && ses.enemies[2].hp == 5, "EchoingSlash chained 3 hits total");

    // 5. Nightmare copies chosen card x3 on next turn, WellLaidPlans retains hand, Burst doubles Skill, Shadowmeld doubles Block
    CombatState sn{};
    setup_silent_combat(
        sn,
        {
            mk_card(CardId::NIGHTMARE, false),
            mk_card(CardId::SLICE, true, static_cast<uint8_t>(EnchantId::SHARP), 2),
            mk_card(CardId::WELL_LAID_PLANS, false),
            mk_card(CardId::SHADOWMELD, false),
            mk_card(CardId::BURST, false),
            mk_card(CardId::DEFEND_SILENT, false),
        },
        {}, 1, 100, 0, 10);
    CHECK(play_card(sn, 0, 0), "play Nightmare");
    CHECK(sn.choice.mode == CHOICE_NIGHTMARE_HAND, "Nightmare opens CHOICE_NIGHTMARE_HAND");
    CHECK(step_choice_action(sn, 0), "choose Slice+ Sharp2 for Nightmare");
    CHECK(sn.player.nightmare_count == 1 && sn.player.nightmare_slots[0].copies == 3 && sn.player.nightmare_slots[0].card.id == CardId::SLICE, "Nightmare stored Slice+");
    CHECK(play_card(sn, 1, 0), "play WellLaidPlans");
    CHECK(play_card(sn, 1, 0), "play Shadowmeld");
    CHECK(play_card(sn, 1, 0), "play Burst");
    // Defend (5 Block) * 2 (Shadowmeld) = 10, played TWICE (Burst) = 20 Block!
    CHECK(play_card(sn, 1, 0), "play Defend with Shadowmeld + Burst");
    CHECK(sn.player.block == 20, "Shadowmeld + Burst Defend = 20 Block");
    end_player_turn(sn);
    // WellLaidPlans retained original Slice+, Nightmare added 3 copies -> 4 Slice+ Sharp2 in hand!
    int slice_cnt = 0;
    for (int i = 0; i < sn.player.hand.count; ++i) {
        const auto& c = sn.player.hand.cards[i];
        if (c.id == CardId::SLICE && (c.flags & CF_UPGRADED) && c.enchant_id == static_cast<uint8_t>(EnchantId::SHARP)) slice_cnt++;
    }
    CHECK(slice_cnt == 4, "WellLaidPlans kept 1 + Nightmare added 3 upgraded enchanted Slices = 4");

    // 6. PaperKrane (0.60x Weak enemy dmg), Tracking (1.5x vs Weak enemy), PiercingWail (temp -Str restored), GhostInAJar (Intangible)
    CombatState spk{};
    setup_silent_combat(
        spk,
        {
            mk_card(CardId::TRACKING, false),
            mk_card(CardId::NEUTRALIZE, false),
            mk_card(CardId::STRIKE_SILENT, false),
            mk_card(CardId::PIERCING_WAIL, false),
        },
        {}, 1, 100, SRF_PAPER_KRANE, 10);
    spk.enemies[0].intent_dmg = 20;
    spk.enemies[0].intent_hits = 1;
    CHECK(play_card(spk, 0, 0), "play Tracking");
    CHECK(play_card(spk, 0, 0), "play Neutralize (3 dmg + 1 Weak)");
    // Enemy now Weak -> Strike (6) * 1.5 (Tracking) = 9 dmg!
    CHECK(play_card(spk, 0, 0), "play Strike vs Weak enemy with Tracking");
    CHECK(spk.enemies[0].hp == 100 - 3 - 9, "Tracking boosted Strike 6 -> 9 vs Weak enemy");
    // PaperKrane check: 20 * 0.60 = 12 (instead of 20 * 0.75 = 15)
    int32_t inc_krane = calc_attack_damage(20, spk.enemies[0].powers, spk.player.powers, false, true, 0, false, false, false, false, true);
    int32_t inc_no_krane = calc_attack_damage(20, spk.enemies[0].powers, spk.player.powers, false, true, 0, false, false, false, false, false);
    CHECK(inc_krane == 12 && inc_no_krane == 15, "PaperKrane reduces Weak enemy dmg 20->12 (vs 15 without)");
    // PiercingWail (-6 Str this turn, restored after enemy turn)
    CHECK(play_card(spk, 0, 0), "play PiercingWail");
    CHECK(spk.enemies[0].powers.get(PowerId::STRENGTH_POWER) == -6, "PiercingWail reduced enemy Str by 6");
    end_player_turn(spk);
    CHECK(spk.enemies[0].powers.get(PowerId::STRENGTH_POWER) == 0, "PiercingWail Str restored after enemy turn");

    // GhostInAJar clamps incoming dmg to 1 during enemy turn (using real solo Nibbit opening 12-dmg Butt attack!)
    CombatState sg{};
    setup_silent_combat(sg, {}, {}, 0, 100, 0, 3);
    sg.use_extracted_enc = 1;
    spawn_exact_enemy(sg, MonsterId::NIBBIT, 0, -1, 100, false, false, false);
    sg.enemies[0].flags |= EF_IS_ALONE;
    sync_exact_enemy_intent(sg.enemies[0], 0);
    CHECK(sg.enemies[0].intent_dmg >= 10 && sg.enemies[0].intent_hits == 1, "Solo Nibbit intends >=10 single-hit attack");
    sg.player.potions[0] = PotionId::GHOST_IN_A_JAR;
    sg.player.potions_held_count = 1;
    CHECK(use_potion(sg, 0, 0), "use GhostInAJar");
    CHECK(sg.player.powers.get(PowerId::INTANGIBLE_POWER) == 1, "GhostInAJar granted 1 Intangible");
    end_player_turn(sg);
    CHECK(sg.player.hp == 69, "Intangible clamped Nibbit attack dmg to 1 HP");
    CHECK(sg.player.powers.get(PowerId::INTANGIBLE_POWER) == 0, "Intangible ticked down to 0 after enemy turn");

    // 7. TheHunt Fatal grants extra card reward in settle_finished_combat!
    RunState rh{};
    run_reset(rh, 555ULL, 0, 0.0f, CHAR_SILENT);
    rh.current_room_type = MPT_MONSTER;
    start_run_combat(rh, 0, 0);
    rh.combat.num_enemies = 1;
    rh.combat.enemies[0].hp = 5;
    rh.combat.enemies[0].block = 0;
    rh.combat.player.hand.count = 0;
    rh.combat.player.hand.push_back(mk_card(CardId::THE_HUNT, false));
    rh.combat.player.energy = 3;
    run_step(rh, 1); // play hand[0] targeting enemy 0
    CHECK(rh.phase == PHASE_CARD_REWARD, "Entered card reward after TheHunt kill");
    CHECK(rh.pending_card_rewards == 1, "TheHunt queued 1 extra card reward (total 2: 1 active + 1 pending)");

    return true;
}

static bool test_6_pool_isolation_obs_and_lethal() {
    // Ironclad-only items that MUST NEVER appear in Silent runs
    auto is_ic_only_relic = [](RelicId rid) {
        return is_ironclad_class_relic(rid) || rid == RelicId::BLACK_BLOOD;
    };
    auto is_ic_only_potion = [](PotionId pid) {
        return pid == PotionId::BLOOD_POTION || pid == PotionId::ASHWATER || pid == PotionId::SOLDIERS_STEW;
    };
    auto is_silent_only_potion = [](PotionId pid) {
        return pid == PotionId::POISON_POTION || pid == PotionId::CUNNING_POTION || pid == PotionId::GHOST_IN_A_JAR;
    };

    // 1. Run 80 full Silent rollouts + check obs finiteness, globals[79]==1.0f, and pool isolation
    float globals[OBS_GLOBAL_F];
    float relic_bits[OBS_RELIC_BITS];
    int32_t act_types[OBS_MAX_ACTIVE], act_eids[OBS_MAX_ACTIVE];
    float act_feats[OBS_MAX_ACTIVE * OBS_TOKEN_F];
    int32_t deck_eids[OBS_MAX_DECK_BAG], relic_eids[OBS_MAX_RELIC_BAG];
    uint8_t deck_counts[OBS_MAX_DECK_BAG * 3], deck_meta[OBS_MAX_DECK_BAG * 2];
    int16_t p_pwr_ids[OBS_MAX_POWERS], p_pwr_amts[OBS_MAX_POWERS];
    uint8_t e_pwr_tok[OBS_MAX_ENEMIES];
    int16_t e_pwr_ids[OBS_MAX_ENEMIES * OBS_MAX_POWERS], e_pwr_amts[OBS_MAX_ENEMIES * OBS_MAX_POWERS];
    uint8_t cand_mask[OBS_MAX_CANDS], is_macro = 0;
    int16_t cand_src[OBS_MAX_CANDS], cand_dst[OBS_MAX_CANDS], cand_sem[OBS_MAX_CANDS];
    float cand_feats[OBS_MAX_CANDS * OBS_CAND_F];
    int32_t cand_env_acts[OBS_MAX_CANDS];
    float priv_g[PRIV_GLOBAL_F], priv_tf[PRIV_MAX_TOKENS * PRIV_TOK_F];
    int32_t priv_tt[PRIV_MAX_TOKENS], priv_te[PRIV_MAX_TOKENS];

    int silent_combats_entered = 0;
    int silent_relics_seen = 0;
    int silent_potions_seen = 0;

    for (uint64_t seed = 1; seed <= 80; ++seed) {
        RunState r{};
        run_reset(r, seed * 7919ULL + 13ULL, 10, 0.25f, CHAR_SILENT);
        Rng prng;
        prng.seed(seed * 104729ULL);
        for (int step = 0; step < 300 && !r.done; ++step) {
            if (r.phase == PHASE_COMBAT) silent_combats_entered++;
            // Check pool isolation on relics, potions, card offers, shop
            for (int i = 0; i < r.num_relics; ++i) {
                CHECK(!is_ic_only_relic(r.relic_ids[i]), "Silent run obtained Ironclad-only relic!");
                if (is_silent_class_relic(r.relic_ids[i])) silent_relics_seen++;
            }
            for (int i = 0; i < r.potion_slots && i < MAX_POTIONS; ++i) {
                CHECK(!is_ic_only_potion(r.potions[i]), "Silent run obtained Ironclad-only potion!");
                if (is_silent_only_potion(r.potions[i])) silent_potions_seen++;
            }
            if (r.phase == PHASE_CARD_REWARD && !r.card_reward_is_colorless) {
                for (int i = 0; i < r.num_card_offers; ++i) {
                    CardId cid = r.card_offers[i].id;
                    CHECK(!is_ironclad_supported_card(cid) || is_silent_supported_card(cid) || cid == CardId::NONE,
                          "Silent card reward leaked Ironclad-only card!");
                }
            }
            if (r.phase == PHASE_POTION_REWARD) {
                CHECK(!is_ic_only_potion(r.offered_potion), "Silent potion reward leaked Ironclad potion!");
                if (is_silent_only_potion(r.offered_potion)) silent_potions_seen++;
            }

            encode_obs(
                r, globals, relic_bits, act_types, act_eids, act_feats,
                deck_eids, deck_counts, deck_meta, relic_eids,
                p_pwr_ids, p_pwr_amts, e_pwr_tok, e_pwr_ids, e_pwr_amts,
                cand_mask, cand_src, cand_dst, cand_sem, cand_feats, cand_env_acts, &is_macro,
                priv_g, priv_tt, priv_te, priv_tf);

            CHECK(globals[79] == 1.0f, "Silent obs sets globals[79] == 1.0f");
            for (int k = 0; k < OBS_GLOBAL_F; ++k) CHECK(std::isfinite(globals[k]), "globals finite");
            for (int k = 0; k < OBS_MAX_CANDS * OBS_CAND_F; ++k) CHECK(std::isfinite(cand_feats[k]), "cand_feats finite");

            int legal[OBS_MAX_CANDS], nl = 0;
            for (int c = 0; c < OBS_MAX_CANDS; ++c) if (cand_mask[c]) legal[nl++] = c;
            CHECK(nl > 0, "At least 1 legal candidate always exists");
            int pick = legal[prng.next_int(nl)];
            run_step_ext(r, cand_env_acts[pick]);
        }
    }
    CHECK(silent_combats_entered > 200, "Silent rollouts entered many combats");
    CHECK(silent_relics_seen > 0, "Silent rollouts observed Silent relics");

    // 2. Verify Ironclad rollouts NEVER leak Silent-only cards, relics, or potions
    for (uint64_t seed = 1; seed <= 40; ++seed) {
        RunState r{};
        run_reset(r, seed * 6151ULL + 7ULL, 10, 0.25f, CHAR_IRONCLAD);
        Rng prng;
        prng.seed(seed * 99991ULL);
        for (int step = 0; step < 200 && !r.done; ++step) {
            for (int i = 0; i < r.num_relics; ++i) {
                CHECK(!is_silent_class_relic(r.relic_ids[i]), "Ironclad run leaked Silent relic!");
            }
            for (int i = 0; i < r.potion_slots && i < MAX_POTIONS; ++i) {
                CHECK(!is_silent_only_potion(r.potions[i]), "Ironclad run leaked Silent potion!");
            }
            if (r.phase == PHASE_POTION_REWARD) {
                CHECK(!is_silent_only_potion(r.offered_potion), "Ironclad potion reward leaked Silent potion!");
            }
            encode_obs(
                r, globals, relic_bits, act_types, act_eids, act_feats,
                deck_eids, deck_counts, deck_meta, relic_eids,
                p_pwr_ids, p_pwr_amts, e_pwr_tok, e_pwr_ids, e_pwr_amts,
                cand_mask, cand_src, cand_dst, cand_sem, cand_feats, cand_env_acts, &is_macro,
                nullptr, nullptr, nullptr, nullptr);
            int legal[OBS_MAX_CANDS], nl = 0;
            for (int c = 0; c < OBS_MAX_CANDS; ++c) if (cand_mask[c]) legal[nl++] = c;
            CHECK(nl > 0, "Ironclad legal candidate exists");
            run_step_ext(r, cand_env_acts[legal[prng.next_int(nl)]]);
        }
    }

    // 3. Silent Lethal Solver test: Accuracy + BladeDance (3 Shivs) kills 24-HP enemy in 1 turn!
    // (Without playing Accuracy first, 3 Shivs = 12 dmg < 24; with Accuracy first, 3 * 8 = 24 exact lethal!)
    RunState rl{};
    run_reset(rl, 999ULL, 0, 0.0f, CHAR_SILENT);
    rl.phase = PHASE_COMBAT;
    setup_silent_combat(
        rl.combat,
        {
            mk_card(CardId::BLADE_DANCE, false), // 1E -> 3 Shivs
            mk_card(CardId::ACCURACY, false),    // 1E -> +4 Shiv dmg
        },
        {mk_card(CardId::STRIKE_SILENT)},
        1, 24, 0, 2);
    int32_t lethal_act = search::solve_deterministic_lethal_1turn(rl, 384, 10);
    CHECK(lethal_act >= 1, "Lethal solver found Silent Accuracy + BladeDance + 3xShiv lethal!");
    // Apply lethal sequence step by step and verify win!
    int steps = 0;
    while (!rl.combat.done && steps < 10) {
        int32_t act = search::solve_deterministic_lethal_1turn(rl, 384, 10);
        CHECK(act >= 1, "Lethal sequence continues cleanly");
        CHECK(step_action(rl.combat, act), "Lethal action executes");
        steps++;
    }
    CHECK(rl.combat.done && rl.combat.won, "Silent lethal sequence killed 24-HP enemy!");

    // 4. Silent Lethal Solver with FanOfKnives + Shiv hitting 2 enemies (AoE target flip!)
    RunState rlf{};
    run_reset(rlf, 1000ULL, 0, 0.0f, CHAR_SILENT);
    rlf.phase = PHASE_COMBAT;
    setup_silent_combat(
        rlf.combat,
        {
            mk_card(CardId::FAN_OF_KNIVES, false), // 2E
            mk_card(CardId::SHIV, false),          // 0E -> 4 AoE!
        },
        {}, 2, 4, 0, 2);
    int32_t fk_act = search::solve_deterministic_lethal_1turn(rlf, 384, 8);
    CHECK(fk_act == 1, "Lethal solver plays FanOfKnives first (hand idx 0 -> act 1)");
    CHECK(step_action(rlf.combat, fk_act), "play FanOfKnives");
    int32_t shiv_act = search::solve_deterministic_lethal_1turn(rlf, 384, 8);
    CHECK(shiv_act == 1, "Lethal solver plays AoE Shiv (hand idx 0, untargeted -> act 1)");
    CHECK(step_action(rlf.combat, shiv_act), "play AoE Shiv");
    CHECK(rlf.combat.done && rlf.combat.won, "FanOfKnives + AoE Shiv killed both 4-HP enemies!");

    return true;
}

static bool test_7_regression_fixes_and_obs() {
    // 1. Regression: ALL 6 Silent Weak/Vuln cards MUST tick down after 1 enemy turn (skip_next_tick = false!)
    {
        CombatState s{};
        setup_silent_combat(
            s,
            {
                mk_card(CardId::NEUTRALIZE, false),   // 1 Weak
                mk_card(CardId::ASSASSINATE, false),  // 1 Vuln
            },
            {}, 1, 100, 0, 5);
        CHECK(play_card(s, 0, 0), "play Neutralize (1 Weak)");
        CHECK(play_card(s, 0, 0), "play Assassinate (1 Vuln)");
        CHECK(s.enemies[0].powers.get(PowerId::WEAK_POWER) == 1, "Enemy has 1 Weak before EOT");
        CHECK(s.enemies[0].powers.get(PowerId::VULNERABLE_POWER) == 1, "Enemy has 1 Vuln before EOT");
        end_player_turn(s);
        CHECK(s.enemies[0].powers.get(PowerId::WEAK_POWER) == 0, "Neutralize 1 Weak MUST expire after 1 enemy turn");
        CHECK(s.enemies[0].powers.get(PowerId::VULNERABLE_POWER) == 0, "Assassinate 1 Vuln MUST expire after 1 enemy turn");
    }
    {
        CombatState s{};
        setup_silent_combat(
            s,
            {
                mk_card(CardId::SUCKER_PUNCH, false), // 1 Weak
                mk_card(CardId::EXPOSE, false),       // 2 Vuln
                mk_card(CardId::HAZE, false),         // 1 Weak AoE
                mk_card(CardId::LEG_SWEEP, false),    // 2 Weak
                mk_card(CardId::MALAISE, false),      // X Weak (X=1)
            },
            {}, 2, 100, 0, 6);
        CHECK(play_card(s, 0, 0), "play SuckerPunch on e0 (1 Weak)");
        CHECK(play_card(s, 0, 0), "play Expose on e0 (2 Vuln)");
        CHECK(play_card(s, 0, 0), "play Haze (+1 Weak both -> e0=2, e1=1)");
        CHECK(play_card(s, 0, 1), "play LegSweep on e1 (+2 Weak -> e1=3)");
        s.player.energy = 1;
        CHECK(play_card(s, 0, 1), "play Malaise X=1 on e1 (+1 Weak -> e1=4)");
        CHECK(s.enemies[0].powers.get(PowerId::WEAK_POWER) == 2, "e0 Weak=2");
        CHECK(s.enemies[0].powers.get(PowerId::VULNERABLE_POWER) == 2, "e0 Vuln=2");
        CHECK(s.enemies[1].powers.get(PowerId::WEAK_POWER) == 4, "e1 Weak=4");
        end_player_turn(s);
        CHECK(s.enemies[0].powers.get(PowerId::WEAK_POWER) == 1, "e0 Weak ticked 2->1 after 1 enemy turn");
        CHECK(s.enemies[0].powers.get(PowerId::VULNERABLE_POWER) == 1, "e0 Vuln ticked 2->1 after 1 enemy turn");
        CHECK(s.enemies[1].powers.get(PowerId::WEAK_POWER) == 3, "e1 Weak ticked 4->3 after 1 enemy turn");
    }

    // 2. Regression: Shadowmeld doubles ALL Block including unpowered Block (Afterimage, ToughBandages, BlockPotion)!
    {
        CombatState s{};
        setup_silent_combat(
            s,
            {
                mk_card(CardId::AFTERIMAGE, false),
                mk_card(CardId::SHADOWMELD, false),
                mk_card(CardId::SLICE, false),
                mk_card(CardId::SURVIVOR, false),
                mk_card(CardId::STRIKE_SILENT, false),
            },
            {}, 1, 100, SRF_TOUGH_BANDAGES, 10);
        s.player.potions[0] = PotionId::BLOCK_POTION;
        s.player.potions_held_count = 1;
        CHECK(play_card(s, 0, 0), "play Afterimage");
        CHECK(s.player.block == 0, "Afterimage does not self-trigger");
        CHECK(play_card(s, 0, 0), "play Shadowmeld (Afterimage gives 1*2=2 Block!)");
        CHECK(s.player.block == 2, "Afterimage doubled by Shadowmeld (1 -> 2)");
        CHECK(play_card(s, 0, 0), "play Slice (Afterimage gives +2 -> 4)");
        CHECK(s.player.block == 4, "Afterimage gives +2 on Slice");
        // Drink BlockPotion (12 * 2 = 24 -> total 28)
        CHECK(use_potion(s, 0, 0), "drink BlockPotion with Shadowmeld");
        CHECK(s.player.block == 28, "BlockPotion doubled by Shadowmeld (12 -> 24, total 28)");
        // Survivor (8*2=16) + ToughBandages discard (3*2=6) + Afterimage (1*2=2) = +24 -> 52!
        CHECK(play_card(s, 0, 0), "play Survivor (only Strike left -> auto-discards Strike)");
        CHECK(s.player.block == 52, "Survivor(16) + ToughBandages(6) + Afterimage(2) = 24 -> total 52");
    }

    // 3. Regression: FanOfKnives AoE Shiv works through auto-play (DistilledChaos, Mayhem, BladeOfInk+Inky AoE Weak)!
    {
        CombatState s{};
        setup_silent_combat(
            s,
            {
                mk_card(CardId::FAN_OF_KNIVES, false),
                mk_card(CardId::BLADE_OF_INK, false),
            },
            {mk_card(CardId::SHIV, false)},
            2, 50, 0, 5);
        s.player.potions[0] = PotionId::DISTILLED_CHAOS;
        s.player.potions_held_count = 1;
        CHECK(play_card(s, 0, 0), "play FanOfKnives (adds 4 Shivs)");
        CHECK(use_potion(s, 0, 0), "DistilledChaos auto-plays Shiv from draw pile as AoE");
        CHECK(s.enemies[0].hp == 46 && s.enemies[1].hp == 46, "DistilledChaos Shiv under FanOfKnives hit BOTH enemies");
        // Now play BladeOfInk (hand has 4 Shivs + BladeOfInk = 5; BladeOfInk adds 2 Inky Shivs -> 6 Shivs)
        CHECK(play_card(s, 0, 0), "play BladeOfInk");
        int inky_idx = -1;
        for (int i = 0; i < s.player.hand.count; ++i) {
            if (s.player.hand.cards[i].enchant_id == static_cast<uint8_t>(EnchantId::INKY)) { inky_idx = i; break; }
        }
        CHECK(inky_idx >= 0, "BladeOfInk created Inky Shiv");
        CHECK(play_card(s, inky_idx, 0), "play Inky Shiv under FanOfKnives (AoE)");
        CHECK(s.enemies[0].powers.get(PowerId::WEAK_POWER) == 1 && s.enemies[1].powers.get(PowerId::WEAK_POWER) == 1,
              "Inky Shiv under FanOfKnives applied Weak to BOTH enemies");
    }

    // 4. Regression: EchoingSlash skips EF_REVIVING enemies (does not take Thorns from reviving enemy)
    {
        CombatState s{};
        setup_silent_combat(s, {mk_card(CardId::ECHOING_SLASH, false)}, {}, 2, 30, 0, 3);
        s.enemies[1].flags |= EF_REVIVING;
        s.enemies[1].powers.add(PowerId::THORNS_POWER, 9);
        CHECK(play_card(s, 0, 0), "play EchoingSlash with 1 reviving Thorns enemy");
        CHECK(s.player.hp == 70, "EchoingSlash did NOT trigger Thorns on EF_REVIVING enemy");
        CHECK(s.enemies[0].hp == 20 && s.enemies[1].hp == 30, "EchoingSlash hit only hittable enemy");
    }

    // 5. Regression: obs_encoder exposes dynamic Sly in CHOICE_DISCARD_HAND, Ricochet+ 5 hits, Mirage+ no exhaust,
    //    CalculatedGamble+/PhantomBlades retain, and PiercingWail/GhostInAJar 1-ply incoming damage reduction!
    {
        RunState r{};
        run_reset(r, 4242ULL, 0, 0.0f, CHAR_SILENT);
        r.phase = PHASE_COMBAT;
        setup_silent_combat(
            r.combat,
            {
                mk_card(CardId::RICOCHET, true),           // 5 hits * 3 = 15 dmg
                mk_card(CardId::MIRAGE, true),             // NO exhaust
                mk_card(CardId::CALCULATED_GAMBLE, true),  // Retain!
                mk_card(CardId::SHIV, false),              // Retain via PhantomBlades!
                mk_card(CardId::PIERCING_WAIL, false),     // -6 Str incoming reduction
            },
            {}, 1, 100, 0, 5);
        r.combat.player.powers.add(PowerId::PHANTOM_BLADES_POWER, 8);
        r.combat.enemies[0].intent_type = INTENT_ATTACK;
        r.combat.enemies[0].intent_dmg = 15;
        r.combat.enemies[0].intent_hits = 2; // 30 incoming
        r.combat.player.potions[0] = PotionId::GHOST_IN_A_JAR;
        r.combat.player.potions_held_count = 1;

        float globals[OBS_GLOBAL_F], relic_bits[OBS_RELIC_BITS], act_feats[OBS_MAX_ACTIVE * OBS_TOKEN_F], cand_feats[OBS_MAX_CANDS * OBS_CAND_F];
        int32_t act_types[OBS_MAX_ACTIVE], act_eids[OBS_MAX_ACTIVE], deck_eids[OBS_MAX_DECK_BAG], relic_eids[OBS_MAX_RELIC_BAG];
        uint8_t deck_counts[OBS_MAX_DECK_BAG * 3], deck_meta[OBS_MAX_DECK_BAG * 2], e_ptok[OBS_MAX_ENEMIES], cand_mask[OBS_MAX_CANDS], is_macro = 0;
        int16_t p_pids[OBS_MAX_POWERS], p_pamts[OBS_MAX_POWERS], e_pids[OBS_MAX_ENEMIES * OBS_MAX_POWERS], e_pamts[OBS_MAX_ENEMIES * OBS_MAX_POWERS];
        int16_t cand_src[OBS_MAX_CANDS], cand_dst[OBS_MAX_CANDS], cand_sem[OBS_MAX_CANDS];
        int32_t cand_env_acts[OBS_MAX_CANDS];
        float priv_g[PRIV_GLOBAL_F], priv_tf[PRIV_MAX_TOKENS * PRIV_TOK_F];
        int32_t priv_tt[PRIV_MAX_TOKENS], priv_te[PRIV_MAX_TOKENS];

        auto enc = [&]() {
            encode_obs(
                r, globals, relic_bits, act_types, act_eids, act_feats,
                deck_eids, deck_counts, deck_meta, relic_eids,
                p_pids, p_pamts, e_ptok, e_pids, e_pamts,
                cand_mask, cand_src, cand_dst, cand_sem, cand_feats, cand_env_acts, &is_macro,
                priv_g, priv_tt, priv_te, priv_tf);
        };
        enc();

        bool saw_rico = false, saw_mir = false, saw_cg = false, saw_shiv = false, saw_pw = false, saw_ghost = false;
        for (int t = 0; t < OBS_MAX_ACTIVE; ++t) {
            if (act_types[t] != TOK_HAND_CARD) continue;
            const float* f = act_feats + t * OBS_TOKEN_F;
            if (act_eids[t] == ent_card(CardId::RICOCHET)) {
                CHECK(std::fabs(f[4] - (15.0f / 30.0f)) < 1e-4f, "Obs: Ricochet+ reports 5x3=15 dmg");
                saw_rico = true;
            } else if (act_eids[t] == ent_card(CardId::MIRAGE)) {
                CHECK(f[13] == 0.0f, "Obs: Mirage+ reports will_exh == 0.0");
                saw_mir = true;
            } else if (act_eids[t] == ent_card(CardId::CALCULATED_GAMBLE)) {
                CHECK(f[15] == 1.0f, "Obs: CalculatedGamble+ reports Retain == 1.0");
                saw_cg = true;
            } else if (act_eids[t] == ent_card(CardId::SHIV)) {
                CHECK(f[15] == 1.0f, "Obs: Shiv with PhantomBlades reports Retain == 1.0");
                saw_shiv = true;
            }
        }
        for (int c = 0; c < OBS_MAX_CANDS; ++c) {
            if (!cand_mask[c]) continue;
            const float* cf = cand_feats + c * OBS_CAND_F;
            if (cand_env_acts[c] == 1 + 4 * 6) { // PiercingWail at hand[4]
                CHECK(cf[4] > 0.35f, "Obs: PiercingWail reports 1-ply incoming damage reduction (12/30=0.40)");
                saw_pw = true;
            } else if (cand_sem[c] == CSEM_USE_POTION_SELF) { // GhostInAJar
                CHECK(cf[4] > 0.90f, "Obs: GhostInAJar reports 1-ply incoming reduction (28/30=0.933)");
                saw_ghost = true;
            }
        }
        CHECK(saw_rico && saw_mir && saw_cg && saw_shiv && saw_pw && saw_ghost, "All Silent obs checks matched");

        // Dynamic Sly visibility in CHOICE_DISCARD_HAND: two DefendSilent, one with CEF_SLY_TURN
        setup_silent_combat(
            r.combat,
            {
                mk_card(CardId::SURVIVOR, false),
                mk_card(CardId::DEFEND_SILENT, false),
                mk_card(CardId::DEFEND_SILENT, false),
            },
            {}, 1, 100, 0, 3);
        r.combat.player.hand.cards[2].enchant_flags |= CEF_SLY_TURN;
        CHECK(play_card(r.combat, 0, 0), "play Survivor to open CHOICE_DISCARD_HAND");
        CHECK(r.combat.choice.mode == CHOICE_DISCARD_HAND, "In CHOICE_DISCARD_HAND");
        enc();
        float sly0 = -1.0f, sly1 = -1.0f;
        for (int c = 0; c < OBS_MAX_CANDS; ++c) {
            if (!cand_mask[c]) continue;
            const float* cf = cand_feats + c * OBS_CAND_F;
            if (cand_env_acts[c] == ACT_EXT_CHOICE_START + 0) sly0 = cf[4];
            if (cand_env_acts[c] == ACT_EXT_CHOICE_START + 1) sly1 = cf[4];
        }
        CHECK(sly0 == 0.0f && sly1 == 1.0f, "Obs: CHOICE_DISCARD_HAND exposes dynamic Sly in cf[4] (0 vs 1)");
    }

    return true;
}

static bool test_8_full_remaining_silent_cards() {
    // Verify previously untested ~45 Silent cards individually with exact assertions!

    // 1. Abrasive (Sly Power: +1 Dex, +4/+6 Thorns), Footwork (+2/+3 Dex), Deflect (0E 4/7 Blk), Untouchable (Sly 6/9 Blk)
    {
        CombatState s{};
        setup_silent_combat(
            s,
            {
                mk_card(CardId::SURVIVOR, false),
                mk_card(CardId::ABRASIVE, true),      // Sly -> auto-played on discard: +1 Dex, +6 Thorns
                mk_card(CardId::FOOTWORK, false),     // +2 Dex -> total +3 Dex
                mk_card(CardId::DEFLECT, true),       // 7 + 3 = 10 Block
                mk_card(CardId::UNTOUCHABLE, false),  // 6 + 3 = 9 Block
            },
            {}, 1, 100, 0, 5);
        CHECK(play_card(s, 0, 0), "play Survivor (8 Block)");
        CHECK(s.choice.mode == CHOICE_DISCARD_HAND, "Survivor opens discard choice");
        CHECK(step_choice_action(s, 0), "discard Abrasive+ (triggers Sly!)");
        CHECK(s.player.powers.get(PowerId::DEXTERITY_POWER) == 1 && s.player.powers.get(PowerId::THORNS_POWER) == 6,
              "Abrasive+ Sly granted +1 Dex, +6 Thorns");
        CHECK(play_card(s, 0, 0), "play Footwork (+2 Dex)");
        CHECK(s.player.powers.get(PowerId::DEXTERITY_POWER) == 3, "Total Dex = 3");
        int16_t b0 = s.player.block;
        CHECK(play_card(s, 0, 0), "play Deflect+");
        CHECK(s.player.block == b0 + 10, "Deflect+ gained 7+3=10 Block");
        CHECK(play_card(s, 0, 0), "play Untouchable");
        CHECK(s.player.block == b0 + 19, "Untouchable gained 6+3=9 Block");
    }

    // 2. Backstab (Innate, Exhaust, 11/15 dmg), DaggerSpray (4x2 / 6x2 AoE), DaggerThrow (9 + draw 1 + discard 1),
    //    Dash (10/13 Blk + 10/13 Dmg), Flechettes (5/7 x Skills in hand), FlickFlack (Sly 7/9 AoE), LeadingStrike (3/6 + 2 Shivs)
    {
        CombatState s{};
        setup_silent_combat(
            s,
            {
                mk_card(CardId::BACKSTAB, true),       // 0E, 15 dmg, Exhaust
                mk_card(CardId::DAGGER_SPRAY, false),  // 1E, 4x2=8 AoE
                mk_card(CardId::DASH, true),           // 2E, 13 Blk + 13 dmg
                mk_card(CardId::FLECHETTES, false),    // 1E, 5 dmg x Skills in hand
                mk_card(CardId::LEADING_STRIKE, true), // 1E, 6 dmg + 2 Shivs
                mk_card(CardId::DEFEND_SILENT, false), // Skill #1
                mk_card(CardId::BLUR, false),          // Skill #2
            },
            {}, 2, 100, 0, 10);
        CHECK(play_card(s, 0, 0), "play Backstab+");
        CHECK(s.enemies[0].hp == 85 && s.player.exhaust.count == 1, "Backstab+ dealt 15 and exhausted");
        CHECK(play_card(s, 0, 0), "play DaggerSpray");
        CHECK(s.enemies[0].hp == 77 && s.enemies[1].hp == 92, "DaggerSpray dealt 4x2=8 to both");
        CHECK(play_card(s, 0, 0), "play Dash+");
        CHECK(s.player.block == 13 && s.enemies[0].hp == 64, "Dash+ gave 13 Block and 13 dmg");
        CHECK(play_card(s, 0, 0), "play Flechettes with 2 Skills in hand");
        CHECK(s.enemies[0].hp == 54, "Flechettes hit 2x5=10");
        CHECK(play_card(s, 0, 0), "play LeadingStrike+");
        CHECK(s.enemies[0].hp == 48 && s.player.hand.count == 4, "LeadingStrike+ dealt 6 and added 2 Shivs");
    }

    // 3. DaggerThrow + Prepared + Reflex + Tactician + FlickFlack + MementoMori (lowest HP) + Ricochet + StormOfSteel + HiddenDaggers
    {
        CombatState s{};
        setup_silent_combat(
            s,
            {
                mk_card(CardId::DAGGER_THROW, false), // 9 dmg, draw 1 (MementoMori), discard 1
                mk_card(CardId::REFLEX, false),       // Sly: draw 2
                mk_card(CardId::TACTICIAN, true),     // Sly: +2 Energy
                mk_card(CardId::FLICK_FLACK, false),  // Sly: 7 AoE
                mk_card(CardId::PREPARED, true),      // Draw 2, discard 2
            },
            {
                mk_card(CardId::MEMENTO_MORI, false), // Sly: 19 dmg to lowest HP enemy!
                mk_card(CardId::RICOCHET, false),     // Sly: 3x4=12 random dmg
                mk_card(CardId::SLICE, false),
                mk_card(CardId::SLICE, false),
                mk_card(CardId::SLICE, false),
            },
            2, 100, 0, 3);
        s.enemies[1].hp = 40; // e1 is strictly lowest HP -> MementoMori MUST target e1!
        CHECK(play_card(s, 0, 0), "play DaggerThrow (draws MementoMori, opens discard choice)");
        CHECK(s.enemies[0].hp == 91, "DaggerThrow dealt 9 to e0");
        CHECK(s.choice.mode == CHOICE_DISCARD_HAND, "DaggerThrow opened discard choice");
        // Find MementoMori in hand and discard it!
        int mm_idx = -1;
        for (int i = 0; i < s.player.hand.count; ++i) {
            if (s.player.hand.cards[i].id == CardId::MEMENTO_MORI) { mm_idx = i; break; }
        }
        CHECK(mm_idx >= 0, "DaggerThrow drew MementoMori");
        CHECK(step_choice_action(s, mm_idx), "discard MementoMori -> Sly hits lowest HP e1!");
        CHECK(s.enemies[1].hp == 40 - 19 && s.enemies[0].hp == 91, "MementoMori targeted lowest-HP enemy e1 for 19 dmg");
        // Now play Prepared+ (draw 2 -> Ricochet + Slice, discard 2 -> Reflex + Tactician+)
        int prep_idx = -1;
        for (int i = 0; i < s.player.hand.count; ++i) {
            if (s.player.hand.cards[i].id == CardId::PREPARED) { prep_idx = i; break; }
        }
        CHECK(prep_idx >= 0 && play_card(s, prep_idx, 0), "play Prepared+");
        CHECK(s.choice.mode == CHOICE_DISCARD_HAND && s.choice.pending_draw == 2, "Prepared+ wants 2 discards");
        int e_before = s.player.energy;
        // Pick Reflex (slot 0) then Tactician+ (new slot 0)
        CHECK(step_choice_action(s, 0), "Prepared+ discard #1 (Reflex)");
        CHECK(s.choice.mode == CHOICE_DISCARD_HAND && s.choice.pending_draw == 1, "Prepared+ still wants 1 discard");
        CHECK(step_choice_action(s, 0), "Prepared+ discard #2 (Tactician+)");
        CHECK(s.choice.mode == CHOICE_NONE, "Prepared+ finished");
        CHECK(s.player.energy == e_before + 2, "Tactician+ Sly granted +2 Energy");
    }

    // 4. HiddenDaggers+ + StormOfSteel+ + ToughBandages + Tingsha + Sly chain!
    {
        CombatState s{};
        setup_silent_combat(
            s,
            {
                mk_card(CardId::HIDDEN_DAGGERS, true), // 0E: discard 2 -> add 2 Shiv+
                mk_card(CardId::STORM_OF_STEEL, true), // 1E: discard hand -> add N Shiv+
                mk_card(CardId::STRIKE_SILENT, false),
                mk_card(CardId::DEFEND_SILENT, false),
                mk_card(CardId::FLICK_FLACK, true),    // Sly 9 AoE
            },
            {}, 1, 100, SRF_TOUGH_BANDAGES | SRF_TINGSHA, 3);
        CHECK(play_card(s, 0, 0), "play HiddenDaggers+");
        CHECK(s.choice.mode == CHOICE_DISCARD_HAND && s.choice.pending_draw == 2, "HiddenDaggers+ asks for 2 discards");
        // Discard Strike (idx 1) then FlickFlack+ (now idx 2)
        CHECK(step_choice_action(s, 1), "discard Strike");
        CHECK(step_choice_action(s, 2), "discard FlickFlack+ (Sly 9 AoE!)");
        CHECK(s.player.block == 6, "ToughBandages gave 2*3=6 Block");
        CHECK(s.enemies[0].hp == 100 - 6 - 9, "Tingsha(2*3=6) + FlickFlack+(9) = 15 dmg");
        // Hand now has: StormOfSteel+, DefendSilent, Shiv+, Shiv+ (4 cards) -> play StormOfSteel+ discards 3 -> adds 3 Shiv+!
        CHECK(play_card(s, 0, 0), "play StormOfSteel+");
        CHECK(s.player.block == 6 + 9, "StormOfSteel+ discarded 3 -> +9 ToughBandages Block");
        CHECK(s.enemies[0].hp == 85 - 9, "StormOfSteel+ discarded 3 -> +9 Tingsha dmg");
        int shiv_upg_cnt = 0;
        for (int i = 0; i < s.player.hand.count; ++i) {
            if (s.player.hand.cards[i].id == CardId::SHIV && (s.player.hand.cards[i].flags & CF_UPGRADED)) shiv_upg_cnt++;
        }
        CHECK(shiv_upg_cnt == 3, "StormOfSteel+ created 3 upgraded Shiv+");
    }

    // 5. DodgeAndRoll (BlockNextTurn equals actual gained Block with Dex!), Blur (keeps Block next turn),
    //    EscapePlan (draws Skill -> gains Block; draws Attack -> 0 Block), Expertise (draws 2/3 + RetainHand),
    //    BulletTime (hand cards free + NoDraw), CloakAndDagger (6 Blk + 1/2 Shivs)
    {
        CombatState s{};
        setup_silent_combat(
            s,
            {
                mk_card(CardId::DODGE_AND_ROLL, false), // 4 + 2 Dex = 6 Blk + 6 BlockNextTurn!
                mk_card(CardId::ESCAPE_PLAN, false),    // draws DefendSilent (Skill) -> +3+2=5 Blk!
                mk_card(CardId::ESCAPE_PLAN, false),    // draws StrikeSilent (Attack) -> 0 Blk!
                mk_card(CardId::CLOAK_AND_DAGGER, true),// 6+2=8 Blk + 2 Shivs
                mk_card(CardId::BULLET_TIME, false),    // makes hand free + NoDrawPower
                mk_card(CardId::EXPERTISE, false),      // under NoDraw: draws 0, still applies RetainHandPower!
            },
            {
                mk_card(CardId::DEFEND_SILENT, false),
                mk_card(CardId::STRIKE_SILENT, false),
                mk_card(CardId::STRIKE_SILENT, false),
            },
            1, 100, 0, 10);
        s.player.powers.add(PowerId::DEXTERITY_POWER, 2);
        CHECK(play_card(s, 0, 0), "play DodgeAndRoll");
        CHECK(s.player.block == 6 && s.player.powers.get(PowerId::BLOCK_NEXT_TURN_POWER) == 6,
              "DodgeAndRoll gained 4+2=6 Block and 6 BlockNextTurn");
        CHECK(play_card(s, 0, 0), "play EscapePlan #1 (draws Skill)");
        CHECK(s.player.block == 11, "EscapePlan gained 3+2=5 Block on drawing Skill");
        CHECK(play_card(s, 0, 0), "play EscapePlan #2 (draws Attack)");
        CHECK(s.player.block == 11, "EscapePlan gained 0 Block on drawing Attack");
        CHECK(play_card(s, 0, 0), "play CloakAndDagger+");
        CHECK(s.player.block == 19, "CloakAndDagger+ gained 6+2=8 Block + 2 Shivs");
        CHECK(play_card(s, 0, 0), "play BulletTime");
        CHECK(s.player.powers.get(PowerId::NO_DRAW_POWER) == 1, "BulletTime applied NoDrawPower");
        CHECK(get_card_cost_in_combat(s, s.player.hand.cards[0]) == 0, "Expertise is 0-cost after BulletTime");
        int hand_before_exp = s.player.hand.count;
        CHECK(play_card(s, 0, 0), "play free Expertise under NoDraw");
        CHECK(s.player.hand.count == hand_before_exp - 1, "NoDraw prevented Expertise draw");
        CHECK(s.player.powers.get(PowerId::RETAIN_HAND_POWER) == 1, "Expertise applied RetainHandPower");
        end_player_turn(s);
        CHECK(s.player.block == 6, "DodgeAndRoll BlockNextTurn granted 6 Block at start of Turn 2");
        CHECK(s.player.hand.count >= hand_before_exp - 1, "RetainHandPower retained hand across turn");
    }

    // 6. Blur + Snakebite (Retain) + BouncingFlask + PoisonedStab + NoxiousFumes + InfiniteBlades + Speedster + SerpentForm + Strangle
    {
        CombatState s{};
        setup_silent_combat(
            s,
            {
                mk_card(CardId::BLUR, false),            // 5 Blk + 1 Blur
                mk_card(CardId::SNAKEBITE, false),       // Retain, 7 Poison (kept in hand!)
                mk_card(CardId::POISONED_STAB, true),    // 8 dmg + 4 Poison
                mk_card(CardId::BOUNCING_FLASK, false),  // 3x3=9 Poison
                mk_card(CardId::NOXIOUS_FUMES, false),   // +2 Poison/turn start
                mk_card(CardId::INFINITE_BLADES, false), // +1 Shiv/turn start
                mk_card(CardId::SPEEDSTER, false),       // 3 AoE on non-hand draw ONLY
                mk_card(CardId::SERPENT_FORM, false),    // 4 random dmg after each card (NO self-trigger!)
                mk_card(CardId::STRANGLE, false),        // 8 dmg + 2 Strangle (NO self-trigger!)
                mk_card(CardId::BACKFLIP, false),        // 5 Blk + draw 2 (triggers Speedster x2, SerpentForm, Strangle!)
            },
            {
                mk_card(CardId::SLICE, false),
                mk_card(CardId::SLICE, false),
                mk_card(CardId::SLICE, false),
                mk_card(CardId::SLICE, false),
                mk_card(CardId::SLICE, false),
                mk_card(CardId::SLICE, false),
                mk_card(CardId::SLICE, false),
            },
            1, 200, 0, 20);
        CHECK(play_card(s, 0, 0), "play Blur (5 Blk)");
        // Keep Snakebite at hand[0]! Play PoisonedStab+ at hand[1]
        CHECK(play_card(s, 1, 0), "play PoisonedStab+ (8 dmg + 4 Poison)");
        CHECK(s.enemies[0].hp == 192 && s.enemies[0].powers.get(PowerId::POISON_POWER) == 4, "PoisonedStab+ exact");
        CHECK(play_card(s, 1, 0), "play BouncingFlask (+9 Poison -> 13)");
        CHECK(s.enemies[0].powers.get(PowerId::POISON_POWER) == 13, "BouncingFlask applied 3x3=9 Poison");
        CHECK(play_card(s, 1, 0), "play NoxiousFumes");
        CHECK(play_card(s, 1, 0), "play InfiniteBlades");
        CHECK(play_card(s, 1, 0), "play Speedster");
        int16_t hp_before_sf = s.enemies[0].hp;
        CHECK(play_card(s, 1, 0), "play SerpentForm");
        CHECK(s.enemies[0].hp == hp_before_sf, "SerpentForm does NOT self-trigger");
        CHECK(play_card(s, 1, 0), "play Strangle (8 dmg + SerpentForm 4 = 12 dmg; NO Strangle self-trigger!)");
        CHECK(s.enemies[0].hp == hp_before_sf - 8 - 4, "Strangle dealt 8 + SerpentForm 4 (no Strangle self-trigger)");
        // Play Backflip: draw 2 -> Speedster 3*2=6, SerpentForm +4, Strangle +2 = 12 dmg!
        int16_t hp_before_bf = s.enemies[0].hp;
        CHECK(play_card(s, 1, 0), "play Backflip");
        CHECK(s.enemies[0].hp == hp_before_bf - 6 - 4 - 2, "Backflip triggered Speedster(6) + SerpentForm(4) + Strangle(2)");
        int16_t blk_eot = s.player.block;
        int16_t hp_before_eot = s.enemies[0].hp;
        end_player_turn(s);
        // Enemy took 13 Poison (13->12), Strangle cleared, Blur preserved Block, NoxiousFumes added +2 Poison (12->14),
        // InfiniteBlades added 1 Shiv, Snakebite was Retained, AND turn-start hand draw did NOT trigger Speedster!
        CHECK(s.enemies[0].hp == hp_before_eot - 13, "Enemy took 13 Poison at enemy turn start and 0 Speedster from turn-start draw!");
        CHECK(s.enemies[0].powers.get(PowerId::POISON_POWER) == 14, "Poison ticked 13->12 then NoxiousFumes +2 -> 14");
        CHECK(s.enemies[0].powers.get(PowerId::STRANGLE_POWER) == 0, "Strangle cleared at end of enemy turn");
        CHECK(s.player.block == blk_eot, "Blur preserved player Block at start of Turn 2");
        CHECK(s.player.powers.get(PowerId::BLUR_POWER) == 0, "Blur ticked 1->0 at Turn 2 start");
        bool has_snakebite = false, has_shiv = false;
        for (int i = 0; i < s.player.hand.count; ++i) {
            if (s.player.hand.cards[i].id == CardId::SNAKEBITE) has_snakebite = true;
            if (s.player.hand.cards[i].id == CardId::SHIV) has_shiv = true;
        }
        CHECK(has_snakebite && has_shiv, "Snakebite retained and InfiniteBlades generated Shiv on Turn 2");
    }

    // 7. ShadowStep (-> DoubleDamage next turn), Sidestep (+1/+2 Energy next turn), Predator (+2 Draw next turn),
    //    PreciseCut (13 - 2*otherHand), Skewer + ChemicalX, Malaise + ChemicalX + Artifact, ToolsOfTheTrade, MasterPlanner reshuffle, WraithForm + Artifact!
    {
        CombatState s{};
        setup_silent_combat(
            s,
            {
                mk_card(CardId::SHADOW_STEP, false),   // discards hand -> ShadowStepPower(1)
                mk_card(CardId::STRIKE_SILENT, false),
            },
            {
                mk_card(CardId::STRIKE_SILENT, false), // 6 * 2 (DoubleDamage) = 12!
                mk_card(CardId::PRECISE_CUT, false),   // 13 - 2 * other_cards
                mk_card(CardId::PREDATOR, false),      // 15 * 2 = 30 + DrawNextTurn(2)
                mk_card(CardId::SIDESTEP, true),       // +2 Energy next turn
                mk_card(CardId::SKEWER, false),        // X + 2 (ChemicalX) hits of 8*2=16!
            },
            1, 300, 0, 3);
        s.player.relic_mask |= RF_CHEMICAL_X;
        CHECK(play_card(s, 0, 0), "play ShadowStep");
        CHECK(s.player.hand.count == 0 && s.player.powers.get(PowerId::SHADOW_STEP_POWER) == 1, "ShadowStep discarded hand & applied power");
        end_player_turn(s);
        CHECK(s.player.powers.get(PowerId::DOUBLE_DAMAGE_POWER) == 1, "ShadowStep converted to DoubleDamagePower on Turn 2");
        // Hand on Turn 2 has 5 cards: Strike, PreciseCut, Predator, Sidestep+, Skewer (energy=3)
        int pc_idx = -1;
        for (int i = 0; i < s.player.hand.count; ++i) {
            if (s.player.hand.cards[i].id == CardId::PRECISE_CUT) { pc_idx = i; break; }
        }
        CHECK(pc_idx >= 0 && play_card(s, pc_idx, 0), "play PreciseCut with 4 other cards in hand");
        // (13 - 2*4) = 5 base * 2 (DoubleDamage) = 10 dmg!
        CHECK(s.enemies[0].hp == 300 - 10, "PreciseCut dealt (13-8)*2 = 10 dmg");
        int sk_idx = -1;
        for (int i = 0; i < s.player.hand.count; ++i) {
            if (s.player.hand.cards[i].id == CardId::SKEWER) { sk_idx = i; break; }
        }
        CHECK(sk_idx >= 0 && play_card(s, sk_idx, 0), "play Skewer at 3E + ChemicalX = 5 hits of 8*2=16 = 80 dmg!");
        CHECK(s.enemies[0].hp == 290 - 80, "Skewer + ChemicalX + DoubleDamage dealt 5*16 = 80 dmg");
        int ss_idx = -1;
        for (int i = 0; i < s.player.hand.count; ++i) {
            if (s.player.hand.cards[i].id == CardId::SIDESTEP) { ss_idx = i; break; }
        }
        CHECK(ss_idx >= 0 && play_card(s, ss_idx, 0), "play Sidestep+ (+2E next turn)");
        end_player_turn(s);
        CHECK(s.player.energy == 5, "Sidestep+ granted +2 Energy on Turn 3 (3+2=5)");
        CHECK(s.player.powers.get(PowerId::DOUBLE_DAMAGE_POWER) == 0, "DoubleDamage expired after Turn 2");
    }

    // 8. Malaise + ChemicalX + Artifact & WraithForm + Artifact blocking WraithFormPower debuff!
    {
        CombatState s{};
        setup_silent_combat(
            s,
            {
                mk_card(CardId::MALAISE, true),       // X=2 + 2(ChemX) + 1(upg) = 5: -5 Str (blocked by Artifact!), 5 Weak (applies!)
                mk_card(CardId::WRAITH_FORM, false),  // 2 Intangible + WraithFormPower(1) debuff blocked by player Artifact!
            },
            {}, 1, 100, 0, 5);
        s.player.relic_mask |= RF_CHEMICAL_X;
        s.enemies[0].powers.add(PowerId::ARTIFACT_POWER, 1);
        s.player.powers.add(PowerId::ARTIFACT_POWER, 1);
        CHECK(play_card(s, 1, 0), "play WraithForm (3E -> 2E left)");
        CHECK(s.player.powers.get(PowerId::INTANGIBLE_POWER) == 2, "WraithForm granted 2 Intangible");
        CHECK(s.player.powers.get(PowerId::WRAITH_FORM_POWER) == 0 && s.player.powers.get(PowerId::ARTIFACT_POWER) == 0,
              "Player Artifact blocked WraithFormPower debuff!");
        CHECK(play_card(s, 0, 0), "play Malaise+ at 2E (+2 ChemX +1 upg = 5)");
        CHECK(s.enemies[0].powers.get(PowerId::ARTIFACT_POWER) == 0, "Malaise -Str consumed enemy Artifact");
        CHECK(s.enemies[0].powers.get(PowerId::STRENGTH_POWER) == 0, "Malaise -Str was blocked by Artifact");
        CHECK(s.enemies[0].powers.get(PowerId::WEAK_POWER) == 5, "Malaise Weak(5) applied after Artifact broke");
    }

    // 9. MasterPlanner gives permanent CEF_SLY_COMBAT to played Skills across reshuffles + ToolsOfTheTrade turn-start draw/discard!
    {
        CombatState s{};
        setup_silent_combat(
            s,
            {
                mk_card(CardId::MASTER_PLANNER, true),     // 1E
                mk_card(CardId::TOOLS_OF_THE_TRADE, true), // 0E
                mk_card(CardId::DEFEND_SILENT, false),     // 1E -> gains CEF_SLY_COMBAT!
            },
            {
                mk_card(CardId::STRIKE_SILENT, false),
                mk_card(CardId::STRIKE_SILENT, false),
                mk_card(CardId::STRIKE_SILENT, false),
                mk_card(CardId::STRIKE_SILENT, false),
                mk_card(CardId::STRIKE_SILENT, false),
            },
            1, 100, 0, 3);
        CHECK(play_card(s, 0, 0), "play MasterPlanner+");
        CHECK(play_card(s, 0, 0), "play ToolsOfTheTrade+");
        CHECK(play_card(s, 0, 0), "play DefendSilent (gains CEF_SLY_COMBAT)");
        CHECK(s.player.discard.count == 1 && (s.player.discard.cards[0].enchant_flags & CEF_SLY_COMBAT),
              "MasterPlanner attached CEF_SLY_COMBAT to DefendSilent in discard");
        end_player_turn(s);
        // Turn 2: ToolsOfTheTrade draws 5+1=6 cards (all 5 Strikes + reshuffled DefendSilent w/ CEF_SLY_COMBAT!) and opens CHOICE_DISCARD_HAND!
        CHECK(s.player.hand.count == 6, "ToolsOfTheTrade drew 6 cards (including reshuffled Sly Defend)");
        CHECK(s.choice.mode == CHOICE_DISCARD_HAND && s.choice.pending_draw == 1, "ToolsOfTheTrade opened CHOICE_DISCARD_HAND");
        int sly_def_idx = -1;
        for (int i = 0; i < s.player.hand.count; ++i) {
            if (s.player.hand.cards[i].id == CardId::DEFEND_SILENT && (s.player.hand.cards[i].enchant_flags & CEF_SLY_COMBAT)) {
                sly_def_idx = i;
                break;
            }
        }
        CHECK(sly_def_idx >= 0, "Reshuffled DefendSilent kept CEF_SLY_COMBAT");
        CHECK(step_choice_action(s, sly_def_idx), "ToolsOfTheTrade discards Sly DefendSilent -> auto-plays for 5 Block!");
        CHECK(s.player.block == 5, "MasterPlanner Sly Defend auto-played via ToolsOfTheTrade discard for 5 Block!");
    }

    return true;
}

int main() {
    run_test("1. Silent starter stats/deck/RingOfTheSnake & Ancients (Orobas/DustyTome/ArchaicTooth/Talisman/Soup)", test_1_starter_and_ancients);
    run_test("2. Poison + Accelerant + SneckoSkull + Outbreak + Mirage + BubbleBubble + Envenom + CorrosiveWave + PoisonPotion", test_2_poison_accelerant_snecko_outbreak_mirage);
    run_test("3. Shivs + Accuracy + PhantomBlades + FanOfKnives + BladeDance + KnifeTrap + HelicalDart + NinjaScroll + CunningPotion + UpMySleeve", test_3_shivs_accuracy_phantom_fan_helical_knifetrap);
    run_test("4. Discard + Sly + ToughBandages + Tingsha + HandTrick + CalculatedGamble + EOT non-trigger", test_4_discard_sly_bandages_tingsha_handtrick_masterplanner);
    run_test("5. Special cards (GrandFinale/Murder/Finisher/Pounce/Pinpoint/Expose/EchoingSlash/Nightmare/WLP/Burst/Shadowmeld/Tracking/PaperKrane/PiercingWail/GhostInAJar/TheHunt)", test_5_special_cards_grandfinale_murder_finisher_expose_nightmare_hunt);
    run_test("6. Pool isolation (80 Silent + 40 Ironclad rollouts), Obs finiteness & Silent Lethal Solver", test_6_pool_isolation_obs_and_lethal);
    run_test("7. Regression fixes (Weak/Vuln 1-turn tick, Shadowmeld unpowered Block, FanOfKnives auto-play/Inky, EchoingSlash reviving, Silent Obs Sly/Retain/1-ply)", test_7_regression_fixes_and_obs);
    run_test("8. Remaining ~45 Silent cards (Abrasive/Backstab/DaggerSpray/DaggerThrow/Dash/Flechettes/FlickFlack/MementoMori/Prepared/Reflex/Tactician/HiddenDaggers/StormOfSteel/DodgeAndRoll/EscapePlan/Expertise/BulletTime/Blur/Snakebite/Speedster/SerpentForm/Strangle/ShadowStep/Sidestep/Skewer/Malaise/WraithForm/MasterPlanner/ToolsOfTheTrade)", test_8_full_remaining_silent_cards);

    std::printf("\n=== SILENT TEST SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
