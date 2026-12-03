// Comprehensive C++20 regression suite verifying all P0, P1, and P2 fixes
// from the STS2 v0.114.0 Wiki + Sts2Sim.Core audit of sts2_clean/.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

#include "sts2/obs/obs_encoder.hpp"
#include "sts2/obs/priv_encoder.hpp"
#include "sts2/search/determinize.hpp"
#include "sts2/search/lethal_solver.hpp"
#include "sts2/search/mcts_tree.hpp"

using namespace sts2;
using namespace sts2::search;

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

static constexpr int32_t kActEndTurn = 0;
static constexpr int32_t play_act(int hand_idx, int tgt = 0) noexcept {
    return 1 + hand_idx * 6 + tgt;
}

static uint16_t find_cat_idx(RelicId rid) {
    for (uint16_t i = 0; i < kNumRelicCatalog; ++i) {
        if (kRelicCatalog[i].id == rid) return i;
    }
    return 0xFFFF;
}

static CardInstance mk_card(CardId id, bool upg = false, uint8_t ench_id = 0, uint8_t ench_amt = 0, uint8_t deck_slot = 0xFF) {
    CardInstance c{};
    c.id = id;
    c.cost_override = -1;
    if (upg) c.flags |= CF_UPGRADED;
    c.enchant_id = ench_id;
    c.enchant_amt = ench_amt;
    c.deck_slot = deck_slot;
    return c;
}

static void init_sandbox_combat(
    CombatState& s,
    uint8_t character,
    const std::vector<CardInstance>& hand_cards,
    const std::vector<CardInstance>& draw_cards = {},
    int num_enemies = 1,
    int16_t enemy_hp = 100,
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
    p.character = character;
    p.is_player_turn = 1;
    p.turn_num = 1;
    p.hp = 70;
    p.max_hp = 70;
    p.energy = energy;
    p.max_energy = energy;
    p.potion_slots = 3;
    for (int i = 0; i < MAX_POTIONS; ++i) p.potions[i] = PotionId::NONE;

    uint16_t sk = 1;
    for (auto c : hand_cards) {
        c.sort_key = sk++;
        p.hand.push_back(c);
    }
    for (auto c : draw_cards) {
        c.sort_key = sk++;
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

struct ObsScratch {
    float globals[OBS_GLOBAL_F]{};
    float relic_bits[OBS_RELIC_BITS]{};
    int32_t act_types[OBS_MAX_ACTIVE]{};
    int32_t act_eids[OBS_MAX_ACTIVE]{};
    float act_feats[OBS_MAX_ACTIVE * OBS_TOKEN_F]{};
    int32_t deck_eids[OBS_MAX_DECK_BAG]{};
    uint8_t deck_counts[OBS_MAX_DECK_BAG * 3]{};
    uint8_t deck_meta[OBS_MAX_DECK_BAG * 2]{};
    int32_t relic_eids[OBS_MAX_RELIC_BAG]{};
    int16_t p_pwr_ids[OBS_MAX_POWERS]{};
    int16_t p_pwr_amts[OBS_MAX_POWERS]{};
    uint8_t e_pwr_tok[OBS_MAX_ENEMIES]{};
    int16_t e_pwr_ids[OBS_MAX_ENEMIES * OBS_MAX_POWERS]{};
    int16_t e_pwr_amts[OBS_MAX_ENEMIES * OBS_MAX_POWERS]{};
    uint8_t cand_mask[OBS_MAX_CANDS]{};
    int16_t cand_src_tok[OBS_MAX_CANDS]{};
    int16_t cand_dst_tok[OBS_MAX_CANDS]{};
    int16_t cand_sem_type[OBS_MAX_CANDS]{};
    float cand_feats[OBS_MAX_CANDS * OBS_CAND_F]{};
    int32_t cand_env_act_id[OBS_MAX_CANDS]{};
    uint8_t is_macro = 0;

    void encode(const RunState& r) {
        std::memset(this, 0, sizeof(*this));
        encode_obs(
            r, globals, relic_bits, act_types, act_eids, act_feats,
            deck_eids, deck_counts, deck_meta, relic_eids,
            p_pwr_ids, p_pwr_amts, e_pwr_tok, e_pwr_ids, e_pwr_amts,
            cand_mask, cand_src_tok, cand_dst_tok, cand_sem_type,
            cand_feats, cand_env_act_id, &is_macro,
            nullptr, nullptr, nullptr, nullptr);
    }
};

// ============================================================================
// P0-1: Poison vs Axebot StockPower replacement & WaterfallGiant ABOUT_TO_BLOW
// ============================================================================
static bool test_p0_1_poison_death_hooks() {
    // 1a. Axebot with StockPower + Accelerant: lethal Poison replaces Axebot cleanly;
    // replacement Axebot must have 0 Poison and full HP (no remaining Accelerant ticks!).
    {
        CombatState s{};
        init_sandbox_combat(s, CHAR_SILENT, {mk_card(CardId::DEFEND_SILENT)}, {}, 1, 10);
        auto& e = s.enemies[0];
        e.id = MonsterId::AXEBOT;
        e.hp = 8;
        e.max_hp = 40;
        e.powers.set(PowerId::STOCK_POWER, 2);
        e.powers.set(PowerId::POISON_POWER, 10);
        s.player.powers.set(PowerId::ACCELERANT_POWER, 2); // 3 ticks if not stopped!

        trigger_enemy_poison(s, 0);
        CHECK(e.alive == 1, "Replacement Axebot spawned alive");
        CHECK(e.hp == e.max_hp, "Replacement Axebot took 0 phantom Poison ticks");
        CHECK(e.powers.get(PowerId::POISON_POWER) == 0, "Replacement Axebot has 0 Poison");
        CHECK(e.powers.get(PowerId::STOCK_POWER) == 1, "StockPower decremented from 2 to 1");
    }
    // 1b. WaterfallGiant entering ABOUT_TO_BLOW on Poison tick stops extra Accelerant ticks
    {
        CombatState s{};
        init_sandbox_combat(s, CHAR_SILENT, {mk_card(CardId::DEFEND_SILENT)}, {}, 1, 240);
        auto& e = s.enemies[0];
        e.id = MonsterId::WATERFALL_GIANT;
        e.hp = 5;
        e.max_hp = 240;
        e.powers.set(PowerId::STEAM_ERUPTION_POWER, 10);
        e.powers.set(PowerId::POISON_POWER, 8);
        s.player.powers.set(PowerId::ACCELERANT_POWER, 2);

        trigger_enemy_poison(s, 0);
        CHECK((e.flags & EF_ABOUT_TO_BLOW) != 0, "WaterfallGiant entered ABOUT_TO_BLOW");
        CHECK(e.hp == 9999, "WaterfallGiant stays at 9999 dummy HP in ABOUT_TO_BLOW");
        CHECK(e.powers.get(PowerId::POISON_POWER) == 0, "WaterfallGiant cleared Poison in ABOUT_TO_BLOW");
    }
    return true;
}

// ============================================================================
// P0-2 & P1-3: Resumable turn-start state machine (ToolsOfTheTrade + Mayhem +
//              WraithForm + Blur/DiamondDiadem + TwistedFunnel order)
// ============================================================================
static bool test_p0_2_resumable_turn_start() {
    // ToolsOfTheTrade pauses turn start BEFORE AfterSideTurnStart (WraithForm -Dex,
    // ShadowStep, NoxiousFumes) and BEFORE Mayhem auto-play; resumes cleanly after choice!
    {
        CombatState s{};
        // Note: draw_cards draws from front() (index 0) of p.draw!
        // Put 6 DEFENDS at indices 0..5 (drawn by initial 5 + ToolsOfTheTrade 1)
        // and STRIKE_SILENT at index 6 (left on top of draw -> auto-played by Mayhem!).
        init_sandbox_combat(s, CHAR_SILENT,
                            {},
                            {mk_card(CardId::DEFEND_SILENT),
                             mk_card(CardId::DEFEND_SILENT),
                             mk_card(CardId::DEFEND_SILENT),
                             mk_card(CardId::DEFEND_SILENT),
                             mk_card(CardId::DEFEND_SILENT),
                             mk_card(CardId::DEFEND_SILENT),
                             mk_card(CardId::STRIKE_SILENT)},
                            1, 100);
        s.player.turn_num = 1; // next turn will be turn 2
        s.player.powers.set(PowerId::TOOLS_OF_THE_TRADE_POWER, 1);
        s.player.powers.set(PowerId::WRAITH_FORM_POWER, 1);
        s.player.powers.set(PowerId::NOXIOUS_FUMES_POWER, 3);
        s.player.powers.set(PowerId::MAYHEM_POWER, 1);
        s.player.powers.set(PowerId::BLUR_POWER, 1);
        s.player.silent_relic_mask |= SRF_TOUGH_BANDAGES;
        s.player.is_player_turn = 0;

        begin_player_turn(s, false);

        // Must be paused inside ToolsOfTheTrade discard choice!
        CHECK(s.choice.mode == CHOICE_DISCARD_HAND, "Paused in ToolsOfTheTrade discard choice");
        CHECK(s.turn_start_stage == TS_AFTER_SIDE_START, "turn_start_stage advanced to TS_AFTER_SIDE_START");
        CHECK(s.player.powers.get(PowerId::DEXTERITY_POWER) == 0, "WraithForm -Dex has NOT fired yet");
        CHECK(s.enemies[0].powers.get(PowerId::POISON_POWER) == 0, "NoxiousFumes has NOT fired yet");
        CHECK(s.player.powers.get(PowerId::BLUR_POWER) == 1, "BlurPower has NOT ticked down yet");
        CHECK(s.enemies[0].hp == 100, "Mayhem has NOT auto-played top draw yet");

        // Resolve ToolsOfTheTrade by discarding hand[0]
        bool ok = step_choice_action(s, 0);
        CHECK(ok, "ToolsOfTheTrade discard choice resolved");
        CHECK(s.choice.mode == CHOICE_NONE, "Choice cleared after ToolsOfTheTrade");
        CHECK(s.turn_start_stage == TS_NONE, "Turn start state machine completed");
        CHECK(s.player.powers.get(PowerId::DEXTERITY_POWER) == -1, "WraithForm -1 Dex fired after choice");
        CHECK(s.enemies[0].powers.get(PowerId::POISON_POWER) == 3, "NoxiousFumes applied 3 Poison after choice");
        CHECK(s.player.powers.get(PowerId::BLUR_POWER) == 0, "BlurPower ticked down after choice");
        CHECK(s.player.block >= 3, "ToughBandages granted 3 Block from ToolsOfTheTrade discard");
        // Mayhem auto-played the remaining top draw card (STRIKE_SILENT -> 6 dmg)
        CHECK(s.enemies[0].hp == 94, "Mayhem auto-played Strike after ToolsOfTheTrade resolved");
    }

    // Turn-1 Blur + DiamondDiadem order: existing Blur ticks down BEFORE DiamondDiadem grants 1 Blur
    {
        CombatState s{};
        init_sandbox_combat(s, CHAR_SILENT, {}, {mk_card(CardId::DEFEND_SILENT)}, 1, 100);
        s.player.turn_num = 0; // Turn 1!
        s.player.powers.set(PowerId::BLUR_POWER, 1);
        s.player.relic_mask2 |= RF2_DIAMOND_DIADEM;
        begin_player_turn(s, false);
        CHECK(s.player.block == 20, "DiamondDiadem grants 20 Block on T1");
        CHECK(s.player.powers.get(PowerId::BLUR_POWER) == 1, "DiamondDiadem Blur=1 survives after prior Blur tick");
    }

    // TwistedFunnel runs before FestivePopper on Turn 1 (even when only silent_relic_mask is non-zero)
    {
        CombatState s{};
        init_sandbox_combat(s, CHAR_SILENT, {}, {mk_card(CardId::DEFEND_SILENT)}, 1, 100);
        s.player.turn_num = 0;
        s.player.silent_relic_mask = SRF_TWISTED_FUNNEL;
        s.enemies[0].powers.set(PowerId::ARTIFACT_POWER, 1);
        begin_player_turn(s, false);
        CHECK(s.enemies[0].powers.get(PowerId::ARTIFACT_POWER) == 0, "TwistedFunnel strips 1 Artifact on T1");
        CHECK(s.enemies[0].powers.get(PowerId::POISON_POWER) == 0, "Artifact blocked TwistedFunnel Poison");
    }
    return true;
}

// ============================================================================
// P0-3 & P1-1: Multi-instance Nightmare + Burst/Duplicator on Modal Skills
// ============================================================================
static bool test_p0_3_multi_nightmare_and_burst_modal() {
    CombatState s{};
    init_sandbox_combat(s, CHAR_SILENT,
                        {mk_card(CardId::BURST),
                         mk_card(CardId::NIGHTMARE),
                         mk_card(CardId::STRIKE_SILENT, true),
                         mk_card(CardId::BACKFLIP)},
                        {mk_card(CardId::DEFEND_SILENT), mk_card(CardId::DEFEND_SILENT),
                         mk_card(CardId::DEFEND_SILENT), mk_card(CardId::DEFEND_SILENT),
                         mk_card(CardId::DEFEND_SILENT)},
                        1, 100, 10);

    CHECK(step_combat_env_action(s, play_act(0)), "Play Burst");
    CHECK(s.player.powers.get(PowerId::BURST_POWER) == 1, "Burst active");

    // Now hand is [Nightmare, Strike+, Backflip]; play Nightmare (slot 0)
    CHECK(step_combat_env_action(s, play_act(0)), "Play Nightmare under Burst");
    CHECK(s.choice.mode == CHOICE_NIGHTMARE_HAND, "1st Nightmare choice opened");
    CHECK(s.choice.pending_replays_left == 1, "Burst queued 1 replay of Nightmare");

    // Pick Strike+ (hand[0])
    CHECK(step_choice_action(s, 0), "Pick Strike+ for 1st Nightmare");
    // Replay of Nightmare MUST open a 2nd interactive choice!
    CHECK(s.choice.mode == CHOICE_NIGHTMARE_HAND, "2nd Nightmare replay opened interactive choice");
    CHECK(s.player.nightmare_count == 1, "1st Nightmare slot stored");

    // Pick Backflip (hand[1])
    CHECK(step_choice_action(s, 1), "Pick Backflip for 2nd Nightmare");
    CHECK(s.choice.mode == CHOICE_NONE, "All Burst+Nightmare choices finished");
    CHECK(s.player.nightmare_count == 2, "2 distinct Nightmare slots stored");
    CHECK(s.player.nightmare_slots[0].card.id == CardId::STRIKE_SILENT, "Slot 0 == Strike+");
    CHECK(s.player.nightmare_slots[1].card.id == CardId::BACKFLIP, "Slot 1 == Backflip");

    // End turn -> next turn hand should receive 3x Strike+ and 3x Backflip
    CHECK(step_combat_env_action(s, kActEndTurn), "End turn");
    int n_strike_upg = 0, n_backflip = 0;
    for (int i = 0; i < s.player.hand.count; ++i) {
        if (s.player.hand.cards[i].id == CardId::STRIKE_SILENT &&
            (s.player.hand.cards[i].flags & CF_UPGRADED)) n_strike_upg++;
        if (s.player.hand.cards[i].id == CardId::BACKFLIP) n_backflip++;
    }
    CHECK(n_strike_upg == 3, "Received 3x Strike+ from Nightmare slot 0");
    CHECK(n_backflip == 3, "Received 3x Backflip from Nightmare slot 1");
    CHECK(s.player.nightmare_count == 0, "Nightmare slots cleared on turn start");
    return true;
}

// ============================================================================
// P0-4 & P1-7: Obs encoder (Intangible incoming cap, dynamic Sly, pending_draw,
//              HardenedShell A9+ cap, EscapePlan NO_DRAW, Expose, Malaise)
// ============================================================================
static bool test_p0_4_obs_encoder_fixes() {
    // 4a. Player Intangible caps multi-hit incoming attack & EOT Burn damage to 1
    {
        RunState r{};
        run_reset(r, 7001ULL, 10, 0.0f, CHAR_SILENT);
        r.phase = PHASE_COMBAT;
        init_sandbox_combat(r.combat, CHAR_SILENT,
                            {mk_card(CardId::BURN), mk_card(CardId::DEFEND_SILENT)},
                            {}, 1, 100);
        r.combat.enemies[0].intent_type = INTENT_ATTACK;
        r.combat.enemies[0].intent_dmg = 15;
        r.combat.enemies[0].intent_hits = 3;
        r.combat.player.powers.set(PowerId::INTANGIBLE_POWER, 2);

        ObsScratch obs{};
        obs.encode(r);
        // globals[62] = total_incoming / 40.0f -> 3 (capped 15x3 -> 1x3) + 1 (capped Burn 2 -> 1) = 4 / 40.0f = 0.1f
        CHECK(std::fabs(obs.globals[62] - (4.0f / 40.0f)) < 1e-4f,
              "Intangible caps 15x3 + Burn total_incoming to 4/40 in globals[62]");
        // Check enemy token f[5] (eff_idmg/30) and f[7] (enemy_incoming/40)
        float enemy_f5 = -99.0f, enemy_f7 = -99.0f;
        for (int t = 0; t < OBS_MAX_ACTIVE; ++t) {
            if (obs.act_types[t] == TOK_ENEMY) {
                enemy_f5 = obs.act_feats[t * OBS_TOKEN_F + 5];
                enemy_f7 = obs.act_feats[t * OBS_TOKEN_F + 7];
            }
        }
        CHECK(std::fabs(enemy_f5 - (1.0f / 30.0f)) < 1e-4f, "Intangible caps enemy per-hit intent to 1/30 in f[5]");
        CHECK(std::fabs(enemy_f7 - (3.0f / 40.0f)) < 1e-4f, "Intangible caps 15x3 enemy incoming to 3/40 in f[7]");
        // Find BURN token in act_types (TOK_HAND_CARD): f[22] = eot_dmg / 10.0f -> 1 / 10 = 0.1f
        float burn_f22 = -99.0f;
        for (int t = 0; t < OBS_MAX_ACTIVE; ++t) {
            if (obs.act_types[t] == TOK_HAND_CARD &&
                obs.act_eids[t] == ENT_OFF_CARD + static_cast<int>(CardId::BURN)) {
                burn_f22 = obs.act_feats[t * OBS_TOKEN_F + 22];
            }
        }
        CHECK(std::fabs(burn_f22 - (1.0f / 15.0f)) < 1e-4f, "Intangible caps Burn EOT dmg to 1 (1/15)");
    }

    // 4b. Dynamic Sly (CEF_SLY_TURN) encoded on TOK_HAND_CARD f[22] == -1.0f;
    //     static Sly (Tactician) == -0.5f; pending_draw exposed in choice cf[7]
    {
        RunState r{};
        run_reset(r, 7002ULL, 10, 0.0f, CHAR_SILENT);
        r.phase = PHASE_COMBAT;
        CardInstance dyn_sly = mk_card(CardId::STRIKE_SILENT);
        dyn_sly.enchant_flags |= CEF_SLY_TURN;
        init_sandbox_combat(r.combat, CHAR_SILENT,
                            {dyn_sly, mk_card(CardId::TACTICIAN), mk_card(CardId::CALCULATED_GAMBLE)},
                            {mk_card(CardId::DEFEND_SILENT), mk_card(CardId::DEFEND_SILENT),
                         mk_card(CardId::DEFEND_SILENT), mk_card(CardId::DEFEND_SILENT),
                         mk_card(CardId::DEFEND_SILENT)}, 1, 100);
        ObsScratch obs{};
        obs.encode(r);
        float dyn_f22 = 0.0f, stat_f22 = 0.0f;
        for (int t = 0; t < OBS_MAX_ACTIVE; ++t) {
            if (obs.act_types[t] == TOK_HAND_CARD) {
                if (obs.act_eids[t] == ENT_OFF_CARD + static_cast<int>(CardId::STRIKE_SILENT))
                    dyn_f22 = obs.act_feats[t * OBS_TOKEN_F + 22];
                if (obs.act_eids[t] == ENT_OFF_CARD + static_cast<int>(CardId::TACTICIAN))
                    stat_f22 = obs.act_feats[t * OBS_TOKEN_F + 22];
            }
        }
        CHECK(std::fabs(dyn_f22 - (-1.0f)) < 1e-4f, "Dynamic Sly encoded as -1.0f on f[22]");
        CHECK(std::fabs(stat_f22 - (-0.5f)) < 1e-4f, "Static Sly encoded as -0.5f on f[22]");

        // Open discard choice with pending_draw = 2 -> cf[7] == 2/5 = 0.4f
        r.combat.choice.mode = CHOICE_DISCARD_HAND;
        r.combat.choice.num_candidates = 1;
        r.combat.choice.candidates[0] = 0;
        r.combat.choice.pending_draw = 2;
        obs.encode(r);
        CHECK(obs.cand_mask[0] == 1, "Choice cand 0 legal");
        CHECK(std::fabs(obs.cand_feats[0 * OBS_CAND_F + 7] - 0.4f) < 1e-4f,
              "Choice cf[7] exposes pending_draw / 5.0f");
    }

    // 4c. HardenedShell uses actual power amount (25 on A9+), Expose Vuln vs Artifact,
    //     EscapePlan under NO_DRAW, Malaise X=0
    {
        RunState r{};
        run_reset(r, 7003ULL, 10, 0.0f, CHAR_SILENT);
        r.phase = PHASE_COMBAT;
        init_sandbox_combat(r.combat, CHAR_SILENT,
                            {mk_card(CardId::DASH, true),      // 13 dmg, 13 blk -> test HardenedShell cap 25 with Str+20
                             mk_card(CardId::EXPOSE),          // removes block + applies 2 Vuln even vs 1 Artifact
                             mk_card(CardId::ESCAPE_PLAN),     // draw 1 + 3 blk if Skill; 0 blk under NO_DRAW!
                             mk_card(CardId::MALAISE)},        // X=0 -> 0 Weak/0 Str
                            {mk_card(CardId::DEFEND_SILENT)}, 1, 100, 0);
        r.combat.player.energy = 0;
        r.combat.player.powers.set(PowerId::STRENGTH_POWER, 20);
        r.combat.player.powers.set(PowerId::NO_DRAW_POWER, 1);
        r.combat.enemies[0].powers.set(PowerId::HARDENED_SHELL_POWER, 25);
        r.combat.enemies[0].powers.set(PowerId::ARTIFACT_POWER, 1);
        r.combat.player.hand.cards[0].flags |= CF_FREE_TURN;

        ObsScratch obs{};
        obs.encode(r);
        float dash_dmg = -1.0f, expose_vuln = -1.0f, ep_blk = -1.0f, malaise_ir = -1.0f;
        for (int c = 0; c < OBS_MAX_CANDS; ++c) {
            if (!obs.cand_mask[c]) continue;
            int act = obs.cand_env_act_id[c];
            if (act < 1 || act > 60) continue;
            int hi = (act - 1) / 6;
            if (hi == 0) dash_dmg = obs.cand_feats[c * OBS_CAND_F + 1] * 30.0f; // hp_dmg (capped by HardenedShell)
            if (hi == 1) expose_vuln = obs.cand_feats[c * OBS_CAND_F + 14];
            if (hi == 2) ep_blk = obs.cand_feats[c * OBS_CAND_F + 11] * 30.0f;
            if (hi == 3) malaise_ir = obs.cand_feats[c * OBS_CAND_F + 4] * 30.0f;
        }
        CHECK(std::fabs(dash_dmg - 25.0f) < 0.2f, "HardenedShell(25) caps 33 dmg to 25 (not hardcoded 20)");
        CHECK(expose_vuln > 0.5f, "Expose previews Vuln even when enemy has Artifact (strips Artifact first)");
        CHECK(std::fabs(ep_blk) < 1e-4f, "EscapePlan previews 0 Block under NO_DRAW_POWER");
        CHECK(std::fabs(malaise_ir) < 1e-4f, "Malaise X=0 previews 0 incoming reduction");
    }
    return true;
}

// ============================================================================
// P0-5: RunicPyramid / WellLaidPlans / RetainHand MUST flush EOT Status/Curses
// ============================================================================
static bool test_p0_5_pyramid_flushes_eot_cards() {
    CombatState s{};
    init_sandbox_combat(s, CHAR_SILENT,
                        {mk_card(CardId::STRIKE_SILENT),
                         mk_card(CardId::BURN),
                         mk_card(CardId::DECAY),
                         mk_card(CardId::DOUBT),
                         mk_card(CardId::REGRET),
                         mk_card(CardId::DEBT)},
                        {mk_card(CardId::DEFEND_SILENT), mk_card(CardId::DEFEND_SILENT),
                         mk_card(CardId::DEFEND_SILENT), mk_card(CardId::DEFEND_SILENT),
                         mk_card(CardId::DEFEND_SILENT)}, 1, 100);
    s.player.relic_mask |= RF_RUNIC_PYRAMID;

    CHECK(step_combat_env_action(s, kActEndTurn), "End turn with RunicPyramid");
    for (int i = 0; i < s.player.hand.count; ++i) {
        CardId cid = s.player.hand.cards[i].id;
        CHECK(cid != CardId::BURN && cid != CardId::DECAY && cid != CardId::DOUBT &&
              cid != CardId::REGRET && cid != CardId::DEBT,
              "EOT Status/Curse cards were NOT retained by RunicPyramid");
    }
    bool found_strike = false;
    for (int i = 0; i < s.player.hand.count; ++i)
        if (s.player.hand.cards[i].id == CardId::STRIKE_SILENT) found_strike = true;
    CHECK(found_strike, "Normal card StrikeSilent WAS retained by RunicPyramid");
    CHECK(s.player.discard.count == 5, "All 5 EOT Status/Curse cards flushed to discard");
    return true;
}

// ============================================================================
// P0-6 & P1-6: 3-stage Energy Cost Hooks (CF_FREE_TURN + Tangled, Pinpoint/Stomp
//              clamp & Confused/SneckoOil/TouchOfInsanity, Discard preserves free)
// ============================================================================
static bool test_p0_6_energy_cost_hooks_and_discard() {
    // 6a. CF_FREE_TURN + TangledPower (+1 to Attacks) = 1 (Early hook runs AFTER local 0!)
    {
        CombatState s{};
        CardInstance free_atk = mk_card(CardId::STRIKE_SILENT);
        free_atk.flags |= CF_FREE_TURN;
        CardInstance free_skl = mk_card(CardId::DEFEND_SILENT);
        free_skl.flags |= CF_FREE_TURN;
        init_sandbox_combat(s, CHAR_SILENT, {free_atk, free_skl}, {}, 1, 100);
        s.player.powers.set(PowerId::TANGLED_POWER, 1);

        CHECK(get_card_cost_in_combat(s, s.player.hand.cards[0]) == 1,
              "CF_FREE_TURN Attack + Tangled(1) == 1");
        CHECK(get_card_cost_in_combat(s, s.player.hand.cards[1]) == 0,
              "CF_FREE_TURN Skill + Tangled(1) == 0");

        // Late hook (FreeAttack) overrides Tangled to 0!
        s.player.powers.set(PowerId::FREE_ATTACK_POWER, 1);
        CHECK(get_card_cost_in_combat(s, s.player.hand.cards[0], true) == 0,
              "FreeAttack (Late hook) overrides Tangled to 0");
        CHECK(get_card_cost_in_combat(s, s.player.hand.cards[0], false) == 1,
              "apply_hand_overrides=false skips Late FreeAttack hook");
    }

    // 6b. Pinpoint clamped to 0 BEFORE Tangled + Pinpoint under Confused
    {
        CombatState s{};
        CardInstance pp = mk_card(CardId::PINPOINT); // base cost 3
        init_sandbox_combat(s, CHAR_SILENT, {pp}, {}, 1, 100);
        s.player.skills_played_turn = 5; // 3 - 5 -> clamped 0 before Tangled!
        s.player.powers.set(PowerId::TANGLED_POWER, 1);
        CHECK(get_card_cost_in_combat(s, s.player.hand.cards[0]) == 1,
              "Pinpoint clamps local cost >= 0 before Tangled(+1) -> 1");

        // Under Confused: cost_override = 2 recorded when skills_played_turn == 1
        s.player.powers.set(PowerId::TANGLED_POWER, 0);
        s.player.skills_played_turn = 1;
        s.player.hand.cards[0].cost_override = 2;
        s.player.hand.cards[0].cost_override_base_cnt = 1;
        CHECK(get_card_cost_in_combat(s, s.player.hand.cards[0]) == 2,
              "Confused Pinpoint starts at rolled cost 2");
        s.player.skills_played_turn = 2;
        CHECK(get_card_cost_in_combat(s, s.player.hand.cards[0]) == 1,
              "Confused Pinpoint drops by 1 for each subsequent Skill played");
    }

    // 6c. Discarding a CF_FREE_TURN card preserves CF_FREE_TURN for same-turn redraw,
    //     then EOT clears it across all piles!
    {
        CombatState s{};
        CardInstance free_card = mk_card(CardId::STRIKE_SILENT);
        free_card.flags |= CF_FREE_TURN;
        free_card.cost_delta_turn = -1;
        init_sandbox_combat(s, CHAR_SILENT, {mk_card(CardId::PREPARED), free_card},
                            {mk_card(CardId::DEFEND_SILENT), mk_card(CardId::DEFEND_SILENT),
                         mk_card(CardId::DEFEND_SILENT), mk_card(CardId::DEFEND_SILENT),
                         mk_card(CardId::DEFEND_SILENT)}, 1, 100);
        CHECK(step_combat_env_action(s, play_act(0)), "Play Prepared");
        CHECK(s.choice.mode == CHOICE_DISCARD_HAND, "Prepared opened discard choice");
        CHECK(step_choice_action(s, 0), "Discard CF_FREE_TURN card");
        bool preserved = false;
        for (int i = 0; i < s.player.discard.count; ++i) {
            if (s.player.discard.cards[i].id == CardId::STRIKE_SILENT &&
                (s.player.discard.cards[i].flags & CF_FREE_TURN)) {
                preserved = true;
            }
        }
        CHECK(preserved, "Discarding preserved CF_FREE_TURN during the turn");

        // End turn -> EOT clears CF_FREE_TURN in all piles
        CHECK(step_combat_env_action(s, kActEndTurn), "End turn");
        auto check_no_free = [](const auto& pile) {
            for (int i = 0; i < pile.count; ++i)
                if (pile.cards[i].flags & CF_FREE_TURN) return false;
            return true;
        };
        CHECK(check_no_free(s.player.hand) && check_no_free(s.player.draw) && check_no_free(s.player.discard),
              "EOT cleared CF_FREE_TURN across all piles");
    }
    return true;
}

// ============================================================================
// P0-7: BrilliantScarf loop guard in is_verified_productive_loop
// ============================================================================
static bool test_p0_7_brilliant_scarf_loop_guard() {
    RunState ra{}, rb{};
    run_reset(ra, 7007ULL, 10, 0.0f, CHAR_SILENT);
    ra.phase = PHASE_COMBAT;
    init_sandbox_combat(ra.combat, CHAR_SILENT, {mk_card(CardId::STRIKE_SILENT)}, {}, 1, 100);
    ra.combat.player.relic_mask2 |= RF2_BRILLIANT_SCARF;
    ra.combat.player.manual_cards_played_turn = 5;
    ra.combat.player.cards_played_turn = 5;
    rb = ra;
    rb.combat.player.manual_cards_played_turn = 6;
    rb.combat.player.cards_played_turn = 6;
    rb.combat.enemies[0].hp = 94;

    LoopSigV3 sig_a = make_loop_sig(ra);
    LoopSigV3 sig_b = make_loop_sig(rb);
    CHECK(sig_a.manual_cards_played_turn == 5 && sig_b.manual_cards_played_turn == 6,
          "LoopSigV3 tracks manual_cards_played_turn");
    CHECK(!is_verified_productive_loop(sig_a, sig_b, rb.combat),
          "BrilliantScarf loop crossing <=5 -> >5 rejected");

    ra.combat.player.manual_cards_played_turn = 6;
    ra.combat.player.cards_played_turn = 6;
    rb.combat.player.manual_cards_played_turn = 7;
    rb.combat.player.cards_played_turn = 7;
    sig_a = make_loop_sig(ra);
    sig_b = make_loop_sig(rb);
    CHECK(is_verified_productive_loop(sig_a, sig_b, rb.combat),
          "BrilliantScarf loop staying >5 (6->7) allowed");
    return true;
}

// ============================================================================
// P1-1: Deferred AfterCardPlayed & Enchantment.OnPlay across modal choices
// ============================================================================
static bool test_p1_1_deferred_after_card_played() {
    // 1a. Survivor discarding Sly Shadowmeld: Shadowmeld plays DURING Survivor's OnPlay,
    //     so Survivor's own deferred Afterimage (+1 Block) is doubled to +2!
    {
        CombatState s{};
        CardInstance sly_sm = mk_card(CardId::SHADOWMELD);
        sly_sm.enchant_flags |= CEF_SLY_TURN;
        init_sandbox_combat(s, CHAR_SILENT,
                            {mk_card(CardId::SURVIVOR), sly_sm, mk_card(CardId::DEFEND_SILENT)}, {}, 1, 100);
        s.player.powers.set(PowerId::AFTERIMAGE_POWER, 1);

        CHECK(step_combat_env_action(s, play_act(0)), "Play Survivor");
        CHECK(s.choice.mode == CHOICE_DISCARD_HAND, "Survivor opened discard choice");
        CHECK(s.player.block == 8, "Afterimage deferred until Survivor discard completes");

        // hand is now [sly_sm, DefendSilent]; discard hand[0] (sly_sm)!
        CHECK(step_choice_action(s, 0), "Discard Sly Shadowmeld");
        CHECK(s.choice.mode == CHOICE_NONE, "Choice resolved");
        // Survivor gives 8 -> Shadowmeld activates SHADOWMELD_POWER=1 (doubles future Block!)
        // -> Shadowmeld Afterimage +2 (10) -> Survivor deferred Afterimage +2 (12, vs 11 if not deferred!)
        CHECK(s.player.block == 12, "Shadowmeld doubled both its own and Survivor's deferred Afterimage Block (12)");
    }

    // 1b. Inky DaggerThrow applies Weak AFTER the discard choice finishes (not before)
    {
        CombatState s{};
        CardInstance inky_dt = mk_card(CardId::DAGGER_THROW, false, static_cast<uint8_t>(EnchantId::INKY), 1);
        init_sandbox_combat(s, CHAR_SILENT, {inky_dt, mk_card(CardId::DEFEND_SILENT)},
                            {mk_card(CardId::STRIKE_SILENT)}, 1, 100);
        CHECK(step_combat_env_action(s, play_act(0)), "Play Inky DaggerThrow");
        CHECK(s.choice.mode == CHOICE_DISCARD_HAND, "DaggerThrow opened discard choice");
        CHECK(s.enemies[0].powers.get(PowerId::WEAK_POWER) == 0, "Inky Weak deferred until choice completes");
        CHECK(step_choice_action(s, 0), "Discard card for DaggerThrow");
        CHECK(s.enemies[0].powers.get(PowerId::WEAK_POWER) == 1, "Inky Weak applied after DaggerThrow choice");
    }
    return true;
}

// ============================================================================
// P1-4, P1-5, P1-10: Fatal on WaterfallGiant/TestSubject, Envenom on ABOUT_TO_BLOW,
//                    TheHunt Act 3 Boss 1 extra Rare reward, Expose+Burrowed/HandDrill,
//                    Entrench+Shadowmeld, PlowPower clearing PiercingWail
// ============================================================================
static bool test_p1_combat_mechanics() {
    // WaterfallGiant entering ABOUT_TO_BLOW triggers Fatal (TheHunt) AND Envenom!
    {
        CombatState s{};
        init_sandbox_combat(s, CHAR_SILENT, {mk_card(CardId::THE_HUNT)}, {}, 1, 240);
        auto& e = s.enemies[0];
        e.id = MonsterId::WATERFALL_GIANT;
        e.hp = 8;
        e.max_hp = 240;
        e.powers.set(PowerId::STEAM_ERUPTION_POWER, 10);
        s.player.powers.set(PowerId::ENVENOM_POWER, 2);

        CHECK(step_combat_env_action(s, play_act(0)), "Play TheHunt onto 8 HP WaterfallGiant");
        CHECK((e.flags & EF_ABOUT_TO_BLOW) != 0, "WaterfallGiant entered ABOUT_TO_BLOW");
        CHECK(s.player.powers.get(PowerId::THE_HUNT_POWER) == 1, "TheHunt Fatal triggered on WaterfallGiant");
        // Verify Envenom triggers on unblocked attack vs an already ABOUT_TO_BLOW WaterfallGiant
        e.powers.set(PowerId::POISON_POWER, 0);
        s.player.hand.push_back(mk_card(CardId::STRIKE_SILENT));
        CHECK(step_combat_env_action(s, play_act(0)), "Strike ABOUT_TO_BLOW WaterfallGiant with Envenom");
        CHECK(e.powers.get(PowerId::POISON_POWER) == 2, "Envenom triggers on unblocked attack vs ABOUT_TO_BLOW");
    }

    // TestSubject AdaptablePhase triggers Fatal (TheHunt)
    {
        CombatState s{};
        init_sandbox_combat(s, CHAR_SILENT, {mk_card(CardId::THE_HUNT)}, {}, 1, 100);
        auto& e = s.enemies[0];
        e.id = MonsterId::TEST_SUBJECT;
        e.hp = 5;
        e.max_hp = 100;
        e.powers.set(PowerId::ADAPTABLE_POWER, 1);
        CHECK(step_combat_env_action(s, play_act(0)), "Play TheHunt onto TestSubject P1");
        CHECK(s.player.powers.get(PowerId::THE_HUNT_POWER) == 1, "TheHunt Fatal triggered on TestSubject phase death");
    }

    // Expose breaking Block triggers HandDrill Vuln AND BurrowedPower stun
    {
        CombatState s{};
        init_sandbox_combat(s, CHAR_SILENT, {mk_card(CardId::EXPOSE)}, {}, 1, 100);
        s.player.relic_mask2 |= RF2_HAND_DRILL;
        s.enemies[0].block = 30;
        s.enemies[0].powers.set(PowerId::BURROWED_POWER, 1);
        CHECK(step_combat_env_action(s, play_act(0)), "Play Expose against Burrowed enemy");
        CHECK(s.enemies[0].block == 0, "Expose removed enemy Block");
        CHECK(s.enemies[0].powers.get(PowerId::BURROWED_POWER) == 0, "Expose cleared BurrowedPower");
        CHECK(s.enemies[0].intent_type == INTENT_UNKNOWN && s.enemies[0].intent_dmg == 0,
              "Expose stunned Burrowed enemy");
        CHECK(s.enemies[0].powers.get(PowerId::VULNERABLE_POWER) == 4, "Expose + HandDrill applied 4 Vuln");
    }

    // Entrench respects ShadowmeldPower
    {
        CombatState s{};
        init_sandbox_combat(s, CHAR_IRONCLAD, {mk_card(CardId::ENTRENCH)}, {}, 1, 100);
        s.player.block = 10;
        s.player.powers.set(PowerId::SHADOWMELD_POWER, 1);
        CHECK(step_combat_env_action(s, play_act(0)), "Play Entrench with Shadowmeld");
        CHECK(s.player.block == 30, "Entrench block gain doubled by Shadowmeld (10 + 20 = 30)");
    }

    // PlowPower clears PIERCING_WAIL_POWER along with Strength
    {
        CombatState s{};
        init_sandbox_combat(s, CHAR_SILENT, {mk_card(CardId::STRIKE_SILENT)}, {}, 1, 200);
        auto& e = s.enemies[0];
        e.id = MonsterId::CEREMONIAL_BEAST;
        e.hp = 152;
        e.max_hp = 200;
        e.powers.set(PowerId::PLOW_POWER, 150);
        e.powers.set(PowerId::STRENGTH_POWER, 5);
        e.powers.set(PowerId::PIERCING_WAIL_POWER, 6);
        CHECK(step_combat_env_action(s, play_act(0)), "Strike CeremonialBeast across Plow threshold");
        CHECK(e.powers.get(PowerId::STRENGTH_POWER) == 0, "Plow cleared Strength");
        CHECK(e.powers.get(PowerId::PIERCING_WAIL_POWER) == 0, "Plow cleared PiercingWailPower");
    }

    // TheHunt Act 3 Boss 1 (with 2nd boss pending) opens extra Rare card reward!
    {
        RunState r{};
        run_reset(r, 7100ULL, 10, 0.0f, CHAR_SILENT);
        r.act = 3;
        r.map.has_second_boss = 1;
        r.boss_stage = 0;
        r.current_room_type = MPT_BOSS;
        start_run_combat(r, 9, 0);
        r.combat.player.powers.set(PowerId::THE_HUNT_POWER, 1);
        r.combat.enemies[0].hp = 1;
        r.combat.player.hand.count = 0;
        r.combat.player.hand.push_back(mk_card(CardId::STRIKE_SILENT));
        r.combat.player.energy = 3;
        (void)run_step_ext(r, play_act(0));
        CHECK(r.phase == PHASE_CARD_REWARD, "Act 3 Boss 1 with TheHunt opened extra card reward");
        CHECK(r.num_card_offers > 0, "Extra card reward populated");
    }
    return true;
}

// ============================================================================
// P1-8 & P1-9: Goopy per-deck_slot tracking & EntropyPower interactive transform
// ============================================================================
static bool test_p1_8_9_goopy_and_entropy() {
    // 8. Goopy per-deck_slot: playing a Nightmare clone of Goopy Defend MUST NOT
    //    increment unplayed master-deck Defends, while playing real deck_slot=0 DOES!
    {
        RunState r{};
        run_reset(r, 7200ULL, 10, 0.0f, CHAR_SILENT);
        r.deck_count = 2;
        r.deck[0] = {CardId::DEFEND_SILENT, 0, static_cast<uint8_t>(EnchantId::GOOPY), 1, 0, 0};
        r.deck[1] = {CardId::DEFEND_SILENT, 0, static_cast<uint8_t>(EnchantId::GOOPY), 1, 0, 0};
        start_run_combat(r, 9, 0);
        r.combat.player.hand.count = 0;
        r.combat.player.draw.count = 0;
        r.combat.player.discard.count = 0;
        CardInstance real0 = mk_card(CardId::DEFEND_SILENT, false, static_cast<uint8_t>(EnchantId::GOOPY), 1, 0);
        CardInstance real1 = mk_card(CardId::DEFEND_SILENT, false, static_cast<uint8_t>(EnchantId::GOOPY), 1, 1);
        CardInstance clone = mk_card(CardId::DEFEND_SILENT, false, static_cast<uint8_t>(EnchantId::GOOPY), 1, 0xFF);
        r.combat.player.hand.push_back(real0);
        r.combat.player.hand.push_back(clone);
        r.combat.player.draw.push_back(real1);
        r.combat.player.energy = 10;

        CHECK(step_combat_env_action(r.combat, play_act(0)), "Play real Goopy Defend (deck_slot=0)");
        CHECK(step_combat_env_action(r.combat, play_act(0)), "Play cloned Goopy Defend (deck_slot=0xFF)");
        sync_combat_to_run_counters(r);
        CHECK(r.deck[0].enchant_amt == 2, "Played master deck[0] Goopy incremented to 2");
        CHECK(r.deck[1].enchant_amt == 1, "Unplayed master deck[1] Goopy stayed at 1 (no clone leakage!)");
    }

    // 9. EntropyPower opens interactive CHOICE_ENTROPY_HAND and preserves card pools!
    {
        CombatState s{};
        init_sandbox_combat(s, CHAR_SILENT,
                            {},
                            {mk_card(CardId::SHIV),
                             mk_card(CardId::INJURY),
                             mk_card(CardId::BURN),
                             mk_card(CardId::STRIKE_SILENT),
                             mk_card(CardId::DEFEND_SILENT)},
                            1, 100);
        s.player.turn_num = 1;
        s.player.powers.set(PowerId::ENTROPY_POWER, 4);
        s.player.is_player_turn = 0;
        begin_player_turn(s, false);

        CHECK(s.choice.mode == CHOICE_ENTROPY_HAND, "EntropyPower opened CHOICE_ENTROPY_HAND");
        CHECK(s.choice.pending_draw == 4, "EntropyPower requests 4 transforms");

        CardId orig[4];
        for (int i = 0; i < 4; ++i) orig[i] = s.player.hand.cards[i].id;
        for (int i = 0; i < 4; ++i) {
            CHECK(step_choice_action(s, i), "Entropy transform choice");
        }
        CHECK(s.choice.mode == CHOICE_NONE, "Entropy choice finished");
        auto is_in_silent_pool = [](CardId id) {
            for (int k = 0; k < kNumSilentCards; ++k) if (kAllSilentCards[k] == id) return true;
            return false;
        };
        for (int i = 0; i < 4; ++i) {
            CardId res = s.player.hand.cards[i].id;
            const auto& rm = get_card_meta(res);
            if (orig[i] == CardId::SHIV) {
                CHECK(is_draft_colorless_card(res),
                      "Shiv transformed into Colorless pool");
            } else if (orig[i] == CardId::INJURY) {
                CHECK(rm.type == CT_CURSE && res != CardId::INJURY, "Injury transformed into Curse pool");
            } else if (orig[i] == CardId::BURN) {
                CHECK(rm.type == CT_STATUS && res != CardId::BURN, "Burn transformed into Status pool");
            } else if (orig[i] == CardId::STRIKE_SILENT || orig[i] == CardId::DEFEND_SILENT) {
                CHECK(is_in_silent_pool(res) && res != orig[i], "Silent card transformed into Silent pool");
            }
        }
    }
    return true;
}

// ============================================================================
// P1-11: Lethal solver TheHunt preference & step_used_nondet_rng mid-step spawns
// ============================================================================
static bool test_p1_11_search_and_determinize() {
    // 11a. Lethal solver prefers playing THE_HUNT for lethal over plain Strike+
    {
        RunState r{};
        run_reset(r, 7300ULL, 10, 0.0f, CHAR_SILENT);
        r.phase = PHASE_COMBAT;
        init_sandbox_combat(r.combat, CHAR_SILENT,
                            {mk_card(CardId::STRIKE_SILENT, true), // 9 dmg, 1 energy
                             mk_card(CardId::THE_HUNT)},           // 10 dmg, 1 energy, +1 THE_HUNT_POWER
                            {}, 1, 8, 3);
        int32_t act = solve_deterministic_lethal_1turn(r, 128, 6);
        CHECK(act == play_act(1, 0), "Lethal solver picks THE_HUNT (hand[1]) over Strike+ for Fatal bonus");
    }

    // 11b. step_used_nondet_rng detects mid-step enemy spawn (alive_before=1 -> alive_after=2)
    {
        CombatState prev{}, next{};
        init_sandbox_combat(prev, CHAR_SILENT, {}, {}, 1, 100);
        next = prev;
        next.num_enemies = 2;
        next.enemies[1].alive = 1;
        next.enemies[1].hp = 50;
        next.enemies[1].max_hp = 50;
        next.target_rng.next_int(2);
        CHECK(step_used_nondet_rng(prev, next, 1),
              "step_used_nondet_rng flags target_rng consumption when enemy spawned mid-step");
    }
    return true;
}

// ============================================================================
// P1-12/13 & Macro P2s: Interactive Ancients & Events + Transform/Relic fixes
// ============================================================================
static bool test_macro_interactive_and_relics() {
    // M1. ScrollBoxes (Neow): 2 disjoint 3-card bundles (6 distinct cards, 2C+1U each)
    {
        RunState r{};
        run_reset(r, 8001ULL, 10, 0.0f, CHAR_SILENT);
        int base_dc = r.deck_count;
        run_obtain_relic(r, find_cat_idx(RelicId::SCROLL_BOXES));
        advance_after_rewards(r);
        CHECK(r.phase == PHASE_EVENT && r.cur_event_id == 61, "ScrollBoxes opened interactive 2-bundle event");
        CHECK(r.num_event_opts == 2, "ScrollBoxes has 2 bundle options");
        std::set<uint16_t> seen;
        for (int b = 0; b < 2; ++b) {
            CHECK(r.event_opts[b].effect_kind == EVFX_SCROLL_BUNDLE, "Bundle uses EVFX_SCROLL_BUNDLE");
            for (int k = 0; k < 3; ++k) seen.insert(static_cast<uint16_t>(r.scroll_box_bundles[b][k]));
        }
        CHECK(seen.size() == 6, "ScrollBoxes generated 6 distinct cards across 2 disjoint bundles");
        ObsScratch obs{};
        obs.encode(r);
        CHECK(obs.cand_mask[0] == 1 && obs.cand_mask[1] == 1, "Obs encodes both ScrollBoxes bundle choices");
        run_step_ext(r, E2E_ACT_OPT_START + 1);
        CHECK(r.deck_count == base_dc + 3, "Picking bundle 1 adds all 3 cards to deck");
    }

    // M2. PaelsTooth: interactively selects 5 removable+upgradable cards -> stored & returned 1/combat upgraded
    {
        RunState r{};
        run_reset(r, 8002ULL, 10, 0.0f, CHAR_SILENT);
        int base_dc = r.deck_count;
        run_obtain_relic(r, find_cat_idx(RelicId::PAELS_TOOTH));
        advance_after_rewards(r);
        CHECK(r.phase == PHASE_DECK_SELECT && r.deck_sel_purpose == DSEL_PAELS_TOOTH,
              "PaelsTooth opened interactive DSEL_PAELS_TOOTH");
        CHECK(r.deck_sel_remaining == 5, "PaelsTooth asks for 5 cards");
        for (int k = 0; k < 5; ++k) {
            CHECK(r.phase == PHASE_DECK_SELECT, "Still in DSEL_PAELS_TOOTH");
            run_step_ext(r, ACT_EXT_DECK_START + 0);
        }
        CHECK(r.paels_tooth_count == 5, "PaelsTooth stored 5 chosen cards");
        CHECK(r.deck_count == base_dc - 5, "5 cards removed from master deck while stored");
    }

    // M3. LeadPaperweight: cancelable CardSelectCmd (select_mode==2 -> NO SilverCrucible/Driftwood)
    {
        RunState r{};
        run_reset(r, 8003ULL, 10, 0.0f, CHAR_SILENT);
        r.macro_relic_mask |= MRF_DRIFTWOOD;
        run_obtain_relic(r, find_cat_idx(RelicId::LEAD_PAPERWEIGHT));
        advance_after_rewards(r);
        CHECK(r.phase == PHASE_CARD_REWARD && r.card_reward_is_select == 2,
              "LeadPaperweight sets card_reward_is_select == 2 (cancelable CardSelectCmd)");
        CHECK(r.card_reward_can_reroll == 0, "LeadPaperweight does NOT trigger Driftwood reroll");
        ObsScratch obs{};
        obs.encode(r);
        bool has_skip = false;
        for (int c = 0; c < OBS_MAX_CANDS; ++c)
            if (obs.cand_mask[c] && obs.cand_env_act_id[c] == E2E_ACT_OPT_START + 4) has_skip = true;
        CHECK(has_skip, "LeadPaperweight allows Skip");
    }

    // M4. RoomFullOfCheese (id=40) Gorge: 8 distinct Commons pick-2 without repeats, mandatory (no Skip)
    {
        RunState r{};
        run_reset(r, 8004ULL, 10, 0.0f, CHAR_SILENT);
        r.act = 1;
        r.seen_events_mask = ~(1ULL << 40);
        enter_event_room(r);
        CHECK(r.cur_event_id == 40, "Entered RoomFullOfCheese (id=40)");
        int base_dc = r.deck_count;
        run_step_ext(r, E2E_ACT_OPT_START + 1); // Gorge (opt 0 = Search, opt 1 = Gorge)
        CHECK(r.phase == PHASE_CARD_REWARD && r.num_card_offers == 8,
              "RoomFullOfCheese Gorge offers 8 distinct Commons");
        CHECK(r.card_reward_picks_left == 2 && r.card_reward_is_select == 1,
              "RoomFullOfCheese Gorge requires 2 mandatory picks");
        std::set<uint16_t> offered;
        for (int i = 0; i < 8; ++i) offered.insert(static_cast<uint16_t>(r.card_offers[i].id));
        CHECK(offered.size() == 8, "All 8 RoomFullOfCheese offers are distinct");
        ObsScratch obs{};
        obs.encode(r);
        bool has_opt7 = false, has_skip = false;
        for (int c = 0; c < OBS_MAX_CANDS; ++c) {
            if (!obs.cand_mask[c]) continue;
            if (obs.cand_env_act_id[c] == ACT_EXT_CARD_TAKE_START + 7) has_opt7 = true;
            if (obs.cand_env_act_id[c] == E2E_ACT_OPT_START + 4) has_skip = true;
        }
        CHECK(has_opt7, "Obs exposes 8th card reward option (ACT_EXT_CARD_TAKE_START + 7)");
        CHECK(!has_skip, "RoomFullOfCheese Gorge disables Skip");
        run_step_ext(r, ACT_EXT_CARD_TAKE_START + 7);
        CHECK(r.phase == PHASE_CARD_REWARD && r.num_card_offers == 7 && r.card_reward_picks_left == 1,
              "After 1st pick: 7 remaining offers and 1 pick left");
        run_step_ext(r, ACT_EXT_CARD_TAKE_START + 0);
        CHECK(r.deck_count == base_dc + 2, "Picked 2 distinct Commons cleanly");
    }

    // M5. BrainLeech (id=36) Share Knowledge: 5 distinct cards pick-1, mandatory
    {
        RunState r{};
        run_reset(r, 8005ULL, 10, 0.0f, CHAR_SILENT);
        r.act = 1;
        r.seen_events_mask = ~(1ULL << 36);
        enter_event_room(r);
        CHECK(r.cur_event_id == 36, "Entered BrainLeech (id=36)");
        run_step_ext(r, E2E_ACT_OPT_START + 0); // Share Knowledge
        CHECK(r.phase == PHASE_CARD_REWARD && r.num_card_offers == 5 && r.card_reward_is_select == 1,
              "BrainLeech Share Knowledge offers 5 distinct cards pick-1");
        std::set<uint16_t> s5;
        for (int i = 0; i < 5; ++i) s5.insert(static_cast<uint16_t>(r.card_offers[i].id));
        CHECK(s5.size() == 5, "All 5 BrainLeech offers are distinct");
    }

    // M6. WoodCarvings (id=12) Bird: interactive DSEL_WOOD_CARVING
    {
        RunState r{};
        run_reset(r, 8006ULL, 10, 0.0f, CHAR_SILENT);
        r.act = 1;
        r.biome = BIOME_OVERGROWTH;
        r.seen_events_mask = ~(1ULL << 12);
        enter_event_room(r);
        CHECK(r.cur_event_id == 12, "Entered WoodCarvings (id=12)");
        run_step_ext(r, E2E_ACT_OPT_START + 0); // Bird -> Peck
        CHECK(r.phase == PHASE_DECK_SELECT && r.deck_sel_purpose == DSEL_WOOD_CARVING,
              "WoodCarvings opened interactive DSEL_WOOD_CARVING");
        run_step_ext(r, ACT_EXT_DECK_START + 0);
        bool has_peck = false;
        for (int i = 0; i < r.deck_count; ++i) if (r.deck[i].id == CardId::PECK) has_peck = true;
        CHECK(has_peck, "WoodCarvings transformed selected Basic card into Peck");
    }

    // M7. Amalgamator (id=22): interactive DSEL_AMALGAMATE_STRIKE preserves upgraded Strike!
    {
        RunState r{};
        run_reset(r, 8007ULL, 10, 0.0f, CHAR_SILENT);
        r.act = 2;
        r.biome = BIOME_HIVE;
        r.seen_events_mask = ~(1ULL << 22);
        r.deck[0].upgraded = 1;
        enter_event_room(r);
        CHECK(r.cur_event_id == 22, "Entered Amalgamator (id=22)");
        run_step_ext(r, E2E_ACT_OPT_START + 0); // Combine 2 Basic Strikes
        CHECK(r.phase == PHASE_DECK_SELECT && r.deck_sel_purpose == DSEL_AMALGAMATE_STRIKE && r.deck_sel_remaining == 2,
              "Amalgamator opened interactive DSEL_AMALGAMATE_STRIKE (2 picks)");
        int unupg_grp = -1;
        for (int g = 0; g < r.num_deck_groups; ++g) {
            if (r.deck_groups[g].upgraded == 0) { unupg_grp = g; break; }
        }
        CHECK(unupg_grp >= 0, "Found unupgraded Strike group");
        run_step_ext(r, ACT_EXT_DECK_START + unupg_grp);
        unupg_grp = -1;
        for (int g = 0; g < r.num_deck_groups; ++g) {
            if (r.deck_groups[g].upgraded == 0) { unupg_grp = g; break; }
        }
        CHECK(unupg_grp >= 0, "Found unupgraded Strike group for 2nd pick");
        run_step_ext(r, ACT_EXT_DECK_START + unupg_grp);
        bool kept_upg_strike = false, got_ult = false;
        for (int i = 0; i < r.deck_count; ++i) {
            if (r.deck[i].id == CardId::STRIKE_SILENT && r.deck[i].upgraded) kept_upg_strike = true;
            if (r.deck[i].id == CardId::ULTIMATE_STRIKE) got_ult = true;
        }
        CHECK(kept_upg_strike && got_ult, "Amalgamator preserved upgraded Strike and granted UltimateStrike");
    }

    // M8. AlchemicalCoffer 6+ slots + 4 distinct potions + combat potion slot 5 action (ACT_EXT_COMBAT_POT_START)
    {
        RunState r{};
        run_reset(r, 8008ULL, 10, 0.0f, CHAR_SILENT);
        run_obtain_relic(r, find_cat_idx(RelicId::POTION_BELT));       // 2 -> 4 (+2)
        run_obtain_relic(r, find_cat_idx(RelicId::ALCHEMICAL_COFFER)); // 4 -> 8 slots (+4) + 4 distinct potions!
        CHECK(r.potion_slots == 8, "PotionBelt + AlchemicalCoffer reaches 8 slots on A10");
        std::set<uint16_t> pots;
        for (int i = 0; i < r.potion_slots; ++i)
            if (r.potions[i] != PotionId::NONE) pots.insert(static_cast<uint16_t>(r.potions[i]));
        CHECK(pots.size() == 4, "AlchemicalCoffer granted 4 distinct potions");

        r.potions[5] = PotionId::FIRE_POTION;
        run_recount_potions(r);
        start_run_combat(r, 9, 0);
        int hp0 = r.combat.enemies[0].hp;
        ObsScratch obs{};
        obs.encode(r);
        bool has_slot5 = false;
        for (int c = 0; c < OBS_MAX_CANDS; ++c)
            if (obs.cand_mask[c] && obs.cand_env_act_id[c] == ACT_EXT_COMBAT_POT_START + 0) has_slot5 = true;
        CHECK(has_slot5, "Obs exposes combat potion slot 5 via ACT_EXT_COMBAT_POT_START");
        run_step_ext(r, ACT_EXT_COMBAT_POT_START + 0);
        CHECK(r.combat.enemies[0].hp == hp0 - 20 && r.combat.player.potions[5] == PotionId::NONE,
              "Using FirePotion in slot 5 deals 20 damage and empties slot 5");
    }

    // M9. LeafyPoultice forward scan + ArchaicTooth transform hooks (BingBong + LuckyFysh)
    {
        RunState r{};
        run_reset(r, 8009ULL, 10, 0.0f, CHAR_SILENT);
        r.deck[0].upgraded = 1; // FIRST Strike is upgraded -> forward scan MUST transform deck[0] (removing it from deck)!
        run_obtain_relic(r, find_cat_idx(RelicId::LEAFY_POULTICE));
        bool any_upg_strike = false;
        for (int i = 0; i < r.deck_count; ++i)
            if (r.deck[i].id == CardId::STRIKE_SILENT && r.deck[i].upgraded) any_upg_strike = true;
        CHECK(!any_upg_strike, "LeafyPoultice transformed FIRST Basic Strike (upgraded deck[0] gone)");

        RunState r2{};
        run_reset(r2, 8010ULL, 10, 0.0f, CHAR_SILENT);
        run_obtain_relic(r2, find_cat_idx(RelicId::LUCKY_FYSH));
        run_obtain_relic(r2, kCatIdx_BING_BONG);
        int g0 = r2.gold;
        int dc0 = r2.deck_count;
        run_obtain_relic(r2, find_cat_idx(RelicId::ARCHAIC_TOOTH));
        int n_suppress = 0;
        for (int i = 0; i < r2.deck_count; ++i) if (r2.deck[i].id == CardId::SUPPRESS) n_suppress++;
        CHECK(n_suppress == 2 && r2.deck_count == dc0 + 1 && r2.gold == g0 + 30,
              "ArchaicTooth runs full transform hooks (BingBong duplicate + LuckyFysh gold)");
    }

    // M10. CORRUPTION & BREAK_ID transform into Colorless pool + 18-curse transform pool
    {
        RunState r{};
        run_reset(r, 8011ULL, 10, 0.0f, CHAR_IRONCLAD);
        MasterCard mc_cor = {CardId::CORRUPTION, 0, 0, 0, 0, 0};
        MasterCard mc_brk = {CardId::BREAK_ID, 0, 0, 0, 0, 0};
        CardId res_cor = roll_transformed_card(mc_cor, r.reward_rng, CHAR_IRONCLAD);
        CardId res_brk = roll_transformed_card(mc_brk, r.reward_rng, CHAR_IRONCLAD);
        CHECK(is_draft_colorless_card(res_cor), "CORRUPTION transforms into Colorless pool");
        CHECK(is_draft_colorless_card(res_brk), "BREAK_ID transforms into Colorless pool");

        // Verify all 18 CurseCardPool curses appear when transforming Injury
        MasterCard mc_inj = {CardId::INJURY, 0, 0, 0, 0, 0};
        std::set<uint16_t> seen_curses;
        for (int i = 0; i < 400; ++i) {
            seen_curses.insert(static_cast<uint16_t>(roll_transformed_card(mc_inj, r.reward_rng, CHAR_IRONCLAD)));
        }
        CHECK(seen_curses.size() == 17, "Curse transform spans all 17 other curses (18-curse pool)");
    }
    return true;
}

// ============================================================================
// P2 Combat Mechanics: PreciseCut unclamped base, 0-hit Finisher/Skewer Vigor,
//                      KnifeTrap Axebot fizzle & depth guard, Sly veto,
//                      EchoingSlash Thorns death stop, DodgeAndRoll clamp
// ============================================================================
static bool test_p2_combat_edge_cases() {
    // PreciseCut: base dmg = 13 - 2*(hand_size_after_play) unclamped -> +Str still works!
    {
        CombatState s{};
        std::vector<CardInstance> hand;
        hand.push_back(mk_card(CardId::PRECISE_CUT));
        for (int i = 0; i < 8; ++i) hand.push_back(mk_card(CardId::DEFEND_SILENT));
        init_sandbox_combat(s, CHAR_SILENT, hand, {}, 1, 100);
        s.player.powers.set(PowerId::STRENGTH_POWER, 5);
        CHECK(step_combat_env_action(s, play_act(0)), "Play PreciseCut with 8 other cards and +5 Str");
        CHECK(s.enemies[0].hp == 98, "PreciseCut unclamped base (-3 + 5 = 2 dmg)");
    }

    // 0-hit Finisher and X=0 Skewer still consume VigorPower!
    {
        CombatState s{};
        init_sandbox_combat(s, CHAR_SILENT, {mk_card(CardId::FINISHER), mk_card(CardId::SKEWER)}, {}, 1, 100, 1);
        s.player.powers.set(PowerId::VIGOR_POWER, 8);
        CHECK(step_combat_env_action(s, play_act(0)), "Play 0-hit Finisher");
        CHECK(s.player.powers.get(PowerId::VIGOR_POWER) == 0, "0-hit Finisher consumed VigorPower");
        CHECK(s.enemies[0].hp == 100, "0-hit Finisher dealt 0 dmg");

        s.player.powers.set(PowerId::VIGOR_POWER, 8);
        s.player.energy = 0;
        CHECK(step_combat_env_action(s, play_act(0)), "Play X=0 Skewer");
        CHECK(s.player.powers.get(PowerId::VIGOR_POWER) == 0, "X=0 Skewer consumed VigorPower");
    }

    // KnifeTrap fizzles remaining Shivs onto dead original Axebot: replacement Axebot takes 0 dmg
    // AND fizzled INKY Shiv does NOT apply Weak to replacement Axebot, while ALL 3 Shivs still trigger Afterimage (+4 Block)!
    {
        CombatState s{};
        init_sandbox_combat(s, CHAR_SILENT, {mk_card(CardId::KNIFE_TRAP)}, {}, 1, 40);
        s.player.powers.set(PowerId::AFTERIMAGE_POWER, 1);
        s.enemies[0].id = MonsterId::AXEBOT;
        s.enemies[0].hp = 4;
        s.enemies[0].max_hp = 40;
        s.enemies[0].powers.set(PowerId::STOCK_POWER, 1);
        for (int i = 0; i < 3; ++i) {
            CardInstance sh = mk_card(CardId::SHIV, false, static_cast<uint8_t>(EnchantId::INKY), 1);
            sh.sort_key = static_cast<uint16_t>(50 + i);
            s.player.exhaust.push_back(sh);
        }
        CHECK(step_combat_env_action(s, play_act(0)), "Play KnifeTrap on 4 HP Axebot with Stock(1)");
        CHECK(s.enemies[0].alive && s.enemies[0].hp == s.enemies[0].max_hp && s.player.exhaust.count == 3,
              "Remaining KnifeTrap Shivs fizzled without hitting replacement Axebot");
        CHECK(s.enemies[0].powers.get(PowerId::WEAK_POWER) == 0,
              "Fizzled INKY KnifeTrap Shivs did NOT apply Weak to replacement Axebot");
        CHECK(s.player.block == 4, "Fizzled KnifeTrap Shivs still fired Afterimage for all 3 Shivs + KnifeTrap (4 Block)");
    }

    // Sly vetoed by VelvetChoker does NOT increment sly_triggered_turn or advance target_rng,
    // and Sly Goopy card exhausts cleanly!
    {
        CombatState s{};
        CardInstance sly_strike = mk_card(CardId::STRIKE_SILENT);
        sly_strike.enchant_flags |= CEF_SLY_TURN;
        CardInstance sly_goopy = mk_card(CardId::DEFEND_SILENT, false, static_cast<uint8_t>(EnchantId::GOOPY), 1);
        sly_goopy.enchant_flags |= CEF_SLY_TURN;
        init_sandbox_combat(s, CHAR_SILENT,
                            {mk_card(CardId::SURVIVOR), sly_strike, sly_goopy}, {}, 2, 100);
        s.player.relic_mask2 |= RF2_VELVET_CHOKER;
        s.player.cards_played_turn = 5; // Survivor is 6th card -> Sly Strike is vetoed!
        uint64_t trng0 = s.target_rng.s0;
        CHECK(step_combat_env_action(s, play_act(0)), "Play 6th card Survivor under VelvetChoker");
        CHECK(step_choice_action(s, 0), "Discard Sly Strike (vetoed)");
        CHECK(s.player.sly_triggered_turn == 0, "Vetoed Sly did NOT increment sly_triggered_turn");
        CHECK(s.target_rng.s0 == trng0, "Vetoed Sly did NOT consume target_rng");

        // Remove VelvetChoker and play Survivor with only sly_goopy left -> auto-discards & auto-plays sly_goopy -> must exhaust!
        s.player.relic_mask2 &= ~RF2_VELVET_CHOKER;
        s.player.hand.push_back(mk_card(CardId::SURVIVOR));
        CHECK(step_combat_env_action(s, play_act(1)), "Play Survivor (auto-discards Sly Goopy Defend)");
        bool goopy_exhausted = false;
        for (int i = 0; i < s.player.exhaust.count; ++i)
            if (s.player.exhaust.cards[i].enchant_id == static_cast<uint8_t>(EnchantId::GOOPY))
                goopy_exhausted = true;
        CHECK(goopy_exhausted, "Auto-played Sly Goopy card went to Exhaust (not Discard)");
    }

    // EchoingSlash stops immediately if player dies to Thorns on enemy 0
    {
        CombatState s{};
        init_sandbox_combat(s, CHAR_SILENT, {mk_card(CardId::ECHOING_SLASH)}, {}, 2, 100);
        s.player.hp = 5;
        s.enemies[0].hp = 5;
        s.enemies[0].powers.set(PowerId::THORNS_POWER, 10);
        CHECK(step_combat_env_action(s, play_act(0)), "Play EchoingSlash into lethal Thorns");
        CHECK(s.player.hp <= 0 && s.done && !s.won, "Player died to Thorns");
        CHECK(s.enemies[1].hp == 100, "EchoingSlash stopped before hitting enemy 1 after player death");
    }

    // DodgeAndRoll next-turn block clamped to 9999 under massive Shadowmeld + Dex
    {
        CombatState s{};
        init_sandbox_combat(s, CHAR_SILENT, {mk_card(CardId::DODGE_AND_ROLL)}, {}, 1, 100);
        s.player.powers.set(PowerId::DEXTERITY_POWER, 10);
        s.player.powers.set(PowerId::SHADOWMELD_POWER, 20);
        CHECK(step_combat_env_action(s, play_act(0)), "Play DodgeAndRoll with Dex(10)+Shadowmeld(20)");
        CHECK(s.player.powers.get(PowerId::BLOCK_NEXT_TURN_POWER) == 9999,
              "DodgeAndRoll BlockNextTurnPower clamped safely to 9999");
    }
    return true;
}

// ============================================================================
// 5-Agent Audit Regression Suite: Silent timing/obs/reward, RelicGrabBag,
// ThievingHopper/GremlinMerc, CubexConstruct, FurCoat, EOT Ethereal, Loops
// ============================================================================
static bool test_5agent_audit_combat_and_search() {
    // 1. skills_played_turn++ AFTER OnPlay: SmoggyPower allows Sly Skill on 1st Skill;
    //    Acrobatics drawing Pinpoint under Confused reduces Pinpoint cost by 1!
    {
        CombatState s{};
        CardInstance sly_def = mk_card(CardId::DEFEND_SILENT);
        sly_def.enchant_flags |= CEF_SLY_TURN;
        init_sandbox_combat(s, CHAR_SILENT, {mk_card(CardId::SURVIVOR), sly_def}, {}, 1, 100);
        s.player.powers.set(PowerId::SMOGGY_POWER, 1);
        CHECK(step_combat_env_action(s, play_act(0)), "Play 1st Skill Survivor under SmoggyPower");
        // Survivor gives 8 Block + Sly DefendSilent auto-plays during Survivor's OnPlay -> +5 Block = 13!
        CHECK(s.player.block == 13 && s.player.skills_played_turn == 2,
              "SmoggyPower allowed Sly Skill during 1st Skill OnPlay (block=13, skills=2)");
    }

    // 2. Rend skips PIERCING_WAIL_POWER and SHACKLING_POTION_POWER (no phantom +5/+8 dmg)
    {
        CombatState s{};
        init_sandbox_combat(s, CHAR_IRONCLAD, {mk_card(CardId::REND)}, {}, 1, 100);
        // Enemy has -6 Strength (1 debuff) + PIERCING_WAIL_POWER(6) + SHACKLING_POTION_POWER(7) -> still ONLY 1 debuff!
        s.enemies[0].powers.set(PowerId::STRENGTH_POWER, -6);
        s.enemies[0].powers.set(PowerId::PIERCING_WAIL_POWER, 6);
        s.enemies[0].powers.set(PowerId::SHACKLING_POTION_POWER, 7);
        CHECK(step_combat_env_action(s, play_act(0)), "Play Rend vs enemy with -Str + PiercingWail + Shackling");
        // Base Rend = 10 + 5*1 = 15 dmg (NOT 25!)
        CHECK(s.enemies[0].hp == 85, "Rend counted only 1 debuff (15 dmg, ignoring PiercingWail & Shackling)");
    }

    // 3. CubexConstruct starts with 13 Block; FurCoat sets mid-combat spawned enemies to 1 HP
    {
        CombatState s{};
        init_sandbox_combat(s, CHAR_SILENT, {}, {}, 0, 100);
        int ci = spawn_exact_enemy(s, MonsterId::CUBEX_CONSTRUCT, 0);
        CHECK(ci >= 0 && s.enemies[ci].block == 13, "CubexConstruct spawns with 13 starting Block");
        s.fur_coat_active = 1;
        int si = spawn_exact_enemy(s, MonsterId::WRIGGLER, 1);
        CHECK(si >= 0 && s.enemies[si].hp == 1 && s.enemies[si].max_hp > 1,
              "FurCoat sets mid-combat spawned enemy to 1 HP");
    }

    // 4. EOT Ethereal runs BEFORE Burn, CentennialPuzzle-drawn Ethereal card is NOT exhausted,
    //    AND AFF_HEXED Burn still deals 2 EOT dmg AND exhausts!
    {
        CombatState s{};
        CardInstance hex_burn = mk_card(CardId::BURN);
        hex_burn.afflictions |= AFF_HEXED;
        init_sandbox_combat(s, CHAR_IRONCLAD,
                            {hex_burn, mk_card(CardId::DAZED)},
                            {mk_card(CardId::DAZED), mk_card(CardId::DEFEND_IRONCLAD),
                             mk_card(CardId::DEFEND_IRONCLAD), mk_card(CardId::DEFEND_IRONCLAD),
                             mk_card(CardId::DEFEND_IRONCLAD), mk_card(CardId::DEFEND_IRONCLAD)},
                            1, 100);
        s.enemies[0].intent_type = INTENT_BUFF;
        s.enemies[0].intent_dmg = 0;
        s.enemies[0].intent_hits = 0;
        s.player.relic_mask |= RF_CENTENNIAL_PUZZLE;
        CHECK(step_combat_env_action(s, kActEndTurn), "End turn with Hexed Burn + Dazed + CentennialPuzzle");
        // Hexed Burn dealt 2 dmg (70->68) AND exhausted; initial Dazed exhausted (total 2);
        // 2nd Dazed drawn by CentennialPuzzle on Burn dmg MUST NOT have exhausted!
        CHECK(s.player.hp == 68 && s.player.exhaust.count == 2,
              "Hexed Burn triggered 2 dmg & exhausted; CentennialPuzzle-drawn Dazed survived!");
    }

    // 5. UnsettlingLamp only doubles debuffs on rep==0 (NOT on Burst/Duplication replays)
    {
        CombatState s{};
        init_sandbox_combat(s, CHAR_SILENT, {mk_card(CardId::DEADLY_POISON)}, {}, 1, 100);
        s.player.relic_mask2 |= RF2_UNSETTLING_LAMP;
        s.player.powers.set(PowerId::BURST_POWER, 1);
        CHECK(step_combat_env_action(s, play_act(0)), "Play Burst + DeadlyPoison with UnsettlingLamp");
        // rep 0: 5 * 2 = 10 Poison; rep 1: 5 Poison -> total 15 (NOT 20!)
        CHECK(s.enemies[0].powers.get(PowerId::POISON_POWER) == 15,
              "UnsettlingLamp doubled rep==0 only (10 + 5 = 15 Poison)");
    }

    // 6. Multi-enemy single-target Dropkick-style loop rejected by is_verified_productive_loop!
    {
        RunState ra{}, rb{};
        run_reset(ra, 8801ULL, 10, 0.0f, CHAR_IRONCLAD);
        ra.phase = PHASE_COMBAT;
        init_sandbox_combat(ra.combat, CHAR_IRONCLAD, {mk_card(CardId::STRIKE_IRONCLAD)}, {}, 2, 100);
        rb = ra;
        rb.combat.player.cards_played_turn = 1;
        rb.combat.enemies[0].hp = 92; // Only enemy 0 took dmg; enemy 1 still at 100 HP!
        LoopSigV3 sa = make_loop_sig(ra);
        LoopSigV3 sb = make_loop_sig(rb);
        CHECK(!is_verified_productive_loop(sa, sb, rb.combat),
              "Multi-enemy single-target loop rejected (cannot prove loop works on undamaged enemy 1)");
    }

    // 7. Silent 9 class relics mapped onto zero-dim-change relic_bits (Ironclad unaffected!)
    {
        RunState rs{};
        run_reset(rs, 8802ULL, 10, 0.0f, CHAR_SILENT);
        rs.silent_relic_mask = SRF_TOUGH_BANDAGES | SRF_NINJA_SCROLL;
        ObsScratch obs{};
        obs.encode(rs);
        CHECK(obs.relic_bits[28] == 1.0f && obs.relic_bits[189] == 1.0f,
              "Silent ToughBandages (bit 28) & NinjaScroll (bit 189) encoded in relic_bits");
    }

    // 8. MyShinies uses exact player_gold (not seal_gold_charges*3)
    {
        CombatState s{};
        init_sandbox_combat(s, CHAR_IRONCLAD, {mk_card(CardId::MY_SHINIES)}, {}, 1, 100);
        s.player_gold = 100; // 1 + 100/25 = 5 hits * 2 dmg = 10 dmg!
        s.player.seal_gold_charges = 0;
        CHECK(step_combat_env_action(s, play_act(0)), "Play MyShinies with 100 gold");
        CHECK(s.enemies[0].hp == 90, "MyShinies hit 5x2=10 dmg from real player_gold=100");
    }
    return true;
}

static bool test_5agent_audit_macro_and_theft() {
    // 1. RelicGrabBag seen_catalog_bits: pulled/removed relics NEVER reappear!
    {
        RunState r{};
        run_reset(r, 8901ULL, 10, 0.0f, CHAR_SILENT);
        uint16_t anchor_cat = find_cat_idx(RelicId::ANCHOR);
        run_obtain_relic(r, anchor_cat);
        run_remove_catalog_relic(r, anchor_cat);
        CHECK(!run_has_catalog_relic(r, anchor_cat), "Anchor removed from owned_catalog_bits");
        CHECK(run_has_seen_catalog_relic(r, anchor_cat), "Anchor STILL marked in seen_catalog_bits");
        uint16_t single_pool[1] = {anchor_cat};
        uint16_t pulled = pull_relic_from_pool(r, single_pool, 1, r.reward_rng);
        CHECK(pulled == 0xFFFF, "Removed relic cannot be re-pulled from RelicGrabBag");
    }

    // 2. ThievingHopper escape removes stolen master-deck card; GremlinMerc/FatGremlin escape deducts gold!
    {
        RunState r{};
        run_reset(r, 8902ULL, 10, 0.0f, CHAR_SILENT);
        r.gold = 120;
        int dc0 = r.deck_count;
        start_run_combat(r, 9, 0);
        r.combat.stolen_deck_slot = 0;
        r.combat.stolen_card_escaped = 1;
        r.combat.stolen_gold_lost = 40;
        r.combat.won = 1;
        r.combat.done = 1;
        settle_finished_combat(r);
        CHECK(r.deck_count == dc0 - 1, "ThievingHopper escape removed stolen master-deck card");
        CHECK(r.gold < 120, "GremlinMerc/FatGremlin stolen_gold_lost deducted from run gold");
    }

    // 3. Act 3 Boss 1 + TheHunt STILL grants +1.50 milestone reward when transitioning to Boss 2!
    {
        RunState r{};
        run_reset(r, 8903ULL, 10, 0.0f, CHAR_SILENT);
        r.act = 3;
        r.map.has_second_boss = 1;
        r.boss_stage = 0;
        r.current_room_type = MPT_BOSS;
        start_run_combat(r, 9, 0);
        r.combat.player.powers.set(PowerId::THE_HUNT_POWER, 1);
        r.combat.enemies[0].hp = 1;
        r.combat.player.hand.count = 0;
        r.combat.player.hand.push_back(mk_card(CardId::STRIKE_SILENT));
        r.combat.player.energy = 3;
        StepResult sr1 = run_step_ext(r, play_act(0));
        CHECK(r.phase == PHASE_CARD_REWARD, "TheHunt opened Boss 1 card reward");
        // Skip the Boss 1 card reward -> transitions to Boss 2 and MUST grant +1.50 milestone reward!
        StepResult sr2 = run_step_ext(r, E2E_ACT_OPT_START + 4);
        CHECK(r.boss_stage == 1, "Advanced to Act 3 Boss 2");
        CHECK(sr1.rew_mile + sr2.rew_mile >= 1.49f, "Act 3 Boss 1 +1.50 milestone reward preserved despite TheHunt reward");
    }

    // 4. DollysMirror blocks Quest cards (SpoilsMap / LanternKey); TouchOfOrobas replaces BurningBlood in-place!
    {
        RunState r{};
        run_reset(r, 8904ULL, 10, 0.0f, CHAR_IRONCLAD);
        r.deck_count = 2;
        r.deck[0] = {CardId::SPOILS_MAP, 0, 0, 0, 0, 0};
        r.deck[1] = {CardId::LANTERN_KEY, 0, 0, 0, 0, 0};
        bool any_dup = build_deck_select_groups(r, DSEL_DUPLICATE, 0);
        CHECK(!any_dup, "DollysMirror blocks duplicating Quest cards (SpoilsMap, LanternKey)");

        run_obtain_relic(r, find_cat_idx(RelicId::BLACK_BLOOD));
        bool has_old_bb = false, has_black_b = false;
        for (int i = 0; i < r.num_relics; ++i) {
            if (r.relic_ids[i] == RelicId::BURNING_BLOOD) has_old_bb = true;
            if (r.relic_ids[i] == RelicId::BLACK_BLOOD) has_black_b = true;
        }
        CHECK(!has_old_bb && has_black_b, "BlackBlood replaced BurningBlood in-place in r.relic_ids");
    }

    // 5. WhiteStar resets card_rare_offset pity
    {
        RunState r{};
        run_reset(r, 8905ULL, 10, 0.0f, CHAR_SILENT);
        r.card_rare_offset = 0.25f;
        r.extra_rare_card_rewards = 1;
        advance_after_rewards(r);
        CHECK(std::fabs(r.card_rare_offset - Sts2MacroConstants::kBaseRareOff) < 1e-5f,
              "WhiteStar rare reward reset card_rare_offset pity");
    }
    return true;
}

// ============================================================================
// Silent Pre-Flight Audit Regression Tests
// ============================================================================
static bool test_silent_preflight_fixes() {
    // 1. Enemy turn-start 3-pass split: Kaiser Crab CrabRage +99 Block survives Poison death of enemy 0!
    {
        CombatState s{};
        init_sandbox_combat(s, CHAR_SILENT, {mk_card(CardId::DEFEND_SILENT)},
                            {mk_card(CardId::STRIKE_SILENT), mk_card(CardId::STRIKE_SILENT),
                             mk_card(CardId::STRIKE_SILENT), mk_card(CardId::STRIKE_SILENT),
                             mk_card(CardId::STRIKE_SILENT)}, 2, 100);
        s.enemies[0].hp = 5;
        s.enemies[0].powers.set(PowerId::POISON_POWER, 6);
        s.enemies[1].hp = 100;
        s.enemies[1].block = 10; // stale block from previous turn -> MUST be cleared in Pass 1
        s.enemies[1].powers.set(PowerId::CRAB_RAGE_POWER, 1);
        s.enemies[1].intent_type = INTENT_BUFF;
        s.enemies[1].intent_dmg = 0;
        s.enemies[1].intent_hits = 0;

        CHECK(step_combat_env_action(s, kActEndTurn), "End turn with Poison killing enemy 0");
        CHECK(!s.enemies[0].alive, "Enemy 0 died to Poison in Pass 2");
        CHECK(s.enemies[1].alive, "Enemy 1 survived");
        CHECK(s.enemies[1].powers.get(PowerId::STRENGTH_POWER) >= 6, "CrabRage granted +6 Strength");
        CHECK(s.enemies[1].block == 99, "CrabRage +99 Block survived (not wiped by same-loop block clear)");
    }

    // 2. Lethal DaggerThrow must NOT draw or auto-discard remaining Sly Corrupted card after winning!
    {
        CombatState s{};
        CardInstance sly_corr = mk_card(CardId::STRIKE_SILENT);
        sly_corr.enchant_id = static_cast<uint8_t>(EnchantId::CORRUPTED);
        sly_corr.enchant_flags |= CEF_SLY_TURN;
        init_sandbox_combat(s, CHAR_SILENT, {mk_card(CardId::DAGGER_THROW), sly_corr},
                            {mk_card(CardId::DEFEND_SILENT)}, 1, 5);
        s.player.hp = 50;
        CHECK(step_combat_env_action(s, play_act(0, 0)), "Play lethal DaggerThrow");
        CHECK(s.done && s.won, "Combat ended immediately on DaggerThrow kill");
        CHECK(s.player.hp == 50, "No post-win HP loss from auto-discarded Sly Corrupted card");
        CHECK(s.player.draw.count == 1, "No post-win card draw after lethal DaggerThrow");
    }

    // 3. Nightmare queued card identity visible in obs via non-actionable TOK_OFFER (f[6]=0, f[13]=1)
    {
        auto build_nm_state = [](CardId cid, bool upg) {
            RunState r{};
            run_reset(r, 9913ULL, 10, 0.0f, CHAR_SILENT);
            r.phase = PHASE_COMBAT;
            init_sandbox_combat(r.combat, CHAR_SILENT, {mk_card(CardId::DEFEND_SILENT)}, {}, 1, 50);
            r.combat.player.nightmare_count = 1;
            r.combat.player.nightmare_slots[0].card = mk_card(cid, upg);
            r.combat.player.nightmare_slots[0].copies = 3;
            return r;
        };
        RunState r_wf = build_nm_state(CardId::WRAITH_FORM, true);
        RunState r_st = build_nm_state(CardId::STRIKE_SILENT, false);
        ObsScratch bw{}, bs{};
        bw.encode(r_wf);
        bs.encode(r_st);
        bool found_wf = false, found_st = false;
        for (int ti = 0; ti < OBS_MAX_ACTIVE; ++ti) {
            if (bw.act_types[ti] == static_cast<int32_t>(TOK_OFFER) &&
                bw.act_eids[ti] == ent_card(CardId::WRAITH_FORM) &&
                bw.act_feats[ti * OBS_TOKEN_F + 6] == 0.0f &&
                bw.act_feats[ti * OBS_TOKEN_F + 13] == 1.0f &&
                std::fabs(bw.act_feats[ti * OBS_TOKEN_F + 1] - 0.5f) < 1e-5f) {
                found_wf = true;
            }
            if (bs.act_types[ti] == static_cast<int32_t>(TOK_OFFER) &&
                bs.act_eids[ti] == ent_card(CardId::STRIKE_SILENT) &&
                bs.act_feats[ti * OBS_TOKEN_F + 6] == 0.0f &&
                bs.act_feats[ti * OBS_TOKEN_F + 13] == 1.0f) {
                found_st = true;
            }
        }
        CHECK(found_wf, "Nightmare(WraithForm+) emitted dedicated TOK_OFFER with ent_card(WRAITH_FORM)");
        CHECK(found_st, "Nightmare(StrikeSilent) emitted dedicated TOK_OFFER with ent_card(STRIKE_SILENT)");
    }

    // 4. Outbreak & KnifeTrap 1-ply consequence preview in cand_feats
    {
        RunState r{};
        run_reset(r, 9914ULL, 10, 0.0f, CHAR_SILENT);
        r.phase = PHASE_COMBAT;
        init_sandbox_combat(r.combat, CHAR_SILENT,
                            {mk_card(CardId::OUTBREAK, false), mk_card(CardId::KNIFE_TRAP, true)}, {}, 1, 10);
        r.combat.player.energy = 5;
        r.combat.player.silent_relic_mask |= SRF_SNECKO_SKULL; // Outbreak applies 9+1=10 Poison -> kills 10 HP through 20 Block!
        r.combat.enemies[0].block = 20;
        r.combat.enemies[0].hp = 10;
        r.combat.enemies[0].intent_type = INTENT_ATTACK;
        r.combat.enemies[0].intent_dmg = 15;
        r.combat.enemies[0].intent_hits = 1;
        // Also put 3 Shivs in Exhaust + Accuracy(4) -> KnifeTrap+ deals 3*(6+4)=30 raw -> 10 HP through 20 Block -> kills!
        r.combat.player.powers.set(PowerId::ACCURACY_POWER, 4);
        for (int k = 0; k < 3; ++k) r.combat.player.exhaust.push_back(mk_card(CardId::SHIV));

        ObsScratch b{};
        b.encode(r);
        int ob_ci = -1, kt_ci = -1;
        for (int ci = 0; ci < OBS_MAX_CANDS; ++ci) {
            if (!b.cand_mask[ci]) continue;
            if (b.cand_env_act_id[ci] == play_act(0, 0)) ob_ci = ci;
            if (b.cand_env_act_id[ci] == play_act(1, 0)) kt_ci = ci;
        }
        CHECK(ob_ci >= 0, "Found Outbreak candidate");
        CHECK(kt_ci >= 0, "Found KnifeTrap+ candidate");
        // Outbreak: 10 unblockable Poison dmg, kills_target=1, kills_all=1, inc_reduction=15/30=0.5
        CHECK(std::fabs(b.cand_feats[ob_ci * OBS_CAND_F + 0] - (10.0f / 30.0f)) < 1e-4f, "Outbreak 1-ply total_dmg == 10");
        CHECK(std::fabs(b.cand_feats[ob_ci * OBS_CAND_F + 1] - (10.0f / 30.0f)) < 1e-4f, "Outbreak 1-ply hp_dmg == 10 (ignores Block)");
        CHECK(b.cand_feats[ob_ci * OBS_CAND_F + 2] == 1.0f && b.cand_feats[ob_ci * OBS_CAND_F + 3] == 1.0f, "Outbreak 1-ply kills_target & kills_all == 1");
        CHECK(std::fabs(b.cand_feats[ob_ci * OBS_CAND_F + 4] - 0.5f) < 1e-4f, "Outbreak 1-ply inc_reduction == 15");
        // KnifeTrap+: 3*(6+4)=30 total dmg, 10 hp dmg through 20 block, kills_target=1, kills_all=1
        CHECK(std::fabs(b.cand_feats[kt_ci * OBS_CAND_F + 0] - 1.0f) < 1e-4f, "KnifeTrap+ 1-ply total_dmg == 30");
        CHECK(std::fabs(b.cand_feats[kt_ci * OBS_CAND_F + 1] - (10.0f / 30.0f)) < 1e-4f, "KnifeTrap+ 1-ply hp_dmg == 10 through 20 Block");
        CHECK(b.cand_feats[kt_ci * OBS_CAND_F + 2] == 1.0f && b.cand_feats[kt_ci * OBS_CAND_F + 3] == 1.0f, "KnifeTrap+ 1-ply kills_target & kills_all == 1");
    }
    return true;
}

int main() {
    std::printf("=== STS2 v0.114.0 Wiki Audit Regression Suite ===\n");
    run_test("P0-1: Poison vs Axebot Stock & WaterfallGiant ABOUT_TO_BLOW", test_p0_1_poison_death_hooks);
    run_test("P0-2/P1-3: Resumable Turn-Start State Machine & Relic Order", test_p0_2_resumable_turn_start);
    run_test("P0-3/P1-1: Multi-Nightmare & Burst on Modal Skills", test_p0_3_multi_nightmare_and_burst_modal);
    run_test("P0-4/P1-7: Obs Encoder (Intangible, Dyn Sly, HardenedShell, Expose)", test_p0_4_obs_encoder_fixes);
    run_test("P0-5: RunicPyramid Flushes EOT Status/Curses", test_p0_5_pyramid_flushes_eot_cards);
    run_test("P0-6/P1-6: 3-Stage Energy Cost Hooks & Discard Free Preservation", test_p0_6_energy_cost_hooks_and_discard);
    run_test("P0-7: BrilliantScarf Productive Loop Guard", test_p0_7_brilliant_scarf_loop_guard);
    run_test("P1-1: Deferred AfterCardPlayed & Enchantment.OnPlay", test_p1_1_deferred_after_card_played);
    run_test("P1-4/5/10: Fatal, Envenom, TheHunt Boss1, Expose, Entrench, Plow", test_p1_combat_mechanics);
    run_test("P1-8/9: Goopy deck_slot Isolation & Entropy Interactive Transform", test_p1_8_9_goopy_and_entropy);
    run_test("P1-11: Lethal Solver TheHunt & Nondet Spawn Detection", test_p1_11_search_and_determinize);
    run_test("P1-12/13 & Macro P2s: Interactive Ancients/Events/Potions/Pools", test_macro_interactive_and_relics);
    run_test("P2 Combat Edge Cases: PreciseCut, Vigor, KnifeTrap, Sly, Thorns", test_p2_combat_edge_cases);
    run_test("5-Agent Audit (Combat/Search/Obs): Smoggy+Sly, Rend, Cubex, FurCoat, EOT, Lamp, Loops, Silent Relics", test_5agent_audit_combat_and_search);
    run_test("5-Agent Audit (Macro/Theft): RelicGrabBag, ThievingHopper/GremlinMerc, Boss1+1.50, DollysMirror, WhiteStar", test_5agent_audit_macro_and_theft);
    run_test("Silent Pre-Flight: CrabRage+99Blk, DaggerThrow Lethal, Nightmare TOK_OFFER, Outbreak/KnifeTrap 1-ply", test_silent_preflight_fixes);
    std::printf("=== Summary: %d/%d passed ===\n", g_pass, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
