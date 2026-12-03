#pragma once
#include <algorithm>
#include <cstdint>
#include "sts2/sim/run_engine.hpp"

namespace sts2 {

// ============================================================================
// STS2 E2E v3.1 Native T=48 Observation & Candidate Pointer Schema
// ============================================================================
// Transformer sequence layout (T = 48 = 3 * 16, Tensor-Core aligned):
//   [0, 1]   : 2 Global summary tokens (0=Player/Self + Player Powers, 1=Context)
//   [2..6]   : 5 Mean-Pooled Bag Slots (2=Draw, 3=Discard, 4=Exhaust, 5=FullDeck, 6=Relics)
//   [7..47]  : 41 Active Entity tokens (Enemies + Enemy Powers, Hand, Potions, Offers, Map, Boss Preview)
// Candidate pointer indices `cand_src_tok` / `cand_dst_tok` are emitted DIRECTLY in [0..47].

constexpr int OBS_BASE_GLOBAL_F    = 128;
constexpr int OBS_GLOBAL_F         = 160;   // 128 base + 32 Round-5..8 counters & Crab facing
constexpr int OBS_GLOBAL_TOKENS    = 2;
constexpr int OBS_POOLED_SLOTS     = 5;
constexpr int OBS_MAX_ACTIVE       = 41;
constexpr int OBS_SEQ_LEN          = OBS_GLOBAL_TOKENS + OBS_POOLED_SLOTS + OBS_MAX_ACTIVE; // 48
constexpr int OBS_TOKEN_F          = 24;
constexpr int OBS_BASE_RELIC_BITS  = 192;
constexpr int OBS_RELIC_BITS       = 208;   // 192 base + 16 EventRelicFlags
constexpr int OBS_MAX_DECK_BAG     = 48;    // Distinct (CardId, upg, ench) bags
constexpr int OBS_MAX_RELIC_BAG    = 40;    // Canonically sorted held relics
constexpr int OBS_MAX_POWERS       = MAX_POWERS;  // 20
constexpr int OBS_MAX_ENEMIES      = MAX_ENEMIES; // 6
constexpr int OBS_POWER_VOCAB      = 320;   // NUM_POWERS=304 (padded to multiple of 16)
constexpr int OBS_MAX_CANDS        = 64;
constexpr int OBS_CAND_F           = 16;
constexpr int OBS_ENTITY_VOCAB     = 1408;  // 0=PAD, cards, monsters, potions, relics, map, enchants, fx, events
constexpr int OBS_TOKEN_TYPE_VOCAB = 16;
constexpr int OBS_CAND_SEM_VOCAB   = 36;    // Includes Rest Kindle/Clone/Hatch

// Internal scratch capacity before active-token compaction (keeps overflow behavior bit-exact)
constexpr int OBS_RAW_MAX_TOKENS   = 94;
constexpr int OBS_RAW_SEQ_LEN      = OBS_GLOBAL_TOKENS + OBS_RAW_MAX_TOKENS; // 96

// Training-only Privileged Critic State (NEVER passed to Policy or Eval/MCTS!)
constexpr int PRIV_GLOBAL_F        = 32;
constexpr int PRIV_MAX_TOKENS      = 16;
constexpr int PRIV_TOK_F           = 12;
constexpr int PRIV_TYPE_VOCAB      = 8;

enum ObsTokenType : int32_t {
    TOK_PAD          = 0,
    TOK_HAND_CARD    = 1,  // Individual hand cards (up to 10, exact dynamic costs/afflictions/enchants)
    TOK_ENEMY        = 2,  // Alive enemies (up to 6)
    TOK_POTION       = 3,  // Held potions (up to 5)
    TOK_RELIC        = 4,  // ALL held relics (zero 12-relic truncation!)
    TOK_DECK_PILE    = 5,  // Merged Draw/Discard/Exhaust (combat) or Master Deck (macro) w/ 3 log counts
    TOK_MAP_NODE     = 6,  // Next-row reachable 2D DAG nodes (selectable in PHASE_MAP)
    TOK_MAP_PREVIEW  = 7,  // 2-3 row lookahead 2D DAG preview nodes
    TOK_OFFER        = 8,  // Card Reward / Shop / Event / Ancient / Rest / Treasure / Potion / Combat Choice
    TOK_DECK_SELECT  = 9,  // Canonical deck selection group (Smith / Remove / Transform / Dup / Enchant)
    TOK_BOSS_PREVIEW = 10, // Current-Act Boss MonsterId (+ Act 3 DoubleBoss 2nd Boss!)
    TOK_EVENT_CTX    = 11, // Current Event / Ancient / FakeShop identity + multi-page context token
};

enum CandSemType : int32_t {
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


enum PrivTokType : int32_t {
    PTOK_PAD        = 0,
    PTOK_DRAW_NEXT  = 1,
    PTOK_NEXT_MON   = 2,
    PTOK_NEXT_ELITE = 3,
    PTOK_BOSS1      = 4,
    PTOK_BOSS2      = 5,
    PTOK_NEXT_RELIC = 6,
};

// Unified Entity Vocabulary Offsets (0 = PAD, total = 1408)
constexpr int32_t ENT_OFF_CARD    = 0;    // 1..719
constexpr int32_t ENT_OFF_MONSTER = 720;  // 721..827
constexpr int32_t ENT_OFF_POTION  = 828;  // 829..897
constexpr int32_t ENT_OFF_RELIC   = 898;  // 899..1214
constexpr int32_t ENT_OFF_MAP_PT  = 1215; // 1215..1223
constexpr int32_t ENT_OFF_ENCHANT = 1225; // 1225..1247
constexpr int32_t ENT_OFF_FX      = 1248; // 1248..1279
constexpr int32_t ENT_OFF_EVENT   = 1280; // 1280..1407 (cur_event_id 0..107, 120=FakeShop)

inline int32_t ent_card(CardId id) noexcept {
    int32_t x = static_cast<int32_t>(id);
    return (x > 0 && x < NUM_CARDS) ? (ENT_OFF_CARD + x) : 0;
}
inline int32_t ent_monster(MonsterId id) noexcept {
    int32_t x = static_cast<int32_t>(id);
    return (x > 0 && x < NUM_MONSTERS) ? (ENT_OFF_MONSTER + x) : 0;
}
inline int32_t ent_potion(PotionId id) noexcept {
    int32_t x = static_cast<int32_t>(id);
    return (x > 0 && x < NUM_POTIONS) ? (ENT_OFF_POTION + x) : 0;
}
inline int32_t ent_relic(RelicId id) noexcept {
    int32_t x = static_cast<int32_t>(id);
    return (x > 0 && x < NUM_RELICS) ? (ENT_OFF_RELIC + x) : 0;
}
inline int32_t ent_event(uint8_t ev_id) noexcept {
    return ENT_OFF_EVENT + static_cast<int32_t>(ev_id & 0x7Fu);
}

} // namespace sts2
