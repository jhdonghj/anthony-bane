#pragma once
#include <array>
#include <cstdint>
#include "generated_ids.hpp"
#include "state.hpp"

namespace sts2 {

// Complete Singleplayer Ironclad card pool (85 cards from STS2 v0.114.0, excluding the 5 MultiplayerOnly cards:
// BLAZE, DEMONIC_SHIELD, MIDNIGHT, OUTRAGE, TANK)
static constexpr CardId kAllIroncladCards[] = {
    CardId::AGGRESSION,       CardId::ANGER,            CardId::ARMAMENTS,       CardId::ASHEN_STRIKE,
    CardId::BARRICADE,        CardId::BASH,             CardId::BATTLE_TRANCE,   CardId::BLOODLETTING,
    CardId::BLOOD_WALL,       CardId::BLUDGEON,         CardId::BODY_SLAM,       CardId::BRAND,
    CardId::BREAK_ID,            CardId::BREAKTHROUGH,     CardId::BULLY,           CardId::BURNING_PACT,
    CardId::CASCADE,          CardId::CINDER,           CardId::COLOSSUS,        CardId::CONFLAGRATION,
    CardId::CORRUPTION,       CardId::CRIMSON_MANTLE,   CardId::CRUELTY,         CardId::DARK_EMBRACE,
    CardId::DEFEND_IRONCLAD,  CardId::DEMON_FORM,       CardId::DISMANTLE,       CardId::DOMINATE,
    CardId::DRUM_OF_BATTLE,   CardId::EVIL_EYE,         CardId::EXPECT_A_FIGHT,  CardId::FEED,
    CardId::FEEL_NO_PAIN,     CardId::FIEND_FIRE,       CardId::FIGHT_ME,        CardId::FLAME_BARRIER,
    CardId::FORGOTTEN_RITUAL, CardId::HAVOC,            CardId::HEADBUTT,        CardId::HELLRAISER,
    CardId::HEMOKINESIS,      CardId::HOWL_FROM_BEYOND, CardId::IMPERVIOUS,      CardId::INFERNAL_BLADE,
    CardId::INFERNO,          CardId::INFLAME,          CardId::IRON_WAVE,       CardId::JUGGERNAUT,
    CardId::JUGGLING,         CardId::MANGLE,           CardId::MOLTEN_FIST,     CardId::NOT_YET,
    CardId::OFFERING,         CardId::ONE_TWO_PUNCH,    CardId::PACTS_END,       CardId::PERFECTED_STRIKE,
    CardId::PILLAGE,          CardId::POMMEL_STRIKE,    CardId::PRIMAL_FORCE,    CardId::PYRE,
    CardId::RAGE,             CardId::RAMPAGE,          CardId::RUPTURE,         CardId::SECOND_WIND,
    CardId::SETUP_STRIKE,     CardId::SHRUG_IT_OFF,     CardId::SPITE,           CardId::STAMPEDE,
    CardId::STOKE,            CardId::STOMP,            CardId::STONE_ARMOR,     CardId::STRIKE_IRONCLAD,
    CardId::SWORD_BOOMERANG,  CardId::TAUNT,            CardId::TEAR_ASUNDER,    CardId::THRASH,
    CardId::THUNDERCLAP,      CardId::TREMBLE,          CardId::TRUE_GRIT,       CardId::TWIN_STRIKE,
    CardId::UNMOVABLE,        CardId::UNRELENTING,      CardId::UPPERCUT,        CardId::VICIOUS,
    CardId::WHIRLWIND,
};
static constexpr int kNumIroncladCards = static_cast<int>(sizeof(kAllIroncladCards) / sizeof(kAllIroncladCards[0]));

// Attack-only draftable/generatable Ironclad cards (33 cards; excludes Basic Strike/Bash, Ancient Break, & Feed!)
static constexpr CardId kIroncladAttackCards[] = {
    CardId::ANGER, CardId::ASHEN_STRIKE, CardId::BLUDGEON, CardId::BODY_SLAM,
    CardId::BREAKTHROUGH, CardId::BULLY, CardId::CINDER, CardId::CONFLAGRATION,
    CardId::DISMANTLE, CardId::FIEND_FIRE, CardId::FIGHT_ME, CardId::HEADBUTT, CardId::HEMOKINESIS,
    CardId::HOWL_FROM_BEYOND, CardId::IRON_WAVE, CardId::MANGLE, CardId::MOLTEN_FIST, CardId::PACTS_END,
    CardId::PERFECTED_STRIKE, CardId::PILLAGE, CardId::POMMEL_STRIKE, CardId::RAMPAGE, CardId::SETUP_STRIKE,
    CardId::SPITE, CardId::STOMP, CardId::SWORD_BOOMERANG, CardId::TEAR_ASUNDER,
    CardId::THRASH, CardId::THUNDERCLAP, CardId::TWIN_STRIKE, CardId::UNRELENTING, CardId::UPPERCUT,
    CardId::WHIRLWIND,
};
static constexpr int kNumIroncladAttacks = static_cast<int>(sizeof(kIroncladAttackCards) / sizeof(kIroncladAttackCards[0]));

// Power-only draftable/generatable Ironclad cards (18 cards; excludes Ancient Corruption!)
static constexpr CardId kIroncladPowerCards[] = {
    CardId::AGGRESSION, CardId::BARRICADE, CardId::CRIMSON_MANTLE,
    CardId::CRUELTY, CardId::DARK_EMBRACE, CardId::DEMON_FORM, CardId::FEEL_NO_PAIN,
    CardId::HELLRAISER, CardId::INFERNO, CardId::INFLAME, CardId::JUGGERNAUT,
    CardId::JUGGLING, CardId::PYRE, CardId::RUPTURE, CardId::STAMPEDE,
    CardId::STONE_ARMOR, CardId::UNMOVABLE, CardId::VICIOUS,
};
static constexpr int kNumIroncladPowers = static_cast<int>(sizeof(kIroncladPowerCards) / sizeof(kIroncladPowerCards[0]));

// Skill-only Ironclad cards (27 generatable skills, excluding NotYet, for Distraction)
static constexpr CardId kIroncladSkillCards[] = {
    CardId::ARMAMENTS, CardId::BATTLE_TRANCE, CardId::BLOODLETTING, CardId::BLOOD_WALL,
    CardId::BRAND, CardId::BURNING_PACT, CardId::CASCADE, CardId::COLOSSUS,
    CardId::DOMINATE, CardId::DRUM_OF_BATTLE, CardId::EVIL_EYE, CardId::EXPECT_A_FIGHT,
    CardId::FLAME_BARRIER, CardId::FORGOTTEN_RITUAL, CardId::HAVOC, CardId::IMPERVIOUS,
    CardId::INFERNAL_BLADE, CardId::OFFERING, CardId::ONE_TWO_PUNCH, CardId::PRIMAL_FORCE,
    CardId::RAGE, CardId::SECOND_WIND, CardId::SHRUG_IT_OFF, CardId::STOKE,
    CardId::TAUNT, CardId::TREMBLE, CardId::TRUE_GRIT,
};
static constexpr int kNumIroncladSkills = static_cast<int>(sizeof(kIroncladSkillCards) / sizeof(kIroncladSkillCards[0]));

// Generatable Ironclad card helper (78 cards: 33 Attacks + 18 Powers + 27 Skills;
// strictly excludes Basic Strike/Defend/Bash, Ancient Break/Corruption, and CanBeGeneratedInCombat=false Feed/NotYet!)
static constexpr int kNumIroncladGeneratable = kNumIroncladAttacks + kNumIroncladPowers + kNumIroncladSkills;
inline CardId get_ironclad_generatable_card(int idx) noexcept {
    if (idx < kNumIroncladAttacks) return kIroncladAttackCards[idx];
    idx -= kNumIroncladAttacks;
    if (idx < kNumIroncladPowers) return kIroncladPowerCards[idx];
    idx -= kNumIroncladPowers;
    return kIroncladSkillCards[idx % kNumIroncladSkills];
}

// 0-cost non-X Ironclad cards (10 cards, for Jackpot generation)
static constexpr CardId kIroncladZeroCostCards[] = {
    CardId::ANGER, CardId::BATTLE_TRANCE, CardId::BLOODLETTING, CardId::BRAND,
    CardId::BULLY, CardId::OFFERING, CardId::PACTS_END, CardId::PRIMAL_FORCE,
    CardId::RAGE, CardId::SPITE,
};
static constexpr int kNumIroncladZeroCost = static_cast<int>(sizeof(kIroncladZeroCostCards) / sizeof(kIroncladZeroCostCards[0]));

// Common Ironclad cards (20 cards, for Hello World generation)
static constexpr CardId kIroncladCommonCards[] = {
    CardId::ANGER, CardId::ARMAMENTS, CardId::BLOOD_WALL, CardId::BODY_SLAM,
    CardId::BREAKTHROUGH, CardId::CINDER, CardId::HAVOC, CardId::HEADBUTT,
    CardId::IRON_WAVE, CardId::MOLTEN_FIST, CardId::PERFECTED_STRIKE, CardId::POMMEL_STRIKE,
    CardId::SETUP_STRIKE, CardId::SHRUG_IT_OFF, CardId::SWORD_BOOMERANG, CardId::TAUNT,
    CardId::THUNDERCLAP, CardId::TREMBLE, CardId::TRUE_GRIT, CardId::TWIN_STRIKE,
};
static constexpr int kNumIroncladCommon = static_cast<int>(sizeof(kIroncladCommonCards) / sizeof(kIroncladCommonCards[0]));

// Generatable Singleplayer Colorless cards (50 cards: includes JackOfAllTrades for Toolbox/ColorlessPotion;
// excludes Alchemize, HandOfGreed, HiddenGem, Splash; JackOfAllTrades itself excludes self at cast time!)
static constexpr CardId kColorlessGeneratableCards[] = {
    CardId::ANOINTED, CardId::AUTOMATION, CardId::BEAT_DOWN, CardId::BOLAS,
    CardId::CALAMITY, CardId::CATASTROPHE, CardId::DARK_SHACKLES, CardId::DISCOVERY,
    CardId::DRAMATIC_ENTRANCE, CardId::ENTROPY, CardId::EQUILIBRIUM, CardId::ETERNAL_ARMOR,
    CardId::FASTEN, CardId::FINESSE, CardId::FISTICUFFS, CardId::FLASH_OF_STEEL,
    CardId::GOLD_AXE, CardId::IMPATIENCE, CardId::JACK_OF_ALL_TRADES, CardId::JACKPOT,
    CardId::MASTER_OF_STRATEGY, CardId::MAYHEM, CardId::MIND_BLAST, CardId::MY_SHINIES,
    CardId::NOSTALGIA, CardId::OMNISLICE, CardId::PANACHE, CardId::PANIC_BUTTON,
    CardId::PREP_TIME, CardId::PRODUCTION, CardId::PROLONG, CardId::PROWESS,
    CardId::PURITY, CardId::REND, CardId::RESTLESSNESS, CardId::ROLLING_BOULDER,
    CardId::SALVO, CardId::SCRAWL, CardId::SECRET_TECHNIQUE, CardId::SECRET_WEAPON,
    CardId::SEEKER_STRIKE, CardId::SHOCKWAVE, CardId::STRATAGEM, CardId::THE_BOMB,
    CardId::THE_GAMBIT, CardId::THINKING_AHEAD, CardId::THRUMMING_HATCHET, CardId::ULTIMATE_DEFEND,
    CardId::ULTIMATE_STRIKE, CardId::VOLLEY,
};
static constexpr int kNumColorlessGeneratable = static_cast<int>(sizeof(kColorlessGeneratableCards) / sizeof(kColorlessGeneratableCards[0]));

// Playable Singleplayer Neutral card pool for Ironclad training/MCTS (86 cards:
// 53 SP Colorless + 11 Ironclad-playable Ancient + 22 Ironclad-playable Event; excludes MultiplayerOnly & cross-class Splash)
static constexpr CardId kAllNeutralCards[] = {
    // 53 Singleplayer Colorless (ColorlessCardPool.cs minus 12 MultiplayerOnly & cross-class Splash)
    CardId::ALCHEMIZE,         CardId::ANOINTED,          CardId::AUTOMATION,        CardId::BEAT_DOWN,
    CardId::BOLAS,             CardId::CALAMITY,          CardId::CATASTROPHE,       CardId::DARK_SHACKLES,
    CardId::DISCOVERY,         CardId::DRAMATIC_ENTRANCE, CardId::ENTROPY,           CardId::EQUILIBRIUM,
    CardId::ETERNAL_ARMOR,     CardId::FASTEN,            CardId::FINESSE,           CardId::FISTICUFFS,
    CardId::FLASH_OF_STEEL,    CardId::GOLD_AXE,          CardId::HAND_OF_GREED,     CardId::HIDDEN_GEM,
    CardId::IMPATIENCE,
    CardId::JACK_OF_ALL_TRADES,CardId::JACKPOT,           CardId::MASTER_OF_STRATEGY,CardId::MAYHEM,
    CardId::MIND_BLAST,        CardId::MY_SHINIES,        CardId::NOSTALGIA,         CardId::OMNISLICE,
    CardId::PANACHE,           CardId::PANIC_BUTTON,      CardId::PREP_TIME,         CardId::PRODUCTION,
    CardId::PROLONG,           CardId::PROWESS,           CardId::PURITY,            CardId::REND,
    CardId::RESTLESSNESS,      CardId::ROLLING_BOULDER,   CardId::SALVO,             CardId::SCRAWL,
    CardId::SECRET_TECHNIQUE,  CardId::SECRET_WEAPON,     CardId::SEEKER_STRIKE,     CardId::SHOCKWAVE,
    CardId::STRATAGEM,         CardId::THE_BOMB,          CardId::THE_GAMBIT,
    CardId::THINKING_AHEAD,    CardId::THRUMMING_HATCHET, CardId::ULTIMATE_DEFEND,   CardId::ULTIMATE_STRIKE,
    CardId::VOLLEY,
    // 11 Ironclad-playable Ancient cards
    CardId::ABUNDANCE,         CardId::APOTHEOSIS,        CardId::APPARITION,        CardId::BRIGHTEST_FLAME,
    CardId::MAUL,              CardId::NEOWS_FURY,        CardId::RELAX,             CardId::SUPPRESS,
    CardId::WHISTLE,           CardId::WISH,              CardId::WRAITH_FORM,
    // 22 Ironclad-playable Event cards
    CardId::BYRD_SWOOP,        CardId::CALTROPS,          CardId::CLASH,             CardId::DINGY_DAGGER,
    CardId::DISTRACTION,       CardId::DUAL_WIELD,        CardId::ENLIGHTENMENT,     CardId::ENTRENCH,
    CardId::EXTERMINATE,       CardId::FEEDING_FRENZY,    CardId::GOD_BYRD,          CardId::HELLO_WORLD,
    CardId::METAMORPHOSIS,     CardId::MIGHTY_SHIELD,     CardId::MIGHTY_WEAPON,     CardId::OUTMANEUVER,
    CardId::PECK,              CardId::REBOUND,           CardId::RIP_AND_TEAR,      CardId::SQUASH,
    CardId::STACK,             CardId::TORIC_TOUGHNESS,
};
static constexpr int kNumNeutralCards = static_cast<int>(sizeof(kAllNeutralCards) / sizeof(kAllNeutralCards[0]));

enum CardMetaFlags : uint16_t {
    CMF_NONE            = 0,
    CMF_EXHAUST         = 1 << 0,
    CMF_XCOST           = 1 << 1,
    CMF_STRIKE          = 1 << 2,
    CMF_UPG_COST1       = 1 << 3,  // Upgrade reduces cost by 1
    CMF_UPG_INNATE      = 1 << 4,  // Upgrade grants Innate
    CMF_ETHEREAL        = 1 << 5,  // Always Ethereal (unless CMF_UPG_NO_ETHEREAL when upgraded)
    CMF_INNATE          = 1 << 6,  // Always Innate
    CMF_RETAIN          = 1 << 7,  // Always Retain
    CMF_UPG_RETAIN      = 1 << 8,  // Upgrade grants Retain
    CMF_UPG_NO_EXHAUST  = 1 << 9,  // Upgrade removes Exhaust
    CMF_UPG_NO_ETHEREAL = 1 << 10, // Upgrade removes Ethereal
    CMF_DEFEND          = 1 << 11, // Defend tag (boosted by FastenPower)
};

struct CardMeta {
    int8_t     cost;
    CardType   type;
    TargetType target;
    uint16_t   meta_flags;
    int16_t    base_dmg;
    int16_t    upg_dmg;
    int16_t    base_blk;
    int16_t    upg_blk;
    int16_t    base_magic;
    int16_t    upg_magic;
};

inline CardMeta get_card_meta(CardId id) noexcept {
    static constexpr auto kCardMetaTable = []() consteval {
        auto eval = [](CardId cid) constexpr noexcept -> CardMeta {
            switch (cid) {
        // Basic & Token & ALL STS2 Status / Curse Cards
        case CardId::STRIKE_IRONCLAD:  return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_STRIKE, 6, 9,   0, 0,   0, 0};
        case CardId::DEFEND_IRONCLAD:  return {1, CT_SKILL,  TT_SELF,      CMF_DEFEND, 0, 0,   5, 8,   0, 0};
        case CardId::BASH:             return {2, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,   8, 10,  0, 0,   2, 3};
        case CardId::GIANT_ROCK:       return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,  20, 24,  0, 0,   0, 0};
        case CardId::LUMINESCE:        return {0, CT_SKILL,  TT_SELF,      CMF_EXHAUST | CMF_RETAIN, 0, 0, 0, 0, 2, 3}; // +2/+3 Energy (Radiant Pearl token)
        case CardId::SLIMED:           return {1, CT_STATUS, TT_SELF,      CMF_EXHAUST,0, 0,   0, 0,   1, 1}; // Draw 1
        case CardId::BECKON:           return {1, CT_STATUS, TT_SELF,      CMF_NONE,   6, 6,   0, 0,   0, 0}; // EndTurn: lose 6 HP
        case CardId::FRANTIC_ESCAPE:   return {1, CT_STATUS, TT_SELF,      CMF_NONE,   0, 0,   0, 0,   1, 1}; // Sandpit +1, cost +1
        case CardId::TOXIC:            return {1, CT_STATUS, TT_SELF,      CMF_EXHAUST,5, 5,   0, 0,   0, 0}; // EndTurn: 5 dmg
        case CardId::DEBRIS:           return {1, CT_STATUS, TT_SELF,      CMF_EXHAUST,0, 0,   0, 0,   0, 0};
        case CardId::WOUND:            return {0, CT_STATUS, TT_NONE,      CMF_NONE,   0, 0,   0, 0,   0, 0};
        case CardId::DAZED:            return {0, CT_STATUS, TT_NONE,      CMF_ETHEREAL, 0, 0,   0, 0,   0, 0};
        case CardId::BURN:             return {0, CT_STATUS, TT_NONE,      CMF_NONE,     2, 4,   0, 0,   0, 0}; // EndTurn: 2/4 dmg
        case CardId::WITHER:           return {0, CT_STATUS, TT_NONE,      CMF_NONE,     3, 3,   0, 0,   0, 0}; // Aeonglass: 3 dmg
        case CardId::INFECTION:        return {0, CT_STATUS, TT_NONE,      CMF_NONE,     3, 3,   0, 0,   0, 0}; // PhrogParasite: 3 dmg
        case CardId::VOID_ID:          return {0, CT_STATUS, TT_NONE,      CMF_ETHEREAL, 0, 0,   0, 0,   1, 1}; // OnDraw: -1 Energy
        case CardId::SOOT:             return {0, CT_STATUS, TT_NONE,      CMF_NONE,     0, 0,   0, 0,   0, 0};
        case CardId::DOWSING:          return {0, CT_STATUS, TT_NONE,      CMF_NONE,     0, 0,   0, 0,   4, 4}; // Quest: Unplayable; after 4 ? rooms -> Abundance
        case CardId::SPOILS_MAP:       return {0, CT_STATUS, TT_NONE,      CMF_NONE,     0, 0,   0, 0,   0, 0}; // Quest: Unplayable; Act 2 Treasure -> +600 Gold
        case CardId::BYRDONIS_EGG:     return {0, CT_STATUS, TT_NONE,      CMF_NONE,     0, 0,   0, 0,   0, 0}; // Quest: Unplayable; Rest Site Hatch -> ByrdSwoop
        case CardId::LANTERN_KEY:      return {0, CT_STATUS, TT_NONE,      CMF_NONE,     0, 0,   0, 0,   0, 0}; // Quest: Unplayable; Act 3 ? -> WarHistorianRepy
        case CardId::ASCENDERS_BANE:
        case CardId::CLUMSY:           return {0, CT_CURSE,  TT_NONE,      CMF_ETHEREAL, 0, 0,   0, 0,   0, 0};
        case CardId::FOLLY:            return {0, CT_CURSE,  TT_NONE,      CMF_INNATE | CMF_ETHEREAL, 0, 0, 0, 0, 0, 0};
        case CardId::WRITHE:           return {0, CT_CURSE,  TT_NONE,      CMF_INNATE,   0, 0,   0, 0,   0, 0};
        case CardId::POOR_SLEEP:       return {0, CT_CURSE,  TT_NONE,      CMF_RETAIN,   0, 0,   0, 0,   0, 0};
        case CardId::BAD_LUCK:         return {0, CT_CURSE,  TT_NONE,      CMF_NONE,    13, 13,  0, 0,   0, 0}; // EndTurn: 13 unblockable HP loss
        case CardId::DEBT:             return {0, CT_CURSE,  TT_NONE,      CMF_NONE,     0, 0,   0, 0,  10, 10}; // EndTurn: lose 10 Gold
        case CardId::ENTHRALLED:       return {2, CT_CURSE,  TT_SELF,      CMF_NONE,     0, 0,   0, 0,   0, 0}; // Playable 2-cost; blocks playing other cards while in hand
        case CardId::NORMALITY:        return {0, CT_CURSE,  TT_NONE,      CMF_NONE,     0, 0,   0, 0,   3, 3}; // Max 3 cards playable/turn while in hand
        case CardId::SPORE_MIND:       return {1, CT_CURSE,  TT_SELF,      CMF_EXHAUST,  0, 0,   0, 0,   0, 0}; // Playable 1-cost Exhaust
        case CardId::CURSE_OF_THE_BELL:
        case CardId::DECAY:
        case CardId::DOUBT:
        case CardId::GREED:
        case CardId::GUILTY:
        case CardId::INJURY:
        case CardId::REGRET:
        case CardId::SHAME:            return {0, CT_CURSE,  TT_NONE,      CMF_NONE,     0, 0,   0, 0,   0, 0};

        // Attacks
        case CardId::ANGER:            return {0, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,   6, 8,   0, 0,   0, 0};
        case CardId::ASHEN_STRIKE:     return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_STRIKE, 6, 6,   0, 0,   3, 4};
        case CardId::BLUDGEON:         return {3, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,  32, 42,  0, 0,   0, 0};
        case CardId::BODY_SLAM:        return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_UPG_COST1, 0, 0, 0, 0,  1, 1};
        case CardId::BREAK_ID:            return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,  20, 30,  0, 0,   5, 7};
        case CardId::BREAKTHROUGH:     return {1, CT_ATTACK, TT_ALL_ENEMY, CMF_NONE,   9, 13,  0, 0,   1, 1};
        case CardId::BULLY:            return {0, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,   4, 4,   0, 0,   2, 3};
        case CardId::CINDER:           return {2, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,  18, 24,  0, 0,   0, 0};
        case CardId::CONFLAGRATION:    return {1, CT_ATTACK, TT_ALL_ENEMY, CMF_NONE,   2, 2,   0, 0,   4, 5};
        case CardId::DISMANTLE:        return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,   8, 10,  0, 0,   2, 2};
        case CardId::FEED:             return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_EXHAUST,10, 12, 0, 0,   3, 4};
        case CardId::FIEND_FIRE:       return {2, CT_ATTACK, TT_ANY_ENEMY, CMF_EXHAUST,7, 10,  0, 0,   0, 0};
        case CardId::FIGHT_ME:         return {2, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,   5, 6,   0, 0,   3, 4};
        case CardId::HEADBUTT:         return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,   9, 12,  0, 0,   0, 0};
        case CardId::HEMOKINESIS:      return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,  15, 20,  0, 0,   2, 2};
        case CardId::HOWL_FROM_BEYOND: return {3, CT_ATTACK, TT_ALL_ENEMY, CMF_NONE,  18, 24,  0, 0,   0, 0};
        case CardId::IRON_WAVE:        return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,   5, 7,   5, 7,   0, 0};
        case CardId::MANGLE:           return {3, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,  20, 26,  0, 0,  10, 15};
        case CardId::MOLTEN_FIST:      return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_EXHAUST,10, 14, 0, 0,   0, 0};
        case CardId::PACTS_END:        return {0, CT_ATTACK, TT_ALL_ENEMY, CMF_NONE,  18, 24,  0, 0,   3, 3};
        case CardId::PERFECTED_STRIKE: return {2, CT_ATTACK, TT_ANY_ENEMY, CMF_STRIKE, 6, 6,   0, 0,   2, 3};
        case CardId::PILLAGE:          return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,   6, 9,   0, 0,   0, 0};
        case CardId::POMMEL_STRIKE:    return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_STRIKE, 9, 10,  0, 0,   1, 2};
        case CardId::RAMPAGE:          return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,  10, 10,  0, 0,   5, 10};
        case CardId::SETUP_STRIKE:     return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_STRIKE, 7, 9,   0, 0,   3, 4};
        case CardId::SPITE:            return {0, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,   5, 5,   0, 0,   2, 3};
        case CardId::STOMP:            return {3, CT_ATTACK, TT_ALL_ENEMY, CMF_NONE,  12, 15,  0, 0,   0, 0};
        case CardId::SWORD_BOOMERANG:  return {1, CT_ATTACK, TT_ALL_ENEMY, CMF_NONE,   3, 3,   0, 0,   3, 4};
        case CardId::TEAR_ASUNDER:     return {2, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,   5, 7,   0, 0,   1, 1};
        case CardId::THRASH:           return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,   4, 6,   0, 0,   2, 2};
        case CardId::THUNDERCLAP:      return {1, CT_ATTACK, TT_ALL_ENEMY, CMF_NONE,   4, 7,   0, 0,   1, 1};
        case CardId::TWIN_STRIKE:      return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_STRIKE, 5, 7,   0, 0,   2, 2};
        case CardId::UNRELENTING:      return {2, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,  14, 20,  0, 0,   1, 1};
        case CardId::UPPERCUT:         return {2, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,  13, 13,  0, 0,   1, 2};
        case CardId::WHIRLWIND:        return {0, CT_ATTACK, TT_ALL_ENEMY, CMF_XCOST,  5, 8,   0, 0,   0, 0};

        // Skills
        case CardId::ARMAMENTS:        return {1, CT_SKILL,  TT_SELF,      CMF_NONE,   0, 0,   5, 5,   0, 0};
        case CardId::BATTLE_TRANCE:    return {0, CT_SKILL,  TT_SELF,      CMF_NONE,   0, 0,   0, 0,   3, 4};
        case CardId::BLOODLETTING:     return {0, CT_SKILL,  TT_SELF,      CMF_NONE,   3, 3,   0, 0,   2, 3}; // dmg=hpLoss, magic=energy
        case CardId::BLOOD_WALL:       return {2, CT_SKILL,  TT_SELF,      CMF_NONE,   2, 2,  16, 20,  0, 0}; // dmg=hpLoss
        case CardId::BRAND:            return {0, CT_SKILL,  TT_SELF,      CMF_NONE,   1, 1,   0, 0,   1, 2}; // dmg=hpLoss, magic=str
        case CardId::BURNING_PACT:     return {1, CT_SKILL,  TT_SELF,      CMF_NONE,   0, 0,   0, 0,   2, 3};
        case CardId::CASCADE:          return {0, CT_SKILL,  TT_SELF,      CMF_XCOST,  0, 0,   0, 0,   0, 1};
        case CardId::COLOSSUS:         return {1, CT_SKILL,  TT_SELF,      CMF_NONE,   0, 0,   4, 7,   1, 1};
        case CardId::DOMINATE:         return {1, CT_SKILL,  TT_ANY_ENEMY, CMF_EXHAUST,0, 0,   0, 0,   1, 2};
        case CardId::DRUM_OF_BATTLE:   return {1, CT_SKILL,  TT_SELF,      CMF_NONE,   0, 0,   2, 2,   2, 3}; // blk=draw, magic=exhaustEnergy
        case CardId::EVIL_EYE:         return {1, CT_SKILL,  TT_SELF,      CMF_NONE,   0, 0,   8, 11,  0, 0};
        case CardId::EXPECT_A_FIGHT:   return {3, CT_SKILL,  TT_SELF,      CMF_NONE,   0, 0,  15, 20,  1, 1};
        case CardId::FLAME_BARRIER:    return {2, CT_SKILL,  TT_SELF,      CMF_NONE,   0, 0,  12, 16,  4, 6};
        case CardId::FORGOTTEN_RITUAL: return {1, CT_SKILL,  TT_SELF,      CMF_EXHAUST,0, 0,   0, 0,   3, 4};
        case CardId::HAVOC:            return {1, CT_SKILL,  TT_SELF,      CMF_UPG_COST1, 0, 0, 0, 0,  0, 0};
        case CardId::IMPERVIOUS:       return {2, CT_SKILL,  TT_SELF,      CMF_EXHAUST,0, 0,  30, 40,  0, 0};
        case CardId::INFERNAL_BLADE:   return {1, CT_SKILL,  TT_SELF,      CMF_EXHAUST | CMF_UPG_COST1, 0, 0, 0, 0, 0, 0};
        case CardId::NOT_YET:          return {2, CT_SKILL,  TT_SELF,      CMF_EXHAUST,0, 0,   0, 0,  10, 13};
        case CardId::OFFERING:         return {0, CT_SKILL,  TT_SELF,      CMF_EXHAUST,6, 6,   2, 2,   3, 5}; // dmg=hpLoss, blk=energy, magic=draw
        case CardId::ONE_TWO_PUNCH:    return {1, CT_SKILL,  TT_SELF,      CMF_NONE,   0, 0,   0, 0,   1, 2};
        case CardId::PRIMAL_FORCE:     return {0, CT_SKILL,  TT_SELF,      CMF_NONE,   0, 0,   0, 0,   0, 0};
        case CardId::RAGE:             return {0, CT_SKILL,  TT_SELF,      CMF_NONE,   0, 0,   0, 0,   3, 5};
        case CardId::SECOND_WIND:      return {1, CT_SKILL,  TT_SELF,      CMF_NONE,   0, 0,   5, 7,   0, 0};
        case CardId::SHRUG_IT_OFF:     return {1, CT_SKILL,  TT_SELF,      CMF_NONE,   0, 0,   8, 11,  1, 1};
        case CardId::STOKE:            return {1, CT_SKILL,  TT_SELF,      CMF_NONE,   0, 0,   0, 0,   0, 0};
        case CardId::TAUNT:            return {1, CT_SKILL,  TT_ANY_ENEMY, CMF_NONE,   0, 0,   6, 7,   1, 2};
        case CardId::TREMBLE:          return {1, CT_SKILL,  TT_ANY_ENEMY, CMF_EXHAUST,0, 0,   0, 0,   3, 4};
        case CardId::TRUE_GRIT:        return {1, CT_SKILL,  TT_SELF,      CMF_NONE,   0, 0,   7, 9,   0, 0};

        // Powers
        case CardId::AGGRESSION:       return {1, CT_POWER,  TT_SELF,      CMF_UPG_INNATE, 0, 0, 0, 0, 1, 1};
        case CardId::BARRICADE:        return {3, CT_POWER,  TT_SELF,      CMF_UPG_COST1,  0, 0, 0, 0, 1, 1};
        case CardId::CORRUPTION:       return {3, CT_POWER,  TT_SELF,      CMF_UPG_COST1,  0, 0, 0, 0, 1, 1};
        case CardId::CRIMSON_MANTLE:   return {1, CT_POWER,  TT_SELF,      CMF_NONE,   0, 0,   0, 0,   7, 10};
        case CardId::CRUELTY:          return {1, CT_POWER,  TT_SELF,      CMF_NONE,   0, 0,   0, 0,  25, 50};
        case CardId::DARK_EMBRACE:     return {2, CT_POWER,  TT_SELF,      CMF_UPG_COST1,  0, 0, 0, 0, 1, 1};
        case CardId::DEMON_FORM:       return {3, CT_POWER,  TT_SELF,      CMF_NONE,   0, 0,   0, 0,   3, 4};
        case CardId::FEEL_NO_PAIN:     return {1, CT_POWER,  TT_SELF,      CMF_NONE,   0, 0,   0, 0,   3, 4};
        case CardId::HELLRAISER:       return {2, CT_POWER,  TT_SELF,      CMF_UPG_COST1,  0, 0, 0, 0, 1, 1};
        case CardId::INFERNO:          return {1, CT_POWER,  TT_SELF,      CMF_NONE,   0, 0,   0, 0,   6, 9};
        case CardId::INFLAME:          return {1, CT_POWER,  TT_SELF,      CMF_NONE,   0, 0,   0, 0,   2, 3};
        case CardId::JUGGERNAUT:       return {2, CT_POWER,  TT_SELF,      CMF_NONE,   0, 0,   0, 0,   6, 8};
        case CardId::JUGGLING:         return {1, CT_POWER,  TT_SELF,      CMF_UPG_INNATE, 0, 0, 0, 0, 1, 1};
        case CardId::PYRE:             return {2, CT_POWER,  TT_SELF,      CMF_NONE,   0, 0,   0, 0,   1, 2};
        case CardId::RUPTURE:          return {1, CT_POWER,  TT_SELF,      CMF_NONE,   0, 0,   0, 0,   1, 2};
        case CardId::STAMPEDE:         return {2, CT_POWER,  TT_SELF,      CMF_UPG_COST1,  0, 0, 0, 0, 1, 1};
        case CardId::STONE_ARMOR:      return {1, CT_POWER,  TT_SELF,      CMF_NONE,   0, 0,   0, 0,   4, 6};
        case CardId::UNMOVABLE:        return {2, CT_POWER,  TT_SELF,      CMF_UPG_COST1,  0, 0, 0, 0, 1, 1};
        case CardId::VICIOUS:          return {1, CT_POWER,  TT_SELF,      CMF_NONE,   0, 0,   0, 0,   1, 2};

        // Singleplayer Colorless Cards (54 cards from ColorlessCardPool.cs, excluding 12 MultiplayerOnly)
        case CardId::ALCHEMIZE:          return {1, CT_SKILL,  TT_SELF,      CMF_EXHAUST | CMF_UPG_COST1,   0, 0,   0, 0,   0, 0};
        case CardId::ANOINTED:           return {1, CT_SKILL,  TT_SELF,      CMF_EXHAUST | CMF_UPG_RETAIN,  0, 0,   0, 0,   0, 0};
        case CardId::AUTOMATION:         return {1, CT_POWER,  TT_SELF,      CMF_UPG_COST1,                 0, 0,   0, 0,   1, 1};
        case CardId::BEAT_DOWN:          return {3, CT_SKILL,  TT_ALL_ENEMY, CMF_NONE,                      0, 0,   0, 0,   3, 4};
        case CardId::BOLAS:              return {0, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,                      3, 4,   0, 0,   0, 0};
        case CardId::CALAMITY:           return {3, CT_POWER,  TT_SELF,      CMF_UPG_COST1,                 0, 0,   0, 0,   1, 1};
        case CardId::CATASTROPHE:        return {2, CT_SKILL,  TT_SELF,      CMF_NONE,                      0, 0,   0, 0,   2, 3};
        case CardId::DARK_SHACKLES:      return {0, CT_SKILL,  TT_ANY_ENEMY, CMF_EXHAUST,                   0, 0,   0, 0,   9, 15};
        case CardId::DISCOVERY:          return {1, CT_SKILL,  TT_SELF,      CMF_EXHAUST | CMF_UPG_NO_EXHAUST, 0, 0, 0, 0,  0, 0};
        case CardId::DRAMATIC_ENTRANCE:  return {0, CT_ATTACK, TT_ALL_ENEMY, CMF_EXHAUST | CMF_INNATE,     11, 15,  0, 0,   0, 0};
        case CardId::ENTROPY:            return {1, CT_POWER,  TT_SELF,      CMF_UPG_INNATE,                0, 0,   0, 0,   1, 1};
        case CardId::EQUILIBRIUM:        return {2, CT_SKILL,  TT_SELF,      CMF_NONE,                      0, 0,  13, 16,  1, 1};
        case CardId::ETERNAL_ARMOR:      return {3, CT_POWER,  TT_SELF,      CMF_NONE,                      0, 0,   0, 0,   9, 12};
        case CardId::FASTEN:             return {1, CT_POWER,  TT_SELF,      CMF_NONE,                      0, 0,   0, 0,   4, 6};
        case CardId::FINESSE:            return {0, CT_SKILL,  TT_SELF,      CMF_NONE,                      0, 0,   4, 7,   1, 1};
        case CardId::FISTICUFFS:         return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,                      7, 9,   0, 0,   0, 0};
        case CardId::FLASH_OF_STEEL:     return {0, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,                      5, 8,   0, 0,   1, 1};
        case CardId::GOLD_AXE:           return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_UPG_RETAIN,                0, 0,   0, 0,   0, 0};
        case CardId::HAND_OF_GREED:      return {2, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,                     20, 25,  0, 0,  20, 25};
        case CardId::HIDDEN_GEM:         return {1, CT_SKILL,  TT_SELF,      CMF_NONE,                      0, 0,   0, 0,   2, 3};
        case CardId::IMPATIENCE:         return {0, CT_SKILL,  TT_SELF,      CMF_NONE,                      0, 0,   0, 0,   2, 3};
        case CardId::JACK_OF_ALL_TRADES: return {0, CT_SKILL,  TT_SELF,      CMF_EXHAUST,                   0, 0,   0, 0,   1, 2};
        case CardId::JACKPOT:            return {3, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,                     25, 30,  0, 0,   3, 3};
        case CardId::MASTER_OF_STRATEGY: return {0, CT_SKILL,  TT_SELF,      CMF_EXHAUST,                   0, 0,   0, 0,   3, 4};
        case CardId::MAYHEM:             return {2, CT_POWER,  TT_SELF,      CMF_UPG_COST1,                 0, 0,   0, 0,   1, 1};
        case CardId::MIND_BLAST:         return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_INNATE | CMF_UPG_COST1,    0, 0,   0, 0,   0, 0};
        case CardId::MY_SHINIES:         return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,                      2, 3,   0, 0,   5, 5};
        case CardId::NOSTALGIA:          return {1, CT_POWER,  TT_SELF,      CMF_UPG_COST1,                 0, 0,   0, 0,   1, 1};
        case CardId::OMNISLICE:          return {0, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,                      8, 11,  0, 0,   0, 0};
        case CardId::PANACHE:            return {0, CT_POWER,  TT_SELF,      CMF_NONE,                      0, 0,   0, 0,  10, 14};
        case CardId::PANIC_BUTTON:       return {0, CT_SKILL,  TT_SELF,      CMF_EXHAUST,                   0, 0,  30, 40,  2, 2};
        case CardId::PREP_TIME:          return {1, CT_POWER,  TT_SELF,      CMF_NONE,                      0, 0,   0, 0,   4, 6};
        case CardId::PRODUCTION:         return {0, CT_SKILL,  TT_SELF,      CMF_EXHAUST,                   0, 0,   0, 0,   2, 3};
        case CardId::PROLONG:            return {0, CT_SKILL,  TT_SELF,      CMF_EXHAUST | CMF_UPG_NO_EXHAUST, 0, 0, 0, 0,  0, 0};
        case CardId::PROWESS:            return {1, CT_POWER,  TT_SELF,      CMF_NONE,                      0, 0,   0, 0,   1, 2};
        case CardId::PURITY:             return {0, CT_SKILL,  TT_SELF,      CMF_RETAIN | CMF_EXHAUST,      0, 0,   0, 0,   3, 5};
        case CardId::REND:               return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,                     10, 12,  0, 0,   5, 8};
        case CardId::RESTLESSNESS:       return {0, CT_SKILL,  TT_SELF,      CMF_RETAIN,                    0, 0,   0, 0,   2, 3};
        case CardId::ROLLING_BOULDER:    return {3, CT_POWER,  TT_SELF,      CMF_NONE,                      0, 0,   0, 0,   5, 10};
        case CardId::SALVO:              return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,                     10, 14,  0, 0,   1, 1};
        case CardId::SCRAWL:             return {1, CT_SKILL,  TT_SELF,      CMF_EXHAUST | CMF_UPG_RETAIN,  0, 0,   0, 0,   0, 0};
        case CardId::SECRET_TECHNIQUE:   return {0, CT_SKILL,  TT_SELF,      CMF_EXHAUST | CMF_UPG_NO_EXHAUST, 0, 0, 0, 0,  0, 0};
        case CardId::SECRET_WEAPON:      return {0, CT_SKILL,  TT_SELF,      CMF_EXHAUST | CMF_UPG_NO_EXHAUST, 0, 0, 0, 0,  0, 0};
        case CardId::SEEKER_STRIKE:      return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_STRIKE,                    9, 12,  0, 0,   3, 3};
        case CardId::SHOCKWAVE:          return {2, CT_SKILL,  TT_ALL_ENEMY, CMF_EXHAUST,                   0, 0,   0, 0,   3, 5};
        case CardId::SPLASH:             return {1, CT_SKILL,  TT_SELF,      CMF_NONE,                      0, 0,   0, 0,   0, 0};
        case CardId::STRATAGEM:          return {1, CT_POWER,  TT_SELF,      CMF_UPG_COST1,                 0, 0,   0, 0,   1, 1};
        case CardId::THE_BOMB:           return {2, CT_SKILL,  TT_SELF,      CMF_NONE,                      0, 0,   0, 0,  40, 50};
        case CardId::THE_GAMBIT:         return {0, CT_SKILL,  TT_SELF,      CMF_NONE,                      0, 0,  50, 75,  1, 1};
        case CardId::THINKING_AHEAD:     return {0, CT_SKILL,  TT_SELF,      CMF_EXHAUST | CMF_UPG_NO_EXHAUST, 0, 0, 0, 0,  2, 2};
        case CardId::THRUMMING_HATCHET:  return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,                     11, 14,  0, 0,   0, 0};
        case CardId::ULTIMATE_DEFEND:    return {1, CT_SKILL,  TT_SELF,      CMF_DEFEND,                    0, 0,  11, 15,  0, 0};
        case CardId::ULTIMATE_STRIKE:    return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_STRIKE,                   14, 20,  0, 0,   0, 0};
        case CardId::VOLLEY:             return {0, CT_ATTACK, TT_ALL_ENEMY, CMF_XCOST,                    10, 14,  0, 0,   0, 0};

        // Singleplayer Ancient Cards (19 new cards; Break & Corruption already above)
        case CardId::ABUNDANCE:          return {1, CT_SKILL,  TT_SELF,      CMF_EXHAUST | CMF_UPG_COST1,              0, 0,   0, 0,   0, 0};
        case CardId::APOTHEOSIS:         return {2, CT_SKILL,  TT_SELF,      CMF_EXHAUST | CMF_INNATE | CMF_UPG_COST1, 0, 0,   0, 0,   0, 0};
        case CardId::APPARITION:         return {1, CT_SKILL,  TT_SELF,      CMF_ETHEREAL | CMF_EXHAUST | CMF_UPG_NO_ETHEREAL, 0, 0, 0, 0, 1, 1};
        case CardId::BIASED_COGNITION:   return {1, CT_POWER,  TT_SELF,      CMF_NONE,                                 0, 0,   0, 0,   5, 6};
        case CardId::BRIGHTEST_FLAME:    return {0, CT_SKILL,  TT_SELF,      CMF_NONE,                                 2, 2,   0, 0,   2, 3}; // dmg=maxHpLoss, magic=energy&draw
        case CardId::DIVINE_SHOT:        return {0, CT_ATTACK, TT_ANY_ENEMY, CMF_RETAIN,                              40, 50,  0, 0,   0, 0};
        case CardId::FORBIDDEN_GRIMOIRE: return {2, CT_POWER,  TT_SELF,      CMF_UPG_COST1,                            0, 0,   0, 0,   1, 1};
        case CardId::LOST_LUTE:          return {3, CT_POWER,  TT_SELF,      CMF_UPG_COST1,                            0, 0,   0, 0,   1, 1};
        case CardId::MAUL:               return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,                                 5, 6,   2, 2,   2, 3}; // blk=hits, magic=increase
        case CardId::METEOR_SHOWER:      return {0, CT_ATTACK, TT_ALL_ENEMY, CMF_NONE,                                14, 21,  0, 0,   2, 2};
        case CardId::NEOWS_FURY:         return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_EXHAUST,                             10, 14,  0, 0,   2, 3};
        case CardId::PROTECTOR:          return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_UPG_COST1,                           10, 15,  0, 0,   0, 0};
        case CardId::QUADCAST:           return {1, CT_SKILL,  TT_SELF,      CMF_UPG_COST1,                            0, 0,   0, 0,   4, 4};
        case CardId::RELAX:              return {3, CT_SKILL,  TT_SELF,      CMF_EXHAUST,                              0, 0,  16, 18,  2, 3};
        case CardId::SUPPRESS:           return {0, CT_ATTACK, TT_ANY_ENEMY, CMF_INNATE,                              11, 17,  0, 0,   3, 5};
        case CardId::THE_SEALED_THRONE:  return {1, CT_POWER,  TT_SELF,      CMF_UPG_COST1,                            0, 0,   0, 0,   1, 1};
        case CardId::WHISTLE:            return {2, CT_ATTACK, TT_ANY_ENEMY, CMF_EXHAUST,                             33, 44,  0, 0,   0, 0};
        case CardId::WISH:               return {0, CT_SKILL,  TT_SELF,      CMF_EXHAUST | CMF_UPG_RETAIN,             0, 0,   0, 0,   0, 0};
        case CardId::WRAITH_FORM:        return {3, CT_POWER,  TT_SELF,      CMF_NONE,                                 0, 0,   0, 0,   2, 3};

        // Singleplayer Event Cards (23 cards)
        case CardId::BYRD_SWOOP:         return {0, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,                                14, 18,  0, 0,   0, 0};
        case CardId::CALTROPS:           return {1, CT_POWER,  TT_SELF,      CMF_NONE,                                 0, 0,   0, 0,   3, 5};
        case CardId::CLASH:              return {0, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,                                14, 18,  0, 0,   0, 0};
        case CardId::DINGY_DAGGER:       return {0, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,                                 7, 11,  0, 0,   0, 0};
        case CardId::DISTRACTION:        return {1, CT_SKILL,  TT_SELF,      CMF_EXHAUST | CMF_UPG_COST1,              0, 0,   0, 0,   0, 0};
        case CardId::DUAL_WIELD:         return {1, CT_SKILL,  TT_SELF,      CMF_NONE,                                 0, 0,   0, 0,   1, 2};
        case CardId::ENLIGHTENMENT:      return {0, CT_SKILL,  TT_SELF,      CMF_NONE,                                 0, 0,   0, 0,   0, 0};
        case CardId::ENTRENCH:           return {2, CT_SKILL,  TT_SELF,      CMF_UPG_COST1,                            0, 0,   0, 0,   0, 0};
        case CardId::EXTERMINATE:        return {1, CT_ATTACK, TT_ALL_ENEMY, CMF_NONE,                                 3, 4,   0, 0,   4, 4};
        case CardId::FEEDING_FRENZY:     return {0, CT_SKILL,  TT_SELF,      CMF_NONE,                                 0, 0,   0, 0,   5, 7};
        case CardId::GOD_BYRD:           return {0, CT_SKILL,  TT_SELF,      CMF_NONE,                                 0, 0,   0, 0,  30, 40};
        case CardId::HELLO_WORLD:        return {1, CT_POWER,  TT_SELF,      CMF_UPG_INNATE,                           0, 0,   0, 0,   1, 1};
        case CardId::MAD_SCIENCE:        return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_UPG_INNATE,                          12, 12,  8, 8,   0, 0};
        case CardId::METAMORPHOSIS:      return {2, CT_SKILL,  TT_SELF,      CMF_EXHAUST,                              0, 0,   0, 0,   3, 5};
        case CardId::MIGHTY_SHIELD:      return {1, CT_SKILL,  TT_SELF,      CMF_NONE,                                 0, 0,  20, 25,  3, 3};
        case CardId::MIGHTY_WEAPON:      return {1, CT_ATTACK, TT_ALL_ENEMY, CMF_NONE,                                25, 30,  0, 0,   2, 2};
        case CardId::OUTMANEUVER:        return {1, CT_SKILL,  TT_SELF,      CMF_NONE,                                 0, 0,   0, 0,   2, 3};
        case CardId::PECK:               return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,                                 2, 2,   0, 0,   3, 4};
        case CardId::REBOUND:            return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,                                 9, 12,  0, 0,   1, 1};
        case CardId::RIP_AND_TEAR:       return {1, CT_ATTACK, TT_ALL_ENEMY, CMF_NONE,                                 7, 9,   0, 0,   2, 2};
        case CardId::SQUASH:             return {1, CT_ATTACK, TT_ANY_ENEMY, CMF_NONE,                                10, 12,  0, 0,   2, 3};
        case CardId::STACK:              return {1, CT_SKILL,  TT_SELF,      CMF_NONE,                                 0, 0,   0, 3,   0, 0};
        case CardId::TORIC_TOUGHNESS:    return {2, CT_SKILL,  TT_SELF,      CMF_NONE,                                 0, 0,   5, 7,   2, 2};
        case CardId::UNDEATH:            return {0, CT_SKILL,  TT_SELF,      CMF_NONE,                                 0, 0,   7, 9,   0, 0};

        default:                       return {1, CT_SKILL,  TT_SELF,      CMF_NONE,   0, 0,   0, 0,   0, 0};
            }
        };
        std::array<CardMeta, NUM_CARDS + 1> tbl{};
        for (int i = 0; i <= NUM_CARDS; ++i) {
            tbl[static_cast<size_t>(i)] = eval(static_cast<CardId>(i));
        }
        return tbl;
    }();
    const uint16_t idx = static_cast<uint16_t>(id);
    return (idx <= NUM_CARDS) ? kCardMetaTable[idx] : CardMeta{1, CT_SKILL, TT_SELF, CMF_NONE, 0, 0, 0, 0, 0, 0};
}

inline bool is_strike_card(CardId id) noexcept {
    return (get_card_meta(id).meta_flags & CMF_STRIKE) != 0;
}

inline bool is_defend_card(CardId id) noexcept {
    return (get_card_meta(id).meta_flags & CMF_DEFEND) != 0;
}

// O(1) lookup: true iff card is an Ironclad, supported Colorless, Ancient, or Event card
// (explicitly excludes CardId::NONE, CardId::SPLASH, and all other characters' class cards).
inline bool is_ironclad_supported_card(CardId id) noexcept {
    static const std::array<uint8_t, NUM_CARDS + 1> kSupported = []() {
        std::array<uint8_t, NUM_CARDS + 1> tbl{};
        auto mark = [&](CardId cid) {
            const uint16_t idx = static_cast<uint16_t>(cid);
            if (idx > 0 && idx <= NUM_CARDS) tbl[idx] = 1;
        };
        for (CardId cid : kAllIroncladCards) mark(cid);
        for (CardId cid : kAllNeutralCards) mark(cid);
        mark(CardId::MAD_SCIENCE);
        mark(CardId::DOWSING);
        mark(CardId::SPOILS_MAP);
        mark(CardId::BYRDONIS_EGG);
        mark(CardId::LANTERN_KEY);
        tbl[static_cast<uint16_t>(CardId::SPLASH)] = 0;
        return tbl;
    }();
    const uint16_t idx = static_cast<uint16_t>(id);
    return (idx > 0 && idx <= NUM_CARDS) && (kSupported[idx] != 0);
}

inline bool is_rare_card(CardId id) noexcept {
    switch (id) {
        // 25 Ironclad Rares
        case CardId::AGGRESSION: case CardId::BARRICADE: case CardId::BRAND: case CardId::CASCADE:
        case CardId::CONFLAGRATION: case CardId::CRIMSON_MANTLE: case CardId::DARK_EMBRACE:
        case CardId::DEMON_FORM: case CardId::DOMINATE: case CardId::FEED: case CardId::FIEND_FIRE:
        case CardId::HELLRAISER: case CardId::IMPERVIOUS: case CardId::JUGGERNAUT: case CardId::MANGLE:
        case CardId::NOT_YET: case CardId::OFFERING: case CardId::ONE_TWO_PUNCH: case CardId::PACTS_END:
        case CardId::PRIMAL_FORCE: case CardId::PYRE: case CardId::STOKE: case CardId::TEAR_ASUNDER:
        case CardId::THRASH: case CardId::UNMOVABLE:
        // 22 SP Colorless Rares
        case CardId::ALCHEMIZE: case CardId::ANOINTED: case CardId::BEAT_DOWN: case CardId::BOLAS:
        case CardId::CALAMITY: case CardId::ENTROPY: case CardId::ETERNAL_ARMOR: case CardId::GOLD_AXE:
        case CardId::HAND_OF_GREED: case CardId::HIDDEN_GEM: case CardId::JACKPOT:
        case CardId::MASTER_OF_STRATEGY: case CardId::MAYHEM: case CardId::MY_SHINIES:
        case CardId::NOSTALGIA: case CardId::REND: case CardId::ROLLING_BOULDER: case CardId::SCRAWL:
        case CardId::SECRET_TECHNIQUE: case CardId::SECRET_WEAPON: case CardId::SPLASH:
        case CardId::THE_GAMBIT:
            return true;
        default:
            return false;
    }
}

inline bool is_card_playable_type(CardId id, CardType t) noexcept {
    if (id == CardId::SLIMED || id == CardId::BECKON || id == CardId::FRANTIC_ESCAPE ||
        id == CardId::TOXIC || id == CardId::DEBRIS ||
        id == CardId::ENTHRALLED || id == CardId::SPORE_MIND) return true;
    return t != CT_STATUS && t != CT_CURSE;
}

// Effective CardType/TargetType helper (handles live-synced MadScience Skill/Power variants packed in c.misc!)
inline CardType get_effective_card_type(const CardInstance& c, const CardMeta& m) noexcept {
    if (c.id == CardId::MAD_SCIENCE && (c.misc & 0x4000)) {
        int tc = (c.misc >> 8) & 0x3;
        if (tc == 2) return CT_SKILL;
        if (tc == 3) return CT_POWER;
        return CT_ATTACK;
    }
    return m.type;
}

inline TargetType get_effective_card_target(const CardInstance& c, const CardMeta& m) noexcept {
    if (c.id == CardId::MAD_SCIENCE && (c.misc & 0x4000)) {
        int tc = (c.misc >> 8) & 0x3;
        return (tc == 1) ? TT_ANY_ENEMY : TT_SELF;
    }
    return m.target;
}

// Fast pre-hoisted card cost helper (zero repeated PowerMap linear scans in hot loops!)
inline int8_t get_card_cost_fast(
    const CombatState& s,
    const CardInstance& c,
    const CardMeta& m,
    CardType eff_type,
    bool has_corrupt,
    bool has_free_atk,
    bool dampened,
    int16_t tangled) noexcept
{
    if (m.meta_flags & CMF_XCOST) return s.player.energy;
    if (c.flags & (CF_FREE_TURN | CF_FREE_COMBAT)) return 0;
    if ((s.player.relic_mask2 & RF2_BRILLIANT_SCARF) && s.player.manual_cards_played_turn == 5) return 0;
    if (eff_type == CT_SKILL && has_corrupt) return 0;
    if (eff_type == CT_ATTACK && has_free_atk) return 0;

    int cost = (c.cost_override >= 0)
        ? c.cost_override
        : ((c.enchant_id == static_cast<uint8_t>(EnchantId::TEZCATARAS_EMBER)) ? 0 : m.cost);
    if (!dampened && (c.flags & CF_UPGRADED) && (m.meta_flags & CMF_UPG_COST1) &&
        c.cost_override < 0 && c.enchant_id != static_cast<uint8_t>(EnchantId::TEZCATARAS_EMBER)) {
        cost = std::max(0, cost - 1);
    }
    cost += c.cost_delta_until_played;
    cost += c.cost_delta_turn;
    if (c.id == CardId::FRANTIC_ESCAPE) {
        cost += c.misc; // Frantic Escape permanently increases cost by +1 each time played!
    }
    if (eff_type == CT_ATTACK && tangled > 0) {
        cost += tangled;
    }
    if (eff_type == CT_POWER) {
        if (s.player.relic_mask2 & RF2_SPIKED_GAUNTLETS) cost += 1;
        int16_t curious = s.player.powers.get(PowerId::CURIOUS_POWER);
        if (curious > 0 && cost > 0) cost = std::max(0, cost - static_cast<int>(curious));
    }
    if (c.id == CardId::STOMP) {
        cost -= static_cast<int>(s.player.attacks_played_turn);
    }
    return static_cast<int8_t>(std::max(0, cost));
}

inline int8_t get_card_cost_in_combat(const CombatState& s, const CardInstance& c) noexcept {
    const CardMeta m = get_card_meta(c.id);
    const CardType eff_type = get_effective_card_type(c, m);
    bool has_corrupt = false, has_free_atk = false, dampened = false;
    int16_t tangled = 0;
    if (s.player.powers.count > 0) {
        for (int pi = 0; pi < s.player.powers.count; ++pi) {
            const PowerSlot& ps = s.player.powers.slots[pi];
            if (ps.id == PowerId::CORRUPTION_POWER) has_corrupt = (ps.amount > 0);
            else if (ps.id == PowerId::FREE_ATTACK_POWER) has_free_atk = (ps.amount > 0);
            else if (ps.id == PowerId::DAMPEN_POWER) dampened = (ps.amount > 0);
            else if (ps.id == PowerId::TANGLED_POWER) tangled = ps.amount;
        }
    }
    return get_card_cost_fast(s, c, m, eff_type, has_corrupt, has_free_atk, dampened, tangled);
}

} // namespace sts2
