#pragma once
#include <array>
#include <cstdint>
#include "sts2/core/generated_ids.hpp"
#include "sts2/core/state.hpp"

namespace sts2 {

// ============================================================================
// Complete Singleplayer Silent Card Pool (STS2 v0.114.0)
// 86 Singleplayer cards (91 total in SilentCardPool minus 5 MultiplayerOnly:
// BLADE_SYMPHONY, CONCOCT, FADE, FLANKING, SNEAKY) + Token card SHIV = 87 cards.
// ============================================================================

static constexpr CardId kAllSilentCards[] = {
    CardId::ABRASIVE,          CardId::ACCELERANT,        CardId::ACCURACY,          CardId::ACROBATICS,
    CardId::ADRENALINE,        CardId::AFTERIMAGE,        CardId::ANTICIPATE,        CardId::ASSASSINATE,
    CardId::BACKFLIP,          CardId::BACKSTAB,          CardId::BLADE_OF_INK,      CardId::BLADE_DANCE,
    CardId::BLUR,              CardId::BOUNCING_FLASK,    CardId::BUBBLE_BUBBLE,     CardId::BULLET_TIME,
    CardId::BURST,             CardId::CALCULATED_GAMBLE, CardId::CLOAK_AND_DAGGER,  CardId::CORROSIVE_WAVE,
    CardId::DAGGER_SPRAY,      CardId::DAGGER_THROW,      CardId::DASH,              CardId::DEADLY_POISON,
    CardId::DEFEND_SILENT,     CardId::DEFLECT,           CardId::DODGE_AND_ROLL,    CardId::ECHOING_SLASH,
    CardId::ENVENOM,           CardId::ESCAPE_PLAN,       CardId::EXPERTISE,         CardId::EXPOSE,
    CardId::FAN_OF_KNIVES,     CardId::FINISHER,          CardId::FLECHETTES,        CardId::FLICK_FLACK,
    CardId::FOOTWORK,          CardId::GRAND_FINALE,      CardId::HAND_TRICK,        CardId::HAZE,
    CardId::HIDDEN_DAGGERS,    CardId::INFINITE_BLADES,   CardId::KNIFE_TRAP,        CardId::LEADING_STRIKE,
    CardId::LEG_SWEEP,         CardId::MALAISE,           CardId::MASTER_PLANNER,    CardId::MEMENTO_MORI,
    CardId::MIRAGE,            CardId::MURDER,            CardId::NEUTRALIZE,        CardId::NIGHTMARE,
    CardId::NOXIOUS_FUMES,     CardId::OUTBREAK,          CardId::PHANTOM_BLADES,    CardId::PIERCING_WAIL,
    CardId::PINPOINT,          CardId::POISONED_STAB,     CardId::POUNCE,            CardId::PRECISE_CUT,
    CardId::PREDATOR,          CardId::PREPARED,          CardId::REFLEX,            CardId::RICOCHET,
    CardId::SERPENT_FORM,      CardId::SHADOW_STEP,       CardId::SHADOWMELD,        CardId::SIDESTEP,
    CardId::SKEWER,            CardId::SLICE,             CardId::SNAKEBITE,         CardId::SPEEDSTER,
    CardId::STORM_OF_STEEL,    CardId::STRANGLE,          CardId::STRIKE_SILENT,     CardId::SUCKER_PUNCH,
    CardId::SUPPRESS,          CardId::SURVIVOR,          CardId::TACTICIAN,         CardId::THE_HUNT,
    CardId::TOOLS_OF_THE_TRADE,CardId::TRACKING,          CardId::UNTOUCHABLE,       CardId::UP_MY_SLEEVE,
    CardId::WELL_LAID_PLANS,   CardId::WRAITH_FORM,
};
static constexpr int kNumSilentCards = static_cast<int>(sizeof(kAllSilentCards) / sizeof(kAllSilentCards[0]));

// Generatable in-combat Silent Attacks (23 cards; excludes Basic Strike/Neutralize, Ancient Suppress, and TheHunt!)
static constexpr CardId kSilentAttackCards[] = {
    CardId::ASSASSINATE,    CardId::BACKSTAB,       CardId::DAGGER_SPRAY,   CardId::DAGGER_THROW,
    CardId::DASH,           CardId::ECHOING_SLASH,  CardId::FINISHER,       CardId::FLECHETTES,
    CardId::FLICK_FLACK,    CardId::GRAND_FINALE,   CardId::LEADING_STRIKE, CardId::MEMENTO_MORI,
    CardId::MURDER,         CardId::PINPOINT,       CardId::POISONED_STAB,  CardId::POUNCE,
    CardId::PRECISE_CUT,    CardId::PREDATOR,       CardId::RICOCHET,       CardId::SKEWER,
    CardId::SLICE,          CardId::STRANGLE,       CardId::SUCKER_PUNCH,
};
static constexpr int kNumSilentAttacks = static_cast<int>(sizeof(kSilentAttackCards) / sizeof(kSilentAttackCards[0]));

// Generatable in-combat Silent Powers (16 cards; excludes Ancient WraithForm!)
static constexpr CardId kSilentPowerCards[] = {
    CardId::ABRASIVE,       CardId::ACCELERANT,     CardId::ACCURACY,       CardId::AFTERIMAGE,
    CardId::ENVENOM,        CardId::FAN_OF_KNIVES,  CardId::FOOTWORK,       CardId::INFINITE_BLADES,
    CardId::MASTER_PLANNER, CardId::NOXIOUS_FUMES,  CardId::PHANTOM_BLADES, CardId::SERPENT_FORM,
    CardId::SPEEDSTER,      CardId::TOOLS_OF_THE_TRADE, CardId::TRACKING,   CardId::WELL_LAID_PLANS,
};
static constexpr int kNumSilentPowers = static_cast<int>(sizeof(kSilentPowerCards) / sizeof(kSilentPowerCards[0]));

// Generatable in-combat Silent Skills (39 cards; excludes Basic Defend/Survivor and Nightmare!)
static constexpr CardId kSilentSkillCards[] = {
    CardId::ACROBATICS,        CardId::ADRENALINE,        CardId::ANTICIPATE,        CardId::BACKFLIP,
    CardId::BLADE_DANCE,       CardId::BLADE_OF_INK,      CardId::BLUR,              CardId::BOUNCING_FLASK,
    CardId::BUBBLE_BUBBLE,     CardId::BULLET_TIME,       CardId::BURST,             CardId::CALCULATED_GAMBLE,
    CardId::CLOAK_AND_DAGGER,  CardId::CORROSIVE_WAVE,    CardId::DEADLY_POISON,     CardId::DEFLECT,
    CardId::DODGE_AND_ROLL,    CardId::ESCAPE_PLAN,       CardId::EXPERTISE,         CardId::EXPOSE,
    CardId::HAND_TRICK,        CardId::HAZE,              CardId::HIDDEN_DAGGERS,    CardId::KNIFE_TRAP,
    CardId::LEG_SWEEP,         CardId::MALAISE,           CardId::MIRAGE,            CardId::OUTBREAK,
    CardId::PIERCING_WAIL,     CardId::PREPARED,          CardId::REFLEX,            CardId::SHADOWMELD,
    CardId::SHADOW_STEP,       CardId::SIDESTEP,          CardId::SNAKEBITE,         CardId::STORM_OF_STEEL,
    CardId::TACTICIAN,         CardId::UNTOUCHABLE,       CardId::UP_MY_SLEEVE,
};
static constexpr int kNumSilentSkills = static_cast<int>(sizeof(kSilentSkillCards) / sizeof(kSilentSkillCards[0]));

// Generatable Silent card helper (78 cards: 23 Attacks + 16 Powers + 39 Skills)
static constexpr int kNumSilentGeneratable = kNumSilentAttacks + kNumSilentPowers + kNumSilentSkills;
inline CardId get_silent_generatable_card(int idx) noexcept {
    if (idx < kNumSilentAttacks) return kSilentAttackCards[idx];
    idx -= kNumSilentAttacks;
    if (idx < kNumSilentPowers) return kSilentPowerCards[idx];
    idx -= kNumSilentPowers;
    return kSilentSkillCards[idx % kNumSilentSkills];
}

// 0-cost non-X generatable Silent cards (14 cards, for Jackpot generation)
static constexpr CardId kSilentZeroCostCards[] = {
    CardId::ADRENALINE,     CardId::ANTICIPATE,     CardId::ASSASSINATE,       CardId::BACKSTAB,
    CardId::CALCULATED_GAMBLE, CardId::DEFLECT,     CardId::ESCAPE_PLAN,       CardId::EXPOSE,
    CardId::GRAND_FINALE,   CardId::HIDDEN_DAGGERS, CardId::PRECISE_CUT,       CardId::PREPARED,
    CardId::SIDESTEP,       CardId::SLICE,
};
static constexpr int kNumSilentZeroCost = static_cast<int>(sizeof(kSilentZeroCostCards) / sizeof(kSilentZeroCostCards[0]));

// Draftable Silent cards by rarity (20 Common, 35 Uncommon, 25 Rare)
static constexpr CardId kDraftSilCommon[20] = {
    CardId::ANTICIPATE,     CardId::BACKFLIP,       CardId::BLADE_DANCE,    CardId::CLOAK_AND_DAGGER,
    CardId::DAGGER_SPRAY,   CardId::DAGGER_THROW,   CardId::DEADLY_POISON,  CardId::DEFLECT,
    CardId::DODGE_AND_ROLL, CardId::FLICK_FLACK,    CardId::LEADING_STRIKE, CardId::PIERCING_WAIL,
    CardId::POISONED_STAB,  CardId::PREDATOR,       CardId::PREPARED,       CardId::RICOCHET,
    CardId::SLICE,          CardId::SNAKEBITE,      CardId::SUCKER_PUNCH,   CardId::UNTOUCHABLE,
};
static constexpr int kNum_kDraftSilCommon = 20;

static constexpr CardId kDraftSilUncommon[35] = {
    CardId::ACCELERANT,     CardId::ACCURACY,       CardId::ACROBATICS,        CardId::BACKSTAB,
    CardId::BLUR,           CardId::BOUNCING_FLASK, CardId::BUBBLE_BUBBLE,     CardId::CALCULATED_GAMBLE,
    CardId::DASH,           CardId::ECHOING_SLASH,  CardId::ESCAPE_PLAN,       CardId::EXPERTISE,
    CardId::EXPOSE,         CardId::FINISHER,       CardId::FLECHETTES,        CardId::FOOTWORK,
    CardId::HAND_TRICK,     CardId::HAZE,           CardId::HIDDEN_DAGGERS,    CardId::INFINITE_BLADES,
    CardId::LEG_SWEEP,      CardId::MEMENTO_MORI,   CardId::MIRAGE,            CardId::NOXIOUS_FUMES,
    CardId::PHANTOM_BLADES, CardId::PINPOINT,       CardId::POUNCE,            CardId::PRECISE_CUT,
    CardId::REFLEX,         CardId::SIDESTEP,       CardId::SKEWER,            CardId::SPEEDSTER,
    CardId::STRANGLE,       CardId::TACTICIAN,      CardId::UP_MY_SLEEVE,
};
static constexpr int kNum_kDraftSilUncommon = 35;

static constexpr CardId kDraftSilRare[25] = {
    CardId::ABRASIVE,       CardId::ADRENALINE,     CardId::AFTERIMAGE,        CardId::ASSASSINATE,
    CardId::BLADE_OF_INK,   CardId::BULLET_TIME,    CardId::BURST,             CardId::CORROSIVE_WAVE,
    CardId::ENVENOM,        CardId::FAN_OF_KNIVES,  CardId::GRAND_FINALE,      CardId::KNIFE_TRAP,
    CardId::MALAISE,        CardId::MASTER_PLANNER, CardId::MURDER,            CardId::NIGHTMARE,
    CardId::OUTBREAK,       CardId::SERPENT_FORM,   CardId::SHADOWMELD,        CardId::SHADOW_STEP,
    CardId::STORM_OF_STEEL, CardId::THE_HUNT,       CardId::TOOLS_OF_THE_TRADE,CardId::TRACKING,
    CardId::WELL_LAID_PLANS,
};
static constexpr int kNum_kDraftSilRare = 25;

// Shop & typed draft pools for Silent (exact STS2 v0.114.0 rarity x type splits)
static constexpr CardId kSilAtkCommon[9] = {
    CardId::DAGGER_SPRAY,   CardId::DAGGER_THROW,   CardId::FLICK_FLACK,    CardId::LEADING_STRIKE,
    CardId::POISONED_STAB,  CardId::PREDATOR,       CardId::RICOCHET,       CardId::SLICE,
    CardId::SUCKER_PUNCH,
};
static constexpr int kNum_kSilAtkCommon = 9;

static constexpr CardId kSilAtkUncommon[11] = {
    CardId::BACKSTAB,       CardId::DASH,           CardId::ECHOING_SLASH,  CardId::FINISHER,
    CardId::FLECHETTES,     CardId::MEMENTO_MORI,   CardId::PINPOINT,       CardId::POUNCE,
    CardId::PRECISE_CUT,    CardId::SKEWER,         CardId::STRANGLE,
};
static constexpr int kNum_kSilAtkUncommon = 11;

static constexpr CardId kSilAtkRare[4] = {
    CardId::ASSASSINATE,    CardId::GRAND_FINALE,   CardId::MURDER,         CardId::THE_HUNT,
};
static constexpr int kNum_kSilAtkRare = 4;

static constexpr CardId kSilSklCommon[11] = {
    CardId::ANTICIPATE,     CardId::BACKFLIP,       CardId::BLADE_DANCE,    CardId::CLOAK_AND_DAGGER,
    CardId::DEADLY_POISON,  CardId::DEFLECT,        CardId::DODGE_AND_ROLL, CardId::PIERCING_WAIL,
    CardId::PREPARED,       CardId::SNAKEBITE,      CardId::UNTOUCHABLE,
};
static constexpr int kNum_kSilSklCommon = 11;

static constexpr CardId kSilSklUncommon[17] = {
    CardId::ACROBATICS,     CardId::BLUR,           CardId::BOUNCING_FLASK,    CardId::BUBBLE_BUBBLE,
    CardId::CALCULATED_GAMBLE, CardId::ESCAPE_PLAN, CardId::EXPERTISE,         CardId::EXPOSE,
    CardId::HAND_TRICK,     CardId::HAZE,           CardId::HIDDEN_DAGGERS,    CardId::LEG_SWEEP,
    CardId::MIRAGE,         CardId::REFLEX,         CardId::SIDESTEP,          CardId::TACTICIAN,
    CardId::UP_MY_SLEEVE,
};
static constexpr int kNum_kSilSklUncommon = 17;

static constexpr CardId kSilSklRare[12] = {
    CardId::ADRENALINE,     CardId::BLADE_OF_INK,   CardId::BULLET_TIME,    CardId::BURST,
    CardId::CORROSIVE_WAVE, CardId::KNIFE_TRAP,     CardId::MALAISE,        CardId::NIGHTMARE,
    CardId::OUTBREAK,       CardId::SHADOWMELD,     CardId::SHADOW_STEP,    CardId::STORM_OF_STEEL,
};
static constexpr int kNum_kSilSklRare = 12;

static constexpr CardId kSilPwrUncommon[7] = {
    CardId::ACCELERANT,     CardId::ACCURACY,       CardId::FOOTWORK,       CardId::INFINITE_BLADES,
    CardId::NOXIOUS_FUMES,  CardId::PHANTOM_BLADES, CardId::SPEEDSTER,
};
static constexpr int kNum_kSilPwrUncommon = 7;

static constexpr CardId kSilPwrRare[9] = {
    CardId::ABRASIVE,       CardId::AFTERIMAGE,     CardId::ENVENOM,        CardId::FAN_OF_KNIVES,
    CardId::MASTER_PLANNER, CardId::SERPENT_FORM,   CardId::TOOLS_OF_THE_TRADE, CardId::TRACKING,
    CardId::WELL_LAID_PLANS,
};
static constexpr int kNum_kSilPwrRare = 9;

// Silent-specific potion pools (replace Ironclad's BloodPotion/Ashwater/SoldiersStew with PoisonPotion/CunningPotion/GhostInAJar)
static constexpr PotionId kSilentPotionPoolCommon[16] = {
    PotionId::POISON_POTION, PotionId::FIRE_POTION, PotionId::BLOCK_POTION, PotionId::ENERGY_POTION,
    PotionId::STRENGTH_POTION, PotionId::DEXTERITY_POTION, PotionId::FLEX_POTION, PotionId::SPEED_POTION,
    PotionId::SWIFT_POTION, PotionId::WEAK_POTION, PotionId::VULNERABLE_POTION, PotionId::EXPLOSIVE_AMPOULE,
    PotionId::ATTACK_POTION, PotionId::SKILL_POTION, PotionId::POWER_POTION, PotionId::COLORLESS_POTION,
};
static constexpr int kNum_kSilentPotionPoolCommon = 16;

static constexpr PotionId kSilentPotionPoolUncommon[16] = {
    PotionId::BLESSING_OF_THE_FORGE, PotionId::LIQUID_BRONZE, PotionId::HEART_OF_IRON, PotionId::REGEN_POTION,
    PotionId::FORTIFIER, PotionId::DUPLICATOR, PotionId::FYSH_OIL, PotionId::CURE_ALL,
    PotionId::CLARITY, PotionId::POTION_OF_BINDING, PotionId::POWDERED_DEMISE, PotionId::RADIANT_TINCTURE,
    PotionId::STABLE_SERUM, PotionId::CUNNING_POTION, PotionId::GAMBLERS_BREW, PotionId::TOUCH_OF_INSANITY,
};
static constexpr int kNum_kSilentPotionPoolUncommon = 16;

static constexpr PotionId kSilentPotionPoolRare[16] = {
    PotionId::GHOST_IN_A_JAR, PotionId::SHACKLING_POTION, PotionId::GIGANTIFICATION_POTION, PotionId::LUCKY_TONIC,
    PotionId::MAZALETHS_GIFT, PotionId::SHIP_IN_A_BOTTLE, PotionId::BEETLE_JUICE, PotionId::FAIRY_IN_A_BOTTLE,
    PotionId::FRUIT_JUICE, PotionId::SNECKO_OIL, PotionId::DISTILLED_CHAOS, PotionId::BOTTLED_POTENTIAL,
    PotionId::OROBIC_ACID, PotionId::ENTROPIC_BREW, PotionId::LIQUID_MEMORIES, PotionId::DROPLET_OF_PRECOGNITION,
};
static constexpr int kNum_kSilentPotionPoolRare = 16;

inline bool is_silent_rare_card(CardId id) noexcept {
    switch (id) {
        case CardId::ABRASIVE: case CardId::ADRENALINE: case CardId::AFTERIMAGE: case CardId::ASSASSINATE:
        case CardId::BLADE_OF_INK: case CardId::BULLET_TIME: case CardId::BURST: case CardId::CORROSIVE_WAVE:
        case CardId::ENVENOM: case CardId::FAN_OF_KNIVES: case CardId::GRAND_FINALE: case CardId::KNIFE_TRAP:
        case CardId::MALAISE: case CardId::MASTER_PLANNER: case CardId::MURDER: case CardId::NIGHTMARE:
        case CardId::OUTBREAK: case CardId::SERPENT_FORM: case CardId::SHADOWMELD: case CardId::SHADOW_STEP:
        case CardId::STORM_OF_STEEL: case CardId::THE_HUNT: case CardId::TOOLS_OF_THE_TRADE: case CardId::TRACKING:
        case CardId::WELL_LAID_PLANS:
            return true;
        default:
            return false;
    }
}

inline bool is_silent_uncommon_card(CardId id) noexcept {
    switch (id) {
        case CardId::ACCELERANT: case CardId::ACCURACY: case CardId::ACROBATICS: case CardId::BACKSTAB:
        case CardId::BLUR: case CardId::BOUNCING_FLASK: case CardId::BUBBLE_BUBBLE: case CardId::CALCULATED_GAMBLE:
        case CardId::DASH: case CardId::ECHOING_SLASH: case CardId::ESCAPE_PLAN: case CardId::EXPERTISE:
        case CardId::EXPOSE: case CardId::FINISHER: case CardId::FLECHETTES: case CardId::FOOTWORK:
        case CardId::HAND_TRICK: case CardId::HAZE: case CardId::HIDDEN_DAGGERS: case CardId::INFINITE_BLADES:
        case CardId::LEG_SWEEP: case CardId::MEMENTO_MORI: case CardId::MIRAGE: case CardId::NOXIOUS_FUMES:
        case CardId::PHANTOM_BLADES: case CardId::PINPOINT: case CardId::POUNCE: case CardId::PRECISE_CUT:
        case CardId::REFLEX: case CardId::SIDESTEP: case CardId::SKEWER: case CardId::SPEEDSTER:
        case CardId::STRANGLE: case CardId::TACTICIAN: case CardId::UP_MY_SLEEVE:
            return true;
        default:
            return false;
    }
}

inline bool is_silent_class_relic(RelicId id) noexcept {
    switch (id) {
        case RelicId::RING_OF_THE_SNAKE:
        case RelicId::RING_OF_THE_DRAKE:
        case RelicId::SNECKO_SKULL:
        case RelicId::TINGSHA:
        case RelicId::TWISTED_FUNNEL:
        case RelicId::HELICAL_DART:
        case RelicId::PAPER_KRANE:
        case RelicId::TOUGH_BANDAGES:
        case RelicId::NINJA_SCROLL:
            return true;
        default:
            return false;
    }
}

// Companion Silent Relic Catalog (catalog indices 264..272, preserving Ironclad/Shared 0..263 untouched!)
static constexpr uint16_t kSilentRelicCatBase = 264;
static constexpr uint16_t kNumSilentRelics    = 9;
static constexpr uint16_t kCatIdx_RING_OF_THE_SNAKE = 264;
static constexpr uint16_t kCatIdx_RING_OF_THE_DRAKE = 265;
static constexpr uint16_t kCatIdx_SNECKO_SKULL      = 266;
static constexpr uint16_t kCatIdx_TINGSHA           = 267;
static constexpr uint16_t kCatIdx_TWISTED_FUNNEL    = 268;
static constexpr uint16_t kCatIdx_HELICAL_DART      = 269;
static constexpr uint16_t kCatIdx_PAPER_KRANE       = 270;
static constexpr uint16_t kCatIdx_TOUGH_BANDAGES    = 271;
static constexpr uint16_t kCatIdx_NINJA_SCROLL      = 272;

struct SilentRelicCatalogEntry {
    RelicId  id;
    uint8_t  rarity;           // 1=Starter,2=Common,3=Uncommon,4=Rare,5=Shop
    uint8_t  allowed_in_shops;
    uint16_t silent_flag;      // SilentRelicFlags bit
};

static constexpr SilentRelicCatalogEntry kSilentRelicCatalog[kNumSilentRelics] = {
    {RelicId::RING_OF_THE_SNAKE, 1, 0, SRF_RING_OF_THE_SNAKE}, // 264
    {RelicId::RING_OF_THE_DRAKE, 1, 0, SRF_RING_OF_THE_DRAKE}, // 265
    {RelicId::SNECKO_SKULL,      2, 1, SRF_SNECKO_SKULL},      // 266
    {RelicId::TINGSHA,           3, 1, SRF_TINGSHA},           // 267
    {RelicId::TWISTED_FUNNEL,    3, 1, SRF_TWISTED_FUNNEL},    // 268
    {RelicId::HELICAL_DART,      4, 1, SRF_HELICAL_DART},      // 269
    {RelicId::PAPER_KRANE,       4, 1, SRF_PAPER_KRANE},       // 270
    {RelicId::TOUGH_BANDAGES,    4, 1, SRF_TOUGH_BANDAGES},    // 271
    {RelicId::NINJA_SCROLL,      5, 1, SRF_NINJA_SCROLL},      // 272
};

inline uint16_t silent_relic_flag_for_id(RelicId id) noexcept {
    switch (id) {
        case RelicId::RING_OF_THE_SNAKE: return SRF_RING_OF_THE_SNAKE;
        case RelicId::RING_OF_THE_DRAKE: return SRF_RING_OF_THE_DRAKE;
        case RelicId::SNECKO_SKULL:      return SRF_SNECKO_SKULL;
        case RelicId::TINGSHA:           return SRF_TINGSHA;
        case RelicId::TWISTED_FUNNEL:    return SRF_TWISTED_FUNNEL;
        case RelicId::HELICAL_DART:      return SRF_HELICAL_DART;
        case RelicId::PAPER_KRANE:       return SRF_PAPER_KRANE;
        case RelicId::TOUGH_BANDAGES:    return SRF_TOUGH_BANDAGES;
        case RelicId::NINJA_SCROLL:      return SRF_NINJA_SCROLL;
        default:                         return SRF_NONE;
    }
}

} // namespace sts2
