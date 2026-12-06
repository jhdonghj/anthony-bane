#pragma once
#include <array>
#include <cstdint>
#include "sts2/core/generated_ids.hpp"
#include "sts2/core/state.hpp"

namespace sts2 {

// ============================================================================
// Complete Singleplayer Regent Card Pool (STS2 v0.114.0)
// 86 Singleplayer cards (91 total in RegentCardPool minus 5 MultiplayerOnly:
// CONSTELLATION, HAMMER_TIME, LARGESSE, PLOT, TUTOR) + 4 Token cards
// (SOVEREIGN_BLADE, MINION_DIVE_BOMB, MINION_SACRIFICE, MINION_STRIKE) + LUMINESCE/DEBRIS.
// ============================================================================

static constexpr CardId kAllRegentCards[] = {
    CardId::ALIGNMENT,           CardId::ARSENAL,            CardId::ASTRAL_PULSE,        CardId::BEAT_INTO_SHAPE,
    CardId::BEGONE,              CardId::BIG_BANG,           CardId::BLACK_HOLE,          CardId::BOMBARDMENT,
    CardId::BULWARK,             CardId::BUNDLE_OF_JOY,      CardId::CELESTIAL_MIGHT,     CardId::CHARGE,
    CardId::CHILD_OF_THE_STARS,  CardId::CLOAK_OF_STARS,     CardId::COLLISION_COURSE,    CardId::COMET,
    CardId::CONQUEROR,           CardId::CONVERGENCE,        CardId::COSMIC_INDIFFERENCE, CardId::CRASH_LANDING,
    CardId::CRESCENT_SPEAR,      CardId::CRUSH_UNDER,        CardId::DECISIONS_DECISIONS, CardId::DEFEND_REGENT,
    CardId::DEVASTATE,           CardId::DYING_STAR,         CardId::FALLING_STAR,        CardId::FOREGONE_CONCLUSION,
    CardId::FURNACE,             CardId::GAMMA_BLAST,        CardId::GATHER_LIGHT,        CardId::GENESIS,
    CardId::GLIMMER,             CardId::GLITTERSTREAM,      CardId::GLOW,                CardId::GUARDS,
    CardId::GUIDING_STAR,        CardId::HEAVENLY_DRILL,     CardId::HEGEMONY,            CardId::HEIRLOOM_HAMMER,
    CardId::HIDDEN_CACHE,        CardId::I_AM_INVINCIBLE,    CardId::KINGLY_KICK,         CardId::KINGLY_PUNCH,
    CardId::KNOCKOUT_BLOW,       CardId::KNOW_THY_PLACE,     CardId::LUNAR_BLAST,         CardId::MAKE_IT_SO,
    CardId::MANIFEST_AUTHORITY,  CardId::METEOR_SHOWER,      CardId::MONARCHS_GAZE,       CardId::MONOLOGUE,
    CardId::NEUTRON_AEGIS,       CardId::ORBIT,              CardId::PALE_BLUE_DOT,       CardId::PARRY,
    CardId::PARTICLE_WALL,       CardId::PATTER,             CardId::PHOTON_CUT,          CardId::PILLAR_OF_CREATION,
    CardId::PROPHESIZE,          CardId::QUASAR,             CardId::RADIATE,             CardId::REFINE_BLADE,
    CardId::REFLECT,             CardId::RESONANCE,          CardId::ROYAL_GAMBLE,        CardId::ROYALTIES,
    CardId::SEEKING_EDGE,        CardId::SEVEN_STARS,        CardId::SHINING_STRIKE,      CardId::SOLAR_STRIKE,
    CardId::SPECTRUM_SHIFT,      CardId::SPOILS_OF_BATTLE,   CardId::STARDUST,            CardId::STRIKE_REGENT,
    CardId::SUMMON_FORTH,        CardId::SUPERMASSIVE,       CardId::SWORD_SAGE,          CardId::TERRAFORMING,
    CardId::THE_SEALED_THRONE,   CardId::THE_SMITH,          CardId::TYRANNY,             CardId::VENERATE,
    CardId::VOID_FORM,           CardId::WROUGHT_IN_WAR,
};
static constexpr int kNumRegentCards = static_cast<int>(sizeof(kAllRegentCards) / sizeof(kAllRegentCards[0]));

// Generatable in-combat Regent Attacks (29 cards; excludes Basic Strike/FallingStar and Ancient MeteorShower)
static constexpr CardId kRegentAttackCards[] = {
    CardId::ASTRAL_PULSE,    CardId::BEAT_INTO_SHAPE, CardId::BOMBARDMENT,     CardId::CELESTIAL_MIGHT,
    CardId::COLLISION_COURSE,CardId::COMET,           CardId::CRASH_LANDING,   CardId::CRESCENT_SPEAR,
    CardId::CRUSH_UNDER,     CardId::DEVASTATE,       CardId::DYING_STAR,      CardId::GAMMA_BLAST,
    CardId::GUIDING_STAR,    CardId::HEAVENLY_DRILL,  CardId::HEGEMONY,        CardId::HEIRLOOM_HAMMER,
    CardId::KINGLY_KICK,     CardId::KINGLY_PUNCH,    CardId::KNOCKOUT_BLOW,   CardId::LUNAR_BLAST,
    CardId::MAKE_IT_SO,      CardId::PHOTON_CUT,      CardId::RADIATE,         CardId::SEVEN_STARS,
    CardId::SHINING_STRIKE,  CardId::SOLAR_STRIKE,    CardId::STARDUST,        CardId::SUPERMASSIVE,
    CardId::WROUGHT_IN_WAR,
};
static constexpr int kNumRegentAttacks = static_cast<int>(sizeof(kRegentAttackCards) / sizeof(kRegentAttackCards[0]));

// Generatable in-combat Regent Powers (16 cards; excludes Ancient TheSealedThrone and CanBeGeneratedInCombat=false Royalties)
static constexpr CardId kRegentPowerCards[] = {
    CardId::ARSENAL,         CardId::BLACK_HOLE,      CardId::CHILD_OF_THE_STARS, CardId::FURNACE,
    CardId::GENESIS,         CardId::MONARCHS_GAZE,   CardId::NEUTRON_AEGIS,      CardId::ORBIT,
    CardId::PALE_BLUE_DOT,   CardId::PARRY,           CardId::PILLAR_OF_CREATION, CardId::SEEKING_EDGE,
    CardId::SPECTRUM_SHIFT,  CardId::SWORD_SAGE,      CardId::TYRANNY,            CardId::VOID_FORM,
};
static constexpr int kNumRegentPowers = static_cast<int>(sizeof(kRegentPowerCards) / sizeof(kRegentPowerCards[0]));

// Generatable in-combat Regent Skills (34 cards; excludes Basic Defend/Venerate)
static constexpr CardId kRegentSkillCards[] = {
    CardId::ALIGNMENT,       CardId::BEGONE,          CardId::BIG_BANG,           CardId::BULWARK,
    CardId::BUNDLE_OF_JOY,   CardId::CHARGE,          CardId::CLOAK_OF_STARS,     CardId::CONQUEROR,
    CardId::CONVERGENCE,     CardId::COSMIC_INDIFFERENCE, CardId::DECISIONS_DECISIONS, CardId::FOREGONE_CONCLUSION,
    CardId::GATHER_LIGHT,    CardId::GLIMMER,         CardId::GLITTERSTREAM,      CardId::GLOW,
    CardId::GUARDS,          CardId::HIDDEN_CACHE,    CardId::I_AM_INVINCIBLE,    CardId::KNOW_THY_PLACE,
    CardId::MANIFEST_AUTHORITY, CardId::MONOLOGUE,    CardId::PARTICLE_WALL,      CardId::PATTER,
    CardId::PROPHESIZE,      CardId::QUASAR,          CardId::REFINE_BLADE,       CardId::REFLECT,
    CardId::RESONANCE,       CardId::ROYAL_GAMBLE,    CardId::SPOILS_OF_BATTLE,   CardId::SUMMON_FORTH,
    CardId::TERRAFORMING,    CardId::THE_SMITH,
};
static constexpr int kNumRegentSkills = static_cast<int>(sizeof(kRegentSkillCards) / sizeof(kRegentSkillCards[0]));

// Generatable Regent card helper (79 cards: 29 Attacks + 16 Powers + 34 Skills)
static constexpr int kNumRegentGeneratable = kNumRegentAttacks + kNumRegentPowers + kNumRegentSkills;
inline CardId get_regent_generatable_card(int idx) noexcept {
    if (idx < kNumRegentAttacks) return kRegentAttackCards[idx];
    idx -= kNumRegentAttacks;
    if (idx < kNumRegentPowers) return kRegentPowerCards[idx];
    idx -= kNumRegentPowers;
    return kRegentSkillCards[idx % kNumRegentSkills];
}

// 0-energy-cost non-X-energy generatable Regent cards (17 cards, for Jackpot generation)
static constexpr CardId kRegentZeroCostCards[] = {
    CardId::ALIGNMENT,       CardId::ASTRAL_PULSE,    CardId::BIG_BANG,           CardId::CLOAK_OF_STARS,
    CardId::COLLISION_COURSE,CardId::COMET,           CardId::DECISIONS_DECISIONS,CardId::GAMMA_BLAST,
    CardId::KNOW_THY_PLACE,  CardId::LUNAR_BLAST,     CardId::MAKE_IT_SO,         CardId::MONOLOGUE,
    CardId::PARTICLE_WALL,   CardId::QUASAR,          CardId::RADIATE,            CardId::ROYAL_GAMBLE,
    CardId::STARDUST,
};
static constexpr int kNumRegentZeroCost = static_cast<int>(sizeof(kRegentZeroCostCards) / sizeof(kRegentZeroCostCards[0]));

// Draftable Regent cards by rarity (20 Common, 35 Uncommon, 25 Rare)
static constexpr CardId kDraftRegCommon[20] = {
    CardId::ASTRAL_PULSE,    CardId::BEGONE,          CardId::CELESTIAL_MIGHT,    CardId::CLOAK_OF_STARS,
    CardId::COLLISION_COURSE,CardId::COSMIC_INDIFFERENCE, CardId::CRESCENT_SPEAR, CardId::CRUSH_UNDER,
    CardId::GATHER_LIGHT,    CardId::GLITTERSTREAM,   CardId::GLOW,               CardId::GUIDING_STAR,
    CardId::HIDDEN_CACHE,    CardId::KNOW_THY_PLACE,  CardId::PATTER,             CardId::PHOTON_CUT,
    CardId::REFINE_BLADE,    CardId::SOLAR_STRIKE,    CardId::SPOILS_OF_BATTLE,   CardId::WROUGHT_IN_WAR,
};
static constexpr int kNum_kDraftRegCommon = 20;

static constexpr CardId kDraftRegUncommon[35] = {
    CardId::ALIGNMENT,       CardId::BLACK_HOLE,      CardId::BULWARK,            CardId::CHARGE,
    CardId::CHILD_OF_THE_STARS, CardId::CONQUEROR,    CardId::CONVERGENCE,        CardId::DEVASTATE,
    CardId::FURNACE,         CardId::GAMMA_BLAST,     CardId::GLIMMER,            CardId::HEGEMONY,
    CardId::KINGLY_KICK,     CardId::KINGLY_PUNCH,    CardId::KNOCKOUT_BLOW,      CardId::LUNAR_BLAST,
    CardId::MANIFEST_AUTHORITY, CardId::MONOLOGUE,    CardId::ORBIT,              CardId::PALE_BLUE_DOT,
    CardId::PARRY,           CardId::PARTICLE_WALL,   CardId::PILLAR_OF_CREATION, CardId::PROPHESIZE,
    CardId::QUASAR,          CardId::RADIATE,         CardId::REFLECT,            CardId::RESONANCE,
    CardId::ROYAL_GAMBLE,    CardId::SHINING_STRIKE,  CardId::SPECTRUM_SHIFT,     CardId::STARDUST,
    CardId::SUMMON_FORTH,    CardId::SUPERMASSIVE,    CardId::TERRAFORMING,
};
static constexpr int kNum_kDraftRegUncommon = 35;

static constexpr CardId kDraftRegRare[25] = {
    CardId::ARSENAL,         CardId::BEAT_INTO_SHAPE, CardId::BIG_BANG,           CardId::BOMBARDMENT,
    CardId::BUNDLE_OF_JOY,   CardId::COMET,           CardId::CRASH_LANDING,      CardId::DECISIONS_DECISIONS,
    CardId::DYING_STAR,      CardId::FOREGONE_CONCLUSION, CardId::GENESIS,        CardId::GUARDS,
    CardId::HEAVENLY_DRILL,  CardId::HEIRLOOM_HAMMER, CardId::I_AM_INVINCIBLE,    CardId::MAKE_IT_SO,
    CardId::MONARCHS_GAZE,   CardId::NEUTRON_AEGIS,   CardId::ROYALTIES,          CardId::SEEKING_EDGE,
    CardId::SEVEN_STARS,     CardId::SWORD_SAGE,      CardId::THE_SMITH,          CardId::TYRANNY,
    CardId::VOID_FORM,
};
static constexpr int kNum_kDraftRegRare = 25;

// Shop & typed draft pools for Regent (exact STS2 v0.114.0 rarity x type splits)
static constexpr CardId kRegAtkCommon[9] = {
    CardId::ASTRAL_PULSE,    CardId::CELESTIAL_MIGHT, CardId::COLLISION_COURSE,   CardId::CRESCENT_SPEAR,
    CardId::CRUSH_UNDER,     CardId::GUIDING_STAR,    CardId::PHOTON_CUT,         CardId::SOLAR_STRIKE,
    CardId::WROUGHT_IN_WAR,
};
static constexpr int kNum_kRegAtkCommon = 9;

static constexpr CardId kRegAtkUncommon[11] = {
    CardId::DEVASTATE,       CardId::GAMMA_BLAST,     CardId::HEGEMONY,           CardId::KINGLY_KICK,
    CardId::KINGLY_PUNCH,    CardId::KNOCKOUT_BLOW,   CardId::LUNAR_BLAST,        CardId::RADIATE,
    CardId::SHINING_STRIKE,  CardId::STARDUST,        CardId::SUPERMASSIVE,
};
static constexpr int kNum_kRegAtkUncommon = 11;

static constexpr CardId kRegAtkRare[9] = {
    CardId::BEAT_INTO_SHAPE, CardId::BOMBARDMENT,     CardId::COMET,              CardId::CRASH_LANDING,
    CardId::DYING_STAR,      CardId::HEAVENLY_DRILL,  CardId::HEIRLOOM_HAMMER,    CardId::MAKE_IT_SO,
    CardId::SEVEN_STARS,
};
static constexpr int kNum_kRegAtkRare = 9;

static constexpr CardId kRegSklCommon[11] = {
    CardId::BEGONE,          CardId::CLOAK_OF_STARS,  CardId::COSMIC_INDIFFERENCE, CardId::GATHER_LIGHT,
    CardId::GLITTERSTREAM,   CardId::GLOW,            CardId::HIDDEN_CACHE,        CardId::KNOW_THY_PLACE,
    CardId::PATTER,          CardId::REFINE_BLADE,    CardId::SPOILS_OF_BATTLE,
};
static constexpr int kNum_kRegSklCommon = 11;

static constexpr CardId kRegSklUncommon[16] = {
    CardId::ALIGNMENT,       CardId::BULWARK,         CardId::CHARGE,             CardId::CONQUEROR,
    CardId::CONVERGENCE,     CardId::GLIMMER,         CardId::MANIFEST_AUTHORITY, CardId::MONOLOGUE,
    CardId::PARTICLE_WALL,   CardId::PROPHESIZE,      CardId::QUASAR,             CardId::REFLECT,
    CardId::RESONANCE,       CardId::ROYAL_GAMBLE,    CardId::SUMMON_FORTH,       CardId::TERRAFORMING,
};
static constexpr int kNum_kRegSklUncommon = 16;

static constexpr CardId kRegSklRare[7] = {
    CardId::BIG_BANG,        CardId::BUNDLE_OF_JOY,   CardId::DECISIONS_DECISIONS, CardId::FOREGONE_CONCLUSION,
    CardId::GUARDS,          CardId::I_AM_INVINCIBLE, CardId::THE_SMITH,
};
static constexpr int kNum_kRegSklRare = 7;

static constexpr CardId kRegPwrUncommon[8] = {
    CardId::BLACK_HOLE,      CardId::CHILD_OF_THE_STARS, CardId::FURNACE,         CardId::ORBIT,
    CardId::PALE_BLUE_DOT,   CardId::PARRY,           CardId::PILLAR_OF_CREATION, CardId::SPECTRUM_SHIFT,
};
static constexpr int kNum_kRegPwrUncommon = 8;

static constexpr CardId kRegPwrRare[9] = {
    CardId::ARSENAL,         CardId::GENESIS,         CardId::MONARCHS_GAZE,      CardId::NEUTRON_AEGIS,
    CardId::ROYALTIES,       CardId::SEEKING_EDGE,    CardId::SWORD_SAGE,         CardId::TYRANNY,
    CardId::VOID_FORM,
};
static constexpr int kNum_kRegPwrRare = 9;

// Regent-specific potion pools (replace Ironclad's BloodPotion/Ashwater/SoldiersStew with StarPotion/KingsCourage/CosmicConcoction)
static constexpr PotionId kRegentPotionPoolCommon[16] = {
    PotionId::STAR_POTION, PotionId::FIRE_POTION, PotionId::BLOCK_POTION, PotionId::ENERGY_POTION,
    PotionId::STRENGTH_POTION, PotionId::DEXTERITY_POTION, PotionId::FLEX_POTION, PotionId::SPEED_POTION,
    PotionId::SWIFT_POTION, PotionId::WEAK_POTION, PotionId::VULNERABLE_POTION, PotionId::EXPLOSIVE_AMPOULE,
    PotionId::ATTACK_POTION, PotionId::SKILL_POTION, PotionId::POWER_POTION, PotionId::COLORLESS_POTION,
};
static constexpr int kNum_kRegentPotionPoolCommon = 16;

static constexpr PotionId kRegentPotionPoolUncommon[16] = {
    PotionId::BLESSING_OF_THE_FORGE, PotionId::LIQUID_BRONZE, PotionId::HEART_OF_IRON, PotionId::REGEN_POTION,
    PotionId::FORTIFIER, PotionId::DUPLICATOR, PotionId::FYSH_OIL, PotionId::CURE_ALL,
    PotionId::CLARITY, PotionId::POTION_OF_BINDING, PotionId::POWDERED_DEMISE, PotionId::RADIANT_TINCTURE,
    PotionId::STABLE_SERUM, PotionId::KINGS_COURAGE, PotionId::GAMBLERS_BREW, PotionId::TOUCH_OF_INSANITY,
};
static constexpr int kNum_kRegentPotionPoolUncommon = 16;

static constexpr PotionId kRegentPotionPoolRare[16] = {
    PotionId::COSMIC_CONCOCTION, PotionId::SHACKLING_POTION, PotionId::GIGANTIFICATION_POTION, PotionId::LUCKY_TONIC,
    PotionId::MAZALETHS_GIFT, PotionId::SHIP_IN_A_BOTTLE, PotionId::BEETLE_JUICE, PotionId::FAIRY_IN_A_BOTTLE,
    PotionId::FRUIT_JUICE, PotionId::SNECKO_OIL, PotionId::DISTILLED_CHAOS, PotionId::BOTTLED_POTENTIAL,
    PotionId::OROBIC_ACID, PotionId::ENTROPIC_BREW, PotionId::LIQUID_MEMORIES, PotionId::DROPLET_OF_PRECOGNITION,
};
static constexpr int kNum_kRegentPotionPoolRare = 16;

// Base Star cost for all Star-spending cards (STS2 v0.114.0)
// Note: STARDUST is X-star cost (CMF_STAR_XCOST) and returns 0 here.
constexpr int8_t get_base_star_cost(CardId id) noexcept {
    switch (id) {
        case CardId::CLOAK_OF_STARS:
        case CardId::CRESCENT_SPEAR:
        case CardId::GUIDING_STAR:         return 1;
        case CardId::ALIGNMENT:
        case CardId::FALLING_STAR:
        case CardId::METEOR_SHOWER:
        case CardId::PARTICLE_WALL:
        case CardId::QUASAR:
        case CardId::RESONANCE:            return 2;
        case CardId::ASTRAL_PULSE:
        case CardId::DYING_STAR:
        case CardId::GAMMA_BLAST:
        case CardId::REFLECT:
        case CardId::THE_SEALED_THRONE:    return 3;
        case CardId::DEVASTATE:
        case CardId::THE_SMITH:            return 4;
        case CardId::COMET:
        case CardId::NEUTRON_AEGIS:
        case CardId::ROYAL_GAMBLE:         return 5;
        case CardId::DECISIONS_DECISIONS:  return 6;
        case CardId::SEVEN_STARS:          return 7;
        default:                           return 0;
    }
}

constexpr bool is_star_cost_card(CardId id) noexcept {
    return id == CardId::STARDUST || get_base_star_cost(id) > 0;
}

constexpr int8_t get_regent_star_gain(CardId id, bool upg) noexcept {
    switch (id) {
        case CardId::VENERATE:         return upg ? 3 : 2;
        case CardId::SHINING_STRIKE:
        case CardId::SPOILS_OF_BATTLE:
        case CardId::LUMINESCE:        return 2;
        case CardId::GLOW:
        case CardId::SOLAR_STRIKE:
        case CardId::CONVERGENCE:      return upg ? 2 : 1;
        case CardId::GATHER_LIGHT:
        case CardId::HIDDEN_CACHE:
        case CardId::BIG_BANG:         return 1;
        case CardId::GENESIS:          return upg ? 3 : 2;
        default:                       return 0;
    }
}

constexpr int8_t get_regent_forge_amt(CardId id, bool upg) noexcept {
    switch (id) {
        case CardId::THE_SMITH:        return upg ? 16 : 12;
        case CardId::REFINE_BLADE:     return upg ? 10 : 6;
        case CardId::BEAT_INTO_SHAPE:  return upg ? 9 : 6;
        case CardId::SPOILS_OF_BATTLE: return upg ? 8 : 5;
        case CardId::WROUGHT_IN_WAR:
        case CardId::BULWARK:          return upg ? 7 : 5;
        case CardId::FURNACE:          return upg ? 6 : 4;
        case CardId::BIG_BANG:         return 5;
        case CardId::CONQUEROR:
        case CardId::SUMMON_FORTH:     return upg ? 5 : 3;
        default:                       return 0;
    }
}

constexpr bool is_regent_scaling_payoff(CardId id) noexcept {
    switch (id) {
        case CardId::FURNACE:
        case CardId::GENESIS:
        case CardId::VOID_FORM:
        case CardId::CONQUEROR:
        case CardId::SWORD_SAGE:
        case CardId::SEEKING_EDGE:
        case CardId::BLACK_HOLE:
        case CardId::CHILD_OF_THE_STARS:
        case CardId::NEUTRON_AEGIS:
        case CardId::ORBIT:
        case CardId::MONARCHS_GAZE:
        case CardId::TERRAFORMING:
        case CardId::MONOLOGUE:
        case CardId::PILLAR_OF_CREATION:
        case CardId::PARRY:
        case CardId::ARSENAL:
        case CardId::PALE_BLUE_DOT:
        case CardId::ROYALTIES:
        case CardId::THE_SEALED_THRONE:
        case CardId::SUMMON_FORTH:
        case CardId::HEAVENLY_DRILL:
        case CardId::SEVEN_STARS:
        case CardId::COMET:
        case CardId::STARDUST:
        case CardId::SUPERMASSIVE:
        case CardId::CRESCENT_SPEAR:
            return true;
        default:
            return false;
    }
}

inline bool is_regent_rare_card(CardId id) noexcept {
    switch (id) {
        case CardId::ARSENAL: case CardId::BEAT_INTO_SHAPE: case CardId::BIG_BANG: case CardId::BOMBARDMENT:
        case CardId::BUNDLE_OF_JOY: case CardId::COMET: case CardId::CRASH_LANDING: case CardId::DECISIONS_DECISIONS:
        case CardId::DYING_STAR: case CardId::FOREGONE_CONCLUSION: case CardId::GENESIS: case CardId::GUARDS:
        case CardId::HEAVENLY_DRILL: case CardId::HEIRLOOM_HAMMER: case CardId::I_AM_INVINCIBLE: case CardId::MAKE_IT_SO:
        case CardId::MONARCHS_GAZE: case CardId::NEUTRON_AEGIS: case CardId::ROYALTIES: case CardId::SEEKING_EDGE:
        case CardId::SEVEN_STARS: case CardId::SWORD_SAGE: case CardId::THE_SMITH: case CardId::TYRANNY:
        case CardId::VOID_FORM:
            return true;
        default:
            return false;
    }
}

inline bool is_regent_uncommon_card(CardId id) noexcept {
    switch (id) {
        case CardId::ALIGNMENT: case CardId::BLACK_HOLE: case CardId::BULWARK: case CardId::CHARGE:
        case CardId::CHILD_OF_THE_STARS: case CardId::CONQUEROR: case CardId::CONVERGENCE: case CardId::DEVASTATE:
        case CardId::FURNACE: case CardId::GAMMA_BLAST: case CardId::GLIMMER: case CardId::HEGEMONY:
        case CardId::KINGLY_KICK: case CardId::KINGLY_PUNCH: case CardId::KNOCKOUT_BLOW: case CardId::LUNAR_BLAST:
        case CardId::MANIFEST_AUTHORITY: case CardId::MONOLOGUE: case CardId::ORBIT: case CardId::PALE_BLUE_DOT:
        case CardId::PARRY: case CardId::PARTICLE_WALL: case CardId::PILLAR_OF_CREATION: case CardId::PROPHESIZE:
        case CardId::QUASAR: case CardId::RADIATE: case CardId::REFLECT: case CardId::RESONANCE:
        case CardId::ROYAL_GAMBLE: case CardId::SHINING_STRIKE: case CardId::SPECTRUM_SHIFT: case CardId::STARDUST:
        case CardId::SUMMON_FORTH: case CardId::SUPERMASSIVE: case CardId::TERRAFORMING:
            return true;
        default:
            return false;
    }
}

inline bool is_regent_class_relic(RelicId id) noexcept {
    switch (id) {
        case RelicId::DIVINE_RIGHT:
        case RelicId::DIVINE_DESTINY:
        case RelicId::FENCING_MANUAL:
        case RelicId::GALACTIC_DUST:
        case RelicId::LUNAR_PASTRY:
        case RelicId::MINI_REGENT:
        case RelicId::ORANGE_DOUGH:
        case RelicId::REGALITE:
        case RelicId::VITRUVIAN_MINION:
            return true;
        default:
            return false;
    }
}

// Companion Regent Relic Catalog (catalog indices 291..299, preserving Ironclad/Shared 0..263, Silent 264..272, Fool 273..281, and Necrobinder 282..290!)
static constexpr uint16_t kRegentRelicCatBase = 291;
static constexpr uint16_t kNumRegentRelics    = 9;
static constexpr uint16_t kCatIdx_DIVINE_RIGHT     = 291;
static constexpr uint16_t kCatIdx_DIVINE_DESTINY   = 292;
static constexpr uint16_t kCatIdx_FENCING_MANUAL   = 293;
static constexpr uint16_t kCatIdx_GALACTIC_DUST    = 294;
static constexpr uint16_t kCatIdx_LUNAR_PASTRY     = 295;
static constexpr uint16_t kCatIdx_MINI_REGENT      = 296;
static constexpr uint16_t kCatIdx_ORANGE_DOUGH     = 297;
static constexpr uint16_t kCatIdx_REGALITE         = 298;
static constexpr uint16_t kCatIdx_VITRUVIAN_MINION = 299;

struct RegentRelicCatalogEntry {
    RelicId  id;
    uint8_t  rarity;           // 1=Starter,2=Common,3=Uncommon,4=Rare,5=Shop
    uint8_t  allowed_in_shops;
    uint16_t regent_flag;      // RegentRelicFlags bit
};

static constexpr RegentRelicCatalogEntry kRegentRelicCatalog[kNumRegentRelics] = {
    {RelicId::DIVINE_RIGHT,     1, 0, RGRF_DIVINE_RIGHT},     // 273
    {RelicId::DIVINE_DESTINY,   1, 0, RGRF_DIVINE_DESTINY},   // 274
    {RelicId::FENCING_MANUAL,   2, 1, RGRF_FENCING_MANUAL},   // 275
    {RelicId::GALACTIC_DUST,    3, 1, RGRF_GALACTIC_DUST},    // 276
    {RelicId::LUNAR_PASTRY,     4, 1, RGRF_LUNAR_PASTRY},     // 277
    {RelicId::MINI_REGENT,      4, 1, RGRF_MINI_REGENT},      // 278
    {RelicId::ORANGE_DOUGH,     4, 1, RGRF_ORANGE_DOUGH},     // 279
    {RelicId::REGALITE,         3, 1, RGRF_REGALITE},         // 280
    {RelicId::VITRUVIAN_MINION, 5, 1, RGRF_VITRUVIAN_MINION}, // 281
};

inline uint16_t regent_relic_flag_for_id(RelicId id) noexcept {
    switch (id) {
        case RelicId::DIVINE_RIGHT:     return RGRF_DIVINE_RIGHT;
        case RelicId::DIVINE_DESTINY:   return RGRF_DIVINE_DESTINY;
        case RelicId::FENCING_MANUAL:   return RGRF_FENCING_MANUAL;
        case RelicId::GALACTIC_DUST:    return RGRF_GALACTIC_DUST;
        case RelicId::LUNAR_PASTRY:     return RGRF_LUNAR_PASTRY;
        case RelicId::MINI_REGENT:      return RGRF_MINI_REGENT;
        case RelicId::ORANGE_DOUGH:     return RGRF_ORANGE_DOUGH;
        case RelicId::REGALITE:         return RGRF_REGALITE;
        case RelicId::VITRUVIAN_MINION: return RGRF_VITRUVIAN_MINION;
        default:                        return RGRF_NONE;
    }
}

} // namespace sts2
