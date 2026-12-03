#pragma once
#include <cstdint>
#include <algorithm>
#include "cards_ironclad.hpp"
#include "state.hpp"

namespace sts2 {

// Authentic Ironclad Card Pick-Rate & Upgrade Priority Simulator for Act 1 -> Act 3
// Simulates realistic multi-archetype drafting (3-card offers + skip threshold),
// shop Strike/Defend removals, and campfire upgrades so PPO trains on TRUE Act 1-3 decks!

inline int get_base_pick_score(CardId id) noexcept {
    switch (id) {
        // S-tier
        case CardId::OFFERING:          return 98;
        case CardId::BATTLE_TRANCE:     return 95;
        case CardId::IMPERVIOUS:        return 94;
        case CardId::SHRUG_IT_OFF:      return 92;
        case CardId::POMMEL_STRIKE:     return 91;
        case CardId::FEEL_NO_PAIN:      return 90;
        case CardId::DARK_EMBRACE:      return 89;
        case CardId::CORRUPTION:        return 88;
        case CardId::FLAME_BARRIER:     return 88;
        case CardId::UPPERCUT:          return 88;
        case CardId::FEED:              return 88;
        // A-tier
        case CardId::INFLAME:           return 86;
        case CardId::BURNING_PACT:      return 85;
        case CardId::TRUE_GRIT:         return 84;
        case CardId::DEMON_FORM:        return 84;
        case CardId::SECOND_WIND:       return 83;
        case CardId::FIEND_FIRE:        return 82;
        case CardId::BLUDGEON:          return 82;
        case CardId::HEMOKINESIS:       return 81;
        case CardId::IRON_WAVE:         return 80;
        case CardId::BLOODLETTING:      return 80;
        case CardId::WHIRLWIND:         return 79;
        case CardId::BARRICADE:         return 79;
        case CardId::ARMAMENTS:         return 78;
        case CardId::BODY_SLAM:         return 78;
        case CardId::HEADBUTT:          return 77;
        case CardId::ANGER:             return 77;
        case CardId::DISMANTLE:         return 76;
        case CardId::PYRE:              return 76;
        case CardId::COLOSSUS:          return 76;
        case CardId::CRUELTY:           return 75;
        case CardId::MOLTEN_FIST:       return 75;
        case CardId::NOT_YET:           return 75;
        case CardId::ONE_TWO_PUNCH:     return 75;
        case CardId::STOMP:             return 75;
        // B-tier
        case CardId::BREAK_ID:          return 74;
        case CardId::TWIN_STRIKE:       return 73;
        case CardId::THUNDERCLAP:       return 72;
        case CardId::EVIL_EYE:          return 72;
        case CardId::BULLY:             return 71;
        case CardId::ASHEN_STRIKE:      return 70;
        case CardId::BLOOD_WALL:        return 70;
        case CardId::BREAKTHROUGH:      return 70;
        case CardId::TAUNT:             return 69;
        case CardId::CINDER:            return 68;
        case CardId::PILLAGE:           return 68;
        case CardId::SETUP_STRIKE:      return 68;
        case CardId::UNRELENTING:       return 67;
        case CardId::FIGHT_ME:          return 67;
        case CardId::DOMINATE:          return 66;
        case CardId::UNMOVABLE:         return 66;
        case CardId::STONE_ARMOR:       return 66;
        case CardId::CRIMSON_MANTLE:    return 65;
        case CardId::TREMBLE:           return 65;
        case CardId::VICIOUS:           return 65;
        case CardId::AGGRESSION:        return 64;
        case CardId::RAGE:              return 64;
        case CardId::DRUM_OF_BATTLE:    return 63;
        case CardId::EXPECT_A_FIGHT:    return 63;
        case CardId::PERFECTED_STRIKE:  return 62;
        case CardId::FORGOTTEN_RITUAL:  return 61;
        case CardId::CONFLAGRATION:     return 61;
        case CardId::MANGLE:            return 60;
        case CardId::SWORD_BOOMERANG:   return 60;
        case CardId::JUGGERNAUT:        return 59;
        case CardId::BRAND:             return 59;
        case CardId::RUPTURE:           return 58;
        // C-tier
        case CardId::SPITE:             return 56;
        case CardId::PACTS_END:         return 55;
        case CardId::TEAR_ASUNDER:      return 54;
        case CardId::INFERNO:           return 53;
        case CardId::HOWL_FROM_BEYOND:  return 52;
        case CardId::CASCADE:           return 52;
        case CardId::HAVOC:             return 50;
        case CardId::INFERNAL_BLADE:    return 50;
        case CardId::JUGGLING:          return 49;
        case CardId::THRASH:            return 48;
        case CardId::RAMPAGE:           return 46;
        case CardId::STAMPEDE:          return 45;
        case CardId::HELLRAISER:        return 44;
        case CardId::PRIMAL_FORCE:      return 42;
        case CardId::STOKE:             return 40;
        // Colorless / Ancient / Event cards
        case CardId::APOTHEOSIS:        return 97;
        case CardId::MASTER_OF_STRATEGY:return 96;
        case CardId::DARK_SHACKLES:     return 95;
        case CardId::ABUNDANCE:         return 94;
        case CardId::SCRAWL:            return 93;
        case CardId::WRAITH_FORM:       return 92;
        case CardId::APPARITION:        return 91;
        case CardId::PANIC_BUTTON:      return 90;
        case CardId::FINESSE:           return 89;
        case CardId::FLASH_OF_STEEL:    return 88;
        case CardId::WHISTLE:           return 88;
        case CardId::HAND_OF_GREED:     return 87;
        case CardId::SUPPRESS:          return 87;
        case CardId::SHOCKWAVE:         return 86;
        case CardId::BRIGHTEST_FLAME:   return 85;
        case CardId::WISH:              return 85;
        case CardId::DRAMATIC_ENTRANCE: return 84;
        case CardId::PROWESS:           return 84;
        case CardId::PRODUCTION:        return 83;
        case CardId::FEEDING_FRENZY:    return 82;
        case CardId::DISCOVERY:         return 82;
        case CardId::EQUILIBRIUM:       return 81;
        case CardId::SECRET_TECHNIQUE:  return 80;
        case CardId::SECRET_WEAPON:     return 80;
        case CardId::THINKING_AHEAD:    return 79;
        case CardId::IMPATIENCE:        return 78;
        case CardId::ETERNAL_ARMOR:     return 78;
        case CardId::OMNISLICE:         return 77;
        case CardId::FISTICUFFS:        return 77;
        case CardId::NEOWS_FURY:        return 77;
        case CardId::PURITY:            return 76;
        case CardId::RELAX:             return 76;
        case CardId::MIGHTY_WEAPON:     return 76;
        case CardId::MIGHTY_SHIELD:     return 75;
        case CardId::BYRD_SWOOP:        return 75;
        case CardId::VOLLEY:            return 75;
        case CardId::THE_BOMB:          return 74;
        case CardId::SALVO:             return 74;
        case CardId::ULTIMATE_STRIKE:   return 74;
        case CardId::ULTIMATE_DEFEND:   return 74;
        case CardId::SQUASH:            return 74;
        case CardId::MAUL:              return 73;
        case CardId::ENTRENCH:          return 73;
        case CardId::CALTROPS:          return 73;
        case CardId::GOLD_AXE:          return 72;
        case CardId::REND:              return 72;
        case CardId::SEEKER_STRIKE:     return 72;
        case CardId::THRUMMING_HATCHET: return 72;
        case CardId::PROLONG:           return 71;
        case CardId::RESTLESSNESS:      return 71;
        case CardId::PREP_TIME:         return 71;
        case CardId::PANACHE:           return 71;
        case CardId::EXTERMINATE:       return 71;
        case CardId::GOD_BYRD:          return 71;
        case CardId::JACK_OF_ALL_TRADES:return 70;
        case CardId::SPLASH:            return 70;
        case CardId::MIND_BLAST:        return 70;
        case CardId::MAYHEM:            return 70;
        case CardId::ROLLING_BOULDER:   return 70;
        case CardId::DUAL_WIELD:        return 70;
        case CardId::ENLIGHTENMENT:     return 70;
        case CardId::RIP_AND_TEAR:      return 69;
        case CardId::REBOUND:           return 69;
        case CardId::OUTMANEUVER:       return 69;
        case CardId::BOLAS:             return 68;
        case CardId::JACKPOT:           return 68;
        case CardId::FASTEN:            return 68;
        case CardId::AUTOMATION:        return 68;
        case CardId::NOSTALGIA:         return 68;
        case CardId::STRATAGEM:         return 68;
        case CardId::TORIC_TOUGHNESS:   return 68;
        case CardId::STACK:             return 68;
        case CardId::DINGY_DAGGER:      return 67;
        case CardId::PECK:              return 67;
        case CardId::CLASH:             return 66;
        case CardId::DISTRACTION:       return 66;
        case CardId::METAMORPHOSIS:     return 66;
        case CardId::HELLO_WORLD:       return 65;
        case CardId::BEAT_DOWN:         return 65;
        case CardId::CALAMITY:          return 65;
        case CardId::CATASTROPHE:       return 65;
        case CardId::ENTROPY:           return 65;
        case CardId::ANOINTED:          return 64;
        case CardId::MY_SHINIES:        return 64;
        case CardId::THE_GAMBIT:        return 62;
        case CardId::ALCHEMIZE:         return 60;
        default:                        return 45;
    }
}

inline int get_upgrade_priority(CardId id) noexcept {
    switch (id) {
        case CardId::ARMAMENTS:       return 98;
        case CardId::OFFERING:        return 96;
        case CardId::CORRUPTION:      return 95;
        case CardId::DARK_EMBRACE:    return 94;
        case CardId::BARRICADE:       return 93;
        case CardId::TRUE_GRIT:       return 92;
        case CardId::BASH:            return 90;
        case CardId::BODY_SLAM:       return 89;
        case CardId::BLUDGEON:        return 88;
        case CardId::FLAME_BARRIER:   return 87;
        case CardId::SHRUG_IT_OFF:    return 86;
        case CardId::POMMEL_STRIKE:   return 85;
        case CardId::BATTLE_TRANCE:   return 85;
        case CardId::INFLAME:         return 84;
        case CardId::WHIRLWIND:       return 84;
        case CardId::BURNING_PACT:    return 83;
        case CardId::IMPERVIOUS:      return 83;
        case CardId::UPPERCUT:        return 82;
        case CardId::DEMON_FORM:      return 82;
        case CardId::FEEL_NO_PAIN:    return 81;
        case CardId::SECOND_WIND:     return 80;
        case CardId::FIEND_FIRE:      return 80;
        case CardId::BLOODLETTING:    return 79;
        case CardId::HEMOKINESIS:     return 79;
        case CardId::PYRE:            return 78;
        case CardId::CRUELTY:         return 77;
        case CardId::ONE_TWO_PUNCH:   return 76;
        // High-value Neutral/Ancient/Event upgrades
        case CardId::APOTHEOSIS:      return 99;
        case CardId::ABUNDANCE:       return 95;
        case CardId::APPARITION:      return 94;
        case CardId::WRAITH_FORM:     return 94;
        case CardId::DARK_SHACKLES:   return 91;
        case CardId::MASTER_OF_STRATEGY: return 90;
        case CardId::SHOCKWAVE:       return 89;
        case CardId::HAND_OF_GREED:   return 88;
        case CardId::ENTRENCH:        return 88;
        case CardId::DISCOVERY:       return 87;
        case CardId::FINESSE:         return 86;
        case CardId::FLASH_OF_STEEL:  return 86;
        case CardId::PANIC_BUTTON:    return 86;
        case CardId::PROWESS:         return 86;
        case CardId::WHISTLE:         return 85;
        case CardId::SUPPRESS:        return 85;
        case CardId::BRIGHTEST_FLAME: return 85;
        case CardId::VOLLEY:          return 84;
        case CardId::SECRET_TECHNIQUE:return 84;
        case CardId::SECRET_WEAPON:   return 84;
        case CardId::THINKING_AHEAD:  return 83;
        case CardId::MAYHEM:          return 83;
        case CardId::DEFEND_IRONCLAD: return 25;
        case CardId::STRIKE_IRONCLAD: return 20;
        default:                      return 62;
    }
}

inline int archetype_bonus(CardId id, int archetype) noexcept {
    if (archetype == 1) { // Exhaust synergy
        switch (id) {
            case CardId::FEEL_NO_PAIN: case CardId::DARK_EMBRACE: case CardId::CORRUPTION:
            case CardId::BURNING_PACT: case CardId::TRUE_GRIT: case CardId::SECOND_WIND:
            case CardId::FIEND_FIRE: case CardId::EVIL_EYE: case CardId::ASHEN_STRIKE:
            case CardId::FORGOTTEN_RITUAL: case CardId::DRUM_OF_BATTLE: case CardId::PACTS_END:
            case CardId::DARK_SHACKLES: case CardId::ABUNDANCE: case CardId::MASTER_OF_STRATEGY:
            case CardId::PANIC_BUTTON: case CardId::PURITY: case CardId::SCRAWL:
            case CardId::SHOCKWAVE: case CardId::DRAMATIC_ENTRANCE:
                return 16;
            default: return 0;
        }
    }
    if (archetype == 2) { // Strength / multi-hit scaling
        switch (id) {
            case CardId::INFLAME: case CardId::DEMON_FORM: case CardId::RUPTURE:
            case CardId::TWIN_STRIKE: case CardId::SWORD_BOOMERANG: case CardId::WHIRLWIND:
            case CardId::CONFLAGRATION: case CardId::FIGHT_ME: case CardId::BRAND:
            case CardId::DOMINATE: case CardId::OFFERING: case CardId::BLOODLETTING:
            case CardId::PROWESS: case CardId::FEEDING_FRENZY: case CardId::VOLLEY:
            case CardId::MAUL: case CardId::EXTERMINATE: case CardId::PECK:
            case CardId::FLASH_OF_STEEL: case CardId::WHISTLE:
                return 15;
            default: return 0;
        }
    }
    if (archetype == 3) { // Block / Barricade tank
        switch (id) {
            case CardId::BARRICADE: case CardId::BODY_SLAM: case CardId::IMPERVIOUS:
            case CardId::FLAME_BARRIER: case CardId::SHRUG_IT_OFF: case CardId::STONE_ARMOR:
            case CardId::COLOSSUS: case CardId::UNMOVABLE: case CardId::BLOOD_WALL:
            case CardId::SECOND_WIND: case CardId::JUGGERNAUT: case CardId::CRIMSON_MANTLE:
            case CardId::ENTRENCH: case CardId::PANIC_BUTTON: case CardId::EQUILIBRIUM:
            case CardId::ETERNAL_ARMOR: case CardId::PROLONG: case CardId::APPARITION:
            case CardId::WRAITH_FORM: case CardId::THE_GAMBIT: case CardId::MIGHTY_SHIELD:
            case CardId::FINESSE: case CardId::TORIC_TOUGHNESS:
                return 16;
            default: return 0;
        }
    }
    return 0;
}

// Simulate realistic Act 1 -> Act 3 drafting, skipping, shop removals, and campfire smithing!
inline void generate_realistic_deck(
    CombatState& s,
    int target_act,    // 1, 2, 3
    int room_type) noexcept // 0=WEAK, 1=REG, 2=ELITE, 3=BOSS
{
    auto& p = s.player;
    auto& rng = s.combat_rng;

    uint16_t sk = 1;
    auto make_card = [&](CardId cid, bool upg) -> CardInstance {
        CardInstance ci{};
        ci.id = cid;
        ci.sort_key = sk++;
        ci.cost_override = -1;
        const CardMeta m = get_card_meta(cid);
        if ((m.meta_flags & CMF_EXHAUST) && !(upg && (m.meta_flags & CMF_UPG_NO_EXHAUST))) ci.flags |= CF_EXHAUST;
        if ((m.meta_flags & CMF_ETHEREAL) && !(upg && (m.meta_flags & CMF_UPG_NO_ETHEREAL))) ci.flags |= CF_ETHEREAL;
        if (m.meta_flags & CMF_INNATE) ci.flags |= CF_INNATE;
        if (m.meta_flags & CMF_RETAIN) ci.flags |= CF_RETAIN;
        if (upg) {
            ci.flags |= CF_UPGRADED;
            if (m.meta_flags & CMF_UPG_INNATE) ci.flags |= CF_INNATE;
            if (m.meta_flags & CMF_UPG_RETAIN) ci.flags |= CF_RETAIN;
        }
        return ci;
    };

    // Start with Ironclad base deck (5 Strikes, 4 Defends, 1 Bash)
    for (int i = 0; i < 5; ++i) p.draw.push_back(make_card(CardId::STRIKE_IRONCLAD, false));
    for (int i = 0; i < 4; ++i) p.draw.push_back(make_card(CardId::DEFEND_IRONCLAD, false));
    p.draw.push_back(make_card(CardId::BASH, false));

    // Pick one of 5 realistic build archetypes (ensuring massive deck diversity!)
    int r_arch = rng.next_int(100);
    int archetype = 0; // Balanced macro
    if (r_arch >= 35 && r_arch < 55) archetype = 1;      // Exhaust
    else if (r_arch >= 55 && r_arch < 75) archetype = 2; // Strength
    else if (r_arch >= 75 && r_arch < 90) archetype = 3; // Block / Barricade
    else if (r_arch >= 90) archetype = 4;                // High-variance exploratory

    int noise_amp = (archetype == 4) ? 26 : 10;

    // Determine realistic progression counts for (target_act, room_type)
    int n_drafts = 0, n_removals = 0, n_smiths = 0;
    if (target_act == 1) {
        if (room_type == 0) { // Act 1 Weak (Floors 1-3)
            n_drafts = rng.next_int(0, 4);
            n_removals = 0;
            n_smiths = rng.next_int(0, 2);
        } else if (room_type == 1) { // Act 1 Regular (Floors 4-13)
            n_drafts = rng.next_int(3, 9);
            n_removals = rng.next_int(0, 2);
            n_smiths = rng.next_int(1, 3);
        } else if (room_type == 2) { // Act 1 Elite
            n_drafts = rng.next_int(4, 10);
            n_removals = rng.next_int(0, 2);
            n_smiths = rng.next_int(1, 3);
        } else { // Act 1 Boss (Floor 15)
            n_drafts = rng.next_int(8, 13);
            n_removals = rng.next_int(1, 3);
            n_smiths = rng.next_int(2, 4);
        }
    } else if (target_act == 2) {
        if (room_type == 0 || room_type == 1) {
            n_drafts = rng.next_int(10, 17);
            n_removals = rng.next_int(1, 4);
            n_smiths = rng.next_int(2, 6);
        } else {
            n_drafts = rng.next_int(13, 20);
            n_removals = rng.next_int(2, 4);
            n_smiths = rng.next_int(3, 7);
        }
    } else { // Act 3
        if (room_type == 0 || room_type == 1) {
            n_drafts = rng.next_int(16, 24);
            n_removals = rng.next_int(2, 5);
            n_smiths = rng.next_int(4, 9);
        } else {
            n_drafts = rng.next_int(20, 28);
            n_removals = rng.next_int(3, 6);
            n_smiths = rng.next_int(5, 11);
        }
    }

    // 1. Simulate N 3-card drafts with real Pick-Rate + Skip Threshold!
    for (int d = 0; d < n_drafts && p.draw.count < 36; ++d) {
        int deck_sz = p.draw.count;
        int skip_thresh = (deck_sz <= 14) ? 56 : (deck_sz <= 19) ? 66 : (deck_sz <= 24) ? 75 : (deck_sz <= 29) ? 83 : 89;
        // Slight per-run threshold jitter for deck size diversity (thin vs thick decks)
        skip_thresh += rng.next_int(-6, 7);

        CardId best_id = CardId::NONE;
        bool best_upg = false;
        int best_score = skip_thresh - 1;

        CardId offered[3];
        for (int k = 0; k < 3; ++k) {
            // Sample non-starter Ironclad card (~85%) or Singleplayer Neutral/Ancient/Event card (~15%) without duplicates
            CardId cid = CardId::STRIKE_IRONCLAD;
            for (int tries = 0; tries < 10; ++tries) {
                if (rng.next_int(100) < 15) {
                    cid = kAllNeutralCards[rng.next_int(kNumNeutralCards)];
                } else {
                    cid = kAllIroncladCards[rng.next_int(kNumIroncladCards)];
                    if (cid == CardId::STRIKE_IRONCLAD || cid == CardId::DEFEND_IRONCLAD || cid == CardId::BASH) continue;
                }
                bool dup = false;
                for (int j = 0; j < k; ++j) if (offered[j] == cid) dup = true;
                if (!dup) break;
            }
            offered[k] = cid;

            // Act 2/3 pre-upgraded card reward chance (~15% in Act 2, ~30% in Act 3)
            int upg_pct = (target_act == 1) ? 0 : (target_act == 2) ? 15 : 30;
            bool upg = rng.next_int(100) < upg_pct;

            int sc = get_base_pick_score(cid) + archetype_bonus(cid, archetype) + (upg ? 8 : 0);
            sc += rng.next_int(-noise_amp, noise_amp + 1);

            int existing = 0;
            for (int i = 0; i < p.draw.count; ++i)
                if (p.draw.cards[i].id == cid) existing++;

            if ((cid == CardId::BARRICADE || cid == CardId::CORRUPTION || cid == CardId::HELLRAISER ||
                 cid == CardId::APOTHEOSIS) && existing > 0)
                sc = -100;
            else if (get_card_meta(cid).type == CT_POWER)
                sc -= existing * 24;
            else
                sc -= existing * 11;

            if (sc > best_score) {
                best_score = sc;
                best_id = cid;
                best_upg = upg;
            }
        }
        if (best_id != CardId::NONE) {
            p.draw.push_back(make_card(best_id, best_upg));
        }
    }

    // 1b. Guarantee realistic shop/event/ancient Colorless & Ancient card exposure (1-2 neutral cards in Act 1-3)
    int neutral_in_deck = 0;
    for (int i = 0; i < p.draw.count; ++i) {
        for (int j = 0; j < kNumNeutralCards; ++j) {
            if (p.draw.cards[i].id == kAllNeutralCards[j]) { neutral_in_deck++; break; }
        }
    }
    int want_neutral = (target_act == 1 && room_type == 0) ? (rng.next_int(100) < 50 ? 1 : 0) : rng.next_int(1, 3);
    while (neutral_in_deck < want_neutral && p.draw.count < 36) {
        CardId ncid = kAllNeutralCards[rng.next_int(kNumNeutralCards)];
        int upg_pct = (target_act == 1) ? 10 : (target_act == 2) ? 20 : 35;
        bool nupg = rng.next_int(100) < upg_pct;
        p.draw.push_back(make_card(ncid, nupg));
        neutral_in_deck++;
    }

    // 2. Simulate Shop Strike/Defend removals!
    for (int r = 0; r < n_removals && p.draw.count > 8; ++r) {
        int rm_idx = -1;
        // Prefer removing unupgraded Strike first, then Defend
        for (int i = 0; i < p.draw.count; ++i) {
            if (p.draw.cards[i].id == CardId::STRIKE_IRONCLAD && !(p.draw.cards[i].flags & CF_UPGRADED)) {
                rm_idx = i; break;
            }
        }
        if (rm_idx < 0) {
            for (int i = 0; i < p.draw.count; ++i) {
                if (p.draw.cards[i].id == CardId::DEFEND_IRONCLAD && !(p.draw.cards[i].flags & CF_UPGRADED)) {
                    rm_idx = i; break;
                }
            }
        }
        if (rm_idx >= 0) p.draw.remove_at(rm_idx);
    }

    // 3. Simulate Campfire Smithing (Upgrade highest priority cards with gentle noise)!
    for (int u = 0; u < n_smiths; ++u) {
        int best_i = -1;
        int best_sc = -1;
        for (int i = 0; i < p.draw.count; ++i) {
            if (p.draw.cards[i].flags & CF_UPGRADED) continue;
            int sc = get_upgrade_priority(p.draw.cards[i].id) + rng.next_int(-6, 7);
            if (sc > best_sc) {
                best_sc = sc;
                best_i = i;
            }
        }
        if (best_i >= 0) {
            p.draw.cards[best_i].flags |= CF_UPGRADED;
            const CardMeta um = get_card_meta(p.draw.cards[best_i].id);
            if (um.meta_flags & CMF_UPG_INNATE) p.draw.cards[best_i].flags |= CF_INNATE;
            if (um.meta_flags & CMF_UPG_RETAIN) p.draw.cards[best_i].flags |= CF_RETAIN;
            if (um.meta_flags & CMF_UPG_NO_EXHAUST) p.draw.cards[best_i].flags &= static_cast<uint8_t>(~CF_EXHAUST);
            if (um.meta_flags & CMF_UPG_NO_ETHEREAL) p.draw.cards[best_i].flags &= static_cast<uint8_t>(~CF_ETHEREAL);
        }
    }
}

} // namespace sts2
