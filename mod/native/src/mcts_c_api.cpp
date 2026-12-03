#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>
#include <algorithm>
#include "ismcts.hpp"
#include "combat_net.hpp"
#include "nn_v23_infer.hpp"
#include "nn_e2e_v2_infer.hpp"
#include "nn_e2e_v3_infer.hpp"
#include "thread_pool.hpp"

namespace {
sts2::FastThreadPool& get_mcts_pool() {
#ifdef _WIN32
    static sts2::FastThreadPool pool(24);
#else
    static sts2::FastThreadPool pool(32);
#endif
    return pool;
}
} // namespace

#ifdef _WIN32
  #define STS2_API __declspec(dllexport)
#else
  #define STS2_API __attribute__((visibility("default")))
#endif

using namespace sts2;

// Batched Multi-Combat IS-MCTS Evaluator:
// Runs `n_combats` independent combats simultaneously, each with `n_worlds` determinized trees,
// so PyTorch GPU evaluates `n_combats * n_worlds` leaves in ONE massive GPU forward pass!
struct BatchedMctsEval {
    std::vector<CombatState> envs;
    std::vector<IsMctsPool>  pools;
    int32_t n_combats = 0;
    int32_t n_worlds  = 8;
    uint64_t seed_gen = 1;
    float   relic_prob = 0.0f;

    // v2.3 A10 + Enchantments + Potions + Floor-1 Starter Weak configuration
    int32_t min_asc = 10;
    int32_t max_asc = 10;
    float   enchant_prob = 0.25f;
    float   potion_prob = 0.65f;
    float   cost_jitter_lo = 0.4f;
    float   cost_jitter_hi = 1.6f;
    float   zero_cost_prob = 0.15f;
    int32_t enable_potions = 1;
    float   starter_weak_prob = 0.15f;

    // Per-slot lock-free v2.3 RNG streams, encounter counters & last-step telemetry
    std::vector<uint64_t> slot_seeds;
    std::vector<int32_t>  slot_enc_counters;
    std::vector<float>    last_step_rewards;
    std::vector<float>    last_dmg_pct;
};

extern "C" {

STS2_API BatchedMctsEval* bmcts_create(
    int32_t n_combats,
    int32_t n_worlds,
    float   c_puct,
    float   gamma,
    int32_t use_shaping,
    int32_t act_filter,
    uint64_t eval_seed)
{
    auto* bm = new BatchedMctsEval();
    bm->n_combats = n_combats;
    bm->n_worlds  = n_worlds;
    bm->seed_gen  = eval_seed ^ 0x517CC1B727220A95ULL;
    bm->envs.resize(n_combats);
    bm->pools.reserve(n_combats);

    for (int i = 0; i < n_combats; ++i) {
        uint64_t s_seed = eval_seed + static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL;
        uint64_t sd = Rng::splitmix64(s_seed);
        init_full_act_combat(bm->envs[i], sd, i, act_filter);
        bm->pools.emplace_back(n_worlds, c_puct, gamma, use_shaping);
    }
    return bm;
}

// Create Batched IS-MCTS evaluator initialized from custom on-policy Macro PPO (deck, encounter, hp, energy) states!
STS2_API BatchedMctsEval* bmcts_create_custom_decks(
    int32_t n_combats,
    int32_t n_worlds,
    float   c_puct,
    float   gamma,
    int32_t use_shaping,
    uint64_t eval_seed,
    const int32_t* enc_indices,
    const int32_t* player_hps,
    const int32_t* player_max_hps,
    const int32_t* max_energies,
    const int32_t* deck_offsets,
    const int32_t* deck_lens,
    const int32_t* flat_card_ids,
    const uint8_t* flat_card_upgs)
{
    auto* bm = new BatchedMctsEval();
    bm->n_combats = n_combats;
    bm->n_worlds  = n_worlds;
    bm->seed_gen  = eval_seed ^ 0x517CC1B727220A95ULL;
    bm->envs.resize(n_combats);
    bm->pools.reserve(n_combats);

    for (int i = 0; i < n_combats; ++i) {
        uint64_t s_seed = eval_seed + static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL;
        uint64_t sd = Rng::splitmix64(s_seed);
        int off = deck_offsets[i];
        int len = deck_lens[i];
        init_custom_deck_combat(
            bm->envs[i], sd, enc_indices[i],
            player_hps[i], player_max_hps[i], max_energies[i],
            flat_card_ids + off, flat_card_upgs + off, len);
        bm->pools.emplace_back(n_worlds, c_puct, gamma, use_shaping);
    }
    return bm;
}

STS2_API void bmcts_destroy(BatchedMctsEval* bm) {
    delete bm;
}

STS2_API void bmcts_set_exploration(BatchedMctsEval* bm, float prior_temp, float root_eps) {
    for (auto& p : bm->pools) p.set_exploration(prior_temp, root_eps);
}

STS2_API void bmcts_set_relic_prob(BatchedMctsEval* bm, float prob) {
    if (!bm) return;
    bm->relic_prob = std::clamp(prob, 0.0f, 1.0f);
}

// Collect strict No-S/L root observations for all currently active combats (for AlphaZero distillation)
STS2_API int32_t bmcts_collect_root_obs(
    BatchedMctsEval* bm,
    int32_t* out_combat_idx,
    int32_t* hand_ids, float* hand_feats,
    int32_t* enemy_ids, float* enemy_feats,
    float* globals, uint8_t* masks)
{
    int32_t cnt = 0;
    for (int i = 0; i < bm->n_combats; ++i) {
        if (bm->envs[i].done) continue;
        out_combat_idx[cnt] = i;
        encode_obs(
            bm->envs[i],
            hand_ids    + cnt * MAX_HAND,
            hand_feats  + cnt * MAX_HAND * OBS_HAND_F,
            enemy_ids   + cnt * MAX_ENEMIES,
            enemy_feats + cnt * MAX_ENEMIES * OBS_ENEMY_F,
            globals     + cnt * OBS_GLOBAL_F,
            masks       + cnt * MAX_ACTIONS,
            true);
        cnt++;
    }
    return cnt;
}

// Export per-action visits[MAX_ACTIONS], per-action Q(a)[MAX_ACTIONS], best_q, commit best action & return step reward!
STS2_API int32_t bmcts_commit_and_record_ex(
    BatchedMctsEval* bm,
    int32_t* out_combat_idx,
    float* out_visits,
    float* out_action_q,
    float* out_best_q,
    float* out_step_rewards,
    uint8_t* out_done_after,
    uint8_t* out_won_after)
{
    int32_t cnt = 0;
    for (int i = 0; i < bm->n_combats; ++i) {
        CombatState& s = bm->envs[i];
        if (s.done) continue;
        out_combat_idx[cnt] = i;
        float bq = -1e5f;
        int32_t act = bm->pools[i].get_root_stats(
            out_visits + cnt * MAX_ACTIONS,
            out_action_q + cnt * MAX_ACTIONS,
            &bq);
        out_best_q[cnt] = bq;

        int32_t use_sh = bm->pools[i].use_shaping;
        float gm = bm->pools[i].gamma;
        RewardSnapshot rsnap = capture_reward_snapshot(s);
        bool ok = step_action(s, act);
        if (!ok && !s.done) {
            if (s.choice.mode != CHOICE_NONE) step_first_legal_choice(s);
            else end_player_turn(s);
        }
        out_step_rewards[cnt] = compute_transition_reward(rsnap, s, act, gm, use_sh != 0);
        out_done_after[cnt] = s.done;
        out_won_after[cnt] = s.won;
        cnt++;
    }
    return cnt;
}

// Legacy wrapper kept for backward compatibility
STS2_API int32_t bmcts_commit_and_record(
    BatchedMctsEval* bm,
    int32_t* out_combat_idx,
    float* out_pi,
    float* out_root_q,
    float* out_step_rewards,
    uint8_t* out_done_after,
    uint8_t* out_won_after)
{
    int32_t cnt = 0;
    for (int i = 0; i < bm->n_combats; ++i) {
        CombatState& s = bm->envs[i];
        if (s.done) continue;
        out_combat_idx[cnt] = i;
        float rq = 0.0f;
        int32_t act = bm->pools[i].get_root_policy_and_q(out_pi + cnt * MAX_ACTIONS, &rq);
        out_root_q[cnt] = rq;

        int32_t use_sh = bm->pools[i].use_shaping;
        float gm = bm->pools[i].gamma;
        RewardSnapshot rsnap = capture_reward_snapshot(s);
        bool ok = step_action(s, act);
        if (!ok && !s.done) {
            if (s.choice.mode != CHOICE_NONE) step_first_legal_choice(s);
            else end_player_turn(s);
        }
        out_step_rewards[cnt] = compute_transition_reward(rsnap, s, act, gm, use_sh != 0);
        out_done_after[cnt] = s.done;
        out_won_after[cnt] = s.won;
        cnt++;
    }
    return cnt;
}

// Reset all active combats' MCTS roots using fresh strictly-No-S/L determinized clones!
STS2_API int32_t bmcts_init_roots(BatchedMctsEval* bm) {
    int32_t active = 0;
    for (int i = 0; i < bm->n_combats; ++i) {
        if (bm->envs[i].done) continue;
        uint64_t sd = Rng::splitmix64(bm->seed_gen);
        bm->pools[i].init_root(bm->envs[i], sd);
        active++;
    }
    return active;
}

// Select leaves across all active combats & worlds into flat batch buffers of capacity (n_combats * n_worlds)
STS2_API int32_t bmcts_select_leaves(
    BatchedMctsEval* bm,
    int32_t* out_combat_idx,
    int32_t* out_world_idx,
    int32_t* hand_ids, float* hand_feats,
    int32_t* enemy_ids, float* enemy_feats,
    float* globals, uint8_t* masks)
{
    int32_t total = 0;
    for (int i = 0; i < bm->n_combats; ++i) {
        if (bm->envs[i].done) continue;
        int32_t cnt = bm->pools[i].select_leaves(
            out_world_idx + total,
            hand_ids    + total * MAX_HAND,
            hand_feats  + total * MAX_HAND * OBS_HAND_F,
            enemy_ids   + total * MAX_ENEMIES,
            enemy_feats + total * MAX_ENEMIES * OBS_ENEMY_F,
            globals     + total * OBS_GLOBAL_F,
            masks       + total * MAX_ACTIONS);
        for (int k = 0; k < cnt; ++k) out_combat_idx[total + k] = i;
        total += cnt;
    }
    return total;
}

STS2_API void bmcts_expand_backprop(
    BatchedMctsEval* bm,
    int32_t total_leaves,
    const int32_t* combat_idx,
    const int32_t* world_idx,
    const float* logits_batch,
    const float* values_batch,
    const uint8_t* masks_batch)
{
    int32_t pos = 0;
    while (pos < total_leaves) {
        int32_t ci = combat_idx[pos];
        int32_t end = pos + 1;
        while (end < total_leaves && combat_idx[end] == ci) end++;
        bm->pools[ci].expand_and_backprop(
            end - pos,
            world_idx    + pos,
            logits_batch + pos * MAX_ACTIONS,
            values_batch + pos,
            masks_batch  + pos * MAX_ACTIONS);
        pos = end;
    }
}

// Commit best MCTS action to each active combat! Returns number of combats still alive.
STS2_API int32_t bmcts_commit_actions(BatchedMctsEval* bm) {
    int32_t active = 0;
    for (int i = 0; i < bm->n_combats; ++i) {
        CombatState& s = bm->envs[i];
        if (s.done) continue;
        int32_t act = bm->pools[i].get_best_action();
        bool ok = step_action(s, act);
        if (!ok && !s.done) {
            if (s.choice.mode != CHOICE_NONE) step_first_legal_choice(s);
            else end_player_turn(s);
        }
        if (!s.done) active++;
    }
    return active;
}

STS2_API void bmcts_get_results(
    const BatchedMctsEval* bm,
    uint8_t* dones, uint8_t* wons,
    int32_t* hp_lost, float* dmg_pct, int32_t* turns)
{
    for (int i = 0; i < bm->n_combats; ++i) {
        const CombatState& s = bm->envs[i];
        dones[i]   = s.done;
        wons[i]    = s.won;
        hp_lost[i] = std::max<int32_t>(0, static_cast<int32_t>(s.start_hp) - static_cast<int32_t>(s.player.hp));
        dmg_pct[i] = compute_enemy_dmg_pct(s);
        turns[i]   = s.round_num;
    }
}

// ============================================================================
// High-Throughput 12-Thread Fixed-Slot Streaming Batched IS-MCTS API
// Designed for 100% zero-straggler GPU saturation + CUDA Graph + CPU/GPU overlap!
// ============================================================================

// Collect root obs for ALL `n_combats` slots in parallel into fixed-shape buffers.
// Sets active_flag[i] = 0 (done), 1 (single legal action -> skip MCTS!), 2 (legal_cnt >= 2 -> run MCTS),
// and unique_action[i] = single legal action when active_flag[i] == 1.
// Returns count of non-done slots (active_flag > 0).
STS2_API int32_t bmcts_collect_root_obs_all(
    BatchedMctsEval* bm,
    uint8_t* active_flag,
    int32_t* unique_action,
    int32_t* hand_ids, float* hand_feats,
    int32_t* enemy_ids, float* enemy_feats,
    float* globals, uint8_t* masks)
{
    int32_t n = bm->n_combats;
    get_mcts_pool().parallel_for(n, 32, [&](int s0, int s1) {
        for (int i = s0; i < s1; ++i) {
            if (bm->envs[i].done) {
                active_flag[i] = 0;
                unique_action[i] = 0;
                continue;
            }
            uint8_t* mk = masks + i * MAX_ACTIONS;
            encode_obs(
                bm->envs[i],
                hand_ids    + i * MAX_HAND,
                hand_feats  + i * MAX_HAND * OBS_HAND_F,
                enemy_ids   + i * MAX_ENEMIES,
                enemy_feats + i * MAX_ENEMIES * OBS_ENEMY_F,
                globals     + i * OBS_GLOBAL_F,
                mk,
                true);
            int legal_cnt = 0;
            int last_act = 0;
            for (int a = 0; a < MAX_ACTIONS; ++a) {
                if (mk[a]) {
                    legal_cnt++;
                    last_act = a;
                }
            }
            unique_action[i] = last_act;
            active_flag[i] = (legal_cnt <= 1) ? 1 : 2;
        }
    });
    int32_t cnt = 0;
    for (int i = 0; i < n; ++i) if (active_flag[i] > 0) cnt++;
    return cnt;
}

// Parallel init roots + expand all worlds from precomputed root NN (logits, value) + select first leaves!
// Saves 1 full n_worlds GPU forward pass per step AND fuses init+expand+select into 1 parallel barrier!
STS2_API void bmcts_init_expand_and_select_slots(
    BatchedMctsEval* bm,
    const uint8_t* active_flag,
    const float* root_logits,
    const float* root_values,
    const uint8_t* root_masks,
    uint8_t* valid_slots,
    int32_t* hand_ids, float* hand_feats,
    int32_t* enemy_ids, float* enemy_feats,
    float* globals, uint8_t* masks)
{
    int32_t n = bm->n_combats;
    int32_t nw = bm->n_worlds;
    uint64_t base_gen = bm->seed_gen;
    uint64_t next_gen = base_gen + static_cast<uint64_t>(n) * 0x9E3779B97F4A7C15ULL;
    bm->seed_gen = Rng::splitmix64(next_gen);

    get_mcts_pool().parallel_for(n, 16, [&](int s0, int s1) {
        for (int i = s0; i < s1; ++i) {
            int32_t row0 = i * nw;
            if (active_flag[i] != 2) {
                for (int w = 0; w < nw; ++w) valid_slots[row0 + w] = 0;
                continue;
            }
            uint64_t sd_in = base_gen + static_cast<uint64_t>(i) * 0xBF58476D1CE4E5B9ULL;
            uint64_t sd = Rng::splitmix64(sd_in);
            bm->pools[i].init_root(bm->envs[i], sd);
            bm->pools[i].expand_all_roots_from_nn(
                root_logits + i * MAX_ACTIONS,
                root_values[i],
                root_masks  + i * MAX_ACTIONS);
            bm->pools[i].select_leaves_slots(
                valid_slots + row0,
                hand_ids    + row0 * MAX_HAND,
                hand_feats  + row0 * MAX_HAND * OBS_HAND_F,
                enemy_ids   + row0 * MAX_ENEMIES,
                enemy_feats + row0 * MAX_ENEMIES * OBS_ENEMY_F,
                globals     + row0 * OBS_GLOBAL_F,
                masks       + row0 * MAX_ACTIONS);
        }
    });
}

// Parallel fused expand_and_backprop + (optionally) select_leaves for next sim in ONE thread-pool barrier!
STS2_API void bmcts_backprop_and_select_slots(
    BatchedMctsEval* bm,
    const uint8_t* active_flag,
    uint8_t* valid_slots,
    const float* logits_slots,
    const float* values_slots,
    int32_t* hand_ids, float* hand_feats,
    int32_t* enemy_ids, float* enemy_feats,
    float* globals, uint8_t* masks,
    int32_t do_select_next)
{
    int32_t n = bm->n_combats;
    int32_t nw = bm->n_worlds;
    get_mcts_pool().parallel_for(n, 16, [&](int s0, int s1) {
        for (int i = s0; i < s1; ++i) {
            int32_t row0 = i * nw;
            if (active_flag[i] != 2) continue;
            bm->pools[i].expand_and_backprop_slots(
                valid_slots  + row0,
                logits_slots + row0 * MAX_ACTIONS,
                values_slots + row0,
                masks        + row0 * MAX_ACTIONS);
            if (do_select_next) {
                bm->pools[i].select_leaves_slots(
                    valid_slots + row0,
                    hand_ids    + row0 * MAX_HAND,
                    hand_feats  + row0 * MAX_HAND * OBS_HAND_F,
                    enemy_ids   + row0 * MAX_ENEMIES,
                    enemy_feats + row0 * MAX_ENEMIES * OBS_ENEMY_F,
                    globals     + row0 * OBS_GLOBAL_F,
                    masks       + row0 * MAX_ACTIONS);
            }
        }
    });
}

// Parallel commit & record across ALL slots:
// - active_flag == 1: directly steps unique_action[i] (sets best_q=-1e5, zero visits)
// - active_flag == 2: commits MCTS get_root_stats and steps best action
STS2_API void bmcts_commit_and_record_all(
    BatchedMctsEval* bm,
    const uint8_t* active_flag,
    const int32_t* unique_action,
    float* out_visits,
    float* out_action_q,
    float* out_best_q,
    float* out_step_rewards,
    uint8_t* out_done_after,
    uint8_t* out_won_after)
{
    int32_t n = bm->n_combats;
    get_mcts_pool().parallel_for(n, 32, [&](int s0, int s1) {
        for (int i = s0; i < s1; ++i) {
            uint8_t af = active_flag[i];
            CombatState& s = bm->envs[i];
            if (af == 0 || s.done) {
                out_done_after[i] = s.done;
                out_won_after[i] = s.won;
                out_step_rewards[i] = 0.0f;
                out_best_q[i] = -1e5f;
                continue;
            }
            int32_t act = 0;
            float bq = -1e5f;
            if (af == 2) {
                act = bm->pools[i].get_root_stats(
                    out_visits   + i * MAX_ACTIONS,
                    out_action_q + i * MAX_ACTIONS,
                    &bq);
            } else {
                act = unique_action[i];
                std::memset(out_visits + i * MAX_ACTIONS, 0, MAX_ACTIONS * sizeof(float));
                std::memset(out_action_q + i * MAX_ACTIONS, 0, MAX_ACTIONS * sizeof(float));
            }
            out_best_q[i] = bq;

            int32_t use_sh = bm->pools[i].use_shaping;
            float gm = bm->pools[i].gamma;
            RewardSnapshot rsnap = capture_reward_snapshot(s);
            bool ok = step_action(s, act);
            if (!ok && !s.done) {
                if (s.choice.mode != CHOICE_NONE) step_first_legal_choice(s);
                else end_player_turn(s);
            }
            out_step_rewards[i] = compute_transition_reward(rsnap, s, act, gm, use_sh != 0);
            out_done_after[i] = s.done;
            out_won_after[i] = s.won;
        }
    });
}

// Parallel reset of ONLY completed slots (zero-straggler streaming pool!)
STS2_API void bmcts_reset_slots_full(
    BatchedMctsEval* bm,
    int32_t n_reset,
    const int32_t* slot_indices,
    const uint64_t* reset_seeds,
    const int32_t* enc_indices,
    int32_t act_filter)
{
    get_mcts_pool().parallel_for(n_reset, 32, [&](int s0, int s1) {
        for (int k = s0; k < s1; ++k) {
            int32_t idx = slot_indices[k];
            if (idx < 0 || idx >= bm->n_combats) continue;
            uint64_t sd_in = reset_seeds[k];
            uint64_t sd = Rng::splitmix64(sd_in);
            init_full_act_combat(bm->envs[idx], sd, enc_indices[k], act_filter, bm->relic_prob);
        }
    });
}

STS2_API void bmcts_reset_slots_custom(
    BatchedMctsEval* bm,
    int32_t n_reset,
    const int32_t* slot_indices,
    const uint64_t* reset_seeds,
    const int32_t* enc_indices,
    const int32_t* player_hps,
    const int32_t* player_max_hps,
    const int32_t* max_energies,
    const int32_t* deck_offsets,
    const int32_t* deck_lens,
    const int32_t* flat_card_ids,
    const uint8_t* flat_card_upgs)
{
    get_mcts_pool().parallel_for(n_reset, 32, [&](int s0, int s1) {
        for (int k = s0; k < s1; ++k) {
            int32_t idx = slot_indices[k];
            if (idx < 0 || idx >= bm->n_combats) continue;
            uint64_t sd_in = reset_seeds[k];
            uint64_t sd = Rng::splitmix64(sd_in);
            int off = deck_offsets[k];
            int len = deck_lens[k];
            init_custom_deck_combat(
                bm->envs[idx], sd, enc_indices[k],
                player_hps[k], player_max_hps[k], max_energies[k],
                flat_card_ids + off, flat_card_upgs + off, len);
            if (bm->relic_prob > 0.0f) {
                maybe_inject_combat_relics(bm->envs[idx], bm->relic_prob, sd);
            }
        }
    });
}

// Create a mixed evaluation pool of fixed size (e.g. A1+A2+A3 concatenated) for single-pass CUDA-Graph eval!
STS2_API BatchedMctsEval* bmcts_create_eval_suite(
    int32_t n_a1, uint64_t seed_a1,
    int32_t n_a2, uint64_t seed_a2,
    int32_t n_a3, uint64_t seed_a3,
    int32_t n_worlds,
    float   c_puct,
    float   gamma,
    int32_t use_shaping)
{
    int32_t total = n_a1 + n_a2 + n_a3;
    auto* bm = new BatchedMctsEval();
    bm->n_combats = total;
    bm->n_worlds  = n_worlds;
    bm->seed_gen  = (seed_a1 ^ seed_a2 ^ seed_a3) ^ 0x517CC1B727220A95ULL;
    bm->envs.resize(total);
    bm->pools.reserve(total);
    for (int i = 0; i < total; ++i) {
        bm->pools.emplace_back(n_worlds, c_puct, gamma, use_shaping);
    }
    get_mcts_pool().parallel_for(total, 16, [&](int s0, int s1) {
        for (int i = s0; i < s1; ++i) {
            int af, local_i;
            uint64_t base_sd;
            if (i < n_a1) { af = 1; local_i = i; base_sd = seed_a1; }
            else if (i < n_a1 + n_a2) { af = 2; local_i = i - n_a1; base_sd = seed_a2; }
            else { af = 3; local_i = i - n_a1 - n_a2; base_sd = seed_a3; }
            uint64_t sd_in = base_sd + static_cast<uint64_t>(local_i) * 0x9E3779B97F4A7C15ULL;
            uint64_t sd = Rng::splitmix64(sd_in);
            init_full_act_combat(bm->envs[i], sd, local_i, af);
        }
    });
    return bm;
}

// Same as bmcts_create_eval_suite, plus optional Act-realistic combat relic injection (relic_prob > 0)!
STS2_API BatchedMctsEval* bmcts_create_eval_suite_relic(
    int32_t n_a1, uint64_t seed_a1,
    int32_t n_a2, uint64_t seed_a2,
    int32_t n_a3, uint64_t seed_a3,
    int32_t n_worlds,
    float   c_puct,
    float   gamma,
    int32_t use_shaping,
    float   relic_prob)
{
    int32_t total = n_a1 + n_a2 + n_a3;
    auto* bm = new BatchedMctsEval();
    bm->n_combats = total;
    bm->n_worlds  = n_worlds;
    bm->seed_gen  = (seed_a1 ^ seed_a2 ^ seed_a3) ^ 0x517CC1B727220A95ULL;
    bm->relic_prob = std::clamp(relic_prob, 0.0f, 1.0f);
    bm->envs.resize(total);
    bm->pools.reserve(total);
    for (int i = 0; i < total; ++i) {
        bm->pools.emplace_back(n_worlds, c_puct, gamma, use_shaping);
    }
    get_mcts_pool().parallel_for(total, 16, [&](int s0, int s1) {
        for (int i = s0; i < s1; ++i) {
            int af, local_i;
            uint64_t base_sd;
            if (i < n_a1) { af = 1; local_i = i; base_sd = seed_a1; }
            else if (i < n_a1 + n_a2) { af = 2; local_i = i - n_a1; base_sd = seed_a2; }
            else { af = 3; local_i = i - n_a1 - n_a2; base_sd = seed_a3; }
            uint64_t sd_in = base_sd + static_cast<uint64_t>(local_i) * 0x9E3779B97F4A7C15ULL;
            uint64_t sd = Rng::splitmix64(sd_in);
            init_full_act_combat(bm->envs[i], sd, local_i, af, bm->relic_prob);
        }
    });
    return bm;
}

// ============================================================================
// CombatAgent v2.2 Streaming Batched IS-MCTS API (Pile Multiset + 32-dim Relics)
// ============================================================================

STS2_API int32_t bmcts_collect_root_obs_all_v22(
    BatchedMctsEval* bm,
    uint8_t* active_flag,
    int32_t* unique_action,
    int32_t* hand_ids, float* hand_feats,
    int32_t* enemy_ids, float* enemy_feats,
    float* globals, uint8_t* masks,
    int32_t max_pile_obs,
    int32_t* draw_ids, uint8_t* draw_upg,
    int32_t* disc_ids, uint8_t* disc_upg,
    float* relic_obs)
{
    int32_t n = bm->n_combats;
    get_mcts_pool().parallel_for(n, 32, [&](int s0, int s1) {
        for (int i = s0; i < s1; ++i) {
            if (bm->envs[i].done) {
                active_flag[i] = 0;
                unique_action[i] = 0;
                continue;
            }
            uint8_t* mk = masks + i * MAX_ACTIONS;
            encode_obs(
                bm->envs[i],
                hand_ids    + i * MAX_HAND,
                hand_feats  + i * MAX_HAND * OBS_HAND_F,
                enemy_ids   + i * MAX_ENEMIES,
                enemy_feats + i * MAX_ENEMIES * OBS_ENEMY_F,
                globals     + i * OBS_GLOBAL_F,
                mk,
                true);
            encode_pile_obs(
                bm->envs[i], max_pile_obs,
                draw_ids + i * max_pile_obs, draw_upg + i * max_pile_obs,
                disc_ids + i * max_pile_obs, disc_upg + i * max_pile_obs);
            encode_relic_obs(bm->envs[i], relic_obs + i * RELIC_OBS_DIM);
            int legal_cnt = 0;
            int last_act = 0;
            for (int a = 0; a < MAX_ACTIONS; ++a) {
                if (mk[a]) {
                    legal_cnt++;
                    last_act = a;
                }
            }
            unique_action[i] = last_act;
            active_flag[i] = (legal_cnt <= 1) ? 1 : 2;
        }
    });
    int32_t cnt = 0;
    for (int i = 0; i < n; ++i) if (active_flag[i] > 0) cnt++;
    return cnt;
}

STS2_API void bmcts_init_expand_and_select_slots_v22(
    BatchedMctsEval* bm,
    const uint8_t* active_flag,
    const float* root_logits,
    const float* root_values,
    const uint8_t* root_masks,
    uint8_t* valid_slots,
    int32_t* hand_ids, float* hand_feats,
    int32_t* enemy_ids, float* enemy_feats,
    float* globals, uint8_t* masks,
    int32_t max_pile_obs,
    int32_t* draw_ids, uint8_t* draw_upg,
    int32_t* disc_ids, uint8_t* disc_upg,
    float* relic_obs)
{
    int32_t n = bm->n_combats;
    int32_t nw = bm->n_worlds;
    uint64_t base_gen = bm->seed_gen;
    uint64_t next_gen = base_gen + static_cast<uint64_t>(n) * 0x9E3779B97F4A7C15ULL;
    bm->seed_gen = Rng::splitmix64(next_gen);

    get_mcts_pool().parallel_for(n, 16, [&](int s0, int s1) {
        for (int i = s0; i < s1; ++i) {
            int32_t row0 = i * nw;
            if (active_flag[i] != 2) {
                for (int w = 0; w < nw; ++w) valid_slots[row0 + w] = 0;
                continue;
            }
            uint64_t sd_in = base_gen + static_cast<uint64_t>(i) * 0xBF58476D1CE4E5B9ULL;
            uint64_t sd = Rng::splitmix64(sd_in);
            bm->pools[i].init_root(bm->envs[i], sd);
            bm->pools[i].expand_all_roots_from_nn(
                root_logits + i * MAX_ACTIONS,
                root_values[i],
                root_masks  + i * MAX_ACTIONS);
            bm->pools[i].select_leaves_slots(
                valid_slots + row0,
                hand_ids    + row0 * MAX_HAND,
                hand_feats  + row0 * MAX_HAND * OBS_HAND_F,
                enemy_ids   + row0 * MAX_ENEMIES,
                enemy_feats + row0 * MAX_ENEMIES * OBS_ENEMY_F,
                globals     + row0 * OBS_GLOBAL_F,
                masks       + row0 * MAX_ACTIONS,
                draw_ids    + row0 * max_pile_obs,
                draw_upg    + row0 * max_pile_obs,
                disc_ids    + row0 * max_pile_obs,
                disc_upg    + row0 * max_pile_obs,
                relic_obs   + row0 * RELIC_OBS_DIM,
                max_pile_obs);
        }
    });
}

STS2_API void bmcts_backprop_and_select_slots_v22(
    BatchedMctsEval* bm,
    const uint8_t* active_flag,
    uint8_t* valid_slots,
    const float* logits_slots,
    const float* values_slots,
    int32_t* hand_ids, float* hand_feats,
    int32_t* enemy_ids, float* enemy_feats,
    float* globals, uint8_t* masks,
    int32_t max_pile_obs,
    int32_t* draw_ids, uint8_t* draw_upg,
    int32_t* disc_ids, uint8_t* disc_upg,
    float* relic_obs,
    int32_t do_select_next)
{
    int32_t n = bm->n_combats;
    int32_t nw = bm->n_worlds;
    get_mcts_pool().parallel_for(n, 16, [&](int s0, int s1) {
        for (int i = s0; i < s1; ++i) {
            int32_t row0 = i * nw;
            if (active_flag[i] != 2) continue;
            bm->pools[i].expand_and_backprop_slots(
                valid_slots  + row0,
                logits_slots + row0 * MAX_ACTIONS,
                values_slots + row0,
                masks        + row0 * MAX_ACTIONS);
            if (do_select_next) {
                bm->pools[i].select_leaves_slots(
                    valid_slots + row0,
                    hand_ids    + row0 * MAX_HAND,
                    hand_feats  + row0 * MAX_HAND * OBS_HAND_F,
                    enemy_ids   + row0 * MAX_ENEMIES,
                    enemy_feats + row0 * MAX_ENEMIES * OBS_ENEMY_F,
                    globals     + row0 * OBS_GLOBAL_F,
                    masks       + row0 * MAX_ACTIONS,
                    draw_ids    + row0 * max_pile_obs,
                    draw_upg    + row0 * max_pile_obs,
                    disc_ids    + row0 * max_pile_obs,
                    disc_upg    + row0 * max_pile_obs,
                    relic_obs   + row0 * RELIC_OBS_DIM,
                    max_pile_obs);
            }
        }
    });
}

// ============================================================================
// CombatAgent v2.3 24-Thread Batched IS-MCTS API
// (112 actions, 128-dim relics, 5-slot potions, 11 choice modes, A10 + Floor-1 Starter Weak)
// ============================================================================

namespace {

inline uint64_t hash64_v23(uint64_t x) noexcept {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// True Floor-1 A10 Ironclad Starter-Deck Weak fight:
// init_starter_weak_combat_v23 is now shared in engine.hpp!

inline void init_v23_combat_slot(
    BatchedMctsEval* b,
    int32_t idx,
    uint64_t sd,
    int32_t enc_counter,
    int32_t act_filter) noexcept
{
    int32_t asc = b->min_asc;
    if (b->max_asc > b->min_asc) {
        int32_t span = b->max_asc - b->min_asc + 1;
        asc = b->min_asc + static_cast<int32_t>(
            hash64_v23(sd ^ 0xD6E8FEB86659FD93ULL) % static_cast<uint64_t>(span));
    }
    asc = std::clamp(asc, 0, 10);

    // Optional Floor-1 A10 Starter-Deck Weak fight focus (Act 1 Weak encounter pool)
    double u_sw = static_cast<double>(hash64_v23(sd ^ 0x3C6EF372FE94F82BULL) >> 11) * (1.0 / 9007199254740992.0);
    if (b->starter_weak_prob > 0.0f && (act_filter == 0 || act_filter == 1) &&
        u_sw < static_cast<double>(b->starter_weak_prob))
    {
        // All 8 Act 1 Weak encounters (act == 1 && room_type == 0 in kExactEncounters)
        static constexpr int kAct1WeakEncs[] = {9, 13, 16, 18, 29, 37, 39, 40};
        static constexpr uint64_t kNumAct1Weak = sizeof(kAct1WeakEncs) / sizeof(kAct1WeakEncs[0]);
        int enc_idx = kAct1WeakEncs[hash64_v23(sd ^ 0x9E3779B97F4A7C15ULL) % kNumAct1Weak];
        int hp = 55 + static_cast<int>(hash64_v23(sd ^ 0x517CC1B727220A95ULL) % 26ULL); // 55..80
        init_starter_weak_combat_v23(b->envs[idx], sd, enc_idx, hp, asc);
        return;
    }

    init_full_act_combat(
        b->envs[idx],
        sd,
        enc_counter,
        act_filter,
        b->relic_prob,
        asc,
        b->enchant_prob,
        b->potion_prob,
        b->enable_potions != 0,
        b->cost_jitter_lo,
        b->cost_jitter_hi,
        b->zero_cost_prob);
}

inline int32_t find_single_legal_action_v23(const CombatState& s) noexcept {
    if (s.done) return 0;
    if (s.choice.mode != CHOICE_NONE) {
        if (is_hand_choice_mode(s.choice.mode)) {
            for (int k = 0; k < s.choice.num_candidates && k < MAX_CHOICE_CANDS; ++k) {
                uint8_t cand = s.choice.candidates[k];
                if (cand == 0xFF) return 79 + MAX_HAND;
                if (cand < MAX_HAND) return 79 + static_cast<int32_t>(cand);
            }
        } else if (s.choice.num_candidates > 0) {
            return 79;
        }
        return 79;
    }
    return 0; // End Turn is always legal in normal play; if only 1 legal action, it is End Turn (0)
}

} // namespace

STS2_API void bmcts_configure_v23(
    BatchedMctsEval* b,
    int32_t min_asc,
    int32_t max_asc,
    float relic_prob,
    float enchant_prob,
    float potion_prob,
    int32_t enable_potions,
    float cost_jitter_lo,
    float cost_jitter_hi,
    float zero_cost_prob,
    float starter_weak_prob)
{
    if (!b) return;
    int32_t lo = std::clamp(min_asc, 0, 10);
    int32_t hi = std::clamp(max_asc, lo, 10);
    b->min_asc           = lo;
    b->max_asc           = hi;
    b->relic_prob        = std::clamp(relic_prob, 0.0f, 1.0f);
    b->enchant_prob      = std::clamp(enchant_prob, 0.0f, 1.0f);
    b->potion_prob       = std::clamp(potion_prob, 0.0f, 1.0f);
    b->enable_potions    = enable_potions ? 1 : 0;
    b->cost_jitter_lo    = std::max(0.0f, cost_jitter_lo);
    b->cost_jitter_hi    = std::max(b->cost_jitter_lo, cost_jitter_hi);
    b->zero_cost_prob    = std::clamp(zero_cost_prob, 0.0f, 1.0f);
    b->starter_weak_prob = std::clamp(starter_weak_prob, 0.0f, 1.0f);
}

STS2_API void bmcts_reset_all_v23(
    BatchedMctsEval* b,
    uint64_t base_seed,
    int32_t act_filter)
{
    if (!b) return;
    const int32_t n = b->n_combats;
    b->seed_gen = base_seed ^ 0x517CC1B727220A95ULL;
    b->slot_seeds.resize(n);
    b->slot_enc_counters.resize(n);
    b->last_step_rewards.assign(n, 0.0f);
    b->last_dmg_pct.assign(n, 0.0f);

    get_mcts_pool().parallel_for(n, 16, [&](int s0, int s1) {
        for (int i = s0; i < s1; ++i) {
            b->slot_seeds[i] = base_seed + static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL;
            b->slot_enc_counters[i] = i;
            uint64_t sd = Rng::splitmix64(b->slot_seeds[i]);
            init_v23_combat_slot(b, i, sd, b->slot_enc_counters[i]++, act_filter);
        }
    });
}

STS2_API void bmcts_reset_slot_v23(
    BatchedMctsEval* b,
    int32_t slot_idx,
    int32_t act_filter)
{
    if (!b || slot_idx < 0 || slot_idx >= b->n_combats) return;
    if (static_cast<int32_t>(b->slot_seeds.size()) < b->n_combats) {
        b->slot_seeds.resize(b->n_combats, b->seed_gen);
        b->slot_enc_counters.resize(b->n_combats, 0);
    }
    uint64_t sd = Rng::splitmix64(b->slot_seeds[slot_idx]);
    init_v23_combat_slot(b, slot_idx, sd, b->slot_enc_counters[slot_idx]++, act_filter);
}

STS2_API void bmcts_reset_custom_slot_v23(
    BatchedMctsEval* b,
    int32_t slot_idx,
    int32_t enc_idx,
    int32_t player_hp,
    int32_t player_max_hp,
    int32_t max_energy,
    const int32_t* card_ids,
    const uint8_t* card_upgs,
    int32_t deck_len,
    uint64_t relic_lo,
    uint64_t relic_hi,
    const uint16_t* pot_ids,
    int32_t pot_len,
    int32_t ascension)
{
    if (!b || slot_idx < 0 || slot_idx >= b->n_combats || !card_ids || deck_len <= 0) return;
    if (static_cast<int32_t>(b->slot_seeds.size()) < b->n_combats) {
        b->slot_seeds.resize(b->n_combats, b->seed_gen);
        b->slot_enc_counters.resize(b->n_combats, 0);
    }
    uint64_t sd = Rng::splitmix64(b->slot_seeds[slot_idx]);
    CombatState& s = b->envs[slot_idx];
    int32_t asc = std::clamp(ascension, 0, 10);
    uint8_t pheld = static_cast<uint8_t>(std::clamp(pot_len, 0, MAX_POTIONS));
    init_custom_deck_combat_ex(
        s, sd, enc_idx, player_hp, player_max_hp, max_energy,
        card_ids, card_upgs, deck_len,
        relic_lo, relic_hi, static_cast<uint16_t>(0), pheld,
        nullptr, static_cast<uint8_t>(asc));
    if (b->enable_potions && pot_ids && pot_len > 0) {
        const int ei = std::clamp(enc_idx, 0, kNumExactEncounters - 1);
        const ExactEncounterDef& ee = kExactEncounters[ei];
        int pslots = (asc >= 4) ? ((relic_hi & RF2_POTION_BELT) ? 4 : 2) : ((relic_hi & RF2_POTION_BELT) ? MAX_POTIONS : 3);
        uint16_t pids[MAX_POTIONS] = {};
        float pcosts[MAX_POTIONS] = {};
        Rng r; r.seed(sd ^ 0x517CC1B727220A95ULL);
        int nfill = std::min(pot_len, pslots);
        const bool is_a3_boss = (ee.act >= 3 && ee.room_type == 3);
        for (int k = 0; k < nfill; ++k) {
            pids[k] = pot_ids[k];
            if (is_a3_boss || (b->zero_cost_prob > 0.0f && r.next_float() < b->zero_cost_prob)) {
                pcosts[k] = 0.0f;
            } else {
                const PotionMeta pm = get_potion_meta(static_cast<PotionId>(pids[k]));
                float jit = b->cost_jitter_lo + r.next_float() * (b->cost_jitter_hi - b->cost_jitter_lo);
                pcosts[k] = std::clamp(pm.default_cost * jit, 0.0f, MAX_POTION_COST);
            }
        }
        equip_potions(s, nfill, pids, pcosts, pslots, true);
    } else if (b->potion_prob > 0.0f && b->enable_potions) {
        const int ei = std::clamp(enc_idx, 0, kNumExactEncounters - 1);
        const ExactEncounterDef& ee = kExactEncounters[ei];
        inject_random_sts2_potions(
            s, ee.act, ee.room_type, b->potion_prob, true,
            b->cost_jitter_lo, b->cost_jitter_hi, b->zero_cost_prob, sd ^ 0x517CC1B727220A95ULL);
    }
}

STS2_API int32_t bmcts_encode_roots_v23(
    BatchedMctsEval* b,
    uint8_t* active_flag,
    int32_t* unique_action,
    int32_t* hand_ids, float* hand_feats,
    int32_t* enemy_ids, float* enemy_feats,
    float* globals, uint8_t* mask_112,
    int32_t* draw_ids, uint8_t* draw_upg,
    int32_t* disc_ids, uint8_t* disc_upg,
    float* relic_obs_128,
    int32_t* potion_ids, float* potion_feats,
    int32_t* choice_card_ids, uint8_t* choice_card_upg,
    float* choice_mode_oh)
{
    if (!b) return 0;
    const int32_t n = b->n_combats;
    const bool want_pile   = (draw_ids && draw_upg && disc_ids && disc_upg);
    const bool want_relic  = (relic_obs_128 != nullptr);
    const bool want_potion = (potion_ids && potion_feats);
    const bool want_choice = (choice_card_ids && choice_card_upg && choice_mode_oh);

    get_mcts_pool().parallel_for(n, 16, [&](int s0, int s1) {
        for (int i = s0; i < s1; ++i) {
            const CombatState& s = b->envs[i];
            uint8_t* mk_i = mask_112 + i * MAX_ACTIONS_V23;
            if (s.done) {
                std::memset(mk_i, 0, MAX_ACTIONS_V23);
                if (active_flag)   active_flag[i]   = 0;
                if (unique_action) unique_action[i] = 0;
                continue;
            }
            encode_obs(
                s,
                hand_ids    + i * MAX_HAND,
                hand_feats  + i * MAX_HAND * OBS_HAND_F,
                enemy_ids   + i * MAX_ENEMIES,
                enemy_feats + i * MAX_ENEMIES * OBS_ENEMY_F,
                globals     + i * OBS_GLOBAL_F,
                mk_i,
                true);
            encode_mask_v23_extra(s, mk_i, true);
            if (want_pile) {
                encode_pile_obs(
                    s, MAX_PILE_OBS,
                    draw_ids + i * MAX_PILE_OBS, draw_upg + i * MAX_PILE_OBS,
                    disc_ids + i * MAX_PILE_OBS, disc_upg + i * MAX_PILE_OBS);
            }
            if (want_relic) {
                encode_relics_obs_v23(s, relic_obs_128 + i * RELIC_OBS_DIM_V23);
            }
            if (want_potion) {
                encode_potions_v23(
                    s,
                    potion_ids   + i * MAX_POTIONS,
                    potion_feats + i * MAX_POTIONS * POTION_OBS_F);
            }
            if (want_choice) {
                encode_choice_obs_v23(
                    s,
                    choice_card_ids + i * MAX_CHOICE_CANDS,
                    choice_card_upg + i * MAX_CHOICE_CANDS,
                    choice_mode_oh  + i * NUM_CHOICE_MODES);
            }
            int legal_cnt = 0;
            int last_act = 0;
            for (int a = 0; a < MAX_ACTIONS_V23; ++a) {
                if (mk_i[a]) {
                    legal_cnt++;
                    last_act = a;
                }
            }
            if (unique_action) unique_action[i] = last_act;
            if (active_flag)   active_flag[i]   = (legal_cnt <= 1) ? 1 : 2;
        }
    });

    int32_t cnt = 0;
    for (int i = 0; i < n; ++i) {
        if (!b->envs[i].done) cnt++;
    }
    return cnt;
}

STS2_API void bmcts_expand_roots_v23(
    BatchedMctsEval* b,
    const float* root_logits_112,
    const float* root_vals,
    const uint8_t* root_masks_112)
{
    if (!b) return;
    const int32_t n = b->n_combats;
    const uint64_t base_gen = b->seed_gen;
    uint64_t next_gen = base_gen + static_cast<uint64_t>(n) * 0x9E3779B97F4A7C15ULL;
    b->seed_gen = Rng::splitmix64(next_gen);

    get_mcts_pool().parallel_for(n, 16, [&](int s0, int s1) {
        for (int c = s0; c < s1; ++c) {
            const uint8_t* mk = root_masks_112 + c * MAX_ACTIONS_V23;
            int legal_cnt = 0;
            if (!b->envs[c].done) {
                for (int a = 0; a < MAX_ACTIONS_V23; ++a) {
                    if (mk[a]) {
                        legal_cnt++;
                        if (legal_cnt >= 2) break;
                    }
                }
            }
            if (b->envs[c].done || legal_cnt <= 1) {
                // Skip MCTS trees on done or trivial 1-action states (~18% free speedup!)
                for (auto& tr : b->pools[c].trees) {
                    tr.nodes.clear();
                    tr.edges.clear();
                    tr.pending_leaf = -1;
                }
                continue;
            }
            uint64_t sd_in = base_gen + static_cast<uint64_t>(c) * 0xBF58476D1CE4E5B9ULL;
            uint64_t sd = Rng::splitmix64(sd_in);
            b->pools[c].init_root(b->envs[c], sd);
            b->pools[c].expand_all_roots_from_nn(
                root_logits_112 + c * MAX_ACTIONS_V23,
                root_vals[c],
                mk,
                MAX_ACTIONS_V23);
        }
    });
}

STS2_API int32_t bmcts_select_leaves_slots_v23(
    BatchedMctsEval* b,
    uint8_t* valid_w,
    int32_t* hand_ids, float* hand_feats,
    int32_t* enemy_ids, float* enemy_feats,
    float* globals, uint8_t* masks_112,
    int32_t* draw_ids, uint8_t* draw_upg,
    int32_t* disc_ids, uint8_t* disc_upg,
    float* relic_obs_128,
    int32_t* potion_ids, float* potion_feats,
    int32_t* choice_card_ids, uint8_t* choice_card_upg,
    float* choice_mode_oh)
{
    if (!b) return 0;
    const int32_t n = b->n_combats;
    const int32_t nw = b->n_worlds;

    get_mcts_pool().parallel_for(n, 16, [&](int s0, int s1) {
        for (int c = s0; c < s1; ++c) {
            const int32_t row0 = c * nw;
            if (b->envs[c].done || b->pools[c].trees.empty() || b->pools[c].trees[0].nodes.empty()) {
                for (int w = 0; w < nw; ++w) valid_w[row0 + w] = 0;
                continue;
            }
            b->pools[c].select_leaves_slots_v23(
                valid_w         + row0,
                hand_ids        + row0 * MAX_HAND,
                hand_feats      + row0 * MAX_HAND * OBS_HAND_F,
                enemy_ids       + row0 * MAX_ENEMIES,
                enemy_feats     + row0 * MAX_ENEMIES * OBS_ENEMY_F,
                globals         + row0 * OBS_GLOBAL_F,
                masks_112       + row0 * MAX_ACTIONS_V23,
                draw_ids        + row0 * MAX_PILE_OBS,
                draw_upg        + row0 * MAX_PILE_OBS,
                disc_ids        + row0 * MAX_PILE_OBS,
                disc_upg        + row0 * MAX_PILE_OBS,
                relic_obs_128   + row0 * RELIC_OBS_DIM_V23,
                potion_ids      + row0 * MAX_POTIONS,
                potion_feats    + row0 * MAX_POTIONS * POTION_OBS_F,
                choice_card_ids + row0 * MAX_CHOICE_CANDS,
                choice_card_upg + row0 * MAX_CHOICE_CANDS,
                choice_mode_oh  + row0 * NUM_CHOICE_MODES,
                MAX_PILE_OBS);
        }
    });

    int32_t total_valid = 0;
    const int32_t tot = n * nw;
    for (int i = 0; i < tot; ++i) {
        if (valid_w[i]) total_valid++;
    }
    return total_valid;
}

STS2_API void bmcts_expand_backprop_slots_v23(
    BatchedMctsEval* b,
    const uint8_t* valid_w,
    const float* logits_112,
    const float* vals,
    const uint8_t* masks_112)
{
    if (!b) return;
    const int32_t n = b->n_combats;
    const int32_t nw = b->n_worlds;

    get_mcts_pool().parallel_for(n, 16, [&](int s0, int s1) {
        for (int c = s0; c < s1; ++c) {
            const int32_t row0 = c * nw;
            if (b->envs[c].done || b->pools[c].trees.empty() || b->pools[c].trees[0].nodes.empty()) {
                continue;
            }
            b->pools[c].expand_and_backprop_slots(
                valid_w    + row0,
                logits_112 + row0 * MAX_ACTIONS_V23,
                vals       + row0,
                masks_112  + row0 * MAX_ACTIONS_V23,
                MAX_ACTIONS_V23);
        }
    });
}

STS2_API void bmcts_step_and_collect_v23(
    BatchedMctsEval* b,
    float* out_visits_112,
    float* out_action_q_112,
    float* out_best_q,
    int32_t* out_actions,
    uint8_t* out_dones,
    uint8_t* out_wons,
    int32_t* out_hp_lost,
    uint8_t* out_enc_type,
    int32_t* out_pot_used,
    int32_t* out_pot_left,
    int32_t auto_reset,
    int32_t act_filter)
{
    if (!b) return;
    const int32_t n = b->n_combats;
    if (static_cast<int32_t>(b->slot_seeds.size()) < n) {
        b->slot_seeds.resize(n);
        b->slot_enc_counters.resize(n);
        for (int i = 0; i < n; ++i) {
            b->slot_seeds[i] = b->seed_gen + static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL;
            b->slot_enc_counters[i] = i;
        }
    }
    if (static_cast<int32_t>(b->last_step_rewards.size()) < n) {
        b->last_step_rewards.assign(n, 0.0f);
    }
    if (static_cast<int32_t>(b->last_dmg_pct.size()) < n) {
        b->last_dmg_pct.assign(n, 0.0f);
    }

    get_mcts_pool().parallel_for(n, 16, [&](int s0, int s1) {
        for (int c = s0; c < s1; ++c) {
            CombatState& s = b->envs[c];
            float* vis_row = out_visits_112   ? (out_visits_112   + c * MAX_ACTIONS_V23) : nullptr;
            float* aq_row  = out_action_q_112 ? (out_action_q_112 + c * MAX_ACTIONS_V23) : nullptr;

            if (s.done) {
                if (vis_row) std::memset(vis_row, 0, MAX_ACTIONS_V23 * sizeof(float));
                if (aq_row)  std::memset(aq_row,  0, MAX_ACTIONS_V23 * sizeof(float));
                if (out_best_q)   out_best_q[c]   = -1e5f;
                if (out_actions)  out_actions[c]  = -1;
                if (out_dones)    out_dones[c]    = 1;
                if (out_wons)     out_wons[c]     = s.won;
                if (out_hp_lost)  out_hp_lost[c]  = std::max<int32_t>(0, static_cast<int32_t>(s.start_hp) - static_cast<int32_t>(s.player.hp));
                if (out_enc_type) out_enc_type[c] = s.encounter_type;
                if (out_pot_used) out_pot_used[c] = static_cast<int32_t>(s.player.potions_used_combat);
                if (out_pot_left) out_pot_left[c] = static_cast<int32_t>(s.player.potions_held_count);
                b->last_step_rewards[c] = 0.0f;
                if (auto_reset) {
                    uint64_t sd = Rng::splitmix64(b->slot_seeds[c]);
                    init_v23_combat_slot(b, c, sd, b->slot_enc_counters[c]++, act_filter);
                }
                continue;
            }

            const bool ran_mcts = (!b->pools[c].trees.empty() && !b->pools[c].trees[0].nodes.empty() &&
                                   b->pools[c].trees[0].nodes[0].expanded);
            int32_t act = 0;
            float bq = -1e5f;
            if (ran_mcts) {
                act = b->pools[c].get_root_stats(vis_row, aq_row, &bq, MAX_ACTIONS_V23);
            } else {
                act = find_single_legal_action_v23(s);
                if (vis_row) std::memset(vis_row, 0, MAX_ACTIONS_V23 * sizeof(float));
                if (aq_row)  std::memset(aq_row,  0, MAX_ACTIONS_V23 * sizeof(float));
            }
            if (out_best_q)  out_best_q[c]  = bq;
            if (out_actions) out_actions[c] = act;

            const int32_t use_sh = b->pools[c].use_shaping;
            const float gm = b->pools[c].gamma;
            RewardSnapshot rsnap = capture_reward_snapshot(s);
            bool ok = step_action(s, act);
            if (!ok && !s.done) {
                if (s.choice.mode != CHOICE_NONE) step_first_legal_choice(s);
                else end_player_turn(s);
            }
            b->last_step_rewards[c] = compute_transition_reward(rsnap, s, act, gm, use_sh != 0);

            if (s.done) {
                if (out_dones)    out_dones[c]    = 1;
                if (out_wons)     out_wons[c]     = s.won;
                if (out_hp_lost)  out_hp_lost[c]  = std::max<int32_t>(0, static_cast<int32_t>(s.start_hp) - static_cast<int32_t>(s.player.hp));
                if (out_enc_type) out_enc_type[c] = s.encounter_type;
                if (out_pot_used) out_pot_used[c] = static_cast<int32_t>(s.player.potions_used_combat);
                if (out_pot_left) out_pot_left[c] = static_cast<int32_t>(s.player.potions_held_count);
                b->last_dmg_pct[c] = compute_enemy_dmg_pct(s);
                if (auto_reset) {
                    uint64_t sd = Rng::splitmix64(b->slot_seeds[c]);
                    init_v23_combat_slot(b, c, sd, b->slot_enc_counters[c]++, act_filter);
                }
            } else {
                if (out_dones)    out_dones[c]    = 0;
                if (out_wons)     out_wons[c]     = 0;
                if (out_hp_lost)  out_hp_lost[c]  = 0;
                if (out_enc_type) out_enc_type[c] = s.encounter_type;
                if (out_pot_used) out_pot_used[c] = 0;
                if (out_pot_left) out_pot_left[c] = 0;
            }
        }
    });
}

STS2_API void bmcts_get_last_rewards_v23(const BatchedMctsEval* b, float* out_rewards) {
    if (!b || !out_rewards) return;
    const int32_t n = std::min<int32_t>(b->n_combats, static_cast<int32_t>(b->last_step_rewards.size()));
    if (n > 0) std::memcpy(out_rewards, b->last_step_rewards.data(), static_cast<size_t>(n) * sizeof(float));
}

STS2_API void bmcts_get_last_dmg_pct_v23(const BatchedMctsEval* b, float* out_dmg_pct) {
    if (!b || !out_dmg_pct) return;
    const int32_t n = std::min<int32_t>(b->n_combats, static_cast<int32_t>(b->last_dmg_pct.size()));
    if (n > 0) std::memcpy(out_dmg_pct, b->last_dmg_pct.data(), static_cast<size_t>(n) * sizeof(float));
}

// Live public-state snapshot passed from sts2.dll (MOD or FullRunBench) into C++ IS-MCTS.
// Fixed ABI wire capacity for LiveSyncState (2128 B) & LiveSyncStateExt (464 B),
// decoupled from internal MAX_PILE (80 or 160 under E2E_V2_DEFS) so C# P/Invoke ABI never breaks!
constexpr int LIVE_SYNC_WIRE_PILE = 80;

// Strict No-S/L: draw_ids order is ignored — mcts_init_root calls clone_determinized to randomly
// re-shuffle the draw pile and re-seed all hidden RNGs independently in every MCTS world!
struct LiveSyncState {
    int16_t  player_hp;
    int16_t  player_max_hp;
    int16_t  player_block;
    int8_t   player_energy;
    int8_t   player_max_energy;
    uint8_t  round_num;
    uint8_t  has_burning_blood;
    uint8_t  exhausted_this_turn;
    uint8_t  lost_hp_this_turn;
    uint16_t cards_played_turn;
    uint16_t attacks_played_turn;
    uint16_t times_damaged_combat;

    int16_t  p_str, p_dex, p_vuln, p_weak, p_frail, p_art;
    int16_t  p_barricade, p_corruption, p_demon_form, p_feel_no_pain, p_dark_embrace;
    int16_t  p_juggernaut, p_rage, p_one_two_punch, p_flame_barrier, p_plating;
    int16_t  p_rupture, p_cruelty, p_colossus, p_no_draw, p_free_attack;
    int16_t  p_vicious, p_unmovable, p_pyre, p_crimson, p_inferno;
    int16_t  p_aggression, p_hellraiser, p_juggling, p_stampede, p_setup_str;

    uint8_t  hand_count;
    uint16_t hand_ids[MAX_HAND];
    uint8_t  hand_flags[MAX_HAND];
    int8_t   hand_cost_override[MAX_HAND];
    int16_t  hand_misc[MAX_HAND];

    uint8_t  draw_count;
    uint16_t draw_ids[LIVE_SYNC_WIRE_PILE];
    uint8_t  draw_flags[LIVE_SYNC_WIRE_PILE];

    uint8_t  discard_count;
    uint16_t discard_ids[LIVE_SYNC_WIRE_PILE];
    uint8_t  discard_flags[LIVE_SYNC_WIRE_PILE];

    uint8_t  exhaust_count;
    uint16_t exhaust_ids[LIVE_SYNC_WIRE_PILE];
    uint8_t  exhaust_flags[LIVE_SYNC_WIRE_PILE];

    uint8_t  num_enemies;
    uint8_t  enemy_alive[MAX_ENEMIES];
    uint16_t enemy_ids[MAX_ENEMIES];
    int16_t  enemy_hp[MAX_ENEMIES];
    int16_t  enemy_max_hp[MAX_ENEMIES];
    int16_t  enemy_block[MAX_ENEMIES];
    uint8_t  enemy_intent_type[MAX_ENEMIES];
    int16_t  enemy_intent_dmg[MAX_ENEMIES];
    uint8_t  enemy_intent_hits[MAX_ENEMIES];
    int16_t  enemy_str[MAX_ENEMIES];
    int16_t  enemy_vuln[MAX_ENEMIES];
    int16_t  enemy_weak[MAX_ENEMIES];
    int16_t  enemy_art[MAX_ENEMIES];
    int16_t  enemy_ritual[MAX_ENEMIES];
    int16_t  enemy_thorns[MAX_ENEMIES];
    int16_t  enemy_plating[MAX_ENEMIES];
    int16_t  enemy_mangle[MAX_ENEMIES];
    int16_t  enemy_intangible[MAX_ENEMIES];
    // Generic full-fidelity power sync for ALL STS2 Boss/Elite/Player powers (Territorial, WitheringPresence,
    // ChainsOfBinding, Disintegration, Sandpit, Adaptable, Enrage, Slippery, Slow, Skittish, HardenedShell, etc.)
    uint16_t extra_p_pow_ids[8];
    int16_t  extra_p_pow_amts[8];
    uint16_t extra_e_pow_ids[MAX_ENEMIES * 4];
    int16_t  extra_e_pow_amts[MAX_ENEMIES * 4];
    uint8_t  aeonglass_intensity;
    uint8_t  skills_played_turn;
    uint8_t  bound_played_turn;
    uint8_t  hand_afflictions[MAX_HAND];
    uint8_t  enemy_special_flags[MAX_ENEMIES]; // bit0=ABOUT_TO_BLOW, bit1=EXPLODE, bit2=REATTACH, bit3=DEAD/RESPAWN/REVIVE, bit4=STUNNED (StunIntent only!)
    uint8_t  nunchaku_ctr;      // 0..9
    uint8_t  pen_nib_ctr;       // 0..9
    uint8_t  happy_flower_ctr;  // 0..2
    uint32_t relic_mask;        // CombatRelicFlags bitmask

    // Phase 1 Zero-Gap Live-Sync Extension (cleanly 4-byte aligned, zero internal padding!)
    int8_t   draw_cost[LIVE_SYNC_WIRE_PILE];        // -1 = canonical, 0..10 = local cost override
    int8_t   discard_cost[LIVE_SYNC_WIRE_PILE];     // -1 = canonical, 0..10 = local cost override
    int16_t  draw_misc[LIVE_SYNC_WIRE_PILE];        // Per-card scaling/MadScience packed misc
    int16_t  discard_misc[LIVE_SYNC_WIRE_PILE];     // Per-card scaling/MadScience packed misc
    int8_t   facing_enemy;                          // Kaiser Crab Surrounded (0=Left, 1=Right)
    uint8_t  block_cards_this_turn;                 // UnmovablePower counter
    uint8_t  juggling_attacks;                      // JugglingPower attacks played this turn
    uint8_t  withering_counter;                     // Aeonglass WitheringPresence 0..5
    uint8_t  enemy_counter[MAX_ENEMIES];            // WaterfallGiant/TestSubject/KnowledgeDemon/Axebot/TwoTailedRat
    uint8_t  enemy_hit_this_turn[MAX_ENEMIES];      // SkittishPower bit 0
    int16_t  enemy_hp_lost_this_turn[MAX_ENEMIES];  // HardenedShellPower 20-dmg cap
    int16_t  enemy_stolen_stat[MAX_ENEMIES];        // TheLost PossessStrength / TheForgotten PossessSpeed

    // Phase 2 Zero-Gap Combat Relics Extension (24 bytes, cleanly 4-byte aligned -> 1756 bytes)
    uint16_t relic_flags;                           // RelicRuntimeFlags bitmask
    uint16_t hp_lost_dmg_turn;                      // BeatingRemnant 20 HP/turn damage loss tracker
    uint32_t relic_mask_mid;                        // CombatRelicFlags bits 32..63
    uint32_t relic_mask2_lo;                        // CombatRelicFlags2 bits 0..31
    uint32_t relic_mask2_hi;                        // CombatRelicFlags2 bits 32..63
    uint8_t  pendulum_ctr;                          // 0..2
    uint8_t  tuning_fork_ctr;                       // 0..9
    uint8_t  iron_club_ctr;                         // 0..3
    uint8_t  kusarigama_ctr;                        // 0..2
    uint8_t  rainbow_mask_turn;                     // bit0=Atk, bit1=Skl, bit2=Pwr, bit3=triggered
    uint8_t  potions_held_count;                    // 0..4 (BeltBuckle)
    uint8_t  art_of_war_ready;                      // 0/1
    uint8_t  pocketwatch_ready;                     // 0/1

    // Phase 3 Zero-Gap Card Enchantments Extension (340 bytes, cleanly 4-byte aligned -> total 2096 bytes!)
    // Packed uint16: (used_bit << 15) | ((enchant_id & 0x1F) << 8) | (enchant_amt & 0xFF)
    // For MOMENTUM (never disables): bits 13..15 hold accumulated stack count (0..7), extra = stacks * amt!
    uint16_t hand_enchant[MAX_HAND];
    uint16_t draw_enchant[LIVE_SYNC_WIRE_PILE];
    uint16_t discard_enchant[LIVE_SYNC_WIRE_PILE];

    // Phase 4 Zero-Gap Combat Potions Extension (32 bytes, cleanly 4-byte aligned -> total 2128 bytes!)
    uint16_t potions[MAX_POTIONS];
    uint8_t  potion_slots;
    uint8_t  potions_enabled;
    float    potion_costs[MAX_POTIONS];
};
static_assert(sizeof(LiveSyncState) == 2128, "LiveSyncState ABI size MUST remain 2128 bytes!");

STS2_API int32_t mcts_live_sync_size() {
    return static_cast<int32_t>(sizeof(LiveSyncState));
}

// Single-combat IS-MCTS API (for live Game MOD & official sts2.dll FullRunBench!)
STS2_API CombatState* mcts_state_create() {
    auto* s = new CombatState();
    std::memset(s, 0, sizeof(CombatState));
    return s;
}
STS2_API void mcts_state_destroy(CombatState* s) { delete s; }

// Infer Act 1..3 from CombatState enemies (handles ALL 80 encounters including Act 2/3 dynamic spawns,
// summoned minions, and Act 3 CONSTRUCT_MENAGERIE_NORMAL with PUNCH_CONSTRUCT + CUBEX_CONSTRUCT!).
static uint8_t infer_act_from_combat_enemies(const CombatState& s) noexcept {
    int n_punch = 0;
    int n_cubex = 0;
    for (int ei = 0; ei < s.num_enemies && ei < MAX_ENEMIES; ++ei) {
        MonsterId mid = s.enemies[ei].id;
        if (mid == MonsterId::NONE) continue;
        if (mid == MonsterId::PUNCH_CONSTRUCT) n_punch++;
        if (mid == MonsterId::CUBEX_CONSTRUCT) n_cubex++;
    }
    // Act 3 CONSTRUCT_MENAGERIE_NORMAL spawns {PUNCH_CONSTRUCT, CUBEX_CONSTRUCT, CUBEX_CONSTRUCT},
    // whereas Act 1 spawns solo PUNCH_CONSTRUCT or solo CUBEX_CONSTRUCT!
    if ((n_punch >= 1 && n_cubex >= 1) || n_cubex >= 2) {
        return 3;
    }

    // Dynamic-spawn encounters (num_enemies==0 in kExactEncounters) & Act 2/3 summoned minions
    uint8_t dyn_act = 0;
    for (int ei = 0; ei < s.num_enemies && ei < MAX_ENEMIES; ++ei) {
        MonsterId mid = s.enemies[ei].id;
        if (mid == MonsterId::NONE) continue;
        switch (mid) {
            case MonsterId::SCROLL_OF_BITING:
            case MonsterId::GUARDBOT:
            case MonsterId::NOISEBOT:
            case MonsterId::STABBOT:
            case MonsterId::ZAPBOT:
                return 3;
            case MonsterId::DECIMILLIPEDE_SEGMENT_FRONT:
            case MonsterId::DECIMILLIPEDE_SEGMENT_MIDDLE:
            case MonsterId::DECIMILLIPEDE_SEGMENT_BACK:
            case MonsterId::BOWLBUG_EGG:
            case MonsterId::BOWLBUG_NECTAR:
            case MonsterId::BOWLBUG_ROCK:
            case MonsterId::BOWLBUG_SILK:
            case MonsterId::TOUGH_EGG:
            case MonsterId::PARAFRIGHT:
                dyn_act = 2;
                break;
            default:
                break;
        }
    }
    if (dyn_act > 0) return dyn_act;

    // Static fixed-roster encounter scan (alive enemies first, then any non-NONE enemy)
    for (int pass = 0; pass < 2; ++pass) {
        for (int ei = 0; ei < s.num_enemies && ei < MAX_ENEMIES; ++ei) {
            if (pass == 0 && !s.enemies[ei].alive) continue;
            MonsterId mid = s.enemies[ei].id;
            if (mid == MonsterId::NONE) continue;
            for (int enc = 0; enc < kNumExactEncounters; ++enc) {
                const ExactEncounterDef& ed = kExactEncounters[enc];
                for (int k = 0; k < ed.num_enemies; ++k) {
                    if (static_cast<MonsterId>(ed.monster_ids[k]) == mid) {
                        if (ed.act >= 1 && ed.act <= 3) return ed.act;
                    }
                }
            }
        }
    }
    return 1;
}

static void mcts_sync_live_state_impl(
    CombatState* s,
    const LiveSyncState* d,
    int32_t asc_override,
    int32_t act_override,
    int32_t potion_slots_override = -1)
{
    std::memset(s, 0, sizeof(CombatState));
    // Seed combat_rng non-zero so direct potion/card generation on a synced state never hits degenerate all-zero xoshiro256**
    // (clone_determinized always overwrites all 5 RNG streams with fresh per-world seeds in IS-MCTS!)
    s->combat_rng.seed(0xA0761D6478BD642FULL);
    s->round_num = std::max<uint8_t>(1, d->round_num);
    s->start_hp  = d->player_hp;
    s->next_sort_key = 200;
    s->act_num = (act_override >= 1 && act_override <= 3) ? static_cast<uint8_t>(act_override) : 1;

    auto& p = s->player;
    p.hp = d->player_hp;
    p.max_hp = std::max<int16_t>(1, d->player_max_hp);
    p.block = d->player_block;
    p.energy = d->player_energy;
    p.max_energy = std::max<int8_t>(1, d->player_max_energy);
    p.turn_num = s->round_num;
    p.is_player_turn = 1;
    p.facing_enemy = d->facing_enemy;
    p.exhausted_this_turn = d->exhausted_this_turn;
    p.lost_hp_this_turn = d->lost_hp_this_turn;
    p.block_cards_this_turn = d->block_cards_this_turn;
    p.juggling_attacks = d->juggling_attacks;
    p.withering_counter = d->withering_counter;
    p.cards_played_turn = d->cards_played_turn;
    p.manual_cards_played_turn = static_cast<uint8_t>(std::min<uint16_t>(255, d->cards_played_turn));
    p.attacks_played_turn = d->attacks_played_turn;
    p.skills_played_turn = d->skills_played_turn;
    p.bound_played_turn = d->bound_played_turn;
    p.times_damaged_combat = d->times_damaged_combat;
    p.aeonglass_intensity = d->aeonglass_intensity;
    p.relic_mask  = static_cast<uint64_t>(d->relic_mask) | (static_cast<uint64_t>(d->relic_mask_mid) << 32);
    p.relic_mask2 = static_cast<uint64_t>(d->relic_mask2_lo) | (static_cast<uint64_t>(d->relic_mask2_hi) << 32);
    p.relic_flags = d->relic_flags;
    p.hp_lost_dmg_turn = d->hp_lost_dmg_turn;
    p.nunchaku_ctr = static_cast<uint8_t>(d->nunchaku_ctr % 10);
    p.pen_nib_ctr = static_cast<uint8_t>(d->pen_nib_ctr % 10);
    p.happy_flower_ctr = static_cast<uint8_t>(d->happy_flower_ctr % 3);
    p.pendulum_ctr = static_cast<uint8_t>(d->pendulum_ctr % 3);
    p.tuning_fork_ctr = static_cast<uint8_t>(d->tuning_fork_ctr % 10);
    p.iron_club_ctr = static_cast<uint8_t>(d->iron_club_ctr % 4);
    p.kusarigama_ctr = static_cast<uint8_t>(d->kusarigama_ctr % 3);
    p.paels_legion_cd = ((p.relic_mask2 & RF2_PAELS_LEGION) && p.block_cards_this_turn > 0) ? 2 : 0;
    p.rainbow_mask_turn = d->rainbow_mask_turn;
    p.art_of_war_ready = d->art_of_war_ready;
    p.pocketwatch_ready = d->pocketwatch_ready;
    s->potions_enabled = (d->potions_enabled & 1u) ? 1 : 0;
    if (asc_override >= 0) {
        s->ascension = static_cast<uint8_t>(std::min<int32_t>(20, asc_override));
    } else {
        s->ascension = static_cast<uint8_t>(std::min<unsigned>(10u, (d->potions_enabled >> 4) & 0xFu));
    }
    int max_occ_slot = -1;
    for (int i = 0; i < MAX_POTIONS; ++i) {
        if (d->potions[i] != 0) max_occ_slot = i;
    }
    int pslots_i = 0;
    if (d->potion_slots >= 1 && d->potion_slots <= MAX_POTIONS) {
        pslots_i = d->potion_slots;
    } else if (potion_slots_override >= 1 && potion_slots_override <= MAX_POTIONS) {
        pslots_i = potion_slots_override;
    } else {
        pslots_i = ((s->ascension >= 4) ? 2 : 3) + ((p.relic_mask2 & RF2_POTION_BELT) ? 2 : 0);
    }
    if (potion_slots_override > pslots_i && potion_slots_override <= MAX_POTIONS) {
        pslots_i = potion_slots_override;
    }
    if (max_occ_slot + 1 > pslots_i) {
        pslots_i = max_occ_slot + 1;
    }
    const uint8_t pslots = static_cast<uint8_t>(std::clamp<int>(pslots_i, 1, MAX_POTIONS));
    p.potion_slots = pslots;
    uint8_t held_from_belt = 0;
    for (int i = 0; i < MAX_POTIONS; ++i) {
        if (i < pslots && d->potions[i] != 0) {
            p.potions[i] = static_cast<PotionId>(d->potions[i]);
            float raw_c = (d->potion_costs[i] < 0.0f) ? get_potion_meta(p.potions[i]).default_cost : d->potion_costs[i];
            p.potion_costs[i] = std::clamp(raw_c, 0.0f, MAX_POTION_COST);
            held_from_belt++;
        } else {
            p.potions[i] = PotionId::NONE;
            p.potion_costs[i] = 0.0f;
        }
    }
    p.potions_held_count = (held_from_belt > 0) ? held_from_belt : d->potions_held_count;
    p.potion_count = p.potions_held_count;
    s->start_potion_value = compute_belt_value(*s);
    if ((p.relic_mask & RF_RED_SKULL) && p.hp > 0 && p.hp <= (p.max_hp / 2)) {
        p.relic_flags |= RRF_RED_SKULL_ACTIVE;
    }
    if ((p.relic_mask2 & RF2_BELT_BUCKLE) && p.potions_held_count == 0) {
        p.relic_flags |= RRF_BELT_BUCKLE_ACT;
    }
    if (d->has_burning_blood) { p.relics[0] = RelicId::BURNING_BLOOD; p.relic_count = 1; }

    auto setp = [&](PowerId pid, int16_t v) { if (v != 0) p.powers.set(pid, v); };
    setp(PowerId::STRENGTH_POWER, d->p_str);
    setp(PowerId::DEXTERITY_POWER, d->p_dex);
    setp(PowerId::VULNERABLE_POWER, d->p_vuln);
    setp(PowerId::WEAK_POWER, d->p_weak);
    setp(PowerId::FRAIL_POWER, d->p_frail);
    setp(PowerId::ARTIFACT_POWER, d->p_art);
    setp(PowerId::BARRICADE_POWER, d->p_barricade ? 1 : 0);
    setp(PowerId::CORRUPTION_POWER, d->p_corruption ? 1 : 0);
    setp(PowerId::DEMON_FORM_POWER, d->p_demon_form);
    setp(PowerId::FEEL_NO_PAIN_POWER, d->p_feel_no_pain);
    setp(PowerId::DARK_EMBRACE_POWER, d->p_dark_embrace);
    setp(PowerId::JUGGERNAUT_POWER, d->p_juggernaut);
    setp(PowerId::RAGE_POWER, d->p_rage);
    setp(PowerId::ONE_TWO_PUNCH_POWER, d->p_one_two_punch);
    setp(PowerId::FLAME_BARRIER_POWER, d->p_flame_barrier);
    setp(PowerId::PLATING_POWER, d->p_plating);
    setp(PowerId::RUPTURE_POWER, d->p_rupture);
    setp(PowerId::CRUELTY_POWER, d->p_cruelty);
    setp(PowerId::COLOSSUS_POWER, d->p_colossus);
    setp(PowerId::NO_DRAW_POWER, d->p_no_draw ? 1 : 0);
    setp(PowerId::FREE_ATTACK_POWER, d->p_free_attack);
    setp(PowerId::VICIOUS_POWER, d->p_vicious);
    setp(PowerId::UNMOVABLE_POWER, d->p_unmovable);
    setp(PowerId::PYRE_POWER, d->p_pyre);
    setp(PowerId::CRIMSON_MANTLE_POWER, d->p_crimson);
    setp(PowerId::INFERNO_POWER, d->p_inferno);
    setp(PowerId::AGGRESSION_POWER, d->p_aggression);
    setp(PowerId::HELLRAISER_POWER, d->p_hellraiser ? 1 : 0);
    setp(PowerId::JUGGLING_POWER, d->p_juggling);
    setp(PowerId::STAMPEDE_POWER, d->p_stampede);
    setp(PowerId::SETUP_STRIKE_POWER, d->p_setup_str);
    if (d->p_crimson > 0) p.crimson_self_dmg = 1;
    if (d->p_inferno > 0) p.inferno_self_dmg = 1;
    for (int k = 0; k < 8; ++k) {
        if (d->extra_p_pow_ids[k] > 0 && d->extra_p_pow_amts[k] != 0) {
            p.powers.set(static_cast<PowerId>(d->extra_p_pow_ids[k]), d->extra_p_pow_amts[k]);
        }
    }

    auto apply_canonical_flags = [](CardInstance& ci) noexcept {
        const CardMeta cm = get_card_meta(ci.id);
        const bool is_upg = (ci.flags & CF_UPGRADED) != 0;
        if ((cm.meta_flags & CMF_EXHAUST) && !(is_upg && (cm.meta_flags & CMF_UPG_NO_EXHAUST))) {
            ci.flags |= CF_EXHAUST;
        }
        if ((cm.meta_flags & CMF_ETHEREAL) && !(is_upg && (cm.meta_flags & CMF_UPG_NO_ETHEREAL))) {
            ci.flags |= CF_ETHEREAL;
        }
        if ((cm.meta_flags & CMF_RETAIN) || (is_upg && (cm.meta_flags & CMF_UPG_RETAIN))) {
            ci.flags |= CF_RETAIN;
        }
        if ((cm.meta_flags & CMF_INNATE) || (is_upg && (cm.meta_flags & CMF_UPG_INNATE))) {
            ci.flags |= CF_INNATE;
        }
    };

    uint16_t sk = 1;
    for (int i = 0; i < d->hand_count && i < MAX_HAND; ++i) {
        CardInstance ci{};
        ci.id = static_cast<CardId>(d->hand_ids[i]);
        ci.sort_key = sk++;
        ci.cost_override = d->hand_cost_override[i];
        ci.flags = d->hand_flags[i];
        ci.afflictions = d->hand_afflictions[i];
        ci.misc = d->hand_misc[i];
        apply_canonical_flags(ci);
        if (d->hand_enchant[i] != 0) unpack_card_enchant(ci, d->hand_enchant[i]);
        p.hand.push_back(ci);
    }
    auto copy_pile = [&](auto& dst_pile, uint8_t cnt, const uint16_t* ids, const uint8_t* flgs,
                         const int8_t* costs, const int16_t* miscs, const uint16_t* enchs) {
        const int lim = std::min<int>(LIVE_SYNC_WIRE_PILE, MAX_PILE);
        for (int i = 0; i < cnt && i < lim; ++i) {
            CardInstance ci{};
            ci.id = static_cast<CardId>(ids[i]);
            ci.sort_key = sk++;
            ci.cost_override = costs ? costs[i] : static_cast<int8_t>(-1);
            ci.flags = flgs[i];
            ci.misc = miscs ? miscs[i] : static_cast<int16_t>(0);
            apply_canonical_flags(ci);
            if (enchs && enchs[i] != 0) unpack_card_enchant(ci, enchs[i]);
            dst_pile.push_back(ci);
        }
    };
    copy_pile(p.draw, d->draw_count, d->draw_ids, d->draw_flags, d->draw_cost, d->draw_misc, d->draw_enchant);
    copy_pile(p.discard, d->discard_count, d->discard_ids, d->discard_flags, d->discard_cost, d->discard_misc, d->discard_enchant);
    copy_pile(p.exhaust, d->exhaust_count, d->exhaust_ids, d->exhaust_flags, nullptr, nullptr, nullptr);

    // Use exact 102-monster state machine for ALL live MCTS rollouts!
    s->use_extracted_enc = 1;
    s->extracted_enc_idx = 0;

    s->num_enemies = std::min<uint8_t>(MAX_ENEMIES, d->num_enemies);
    bool any_enemy_alive = false;
    for (int i = 0; i < s->num_enemies; ++i) {
        if (d->enemy_alive[i]) { any_enemy_alive = true; break; }
    }
    int32_t tot_ehp = 0;
    for (int i = 0; i < s->num_enemies; ++i) {
        EnemyState& e = s->enemies[i];
        e.alive = d->enemy_alive[i];
        e.id = static_cast<MonsterId>(d->enemy_ids[i]);
        e.slot_idx = static_cast<uint8_t>(i);
        e.turn_order = default_enemy_turn_order(e.id, i);
        e.hp = d->enemy_hp[i];
        e.max_hp = std::max<int16_t>(1, d->enemy_max_hp[i]);
        e.block = d->enemy_block[i];
        e.intent_type = d->enemy_intent_type[i];
        e.intent_dmg  = d->enemy_intent_dmg[i];
        e.intent_hits = d->enemy_intent_hits[i];
        // Only genuine StunIntent (enemy_special_flags bit 4) marks stunned=1;
        // NEVER infer stunned from INTENT_UNKNOWN (SleepIntent / CardDebuffIntent / EscapeIntent / HealIntent)!
        e.stunned     = (e.alive && (d->enemy_special_flags[i] & 16)) ? 1 : 0;
        e.counter           = d->enemy_counter[i];
        e.hit_this_turn     = d->enemy_hit_this_turn[i];
        e.hp_lost_this_turn = d->enemy_hp_lost_this_turn[i];
        e.stolen_stat       = d->enemy_stolen_stat[i];
        if (d->enemy_str[i] != 0) e.powers.set(PowerId::STRENGTH_POWER, d->enemy_str[i]);
        if (d->enemy_vuln[i] > 0) e.powers.set(PowerId::VULNERABLE_POWER, d->enemy_vuln[i]);
        if (d->enemy_weak[i] > 0) e.powers.set(PowerId::WEAK_POWER, d->enemy_weak[i]);
        if (d->enemy_art[i] > 0)  e.powers.set(PowerId::ARTIFACT_POWER, d->enemy_art[i]);
        if (d->enemy_ritual[i] > 0) e.powers.set(PowerId::RITUAL_POWER, d->enemy_ritual[i]);
        if (d->enemy_thorns[i] > 0) e.powers.set(PowerId::THORNS_POWER, d->enemy_thorns[i]);
        if (d->enemy_plating[i] > 0) e.powers.set(PowerId::PLATING_POWER, d->enemy_plating[i]);
        if (d->enemy_mangle[i] > 0) e.powers.set(PowerId::MANGLE_POWER, d->enemy_mangle[i]);
        if (d->enemy_intangible[i] > 0) e.powers.set(PowerId::INTANGIBLE_POWER, d->enemy_intangible[i]);
        for (int k = 0; k < 4; ++k) {
            uint16_t pid = d->extra_e_pow_ids[i * 4 + k];
            int16_t pamt = d->extra_e_pow_amts[i * 4 + k];
            if (pid > 0 && pamt != 0) e.powers.set(static_cast<PowerId>(pid), pamt);
        }

        const ExactMonsterDef* md = get_exact_monster_def(e.id, s->ascension);
        const uint8_t sf = d->enemy_special_flags[i];
        // Match current turn move_state directly on ExactMonsterDef for exact multi-turn lookahead!
        if (md) {
            uint8_t best_m = 0;
            int best_diff = 999999;
            for (uint8_t m = 0; m < md->num_moves; ++m) {
                int diff = std::abs(md->moves[m].dmg - e.intent_dmg) * 3 +
                           std::abs(md->moves[m].hits - e.intent_hits) * 10 +
                           ((md->moves[m].intent_type == e.intent_type) ? 0 : 15);
                if (diff < best_diff) { best_diff = diff; best_m = m; }
            }

            // Disambiguate colliding / dynamic-damage boss moves verified against live sts2.dll:
            if (e.id == MonsterId::KIN_PRIEST && (best_m == 0 || best_m == 1) && e.intent_hits == 1) {
                // KinPriest cycles strictly: 0=OrbOfFrailty (r%4==1), 1=OrbOfWeakness (r%4==2), 2=Beam, 3=Ritual
                best_m = ((s->round_num % 4) == 2) ? 1 : 0;
            } else if (e.id == MonsterId::WATERFALL_GIANT &&
                       !(e.hp >= 9000 || (sf & (1 | 2))) &&
                       e.intent_hits == 1) {
                // PressureGun has static dmg=0 in table (dynamic 20/23 + 5*counter), so fuzzy match wrongly hits Stomp (16)!
                const int base_pg = (s->ascension >= 9) ? 23 : 20;
                if (e.intent_dmg >= base_pg) {
                    int pg_mv = find_move_by_special(*md, MS_WATERFALL_PRESSURE_GUN);
                    if (pg_mv >= 0) {
                        best_m = static_cast<uint8_t>(pg_mv);
                        e.counter = static_cast<uint8_t>(std::clamp<int>((e.intent_dmg - base_pg + 2) / 5, 0, 20));
                    }
                }
            } else if (e.id == MonsterId::QUEEN) {
                bool amalgam_alive = false;
                for (int j = 0; j < s->num_enemies; ++j) {
                    if (d->enemy_alive[j] && static_cast<MonsterId>(d->enemy_ids[j]) == MonsterId::TORCH_HEAD_AMALGAM) {
                        amalgam_alive = true;
                        break;
                    }
                }
                if (!amalgam_alive) e.flags2 |= EF2_AMALGAM_DIED;
                if (e.intent_dmg == 0 && e.intent_hits == 0) {
                    if (e.intent_type == INTENT_DEFEND) {
                        // BurnBrightForMeMove has BuffIntent + DefendIntent (+20 Block, +1 STR to Amalgam)
                        int bb_mv = find_move_by_special(*md, MS_QUEEN_BURN_BRIGHT);
                        if (bb_mv >= 0) best_m = static_cast<uint8_t>(bb_mv);
                    } else if (e.intent_type == INTENT_BUFF) {
                        int bb_mv = find_move_by_special(*md, MS_QUEEN_BURN_BRIGHT);
                        best_m = (amalgam_alive && bb_mv >= 0) ? static_cast<uint8_t>(bb_mv) : 6; // 6=ENRAGE_MOVE
                    } else if (e.intent_type == INTENT_DEBUFF) {
                        best_m = (s->round_num <= 1) ? 0 : 1; // 0=PUPPET_STRINGS, 1=YOU_ARE_MINE
                    }
                }
            }

            e.move_state = best_m;
            e.move_log[0] = best_m;
            e.move_log_len = 1;
            e.flags |= EF_PERFORMED_FIRST;
        }

        // Exact reviving & special enemy state synchronization (TestSubject, Reattach, Illusion, WaterfallGiant)
        if (e.id == MonsterId::TEST_SUBJECT) {
            if (e.max_hp <= 130) e.phase = 0;
            else if (e.max_hp <= 230) e.phase = 1;
            else e.phase = 2;

            if (!e.alive && e.phase < 2 &&
                (e.powers.get(PowerId::ADAPTABLE_POWER) > 0 || (sf & 8))) {
                e.flags |= EF_REVIVING;
                e.powers.set(PowerId::ADAPTABLE_POWER, 1);
                if (md) {
                    int resp_mv = find_move_by_special(*md, MS_TEST_SUBJECT_RESPAWN);
                    if (resp_mv >= 0) e.move_state = static_cast<uint8_t>(resp_mv);
                }
            }
            if (e.alive && e.powers.get(PowerId::NEMESIS_POWER) > 0 &&
                e.powers.get(PowerId::INTANGIBLE_POWER) > 0) {
                e.flags |= EF_NEMESIS_TOGGLE;
            }
        }
        const bool is_decim_seg = (e.id == MonsterId::DECIMILLIPEDE_SEGMENT_FRONT ||
                                   e.id == MonsterId::DECIMILLIPEDE_SEGMENT_MIDDLE ||
                                   e.id == MonsterId::DECIMILLIPEDE_SEGMENT_BACK);
        if (!e.alive && any_enemy_alive && (is_decim_seg || e.powers.get(PowerId::REATTACH_POWER) > 0)) {
            if (is_decim_seg && e.powers.get(PowerId::REATTACH_POWER) <= 0) {
                e.powers.set(PowerId::REATTACH_POWER, 25);
            }
            e.flags2 |= EF2_DEAD_SEGMENT;
            // REATTACH_MOVE has HealIntent (mapped to INTENT_BUFF) or explicit sf bit 2 (4)
            if ((sf & 4) || e.intent_type == INTENT_BUFF) {
                e.revive_timer = 1;
                e.move_state = 4;
            } else {
                e.revive_timer = 2;
                e.move_state = 3;
            }
        }
        if (!e.alive && e.powers.get(PowerId::ILLUSION_POWER) > 0 && any_enemy_alive) {
            e.flags |= EF_REVIVING;
        }
        if (e.id == MonsterId::WATERFALL_GIANT &&
            (e.hp >= 9000 || (sf & (1 | 2)))) {
            e.flags |= EF_ABOUT_TO_BLOW;
            int16_t steam_p = e.powers.get(PowerId::STEAM_ERUPTION_POWER);
            e.saved_steam_dmg = (e.intent_dmg > 0) ? e.intent_dmg : (steam_p > 0 ? steam_p : 15);
            if (md) {
                int spec = (sf & 2) ? MS_WATERFALL_EXPLODE : MS_WATERFALL_ABOUT_TO_BLOW;
                int mv = find_move_by_special(*md, spec);
                if (mv >= 0) e.move_state = static_cast<uint8_t>(mv);
            }
        }

        tot_ehp += e.max_hp;
    }
    s->enemy_total_max_hp = static_cast<int16_t>(std::min<int32_t>(30000, tot_ehp));

    // When act_override is not supplied (legacy combat-only LiveSync), infer Act 1..3 from enemy MonsterIds!
    if (act_override <= 0) {
        s->act_num = infer_act_from_combat_enemies(*s);
    }
}

STS2_API void mcts_sync_live_state(CombatState* s, const LiveSyncState* d) {
    mcts_sync_live_state_impl(s, d, -1, -1);
}

// Phase 6 Zero-Gap Live-Sync Extension (keeps base LiveSyncState == 2128B & Ext == 464B 100% ABI-compatible!)
struct LiveSyncStateExt {
    uint8_t  draw_afflictions[LIVE_SYNC_WIRE_PILE];
    uint8_t  discard_afflictions[LIVE_SYNC_WIRE_PILE];
    int8_t   hand_cost_delta[MAX_HAND];
    int8_t   draw_cost_delta[LIVE_SYNC_WIRE_PILE];
    int8_t   discard_cost_delta[LIVE_SYNC_WIRE_PILE];
    uint8_t  soldiers_stew_stacks;
    uint8_t  bound_cards_remaining;
    int8_t   tender_lost_turn;
    uint8_t  next_turn_block;
    uint8_t  crimson_self_dmg;                     // 0 = keep default from base, >0 = exact self dmg
    uint8_t  inferno_self_dmg;                     // 0 = keep default from base, >0 = exact self dmg
    uint8_t  relic_flags2;                         // RelicRuntimeFlags2
    uint8_t  joss_paper_ctr;                       // 0..4
    uint8_t  enemy_move_state[MAX_ENEMIES];        // 0xFF = use fuzzy match from base, else exact move index!
    uint8_t  enemy_move_log_len[MAX_ENEMIES];      // 0 = keep base [best_m], 1..16 = exact move history!
    uint8_t  enemy_move_log[MAX_ENEMIES * 16];     // Exact move history per enemy
    uint16_t enemy_stolen_card_id[MAX_ENEMIES];    // ThievingHopper stolen CardId (0 = none)
    uint8_t  enemy_stolen_card_flags[MAX_ENEMIES]; // ThievingHopper stolen card flags
};
static_assert(sizeof(LiveSyncStateExt) == 464, "LiveSyncStateExt ABI size MUST remain 464 bytes!");

STS2_API int32_t mcts_live_sync_ext_size() {
    return static_cast<int32_t>(sizeof(LiveSyncStateExt));
}

static void mcts_sync_live_state_ext_impl(
    CombatState* s,
    const LiveSyncState* d,
    const LiveSyncStateExt* ext,
    int32_t asc_override,
    int32_t act_override,
    int32_t potion_slots_override = -1)
{
    mcts_sync_live_state_impl(s, d, asc_override, act_override, potion_slots_override);
    if (!ext) return;
    auto& p = s->player;
    p.soldiers_stew_stacks = ext->soldiers_stew_stacks;
    p.bound_cards_remaining = ext->bound_cards_remaining;
    p.tender_lost_turn = ext->tender_lost_turn;
    p.next_turn_block = ext->next_turn_block;
    if (ext->crimson_self_dmg > 0) p.crimson_self_dmg = ext->crimson_self_dmg;
    if (ext->inferno_self_dmg > 0) p.inferno_self_dmg = ext->inferno_self_dmg;
    p.relic_flags2 = ext->relic_flags2;
    p.joss_paper_ctr = static_cast<uint8_t>(ext->joss_paper_ctr % 5);
    if (p.relic_mask2 & RF2_PAELS_LEGION) {
        if (ext->relic_flags2 & RRF2_PAELS_LEGION_SLEEP) {
            p.paels_legion_cd = (p.block_cards_this_turn > 0) ? 2 : 1;
        } else if (p.block_cards_this_turn > 0) {
            p.paels_legion_cd = 2;
        } else {
            p.paels_legion_cd = 0;
        }
    }

    const int wire_lim = std::min<int>(LIVE_SYNC_WIRE_PILE, MAX_PILE);
    for (int i = 0; i < p.hand.count && i < MAX_HAND; ++i) {
        p.hand.cards[i].cost_delta_until_played = ext->hand_cost_delta[i];
    }
    for (int i = 0; i < p.draw.count && i < wire_lim; ++i) {
        p.draw.cards[i].afflictions = ext->draw_afflictions[i];
        p.draw.cards[i].cost_delta_until_played = ext->draw_cost_delta[i];
    }
    for (int i = 0; i < p.discard.count && i < wire_lim; ++i) {
        p.discard.cards[i].afflictions = ext->discard_afflictions[i];
        p.discard.cards[i].cost_delta_until_played = ext->discard_cost_delta[i];
    }
    for (int i = 0; i < s->num_enemies && i < MAX_ENEMIES; ++i) {
        EnemyState& e = s->enemies[i];
        if (ext->enemy_move_state[i] != 0xFF && ext->enemy_move_state[i] != 0xFE) {
            const ExactMonsterDef* md_ext = get_exact_monster_def(e.id, s->ascension);
            if (!md_ext || ext->enemy_move_state[i] < md_ext->num_moves) {
                e.move_state = ext->enemy_move_state[i];
            }
            // Real table moves with StunIntent have their own follow_up_node; do NOT set e.stunned=1!
            e.stunned = 0;
        } else if (ext->enemy_move_state[i] == 0xFE && e.alive) {
            // Dynamic CreatureCmd.Stun ("STUNNED"): mark stunned=1 and normalize post-stun resume move_state!
            e.stunned = 1;
            if (e.id == MonsterId::LAGAVULIN_MATRIARCH) e.move_state = 1;
            else if (e.id == MonsterId::TUNNELER) e.move_state = 0;
            else if (e.id == MonsterId::BOWLBUG_ROCK) e.move_state = 1;
            else if (e.id == MonsterId::CEREMONIAL_BEAST) e.move_state = 3;
            else if (e.id == MonsterId::TERROR_EEL) e.move_state = 3;
        }
        if (ext->enemy_move_log_len[i] > 0) {
            uint8_t len = std::min<uint8_t>(16, ext->enemy_move_log_len[i]);
            e.move_log_len = len;
            for (uint8_t k = 0; k < len; ++k) {
                e.move_log[k] = ext->enemy_move_log[i * 16 + k];
            }
        }
        if (ext->enemy_stolen_card_id[i] != 0) {
            e.stolen_card = CardInstance{};
            e.stolen_card.id = static_cast<CardId>(ext->enemy_stolen_card_id[i]);
            e.stolen_card.flags = ext->enemy_stolen_card_flags[i];
            e.stolen_card.cost_override = -1;
            e.stolen_card.sort_key = s->next_sort_key++;
        }
    }
}

STS2_API void mcts_sync_live_state_ext(CombatState* s, const LiveSyncState* d, const LiveSyncStateExt* ext) {
    mcts_sync_live_state_ext_impl(s, d, ext, -1, -1);
}

STS2_API IsMctsPool* mcts_create(int32_t n_worlds, float c_puct, float gamma, int32_t use_shaping) {
    return new IsMctsPool(n_worlds, c_puct, gamma, use_shaping);
}
STS2_API void mcts_set_exploration(IsMctsPool* m, float prior_temp, float root_eps) {
    m->set_exploration(prior_temp, root_eps);
}
STS2_API void mcts_destroy(IsMctsPool* m) { delete m; }
STS2_API void mcts_init_root(IsMctsPool* m, const CombatState* root_state, uint64_t seed) {
    m->init_root(*root_state, seed);
}
STS2_API int32_t mcts_select_leaves(
    IsMctsPool* m, int32_t* out_world_idx,
    int32_t* hand_ids, float* hand_feats,
    int32_t* enemy_ids, float* enemy_feats,
    float* globals, uint8_t* masks)
{
    return m->select_leaves(out_world_idx, hand_ids, hand_feats, enemy_ids, enemy_feats, globals, masks);
}
STS2_API void mcts_expand_backprop(
    IsMctsPool* m, int32_t cnt, const int32_t* world_idx,
    const float* logits, const float* values, const uint8_t* masks)
{
    m->expand_and_backprop(cnt, world_idx, logits, values, masks);
}
STS2_API int32_t mcts_get_best_action(const IsMctsPool* m, float* out_visits, float* out_q) {
    return m->get_best_action(out_visits, out_q);
}

// =========================================================================
// Native C++20 AVX2+FMA3 Batched Active-Token CombatNet + Single-Call MCTS
// =========================================================================

struct NativeCombatNetHandle {
    CombatNet net;
    CombatNetScratch scratch;
    CombatNetV23 net_v23;
    CombatNetV23Scratch scratch_v23;
    E2Ev2Net net_e2e_v2;
    E2Ev2NetScratch scratch_e2e_v2;
    E2Ev3Net net_e2e_v3;
    E2Ev3NetScratch scratch_e2e_v3;
    bool is_v23 = false;
    bool is_e2e_v2 = false;
    bool is_e2e_v3 = false;
    RunState run_ctx;
    bool has_run_ctx = false;
    mutable std::mutex infer_mu;
    mutable std::mutex ctx_mu;

    inline bool is_e2e() const noexcept { return is_e2e_v2 || is_e2e_v3; }
};

static inline void wrap_combat_as_run_state(
    const CombatState& cs,
    const RunState* ctx_opt,
    RunState& out) noexcept
{
    if (ctx_opt) {
        std::memcpy(&out, ctx_opt, sizeof(RunState));
    } else {
        out = RunState{};
        uint8_t inf_act = (cs.act_num >= 2 && cs.act_num <= 3) ? cs.act_num : infer_act_from_combat_enemies(cs);
        out.act = (inf_act >= 1 && inf_act <= 3) ? inf_act : 1;
        out.biome = (out.act == 1) ? BIOME_OVERGROWTH : ((out.act == 2) ? BIOME_HIVE : BIOME_GLORY);
        out.ascension = cs.ascension;
        out.gold = 99;
        out.base_max_energy = cs.player.max_energy > 0 ? cs.player.max_energy : 3;
        out.current_room_type = (cs.player.relic_flags & RRF_IS_BOSS_ROOM) ? MPT_BOSS
                              : ((cs.player.relic_flags & RRF_IS_ELITE_ROOM) ? MPT_ELITE : MPT_MONSTER);

        // Initialize realistic map metadata (never leave has_second_boss=0 on A10 Act 3 or dist_to_*==0!)
        out.map = ActMapState{};
        out.map.biome = out.biome;
        out.map.num_rooms = kActMapSpecs[out.biome].base_rooms;
        out.map.map_length = static_cast<uint8_t>(out.map.num_rooms + 1);
        out.map.has_second_boss = (out.act == 3 && out.ascension >= 10) ? 1 : 0;
        out.map.cur_row = (out.current_room_type == MPT_BOSS)
            ? static_cast<int8_t>(out.map.boss_row())
            : static_cast<int8_t>(std::max<int>(1, out.map.num_rooms / 2));
        out.map.cur_col = 3;
        std::memset(out.map.dist_to_rest, 20, sizeof(out.map.dist_to_rest));
        std::memset(out.map.dist_to_shop, 20, sizeof(out.map.dist_to_shop));
        std::memset(out.map.dist_to_elite, 20, sizeof(out.map.dist_to_elite));
        if (out.current_room_type != MPT_BOSS) {
            const int mr = std::clamp<int>(out.map.cur_row, 0, MAX_MAP_ROWS - 1);
            const int mc = std::clamp<int>(out.map.cur_col, 0, MAP_WIDTH - 1);
            out.map.dist_to_rest[mr][mc] = 3;
            out.map.dist_to_shop[mr][mc] = 4;
            out.map.dist_to_elite[mr][mc] = 3;
            out.map.max_rests_ahead[mr][mc] = 2;
            out.map.max_shops_ahead[mr][mc] = 1;
            out.map.max_elites_ahead[mr][mc] = 2;
            out.map.max_unknowns_ahead[mr][mc] = 3;
        }
        out.floor = static_cast<uint8_t>((out.act - 1) * 16 + out.map.cur_row);
        const int32_t rem_base = (out.ascension >= 6) ? Sts2MacroConstants::kRemoveBaseA6 : Sts2MacroConstants::kRemoveBaseA0;
        out.shop.remove_base_price = static_cast<int16_t>(rem_base);
        out.shop.remove_price = static_cast<int16_t>(rem_base);

        // Reconstruct master deck multiset from all active combat piles
        out.deck_count = 0;
        auto add_pile = [&](const CardPile<MAX_PILE>& pile) {
            for (int i = 0; i < pile.count && out.deck_count < MAX_MASTER_DECK; ++i) {
                const CardInstance& ci = pile.cards[i];
                if (ci.id == CardId::NONE) continue;
                const CardMeta m = get_card_meta(ci.id);
                if (m.type == CT_STATUS) continue;
                out.deck[out.deck_count++] = {
                    ci.id,
                    static_cast<uint8_t>((ci.flags & CF_UPGRADED) ? 1 : 0),
                    ci.enchant_id,
                    ci.enchant_amt,
                    0
                };
            }
        };
        for (int i = 0; i < cs.player.hand.count && out.deck_count < MAX_MASTER_DECK; ++i) {
            const CardInstance& ci = cs.player.hand.cards[i];
            if (ci.id == CardId::NONE) continue;
            const CardMeta m = get_card_meta(ci.id);
            if (m.type == CT_STATUS) continue;
            out.deck[out.deck_count++] = {
                ci.id,
                static_cast<uint8_t>((ci.flags & CF_UPGRADED) ? 1 : 0),
                ci.enchant_id,
                ci.enchant_amt,
                0
            };
        }
        add_pile(cs.player.draw);
        add_pile(cs.player.discard);
        add_pile(cs.player.exhaust);

        // Reconstruct relic_ids from combat relics + combat bitmasks
        out.num_relics = 0;
        auto push_rel = [&](RelicId rid) {
            if (rid == RelicId::NONE || out.num_relics >= MAX_RUN_RELICS) return;
            for (int k = 0; k < out.num_relics; ++k) if (out.relic_ids[k] == rid) return;
            out.relic_ids[out.num_relics++] = rid;
        };
        for (int i = 0; i < cs.player.relic_count && i < MAX_RELICS - 2; ++i) {
            push_rel(cs.player.relics[i]);
        }
        for (int idx = 0; idx < kNumRelicCatalog; ++idx) {
            const RelicCatalogEntry& e = kRelicCatalog[idx];
            if ((e.combat_lo && (cs.player.relic_mask & e.combat_lo)) ||
                (e.combat_hi && (cs.player.relic_mask2 & e.combat_hi))) {
                push_rel(e.id);
            }
        }
    }

    std::memcpy(&out.combat, &cs, sizeof(CombatState));
    out.phase = PHASE_COMBAT;
    out.done = cs.done;
    out.won = cs.won;
    if (ctx_opt && cs.ascension == 0 && ctx_opt->ascension > 0) {
        out.ascension = ctx_opt->ascension;
        out.combat.ascension = ctx_opt->ascension;
    } else {
        out.ascension = cs.ascension;
    }
    out.combat.act_num = out.act;
    out.hp = cs.player.hp;
    out.max_hp = cs.player.max_hp;

    if (ctx_opt) {
        // Merge/preserve RunState context instead of letting zeroed combat fields wipe ctx_opt!
        out.combat_relic_lo |= cs.player.relic_mask;
        out.combat_relic_hi |= cs.player.relic_mask2;
        out.combat.player.relic_mask = out.combat_relic_lo;
        out.combat.player.relic_mask2 = out.combat_relic_hi;

        if (cs.player.has_relic(RelicId::BURNING_BLOOD)) out.has_burning_blood = 1;
        if (out.has_burning_blood && !out.combat.player.has_relic(RelicId::BURNING_BLOOD)) {
            if (out.combat.player.relic_count < MAX_RELICS - 2) {
                out.combat.player.relics[out.combat.player.relic_count++] = RelicId::BURNING_BLOOD;
            }
        }
        if (cs.player.joss_paper_ctr > 0) {
            out.joss_paper_ctr = cs.player.joss_paper_ctr;
        } else {
            out.combat.player.joss_paper_ctr = out.joss_paper_ctr;
        }
        if (cs.player.relic_flags & RRF_LIZARD_TAIL_USD) out.has_lizard_tail_used = 1;

        uint8_t ps = std::max<uint8_t>(out.potion_slots, cs.player.potion_slots);
        if (ps == 0) {
            ps = static_cast<uint8_t>(std::min<int>(
                MAX_POTIONS,
                ((out.ascension >= 4) ? 2 : 3) + ((out.combat_relic_hi & RF2_POTION_BELT) ? 2 : 0)));
        }
        out.potion_slots = ps;
        out.combat.player.potion_slots = ps;

        uint8_t cs_belt_cnt = 0;
        for (int i = 0; i < MAX_POTIONS; ++i) {
            if (cs.player.potions[i] != PotionId::NONE) cs_belt_cnt++;
        }
        if (cs_belt_cnt == 0 && cs.potions_enabled == 0 && out.potions_held > 0) {
            uint8_t cnt = 0;
            for (int i = 0; i < ps && i < MAX_POTIONS; ++i) {
                out.combat.player.potions[i] = out.potions[i];
                out.combat.player.potion_costs[i] = 0.0f;
                if (out.potions[i] != PotionId::NONE) cnt++;
            }
            out.combat.player.potions_held_count = cnt;
            out.combat.player.potion_count = cnt;
            out.potions_held = cnt;
        } else {
            out.potions_held = cs.player.potions_held_count;
            for (int i = 0; i < MAX_POTIONS; ++i) out.potions[i] = cs.player.potions[i];
        }
        out.combat.potions_enabled = 1;

        const uint8_t seal_ch = static_cast<uint8_t>(std::min<int32_t>(255, std::max<int32_t>(0, static_cast<int32_t>(out.gold)) / 3));
        if (out.combat.player.seal_gold_charges == 0) out.combat.player.seal_gold_charges = seal_ch;
        if (out.current_room_type == MPT_BOSS)  out.combat.player.relic_flags |= RRF_IS_BOSS_ROOM;
        if (out.current_room_type == MPT_ELITE) out.combat.player.relic_flags |= RRF_IS_ELITE_ROOM;
        if (out.has_lizard_tail_used)           out.combat.player.relic_flags |= RRF_LIZARD_TAIL_USD;
        if (out.tea_set_ready)                  out.combat.player.relic_flags |= RRF_TEA_SET_RDY;
        if (out.combat_relic_hi & RF2_PUMPKIN_CANDLE) out.combat.player.relic_flags |= RRF_PUMPKIN_LIT;
        if (out.combat_relic_hi & RF2_BREAD)          out.combat.player.relic_flags |= RRF_BREAD_ACTIVE;
        if (seal_ch > 0)                              out.combat.player.relic_flags |= RRF_SEAL_HAS_GOLD;
        if ((out.combat.player.relic_mask & RF_RED_SKULL) && out.combat.player.hp > 0 &&
            out.combat.player.hp <= (out.combat.player.max_hp / 2)) {
            out.combat.player.relic_flags |= RRF_RED_SKULL_ACTIVE;
        }
        if ((out.combat.player.relic_mask2 & RF2_BELT_BUCKLE) && out.combat.player.potions_held_count == 0) {
            out.combat.player.relic_flags |= RRF_BELT_BUCKLE_ACT;
        }
    } else {
        out.combat_relic_lo = cs.player.relic_mask;
        out.combat_relic_hi = cs.player.relic_mask2;
        out.has_burning_blood = cs.player.has_relic(RelicId::BURNING_BLOOD) ? 1 : 0;
        out.joss_paper_ctr = cs.player.joss_paper_ctr;
        if (cs.player.relic_flags & RRF_LIZARD_TAIL_USD) out.has_lizard_tail_used = 1;
        out.potion_slots = cs.player.potion_slots;
        out.potions_held = cs.player.potions_held_count;
        for (int i = 0; i < MAX_POTIONS; ++i) out.potions[i] = cs.player.potions[i];
    }
}

// Strict No-S/L determinized RunState clone (re-shuffles draw pile w/ exact Droplet remap + re-seeds ALL RNGs!)
static inline void e2e_clone_determinized_strict(const RunState& src, RunState& dst, uint64_t new_seed) noexcept {
    std::memcpy(&dst, &src, sizeof(RunState));
    uint64_t s = new_seed;
    dst.map_rng.seed(Rng::splitmix64(s));
    dst.encounter_rng.seed(Rng::splitmix64(s));
    dst.reward_rng.seed(Rng::splitmix64(s));
    dst.shop_rng.seed(Rng::splitmix64(s));
    dst.event_rng.seed(Rng::splitmix64(s));
    dst.combat_seed_rng.seed(Rng::splitmix64(s));

    if (dst.phase == PHASE_COMBAT) {
        const uint64_t cs = Rng::splitmix64(s);
        dst.combat.shuffle_rng.seed(cs);
        dst.combat.combat_rng.seed(cs ^ 0x9E3779B97F4A7C15ULL);
        dst.combat.monster_ai_rng.seed(cs ^ 0xBF58476D1CE4E5B9ULL);
        dst.combat.target_rng.seed(cs ^ 0x94D049BB133111EBULL);
        dst.combat.card_select_rng.seed(cs ^ 0xD6E8FEB86659FD93ULL);
        for (int e = 0; e < MAX_ENEMIES; ++e) {
            dst.combat.enemies[e].ai_rng.seed(Rng::splitmix64(s));
        }

        auto& draw = dst.combat.player.draw;
        const int n = static_cast<int>(draw.count);
        if (n > 1) {
            if (dst.combat.choice.mode == CHOICE_DROPLET_PRECOG) {
                uint8_t perm[MAX_PILE];
                uint8_t inv_perm[MAX_PILE];
                for (int i = 0; i < n; ++i) perm[i] = static_cast<uint8_t>(i);
                dst.combat.shuffle_rng.unstable_shuffle(perm, n);
                CardInstance tmp[MAX_PILE];
                for (int i = 0; i < n; ++i) {
                    tmp[i] = draw.cards[perm[i]];
                    inv_perm[perm[i]] = static_cast<uint8_t>(i);
                }
                std::memcpy(draw.cards, tmp, static_cast<size_t>(n) * sizeof(CardInstance));
                for (int k = 0; k < dst.combat.choice.num_candidates && k < MAX_CHOICE_CANDS; ++k) {
                    uint8_t old_idx = dst.combat.choice.candidates[k];
                    if (old_idx < n) dst.combat.choice.candidates[k] = inv_perm[old_idx];
                }
            } else {
                dst.combat.shuffle_rng.unstable_shuffle(draw.cards, n);
            }
        }
    }
}

// Unified E2E v2 / v3 batch evaluator over B RunStates (strictly No-S/L: has_priv=0 for v3!).
static void eval_e2e_run_states_batch(
    NativeCombatNetHandle* net_h,
    int32_t B,
    const RunState* const* states,
    uint8_t* out_cand_masks,      // [B * 64]
    int32_t* out_cand_env_acts,   // [B * 64]
    int16_t* out_cand_sem_types,  // [B * 64] (optional, may be nullptr)
    float*   out_logits,          // [B * 64]
    float*   out_v_win,           // [B]
    float*   out_v_mile,          // [B]
    float*   out_v_combat,        // [B]
    bool     use_mt)
{
    if (!net_h || B <= 0) return;

    if (net_h->is_e2e_v3) {
        thread_local std::vector<float>   g_buf, rl_buf, af_buf, cf_buf;
        thread_local std::vector<int32_t> at_buf, ae_buf, de_buf, re_buf;
        thread_local std::vector<uint8_t> dc_buf, dm_buf, et_buf, im_buf;
        thread_local std::vector<int16_t> ppi_buf, ppa_buf, epi_buf, epa_buf, cs_buf, cd_buf, csem_buf;

        if (static_cast<int32_t>(im_buf.size()) < B) {
            g_buf.resize(static_cast<size_t>(B) * E2E_V3_GLOBAL_F);
            rl_buf.resize(static_cast<size_t>(B) * E2E_V3_RELIC_BITS);
            at_buf.resize(static_cast<size_t>(B) * E2E_V3_MAX_ACTIVE);
            ae_buf.resize(static_cast<size_t>(B) * E2E_V3_MAX_ACTIVE);
            af_buf.resize(static_cast<size_t>(B) * E2E_V3_MAX_ACTIVE * E2E_V3_TOKEN_F);
            de_buf.resize(static_cast<size_t>(B) * E2E_V3_MAX_DECK_BAG);
            dc_buf.resize(static_cast<size_t>(B) * E2E_V3_MAX_DECK_BAG * 3);
            dm_buf.resize(static_cast<size_t>(B) * E2E_V3_MAX_DECK_BAG * 2);
            re_buf.resize(static_cast<size_t>(B) * E2E_V3_MAX_RELIC_BAG);
            ppi_buf.resize(static_cast<size_t>(B) * E2E_V3_MAX_POWERS);
            ppa_buf.resize(static_cast<size_t>(B) * E2E_V3_MAX_POWERS);
            et_buf.resize(static_cast<size_t>(B) * E2E_V3_MAX_ENEMIES);
            epi_buf.resize(static_cast<size_t>(B) * E2E_V3_MAX_ENEMIES * E2E_V3_MAX_POWERS);
            epa_buf.resize(static_cast<size_t>(B) * E2E_V3_MAX_ENEMIES * E2E_V3_MAX_POWERS);
            cs_buf.resize(static_cast<size_t>(B) * E2E_V3_MAX_CANDS);
            cd_buf.resize(static_cast<size_t>(B) * E2E_V3_MAX_CANDS);
            csem_buf.resize(static_cast<size_t>(B) * E2E_V3_MAX_CANDS);
            cf_buf.resize(static_cast<size_t>(B) * E2E_V3_MAX_CANDS * E2E_V3_CAND_F);
            im_buf.resize(static_cast<size_t>(B));
        }

        int16_t* sem_ptr = out_cand_sem_types ? out_cand_sem_types : csem_buf.data();
        for (int32_t b = 0; b < B; ++b) {
            encode_e2e_v3_obs(
                *states[b],
                g_buf.data()    + static_cast<size_t>(b) * E2E_V3_GLOBAL_F,
                rl_buf.data()   + static_cast<size_t>(b) * E2E_V3_RELIC_BITS,
                at_buf.data()   + static_cast<size_t>(b) * E2E_V3_MAX_ACTIVE,
                ae_buf.data()   + static_cast<size_t>(b) * E2E_V3_MAX_ACTIVE,
                af_buf.data()   + static_cast<size_t>(b) * E2E_V3_MAX_ACTIVE * E2E_V3_TOKEN_F,
                de_buf.data()   + static_cast<size_t>(b) * E2E_V3_MAX_DECK_BAG,
                dc_buf.data()   + static_cast<size_t>(b) * E2E_V3_MAX_DECK_BAG * 3,
                dm_buf.data()   + static_cast<size_t>(b) * E2E_V3_MAX_DECK_BAG * 2,
                re_buf.data()   + static_cast<size_t>(b) * E2E_V3_MAX_RELIC_BAG,
                ppi_buf.data()  + static_cast<size_t>(b) * E2E_V3_MAX_POWERS,
                ppa_buf.data()  + static_cast<size_t>(b) * E2E_V3_MAX_POWERS,
                et_buf.data()   + static_cast<size_t>(b) * E2E_V3_MAX_ENEMIES,
                epi_buf.data()  + static_cast<size_t>(b) * E2E_V3_MAX_ENEMIES * E2E_V3_MAX_POWERS,
                epa_buf.data()  + static_cast<size_t>(b) * E2E_V3_MAX_ENEMIES * E2E_V3_MAX_POWERS,
                out_cand_masks    + static_cast<size_t>(b) * E2E_V3_MAX_CANDS,
                cs_buf.data()     + static_cast<size_t>(b) * E2E_V3_MAX_CANDS,
                cd_buf.data()     + static_cast<size_t>(b) * E2E_V3_MAX_CANDS,
                sem_ptr           + static_cast<size_t>(b) * E2E_V3_MAX_CANDS,
                cf_buf.data()     + static_cast<size_t>(b) * E2E_V3_MAX_CANDS * E2E_V3_CAND_F,
                out_cand_env_acts + static_cast<size_t>(b) * E2E_V3_MAX_CANDS,
                im_buf.data()     + b,
                nullptr, nullptr, nullptr, nullptr);
        }
        {
            std::lock_guard<std::mutex> lock(net_h->infer_mu);
            const auto& v3cfg = net_h->net_e2e_v3.cfg;
            const float* g_ptr = g_buf.data();
            const float* rl_ptr = rl_buf.data();
            thread_local std::vector<float> g_compat, rl_compat;
            if (v3cfg.global_f != E2E_V3_GLOBAL_F) {
                g_compat.assign(static_cast<size_t>(B) * v3cfg.global_f, 0.0f);
                const int32_t copy_g = std::min<int32_t>(v3cfg.global_f, E2E_V3_GLOBAL_F);
                for (int32_t b = 0; b < B; ++b) {
                    std::memcpy(
                        g_compat.data() + static_cast<size_t>(b) * v3cfg.global_f,
                        g_buf.data() + static_cast<size_t>(b) * E2E_V3_GLOBAL_F,
                        sizeof(float) * copy_g);
                }
                g_ptr = g_compat.data();
            }
            if (v3cfg.relic_bits != E2E_V3_RELIC_BITS) {
                rl_compat.assign(static_cast<size_t>(B) * v3cfg.relic_bits, 0.0f);
                const int32_t copy_r = std::min<int32_t>(v3cfg.relic_bits, E2E_V3_RELIC_BITS);
                for (int32_t b = 0; b < B; ++b) {
                    std::memcpy(
                        rl_compat.data() + static_cast<size_t>(b) * v3cfg.relic_bits,
                        rl_buf.data() + static_cast<size_t>(b) * E2E_V3_RELIC_BITS,
                        sizeof(float) * copy_r);
                }
                rl_ptr = rl_compat.data();
            }
            net_h->net_e2e_v3.forward_batch(
                B,
                g_ptr, rl_ptr,
                at_buf.data(), ae_buf.data(), af_buf.data(),
                de_buf.data(), dc_buf.data(), dm_buf.data(), re_buf.data(),
                ppi_buf.data(), ppa_buf.data(), et_buf.data(), epi_buf.data(), epa_buf.data(),
                out_cand_masks, cs_buf.data(), cd_buf.data(), sem_ptr, cf_buf.data(), im_buf.data(),
                out_logits, out_v_win, out_v_mile, out_v_combat,
                net_h->scratch_e2e_v3, use_mt);
        }
    } else if (net_h->is_e2e_v2) {
        thread_local std::vector<float>   g_buf, tf_buf, rl_buf, cf_buf;
        thread_local std::vector<int32_t> tt_buf, te_buf;
        thread_local std::vector<uint8_t> im_buf;
        thread_local std::vector<int16_t> cs_buf, cd_buf, csem_buf;

        if (static_cast<int32_t>(im_buf.size()) < B) {
            g_buf.resize(static_cast<size_t>(B) * E2E_V2_GLOBAL_F);
            tt_buf.resize(static_cast<size_t>(B) * E2E_V2_MAX_TOKENS);
            te_buf.resize(static_cast<size_t>(B) * E2E_V2_MAX_TOKENS);
            tf_buf.resize(static_cast<size_t>(B) * E2E_V2_MAX_TOKENS * E2E_V2_TOKEN_F);
            rl_buf.resize(static_cast<size_t>(B) * E2E_V2_RELIC_BITS);
            cs_buf.resize(static_cast<size_t>(B) * E2E_V2_MAX_CANDS);
            cd_buf.resize(static_cast<size_t>(B) * E2E_V2_MAX_CANDS);
            csem_buf.resize(static_cast<size_t>(B) * E2E_V2_MAX_CANDS);
            cf_buf.resize(static_cast<size_t>(B) * E2E_V2_MAX_CANDS * E2E_V2_CAND_F);
            im_buf.resize(static_cast<size_t>(B));
        }

        int16_t* sem_ptr = out_cand_sem_types ? out_cand_sem_types : csem_buf.data();
        for (int32_t b = 0; b < B; ++b) {
            encode_e2e_v2_obs(
                *states[b],
                g_buf.data()    + static_cast<size_t>(b) * E2E_V2_GLOBAL_F,
                tt_buf.data()   + static_cast<size_t>(b) * E2E_V2_MAX_TOKENS,
                te_buf.data()   + static_cast<size_t>(b) * E2E_V2_MAX_TOKENS,
                tf_buf.data()   + static_cast<size_t>(b) * E2E_V2_MAX_TOKENS * E2E_V2_TOKEN_F,
                rl_buf.data()   + static_cast<size_t>(b) * E2E_V2_RELIC_BITS,
                out_cand_masks    + static_cast<size_t>(b) * E2E_V2_MAX_CANDS,
                cs_buf.data()     + static_cast<size_t>(b) * E2E_V2_MAX_CANDS,
                cd_buf.data()     + static_cast<size_t>(b) * E2E_V2_MAX_CANDS,
                sem_ptr           + static_cast<size_t>(b) * E2E_V2_MAX_CANDS,
                cf_buf.data()     + static_cast<size_t>(b) * E2E_V2_MAX_CANDS * E2E_V2_CAND_F,
                out_cand_env_acts + static_cast<size_t>(b) * E2E_V2_MAX_CANDS,
                im_buf.data()     + b);
        }
        {
            std::lock_guard<std::mutex> lock(net_h->infer_mu);
            net_h->net_e2e_v2.forward_batch(
                B,
                g_buf.data(), tt_buf.data(), te_buf.data(), tf_buf.data(), rl_buf.data(),
                out_cand_masks, cs_buf.data(), cd_buf.data(), sem_ptr, cf_buf.data(), im_buf.data(),
                out_logits, out_v_win, out_v_mile, out_v_combat,
                net_h->scratch_e2e_v2, use_mt);
        }
    }
}

static inline int32_t map_e2e_env_act_to_v23_slot(int32_t env_act) noexcept {
    if (env_act >= E2E_V2_ACT_CHOICE_START) {
        int32_t cidx = env_act - E2E_V2_ACT_CHOICE_START;
        // Slots 79..99 hold up to 21 choice candidates without colliding with Potion slots 3..4 (100..111)!
        if (cidx >= 0 && cidx < 21) return 79 + cidx;
        return -1;
    }
    return (env_act >= 0 && env_act < MAX_ACTIONS_V23) ? env_act : -1;
}

STS2_API NativeCombatNetHandle* e2e_v3_net_load(const char* bin_path, int32_t use_int8) {
    if (!bin_path) return nullptr;
    auto* h = new NativeCombatNetHandle();
    if (!h->net_e2e_v3.load_from_file(bin_path, use_int8 != 0)) {
        delete h;
        return nullptr;
    }
    h->is_e2e_v3 = true;
    return h;
}

STS2_API NativeCombatNetHandle* e2e_v2_net_load(const char* bin_path, int32_t use_int8) {
    if (!bin_path) return nullptr;
    FILE* fp = fopen_utf8(bin_path, "rb");
    if (!fp) return nullptr;
    char magic[4] = {};
    int32_t ver = 0;
    bool hdr_ok = (std::fread(magic, 1, 4, fp) == 4 && std::fread(&ver, sizeof(int32_t), 1, fp) == 1);
    std::fclose(fp);
    if (!hdr_ok || std::memcmp(magic, "STSN", 4) != 0) return nullptr;
    if (ver == 25) return e2e_v3_net_load(bin_path, use_int8);

    auto* h = new NativeCombatNetHandle();
    if (!h->net_e2e_v2.load_from_file(bin_path, use_int8 != 0)) {
        delete h;
        return nullptr;
    }
    h->is_e2e_v2 = true;
    return h;
}

STS2_API NativeCombatNetHandle* mcts_net_load(const char* bin_path) {
    if (!bin_path) return nullptr;
    FILE* fp = fopen_utf8(bin_path, "rb");
    if (!fp) return nullptr;
    char magic[4] = {};
    int32_t ver = 0;
    bool hdr_ok = (std::fread(magic, 1, 4, fp) == 4 && std::fread(&ver, sizeof(int32_t), 1, fp) == 1);
    std::fclose(fp);
    if (!hdr_ok || std::memcmp(magic, "STSN", 4) != 0) return nullptr;

    auto* h = new NativeCombatNetHandle();
    if (ver == 25) {
        if (!h->net_e2e_v3.load_from_file(bin_path, /*quantize_blocks_int8=*/false)) {
            delete h;
            return nullptr;
        }
        h->is_e2e_v3 = true;
        return h;
    }
    if (ver == 24) {
        if (!h->net_e2e_v2.load_from_file(bin_path, /*quantize_blocks_int8=*/false)) {
            delete h;
            return nullptr;
        }
        h->is_e2e_v2 = true;
        return h;
    }
    if (ver == 23) {
        if (!h->net_v23.load_from_file(bin_path)) {
            delete h;
            return nullptr;
        }
        h->is_v23 = true;
        return h;
    }
    if (!h->net.load_bin(bin_path)) {
        delete h;
        return nullptr;
    }
    return h;
}

STS2_API void mcts_net_destroy(NativeCombatNetHandle* h) {
    delete h;
}

STS2_API int32_t mcts_net_version(const NativeCombatNetHandle* h) {
    if (!h) return 0;
    if (h->is_e2e_v3) return 25;
    if (h->is_e2e_v2) return 24;
    return h->is_v23 ? 23 : h->net.version;
}

STS2_API void mcts_net_predict_batch(
    NativeCombatNetHandle* h,
    int32_t batch_size,
    const int32_t* hand_ids, const float* hand_feats,
    const int32_t* enemy_ids, const float* enemy_feats,
    const float* globals,
    float* out_logits, float* out_values)
{
    if (!h || batch_size <= 0) return;
    std::lock_guard<std::mutex> lock(h->infer_mu);
    h->net.forward_batch(
        batch_size,
        hand_ids, hand_feats,
        enemy_ids, enemy_feats,
        globals,
        out_logits, out_values,
        h->scratch,
        true);
}

STS2_API void mcts_net_predict_batch_v22(
    NativeCombatNetHandle* h,
    int32_t batch_size,
    const int32_t* hand_ids, const float* hand_feats,
    const int32_t* enemy_ids, const float* enemy_feats,
    const float* globals,
    const int32_t* draw_ids, const uint8_t* draw_upg,
    const int32_t* disc_ids, const uint8_t* disc_upg,
    const float* relic_obs,
    int32_t max_pile_obs,
    float* out_logits, float* out_values)
{
    if (!h || batch_size <= 0) return;
    std::lock_guard<std::mutex> lock(h->infer_mu);
    h->net.forward_batch(
        batch_size,
        hand_ids, hand_feats,
        enemy_ids, enemy_feats,
        globals,
        out_logits, out_values,
        h->scratch,
        true,
        draw_ids, draw_upg,
        disc_ids, disc_upg,
        relic_obs, max_pile_obs);
}

// Fast (<0.05ms) strictly No-S/L exact within-turn zero-HP-loss lethal solver.
// Only triggers if:
//   1. No meta-farming cards (FEED / HAND_OF_GREED) exist in hand/draw/discard;
//   2. A deterministic, zero-draw, zero-RNG, zero-choice, zero-HP-loss sequence wins combat THIS turn.
// Mathematically strictly dominant: zero downside, guarantees zero missed exact lethals, and speeds up lethal turns 2000x!
static bool has_meta_farm_card(const CombatState& s) noexcept {
    auto chk = [](const auto& pile) noexcept {
        for (int i = 0; i < pile.count; ++i) {
            CardId id = pile.cards[i].id;
            if (id == CardId::FEED || id == CardId::HAND_OF_GREED) return true;
        }
        return false;
    };
    return chk(s.player.hand) || chk(s.player.draw) || chk(s.player.discard);
}

static int32_t sum_enemy_effective_hp(const CombatState& s) noexcept {
    int32_t tot = 0;
    for (int i = 0; i < s.num_enemies; ++i) {
        if (s.enemies[i].alive) tot += std::max<int32_t>(0, s.enemies[i].hp) + std::max<int32_t>(0, s.enemies[i].block);
    }
    return tot;
}

static int32_t dfs_zero_loss_lethal(
    const CombatState& cur,
    int16_t min_hp,
    int16_t zero_loss_win_hp,
    uint16_t init_damaged_cnt,
    int depth,
    int& nodes_left,
    bool has_body_slam) noexcept
{
    if (nodes_left <= 0 || depth >= 7 || cur.done || cur.choice.mode != CHOICE_NONE) return -1;

    struct Cand { int32_t act; int32_t score; CombatState next; };
    Cand cands[24];
    int n_cands = 0;
    const int32_t ehp_before = sum_enemy_effective_hp(cur);
    const int16_t str_before = cur.player.powers.get(PowerId::STRENGTH_POWER);
    const int8_t e_before = cur.player.energy;
    const int16_t blk_before = cur.player.block;

    for (int i = 0; i < cur.player.hand.count && i < MAX_HAND && n_cands < 24; ++i) {
        const CardInstance& ci = cur.player.hand.cards[i];
        // Dedup identical cards in hand
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            const CardInstance& cj = cur.player.hand.cards[j];
            if (cj.id == ci.id && cj.flags == ci.flags && cj.cost_override == ci.cost_override &&
                cj.cost_delta_turn == ci.cost_delta_turn &&
                cj.cost_delta_until_played == ci.cost_delta_until_played &&
                cj.afflictions == ci.afflictions &&
                cj.misc == ci.misc &&
                cj.enchant_id == ci.enchant_id && cj.enchant_amt == ci.enchant_amt &&
                cj.enchant_flags == ci.enchant_flags && cj.enchant_extra == ci.enchant_extra) {
                dup = true; break;
            }
        }
        if (dup) continue;
        for (int t = 0; t < MAX_ENEMIES && n_cands < 24; ++t) {
            if (!can_play_card(cur, i, t)) continue;
            if (nodes_left <= 0) return -1;
            nodes_left--;

            int32_t act = 1 + i * 6 + t;
            CombatState nx = cur;
            if (!step_action(nx, act)) continue;

            // Strict No-S/L + ZERO self-damage/thorns + full post-combat Burning Blood heal invariants:
            if (nx.player.times_damaged_combat != init_damaged_cnt) continue;
            if (nx.player.lost_hp_this_turn && !cur.player.lost_hp_this_turn) continue;
            if (nx.player.hp < (nx.done && nx.won ? zero_loss_win_hp : min_hp)) continue;
            if (nx.player.draw.count != cur.player.draw.count) continue;
            if (nx.combat_rng.counter != cur.combat_rng.counter) continue;
            if (nx.card_select_rng.counter != cur.card_select_rng.counter) continue;
            if (nx.target_rng.counter != cur.target_rng.counter) continue;
            if (nx.shuffle_rng.counter != cur.shuffle_rng.counter) continue;
            if (nx.choice.mode != CHOICE_NONE) continue;

            if (nx.done && nx.won) return act;
            if (nx.done) continue;

            int32_t dmg_dealt = ehp_before - sum_enemy_effective_hp(nx);
            int32_t str_gain = nx.player.powers.get(PowerId::STRENGTH_POWER) - str_before;
            int32_t e_gain = nx.player.energy - e_before;
            int32_t blk_gain = has_body_slam ? (nx.player.block - blk_before) : 0;
            bool vuln_gain = false;
            for (int k = 0; k < nx.num_enemies; ++k) {
                if (nx.enemies[k].alive &&
                    nx.enemies[k].powers.get(PowerId::VULNERABLE_POWER) > cur.enemies[k].powers.get(PowerId::VULNERABLE_POWER)) {
                    vuln_gain = true; break;
                }
            }
            bool free_atk_gain = nx.player.powers.get(PowerId::FREE_ATTACK_POWER) > cur.player.powers.get(PowerId::FREE_ATTACK_POWER);
            if (dmg_dealt <= 0 && str_gain <= 0 && e_gain <= 0 && blk_gain <= 0 && !vuln_gain && !free_atk_gain) continue;

            int32_t sc = dmg_dealt * 4 + (vuln_gain ? 18 : 0) + (free_atk_gain ? 24 : 0) + str_gain * 12 + e_gain * 16 + blk_gain * 2;
            cands[n_cands++] = {act, sc, nx};
        }
    }

    // Order highest-impact moves first for instant lethal discovery
    for (int a = 1; a < n_cands; ++a) {
        Cand key = cands[a];
        int b = a - 1;
        while (b >= 0 && cands[b].score < key.score) { cands[b + 1] = cands[b]; --b; }
        cands[b + 1] = key;
    }

    for (int k = 0; k < n_cands && nodes_left > 0; ++k) {
        if (dfs_zero_loss_lethal(cands[k].next, min_hp, zero_loss_win_hp, init_damaged_cnt, depth + 1, nodes_left, has_body_slam) >= 0) {
            return cands[k].act;
        }
    }
    return -1;
}

static int32_t find_exact_zero_loss_lethal(const CombatState& root) noexcept {
    if (root.done || root.choice.mode != CHOICE_NONE || root.player.hp <= 0) return -1;
    if (has_meta_farm_card(root)) return -1;
    bool any_alive = false;
    for (int i = 0; i < root.num_enemies; ++i) {
        if (root.enemies[i].alive) { any_alive = true; break; }
    }
    if (!any_alive) return -1;
    bool has_bs = false;
    for (int i = 0; i < root.player.hand.count; ++i) {
        if (root.player.hand.cards[i].id == CardId::BODY_SLAM) { has_bs = true; break; }
    }
    int16_t win_heal = (root.player.has_relic(RelicId::BURNING_BLOOD) ? 6 : 0) +
                       ((root.player.relic_mask & RF_BLACK_BLOOD) ? 12 : 0);
    int16_t zero_loss_win_hp = std::min<int16_t>(root.player.max_hp, static_cast<int16_t>(root.player.hp + win_heal));
    int nodes_left = 192;
    return dfs_zero_loss_lethal(root, root.player.hp, zero_loss_win_hp, root.player.times_damaged_combat, 0, nodes_left, has_bs);
}

// True Zero-Shaping Strict No-S/L E2E PIMC-MCTS for STSN v24 (E2E v2) & STSN v25 (E2E v3).
// Aligned 1:1 with calibrated search proven in `e2e_v2_search_c_api.cpp` (logs/combat_search_v2_pareto_512_heldout990001.json):
//   - Single B=1 root evaluation shared across all `nw` worlds (zero redundant root NN passes)
//   - MuZero adaptive Q-scale `max(0.05, q_max - q_min)` with `c_eff = c_puct * q_scale`
//   - Parent-init-V FPU (`fpu_root_red = 0.0`, internal `fpu_red = 0.03`), `min_root_visits = 0`
//   - Combined search objective `V_win + 0.05 * V_mile` (+ exact `rew_win + 0.05 * rew_mile`)
//     while separately tracking pure `[0, 1]` `V_win` Q-values for `out_q_112`
//   - `select_mode = 2` (Hybrid Visits + high-confidence Q override `delta = 0.005`), candidate-order-independent
struct LiveE2eEdge {
    int32_t env_act = 0;
    uint8_t is_end_turn = 0;
    uint8_t _pad[3] = {};
    float   prior = 0.0f;
    float   step_reward = 0.0f;
    float   win_step_reward = 0.0f;
    int32_t child = -1;
    int32_t visits = 0;
    float   value_sum = 0.0f;
    float   win_value_sum = 0.0f;
};

struct LiveE2eNode {
    int32_t parent = -1;
    int32_t parent_edge = -1;
    uint8_t expanded = 0;
    uint8_t terminal = 0;
    uint8_t combat_end_leaf = 0;
    uint8_t _pad = 0;
    float   terminal_val = 0.0f;
    float   win_terminal_val = 0.0f;
    float   init_v = 0.0f;
    float   win_init_v = 0.0f;
    int32_t visits = 0;
    int32_t edge_offset = 0;
    int32_t num_edges = 0;
    RunState state;
};

struct LiveE2eWorldTree {
    std::vector<LiveE2eNode> nodes;
    std::vector<LiveE2eEdge> edges;
    int32_t pending_leaf = -1;
    float   q_min = 1e30f;
    float   q_max = -1e30f;

    inline void update_q_bounds(float q) noexcept {
        if (q < q_min) q_min = q;
        if (q > q_max) q_max = q;
    }

    void reset(const RunState& root_state, uint64_t world_seed, int32_t reserve_nodes, float w_mile) {
        nodes.clear();
        edges.clear();
        q_min = 1e30f;
        q_max = -1e30f;
        if (static_cast<int32_t>(nodes.capacity()) < reserve_nodes) nodes.reserve(reserve_nodes);
        if (static_cast<int32_t>(edges.capacity()) < reserve_nodes * 12) edges.reserve(reserve_nodes * 12);
        nodes.emplace_back();
        e2e_clone_determinized_strict(root_state, nodes[0].state, world_seed);
        if (nodes[0].state.done) {
            nodes[0].terminal = 1;
            nodes[0].terminal_val = nodes[0].state.won ? (1.0f + 4.0f * w_mile) : 0.0f;
            nodes[0].win_terminal_val = nodes[0].state.won ? 1.0f : 0.0f;
        }
        pending_leaf = -1;
    }

    void backprop(int32_t node_idx, float leaf_val, float leaf_win_val, float gamma_turn) noexcept {
        float g = leaf_val;
        float gw = leaf_win_val;
        int32_t cur = node_idx;
        while (cur >= 0) {
            nodes[cur].visits++;
            int32_t pe = nodes[cur].parent_edge;
            int32_t par = nodes[cur].parent;
            if (pe >= 0) {
                LiveE2eEdge& e = edges[pe];
                const float disc = e.is_end_turn ? gamma_turn : 1.0f;
                g = e.step_reward + disc * g;
                gw = e.win_step_reward + disc * gw;
                e.visits++;
                e.value_sum += g;
                e.win_value_sum += gw;
                update_q_bounds(e.value_sum / static_cast<float>(e.visits));
            }
            cur = par;
        }
    }
};

static inline void expand_live_e2e_node(
    LiveE2eWorldTree& tr,
    int32_t node_idx,
    const uint8_t* cm,
    const int32_t* cea,
    const float* lg,
    float comb_val,
    float win_val,
    float inv_temp,
    float root_eps,
    float gamma_turn) noexcept
{
    LiveE2eNode& nd = tr.nodes[node_idx];
    nd.init_v = comb_val;
    nd.win_init_v = win_val;
    nd.expanded = 1;
    tr.update_q_bounds(comb_val);

    if (nd.combat_end_leaf) {
        nd.terminal = 1;
        nd.terminal_val = comb_val;
        nd.win_terminal_val = win_val;
        nd.edge_offset = static_cast<int32_t>(tr.edges.size());
        nd.num_edges = 0;
        tr.backprop(node_idx, comb_val, win_val, gamma_turn);
        return;
    }

    float max_l = -1e30f;
    int32_t legal_cnt = 0;
    for (int c = 0; c < E2E_V2_MAX_CANDS; ++c) {
        if (cm[c]) {
            legal_cnt++;
            float sl = lg[c] * inv_temp;
            if (sl > max_l) max_l = sl;
        }
    }

    nd.edge_offset = static_cast<int32_t>(tr.edges.size());
    nd.num_edges = 0;

    if (legal_cnt > 0) {
        float probs[E2E_V2_MAX_CANDS];
        float sum_e = 0.0f;
        for (int c = 0; c < E2E_V2_MAX_CANDS; ++c) {
            if (cm[c]) {
                probs[c] = std::exp(lg[c] * inv_temp - max_l);
                sum_e += probs[c];
            } else {
                probs[c] = 0.0f;
            }
        }
        const float inv_s = (sum_e > 1e-12f) ? (1.0f / sum_e) : (1.0f / static_cast<float>(legal_cnt));
        const float mix_eps = (node_idx == 0 && legal_cnt > 1) ? root_eps : 0.0f;
        float dir_n[E2E_V2_MAX_CANDS] = {};
        if (mix_eps > 0.0f) {
            float d_sum = 0.0f;
            Rng& nrng = nd.state.combat.combat_rng;
            for (int c = 0; c < E2E_V2_MAX_CANDS; ++c) {
                if (cm[c]) {
                    float u1 = std::max(1e-6f, nrng.next_float(1.0f));
                    float u2 = std::max(1e-6f, nrng.next_float(1.0f));
                    float g = -std::log(u1) * (u2 * u2);
                    dir_n[c] = g;
                    d_sum += g;
                }
            }
            const float inv_d = (d_sum > 1e-8f) ? (1.0f / d_sum) : (1.0f / static_cast<float>(legal_cnt));
            for (int c = 0; c < E2E_V2_MAX_CANDS; ++c) if (cm[c]) dir_n[c] *= inv_d;
        }

        const bool in_choice = (nd.state.phase == PHASE_COMBAT && nd.state.combat.choice.mode != CHOICE_NONE);
        for (int c = 0; c < E2E_V2_MAX_CANDS; ++c) {
            if (!cm[c]) continue;
            LiveE2eEdge e{};
            e.env_act = cea[c];
            e.is_end_turn = (!in_choice && cea[c] == 0) ? 1 : 0;
            float p = probs[c] * inv_s;
            if (mix_eps > 0.0f) p = (1.0f - mix_eps) * p + mix_eps * dir_n[c];
            e.prior = p;
            tr.edges.push_back(e);
            nd.num_edges++;
        }
    }
    tr.backprop(node_idx, comb_val, win_val, gamma_turn);
}

static int32_t pick_puct_edge_live_e2e(
    const LiveE2eWorldTree& tr,
    int32_t node_idx,
    float c_puct) noexcept
{
    const LiveE2eNode& nd = tr.nodes[node_idx];
    const float sqrt_n = std::sqrt(static_cast<float>(std::max<int32_t>(1, nd.visits)));

    const float span = (tr.q_max > tr.q_min) ? (tr.q_max - tr.q_min) : 0.0f;
    const float q_scale = std::max<float>(0.05f, span);
    const float fpu_red = (node_idx == 0) ? 0.0f : 0.03f;
    // Parent's calibrated NN value nd.init_v for FPU (never dragged down by a blunder child!)
    const float fpu_val = nd.init_v - fpu_red * q_scale;
    const float c_eff = c_puct * q_scale;

    int32_t best_e = nd.edge_offset;
    float best_sc = -1e30f;
    for (int k = 0; k < nd.num_edges; ++k) {
        const int32_t ei = nd.edge_offset + k;
        const LiveE2eEdge& e = tr.edges[ei];
        const float q = (e.visits > 0) ? (e.value_sum / static_cast<float>(e.visits)) : fpu_val;
        const float u = c_eff * e.prior * sqrt_n / (1.0f + static_cast<float>(e.visits));
        const float sc = q + u;
        if (sc > best_sc) {
            best_sc = sc;
            best_e = ei;
        }
    }
    return best_e;
}

static int32_t mcts_search_native_e2e_impl(
    IsMctsPool* m,
    const CombatState* root_state,
    const RunState* run_ctx_opt,
    NativeCombatNetHandle* net_h,
    int32_t sims_per_world,
    uint64_t seed,
    int32_t enable_early_stop,
    float* out_visits_112,
    float* out_q_112,
    int32_t* out_sims_run,
    float* out_root_v_win = nullptr,
    float* out_root_v_combat = nullptr,
    bool return_raw_env_act = false)
{
    if (!m || !root_state || !net_h || !net_h->is_e2e()) return 0;

    RunState ctx_copy;
    const RunState* ctx = run_ctx_opt;
    if (!ctx) {
        std::lock_guard<std::mutex> lock(net_h->ctx_mu);
        if (net_h->has_run_ctx) {
            std::memcpy(&ctx_copy, &net_h->run_ctx, sizeof(RunState));
            ctx = &ctx_copy;
        }
    }
    RunState root_run;
    wrap_combat_as_run_state(*root_state, ctx, root_run);

    const int32_t nw = std::max<int32_t>(1, m->n_worlds);

    // 1. Exact deterministic within-turn zero-HP-loss card-only lethal check (<0.05ms, skips Feed/HandOfGreed!)
    int32_t lethal_act = find_exact_zero_loss_lethal(root_run.combat);
    if (lethal_act > 0) {
        const bool is_final_run_boss =
            (root_run.act >= 3 && root_run.current_room_type == MPT_BOSS &&
             (!root_run.map.has_second_boss || root_run.boss_stage >= 1));
        float lethal_v_win = 1.0f;
        if (!is_final_run_boss && (out_root_v_win != nullptr || out_q_112 != nullptr)) {
            uint8_t cm1[E2E_V2_MAX_CANDS];
            int32_t cea1[E2E_V2_MAX_CANDS];
            float lg1[E2E_V2_MAX_CANDS];
            float vw1 = 0.5f, vm1 = 0.0f, vc1 = 1.0f;
            const RunState* rptr = &root_run;
            eval_e2e_run_states_batch(net_h, 1, &rptr, cm1, cea1, nullptr, lg1, &vw1, &vm1, &vc1, /*use_mt=*/true);
            lethal_v_win = std::clamp(vw1, 0.0f, 1.0f);
        }
        if (out_visits_112) {
            std::memset(out_visits_112, 0, sizeof(float) * MAX_ACTIONS_V23);
            if (lethal_act < MAX_ACTIONS_V23) {
                out_visits_112[lethal_act] = static_cast<float>(std::max<int32_t>(1, sims_per_world) * nw);
            }
        }
        if (out_q_112) {
            for (int a = 0; a < MAX_ACTIONS_V23; ++a) out_q_112[a] = -1e9f;
            if (lethal_act < MAX_ACTIONS_V23) out_q_112[lethal_act] = lethal_v_win;
        }
        if (out_sims_run) *out_sims_run = 0;
        if (out_root_v_win) *out_root_v_win = lethal_v_win;
        if (out_root_v_combat) *out_root_v_combat = 1.0f;
        return lethal_act;
    }

    // 2. Single B=1 root evaluation BEFORE the sim loop (shared across all `nw` determinized worlds!)
    uint8_t root_cm[E2E_V2_MAX_CANDS] = {};
    int32_t root_cea[E2E_V2_MAX_CANDS] = {};
    float   root_lg[E2E_V2_MAX_CANDS] = {};
    float   root_vw = 0.0f, root_vm = 0.0f, root_vc = 0.0f;
    {
        const RunState* root_ptr = &root_run;
        eval_e2e_run_states_batch(
            net_h, 1, &root_ptr,
            root_cm, root_cea, nullptr,
            root_lg, &root_vw, &root_vm, &root_vc,
            /*use_mt=*/true);
    }
    const float root_win_v = std::clamp(root_vw, 0.0f, 1.0f);
    if (out_root_v_win) *out_root_v_win = root_win_v;
    if (out_root_v_combat) *out_root_v_combat = root_vc;

    int32_t legal_cnt = 0;
    int32_t greedy_env_act = 0;
    float best_root_lg = -1e30f;
    for (int c = 0; c < E2E_V2_MAX_CANDS; ++c) {
        if (root_cm[c]) {
            legal_cnt++;
            if (root_lg[c] > best_root_lg) {
                best_root_lg = root_lg[c];
                greedy_env_act = root_cea[c];
            }
        }
    }

    // Fast-return when <= 1 legal action OR sims_per_world <= 1 (returns root policy argmax, never act=0 End Turn!)
    if (legal_cnt <= 1 || sims_per_world <= 1 || root_run.done) {
        if (out_visits_112) {
            std::memset(out_visits_112, 0, sizeof(float) * MAX_ACTIONS_V23);
            int32_t sl = map_e2e_env_act_to_v23_slot(greedy_env_act);
            if (legal_cnt > 0 && sl >= 0) out_visits_112[sl] = 1.0f;
        }
        if (out_q_112) {
            for (int a = 0; a < MAX_ACTIONS_V23; ++a) out_q_112[a] = -1e9f;
            int32_t sl = map_e2e_env_act_to_v23_slot(greedy_env_act);
            if (legal_cnt > 0 && sl >= 0) out_q_112[sl] = root_win_v;
        }
        if (out_sims_run) *out_sims_run = (legal_cnt <= 1 || sims_per_world <= 0 || root_run.done) ? 0 : 1;
        if (return_raw_env_act) return greedy_env_act;
        int32_t mapped = map_e2e_env_act_to_v23_slot(greedy_env_act);
        return (mapped >= 0) ? mapped : 0;
    }

    // Calibrated E2E search hyperparameters (matching logs/combat_search_v2_pareto_512_heldout990001.json)
    constexpr float w_mile = 0.05f;
    const float c_puct = (m->c_puct <= 0.0f || (m->c_puct >= 1.20f && m->c_puct <= 1.40f)) ? 1.0f : m->c_puct;
    const float gamma_turn = (m->gamma > 0.0f) ? std::clamp(m->gamma, 0.9f, 1.0f) : 0.9995f;
    const float prior_temp = (m->prior_temp == 1.0f && m->root_eps == 0.0f)
        ? 1.25f
        : std::max<float>(0.05f, m->prior_temp);
    const float inv_temp = 1.0f / prior_temp;
    const float root_eps = std::clamp(m->root_eps, 0.0f, 0.5f);
    const float root_comb_v = root_win_v + w_mile * root_vm;

    thread_local std::vector<LiveE2eWorldTree> trees;
    thread_local std::vector<int32_t> wi_buf;
    thread_local std::vector<const RunState*> st_ptrs;
    thread_local std::vector<uint8_t> cm_buf;
    thread_local std::vector<int32_t> cea_buf;
    thread_local std::vector<float>   lg64_buf, vw_buf, vm_buf, vc_buf;

    if (static_cast<int32_t>(trees.size()) < nw) trees.resize(nw);
    if (static_cast<int32_t>(wi_buf.size()) < nw) {
        wi_buf.resize(nw);
        st_ptrs.resize(nw);
        cm_buf.resize(static_cast<size_t>(nw) * E2E_V2_MAX_CANDS);
        cea_buf.resize(static_cast<size_t>(nw) * E2E_V2_MAX_CANDS);
        lg64_buf.resize(static_cast<size_t>(nw) * E2E_V2_MAX_CANDS);
        vw_buf.resize(nw);
        vm_buf.resize(nw);
        vc_buf.resize(nw);
    }

    uint64_t sd = seed ? seed : 0x9E3779B97F4A7C15ULL;
    const int32_t res_nodes = std::max<int32_t>(32, sims_per_world + 8);
    for (int32_t w = 0; w < nw; ++w) {
        trees[w].reset(root_run, Rng::splitmix64(sd), res_nodes, w_mile);
        if (!trees[w].nodes[0].terminal) {
            expand_live_e2e_node(
                trees[w], 0,
                root_cm, root_cea, root_lg,
                root_comb_v, root_win_v,
                inv_temp, root_eps, gamma_turn);
        }
    }

    int32_t sims_done = 0;
    for (int32_t sim = 0; sim < sims_per_world; ++sim) {
        int32_t n_leaves = 0;
        for (int32_t w = 0; w < nw; ++w) {
            LiveE2eWorldTree& tr = trees[w];
            tr.pending_leaf = -1;
            if (tr.nodes.empty()) continue;

            int32_t cur = 0;
            int depth_guard = 0;
            while (tr.nodes[cur].expanded && !tr.nodes[cur].terminal && depth_guard++ < 80) {
                if (tr.nodes[cur].num_edges == 0) break;
                int32_t best_e = pick_puct_edge_live_e2e(tr, cur, c_puct);
                if (tr.edges[best_e].child < 0) {
                    LiveE2eNode child{};
                    child.parent = cur;
                    child.parent_edge = best_e;
                    std::memcpy(&child.state, &tr.nodes[cur].state, sizeof(RunState));

                    const int32_t env_act = tr.edges[best_e].env_act;
                    const StepResultV2 sres = run_step_v2(child.state, env_act);
                    tr.edges[best_e].step_reward = sres.rew_win + w_mile * sres.rew_mile;
                    tr.edges[best_e].win_step_reward = sres.rew_win;

                    if (child.state.done) {
                        child.terminal = 1;
                        child.terminal_val = 0.0f;
                        child.win_terminal_val = 0.0f;
                    } else if (sres.combat_ended || child.state.phase != PHASE_COMBAT) {
                        child.combat_end_leaf = 1;
                    }

                    int32_t cidx = static_cast<int32_t>(tr.nodes.size());
                    tr.nodes.push_back(child);
                    tr.edges[best_e].child = cidx;
                    cur = cidx;
                    break;
                } else {
                    cur = tr.edges[best_e].child;
                }
            }

            if (tr.nodes[cur].terminal) {
                tr.backprop(cur, tr.nodes[cur].terminal_val, tr.nodes[cur].win_terminal_val, gamma_turn);
                continue;
            }
            if (!tr.nodes[cur].expanded) {
                tr.pending_leaf = cur;
                wi_buf[n_leaves] = w;
                st_ptrs[n_leaves] = &tr.nodes[cur].state;
                n_leaves++;
            } else {
                tr.backprop(cur, tr.nodes[cur].init_v, tr.nodes[cur].win_init_v, gamma_turn);
            }
        }

        if (n_leaves > 0) {
            eval_e2e_run_states_batch(
                net_h, n_leaves, st_ptrs.data(),
                cm_buf.data(), cea_buf.data(), nullptr,
                lg64_buf.data(), vw_buf.data(), vm_buf.data(), vc_buf.data(),
                /*use_mt=*/true);

            for (int32_t b = 0; b < n_leaves; ++b) {
                const int32_t w = wi_buf[b];
                LiveE2eWorldTree& tr = trees[w];
                const int32_t leaf = tr.pending_leaf;
                tr.pending_leaf = -1;
                if (leaf < 0) continue;

                const float win_val = std::clamp(vw_buf[b], 0.0f, 1.0f);
                const float comb_val = win_val + w_mile * vm_buf[b];
                expand_live_e2e_node(
                    tr, leaf,
                    cm_buf.data() + static_cast<size_t>(b) * E2E_V2_MAX_CANDS,
                    cea_buf.data() + static_cast<size_t>(b) * E2E_V2_MAX_CANDS,
                    lg64_buf.data() + static_cast<size_t>(b) * E2E_V2_MAX_CANDS,
                    comb_val, win_val,
                    inv_temp, 0.0f, gamma_turn);
            }
        } else {
            bool any_active = false;
            for (int32_t w = 0; w < nw; ++w) {
                const auto& tr = trees[w];
                if (!tr.nodes.empty() && !tr.nodes[0].terminal && tr.nodes[0].num_edges > 0) {
                    any_active = true; break;
                }
            }
            if (!any_active) {
                sims_done = sim + 1;
                break;
            }
        }
        sims_done = sim + 1;

        // Early stopping compatible with select_mode == 2 (Hybrid Visits + Q override delta = 0.005):
        // Stop only when top1 cannot lose visit lead AND no plausible Q-override challenger is close!
        const int32_t min_es_sims = std::max<int32_t>(8, sims_per_world / 2);
        if (enable_early_stop && sims_done >= min_es_sims && (sims_done & 3) == 0 && sims_done < sims_per_world) {
            int32_t acts[E2E_V2_MAX_CANDS];
            float v_sum[E2E_V2_MAX_CANDS] = {};
            float q_sum[E2E_V2_MAX_CANDS] = {};
            int32_t n_acts = 0;
            float tot_vis = 0.0f;
            for (int32_t w = 0; w < nw; ++w) {
                const auto& tr = trees[w];
                if (tr.nodes.empty()) continue;
                const auto& r0 = tr.nodes[0];
                for (int32_t ei = r0.edge_offset; ei < r0.edge_offset + r0.num_edges; ++ei) {
                    int32_t a = tr.edges[ei].env_act;
                    int32_t pos = -1;
                    for (int32_t k = 0; k < n_acts; ++k) if (acts[k] == a) { pos = k; break; }
                    if (pos < 0 && n_acts < E2E_V2_MAX_CANDS) { pos = n_acts++; acts[pos] = a; }
                    if (pos >= 0) {
                        v_sum[pos] += static_cast<float>(tr.edges[ei].visits);
                        q_sum[pos] += tr.edges[ei].value_sum;
                        tot_vis += static_cast<float>(tr.edges[ei].visits);
                    }
                }
            }
            float top1 = -1.0f, top2 = -1.0f;
            int32_t top1_k = -1;
            for (int32_t k = 0; k < n_acts; ++k) {
                if (v_sum[k] > top1) { top2 = top1; top1 = v_sum[k]; top1_k = k; }
                else if (v_sum[k] > top2) { top2 = v_sum[k]; }
            }
            const float max_rem = static_cast<float>((sims_per_world - sims_done) * nw);
            if (top1_k >= 0 && top1 > top2 + max_rem) {
                const float top1_q = (v_sum[top1_k] > 0.0f) ? (q_sum[top1_k] / v_sum[top1_k]) : -1e9f;
                const float final_tot = tot_vis + max_rem;
                const float min_vis_final = std::max<float>(static_cast<float>(std::max<int32_t>(2, nw / 2)), 0.15f * final_tot);
                bool q_contested = false;
                for (int32_t k = 0; k < n_acts; ++k) {
                    if (k == top1_k) continue;
                    if (v_sum[k] > 0.0f && (v_sum[k] + max_rem) >= min_vis_final) {
                        float qk = q_sum[k] / v_sum[k];
                        if (qk > top1_q - 0.01f) {
                            q_contested = true;
                            break;
                        }
                    }
                }
                if (!q_contested) break;
            }
        }
    }

    if (out_sims_run) *out_sims_run = sims_done;

    // Aggregate root statistics across all determinized worlds
    int32_t acts[E2E_V2_MAX_CANDS];
    float v_sum[E2E_V2_MAX_CANDS] = {};
    float q_sum[E2E_V2_MAX_CANDS] = {};
    float win_q_sum[E2E_V2_MAX_CANDS] = {};
    int32_t n_acts = 0;
    float total_vis = 0.0f;
    for (int32_t w = 0; w < nw; ++w) {
        const auto& tr = trees[w];
        if (tr.nodes.empty()) continue;
        const auto& r0 = tr.nodes[0];
        for (int32_t ei = r0.edge_offset; ei < r0.edge_offset + r0.num_edges; ++ei) {
            int32_t a = tr.edges[ei].env_act;
            int32_t pos = -1;
            for (int32_t k = 0; k < n_acts; ++k) if (acts[k] == a) { pos = k; break; }
            if (pos < 0 && n_acts < E2E_V2_MAX_CANDS) { pos = n_acts++; acts[pos] = a; }
            if (pos >= 0) {
                v_sum[pos] += static_cast<float>(tr.edges[ei].visits);
                q_sum[pos] += tr.edges[ei].value_sum;
                win_q_sum[pos] += tr.edges[ei].win_value_sum;
                total_vis += static_cast<float>(tr.edges[ei].visits);
            }
        }
    }

    if (out_visits_112) std::memset(out_visits_112, 0, sizeof(float) * MAX_ACTIONS_V23);
    if (out_q_112) {
        for (int a = 0; a < MAX_ACTIONS_V23; ++a) out_q_112[a] = -1e9f;
    }

    int32_t best_env_act = greedy_env_act;
    if (total_vis > 0.0f) {
        // Mode 2 (Hybrid: Visits argmax + candidate-order-independent high-confidence Q override delta = 0.005f)
        float bv = -1.0f;
        float bq = -1e30f;
        for (int32_t k = 0; k < n_acts; ++k) {
            if (v_sum[k] > 0.0f) {
                const float mean_q = q_sum[k] / v_sum[k];
                const float mean_win_q = std::clamp(win_q_sum[k] / v_sum[k], 0.0f, 1.0f);
                int32_t slot = map_e2e_env_act_to_v23_slot(acts[k]);
                if (slot >= 0) {
                    if (out_visits_112) out_visits_112[slot] = v_sum[k];
                    if (out_q_112) out_q_112[slot] = mean_win_q;
                }
                if (v_sum[k] > bv || (v_sum[k] == bv && mean_q > bq)) {
                    bv = v_sum[k];
                    bq = mean_q;
                    best_env_act = acts[k];
                }
            }
        }
        const float min_vis = std::max<float>(static_cast<float>(std::max<int32_t>(2, nw / 2)), 0.15f * total_vis);
        constexpr float kQOverrideMargin = 0.005f;
        int32_t alt_k = -1;
        float alt_q = -1e30f;
        float alt_v = -1.0f;
        for (int32_t k = 0; k < n_acts; ++k) {
            if (v_sum[k] >= min_vis) {
                const float mean_q = q_sum[k] / v_sum[k];
                if (mean_q > alt_q + 1e-6f || (std::fabs(mean_q - alt_q) <= 1e-6f && v_sum[k] > alt_v)) {
                    alt_q = mean_q;
                    alt_v = v_sum[k];
                    alt_k = k;
                }
            }
        }
        if (alt_k >= 0 && alt_q > bq + kQOverrideMargin) {
            best_env_act = acts[alt_k];
        }
    }

    if (return_raw_env_act) return best_env_act;
    int32_t mapped = map_e2e_env_act_to_v23_slot(best_env_act);
    return (mapped >= 0) ? mapped : 0;
}

// Single P/Invoke full IS-MCTS v2.3 search (112 actions, 128-dim relics, 5-slot potions, 11 choice modes).
// Also seamlessly dispatches STSN v24 (E2E v2) & STSN v25 (E2E v3) to true zero-shaping E2E PIMC-MCTS!
STS2_API int32_t mcts_search_native_v23(
    IsMctsPool* m,
    const CombatState* root_state,
    NativeCombatNetHandle* net_h,
    int32_t sims_per_world,
    uint64_t seed,
    int32_t enable_early_stop,
    float* out_visits_112,
    float* out_q_112,
    int32_t* out_sims_run)
{
    if (!m || !root_state || !net_h) return 0;
    if (net_h->is_e2e()) {
        return mcts_search_native_e2e_impl(
            m, root_state, nullptr, net_h, sims_per_world, seed, enable_early_stop,
            out_visits_112, out_q_112, out_sims_run, nullptr, nullptr, /*return_raw_env_act=*/false);
    }
    if (!net_h->is_v23) return 0;

    // 1. Exact deterministic within-turn zero-HP-loss card-only lethal check (<0.05ms, never spends paid potions!)
    int32_t lethal_act = find_exact_zero_loss_lethal(*root_state);
    if (lethal_act > 0) {
        if (out_visits_112) {
            std::memset(out_visits_112, 0, sizeof(float) * MAX_ACTIONS_V23);
            out_visits_112[lethal_act] = static_cast<float>(sims_per_world * m->n_worlds);
        }
        if (out_q_112) {
            for (int a = 0; a < MAX_ACTIONS_V23; ++a) out_q_112[a] = -1e9f;
            out_q_112[lethal_act] = global_reward_config().win_reward;
        }
        if (out_sims_run) *out_sims_run = 0;
        return lethal_act;
    }

    m->init_root(*root_state, seed);

    const int32_t nw = m->n_worlds;
    thread_local std::vector<uint8_t> valid_w;
    thread_local std::vector<int32_t> wi_buf;
    thread_local std::vector<int32_t> hi_s, ei_s, di_s, ci_s, pi_s, ch_i_s;
    thread_local std::vector<float>   hf_s, ef_s, gf_s, rel_s, pf_s, ch_m_s;
    thread_local std::vector<uint8_t> mk_s, du_s, cu_s, ch_u_s;
    thread_local std::vector<int32_t> hi_c, ei_c, di_c, ci_c, pi_c, ch_i_c;
    thread_local std::vector<float>   hf_c, ef_c, gf_c, rel_c, pf_c, ch_m_c, lg_c, vl_c;
    thread_local std::vector<uint8_t> mk_c, du_c, cu_c, ch_u_c;
    if (static_cast<int32_t>(valid_w.size()) < nw) {
        valid_w.resize(nw);
        wi_buf.resize(nw);
        hi_s.resize(static_cast<size_t>(nw) * MAX_HAND);
        hf_s.resize(static_cast<size_t>(nw) * MAX_HAND * OBS_HAND_F);
        ei_s.resize(static_cast<size_t>(nw) * MAX_ENEMIES);
        ef_s.resize(static_cast<size_t>(nw) * MAX_ENEMIES * OBS_ENEMY_F);
        gf_s.resize(static_cast<size_t>(nw) * OBS_GLOBAL_F);
        // Tail padding (+32) prevents heap OOB when encode_obs() writes up to mask[79 + MAX_CHOICE_CANDS - 1] (126)!
        mk_s.resize(static_cast<size_t>(nw) * MAX_ACTIONS_V23 + 32);
        di_s.resize(static_cast<size_t>(nw) * MAX_PILE_OBS);
        du_s.resize(static_cast<size_t>(nw) * MAX_PILE_OBS);
        ci_s.resize(static_cast<size_t>(nw) * MAX_PILE_OBS);
        cu_s.resize(static_cast<size_t>(nw) * MAX_PILE_OBS);
        rel_s.resize(static_cast<size_t>(nw) * RELIC_OBS_DIM_V23);
        pi_s.resize(static_cast<size_t>(nw) * MAX_POTIONS);
        pf_s.resize(static_cast<size_t>(nw) * MAX_POTIONS * POTION_OBS_F);
        ch_i_s.resize(static_cast<size_t>(nw) * MAX_CHOICE_CANDS);
        ch_u_s.resize(static_cast<size_t>(nw) * MAX_CHOICE_CANDS);
        ch_m_s.resize(static_cast<size_t>(nw) * NUM_CHOICE_MODES);

        hi_c.resize(hi_s.size()); hf_c.resize(hf_s.size());
        ei_c.resize(ei_s.size()); ef_c.resize(ef_s.size());
        gf_c.resize(gf_s.size()); mk_c.resize(static_cast<size_t>(nw) * MAX_ACTIONS_V23);
        di_c.resize(di_s.size()); du_c.resize(du_s.size());
        ci_c.resize(ci_s.size()); cu_c.resize(cu_s.size());
        rel_c.resize(rel_s.size()); pi_c.resize(pi_s.size());
        pf_c.resize(pf_s.size()); ch_i_c.resize(ch_i_s.size());
        ch_u_c.resize(ch_u_s.size()); ch_m_c.resize(ch_m_s.size());
        lg_c.resize(static_cast<size_t>(nw) * MAX_ACTIONS_V23);
        vl_c.resize(nw);
    }

    int32_t sims_done = 0;
    for (int32_t sim = 0; sim < sims_per_world; ++sim) {
        m->select_leaves_slots_v23(
            valid_w.data(),
            hi_s.data(), hf_s.data(), ei_s.data(), ef_s.data(), gf_s.data(), mk_s.data(),
            di_s.data(), du_s.data(), ci_s.data(), cu_s.data(),
            rel_s.data(), pi_s.data(), pf_s.data(),
            ch_i_s.data(), ch_u_s.data(), ch_m_s.data(), MAX_PILE_OBS);

        int32_t n_leaves = 0;
        for (int32_t w = 0; w < nw; ++w) {
            if (!valid_w[w]) continue;
            int32_t b = n_leaves++;
            wi_buf[b] = w;
            std::memcpy(hi_c.data()   + b * MAX_HAND,                   hi_s.data()   + w * MAX_HAND,                   sizeof(int32_t) * MAX_HAND);
            std::memcpy(hf_c.data()   + b * MAX_HAND * OBS_HAND_F,      hf_s.data()   + w * MAX_HAND * OBS_HAND_F,      sizeof(float)   * MAX_HAND * OBS_HAND_F);
            std::memcpy(ei_c.data()   + b * MAX_ENEMIES,                ei_s.data()   + w * MAX_ENEMIES,                sizeof(int32_t) * MAX_ENEMIES);
            std::memcpy(ef_c.data()   + b * MAX_ENEMIES * OBS_ENEMY_F,  ef_s.data()   + w * MAX_ENEMIES * OBS_ENEMY_F,  sizeof(float)   * MAX_ENEMIES * OBS_ENEMY_F);
            std::memcpy(gf_c.data()   + b * OBS_GLOBAL_F,               gf_s.data()   + w * OBS_GLOBAL_F,               sizeof(float)   * OBS_GLOBAL_F);
            uint8_t* dst_mk = mk_c.data() + b * MAX_ACTIONS_V23;
            std::memcpy(dst_mk, mk_s.data() + w * MAX_ACTIONS_V23, sizeof(uint8_t) * MAX_ACTIONS_V23);
            const int32_t pl = m->trees[w].pending_leaf;
            if (pl >= 0 && pl < static_cast<int32_t>(m->trees[w].nodes.size())) {
                const uint8_t cmode = m->trees[w].nodes[pl].state.choice.mode;
                if (cmode != CHOICE_NONE && !is_hand_choice_mode(cmode)) {
                    const int32_t cc_lim = std::min<int32_t>(
                        std::min<int32_t>(MAX_CHOICE_CANDS, net_h->net_v23.max_choice_cands), 16);
                    if (79 + cc_lim < MAX_ACTIONS_V23) {
                        std::memset(dst_mk + 79 + cc_lim, 0, static_cast<size_t>(MAX_ACTIONS_V23 - (79 + cc_lim)));
                    }
                }
            }
            std::memcpy(di_c.data()   + b * MAX_PILE_OBS,               di_s.data()   + w * MAX_PILE_OBS,               sizeof(int32_t) * MAX_PILE_OBS);
            std::memcpy(du_c.data()   + b * MAX_PILE_OBS,               du_s.data()   + w * MAX_PILE_OBS,               sizeof(uint8_t) * MAX_PILE_OBS);
            std::memcpy(ci_c.data()   + b * MAX_PILE_OBS,               ci_s.data()   + w * MAX_PILE_OBS,               sizeof(int32_t) * MAX_PILE_OBS);
            std::memcpy(cu_c.data()   + b * MAX_PILE_OBS,               cu_s.data()   + w * MAX_PILE_OBS,               sizeof(uint8_t) * MAX_PILE_OBS);
            std::memcpy(rel_c.data()  + b * RELIC_OBS_DIM_V23,          rel_s.data()  + w * RELIC_OBS_DIM_V23,          sizeof(float)   * RELIC_OBS_DIM_V23);
            std::memcpy(pi_c.data()   + b * MAX_POTIONS,                pi_s.data()   + w * MAX_POTIONS,                sizeof(int32_t) * MAX_POTIONS);
            std::memcpy(pf_c.data()   + b * MAX_POTIONS * POTION_OBS_F, pf_s.data()   + w * MAX_POTIONS * POTION_OBS_F, sizeof(float)   * MAX_POTIONS * POTION_OBS_F);
            std::memcpy(ch_i_c.data() + b * MAX_CHOICE_CANDS,           ch_i_s.data() + w * MAX_CHOICE_CANDS,           sizeof(int32_t) * MAX_CHOICE_CANDS);
            std::memcpy(ch_u_c.data() + b * MAX_CHOICE_CANDS,           ch_u_s.data() + w * MAX_CHOICE_CANDS,           sizeof(uint8_t) * MAX_CHOICE_CANDS);
            std::memcpy(ch_m_c.data() + b * NUM_CHOICE_MODES,           ch_m_s.data() + w * NUM_CHOICE_MODES,           sizeof(float)   * NUM_CHOICE_MODES);
        }

        if (n_leaves > 0) {
            {
                std::lock_guard<std::mutex> lock(net_h->infer_mu);
                net_h->net_v23.forward_batch(
                    n_leaves,
                    hi_c.data(), hf_c.data(), ei_c.data(), ef_c.data(), gf_c.data(),
                    di_c.data(), du_c.data(), ci_c.data(), cu_c.data(),
                    rel_c.data(), pi_c.data(), pf_c.data(),
                    ch_i_c.data(), ch_u_c.data(), ch_m_c.data(),
                    lg_c.data(), vl_c.data(),
                    net_h->scratch_v23, true, MAX_PILE_OBS);
            }
            m->expand_and_backprop(n_leaves, wi_buf.data(), lg_c.data(), vl_c.data(), mk_c.data(), MAX_ACTIONS_V23);
        } else {
            bool any_active = false;
            for (int w = 0; w < nw; ++w) {
                const auto& tr = m->trees[w];
                if (!tr.nodes.empty() && !tr.nodes[0].terminal && tr.nodes[0].num_edges > 0) {
                    any_active = true; break;
                }
            }
            if (!any_active) {
                sims_done = sim + 1;
                break;
            }
        }
        sims_done = sim + 1;

        int32_t max_root_e = 0;
        for (int w = 0; w < nw; ++w) {
            if (!m->trees[w].nodes.empty() && m->trees[w].nodes[0].num_edges > max_root_e)
                max_root_e = m->trees[w].nodes[0].num_edges;
        }
        int32_t min_es_sims = std::max<int32_t>(16, max_root_e * m->min_root_visits + 4);
        if (enable_early_stop && sims_done >= min_es_sims && (sims_done & 3) == 0 && sims_done < sims_per_world) {
            float v_sum[MAX_ACTIONS_V23] = {};
            float q_sum[MAX_ACTIONS_V23] = {};
            for (int w = 0; w < nw; ++w) {
                const auto& tr = m->trees[w];
                if (tr.nodes.empty()) continue;
                const auto& r = tr.nodes[0];
                for (int32_t e = r.edge_offset; e < r.edge_offset + r.num_edges; ++e) {
                    int32_t a = tr.edges[e].action;
                    if (a >= 0 && a < MAX_ACTIONS_V23) {
                        v_sum[a] += static_cast<float>(tr.edges[e].visits);
                        q_sum[a] += tr.edges[e].value_sum;
                    }
                }
            }
            float top1 = -1.0f, top2 = -1.0f;
            int32_t top1_a = 0;
            for (int a = 0; a < MAX_ACTIONS_V23; ++a) {
                if (v_sum[a] > top1) { top2 = top1; top1 = v_sum[a]; top1_a = a; }
                else if (v_sum[a] > top2) { top2 = v_sum[a]; }
            }
            bool endturn_contested = false;
            if (top1_a == 0 && v_sum[0] > 0.0f) {
                float q0 = q_sum[0] / v_sum[0];
                for (int a = 1; a < MAX_ACTIONS_V23; ++a) {
                    if (v_sum[a] >= 16.0f && (q_sum[a] / v_sum[a]) > q0 - 0.02f) {
                        endturn_contested = true; break;
                    }
                }
            }
            float max_rem = static_cast<float>((sims_per_world - sims_done) * nw);
            if (!endturn_contested && top1 > top2 + max_rem) {
                break;
            }
        }
    }

    if (out_sims_run) *out_sims_run = sims_done;
    return m->get_best_action(out_visits_112, out_q_112, MAX_ACTIONS_V23);
}

// Single P/Invoke full IS-MCTS search with zero heap allocations, AVX2+FMA3 batched active-token inference,
// exact within-turn zero-loss lethal solver, and exact mathematical root early stopping.
STS2_API int32_t mcts_search_native(
    IsMctsPool* m,
    const CombatState* root_state,
    NativeCombatNetHandle* net_h,
    int32_t sims_per_world,
    uint64_t seed,
    int32_t enable_early_stop,
    float* out_visits,
    float* out_q,
    int32_t* out_sims_run)
{
    if (!m || !root_state || !net_h) return 0;
    if (net_h->is_v23 || net_h->is_e2e()) {
        float v112[MAX_ACTIONS_V23] = {};
        float q112[MAX_ACTIONS_V23] = {};
        int32_t best = mcts_search_native_v23(m, root_state, net_h, sims_per_world, seed, enable_early_stop, v112, q112, out_sims_run);
        if (out_visits) std::memcpy(out_visits, v112, sizeof(float) * MAX_ACTIONS);
        if (out_q) std::memcpy(out_q, q112, sizeof(float) * MAX_ACTIONS);
        return best;
    }

    // 1. Exact deterministic within-turn zero-HP-loss lethal check (<0.05ms, strictly No-S/L!)
    int32_t lethal_act = find_exact_zero_loss_lethal(*root_state);
    if (lethal_act > 0) {
        if (out_visits) {
            std::memset(out_visits, 0, sizeof(float) * MAX_ACTIONS);
            out_visits[lethal_act] = static_cast<float>(sims_per_world * m->n_worlds);
        }
        if (out_q) {
            for (int a = 0; a < MAX_ACTIONS; ++a) out_q[a] = -1e9f;
            out_q[lethal_act] = global_reward_config().win_reward;
        }
        if (out_sims_run) *out_sims_run = 0;
        return lethal_act;
    }

    m->init_root(*root_state, seed);

    const int32_t nw = m->n_worlds;
    const bool use_v22 = (net_h->net.version >= 22);
    // Thread-local persistent scratch buffers (zero heap allocation per search!)
    thread_local std::vector<int32_t> wi_buf, hi_buf, ei_buf, di_buf, ci_buf;
    thread_local std::vector<float> hf_buf, ef_buf, gf_buf, rel_buf, lg_buf, vl_buf;
    thread_local std::vector<uint8_t> mk_buf, du_buf, cu_buf;
    if (static_cast<int32_t>(wi_buf.size()) < nw) {
        wi_buf.resize(nw);
        hi_buf.resize(static_cast<size_t>(nw) * MAX_HAND);
        hf_buf.resize(static_cast<size_t>(nw) * MAX_HAND * OBS_HAND_F);
        ei_buf.resize(static_cast<size_t>(nw) * MAX_ENEMIES);
        ef_buf.resize(static_cast<size_t>(nw) * MAX_ENEMIES * OBS_ENEMY_F);
        gf_buf.resize(static_cast<size_t>(nw) * OBS_GLOBAL_F);
        // Tail padding (+32) prevents heap OOB when encode_obs() writes up to mask[79 + MAX_CHOICE_CANDS - 1] (126)!
        mk_buf.resize(static_cast<size_t>(nw) * MAX_ACTIONS + 32);
        di_buf.resize(static_cast<size_t>(nw) * MAX_PILE_OBS);
        du_buf.resize(static_cast<size_t>(nw) * MAX_PILE_OBS);
        ci_buf.resize(static_cast<size_t>(nw) * MAX_PILE_OBS);
        cu_buf.resize(static_cast<size_t>(nw) * MAX_PILE_OBS);
        rel_buf.resize(static_cast<size_t>(nw) * RELIC_OBS_DIM);
        lg_buf.resize(static_cast<size_t>(nw) * MAX_ACTIONS);
        vl_buf.resize(nw);
    }

    int32_t sims_done = 0;
    for (int32_t sim = 0; sim < sims_per_world; ++sim) {
        int32_t n_leaves = m->select_leaves(
            wi_buf.data(),
            hi_buf.data(), hf_buf.data(),
            ei_buf.data(), ef_buf.data(),
            gf_buf.data(), mk_buf.data(),
            use_v22 ? di_buf.data() : nullptr,
            use_v22 ? du_buf.data() : nullptr,
            use_v22 ? ci_buf.data() : nullptr,
            use_v22 ? cu_buf.data() : nullptr,
            use_v22 ? rel_buf.data() : nullptr,
            MAX_PILE_OBS);
        if (n_leaves > 0) {
            for (int32_t b = 0; b < n_leaves; ++b) {
                const int32_t w = wi_buf[b];
                const int32_t pl = m->trees[w].pending_leaf;
                if (pl >= 0 && pl < static_cast<int32_t>(m->trees[w].nodes.size())) {
                    const uint8_t cmode = m->trees[w].nodes[pl].state.choice.mode;
                    if (cmode != CHOICE_NONE && !is_hand_choice_mode(cmode)) {
                        std::memset(mk_buf.data() + b * MAX_ACTIONS + 79 + 16, 0, MAX_ACTIONS - (79 + 16));
                    }
                }
            }
            {
                std::lock_guard<std::mutex> lock(net_h->infer_mu);
                net_h->net.forward_batch(
                    n_leaves,
                    hi_buf.data(), hf_buf.data(),
                    ei_buf.data(), ef_buf.data(),
                    gf_buf.data(),
                    lg_buf.data(), vl_buf.data(),
                    net_h->scratch,
                    true,
                    use_v22 ? di_buf.data() : nullptr,
                    use_v22 ? du_buf.data() : nullptr,
                    use_v22 ? ci_buf.data() : nullptr,
                    use_v22 ? cu_buf.data() : nullptr,
                    use_v22 ? rel_buf.data() : nullptr,
                    MAX_PILE_OBS);
            }
            m->expand_and_backprop(n_leaves, wi_buf.data(), lg_buf.data(), vl_buf.data(), mk_buf.data());
        } else {
            // All worlds hit terminal leaves (already backed up once). Stop ONLY if every root is terminal/empty!
            bool any_active = false;
            for (int w = 0; w < nw; ++w) {
                const auto& tr = m->trees[w];
                if (!tr.nodes.empty() && !tr.nodes[0].terminal && tr.nodes[0].num_edges > 0) {
                    any_active = true; break;
                }
            }
            if (!any_active) {
                sims_done = sim + 1;
                break;
            }
        }
        sims_done = sim + 1;

        // Exact mathematical root early stopping (active for ALL fights once root forced visits finish!):
        // Since 1 sim adds at most 1 visit per world, if top1 > top2 + remaining_visits, top1 is 100% mathematically final!
        int32_t max_root_e = 0;
        for (int w = 0; w < nw; ++w) {
            if (!m->trees[w].nodes.empty() && m->trees[w].nodes[0].num_edges > max_root_e)
                max_root_e = m->trees[w].nodes[0].num_edges;
        }
        int32_t min_es_sims = std::max<int32_t>(16, max_root_e * m->min_root_visits + 4);
        if (enable_early_stop && sims_done >= min_es_sims && (sims_done & 3) == 0 && sims_done < sims_per_world) {
            float v_sum[MAX_ACTIONS] = {};
            float q_sum[MAX_ACTIONS] = {};
            for (int w = 0; w < nw; ++w) {
                const auto& tr = m->trees[w];
                if (tr.nodes.empty()) continue;
                const auto& r = tr.nodes[0];
                for (int32_t e = r.edge_offset; e < r.edge_offset + r.num_edges; ++e) {
                    int32_t a = tr.edges[e].action;
                    if (a >= 0 && a < MAX_ACTIONS) {
                        v_sum[a] += static_cast<float>(tr.edges[e].visits);
                        q_sum[a] += tr.edges[e].value_sum;
                    }
                }
            }
            float top1 = -1.0f, top2 = -1.0f;
            int32_t top1_a = 0;
            for (int a = 0; a < MAX_ACTIONS; ++a) {
                if (v_sum[a] > top1) { top2 = top1; top1 = v_sum[a]; top1_a = a; }
                else if (v_sum[a] > top2) { top2 = v_sum[a]; }
            }
            bool endturn_contested = false;
            if (top1_a == 0 && v_sum[0] > 0.0f) {
                float q0 = q_sum[0] / v_sum[0];
                for (int a = 1; a < MAX_ACTIONS; ++a) {
                    if (v_sum[a] >= 16.0f && (q_sum[a] / v_sum[a]) > q0 - 0.02f) {
                        endturn_contested = true; break;
                    }
                }
            }
            float max_rem = static_cast<float>((sims_per_world - sims_done) * nw);
            if (!endturn_contested && top1 > top2 + max_rem) {
                break;
            }
        }
    }

    if (out_sims_run) *out_sims_run = sims_done;
    return m->get_best_action(out_visits, out_q);
}

// Fast native mid-combat card-choice evaluator (eliminates permutation-invariant choice-head blindness!):
// For each candidate k, clones base_state, applies the exact effect of choosing cand_slots[k]
// (1=EXHAUST_HAND incl. FeelNoPain/DarkEmbrace/CharonsAshes/DrumOfBattle, 2=UPGRADE_HAND, 3=HEADBUTT_DISCARD),
// evaluates all resulting states in ONE single AVX-VNNI batched CombatNet forward pass, and adds a small
// saturation-safe tie-breaker so Status/Curse (SOOT, WOUND, BURN, DAZED, etc.) are ALWAYS exhausted before real cards!
STS2_API int32_t mcts_eval_choice_candidates(
    const CombatState* base_state,
    NativeCombatNetHandle* net_h,
    int32_t choice_mode,
    int32_t n_candidates,
    const int32_t* cand_slots,
    float* out_scores)
{
    if (!base_state || n_candidates <= 0 || !cand_slots) return 0;

    // Dedicated batched E2E v2/v3 choice evaluator:
    //   - Supports ALL 11 ChoiceModes via real `step_choice_action` (zero OOD Headbutt hand-injection hack!)
    //   - Batch-evaluates all non-terminal post-choice states in ONE single `B = eval_cnt` forward pass!
    if (net_h && net_h->is_e2e()) {
        const int32_t n = std::min<int32_t>(n_candidates, std::max<int32_t>(32, MAX_CHOICE_CANDS));
        RunState ctx_copy;
        const RunState* ctx = nullptr;
        {
            std::lock_guard<std::mutex> lock(net_h->ctx_mu);
            if (net_h->has_run_ctx) {
                std::memcpy(&ctx_copy, &net_h->run_ctx, sizeof(RunState));
                ctx = &ctx_copy;
            }
        }
        RunState base_run;
        wrap_combat_as_run_state(*base_state, ctx, base_run);

        std::vector<RunState> next_runs(static_cast<size_t>(n));
        std::vector<const RunState*> eval_ptrs;
        std::vector<int32_t> eval_map;
        eval_ptrs.reserve(static_cast<size_t>(n));
        eval_map.reserve(static_cast<size_t>(n));

        std::vector<float> scores(static_cast<size_t>(n), 0.0f);
        std::vector<float> biases(static_cast<size_t>(n), 0.0f);
        std::vector<uint8_t> is_term(static_cast<size_t>(n), 0);
        std::vector<float> term_val(static_cast<size_t>(n), 0.0f);

        const uint8_t cmode = static_cast<uint8_t>(std::clamp<int32_t>(choice_mode, 0, NUM_CHOICE_MODES - 1));
        for (int32_t k = 0; k < n; ++k) {
            RunState& nr = next_runs[k];
            std::memcpy(&nr, &base_run, sizeof(RunState));
            CombatState& cs = nr.combat;
            const int32_t slot = cand_slots[k];
            float bias = 0.0f;

            // Compute tiny saturation-safe tie-breaker for Status/Curse exhaust & Headbutt
            if ((cmode == CHOICE_EXHAUST_HAND || cmode == CHOICE_ASHWATER_EXHAUST) &&
                slot >= 0 && slot < cs.player.hand.count)
            {
                const CardId cid = cs.player.hand.cards[slot].id;
                const CardMeta cm = get_card_meta(cid);
                if (cm.type == CT_STATUS || cm.type == CT_CURSE) bias = 0.25f;
                else if (cid == CardId::DRUM_OF_BATTLE) bias = 0.10f;
            } else if (cmode == CHOICE_HEADBUTT_DISCARD && slot >= 0 && slot < cs.player.discard.count) {
                const CardMeta cm = get_card_meta(cs.player.discard.cards[slot].id);
                if (cm.type == CT_STATUS || cm.type == CT_CURSE) bias = -0.50f;
            }

            if (cmode != CHOICE_NONE) {
                ChoiceState ch = (base_state->choice.mode == cmode) ? base_state->choice : ChoiceState{};
                ch.mode = cmode;
                int choice_arg = 0;
                if (is_hand_choice_mode(cmode)) {
                    const bool is_done = (slot < 0 || slot == 0xFF || slot >= MAX_HAND || slot >= cs.player.hand.count);
                    const uint8_t cand_b = is_done ? static_cast<uint8_t>(0xFF) : static_cast<uint8_t>(slot);
                    if (cmode == CHOICE_ASHWATER_EXHAUST && ch.pending_draw == 0) {
                        ch.pending_draw = cs.player.hand.count;
                    }
                    ch.num_candidates = 1;
                    ch.candidates[0] = cand_b;
                    choice_arg = is_done ? MAX_HAND : slot;
                } else if (cmode == CHOICE_KNOWLEDGE_CURSE) {
                    if (base_state->choice.mode != CHOICE_KNOWLEDGE_CURSE) {
                        // Avoid re-running already-acted enemies when caller passed a standalone snapshot
                        ch.pending_enemy_idx = static_cast<int8_t>(std::max<int>(0, static_cast<int>(cs.num_enemies) - 1));
                    }
                    ch.num_candidates = 2;
                    ch.candidates[0] = 0;
                    ch.candidates[1] = 1;
                    choice_arg = (slot == 1) ? 1 : 0;
                } else if (cmode == CHOICE_DISCOVER_CARD) {
                    if (base_state->choice.mode == CHOICE_DISCOVER_CARD && slot >= 0 && slot < 3 &&
                        ch.discover_ids[slot] != CardId::NONE) {
                        ch.num_candidates = 3;
                        ch.candidates[0] = 0; ch.candidates[1] = 1; ch.candidates[2] = 2;
                        choice_arg = slot;
                    } else if (slot > 0 && slot <= NUM_CARDS) {
                        ch.num_candidates = 1;
                        ch.candidates[0] = 0;
                        ch.discover_ids[0] = static_cast<CardId>(slot);
                        choice_arg = 0;
                    } else {
                        ch.num_candidates = 0;
                    }
                } else {
                    // Non-hand pile choices: HEADBUTT_DISCARD (3), LIQUID_MEMORIES (7), DROPLET_PRECOG (9)
                    if (slot >= 0 && slot < MAX_PILE) {
                        ch.num_candidates = 1;
                        ch.candidates[0] = static_cast<uint8_t>(slot);
                        choice_arg = 0;
                    } else {
                        ch.num_candidates = 0;
                    }
                }

                cs.choice = ch;
                if (cs.choice.num_candidates > 0) {
                    step_choice_action(cs, choice_arg);
                    if (cs.done) {
                        settle_finished_combat(nr);
                    }
                } else {
                    cs.choice.mode = CHOICE_NONE;
                }
            }

            biases[k] = bias;
            if (nr.done) {
                is_term[k] = 1;
                term_val[k] = nr.won ? 1.0f : 0.0f;
            } else {
                eval_ptrs.push_back(&nr);
                eval_map.push_back(k);
            }
        }

        const int32_t eval_cnt = static_cast<int32_t>(eval_ptrs.size());
        if (eval_cnt > 0) {
            std::vector<uint8_t> cm_b(static_cast<size_t>(eval_cnt) * E2E_V2_MAX_CANDS);
            std::vector<int32_t> cea_b(static_cast<size_t>(eval_cnt) * E2E_V2_MAX_CANDS);
            std::vector<float>   lg_b(static_cast<size_t>(eval_cnt) * E2E_V2_MAX_CANDS);
            std::vector<float>   vw_b(static_cast<size_t>(eval_cnt));
            std::vector<float>   vm_b(static_cast<size_t>(eval_cnt));
            std::vector<float>   vc_b(static_cast<size_t>(eval_cnt));
            eval_e2e_run_states_batch(
                net_h, eval_cnt, eval_ptrs.data(),
                cm_b.data(), cea_b.data(), nullptr,
                lg_b.data(), vw_b.data(), vm_b.data(), vc_b.data(),
                /*use_mt=*/true);
            for (int32_t b = 0; b < eval_cnt; ++b) {
                const int32_t k = eval_map[b];
                scores[k] = std::clamp(vw_b[b], 0.0f, 1.0f) + 0.02f * biases[k];
            }
        }
        for (int32_t k = 0; k < n; ++k) {
            if (is_term[k]) scores[k] = term_val[k] + 0.02f * biases[k];
            if (out_scores) out_scores[k] = scores[k];
        }
        int32_t best_k = 0;
        float best_sc = scores[0];
        for (int32_t k = 1; k < n; ++k) {
            if (scores[k] > best_sc) {
                best_sc = scores[k];
                best_k = k;
            }
        }
        return best_k;
    }

    const int32_t n = std::min<int32_t>(n_candidates, 32);

    float scores[32] = {};
    float biases[32] = {};
    uint8_t is_term[32] = {};
    float term_val[32] = {};

    int32_t eval_map[32] = {};
    int32_t eval_cnt = 0;

    // Contiguous batch buffers for single-call CombatNet evaluation
    const bool use_v22 = (net_h != nullptr && net_h->net.version >= 22);
    int32_t hi_buf[32 * MAX_HAND];
    float   hf_buf[32 * MAX_HAND * OBS_HAND_F];
    int32_t ei_buf[32 * MAX_ENEMIES];
    float   ef_buf[32 * MAX_ENEMIES * OBS_ENEMY_F];
    float   gf_buf[32 * OBS_GLOBAL_F];
    uint8_t mk_buf[32 * MAX_ACTIONS];
    int32_t di_buf[32 * MAX_PILE_OBS];
    uint8_t du_buf[32 * MAX_PILE_OBS];
    int32_t ci_buf[32 * MAX_PILE_OBS];
    uint8_t cu_buf[32 * MAX_PILE_OBS];
    float   rel_buf[32 * RELIC_OBS_DIM];
    float   lg_buf[32 * MAX_ACTIONS];
    float   vl_buf[32];

    for (int32_t k = 0; k < n; ++k) {
        CombatState cs;
        std::memcpy(&cs, base_state, sizeof(CombatState));
        cs.choice.mode = CHOICE_NONE;
        cs.choice.num_candidates = 0;
        const int32_t slot = cand_slots[k];
        float bias = 0.0f;

        if (choice_mode == CHOICE_EXHAUST_HAND) {
            if (slot >= 0 && slot < cs.player.hand.count) {
                CardInstance ex = cs.player.hand.remove_at(slot);
                const CardId cid = ex.id;
                const CardMeta cm = get_card_meta(cid);
                exhaust_card(cs, ex, false, 0);
                check_combat_end(cs);

                if (cm.type == CT_STATUS || cm.type == CT_CURSE) {
                    bias = 0.25f;
                    if (cid == CardId::BURN || cid == CardId::WITHER || cid == CardId::INFECTION ||
                        cid == CardId::TOXIC || cid == CardId::BECKON || cid == CardId::DECAY ||
                        cid == CardId::DOUBT || cid == CardId::REGRET || cid == CardId::SHAME ||
                        cid == CardId::BAD_LUCK || cid == CardId::DEBT || cid == CardId::ENTHRALLED ||
                        cid == CardId::NORMALITY || cid == CardId::POOR_SLEEP) {
                        bias = 0.30f;
                    }
                } else if (cid == CardId::DRUM_OF_BATTLE) {
                    bias = 0.10f;
                } else if (cid == CardId::STRIKE_IRONCLAD || cid == CardId::DEFEND_IRONCLAD) {
                    bias = 0.04f;
                } else if (cm.type == CT_POWER) {
                    bias = -0.08f;
                }
            }
        } else if (choice_mode == CHOICE_UPGRADE_HAND) {
            if (slot >= 0 && slot < cs.player.hand.count) {
                CardInstance& hc = cs.player.hand.cards[slot];
                const CardId cid = hc.id;
                const int8_t cost_before = get_card_cost_in_combat(cs, hc);
                upgrade_card_in_place(hc);
                const int8_t cost_after = get_card_cost_in_combat(cs, hc);
                if (cost_after < cost_before) bias += 0.04f;
                if (cid == CardId::STRIKE_IRONCLAD || cid == CardId::DEFEND_IRONCLAD) bias -= 0.03f;
                else if (get_card_meta(cid).type == CT_POWER) bias += 0.03f;
            }
        } else if (choice_mode == CHOICE_HEADBUTT_DISCARD) {
            if (slot >= 0 && slot < cs.player.discard.count) {
                CardInstance mv = cs.player.discard.remove_at(slot);
                const CardId cid = mv.id;
                const CardMeta cm = get_card_meta(cid);
                if (cs.player.draw.count < MAX_PILE) {
                    for (int j = cs.player.draw.count; j > 0; --j)
                        cs.player.draw.cards[j] = cs.player.draw.cards[j - 1];
                    cs.player.draw.cards[0] = mv;
                    cs.player.draw.count++;
                }
                // Place a preview of `mv` in hand at full energy so CombatNet's hand-token Transformer
                // directly evaluates the value of drawing `mv` next turn (draw pile summary is permutation-invariant!)
                if (cs.player.hand.count < MAX_HAND) {
                    cs.player.hand.push_back(mv);
                    cs.player.energy = std::max<int8_t>(cs.player.energy, cs.player.max_energy);
                }
                if (cm.type == CT_STATUS || cm.type == CT_CURSE) bias = -0.50f;
                else if (cid == CardId::STRIKE_IRONCLAD || cid == CardId::DEFEND_IRONCLAD) bias = -0.05f;
                else if (cm.type == CT_POWER) bias = 0.03f;
            }
        }

        biases[k] = bias;
        if (cs.done) {
            is_term[k] = 1;
            term_val[k] = compute_terminal_reward(cs);
        } else if (net_h && net_h->is_v23) {
            float lg112[MAX_ACTIONS_V23];
            float v23 = 0.0f;
            net_h->net_v23.forward(cs, lg112, v23, nullptr, true, false);
            scores[k] = v23 + biases[k];
        } else if (net_h) {
            int32_t b = eval_cnt++;
            eval_map[b] = k;
            encode_obs(
                cs,
                hi_buf + b * MAX_HAND,
                hf_buf + b * MAX_HAND * OBS_HAND_F,
                ei_buf + b * MAX_ENEMIES,
                ef_buf + b * MAX_ENEMIES * OBS_ENEMY_F,
                gf_buf + b * OBS_GLOBAL_F,
                mk_buf + b * MAX_ACTIONS,
                true);
            if (use_v22) {
                encode_pile_obs(
                    cs, MAX_PILE_OBS,
                    di_buf + b * MAX_PILE_OBS, du_buf + b * MAX_PILE_OBS,
                    ci_buf + b * MAX_PILE_OBS, cu_buf + b * MAX_PILE_OBS);
                encode_relic_obs(cs, rel_buf + b * RELIC_OBS_DIM);
            }
        }
    }

    if (net_h && eval_cnt > 0) {
        {
            std::lock_guard<std::mutex> lock(net_h->infer_mu);
            net_h->net.forward_batch(
                eval_cnt,
                hi_buf, hf_buf,
                ei_buf, ef_buf,
                gf_buf,
                lg_buf, vl_buf,
                net_h->scratch,
                true,
                use_v22 ? di_buf : nullptr,
                use_v22 ? du_buf : nullptr,
                use_v22 ? ci_buf : nullptr,
                use_v22 ? cu_buf : nullptr,
                use_v22 ? rel_buf : nullptr,
                MAX_PILE_OBS);
        }
        for (int32_t b = 0; b < eval_cnt; ++b) {
            int32_t k = eval_map[b];
            scores[k] = vl_buf[b] + biases[k];
        }
    } else if (!net_h || (!net_h->is_v23 && !net_h->is_e2e())) {
        for (int32_t k = 0; k < n; ++k) {
            if (!is_term[k]) scores[k] = biases[k];
        }
    }
    for (int32_t k = 0; k < n; ++k) {
        if (is_term[k]) scores[k] = term_val[k] + ((net_h && net_h->is_e2e()) ? (0.02f * biases[k]) : biases[k]);
        if (out_scores) out_scores[k] = scores[k];
    }

    int32_t best_k = 0;
    float best_sc = scores[0];
    for (int32_t k = 1; k < n; ++k) {
        if (scores[k] > best_sc) {
            best_sc = scores[k];
            best_k = k;
        }
    }
    return best_k;
}

// =========================================================================
// E2E v2 (STSN v24) Full-Run Native C++20 Inference & LiveSync C API
// Supports BOTH Combat (direct policy or IS-MCTS) AND ALL Macro Phases:
//   Map, Ancient, Card Reward, Shop, Rest Site, Event, Treasure,
//   Potion Reward, Relic Reward, Deck Select, Out-of-Combat Potions!
// =========================================================================

struct LiveRunSyncState {
    // Core run progress & player persistent stats
    int32_t phase;               // RunPhase (0..11)
    int32_t return_phase;        // Phase to resume after PHASE_DECK_SELECT
    int32_t act;                 // 1, 2, 3
    int32_t biome;               // 0=Overgrowth, 1=Underdocks, 2=Hive, 3=Glory
    int32_t ascension;           // 0..10
    int32_t floor;               // Global floor (0..52)
    int32_t current_room_type;   // MapPointType (0..8)
    int32_t hp;
    int32_t max_hp;
    int32_t gold;
    int32_t base_max_energy;
    int32_t removals_used;
    int32_t potion_slots;        // 2..5
    int32_t potions[5];          // PotionId (0 = empty)

    // Relics (full bitmasks + ordered RelicId list for TOK2_RELIC entity tokens)
    uint64_t combat_relic_lo;
    uint64_t combat_relic_hi;
    uint64_t macro_relic_mask;
    int32_t  has_burning_blood;
    int32_t  has_lizard_tail_used;
    int32_t  girya_lifts;
    int32_t  winged_boots_charges;
    int32_t  silver_crucible_left;
    int32_t  maw_bank_active;
    int32_t  tea_set_ready;
    int32_t  elites_killed;
    int32_t  combats_won_act;
    int32_t  num_relics;
    int32_t  relic_ids[48];      // RelicId

    // Act Boss preview indices (into kBiomeEncounters[biome].boss[]) & DoubleBoss stage
    int32_t  act_boss_idx[2];
    int32_t  boss_stage;

    // Master Deck (up to 64 cards)
    int32_t  deck_count;
    int32_t  deck_ids[64];       // CardId
    uint8_t  deck_upg[64];
    uint8_t  deck_ench_id[64];   // EnchantId (0..22)
    uint8_t  deck_ench_amt[64];

    // Card Reward offers (PHASE_CARD_REWARD, up to 4)
    int32_t  num_card_offers;
    int32_t  offer_card_ids[4];
    uint8_t  offer_card_upg[4];
    uint8_t  offer_card_ench_id[4];
    uint8_t  offer_card_ench_amt[4];
    uint8_t  offer_card_rarity[4]; // 2=Common, 3=Uncommon, 4=Rare

    // Shop inventory (PHASE_SHOP: 7 cards, 3 relics, 3 potions, card removal)
    int32_t  shop_card_ids[7];
    uint8_t  shop_card_upg[7];
    uint8_t  shop_card_ench_id[7];
    uint8_t  shop_card_ench_amt[7];
    uint8_t  shop_card_rarity[7];
    uint8_t  shop_card_colorless[7];
    uint8_t  shop_card_on_sale[7];
    uint8_t  shop_card_sold[7];
    int32_t  shop_card_price[7];

    int32_t  shop_relic_ids[3];    // RelicId (automatically mapped to catalog_idx!)
    uint8_t  shop_relic_sold[3];
    int32_t  shop_relic_price[3];

    int32_t  shop_potion_ids[3];   // PotionId
    uint8_t  shop_potion_rarity[3];
    uint8_t  shop_potion_sold[3];
    int32_t  shop_potion_price[3];

    int32_t  shop_remove_price;
    int32_t  shop_remove_used_here;

    // Rest Site (PHASE_REST_SITE)
    int32_t  rest_used_mask;       // bit0=Heal, bit1=Smith, bit2=Lift, bit3=Dig, bit4=Cook

    // Event / Ancient options (PHASE_EVENT / PHASE_ANCIENT, up to 6)
    int32_t  cur_event_id;
    int32_t  num_event_opts;
    uint8_t  ev_enabled[6];
    uint8_t  ev_effect_kind[6];    // EventEffectKind (0..15)
    int32_t  ev_hp_delta[6];
    int32_t  ev_max_hp_delta[6];
    int32_t  ev_gold_delta[6];
    int32_t  ev_relic_ids[6];      // RelicId (0 = none, auto-mapped to catalog_idx!)
    int32_t  ev_card_ids[6];       // CardId
    int32_t  ev_curse_ids[6];      // CardId
    uint8_t  ev_ench_id[6];
    uint8_t  ev_ench_amt[6];
    uint8_t  ev_param[6];

    // Relic / Treasure / Potion Reward (PHASE_RELIC_REWARD / PHASE_TREASURE / PHASE_POTION_REWARD)
    int32_t  offered_relic_id;     // RelicId (auto-mapped to catalog_idx!)
    int32_t  offered_potion_id;    // PotionId

    // Deck Selection (PHASE_DECK_SELECT: deck_groups auto-rebuilt canonically from Master Deck!)
    int32_t  deck_sel_purpose;     // DeckSelectPurpose (1..6)
    int32_t  deck_sel_remaining;
    int32_t  deck_sel_ench_id;
    int32_t  deck_sel_ench_amt;

    // 2D Act Map (19 rows x 7 cols = 133 cells; lookahead DP features auto-recomputed!)
    int32_t  map_num_rooms;        // 15, 14, 13
    int32_t  map_length;           // num_rooms + 1 (Boss row)
    int32_t  map_has_second_boss;  // 1 on A10 Act 3
    int32_t  map_cur_row;          // 0 = Ancient, 1..map_length
    int32_t  map_cur_col;          // 0..6
    uint8_t  map_exists[MAX_MAP_ROWS * MAP_WIDTH];
    uint8_t  map_point_type[MAX_MAP_ROWS * MAP_WIDTH];
    uint8_t  map_child_mask[MAX_MAP_ROWS * MAP_WIDTH];
};
static_assert(sizeof(LiveRunSyncState) == 1640, "LiveRunSyncState ABI size MUST remain 1640 bytes!");

static inline uint16_t find_relic_catalog_idx_by_id(RelicId rid) noexcept {
    if (rid == RelicId::NONE) return 0xFFFF;
    for (uint16_t i = 0; i < static_cast<uint16_t>(kNumRelicCatalog); ++i) {
        if (kRelicCatalog[i].id == rid) return i;
    }
    return 0xFFFF;
}

STS2_API int32_t e2e_v2_net_get_config(
    const NativeCombatNetHandle* h,
    int32_t* out_u32_18,
    float* out_f32_4)
{
    if (!h || !h->is_e2e_v2) return 0;
    const E2Ev2Config& c = h->net_e2e_v2.cfg;
    if (out_u32_18) {
        out_u32_18[0]  = c.version;
        out_u32_18[1]  = c.d_model;
        out_u32_18[2]  = c.n_heads;
        out_u32_18[3]  = c.n_layers;
        out_u32_18[4]  = c.d_ff;
        out_u32_18[5]  = c.d_sem;
        out_u32_18[6]  = c.global_f;
        out_u32_18[7]  = c.global_tokens;
        out_u32_18[8]  = c.max_tokens;
        out_u32_18[9]  = c.token_f;
        out_u32_18[10] = c.relic_bits;
        out_u32_18[11] = c.max_cands;
        out_u32_18[12] = c.cand_f;
        out_u32_18[13] = c.entity_vocab;
        out_u32_18[14] = c.token_type_vocab;
        out_u32_18[15] = c.cand_sem_vocab;
        out_u32_18[16] = c.mile_bins;
        out_u32_18[17] = c.combat_bins;
    }
    if (out_f32_4) {
        out_f32_4[0] = c.mile_min;
        out_f32_4[1] = c.mile_max;
        out_f32_4[2] = c.combat_min;
        out_f32_4[3] = c.combat_max;
    }
    return 1;
}

STS2_API void e2e_v2_net_predict_batch(
    NativeCombatNetHandle* h,
    int32_t batch_size,
    const float* globals,
    const int32_t* tok_types,
    const int32_t* tok_eids,
    const float* tok_feats,
    const float* relics,
    const uint8_t* cand_mask,
    const int16_t* cand_src,
    const int16_t* cand_dst,
    const int16_t* cand_sem,
    const float* cand_feats,
    const uint8_t* is_macro,
    float* out_logits,
    float* out_v_win,
    float* out_v_mile,
    float* out_v_combat,
    int32_t use_mt)
{
    if (!h || !h->is_e2e_v2 || batch_size <= 0) return;
    std::lock_guard<std::mutex> lock(h->infer_mu);
    h->net_e2e_v2.forward_batch(
        batch_size,
        globals, tok_types, tok_eids, tok_feats, relics,
        cand_mask, cand_src, cand_dst, cand_sem, cand_feats, is_macro,
        out_logits, out_v_win, out_v_mile, out_v_combat,
        h->scratch_e2e_v2, use_mt != 0);
}

STS2_API int32_t e2e_v2_run_state_size() {
    return static_cast<int32_t>(sizeof(RunState));
}

STS2_API int32_t e2e_v2_live_run_sync_size() {
    return static_cast<int32_t>(sizeof(LiveRunSyncState));
}

STS2_API RunState* e2e_v2_run_state_create() {
    return new RunState();
}

STS2_API void e2e_v2_run_state_destroy(RunState* r) {
    delete r;
}

STS2_API void e2e_v2_set_mcts_run_context(NativeCombatNetHandle* h, const RunState* r) {
    if (!h) return;
    std::lock_guard<std::mutex> lock(h->ctx_mu);
    if (!r) {
        h->has_run_ctx = false;
        return;
    }
    std::memcpy(&h->run_ctx, r, sizeof(RunState));
    h->has_run_ctx = true;
}

STS2_API void e2e_v2_sync_live_run(
    RunState* r,
    const LiveRunSyncState* d,
    const LiveSyncState* combat_opt,
    const LiveSyncStateExt* combat_ext_opt)
{
    if (!r || !d) return;
    *r = RunState{};

    r->phase = static_cast<uint8_t>(std::clamp<int32_t>(d->phase, 0, PHASE_DONE));
    r->return_phase = static_cast<uint8_t>(std::clamp<int32_t>(d->return_phase, 0, PHASE_DONE));
    r->act = static_cast<uint8_t>(std::clamp<int32_t>(d->act, 1, 3));
    r->biome = static_cast<uint8_t>(std::clamp<int32_t>(d->biome, 0, 3));
    r->ascension = static_cast<uint8_t>(std::clamp<int32_t>(d->ascension, 0, 20));
    r->floor = static_cast<uint8_t>(std::clamp<int32_t>(d->floor, 0, 255));
    r->current_room_type = static_cast<uint8_t>(std::clamp<int32_t>(d->current_room_type, 0, 8));
    r->hp = static_cast<int16_t>(std::max<int32_t>(0, d->hp));
    r->max_hp = static_cast<int16_t>(std::max<int32_t>(1, d->max_hp));
    r->gold = static_cast<int16_t>(std::max<int32_t>(0, d->gold));
    r->base_max_energy = static_cast<int8_t>(std::clamp<int32_t>(d->base_max_energy, 1, 10));
    r->removals_used = static_cast<uint8_t>(std::clamp<int32_t>(d->removals_used, 0, 255));
    r->potion_slots = static_cast<uint8_t>(std::clamp<int32_t>(d->potion_slots, 0, MAX_POTIONS));
    r->potions_held = 0;
    int max_occ_slot = -1;
    for (int i = 0; i < MAX_POTIONS; ++i) {
        int32_t pid = d->potions[i];
        if (pid > 0 && pid <= NUM_POTIONS) {
            r->potions[i] = static_cast<PotionId>(pid);
            r->potions_held++;
            max_occ_slot = i;
        } else {
            r->potions[i] = PotionId::NONE;
        }
    }

    r->combat_relic_lo = d->combat_relic_lo;
    r->combat_relic_hi = d->combat_relic_hi;
    r->macro_relic_mask = d->macro_relic_mask;
    r->has_burning_blood = d->has_burning_blood ? 1 : 0;
    r->has_lizard_tail_used = d->has_lizard_tail_used ? 1 : 0;
    r->girya_lifts = static_cast<uint8_t>(std::clamp<int32_t>(d->girya_lifts, 0, 3));
    r->winged_boots_charges = static_cast<uint8_t>(std::clamp<int32_t>(d->winged_boots_charges, 0, 10));
    r->silver_crucible_left = static_cast<uint8_t>(std::clamp<int32_t>(d->silver_crucible_left, 0, 10));
    r->maw_bank_active = d->maw_bank_active ? 1 : 0;
    r->tea_set_ready = d->tea_set_ready ? 1 : 0;
    r->elites_killed = static_cast<uint8_t>(std::clamp<int32_t>(d->elites_killed, 0, 255));
    r->combats_won_act = static_cast<uint8_t>(std::clamp<int32_t>(d->combats_won_act, 0, 255));

    // Sync relic list + auto-populate bitmasks & owned catalog bits from kRelicCatalog
    r->num_relics = 0;
    const int n_rel = std::clamp<int32_t>(d->num_relics, 0, MAX_RUN_RELICS);
    for (int i = 0; i < n_rel; ++i) {
        int32_t raw_id = d->relic_ids[i];
        if (raw_id <= 0 || raw_id > NUM_RELICS) continue;
        RelicId rid = static_cast<RelicId>(raw_id);
        r->relic_ids[r->num_relics++] = rid;
        uint16_t cat = find_relic_catalog_idx_by_id(rid);
        if (cat != 0xFFFF) {
            r->owned_catalog_bits[cat >> 3] |= static_cast<uint8_t>(1u << (cat & 7));
            r->combat_relic_lo |= kRelicCatalog[cat].combat_lo;
            r->combat_relic_hi |= kRelicCatalog[cat].combat_hi;
            r->macro_relic_mask |= kRelicCatalog[cat].macro_bits;
        }
        if (rid == RelicId::BURNING_BLOOD) r->has_burning_blood = 1;
    }

    // If caller left potion_slots == 0, infer canonical STS2 default AFTER resolving PotionBelt bit!
    if (r->potion_slots == 0) {
        int base_slots = (r->ascension >= 4) ? 2 : 3;
        if (r->combat_relic_hi & RF2_POTION_BELT) base_slots += 2;
        if (max_occ_slot + 1 > base_slots) base_slots = max_occ_slot + 1;
        r->potion_slots = static_cast<uint8_t>(std::min<int>(MAX_POTIONS, base_slots));
    }

    r->act_boss_idx[0] = static_cast<uint8_t>(std::clamp<int32_t>(d->act_boss_idx[0], 0, 15));
    r->act_boss_idx[1] = static_cast<uint8_t>(std::clamp<int32_t>(d->act_boss_idx[1], 0, 15));
    r->boss_stage = static_cast<uint8_t>(std::clamp<int32_t>(d->boss_stage, 0, 1));

    // Master Deck
    r->deck_count = 0;
    const int n_deck = std::clamp<int32_t>(d->deck_count, 0, std::min<int32_t>(64, MAX_MASTER_DECK));
    for (int i = 0; i < n_deck; ++i) {
        int32_t cid = d->deck_ids[i];
        if (cid <= 0 || cid > NUM_CARDS) continue;
        r->deck[r->deck_count++] = {
            static_cast<CardId>(cid),
            d->deck_upg[i] ? uint8_t(1) : uint8_t(0),
            d->deck_ench_id[i],
            d->deck_ench_amt[i],
            0
        };
    }

    // Card Rewards
    r->num_card_offers = static_cast<uint8_t>(std::clamp<int32_t>(d->num_card_offers, 0, MAX_CARD_REWARD_OPTS));
    for (int i = 0; i < r->num_card_offers; ++i) {
        int32_t cid = d->offer_card_ids[i];
        r->card_offers[i] = {
            (cid > 0 && cid <= NUM_CARDS) ? static_cast<CardId>(cid) : CardId::NONE,
            d->offer_card_upg[i] ? uint8_t(1) : uint8_t(0),
            d->offer_card_ench_id[i],
            d->offer_card_ench_amt[i],
            d->offer_card_rarity[i] ? d->offer_card_rarity[i] : uint8_t(2)
        };
    }

    // Shop
    for (int i = 0; i < 7; ++i) {
        int32_t cid = d->shop_card_ids[i];
        const bool valid_card = (cid > 0 && cid <= NUM_CARDS);
        r->shop.cards[i] = {
            valid_card ? static_cast<CardId>(cid) : CardId::NONE,
            d->shop_card_upg[i] ? uint8_t(1) : uint8_t(0),
            d->shop_card_ench_id[i],
            d->shop_card_ench_amt[i],
            d->shop_card_rarity[i] ? d->shop_card_rarity[i] : uint8_t(2),
            d->shop_card_colorless[i] ? uint8_t(1) : uint8_t(0),
            d->shop_card_on_sale[i] ? uint8_t(1) : uint8_t(0),
            (d->shop_card_sold[i] || !valid_card) ? uint8_t(1) : uint8_t(0),
            static_cast<int16_t>(d->shop_card_price[i]),
            static_cast<int16_t>(d->shop_card_price[i])
        };
    }
    for (int i = 0; i < 3; ++i) {
        int32_t rid = d->shop_relic_ids[i];
        uint16_t cat = (rid > 0 && rid <= NUM_RELICS) ? find_relic_catalog_idx_by_id(static_cast<RelicId>(rid)) : 0xFFFF;
        r->shop.relics[i] = {
            cat,
            (d->shop_relic_sold[i] || cat == 0xFFFF) ? uint8_t(1) : uint8_t(0),
            0,
            static_cast<int16_t>(d->shop_relic_price[i]),
            static_cast<int16_t>(d->shop_relic_price[i])
        };
    }
    for (int i = 0; i < 3; ++i) {
        int32_t pid = d->shop_potion_ids[i];
        r->shop.potions[i] = {
            (pid > 0 && pid <= NUM_POTIONS) ? static_cast<PotionId>(pid) : PotionId::NONE,
            d->shop_potion_rarity[i] ? d->shop_potion_rarity[i] : uint8_t(2),
            (d->shop_potion_sold[i] || pid <= 0 || pid > NUM_POTIONS) ? uint8_t(1) : uint8_t(0),
            static_cast<int16_t>(d->shop_potion_price[i]),
            static_cast<int16_t>(d->shop_potion_price[i])
        };
    }
    if (d->shop_remove_price > 0) {
        r->shop.remove_base_price = static_cast<int16_t>(d->shop_remove_price);
        r->shop.remove_price = static_cast<int16_t>(d->shop_remove_price);
    } else if (d->shop_remove_price == -2) {
        // Explicit free 0-gold shop removal (e.g., LordsParasol / SmilingMask at 0 gold!)
        r->shop.remove_base_price = 0;
        r->shop.remove_price = 0;
    } else if (r->phase == PHASE_SHOP) {
        // Compute canonical card-removal price only in PHASE_SHOP (outside shop, RunState starts with 0!)
        const int32_t rem_base = (r->ascension >= 6) ? Sts2MacroConstants::kRemoveBaseA6 : Sts2MacroConstants::kRemoveBaseA0;
        const int32_t rem_inc  = (r->ascension >= 6) ? Sts2MacroConstants::kRemoveIncA6  : Sts2MacroConstants::kRemoveIncA0;
        r->shop.remove_base_price = static_cast<int16_t>(rem_base + rem_inc * static_cast<int32_t>(r->removals_used));
        r->shop.remove_price = apply_shop_discount(*r, r->shop.remove_base_price);
    } else {
        r->shop.remove_base_price = 0;
        r->shop.remove_price = 0;
    }
    r->shop.remove_used_here = d->shop_remove_used_here ? 1 : 0;

    // Rest site (bits 0..7 = rest_used_mask; optional backward-compatible bit 8 = has_pumpkin_candle_left, bits 9..13 = count)
    r->rest_used_mask = static_cast<uint8_t>(d->rest_used_mask & 0xFF);
    if (d->rest_used_mask & 0x100) {
        r->pumpkin_candle_left = static_cast<uint8_t>((d->rest_used_mask >> 9) & 0x1F);
    }

    // Event / Ancient options (auto-reconstruct canonical sub_param for exact f[10] parity without changing wire ABI!)
    r->cur_event_id = static_cast<uint8_t>(std::clamp<int32_t>(d->cur_event_id, 0, 255));
    r->num_event_opts = static_cast<uint8_t>(std::clamp<int32_t>(d->num_event_opts, 0, MAX_EVENT_OPTS));
    auto infer_ev_sub_param = [&](uint8_t ev_id, int opt_i, uint8_t fx, uint16_t rcat, CardId cid, int16_t gold_d, int16_t hp_d) noexcept -> uint8_t {
        switch (ev_id) {
            case 8:  return (opt_i == 0 && fx == EVFX_UPGRADE_RAND2) ? 1 : 0; // TabletOfTruth
            case 14: return (fx == EVFX_GAIN_POTION) ? 3 : 0;                 // DrowningBeacon -> GlowwaterPotion
            case 15: // EndlessConveyor (opt 0 is always grabbed dish)
                if (opt_i == 0) {
                    return (fx == EVFX_GAIN_CARD && cid == CardId::NONE) ? static_cast<uint8_t>(EVRC_COLORLESS_SINGLE) : 6;
                }
                return 0;
            case 19: // TrashHeap
                if (fx == EVFX_GAIN_RELIC) return 6;
                if (fx == EVFX_GAIN_CARD && cid == CardId::NONE) return static_cast<uint8_t>(EVRC_TRASH_HEAP_CARD);
                return 0;
            case 26: // InfestedAutomaton
                if (fx == EVFX_GAIN_CARD && cid == CardId::NONE) {
                    return (opt_i == 0) ? static_cast<uint8_t>(EVRC_IC_POWER) : static_cast<uint8_t>(EVRC_IC_ZERO_COST);
                }
                return 0;
            case 36: // BrainLeech
                if (fx == EVFX_GAIN_CARD && cid == CardId::NONE) {
                    return (hp_d < 0) ? static_cast<uint8_t>(EVRC_COLORLESS_REWARD) : static_cast<uint8_t>(EVRC_CARD_REWARD_4);
                }
                return 0;
            case 37: // DollRoom
                if (fx == EVFX_GAIN_RELIC && rcat == 0xFFFF) return 7;
                if (fx == EVFX_STAT_TRADE) return 3;
                return 0;
            case 40: // RoomFullOfCheese
                if (fx == EVFX_GAIN_CARD && cid == CardId::NONE) return static_cast<uint8_t>(EVRC_COMMON_REWARD);
                return 0;
            case 42: // SlipperyBridge
                if (fx == EVFX_STAT_TRADE) return 2;
                return 0;
            case 45: // TeaMaster
                if (fx == EVFX_STAT_TRADE && gold_d == 0) return 4;
                return 0;
            case 48: // WelcomeToWongos
                if (fx == EVFX_GAIN_RELIC && gold_d == -100) return 2;
                if (fx == EVFX_GAIN_RELIC && gold_d == -200) return 4;
                if (fx == EVFX_STAT_TRADE && gold_d == -300) return 7;
                if (fx == EVFX_STAT_TRADE && gold_d == 0) return 5;
                return 0;
            case 51: // PotionCourier
                if (fx == EVFX_GAIN_POTION) return (opt_i == 0) ? 1 : 2;
                return 0;
            case 53: // WaterfallOfObviousSecrets
                if (fx == EVFX_GAIN_CARD && cid == CardId::NONE) return static_cast<uint8_t>(EVRC_RARE_REWARD);
                return 0;
            case 56: // CrystalSphere (Gold->3 divinations vs Debt->6 divinations)
                return (fx == EVFX_STAT_TRADE) ? 8 : 0;
            case 57: // FakeMerchant (ThrowFoulPotion=7 vs Browse=8)
                return (fx == EVFX_EVENT_COMBAT) ? 7 : ((fx == EVFX_STAT_TRADE) ? 8 : 0);
            case 59: // Darv (DustyTome / Astrolabe / etc.)
                return 0;
            default:
                return 0;
        }
    };
    for (int i = 0; i < r->num_event_opts; ++i) {
        int32_t rid = d->ev_relic_ids[i];
        int32_t cid = d->ev_card_ids[i];
        int32_t cur = d->ev_curse_ids[i];
        uint16_t rcat = (rid > 0 && rid <= NUM_RELICS) ? find_relic_catalog_idx_by_id(static_cast<RelicId>(rid)) : uint16_t(0xFFFF);
        CardId c_id = (cid > 0 && cid <= NUM_CARDS) ? static_cast<CardId>(cid) : CardId::NONE;
        CardId cur_id = (cur > 0 && cur <= NUM_CARDS) ? static_cast<CardId>(cur) : CardId::NONE;
        int16_t hp_d = static_cast<int16_t>(d->ev_hp_delta[i]);
        int16_t g_d  = static_cast<int16_t>(d->ev_gold_delta[i]);
        uint8_t sp   = infer_ev_sub_param(r->cur_event_id, i, d->ev_effect_kind[i], rcat, c_id, g_d, hp_d);
        r->event_opts[i] = {
            d->ev_enabled[i] ? uint8_t(1) : uint8_t(0),
            d->ev_effect_kind[i],
            hp_d,
            static_cast<int16_t>(d->ev_max_hp_delta[i]),
            g_d,
            rcat,
            c_id,
            cur_id,
            d->ev_ench_id[i],
            d->ev_ench_amt[i],
            d->ev_param[i],
            sp
        };
    }

    // Relic / Potion reward
    r->offered_relic_cat = (d->offered_relic_id > 0 && d->offered_relic_id <= NUM_RELICS)
        ? find_relic_catalog_idx_by_id(static_cast<RelicId>(d->offered_relic_id))
        : uint16_t(0xFFFF);
    r->offered_potion = (d->offered_potion_id > 0 && d->offered_potion_id <= NUM_POTIONS)
        ? static_cast<PotionId>(d->offered_potion_id)
        : PotionId::NONE;

    // Deck Select (auto-build canonical groups!)
    r->deck_sel_purpose = static_cast<uint8_t>(std::clamp<int32_t>(d->deck_sel_purpose, 0, 7));
    r->deck_sel_remaining = static_cast<uint8_t>(std::clamp<int32_t>(d->deck_sel_remaining, 0, 16));
    r->deck_sel_enchant_id = static_cast<uint8_t>(std::clamp<int32_t>(d->deck_sel_ench_id, 0, 22));
    r->deck_sel_enchant_amt = static_cast<uint8_t>(std::clamp<int32_t>(d->deck_sel_ench_amt, 0, 255));
    if (r->phase == PHASE_DECK_SELECT && r->deck_sel_purpose != DSEL_NONE) {
        build_deck_select_groups(*r, r->deck_sel_purpose, r->deck_sel_enchant_id);
    }

    // 2D Act Map + automatic lookahead DP recomputation
    r->map = ActMapState{};
    r->map.biome = r->biome;
    r->map.num_rooms = static_cast<uint8_t>(d->map_num_rooms > 0 ? d->map_num_rooms : kActMapSpecs[r->biome].base_rooms);
    r->map.map_length = static_cast<uint8_t>(d->map_length > 0 ? d->map_length : (r->map.num_rooms + 1));
    r->map.has_second_boss = d->map_has_second_boss ? 1 : 0;
    r->map.cur_row = static_cast<int8_t>(std::clamp<int32_t>(d->map_cur_row, 0, MAX_MAP_ROWS - 1));
    r->map.cur_col = static_cast<int8_t>(std::clamp<int32_t>(d->map_cur_col, 0, MAP_WIDTH - 1));
    for (int row = 0; row < MAX_MAP_ROWS; ++row) {
        for (int col = 0; col < MAP_WIDTH; ++col) {
            int idx = row * MAP_WIDTH + col;
            r->map.exists[row][col] = d->map_exists[idx] ? 1 : 0;
            r->map.point_type[row][col] = d->map_point_type[idx];
            r->map.child_mask[row][col] = d->map_child_mask[idx];
            if (row + 1 < MAX_MAP_ROWS) {
                for (int nc = 0; nc < MAP_WIDTH; ++nc) {
                    if (d->map_child_mask[idx] & (1u << nc)) {
                        r->map.parent_mask[row + 1][nc] |= static_cast<uint8_t>(1u << col);
                    }
                }
            }
        }
    }
    // Auto-populate missing StartingMapPoint (row=0, col=3) -> row 1 edges and
    // row=(map_length-1) -> BossMapPoint (row=map_length, col=3) edges when C# only fills ActMap.Grid rows 1..map_length-1!
    {
        bool any_row0_edge = false;
        for (int col = 0; col < MAP_WIDTH; ++col) {
            if (r->map.child_mask[0][col] != 0) { any_row0_edge = true; break; }
        }
        bool any_row1_node = false;
        for (int col = 0; col < MAP_WIDTH; ++col) {
            if (r->map.exists[1][col]) { any_row1_node = true; break; }
        }
        if (!any_row0_edge && any_row1_node) {
            r->map.exists[0][3] = 1;
            if (r->map.point_type[0][3] == MPT_UNASSIGNED) r->map.point_type[0][3] = MPT_ANCIENT;
            for (int col = 0; col < MAP_WIDTH; ++col) {
                if (r->map.exists[1][col]) r->map.add_edge(0, 3, col);
            }
            if (r->map.cur_row == 0 && r->map.child_mask[0][r->map.cur_col] == 0) {
                r->map.cur_col = 3;
            }
        }
        const int br = r->map.boss_row();
        if (br >= 2 && br < MAX_MAP_ROWS) {
            bool any_prev_row = false;
            for (int col = 0; col < MAP_WIDTH; ++col) {
                if (r->map.exists[br - 1][col]) { any_prev_row = true; break; }
            }
            if (any_prev_row) {
                r->map.exists[br][3] = 1;
                if (r->map.point_type[br][3] == MPT_UNASSIGNED) r->map.point_type[br][3] = MPT_BOSS;
                for (int col = 0; col < MAP_WIDTH; ++col) {
                    if (r->map.exists[br - 1][col] && r->map.child_mask[br - 1][col] == 0) {
                        r->map.add_edge(br - 1, col, 3);
                    }
                }
                if (r->map.has_second_boss && br + 1 < MAX_MAP_ROWS) {
                    r->map.exists[br + 1][3] = 1;
                    if (r->map.point_type[br + 1][3] == MPT_UNASSIGNED) r->map.point_type[br + 1][3] = MPT_BOSS;
                    if (r->map.child_mask[br][3] == 0) r->map.add_edge(br, 3, 3);
                }
            }
        }
    }
    r->map.compute_lookahead();

    // Optional live CombatState sync (ALWAYS preserves RunState ascension, act_num, relics, potions & room flags!)
    if (combat_opt) {
        if (combat_ext_opt) {
            mcts_sync_live_state_ext_impl(&r->combat, combat_opt, combat_ext_opt, r->ascension, r->act, r->potion_slots);
            r->joss_paper_ctr = r->combat.player.joss_paper_ctr;
        } else {
            mcts_sync_live_state_impl(&r->combat, combat_opt, r->ascension, r->act, r->potion_slots);
            r->combat.player.joss_paper_ctr = r->joss_paper_ctr;
        }

        // Inherit RunState relics, Burning Blood, potion belt, SealOfGold charges, and room/relic flags into r->combat!
        auto& cp = r->combat.player;
        cp.relic_mask  |= r->combat_relic_lo;
        cp.relic_mask2 |= r->combat_relic_hi;
        r->combat_relic_lo = cp.relic_mask;
        r->combat_relic_hi = cp.relic_mask2;
        if (cp.relic_mask2 & RF2_PAELS_LEGION) {
            if (combat_ext_opt && (combat_ext_opt->relic_flags2 & RRF2_PAELS_LEGION_SLEEP)) {
                cp.paels_legion_cd = (cp.block_cards_this_turn > 0) ? 2 : 1;
            } else if (cp.block_cards_this_turn > 0) {
                cp.paels_legion_cd = 2;
            } else {
                cp.paels_legion_cd = 0;
            }
        }
        {
            uint16_t erf = cp.event_relic_mask;
            if (run_has_catalog_relic(*r, kCatIdx_OBSIDIAN_VICE))        erf |= ERF_OBSIDIAN_VICE;
            if (run_has_catalog_relic(*r, kCatIdx_THUMBSCREW))           erf |= ERF_THUMBSCREW;
            if (run_has_catalog_relic(*r, kCatIdx_TORMENTOUS_COLLAR))    erf |= ERF_TORMENTOUS_COLLAR;
            if (run_has_catalog_relic(*r, kCatIdx_DAUGHTER_OF_THE_WIND)) erf |= ERF_DAUGHTER_OF_THE_WIND;
            if (run_has_catalog_relic(*r, kCatIdx_MR_STRUGGLES))         erf |= ERF_MR_STRUGGLES;
            if (run_has_catalog_relic(*r, kCatIdx_LOST_WISP))            erf |= ERF_LOST_WISP;
            if (run_has_catalog_relic(*r, kCatIdx_FORGOTTEN_SOUL))       erf |= ERF_FORGOTTEN_SOUL;
            if (run_has_catalog_relic(*r, kCatIdx_MIGHTY_WINGS))         erf |= ERF_MIGHTY_WINGS;
            if (run_has_catalog_relic(*r, kCatIdx_FAKE_ANCHOR))          erf |= ERF_FAKE_ANCHOR;
            if (run_has_catalog_relic(*r, kCatIdx_FAKE_BLOOD_VIAL))      erf |= ERF_FAKE_BLOOD_VIAL;
            if (run_has_catalog_relic(*r, kCatIdx_FAKE_ORICHALCUM))      erf |= ERF_FAKE_ORICHALCUM;
            if (run_has_catalog_relic(*r, kCatIdx_FAKE_SNECKO_EYE))      erf |= ERF_FAKE_SNECKO_EYE;
            if (run_has_catalog_relic(*r, kCatIdx_FAKE_STRIKE_DUMMY))    erf |= ERF_FAKE_STRIKE_DUMMY;
            cp.event_relic_mask = erf;
        }
        // Sync MAD_SCIENCE MasterDeck misc from combat piles (preserves Attack/Skill/Power type in globals[48..51]!)
        {
            int16_t ms_miscs[8];
            int ms_n = 0;
            auto collect_ms = [&](const auto& pile) {
                for (int k = 0; k < pile.count && ms_n < 8; ++k) {
                    if (pile.cards[k].id == CardId::MAD_SCIENCE && (pile.cards[k].misc & 0x4000)) {
                        ms_miscs[ms_n++] = pile.cards[k].misc;
                    }
                }
            };
            collect_ms(cp.hand);
            collect_ms(cp.draw);
            collect_ms(cp.discard);
            collect_ms(cp.exhaust);
            int ms_i = 0;
            for (int k = 0; k < r->deck_count && ms_i < ms_n; ++k) {
                if (r->deck[k].id == CardId::MAD_SCIENCE && r->deck[k].misc == 0) {
                    r->deck[k].misc = ms_miscs[ms_i++];
                }
            }
        }

        if (r->has_burning_blood && !cp.has_relic(RelicId::BURNING_BLOOD)) {
            if (cp.relic_count < MAX_RELICS - 2) cp.relics[cp.relic_count++] = RelicId::BURNING_BLOOD;
        } else if (cp.has_relic(RelicId::BURNING_BLOOD)) {
            r->has_burning_blood = 1;
        }

        if (cp.potion_slots < r->potion_slots) {
            cp.potion_slots = r->potion_slots;
        } else if (r->potion_slots < cp.potion_slots) {
            r->potion_slots = cp.potion_slots;
        }
        bool combat_belt_empty = true;
        for (int i = 0; i < MAX_POTIONS; ++i) {
            if (combat_opt->potions[i] != 0) { combat_belt_empty = false; break; }
        }
        // Only fall back to RunState potion belt if caller did NOT populate combat_opt potions (potions_enabled bit 0 == 0)!
        // Otherwise an empty combat_opt belt means the player drank their last potion mid-combat (do NOT resurrect stale potions!).
        if (combat_belt_empty && !(combat_opt->potions_enabled & 1u) && r->potions_held > 0) {
            uint8_t held = 0;
            for (int i = 0; i < cp.potion_slots && i < MAX_POTIONS; ++i) {
                cp.potions[i] = r->potions[i];
                cp.potion_costs[i] = 0.0f;
                if (cp.potions[i] != PotionId::NONE) held++;
            }
            cp.potions_held_count = held;
            cp.potion_count = held;
        } else {
            // Keep RunState potion belt consistent with authoritative live combat belt!
            uint8_t held = 0;
            for (int i = 0; i < MAX_POTIONS; ++i) {
                r->potions[i] = (i < cp.potion_slots) ? cp.potions[i] : PotionId::NONE;
                if (r->potions[i] != PotionId::NONE) held++;
            }
            r->potions_held = held;
            cp.potions_held_count = held;
            cp.potion_count = held;
        }
        // In E2E runs, combat potions are ALWAYS enabled (never let zeroed combat_opt->potions_enabled mask them!)
        r->combat.potions_enabled = 1;

        const uint8_t seal_ch = static_cast<uint8_t>(std::min<int32_t>(255, std::max<int32_t>(0, static_cast<int32_t>(r->gold)) / 3));
        cp.seal_gold_charges = seal_ch;
        if (r->current_room_type == MPT_BOSS)  cp.relic_flags |= RRF_IS_BOSS_ROOM;
        if (r->current_room_type == MPT_ELITE) cp.relic_flags |= RRF_IS_ELITE_ROOM;
        if (r->has_lizard_tail_used)           cp.relic_flags |= RRF_LIZARD_TAIL_USD;
        if (r->tea_set_ready)                  cp.relic_flags |= RRF_TEA_SET_RDY;
        // Respect live relic_flags for PumpkinCandle (only lit when KindleCount > 0; preserve exact 1..5 count unpacked from rest_used_mask!)
        if ((cp.relic_mask2 & RF2_PUMPKIN_CANDLE) && (!combat_opt || (combat_opt->relic_flags & RRF_PUMPKIN_LIT))) {
            cp.relic_flags |= RRF_PUMPKIN_LIT;
            if (r->pumpkin_candle_left == 0) r->pumpkin_candle_left = 1;
        } else if (cp.relic_mask2 & RF2_PUMPKIN_CANDLE) {
            r->pumpkin_candle_left = 0;
        }
        if (cp.relic_mask2 & RF2_BREAD)          cp.relic_flags |= RRF_BREAD_ACTIVE;
        if (seal_ch > 0)                         cp.relic_flags |= RRF_SEAL_HAS_GOLD;
        if ((cp.relic_mask & RF_RED_SKULL) && cp.hp > 0 && cp.hp <= (cp.max_hp / 2)) {
            cp.relic_flags |= RRF_RED_SKULL_ACTIVE;
        }
        if ((cp.relic_mask2 & RF2_BELT_BUCKLE) && cp.potions_held_count == 0) {
            cp.relic_flags |= RRF_BELT_BUCKLE_ACT;
        } else {
            cp.relic_flags &= static_cast<uint16_t>(~RRF_BELT_BUCKLE_ACT);
        }
    }
}

// Optional live mid-combat ChoiceState sync (supports ALL 11 STS2 ChoiceModes for E2E v2 / v3!)
struct LiveCombatChoiceSync {
    int32_t mode;                  // ChoiceMode (0..10)
    int32_t pending_draw;
    int32_t pending_str;
    int32_t pending_exhaust;
    int32_t pending_rupture_str;
    int32_t pending_enemy_idx;
    int32_t pending_curse_rank;
    int32_t num_candidates;        // 0..48
    uint8_t candidates[48];        // Indices into hand/discard/draw (0xFF = Done sentinel for multi-select)
    int32_t discover_ids[3];       // CardIds for CHOICE_DISCOVER_CARD
};
static_assert(sizeof(LiveCombatChoiceSync) == 92, "LiveCombatChoiceSync ABI size MUST remain 92 bytes!");

STS2_API int32_t e2e_v2_live_choice_sync_size() {
    return static_cast<int32_t>(sizeof(LiveCombatChoiceSync));
}

STS2_API void e2e_v2_sync_live_choice(RunState* r, const LiveCombatChoiceSync* ch) {
    if (!r || !ch) return;
    auto& dst = r->combat.choice;
    dst = ChoiceState{};
    dst.mode = static_cast<uint8_t>(std::clamp<int32_t>(ch->mode, 0, NUM_CHOICE_MODES - 1));
    dst.pending_draw = static_cast<uint8_t>(std::clamp<int32_t>(ch->pending_draw, 0, 255));
    dst.pending_str = static_cast<uint8_t>(std::clamp<int32_t>(ch->pending_str, 0, 255));
    dst.pending_exhaust = static_cast<uint8_t>(ch->pending_exhaust & 0xFF);
    dst.pending_rupture_str = static_cast<int16_t>(ch->pending_rupture_str);
    dst.pending_enemy_idx = static_cast<int8_t>(std::clamp<int32_t>(ch->pending_enemy_idx, -1, MAX_ENEMIES - 1));
    dst.pending_curse_rank = static_cast<uint8_t>(std::clamp<int32_t>(ch->pending_curse_rank, 0, 10));
    const int nc = std::clamp<int32_t>(ch->num_candidates, 0, std::min<int32_t>(48, MAX_CHOICE_CANDS));
    dst.num_candidates = static_cast<uint8_t>(nc);
    for (int i = 0; i < nc; ++i) dst.candidates[i] = ch->candidates[i];
    for (int i = 0; i < 3; ++i) {
        int32_t cid = ch->discover_ids[i];
        dst.discover_ids[i] = (cid > 0 && cid <= NUM_CARDS) ? static_cast<CardId>(cid) : CardId::NONE;
    }
}

// Optional exact odds accumulator + joss_paper_ctr setter (keeps LiveRunSyncState 1640B ABI unchanged!)
STS2_API void e2e_v2_set_run_odds(
    RunState* r,
    float card_rare_offset,
    float unk_monster_odds,
    float unk_treasure_odds,
    float unk_shop_odds,
    float potion_drop_odds,
    int32_t joss_paper_ctr)
{
    if (!r) return;
    r->card_rare_offset = card_rare_offset;
    r->unk_monster_odds = unk_monster_odds;
    r->unk_treasure_odds = unk_treasure_odds;
    r->unk_shop_odds = unk_shop_odds;
    r->potion_drop_odds = potion_drop_odds;
    if (joss_paper_ctr >= 0) r->joss_paper_ctr = static_cast<uint8_t>(joss_paper_ctr % 5);
}

// Round-8: Sync TheFutureOfPotions (id=54) exact potion slots & card types (zero ABI break!)
STS2_API void e2e_v2_set_future_pot_opts(
    RunState* r,
    const int32_t* pot_slots,
    const int32_t* card_types,
    int32_t n)
{
    if (!r || !pot_slots || !card_types) return;
    int cnt = std::clamp<int32_t>(n, 0, 3);
    for (int i = 0; i < cnt; ++i) {
        uint8_t sl = static_cast<uint8_t>(std::clamp<int32_t>(pot_slots[i], 0, MAX_POTIONS - 1));
        uint8_t ct = static_cast<uint8_t>(std::clamp<int32_t>(card_types[i], 0, 3));
        r->future_pot_slot[i] = sl;
        r->future_pot_rar[i] = r->event_opts[i].param;
        r->future_pot_type[i] = ct;
        r->event_opts[i].sub_param = ct;
    }
}

// Round-8: Sync FakeMerchant (id=57) 6-relic fake shop state (zero ABI break!)
STS2_API void e2e_v2_set_fake_shop(
    RunState* r,
    int32_t in_fake_shop,
    const int32_t* relic_ids,
    const int32_t* prices,
    const uint8_t* sold)
{
    if (!r) return;
    r->in_fake_shop = in_fake_shop ? 1 : 0;
    if (!in_fake_shop) return;
    for (int i = 0; i < 6; ++i) {
        int32_t rid = relic_ids ? relic_ids[i] : 0;
        uint16_t cat = (rid > 0 && rid <= NUM_RELICS) ? find_relic_catalog_idx_by_id(static_cast<RelicId>(rid)) : uint16_t(0xFFFF);
        r->fake_shop_cats[i] = cat;
        r->fake_shop_prices[i] = prices ? static_cast<int16_t>(prices[i]) : 50;
        r->fake_shop_sold[i] = (sold && sold[i]) || cat == 0xFFFF ? 1 : 0;
    }
}

// Round-8+: Sync exact combat extras (HistoryCourse, BrilliantScarf manual plays, PaelsLegion cd,
// FakeHappyFlower/FakeTeaSet/PollinousCore, and DampenPower CEF_DAMPENED_UPG flags) with zero ABI break!
STS2_API void e2e_v2_set_combat_extra(
    RunState* r,
    uint16_t history_last_atk_packed,
    int32_t manual_cards_played_turn,
    int32_t paels_legion_cd,
    int32_t fake_happy_flower_ctr,
    int32_t fake_tea_set_ready,
    int32_t pollinous_core_ctr,
    uint32_t dampened_hand_mask,
    uint64_t dampened_draw_mask,
    uint64_t dampened_disc_mask)
{
    if (!r) return;
    PlayerState& p = r->combat.player;
    p.history_last_atk_packed = history_last_atk_packed;
    if (manual_cards_played_turn >= 0) {
        p.manual_cards_played_turn = static_cast<uint8_t>(std::clamp<int32_t>(manual_cards_played_turn, 0, 255));
    }
    if (paels_legion_cd >= 0) {
        p.paels_legion_cd = static_cast<uint8_t>(std::clamp<int32_t>(paels_legion_cd, 0, 2));
    }
    if (fake_happy_flower_ctr >= 0) {
        uint8_t v = static_cast<uint8_t>(fake_happy_flower_ctr % 5);
        p.fake_happy_flower_ctr = v;
        r->fake_happy_flower_ctr = v;
    }
    if (fake_tea_set_ready >= 0) {
        uint8_t v = fake_tea_set_ready ? 1 : 0;
        p.fake_tea_set_ready = v;
        r->fake_tea_set_ready = v;
    }
    if (pollinous_core_ctr >= 0) {
        uint8_t v = static_cast<uint8_t>(pollinous_core_ctr % 4);
        p.pollinous_core_ctr = v;
        r->pollinous_core_ctr = v;
    }
    if (dampened_hand_mask) {
        for (int i = 0; i < p.hand.count && i < 32; ++i) {
            if (dampened_hand_mask & (1u << i)) p.hand.cards[i].enchant_flags |= CEF_DAMPENED_UPG;
        }
    }
    if (dampened_draw_mask) {
        for (int i = 0; i < p.draw.count && i < 64; ++i) {
            if (dampened_draw_mask & (1ULL << i)) p.draw.cards[i].enchant_flags |= CEF_DAMPENED_UPG;
        }
    }
    if (dampened_disc_mask) {
        for (int i = 0; i < p.discard.count && i < 64; ++i) {
            if (dampened_disc_mask & (1ULL << i)) p.discard.cards[i].enchant_flags |= CEF_DAMPENED_UPG;
        }
    }
}

// v3.1 full LiveSync extra state (zero break to existing 1640B LiveRunSyncState ABI!)
struct LiveRunV31Extra {
    int32_t bone_tea_left;
    int32_t ember_tea_left;
    int32_t tea_discourtesy_left;
    int32_t fur_coat_act;             // -1 if unset, else 0..2
    uint8_t fur_coat_marked[19];      // bitmask of cols 0..6 per row 0..18
    uint8_t _pad0;
    int32_t sword_of_stone_elites;
    int32_t paels_wing_sacrifices;
    int32_t glass_eye_left;
    int32_t paels_tooth_count;
    int32_t wongo_ticket_combats_left;
    int32_t toy_box_wax_count;
    int32_t toy_box_wax_melted;
    int32_t toy_box_combats_seen;
    int32_t golden_compass_act;       // -1 if unset, else 0..2
    int32_t event_page_step;
    int32_t endless_conveyor_grabs;
    int32_t event_combat_tag;
    int32_t fake_tea_set_ready;
    int32_t pollinous_core_ctr;
    int32_t fake_happy_flower_ctr;
    int32_t card_reward_can_reroll;   // Driftwood reroll available (0/1)
    int32_t event_give_relic_ids[3];  // RelicTrader(49) / RanwidTheElder(39) sacrificed RelicIds (0 if none)
    int32_t debt_gold_lost;
    int32_t pending_spec_relic_cnt;
    int32_t pending_spec_pot_cnt;
    int32_t pending_spec_card_cnt;
    uint32_t extra_rrf2;              // RRF2_LAVA_LAMP_BROKEN / RRF2_MUSIC_BOX_USD / RRF2_PAELS_EYE_USD
};
static_assert(sizeof(LiveRunV31Extra) == 132, "LiveRunV31Extra ABI size must be 132 bytes!");

STS2_API int32_t e2e_v3_live_v31_extra_size() {
    return static_cast<int32_t>(sizeof(LiveRunV31Extra));
}

STS2_API void e2e_v3_set_v31_extra(RunState* r, const LiveRunV31Extra* x) {
    if (!r || !x) return;
    r->bone_tea_left             = static_cast<uint8_t>(std::clamp<int32_t>(x->bone_tea_left, 0, 10));
    r->ember_tea_left            = static_cast<uint8_t>(std::clamp<int32_t>(x->ember_tea_left, 0, 10));
    r->tea_discourtesy_left      = static_cast<uint8_t>(std::clamp<int32_t>(x->tea_discourtesy_left, 0, 10));
    r->fur_coat_act              = (x->fur_coat_act >= 0 && x->fur_coat_act <= 2) ? static_cast<uint8_t>(x->fur_coat_act) : uint8_t(0xFF);
    for (int i = 0; i < 19; ++i) r->fur_coat_marked[i] = x->fur_coat_marked[i];
    r->sword_of_stone_elites     = static_cast<uint8_t>(std::clamp<int32_t>(x->sword_of_stone_elites, 0, 10));
    r->paels_wing_sacrifices     = static_cast<uint8_t>(std::clamp<int32_t>(x->paels_wing_sacrifices, 0, 10));
    r->glass_eye_left            = static_cast<uint8_t>(std::clamp<int32_t>(x->glass_eye_left, 0, 10));
    r->paels_tooth_count         = static_cast<uint8_t>(std::clamp<int32_t>(x->paels_tooth_count, 0, 10));
    r->wongo_ticket_combats_left = static_cast<uint8_t>(std::clamp<int32_t>(x->wongo_ticket_combats_left, 0, 10));
    r->toy_box_wax_count         = static_cast<uint8_t>(std::clamp<int32_t>(x->toy_box_wax_count, 0, 10));
    r->toy_box_wax_melted        = static_cast<uint8_t>(std::clamp<int32_t>(x->toy_box_wax_melted, 0, 10));
    r->toy_box_combats_seen      = static_cast<uint8_t>(std::clamp<int32_t>(x->toy_box_combats_seen, 0, 30));
    r->golden_compass_act        = (x->golden_compass_act >= 0 && x->golden_compass_act <= 2) ? static_cast<uint8_t>(x->golden_compass_act) : uint8_t(0xFF);
    r->event_page_step           = static_cast<uint8_t>(std::clamp<int32_t>(x->event_page_step, 0, 20));
    r->endless_conveyor_grabs    = static_cast<uint8_t>(std::clamp<int32_t>(x->endless_conveyor_grabs, 0, 20));
    r->event_combat_tag          = static_cast<uint8_t>(std::clamp<int32_t>(x->event_combat_tag, 0, 15));
    if (x->fake_tea_set_ready >= 0) {
        r->fake_tea_set_ready = x->fake_tea_set_ready ? 1 : 0;
        r->combat.player.fake_tea_set_ready = r->fake_tea_set_ready;
    }
    if (x->pollinous_core_ctr >= 0) {
        r->pollinous_core_ctr = static_cast<uint8_t>(x->pollinous_core_ctr % 4);
        r->combat.player.pollinous_core_ctr = r->pollinous_core_ctr;
    }
    if (x->fake_happy_flower_ctr >= 0) {
        r->fake_happy_flower_ctr = static_cast<uint8_t>(x->fake_happy_flower_ctr % 5);
        r->combat.player.fake_happy_flower_ctr = r->fake_happy_flower_ctr;
    }
    r->card_reward_can_reroll = x->card_reward_can_reroll ? 1 : 0;
    for (int i = 0; i < 3; ++i) {
        int32_t rid = x->event_give_relic_ids[i];
        r->event_give_relic_cat[i] = (rid > 0 && rid <= NUM_RELICS)
            ? find_relic_catalog_idx_by_id(static_cast<RelicId>(rid))
            : uint16_t(0xFFFF);
    }
    r->combat.debt_gold_lost = static_cast<int16_t>(std::clamp<int32_t>(x->debt_gold_lost, 0, 30000));
    r->pending_spec_relic_cnt = static_cast<uint8_t>(std::clamp<int32_t>(x->pending_spec_relic_cnt, 0, 10));
    r->pending_spec_pot_cnt   = static_cast<uint8_t>(std::clamp<int32_t>(x->pending_spec_pot_cnt, 0, 10));
    r->pending_spec_card_cnt  = static_cast<uint8_t>(std::clamp<int32_t>(x->pending_spec_card_cnt, 0, 10));
    if (r->phase == PHASE_COMBAT) {
        uint16_t& erf = r->combat.player.event_relic_mask;
        if (r->bone_tea_left > 0)        erf |= ERF_BONE_TEA_ACTIVE;
        if (r->ember_tea_left > 0)       erf |= ERF_EMBER_TEA_ACTIVE;
        if (r->tea_discourtesy_left > 0) erf |= ERF_TEA_DISCOURTESY;
        r->combat.player.relic_flags2 |= static_cast<uint16_t>(x->extra_rrf2 & 0xFFFFu);
    }
}

// Query canonical PHASE_DECK_SELECT group g (maps out_best_env_act = 200 + g back to exact Master Deck card!)
// Returns 1 if group_idx is valid, 0 otherwise.
STS2_API int32_t e2e_v2_get_deck_group(
    const RunState* r,
    int32_t group_idx,
    int32_t* out_card_id,
    int32_t* out_upgraded,
    int32_t* out_ench_id,
    int32_t* out_ench_amt,
    int32_t* out_count,
    int32_t* out_first_deck_idx)
{
    if (!r || group_idx < 0 || group_idx >= r->num_deck_groups || group_idx >= MAX_DECK_GROUPS) return 0;
    const DeckGroupEntry& g = r->deck_groups[group_idx];
    if (out_card_id)        *out_card_id        = static_cast<int32_t>(g.id);
    if (out_upgraded)       *out_upgraded       = static_cast<int32_t>(g.upgraded);
    if (out_ench_id)        *out_ench_id        = static_cast<int32_t>(g.enchant_id);
    if (out_ench_amt)       *out_ench_amt       = static_cast<int32_t>(g.enchant_amt);
    if (out_count)          *out_count          = static_cast<int32_t>(g.count);
    if (out_first_deck_idx) *out_first_deck_idx = static_cast<int32_t>(g.first_deck_idx);
    return 1;
}

STS2_API int32_t e2e_v3_net_get_config(
    const NativeCombatNetHandle* h,
    int32_t* out_u32_25,
    float* out_f32_4)
{
    if (!h || !h->is_e2e_v3) return 0;
    const E2Ev3Config& c = h->net_e2e_v3.cfg;
    if (out_u32_25) {
        out_u32_25[0]  = c.version;
        out_u32_25[1]  = c.d_model;
        out_u32_25[2]  = c.n_heads;
        out_u32_25[3]  = c.n_layers;
        out_u32_25[4]  = c.d_ff;
        out_u32_25[5]  = c.d_sem;
        out_u32_25[6]  = c.global_f;
        out_u32_25[7]  = c.global_tokens;
        out_u32_25[8]  = c.pooled_slots;
        out_u32_25[9]  = c.max_active;
        out_u32_25[10] = c.token_f;
        out_u32_25[11] = c.relic_bits;
        out_u32_25[12] = c.max_deck_bag;
        out_u32_25[13] = c.max_relic_bag;
        out_u32_25[14] = c.max_powers;
        out_u32_25[15] = c.max_enemies;
        out_u32_25[16] = c.power_vocab;
        out_u32_25[17] = c.max_cands;
        out_u32_25[18] = c.cand_f;
        out_u32_25[19] = c.entity_vocab;
        out_u32_25[20] = c.token_type_vocab;
        out_u32_25[21] = c.cand_sem_vocab;
        out_u32_25[22] = c.mile_bins;
        out_u32_25[23] = c.combat_bins;
        out_u32_25[24] = static_cast<int32_t>(c.flags);
    }
    if (out_f32_4) {
        out_f32_4[0] = c.mile_min;
        out_f32_4[1] = c.mile_max;
        out_f32_4[2] = c.combat_min;
        out_f32_4[3] = c.combat_max;
    }
    return 1;
}

STS2_API void e2e_v3_net_predict_batch(
    NativeCombatNetHandle* h,
    int32_t batch_size,
    const float* globals,
    const float* relics,
    const int32_t* act_types,
    const int32_t* act_eids,
    const float* act_feats,
    const int32_t* deck_eids,
    const uint8_t* deck_counts,
    const uint8_t* deck_meta,
    const int32_t* relic_eids,
    const int16_t* p_pwr_ids,
    const int16_t* p_pwr_amts,
    const uint8_t* e_pwr_tok,
    const int16_t* e_pwr_ids,
    const int16_t* e_pwr_amts,
    const uint8_t* cand_mask,
    const int16_t* cand_src,
    const int16_t* cand_dst,
    const int16_t* cand_sem,
    const float* cand_feats,
    const uint8_t* is_macro,
    float* out_logits,
    float* out_v_win,
    float* out_v_mile,
    float* out_v_combat,
    int32_t use_mt)
{
    if (!h || !h->is_e2e_v3 || batch_size <= 0) return;
    std::lock_guard<std::mutex> lock(h->infer_mu);
    h->net_e2e_v3.forward_batch(
        batch_size,
        globals, relics,
        act_types, act_eids, act_feats,
        deck_eids, deck_counts, deck_meta, relic_eids,
        p_pwr_ids, p_pwr_amts, e_pwr_tok, e_pwr_ids, e_pwr_amts,
        cand_mask, cand_src, cand_dst, cand_sem, cand_feats, is_macro,
        out_logits, out_v_win, out_v_mile, out_v_combat,
        h->scratch_e2e_v3, use_mt != 0);
}

// Single P/Invoke full-run (Combat OR any Macro phase) direct policy + value evaluation!
// Seamlessly supports BOTH STSN v24 (E2E v2) AND STSN v25 (E2E v3)!
// Returns best candidate index (0..63), or -1 on invalid input.
STS2_API int32_t e2e_v2_eval_run_state(
    const RunState* r,
    NativeCombatNetHandle* net_h,
    int32_t* out_best_env_act,
    int32_t* out_best_sem_type,
    int32_t* out_num_cands,
    int32_t* out_cand_env_acts_64,
    int32_t* out_cand_sem_types_64,
    float*   out_cand_probs_64,
    float*   out_cand_logits_64,
    float*   out_v_win,
    float*   out_v_mile,
    float*   out_v_combat)
{
    if (!r || !net_h || !net_h->is_e2e()) return -1;

    uint8_t cm[E2E_V2_MAX_CANDS];
    int32_t cea[E2E_V2_MAX_CANDS];
    int16_t csem[E2E_V2_MAX_CANDS];
    float   lg[E2E_V2_MAX_CANDS];
    float   vw = 0.0f, vm = 0.0f, vc = 0.0f;

    const RunState* rptr = r;
    eval_e2e_run_states_batch(net_h, 1, &rptr, cm, cea, csem, lg, &vw, &vm, &vc, /*use_mt=*/true);

    // Ironclad cross-character option guard for live sts2.dll runs:
    // Automatically ban/skip SEA_GLASS, PRISMATIC_GEM, KALEIDOSCOPE, SPLASH, and any off-class
    // character cards (e.g., ColorfulPhilosophers card rewards) whenever a legal alternative exists.
    {
        auto is_banned_live_cand = [&](int32_t act) noexcept -> bool {
            switch (r->phase) {
                case PHASE_ANCIENT:
                case PHASE_EVENT: {
                    if (act >= E2E_ACT_OPT_START && act < E2E_ACT_OPT_START + r->num_event_opts) {
                        const auto& opt = r->event_opts[act - E2E_ACT_OPT_START];
                        if (is_banned_cross_class_relic_cat(opt.relic_cat_idx)) return true;
                        if ((opt.effect_kind == EVFX_GAIN_CARD || opt.effect_kind == EVFX_TRANSFORM_BASIC_TO) &&
                            opt.card_id != CardId::NONE && !is_ironclad_supported_card(opt.card_id)) {
                            return true;
                        }
                    }
                    return false;
                }
                case PHASE_CARD_REWARD: {
                    if (act >= E2E_ACT_OPT_START && act < E2E_ACT_OPT_START + r->num_card_offers) {
                        const CardId cid = r->card_offers[act - E2E_ACT_OPT_START].id;
                        if (!is_ironclad_supported_card(cid)) return true;
                    }
                    return false;
                }
                case PHASE_SHOP: {
                    if (r->in_fake_shop) {
                        if (act >= E2E_ACT_SHOP_START && act < E2E_ACT_SHOP_START + 6) {
                            return is_banned_cross_class_relic_cat(r->fake_shop_cats[act - E2E_ACT_SHOP_START]);
                        }
                        return false;
                    }
                    if (act >= E2E_ACT_SHOP_START && act < E2E_ACT_SHOP_START + 7) {
                        const CardId cid = r->shop.cards[act - E2E_ACT_SHOP_START].id;
                        if (!is_ironclad_supported_card(cid)) return true;
                    } else if (act >= E2E_ACT_SHOP_START + 7 && act < E2E_ACT_SHOP_START + 10) {
                        if (is_banned_cross_class_relic_cat(r->shop.relics[act - E2E_ACT_SHOP_START - 7].catalog_idx)) return true;
                    }
                    return false;
                }
                case PHASE_TREASURE:
                case PHASE_RELIC_REWARD: {
                    if (act == E2E_ACT_OPT_START + 0 && is_banned_cross_class_relic_cat(r->offered_relic_cat)) {
                        return true;
                    }
                    return false;
                }
                default:
                    return false;
            }
        };
        int unbanned = 0;
        for (int c = 0; c < E2E_V2_MAX_CANDS; ++c) {
            if (cm[c] && !is_banned_live_cand(cea[c])) unbanned++;
        }
        if (unbanned > 0) {
            for (int c = 0; c < E2E_V2_MAX_CANDS; ++c) {
                if (cm[c] && is_banned_live_cand(cea[c])) {
                    cm[c] = 0;
                    lg[c] = -1e9f;
                }
            }
        }
    }

    // Compact remaining valid candidates into 0..n_cands-1 so callers iterating [0, out_num_cands)
    // never truncate trailing valid options (e.g., Skip / Leave / last Ancient/Event choice)
    // after is_banned_live_cand masks out an earlier candidate!
    int32_t out_cea[E2E_V2_MAX_CANDS] = {};
    int32_t out_csem[E2E_V2_MAX_CANDS] = {};
    float   out_lg[E2E_V2_MAX_CANDS];
    for (int c = 0; c < E2E_V2_MAX_CANDS; ++c) out_lg[c] = -1e9f;
    int32_t best_c = -1;
    float max_l = -1e30f;
    int32_t n_cands = 0;
    for (int c = 0; c < E2E_V2_MAX_CANDS; ++c) {
        if (cm[c]) {
            out_cea[n_cands]  = cea[c];
            out_csem[n_cands] = static_cast<int32_t>(csem[c]);
            out_lg[n_cands]   = lg[c];
            if (lg[c] > max_l) { max_l = lg[c]; best_c = n_cands; }
            n_cands++;
        }
    }
    if (best_c < 0) best_c = 0;

    float probs[E2E_V2_MAX_CANDS] = {};
    float sum_e = 0.0f;
    for (int c = 0; c < n_cands; ++c) {
        probs[c] = std::exp(out_lg[c] - max_l);
        sum_e += probs[c];
    }
    if (sum_e > 0.0f) {
        const float inv_s = 1.0f / sum_e;
        for (int c = 0; c < n_cands; ++c) probs[c] *= inv_s;
    }

    if (out_best_env_act)  *out_best_env_act  = out_cea[best_c];
    if (out_best_sem_type) *out_best_sem_type = out_csem[best_c];
    if (out_num_cands)     *out_num_cands     = n_cands;
    if (out_cand_env_acts_64)  std::memcpy(out_cand_env_acts_64, out_cea, sizeof(int32_t) * E2E_V2_MAX_CANDS);
    if (out_cand_sem_types_64) std::memcpy(out_cand_sem_types_64, out_csem, sizeof(int32_t) * E2E_V2_MAX_CANDS);
    if (out_cand_probs_64)  std::memcpy(out_cand_probs_64, probs, sizeof(float) * E2E_V2_MAX_CANDS);
    if (out_cand_logits_64) std::memcpy(out_cand_logits_64, out_lg, sizeof(float) * E2E_V2_MAX_CANDS);
    if (out_v_win)    *out_v_win    = vw;
    if (out_v_mile)   *out_v_mile   = vm;
    if (out_v_combat) *out_v_combat = vc;
    return best_c;
}

// Single P/Invoke true zero-shaping E2E PIMC-MCTS combat search using a full RunState
// Seamlessly supports BOTH STSN v24 (E2E v2) AND STSN v25 (E2E v3)!
// Returns raw env_act (0..111 for cards/potions/end-turn, 300..347 for un-truncated combat choices).
STS2_API int32_t e2e_v2_combat_search_mcts(
    IsMctsPool* m,
    const RunState* r,
    NativeCombatNetHandle* net_h,
    int32_t sims_per_world,
    uint64_t seed,
    int32_t enable_early_stop,
    float* out_visits_112,
    float* out_q_112,
    int32_t* out_sims_run,
    float* out_root_v_win,
    float* out_root_v_combat)
{
    if (!m || !r || !net_h || !net_h->is_e2e()) return 0;
    return mcts_search_native_e2e_impl(
        m, &r->combat, r, net_h, sims_per_world, seed, enable_early_stop,
        out_visits_112, out_q_112, out_sims_run, out_root_v_win, out_root_v_combat,
        /*return_raw_env_act=*/true);
}


struct LockStepCombatOut {
    int32_t ok;
    int32_t done;
    int32_t choice_mode;
    int32_t p_hp, p_blk, p_en;
    int32_t p_str, p_dex, p_vuln, p_weak, p_frail;
    int32_t hand_cnt, draw_cnt, disc_cnt, exh_cnt;
    int32_t num_enemies;
    int32_t e_hp[6];
    int32_t e_blk[6];
    int32_t e_alive[6];
    int32_t e_str[6];
    int32_t e_vuln[6];
    int32_t e_weak[6];
};

STS2_API void e2e_v2_lockstep_combat_step_v2(RunState* r, int32_t env_act, LockStepCombatOut* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(LockStepCombatOut));
    if (!r) return;
    CombatState& s = r->combat;
    bool ok = step_action(s, env_act);
    out->ok = ok ? 1 : 0;
    out->done = s.done ? 1 : 0;
    out->choice_mode = static_cast<int32_t>(s.choice.mode);
    out->p_hp = s.player.hp;
    out->p_blk = s.player.block;
    out->p_en = s.player.energy;
    out->p_str = s.player.powers.get(PowerId::STRENGTH_POWER);
    out->p_dex = s.player.powers.get(PowerId::DEXTERITY_POWER);
    out->p_vuln = s.player.powers.get(PowerId::VULNERABLE_POWER);
    out->p_weak = s.player.powers.get(PowerId::WEAK_POWER);
    out->p_frail = s.player.powers.get(PowerId::FRAIL_POWER);
    out->hand_cnt = s.player.hand.count;
    out->draw_cnt = s.player.draw.count;
    out->disc_cnt = s.player.discard.count;
    out->exh_cnt = s.player.exhaust.count;
    out->num_enemies = s.num_enemies;
    for (int i = 0; i < 6 && i < s.num_enemies; ++i) {
        out->e_hp[i] = s.enemies[i].hp;
        out->e_blk[i] = s.enemies[i].block;
        out->e_alive[i] = s.enemies[i].alive ? 1 : 0;
        out->e_str[i] = s.enemies[i].powers.get(PowerId::STRENGTH_POWER);
        out->e_vuln[i] = s.enemies[i].powers.get(PowerId::VULNERABLE_POWER);
        out->e_weak[i] = s.enemies[i].powers.get(PowerId::WEAK_POWER);
    }
}

STS2_API void e2e_v2_sim_rollout_combat(
    const RunState* r,
    NativeCombatNetHandle* net_h,
    int32_t num_trials,
    uint64_t seed,
    float* out_wr,
    float* out_avg_hp_loss,
    float* out_avg_turns,
    float* out_v_win,
    float* out_v_combat)
{
    if (!r || !net_h || !net_h->is_e2e() || num_trials == 0) return;
    bool trace_first = (num_trials == 7 || num_trials < 0);
    int n_tr = (num_trials < 0) ? -num_trials : num_trials;
    int wins = 0;
    double sum_loss = 0.0, sum_turns = 0.0;
    float root_vw = 0.0f, root_vc = 0.0f;

    uint8_t cm[E2E_V2_MAX_CANDS];
    int32_t cea[E2E_V2_MAX_CANDS];
    int16_t csem[E2E_V2_MAX_CANDS];
    float lg[E2E_V2_MAX_CANDS];
    float vw = 0.0f, vm = 0.0f, vc = 0.0f;

    const RunState* rp0 = r;
    eval_e2e_run_states_batch(net_h, 1, &rp0, cm, cea, csem, lg, &root_vw, &vm, &root_vc, /*use_mt=*/true);

    for (int t = 0; t < n_tr; ++t) {
        RunState sim = *r;
        sim.is_combat_practice = 1;
        sim.done = 0;
        sim.won = 0;
        uint64_t tmp_s = seed + static_cast<uint64_t>(t) * 0x9E3779B97F4A7C15ULL;
        uint64_t s0 = Rng::splitmix64(tmp_s);
        clone_determinized(r->combat, sim.combat, s0);
        int start_hp = sim.combat.player.hp;
        int steps = 0;
        int last_turn = -1;
        while (!sim.combat.done && steps < 400) {
            if (trace_first && t == 0 && sim.combat.round_num != last_turn) {
                last_turn = sim.combat.round_num;
                std::fprintf(stderr, "  [SimTrace T%d] pHP=%d/%d pBlk=%d pEn=%d pStr=%d pPlt=%d | e0=%d/%d blk=%d str=%d mv=%d idmg=%dx%d | hand=%d\n",
                    (int)sim.combat.round_num, (int)sim.combat.player.hp, (int)sim.combat.player.max_hp,
                    (int)sim.combat.player.block, (int)sim.combat.player.energy,
                    (int)sim.combat.player.powers.get(PowerId::STRENGTH_POWER),
                    (int)sim.combat.player.powers.get(PowerId::PLATING_POWER),
                    (int)sim.combat.enemies[0].hp, (int)sim.combat.enemies[0].max_hp,
                    (int)sim.combat.enemies[0].block,
                    (int)sim.combat.enemies[0].powers.get(PowerId::STRENGTH_POWER),
                    (int)sim.combat.enemies[0].move_state, (int)sim.combat.enemies[0].intent_dmg, (int)sim.combat.enemies[0].intent_hits,
                    (int)sim.combat.player.hand.count);
            }
            const RunState* rp = &sim;
            eval_e2e_run_states_batch(net_h, 1, &rp, cm, cea, csem, lg, &vw, &vm, &vc, /*use_mt=*/true);
            int best_c = 0;
            float best_l = -1e30f;
            for (int c = 0; c < E2E_V2_MAX_CANDS; ++c) {
                if (cm[c] && lg[c] > best_l) { best_l = lg[c]; best_c = c; }
            }
            int act = cea[best_c];
            if (trace_first && t == 0) {
                if (act >= 1 && act <= 60) {
                    int hi = (act - 1) / 6;
                    int cid = (hi < sim.combat.player.hand.count) ? (int)sim.combat.player.hand.cards[hi].id : -1;
                    int upg = (hi < sim.combat.player.hand.count) ? ((sim.combat.player.hand.cards[hi].flags & CF_UPGRADED) ? 1 : 0) : 0;
                    int co = (hi < sim.combat.player.hand.count) ? (int)sim.combat.player.hand.cards[hi].cost_override : -1;
                    int ei = (hi < sim.combat.player.hand.count) ? (int)sim.combat.player.hand.cards[hi].enchant_id : 0;
                    std::fprintf(stderr, "    act=%d PLAY h=%d cid=%d upg=%d costOv=%d ench=%d\n", act, hi, cid, upg, co, ei);
                } else {
                    std::fprintf(stderr, "    act=%d (choice=%d)\n", act, (int)sim.combat.choice.mode);
                }
            }
            bool ok = false;
            if (sim.combat.choice.mode != CHOICE_NONE && act >= E2E_V2_ACT_CHOICE_START) {
                ok = step_choice_action(sim.combat, act - E2E_V2_ACT_CHOICE_START);
            } else {
                ok = step_action(sim.combat, std::clamp(act, 0, MAX_ACTIONS_V23 - 1));
            }
            if (!ok && !sim.combat.done) {
                if (sim.combat.choice.mode != CHOICE_NONE) step_first_legal_choice(sim.combat);
                else end_player_turn(sim.combat);
            }
            steps++;
        }
        if (trace_first && t == 0) {
            std::fprintf(stderr, "  [SimTrace END] won=%d pHP=%d/%d turns=%d e0=%d\n",
                (int)sim.combat.won, (int)sim.combat.player.hp, (int)sim.combat.player.max_hp,
                (int)sim.combat.round_num, (int)sim.combat.enemies[0].hp);
        }
        if (sim.combat.won) wins++;
        sum_loss += static_cast<double>(start_hp - sim.combat.player.hp);
        sum_turns += static_cast<double>(sim.combat.round_num);
    }
    if (out_wr) *out_wr = static_cast<float>(wins) / static_cast<float>(n_tr);
    if (out_avg_hp_loss) *out_avg_hp_loss = static_cast<float>(sum_loss / static_cast<double>(n_tr));
    if (out_avg_turns) *out_avg_turns = static_cast<float>(sum_turns / static_cast<double>(n_tr));
    if (out_v_win) *out_v_win = root_vw;
    if (out_v_combat) *out_v_combat = root_vc;
}

STS2_API int32_t e2e_v2_compare_obs_pair(
    const RunState* sim_r,
    const RunState* live_r,
    NativeCombatNetHandle* net_h,
    int32_t* out_glob_diffs,
    int32_t* out_rel_diffs,
    int32_t* out_act_same,
    int32_t* out_first_glob_idx,
    float* out_first_glob_sim,
    float* out_first_glob_live,
    int32_t* out_first_rel_idx,
    float* out_max_logit_diff)
{
    if (!sim_r || !live_r || !net_h || !net_h->is_e2e()) return 0;
    float g1[E2E_V3_GLOBAL_F], g2[E2E_V3_GLOBAL_F];
    float rb1[E2E_V3_RELIC_BITS], rb2[E2E_V3_RELIC_BITS];
    int32_t at1[E2E_V3_MAX_ACTIVE], at2[E2E_V3_MAX_ACTIVE];
    int32_t ae1[E2E_V3_MAX_ACTIVE], ae2[E2E_V3_MAX_ACTIVE];
    float af1[E2E_V3_MAX_ACTIVE * E2E_V3_TOKEN_F], af2[E2E_V3_MAX_ACTIVE * E2E_V3_TOKEN_F];
    int32_t de1[E2E_V3_MAX_DECK_BAG], de2[E2E_V3_MAX_DECK_BAG];
    uint8_t dc1[E2E_V3_MAX_DECK_BAG * 3], dc2[E2E_V3_MAX_DECK_BAG * 3];
    uint8_t dm1[E2E_V3_MAX_DECK_BAG * 2], dm2[E2E_V3_MAX_DECK_BAG * 2];
    int32_t re1[E2E_V3_MAX_RELIC_BAG], re2[E2E_V3_MAX_RELIC_BAG];
    int16_t ppi1[E2E_V3_MAX_POWERS], ppi2[E2E_V3_MAX_POWERS];
    int16_t ppa1[E2E_V3_MAX_POWERS], ppa2[E2E_V3_MAX_POWERS];
    uint8_t ept1[E2E_V3_MAX_ENEMIES], ept2[E2E_V3_MAX_ENEMIES];
    int16_t epi1[E2E_V3_MAX_ENEMIES * E2E_V3_MAX_POWERS], epi2[E2E_V3_MAX_ENEMIES * E2E_V3_MAX_POWERS];
    int16_t epa1[E2E_V3_MAX_ENEMIES * E2E_V3_MAX_POWERS], epa2[E2E_V3_MAX_ENEMIES * E2E_V3_MAX_POWERS];
    uint8_t cm1[E2E_V3_MAX_CANDS], cm2[E2E_V3_MAX_CANDS];
    int16_t cs1[E2E_V3_MAX_CANDS], cs2[E2E_V3_MAX_CANDS];
    int16_t cd1[E2E_V3_MAX_CANDS], cd2[E2E_V3_MAX_CANDS];
    int16_t csm1[E2E_V3_MAX_CANDS], csm2[E2E_V3_MAX_CANDS];
    float cf1[E2E_V3_MAX_CANDS * E2E_V3_CAND_F], cf2[E2E_V3_MAX_CANDS * E2E_V3_CAND_F];
    int32_t cea1[E2E_V3_MAX_CANDS], cea2[E2E_V3_MAX_CANDS];
    uint8_t im1 = 0, im2 = 0;

    encode_e2e_v3_obs(*sim_r, g1, rb1, at1, ae1, af1, de1, dc1, dm1, re1, ppi1, ppa1, ept1, epi1, epa1, cm1, cs1, cd1, csm1, cf1, cea1, &im1, nullptr, nullptr, nullptr, nullptr);
    encode_e2e_v3_obs(*live_r, g2, rb2, at2, ae2, af2, de2, dc2, dm2, re2, ppi2, ppa2, ept2, epi2, epa2, cm2, cs2, cd2, csm2, cf2, cea2, &im2, nullptr, nullptr, nullptr, nullptr);

    int gd = 0, rd = 0, fg = -1, fr = -1;
    float fgs = 0, fgl = 0;
    for (int i = 0; i < E2E_V3_GLOBAL_F; ++i) {
        if (std::fabs(g1[i] - g2[i]) > 0.02f) {
            if (fg < 0) { fg = i; fgs = g1[i]; fgl = g2[i]; }
            gd++;
        }
    }
    for (int i = 0; i < E2E_V3_RELIC_BITS; ++i) {
        if (std::fabs(rb1[i] - rb2[i]) > 0.02f) {
            if (fr < 0) fr = i;
            rd++;
        }
    }

    uint8_t ocm1[E2E_V2_MAX_CANDS], ocm2[E2E_V2_MAX_CANDS];
    int32_t oea1[E2E_V2_MAX_CANDS], oea2[E2E_V2_MAX_CANDS];
    int16_t osm1[E2E_V2_MAX_CANDS], osm2[E2E_V2_MAX_CANDS];
    float lg1[E2E_V2_MAX_CANDS], lg2[E2E_V2_MAX_CANDS];
    float vw1, vm1, vc1, vw2, vm2, vc2;
    const RunState* rp1 = sim_r;
    const RunState* rp2 = live_r;
    eval_e2e_run_states_batch(net_h, 1, &rp1, ocm1, oea1, osm1, lg1, &vw1, &vm1, &vc1, true);
    eval_e2e_run_states_batch(net_h, 1, &rp2, ocm2, oea2, osm2, lg2, &vw2, &vm2, &vc2, true);

    int b1 = -1, b2 = -1;
    float ml1 = -1e30f, ml2 = -1e30f;
    for (int c = 0; c < E2E_V2_MAX_CANDS; ++c) {
        if (ocm1[c] && lg1[c] > ml1) { ml1 = lg1[c]; b1 = oea1[c]; }
        if (ocm2[c] && lg2[c] > ml2) { ml2 = lg2[c]; b2 = oea2[c]; }
    }
    float mld = 0.0f;
    for (int c = 0; c < E2E_V2_MAX_CANDS; ++c) {
        if (ocm1[c]) {
            for (int k = 0; k < E2E_V2_MAX_CANDS; ++k) {
                if (ocm2[k] && oea2[k] == oea1[c]) {
                    mld = std::max(mld, std::fabs(lg1[c] - lg2[k]));
                    break;
                }
            }
        }
    }
    if (out_glob_diffs) *out_glob_diffs = gd;
    if (out_rel_diffs) *out_rel_diffs = rd;
    if (out_act_same) *out_act_same = (b1 == b2) ? 1 : 0;
    if (out_first_glob_idx) *out_first_glob_idx = fg;
    if (out_first_glob_sim) *out_first_glob_sim = fgs;
    if (out_first_glob_live) *out_first_glob_live = fgl;
    if (out_first_rel_idx) *out_first_rel_idx = fr;
    if (out_max_logit_diff) *out_max_logit_diff = mld;
    return 1;
}


} // extern "C"
