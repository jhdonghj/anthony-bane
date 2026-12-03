#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include "obs_encoder.hpp"

namespace sts2 {

// Strict No-S/L Root-Parallel Information-Set MCTS (AlphaZero PUCT + Exact Step-Reward Backup).
//
// Each of the `n_worlds` parallel trees starts from an independently determinized clone of the root
// (`clone_determinized`: re-shuffles the draw pile and replaces all hidden RNG streams).
// Within each world, tree expansion is purely deterministic (no chance-node fragmentation),
// while aggregating visit counts & Q-values across all `n_worlds` averages out hidden draw order
// and future RNG outcomes with ZERO S/L leakage.

struct MctsEdge {
    uint8_t action = 0;
    float   prior = 0.0f;
    float   step_reward = 0.0f;
    int32_t child = -1;
    int32_t visits = 0;
    float   value_sum = 0.0f;
};

struct MctsNode {
    int32_t  parent = -1;
    int32_t  parent_edge = -1;
    uint8_t  expanded = 0;
    uint8_t  terminal = 0;
    float    terminal_val = 0.0f;
    float    init_v = 0.0f;
    int32_t  visits = 0;
    int32_t  edge_offset = 0;
    uint8_t  num_edges = 0;
    CombatState state;
};

struct DeterminizedTree {
    std::vector<MctsNode> nodes;
    std::vector<MctsEdge> edges;
    int32_t pending_leaf = -1;

    void reserve(int max_nodes) {
        nodes.reserve(max_nodes);
        edges.reserve(max_nodes * 16);
    }

    void reset_root(const CombatState& root_state, uint64_t det_seed) {
        nodes.clear();
        edges.clear();
        pending_leaf = -1;

        MctsNode root{};
        root.parent = -1;
        root.parent_edge = -1;
        clone_determinized(root_state, root.state, det_seed);
        if (root.state.done) {
            root.terminal = 1;
            root.terminal_val = compute_terminal_reward(root.state);
        }
        nodes.push_back(root);
    }
};

inline float calc_combat_phi(const CombatState& st) noexcept {
    return compute_combat_phi(st);
}

struct IsMctsPool {
    std::vector<DeterminizedTree> trees;
    int32_t n_worlds = 4;
    float   c_puct = 1.35f;
    float   gamma = 0.999f;
    float   fpu_reduction = 0.25f;
    float   prior_temp = 1.0f;
    float   root_eps = 0.0f;
    int32_t use_shaping = 1;
    int32_t min_root_visits = 2; // Forced playouts on root CARD actions only (fast & prevents FPU starvation)

    IsMctsPool(int32_t nw, float cpuct, float g, int32_t shaping)
        : n_worlds(nw), c_puct(cpuct), gamma(g), use_shaping(shaping)
    {
        trees.resize(nw);
        for (auto& t : trees) t.reserve(160);
    }

    void set_exploration(float temp, float eps) noexcept {
        prior_temp = std::max<float>(0.1f, temp);
        root_eps = std::clamp<float>(eps, 0.0f, 0.5f);
    }

    void init_root(const CombatState& root_state, uint64_t base_seed) {
        uint64_t seed_st = base_seed;
        for (int w = 0; w < n_worlds; ++w) {
            uint64_t ws = Rng::splitmix64(seed_st);
            trees[w].reset_root(root_state, ws);
        }
    }

    void backprop_node(DeterminizedTree& tr, int32_t node_idx, float leaf_val) noexcept {
        float v = leaf_val;
        int32_t cur = node_idx;
        while (cur >= 0) {
            MctsNode& nd = tr.nodes[cur];
            nd.visits++;
            int32_t pe = nd.parent_edge;
            int32_t par = nd.parent;
            if (pe >= 0) {
                MctsEdge& e = tr.edges[pe];
                // Only discount across turns (action == 0 End Turn); within-turn card plays & choices use g = 1.0f!
                float g = (e.action == 0) ? gamma : 1.0f;
                v = e.step_reward + g * v;
                e.visits++;
                e.value_sum += v;
            }
            cur = par;
        }
    }

    // Shared PUCT + root forced-playout edge selector (zero-overhead inline helper)
    inline int32_t pick_puct_edge(const DeterminizedTree& tr, int32_t cur) const noexcept {
        const MctsNode& nd = tr.nodes[cur];
        // Root forced playouts: guarantee every legal CARD action (a >= 1) gets `min_root_visits`
        // (and EndTurn a==0 ONLY if an EndTurn-triggered relic like Orichalcum/ArtOfWar/Pocketwatch is active!).
        // Never force-visit EndTurn with unspent energy on normal fights, preventing 1-ply Turn-Boundary NN value hijacks!
        if (cur == 0 && min_root_visits > 0 && nd.num_edges > 1 && nd.num_edges <= 16) {
            constexpr uint64_t kEndTurnRelics = RF_ORICHALCUM | RF_ART_OF_WAR | RF_POCKETWATCH | RF_RIPPLE_BASIN;
            constexpr uint64_t kEndTurnRelics2 = RF2_PAELS_TEARS | RF2_SCREAMING_FLAGON;
            const bool allow_force_endturn =
                ((nd.state.player.relic_mask & kEndTurnRelics) != 0) ||
                ((nd.state.player.relic_mask2 & kEndTurnRelics2) != 0);
            int32_t forced_e = -1;
            int32_t min_v = min_root_visits;
            float best_p = -1.0f;
            for (int k = 0; k < nd.num_edges; ++k) {
                int32_t ei = nd.edge_offset + k;
                const MctsEdge& e = tr.edges[ei];
                if (e.action == 0 && !allow_force_endturn) continue;
                if (e.visits < min_v || (e.visits == min_v && e.visits < min_root_visits && e.prior > best_p)) {
                    min_v = e.visits;
                    best_p = e.prior;
                    forced_e = ei;
                }
            }
            if (forced_e >= 0) return forced_e;
        }

        float sqrt_n = std::sqrt(static_cast<float>(std::max<int32_t>(1, nd.visits)));
        float fpu_val = nd.init_v - fpu_reduction;
        if (nd.visits > 1) {
            float tot_v = 0.0f;
            int32_t tot_n = 0;
            for (int k = 0; k < nd.num_edges; ++k) {
                const MctsEdge& e = tr.edges[nd.edge_offset + k];
                tot_v += e.value_sum;
                tot_n += e.visits;
            }
            if (tot_n > 0) fpu_val = (tot_v / static_cast<float>(tot_n)) - fpu_reduction;
        }

        int32_t best_e = nd.edge_offset;
        float best_score = -1e30f;
        for (int k = 0; k < nd.num_edges; ++k) {
            int32_t ei = nd.edge_offset + k;
            const MctsEdge& e = tr.edges[ei];
            float q = (e.visits > 0) ? (e.value_sum / static_cast<float>(e.visits)) : fpu_val;
            float u = c_puct * e.prior * sqrt_n / (1.0f + static_cast<float>(e.visits));
            float sc = q + u;
            if (sc > best_score) {
                best_score = sc;
                best_e = ei;
            }
        }
        return best_e;
    }

    // Exact MDP survival value bound for non-terminal alive leaves:
    // Surviving at player.hp > 0 is mathematically strictly better than dying on the spot.
    static inline float clamp_alive_leaf_value(const CombatState& st, float val) noexcept {
        if (st.done || st.player.hp <= 0) return val;
        const RewardConfig& cfg = global_reward_config();
        float cur_cost = compute_hp_cost(st, cfg);
        float denom = compute_hp_denom(st, cfg.hp_denom_mode);
        float die_r = std::clamp(static_cast<float>(st.start_hp) / denom, -0.5f, 1.5f);
        float die_cost = (die_r >= 0.0f)
            ? (cfg.hp_weight * (die_r + cfg.hp_quad * die_r * die_r))
            : (cfg.hp_weight * cfg.heal_weight * die_r);
        float rem_hp_cost = std::max(0.0f, die_cost - cur_cost);
        // Even vs best-case immediate death (100% enemy damage partial credit), being alive is strictly better!
        float min_alive_v = -(rem_hp_cost + cfg.loss_penalty - cfg.loss_dmg_coef) + 0.10f;
        float max_alive_v = cfg.win_reward + 0.50f;
        return std::clamp(val, min_alive_v, max_alive_v);
    }

    // Select one unexpanded leaf per world (1 sim = 1 visit; zero 4x terminal visit inflation!).
    // Returns number of non-terminal leaves written to the caller's contiguous obs buffers (0..n_worlds).
    int32_t select_leaves(
        int32_t* out_world_idx,
        int32_t* hand_ids, float* hand_feats,
        int32_t* enemy_ids, float* enemy_feats,
        float* globals, uint8_t* masks,
        int32_t* draw_ids = nullptr, uint8_t* draw_upg = nullptr,
        int32_t* disc_ids = nullptr, uint8_t* disc_upg = nullptr,
        float* relic_obs = nullptr,
        int32_t max_pile_obs = MAX_PILE_OBS)
    {
        int32_t batch_cnt = 0;

        for (int w = 0; w < n_worlds; ++w) {
            DeterminizedTree& tr = trees[w];
            tr.pending_leaf = -1;
            if (tr.nodes.empty()) continue;

            int32_t cur = 0;
            int depth_guard = 0;
            while (tr.nodes[cur].expanded && !tr.nodes[cur].terminal && depth_guard++ < 80) {
                const MctsNode& nd = tr.nodes[cur];
                if (nd.num_edges == 0) break;

                int32_t best_e = pick_puct_edge(tr, cur);

                if (tr.edges[best_e].child < 0) {
                    // Materialize child node via POD memcpy + step_action!
                    MctsNode child{};
                    child.parent = cur;
                    child.parent_edge = best_e;
                    std::memcpy(&child.state, &tr.nodes[cur].state, sizeof(CombatState));

                    RewardSnapshot rsnap = capture_reward_snapshot(child.state);
                    bool ok = step_action(child.state, tr.edges[best_e].action);
                    if (!ok && !child.state.done) {
                        if (child.state.choice.mode != CHOICE_NONE) step_first_legal_choice(child.state);
                        else end_player_turn(child.state);
                    }
                    float edge_gamma = (tr.edges[best_e].action == 0) ? gamma : 1.0f;
                    tr.edges[best_e].step_reward = compute_transition_reward(
                        rsnap, child.state, tr.edges[best_e].action, edge_gamma, use_shaping != 0);

                    if (child.state.done) {
                        child.terminal = 1;
                        child.terminal_val = 0.0f;
                    }

                    int32_t child_idx = static_cast<int32_t>(tr.nodes.size());
                    tr.nodes.push_back(child);
                    tr.edges[best_e].child = child_idx;
                    cur = child_idx;
                    break;
                } else {
                    cur = tr.edges[best_e].child;
                }
            }

            if (tr.nodes[cur].terminal) {
                backprop_node(tr, cur, tr.nodes[cur].terminal_val);
                continue;
            }

            if (!tr.nodes[cur].expanded) {
                tr.pending_leaf = cur;
                int b = batch_cnt++;
                out_world_idx[b] = w;
                encode_obs(
                    tr.nodes[cur].state,
                    hand_ids    + b * MAX_HAND,
                    hand_feats  + b * MAX_HAND * OBS_HAND_F,
                    enemy_ids   + b * MAX_ENEMIES,
                    enemy_feats + b * MAX_ENEMIES * OBS_ENEMY_F,
                    globals     + b * OBS_GLOBAL_F,
                    masks       + b * MAX_ACTIONS,
                    true);
                if (draw_ids && draw_upg && disc_ids && disc_upg) {
                    encode_pile_obs(
                        tr.nodes[cur].state, max_pile_obs,
                        draw_ids + b * max_pile_obs, draw_upg + b * max_pile_obs,
                        disc_ids + b * max_pile_obs, disc_upg + b * max_pile_obs);
                }
                if (relic_obs) {
                    encode_relic_obs(tr.nodes[cur].state, relic_obs + b * RELIC_OBS_DIM);
                }
            }
        }
        return batch_cnt;
    }

    // Select one unexpanded leaf per world for Micro v2.3 (MAX_ACTIONS_V23=112, 128-dim relics, 5-slot potions, 11 choice modes).
    int32_t select_leaves_v23(
        int32_t* out_world_idx,
        int32_t* hand_ids, float* hand_feats,
        int32_t* enemy_ids, float* enemy_feats,
        float* globals, uint8_t* masks_112,
        int32_t* draw_ids, uint8_t* draw_upg,
        int32_t* disc_ids, uint8_t* disc_upg,
        float* relic_obs_128,
        int32_t* potion_ids, float* potion_feats,
        int32_t* choice_card_ids, uint8_t* choice_card_upg,
        float* choice_mode_oh,
        int32_t max_pile_obs = MAX_PILE_OBS)
    {
        int32_t batch_cnt = 0;

        for (int w = 0; w < n_worlds; ++w) {
            DeterminizedTree& tr = trees[w];
            tr.pending_leaf = -1;
            if (tr.nodes.empty()) continue;

            int32_t cur = 0;
            int depth_guard = 0;
            while (tr.nodes[cur].expanded && !tr.nodes[cur].terminal && depth_guard++ < 80) {
                const MctsNode& nd = tr.nodes[cur];
                if (nd.num_edges == 0) break;

                int32_t best_e = pick_puct_edge(tr, cur);

                if (tr.edges[best_e].child < 0) {
                    MctsNode child{};
                    child.parent = cur;
                    child.parent_edge = best_e;
                    std::memcpy(&child.state, &tr.nodes[cur].state, sizeof(CombatState));

                    RewardSnapshot rsnap = capture_reward_snapshot(child.state);
                    bool ok = step_action(child.state, tr.edges[best_e].action);
                    if (!ok && !child.state.done) {
                        if (child.state.choice.mode != CHOICE_NONE) step_first_legal_choice(child.state);
                        else end_player_turn(child.state);
                    }
                    float edge_gamma = (tr.edges[best_e].action == 0) ? gamma : 1.0f;
                    tr.edges[best_e].step_reward = compute_transition_reward(
                        rsnap, child.state, tr.edges[best_e].action, edge_gamma, use_shaping != 0);

                    if (child.state.done) {
                        child.terminal = 1;
                        child.terminal_val = 0.0f;
                    }

                    int32_t child_idx = static_cast<int32_t>(tr.nodes.size());
                    tr.nodes.push_back(child);
                    tr.edges[best_e].child = child_idx;
                    cur = child_idx;
                    break;
                } else {
                    cur = tr.edges[best_e].child;
                }
            }

            if (tr.nodes[cur].terminal) {
                backprop_node(tr, cur, tr.nodes[cur].terminal_val);
                continue;
            }

            if (!tr.nodes[cur].expanded) {
                tr.pending_leaf = cur;
                int b = batch_cnt++;
                out_world_idx[b] = w;
                uint8_t* mk = masks_112 + b * MAX_ACTIONS_V23;
                encode_obs(
                    tr.nodes[cur].state,
                    hand_ids    + b * MAX_HAND,
                    hand_feats  + b * MAX_HAND * OBS_HAND_F,
                    enemy_ids   + b * MAX_ENEMIES,
                    enemy_feats + b * MAX_ENEMIES * OBS_ENEMY_F,
                    globals     + b * OBS_GLOBAL_F,
                    mk,
                    true);
                encode_mask_v23_extra(tr.nodes[cur].state, mk, true);
                encode_pile_obs(
                    tr.nodes[cur].state, max_pile_obs,
                    draw_ids + b * max_pile_obs, draw_upg + b * max_pile_obs,
                    disc_ids + b * max_pile_obs, disc_upg + b * max_pile_obs);
                encode_relics_obs_v23(tr.nodes[cur].state, relic_obs_128 + b * RELIC_OBS_DIM_V23);
                encode_potions_v23(
                    tr.nodes[cur].state,
                    potion_ids + b * MAX_POTIONS,
                    potion_feats + b * MAX_POTIONS * POTION_OBS_F);
                encode_choice_obs_v23(
                    tr.nodes[cur].state,
                    choice_card_ids + b * MAX_CHOICE_CANDS,
                    choice_card_upg + b * MAX_CHOICE_CANDS,
                    choice_mode_oh + b * NUM_CHOICE_MODES);
            }
        }
        return batch_cnt;
    }

    // Select one unexpanded leaf per world and return raw CombatState pointers (for E2E v2 / custom encoders).
    int32_t select_leaves_raw_states(
        int32_t* out_world_idx,
        const CombatState** out_states)
    {
        int32_t batch_cnt = 0;

        for (int w = 0; w < n_worlds; ++w) {
            DeterminizedTree& tr = trees[w];
            tr.pending_leaf = -1;
            if (tr.nodes.empty()) continue;

            int32_t cur = 0;
            int depth_guard = 0;
            while (tr.nodes[cur].expanded && !tr.nodes[cur].terminal && depth_guard++ < 80) {
                const MctsNode& nd = tr.nodes[cur];
                if (nd.num_edges == 0) break;

                int32_t best_e = pick_puct_edge(tr, cur);

                if (tr.edges[best_e].child < 0) {
                    MctsNode child{};
                    child.parent = cur;
                    child.parent_edge = best_e;
                    std::memcpy(&child.state, &tr.nodes[cur].state, sizeof(CombatState));

                    RewardSnapshot rsnap = capture_reward_snapshot(child.state);
                    bool ok = step_action(child.state, tr.edges[best_e].action);
                    if (!ok && !child.state.done) {
                        if (child.state.choice.mode != CHOICE_NONE) step_first_legal_choice(child.state);
                        else end_player_turn(child.state);
                    }
                    float edge_gamma = (tr.edges[best_e].action == 0) ? gamma : 1.0f;
                    tr.edges[best_e].step_reward = compute_transition_reward(
                        rsnap, child.state, tr.edges[best_e].action, edge_gamma, use_shaping != 0);

                    if (child.state.done) {
                        child.terminal = 1;
                        child.terminal_val = 0.0f;
                    }

                    int32_t child_idx = static_cast<int32_t>(tr.nodes.size());
                    tr.nodes.push_back(child);
                    tr.edges[best_e].child = child_idx;
                    cur = child_idx;
                    break;
                } else {
                    cur = tr.edges[best_e].child;
                }
            }

            if (tr.nodes[cur].terminal) {
                backprop_node(tr, cur, tr.nodes[cur].terminal_val);
                continue;
            }

            if (!tr.nodes[cur].expanded) {
                tr.pending_leaf = cur;
                int b = batch_cnt++;
                out_world_idx[b] = w;
                out_states[b] = &tr.nodes[cur].state;
            }
        }
        return batch_cnt;
    }

    // Expand each pending leaf using NN logits & value, then backpropagate to root!
    void expand_and_backprop(
        int32_t batch_cnt,
        const int32_t* world_idx,
        const float* logits_batch,
        const float* values_batch,
        const uint8_t* masks_batch,
        int32_t act_dim = MAX_ACTIONS)
    {
        const int32_t adim = std::clamp<int32_t>(act_dim, 1, MAX_ACTIONS_V23);
        for (int b = 0; b < batch_cnt; ++b) {
            int w = world_idx[b];
            DeterminizedTree& tr = trees[w];
            int32_t leaf_idx = tr.pending_leaf;
            tr.pending_leaf = -1;
            if (leaf_idx < 0 || leaf_idx >= static_cast<int32_t>(tr.nodes.size())) continue;

            const float* lg = logits_batch + b * adim;
            const uint8_t* mk = masks_batch + b * adim;
            float val = values_batch[b];

            // Compute temperature-scaled masked softmax priors over legal actions
            float inv_temp = 1.0f / std::max<float>(0.1f, prior_temp);
            float max_l = -1e30f;
            int legal_cnt = 0;
            for (int a = 0; a < adim; ++a) {
                if (mk[a]) {
                    legal_cnt++;
                    float sl = lg[a] * inv_temp;
                    if (sl > max_l) max_l = sl;
                }
            }

            MctsNode& nd = tr.nodes[leaf_idx];
            val = clamp_alive_leaf_value(nd.state, val);
            nd.edge_offset = static_cast<int32_t>(tr.edges.size());
            nd.num_edges = 0;
            nd.init_v = val;
            nd.expanded = 1;

            if (legal_cnt > 0) {
                float sum_exp = 0.0f;
                float probs[MAX_ACTIONS_V23];
                for (int a = 0; a < adim; ++a) {
                    if (mk[a]) {
                        probs[a] = std::exp(lg[a] * inv_temp - max_l);
                        sum_exp += probs[a];
                    } else {
                        probs[a] = 0.0f;
                    }
                }
                float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : (1.0f / static_cast<float>(legal_cnt));
                float mix_eps = (leaf_idx == 0 && legal_cnt > 1) ? root_eps : 0.0f;
                // Per-world stochastic Dirichlet(alpha=0.5) exploration noise (NOT deterministic uniform!)
                // so different worlds probe different actions and Completed-Q cleanly evaluates them.
                float dir_noise[MAX_ACTIONS_V23] = {};
                if (mix_eps > 0.0f) {
                    float d_sum = 0.0f;
                    Rng& nrng = nd.state.combat_rng;
                    for (int a = 0; a < adim; ++a) {
                        if (mk[a]) {
                            // Gamma(0.5) approx via -log(u1)*u2^2 -> peaked sparse Dirichlet samples!
                            float u1 = std::max<float>(1e-6f, nrng.next_float(1.0f));
                            float u2 = std::max<float>(1e-6f, nrng.next_float(1.0f));
                            float g = -std::log(u1) * (u2 * u2);
                            dir_noise[a] = g;
                            d_sum += g;
                        }
                    }
                    float inv_d = (d_sum > 1e-8f) ? (1.0f / d_sum) : (1.0f / static_cast<float>(legal_cnt));
                    for (int a = 0; a < adim; ++a) {
                        if (mk[a]) dir_noise[a] *= inv_d;
                    }
                }
                constexpr uint32_t kActiveComboRelics =
                    RF_NUNCHAKU | RF_PEN_NIB | RF_ORNAMENTAL_FAN | RF_KUNAI |
                    RF_SHURIKEN | RF_LETTER_OPENER;
                constexpr uint64_t kEndTurnRelics =
                    RF_ORICHALCUM | RF_ART_OF_WAR | RF_POCKETWATCH | RF_RIPPLE_BASIN;
                constexpr uint64_t kEndTurnRelics2 =
                    RF2_PAELS_TEARS | RF2_SCREAMING_FLAGON;
                const bool relic_card_floor = (leaf_idx == 0 && legal_cnt > 2 &&
                    (nd.state.player.relic_mask & kActiveComboRelics) != 0);
                const bool relic_endturn_floor = (leaf_idx == 0 && legal_cnt > 1 && mk[0] &&
                    (((nd.state.player.relic_mask & kEndTurnRelics) != 0) ||
                     ((nd.state.player.relic_mask2 & kEndTurnRelics2) != 0)));
                int card_legal_cnt = 0;
                if (relic_card_floor) {
                    for (int a = 1; a < adim; ++a) if (mk[a]) card_legal_cnt++;
                }
                const float relic_card_unif = (relic_card_floor && card_legal_cnt > 0)
                    ? (0.10f / static_cast<float>(card_legal_cnt)) : 0.0f;
                for (int a = 0; a < adim; ++a) {
                    if (mk[a]) {
                        MctsEdge e{};
                        e.action = static_cast<uint8_t>(a);
                        float p = probs[a] * inv_sum;
                        if (relic_card_floor && card_legal_cnt > 0) {
                            p = (a >= 1) ? (0.90f * p + relic_card_unif) : (0.90f * p);
                        }
                        if (relic_endturn_floor) {
                            p = (a == 0) ? (0.85f * p + 0.15f) : (0.85f * p);
                        }
                        e.prior = (mix_eps > 0.0f) ? ((1.0f - mix_eps) * p + mix_eps * dir_noise[a]) : p;
                        e.child = -1;
                        tr.edges.push_back(e);
                        nd.num_edges++;
                    }
                }
            }

            backprop_node(tr, leaf_idx, val);
        }
    }

    // Expand root node (idx 0) across all worlds directly from pre-computed root NN logits & value
    // (saves 1 full n_worlds GPU forward pass per step while keeping per-world stochastic Dirichlet noise!).
    void expand_all_roots_from_nn(const float* root_lg, float root_val, const uint8_t* root_mk, int32_t act_dim = MAX_ACTIONS) {
        for (int w = 0; w < n_worlds; ++w) {
            DeterminizedTree& tr = trees[w];
            if (tr.nodes.empty() || tr.nodes[0].terminal || tr.nodes[0].expanded) continue;
            tr.pending_leaf = 0;
            int32_t w_idx = w;
            expand_and_backprop(1, &w_idx, root_lg, &root_val, root_mk, act_dim);
        }
    }

    // Fixed-slot (zero-compaction) leaf selection for lock-free multithreaded + CUDA-Graph batching:
    // World w always writes directly into row w (valid_w[w] = 1 if pending leaf, 0 otherwise).
    void select_leaves_slots(
        uint8_t* valid_w,
        int32_t* hand_ids, float* hand_feats,
        int32_t* enemy_ids, float* enemy_feats,
        float* globals, uint8_t* masks,
        int32_t* draw_ids = nullptr, uint8_t* draw_upg = nullptr,
        int32_t* disc_ids = nullptr, uint8_t* disc_upg = nullptr,
        float* relic_obs = nullptr,
        int32_t max_pile_obs = MAX_PILE_OBS)
    {
        for (int w = 0; w < n_worlds; ++w) {
            valid_w[w] = 0;
            DeterminizedTree& tr = trees[w];
            tr.pending_leaf = -1;
            if (tr.nodes.empty()) continue;

            int32_t cur = 0;
            int depth_guard = 0;
            while (tr.nodes[cur].expanded && !tr.nodes[cur].terminal && depth_guard++ < 80) {
                const MctsNode& nd = tr.nodes[cur];
                if (nd.num_edges == 0) break;

                int32_t best_e = pick_puct_edge(tr, cur);

                if (tr.edges[best_e].child < 0) {
                    MctsNode child{};
                    child.parent = cur;
                    child.parent_edge = best_e;
                    std::memcpy(&child.state, &tr.nodes[cur].state, sizeof(CombatState));

                    RewardSnapshot rsnap = capture_reward_snapshot(child.state);
                    bool ok = step_action(child.state, tr.edges[best_e].action);
                    if (!ok && !child.state.done) {
                        if (child.state.choice.mode != CHOICE_NONE) step_first_legal_choice(child.state);
                        else end_player_turn(child.state);
                    }
                    float edge_gamma = (tr.edges[best_e].action == 0) ? gamma : 1.0f;
                    tr.edges[best_e].step_reward = compute_transition_reward(
                        rsnap, child.state, tr.edges[best_e].action, edge_gamma, use_shaping != 0);

                    if (child.state.done) {
                        child.terminal = 1;
                        child.terminal_val = 0.0f;
                    }

                    int32_t child_idx = static_cast<int32_t>(tr.nodes.size());
                    tr.nodes.push_back(child);
                    tr.edges[best_e].child = child_idx;
                    cur = child_idx;
                    break;
                } else {
                    cur = tr.edges[best_e].child;
                }
            }

            if (tr.nodes[cur].terminal) {
                backprop_node(tr, cur, tr.nodes[cur].terminal_val);
                continue;
            }

            if (!tr.nodes[cur].expanded) {
                tr.pending_leaf = cur;
                valid_w[w] = 1;
                encode_obs(
                    tr.nodes[cur].state,
                    hand_ids    + w * MAX_HAND,
                    hand_feats  + w * MAX_HAND * OBS_HAND_F,
                    enemy_ids   + w * MAX_ENEMIES,
                    enemy_feats + w * MAX_ENEMIES * OBS_ENEMY_F,
                    globals     + w * OBS_GLOBAL_F,
                    masks       + w * MAX_ACTIONS,
                    true);
                if (draw_ids && draw_upg && disc_ids && disc_upg) {
                    encode_pile_obs(
                        tr.nodes[cur].state, max_pile_obs,
                        draw_ids + w * max_pile_obs, draw_upg + w * max_pile_obs,
                        disc_ids + w * max_pile_obs, disc_upg + w * max_pile_obs);
                }
                if (relic_obs) {
                    encode_relic_obs(tr.nodes[cur].state, relic_obs + w * RELIC_OBS_DIM);
                }
            }
        }
    }

    // Fixed-slot v2.3 leaf selection for lock-free multithreaded + GPU batching
    void select_leaves_slots_v23(
        uint8_t* valid_w,
        int32_t* hand_ids, float* hand_feats,
        int32_t* enemy_ids, float* enemy_feats,
        float* globals, uint8_t* masks_112,
        int32_t* draw_ids, uint8_t* draw_upg,
        int32_t* disc_ids, uint8_t* disc_upg,
        float* relic_obs_128,
        int32_t* potion_ids, float* potion_feats,
        int32_t* choice_card_ids, uint8_t* choice_card_upg,
        float* choice_mode_oh,
        int32_t max_pile_obs = MAX_PILE_OBS)
    {
        for (int w = 0; w < n_worlds; ++w) {
            valid_w[w] = 0;
            DeterminizedTree& tr = trees[w];
            tr.pending_leaf = -1;
            if (tr.nodes.empty()) continue;

            int32_t cur = 0;
            int depth_guard = 0;
            while (tr.nodes[cur].expanded && !tr.nodes[cur].terminal && depth_guard++ < 80) {
                const MctsNode& nd = tr.nodes[cur];
                if (nd.num_edges == 0) break;

                int32_t best_e = pick_puct_edge(tr, cur);

                if (tr.edges[best_e].child < 0) {
                    MctsNode child{};
                    child.parent = cur;
                    child.parent_edge = best_e;
                    std::memcpy(&child.state, &tr.nodes[cur].state, sizeof(CombatState));

                    RewardSnapshot rsnap = capture_reward_snapshot(child.state);
                    bool ok = step_action(child.state, tr.edges[best_e].action);
                    if (!ok && !child.state.done) {
                        if (child.state.choice.mode != CHOICE_NONE) step_first_legal_choice(child.state);
                        else end_player_turn(child.state);
                    }
                    float edge_gamma = (tr.edges[best_e].action == 0) ? gamma : 1.0f;
                    tr.edges[best_e].step_reward = compute_transition_reward(
                        rsnap, child.state, tr.edges[best_e].action, edge_gamma, use_shaping != 0);

                    if (child.state.done) {
                        child.terminal = 1;
                        child.terminal_val = 0.0f;
                    }

                    int32_t child_idx = static_cast<int32_t>(tr.nodes.size());
                    tr.nodes.push_back(child);
                    tr.edges[best_e].child = child_idx;
                    cur = child_idx;
                    break;
                } else {
                    cur = tr.edges[best_e].child;
                }
            }

            if (tr.nodes[cur].terminal) {
                backprop_node(tr, cur, tr.nodes[cur].terminal_val);
                continue;
            }

            if (!tr.nodes[cur].expanded) {
                tr.pending_leaf = cur;
                valid_w[w] = 1;
                uint8_t* mk = masks_112 + w * MAX_ACTIONS_V23;
                encode_obs(
                    tr.nodes[cur].state,
                    hand_ids    + w * MAX_HAND,
                    hand_feats  + w * MAX_HAND * OBS_HAND_F,
                    enemy_ids   + w * MAX_ENEMIES,
                    enemy_feats + w * MAX_ENEMIES * OBS_ENEMY_F,
                    globals     + w * OBS_GLOBAL_F,
                    mk,
                    true);
                encode_mask_v23_extra(tr.nodes[cur].state, mk, true);
                encode_pile_obs(
                    tr.nodes[cur].state, max_pile_obs,
                    draw_ids + w * max_pile_obs, draw_upg + w * max_pile_obs,
                    disc_ids + w * max_pile_obs, disc_upg + w * max_pile_obs);
                encode_relics_obs_v23(tr.nodes[cur].state, relic_obs_128 + w * RELIC_OBS_DIM_V23);
                encode_potions_v23(
                    tr.nodes[cur].state,
                    potion_ids + w * MAX_POTIONS,
                    potion_feats + w * MAX_POTIONS * POTION_OBS_F);
                encode_choice_obs_v23(
                    tr.nodes[cur].state,
                    choice_card_ids + w * MAX_CHOICE_CANDS,
                    choice_card_upg + w * MAX_CHOICE_CANDS,
                    choice_mode_oh + w * NUM_CHOICE_MODES);
            }
        }
    }

    // Fixed-slot expand & backprop: reads directly from row w where valid_w[w] == 1.
    void expand_and_backprop_slots(
        const uint8_t* valid_w,
        const float* logits_slots,
        const float* values_slots,
        const uint8_t* masks_slots,
        int32_t act_dim = MAX_ACTIONS)
    {
        const int32_t adim = std::clamp<int32_t>(act_dim, 1, MAX_ACTIONS_V23);
        for (int w = 0; w < n_worlds; ++w) {
            if (!valid_w[w]) continue;
            int32_t w_idx = w;
            expand_and_backprop(
                1, &w_idx,
                logits_slots + w * adim,
                values_slots + w,
                masks_slots  + w * adim,
                adim);
        }
    }

    // Aggregate root visit counts & mean Q across all `n_worlds` determinized trees!
    int32_t get_best_action(float* out_visits = nullptr, float* out_q = nullptr, int32_t act_dim = MAX_ACTIONS) const noexcept {
        const int32_t adim = std::clamp<int32_t>(act_dim, 1, MAX_ACTIONS_V23);
        float visits[MAX_ACTIONS_V23] = {};
        float vsums[MAX_ACTIONS_V23]  = {};

        for (int w = 0; w < n_worlds; ++w) {
            const DeterminizedTree& tr = trees[w];
            if (tr.nodes.empty() || !tr.nodes[0].expanded) continue;
            const MctsNode& root = tr.nodes[0];
            for (int k = 0; k < root.num_edges; ++k) {
                const MctsEdge& e = tr.edges[root.edge_offset + k];
                if (e.action < MAX_ACTIONS_V23) {
                    visits[e.action] += static_cast<float>(e.visits);
                    vsums[e.action]  += e.value_sum;
                }
            }
        }

        int32_t best_act = 0;
        float best_vis = -1.0f;
        float best_q   = -1e30f;
        float total_vis = 0.0f;
        for (int a = 0; a < adim; ++a) total_vis += visits[a];
        for (int a = 0; a < adim; ++a) {
            float q = (visits[a] > 0.0f) ? (vsums[a] / visits[a]) : -1e9f;
            if (out_visits) out_visits[a] = visits[a];
            if (out_q)      out_q[a] = q;
            if (visits[a] > best_vis || (visits[a] == best_vis && visits[a] > 0.0f && q > best_q)) {
                best_vis = visits[a];
                best_q   = q;
                best_act = a;
            }
        }
        // Safe one-sided anti-prior-inertia guard (ONLY when argmax-visits picks END_TURN a==0):
        // Never allow a shallow END_TURN to override a deep card play. Conversely, if END_TURN only
        // leads on visits due to a high stale NN prior, while a well-explored action (a >= 1,
        // visits >= max(32, 10% of total)) achieves strictly higher deep Q than END_TURN, take it!
        if (best_act == 0 && total_vis >= 64.0f) {
            const float min_card_vis = std::max<float>(32.0f, total_vis * 0.10f);
            float best_card_q = best_q;
            int32_t best_card_act = 0;
            for (int a = 1; a < adim; ++a) {
                if (visits[a] >= min_card_vis) {
                    float q = vsums[a] / visits[a];
                    if (q > best_card_q + 0.002f) {
                        best_card_q = q;
                        best_card_act = a;
                    }
                }
            }
            if (best_card_act > 0) best_act = best_card_act;
        }
        return best_act;
    }

    // Export per-action raw visits[act_dim], exact mean Q(a)[act_dim], and best_q = Q(a*)
    // for Gumbel-MuZero / Completed-Q Improved Policy distillation (zero exploratory-visit leakage!).
    int32_t get_root_stats(float* out_visits, float* out_action_q, float* out_best_q, int32_t act_dim = MAX_ACTIONS) const noexcept {
        const int32_t adim = std::clamp<int32_t>(act_dim, 1, MAX_ACTIONS_V23);
        float visits[MAX_ACTIONS_V23] = {};
        float vsums[MAX_ACTIONS_V23]  = {};

        for (int w = 0; w < n_worlds; ++w) {
            const DeterminizedTree& tr = trees[w];
            if (tr.nodes.empty() || !tr.nodes[0].expanded) continue;
            const MctsNode& root = tr.nodes[0];
            for (int k = 0; k < root.num_edges; ++k) {
                const MctsEdge& e = tr.edges[root.edge_offset + k];
                if (e.action < MAX_ACTIONS_V23) {
                    visits[e.action] += static_cast<float>(e.visits);
                    vsums[e.action]  += e.value_sum;
                }
            }
        }

        int32_t best_act = 0;
        float best_vis = -1.0f;
        float best_q   = -1e30f;
        for (int a = 0; a < adim; ++a) {
            float q = (visits[a] > 0.0f) ? (vsums[a] / visits[a]) : 0.0f;
            if (out_visits)   out_visits[a] = visits[a];
            if (out_action_q) out_action_q[a] = q;
            if (visits[a] > best_vis || (visits[a] == best_vis && visits[a] > 0.0f && q > best_q)) {
                best_vis = visits[a];
                best_q   = q;
                best_act = a;
            }
        }
        if (out_best_q) *out_best_q = (best_vis > 0.0f) ? best_q : -1e5f;
        return best_act;
    }

    // Legacy wrapper kept for backward compatibility
    int32_t get_root_policy_and_q(float* out_pi, float* out_mean_q) const noexcept {
        float vis[MAX_ACTIONS] = {};
        float aq[MAX_ACTIONS] = {};
        float bq = -1e5f;
        int32_t best_act = get_root_stats(vis, aq, &bq);
        float tot = 0.0f;
        for (int a = 0; a < MAX_ACTIONS; ++a) tot += vis[a];
        float inv = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
        if (out_pi) for (int a = 0; a < MAX_ACTIONS; ++a) out_pi[a] = vis[a] * inv;
        if (out_mean_q) *out_mean_q = bq;
        return best_act;
    }
};

} // namespace sts2
