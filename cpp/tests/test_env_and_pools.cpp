#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "../src/env_c_api.cpp"

static int g_passed = 0;
static int g_failed = 0;

static void check(bool cond, const char* name) {
    if (cond) {
        g_passed++;
        std::printf("[PASS] %s\n", name);
    } else {
        g_failed++;
        std::printf("[FAIL] %s\n", name);
    }
}

static void test_post_combat_map_and_event() {
    bool ok_map = true;
    int checked = 0;
    for (int trial = 0; trial < 100; ++trial) {
        for (int act = 1; act <= 3; ++act) {
            RunState snap;
            run_reset(snap, 90000ULL + trial * 31ULL + act, 10, 0.0f);
            if (act > 1) enter_act(snap, static_cast<uint8_t>(act));
            snap.phase = PHASE_MAP;
            int target_row = 1 + (trial % std::max(1, snap.map.boss_row() - 3));
            for (int step_r = 0; step_r < target_row; ++step_r) {
                uint8_t cm = snap.map.get_next_col_mask(false);
                if (!cm) break;
                int cols[MAP_WIDTH], nc = 0;
                for (int c = 0; c < MAP_WIDTH; ++c) if (cm & (1u << c)) cols[nc++] = c;
                int pick = cols[(trial + step_r) % nc];
                snap.map.cur_row++;
                snap.map.cur_col = static_cast<int8_t>(pick);
                snap.floor++;
            }
            const int old_row = snap.map.cur_row;
            const int old_col = snap.map.cur_col;
            const uint8_t old_cm = snap.map.child_mask[old_row][old_col];
            const int old_floor = snap.floor;
            if (old_row + 1 >= snap.map.boss_row() || old_cm == 0) continue;

            RunState pc = snap;
            pc.current_room_type = (act == 2) ? MPT_ELITE : MPT_MONSTER;
            advance_post_combat_map_node_v3(pc, 0);
            if (pc.map.cur_row != old_row + 1 ||
                pc.floor != old_floor + 1 ||
                !(old_cm & (1u << pc.map.cur_col)) ||
                !pc.map.exists[pc.map.cur_row][pc.map.cur_col] ||
                pc.map.get_next_col_mask(false) == 0 ||
                pc.phase != PHASE_MAP) {
                ok_map = false;
            }
            checked++;
        }
    }
    check(ok_map && checked >= 250,
          "1a. post_combat_states lands on valid child_mask node with 0% invalid map nodes");

    {
        RunState ev_snap;
        run_reset(ev_snap, 91002, 10, 0.0f);
        ev_snap.phase = PHASE_MAP;
        uint8_t m0 = ev_snap.map.get_next_col_mask(false);
        int col1 = 0;
        for (int c = 0; c < MAP_WIDTH; ++c) if (m0 & (1u << c)) { col1 = c; break; }
        ev_snap.map.cur_row = 1;
        ev_snap.map.cur_col = static_cast<int8_t>(col1);
        ev_snap.floor = 1;
        ev_snap.phase = PHASE_EVENT;
        ev_snap.current_room_type = MPT_UNKNOWN;

        E2Ev3VectorEnv* v3 = e2e_v3_vec_create(1, 91001, 10, 1, 0);
        v3->pools[0].push(ev_snap, 0, 9, 1);
        spawn_from_pool_v3(*v3, 0, 0, 12345ULL);
        bool flag_set = (v3->practice_from_event[0] == 1);
        for (int e = 0; e < v3->envs[0].combat.num_enemies; ++e) {
            v3->envs[0].combat.enemies[e].hp = 0; v3->envs[0].combat.enemies[e].alive = 0;
        }
        v3->envs[0].combat.done = 1; v3->envs[0].combat.won = 1;
        std::vector<float> vg(OBS_GLOBAL_F), vrb(OBS_RELIC_BITS), vaf(OBS_MAX_ACTIVE * OBS_TOKEN_F), vcf(OBS_MAX_CANDS * OBS_CAND_F);
        std::vector<int32_t> vat(OBS_MAX_ACTIVE), vae(OBS_MAX_ACTIVE), vde(OBS_MAX_DECK_BAG), vre(OBS_MAX_RELIC_BAG);
        std::vector<uint8_t> vdc(OBS_MAX_DECK_BAG * 3), vdm(OBS_MAX_DECK_BAG * 2), vet(OBS_MAX_ENEMIES), vcm(OBS_MAX_CANDS), vim(1);
        std::vector<int16_t> vpi(OBS_MAX_POWERS), vpa(OBS_MAX_POWERS), vei(OBS_MAX_ENEMIES * OBS_MAX_POWERS), vea(OBS_MAX_ENEMIES * OBS_MAX_POWERS);
        std::vector<int16_t> vcs(OBS_MAX_CANDS), vcd(OBS_MAX_CANDS), vcsem(OBS_MAX_CANDS);
        e2e_v3_vec_get_obs(v3, vg.data(), vrb.data(), vat.data(), vae.data(), vaf.data(),
                           vde.data(), vdc.data(), vdm.data(), vre.data(),
                           vpi.data(), vpa.data(), vet.data(), vei.data(), vea.data(),
                           vcm.data(), vcs.data(), vcd.data(), vcsem.data(), vcf.data(), vim.data(),
                           nullptr, nullptr, nullptr, nullptr);
        int32_t cact = 0;
        float rw = 0, rm = 0, cehp = 0, phd = 0, pes = 0;
        uint8_t dn = 0, wn = 0, wp = 0, ce = 0, ea = 0, ef = 0, pdbw = 0;
        int8_t ppid = -1;
        int16_t ehp = 0;
        e2e_v3_vec_step_batch(v3, &cact, vg.data(), vrb.data(), vat.data(), vae.data(), vaf.data(),
                              vde.data(), vdc.data(), vdm.data(), vre.data(),
                              vpi.data(), vpa.data(), vet.data(), vei.data(), vea.data(),
                              vcm.data(), vcs.data(), vcd.data(), vcsem.data(), vcf.data(), vim.data(),
                              nullptr, nullptr, nullptr, nullptr,
                              &rw, &rm, &dn, &wn, &wp, &ppid, &ce, &cehp, &ea, &ef, &ehp, &phd, &pes, &pdbw);
        const RunState& pc = v3->post_combat_states[0];
        bool ok_ev = (flag_set && dn == 1 && wn == 1 &&
                      pc.floor == 1 && pc.map.cur_row == 1 && pc.map.cur_col == col1 && pc.phase == PHASE_MAP);
        e2e_v3_vec_destroy(v3);
        check(ok_ev, "1b. PHASE_EVENT combat practice does NOT double-bump floor/cur_row");
    }
}

static void test_passive_pools_and_doubleboss() {
    E2Ev3VectorEnv* v = e2e_v3_vec_create(5, 10001, 10, 1, 0);
    v->combat_practice_prob = 0.5f;
    enter_act(v->envs[0], 2); v->envs[0].phase = PHASE_MAP; v->envs[0].map.cur_row = 0; v->envs[0].hp = 70;
    enter_act(v->envs[1], 3); v->envs[1].phase = PHASE_MAP; v->envs[1].map.cur_row = 0; v->envs[1].hp = 70;
    enter_act(v->envs[2], 2); v->envs[2].phase = PHASE_MAP; v->envs[2].map.cur_row = 6; v->envs[2].hp = 70;
    enter_act(v->envs[3], 3); v->envs[3].phase = PHASE_MAP; v->envs[3].map.cur_row = static_cast<int8_t>(v->envs[3].map.boss_row() - 1); v->envs[3].hp = 70;
    enter_act(v->envs[4], 3); v->envs[4].phase = PHASE_MAP; v->envs[4].map.cur_row = 6; v->envs[4].hp = 70;
    for (int i = 0; i < 5; ++i) {
        v->envs[i].potions[0] = PotionId::FIRE_POTION;
        run_recount_potions(v->envs[i]);
    }
    std::vector<float> vg(5 * OBS_GLOBAL_F), vrb(5 * OBS_RELIC_BITS), vaf(5 * OBS_MAX_ACTIVE * OBS_TOKEN_F), vcf(5 * OBS_MAX_CANDS * OBS_CAND_F);
    std::vector<int32_t> vat(5 * OBS_MAX_ACTIVE), vae(5 * OBS_MAX_ACTIVE), vde(5 * OBS_MAX_DECK_BAG), vre(5 * OBS_MAX_RELIC_BAG);
    std::vector<uint8_t> vdc(5 * OBS_MAX_DECK_BAG * 3), vdm(5 * OBS_MAX_DECK_BAG * 2), vet(5 * OBS_MAX_ENEMIES), vcm(5 * OBS_MAX_CANDS), vim(5);
    std::vector<int16_t> vpi(5 * OBS_MAX_POWERS), vpa(5 * OBS_MAX_POWERS), vei(5 * OBS_MAX_ENEMIES * OBS_MAX_POWERS), vea(5 * OBS_MAX_ENEMIES * OBS_MAX_POWERS);
    std::vector<int16_t> vcs(5 * OBS_MAX_CANDS), vcd(5 * OBS_MAX_CANDS), vcsem(5 * OBS_MAX_CANDS);
    e2e_v3_vec_get_obs(v, vg.data(), vrb.data(), vat.data(), vae.data(), vaf.data(),
                       vde.data(), vdc.data(), vdm.data(), vre.data(),
                       vpi.data(), vpa.data(), vet.data(), vei.data(), vea.data(),
                       vcm.data(), vcs.data(), vcd.data(), vcsem.data(), vcf.data(), vim.data(),
                       nullptr, nullptr, nullptr, nullptr);
    int32_t cacts[5] = {};
    for (int i = 0; i < 5; ++i) {
        for (int c = 0; c < OBS_MAX_CANDS; ++c) {
            if (vcm[i * OBS_MAX_CANDS + c] && v->cur_cand_env_acts[i * OBS_MAX_CANDS + c] == ACT_EXT_OOC_DISCARD_START) {
                cacts[i] = c; break;
            }
        }
    }
    float rw[5], rm[5], cehp[5], phd[5], pes[5];
    uint8_t dn[5], wn[5], wp[5], ce[5], ea[5], ef[5], pdbw[5];
    int8_t ppid[5];
    int16_t ehp[5];
    e2e_v3_vec_step_batch(v, cacts, vg.data(), vrb.data(), vat.data(), vae.data(), vaf.data(),
                          vde.data(), vdc.data(), vdm.data(), vre.data(),
                          vpi.data(), vpa.data(), vet.data(), vei.data(), vea.data(),
                          vcm.data(), vcs.data(), vcd.data(), vcsem.data(), vcf.data(), vim.data(),
                          nullptr, nullptr, nullptr, nullptr,
                          rw, rm, dn, wn, wp, ppid, ce, cehp, ea, ef, ehp, phd, pes, pdbw);
    bool pools_ok = (v->pools[1].count == 1 && v->pools[1].norm_items[0].state.map.cur_row == 6 && v->pools[1].norm_items[0].room_kind == 1 &&
                     v->pools[2].count == 1 && v->pools[2].norm_items[0].state.map.cur_row == 6 &&
                     v->pools[3].count == 1 && v->pools[3].norm_items[0].state.map.cur_row == v->pools[3].norm_items[0].state.map.boss_row() - 1);
    bool p1_no_a2boss = true;
    for (int sd = 1; sd <= 30; ++sd) {
        spawn_from_pool_v3(*v, 0, 1, sd * 1315423911ULL);
        if (v->envs[0].act == 2 && v->envs[0].current_room_type == MPT_BOSS) p1_no_a2boss = false;
    }
    spawn_from_pool_v3(*v, 0, 3, 77777ULL);
    bool b1_row_ok = (v->envs[0].map.cur_row == v->envs[0].map.boss_row() && v->envs[0].is_combat_practice == 2);
    for (int e = 0; e < v->envs[0].combat.num_enemies; ++e) {
        v->envs[0].combat.enemies[e].hp = 0; v->envs[0].combat.enemies[e].alive = 0;
    }
    v->envs[0].combat.done = 1; v->envs[0].combat.won = 1;
    run_step_ext(v->envs[0], 0);
    bool b2_row_ok = (v->envs[0].map.cur_row == v->envs[0].map.second_boss_row() && v->envs[0].boss_stage == 1);
    e2e_v3_vec_destroy(v);
    check(pools_ok && p1_no_a2boss && b1_row_ok && b2_row_ok,
          "2. Pool 1/2/3 readiness gating & Pool 3 DoubleBoss boss_row/second_boss_row parity");
}

static void test_two_ring_pool_fifo_and_failure_sampling() {
    SnapshotPoolV3 pool;
    RunState st{};
    run_reset(st, 424242ULL, 10, 0.0f);

    // Fill fail ring past capacity (600 > 512) and normal ring past capacity (600 > 512)
    for (int i = 0; i < 600; ++i) {
        st.gold = i;
        pool.push(st, 2, 0, /*is_fail=*/1);
    }
    for (int i = 0; i < 600; ++i) {
        st.gold = 10000 + i;
        pool.push(st, 2, 0, /*is_fail=*/0);
    }
    bool caps_ok = (pool.fail_count == 512 && pool.norm_count == 512 && pool.count == 1024);
    // Oldest entries (gold < 88 in fail, gold < 10088 in norm) must have been evicted by FIFO!
    bool fifo_ok = true;
    for (int i = 0; i < 512; ++i) {
        if (pool.fail_items[i].state.gold < 88) fifo_ok = false;
        if (pool.norm_items[i].state.gold < 10088) fifo_ok = false;
    }

    // Pool 3 scenario: 512 normal + 64 failures => smoothed p_fail = min(0.5, 64/64) = 0.50!
    SnapshotPoolV3 p3;
    for (int i = 0; i < 512; ++i) { st.gold = i; p3.push(st, 2, 0, 0); }
    for (int i = 0; i < 64; ++i)  { st.gold = 5000 + i; p3.push(st, 2, 0, 1); }
    int fail_draws = 0;
    const int N = 4000;
    for (int k = 0; k < N; ++k) {
        uint64_t sd = static_cast<uint64_t>(k + 1) * 0x9E3779B97F4A7C15ULL;
        const PracticeSnapshotV3& ps = p3.sample(sd, /*prefer_fail_half=*/true);
        if (ps.is_failure) fail_draws++;
    }
    double frac = static_cast<double>(fail_draws) / static_cast<double>(N);
    bool p3_half_ok = (frac > 0.45 && frac < 0.55);

    // Small failure count (16 failures): smoothed p_fail = 16/64 = 0.25 (no extreme oversampling)
    SnapshotPoolV3 p3_small;
    for (int i = 0; i < 512; ++i) { st.gold = i; p3_small.push(st, 2, 0, 0); }
    for (int i = 0; i < 16; ++i)  { st.gold = 5000 + i; p3_small.push(st, 2, 0, 1); }
    int small_draws = 0;
    for (int k = 0; k < N; ++k) {
        uint64_t sd = static_cast<uint64_t>(k + 10001) * 0x9E3779B97F4A7C15ULL;
        if (p3_small.sample(sd, true).is_failure) small_draws++;
    }
    double sfrac = static_cast<double>(small_draws) / static_cast<double>(N);
    bool small_ok = (sfrac > 0.20 && sfrac < 0.30);

    check(caps_ok && fifo_ok && p3_half_ok && small_ok,
          "3. Two-ring SnapshotPoolV3 FIFO anti-fossilization & smoothed 50% failure sampling");
}

static void test_card_ban() {
    // 4a. Single-group Card-Pool Banning: 0 banned cards across 300 rewards + 100 shops + 100 specific rewards
    E2Ev3VectorEnv* v = e2e_v3_vec_create(2, 55555ULL, 10, 1, 0);
    e2e_v3_vec_set_character(v, 1); // Silent
    const int32_t bans[6] = {
        static_cast<int32_t>(CardId::FOOTWORK),
        static_cast<int32_t>(CardId::NOXIOUS_FUMES),
        static_cast<int32_t>(CardId::ACCELERANT),
        static_cast<int32_t>(CardId::BACKFLIP),
        static_cast<int32_t>(CardId::DEADLY_POISON),
        static_cast<int32_t>(CardId::BOUNCING_FLASK),
    };
    e2e_v3_vec_set_card_ban(v, 1.0f, bans, 6);
    e2e_v3_vec_reset_all(v, 77777ULL);
    bool ban_zero_leaks = (v->envs[0].ban_count == 6);
    RunState& r = v->envs[0];
    for (int t = 0; t < 300; ++t) {
        populate_card_reward(r, t % 3);
        for (int i = 0; i < r.num_card_offers; ++i) {
            if (is_card_banned(r, r.card_offers[i].id)) ban_zero_leaks = false;
        }
    }
    for (int t = 0; t < 100; ++t) {
        enter_shop_room(r);
        for (int i = 0; i < 5; ++i) {
            if (is_card_banned(r, r.shop.cards[i].id)) ban_zero_leaks = false;
        }
    }
    for (int t = 0; t < 100; ++t) {
        populate_specific_card_reward(r, static_cast<uint8_t>(2 + (t % 3)), 0, 0);
        for (int i = 0; i < r.num_card_offers; ++i) {
            if (is_card_banned(r, r.card_offers[i].id)) ban_zero_leaks = false;
        }
    }
    // 4b. Multi-Group Card-Pool Banning: samples across 2 disjoint groups and leaks 0 cards from active group
    const int32_t flat_groups[5] = {
        static_cast<int32_t>(CardId::FOOTWORK),
        static_cast<int32_t>(CardId::BACKFLIP),
        static_cast<int32_t>(CardId::NOXIOUS_FUMES),
        static_cast<int32_t>(CardId::DEADLY_POISON),
        static_cast<int32_t>(CardId::ACCELERANT),
    };
    const int32_t gsizes[2] = {2, 3};
    e2e_v3_vec_set_card_ban_groups(v, 1.0f, flat_groups, gsizes, 2);
    int saw_g0 = 0, saw_g1 = 0;
    bool multi_ok = true;
    for (int trial = 0; trial < 40; ++trial) {
        e2e_v3_vec_reset_all(v, 99000ULL + trial * 131ULL);
        RunState& rt = v->envs[0];
        if (rt.ban_count == 2 && is_card_banned(rt, CardId::FOOTWORK) && is_card_banned(rt, CardId::BACKFLIP) && !is_card_banned(rt, CardId::NOXIOUS_FUMES)) {
            saw_g0++;
        } else if (rt.ban_count == 3 && is_card_banned(rt, CardId::NOXIOUS_FUMES) && is_card_banned(rt, CardId::DEADLY_POISON) && is_card_banned(rt, CardId::ACCELERANT) && !is_card_banned(rt, CardId::FOOTWORK)) {
            saw_g1++;
        } else {
            multi_ok = false;
        }
        populate_card_reward(rt, trial % 3);
        for (int i = 0; i < rt.num_card_offers; ++i) {
            if (is_card_banned(rt, rt.card_offers[i].id)) multi_ok = false;
        }
    }
    multi_ok = multi_ok && saw_g0 > 0 && saw_g1 > 0;
    // Disabling card ban restores ban_count == 0 on reset
    e2e_v3_vec_set_card_ban_groups(v, 0.0f, nullptr, nullptr, 0);
    e2e_v3_vec_reset_all(v, 88888ULL);
    bool unban_ok = (v->envs[0].ban_count == 0);
    e2e_v3_vec_destroy(v);

    // 4c. Fool Multi-Group Card-Pool Banning zero-leak across rewards/shops/specific rewards
    E2Ev3VectorEnv* vf = e2e_v3_vec_create(2, 66666ULL, 10, 1, 0);
    e2e_v3_vec_set_character(vf, 3); // Fool
    const int32_t fool_flat[4] = {
        static_cast<int32_t>(CardId::MYTHIC_FORM),
        static_cast<int32_t>(CardId::WAH_SYMPHONY),
        static_cast<int32_t>(CardId::HOBBLING_SHOT),
        static_cast<int32_t>(CardId::MELODIC_SHOT),
    };
    const int32_t fool_gsz[2] = {2, 2};
    e2e_v3_vec_set_card_ban_groups(vf, 1.0f, fool_flat, fool_gsz, 2);
    e2e_v3_vec_reset_all(vf, 77771ULL);
    bool fool_ban_ok = (vf->envs[0].character == CHAR_FOOL && vf->envs[0].ban_count == 2);
    RunState& rf = vf->envs[0];
    for (int t = 0; t < 200; ++t) {
        populate_card_reward(rf, t % 3);
        for (int i = 0; i < rf.num_card_offers; ++i) if (is_card_banned(rf, rf.card_offers[i].id)) fool_ban_ok = false;
    }
    for (int t = 0; t < 60; ++t) {
        enter_shop_room(rf);
        for (int i = 0; i < 5; ++i) if (is_card_banned(rf, rf.shop.cards[i].id)) fool_ban_ok = false;
    }
    for (int t = 0; t < 60; ++t) {
        populate_specific_card_reward(rf, static_cast<uint8_t>(2 + (t % 3)), 0, 0);
        for (int i = 0; i < rf.num_card_offers; ++i) if (is_card_banned(rf, rf.card_offers[i].id)) fool_ban_ok = false;
    }
    e2e_v3_vec_destroy(vf);

    // 4d. Necrobinder Multi-Group Card-Pool Banning zero-leak across rewards/shops/specific rewards
    E2Ev3VectorEnv* vn = e2e_v3_vec_create(2, 66667ULL, 10, 1, 0);
    e2e_v3_vec_set_character(vn, 5); // Necrobinder
    const int32_t necro_flat[4] = {
        static_cast<int32_t>(CardId::END_OF_DAYS),
        static_cast<int32_t>(CardId::THE_SCYTHE),
        static_cast<int32_t>(CardId::BANSHEES_CRY),
        static_cast<int32_t>(CardId::CALCIFY),
    };
    const int32_t necro_gsz[2] = {2, 2};
    e2e_v3_vec_set_card_ban_groups(vn, 1.0f, necro_flat, necro_gsz, 2);
    e2e_v3_vec_reset_all(vn, 77772ULL);
    bool necro_ban_ok = (vn->envs[0].character == CHAR_NECROBINDER && vn->envs[0].ban_count == 2);
    RunState& rn = vn->envs[0];
    for (int t = 0; t < 200; ++t) {
        populate_card_reward(rn, t % 3);
        for (int i = 0; i < rn.num_card_offers; ++i) if (is_card_banned(rn, rn.card_offers[i].id)) necro_ban_ok = false;
    }
    for (int t = 0; t < 60; ++t) {
        enter_shop_room(rn);
        for (int i = 0; i < 5; ++i) if (is_card_banned(rn, rn.shop.cards[i].id)) necro_ban_ok = false;
    }
    for (int t = 0; t < 60; ++t) {
        populate_specific_card_reward(rn, static_cast<uint8_t>(2 + (t % 3)), 0, 0);
        for (int i = 0; i < rn.num_card_offers; ++i) if (is_card_banned(rn, rn.card_offers[i].id)) necro_ban_ok = false;
    }
    e2e_v3_vec_destroy(vn);

    // 4e. Regent Multi-Group Card-Pool Banning zero-leak across rewards/shops/specific rewards
    E2Ev3VectorEnv* vr = e2e_v3_vec_create(2, 66668ULL, 10, 1, 0);
    e2e_v3_vec_set_character(vr, 6); // Regent
    const int32_t regent_flat[4] = {
        static_cast<int32_t>(CardId::THE_SMITH),
        static_cast<int32_t>(CardId::VOID_FORM),
        static_cast<int32_t>(CardId::SEVEN_STARS),
        static_cast<int32_t>(CardId::BLACK_HOLE),
    };
    const int32_t regent_gsz[2] = {2, 2};
    e2e_v3_vec_set_card_ban_groups(vr, 1.0f, regent_flat, regent_gsz, 2);
    e2e_v3_vec_reset_all(vr, 77773ULL);
    bool regent_ban_ok = (vr->envs[0].character == CHAR_REGENT && vr->envs[0].ban_count == 2);
    RunState& rr = vr->envs[0];
    for (int t = 0; t < 200; ++t) {
        populate_card_reward(rr, t % 3);
        for (int i = 0; i < rr.num_card_offers; ++i) if (is_card_banned(rr, rr.card_offers[i].id)) regent_ban_ok = false;
    }
    for (int t = 0; t < 60; ++t) {
        enter_shop_room(rr);
        for (int i = 0; i < 5; ++i) if (is_card_banned(rr, rr.shop.cards[i].id)) regent_ban_ok = false;
    }
    for (int t = 0; t < 60; ++t) {
        populate_specific_card_reward(rr, static_cast<uint8_t>(2 + (t % 3)), 0, 0);
        for (int i = 0; i < rr.num_card_offers; ++i) if (is_card_banned(rr, rr.card_offers[i].id)) regent_ban_ok = false;
    }
    e2e_v3_vec_destroy(vr);

    // 4f. Defect Multi-Group Card-Pool Banning zero-leak across rewards/shops/specific rewards
    E2Ev3VectorEnv* vd = e2e_v3_vec_create(2, 66669ULL, 10, 1, 0);
    e2e_v3_vec_set_character(vd, 7); // Defect
    const int32_t defect_flat[4] = {
        static_cast<int32_t>(CardId::DEFRAGMENT),
        static_cast<int32_t>(CardId::ECHO_FORM),
        static_cast<int32_t>(CardId::GLACIER),
        static_cast<int32_t>(CardId::CLAW),
    };
    const int32_t defect_gsz[2] = {2, 2};
    e2e_v3_vec_set_card_ban_groups(vd, 1.0f, defect_flat, defect_gsz, 2);
    e2e_v3_vec_reset_all(vd, 77774ULL);
    bool defect_ban_ok = (vd->envs[0].character == CHAR_DEFECT && vd->envs[0].ban_count == 2);
    RunState& rd = vd->envs[0];
    for (int t = 0; t < 200; ++t) {
        populate_card_reward(rd, t % 3);
        for (int i = 0; i < rd.num_card_offers; ++i) if (is_card_banned(rd, rd.card_offers[i].id)) defect_ban_ok = false;
    }
    for (int t = 0; t < 60; ++t) {
        enter_shop_room(rd);
        for (int i = 0; i < 5; ++i) if (is_card_banned(rd, rd.shop.cards[i].id)) defect_ban_ok = false;
    }
    for (int t = 0; t < 60; ++t) {
        populate_specific_card_reward(rd, static_cast<uint8_t>(2 + (t % 3)), 0, 0);
        for (int i = 0; i < rd.num_card_offers; ++i) if (is_card_banned(rd, rd.card_offers[i].id)) defect_ban_ok = false;
    }
    e2e_v3_vec_destroy(vd);

    check(ban_zero_leaks && multi_ok && unban_ok && fool_ban_ok && necro_ban_ok && regent_ban_ok && defect_ban_ok,
          "4. Multi-Group Card-Pool Banning (Silent+Fool+Necro+Regent+Defect) zero-leak across rewards/shops");
}

int main() {
    test_post_combat_map_and_event();
    test_passive_pools_and_doubleboss();
    test_two_ring_pool_fifo_and_failure_sampling();
    test_card_ban();
    std::printf("\n=== Summary: %d passed, %d failed ===\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
