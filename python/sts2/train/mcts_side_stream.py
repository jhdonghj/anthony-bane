"""
Online 1:1 Dual-Stream MCTS Side-Stream for PPO + AlphaZero-style Combat Policy Improvement.

Runs a persistent per-rank batched SearchVecEnvV3 (L4_vwin_noleth: V_win leaf valuation,
determinized leaf critic, no lethal override, sel_tiered trigger) alongside the untouched
CUDA-Graph PPO rollout stream. Bounded strictly by wall-clock budget_sec so rollout:train
stays ~1:1 while continuously refreshing a small on-policy sliding ring buffer of fresh
MCTS-solved combat states (zero staleness, zero multi-epoch memorization).
"""
from __future__ import annotations

import ctypes
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from sts2.env.search_env import ObsBuffersV3, load_search_v3_lib
from sts2.env.vec_env import CHARACTER_MODE_MAP


class OnlineMctsSideStream:
    """Per-rank persistent online MCTS-in-the-loop collector + sliding fresh ring buffer."""

    def __init__(
        self,
        n_envs: int,
        character: str,
        ascension: int,
        base_seed: int,
        device: torch.device,
        n_worlds: int = 8,
        sims_per_world: int = 8,
        sharp_alpha: float = 0.20,
        ring_cap: int = 1024,
        p_thresh: float = 0.80,
        elite_p_thresh: float = 0.90,
        boss_p_cap: float = 0.995,
        feat_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.lib = load_search_v3_lib()
        self.device = device
        self.feat_dtype = feat_dtype
        self.n_envs = max(4, int(n_envs))
        self.n_worlds = max(1, int(n_worlds))
        self.sims_per_world = max(2, int(sims_per_world))
        self.sharp_alpha = float(sharp_alpha)
        self.ring_cap = max(256, int(ring_cap))
        self.p_thresh = float(p_thresh)
        self.elite_p_thresh = float(elite_p_thresh)
        self.boss_p_cap = float(boss_p_cap)

        d20 = (ctypes.c_int32 * 20)()
        self.lib.s3_get_schema_dims(d20)
        self.dims: dict[str, int] = {
            "global_f": int(d20[0]), "global_tokens": int(d20[1]), "pooled_slots": int(d20[2]),
            "max_active": int(d20[3]), "seq_len": int(d20[4]), "token_f": int(d20[5]),
            "relic_bits": int(d20[6]), "max_deck_bag": int(d20[7]), "max_relic_bag": int(d20[8]),
            "max_powers": int(d20[9]), "max_enemies": int(d20[10]), "power_vocab": int(d20[11]),
            "max_cands": int(d20[12]), "cand_f": int(d20[13]), "entity_vocab": int(d20[14]),
            "token_type_vocab": int(d20[15]), "cand_sem_vocab": int(d20[16]),
            "priv_global_f": int(d20[17]), "priv_max_tokens": int(d20[18]), "priv_tok_f": int(d20[19]),
        }

        self.wave_idx = 0
        self.base_seed = int(base_seed)
        self.vec = self.lib.s3_vec_create(self.n_envs, self.base_seed, int(ascension))
        if character != "ironclad":
            if character not in CHARACTER_MODE_MAP:
                raise ValueError(f"Unknown character {character!r}")
            self.lib.s3_vec_set_character(self.vec, CHARACTER_MODE_MAP[character])

        # Exact L4_vwin_noleth configuration (V_win leaf, determinized priv leaf critic, use_lethal=0)
        self.lib.s3_search_configure(
            self.vec, self.n_worlds, self.sims_per_world,
            1.0, 0.15, 0.20, 0.05, 1, 1.25, 0.0, 0.0, 0.9995, 2, 0.005,
        )
        self.lib.s3_search_configure_hybrid(self.vec, 1, 0, 1, 0.0, 0, 384, 8)
        self.lib.s3_search_configure_hp_tiebreak(self.vec, 0.0, 0.015, 0.60)
        self.lib.s3_search_reset_stats(self.vec)

        self.main_buf = ObsBuffersV3(self.n_envs, self.dims, device, with_priv=False)
        self.max_leaf_cap = self.n_envs * self.n_worlds
        self.leaf_buf = ObsBuffersV3(self.max_leaf_cap, self.dims, device, with_priv=True)

        i32_p = ctypes.POINTER(ctypes.c_int32)
        i16_p = ctypes.POINTER(ctypes.c_int16)
        f32_p = ctypes.POINTER(ctypes.c_float)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        pin = device.type == "cuda"
        mc = self.dims["max_cands"]

        self.env_ids_t = torch.arange(self.n_envs, dtype=torch.int32)
        self.num_legal_t = torch.zeros(self.n_envs, dtype=torch.uint8)
        self.act_t = torch.zeros(self.n_envs, dtype=torch.uint8)
        self.rk_t = torch.zeros(self.n_envs, dtype=torch.uint8)
        self.bs_t = torch.zeros(self.n_envs, dtype=torch.uint8)
        self.hp_t = torch.zeros(self.n_envs, dtype=torch.int16)
        self.max_hp_t = torch.zeros(self.n_envs, dtype=torch.int16)
        self.acts_t = torch.zeros(self.n_envs, dtype=torch.int32)
        self.out_done = torch.zeros(self.n_envs, dtype=torch.uint8)
        self.out_won = torch.zeros(self.n_envs, dtype=torch.uint8)
        self.out_cend = torch.zeros(self.n_envs, dtype=torch.uint8)
        self.out_cwon = torch.zeros(self.n_envs, dtype=torch.uint8)
        self.out_ep_act = torch.zeros(self.n_envs, dtype=torch.uint8)
        self.out_ep_floor = torch.zeros(self.n_envs, dtype=torch.uint8)
        self.out_bs = torch.zeros(self.n_envs, dtype=torch.uint8)
        self.out_rk = torch.zeros(self.n_envs, dtype=torch.uint8)
        self.out_hp = torch.zeros(self.n_envs, dtype=torch.int16)

        self.search_ids_t = torch.zeros(self.n_envs, dtype=torch.int32)
        self.search_acts_t = torch.zeros(self.n_envs, dtype=torch.int32)
        self.search_q_t = torch.zeros(self.n_envs, dtype=torch.float32)
        self.search_flip_t = torch.zeros(self.n_envs, dtype=torch.uint8)
        self.search_pi_t = torch.zeros((self.n_envs, mc), dtype=torch.float32)

        def _mk(shape, dtype):
            t = torch.zeros(shape, dtype=dtype)
            return t.pin_memory() if pin else t

        self.root_logits_buf = _mk((self.n_envs, mc), torch.float32)
        self.root_vals_buf = _mk((self.n_envs,), torch.float32)
        self.leaf_logits_buf = _mk((self.max_leaf_cap, mc), torch.float32)
        self.leaf_vals_buf = _mk((self.max_leaf_cap,), torch.float32)
        self.leaf_cend_buf = _mk((self.max_leaf_cap,), torch.uint8)
        self.leaf_hp_buf = _mk((self.max_leaf_cap,), torch.float32)

        self._ptrs = (
            ctypes.cast(self.env_ids_t.data_ptr(), i32_p),
            ctypes.cast(self.num_legal_t.data_ptr(), u8_p),
            ctypes.cast(self.act_t.data_ptr(), u8_p),
            ctypes.cast(self.rk_t.data_ptr(), u8_p),
            ctypes.cast(self.bs_t.data_ptr(), u8_p),
            ctypes.cast(self.hp_t.data_ptr(), i16_p),
            ctypes.cast(self.max_hp_t.data_ptr(), i16_p),
            ctypes.cast(self.acts_t.data_ptr(), i32_p),
            ctypes.cast(self.out_done.data_ptr(), u8_p),
            ctypes.cast(self.out_won.data_ptr(), u8_p),
            ctypes.cast(self.out_cend.data_ptr(), u8_p),
            ctypes.cast(self.out_cwon.data_ptr(), u8_p),
            ctypes.cast(self.out_ep_act.data_ptr(), u8_p),
            ctypes.cast(self.out_ep_floor.data_ptr(), u8_p),
            ctypes.cast(self.out_bs.data_ptr(), u8_p),
            ctypes.cast(self.out_rk.data_ptr(), u8_p),
            ctypes.cast(self.out_hp.data_ptr(), i16_p),
            ctypes.cast(self.search_ids_t.data_ptr(), i32_p),
            ctypes.cast(self.search_acts_t.data_ptr(), i32_p),
            ctypes.cast(self.search_q_t.data_ptr(), f32_p),
            ctypes.cast(self.search_flip_t.data_ptr(), u8_p),
            ctypes.cast(self.search_pi_t.data_ptr(), f32_p),
            ctypes.cast(self.leaf_cend_buf.data_ptr(), u8_p),
            ctypes.cast(self.leaf_hp_buf.data_ptr(), f32_p),
            f32_p,
        )

        # Sliding CPU ring buffer for fresh MCTS-solved combat states
        # Exact dtypes match ppo.py microbatches so torch.compile NEVER recompiles!
        C = self.ring_cap
        fd = self.feat_dtype
        self.ring: dict[str, torch.Tensor] = {
            "globals": torch.zeros((C, self.dims["global_f"]), dtype=fd),
            "relics": torch.zeros((C, self.dims["relic_bits"]), dtype=torch.uint8),
            "act_types": torch.zeros((C, self.dims["max_active"]), dtype=torch.uint8),
            "act_eids": torch.zeros((C, self.dims["max_active"]), dtype=torch.int16),
            "act_feats": torch.zeros((C, self.dims["max_active"], self.dims["token_f"]), dtype=fd),
            "deck_eids": torch.zeros((C, self.dims["max_deck_bag"]), dtype=torch.int16),
            "deck_counts": torch.zeros((C, self.dims["max_deck_bag"], 3), dtype=torch.uint8),
            "deck_meta": torch.zeros((C, self.dims["max_deck_bag"], 2), dtype=torch.uint8),
            "relic_eids": torch.zeros((C, self.dims["max_relic_bag"]), dtype=torch.int16),
            "p_pwr_ids": torch.zeros((C, self.dims["max_powers"]), dtype=torch.int16),
            "p_pwr_amts": torch.zeros((C, self.dims["max_powers"]), dtype=torch.int16),
            "e_pwr_tok": torch.zeros((C, self.dims["max_enemies"]), dtype=torch.uint8),
            "e_pwr_ids": torch.zeros((C, self.dims["max_enemies"], self.dims["max_powers"]), dtype=torch.int16),
            "e_pwr_amts": torch.zeros((C, self.dims["max_enemies"], self.dims["max_powers"]), dtype=torch.int16),
            "cand_mask": torch.zeros((C, mc), dtype=torch.uint8),
            "cand_src": torch.zeros((C, mc), dtype=torch.uint8),
            "cand_dst": torch.zeros((C, mc), dtype=torch.uint8),
            "cand_sem": torch.zeros((C, mc), dtype=torch.uint8),
            "cand_feats": torch.zeros((C, mc, self.dims["cand_f"]), dtype=fd),
            "is_macro": torch.zeros((C,), dtype=torch.uint8),
            "pi_mcts": torch.zeros((C, mc), dtype=torch.float32),
            "ep_won": torch.zeros((C,), dtype=torch.float32),
            "has_outcome": torch.zeros((C,), dtype=torch.uint8),
            "ep_tag": torch.full((C,), -1, dtype=torch.int64),
        }
        self.ring_cursor = 0
        self.ring_count = 0

        self.done_mask = np.zeros(self.n_envs, dtype=bool)
        self.wave_seed = self.base_seed
        self.wave_step = 0
        self.ep_tag_counter = 0
        self.slot_ep_tag = np.zeros(self.n_envs, dtype=np.int64)
        self._reset_wave()

        self.total_searched = 0
        self.total_flipped = 0
        self.total_eps = 0
        self.total_wins = 0

    def _reset_wave(self) -> None:
        self.wave_seed = self.base_seed + self.wave_idx * 100003
        self.wave_idx += 1
        self.wave_step = 0
        self.lib.s3_vec_reset_all(self.vec, int(self.wave_seed))
        self.done_mask.fill(False)
        for i in range(self.n_envs):
            self.ep_tag_counter += 1
            self.slot_ep_tag[i] = self.ep_tag_counter

    @torch.no_grad()
    def _forward_buf(
        self,
        model: torch.nn.Module,
        buf: ObsBuffersV3,
        n: int,
        use_priv: bool,
        amp_dtype: torch.dtype | None,
        has_priv_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m_args = buf.to_device_args(n, use_priv=use_priv, has_priv_mask=has_priv_mask)
        if amp_dtype is not None and self.device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                logits, vw_l, _, _, _ = model(*m_args)
        else:
            logits, vw_l, _, _, _ = model(*m_args)
        return logits.float(), torch.sigmoid(vw_l.float())

    def _select_trigger_mask(
        self,
        is_mac: np.ndarray,
        nleg: np.ndarray,
        rk: np.ndarray,
        top1: np.ndarray,
    ) -> np.ndarray:
        base = (is_mac == 0) & (nleg > 1)
        m0 = (rk == 0) & (top1 < self.p_thresh)
        m1 = (rk == 1) & (top1 < max(self.p_thresh, self.elite_p_thresh))
        m2 = (rk == 2) & (top1 < self.boss_p_cap)
        return base & (m0 | m1 | m2)

    def _push_ring(self, loc_idx: np.ndarray, pi_np: np.ndarray, active_idx: np.ndarray) -> None:
        m = int(loc_idx.size)
        if m == 0:
            return
        idx_t = torch.from_numpy(loc_idx)
        c = self.main_buf.cpu
        pi_t = torch.from_numpy(pi_np)
        tags_t = torch.from_numpy(self.slot_ep_tag[active_idx[loc_idx]])
        obs_keys = (
            "globals", "relics", "act_types", "act_eids", "act_feats",
            "deck_eids", "deck_counts", "deck_meta", "relic_eids",
            "p_pwr_ids", "p_pwr_amts", "e_pwr_tok", "e_pwr_ids", "e_pwr_amts",
            "cand_mask", "cand_src", "cand_dst", "cand_sem", "cand_feats", "is_macro",
        )
        pos = (self.ring_cursor + torch.arange(m, dtype=torch.long)) % self.ring_cap
        for k in obs_keys:
            src_k = c[k].index_select(0, idx_t)
            dst_t = self.ring[k]
            if src_k.dtype != dst_t.dtype:
                src_k = src_k.to(dst_t.dtype)
            dst_t.index_copy_(0, pos, src_k)
        self.ring["pi_mcts"].index_copy_(0, pos, pi_t)
        self.ring["ep_tag"].index_copy_(0, pos, tags_t)
        self.ring["has_outcome"].index_fill_(0, pos, 0)
        self.ring["ep_won"].index_fill_(0, pos, 0.0)
        self.ring_cursor = int((self.ring_cursor + m) % self.ring_cap)
        self.ring_count = min(self.ring_cap, self.ring_count + m)

    @torch.no_grad()
    def step_budget(
        self,
        raw_model: torch.nn.Module,
        budget_sec: float,
        amp_dtype: torch.dtype | None,
        max_steps_burst: int = 32,
    ) -> dict[str, float]:
        """Advance persistent side-stream up to budget_sec, returning fresh MCTS stats."""
        was_train = raw_model.training
        raw_model.eval()
        t0 = time.perf_counter()
        (
            p_env_ids, p_nleg, p_act, p_rk, p_bs, p_hp, p_mhp, p_acts,
            p_done, p_won, p_cend, p_cwon, p_ep_act, p_ep_floor, p_out_bs, p_out_rk, p_out_hp,
            p_s_ids, p_s_acts, p_s_q, p_s_flip, p_s_pi, p_l_cend, p_l_hp, f32_p,
        ) = self._ptrs

        added = 0
        flips = 0
        steps_done = 0
        while steps_done < max_steps_burst and (time.perf_counter() - t0) < budget_sec:
            active_idx = np.flatnonzero(~self.done_mask).astype(np.int32)
            n_act = int(active_idx.size)
            if n_act == 0 or self.wave_step >= 5000:
                self._reset_wave()
                continue

            self.env_ids_t[:n_act].copy_(torch.from_numpy(active_idx))
            self.lib.s3_vec_get_obs_subset(
                self.vec, p_env_ids, n_act, *self.main_buf.pub_ptrs,
                p_nleg, p_act, p_rk, p_bs, p_hp, p_mhp,
            )
            logits_gpu, vals_gpu = self._forward_buf(raw_model, self.main_buf, n_act, False, amp_dtype)
            probs_gpu = F.softmax(logits_gpu, dim=-1)
            acts_cpu = logits_gpu.argmax(dim=-1).to(torch.int32).cpu()

            is_mac_np = self.main_buf.cpu["is_macro"][:n_act].numpy()
            nleg_np = self.num_legal_t[:n_act].numpy()
            rk_np = self.rk_t[:n_act].numpy()
            top1_np = probs_gpu.max(dim=-1).values.cpu().numpy()

            s_mask = self._select_trigger_mask(is_mac_np, nleg_np, rk_np, top1_np)
            s_local = np.flatnonzero(s_mask)
            n_search = int(s_local.size)
            if n_search > 0:
                s_env_ids = active_idx[s_local].astype(np.int32)
                self.search_ids_t[:n_search].copy_(torch.from_numpy(s_env_ids))
                s_local_t = torch.from_numpy(s_local).to(self.device)
                self.root_logits_buf[:n_search].copy_(logits_gpu.index_select(0, s_local_t), non_blocking=False)
                self.root_vals_buf[:n_search].copy_(vals_gpu.index_select(0, s_local_t), non_blocking=False)
                step_seed = (
                    424242
                    ^ ((self.wave_seed * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
                    ^ (self.wave_step * 1000003)
                ) & 0xFFFFFFFFFFFFFFFF
                self.lib.s3_search_init_roots(
                    self.vec, p_s_ids, n_search,
                    ctypes.cast(self.root_logits_buf.data_ptr(), f32_p),
                    ctypes.cast(self.root_vals_buf.data_ptr(), f32_p),
                    int(step_seed),
                )
                for _ in range(self.sims_per_world):
                    bc = int(self.lib.s3_search_select_leaves(
                        self.vec, 1, *self.leaf_buf.pub_ptrs, *self.leaf_buf.priv_ptrs, p_l_cend, p_l_hp,
                    ))
                    if bc > 0:
                        hp_mask = (self.leaf_cend_buf[:bc] == 0).to(torch.float32)
                        l_lg, l_v = self._forward_buf(
                            raw_model, self.leaf_buf, bc, True, amp_dtype, has_priv_mask=hp_mask
                        )
                        self.leaf_logits_buf[:bc].copy_(l_lg, non_blocking=False)
                        self.leaf_vals_buf[:bc].copy_(l_v, non_blocking=False)
                        self.lib.s3_search_expand_and_backprop(
                            self.vec, bc,
                            ctypes.cast(self.leaf_logits_buf.data_ptr(), f32_p),
                            ctypes.cast(self.leaf_vals_buf.data_ptr(), f32_p),
                        )
                self.lib.s3_search_get_actions_and_policy(
                    self.vec, p_s_acts, p_s_q, p_s_flip, p_s_pi, self.sharp_alpha,
                )
                acts_cpu[torch.from_numpy(s_local)] = self.search_acts_t[:n_search]
                pi_np = self.search_pi_t[:n_search].numpy()
                fl_n = int(self.search_flip_t[:n_search].sum().item())
                self._push_ring(s_local, pi_np, active_idx)
                added += n_search
                flips += fl_n
                self.total_searched += n_search
                self.total_flipped += fl_n

            self.acts_t[:n_act].copy_(acts_cpu)
            self.lib.s3_vec_step_subset(
                self.vec, p_env_ids, p_acts, n_act,
                p_done, p_won, p_cend, p_cwon, p_ep_act, p_ep_floor, p_out_bs, p_out_rk, p_out_hp,
            )
            self.wave_step += 1
            steps_done += 1

            d_np = self.out_done[:n_act].numpy() == 1
            if d_np.any():
                w_np = self.out_won[:n_act].numpy()
                for loc in np.flatnonzero(d_np):
                    g_i = int(active_idx[loc])
                    self.done_mask[g_i] = True
                    won_f = 1.0 if w_np[loc] > 0 else 0.0
                    self.total_eps += 1
                    if won_f > 0.5:
                        self.total_wins += 1
                    tag = int(self.slot_ep_tag[g_i])
                    if self.ring_count > 0:
                        m_tag = self.ring["ep_tag"][: self.ring_count] == tag
                        if m_tag.any():
                            self.ring["ep_won"][: self.ring_count][m_tag] = won_f
                            self.ring["has_outcome"][: self.ring_count][m_tag] = 1

        if was_train:
            raw_model.train()
        dt = time.perf_counter() - t0
        return {"sec": dt, "added": float(added), "flips": float(flips), "ring_count": float(self.ring_count)}

    def sample_batch(self, batch_size: int) -> dict[str, torch.Tensor]:
        idx = torch.randint(0, self.ring_count, (batch_size,))
        out: dict[str, torch.Tensor] = {}
        for k, t in self.ring.items():
            if k == "ep_tag":
                continue
            out[k] = t.index_select(0, idx).to(self.device, non_blocking=True)
        return out

    def close(self) -> None:
        if self.vec:
            self.lib.s3_vec_destroy(self.vec)
            self.vec = None
