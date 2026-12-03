#!/usr/bin/env python3
"""Verify native C++20 inference (`libsts2_infer.so`) FP32 & INT8 parity vs PyTorch and original `libsts2_mcts.so`."""
from __future__ import annotations

import ctypes
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

CLEAN_ROOT = Path(__file__).resolve().parents[1]
ORIG_ROOT = CLEAN_ROOT.parent
sys.path.insert(0, str(CLEAN_ROOT / "python"))

from sts2.env.vec_env import E2Ev3VectorEnv
from sts2.model.export_bin import export_e2e_v3_bin
from sts2.model.transformer import E2Ev3EntityTransformer, E2Ev3ModelConfig


def bind_infer_lib(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    cp = ctypes.c_char_p
    i32 = ctypes.c_int32
    i32_p = ctypes.POINTER(ctypes.c_int32)
    i16_p = ctypes.POINTER(ctypes.c_int16)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    f32_p = ctypes.POINTER(ctypes.c_float)

    lib.sts2_net_load.argtypes = [cp, i32]
    lib.sts2_net_load.restype = vp
    lib.sts2_net_destroy.argtypes = [vp]
    lib.sts2_net_destroy.restype = None
    lib.sts2_net_version.argtypes = [vp]
    lib.sts2_net_version.restype = i32
    lib.sts2_net_get_config.argtypes = [vp, i32_p, f32_p]
    lib.sts2_net_get_config.restype = i32
    lib.sts2_net_predict_batch.argtypes = [
        vp, i32,
        f32_p, f32_p,
        i32_p, i32_p, f32_p,
        i32_p, u8_p, u8_p,
        i32_p,
        i16_p, i16_p, u8_p, i16_p, i16_p,
        u8_p, i16_p, i16_p, i16_p, f32_p, u8_p,
        f32_p, f32_p, f32_p, f32_p,
        i32,
    ]
    lib.sts2_net_predict_batch.restype = None


def run_native(lib: ctypes.CDLL, fn_name: str, handle, obs: dict[str, torch.Tensor]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    B = obs["globals"].shape[0]
    M = obs["cand_mask"].shape[1]
    out_lg = np.zeros((B, M), dtype=np.float32)
    out_vw = np.zeros((B,), dtype=np.float32)
    out_vm = np.zeros((B,), dtype=np.float32)
    out_vc = np.zeros((B,), dtype=np.float32)

    def ptr(t: torch.Tensor, ctype):
        return t.contiguous().numpy().ctypes.data_as(ctypes.POINTER(ctype))

    fn = getattr(lib, fn_name)
    fn(
        handle, B,
        ptr(obs["globals"], ctypes.c_float),
        ptr(obs["relics"], ctypes.c_float),
        ptr(obs["act_types"], ctypes.c_int32),
        ptr(obs["act_eids"], ctypes.c_int32),
        ptr(obs["act_feats"], ctypes.c_float),
        ptr(obs["deck_eids"], ctypes.c_int32),
        ptr(obs["deck_counts"], ctypes.c_uint8),
        ptr(obs["deck_meta"], ctypes.c_uint8),
        ptr(obs["relic_eids"], ctypes.c_int32),
        ptr(obs["p_pwr_ids"], ctypes.c_int16),
        ptr(obs["p_pwr_amts"], ctypes.c_int16),
        ptr(obs["e_pwr_tok"], ctypes.c_uint8),
        ptr(obs["e_pwr_ids"], ctypes.c_int16),
        ptr(obs["e_pwr_amts"], ctypes.c_int16),
        ptr(obs["cand_mask"], ctypes.c_uint8),
        ptr(obs["cand_src"], ctypes.c_int16),
        ptr(obs["cand_dst"], ctypes.c_int16),
        ptr(obs["cand_sem"], ctypes.c_int16),
        ptr(obs["cand_feats"], ctypes.c_float),
        ptr(obs["is_macro"], ctypes.c_uint8),
        out_lg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_vw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_vm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_vc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        0,
    )
    return out_lg, out_vw, out_vm, out_vc


def main() -> None:
    torch.manual_seed(1234)
    cfg = E2Ev3ModelConfig.from_preset("tiny")
    model = E2Ev3EntityTransformer(cfg).eval()

    env = E2Ev3VectorEnv(n_envs=8, seed=777, ascension=10, emit_priv=False)
    env.reset_all(777); obs = env.refresh_obs()
    for step in range(8):
        acts = torch.zeros(8, dtype=torch.int32)
        for i in range(8):
            legal = torch.nonzero(obs["cand_mask"][i], as_tuple=False).flatten()
            acts[i] = int(legal[(step + i) % len(legal)].item())
        obs, _ = env.step(acts)
    env.lib.e2e_v3_test_setup_combat_with_powers(env._vec, 0, 1)
    env.lib.e2e_v3_test_setup_combat_with_powers(env._vec, 1, 9)
    obs = env.refresh_obs()

    with torch.no_grad():
        lg_t, vw_l, vm_l, vc_l, _ = model(
            obs["globals"], obs["relics"],
            obs["act_types"], obs["act_eids"], obs["act_feats"],
            obs["deck_eids"], obs["deck_counts"], obs["deck_meta"], obs["relic_eids"],
            obs["p_pwr_ids"], obs["p_pwr_amts"], obs["e_pwr_tok"], obs["e_pwr_ids"], obs["e_pwr_amts"],
            obs["cand_mask"], obs["cand_src"], obs["cand_dst"], obs["cand_sem"], obs["cand_feats"],
            obs["is_macro"],
        )
        vw_t, vm_t, vc_t = model.expected_values(vw_l, vm_l, vc_l)
    pt_lg = lg_t.numpy()
    pt_vw = vw_t.numpy()
    pt_vm = vm_t.numpy()
    pt_vc = vc_t.numpy()
    mask = obs["cand_mask"].numpy().astype(bool)

    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "tiny.pt"
        bin_p = Path(td) / "tiny.bin"
        torch.save({"model": model.state_dict(), "model_cfg": cfg.__dict__}, ckpt_p)
        export_e2e_v3_bin(str(ckpt_p), str(bin_p), use_ema=False)

        lib_clean = ctypes.CDLL(str(CLEAN_ROOT / "build/libsts2_infer.so"))
        bind_infer_lib(lib_clean)

        orig_mcts_path = ORIG_ROOT / "sim_core/build/libsts2_mcts.so"
        lib_orig = None
        if orig_mcts_path.is_file():
            lib_orig = ctypes.CDLL(str(orig_mcts_path))
            lib_orig.e2e_v3_net_load.argtypes = [ctypes.c_char_p, ctypes.c_int32]
            lib_orig.e2e_v3_net_load.restype = ctypes.c_void_p
            lib_orig.mcts_net_destroy.argtypes = [ctypes.c_void_p]
            lib_orig.e2e_v3_net_predict_batch.argtypes = lib_clean.sts2_net_predict_batch.argtypes
            lib_orig.e2e_v3_net_predict_batch.restype = None

        for use_i8 in (0, 1):
            h = lib_clean.sts2_net_load(str(bin_p).encode("utf-8"), use_i8)
            assert h is not None, f"Failed to load .bin (use_i8={use_i8})"
            assert lib_clean.sts2_net_version(h) == 25
            cfg_i25 = (ctypes.c_int32 * 25)()
            cfg_f4 = (ctypes.c_float * 4)()
            assert lib_clean.sts2_net_get_config(h, cfg_i25, cfg_f4) == 1
            assert (cfg_i25[0], cfg_i25[1], cfg_i25[22], cfg_i25[23], cfg_i25[24]) == (
                25, cfg.d_model, cfg.mile_bins, cfg.combat_bins, 0x1F
            ), f"Unexpected sts2_net_get_config ints: {list(cfg_i25)}"
            assert abs(cfg_f4[0] - cfg.mile_min) < 1e-6 and abs(cfg_f4[3] - cfg.combat_max) < 1e-6
            lg, vw, vm, vc = run_native(lib_clean, "sts2_net_predict_batch", h, obs)
            lib_clean.sts2_net_destroy(h)

            d_lg = float(np.max(np.abs(lg[mask] - pt_lg[mask])))
            d_vw = float(np.max(np.abs(vw - pt_vw)))
            d_vm = float(np.max(np.abs(vm - pt_vm)))
            d_vc = float(np.max(np.abs(vc - pt_vc)))
            tol = 1e-4 if use_i8 == 0 else 0.25
            assert d_lg < tol and d_vw < tol and d_vm < tol and d_vc < tol, (
                f"use_i8={use_i8} mismatch vs PyTorch: lg={d_lg} vw={d_vw} vm={d_vm} vc={d_vc}"
            )
            print(f"[PASS] Native infer (use_i8={use_i8}) vs PyTorch: max_diff lg={d_lg:.2e} vw={d_vw:.2e} vm={d_vm:.2e} vc={d_vc:.2e}")

            if lib_orig is not None:
                ho = lib_orig.e2e_v3_net_load(str(bin_p).encode("utf-8"), use_i8)
                assert ho is not None
                lgo, vwo, vmo, vco = run_native(lib_orig, "e2e_v3_net_predict_batch", ho, obs)
                lib_orig.mcts_net_destroy(ho)
                assert np.array_equal(lg, lgo) and np.array_equal(vw, vwo) and np.array_equal(vm, vmo) and np.array_equal(vc, vco), (
                    f"use_i8={use_i8} NOT bitwise identical to original libsts2_mcts.so!"
                )
                print(f"[PASS] Native infer (use_i8={use_i8}) BITWISE IDENTICAL (0-bit diff) to original libsts2_mcts.so!")

    env.close()
    print("=== test_native_infer PASSED ===")


if __name__ == "__main__":
    main()
