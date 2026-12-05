# Anthony's Bane — Slay the Spire 2 RL AI (E2E v3.1)

An end-to-end reinforcement learning, hybrid search, and live Steam MOD stack for **Slay the Spire 2 (`v0.114.0`, Ascension 10, Strict No-S/L)** supporting **Ironclad**, **The Silent**, and **The Fool**.

## Highlights

- **High-Fidelity C++20 Simulator (`cpp/`)**: Modular combat, macro run engine, map/shop/event/relic/potion/power simulation for **Ironclad**, **The Silent**, and **The Fool** (including Arrow/Impaled slots, Wah/Cho/Ki melodies, Sadness/Tarot/Orb systems), zero external dependencies, built with `-O3`.
- **Entity Transformer Architecture (`python/sts2/model/`)**: Unified E2E v3.1 entity-token Transformer (`v3_d384` / `v3_d256` / `v3_d512`) covering both combat and macro decisions, with asymmetric privileged critic (`V_win`, two-hot `V_mile` & `V_combat`, `aux_hp`).
- **Distributed PPO & Online MCTS Self-Distillation (`python/sts2/train/`)**:
  - Multi-worker DDP PPO with `HybridMuonAdamW`, BF16, `torch.compile`, CUDA Graph rollout acceleration, Triton fused dual-timescale GAE, combat-practice curriculum, and optional 1-turn lethal-assisted training (`--lethal-assist-prob`).
  - Online iterative MCTS Self-Distillation (`distill.py`) backed by a batched C++20 hybrid planner (exact heal-preserving 1-turn lethal solver + batched PIMC-DAG-MCTS with transposition tables and loop fast-forwarding).
- **Windows Steam MOD (`mod/`)**: Tri-character real-time in-game advisor overlay (`.NET 9` + Godot HUD + read-only Harmony hooks + static-linked AVX2/FMA C++20 `sts2_mcts.dll`), supporting **Ironclad**, **The Silent**, and **The Fool**, pure-policy (~5 ms/eval) and PIMC-MCTS + 1-turn LethalSolver combat modes, and full zh-CN localization compatibility.
- **Verified Real-Game Performance (`sts2.dll v0.114.0`, Ascension 10, Strict No-S/L, Pure Policy `mctsSims=0`)**:
  - **Ironclad**: **80.00% win rate** (`99.72%` lockstep combat parity, `100.00%` action mapping).
  - **The Silent**: **89.00% win rate** (100 real full runs, 95% Wilson CI `[81.4%, 93.8%]`, Act 2+ `96.0%`, Act 3+ `95.0%`, Act 3 Boss conversion `93.7%`, avg floor `47.36/49`, `99.20%` lockstep combat parity, `100.00%` action mapping).
  - **The Fool (Preview)**: **75.00% win rate** (100 real full runs, 95% Wilson CI `[65.7%, 82.5%]`, Act 2+ `96.0%`, Act 3+ `92.0%`, Act 3 Boss conversion `81.5%`, avg floor `46.78/49`, `99.04%` PLAY/POT & `97.28%` END_TURN lockstep parity, `100.00%` action mapping).

---

## Repository Structure

```text
.
├── Makefile                      # Build C++ shared libraries (env / search / infer) & run unit tests
├── cpp/
│   ├── include/sts2/
│   │   ├── core/                 # Types, IDs, RNG, cards, relics, potions, powers, monsters, combat & macro engines
│   │   ├── obs/                  # Unified E2E v3.1 observation encoding & action candidate generation
│   │   ├── env/                  # Vectorized full-run + combat-practice environment & lethal solver
│   │   ├── search/               # Batched PIMC-DAG-MCTS hybrid planner
│   │   └── infer/                # Standalone C++20 STSN v25 neural inference (FP32 / Hybrid INT8)
│   ├── src/                      # C API entry points (env_c_api, search_c_api, infer_c_api)
│   └── tests/                    # C++ unit & regression test suite (7 test binaries)
├── python/sts2/
│   ├── env/                      # ctypes wrappers for vectorized env & batched search
│   ├── model/                    # E2Ev3EntityTransformer, layers, presets, STSN v25 .bin exporter
│   ├── train/                    # DDP PPO, MCTS self-distillation, Muon optimizer, GAE, CUDA Graph rollout accel
│   └── eval/                     # Deterministic eval, search eval, autopsy, micro-benchmark
├── scripts/
│   ├── launch_ppo_ddp.sh         # Standard torchrun DDP launcher for PPO (ironclad / silent / mixed)
│   ├── launch_silent_ddp.sh      # Standard torchrun DDP launcher for Silent PPO + lethal-assisted critic
│   ├── launch_distill_ddp.sh     # Standard torchrun DDP launcher for online MCTS self-distillation
│   ├── select_best_ckpt.py       # Unbiased multi-seed checkpoint selector with Wilson 95% CI
│   └── ablate_mcts.py            # Paired multi-seed MCTS / lethal ablation harness
├── tests/                        # Python schema, model, and parity unit tests
└── mod/                          # Windows Steam MOD (C# Bridge + Godot HUD + native C++20 DLL + deploy scripts)
```

---

## Quick Start

### 1. Build C++ Libraries & Run All Tests

```bash
# Build libsts2_env, libsts2_search, libsts2_infer
make all

# Run the C++ unit & mechanics regression test suite
make test

# Run Python unit tests (requires PyTorch + NumPy)
make test-py
```

### 2. Training (PPO / Silent / MCTS Self-Distillation)

All launch scripts use standard `torchrun` and can be configured via `NNODES`, `NPROC_PER_NODE`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT`:

```bash
# Ironclad A10 PPO
NPROC_PER_NODE=1 bash scripts/launch_ppo_ddp.sh logs/ironclad_v31 ironclad

# Silent A10 PPO + Lethal-Enhanced Critic
NPROC_PER_NODE=1 bash scripts/launch_silent_ddp.sh logs/silent_v31_lethal

# Online MCTS Self-Distillation from a trained PPO checkpoint
NPROC_PER_NODE=1 bash scripts/launch_distill_ddp.sh logs/ironclad_v31/best.pt logs/ironclad_distill ironclad
```

### 3. Pretrained Weights & Checkpoint Export

Pretrained native STSN v25 `.bin` weights are published in [GitHub Releases](https://github.com/waaadreamer/anthony-bane/releases):

| Character | Ascension | Real-Game A10 WR | Format | Release Asset | Release Tag |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ironclad** | A10 | **80.00%** | STSN v25 (`.bin`, `v3_d384`) | `ironclad_a10_e2e_v31_stsn25.bin` | [`v3.1-ironclad-a10`](https://github.com/waaadreamer/anthony-bane/releases/tag/v3.1-ironclad-a10) |
| **The Silent** | A10 | **89.00%** | STSN v25 (`.bin`, `v3_d384`) | `silent_a10_e2e_v31_stsn25.bin` | [`v3.1.1-silent-a10`](https://github.com/waaadreamer/anthony-bane/releases/tag/v3.1.1-silent-a10) |
| **The Fool** | A10 | **75.00%** *(preview)* | STSN v25 (`.bin`, `v3_d384`) | `fool_a10_e2e_v31_stsn25.bin` | [`v3.1-fool-a10`](https://github.com/waaadreamer/anthony-bane/releases/tag/v3.1-fool-a10) |

To export your own PyTorch `.pt` checkpoint to the compact binary STSN v25 `.bin` format:

```bash
PYTHONPATH=python python3 python/sts2/model/export_bin.py \
    --ckpt logs/ironclad_v31/best.pt \
    --out checkpoints/ironclad_a10_e2e_v31_stsn25.bin
```

### 4. Build & Deploy the Windows Steam MOD

See [mod/README.md](mod/README.md) for prerequisites and in-game hotkeys (`F8` toggle HUD, `F9` toggle MCTS, `F10` force refresh):

```powershell
python mod\deploy\deploy_mod.py `
    --bin checkpoints\ironclad_a10_e2e_v31_stsn25.bin `
    --silent-bin checkpoints\silent_a10_e2e_v31_stsn25.bin `
    --fool-bin checkpoints\fool_a10_e2e_v31_stsn25.bin `
    --game-dir "D:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2\data_sts2_windows_x86_64" `
    --mod-dir  "D:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2\mods\Sts2CombatAI"
```

---

## Notes

- Proprietary game assemblies (`sts2.dll`, `0Harmony.dll`, `GodotSharp.dll`) and large binary model checkpoints (`*.pt`, `*.bin`) are intentionally excluded via `.gitignore`.
- Standard shop behavior automatically discards `FoulPotion` upon entering a regular shop to match standard human play and avoid non-deterministic fake-merchant side paths.
