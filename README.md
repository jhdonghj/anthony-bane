# Anthony's Bane — Slay the Spire 2 RL AI (E2E v3.1)

An end-to-end reinforcement learning, hybrid search, and live Steam MOD stack for **Slay the Spire 2 (`v0.114.0`, Ascension 10, Strict No-S/L)** supporting **Ironclad**, **The Silent**, **The Fool**, and **The Necrobinder**.

## Highlights

- **High-Fidelity C++20 Simulator (`cpp/`)**: Modular combat, macro run engine, map/shop/event/relic/potion/power simulation for Ironclad, Silent, Fool & Necrobinder, zero external dependencies, built with `-O3`.
- **Entity Transformer Architecture (`python/sts2/model/`)**: Unified E2E v3.1 entity-token Transformer (`v3_d384` / `v3_d256` / `v3_d512`) covering both combat and macro decisions, with asymmetric privileged critic (`V_win`, two-hot `V_mile` & `V_combat`, `aux_hp`).
- **Distributed WSD PPO + Multi-Group Card-Pool Banning (`python/sts2/train/`)**:
  - Multi-worker DDP PPO with `HybridMuonAdamW`, BF16, `torch.compile`, CUDA Graph rollout acceleration, Triton fused dual-timescale GAE, WSD cosine cooldown scheduler (`--schedule-mode wsd`), gated SpireNet-style dense reward shaping (`--dense-reward-shaping`, `--dense-reward-unlock-wr`), two-ring FIFO failure-balanced combat-practice curriculum, EMA evaluation (`--eval-ema`), and 1-turn lethal-assisted critic training (`--lethal-assist-prob`).
  - **Multi-Group Card-Pool Banning (`--card-ban-prob`, `--card-ban-cards`, `--card-ban-stop-steps`)**: Samples orthogonal subsets of over-relied crutch cards to ban on a fraction of full-run resets during exploration before annealing to 0 for an unbiased cosine cooldown — breaking archetype lock-in (`+1.38 pp` on Silent across 8,192 unseen seeds; `+1.07 pp` on Fool across 4,096 unseen seeds).
- **Inference-Time Hybrid Search (`cpp/include/sts2/search/`)**: Batched C++20 `PIMC-DAG-MCTS` with transposition tables, `V_win` leaf valuation (`L4_vwin_noleth`), loop fast-forwarding, and optional meta-preserving 1-turn lethal solver (`FEED` / `THE_HUNT` / `SHOW_OFF` / `HAND_OF_GREED` / `GOOPY` / `ALCHEMIZE` guards).
- **Windows Steam MOD (`mod/`)**: Real-time in-game advisor overlay (`.NET 9` + Godot HUD + read-only Harmony hooks + static-linked AVX2/FMA C++20 `sts2_mcts.dll`), supporting pure-policy (~5 ms/eval) and PIMC-MCTS combat modes, plus full zh-CN localization compatibility.

## Verified Performance (Ascension 10, Strict No-S/L)

| Character | Pure Policy (0-ply EMA) | + `L4_vwin_noleth` MCTS | Real-Game (`sts2.dll v0.114.0`) |
| :--- | :--- | :--- | :--- |
| **Ironclad** | `82.5%` (sim, 2,048 unseen seeds) | — | **80.00%** (`99.72%` lockstep parity) |
| **The Silent** | **`90.82%`** (sim, **8,192 unseen seeds**, `7440/8192`) | **`92.77%`** (`1900/2048`, `+1.32 pp`, `p=0.0136`) | **89.00%** (prior `v3.1.1` ckpt; `v3.1.2` upgraded) |
| **The Fool** | **`73.80%`** (sim, **4,096 unseen seeds**, `3023/4096`) | — | **75.00%** (`75/100`, `v3.1` ckpt; `v3.1.1` upgraded) |
| **The Necrobinder** | **`84.99%`** (sim, **4,096 unseen seeds**, `3481/4096`) | — | **84.00%** (`84/100`, Act 3+ `90.0%`, `99.30%` lockstep parity) |

---

## Repository Structure

```text
.
├── Makefile                      # Build C++ shared libraries (env / search / infer) & run unit tests
├── cpp/
│   ├── include/sts2/
│   │   ├── core/                 # Types, IDs, RNG, state structs
│   │   ├── sim/                  # Ironclad / Silent / Fool / Necrobinder cards, relics, potions, powers, combat & macro engines
│   │   ├── obs/                  # Unified E2E v3.1 observation encoding & action candidate generation
│   │   ├── env/                  # Vectorized full-run + two-ring combat-practice environment & multi-group card ban
│   │   ├── search/               # Batched PIMC-DAG-MCTS hybrid planner & meta-preserving 1-turn lethal solver
│   │   └── infer/                # Standalone C++20 STSN v25 neural inference (FP32 / Hybrid INT8)
│   ├── src/                      # C API entry points (env_c_api, search_c_api, infer_c_api)
│   └── tests/                    # C++ unit & regression test suite (8 test binaries)
├── python/sts2/
│   ├── env/                      # ctypes wrappers for vectorized env & batched search
│   ├── model/                    # E2Ev3EntityTransformer, layers, presets, STSN v25 .bin exporter
│   ├── train/                    # DDP PPO, WSD scheduler, Muon optimizer, GAE, CUDA Graph rollout accel
│   └── eval/                     # Deterministic eval, search eval, autopsy, micro-benchmark
├── scripts/
│   ├── launch_ppo_ddp.sh         # Unified torchrun DDP launcher for WSD PPO (ironclad/silent/fool/necrobinder/mixed/mixed_all)
│   ├── launch_multiban_ddp.sh    # Multi-group card-pool banning iterative fine-tuning launcher
│   ├── select_best_ckpt.py       # Unbiased multi-seed checkpoint selector with Wilson 95% CI
│   └── ablate_mcts.py            # Paired multi-seed MCTS / lethal ablation harness
├── tests/                        # Python schema, model, Native C++20 infer, and E2E parity tests
└── mod/                          # Windows Steam MOD (C# Bridge + Godot HUD + native C++20 DLL + deploy scripts)
```

---

## Quick Start

### 1. Build C++ Libraries & Run All Tests

```bash
# Build libsts2_env, libsts2_search, libsts2_infer (portable AVX2+FMA)
make -j8 ARCH_FLAGS="-mavx2 -mfma" all

# Run all 8 C++ unit & mechanics regression test suites
make -j8 ARCH_FLAGS="-mavx2 -mfma" test

# Run Python integration & parity tests (requires PyTorch + NumPy)
make test-py
```

### 2. Training (Distributed WSD PPO & Multi-Group Card-Ban)

All launch scripts use standard `torchrun` and can be configured via `NNODES`, `NPROC_PER_NODE`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT`:

```bash
# Base WSD PPO (ironclad | silent | fool | necrobinder | mixed | mixed_all)
NPROC_PER_NODE=8 bash scripts/launch_ppo_ddp.sh logs/necro_v31_wsd necrobinder

# Iterative Multi-Group Card-Pool Banning fine-tuning from a converged checkpoint
NPROC_PER_NODE=8 bash scripts/launch_multiban_ddp.sh logs/silent_multiban silent logs/silent_v31_wsd/latest.pt
```

### 3. Pretrained Weights & Checkpoint Export

Pretrained native STSN v25 `.bin` weights (EMA) are published in [GitHub Releases](https://github.com/waaadreamer/anthony-bane/releases):

| Character | Ascension | Verified A10 WR (0-ply / MCTS) | Format | Release Asset | Release Tag |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ironclad** | A10 | **`85.99%`** (4,096 sim) / **`+2.44pp`** MCTS (`85.74%` on 1,024 subset) | STSN v25 (`.bin`, `v3_d384` EMA) | `ironclad_a10_e2e_v31_stsn25.bin` | [`v3.2-ironclad-a10`](https://github.com/waaadreamer/anthony-bane/releases/tag/v3.2-ironclad-a10) |
| **The Silent** | A10 | **`90.82%`** (8,192 sim) / **`92.77%`** MCTS | STSN v25 (`.bin`, `v3_d384` EMA) | `silent_a10_e2e_v31_stsn25.bin` | [`v3.1.2-silent-a10`](https://github.com/waaadreamer/anthony-bane/releases/tag/v3.1.2-silent-a10) |
| **The Fool** | A10 | **`73.80%`** (4,096 sim) | STSN v25 (`.bin`, `v3_d384` EMA) | `fool_a10_e2e_v31_stsn25.bin` | [`v3.1.1-fool-a10`](https://github.com/waaadreamer/anthony-bane/releases/tag/v3.1.1-fool-a10) |
| **The Necrobinder** | A10 | **`84.00%`** real-game (`84.99%`, 4,096 sim) | STSN v25 (`.bin`, `v3_d384` EMA) | `necrobinder_a10_e2e_v31_stsn25.bin` | [`v3.1-necrobinder-a10`](https://github.com/waaadreamer/anthony-bane/releases/tag/v3.1-necrobinder-a10) |
| **The Regent** | A10 | **`90.01%`** (4,096 sim) | STSN v25 (`.bin`, `v3_d384` EMA) | `regent_a10_e2e_v31_stsn25.bin` | [`v3.1-regent-a10`](https://github.com/waaadreamer/anthony-bane/releases/tag/v3.1-regent-a10) |
| **The Defect** | A10 | **`91.55%`** (4,096 sim) / **`94.34%`** MCTS | STSN v25 (`.bin`, `v3_d384` EMA) | `defect_a10_e2e_v31_stsn25.bin` | [`v3.2-defect-a10`](https://github.com/waaadreamer/anthony-bane/releases/tag/v3.2-defect-a10) |

To export a PyTorch `.pt` checkpoint (EMA by default) to STSN v25 `.bin`:

```bash
PYTHONPATH=python python3 python/sts2/model/export_bin.py \
    --ckpt logs/silent_multiban/ckpt_upd015000.pt \
    --out checkpoints/silent_a10_e2e_v31_stsn25.bin
```

### 4. Build & Deploy the Windows Steam MOD

See [mod/README.md](mod/README.md) for prerequisites and in-game hotkeys (`F8` toggle HUD, `F9` toggle MCTS, `F10` force refresh):

```powershell
python mod\deploy\deploy_mod.py `
    --bin checkpoints\ironclad_a10_e2e_v31_stsn25.bin `
    --silent-bin checkpoints\silent_a10_e2e_v31_stsn25.bin `
    --fool-bin checkpoints\fool_a10_e2e_v31_stsn25.bin `
    --necro-bin checkpoints\necrobinder_a10_e2e_v31_stsn25.bin `
    --regent-bin checkpoints\regent_a10_e2e_v31_stsn25.bin `
    --defect-bin checkpoints\defect_a10_e2e_v31_stsn25.bin `
    --game-dir "D:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2\data_sts2_windows_x86_64" `
    --mod-dir  "D:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2\mods\Sts2CombatAI"
```

---

## Notes

- Proprietary game assemblies (`sts2.dll`, `0Harmony.dll`, `GodotSharp.dll`) and large binary model checkpoints (`*.pt`, `*.bin`) are intentionally excluded via `.gitignore`.
- Standard shop behavior automatically discards `FoulPotion` upon entering a regular shop to match standard human play and avoid non-deterministic fake-merchant side paths.
