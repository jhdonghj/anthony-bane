# STS2 E2E v3.1 Windows Steam MOD

Standalone Windows Steam MOD (`.NET 9` + Godot HUD + read-only Harmony hooks + native C++20 inference & PIMC-MCTS DLL) with zero headless harness dependencies.

- Verified on **150 full real-game Ascension 10 runs (`sts2.dll v0.114.0`, pure policy)**: **113/150 (75.33%)**, **99.72%** lockstep combat parity, **100.00%** action mapping.
- Verified in **Simplified Chinese (`zhs`)** live Steam client with Harmony selection hooks: **24/30 (80.00%)** on A10.

---

## Directory Layout

```text
mod/
├── deploy/                          # Build, ABI verification, and deployment scripts
│   ├── build_mcts_win.ps1           #   Static-links mod/native/src/mcts_c_api.cpp -> sts2_mcts.dll (AVX2/FMA)
│   ├── verify_dll.py                #   Zero-dependency ctypes check: 19 exports + 5 ABI structs (2128/464/1640/92/132) + STSN v25 forward pass
│   └── deploy_mod.py                #   One-click build C++ -> verify -> build C# MOD -> copy to Steam mods/Sts2CombatAI/
├── native/                          # Native C++20 live-sync, STSN v25 inference, and PIMC-MCTS engine
│   └── src/
│       └── mcts_c_api.cpp           #   C API entry point (+ self-contained headers)
└── Sts2CombatAI/                    # C# .NET 9 Steam MOD project
    ├── Sts2CombatAI.csproj
    ├── mod_manifest.json
    ├── Bridge/                      #   Pure game-state -> recommendation bridge (zero UI coupling)
    │   ├── E2Ev3Ids.cs              #     Card / Monster / Relic / Potion / Enchantment / Power ID maps
    │   ├── E2Ev3MoveIds.cs          #     107 monsters / 329 move states
    │   ├── E2Ev3NativeCore.cs       #     5 ABI structs, P/Invoke bindings, LiveRunV31Extra sync
    │   ├── E2Ev3ScreenHooks.cs      #     Read-only Harmony hooks for sourceless card-selection screens
    │   ├── E2Ev3SelectionAdvisor.cs #     All card-selection screens (hand, pile, discovery, Toolbox, Headbutt, events, deck ops)
    │   └── E2Ev3RoomAdvisor.cs      #     All room screens (combat + PIMC-MCTS, map, shop, fake shop, events, rest, rewards, chest, crystal ball)
    └── UI/                          #   Godot HUD overlay (decoupled from bridge)
        ├── ModEntry.cs              #     [ModInitializer] entry: Harmony patch + model load + HUD injection
        └── AdvisorOverlay.cs        #     Top-left translucent HUD: live V_win + Top-6 actions (F8 toggle HUD, F9 toggle MCTS)
```

---

## Build & Deploy on Windows

### Prerequisites
- WinLibs MinGW-w64 `g++` (e.g. `winget install BrechtSanders.WinLibs.POSIX.UCRT`)
- .NET 9 SDK
- Python 3 (standard library only; no PyTorch required)
- An exported STSN v25 `.bin` checkpoint:
  - **Ironclad (Ascension 10)**: Download `ironclad_a10_e2e_v31_stsn25.bin` from [GitHub Releases](https://github.com/waaadreamer/anthony-bane/releases) (or export from a `.pt` checkpoint via `python/sts2/model/export_bin.py`).
  - **The Silent (Ascension 10)**: Pretrained `.bin` weights are not released yet (coming soon).

### One-Click Build & Deploy

```powershell
python mod\deploy\deploy_mod.py `
    --bin checkpoints\ironclad_a10_e2e_v31_stsn25.bin `
    --game-dir "D:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2\data_sts2_windows_x86_64" `
    --mod-dir  "D:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2\mods\Sts2CombatAI"
```

### In-Game Controls
- The HUD overlay automatically appears in the top-left corner displaying estimated win probability **`V_win`** and **Top-6 recommended actions** (`★` marks the top choice).
- **`F8`**: Show / hide the overlay.
- **`F9`**: Toggle combat mode between **Pure Policy (`mctsSims=0`, ~5 ms)** and **PIMC-MCTS (`mctsSims=64`)**.
