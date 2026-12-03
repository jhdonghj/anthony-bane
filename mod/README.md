# STS2 E2E v3.1 Windows Steam MOD

Standalone dual-character Windows Steam MOD (`.NET 9` + Godot HUD + read-only Harmony hooks + native C++20 inference & PIMC-MCTS DLL) supporting **Ironclad** and **The Silent** with zero headless harness dependencies.

- Verified on real **`sts2.dll v0.114.0`** Ascension 10 full runs (pure policy `mctsSims=0`, Strict No-S/L):
  - **Ironclad**: **80.00% win rate**, **99.72%** lockstep combat parity, **100.00%** action mapping.
  - **The Silent**: **83.00% win rate**, **99.20%** lockstep combat parity, **99.48%** obs argmax agreement, **100.00%** action mapping.

---

## Directory Layout

```text
mod/
├── deploy/                          # Build, ABI verification, and deployment scripts
│   ├── build_mcts_win.ps1           #   Static-links mod/native/src/live_sync_c_api.cpp against cpp/include -> sts2_mcts.dll (AVX2/FMA)
│   ├── verify_dll.py                #   Zero-dependency ctypes check: 20 exports + 6 ABI structs (2128/464/1640/92/132/552) + STSN v25 forward pass
│   └── deploy_mod.py                #   One-click build C++ -> verify -> build C# MOD -> copy to Steam mods/Sts2CombatAI/
├── native/                          # Native C++20 dual-character live-sync, STSN v25 inference, and PIMC-MCTS engine
│   └── src/
│       └── live_sync_c_api.cpp      #   C API entry point (directly compiles shared cpp/include/sts2/ headers)
└── Sts2CombatAI/                    # C# .NET 9 Steam MOD project
    ├── Sts2CombatAI.csproj
    ├── mod_manifest.json
    ├── Bridge/                      #   Pure game-state -> recommendation bridge (zero UI coupling)
    │   ├── E2Ev3Ids.cs              #     Card / Monster / Relic / Potion / Enchantment / Power ID maps
    │   ├── E2Ev3MoveIds.cs          #     107 monsters / 329 move states
    │   ├── E2Ev3NativeCore.cs       #     6 ABI structs, P/Invoke bindings, LiveRunV31Extra + LiveSilentExtra sync
    │   ├── E2Ev3ScreenHooks.cs      #     Read-only Harmony hooks for sourceless card-selection screens
    │   ├── E2Ev3SelectionAdvisor.cs #     Dual-character model loader + all card-selection screens (hand, pile/SeekerStrike/Headbutt, discovery, Toolbox, events, deck ops)
    │   └── E2Ev3RoomAdvisor.cs      #     All room screens (combat + PIMC-MCTS + Vuln-first ordering guard, map, shop, fake shop, events, rest, rewards, chest, crystal ball)
    └── UI/                          #   Godot HUD overlay (decoupled from bridge)
        ├── ModEntry.cs              #     [ModInitializer] entry: Harmony patch + dual-character model load + HUD injection
        └── AdvisorOverlay.cs        #     Top-left translucent HUD: live V_win + Top-6 actions (F8 toggle HUD, F9 toggle MCTS, F10 refresh)
```

---

## Build & Deploy on Windows

### Prerequisites
- WinLibs MinGW-w64 `g++` (e.g. `winget install BrechtSanders.WinLibs.POSIX.UCRT`)
- .NET 9 SDK
- Python 3 (standard library only; no PyTorch required)
- Exported STSN v25 `.bin` checkpoint(s) from [GitHub Releases](https://github.com/waaadreamer/anthony-bane/releases) (put one or both in `checkpoints/`):
  - **Ironclad (Ascension 10)**: `ironclad_a10_e2e_v31_stsn25.bin` (`v3.1-ironclad-a10`)
  - **The Silent (Ascension 10)**: `silent_a10_e2e_v31_stsn25.bin` (`v3.1-silent-a10`)

### One-Click Build & Deploy

```powershell
python mod\deploy\deploy_mod.py `
    --bin checkpoints\ironclad_a10_e2e_v31_stsn25.bin `
    --silent-bin checkpoints\silent_a10_e2e_v31_stsn25.bin `
    --game-dir "D:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2\data_sts2_windows_x86_64" `
    --mod-dir  "D:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2\mods\Sts2CombatAI"
```

### In-Game Controls
- The HUD overlay automatically detects the active character (**Ironclad** / **The Silent**) and displays estimated win probability **`V_win`** and **Top-6 recommended actions** (`★` marks the top choice).
- **`F8`**: Show / hide the overlay.
- **`F9`**: Toggle combat mode between **Pure Policy (`mctsSims=0`, ~5 ms)** and **PIMC-MCTS + LethalSolver (`mctsSims=64`)**.
- **`F10`**: Force immediate HUD refresh.
