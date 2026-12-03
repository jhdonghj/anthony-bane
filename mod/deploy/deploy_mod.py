"""
One-Click Windows Steam MOD Builder, Verifier & Deployer for STS2 E2E v3.1 (STSN v25).

Usage:
    # Full build (C++ sts2_mcts.dll + C# Sts2CombatAI.dll) + 5-ABI verify + deploy to Steam MOD:
    python mod/deploy/deploy_mod.py --bin checkpoints/ironclad_a10_e2e_v31_stsn25.bin --game-dir "D:\\Program Files (x86)\\Steam\\steamapps\\common\\Slay the Spire 2\\data_sts2_windows_x86_64" --mod-dir "D:\\Program Files (x86)\\Steam\\steamapps\\common\\Slay the Spire 2\\mods\\Sts2CombatAI"

    # Quick re-deploy after only updating a .bin checkpoint:
    python mod/deploy/deploy_mod.py --bin checkpoints/ironclad_a10_e2e_v31_stsn25.bin --skip-build --mod-dir "..."
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time

DEPLOY_DIR = os.path.dirname(os.path.abspath(__file__))
MOD_ROOT = os.path.dirname(DEPLOY_DIR)
REPO_ROOT = os.path.dirname(MOD_ROOT)
DEFAULT_GAME_DIR = r"D:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2\data_sts2_windows_x86_64"
DEFAULT_MOD_DIR = r"D:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2\mods\Sts2CombatAI"
DEFAULT_BIN = os.path.join(REPO_ROOT, "checkpoints", "ironclad_a10_e2e_v31_stsn25.bin")
MCTS_DLL = os.path.join(MOD_ROOT, "native", "build", "sts2_mcts.dll")
MOD_CSPROJ = os.path.join(MOD_ROOT, "Sts2CombatAI", "Sts2CombatAI.csproj")
MOD_DLL = os.path.join(MOD_ROOT, "Sts2CombatAI", "bin", "Release", "net9.0", "Sts2CombatAI.dll")
MOD_MANIFEST = os.path.join(MOD_ROOT, "Sts2CombatAI", "mod_manifest.json")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_if_changed(src: str, dst: str) -> bool:
    if not os.path.exists(src):
        raise FileNotFoundError(f"Missing artifact: {src}")
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    if os.path.exists(dst) and sha256_file(src) == sha256_file(dst):
        return False
    tmp = dst + ".tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return True


def find_dotnet() -> str:
    home_dotnet = os.path.join(os.path.expanduser("~"), ".dotnet", "dotnet.exe")
    if os.path.isfile(home_dotnet):
        return home_dotnet
    found = shutil.which("dotnet")
    if not found:
        raise RuntimeError("dotnet SDK 9.0 not found in PATH or ~/.dotnet")
    return found


def main() -> None:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="One-Click Windows Steam MOD Deployer (STS2 E2E v3.1)")
    ap.add_argument("--bin", default=DEFAULT_BIN, help="Path to STSN v25 .bin checkpoint")
    ap.add_argument("--game-dir", default=DEFAULT_GAME_DIR, help="Path containing sts2.dll / 0Harmony.dll / GodotSharp.dll")
    ap.add_argument("--mod-dir", default=DEFAULT_MOD_DIR, help="Steam mods/Sts2CombatAI destination directory")
    ap.add_argument("--skip-build", action="store_true", help="Skip building C++ & C# DLLs")
    ap.add_argument("--skip-cpp", action="store_true", help="Skip rebuilding sts2_mcts.dll")
    ap.add_argument("--skip-cs", action="store_true", help="Skip rebuilding Sts2CombatAI.dll")
    ap.add_argument("--no-verify", action="store_true", help="Skip 5-ABI + forward-pass check")
    args = ap.parse_args()

    if not args.skip_build and not args.skip_cpp:
        print("[1/4] Building native C++20 live engine -> sts2_mcts.dll...", flush=True)
        subprocess.run(
            ["powershell", "-ExecutionPolicy", "Bypass", "-File", os.path.join(DEPLOY_DIR, "build_mcts_win.ps1")],
            check=True,
        )

    if not args.no_verify:
        print("[2/4] Verifying 19 C API exports, 5 ABI structs (2128/464/1640/92/132), and STSN v25 forward pass...", flush=True)
        subprocess.run(
            [sys.executable, os.path.join(DEPLOY_DIR, "verify_dll.py"), "--dll", MCTS_DLL, "--bin", args.bin, "--int8", "0"],
            check=True,
        )

    if not args.skip_build and not args.skip_cs:
        print("[3/4] Building C# Steam MOD -> Sts2CombatAI.dll...", flush=True)
        dotnet = find_dotnet()
        subprocess.run(
            [dotnet, "build", MOD_CSPROJ, "-c", "Release", f"-p:Sts2GameDir={args.game_dir}"],
            check=True,
        )

    print(f"[4/4] Deploying to {args.mod_dir}...", flush=True)
    os.makedirs(args.mod_dir, exist_ok=True)
    files = [
        (MCTS_DLL, "sts2_mcts.dll"),
        (MOD_DLL, "Sts2CombatAI.dll"),
        (MOD_MANIFEST, "mod_manifest.json"),
        (args.bin, "ironclad_a10_e2e_v31_stsn25.bin"),
    ]
    for src, name in files:
        changed = copy_if_changed(src, os.path.join(args.mod_dir, name))
        print(f"  {name:<20} : {'updated' if changed else 'up-to-date'}")

    print(f"\n[DEPLOY OK] Completed in {time.perf_counter() - t0:.2f}s -> {args.mod_dir}")


if __name__ == "__main__":
    main()
