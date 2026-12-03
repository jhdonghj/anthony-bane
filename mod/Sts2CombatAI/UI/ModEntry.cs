using System;
using System.IO;
using System.Reflection;
using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Nodes;

namespace Sts2CombatAI;

/// <summary>
/// Steam MOD entry point for STS2 E2E v3.1 AI Advisor.
/// Initializes read-only Harmony selection hooks, loads sts2_mcts.dll + STSN v25 weights,
/// and attaches the floating HUD overlay (AdvisorOverlay) to NGame.Instance.
/// </summary>
[ModInitializer(nameof(Initialize))]
public static class ModEntry
{
    static bool _initialized;
    static Harmony? _harmony;
    static AdvisorOverlay? _overlay;

    public static void Initialize()
    {
        if (_initialized) return;
        _initialized = true;
        try
        {
            string modDir = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location) ?? ".";
            string? ironcladBin = Path.Combine(modDir, "ironclad_a10_e2e_v31_stsn25.bin");
            if (!File.Exists(ironcladBin)) ironcladBin = Path.Combine(modDir, "e2e_v31_live.bin");
            if (!File.Exists(ironcladBin)) ironcladBin = Path.Combine(modDir, "ironclad_ppo.bin");
            if (!File.Exists(ironcladBin)) ironcladBin = null;

            string? silentBin = Path.Combine(modDir, "silent_a10_e2e_v31_stsn25.bin");
            if (!File.Exists(silentBin)) silentBin = null;

            _harmony = new Harmony("com.sts2rl.combat_ai_v31");
            E2Ev3ScreenHooks.Install(_harmony);

            // Attach HUD once NRun enters the scene tree (safe even if Initialize runs before NGame._Ready)
            var onRunReady = typeof(NRun).GetMethod("_Ready", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
            if (onRunReady != null)
            {
                var post = typeof(ModEntry).GetMethod(nameof(OnNRunReady), BindingFlags.Static | BindingFlags.NonPublic)!;
                _harmony.Patch(onRunReady, postfix: new HarmonyMethod(post));
            }

            if (ironcladBin != null || silentBin != null)
            {
                // Default useInt8=0 (Exact FP32, ~5ms/eval, exact parity with A10 real-game benchmarks)
                E2Ev3ModAdvisor.InitDual(ironcladBin, silentBin, useInt8: 0);
                GD.Print($"[Sts2CombatAI] Loaded E2E v3.1 models: Ironclad={ironcladBin ?? "none"}, Silent={silentBin ?? "none"}");
            }
            else
            {
                GD.PrintErr($"[Sts2CombatAI] No model files found in {modDir} (expected ironclad_a10_e2e_v31_stsn25.bin and/or silent_a10_e2e_v31_stsn25.bin)");
            }
        }
        catch (Exception ex)
        {
            GD.PrintErr($"[Sts2CombatAI] Init failed: {ex}");
        }
    }

    static void OnNRunReady(NRun __instance)
    {
        try
        {
            if (_overlay != null && GodotObject.IsInstanceValid(_overlay)) return;
            _overlay = new AdvisorOverlay();
            var host = (Node?)NGame.Instance ?? __instance;
            host.CallDeferred(Node.MethodName.AddChild, _overlay);
        }
        catch (Exception ex)
        {
            GD.PrintErr($"[Sts2CombatAI] Failed to attach AdvisorOverlay: {ex}");
        }
    }
}
