using System;
using System.Linq;
using System.Text;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2CombatAI;

/// <summary>
/// Pure Godot HUD display layer (zero game-logic coupling).
/// Polls E2Ev3ModAdvisor.EvaluateCurrent with state-fingerprint caching (zero idle MCTS stutter!)
/// and renders real-time V_win + Top-6 recommendations.
/// Hotkeys: F8 = toggle HUD visibility, F9 = toggle Combat PIMC-MCTS (0 vs 64 sims), F10 = force refresh.
/// </summary>
public partial class AdvisorOverlay : CanvasLayer
{
    PanelContainer? _panel;
    Label? _titleLbl;
    Label? _bodyLbl;
    double _accum;
    double _sinceEval;
    bool _visible = true;
    int _mctsSims = 0;
    long _lastFingerprint = long.MinValue;
    bool _forceRefresh = true;

    public override void _Ready()
    {
        Layer = 120;
        var root = new Control
        {
            Name = "Sts2AiHudRoot",
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        root.SetAnchorsPreset(Control.LayoutPreset.FullRect);
        AddChild(root);

        _panel = new PanelContainer
        {
            MouseFilter = Control.MouseFilterEnum.Ignore,
            Position = new Vector2(18, 86),
            CustomMinimumSize = new Vector2(400, 0),
        };
        var sb = new StyleBoxFlat
        {
            BgColor = new Color(0.06f, 0.08f, 0.12f, 0.84f),
            BorderColor = new Color(0.32f, 0.72f, 0.96f, 0.75f),
            BorderWidthLeft = 2,
            BorderWidthRight = 2,
            BorderWidthTop = 2,
            BorderWidthBottom = 2,
            CornerRadiusTopLeft = 8,
            CornerRadiusTopRight = 8,
            CornerRadiusBottomLeft = 8,
            CornerRadiusBottomRight = 8,
            ContentMarginLeft = 12,
            ContentMarginRight = 12,
            ContentMarginTop = 10,
            ContentMarginBottom = 10,
        };
        _panel.AddThemeStyleboxOverride("panel", sb);
        root.AddChild(_panel);

        var vbox = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        _panel.AddChild(vbox);

        _titleLbl = new Label
        {
            Text = "STS2 AI v3.1 [F8 显隐 | F9 MCTS:关]",
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        _titleLbl.AddThemeColorOverride("font_color", new Color(0.55f, 0.88f, 1.0f));
        _titleLbl.AddThemeFontSizeOverride("font_size", 16);
        vbox.AddChild(_titleLbl);

        _bodyLbl = new Label
        {
            Text = "等待进入对局...",
            MouseFilter = Control.MouseFilterEnum.Ignore,
            AutowrapMode = TextServer.AutowrapMode.WordSmart,
        };
        _bodyLbl.AddThemeColorOverride("font_color", new Color(0.94f, 0.96f, 0.99f));
        _bodyLbl.AddThemeFontSizeOverride("font_size", 15);
        vbox.AddChild(_bodyLbl);
    }

    public override void _Input(InputEvent @event)
    {
        if (@event is InputEventKey { Pressed: true, Echo: false } k)
        {
            if (k.Keycode == Key.F8)
            {
                _visible = !_visible;
                if (_panel != null) _panel.Visible = _visible;
                if (_visible) _forceRefresh = true;
            }
            else if (k.Keycode == Key.F9)
            {
                _mctsSims = _mctsSims == 0 ? 64 : 0;
                _forceRefresh = true;
                _accum = 1.0;
            }
            else if (k.Keycode == Key.F10)
            {
                _forceRefresh = true;
                _accum = 1.0;
            }
        }
    }

    static long ComputeStateFingerprint(RunState s, Player me, Control? topOverlay, NPlayerHand? hand, int mctsSims)
    {
        var hc = new HashCode();
        hc.Add(mctsSims);
        hc.Add(me.Character?.Id.Entry ?? "");
        hc.Add(s.CurrentActIndex);
        hc.Add(s.TotalFloor);
        hc.Add(s.CurrentRoom?.GetType().Name ?? "");
        hc.Add(topOverlay?.GetType().Name ?? "");
        hc.Add(topOverlay != null ? topOverlay.GetInstanceId() : 0UL);
        hc.Add(E2Ev3ModAdvisor.GetOverlaySelectionFingerprint(topOverlay));
        hc.Add(NMapScreen.Instance is { IsOpen: true, IsTravelEnabled: true });
        hc.Add(me.Creature.CurrentHp);
        hc.Add(me.Creature.MaxHp);
        hc.Add(me.Creature.Block);
        hc.Add(me.Gold);
        hc.Add(me.Deck.Cards.Count);
        hc.Add(me.Relics.Count);
        for (int i = 0; i < me.PotionSlots.Count; i++)
            hc.Add(me.PotionSlots[i]?.Id.Entry ?? "");
        if (CombatManager.Instance.IsInProgress)
        {
            var cs = (s.CurrentRoom as CombatRoom)?.CombatState ?? CombatManager.Instance.DebugOnlyGetState();
            if (cs != null)
            {
                hc.Add(cs.RoundNumber);
                hc.Add(me.PlayerCombatState?.Energy ?? -1);
                hc.Add(CombatManager.Instance.History.Entries.Count());
                foreach (var pw in me.Creature.Powers)
                {
                    hc.Add(pw.Id.Entry);
                    hc.Add(pw.Amount);
                }
                if (me.PlayerCombatState != null)
                {
                    var hCards = me.PlayerCombatState.Hand.Cards;
                    hc.Add(hCards.Count);
                    for (int i = 0; i < hCards.Count; i++)
                    {
                        hc.Add(hCards[i].Id.Entry);
                        hc.Add(hCards[i].IsUpgraded);
                        hc.Add(hCards[i].EnergyCost.GetWithModifiers(MegaCrit.Sts2.Core.Entities.Cards.CostModifiers.All));
                    }
                    hc.Add(me.PlayerCombatState.DrawPile.Cards.Count);
                    hc.Add(me.PlayerCombatState.DiscardPile.Cards.Count);
                }
                foreach (var en in cs.Enemies)
                {
                    hc.Add(en.IsAlive);
                    hc.Add(en.CurrentHp);
                    hc.Add(en.Block);
                    hc.Add(en.Monster?.NextMove?.StateId ?? "");
                    foreach (var pw in en.Powers)
                    {
                        hc.Add(pw.Id.Entry);
                        hc.Add(pw.Amount);
                    }
                }
            }
            if (hand != null)
            {
                hc.Add(hand.IsInCardSelection);
                hc.Add((int)hand.CurrentMode);
            }
        }
        else if (s.CurrentRoom is RestSiteRoom rsr)
        {
            var rOpts = rsr.Options ?? NRestSiteRoom.Instance?.Options;
            hc.Add(rOpts?.Count ?? -1);
            if (rOpts != null)
            {
                foreach (var o in rOpts)
                {
                    hc.Add(o.GetType().Name);
                    hc.Add(o.IsEnabled);
                }
            }
            hc.Add(NRestSiteRoom.Instance != null);
            hc.Add(NRestSiteRoom.Instance?.ProceedButton?.IsEnabled == true);
        }
        else if (s.CurrentRoom is EventRoom)
        {
            var localEv = RunManager.Instance.EventSynchronizer?.GetLocalEvent();
            if (localEv?.CurrentOptions != null)
            {
                hc.Add(localEv.CurrentOptions.Count);
                foreach (var o in localEv.CurrentOptions) { hc.Add(o.TextKey); hc.Add(o.IsLocked); }
            }
        }
        else if (s.CurrentRoom is MerchantRoom)
        {
            var inv = RunManager.Instance.MerchantSynchronizer?.GetLocalInventory();
            if (inv != null)
                foreach (var e in inv.AllEntries) hc.Add(e.IsStocked);
        }
        return hc.ToHashCode();
    }

    public override void _Process(double delta)
    {
        if (!_visible || _panel == null || _titleLbl == null || _bodyLbl == null) return;
        _accum += delta;
        _sinceEval += delta;
        if (_accum < 0.20) return;
        _accum = 0.0;

        try
        {
            if (!E2Ev3ModAdvisor.IsReady)
            {
                _bodyLbl.Text = "模型未加载 (检查 sts2_mcts.dll 与 ironclad / silent .bin 权重)";
                return;
            }
            var s = RunManager.Instance?.DebugOnlyGetState();
            if (s == null || s.Players == null || s.Players.Count == 0)
            {
                _panel.Visible = false;
                _lastFingerprint = long.MinValue;
                return;
            }
            _panel.Visible = true;
            var me = s.Players[0];
            Control? topOverlay = NOverlayStack.Instance?.Peek() as Control;
            NPlayerHand? hand = (NCombatRoom.Instance ?? NEventRoom.Instance?.EmbeddedCombatRoom)?.Ui?.Hand;

            long fp = ComputeStateFingerprint(s, me, topOverlay, hand, _mctsSims);
            // Skip redundant eval when state is unchanged (prevents MCTS=64 from re-running 4x/sec while idle!).
            // In pure-policy mode (~5ms), also do a 0.5s safety refresh for multi-select checkboxes inside overlays.
            bool overlayMultiSelect = topOverlay != null;
            if (!_forceRefresh && fp == _lastFingerprint && (_mctsSims > 0 || !overlayMultiSelect || _sinceEval < 0.5))
                return;
            _lastFingerprint = fp;
            _forceRefresh = false;
            _sinceEval = 0.0;

            var res = E2Ev3ModAdvisor.EvaluateCurrent(s, me, topOverlay, hand, _mctsSims);
            string charStr = E2Ev3ModAdvisor.GetCharacterLabel(me);
            string mctsStr = _mctsSims > 0 ? $"MCTS:{_mctsSims}" : "纯策略";
            if (res == null)
            {
                _titleLbl.Text = $"STS2 AI v3.1 [{charStr} | {mctsStr}] (F8 隐藏 | F9 MCTS | F10 刷新)";
                _bodyLbl.Text = $"房间: {s.CurrentRoom?.GetType().Name ?? "-"} | 等待决策...";
                return;
            }

            string winStr = res.VWin >= 0f ? $"胜率 {res.VWin:P1}" : "规则建议";
            _titleLbl.Text = $"STS2 AI v3.1 | {charStr} | {res.ScreenTag} | {winStr} [{mctsStr}]";

            var sb = new StringBuilder();
            int showN = Math.Min(6, res.Options.Count);
            for (int i = 0; i < showN; i++)
            {
                var o = res.Options[i];
                string mark = i == 0 ? "★" : "  ";
                sb.AppendLine($"{mark} {i + 1}. {o.Label}  ({o.Prob:P0})");
            }
            if (showN == 0) sb.AppendLine(res.Summary);
            _bodyLbl.Text = sb.ToString().TrimEnd();
        }
        catch (Exception ex)
        {
            _bodyLbl.Text = $"[AI 桥接异常] {ex.Message}";
        }
    }
}
