using System;
using System.Collections.Generic;
using System.Linq;
using Godot;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Runs.History;
using MegaCrit.Sts2.Core.Saves.Runs;

namespace Sts2CombatAI;

/// <summary>
/// Fixed-height interactive win-rate curve (WinRate vs Floor) with hover inspection tooltip.
/// Uses plain Godot Control + Draw/GuiInput/MouseExited signals (zero Godot.NET.Sdk source-generator dependency).
/// </summary>
public sealed class WinRateChart
{
    sealed class FloorSample
    {
        public int Floor;
        public int Act;
        public float WinRate;
        public MapPointType PointType;
        public bool IsMcts;
    }

    const float ChartHeight = 86f;
    const float PadLeft = 28f;
    const float PadRight = 10f;
    const float PadTop = 18f;
    const float PadBottom = 14f;

    PanelContainer _container = null!;
    Control _canvas = null!;
    Label _curValLbl = null!;
    Label _axisTopLbl = null!;
    Label _axisMidLbl = null!;
    Label _axisBotLbl = null!;
    Label _xMinLbl = null!;
    Label _xMaxLbl = null!;

    Control? _overlayRoot;
    PanelContainer? _tooltip;
    Label? _tooltipTitleLbl;
    Label? _tooltipWinLbl;
    Label? _tooltipBodyLbl;

    readonly SortedDictionary<int, FloorSample> _samples = new();
    readonly List<FloorSample> _ordered = new();
    readonly List<Vector2> _screenPts = new();

    RunState? _trackedRun;
    Player? _trackedPlayer;
    int _lastSeenFloor = -1;
    int _hoveredIdx = -1;
    Vector2 _lastMouseLocal;
    bool _mouseInside;

    public Control RootControl => _container;

    public void Attach(VBoxContainer parent, Control overlayRoot)
    {
        _overlayRoot = overlayRoot;

        _container = new PanelContainer
        {
            MouseFilter = Control.MouseFilterEnum.Stop,
            CustomMinimumSize = new Vector2(340f, ChartHeight),
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
        };
        var boxStyle = new StyleBoxFlat
        {
            BgColor = new Color(0.042f, 0.056f, 0.092f, 0.92f),
            BorderColor = new Color(0.24f, 0.42f, 0.62f, 0.50f),
            BorderWidthLeft = 1,
            BorderWidthRight = 1,
            BorderWidthTop = 1,
            BorderWidthBottom = 1,
            CornerRadiusTopLeft = 6,
            CornerRadiusTopRight = 6,
            CornerRadiusBottomLeft = 6,
            CornerRadiusBottomRight = 6,
            ContentMarginLeft = 0,
            ContentMarginRight = 0,
            ContentMarginTop = 0,
            ContentMarginBottom = 0,
        };
        _container.AddThemeStyleboxOverride("panel", boxStyle);
        parent.AddChild(_container);

        _canvas = new Control
        {
            MouseFilter = Control.MouseFilterEnum.Stop,
            CustomMinimumSize = new Vector2(338f, ChartHeight - 2f),
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            SizeFlagsVertical = Control.SizeFlags.ExpandFill,
        };
        _canvas.Draw += OnCanvasDraw;
        _canvas.GuiInput += OnCanvasGuiInput;
        _canvas.MouseExited += OnCanvasMouseExited;
        _container.AddChild(_canvas);

        // Fixed Y-axis micro labels (never affect outer layout!)
        _axisTopLbl = MakeMicroLabel("100", new Color(0.46f, 0.54f, 0.66f, 0.85f), HorizontalAlignment.Right);
        _axisTopLbl.Position = new Vector2(2f, PadTop - 7f);
        _axisTopLbl.Size = new Vector2(PadLeft - 5f, 12f);
        _canvas.AddChild(_axisTopLbl);

        _axisMidLbl = MakeMicroLabel("50", new Color(0.46f, 0.54f, 0.66f, 0.75f), HorizontalAlignment.Right);
        _axisMidLbl.Position = new Vector2(2f, (PadTop + (ChartHeight - PadBottom)) * 0.5f - 7f);
        _axisMidLbl.Size = new Vector2(PadLeft - 5f, 12f);
        _canvas.AddChild(_axisMidLbl);

        _axisBotLbl = MakeMicroLabel("0", new Color(0.46f, 0.54f, 0.66f, 0.85f), HorizontalAlignment.Right);
        _axisBotLbl.Position = new Vector2(2f, ChartHeight - PadBottom - 8f);
        _axisBotLbl.Size = new Vector2(PadLeft - 5f, 12f);
        _canvas.AddChild(_axisBotLbl);

        // Fixed X-axis floor range micro labels
        _xMinLbl = MakeMicroLabel("", new Color(0.50f, 0.58f, 0.70f, 0.85f), HorizontalAlignment.Left);
        _xMinLbl.Position = new Vector2(PadLeft, ChartHeight - PadBottom);
        _xMinLbl.Size = new Vector2(60f, 13f);
        _canvas.AddChild(_xMinLbl);

        _xMaxLbl = MakeMicroLabel("", new Color(0.50f, 0.58f, 0.70f, 0.85f), HorizontalAlignment.Right);
        _xMaxLbl.AnchorLeft = 1f;
        _xMaxLbl.AnchorRight = 1f;
        _xMaxLbl.OffsetLeft = -70f;
        _xMaxLbl.OffsetRight = -PadRight;
        _xMaxLbl.OffsetTop = ChartHeight - PadBottom;
        _xMaxLbl.OffsetBottom = ChartHeight;
        _canvas.AddChild(_xMaxLbl);

        // Current win-rate badge pinned inside top-right corner of the chart (zero vertical shift!)
        _curValLbl = new Label
        {
            Text = "--",
            MouseFilter = Control.MouseFilterEnum.Ignore,
            HorizontalAlignment = HorizontalAlignment.Right,
            AnchorLeft = 0f,
            AnchorRight = 1f,
            OffsetLeft = PadLeft,
            OffsetRight = -PadRight,
            OffsetTop = 1f,
            OffsetBottom = 16f,
        };
        _curValLbl.AddThemeFontSizeOverride("font_size", 11);
        _curValLbl.AddThemeColorOverride("font_color", new Color(0.55f, 0.88f, 0.72f));
        _canvas.AddChild(_curValLbl);

        // Floating tooltip attached to overlayRoot so it is never clipped by the HUD panel
        _tooltip = new PanelContainer
        {
            MouseFilter = Control.MouseFilterEnum.Ignore,
            Visible = false,
            ZIndex = 200,
            CustomMinimumSize = new Vector2(250f, 0f),
        };
        var tipStyle = new StyleBoxFlat
        {
            BgColor = new Color(0.055f, 0.072f, 0.118f, 0.96f),
            BorderColor = new Color(0.42f, 0.78f, 0.98f, 0.88f),
            BorderWidthLeft = 1,
            BorderWidthRight = 1,
            BorderWidthTop = 1,
            BorderWidthBottom = 1,
            CornerRadiusTopLeft = 7,
            CornerRadiusTopRight = 7,
            CornerRadiusBottomLeft = 7,
            CornerRadiusBottomRight = 7,
            ContentMarginLeft = 10,
            ContentMarginRight = 10,
            ContentMarginTop = 7,
            ContentMarginBottom = 7,
        };
        _tooltip.AddThemeStyleboxOverride("panel", tipStyle);
        overlayRoot.AddChild(_tooltip);

        var tipBox = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        tipBox.AddThemeConstantOverride("separation", 3);
        _tooltip.AddChild(tipBox);

        _tooltipTitleLbl = new Label
        {
            MouseFilter = Control.MouseFilterEnum.Ignore,
            AutowrapMode = TextServer.AutowrapMode.WordSmart,
            CustomMinimumSize = new Vector2(250f, 0f),
        };
        _tooltipTitleLbl.AddThemeFontSizeOverride("font_size", 13);
        _tooltipTitleLbl.AddThemeColorOverride("font_color", new Color(0.95f, 0.97f, 1.0f));
        tipBox.AddChild(_tooltipTitleLbl);

        _tooltipWinLbl = new Label
        {
            MouseFilter = Control.MouseFilterEnum.Ignore,
            AutowrapMode = TextServer.AutowrapMode.WordSmart,
            CustomMinimumSize = new Vector2(250f, 0f),
        };
        _tooltipWinLbl.AddThemeFontSizeOverride("font_size", 12);
        tipBox.AddChild(_tooltipWinLbl);

        _tooltipBodyLbl = new Label
        {
            MouseFilter = Control.MouseFilterEnum.Ignore,
            AutowrapMode = TextServer.AutowrapMode.WordSmart,
            CustomMinimumSize = new Vector2(250f, 0f),
        };
        _tooltipBodyLbl.AddThemeFontSizeOverride("font_size", 11);
        _tooltipBodyLbl.AddThemeColorOverride("font_color", new Color(0.82f, 0.88f, 0.95f));
        tipBox.AddChild(_tooltipBodyLbl);
    }

    static Label MakeMicroLabel(string text, Color color, HorizontalAlignment align)
    {
        var l = new Label
        {
            Text = text,
            MouseFilter = Control.MouseFilterEnum.Ignore,
            HorizontalAlignment = align,
        };
        l.AddThemeFontSizeOverride("font_size", 9);
        l.AddThemeColorOverride("font_color", color);
        return l;
    }

    public void Clear()
    {
        _samples.Clear();
        _ordered.Clear();
        _screenPts.Clear();
        _trackedRun = null;
        _trackedPlayer = null;
        _lastSeenFloor = -1;
        _hoveredIdx = -1;
        _mouseInside = false;
        HideTooltip();
        if (_curValLbl != null && GodotObject.IsInstanceValid(_curValLbl))
            _curValLbl.Text = "--";
        if (_xMinLbl != null && GodotObject.IsInstanceValid(_xMinLbl))
            _xMinLbl.Text = "";
        if (_xMaxLbl != null && GodotObject.IsInstanceValid(_xMaxLbl))
            _xMaxLbl.Text = "";
        if (_canvas != null && GodotObject.IsInstanceValid(_canvas))
            _canvas.QueueRedraw();
    }

    public void HideTooltip()
    {
        if (_tooltip != null && GodotObject.IsInstanceValid(_tooltip))
            _tooltip.Visible = false;
    }

    public void Record(RunState s, Player me, AdviceResult? res)
    {
        // Detect new run cleanly (different RunState instance or floor reset)
        bool newRun = !ReferenceEquals(_trackedRun, s) ||
                      (_lastSeenFloor > 2 && s.TotalFloor < _lastSeenFloor);
        if (newRun)
        {
            _samples.Clear();
            _ordered.Clear();
            _hoveredIdx = -1;
            HideTooltip();
        }
        _trackedRun = s;
        _trackedPlayer = me;
        _lastSeenFloor = s.TotalFloor;

        int floor = Math.Max(1, s.TotalFloor);
        int act = Math.Clamp(s.CurrentActIndex + 1, 1, 3);
        MapPointType pt = ResolveCurrentMapPointType(s);

        if (res != null)
        {
            bool useMcts = res.MctsQ >= 0f && res.MctsSimsRun > 1;
            float val = useMcts ? Math.Clamp(res.MctsQ, 0f, 1f) : (res.VWin >= 0f ? Math.Clamp(res.VWin, 0f, 1f) : -1f);
            if (val >= 0f)
            {
                if (_samples.TryGetValue(floor, out var existing))
                {
                    existing.WinRate = val;
                    existing.Act = act;
                    existing.IsMcts = useMcts;
                    if (pt != MapPointType.Unassigned) existing.PointType = pt;
                }
                else
                {
                    _samples[floor] = new FloorSample
                    {
                        Floor = floor,
                        Act = act,
                        WinRate = val,
                        PointType = pt,
                        IsMcts = useMcts,
                    };
                }
            }
        }

        _ordered.Clear();
        foreach (var kv in _samples) _ordered.Add(kv.Value);

        if (_ordered.Count > 0)
        {
            var last = _ordered[_ordered.Count - 1];
            _xMinLbl.Text = $"F{_ordered[0].Floor}";
            _xMaxLbl.Text = _ordered.Count > 1 ? $"F{last.Floor}" : "";
            _curValLbl.Text = last.IsMcts ? $"MCTS {last.WinRate:P1}" : $"{last.WinRate:P1}";
            _curValLbl.AddThemeColorOverride("font_color", WinColor(last.WinRate));
        }
        else
        {
            _xMinLbl.Text = "";
            _xMaxLbl.Text = "";
            _curValLbl.Text = "--";
            _curValLbl.AddThemeColorOverride("font_color", new Color(0.56f, 0.64f, 0.74f));
        }

        _canvas.QueueRedraw();
        if (_mouseInside) UpdateHoverAt(_lastMouseLocal);
    }

    static MapPointType ResolveCurrentMapPointType(RunState s)
    {
        try
        {
            var hist = s.MapPointHistory;
            if (hist != null && hist.Count > 0)
            {
                var curActList = hist[hist.Count - 1];
                if (curActList != null && curActList.Count > 0)
                    return curActList[curActList.Count - 1].MapPointType;
            }
        }
        catch { }

        return s.CurrentRoom switch
        {
            CombatRoom cr => cr.RoomType switch
            {
                RoomType.Boss => MapPointType.Boss,
                RoomType.Elite => MapPointType.Elite,
                _ => MapPointType.Monster,
            },
            MerchantRoom => MapPointType.Shop,
            RestSiteRoom => MapPointType.RestSite,
            TreasureRoom => MapPointType.Treasure,
            EventRoom er => er.CanonicalEvent is AncientEventModel ? MapPointType.Ancient : MapPointType.Unknown,
            _ => MapPointType.Unassigned,
        };
    }

    static Color WinColor(float p) =>
        p >= 0.70f ? new Color(0.36f, 0.92f, 0.62f) :
        p >= 0.40f ? new Color(0.98f, 0.82f, 0.36f) :
                     new Color(0.98f, 0.44f, 0.44f);

    static Color PointColor(MapPointType t, float p) => t switch
    {
        MapPointType.Boss => new Color(1.0f, 0.40f, 0.42f),
        MapPointType.Elite => new Color(0.98f, 0.66f, 0.28f),
        MapPointType.Shop => new Color(0.38f, 0.86f, 1.0f),
        MapPointType.RestSite => new Color(0.45f, 0.95f, 0.58f),
        MapPointType.Ancient => new Color(1.0f, 0.88f, 0.38f),
        MapPointType.Treasure => new Color(0.96f, 0.80f, 0.32f),
        _ => WinColor(p),
    };

    void RecomputeScreenPoints(Vector2 size)
    {
        _screenPts.Clear();
        if (_ordered.Count == 0) return;

        float x0 = PadLeft;
        float x1 = Math.Max(x0 + 10f, size.X - PadRight);
        float y0 = PadTop;
        float y1 = Math.Max(y0 + 10f, size.Y - PadBottom);
        float w = x1 - x0;
        float h = y1 - y0;

        int fMin = _ordered[0].Floor;
        int fMax = _ordered[_ordered.Count - 1].Floor;
        int span = Math.Max(1, fMax - fMin);

        for (int i = 0; i < _ordered.Count; i++)
        {
            var s = _ordered[i];
            float tx = _ordered.Count == 1 ? 0.5f : (float)(s.Floor - fMin) / span;
            float x = x0 + tx * w;
            float y = y1 - Math.Clamp(s.WinRate, 0f, 1f) * h;
            _screenPts.Add(new Vector2(x, y));
        }
    }

    void OnCanvasDraw()
    {
        if (_canvas == null || !GodotObject.IsInstanceValid(_canvas)) return;
        Vector2 size = _canvas.Size;
        if (size.X < 40f || size.Y < 24f) return;

        float x0 = PadLeft;
        float x1 = Math.Max(x0 + 10f, size.X - PadRight);
        float y0 = PadTop;
        float y1 = Math.Max(y0 + 10f, size.Y - PadBottom);
        float h = y1 - y0;

        // Horizontal grid lines (0%, 25%, 50%, 75%, 100%)
        var gridCol = new Color(0.28f, 0.38f, 0.52f, 0.25f);
        var midCol = new Color(0.38f, 0.52f, 0.70f, 0.38f);
        _canvas.DrawLine(new Vector2(x0, y0), new Vector2(x1, y0), gridCol, 1f);
        _canvas.DrawLine(new Vector2(x0, y0 + h * 0.25f), new Vector2(x1, y0 + h * 0.25f), gridCol, 1f);
        _canvas.DrawLine(new Vector2(x0, y0 + h * 0.50f), new Vector2(x1, y0 + h * 0.50f), midCol, 1f);
        _canvas.DrawLine(new Vector2(x0, y0 + h * 0.75f), new Vector2(x1, y0 + h * 0.75f), gridCol, 1f);
        _canvas.DrawLine(new Vector2(x0, y1), new Vector2(x1, y1), gridCol, 1f);

        RecomputeScreenPoints(size);
        if (_screenPts.Count == 0) return;

        // Subtle vertical Act transition markers
        var actDivCol = new Color(0.85f, 0.74f, 0.40f, 0.24f);
        for (int i = 1; i < _ordered.Count; i++)
        {
            if (_ordered[i].Act != _ordered[i - 1].Act)
            {
                float ax = (_screenPts[i - 1].X + _screenPts[i].X) * 0.5f;
                _canvas.DrawLine(new Vector2(ax, y0), new Vector2(ax, y1), actDivCol, 1f);
            }
        }

        // Translucent fill under curve
        if (_screenPts.Count >= 2)
        {
            var poly = new Vector2[_screenPts.Count + 2];
            for (int i = 0; i < _screenPts.Count; i++) poly[i] = _screenPts[i];
            poly[_screenPts.Count] = new Vector2(_screenPts[_screenPts.Count - 1].X, y1);
            poly[_screenPts.Count + 1] = new Vector2(_screenPts[0].X, y1);
            Color lastCol = WinColor(_ordered[_ordered.Count - 1].WinRate);
            _canvas.DrawColoredPolygon(poly, new Color(lastCol.R, lastCol.G, lastCol.B, 0.13f));

            // Segment-colored curve lines
            for (int i = 1; i < _screenPts.Count; i++)
            {
                float avgP = (_ordered[i - 1].WinRate + _ordered[i].WinRate) * 0.5f;
                _canvas.DrawLine(_screenPts[i - 1], _screenPts[i], WinColor(avgP), 2.0f, true);
            }
        }

        // Per-floor dots (highlight Boss / Elite / latest)
        for (int i = 0; i < _screenPts.Count; i++)
        {
            var s = _ordered[i];
            bool isLast = i == _screenPts.Count - 1;
            bool isSpecial = s.PointType is MapPointType.Boss or MapPointType.Elite;
            float r = isLast ? 3.4f : (isSpecial ? 2.6f : (_screenPts.Count <= 18 ? 2.1f : 1.5f));
            Color c = PointColor(s.PointType, s.WinRate);
            if (isLast)
                _canvas.DrawCircle(_screenPts[i], 5.6f, new Color(c.R, c.G, c.B, 0.28f));
            _canvas.DrawCircle(_screenPts[i], r, c);
        }

        // Hover crosshair + ring
        if (_hoveredIdx >= 0 && _hoveredIdx < _screenPts.Count)
        {
            Vector2 hp = _screenPts[_hoveredIdx];
            var hs = _ordered[_hoveredIdx];
            _canvas.DrawLine(new Vector2(hp.X, y0), new Vector2(hp.X, y1), new Color(0.80f, 0.92f, 1.0f, 0.55f), 1f);
            Color hc = WinColor(hs.WinRate);
            _canvas.DrawCircle(hp, 6.2f, new Color(1f, 1f, 1f, 0.30f));
            _canvas.DrawCircle(hp, 4.0f, hc);
        }
    }

    void OnCanvasGuiInput(InputEvent @event)
    {
        if (@event is InputEventMouseMotion mm)
        {
            _mouseInside = true;
            _lastMouseLocal = mm.Position;
            UpdateHoverAt(mm.Position);
        }
    }

    void OnCanvasMouseExited()
    {
        _mouseInside = false;
        if (_hoveredIdx != -1)
        {
            _hoveredIdx = -1;
            _canvas.QueueRedraw();
        }
        HideTooltip();
    }

    void UpdateHoverAt(Vector2 localPos)
    {
        if (_ordered.Count == 0 || _canvas == null || !GodotObject.IsInstanceValid(_canvas))
        {
            _hoveredIdx = -1;
            HideTooltip();
            return;
        }
        RecomputeScreenPoints(_canvas.Size);
        int best = -1;
        float bestDist = float.MaxValue;
        for (int i = 0; i < _screenPts.Count; i++)
        {
            float dx = MathF.Abs(_screenPts[i].X - localPos.X);
            if (dx < bestDist)
            {
                bestDist = dx;
                best = i;
            }
        }

        if (best < 0 || bestDist > 36f)
        {
            if (_hoveredIdx != -1)
            {
                _hoveredIdx = -1;
                _canvas.QueueRedraw();
            }
            HideTooltip();
            return;
        }

        if (_hoveredIdx != best)
        {
            _hoveredIdx = best;
            _canvas.QueueRedraw();
        }
        ShowTooltipFor(best);
    }

    void ShowTooltipFor(int idx)
    {
        if (_tooltip == null || _tooltipTitleLbl == null || _tooltipWinLbl == null || _tooltipBodyLbl == null || _overlayRoot == null)
            return;

        var sample = _ordered[idx];
        float? prevWin = idx > 0 ? _ordered[idx - 1].WinRate : null;

        MapPointHistoryEntry? histEntry = FindHistoryEntryForFloor(_trackedRun, sample.Floor);
        PlayerMapPointHistoryEntry? pStats = null;
        if (histEntry != null && histEntry.PlayerStats is { Count: > 0 })
        {
            ulong myId = _trackedPlayer?.NetId ?? 0;
            pStats = histEntry.PlayerStats.FirstOrDefault(p => p.PlayerId == myId) ?? histEntry.PlayerStats[0];
        }

        // Title line: Act · Floor · Room / Encounter / Event name
        string roomDesc = DescribeFloorRoom(histEntry, sample.PointType);
        _tooltipTitleLbl.Text = $"Act {sample.Act} · F{sample.Floor}  {roomDesc}";

        // Win rate + delta line
        string winTxt = E2Ev3Loc.T($"胜率: {sample.WinRate:P1}", $"Win: {sample.WinRate:P1}");
        if (prevWin.HasValue)
        {
            float d = sample.WinRate - prevWin.Value;
            string sign = d >= 0f ? "+" : "";
            winTxt += $"  ({sign}{d:P1})";
        }
        _tooltipWinLbl.Text = winTxt;
        _tooltipWinLbl.AddThemeColorOverride("font_color", WinColor(sample.WinRate));

        // Detailed body lines from MapPointHistoryEntry
        var lines = new List<string>();
        if (pStats != null)
        {
            // HP & damage/heal/maxHp
            var hpParts = new List<string> { $"HP {pStats.CurrentHp}/{pStats.MaxHp}" };
            if (pStats.DamageTaken > 0) hpParts.Add(E2Ev3Loc.T($"扣血 -{pStats.DamageTaken}", $"-{pStats.DamageTaken} dmg"));
            if (pStats.HpHealed > 0) hpParts.Add(E2Ev3Loc.T($"回复 +{pStats.HpHealed}", $"+{pStats.HpHealed} heal"));
            if (pStats.MaxHpGained > 0) hpParts.Add(E2Ev3Loc.T($"上限 +{pStats.MaxHpGained}", $"+{pStats.MaxHpGained} maxHP"));
            if (pStats.MaxHpLost > 0) hpParts.Add(E2Ev3Loc.T($"上限 -{pStats.MaxHpLost}", $"-{pStats.MaxHpLost} maxHP"));
            lines.Add(string.Join(" · ", hpParts));

            // Gold summary
            var goldParts = new List<string>();
            if (pStats.GoldGained > 0) goldParts.Add($"+{pStats.GoldGained}G");
            if (pStats.GoldSpent > 0) goldParts.Add(E2Ev3Loc.T($"花费 -{pStats.GoldSpent}G", $"spent -{pStats.GoldSpent}G"));
            if (pStats.GoldLost > 0) goldParts.Add(E2Ev3Loc.T($"失去 -{pStats.GoldLost}G", $"lost -{pStats.GoldLost}G"));
            if (pStats.GoldStolen > 0) goldParts.Add(E2Ev3Loc.T($"被偷 -{pStats.GoldStolen}G", $"stolen -{pStats.GoldStolen}G"));
            if (goldParts.Count > 0)
                lines.Add(E2Ev3Loc.T("金币: ", "Gold: ") + string.Join(", ", goldParts) + $" ({pStats.CurrentGold}G)");

            // Rest site choices
            if (pStats.RestSiteChoices is { Count: > 0 })
            {
                var rNames = pStats.RestSiteChoices.Select(FormatRestChoice);
                lines.Add(E2Ev3Loc.T("篝火: ", "Rest: ") + string.Join(", ", rNames));
            }

            // Ancient & Event choices
            if (pStats.AncientChoices is { Count: > 0 })
            {
                var pickedAnc = pStats.AncientChoices.Where(a => a.WasChosen)
                    .Select(a => !string.IsNullOrEmpty(E2Ev3Loc.FormatLoc(a.Title)) ? E2Ev3Loc.FormatLoc(a.Title) : a.TextKey)
                    .Where(x => !string.IsNullOrEmpty(x)).ToList();
                if (pickedAnc.Count > 0)
                    lines.Add(E2Ev3Loc.T("先古: ", "Ancient: ") + string.Join(", ", pickedAnc));
            }
            if (pStats.EventChoices is { Count: > 0 })
            {
                var evCh = pStats.EventChoices.Select(e => E2Ev3Loc.FormatLoc(e.Title))
                    .Where(x => !string.IsNullOrEmpty(x)).ToList();
                if (evCh.Count > 0)
                    lines.Add(E2Ev3Loc.T("选择: ", "Choice: ") + string.Join(" → ", evCh));
            }

            // Shop purchases (relics / potions / colorless)
            var bought = new List<string>();
            if (pStats.BoughtRelics != null)
                foreach (var id in pStats.BoughtRelics) bought.Add(ResolveModelName(id));
            if (pStats.BoughtPotions != null)
                foreach (var id in pStats.BoughtPotions) bought.Add(ResolveModelName(id));
            if (pStats.BoughtColorless != null)
                foreach (var id in pStats.BoughtColorless) bought.Add(ResolveModelName(id));
            if (bought.Count > 0)
                lines.Add(E2Ev3Loc.T("购买: ", "Bought: ") + string.Join(", ", bought));

            // Relics gained / removed
            var relsGot = new List<string>();
            if (pStats.RelicChoices != null)
                foreach (var rc in pStats.RelicChoices)
                    if (rc.wasPicked) relsGot.Add(ResolveModelName(rc.choice));
            if (relsGot.Count > 0)
                lines.Add(E2Ev3Loc.T("遗物: ", "Relic: ") + string.Join(", ", relsGot));
            if (pStats.RelicsRemoved is { Count: > 0 })
                lines.Add(E2Ev3Loc.T("失去遗物: ", "Lost Relic: ") + string.Join(", ", pStats.RelicsRemoved.Select(ResolveModelName)));

            // Cards gained (combine CardsGained + picked CardChoices, deduplicated by display order)
            var cardsGot = new List<string>();
            if (pStats.CardsGained != null)
                foreach (var c in pStats.CardsGained) cardsGot.Add(FormatSerializableCard(c));
            if (cardsGot.Count == 0 && pStats.CardChoices != null)
                foreach (var cc in pStats.CardChoices)
                    if (cc.wasPicked) cardsGot.Add(FormatSerializableCard(cc.Card));
            if (cardsGot.Count > 0)
                lines.Add(E2Ev3Loc.T("拿牌: ", "Cards+: ") + string.Join(", ", cardsGot));

            if (pStats.UpgradedCards is { Count: > 0 })
                lines.Add(E2Ev3Loc.T("升级: ", "Upgrade: ") + string.Join(", ", pStats.UpgradedCards.Select(ResolveModelName)));
            if (pStats.CardsRemoved is { Count: > 0 })
                lines.Add(E2Ev3Loc.T("删牌: ", "Remove: ") + string.Join(", ", pStats.CardsRemoved.Select(FormatSerializableCard)));
            if (pStats.CardsTransformed is { Count: > 0 })
                lines.Add(E2Ev3Loc.T("变化: ", "Transform: ") + string.Join(", ", pStats.CardsTransformed.Select(t => $"{FormatSerializableCard(t.OriginalCard)}→{FormatSerializableCard(t.FinalCard)}")));
            if (pStats.CardsEnchanted is { Count: > 0 })
                lines.Add(E2Ev3Loc.T("附魔: ", "Enchant: ") + string.Join(", ", pStats.CardsEnchanted.Select(e => $"{FormatSerializableCard(e.Card)}[{ResolveModelName(e.Enchantment)}]")));

            // Potions gained / used / discarded
            var potsGot = new List<string>();
            if (pStats.PotionChoices != null)
                foreach (var pc in pStats.PotionChoices)
                    if (pc.wasPicked) potsGot.Add(ResolveModelName(pc.choice));
            if (potsGot.Count > 0)
                lines.Add(E2Ev3Loc.T("获药: ", "Pot+: ") + string.Join(", ", potsGot));
            if (pStats.PotionUsed is { Count: > 0 })
                lines.Add(E2Ev3Loc.T("用药: ", "Used: ") + string.Join(", ", pStats.PotionUsed.Select(ResolveModelName)));
            if (pStats.PotionDiscarded is { Count: > 0 })
                lines.Add(E2Ev3Loc.T("弃药: ", "Disc: ") + string.Join(", ", pStats.PotionDiscarded.Select(ResolveModelName)));
        }
        else if (_trackedPlayer != null)
        {
            lines.Add($"HP {_trackedPlayer.Creature.CurrentHp}/{_trackedPlayer.Creature.MaxHp} · {_trackedPlayer.Gold}G");
        }

        if (lines.Count == 0)
            lines.Add(E2Ev3Loc.T("本层暂无额外记录", "No additional floor details"));

        _tooltipBodyLbl.Text = string.Join("\n", lines);
        _tooltip.Visible = true;
        _tooltip.ResetSize();

        // Position tooltip cleanly to the left of the chart (or right if near left edge), clamped inside viewport
        Vector2 vp = _overlayRoot.GetViewportRect().Size;
        Vector2 ptGlobal = _canvas.GlobalPosition + _screenPts[idx];
        Vector2 tipSize = _tooltip.GetCombinedMinimumSize();
        float tipW = Math.Max(270f, tipSize.X);
        float tipH = Math.Max(60f, tipSize.Y);

        float tx = _container.GlobalPosition.X - tipW - 10f;
        if (tx < 8f) tx = _container.GlobalPosition.X + _container.Size.X + 10f;
        tx = Math.Clamp(tx, 8f, Math.Max(8f, vp.X - tipW - 8f));
        float ty = Math.Clamp(ptGlobal.Y - tipH * 0.35f, 8f, Math.Max(8f, vp.Y - tipH - 8f));
        _tooltip.Position = new Vector2(tx, ty);
    }

    static MapPointHistoryEntry? FindHistoryEntryForFloor(RunState? s, int totalFloor)
    {
        if (s?.MapPointHistory == null || totalFloor <= 0) return null;
        int cur = 0;
        for (int a = 0; a < s.MapPointHistory.Count; a++)
        {
            var actList = s.MapPointHistory[a];
            if (actList == null) continue;
            for (int i = 0; i < actList.Count; i++)
            {
                cur++;
                if (cur == totalFloor) return actList[i];
            }
        }
        return null;
    }

    static string DescribeFloorRoom(MapPointHistoryEntry? entry, MapPointType fallbackType)
    {
        if (entry?.Rooms is { Count: > 0 })
        {
            var parts = new List<string>();
            foreach (var rm in entry.Rooms)
            {
                string nm = "";
                if (rm.ModelId != null)
                {
                    nm = ResolveModelName(rm.ModelId);
                }
                if (string.IsNullOrEmpty(nm))
                    nm = FormatRoomType(rm.RoomType);
                if (rm.TurnsTaken > 0)
                    nm += E2Ev3Loc.T($" ({rm.TurnsTaken}回合)", $" ({rm.TurnsTaken}T)");
                parts.Add(nm);
            }
            if (parts.Count > 0) return string.Join(" / ", parts);
        }
        return FormatMapPointType(entry?.MapPointType ?? fallbackType);
    }

    static string FormatRoomType(RoomType rt) => rt switch
    {
        RoomType.Boss => E2Ev3Loc.T("首领", "Boss"),
        RoomType.Elite => E2Ev3Loc.T("精英", "Elite"),
        RoomType.Monster => E2Ev3Loc.T("战斗", "Combat"),
        RoomType.Shop => E2Ev3Loc.T("商店", "Shop"),
        RoomType.RestSite => E2Ev3Loc.T("篝火", "Rest"),
        RoomType.Treasure => E2Ev3Loc.T("宝箱", "Treasure"),
        RoomType.Event => E2Ev3Loc.T("事件", "Event"),
        _ => E2Ev3Loc.T("房间", "Room"),
    };

    static string FormatMapPointType(MapPointType t) => t switch
    {
        MapPointType.Boss => E2Ev3Loc.T("首领", "Boss"),
        MapPointType.Elite => E2Ev3Loc.T("精英", "Elite"),
        MapPointType.Monster => E2Ev3Loc.T("战斗", "Combat"),
        MapPointType.Shop => E2Ev3Loc.T("商店", "Shop"),
        MapPointType.RestSite => E2Ev3Loc.T("篝火", "Rest"),
        MapPointType.Treasure => E2Ev3Loc.T("宝箱", "Treasure"),
        MapPointType.Ancient => E2Ev3Loc.T("先古", "Ancient"),
        MapPointType.Unknown => E2Ev3Loc.T("事件", "Event"),
        _ => E2Ev3Loc.T("房间", "Room"),
    };

    static string FormatRestChoice(string key) => (key ?? "").ToUpperInvariant() switch
    {
        "HEAL" => E2Ev3Loc.T("休息", "Heal"),
        "SMITH" => E2Ev3Loc.T("锻造", "Smith"),
        "DIG" => E2Ev3Loc.T("挖掘", "Dig"),
        "LIFT" => E2Ev3Loc.T("举重", "Lift"),
        "KINDLE" => E2Ev3Loc.T("点燃", "Kindle"),
        "MEND" => E2Ev3Loc.T("修补", "Mend"),
        "HATCH" => E2Ev3Loc.T("孵化", "Hatch"),
        "COOK" => E2Ev3Loc.T("烹饪", "Cook"),
        "CLONE" => E2Ev3Loc.T("复制", "Clone"),
        _ => key ?? "",
    };

    static string FormatSerializableCard(SerializableCard? sc)
    {
        if (sc == null) return "";
        string nm = ResolveModelName(sc.Id);
        if (sc.CurrentUpgradeLevel > 0 && !nm.Contains('+'))
            nm += sc.CurrentUpgradeLevel == 1 ? "+" : $"+{sc.CurrentUpgradeLevel}";
        if (sc.Enchantment?.Id != null)
        {
            string en = ResolveModelName(sc.Enchantment.Id);
            if (!string.IsNullOrEmpty(en)) nm += $"[{en}]";
        }
        return nm;
    }

    static string ResolveModelName(ModelId? id)
    {
        if (id == null) return "";
        try
        {
            if (ModelDb.GetByIdOrNull<CardModel>(id) is { } cm)
            {
                string n = E2Ev3Loc.Clean(cm.Title);
                if (!string.IsNullOrEmpty(n)) return n;
            }
            if (ModelDb.GetByIdOrNull<RelicModel>(id) is { } rm)
            {
                string n = E2Ev3Loc.RelicName(rm);
                if (!string.IsNullOrEmpty(n)) return n;
            }
            if (ModelDb.GetByIdOrNull<PotionModel>(id) is { } pm)
            {
                string n = E2Ev3Loc.PotionName(pm);
                if (!string.IsNullOrEmpty(n)) return n;
            }
            if (ModelDb.GetByIdOrNull<EncounterModel>(id) is { } enc)
            {
                string n = E2Ev3Loc.FormatLoc(enc.Title);
                if (!string.IsNullOrEmpty(n)) return n;
            }
            if (ModelDb.GetByIdOrNull<EventModel>(id) is { } ev)
            {
                string n = E2Ev3Loc.EventName(ev);
                if (!string.IsNullOrEmpty(n)) return n;
            }
            if (ModelDb.GetByIdOrNull<EnchantmentModel>(id) is { } en)
            {
                string n = E2Ev3Loc.EnchantName(en);
                if (!string.IsNullOrEmpty(n)) return n;
            }
            if (ModelDb.GetByIdOrNull<MonsterModel>(id) is { } mm)
            {
                string n = E2Ev3Loc.FormatLoc(mm.Title);
                if (!string.IsNullOrEmpty(n)) return n;
            }
        }
        catch { }
        return id.Entry ?? "";
    }
}
