using System.IO;
using System.Text;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using GoldWolf;
using GoldWolf.Services;

Console.OutputEncoding = new UTF8Encoding(false);

int passed = 0;
int failed = 0;

void Check(string name, bool condition, string detail)
{
    if (condition)
    {
        passed++;
        Console.WriteLine($"[PASS] {name} - {detail}");
    }
    else
    {
        failed++;
        Console.Error.WriteLine($"[FAIL] {name} - {detail}");
    }
}

static IEnumerable<T> FindVisualChildren<T>(DependencyObject root) where T : DependencyObject
{
    if (root is null) yield break;
    int count = VisualTreeHelper.GetChildrenCount(root);
    if (count == 0 && root is Panel panel)
    {
        foreach (UIElement child in panel.Children)
        {
            if (child is T match) yield return match;
            foreach (var sub in FindVisualChildren<T>(child)) yield return sub;
        }
        yield break;
    }
    if (count == 0 && root is Decorator dec && dec.Child is not null)
    {
        if (dec.Child is T match) yield return match;
        foreach (var sub in FindVisualChildren<T>(dec.Child)) yield return sub;
        yield break;
    }
    if (count == 0 && root is ContentControl cc && cc.Content is DependencyObject contentObj)
    {
        if (contentObj is T match) yield return match;
        foreach (var sub in FindVisualChildren<T>(contentObj)) yield return sub;
        yield break;
    }
    for (int i = 0; i < count; i++)
    {
        var child = VisualTreeHelper.GetChild(root, i);
        if (child is T match) yield return match;
        foreach (var sub in FindVisualChildren<T>(child)) yield return sub;
    }
}

static Button? FindButtonByAutoId(DependencyObject root, string autoId) =>
    FindVisualChildren<Button>(root)
        .FirstOrDefault(b => AutomationProperties.GetAutomationId(b) == autoId);

string tempRoot = Path.Combine(Path.GetTempPath(), "goldwolf-controls-test-" + Guid.NewGuid().ToString("N")[..8]);
Directory.CreateDirectory(tempRoot);
string bindingsFile = Path.Combine(tempRoot, "bindings.ini");

int exitCode = 1;
var staThread = new Thread(() =>
{
    try
    {
        Environment.SetEnvironmentVariable("GOLDWOLF_NO_GPU_PROBE", "1");
        Environment.SetEnvironmentVariable("GOLDWOLF_HW_OVERRIDE", "gpu=Radeon RX 580;vram=8;vulkan=1.3;driver=31.0;ram=32;commit=48;hdd=0;free_gb=26");
        Environment.SetEnvironmentVariable("GOLDWOLF_BINDINGS_FILE", bindingsFile);
        Environment.SetEnvironmentVariable("GOLDWOLF_LANG", "en");

        // 1. Service unit tests: defaults, parsing, bad-line tolerance, tokens, duplicates, save/reload.
        var defs = ControlsBindingsService.CreateDefaults();
        Check("S1 Default catalog has all 20 actions",
            ControlsBindingsService.Actions.Count == 20 && defs.Bindings.Count == 20
            && defs.Bindings["MoveUp"].SequenceEqual(["W"])
            && defs.Bindings["RT"].SequenceEqual(["Mouse1"])
            && defs.Bindings["LT"].SequenceEqual(["Mouse2"])
            && defs.Bindings["RS"].SequenceEqual(["Mouse3"])
            && defs.Bindings["A"].SequenceEqual(["Shift", "Enter"]),
            $"actions={ControlsBindingsService.Actions.Count}");

        string badIni = "Sensitivity = 0.2\nMoveUp = I\nRT = BadKeyToken\nNoEqualsHere\nRS =\nA = Shift, Mouse4\n";
        var parsedBad = ControlsBindingsService.Parse(badIni);
        Check("S2 Bad lines skipped while valid lines and empty action kept",
            parsedBad.SkippedLines.Count == 2
            && parsedBad.Sensitivity == "0.2"
            && parsedBad.Bindings["MoveUp"].SequenceEqual(["I"])
            && parsedBad.Bindings["RT"].SequenceEqual(["Mouse1"]) // fallback for skipped bad RT line
            && parsedBad.Bindings["RS"].Count == 0
            && parsedBad.Bindings["A"].SequenceEqual(["Shift", "Mouse4"]),
            $"skipped={parsedBad.SkippedLines.Count}, RS.Count={parsedBad.Bindings["RS"].Count}");

        Check("S3 Key/mouse/wheel token conversion matches engine parser",
            ControlsBindingsService.TokenFromKey(Key.W) == "W"
            && ControlsBindingsService.TokenFromKey(Key.LeftShift) == "Shift"
            && ControlsBindingsService.TokenFromKey(Key.Escape) == "Esc"
            && ControlsBindingsService.TokenFromKey(Key.F4) == "F4"
            && ControlsBindingsService.TokenFromMouseButton(MouseButton.Left) == "Mouse1"
            && ControlsBindingsService.TokenFromMouseButton(MouseButton.Right) == "Mouse2"
            && ControlsBindingsService.TokenFromMouseButton(MouseButton.Middle) == "Mouse3"
            && ControlsBindingsService.TokenFromMouseButton(MouseButton.XButton1) == "Mouse4"
            && ControlsBindingsService.TokenFromMouseButton(MouseButton.XButton2) == "Mouse5"
            && ControlsBindingsService.TokenFromMouseWheel(120) == "WheelUp"
            && ControlsBindingsService.TokenFromMouseWheel(-120) == "WheelDown",
            "keyboard + Mouse1..5 + WheelUp/WheelDown tokens verified");

        // 2. Headless WPF MainWindow Controls page tests (NO window shown on screen).
        var app = new Application { ShutdownMode = ShutdownMode.OnExplicitShutdown };
        app.Resources.MergedDictionaries.Add(new ResourceDictionary
        {
            Source = new Uri("pack://application:,,,/GoldWolf;component/Themes/GoldTheme.xaml", UriKind.Absolute)
        });
        Loc.Init("en");

        var win = new MainWindow(previewMode: "settings-controls", langOverride: "en", rootOverride: tempRoot);
        Loc.Attach(win);
        // Switch directly to Controls tab and load without showing the window.
        win.SettingsTabControls.IsChecked = true;
        win.SettingsGamePanel.Visibility = Visibility.Collapsed;
        win.SettingsControlsPanel.Visibility = Visibility.Visible;
        win.SettingsLauncherPanel.Visibility = Visibility.Collapsed;
        win.ResetControlsToDefaults();

        var labelsEn = FindVisualChildren<TextBlock>(win.ControlsListPanel).Select(t => t.Text).ToList();
        Check("UI1 Lists all 20 actions with real in-game meanings & restart notice",
            labelsEn.Contains("Sprint / Accept (A)")
            && labelsEn.Contains("Shoot (RT)")
            && labelsEn.Contains("Aim (LT)")
            && labelsEn.Contains("Look behind (RS)")
            && labelsEn.Contains("Move forward / Accelerate")
            && labelsEn.Contains("D-pad Up")
            && win.ControlsRestartNoticeText.Text.Contains("next start", StringComparison.OrdinalIgnoreCase)
            && win.ControlsDuplicateWarningBorder.Visibility == Visibility.Collapsed,
            $"rendered labels={labelsEn.Count}, notice='{win.ControlsRestartNoticeText.Text}'");

        // Click key chip for RS -> capture Mouse4 -> saved to bindings.ini.
        var rsKeyBtn = FindButtonByAutoId(win.ControlsListPanel, "ControlKey_RS_0");
        Check("UI2 RS key button exists before rebind", rsKeyBtn is not null, $"content='{rsKeyBtn?.Content}'");
        rsKeyBtn!.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        Check("UI3 Clicking key chip enters capture mode",
            win.IsCapturingControl && win.ControlsCaptureBanner.Visibility == Visibility.Visible,
            $"banner='{win.ControlsCaptureText.Text}'");

        bool appliedRs = win.ApplyCapturedToken(ControlsBindingsService.TokenFromMouseButton(MouseButton.XButton1)!);
        string saved1 = File.ReadAllText(bindingsFile, Encoding.UTF8);
        Check("UI4 Rebinding RS to Mouse4 saves immediately to bindings.ini",
            appliedRs && !win.IsCapturingControl && saved1.Contains("RS = Mouse4\n", StringComparison.Ordinal),
            "RS = Mouse4 written to bindings.ini");

        // Click '+' on DpadUp -> capture WheelUp -> second key added & saved.
        var addDpadBtn = FindButtonByAutoId(win.ControlsListPanel, "ControlAdd_DpadUp");
        addDpadBtn!.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        win.ApplyCapturedToken(ControlsBindingsService.TokenFromMouseWheel(120)!);
        string saved2 = File.ReadAllText(bindingsFile, Encoding.UTF8);
        Check("UI5 Adding a second key (WheelUp on DpadUp) saves both keys",
            saved2.Contains("DpadUp = Up, WheelUp\n", StringComparison.Ordinal),
            "DpadUp = Up, WheelUp saved");

        // Bind Mouse4 ALSO to RT -> allowed, saved, and duplicate warning shown!
        var rtKeyBtn = FindButtonByAutoId(win.ControlsListPanel, "ControlKey_RT_0");
        rtKeyBtn!.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        win.ApplyCapturedToken("Mouse4");
        string saved3 = File.ReadAllText(bindingsFile, Encoding.UTF8);
        Check("UI6 Duplicate key on two actions (RT & RS = Mouse4) allowed + warning shown",
            saved3.Contains("RT = Mouse4\n", StringComparison.Ordinal)
            && saved3.Contains("RS = Mouse4\n", StringComparison.Ordinal)
            && win.ControlsDuplicateWarningBorder.Visibility == Visibility.Visible
            && win.ControlsDuplicateWarningText.Text.Contains("Mouse 4", StringComparison.Ordinal),
            $"warning='{win.ControlsDuplicateWarningText.Text}'");

        // Remove key on RS -> RS becomes empty (`RS =`), duplicate warning clears!
        var removeRsBtn = FindButtonByAutoId(win.ControlsListPanel, "ControlRemove_RS_0");
        removeRsBtn!.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        string saved4 = File.ReadAllText(bindingsFile, Encoding.UTF8);
        var labelsAfterRemove = FindVisualChildren<TextBlock>(win.ControlsListPanel).Select(t => t.Text).ToList();
        Check("UI7 Removing key unbinds RS cleanly and clears duplicate warning",
            saved4.Contains("RS =\n", StringComparison.Ordinal)
            && labelsAfterRemove.Contains("Not bound")
            && win.ControlsDuplicateWarningBorder.Visibility == Visibility.Collapsed,
            "RS = saved, Not bound shown, warning cleared");

        // Reset to defaults restores all defaults and saves.
        win.ControlsResetButton.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        string saved5 = File.ReadAllText(bindingsFile, Encoding.UTF8);
        Check("UI8 Reset to defaults restores default bindings.ini",
            saved5.Contains("MoveUp = W\n", StringComparison.Ordinal)
            && saved5.Contains("RT = Mouse1\n", StringComparison.Ordinal)
            && saved5.Contains("LT = Mouse2\n", StringComparison.Ordinal)
            && saved5.Contains("RS = Mouse3\n", StringComparison.Ordinal)
            && saved5.Contains("DpadUp = Up\n", StringComparison.Ordinal)
            && win.ControlsDuplicateWarningBorder.Visibility == Visibility.Collapsed,
            "All defaults restored");

        // Turkish localization test: every label, button, notice, key name, and duplicate warning translates cleanly!
        Loc.Set("tr");
        win.BeginControlCapture("RT", 0);
        win.ApplyCapturedToken("Mouse3"); // collides with RS = Mouse3
        var labelsTr = FindVisualChildren<TextBlock>(win.ControlsListPanel).Select(t => t.Text).ToList();
        var btnsTr = FindVisualChildren<Button>(win.ControlsListPanel).Select(b => b.Content?.ToString() ?? "").ToList();
        Check("UI9 Turkish localization translates tab, notice, reset, actions, key names, and warning",
            win.SettingsTabControls.Content?.ToString() == "Kontroller"
            && win.ControlsRestartNoticeText.Text == "Değişiklikler bir sonraki açılışta geçerli olur."
            && win.ControlsResetButton.Content?.ToString() == "Varsayılanlara sıfırla"
            && labelsTr.Contains("Koş / Onayla (A)")
            && labelsTr.Contains("Ateş et (RT)")
            && labelsTr.Contains("Arkaya bak (RS)")
            && labelsTr.Contains("D-pad Yukarı")
            && btnsTr.Contains("Orta tık")
            && win.ControlsDuplicateWarningText.Text.Contains("Orta tık", StringComparison.Ordinal),
            $"tab='{win.SettingsTabControls.Content}', notice='{win.ControlsRestartNoticeText.Text}', warn='{win.ControlsDuplicateWarningText.Text}'");

        Check("Shader preparation: the four stages of the engine are numbered in its order",
            new[] { "translate", "used", "compute", "graphics" }.Select(PrepareSteps.NumberOf).SequenceEqual(new int?[] { 1, 2, 3, 4 })
            && PrepareSteps.Count == 4 && PrepareSteps.NumberOf("rest") is null && PrepareSteps.NumberOf("") is null,
            $"graphics={PrepareSteps.NumberOf("graphics")} of {PrepareSteps.Count}");

        app.Shutdown();
        exitCode = failed == 0 ? 0 : 1;
    }
    catch (Exception ex)
    {
        failed++;
        Console.Error.WriteLine($"[FAIL] UNHANDLED - {ex}");
        exitCode = 1;
    }
    finally
    {
        try { if (Directory.Exists(tempRoot)) Directory.Delete(tempRoot, true); } catch { }
    }
});

staThread.SetApartmentState(ApartmentState.STA);
staThread.Start();
staThread.Join();

Console.WriteLine();
Console.WriteLine($"CONTROLS HEADLESS TESTS SUMMARY: {passed} passed, {failed} failed");
return exitCode;
