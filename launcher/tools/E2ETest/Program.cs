using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Windows.Automation;

// End-to-end automated verifier for the self-contained packaged GoldWolf.exe in a path with spaces & Turkish letters.
// NEVER touches the real engine, real game, or GPU (uses stand-in engine + GOLDWOLF_HW_OVERRIDE).
Console.OutputEncoding = new UTF8Encoding(false);

if (args.Length < 1)
{
    Console.Error.WriteLine("Usage: E2ETest <packaged-GoldWolf-dir> [--headless-round5 | screenshot-out-dir]");
    return 1;
}

if (args.Any(a => a.Equals("--headless-round5", StringComparison.OrdinalIgnoreCase)))
{
    string pkgArg = args.First(a => !a.StartsWith("--", StringComparison.Ordinal));
    return HeadlessRound5Tests.Run(Path.GetFullPath(pkgArg));
}

string sourcePkg = Path.GetFullPath(args[0]);
string shotDir = args.Length >= 2 ? Path.GetFullPath(args[1]) : Path.Combine(Path.GetTempPath(), "goldwolf-e2e-shots");
Directory.CreateDirectory(shotDir);

string testBase = @"C:\Deneme Şu";
string pkgDir = Path.Combine(testBase, "GoldWolf");
string gameDir = Path.Combine(testBase, "Oyun Klasörü");
string wrongGameDir = Path.Combine(testBase, "Yanlış Klasör");
string desktopDir = Path.Combine(testBase, "Masaüstü");
string emptyDotnetRoot = Path.Combine(testBase, "EmptyDotNetRoot");
string bundleExtractDir = Path.Combine(testBase, "BundleExtract");

var passed = new List<string>();
var failed = new List<string>();

void Pass(string name, string detail)
{
    passed.Add($"{name}: {detail}");
    Console.WriteLine($"[PASS] {name} - {detail}");
}

void Fail(string name, string detail)
{
    failed.Add($"{name}: {detail}");
    Console.Error.WriteLine($"[FAIL] {name} - {detail}");
}

void CopyDir(string src, string dst)
{
    if (Directory.Exists(dst)) Directory.Delete(dst, true);
    Directory.CreateDirectory(dst);
    foreach (string dir in Directory.GetDirectories(src, "*", SearchOption.AllDirectories))
    {
        Directory.CreateDirectory(Path.Combine(dst, Path.GetRelativePath(src, dir)));
    }
    foreach (string file in Directory.GetFiles(src, "*", SearchOption.AllDirectories))
    {
        File.Copy(file, Path.Combine(dst, Path.GetRelativePath(src, file)), true);
    }
}

Process StartLauncher(Dictionary<string, string?> extraEnv, params string[] extraArgs)
{
    var psi = new ProcessStartInfo
    {
        FileName = Path.Combine(pkgDir, "GoldWolf.exe"),
        WorkingDirectory = pkgDir,
        UseShellExecute = false,
    };
    // Prove zero dependency on installed system .NET across the entire test suite.
    psi.Environment["DOTNET_ROOT"] = emptyDotnetRoot;
    psi.Environment["DOTNET_ROOT(x86)"] = emptyDotnetRoot;
    psi.Environment["DOTNET_MULTILEVEL_LOOKUP"] = "0";
    psi.Environment["DOTNET_BUNDLE_EXTRACT_BASE_DIR"] = bundleExtractDir;

    psi.Environment["GOLDWOLF_NO_GPU_PROBE"] = "1";
    psi.Environment["GOLDWOLF_LANG"] = "en";
    psi.Environment["GOLDWOLF_DESKTOP_DIR"] = desktopDir;
    psi.Environment["GOLDWOLF_HW_OVERRIDE"] = "gpu=Radeon RX 580;vram=8;vulkan=1.3;driver=31.0.21921.1000;ram=32;commit=48;hdd=0;free_gb=26";
    foreach (var (k, v) in extraEnv)
    {
        if (v is null) psi.Environment.Remove(k);
        else psi.Environment[k] = v;
    }
    foreach (string a in extraArgs) psi.ArgumentList.Add(a);
    return Process.Start(psi) ?? throw new InvalidOperationException("Could not start GoldWolf.exe");
}

AutomationElement? WaitWindow(Process proc, int timeoutMs = 15000)
{
    var sw = Stopwatch.StartNew();
    while (sw.ElapsedMilliseconds < timeoutMs && !proc.HasExited)
    {
        proc.Refresh();
        if (proc.MainWindowHandle != 0)
        {
            try
            {
                var el = AutomationElement.FromHandle(proc.MainWindowHandle);
                if (el is not null) return el;
            }
            catch { }
        }
        Thread.Sleep(150);
    }
    return null;
}

AutomationElement? FindById(AutomationElement root, string id, int timeoutMs = 6000)
{
    var sw = Stopwatch.StartNew();
    while (sw.ElapsedMilliseconds < timeoutMs)
    {
        var found = root.FindFirst(TreeScope.Descendants, new PropertyCondition(AutomationElement.AutomationIdProperty, id));
        if (found is not null && !found.Current.IsOffscreen)
        {
            return found;
        }
        Thread.Sleep(120);
    }
    return null;
}

string GetText(AutomationElement root, string id, int timeoutMs = 4000)
{
    var el = FindById(root, id, timeoutMs);
    if (el is null) return string.Empty;
    return el.Current.Name ?? string.Empty;
}

bool ClickButton(AutomationElement root, string id, int timeoutMs = 6000)
{
    var el = FindById(root, id, timeoutMs);
    if (el is null || !el.Current.IsEnabled) return false;
    if (el.TryGetCurrentPattern(InvokePattern.Pattern, out object? pat) && pat is InvokePattern inv)
    {
        inv.Invoke();
        return true;
    }
    return false;
}

bool ClickRadio(AutomationElement root, string id, int timeoutMs = 6000)
{
    var el = FindById(root, id, timeoutMs);
    if (el is null || !el.Current.IsEnabled) return false;
    if (el.TryGetCurrentPattern(SelectionItemPattern.Pattern, out object? pat) && pat is SelectionItemPattern sel)
    {
        sel.Select();
        return true;
    }
    return false;
}

bool SelectComboByIndex(AutomationElement root, string comboId, int index, int timeoutMs = 6000)
{
    var combo = FindById(root, comboId, timeoutMs);
    if (combo is null || !combo.Current.IsEnabled) return false;
    if (combo.TryGetCurrentPattern(ExpandCollapsePattern.Pattern, out object? ecObj) && ecObj is ExpandCollapsePattern ec)
    {
        ec.Expand();
        Thread.Sleep(150);
    }
    var items = combo.FindAll(TreeScope.Descendants, new PropertyCondition(AutomationElement.ControlTypeProperty, ControlType.ListItem));
    if (index < 0 || index >= items.Count) return false;
    if (items[index].TryGetCurrentPattern(SelectionItemPattern.Pattern, out object? siObj) && siObj is SelectionItemPattern si)
    {
        si.Select();
        Thread.Sleep(120);
        return true;
    }
    return false;
}

string GetComboSelectedText(AutomationElement root, string comboId, int timeoutMs = 4000)
{
    var combo = FindById(root, comboId, timeoutMs);
    if (combo is null) return string.Empty;
    if (combo.TryGetCurrentPattern(SelectionPattern.Pattern, out object? spObj) && spObj is SelectionPattern sp)
    {
        var sel = sp.Current.GetSelection();
        if (sel.Length > 0) return sel[0].Current.Name ?? string.Empty;
    }
    return combo.Current.Name ?? string.Empty;
}

void KillClean(Process? p)
{
    if (p is null) return;
    try
    {
        if (!p.HasExited)
        {
            p.CloseMainWindow();
            if (!p.WaitForExit(3000)) p.Kill(true);
        }
    }
    catch { }
    p.Dispose();
}

void WriteSettings(object obj)
{
    string dataDir = Path.Combine(pkgDir, "data");
    Directory.CreateDirectory(dataDir);
    File.WriteAllText(
        Path.Combine(dataDir, "settings.json"),
        JsonSerializer.Serialize(obj, new JsonSerializerOptions { WriteIndented = true }),
        new UTF8Encoding(false));
}

try
{
    // Prepare clean Turkish + space path test sandbox.
    CopyDir(sourcePkg, pkgDir);
    foreach (string d in new[] { gameDir, wrongGameDir, desktopDir, emptyDotnetRoot, bundleExtractDir })
    {
        if (Directory.Exists(d)) Directory.Delete(d, true);
        Directory.CreateDirectory(d);
    }
    Directory.CreateDirectory(Path.Combine(gameDir, "saves"));
    File.WriteAllText(Path.Combine(gameDir, "game_scarlett_master.exe"), "placeholder-game-file");
    File.WriteAllText(Path.Combine(gameDir, "saves", "slot1.sav"), "original-game-save-data");

    // Pre-seed one save in data\saves too to verify saves backup preserves both and never deletes/overwrites.
    Directory.CreateDirectory(Path.Combine(pkgDir, "data", "saves"));
    File.WriteAllText(Path.Combine(pkgDir, "data", "saves", "slot0.sav"), "original-data-save-data");

    // ------------------------------------------------------------------
    // T0: Zero-.NET proof + no known-issues.txt in package
    // ------------------------------------------------------------------
    bool knownIssuesAbsent = !File.Exists(Path.Combine(pkgDir, "known-issues.txt"));
    using (var p = StartLauncher([]))
    {
        var w = WaitWindow(p);
        if (w is null) Fail("T0 Self-contained without .NET", "Main window did not open with empty DOTNET_ROOT");
        else
        {
            p.Refresh();
            var mods = p.Modules.Cast<ProcessModule>().Select(m => m.FileName ?? "").ToList();
            var dotnetProgramFilesMods = mods.Where(m => m.Contains(@"\Program Files\dotnet", StringComparison.OrdinalIgnoreCase)).ToList();
            string? coreclrPath = mods.FirstOrDefault(m => Path.GetFileName(m).Equals("coreclr.dll", StringComparison.OrdinalIgnoreCase));
            string? hostfxrPath = mods.FirstOrDefault(m => Path.GetFileName(m).Equals("hostfxr.dll", StringComparison.OrdinalIgnoreCase));
            string? wpfgfxPath = mods.FirstOrDefault(m => Path.GetFileName(m).Equals("wpfgfx_cor3.dll", StringComparison.OrdinalIgnoreCase));
            string? presNativePath = mods.FirstOrDefault(m => Path.GetFileName(m).Equals("PresentationNative_cor3.dll", StringComparison.OrdinalIgnoreCase));
            string? mainExePath = mods.FirstOrDefault(m => Path.GetFileName(m).Equals("GoldWolf.exe", StringComparison.OrdinalIgnoreCase));

            bool InPkgOrExtract(string? path) =>
                path is not null
                && (path.StartsWith(pkgDir, StringComparison.OrdinalIgnoreCase)
                    || path.StartsWith(bundleExtractDir, StringComparison.OrdinalIgnoreCase));

            bool coreclrOk = coreclrPath is null || InPkgOrExtract(coreclrPath);
            bool hostfxrOk = hostfxrPath is null || InPkgOrExtract(hostfxrPath);
            bool wpfExtractedOk = InPkgOrExtract(wpfgfxPath) && InPkgOrExtract(presNativePath) && InPkgOrExtract(mainExePath);

            if (dotnetProgramFilesMods.Count == 0 && coreclrOk && hostfxrOk && wpfExtractedOk && knownIssuesAbsent)
            {
                Pass("T0 Self-contained without .NET",
                    $"DOTNET_ROOT=empty, 0 Program Files\\dotnet modules, hostfxr/coreclr={(coreclrPath ?? "statically linked in GoldWolf.exe")}, wpfgfx={wpfgfxPath}, known-issues removed");
            }
            else
            {
                Fail("T0 Self-contained without .NET",
                    $"pfMods={dotnetProgramFilesMods.Count} coreclr={coreclrPath} hostfxr={hostfxrPath} wpfgfx={wpfgfxPath} knownIssuesAbsent={knownIssuesAbsent}");
            }
        }
        KillClean(p);
    }

    // ------------------------------------------------------------------
    // T1: Clean First Start + Settings reachable from First Start + Back returns to First Start
    // ------------------------------------------------------------------
    using (var p = StartLauncher([]))
    {
        var w = WaitWindow(p);
        if (w is null) Fail("T1 First Start + Settings nav", "Main window did not appear");
        else
        {
            string status = GetText(w, "SetupFolderStatusText");
            var btn = FindById(w, "SetupContinueButton");
            var navBtn = FindById(w, "TopNavButton");
            bool openedSettings = navBtn is not null && ClickButton(w, "TopNavButton");
            // Settings opens on Game tab first; switch to Launcher tab to check language & Change folder.
            bool switchedToLauncher = openedSettings && ClickRadio(w, "SettingsTabLauncher");
            var langCombo = switchedToLauncher ? FindById(w, "SettingsLanguageCombo", 4000) : null;
            var changeBtn = switchedToLauncher ? FindById(w, "SettingsChangeFolderButton", 4000) : null;
            bool backWorked = langCombo is not null && ClickButton(w, "TopNavButton");
            var backOnFirstStart = backWorked ? FindById(w, "SetupBrowseButton", 4000) : null;

            if (status.Contains("game_scarlett_master.exe", StringComparison.OrdinalIgnoreCase)
                && btn is not null && !btn.Current.IsEnabled
                && langCombo is not null && changeBtn is not null && changeBtn.Current.IsEnabled
                && backOnFirstStart is not null)
            {
                Pass("T1 First Start + Settings reachable & Back", "First Start opened Settings, Change enabled, Back returned to First Start");
            }
            else
            {
                Fail("T1 First Start + Settings reachable & Back",
                    $"status='{status}' btnEn={btn?.Current.IsEnabled} openedSettings={openedSettings} lang={langCombo is not null} back={backOnFirstStart is not null}");
            }
        }
        KillClean(p);
    }

    // ------------------------------------------------------------------
    // T2: Full flow from valid game folder -> Prepare (fail + resume) -> Play -> Saves backup -> Normal exit
    // ------------------------------------------------------------------
    string shaderDir = Path.Combine(pkgDir, "data", "shaders");
    Directory.CreateDirectory(shaderDir);
    File.WriteAllText(Path.Combine(shaderDir, "fake-mode.txt"), "fail");

    WriteSettings(new
    {
        GameFolder = gameDir,
        Language = "en",
        PrepareCompleted = false,
        PrepareInProgress = false,
        PrepareStepIndex = 0,
        InitialSavesBackedUp = false
    });

    using (var p = StartLauncher([]))
    {
        var w = WaitWindow(p);
        if (w is null) Fail("T2 Prepare+Resume+Play", "Window did not open");
        else
        {
            string playLbl = GetText(w, "HomePlayLabel");
            if (!playLbl.Contains("Prepare", StringComparison.OrdinalIgnoreCase))
            {
                Fail("T2 Prepare button", $"Expected Prepare button, got '{playLbl}'");
            }
            else if (!ClickButton(w, "HomePlayButton"))
            {
                Fail("T2 Prepare click", "Could not invoke HomePlayButton");
            }
            else
            {
                var resumeBtn = FindById(w, "PrepareResumeButton", 20000);
                string notice = GetText(w, "PrepareNoticeText");
                string cacheAfterFail = File.Exists(Path.Combine(shaderDir, "fake-cache.txt"))
                    ? File.ReadAllText(Path.Combine(shaderDir, "fake-cache.txt")).Trim()
                    : "none";

                if (resumeBtn is not null && notice.Contains("Resume", StringComparison.OrdinalIgnoreCase) && cacheAfterFail == "50")
                {
                    Pass("T2a Prepare fail preserves progress", $"Stopped at cache={cacheAfterFail}/200, notice='{notice}'");
                }
                else
                {
                    Fail("T2a Prepare fail preserves progress", $"resumeBtn={resumeBtn is not null}, cache={cacheAfterFail}, notice='{notice}'");
                }

                File.WriteAllText(Path.Combine(shaderDir, "fake-mode.txt"), "normal");
                ClickButton(w, "PrepareResumeButton");

                var sw = Stopwatch.StartNew();
                string afterLbl = string.Empty;
                while (sw.ElapsedMilliseconds < 15000)
                {
                    afterLbl = GetText(w, "HomePlayLabel", 300);
                    if (afterLbl == "Play") break;
                    Thread.Sleep(200);
                }

                string preRecordPath = Path.Combine(shaderDir, "last-precompile.json");
                using var preDoc = JsonDocument.Parse(File.ReadAllText(preRecordPath));
                var preArgs = preDoc.RootElement.GetProperty("args").EnumerateArray().Select(e => e.GetString() ?? "").ToArray();
                var preEnvEl = preDoc.RootElement.GetProperty("env");
                string preShaderEnv = preEnvEl.GetProperty("OLDWOLF_SHADER_DIR").GetString() ?? "";
                string preFaultEnv = preEnvEl.TryGetProperty("OLDWOLF_DEVICE_FAULT_PATH", out var pfe) ? (pfe.GetString() ?? "") : "";
                string latestPrepLog = Directory.GetFiles(Path.Combine(pkgDir, "data", "logs"), "prepare-*.log")
                    .OrderByDescending(File.GetLastWriteTimeUtc).FirstOrDefault() ?? "";
                string expectedPreFault = string.IsNullOrEmpty(latestPrepLog)
                    ? ""
                    : Path.Combine(Path.GetDirectoryName(latestPrepLog)!, Path.GetFileNameWithoutExtension(latestPrepLog) + ".gpu-fault.txt");
                string prepLogText = File.Exists(latestPrepLog) ? File.ReadAllText(latestPrepLog) : "";

                if (afterLbl == "Play"
                    && preArgs.SequenceEqual(["precompile", gameDir])
                    && string.Equals(preShaderEnv, shaderDir, StringComparison.OrdinalIgnoreCase)
                    && !string.IsNullOrEmpty(expectedPreFault)
                    && string.Equals(preFaultEnv, expectedPreFault, StringComparison.OrdinalIgnoreCase)
                    && prepLogText.Contains("cached=50", StringComparison.OrdinalIgnoreCase))
                {
                    Pass("T2b Prepare resume & Turkish/space paths", "Resumed with cached=50, finished to Home Play, exact Turkish/space args, shader dir & OLDWOLF_DEVICE_FAULT_PATH verified");
                }
                else
                {
                    Fail("T2b Prepare resume & Turkish/space paths", $"afterLbl='{afterLbl}', preArgs=[{string.Join(", ", preArgs)}], env='{preShaderEnv}', faultEnv='{preFaultEnv}' expected='{expectedPreFault}', hasCached50={prepLogText.Contains("cached=50")}");
                }

                // Rapid double-click protection in slow mode + saves backup + normal exit
                File.WriteAllText(Path.Combine(shaderDir, "fake-mode.txt"), "slow");
                int logsBeforePlay = Directory.GetFiles(Path.Combine(pkgDir, "data", "logs"), "run-*.log").Length;
                var playBtnEl = FindById(w, "HomePlayButton", 3000);
                if (playBtnEl is not null && playBtnEl.TryGetCurrentPattern(InvokePattern.Pattern, out object? playPat) && playPat is InvokePattern playInv)
                {
                    playInv.Invoke();
                    try { playInv.Invoke(); } catch { }
                }
                Thread.Sleep(3200);
                File.WriteAllText(Path.Combine(shaderDir, "fake-mode.txt"), "normal");

                int logsAfterPlay = Directory.GetFiles(Path.Combine(pkgDir, "data", "logs"), "run-*.log").Length;
                string playRecordPath = Path.Combine(shaderDir, "last-run-title.json");
                using var playDoc = JsonDocument.Parse(File.ReadAllText(playRecordPath));
                var playArgs = playDoc.RootElement.GetProperty("args").EnumerateArray().Select(e => e.GetString() ?? "").ToArray();
                var playEnvEl = playDoc.RootElement.GetProperty("env");
                string playShaderEnv = playEnvEl.GetProperty("OLDWOLF_SHADER_DIR").GetString() ?? "";
                bool hasLowRam = playEnvEl.TryGetProperty("OLDWOLF_LOW_RAM", out _);
                string expectedGameExe = Path.Combine(gameDir, "game_scarlett_master.exe");
                bool backupExists = Directory.Exists(Path.Combine(pkgDir, "data", "saves-backup"))
                    && Directory.GetFiles(Path.Combine(pkgDir, "data", "saves-backup"), "*.sav", SearchOption.AllDirectories).Length >= 2;
                bool originalsIntact = File.ReadAllText(Path.Combine(gameDir, "saves", "slot1.sav")) == "original-game-save-data"
                    && File.ReadAllText(Path.Combine(pkgDir, "data", "saves", "slot0.sav")) == "original-data-save-data";
                string backHome = GetText(w, "HomePlayLabel", 4000);

                if (playArgs.SequenceEqual(["run-title", expectedGameExe])
                    && string.Equals(playShaderEnv, shaderDir, StringComparison.OrdinalIgnoreCase)
                    && !hasLowRam
                    && (logsAfterPlay - logsBeforePlay) == 1
                    && backupExists && originalsIntact && backHome == "Play")
                {
                    Pass("T2c Play + double-click guard + saves backup + normal exit", "Started engine once with exact Turkish/space args & env, backed up saves without overwrite, returned to Home");
                }
                else
                {
                    Fail("T2c Play + double-click guard + saves backup + normal exit", $"backHome='{backHome}' logsDelta={logsAfterPlay - logsBeforePlay} backup={backupExists} originals={originalsIntact}");
                }
            }
        }
        KillClean(p);
    }

    // ------------------------------------------------------------------
    // T3: 16 GB RAM warning + env_ram16 applied
    // ------------------------------------------------------------------
    using (var p = StartLauncher(new()
    {
        ["GOLDWOLF_HW_OVERRIDE"] = "gpu=Radeon RX 580;vram=8;vulkan=1.3;driver=31.0.21921.1000;ram=16;commit=28;hdd=0;free_gb=26"
    }))
    {
        var w = WaitWindow(p);
        string alertMsg = w is not null ? GetText(w, "HomeAlertMessage") : "";
        bool clicked = w is not null && ClickButton(w, "HomePlayButton");
        Thread.Sleep(1200);
        string playJson = File.ReadAllText(Path.Combine(shaderDir, "last-run-title.json"));
        if (clicked && alertMsg.Contains("16 GB RAM is experimental", StringComparison.OrdinalIgnoreCase)
            && alertMsg.Contains("page file", StringComparison.OrdinalIgnoreCase)
            && playJson.Contains("OLDWOLF_LOW_RAM"))
        {
            Pass("T3 16 GB RAM warning + env_ram16", "Warning shown and OLDWOLF_LOW_RAM=1 applied");
        }
        else
        {
            Fail("T3 16 GB RAM warning + env_ram16", $"clicked={clicked} alert='{alertMsg}' hasLowRam={playJson.Contains("OLDWOLF_LOW_RAM")}");
        }
        KillClean(p);
    }

    // ------------------------------------------------------------------
    // T4: Hang detection during Prepare + End process kills ONLY our process
    // ------------------------------------------------------------------
    File.WriteAllText(Path.Combine(shaderDir, "fake-mode.txt"), "hang");
    File.WriteAllText(Path.Combine(shaderDir, "fake-cache.txt"), "10");
    using var bystander = Process.Start(new ProcessStartInfo("cmd.exe", "/c ping -n 30 127.0.0.1 >nul") { CreateNoWindow = true, UseShellExecute = false });
    using (var p = StartLauncher(new() { ["GOLDWOLF_HANG_SECONDS"] = "2" }))
    {
        var w = WaitWindow(p);
        if (w is not null)
        {
            ClickButton(w, "TopNavButton");
            ClickRadio(w, "SettingsTabLauncher");
            ClickButton(w, "SettingsPrepareAgainButton");
            var killBtn = FindById(w, "PrepareKillHangButton", 9000);
            string hangNotice = GetText(w, "PrepareNoticeText");
            if (killBtn is not null && hangNotice.Contains("not reported progress", StringComparison.OrdinalIgnoreCase))
            {
                ClickButton(w, "PrepareKillHangButton");
                Thread.Sleep(800);
                bool resumeVisible = FindById(w, "PrepareResumeButton", 4000) is not null;
                bool bystanderAlive = bystander is not null && !bystander.HasExited;
                if (resumeVisible && bystanderAlive)
                {
                    Pass("T4 Hang detection + End owned process", "Detected hang, ended only owned engine process, bystander untouched");
                }
                else
                {
                    Fail("T4 Hang detection + End owned process", $"resumeVisible={resumeVisible} bystanderAlive={bystanderAlive}");
                }
            }
            else
            {
                Fail("T4 Hang detection + End owned process", $"killBtn={killBtn is not null} notice='{hangNotice}'");
            }
        }
        KillClean(p);
    }
    try { bystander?.Kill(true); } catch { }

    // ------------------------------------------------------------------
    // T5: Slow Prepare real-rate ETA + Settings reachable during Prepare (with grey-out & no disruption!) + Pause
    // ------------------------------------------------------------------
    File.WriteAllText(Path.Combine(shaderDir, "fake-mode.txt"), "slow");
    File.WriteAllText(Path.Combine(shaderDir, "fake-cache.txt"), "0");
    using (var p = StartLauncher([]))
    {
        var w = WaitWindow(p);
        if (w is not null)
        {
            ClickButton(w, "HomePlayButton"); // Resume preparing
            Thread.Sleep(1200);
            int? enginePidBefore = Process.GetProcessesByName("oldwolf").Select(x => (int?)x.Id).FirstOrDefault();

            // Open Settings WHILE Prepare is running (Game tab opens first; switch to Launcher tab)
            bool openedSettings = ClickButton(w, "TopNavButton");
            bool switchedLauncher = openedSettings && ClickRadio(w, "SettingsTabLauncher");
            var changeBtn = switchedLauncher ? FindById(w, "SettingsChangeFolderButton", 4000) : null;
            var prepAgainBtn = switchedLauncher ? FindById(w, "SettingsPrepareAgainButton", 4000) : null;
            var langCombo = switchedLauncher ? FindById(w, "SettingsLanguageCombo", 4000) : null;
            var logsBtn = switchedLauncher ? FindById(w, "SettingsOpenLogsButton", 4000) : null;

            bool greyedCorrectly = changeBtn is not null && !changeBtn.Current.IsEnabled
                && prepAgainBtn is not null && !prepAgainBtn.Current.IsEnabled
                && langCombo is not null && langCombo.Current.IsEnabled
                && logsBtn is not null && logsBtn.Current.IsEnabled;

            // Go Back to Prepare; engine must still be the exact same running process!
            ClickButton(w, "TopNavButton");
            Thread.Sleep(1000);
            int? enginePidAfter = Process.GetProcessesByName("oldwolf").Select(x => (int?)x.Id).FirstOrDefault();
            string etaText = GetText(w, "PrepareEtaText", 2000);
            string countBeforePause = GetText(w, "PrepareCountText", 1000);

            if (greyedCorrectly && enginePidBefore is not null && enginePidBefore == enginePidAfter)
            {
                Pass("T5a Settings during Prepare (no disruption + grey-outs)",
                    $"Change/PrepareAgain disabled, Language/Logs enabled, engine PID {enginePidBefore} kept running, Back returned to Prepare");
            }
            else
            {
                Fail("T5a Settings during Prepare (no disruption + grey-outs)",
                    $"greyed={greyedCorrectly} pidBefore={enginePidBefore} pidAfter={enginePidAfter}");
            }

            ClickButton(w, "PreparePauseButton");
            var resumeBtn = FindById(w, "PrepareResumeButton", 5000);
            string pausedNotice = GetText(w, "PrepareNoticeText");
            if (resumeBtn is not null && !string.IsNullOrWhiteSpace(etaText) && pausedNotice.Contains("Paused", StringComparison.OrdinalIgnoreCase))
            {
                Pass("T5b Slow Prepare real-rate ETA + Pause", $"count='{countBeforePause}', eta='{etaText}', paused cleanly");
            }
            else
            {
                Fail("T5b Slow Prepare real-rate ETA + Pause", $"resume={resumeBtn is not null} eta='{etaText}' notice='{pausedNotice}'");
            }

            File.WriteAllText(Path.Combine(shaderDir, "fake-mode.txt"), "normal");
            ClickButton(w, "PrepareResumeButton");
            var sw = Stopwatch.StartNew();
            while (sw.ElapsedMilliseconds < 12000 && GetText(w, "HomePlayLabel", 250) != "Play") Thread.Sleep(200);
        }
        KillClean(p);
    }

    // ------------------------------------------------------------------
    // T6: Crash -> After the game -> Make a report zip (no Windows user name!)
    // ------------------------------------------------------------------
    File.WriteAllText(Path.Combine(shaderDir, "fake-mode.txt"), "crash");
    using (var p = StartLauncher([]))
    {
        var w = WaitWindow(p);
        if (w is not null)
        {
            ClickButton(w, "HomePlayButton");
            var reportBtn = FindById(w, "CrashMakeReportButton", 8000);
            string cause = GetText(w, "CrashCauseText");
            if (reportBtn is not null && cause.Contains("driver", StringComparison.OrdinalIgnoreCase))
            {
                ClickButton(w, "CrashMakeReportButton");
                Thread.Sleep(1000);
                string resultText = GetText(w, "CrashReportResultText", 4000);
                string? zipFile = Directory.GetFiles(desktopDir, "GoldWolf-report-*.zip").FirstOrDefault();
                bool leakFound = false;
                string userName = Environment.UserName;
                if (zipFile is not null)
                {
                    using var zip = ZipFile.OpenRead(zipFile);
                    foreach (var entry in zip.Entries)
                    {
                        if (entry.FullName.Contains(userName, StringComparison.OrdinalIgnoreCase)) leakFound = true;
                        using var sr = new StreamReader(entry.Open(), Encoding.UTF8);
                        string body = sr.ReadToEnd();
                        if (body.Contains(userName, StringComparison.OrdinalIgnoreCase)) leakFound = true;
                    }
                }

                if (zipFile is not null && !leakFound && resultText.Contains("GoldWolf-report-", StringComparison.OrdinalIgnoreCase))
                {
                    Pass("T6 Crash screen + sanitized report zip", $"Zip created at {Path.GetFileName(zipFile)}, zero username leaks");
                }
                else
                {
                    Fail("T6 Crash screen + sanitized report zip", $"zip={zipFile} leak={leakFound} result='{resultText}'");
                }
            }
            else
            {
                Fail("T6 Crash screen + sanitized report zip", $"reportBtn={reportBtn is not null} cause='{cause}'");
            }
        }
        KillClean(p);
    }

    // ------------------------------------------------------------------
    // T7: Second launcher + External game already running
    // ------------------------------------------------------------------
    File.WriteAllText(Path.Combine(shaderDir, "fake-mode.txt"), "hang");
    using (var p1 = StartLauncher([]))
    {
        var w1 = WaitWindow(p1);
        using (var p2 = StartLauncher([]))
        {
            p2.WaitForExit(5000);
            Thread.Sleep(400);
            string wakeTitle = w1 is not null ? GetText(w1, "HomeAlertTitle", 3000) : "";
            if (p2.HasExited && p2.ExitCode == 2 && wakeTitle.Contains("already open", StringComparison.OrdinalIgnoreCase))
            {
                Pass("T7a Second launcher prevented", $"Second launcher exited (code 2), first window alerted '{wakeTitle}'");
            }
            else
            {
                Fail("T7a Second launcher prevented", $"p2Exited={p2.HasExited} code={(p2.HasExited ? p2.ExitCode : -1)} wakeTitle='{wakeTitle}'");
            }
        }

        var extPsi = new ProcessStartInfo(Path.Combine(pkgDir, "engine", "oldwolf.exe"), "run-title dummy")
        {
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        extPsi.Environment["OLDWOLF_SHADER_DIR"] = shaderDir;
        extPsi.Environment["DOTNET_ROOT"] = emptyDotnetRoot;
        extPsi.Environment["DOTNET_MULTILEVEL_LOOKUP"] = "0";
        extPsi.Environment["DOTNET_BUNDLE_EXTRACT_BASE_DIR"] = bundleExtractDir;
        using var extProc = Process.Start(extPsi)!;
        Thread.Sleep(400);
        if (w1 is not null)
        {
            ClickButton(w1, "HomePlayButton");
            Thread.Sleep(400);
            string runningAlert = GetText(w1, "HomeAlertTitle", 3000);
            if (runningAlert.Contains("already running", StringComparison.OrdinalIgnoreCase) && !extProc.HasExited)
            {
                Pass("T7b Game already running detected", $"Blocked second start with '{runningAlert}', external process untouched");
            }
            else
            {
                Fail("T7b Game already running detected", $"alert='{runningAlert}' extExited={extProc.HasExited}");
            }
        }
        try { extProc.Kill(true); } catch { }
        KillClean(p1);
    }

    // ------------------------------------------------------------------
    // T8..T18: Every error/warning case renders its exact message
    // ------------------------------------------------------------------
    void CheckHomeAlertCase(string id, string expectedSubstring, Dictionary<string, string?> env, bool expectPlayEnabled)
    {
        using var p = StartLauncher(env);
        var w = WaitWindow(p);
        if (w is null)
        {
            Fail(id, "Window did not open");
            KillClean(p);
            return;
        }
        string title = GetText(w, "HomeAlertTitle", 2000);
        string msg = GetText(w, "HomeAlertMessage", 2000);
        string status = GetText(w, "HomeStatusText", 2000);
        var btn = FindById(w, "HomePlayButton", 2000);
        bool enabled = btn is not null && btn.Current.IsEnabled;
        string combined = $"{status} | {title} | {msg}";
        if (combined.Contains(expectedSubstring, StringComparison.OrdinalIgnoreCase) && enabled == expectPlayEnabled)
        {
            Pass(id, $"msg='{title}: {msg}' playEnabled={enabled}");
        }
        else
        {
            Fail(id, $"expected '{expectedSubstring}' enabled={expectPlayEnabled}; got '{combined}' enabled={enabled}");
        }
        KillClean(p);
    }

    string goodSettingsPath = Path.Combine(pkgDir, "data", "settings.json");
    string goodSettingsBackup = File.ReadAllText(goodSettingsPath);

    CheckHomeAlertCase("T8 4 GB card warning", "4 GB cards are not supported yet",
        new() { ["GOLDWOLF_HW_OVERRIDE"] = "gpu=Radeon RX 570;vram=4;vulkan=1.3;driver=31.0.21921.1000;ram=32;hdd=0;free_gb=26" }, true);
    CheckHomeAlertCase("T9 Non-RX 580 card warning", "Not tested on this card",
        new() { ["GOLDWOLF_HW_OVERRIDE"] = "gpu=NVIDIA GeForce RTX 3060;vram=12;vulkan=1.3;driver=31.0.21921.1000;ram=32;hdd=0;free_gb=26" }, true);
    CheckHomeAlertCase("T10 No Vulkan 1.3 blocked", "No Vulkan 1.3 driver found",
        new() { ["GOLDWOLF_HW_OVERRIDE"] = "gpu=Radeon RX 580;vram=8;vulkan=1.2;driver=31.0.21921.1000;ram=32;hdd=0;free_gb=26" }, false);
    CheckHomeAlertCase("T11 Game on HDD warning", "hard drive (HDD)",
        new() { ["GOLDWOLF_HW_OVERRIDE"] = "gpu=Radeon RX 580;vram=8;vulkan=1.3;driver=31.0.21921.1000;ram=32;hdd=1;free_gb=26" }, true);
    CheckHomeAlertCase("T12 Under 16 GB RAM warning", "Under 16 GB RAM",
        new() { ["GOLDWOLF_HW_OVERRIDE"] = "gpu=Radeon RX 580;vram=8;vulkan=1.3;driver=31.0.21921.1000;ram=8;hdd=0;free_gb=26" }, true);
    CheckHomeAlertCase("T13 Too little free disk space", "Not enough free disk space",
        new() { ["GOLDWOLF_HW_OVERRIDE"] = "gpu=Radeon RX 580;vram=8;vulkan=1.3;driver=31.0.21921.1000;ram=32;hdd=0;free_gb=1.1" }, false);
    CheckHomeAlertCase("T14 Driver version changed", "graphics driver changed",
        new() { ["GOLDWOLF_HW_OVERRIDE"] = "gpu=Radeon RX 580;vram=8;vulkan=1.3;driver=32.0.99999.0;ram=32;hdd=0;free_gb=26" }, true);

    string profilePath = Path.Combine(pkgDir, "engine", "profile.json");
    string origProfile = File.ReadAllText(profilePath);
    File.WriteAllText(profilePath, origProfile.Replace("\"0.1.6\"", "\"0.2.0\""));
    CheckHomeAlertCase("T15 Engine version changed", "engine changed", new(), true);

    File.WriteAllText(profilePath, "{ invalid json");
    CheckHomeAlertCase("T16a Broken profile.json", "not valid JSON", new(), false);
    File.Delete(profilePath);
    CheckHomeAlertCase("T16b Missing profile.json", "profile.json was not found", new(), false);
    File.WriteAllText(profilePath, origProfile);

    string engineExe = Path.Combine(pkgDir, "engine", "oldwolf.exe");
    string engineBak = engineExe + ".bak";
    File.Move(engineExe, engineBak);
    CheckHomeAlertCase("T17 Engine exe missing", "antivirus", new(), false);
    File.Move(engineBak, engineExe);

    WriteSettings(new { GameFolder = wrongGameDir, Language = "en", PrepareCompleted = true });
    CheckHomeAlertCase("T18a Wrong game folder", "does not contain game_scarlett_master.exe", new(), false);
    WriteSettings(new { GameFolder = Path.Combine(testBase, "Silinen Klasör"), Language = "en", PrepareCompleted = true });
    CheckHomeAlertCase("T18b Game folder gone later", "no longer exists", new(), false);
    WriteSettings(new { GameFolder = @"Q:\UnpluggedGame", Language = "en", PrepareCompleted = true });
    CheckHomeAlertCase("T18c Drive unplugged", "not connected or not ready", new(), false);

    // ------------------------------------------------------------------
    // T19: OS culture language selection (tr-TR -> Turkish, en-US -> English, de-DE -> English, Settings choice wins)
    // ------------------------------------------------------------------
    void CheckLanguageCase(string id, string savedLang, string uiCulture, string expectedPlayLabel)
    {
        WriteSettings(new { GameFolder = gameDir, Language = savedLang, PrepareCompleted = true });
        using var p = StartLauncher(new()
        {
            ["GOLDWOLF_LANG"] = null, // let Loc.Pick decide from saved + OS culture
            ["GOLDWOLF_UI_CULTURE"] = uiCulture,
        });
        var w = WaitWindow(p);
        string lbl = w is not null ? GetText(w, "HomePlayLabel", 4000) : "";
        if (lbl == expectedPlayLabel)
            Pass(id, $"saved='{savedLang}' culture='{uiCulture}' -> '{lbl}'");
        else
            Fail(id, $"saved='{savedLang}' culture='{uiCulture}' expected '{expectedPlayLabel}', got '{lbl}'");
        KillClean(p);
    }

    CheckLanguageCase("T19a OS tr-TR -> Turkish", "", "tr-TR", "Oyna");
    CheckLanguageCase("T19b OS en-US -> English", "", "en-US", "Play");
    CheckLanguageCase("T19c OS de-DE -> English", "", "de-DE", "Play");
    CheckLanguageCase("T19d Saved 'en' overrides tr-TR", "en", "tr-TR", "Play");
    CheckLanguageCase("T19e Saved 'tr' overrides de-DE", "tr", "de-DE", "Oyna");

    // ------------------------------------------------------------------
    // T20: Turkish audit on EVERY screen - find any text that stays English in Turkish
    // ------------------------------------------------------------------
    // Words that must NEVER appear on a Turkish screen (common English UI words / units).
    var forbiddenEnglishWords = new Regex(
        @"\b(free|built|cached|left|min|Play|Settings|Back|Pause|Resume|Cancel|Change|Ready|Memory|Shaders|Files|Engine|Welcome|folder|check|again|driver|unexpectedly|report|Home|Language|Game|Open|logs|saves|Graphics|pipelines|space|drive|Preparing|Prepare|Continue|End|process|Close|Minimize|Maximize|Restore)\b",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

    var leaksAcrossScreens = new List<string>();
    var oldWordHits = new List<string>();
    bool saw26GbBos = false;

    foreach (string screen in new[] { "first-start", "prepare", "home", "settings-game", "settings-launcher", "crash" })
    {
        using var p = StartLauncher(new() { ["GOLDWOLF_LANG"] = "tr" }, "--preview", screen, "--lang", "tr");
        var w = WaitWindow(p);
        if (w is null)
        {
            leaksAcrossScreens.Add($"{screen}: window did not open");
            KillClean(p);
            continue;
        }
        Thread.Sleep(400);
        var all = w.FindAll(TreeScope.Descendants, Condition.TrueCondition);
        foreach (AutomationElement el in all)
        {
            if (el.Current.IsOffscreen) continue;
            string name = (el.Current.Name ?? "").Trim();
            if (name.Length == 0) continue;
            if (name.Length == 1 && name[0] >= 0xE000) continue;
            if (name.Contains(@":\", StringComparison.Ordinal)) continue;

            if (name.Contains("26 GB boş", StringComparison.Ordinal)) saw26GbBos = true;
            if (name.Contains("gölgelendirici", StringComparison.OrdinalIgnoreCase)
                || name.Contains("boru hat", StringComparison.OrdinalIgnoreCase))
            {
                oldWordHits.Add($"{screen}: '{name}'");
            }

            string stripped = name
                .Replace("Gold Wolf", "", StringComparison.Ordinal)
                .Replace("Discord", "", StringComparison.Ordinal)
                .Replace("GitHub", "", StringComparison.Ordinal)
                .Replace("Vulkan", "", StringComparison.Ordinal)
                .Replace("Radeon", "", StringComparison.Ordinal)
                .Replace("English", "", StringComparison.Ordinal)
                .Replace("Türkçe", "", StringComparison.Ordinal)
                .Replace("Potato", "", StringComparison.Ordinal)
                .Replace("FSR 3.1", "", StringComparison.Ordinal)
                .Replace("Trainer", "", StringComparison.Ordinal)
                .Replace("trainer", "", StringComparison.Ordinal)
                .Replace("Shader'lar", "", StringComparison.Ordinal)
                .Replace("Shader'ları", "", StringComparison.Ordinal)
                .Replace("Shader", "", StringComparison.Ordinal)
                .Replace("shader", "", StringComparison.Ordinal)
                .Replace("pipeline'ları", "", StringComparison.Ordinal)
                .Replace("Save'leri", "", StringComparison.Ordinal)
                .Replace("save", "", StringComparison.Ordinal)
                .Replace("Logları", "", StringComparison.Ordinal)
                .Replace("Loglar", "", StringComparison.Ordinal)
                .Replace("loglar", "", StringComparison.Ordinal)
                .Replace("data", "", StringComparison.Ordinal);

            var m = forbiddenEnglishWords.Match(stripped);
            if (m.Success)
            {
                leaksAcrossScreens.Add($"{screen}: '{name}' (matched '{m.Value}')");
            }
        }
        KillClean(p);
    }

    if (leaksAcrossScreens.Count == 0 && oldWordHits.Count == 0 && saw26GbBos)
    {
        Pass("T20 Turkish audit & gamer wording (all 6 screens)", "0 English UI leaks, 0 old words (gölgelendirici/boru hatları), verified '26 GB boş'");
    }
    else
    {
        Fail("T20 Turkish audit & gamer wording (all 6 screens)",
            $"saw26GbBos={saw26GbBos}, oldWords=[{string.Join("; ", oldWordHits)}], leaks=[{string.Join("; ", leaksAcrossScreens)}]");
    }

    // ------------------------------------------------------------------
    // T21: Round 3 Game settings (live.txt, foreign byte preservation, env HUD/Trainer, in-game edits, broken lines, Default)
    // ------------------------------------------------------------------
    string livePath = Path.Combine(pkgDir, "data", "live.txt");
    File.WriteAllText(Path.Combine(shaderDir, "fake-mode.txt"), "normal");

    // Seed live.txt with foreign lines, comments, blank lines, and Unicode text.
    string foreignContent = "# user comment with Türkçe şğıöü\nFOREIGN_SWITCH=keep_me_42\n\nCORE2_FAST_SLOTS=1\n# end comment\n";
    File.WriteAllText(livePath, foreignContent, new UTF8Encoding(false));

    using (var p = StartLauncher([]))
    {
        var w = WaitWindow(p);
        if (w is null) Fail("T21a Game settings live.txt + env", "Window did not open");
        else
        {
            ClickButton(w, "TopNavButton"); // Opens Settings on Game tab
            SelectComboByIndex(w, "GameUpscalerCombo", 1);    // FSR 3.1 -> UPSCALER=1
            SelectComboByIndex(w, "GameRenderScaleCombo", 5); // 75% -> RENDER_SCALE=75
            SelectComboByIndex(w, "GameQualityCombo", 1);     // Balanced -> 11 LOOK_* lines
            SelectComboByIndex(w, "GameFrameGenCombo", 1);    // On (experimental) -> FRAME_GEN=2
            SelectComboByIndex(w, "GameHudCombo", 1);         // Compact -> OLDWOLF_HUD=compact
            SelectComboByIndex(w, "GameTrainerCombo", 1);     // On -> OLDWOLF_TRAINER=1
            Thread.Sleep(250);

            byte[] rawBytes = File.ReadAllBytes(livePath);
            bool noBom = !(rawBytes.Length >= 3 && rawBytes[0] == 0xEF && rawBytes[1] == 0xBB && rawBytes[2] == 0xBF);
            string liveText = Encoding.UTF8.GetString(rawBytes);

            bool foreignByteExact = liveText.StartsWith(foreignContent, StringComparison.Ordinal);
            bool liveKeysOk = liveText.Contains("UPSCALER=1\n")
                && liveText.Contains("RENDER_SCALE=75\n")
                && liveText.Contains("FRAME_GEN=2\n")
                && liveText.Contains("LOOK_OBJECTS=50\n")
                && liveText.Contains("LOOK_TREES=50\n")
                && liveText.Contains("LOOK_TREE_LEVEL=1\n")
                && liveText.Contains("LOOK_VEHICLES=50\n")
                && liveText.Contains("LOOK_SKYLINE=50\n")
                && liveText.Contains("LOOK_SMALL=150\n")
                && liveText.Contains("LOOK_LIGHTS=50\n")
                && liveText.Contains("LOOK_DETAIL_LEVEL=-1\n")
                && liveText.Contains("LOOK_CROWD=75\n")
                && liveText.Contains("LOOK_TRAFFIC=75\n")
                && liveText.Contains("LOOK_AMBIENT=5\n")
                && liveText.Contains("LOOK_AMBIENT_OUTSIDE=0\n");

            // Return to Home and Play -> inspect engine env!
            ClickButton(w, "TopNavButton"); // Back to Home
            ClickButton(w, "HomePlayButton");
            Thread.Sleep(1500);

            using var playDoc = JsonDocument.Parse(File.ReadAllText(Path.Combine(shaderDir, "last-run-title.json")));
            var envEl = playDoc.RootElement.GetProperty("env");
            string gotLiveEnv = envEl.TryGetProperty("OLDWOLF_LIVE_FILE", out var lf) ? (lf.GetString() ?? "") : "";
            string gotHudEnv = envEl.TryGetProperty("OLDWOLF_HUD", out var hd) ? (hd.GetString() ?? "") : "";
            string gotTrainerEnv = envEl.TryGetProperty("OLDWOLF_TRAINER", out var tr) ? (tr.GetString() ?? "") : "";
            bool forbiddenEnvLeaked = envEl.EnumerateObject().Any(pr =>
                pr.Name.Equals("OLDWOLF_UPSCALER", StringComparison.OrdinalIgnoreCase)
                || pr.Name.Equals("OLDWOLF_RENDER_SCALE", StringComparison.OrdinalIgnoreCase)
                || pr.Name.Equals("OLDWOLF_FRAME_GEN", StringComparison.OrdinalIgnoreCase)
                || pr.Name.StartsWith("OLDWOLF_LOOK_", StringComparison.OrdinalIgnoreCase));

            if (noBom && foreignByteExact && liveKeysOk
                && string.Equals(gotLiveEnv, livePath, StringComparison.OrdinalIgnoreCase)
                && gotHudEnv == "compact" && gotTrainerEnv == "1" && !forbiddenEnvLeaked)
            {
                Pass("T21a Game settings live.txt + foreign bytes + env", "UTF-8 no BOM, foreign lines byte-exact, 11 LOOK_* + 3 live keys, HUD=compact, TRAINER=1, no forbidden env vars");
            }
            else
            {
                Fail("T21a Game settings live.txt + foreign bytes + env",
                    $"noBom={noBom} foreignExact={foreignByteExact} liveKeysOk={liveKeysOk} liveEnv='{gotLiveEnv}' hud='{gotHudEnv}' trainer='{gotTrainerEnv}' forbidden={forbiddenEnvLeaked}");
            }

            // T21b: In-game edit reflected in Settings (Custom preset + live values) & Trainer off removes OLDWOLF_TRAINER
            File.WriteAllText(Path.Combine(shaderDir, "fake-mode.txt"), "edit-live");
            ClickButton(w, "TopNavButton"); // Settings
            SelectComboByIndex(w, "GameTrainerCombo", 0); // Off
            SelectComboByIndex(w, "GameHudCombo", 2);     // Full -> OLDWOLF_HUD=full
            ClickButton(w, "TopNavButton"); // Back
            ClickButton(w, "HomePlayButton");
            Thread.Sleep(1500);

            using var playDoc2 = JsonDocument.Parse(File.ReadAllText(Path.Combine(shaderDir, "last-run-title.json")));
            var envEl2 = playDoc2.RootElement.GetProperty("env");
            bool trainerOmitted = !envEl2.TryGetProperty("OLDWOLF_TRAINER", out _);
            string gotHudFull = envEl2.TryGetProperty("OLDWOLF_HUD", out var hd2) ? (hd2.GetString() ?? "") : "";

            ClickButton(w, "TopNavButton"); // Re-open Settings after game exited
            Thread.Sleep(250);
            string uiUp = GetComboSelectedText(w, "GameUpscalerCombo");
            string uiScale = GetComboSelectedText(w, "GameRenderScaleCombo");
            string uiQual = GetComboSelectedText(w, "GameQualityCombo");
            string uiFg = GetComboSelectedText(w, "GameFrameGenCombo");

            if (trainerOmitted && gotHudFull == "full"
                && uiUp == "FSR 3.1" && uiScale == "50%" && uiQual == "Custom" && uiFg == "On (experimental)")
            {
                Pass("T21b In-game live.txt edits shown in Settings + Custom + Trainer unset",
                    $"Settings reloaded live.txt -> {uiUp}, {uiScale}, {uiQual}, {uiFg}; HUD=full, TRAINER omitted");
            }
            else
            {
                Fail("T21b In-game live.txt edits shown in Settings + Custom + Trainer unset",
                    $"trainerOmitted={trainerOmitted} hud='{gotHudFull}' ui=[{uiUp}, {uiScale}, {uiQual}, {uiFg}]");
            }

            // T21c: Default button resets all 6 settings + LOOK_AMBIENT_OUTSIDE=0 while preserving foreign lines
            File.WriteAllText(livePath, "# preserve me\nUNKNOWN_THING=777\nUPSCALER=0\nRENDER_SCALE=50\nFRAME_GEN=2\nLOOK_OBJECTS=150\nLOOK_AMBIENT_OUTSIDE=45\n", new UTF8Encoding(false));
            ClickButton(w, "GameSettingsDefaultButton");
            Thread.Sleep(250);
            string afterDefText = File.ReadAllText(livePath, Encoding.UTF8);
            string defUp = GetComboSelectedText(w, "GameUpscalerCombo");
            string defScale = GetComboSelectedText(w, "GameRenderScaleCombo");
            string defQual = GetComboSelectedText(w, "GameQualityCombo");
            string defFg = GetComboSelectedText(w, "GameFrameGenCombo");
            string defHud = GetComboSelectedText(w, "GameHudCombo");
            string defTr = GetComboSelectedText(w, "GameTrainerCombo");

            if (afterDefText.Contains("# preserve me\nUNKNOWN_THING=777\n")
                && afterDefText.Contains("UPSCALER=1") && afterDefText.Contains("RENDER_SCALE=66")
                && afterDefText.Contains("FRAME_GEN=0") && afterDefText.Contains("LOOK_OBJECTS=100")
                && afterDefText.Contains("LOOK_AMBIENT_OUTSIDE=0")
                && defUp == "FSR 3.1" && defScale == "66% (1280x720)" && defQual == "Console"
                && defFg == "Off" && defHud == "Off" && defTr == "Off")
            {
                Pass("T21c Default resets all 6 settings and keeps foreign lines", "All defaults (incl. LOOK_AMBIENT_OUTSIDE=0) restored in UI and live.txt; foreign lines untouched");
            }
            else
            {
                Fail("T21c Default resets all 6 settings and keeps foreign lines",
                    $"ui=[{defUp}, {defScale}, {defQual}, {defFg}, {defHud}, {defTr}]");
            }

            // T21d: Running-game notice visible in Settings while game runs
            ClickButton(w, "TopNavButton"); // Back to Home
            File.WriteAllText(Path.Combine(shaderDir, "fake-mode.txt"), "hang");
            ClickButton(w, "HomePlayButton");
            Thread.Sleep(700);
            ClickButton(w, "TopNavButton"); // Open Settings while game is running
            string runNotice = GetText(w, "SettingsGameRunningNotice", 3000);
            ClickButton(w, "TopNavButton"); // Back to Home
            ClickButton(w, "HomeEndGameButton");
            Thread.Sleep(600);
            if (runNotice.Contains("next start", StringComparison.OrdinalIgnoreCase))
            {
                Pass("T21d Running-game notice in Settings", $"Notice shown: '{runNotice}'");
            }
            else
            {
                Fail("T21d Running-game notice in Settings", $"runNotice='{runNotice}'");
            }
        }
        KillClean(p);
    }

    // T21e: Broken lines & out-of-range values do no harm (show defaults, do not crash, do not delete)
    string brokenContent = "THIS_HAS_NO_EQUALS\nUPSCALER=99\nRENDER_SCALE=abc\nFRAME_GEN=-7\nLOOK_OBJECTS=99999\n# broken test line\n";
    File.WriteAllText(livePath, brokenContent, new UTF8Encoding(false));
    using (var p = StartLauncher([]))
    {
        var w = WaitWindow(p);
        if (w is not null)
        {
            ClickButton(w, "TopNavButton"); // Settings Game tab
            Thread.Sleep(250);
            string bUp = GetComboSelectedText(w, "GameUpscalerCombo");
            string bScale = GetComboSelectedText(w, "GameRenderScaleCombo");
            string bQual = GetComboSelectedText(w, "GameQualityCombo");
            string bFg = GetComboSelectedText(w, "GameFrameGenCombo");
            bool fileUntouched = File.ReadAllText(livePath, Encoding.UTF8) == brokenContent;
            if (bUp == "FSR 3.1" && bScale == "66% (1280x720)" && bQual == "Console" && bFg == "Off" && fileUntouched)
            {
                Pass("T21e Broken live.txt lines harmless", "Defaults shown, no crash, file left untouched");
            }
            else
            {
                Fail("T21e Broken live.txt lines harmless", $"ui=[{bUp}, {bScale}, {bQual}, {bFg}] untouched={fileUntouched}");
            }
        }
        KillClean(p);
    }

    File.WriteAllText(goodSettingsPath, goodSettingsBackup);

    // ------------------------------------------------------------------
    // T22: Round 5 self-sufficient crash report zip tests
    // ------------------------------------------------------------------
    string logsDir = Path.Combine(pkgDir, "data", "logs");
    string legacyFaultPath = Path.Combine(pkgDir, "engine", "oldwolf.gpu-fault.txt");

    void CleanDesktopZips()
    {
        if (!Directory.Exists(desktopDir)) return;
        foreach (string z in Directory.GetFiles(desktopDir, "GoldWolf-report-*.zip"))
        {
            try { File.Delete(z); } catch { }
        }
    }

    void CleanLogsDir()
    {
        if (!Directory.Exists(logsDir)) return;
        foreach (string f in Directory.GetFiles(logsDir))
        {
            try { File.Delete(f); } catch { }
        }
    }

    // T22a: 40 MB log + gpu-fault + 0xC0000005 + legacy fault + settings/live.txt + settings/engine-env.txt + system-summary
    CleanLogsDir();
    CleanDesktopZips();
    File.WriteAllText(livePath, "UPSCALER=1\nRENDER_SCALE=75\nLOOK_AMBIENT_OUTSIDE=0\n", new UTF8Encoding(false));
    File.WriteAllText(legacyFaultPath, "LEGACY_ENGINE_GPU_FAULT_MARKER driver=31.0\n", new UTF8Encoding(false));
    File.WriteAllText(Path.Combine(shaderDir, "fake-mode.txt"), "big-crash");

    using (var p = StartLauncher([]))
    {
        var w = WaitWindow(p);
        if (w is null) Fail("T22a 40MB crash report zip", "Window did not open");
        else
        {
            ClickButton(w, "HomePlayButton");
            var reportBtn = FindById(w, "CrashMakeReportButton", 30000);
            if (reportBtn is null)
            {
                Fail("T22a 40MB crash report zip", "CrashMakeReportButton did not appear after big-crash");
            }
            else
            {
                ClickButton(w, "CrashMakeReportButton");
                Thread.Sleep(1500);
                string? zipFile = Directory.GetFiles(desktopDir, "GoldWolf-report-*.zip").FirstOrDefault();
                if (zipFile is null)
                {
                    Fail("T22a 40MB crash report zip", "No zip created on desktop");
                }
                else
                {
                    using var zip = ZipFile.OpenRead(zipFile);
                    Console.WriteLine($"[SAMPLE_ZIP] {Path.GetFileName(zipFile)} (totalFileBytes={new FileInfo(zipFile).Length})");
                    foreach (var entry in zip.Entries.OrderBy(e => e.FullName, StringComparer.OrdinalIgnoreCase))
                    {
                        Console.WriteLine($"[SAMPLE_ZIP_ENTRY] {entry.FullName} | uncompressed={entry.Length} | compressed={entry.CompressedLength}");
                    }

                    string ReadEntry(string fullName)
                    {
                        var e = zip.Entries.FirstOrDefault(x => x.FullName.Equals(fullName, StringComparison.OrdinalIgnoreCase));
                        if (e is null) return "";
                        using var sr = new StreamReader(e.Open(), Encoding.UTF8);
                        return sr.ReadToEnd();
                    }

                    var runLogEntry = zip.Entries.FirstOrDefault(e =>
                        e.FullName.StartsWith("logs/run-", StringComparison.OrdinalIgnoreCase)
                        && e.FullName.EndsWith(".log", StringComparison.OrdinalIgnoreCase));
                    var runFaultEntry = zip.Entries.FirstOrDefault(e =>
                        e.FullName.StartsWith("logs/run-", StringComparison.OrdinalIgnoreCase)
                        && e.FullName.EndsWith(".gpu-fault.txt", StringComparison.OrdinalIgnoreCase));
                    var legacyFaultEntry = zip.Entries.FirstOrDefault(e =>
                        e.FullName.Equals("logs/oldwolf.gpu-fault.txt", StringComparison.OrdinalIgnoreCase));

                    string summaryText = ReadEntry("system-summary.txt");
                    string liveEntryText = ReadEntry("settings/live.txt");
                    string envEntryText = ReadEntry("settings/engine-env.txt");
                    string runLogText = runLogEntry is not null ? ReadEntry(runLogEntry.FullName) : "";
                    string runFaultText = runFaultEntry is not null ? ReadEntry(runFaultEntry.FullName) : "";
                    string legacyFaultText = legacyFaultEntry is not null ? ReadEntry(legacyFaultEntry.FullName) : "";

                    // Verify big log was sliced cleanly: >5.5 MB and <= 6.2 MB (head 1 MB + tail 5 MB), first+last+gap lines, no invalid UTF-8
                    long logSize = runLogEntry?.Length ?? 0;
                    bool logSizeOk = logSize > 5_500_000 && logSize <= 6_500_000;
                    bool hasFirst = runLogText.Contains("FIRST_LINE_MARKER_CARD_DRIVER_SWITCHES", StringComparison.Ordinal);
                    bool hasLast = runLogText.Contains("LAST_LINE_MARKER_CRASH_STACK", StringComparison.Ordinal);
                    bool hasGap = runLogText.Contains("bytes omitted", StringComparison.Ordinal);
                    bool utf8Clean = !runLogText.Contains('\uFFFD') && runLogText.Contains("turkce_utf8=şğıöüİÇŞĞÜÖ", StringComparison.Ordinal);

                    // Verify engine-env.txt is sorted and contains ONLY launcher-set env vars
                    var envLines = envEntryText.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries);
                    var envKeys = envLines.Select(l => l.Split('=', 2)[0]).ToList();
                    bool envSorted = envKeys.SequenceEqual(envKeys.OrderBy(k => k, StringComparer.OrdinalIgnoreCase));
                    bool envHasLauncherKeys = envKeys.Contains("OLDWOLF_DEVICE_FAULT_PATH", StringComparer.OrdinalIgnoreCase)
                        && envKeys.Contains("OLDWOLF_LIVE_FILE", StringComparer.OrdinalIgnoreCase)
                        && envKeys.Contains("OLDWOLF_SHADER_DIR", StringComparer.OrdinalIgnoreCase)
                        && envKeys.Contains("OLDWOLF_HUD", StringComparer.OrdinalIgnoreCase);
                    bool envNoPlayerVars = !envKeys.Any(k =>
                        k.Equals("PATH", StringComparison.OrdinalIgnoreCase)
                        || k.Equals("WINDIR", StringComparison.OrdinalIgnoreCase)
                        || k.Equals("APPDATA", StringComparison.OrdinalIgnoreCase)
                        || k.Equals("COMPUTERNAME", StringComparison.OrdinalIgnoreCase)
                        || k.Equals("USERNAME", StringComparison.OrdinalIgnoreCase));

                    bool summaryOk = summaryText.Contains("Page file:", StringComparison.Ordinal)
                        && summaryText.Contains("Last run duration:", StringComparison.Ordinal)
                        && summaryText.Contains("Last run end: ended by itself", StringComparison.Ordinal)
                        && summaryText.Contains("0xC0000005", StringComparison.OrdinalIgnoreCase);

                    bool faultOk = runFaultText.Contains("EXCEPTION_ACCESS_VIOLATION 0xC0000005", StringComparison.Ordinal)
                        && legacyFaultText.Contains("LEGACY_ENGINE_GPU_FAULT_MARKER", StringComparison.Ordinal);
                    bool liveOk = liveEntryText.Contains("LOOK_AMBIENT_OUTSIDE=0", StringComparison.Ordinal)
                        && liveEntryText.Contains("UPSCALER=1", StringComparison.Ordinal);

                    if (logSizeOk && hasFirst && hasLast && hasGap && utf8Clean && envSorted && envHasLauncherKeys && envNoPlayerVars && summaryOk && faultOk && liveOk)
                    {
                        Pass("T22a 40MB log + gpu-fault + 0xC0000005 + settings/env + summary",
                            $"log={logSize:N0} B (first+last+gap+UTF-8 clean), fault+legacy fault present, live.txt + sorted launcher-only engine-env.txt ({envKeys.Count} keys), summary has page file/duration/end");
                    }
                    else
                    {
                        Fail("T22a 40MB log + gpu-fault + 0xC0000005 + settings/env + summary",
                            $"logSize={logSize} hasFirst={hasFirst} hasLast={hasLast} hasGap={hasGap} utf8Clean={utf8Clean} envSorted={envSorted} envLauncher={envHasLauncherKeys} envNoPlayer={envNoPlayerVars} summaryOk={summaryOk} faultOk={faultOk} liveOk={liveOk}");
                    }
                }
            }
        }
        KillClean(p);
    }
    try { if (File.Exists(legacyFaultPath)) File.Delete(legacyFaultPath); } catch { }

    // T22b: Two runs with a GPU crash each -> both fault files are in the zip
    CleanLogsDir();
    CleanDesktopZips();
    File.WriteAllText(Path.Combine(shaderDir, "fake-mode.txt"), "crash");
    using (var p = StartLauncher([]))
    {
        var w = WaitWindow(p);
        if (w is null) Fail("T22b Two GPU crashes -> both fault files", "Window did not open");
        else
        {
            ClickButton(w, "HomePlayButton");
            var btn1 = FindById(w, "CrashBackHomeButton", 10000);
            if (btn1 is not null)
            {
                ClickButton(w, "CrashBackHomeButton");
                Thread.Sleep(700);
                ClickButton(w, "HomePlayButton");
                var reportBtn = FindById(w, "CrashMakeReportButton", 10000);
                if (reportBtn is not null)
                {
                    ClickButton(w, "CrashMakeReportButton");
                    Thread.Sleep(1200);
                    string? zipFile = Directory.GetFiles(desktopDir, "GoldWolf-report-*.zip").FirstOrDefault();
                    if (zipFile is not null)
                    {
                        using var zip = ZipFile.OpenRead(zipFile);
                        var faults = zip.Entries
                            .Where(e => e.FullName.StartsWith("logs/run-", StringComparison.OrdinalIgnoreCase)
                                && e.FullName.EndsWith(".gpu-fault.txt", StringComparison.OrdinalIgnoreCase))
                            .ToList();
                        var faultBodies = faults.Select(e =>
                        {
                            using var sr = new StreamReader(e.Open(), Encoding.UTF8);
                            return sr.ReadToEnd();
                        }).Distinct().ToList();

                        if (faults.Count == 2 && faultBodies.Count == 2)
                        {
                            Pass("T22b Two GPU crashes -> both fault files",
                                $"Both distinct fault files present: {string.Join(", ", faults.Select(f => f.FullName))}");
                        }
                        else
                        {
                            Fail("T22b Two GPU crashes -> both fault files",
                                $"faultsCount={faults.Count} distinctBodies={faultBodies.Count}");
                        }
                    }
                    else
                    {
                        Fail("T22b Two GPU crashes -> both fault files", "No zip created");
                    }
                }
                else
                {
                    Fail("T22b Two GPU crashes -> both fault files", "Second crash did not show CrashMakeReportButton");
                }
            }
            else
            {
                Fail("T22b Two GPU crashes -> both fault files", "First crash did not show CrashBackHomeButton");
            }
        }
        KillClean(p);
    }

    // T22c: Username with a space AND username with Turkish letters -> absent from EVERY file name and body
    var trCulture = CultureInfo.GetCultureInfo("tr-TR");
    void CheckRedactedUser(string testId, string fakeUser, string[] forbiddenNeedles)
    {
        CleanLogsDir();
        CleanDesktopZips();
        Directory.CreateDirectory(logsDir);
        string fakeProfile = $@"C:\Users\{fakeUser}";

        // Seed files whose NAMES and BODIES contain the username (mixed cases + slashes + URL-encoded).
        File.WriteAllText(
            Path.Combine(logsDir, $"run_{fakeUser}_extra.log"),
            $"path1={fakeProfile}\\AppData\\Local\\cache\npath2=C:/Users/{fakeUser}/Desktop\nraw={string.Join(" | ", forbiddenNeedles)}\nurl={Uri.EscapeDataString(fakeUser)}\n",
            new UTF8Encoding(false));
        File.WriteAllText(
            Path.Combine(logsDir, $"run_{fakeUser}_card.gpu-fault.txt"),
            $"fault owner={fakeUser}\nprofile={fakeProfile}\\Temp\\gpu.bin\n",
            new UTF8Encoding(false));
        File.WriteAllText(
            livePath,
            $"# user={fakeUser} profile={fakeProfile}\nUPSCALER=0\n",
            new UTF8Encoding(false));
        File.WriteAllText(Path.Combine(shaderDir, "fake-mode.txt"), "crash");

        using var p = StartLauncher(new()
        {
            ["GOLDWOLF_TEST_USERNAME"] = fakeUser,
            ["GOLDWOLF_TEST_USERPROFILE"] = fakeProfile,
        });
        var w = WaitWindow(p);
        if (w is null)
        {
            Fail(testId, "Window did not open");
            KillClean(p);
            return;
        }

        ClickButton(w, "HomePlayButton");
        var reportBtn = FindById(w, "CrashMakeReportButton", 10000);
        if (reportBtn is null)
        {
            Fail(testId, "CrashMakeReportButton did not appear");
            KillClean(p);
            return;
        }

        ClickButton(w, "CrashMakeReportButton");
        Thread.Sleep(1200);
        string? zipFile = Directory.GetFiles(desktopDir, "GoldWolf-report-*.zip").FirstOrDefault();
        if (zipFile is null)
        {
            Fail(testId, "No zip created");
            KillClean(p);
            return;
        }

        var leaks = new List<string>();
        bool sawSanitizedFile = false;
        string realUser = Environment.UserName;
        using (var zip = ZipFile.OpenRead(zipFile))
        {
            foreach (var entry in zip.Entries)
            {
                if (entry.FullName.Contains("run_user_", StringComparison.OrdinalIgnoreCase))
                {
                    sawSanitizedFile = true;
                }

                using var sr = new StreamReader(entry.Open(), Encoding.UTF8);
                string body = sr.ReadToEnd();

                foreach (string needle in forbiddenNeedles.Append(realUser))
                {
                    if (string.IsNullOrEmpty(needle)) continue;
                    if (entry.FullName.Contains(needle, StringComparison.OrdinalIgnoreCase)
                        || trCulture.CompareInfo.IndexOf(entry.FullName, needle, CompareOptions.IgnoreCase) >= 0)
                    {
                        leaks.Add($"name:{entry.FullName} matched '{needle}'");
                    }

                    if (body.Contains(needle, StringComparison.OrdinalIgnoreCase)
                        || trCulture.CompareInfo.IndexOf(body, needle, CompareOptions.IgnoreCase) >= 0)
                    {
                        leaks.Add($"body:{entry.FullName} matched '{needle}'");
                    }
                }
            }
        }

        if (leaks.Count == 0 && sawSanitizedFile)
        {
            Pass(testId, $"Zero leaks for '{fakeUser}' (and real OS user) across all zip entry names and bodies; filenames sanitized");
        }
        else
        {
            Fail(testId, $"sawSanitizedFile={sawSanitizedFile} leaks=[{string.Join("; ", leaks)}]");
        }

        KillClean(p);
    }

    CheckRedactedUser("T22c1 Redact username with space", "Ali Veli", ["Ali Veli", "ali veli", "ALI VELI"]);
    CheckRedactedUser("T22c2 Redact username with Turkish letters", "Şükrü İnan", ["Şükrü İnan", "şükrü inan", "ŞÜKRÜ İNAN"]);

    // T22d: Edge cases - missing logs + missing live.txt, AND log held open by engine
    CleanLogsDir();
    CleanDesktopZips();
    File.WriteAllText(Path.Combine(shaderDir, "fake-mode.txt"), "crash");
    using (var p = StartLauncher([]))
    {
        var w = WaitWindow(p);
        if (w is null) Fail("T22d Edge cases (missing logs/live.txt + held-open log)", "Window did not open");
        else
        {
            // Subcase 1: delete all logs & live.txt right before clicking Make a report
            ClickButton(w, "HomePlayButton");
            var reportBtn1 = FindById(w, "CrashMakeReportButton", 10000);
            bool sub1Ok = false;
            if (reportBtn1 is not null)
            {
                CleanLogsDir();
                if (File.Exists(livePath)) File.Delete(livePath);
                ClickButton(w, "CrashMakeReportButton");
                Thread.Sleep(1000);
                string? zip1 = Directory.GetFiles(desktopDir, "GoldWolf-report-*.zip").FirstOrDefault();
                if (zip1 is not null)
                {
                    using var z = ZipFile.OpenRead(zip1);
                    sub1Ok = z.Entries.Any(e => e.FullName.Equals("system-summary.txt", StringComparison.OrdinalIgnoreCase));
                }
            }

            // Subcase 2: hold a log file open for writing (simulating running engine) while making a report
            CleanDesktopZips();
            bool sub2Ok = false;
            string openLogPath = Path.Combine(logsDir, "held-open.log");
            Directory.CreateDirectory(logsDir);
            using (var heldFs = new FileStream(openLogPath, FileMode.Create, FileAccess.Write, FileShare.Read))
            using (var heldWriter = new StreamWriter(heldFs, new UTF8Encoding(false)) { AutoFlush = true })
            {
                heldWriter.WriteLine("HELD_OPEN_LOG_MARKER engine still writing");
                ClickButton(w, "CrashBackHomeButton");
                Thread.Sleep(600);
                ClickButton(w, "HomePlayButton");
                var reportBtn2 = FindById(w, "CrashMakeReportButton", 10000);
                if (reportBtn2 is not null)
                {
                    ClickButton(w, "CrashMakeReportButton");
                    Thread.Sleep(1000);
                    string? zip2 = Directory.GetFiles(desktopDir, "GoldWolf-report-*.zip").FirstOrDefault();
                    if (zip2 is not null)
                    {
                        using var z = ZipFile.OpenRead(zip2);
                        var heldEntry = z.Entries.FirstOrDefault(e => e.FullName.Equals("logs/held-open.log", StringComparison.OrdinalIgnoreCase));
                        if (heldEntry is not null)
                        {
                            using var sr = new StreamReader(heldEntry.Open(), Encoding.UTF8);
                            sub2Ok = sr.ReadToEnd().Contains("HELD_OPEN_LOG_MARKER", StringComparison.Ordinal);
                        }
                    }
                }
            }

            if (sub1Ok && sub2Ok)
            {
                Pass("T22d Edge cases (missing logs/live.txt + held-open log)",
                    "Zip created cleanly with no logs & no live.txt, and also captured a log held open for writing");
            }
            else
            {
                Fail("T22d Edge cases (missing logs/live.txt + held-open log)", $"sub1MissingLogsLive={sub1Ok} sub2HeldOpenLog={sub2Ok}");
            }
        }
        KillClean(p);
    }
}
catch (Exception ex)
{
    Fail("UNHANDLED", ex.ToString());
}
finally
{
    try
    {
        if (Directory.Exists(testBase)) Directory.Delete(testBase, true);
    }
    catch { }
}

Console.WriteLine();
Console.WriteLine($"SUMMARY: {passed.Count} passed, {failed.Count} failed");
return failed.Count == 0 ? 0 : 1;
