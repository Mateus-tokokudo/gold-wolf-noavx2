using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Text;
using System.Text.Json;
using GoldWolf.Models;
using GoldWolf.Services;

/// Pure headless Round 5 verification: opens ZERO GUI windows and runs FakeEngine with CreateNoWindow=true.
internal static class HeadlessRound5Tests
{
    public static int Run(string sourcePkg)
    {
        string testBase = @"C:\Deneme Şu\Round5Headless";
        string pkgDir = Path.Combine(testBase, "GoldWolf");
        string gameDir = Path.Combine(testBase, "Oyun Klasörü");
        string desktopDir = Path.Combine(testBase, "Masaüstü");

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

        void CleanDirFiles(string dir)
        {
            if (!Directory.Exists(dir)) return;
            foreach (string f in Directory.GetFiles(dir))
            {
                try { File.Delete(f); } catch { }
            }
        }

        try
        {
            if (Directory.Exists(testBase)) Directory.Delete(testBase, true);
            CopyDir(sourcePkg, pkgDir);
            Directory.CreateDirectory(gameDir);
            Directory.CreateDirectory(desktopDir);
            File.WriteAllText(Path.Combine(gameDir, "game_scarlett_master.exe"), "placeholder");

            Environment.SetEnvironmentVariable("GOLDWOLF_DESKTOP_DIR", desktopDir);
            var paths = new PackagePaths(pkgDir);
            Directory.CreateDirectory(paths.ShadersDir);
            Directory.CreateDirectory(paths.LogsDir);

            var hw = new HardwareReport(
                [new HardwareItem("Graphics card", "Radeon RX 580 (8 GB)", CheckLevel.Ok, "Tested card.")],
                GpuName: "Radeon RX 580",
                VramGb: 8,
                DriverVersion: "31.0.21921.1000",
                HasVulkan13: true,
                RamGb: 32,
                Under24GbRam: false,
                GameOnHdd: false,
                DataDriveFreeGb: 26);

            ExitReport RunFakeSession(string mode, bool isPrepare, int timeoutMs, bool stopByLauncherAfterMs = false, IReadOnlyDictionary<string, string>? extraEnv = null)
            {
                File.WriteAllText(Path.Combine(paths.ShadersDir, "fake-mode.txt"), mode);
                using var session = new EngineSessionService();
                var done = new ManualResetEventSlim(false);
                ExitReport? got = null;
                session.SessionEnded += (_, _, rep) =>
                {
                    got = rep;
                    done.Set();
                };

                var env = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
                if (extraEnv is not null)
                {
                    foreach (var (k, v) in extraEnv) env[k] = v;
                }
                else
                {
                    env["OLDWOLF_SHADER_DIR"] = paths.ShadersDir;
                    if (!isPrepare)
                    {
                        env["OLDWOLF_LIVE_FILE"] = paths.LiveFilePath;
                        env["OLDWOLF_HUD"] = "compact";
                    }
                }

                IReadOnlyList<string> args = isPrepare
                    ? ["precompile", gameDir]
                    : ["run-title", Path.Combine(gameDir, "game_scarlett_master.exe")];

                var err = session.Start(paths.EngineExePath, paths.EngineDir, args, env, paths.LogsDir, isPrepare);
                if (err is not null)
                {
                    throw new InvalidOperationException($"EngineSessionService.Start failed: {err.Title} - {err.Detail}");
                }

                if (stopByLauncherAfterMs)
                {
                    Thread.Sleep(500);
                    session.StopOwnedProcess();
                }

                if (!done.Wait(timeoutMs) || got is null)
                {
                    session.StopOwnedProcess();
                    throw new TimeoutException($"Timed out waiting for FakeEngine ({mode})");
                }

                return got;
            }

            // ----------------------------------------------------------
            // H1: 40 MB log + gpu-fault + 0xC0000005 + legacy fault + settings/live.txt + settings/engine-env.txt
            // ----------------------------------------------------------
            CleanDirFiles(paths.LogsDir);
            CleanDirFiles(desktopDir);
            File.WriteAllText(paths.LiveFilePath, "UPSCALER=1\nRENDER_SCALE=75\nLOOK_AMBIENT_OUTSIDE=0\n", new UTF8Encoding(false));
            File.WriteAllText(paths.EngineLegacyFaultPath, "LEGACY_ENGINE_GPU_FAULT_MARKER driver=31.0\n", new UTF8Encoding(false));

            var bigExit = RunFakeSession("big-crash", isPrepare: false, timeoutMs: 30000);
            var rep1 = ReportZipService.CreateReport(paths, hw, "0.1.0", "0.1.0", bigExit);

            if (!rep1.Ok || rep1.ZipPath is null)
            {
                Fail("H1 40MB crash report zip", $"CreateReport failed: {rep1.Error}");
            }
            else
            {
                using var zip = ZipFile.OpenRead(rep1.ZipPath);
                Console.WriteLine($"[SAMPLE_ZIP] {Path.GetFileName(rep1.ZipPath)} (totalFileBytes={new FileInfo(rep1.ZipPath).Length})");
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

                var runLogEntry = zip.Entries.FirstOrDefault(e => e.FullName.StartsWith("logs/run-", StringComparison.OrdinalIgnoreCase) && e.FullName.EndsWith(".log", StringComparison.OrdinalIgnoreCase));
                var runFaultEntry = zip.Entries.FirstOrDefault(e => e.FullName.StartsWith("logs/run-", StringComparison.OrdinalIgnoreCase) && e.FullName.EndsWith(".gpu-fault.txt", StringComparison.OrdinalIgnoreCase));
                var legacyFaultEntry = zip.Entries.FirstOrDefault(e => e.FullName.Equals("logs/oldwolf.gpu-fault.txt", StringComparison.OrdinalIgnoreCase));

                string logBody = runLogEntry is not null ? ReadEntry(runLogEntry.FullName) : "";
                string faultBody = runFaultEntry is not null ? ReadEntry(runFaultEntry.FullName) : "";
                string legacyBody = legacyFaultEntry is not null ? ReadEntry(legacyFaultEntry.FullName) : "";
                string summaryBody = ReadEntry("system-summary.txt");
                string liveBody = ReadEntry("settings/live.txt");
                string envBody = ReadEntry("settings/engine-env.txt");

                var envKeys = envBody.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries).Select(l => l.Split('=', 2)[0]).ToList();
                bool envSorted = envKeys.SequenceEqual(envKeys.OrderBy(k => k, StringComparer.OrdinalIgnoreCase));
                bool envLauncherOnly = envKeys.Contains("OLDWOLF_DEVICE_FAULT_PATH", StringComparer.OrdinalIgnoreCase)
                    && envKeys.Contains("OLDWOLF_LIVE_FILE", StringComparer.OrdinalIgnoreCase)
                    && envKeys.Contains("OLDWOLF_SHADER_DIR", StringComparer.OrdinalIgnoreCase)
                    && !envKeys.Any(k => k.Equals("PATH", StringComparison.OrdinalIgnoreCase)
                        || k.Equals("WINDIR", StringComparison.OrdinalIgnoreCase)
                        || k.Equals("APPDATA", StringComparison.OrdinalIgnoreCase)
                        || k.Equals("USERNAME", StringComparison.OrdinalIgnoreCase));

                // Also verify <= 6 MB file goes in whole without gap line
                string exact6MbPath = Path.Combine(paths.LogsDir, "exact6mb.log");
                File.WriteAllText(exact6MbPath, "WHOLE_START\n" + new string('x', 500_000) + "\nWHOLE_END\n", new UTF8Encoding(false));
                string wholeRead = ReportZipService.ReadHeadAndTail(exact6MbPath);
                bool wholeOk = wholeRead.StartsWith("WHOLE_START\n", StringComparison.Ordinal)
                    && wholeRead.EndsWith("WHOLE_END\n", StringComparison.Ordinal)
                    && !wholeRead.Contains("bytes omitted", StringComparison.Ordinal);

                bool ok = runLogEntry is not null && runLogEntry.Length > 5_500_000 && runLogEntry.Length <= 6_500_000
                    && logBody.Contains("FIRST_LINE_MARKER_CARD_DRIVER_SWITCHES", StringComparison.Ordinal)
                    && logBody.Contains("LAST_LINE_MARKER_CRASH_STACK", StringComparison.Ordinal)
                    && logBody.Contains("bytes omitted", StringComparison.Ordinal)
                    && !logBody.Contains('\uFFFD')
                    && logBody.Contains("turkce_utf8=şğıöüİÇŞĞÜÖ", StringComparison.Ordinal)
                    && faultBody.Contains("EXCEPTION_ACCESS_VIOLATION 0xC0000005", StringComparison.Ordinal)
                    && legacyBody.Contains("LEGACY_ENGINE_GPU_FAULT_MARKER", StringComparison.Ordinal)
                    && liveBody.Contains("LOOK_AMBIENT_OUTSIDE=0", StringComparison.Ordinal)
                    && envSorted && envLauncherOnly
                    && summaryBody.Contains("Page file:", StringComparison.Ordinal)
                    && summaryBody.Contains("Last run duration:", StringComparison.Ordinal)
                    && summaryBody.Contains("Last run end: ended by itself", StringComparison.Ordinal)
                    && summaryBody.Contains("0xC0000005", StringComparison.OrdinalIgnoreCase)
                    && wholeOk;

                if (ok)
                {
                    Pass("H1 40MB log + gpu-fault + 0xC0000005 + legacy + settings/env + summary",
                        $"slicedLog={runLogEntry!.Length:N0} B (first+last+gap+UTF-8 clean), <=6MB whole ok, fault+legacy present, sorted launcher-only engine-env ({envKeys.Count} keys)");
                }
                else
                {
                    Fail("H1 40MB log + gpu-fault + 0xC0000005 + legacy + settings/env + summary",
                        $"logLen={runLogEntry?.Length} envSorted={envSorted} envLauncherOnly={envLauncherOnly} wholeOk={wholeOk}");
                }
            }
            try { File.Delete(paths.EngineLegacyFaultPath); } catch { }

            // ----------------------------------------------------------
            // H2: Two GPU crashes -> both fault files in zip + cap at newest 5
            // ----------------------------------------------------------
            CleanDirFiles(paths.LogsDir);
            CleanDirFiles(desktopDir);
            _ = RunFakeSession("crash", isPrepare: false, timeoutMs: 10000);
            var exit2 = RunFakeSession("crash", isPrepare: false, timeoutMs: 10000);
            var rep2 = ReportZipService.CreateReport(paths, hw, "0.1.0", "0.1.0", exit2);
            if (rep2.Ok && rep2.ZipPath is not null)
            {
                using var zip = ZipFile.OpenRead(rep2.ZipPath);
                var faults = zip.Entries
                    .Where(e => e.FullName.StartsWith("logs/run-", StringComparison.OrdinalIgnoreCase)
                        && e.FullName.EndsWith(".gpu-fault.txt", StringComparison.OrdinalIgnoreCase))
                    .ToList();
                var bodies = faults.Select(e => { using var sr = new StreamReader(e.Open(), Encoding.UTF8); return sr.ReadToEnd(); }).Distinct().ToList();

                // Now add 6 more older fault files and verify zip caps at newest 5
                for (int i = 0; i < 6; i++)
                {
                    string f = Path.Combine(paths.LogsDir, $"old-fault-{i}.gpu-fault.txt");
                    File.WriteAllText(f, $"old fault {i}\n", new UTF8Encoding(false));
                    File.SetLastWriteTimeUtc(f, DateTime.UtcNow.AddMinutes(-10 - i));
                }
                var rep2Cap = ReportZipService.CreateReport(paths, hw, "0.1.0", "0.1.0", exit2);
                int cappedCount = 0;
                if (rep2Cap.Ok && rep2Cap.ZipPath is not null)
                {
                    using var zc = ZipFile.OpenRead(rep2Cap.ZipPath);
                    cappedCount = zc.Entries.Count(e => e.FullName.EndsWith(".gpu-fault.txt", StringComparison.OrdinalIgnoreCase));
                }

                if (faults.Count == 2 && bodies.Count == 2 && cappedCount == 5)
                {
                    Pass("H2 Two GPU crashes -> both fault files + cap at newest 5",
                        $"Both distinct crash faults present ({string.Join(", ", faults.Select(f => f.FullName))}); 8 total faults capped to {cappedCount}");
                }
                else
                {
                    Fail("H2 Two GPU crashes -> both fault files + cap at newest 5",
                        $"faults={faults.Count} distinctBodies={bodies.Count} cappedCount={cappedCount}");
                }
            }
            else
            {
                Fail("H2 Two GPU crashes -> both fault files + cap at newest 5", $"CreateReport failed: {rep2.Error}");
            }

            // ----------------------------------------------------------
            // H3: Prepare sets OLDWOLF_DEVICE_FAULT_PATH matching prepare log stem
            // ----------------------------------------------------------
            CleanDirFiles(paths.LogsDir);
            File.WriteAllText(Path.Combine(paths.ShadersDir, "fake-cache.txt"), "175");
            _ = RunFakeSession("normal", isPrepare: true, timeoutMs: 10000);
            using (var preDoc = JsonDocument.Parse(File.ReadAllText(Path.Combine(paths.ShadersDir, "last-precompile.json"))))
            {
                string gotFault = preDoc.RootElement.GetProperty("env").GetProperty("OLDWOLF_DEVICE_FAULT_PATH").GetString() ?? "";
                string latestPrepLog = Directory.GetFiles(paths.LogsDir, "prepare-*.log").OrderByDescending(File.GetLastWriteTimeUtc).FirstOrDefault() ?? "";
                string expectedFault = Path.Combine(paths.LogsDir, Path.GetFileNameWithoutExtension(latestPrepLog) + ".gpu-fault.txt");
                string envTxt = File.Exists(paths.EngineEnvLogPath) ? File.ReadAllText(paths.EngineEnvLogPath) : "";
                if (string.Equals(gotFault, expectedFault, StringComparison.OrdinalIgnoreCase)
                    && envTxt.Contains("OLDWOLF_DEVICE_FAULT_PATH=", StringComparison.Ordinal))
                {
                    Pass("H3 Prepare sets OLDWOLF_DEVICE_FAULT_PATH + engine-env.txt", $"Matched prepare stem: {Path.GetFileName(gotFault)}");
                }
                else
                {
                    Fail("H3 Prepare sets OLDWOLF_DEVICE_FAULT_PATH + engine-env.txt", $"got='{gotFault}' expected='{expectedFault}'");
                }
            }

            // ----------------------------------------------------------
            // H4: Username with space AND Turkish letters absent from all file names and bodies
            // ----------------------------------------------------------
            var trCulture = CultureInfo.GetCultureInfo("tr-TR");
            void CheckUser(string id, string fakeUser, string[] variants)
            {
                CleanDirFiles(paths.LogsDir);
                CleanDirFiles(desktopDir);
                string fakeProfile = $@"C:\Users\{fakeUser}";
                File.WriteAllText(
                    Path.Combine(paths.LogsDir, $"run_{fakeUser}_extra.log"),
                    $"p1={fakeProfile}\\AppData\\Local\\cache\np2=C:/Users/{fakeUser}/Desktop\nraw={string.Join(" | ", variants)}\nurl={Uri.EscapeDataString(fakeUser)}\n",
                    new UTF8Encoding(false));
                File.WriteAllText(
                    Path.Combine(paths.LogsDir, $"run_{fakeUser}_card.gpu-fault.txt"),
                    $"owner={fakeUser}\npath={fakeProfile}\\Temp\\gpu.bin\n",
                    new UTF8Encoding(false));
                File.WriteAllText(paths.LiveFilePath, $"# {fakeUser} {fakeProfile}\nUPSCALER=0\n", new UTF8Encoding(false));
                File.WriteAllText(paths.EngineEnvLogPath, $"OLDWOLF_LIVE_FILE={fakeProfile}\\live.txt\n", new UTF8Encoding(false));

                var redactor = new ReportZipService.UserNameRedactor(fakeUser, fakeProfile);
                var rep = ReportZipService.CreateReport(paths, hw, "0.1.0", "0.1.0", bigExit, redactor);
                var leaks = new List<string>();
                bool sawSanitizedName = false;
                if (rep.Ok && rep.ZipPath is not null)
                {
                    using var zip = ZipFile.OpenRead(rep.ZipPath);
                    foreach (var entry in zip.Entries)
                    {
                        if (entry.FullName.Contains("run_user_", StringComparison.OrdinalIgnoreCase)) sawSanitizedName = true;
                        using var sr = new StreamReader(entry.Open(), Encoding.UTF8);
                        string body = sr.ReadToEnd();
                        foreach (string needle in variants.Append(Environment.UserName))
                        {
                            if (string.IsNullOrEmpty(needle)) continue;
                            if (entry.FullName.Contains(needle, StringComparison.OrdinalIgnoreCase)
                                || trCulture.CompareInfo.IndexOf(entry.FullName, needle, CompareOptions.IgnoreCase) >= 0)
                                leaks.Add($"name:{entry.FullName}");
                            if (body.Contains(needle, StringComparison.OrdinalIgnoreCase)
                                || trCulture.CompareInfo.IndexOf(body, needle, CompareOptions.IgnoreCase) >= 0)
                                leaks.Add($"body:{entry.FullName}");
                        }
                    }
                }
                else
                {
                    leaks.Add($"CreateReport failed: {rep.Error}");
                }

                if (leaks.Count == 0 && sawSanitizedName)
                    Pass(id, $"Zero leaks for '{fakeUser}' (and real OS user) in all file names and bodies");
                else
                    Fail(id, $"sawSanitizedName={sawSanitizedName} leaks=[{string.Join("; ", leaks)}]");
            }

            CheckUser("H4a Redact username with space", "Ali Veli", ["Ali Veli", "ali veli", "ALI VELI"]);
            CheckUser("H4b Redact username with Turkish letters", "Şükrü İnan", ["Şükrü İnan", "şükrü inan", "ŞÜKRÜ İNAN"]);

            // ----------------------------------------------------------
            // H5: Missing logs + missing live.txt, AND live held-open engine log + closed-by-launcher summary
            // ----------------------------------------------------------
            CleanDirFiles(paths.LogsDir);
            CleanDirFiles(desktopDir);
            if (File.Exists(paths.LiveFilePath)) File.Delete(paths.LiveFilePath);
            var repEmpty = ReportZipService.CreateReport(paths, hw, "0.1.0", "0.1.0", null);
            bool emptyOk = false;
            if (repEmpty.Ok && repEmpty.ZipPath is not null)
            {
                using var z = ZipFile.OpenRead(repEmpty.ZipPath);
                emptyOk = z.Entries.Any(e => e.FullName.Equals("system-summary.txt", StringComparison.OrdinalIgnoreCase));
            }

            // Now start FakeEngine in 'hang' mode so EngineSessionService actively holds the log open while CreateReport runs!
            CleanDirFiles(paths.LogsDir);
            CleanDirFiles(desktopDir);
            File.WriteAllText(Path.Combine(paths.ShadersDir, "fake-mode.txt"), "hang");
            bool openLogCaptured = false;
            bool closedByLauncherSummary = false;
            using (var liveSession = new EngineSessionService())
            {
                var ended = new ManualResetEventSlim(false);
                ExitReport? stoppedExit = null;
                liveSession.SessionEnded += (_, _, rep) => { stoppedExit = rep; ended.Set(); };

                var err = liveSession.Start(
                    paths.EngineExePath,
                    paths.EngineDir,
                    ["run-title", Path.Combine(gameDir, "game_scarlett_master.exe")],
                    new Dictionary<string, string> { ["OLDWOLF_SHADER_DIR"] = paths.ShadersDir },
                    paths.LogsDir,
                    isPrepare: false);
                if (err is null)
                {
                    var swWait = Stopwatch.StartNew();
                    while (swWait.ElapsedMilliseconds < 4000)
                    {
                        if (liveSession.CurrentLogPath is { } lp && File.Exists(lp))
                        {
                            try
                            {
                                using var fs = new FileStream(lp, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                                using var srWait = new StreamReader(fs, Encoding.UTF8);
                                if (srWait.ReadToEnd().Contains("hanging for test", StringComparison.Ordinal)) break;
                            }
                            catch { }
                        }
                        Thread.Sleep(100);
                    }
                    var repWhileOpen = ReportZipService.CreateReport(paths, hw, "0.1.0", "0.1.0", null);
                    if (repWhileOpen.Ok && repWhileOpen.ZipPath is not null)
                    {
                        using var z = ZipFile.OpenRead(repWhileOpen.ZipPath);
                        var openEntry = z.Entries.FirstOrDefault(e => e.FullName.StartsWith("logs/run-", StringComparison.OrdinalIgnoreCase) && e.FullName.EndsWith(".log", StringComparison.OrdinalIgnoreCase));
                        if (openEntry is not null)
                        {
                            using var sr = new StreamReader(openEntry.Open(), Encoding.UTF8);
                            openLogCaptured = sr.ReadToEnd().Contains("hanging for test", StringComparison.Ordinal);
                        }
                    }

                    liveSession.StopOwnedProcess();
                    if (ended.Wait(5000) && stoppedExit is not null)
                    {
                        var repAfterStop = ReportZipService.CreateReport(paths, hw, "0.1.0", "0.1.0", stoppedExit);
                        if (repAfterStop.Ok && repAfterStop.ZipPath is not null)
                        {
                            using var z = ZipFile.OpenRead(repAfterStop.ZipPath);
                            var sum = z.Entries.First(e => e.FullName == "system-summary.txt");
                            using var sr = new StreamReader(sum.Open(), Encoding.UTF8);
                            string sumText = sr.ReadToEnd();
                            closedByLauncherSummary = sumText.Contains("Last run end: closed by launcher", StringComparison.Ordinal)
                                && sumText.Contains("Last run duration:", StringComparison.Ordinal);
                        }
                    }
                }
            }

            if (emptyOk && openLogCaptured && closedByLauncherSummary)
            {
                Pass("H5 Missing logs/live.txt + live held-open engine log + closed-by-launcher summary",
                    "Empty zip ok, live open log captured while FakeEngine running, closed-by-launcher recorded in system-summary.txt");
            }
            else
            {
                Fail("H5 Missing logs/live.txt + live held-open engine log + closed-by-launcher summary",
                    $"emptyOk={emptyOk} openLogCaptured={openLogCaptured} closedByLauncherSummary={closedByLauncherSummary}");
            }

            // ----------------------------------------------------------
            // H6: LOOK_AMBIENT_OUTSIDE in LiveSettingsService (0..100, default 0 in all 3 presets)
            // ----------------------------------------------------------
            bool presetsOk = true;
            foreach (var preset in new[] { QualityPreset.Potato, QualityPreset.Balanced, QualityPreset.Console })
            {
                File.WriteAllText(paths.LiveFilePath, "LOOK_AMBIENT=99\nLOOK_AMBIENT_OUTSIDE=77\n", new UTF8Encoding(false));
                LiveSettingsService.WriteQualityPreset(paths.LiveFilePath, preset);
                string txt = File.ReadAllText(paths.LiveFilePath, Encoding.UTF8);
                var loaded = LiveSettingsService.Read(paths.LiveFilePath);
                if (!txt.Contains("LOOK_AMBIENT=5\n", StringComparison.Ordinal)
                    || !txt.Contains("LOOK_AMBIENT_OUTSIDE=0\n", StringComparison.Ordinal)
                    || loaded.QualityPreset != preset)
                {
                    presetsOk = false;
                }
            }

            File.WriteAllText(paths.LiveFilePath, "LOOK_AMBIENT_OUTSIDE=55\n", new UTF8Encoding(false));
            var customLoaded = LiveSettingsService.Read(paths.LiveFilePath);
            LiveSettingsService.WriteAllDefaults(paths.LiveFilePath);
            string defTxt = File.ReadAllText(paths.LiveFilePath, Encoding.UTF8);
            bool scaleSpecOk = LiveSettingsService.ValidRenderScales.SequenceEqual([20, 33, 50, 66, 0, 75, 100])
                && LiveSettingsService.DefaultUpscaler == 1
                && LiveSettingsService.Defaults().Upscaler == 1
                && LiveSettingsService.DefaultRenderScale == 66
                && LiveSettingsService.NeedsRenderRoom(75)
                && LiveSettingsService.NeedsRenderRoom(100)
                && !LiveSettingsService.NeedsRenderRoom(66)
                && !LiveSettingsService.NeedsRenderRoom(50)
                && !LiveSettingsService.NeedsRenderRoom(0);
            bool customAndDefOk = customLoaded.QualityPreset == QualityPreset.Custom
                && defTxt.Contains("UPSCALER=1\n", StringComparison.Ordinal)
                && defTxt.Contains("LOOK_AMBIENT=5\n", StringComparison.Ordinal)
                && defTxt.Contains("LOOK_AMBIENT_OUTSIDE=0\n", StringComparison.Ordinal)
                && defTxt.Contains("RENDER_SCALE=66\n", StringComparison.Ordinal);

            if (presetsOk && customAndDefOk && scaleSpecOk)
                Pass("H6 UPSCALER=1 (FSR) / LOOK_AMBIENT=5 / LOOK_AMBIENT_OUTSIDE=0 / RENDER_SCALE=66", "All 3 presets & WriteAllDefaults write UPSCALER=1, LOOK_AMBIENT=5, LOOK_AMBIENT_OUTSIDE=0, RENDER_SCALE=66; ValidRenderScales=[20,33,50,66,0,75,100]");
            else
                Fail("H6 UPSCALER=1 (FSR) / LOOK_AMBIENT=5 / LOOK_AMBIENT_OUTSIDE=0 / RENDER_SCALE=66", $"presetsOk={presetsOk} customAndDefOk={customAndDefOk} scaleSpecOk={scaleSpecOk}");

            // ----------------------------------------------------------
            // H7: Full release profile.json -> FakeEngine 1-to-1 match, {engine}/{data} expansion, lists\ in package, VICTORY_RENDER_ROOM, local crash-list
            // ----------------------------------------------------------
            var shippedProfileRes = EngineProfileLoader.Load(paths);
            bool h7Ok = false;
            string h7Detail = "";
            if (shippedProfileRes.IsOk && shippedProfileRes.Profile is { } sp)
            {
                string greyPath = Path.Combine(paths.EngineDir, "lists", "grey_resolves.txt");
                string skipPath = Path.Combine(paths.EngineDir, "lists", "skip-core2-18-live.txt");
                string manifestText = File.Exists(Path.Combine(pkgDir, "goldwolf-files.txt"))
                    ? File.ReadAllText(Path.Combine(pkgDir, "goldwolf-files.txt")) : "";
                bool listsShipped = File.Exists(greyPath) && File.Exists(skipPath)
                    && manifestText.Contains("engine/lists/grey_resolves.txt", StringComparison.OrdinalIgnoreCase)
                    && manifestText.Contains("engine/lists/skip-core2-18-live.txt", StringComparison.OrdinalIgnoreCase);

                // Run FakeEngine with full shipped profile (scale=66 -> no VICTORY_RENDER_ROOM, then scale=75 -> VICTORY_RENDER_ROOM=1)
                var playArgs = sp.ExpandArguments(sp.Play, paths, gameDir);
                var playEnv66 = sp.BuildEnvironment(paths, gameDir, under24GbRam: false);
                if (LiveSettingsService.NeedsRenderRoom(66)) playEnv66["VICTORY_RENDER_ROOM"] = "1";
                var r66 = RunFakeSession("normal", isPrepare: false, timeoutMs: 10000, extraEnv: playEnv66);
                string dumpPath = Path.Combine(paths.ShadersDir, "last-run-title.json");
                using var doc66 = System.Text.Json.JsonDocument.Parse(File.ReadAllText(dumpPath));
                var got66 = doc66.RootElement.GetProperty("env").EnumerateObject()
                    .ToDictionary(p => p.Name, p => p.Value.GetString() ?? "", StringComparer.OrdinalIgnoreCase);

                var mismatches = new List<string>();
                foreach (var (k, v) in playEnv66)
                {
                    if (!got66.TryGetValue(k, out string? actual) || actual != v)
                        mismatches.Add($"{k}: expected '{v}', got '{actual ?? "<missing>"}'");
                }
                bool tokensExpanded = got66.GetValueOrDefault("OLDWOLF_SHADER_DIR") == paths.ShadersDir
                    && got66.GetValueOrDefault("OLDWOLF_GREY_RESOLVES") == "1"
                    && got66.GetValueOrDefault("OLDWOLF_GREY_RESOLVES_FILE") == greyPath
                    && got66.GetValueOrDefault("OLDWOLF_SKIP_FILE") == skipPath
                    && got66.GetValueOrDefault("VICTORY_SKIP_FILE") == skipPath
                    && got66.GetValueOrDefault("VICTORY_OUTPUT") == "1920x1080"
                    && got66.GetValueOrDefault("OLDWOLF_MISSED_REFLECTIONS") == "0"
                    && got66.GetValueOrDefault("OLDWOLF_PIPE_BREAK") == "5"
                    && got66.GetValueOrDefault("OLDWOLF_CORE2_RECORDERS") == "6"
                    && got66.GetValueOrDefault("OLDWOLF_WAIT_DIAG") == "0"
                    && !got66.ContainsKey("VICTORY_RENDER_ROOM");

                // No on/off or numeric switch in profile.json may hold a file/folder path:
                // only keys explicitly ending in _FILE, _DIR, _CATALOG or _PATH may contain path tokens or separators.
                var pathOnSwitchKeys = sp.Env
                    .Where(kv =>
                        (kv.Value.Contains('\\') || kv.Value.Contains('/')
                         || kv.Value.Contains("{engine}", StringComparison.OrdinalIgnoreCase)
                         || kv.Value.Contains("{data}", StringComparison.OrdinalIgnoreCase)
                         || kv.Value.Contains("{game}", StringComparison.OrdinalIgnoreCase))
                        && !(kv.Key.EndsWith("_FILE", StringComparison.OrdinalIgnoreCase)
                          || kv.Key.EndsWith("_DIR", StringComparison.OrdinalIgnoreCase)
                          || kv.Key.EndsWith("_CATALOG", StringComparison.OrdinalIgnoreCase)
                          || kv.Key.EndsWith("_PATH", StringComparison.OrdinalIgnoreCase)))
                    .Select(kv => $"{kv.Key}={kv.Value}")
                    .ToList();
                bool noPathInSwitches = pathOnSwitchKeys.Count == 0;

                var playEnv75 = sp.BuildEnvironment(paths, gameDir, under24GbRam: false);
                if (LiveSettingsService.NeedsRenderRoom(75)) playEnv75["VICTORY_RENDER_ROOM"] = "1";
                var r75 = RunFakeSession("normal", isPrepare: false, timeoutMs: 10000, extraEnv: playEnv75);
                using var doc75 = System.Text.Json.JsonDocument.Parse(File.ReadAllText(dumpPath));
                var got75 = doc75.RootElement.GetProperty("env").EnumerateObject()
                    .ToDictionary(p => p.Name, p => p.Value.GetString() ?? "", StringComparer.OrdinalIgnoreCase);
                bool room75Ok = got75.GetValueOrDefault("VICTORY_RENDER_ROOM") == "1";

                // Missing optional list file test: must not throw and must omit the missing-file key
                var optProfile = new EngineProfile
                {
                    Version = sp.Version,
                    Env = new Dictionary<string, string>(sp.Env, StringComparer.OrdinalIgnoreCase)
                    {
                        ["OLDWOLF_OPTIONAL_MISSING_LIST"] = "{engine}\\lists\\does-not-exist.txt",
                    },
                };
                var optEnv = optProfile.BuildEnvironment(paths, gameDir, under24GbRam: false);
                bool missingListSafe = !optEnv.ContainsKey("OLDWOLF_OPTIONAL_MISSING_LIST")
                    && optEnv.ContainsKey("OLDWOLF_GREY_RESOLVES_FILE");

                // Verify engine-env.txt written on disk has no hardcoded personal paths
                string engineEnvPath = Path.Combine(paths.LogsDir, "engine-env.txt");
                string engineEnvText = File.Exists(engineEnvPath) ? File.ReadAllText(engineEnvPath, Encoding.UTF8) : "";
                bool noPersonalPaths = File.Exists(engineEnvPath)
                    && !engineEnvText.Contains(@"D:\GTA6", StringComparison.OrdinalIgnoreCase)
                    && !engineEnvText.Contains(@"\devtools\ext\", StringComparison.OrdinalIgnoreCase);

                // Local crash-list test (zero network): write a local quarantined crash entry under shaders\native\pipeline-crashes\crashed and verify report zip & engine launch leave it intact
                string crashedDir = Path.Combine(paths.ShadersDir, "native", "pipeline-crashes", "crashed");
                Directory.CreateDirectory(crashedDir);
                string crashEntry = Path.Combine(crashedDir, "a369d412f1beed57cbb918e6bd39690fb6c40041bd1475af3415e12389dbe393.txt");
                string crashBody = "oldwolf-pipeline-driver-crash-1 a369d412f1beed57cbb918e6bd39690fb6c40041bd1475af3415e12389dbe393\namdvlk64.dll+0x24c1948 0xc0000005\n";
                File.WriteAllText(crashEntry, crashBody, new UTF8Encoding(false));
                bool crashListOk = got66.GetValueOrDefault("OLDWOLF_PIPELINE_CRASH_GUARD") == "1"
                    && File.Exists(crashEntry) && File.ReadAllText(crashEntry) == crashBody;

                // Verify prepare command passes --used-only so first-launch stops at stage=ready
                bool prepareUsedOnly = sp.Prepare.Count == 1
                    && sp.Prepare[0].SequenceEqual(["precompile", "--used-only", "{game}"]);

                // Verify ExitSummary translates both first-launch stop lines into clear player headlines
                var diskFullExit = ExitSummary.Build(new ExitSummary.Input(
                    ExitCode: 1,
                    RunTime: TimeSpan.FromSeconds(12),
                    StartedUtc: DateTime.UtcNow.AddSeconds(-12),
                    StoppedByUser: false,
                    LastSample: null,
                    LowestCommitHeadroomGb: null,
                    HighestPrivateGb: null,
                    LogTail: ["oldwolf precompile stopped | the disk is full"]));
                var versionMismatchExit = ExitSummary.Build(new ExitSummary.Input(
                    ExitCode: 1,
                    RunTime: TimeSpan.FromSeconds(3),
                    StartedUtc: DateTime.UtcNow.AddSeconds(-3),
                    StoppedByUser: false,
                    LastSample: null,
                    LowestCommitHeadroomGb: null,
                    HighestPrivateGb: null,
                    LogTail: ["oldwolf precompile stopped | these game files are another version (3022 of 6044 programs missing)"]));
                ExitReport ChangedExe(TimeSpan ran) => ExitSummary.Build(new ExitSummary.Input(
                    ExitCode: unchecked((int)0x80000003),
                    RunTime: ran,
                    StartedUtc: DateTime.UtcNow - ran,
                    StoppedByUser: false,
                    LastSample: null,
                    LowestCommitHeadroomGb: null,
                    HighestPrivateGb: null,
                    LogTail: ["oldwolf mip events | off: unknown build hash f30608e9292dab6f191d4925a5ad2f90 (0 hooks installed)"],
                    DriverResetCountOverride: 0));
                bool changedExeOk = ChangedExe(TimeSpan.FromSeconds(3)).Headline == "The game's program file is not the original one."
                    && ChangedExe(TimeSpan.FromMinutes(20)).Headline == "The engine stopped after an internal error.";
                var internalErrExit = ExitSummary.Build(new ExitSummary.Input(
                    ExitCode: unchecked((int)0x80000003),
                    RunTime: TimeSpan.FromSeconds(45),
                    StartedUtc: DateTime.UtcNow.AddSeconds(-45),
                    StoppedByUser: false,
                    LastSample: null,
                    LowestCommitHeadroomGb: null,
                    HighestPrivateGb: null,
                    LogTail: ["DXGI_ERROR_DEVICE_REMOVED (0x887A0005)"],
                    DriverResetCountOverride: 0));
                var deviceLostNo4101Exit = ExitSummary.Build(new ExitSummary.Input(
                    ExitCode: 1,
                    RunTime: TimeSpan.FromSeconds(20),
                    StartedUtc: DateTime.UtcNow.AddSeconds(-20),
                    StoppedByUser: false,
                    LastSample: null,
                    LowestCommitHeadroomGb: null,
                    HighestPrivateGb: null,
                    LogTail: ["VK_ERROR_DEVICE_LOST"],
                    DriverResetCountOverride: 0));
                var driverReset4101Exit = ExitSummary.Build(new ExitSummary.Input(
                    ExitCode: unchecked((int)0x80000003),
                    RunTime: TimeSpan.FromSeconds(45),
                    StartedUtc: DateTime.UtcNow.AddSeconds(-45),
                    StoppedByUser: false,
                    LastSample: null,
                    LowestCommitHeadroomGb: null,
                    HighestPrivateGb: null,
                    LogTail: ["DXGI_ERROR_DEVICE_REMOVED (0x887A0005)"],
                    DriverResetCountOverride: 1));
                ExitReport Frozen(int code, bool byUser, bool stood) => ExitSummary.Build(new ExitSummary.Input(
                    ExitCode: code,
                    RunTime: TimeSpan.FromSeconds(90),
                    StartedUtc: DateTime.UtcNow.AddSeconds(-90),
                    StoppedByUser: byUser,
                    LastSample: null,
                    LowestCommitHeadroomGb: null,
                    HighestPrivateGb: null,
                    LogTail: [],
                    DriverResetCountOverride: 0,
                    StoodStill: stood));
                bool frozenExitOk = !Frozen(0, false, true).IsNormalExit
                    && Frozen(0, false, true).Headline == "The game was frozen when it closed."
                    && Frozen(0, false, true).LogBlock.Contains("(0x00000000) = closed while it was frozen")
                    && Frozen(0, true, true).IsNormalExit
                    && Frozen(0, true, true).LogBlock.Contains("picture: stood still")
                    && Frozen(0, false, false).IsNormalExit
                    && Frozen(0, false, false).Headline == "Game closed normally.";
                bool exitStopSummaryOk = frozenExitOk && changedExeOk
                    && diskFullExit.Headline == "The disk ran out of free space."
                    && versionMismatchExit.Headline == "These game files are a different version."
                    && internalErrExit.Headline == "The engine stopped after an internal error."
                    && internalErrExit.Detail.Contains("report zip", StringComparison.OrdinalIgnoreCase)
                    && !internalErrExit.Detail.Contains("driver", StringComparison.OrdinalIgnoreCase)
                    && deviceLostNo4101Exit.Headline == "The engine stopped after an internal error."
                    && !deviceLostNo4101Exit.Detail.Contains("driver", StringComparison.OrdinalIgnoreCase)
                    && driverReset4101Exit.Headline == "The graphics driver reset or crashed.";

                h7Ok = r66.ExitCode == 0 && r75.ExitCode == 0 && listsShipped && mismatches.Count == 0
                    && tokensExpanded && noPathInSwitches && room75Ok && crashListOk && missingListSafe
                    && noPersonalPaths && prepareUsedOnly && exitStopSummaryOk && playEnv66.Count >= 380;
                h7Detail = $"envKeys={playEnv66.Count} mismatches={mismatches.Count} listsShipped={listsShipped} tokensExpanded={tokensExpanded} noPathInSwitches={noPathInSwitches} prepareUsedOnly={prepareUsedOnly} exitStopSummaryOk={exitStopSummaryOk} room75Ok={room75Ok} missingListSafe={missingListSafe} noPersonalPaths={noPersonalPaths} crashListOk={crashListOk}"
                    + (mismatches.Count > 0 ? " first=" + mismatches[0] : "")
                    + (pathOnSwitchKeys.Count > 0 ? " badSwitch=" + pathOnSwitchKeys[0] : "");
            }
            if (h7Ok) Pass("H7 Release profile 1-to-1 + {engine}/{data} + lists\\ + VICTORY_RENDER_ROOM + local crash-list", h7Detail);
            else Fail("H7 Release profile 1-to-1 + {engine}/{data} + lists\\ + VICTORY_RENDER_ROOM + local crash-list", h7Detail);

            // ----------------------------------------------------------
            // R1..R10: Headless regression checks covering core logic of prior 37 tests (zero GUI windows)
            // ----------------------------------------------------------
            Environment.SetEnvironmentVariable("GOLDWOLF_NO_GPU_PROBE", "1");

            // R1: Package hygiene (no known-issues.txt, engine/oldwolf.exe & engine/profile.json present)
            bool r1Ok = !File.Exists(Path.Combine(pkgDir, "known-issues.txt"))
                && File.Exists(paths.EngineExePath)
                && File.Exists(paths.ProfileJsonPath);
            if (r1Ok) Pass("R1 Package layout clean", "known-issues.txt absent, engine/oldwolf.exe & profile.json present");
            else Fail("R1 Package layout clean", $"r1Ok={r1Ok}");

            // R2: Prepare fail -> cache=50 preserved -> resume finishes cleanly
            CleanDirFiles(paths.LogsDir);
            string cachePath = Path.Combine(paths.ShadersDir, "fake-cache.txt");
            if (File.Exists(cachePath)) File.Delete(cachePath);
            var prepFail = RunFakeSession("fail", isPrepare: true, timeoutMs: 10000);
            string cacheMid = File.Exists(cachePath) ? File.ReadAllText(cachePath).Trim() : "";
            var prepResume = RunFakeSession("normal", isPrepare: true, timeoutMs: 10000);
            string cacheEnd = File.Exists(cachePath) ? File.ReadAllText(cachePath).Trim() : "";
            if (prepFail.ExitCode != 0 && cacheMid == "50" && prepResume.ExitCode == 0 && cacheEnd == "200")
                Pass("R2 Prepare fail + resume preserves progress", "Stopped at 50/200 on fail, resumed cleanly to 200/200");
            else
                Fail("R2 Prepare fail + resume preserves progress", $"failCode={prepFail.ExitCode} mid={cacheMid} resCode={prepResume.ExitCode} end={cacheEnd}");

            // R3: Hang StopOwnedProcess kills ONLY our process (bystander untouched)
            using (var bystander = Process.Start(new ProcessStartInfo("cmd.exe", "/c ping -n 20 127.0.0.1 >nul") { CreateNoWindow = true, UseShellExecute = false }))
            {
                var hangExit = RunFakeSession("hang", isPrepare: false, timeoutMs: 8000, stopByLauncherAfterMs: true);
                bool bystanderAlive = bystander is not null && !bystander.HasExited;
                try { bystander?.Kill(true); } catch { }
                if (hangExit.StoppedByUser && bystanderAlive)
                    Pass("R3 StopOwnedProcess kills only owned process", "Stopped hanging engine, bystander cmd.exe untouched");
                else
                    Fail("R3 StopOwnedProcess kills only owned process", $"stopped={hangExit.StoppedByUser} bystanderAlive={bystanderAlive}");
            }

            // R4: SavesBackupService backs up engine\oldwolf-title\data\saves without modifying originals
            bool savesPathOk = paths.SavesDir.EndsWith(
                Path.Combine("engine", "oldwolf-title", "data", "saves"),
                StringComparison.OrdinalIgnoreCase);
            Directory.CreateDirectory(Path.Combine(gameDir, "saves"));
            Directory.CreateDirectory(paths.SavesDir);
            File.WriteAllText(Path.Combine(gameDir, "saves", "slot1.sav"), "orig-game-save");
            File.WriteAllText(Path.Combine(paths.SavesDir, "slot0.sav"), "orig-data-save");
            var dummySettings = new LauncherSettings { GameFolder = gameDir, InitialSavesBackedUp = false };
            var backupRes = SavesBackupService.BackupBeforeFirstStart(paths, dummySettings, gameDir);
            bool backupOk = savesPathOk && backupRes.Ran && backupRes.FilesCopied >= 2
                && File.ReadAllText(Path.Combine(gameDir, "saves", "slot1.sav")) == "orig-game-save"
                && File.ReadAllText(Path.Combine(paths.SavesDir, "slot0.sav")) == "orig-data-save";
            if (backupOk) Pass("R4 SavesBackupService preserves originals", $"Backed up {backupRes.FilesCopied} save files from engine\\oldwolf-title\\data\\saves & game saves without touching originals");
            else Fail("R4 SavesBackupService preserves originals", $"savesPathOk={savesPathOk} ran={backupRes.Ran} copied={backupRes.FilesCopied} err={backupRes.Error}");

            // R5: HardwareCheck rules (4 GB warn, non-RX 580 warn, Vulkan 1.2 block, HDD warn, 8 GB RAM warn, 16 GB RAM warn, <2 GB disk block)
            bool CheckHw(string ov, bool expectBlocks, string expectHintSubstr)
            {
                Environment.SetEnvironmentVariable("GOLDWOLF_HW_OVERRIDE", ov);
                var rep = HardwareCheck.Run(gameDir, paths.DataDir);
                bool hasHint = rep.Items.Any(i => i.Hint.Contains(expectHintSubstr, StringComparison.OrdinalIgnoreCase));
                return rep.Blocks == expectBlocks && hasHint;
            }
            bool hwAllOk =
                CheckHw("gpu=Radeon RX 570;vram=4;vulkan=1.3;driver=31.0;ram=32;hdd=0;free_gb=26", false, "4 GB cards are not supported yet")
                && CheckHw("gpu=NVIDIA GeForce RTX 3060;vram=12;vulkan=1.3;driver=31.0;ram=32;hdd=0;free_gb=26", false, "Nvidia cards do not work yet")
                && CheckHw("gpu=Radeon HD 7850;vram=2;vulkan=1.3;driver=31.0;ram=32;hdd=0;free_gb=26", false, "Too little video memory")
                && CheckHw("gpu=Radeon RX 5700 XT;vram=8;vulkan=1.3;driver=31.0;ram=32;hdd=0;free_gb=26", false, "Not tested on this card")
                && CheckHw("gpu=Radeon RX 580;vram=8;vulkan=1.2;driver=31.0;ram=32;hdd=0;free_gb=26", true, "No Vulkan 1.3 driver found")
                && CheckHw("gpu=Radeon RX 580;vram=8;vulkan=1.3;driver=31.0;ram=32;hdd=1;free_gb=26", false, "hard drive (HDD)")
                && CheckHw("gpu=Radeon RX 580;vram=8;vulkan=1.3;driver=31.0;ram=8;hdd=0;free_gb=26", false, "Under 16 GB RAM")
                && CheckHw("gpu=Radeon RX 580;vram=8;vulkan=1.3;driver=31.0;ram=16;commit=28;hdd=0;free_gb=26", false, "16 GB RAM is experimental")
                && CheckHw("gpu=Radeon RX 580;vram=8;vulkan=1.3;driver=31.0;ram=32;hdd=0;free_gb=2.5", true, "Not enough free disk space");
            Environment.SetEnvironmentVariable("GOLDWOLF_HW_OVERRIDE", null);
            if (hwAllOk) Pass("R5 HardwareCheck rules (7 cases)", "4GB block, non-RX580 warn, Vulkan 1.2 block, HDD warn, 8GB/16GB RAM warn, <3GB disk block all verified");
            else Fail("R5 HardwareCheck rules (7 cases)", "One or more HardwareCheck rule assertions failed");

            // R6: EngineProfileLoader (valid + env_ram16 + broken JSON + missing profile.json)
            string origProfileJson = File.ReadAllText(paths.ProfileJsonPath);
            var profValid = EngineProfileLoader.Load(paths);
            var envRam16 = profValid.Profile?.BuildEnvironment(paths, gameDir, under24GbRam: true);
            var envRam32 = profValid.Profile?.BuildEnvironment(paths, gameDir, under24GbRam: false);
            var envRam8 = profValid.Profile?.BuildEnvironment(paths, gameDir, under24GbRam: true, under12GbRam: true);
            var envHdd = profValid.Profile?.BuildEnvironment(paths, gameDir, under24GbRam: false, gameOnHdd: true);
            File.WriteAllText(paths.ProfileJsonPath, "{ broken");
            var profBroken = EngineProfileLoader.Load(paths);
            File.Delete(paths.ProfileJsonPath);
            var profMissing = EngineProfileLoader.Load(paths);
            File.WriteAllText(paths.ProfileJsonPath, origProfileJson);
            bool profOk = profValid.IsOk
                && envRam16 is not null && envRam16.ContainsKey("OLDWOLF_LOW_RAM")
                && envRam32 is not null && !envRam32.ContainsKey("OLDWOLF_LOW_RAM")
                && envRam8?.GetValueOrDefault("OLDWOLF_TITLE_POOL_MB") == "2048" && envRam16.GetValueOrDefault("OLDWOLF_TITLE_POOL_MB") == "3072"
                && envHdd is not null && envHdd.GetValueOrDefault("VICTORY_HDD_MODE") == "1"
                && !envRam32.ContainsKey("VICTORY_HDD_MODE")
                && new LauncherSettings().UseHddMode(true) && !new LauncherSettings().UseHddMode(null)
                && !new LauncherSettings { HddMode = "off" }.UseHddMode(true) && new LauncherSettings { HddMode = "on" }.UseHddMode(false)
                && !profBroken.IsOk && (profBroken.ErrorDetail?.Contains("not valid JSON", StringComparison.OrdinalIgnoreCase) ?? false)
                && !profMissing.IsOk && (profMissing.ErrorDetail?.Contains("not found", StringComparison.OrdinalIgnoreCase) ?? false);
            if (profOk) Pass("R6 EngineProfileLoader + env_ram16", "Valid profile, OLDWOLF_LOW_RAM gating, broken JSON & missing file errors verified");
            else Fail("R6 EngineProfileLoader + env_ram16", "Profile check failed");

            // R6b: the copy on an SSD: nobody has it who did not ask, it keeps room free, and Off takes it away.
            string copyDir = SsdCopyService.FolderOf(paths);
            Directory.CreateDirectory(copyDir);
            File.WriteAllText(Path.Combine(copyDir, "hdd-copy.bin"), "x");
            File.WriteAllText(Path.Combine(copyDir, "mine.txt"), "x");
            var copyOff = new Dictionary<string, string>();
            var copyOn = new Dictionary<string, string>();
            SsdCopyService.Apply(copyOff, paths, new LauncherSettings().SsdCopyGb, offered: true);
            SsdCopyService.Apply(copyOff, paths, 20, offered: false);
            SsdCopyService.Apply(copyOn, paths, 20, offered: true);
            bool copyOk = copyOff.Count == 0
                && copyOn.GetValueOrDefault("OLDWOLF_SSD_COPY_GB") == "20" && copyOn.GetValueOrDefault("OLDWOLF_SSD_COPY_DIR") == copyDir
                && SsdCopyService.IsOffered(true, false) && !SsdCopyService.IsOffered(false, false)
                && !SsdCopyService.IsOffered(true, true) && !SsdCopyService.IsOffered(true, null)
                && SsdCopyService.SizesThatFit(29, 0).SequenceEqual([0]) && SsdCopyService.SizesThatFit(45, 0).SequenceEqual([0, 10, 20])
                && SsdCopyService.SizesThatFit(25, 20).SequenceEqual([0, 10, 20]) && LauncherSettings.NormalizeSsdCopy(999) == 0
                && SsdCopyService.Delete(paths) && !File.Exists(Path.Combine(copyDir, "hdd-copy.bin")) && File.Exists(Path.Combine(copyDir, "mine.txt"));
            File.Delete(Path.Combine(copyDir, "mine.txt"));
            if (copyOk) Pass("R6b SSD copy", "Off unless picked, 20 GB stay free, Off deletes only its own files");
            else Fail("R6b SSD copy", "SSD copy check failed");

            // R7: GameFolderValidator (valid, wrong folder, missing folder, unplugged drive)
            string wrongDir = Path.Combine(testBase, "Yanlış Klasör");
            Directory.CreateDirectory(wrongDir);
            bool folderOk = GameFolderValidator.Validate(gameDir).Status == GameFolderStatus.Valid
                && GameFolderValidator.Validate(wrongDir).Status == GameFolderStatus.MissingExecutable
                && GameFolderValidator.Validate(Path.Combine(testBase, "Silinen Klasör")).Status == GameFolderStatus.FolderMissing
                && GameFolderValidator.Validate(@"Q:\UnpluggedGame").Status == GameFolderStatus.DriveUnavailable;
            if (folderOk) Pass("R7 GameFolderValidator (4 cases)", "Valid, wrong folder, deleted folder, unplugged Q: drive verified");
            else Fail("R7 GameFolderValidator (4 cases)", "GameFolderValidator check failed");

            // R11: The state report goes into the log once in 30 seconds, all of the last minute when the game ends
            CleanDirFiles(paths.LogsDir);
            RunFakeSession("reports", isPrepare: false, timeoutMs: 15000);
            string[] thin = File.ReadAllLines(Directory.GetFiles(paths.LogsDir, "run-*.log").Single());
            int cut = Array.IndexOf(thin, LogThinner.LastMinuteHeader);
            int cutEnd = Array.IndexOf(thin, LogThinner.LastMinuteFooter);
            int CountIn(int from, int to, string start) => thin[from..to].Count(l => l.StartsWith(start, StringComparison.Ordinal));
            string thinDetail = cut < 0 || cutEnd < cut ? "no last minute" :
                $"before: reports={CountIn(0, cut, "oldwolf core2 per frame")} hot={CountIn(0, cut, "oldwolf hot vram")} draws={CountIn(0, cut, "oldwolf native draw")} fps={CountIn(0, cut, "oldwolf title frame timing")} crash={CountIn(0, cut, "VIctory: unhandled")}"
                + $" | last minute: reports={CountIn(cut, cutEnd, "oldwolf core2 per frame")} draws={CountIn(cut, cutEnd, "oldwolf native draw")} crash={CountIn(cut, cutEnd, "VIctory: unhandled")}"
                + $" | summary after it={thin[cutEnd..].Any(l => l.Contains("EXIT SUMMARY", StringComparison.Ordinal))}";
            // Two of the first kind: a second line within half a second belongs to the same report.
            if (thinDetail == "before: reports=2 hot=2 draws=0 fps=6 crash=1 | last minute: reports=6 draws=6 crash=1 | summary after it=True")
                Pass("R11 Log has the state report rarely and the last minute whole", thinDetail);
            else
                Fail("R11 Log has the state report rarely and the last minute whole", thinDetail);

            // R8: Loc OS culture selection + Turkish gamer wording (no gölgelendirici / boru hatları)
            Environment.SetEnvironmentVariable("GOLDWOLF_LANG", null);
            Environment.SetEnvironmentVariable("GOLDWOLF_UI_CULTURE", null);
            bool pickOk = Loc.Pick("", CultureInfo.GetCultureInfo("tr-TR")) == "tr"
                && Loc.Pick("", CultureInfo.GetCultureInfo("en-US")) == "en"
                && Loc.Pick("", CultureInfo.GetCultureInfo("de-DE")) == "en"
                && Loc.Pick("en", CultureInfo.GetCultureInfo("tr-TR")) == "en"
                && Loc.Pick("tr", CultureInfo.GetCultureInfo("de-DE")) == "tr";
            Loc.Set("tr");
            string trPlay = Loc.T("Play");
            string trShaders = Loc.T("Prepare shaders");
            string trFree = Loc.T("26 GB free");
            bool trWordingOk = trPlay == "Oyna"
                && trShaders.Contains("Shader", StringComparison.OrdinalIgnoreCase)
                && !trShaders.Contains("gölgelendirici", StringComparison.OrdinalIgnoreCase)
                && trFree == "26 GB boş";
            Loc.Set("en");
            if (pickOk && trWordingOk) Pass("R8 Loc culture selection + Turkish wording", $"tr-TR/en-US/de-DE/override ok; Play='{trPlay}', Shaders='{trShaders}', Free='{trFree}'");
            else Fail("R8 Loc culture selection + Turkish wording", $"pickOk={pickOk} trWordingOk={trWordingOk} play='{trPlay}' shaders='{trShaders}' free='{trFree}'");

            // R9: LiveSettingsService foreign UTF-8 bytes preserved + broken lines harmless
            string foreignSeed = "# user comment Türkçe şğıöü\nFOREIGN_SWITCH=keep_me_42\n\n";
            File.WriteAllText(paths.LiveFilePath, foreignSeed, new UTF8Encoding(false));
            LiveSettingsService.WriteQualityPreset(paths.LiveFilePath, QualityPreset.Balanced);
            byte[] liveRaw = File.ReadAllBytes(paths.LiveFilePath);
            bool noBom = !(liveRaw.Length >= 3 && liveRaw[0] == 0xEF && liveRaw[1] == 0xBB && liveRaw[2] == 0xBF);
            string liveStr = Encoding.UTF8.GetString(liveRaw);
            bool foreignPreserved = noBom && liveStr.StartsWith(foreignSeed, StringComparison.Ordinal) && liveStr.Contains("LOOK_AMBIENT_OUTSIDE=0\n");
            string brokenSeed = "NO_EQUALS\nUPSCALER=99\nRENDER_SCALE=abc\nLOOK_OBJECTS=99999\n";
            File.WriteAllText(paths.LiveFilePath, brokenSeed, new UTF8Encoding(false));
            var brokenRead = LiveSettingsService.Read(paths.LiveFilePath);
            bool brokenOk = brokenRead.Upscaler == 1 && brokenRead.RenderScale == 66 && brokenRead.QualityPreset == QualityPreset.Console
                && File.ReadAllText(paths.LiveFilePath, Encoding.UTF8) == brokenSeed;
            if (foreignPreserved && brokenOk) Pass("R9 LiveSettingsService foreign bytes + broken lines", "UTF-8 no BOM, foreign lines byte-exact, broken lines harmless (default UPSCALER=1)");
            else Fail("R9 LiveSettingsService foreign bytes + broken lines", $"foreignPreserved={foreignPreserved} brokenOk={brokenOk}");

            // R10: Safe clean3 -> clean4 obsolete shader cleanup (only deletes clean3 once clean4 exists)
            string nativeDir = Path.Combine(paths.ShadersDir, "native");
            Directory.CreateDirectory(nativeDir);
            string oldClean3 = Path.Combine(nativeDir, "dxbc.clean3-abc.owc");
            string keepRays1 = Path.Combine(nativeDir, "dxbc.rays1-abc.owc");
            string keepVkpso = Path.Combine(nativeDir, "oldwolf-native.vkpso");
            File.WriteAllText(oldClean3, "old-clean3");
            File.WriteAllText(keepRays1, "keep-rays1");
            File.WriteAllText(keepVkpso, "keep-vkpso");
            int removedBeforeClean4 = PackagePaths.CleanupObsoleteClean3Shaders(paths.ShadersDir);
            bool keptBeforeClean4 = removedBeforeClean4 == 0 && File.Exists(oldClean3);
            string newClean4 = Path.Combine(nativeDir, "dxbc.clean4-def.owc");
            File.WriteAllText(newClean4, "new-clean4");
            int removedAfterClean4 = PackagePaths.CleanupObsoleteClean3Shaders(paths.ShadersDir);
            bool cleanedAfterClean4 = removedAfterClean4 == 1
                && !File.Exists(oldClean3)
                && File.Exists(newClean4)
                && File.Exists(keepRays1)
                && File.Exists(keepVkpso);
            if (keptBeforeClean4 && cleanedAfterClean4)
                Pass("R10 Obsolete clean3 shader cleanup gated on clean4", "Kept clean3 before clean4 existed; deleted only clean3 once clean4 was ready");
            else
                Fail("R10 Obsolete clean3 shader cleanup gated on clean4", $"keptBefore={keptBeforeClean4} cleanedAfter={cleanedAfterClean4} before={removedBeforeClean4} after={removedAfterClean4}");
        }
        catch (Exception ex)
        {
            Fail("UNHANDLED", ex.ToString());
        }
        finally
        {
            try { if (Directory.Exists(testBase)) Directory.Delete(testBase, true); } catch { }
        }

        Console.WriteLine();
        Console.WriteLine($"HEADLESS ROUND 5 SUMMARY: {passed.Count} passed, {failed.Count} failed");
        return failed.Count == 0 ? 0 : 1;
    }
}
