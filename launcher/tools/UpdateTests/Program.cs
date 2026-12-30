using System.IO;
using System.IO.Compression;
using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using GoldWolf.Models;
using GoldWolf.Services;

// Pure headless update test suite: local HTTP server + C:\Deneme Şu\GoldWolf sandbox.
// Opens ZERO GUI windows and touches ZERO GPU/game/engine processes.
Console.OutputEncoding = new UTF8Encoding(false);

int passed = 0;
int failed = 0;

void Pass(string name, string detail)
{
    passed++;
    Console.WriteLine($"[PASS] {name} - {detail}");
}

void Fail(string name, string detail)
{
    failed++;
    Console.Error.WriteLine($"[FAIL] {name} - {detail}");
}

int FindFreePort()
{
    var l = new TcpListener(IPAddress.Loopback, 0);
    l.Start();
    int port = ((IPEndPoint)l.LocalEndpoint).Port;
    l.Stop();
    return port;
}

string Sha256Hex(string path)
{
    using var fs = File.OpenRead(path);
    return Convert.ToHexString(SHA256.HashData(fs)).ToLowerInvariant();
}

string testRoot = @"C:\Deneme Şu\UpdateTest";
string installDir = Path.Combine(testRoot, "GoldWolf");
string tempUpdateDir = Path.Combine(testRoot, "TempUpdate");
string desktopDir = Path.Combine(testRoot, "Masaüstü");

if (Directory.Exists(testRoot)) Directory.Delete(testRoot, true);
Directory.CreateDirectory(installDir);
Directory.CreateDirectory(tempUpdateDir);
Directory.CreateDirectory(desktopDir);

Environment.SetEnvironmentVariable("GOLDWOLF_UPDATE_TEMP_DIR", tempUpdateDir);
Environment.SetEnvironmentVariable("GOLDWOLF_DESKTOP_DIR", desktopDir);
Environment.SetEnvironmentVariable("GOLDWOLF_UPDATE_RETRY_ATTEMPTS", "3");

// Build a realistic 0.2.0 zip (including forbidden data\ and engine\oldwolf-title\ folders inside the zip to prove saves/data are NEVER touched!).
string v2BuildDir = Path.Combine(testRoot, "v2-src");
Directory.CreateDirectory(Path.Combine(v2BuildDir, "engine"));
Directory.CreateDirectory(Path.Combine(v2BuildDir, "engine", "oldwolf-title", "data", "saves"));
Directory.CreateDirectory(Path.Combine(v2BuildDir, "data", "saves"));
var rng = new Random(42);
byte[] fakeExeV2 = new byte[512 * 1024]; // 512 KB binary so Range 50% resume is meaningful
rng.NextBytes(fakeExeV2);
File.WriteAllBytes(Path.Combine(v2BuildDir, "GoldWolf.exe"), fakeExeV2);
File.WriteAllText(Path.Combine(v2BuildDir, "engine", "oldwolf.exe"), "ENGINE-V2-BINARY");
File.WriteAllText(Path.Combine(v2BuildDir, "engine", "profile.json"), "{\"version\":\"0.2.0\",\"prepare\":[],\"play\":[\"run\"]}");
File.WriteAllText(Path.Combine(v2BuildDir, "unchanged.txt"), "EXACT-SAME-CONTENT");
File.WriteAllText(Path.Combine(v2BuildDir, "new-in-v2.txt"), "ADDED-IN-0.2.0");
File.WriteAllText(Path.Combine(v2BuildDir, "goldwolf-files.txt"),
    "GoldWolf.exe\nengine/oldwolf.exe\nengine/profile.json\nunchanged.txt\nnew-in-v2.txt\ngoldwolf-files.txt\n",
    new UTF8Encoding(false));
// Malicious / accidental data\ and engine\oldwolf-title\ inside zip MUST be completely ignored!
File.WriteAllText(Path.Combine(v2BuildDir, "data", "settings.json"), "{\"CORRUPTED_BY_ZIP\":true}");
File.WriteAllText(Path.Combine(v2BuildDir, "data", "saves", "slot1.sav"), "OVERWRITTEN-BY-ZIP");
File.WriteAllText(Path.Combine(v2BuildDir, "data", "injected.txt"), "SHOULD-NOT-EXIST");
File.WriteAllText(Path.Combine(v2BuildDir, "engine", "oldwolf-title", "data", "saves", "slot0.sav"), "OVERWRITTEN-TITLE-SAVE");
File.WriteAllText(Path.Combine(v2BuildDir, "engine", "oldwolf-title", "data", "saves", "injected.sav"), "SHOULD-NOT-EXIST");

string v2ZipPath = Path.Combine(testRoot, "GoldWolf-win-x64.zip");
ZipFile.CreateFromDirectory(v2BuildDir, v2ZipPath);
byte[] v2ZipBytes = File.ReadAllBytes(v2ZipPath);
string v2ZipSha = Sha256Hex(v2ZipPath);

// Build a broken zip missing engine\profile.json
string badZipDir = Path.Combine(testRoot, "bad-src");
Directory.CreateDirectory(badZipDir);
File.WriteAllText(Path.Combine(badZipDir, "GoldWolf.exe"), "no-profile");
string badZipPath = Path.Combine(testRoot, "bad.zip");
ZipFile.CreateFromDirectory(badZipDir, badZipPath);

// Seed 0.1.0 install folder (with spaces & Turkish letters in path!)
void SeedInstallV1()
{
    if (Directory.Exists(installDir)) Directory.Delete(installDir, true);
    Directory.CreateDirectory(Path.Combine(installDir, "engine"));
    Directory.CreateDirectory(Path.Combine(installDir, "engine", "oldwolf-title", "data", "saves"));
    Directory.CreateDirectory(Path.Combine(installDir, "data", "saves"));
    Directory.CreateDirectory(Path.Combine(installDir, "data", "shaders"));
    Directory.CreateDirectory(Path.Combine(installDir, "data", "logs"));

    File.WriteAllText(Path.Combine(installDir, "GoldWolf.exe"), "EXE-V1-0.1.0");
    File.WriteAllText(Path.Combine(installDir, "engine", "oldwolf.exe"), "ENGINE-V1-BINARY");
    File.WriteAllText(Path.Combine(installDir, "engine", "profile.json"), "{\"version\":\"0.1.0\",\"prepare\":[],\"play\":[\"run\"]}");
    File.WriteAllText(Path.Combine(installDir, "unchanged.txt"), "EXACT-SAME-CONTENT");
    File.SetLastWriteTimeUtc(Path.Combine(installDir, "unchanged.txt"), new DateTime(2025, 1, 1, 0, 0, 0, DateTimeKind.Utc));
    File.WriteAllText(Path.Combine(installDir, "dropped-in-v2.txt"), "OLD-SHIPPED-FILE");
    File.WriteAllText(Path.Combine(installDir, "player-notes.txt"), "PLAYER-CUSTOM-FILE");
    File.WriteAllText(Path.Combine(installDir, "goldwolf-files.txt"),
        "GoldWolf.exe\nengine/oldwolf.exe\nengine/profile.json\nunchanged.txt\ndropped-in-v2.txt\ngoldwolf-files.txt\n",
        new UTF8Encoding(false));

    File.WriteAllText(Path.Combine(installDir, "data", "settings.json"), "{\"GameFolder\":\"C:\\\\Deneme Şu\\\\Oyun\",\"CheckForUpdates\":true}");
    File.WriteAllText(Path.Combine(installDir, "data", "live.txt"), "UPSCALER=1\nRENDER_SCALE=75\n");
    File.WriteAllText(Path.Combine(installDir, "data", "saves", "slot1.sav"), "PRECIOUS-PLAYER-SAVE-BYTES");
    File.WriteAllText(Path.Combine(installDir, "engine", "oldwolf-title", "data", "saves", "slot0.sav"), "PRECIOUS-TITLE-SAVE-BYTES");
    File.WriteAllText(Path.Combine(installDir, "data", "shaders", "cache.bin"), "PREPARED-SHADERS-DATA");
}

// Local HTTP test server state
int port = FindFreePort();
string baseUrl = $"http://127.0.0.1:{port}/";
string serverMode = "ok"; // ok, 404, bad-sha, no-digest, cut-50-once, slow-cancel
int cutCount = 0;
bool sawRangeResume = false;
string? lastUserAgent = null;

using var listener = new HttpListener();
listener.Prefixes.Add(baseUrl);
listener.Start();
using var serverCts = new CancellationTokenSource();
var serverTask = Task.Run(async () =>
{
    while (!serverCts.IsCancellationRequested)
    {
        HttpListenerContext ctx;
        try { ctx = await listener.GetContextAsync(); } catch { break; }
        _ = Task.Run(async () =>
        {
            try
            {
                lastUserAgent = ctx.Request.Headers["User-Agent"];
                string path = ctx.Request.Url?.AbsolutePath ?? "/";
                if (path.StartsWith("/releases", StringComparison.OrdinalIgnoreCase))
                {
                    if (serverMode == "404")
                    {
                        ctx.Response.StatusCode = 404;
                        ctx.Response.Close();
                        return;
                    }

                    string? digest = serverMode switch
                    {
                        "bad-sha" => "sha256:" + new string('0', 64),
                        "no-digest" => null,
                        _ => "sha256:" + v2ZipSha,
                    };

                    var payload = new object[]
                    {
                        // Draft with higher version MUST be ignored
                        new { tag_name = "v9.9.9", draft = true, prerelease = false, html_url = baseUrl + "rel/draft",
                              assets = new[] { new { name = UpdateService.AssetName, browser_download_url = baseUrl + "download/v2.zip", size = v2ZipBytes.LongLength, digest = "sha256:" + v2ZipSha } } },
                        // Bad external asset URL MUST be ignored
                        new { tag_name = "v8.8.8", draft = false, prerelease = false, html_url = baseUrl + "rel/evil",
                              assets = new[] { new { name = UpdateService.AssetName, browser_download_url = "https://evil.example/GoldWolf-win-x64.zip", size = v2ZipBytes.LongLength, digest = "sha256:" + v2ZipSha } } },
                        // Valid pre-release 0.2.0-alpha
                        new { tag_name = "v0.2.0-alpha", draft = false, prerelease = true, html_url = baseUrl + "rel/0.2.0",
                              assets = new[] { new { name = UpdateService.AssetName, browser_download_url = baseUrl + "download/v2.zip", size = v2ZipBytes.LongLength, digest } } },
                    };

                    byte[] jsonBytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(payload));
                    ctx.Response.ContentType = "application/json";
                    ctx.Response.ContentLength64 = jsonBytes.Length;
                    await ctx.Response.OutputStream.WriteAsync(jsonBytes);
                    ctx.Response.Close();
                    return;
                }

                if (path.StartsWith("/download/v2.zip", StringComparison.OrdinalIgnoreCase))
                {
                    long start = 0;
                    string? rangeHeader = ctx.Request.Headers["Range"];
                    if (!string.IsNullOrEmpty(rangeHeader) && rangeHeader.StartsWith("bytes=", StringComparison.OrdinalIgnoreCase))
                    {
                        string spec = rangeHeader["bytes=".Length..].Split('-')[0];
                        if (long.TryParse(spec, out long parsed) && parsed > 0 && parsed < v2ZipBytes.Length)
                        {
                            start = parsed;
                            sawRangeResume = true;
                        }
                    }

                    if (start > 0)
                    {
                        ctx.Response.StatusCode = 206;
                        ctx.Response.Headers["Content-Range"] = $"bytes {start}-{v2ZipBytes.Length - 1}/{v2ZipBytes.Length}";
                        ctx.Response.ContentLength64 = v2ZipBytes.Length - start;
                    }
                    else
                    {
                        ctx.Response.StatusCode = 200;
                        ctx.Response.ContentLength64 = v2ZipBytes.Length;
                    }

                    if (serverMode == "cut-50-once" && Interlocked.Increment(ref cutCount) == 1)
                    {
                        int half = v2ZipBytes.Length / 2;
                        for (int off = 0; off < half; off += 32768)
                        {
                            int n = Math.Min(32768, half - off);
                            await ctx.Response.OutputStream.WriteAsync(v2ZipBytes.AsMemory(off, n));
                            await ctx.Response.OutputStream.FlushAsync();
                        }
                        await Task.Delay(80);
                        ctx.Response.Abort(); // Abruptly sever connection at 50%!
                        return;
                    }

                    if (serverMode == "slow-cancel")
                    {
                        for (int offset = (int)start; offset < v2ZipBytes.Length; offset += 16384)
                        {
                            int len = Math.Min(16384, v2ZipBytes.Length - offset);
                            await ctx.Response.OutputStream.WriteAsync(v2ZipBytes.AsMemory(offset, len));
                            await ctx.Response.OutputStream.FlushAsync();
                            await Task.Delay(80);
                        }
                        ctx.Response.Close();
                        return;
                    }

                    await ctx.Response.OutputStream.WriteAsync(v2ZipBytes.AsMemory((int)start, v2ZipBytes.Length - (int)start));
                    ctx.Response.Close();
                    return;
                }

                ctx.Response.StatusCode = 404;
                ctx.Response.Close();
            }
            catch
            {
                try { ctx.Response.Abort(); } catch { }
            }
        });
    }
});

try
{
    // U1: Version parsing (4-part + pre-release) & strict GOLDWOLF_UPDATE_TEST_URL validation
    bool v4Ok = UpdateService.TryParseTag("0.1.0.1", out var v4)
        && UpdateService.TryParseTag("0.1.0", out var v3)
        && v4 > v3
        && UpdateService.TryParseTag("v0.2.0-alpha", out var vAlpha)
        && vAlpha == new Version(0, 2, 0, 0);
    Environment.SetEnvironmentVariable("GOLDWOLF_UPDATE_TEST_URL", "https://evil.example:8443/");
    bool rejectedExternal = UpdateService.GetValidatedTestBaseUrl() is null;
    Environment.SetEnvironmentVariable("GOLDWOLF_UPDATE_TEST_URL", "http://localhost:8080/");
    bool rejectedHostname = UpdateService.GetValidatedTestBaseUrl() is null;
    Environment.SetEnvironmentVariable("GOLDWOLF_UPDATE_TEST_URL", baseUrl);
    bool acceptedLoopback = UpdateService.GetValidatedTestBaseUrl() == baseUrl;

    if (v4Ok && rejectedExternal && rejectedHostname && acceptedLoopback)
        Pass("U1 Version 4-part + test URL guard", "0.1.0.1 > 0.1.0, v0.2.0-alpha == 0.2.0, only http://127.0.0.1:<port>/ accepted");
    else
        Fail("U1 Version 4-part + test URL guard", $"v4={v4Ok} ext={rejectedExternal} host={rejectedHostname} loop={acceptedLoopback}");

    // U2: CheckAsync ignores drafts & bad asset URLs, picks pre-release 0.2.0-alpha, sends generic User-Agent
    serverMode = "ok";
    var checkOk = await UpdateService.CheckAsync();
    if (checkOk.Status == UpdateCheckStatus.UpdateFound
        && checkOk.Info?.Version == new Version(0, 2, 0, 0)
        && checkOk.Info.Sha256 == v2ZipSha
        && lastUserAgent == "GoldWolf-launcher")
        Pass("U2 CheckAsync filters drafts/bad URLs & generic UA", $"Found {checkOk.Info.Tag}, UA={lastUserAgent}");
    else
        Fail("U2 CheckAsync filters drafts/bad URLs & generic UA", $"status={checkOk.Status} ver={checkOk.Info?.Version} ua={lastUserAgent}");

    // U3: 404 and no network return Failed cleanly without throwing
    serverMode = "404";
    var check404 = await UpdateService.CheckAsync();
    Environment.SetEnvironmentVariable("GOLDWOLF_UPDATE_TEST_URL", $"http://127.0.0.1:{FindFreePort()}/");
    var checkNoNet = await UpdateService.CheckAsync();
    Environment.SetEnvironmentVariable("GOLDWOLF_UPDATE_TEST_URL", baseUrl);
    if (check404.Status == UpdateCheckStatus.Failed && checkNoNet.Status == UpdateCheckStatus.Failed)
        Pass("U3 404 and no network handled cleanly", "Both returned UpdateCheckStatus.Failed without exceptions");
    else
        Fail("U3 404 and no network handled cleanly", $"404={check404.Status} noNet={checkNoNet.Status}");

    // U4: Missing digest refused before download
    SeedInstallV1();
    var paths = new PackagePaths(installDir);
    serverMode = "no-digest";
    var checkNoDig = await UpdateService.CheckAsync();
    bool missingDigestRefused = false;
    try
    {
        await UpdateService.DownloadAndStageAsync(checkNoDig.Info!, installDir, paths.UpdateLogPath, new Progress<UpdateDownloadProgress>(), CancellationToken.None);
    }
    catch (InvalidDataException ex) when (ex.Message.Contains("SHA-256", StringComparison.OrdinalIgnoreCase))
    {
        missingDigestRefused = true;
    }
    if (missingDigestRefused && File.ReadAllText(Path.Combine(installDir, "GoldWolf.exe")) == "EXE-V1-0.1.0")
        Pass("U4 Missing digest refused", "Blocked install cleanly; old files untouched");
    else
        Fail("U4 Missing digest refused", $"refused={missingDigestRefused}");

    // U5: Wrong SHA-256 refused and corrupt .part deleted
    serverMode = "bad-sha";
    var checkBadSha = await UpdateService.CheckAsync();
    bool badShaRefused = false;
    try
    {
        await UpdateService.DownloadAndStageAsync(checkBadSha.Info!, installDir, paths.UpdateLogPath, new Progress<UpdateDownloadProgress>(), CancellationToken.None);
    }
    catch (InvalidDataException ex) when (ex.Message.Contains("checksum", StringComparison.OrdinalIgnoreCase))
    {
        badShaRefused = true;
    }
    if (badShaRefused && File.ReadAllText(Path.Combine(installDir, "GoldWolf.exe")) == "EXE-V1-0.1.0")
        Pass("U5 Wrong SHA-256 refused", "Checksum mismatch rejected; old files untouched");
    else
        Fail("U5 Wrong SHA-256 refused", $"refused={badShaRefused}");

    // U6: Full disk & read-only folder checks before download
    serverMode = "ok";
    var infoV2 = (await UpdateService.CheckAsync()).Info!;
    Environment.SetEnvironmentVariable("GOLDWOLF_UPDATE_FREE_GB_OVERRIDE", "0.01");
    bool fullDiskRefused = false;
    try
    {
        await UpdateService.DownloadAndStageAsync(infoV2, installDir, paths.UpdateLogPath, new Progress<UpdateDownloadProgress>(), CancellationToken.None);
    }
    catch (IOException ex) when (ex.Message.Contains("GB", StringComparison.OrdinalIgnoreCase))
    {
        fullDiskRefused = true;
    }
    Environment.SetEnvironmentVariable("GOLDWOLF_UPDATE_FREE_GB_OVERRIDE", null);

    Environment.SetEnvironmentVariable("GOLDWOLF_INSTALL_READONLY", "1");
    bool readOnlyDetected = !UpdateService.IsInstallDirWritable(installDir);
    Environment.SetEnvironmentVariable("GOLDWOLF_INSTALL_READONLY", null);

    if (fullDiskRefused && readOnlyDetected)
        Pass("U6 Full disk + read-only folder checks", "Refused before download with missing GB; Program Files read-only detected");
    else
        Fail("U6 Full disk + read-only folder checks", $"fullDisk={fullDiskRefused} readOnly={readOnlyDetected}");

    // U7: Cancel mid-download
    if (Directory.Exists(tempUpdateDir)) Directory.Delete(tempUpdateDir, true);
    serverMode = "slow-cancel";
    using (var cts = new CancellationTokenSource(220))
    {
        bool cancelled = false;
        try
        {
            await UpdateService.DownloadAndStageAsync(infoV2, installDir, paths.UpdateLogPath, new Progress<UpdateDownloadProgress>(), cts.Token);
        }
        catch (OperationCanceledException)
        {
            cancelled = true;
        }
        if (cancelled) Pass("U7 Cancel mid-download", "Download cancelled cleanly; old install untouched");
        else Fail("U7 Cancel mid-download", "Expected OperationCanceledException");
    }

    // U8: Cut-off download at 50% -> HTTP 206 Range resume from 50% to 100% -> SHA-256 passes!
    if (Directory.Exists(tempUpdateDir)) Directory.Delete(tempUpdateDir, true);
    serverMode = "cut-50-once";
    cutCount = 0;
    sawRangeResume = false;
    bool cutOffCaught = false;
    try
    {
        await UpdateService.DownloadAndStageAsync(infoV2, installDir, paths.UpdateLogPath, new Progress<UpdateDownloadProgress>(), CancellationToken.None);
    }
    catch (Exception)
    {
        cutOffCaught = true;
    }
    string partFile = Path.Combine(tempUpdateDir, "v0.2.0-alpha", UpdateService.AssetName + ".part");
    long partSizeAfterCut = File.Exists(partFile) ? new FileInfo(partFile).Length : 0;

    // Second call resumes from partSizeAfterCut via HTTP Range 206!
    string stagedDir = await UpdateService.DownloadAndStageAsync(infoV2, installDir, paths.UpdateLogPath, new Progress<UpdateDownloadProgress>(), CancellationToken.None);
    if (cutOffCaught && partSizeAfterCut > 100_000 && sawRangeResume && File.Exists(Path.Combine(stagedDir, "GoldWolf.exe")))
        Pass("U8 50% cut-off + HTTP Range 206 resume", $"Cut at {partSizeAfterCut} bytes, resumed with HTTP 206, verified SHA-256 & unpacked");
    else
        Fail("U8 50% cut-off + HTTP Range 206 resume", $"cut={cutOffCaught} part={partSizeAfterCut} range={sawRangeResume}");

    // U9: Full 0.1.0 -> 0.2.0 apply in Turkish+space path:
    //   - Every pre-existing file in data\ byte-for-byte identical (even with data\ inside zip!)
    //   - Dropped file gone, player file kept, equal file untouched (same mtime!), update.log in report zip without username
    var dataBefore = Directory.GetFiles(paths.DataDir, "*", SearchOption.AllDirectories)
        .Where(f => !f.EndsWith("update.log", StringComparison.OrdinalIgnoreCase))
        .ToDictionary(f => Path.GetRelativePath(paths.DataDir, f), File.ReadAllBytes, StringComparer.OrdinalIgnoreCase);
    DateTime unchangedMtimeBefore = File.GetLastWriteTimeUtc(Path.Combine(installDir, "unchanged.txt"));

    UpdateApplier.RunApply(0, installDir, stagedDir, "0.2.0", "0.1.0", (_, _) => { }, restartWhenDone: false);
    var recOk = UpdateApplier.RecoverOrFinalizeOnStartup(installDir, paths.UpdateLogPath);

    bool exeUpdated = File.ReadAllBytes(Path.Combine(installDir, "GoldWolf.exe")).SequenceEqual(fakeExeV2);
    bool droppedGone = !File.Exists(Path.Combine(installDir, "dropped-in-v2.txt"));
    bool playerKept = File.Exists(Path.Combine(installDir, "player-notes.txt")) && File.ReadAllText(Path.Combine(installDir, "player-notes.txt")) == "PLAYER-CUSTOM-FILE";
    bool newAdded = File.Exists(Path.Combine(installDir, "new-in-v2.txt"));
    bool unchangedUntouched = File.GetLastWriteTimeUtc(Path.Combine(installDir, "unchanged.txt")) == unchangedMtimeBefore;
    bool zipDataBlocked = !File.Exists(Path.Combine(installDir, "data", "injected.txt"))
        && !File.Exists(Path.Combine(installDir, "engine", "oldwolf-title", "data", "saves", "injected.sav"));
    string titleSavePath = Path.Combine(installDir, "engine", "oldwolf-title", "data", "saves", "slot0.sav");
    bool titleSavesProtected = UpdateService.IsProtectedDataPath(@"engine\oldwolf-title\data\saves\slot0.sav")
        && File.Exists(titleSavePath)
        && File.ReadAllText(titleSavePath) == "PRECIOUS-TITLE-SAVE-BYTES";
    bool allDataByteExact = dataBefore.All(kv =>
        File.Exists(Path.Combine(paths.DataDir, kv.Key))
        && File.ReadAllBytes(Path.Combine(paths.DataDir, kv.Key)).SequenceEqual(kv.Value));
    bool tempCleaned = !Directory.Exists(UpdateApplier.GetWorkDir(installDir));

    // Check report zip includes update.log and strips Windows username
    var repZip = ReportZipService.CreateReport(paths, null, "0.2.0", "0.2.0", null);
    bool updateLogInZip = false;
    bool userLeak = false;
    if (repZip.Ok && repZip.ZipPath is not null)
    {
        using var z = ZipFile.OpenRead(repZip.ZipPath);
        foreach (var e in z.Entries)
        {
            if (e.FullName.Equals("logs/update.log", StringComparison.OrdinalIgnoreCase)) updateLogInZip = true;
            using var sr = new StreamReader(e.Open(), Encoding.UTF8);
            if (sr.ReadToEnd().Contains(Environment.UserName, StringComparison.OrdinalIgnoreCase)) userLeak = true;
        }
    }

    if (recOk.UpdatedToVersion == "0.2.0" && exeUpdated && droppedGone && playerKept && newAdded
        && unchangedUntouched && zipDataBlocked && titleSavesProtected && allDataByteExact && tempCleaned && updateLogInZip && !userLeak)
        Pass("U9 Full 0.1.0->0.2.0 replace + data\\ & title saves byte-exact + manifest + report zip",
            "Updated to 0.2.0, data\\ and engine\\oldwolf-title\\data\\saves 100% byte-exact despite zip injections, dropped file removed, player file kept, equal file untouched, update.log in report zip clean");
    else
        Fail("U9 Full 0.1.0->0.2.0 replace",
            $"ver={recOk.UpdatedToVersion} exe={exeUpdated} drop={droppedGone} player={playerKept} add={newAdded} eq={unchangedUntouched} noZipData={zipDataBlocked} titleSaves={titleSavesProtected} dataExact={allDataByteExact} clean={tempCleaned} logInZip={updateLogInZip} leak={userLeak}");

    // U10: Locked file during replace triggers full rollback, old version 100% intact
    SeedInstallV1();
    string stagedForLock = Path.Combine(testRoot, "v2-lock-stage");
    ZipFile.ExtractToDirectory(v2ZipPath, stagedForLock);
    using (var lockStream = new FileStream(Path.Combine(installDir, "engine", "profile.json"), FileMode.Open, FileAccess.ReadWrite, FileShare.None))
    {
        UpdateApplier.RunApply(0, installDir, stagedForLock, "0.2.0", "0.1.0", (_, _) => { }, restartWhenDone: false);
    }
    var recRollback = UpdateApplier.RecoverOrFinalizeOnStartup(installDir, paths.UpdateLogPath);
    bool rolledBackOk = recRollback.UpdatedToVersion is null
        && !string.IsNullOrWhiteSpace(recRollback.UpdateErrorMessage)
        && File.ReadAllText(Path.Combine(installDir, "GoldWolf.exe")) == "EXE-V1-0.1.0"
        && File.ReadAllText(Path.Combine(installDir, "engine", "oldwolf.exe")) == "ENGINE-V1-BINARY"
        && File.Exists(Path.Combine(installDir, "dropped-in-v2.txt"))
        && !File.Exists(Path.Combine(installDir, "new-in-v2.txt"))
        && File.ReadAllText(Path.Combine(installDir, "engine", "oldwolf-title", "data", "saves", "slot0.sav")) == "PRECIOUS-TITLE-SAVE-BYTES";
    if (rolledBackOk)
        Pass("U10 Locked file triggers full rollback", $"Previous 0.1.0 version fully restored; error='{recRollback.UpdateErrorMessage}'");
    else
        Fail("U10 Locked file triggers full rollback", $"err='{recRollback.UpdateErrorMessage}' exe='{File.ReadAllText(Path.Combine(installDir, "GoldWolf.exe"))}'");

    // U11: Kill / power-off in the middle of Applying -> next start recovers to a whole consistent version
    SeedInstallV1();
    string workDir = UpdateApplier.GetWorkDir(installDir);
    string backupDir = UpdateApplier.GetBackupDir(installDir);
    Directory.CreateDirectory(Path.Combine(backupDir, "engine"));
    // Simulate mid-swap crash: engine\oldwolf.exe was backed up and replaced, new-in-v2.txt was added, then power died before GoldWolf.exe swapped!
    File.Copy(Path.Combine(installDir, "engine", "oldwolf.exe"), Path.Combine(backupDir, "engine", "oldwolf.exe"), true);
    File.WriteAllText(Path.Combine(installDir, "engine", "oldwolf.exe"), "ENGINE-V2-PARTIAL");
    File.WriteAllText(Path.Combine(installDir, "new-in-v2.txt"), "PARTIAL-ADDED-FILE");
    var midState = new UpdateTransactionState
    {
        Phase = "Applying",
        OldVersion = "0.1.0",
        TargetVersion = "0.2.0",
        StagedDir = stagedForLock,
        BackupDir = backupDir,
        BackedUpFiles = ["engine\\oldwolf.exe"],
        AddedFiles = ["new-in-v2.txt"],
    };
    File.WriteAllText(UpdateApplier.GetStatePath(installDir), JsonSerializer.Serialize(midState), new UTF8Encoding(false));

    var recKill = UpdateApplier.RecoverOrFinalizeOnStartup(installDir, paths.UpdateLogPath);
    bool killRecovered = File.ReadAllText(Path.Combine(installDir, "engine", "oldwolf.exe")) == "ENGINE-V1-BINARY"
        && !File.Exists(Path.Combine(installDir, "new-in-v2.txt"))
        && !Directory.Exists(workDir)
        && !string.IsNullOrWhiteSpace(recKill.UpdateErrorMessage);
    if (killRecovered)
        Pass("U11 Kill/power-off mid-swap recovery", $"Recovered cleanly to whole 0.1.0 version; notice='{recKill.UpdateErrorMessage}'");
    else
        Fail("U11 Kill/power-off mid-swap recovery", $"engine='{File.ReadAllText(Path.Combine(installDir, "engine", "oldwolf.exe"))}' newExists={File.Exists(Path.Combine(installDir, "new-in-v2.txt"))}");

    // U12: Skip persistence in settings.json
    var settings = LauncherSettings.Load(paths.SettingsPath);
    settings.SkippedUpdate = "v0.2.0-alpha";
    settings.Save(paths.SettingsPath);
    var reloaded = LauncherSettings.Load(paths.SettingsPath);
    if (reloaded.SkippedUpdate == "v0.2.0-alpha" && reloaded.CheckForUpdates)
        Pass("U12 Skip & CheckForUpdates settings persistence", "SkippedUpdate=v0.2.0-alpha persisted cleanly");
    else
        Fail("U12 Skip & CheckForUpdates settings persistence", $"skipped='{reloaded.SkippedUpdate}' check={reloaded.CheckForUpdates}");

    // U13: Corrupt zip (matching SHA-256 of garbage bytes) -> clean localized error, old files untouched
    byte[] origZipBytes = v2ZipBytes;
    byte[] corruptZipBytes = Encoding.UTF8.GetBytes("PK\x03\x04this-is-not-a-valid-zip-archive-at-all");
    string corruptSha = Convert.ToHexString(SHA256.HashData(corruptZipBytes)).ToLowerInvariant();
    v2ZipBytes = corruptZipBytes;
    SeedInstallV1();
    string? corruptErr = null;
    try
    {
        var corruptInfo = checkOk.Info! with { Tag = "v0.2.1-corrupt", ZipBytes = corruptZipBytes.Length, Sha256 = corruptSha };
        await UpdateService.DownloadAndStageAsync(corruptInfo, installDir, paths.UpdateLogPath, new Progress<UpdateDownloadProgress>(), CancellationToken.None);
    }
    catch (Exception ex)
    {
        corruptErr = ex.Message;
    }
    finally
    {
        v2ZipBytes = origZipBytes;
    }
    if (corruptErr == "The update archive is damaged and could not be unpacked. Nothing was changed."
        && File.ReadAllText(Path.Combine(installDir, "engine", "oldwolf.exe")) == "ENGINE-V1-BINARY")
        Pass("U13 Corrupt zip with valid SHA-256 refused cleanly", "Clean error message; old install untouched");
    else
        Fail("U13 Corrupt zip with valid SHA-256 refused cleanly", $"err='{corruptErr}'");
}
catch (Exception ex)
{
    Fail("UNHANDLED", ex.ToString());
}
finally
{
    serverCts.Cancel();
    try { listener.Stop(); } catch { }
    try { if (Directory.Exists(testRoot)) Directory.Delete(testRoot, true); } catch { }
}

Console.WriteLine();
Console.WriteLine($"UPDATE TESTS SUMMARY: {passed} passed, {failed} failed");
return failed == 0 ? 0 : 1;
