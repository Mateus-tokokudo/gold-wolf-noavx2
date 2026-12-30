using System.Diagnostics;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace GoldWolf.Services;

public sealed class UpdateTransactionState
{
    public string Phase { get; set; } = string.Empty; // Applying, Committed, RollingBack, RolledBack
    public string TargetVersion { get; set; } = string.Empty;
    public string OldVersion { get; set; } = string.Empty;
    public string StagedDir { get; set; } = string.Empty;
    public string BackupDir { get; set; } = string.Empty;
    public List<string> BackedUpFiles { get; set; } = [];
    public List<string> AddedFiles { get; set; } = [];
    public string? ErrorMessage { get; set; }
}

public sealed record StartupUpdateRecoveryResult(
    string? UpdatedToVersion,
    string? UpdateErrorMessage);

/// Crash-safe, zero-PowerShell self-updater.
/// Strictly NEVER touches, moves, overwrites, or deletes anything inside data\.
public static class UpdateApplier
{
    public const string ManifestFileName = "goldwolf-files.txt";
    public const string WorkFolderName = ".goldwolf-update";

    private static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = true };

    public static string GetWorkDir(string installDir) => Path.Combine(installDir, WorkFolderName);
    public static string GetStatePath(string installDir) => Path.Combine(GetWorkDir(installDir), "state.json");
    public static string GetBackupDir(string installDir) => Path.Combine(GetWorkDir(installDir), "backup");
    public static string GetSwapLogPath(string installDir) => Path.Combine(GetWorkDir(installDir), "swap.log");

    /// Starts the newly unpacked GoldWolf.exe with --apply-update so it swaps files after this launcher exits.
    public static void LaunchStagedApplier(
        string stagedDir,
        string installDir,
        string targetVersion,
        string oldVersion)
    {
        string stagedExe = Path.Combine(stagedDir, "GoldWolf.exe");
        var psi = new ProcessStartInfo(stagedExe)
        {
            WorkingDirectory = stagedDir,
            UseShellExecute = false,
        };
        psi.ArgumentList.Add("--apply-update");
        psi.ArgumentList.Add("--pid");
        psi.ArgumentList.Add(Environment.ProcessId.ToString());
        psi.ArgumentList.Add("--install-dir");
        psi.ArgumentList.Add(installDir);
        psi.ArgumentList.Add("--staged-dir");
        psi.ArgumentList.Add(stagedDir);
        psi.ArgumentList.Add("--target-version");
        psi.ArgumentList.Add(targetVersion);
        psi.ArgumentList.Add("--old-version");
        psi.ArgumentList.Add(oldVersion);

        Process.Start(psi);
    }

    /// Runs inside the staged GoldWolf.exe (--apply-update). Never kills any process; rolls back cleanly on any failure.
    public static void RunApply(
        int oldPid,
        string installDir,
        string stagedDir,
        string targetVersion,
        string oldVersion,
        Action<string, double?> reportStatus,
        bool restartWhenDone = true)
    {
        string workDir = GetWorkDir(installDir);
        string backupDir = GetBackupDir(installDir);
        string statePath = GetStatePath(installDir);
        string swapLog = GetSwapLogPath(installDir);
        Directory.CreateDirectory(workDir);
        Directory.CreateDirectory(backupDir);

        void Log(string msg) => UpdateService.AppendUpdateLog(swapLog, msg);

        var state = new UpdateTransactionState
        {
            Phase = "Applying",
            TargetVersion = targetVersion,
            OldVersion = oldVersion,
            StagedDir = stagedDir,
            BackupDir = backupDir,
        };

        try
        {
            Log($"apply start: {oldVersion} -> {targetVersion}, installDir={installDir}");

            // 1. Wait for old launcher PID to exit cleanly (never kill).
            reportStatus("Waiting for Gold Wolf to close...", null);
            if (oldPid > 0)
            {
                WaitForPidExit(oldPid, TimeSpan.FromSeconds(30));
            }

            // 2. Make sure no game from this install folder is running (never kill).
            if (IsEngineRunningFromFolder(installDir))
            {
                throw new InvalidOperationException("Close the game first, then try the update again.");
            }

            // 3. Plan file changes (strictly excluding data\ and .goldwolf-update\).
            reportStatus("Preparing files...", 5);
            var stagedFiles = CollectManagedFiles(stagedDir);
            var oldManifest = ReadManifest(Path.Combine(installDir, ManifestFileName));
            var newManifest = ReadManifest(Path.Combine(stagedDir, ManifestFileName));
            if (newManifest.Count == 0)
            {
                foreach (string rel in stagedFiles)
                {
                    newManifest.Add(rel);
                }
            }

            var filesToInstall = new List<string>();
            foreach (string rel in stagedFiles)
            {
                if (IsForbiddenPath(rel))
                {
                    continue;
                }

                string src = Path.Combine(stagedDir, rel);
                string dst = Path.Combine(installDir, rel);
                if (File.Exists(dst) && FilesAreIdentical(src, dst))
                {
                    continue; // Leave equal files untouched.
                }

                filesToInstall.Add(rel);
            }

            // Only remove files that were on the OLD package manifest and are NOT in the NEW package manifest.
            // Never remove player-added files and never touch data\.
            var filesToRemove = new List<string>();
            foreach (string rel in oldManifest)
            {
                if (IsForbiddenPath(rel))
                {
                    continue;
                }

                if (!newManifest.Contains(rel) && File.Exists(Path.Combine(installDir, rel)))
                {
                    filesToRemove.Add(rel);
                }
            }

            Log($"plan: install={filesToInstall.Count}, remove={filesToRemove.Count}");

            // Persist initial Applying state BEFORE touching any file in installDir.
            SaveState(statePath, state);

            int killAfter = -1;
            if (int.TryParse(Environment.GetEnvironmentVariable("GOLDWOLF_UPDATE_KILL_AFTER_FILES"), out int ka) && ka > 0)
            {
                killAfter = ka;
            }

            int totalOps = Math.Max(1, filesToInstall.Count + filesToRemove.Count);
            int doneOps = 0;

            // 4. Backup and replace/add files.
            foreach (string rel in filesToInstall)
            {
                reportStatus("Replacing files...", 10 + (doneOps * 80.0 / totalOps));
                string src = Path.Combine(stagedDir, rel);
                string dst = Path.Combine(installDir, rel);
                string bak = Path.Combine(backupDir, rel);

                if (File.Exists(dst))
                {
                    CopyWithRetries(dst, bak);
                    if (!state.BackedUpFiles.Contains(rel, StringComparer.OrdinalIgnoreCase))
                    {
                        state.BackedUpFiles.Add(rel);
                        SaveState(statePath, state);
                    }
                }
                else
                {
                    if (!state.AddedFiles.Contains(rel, StringComparer.OrdinalIgnoreCase))
                    {
                        state.AddedFiles.Add(rel);
                        SaveState(statePath, state);
                    }
                }

                ReplaceFileWithRetries(src, dst);
                Log($"replaced: {rel}");
                doneOps++;

                if (killAfter > 0 && doneOps >= killAfter)
                {
                    Log($"simulated crash/kill after {doneOps} files");
                    Environment.Exit(99);
                }
            }

            // 5. Backup and remove files dropped by the new version.
            foreach (string rel in filesToRemove)
            {
                reportStatus("Cleaning up old files...", 10 + (doneOps * 80.0 / totalOps));
                string dst = Path.Combine(installDir, rel);
                string bak = Path.Combine(backupDir, rel);

                if (File.Exists(dst))
                {
                    CopyWithRetries(dst, bak);
                    if (!state.BackedUpFiles.Contains(rel, StringComparer.OrdinalIgnoreCase))
                    {
                        state.BackedUpFiles.Add(rel);
                        SaveState(statePath, state);
                    }

                    DeleteFileWithRetries(dst);
                    Log($"removed dropped file: {rel}");
                }

                doneOps++;
            }

            // 6. Commit transaction.
            state.Phase = "Committed";
            SaveState(statePath, state);
            Log("committed");
            reportStatus("Starting Gold Wolf...", 100);
        }
        catch (Exception ex)
        {
            Log($"FAILED: {ex.Message}");
            reportStatus("Restoring previous version...", null);
            state.Phase = "RollingBack";
            state.ErrorMessage = ex.Message;
            SaveState(statePath, state);

            RollbackFiles(installDir, state, Log);

            state.Phase = "RolledBack";
            SaveState(statePath, state);
            Log("rollback complete");
        }

        // Always start whichever GoldWolf.exe is in installDir so the player is never left without the launcher.
        if (restartWhenDone)
        {
            StartInstalledLauncher(installDir, Log);
        }
    }

    /// Runs at normal startup of InstallDir\GoldWolf.exe to finish/rollback any interrupted update or clean up after success.
    public static StartupUpdateRecoveryResult RecoverOrFinalizeOnStartup(string installDir, string updateLogPath)
    {
        string statePath = GetStatePath(installDir);
        if (!File.Exists(statePath))
        {
            return new StartupUpdateRecoveryResult(null, null);
        }

        UpdateTransactionState? state = LoadState(statePath);
        if (state is null)
        {
            CleanupWorkArtifacts(installDir, null);
            return new StartupUpdateRecoveryResult(null, null);
        }

        MergeSwapLogIntoDataLog(installDir, updateLogPath);

        if (string.Equals(state.Phase, "Committed", StringComparison.OrdinalIgnoreCase))
        {
            string ver = state.TargetVersion;
            UpdateService.AppendUpdateLog(updateLogPath, $"update to {ver} finalized on first good start");
            CleanupWorkArtifacts(installDir, state.StagedDir);
            return new StartupUpdateRecoveryResult(ver, null);
        }

        if (string.Equals(state.Phase, "RolledBack", StringComparison.OrdinalIgnoreCase))
        {
            string err = string.IsNullOrWhiteSpace(state.ErrorMessage)
                ? "The update could not be applied and the previous version was restored."
                : state.ErrorMessage;
            UpdateService.AppendUpdateLog(updateLogPath, $"previous version started after rollback: {err}");
            CleanupWorkArtifacts(installDir, state.StagedDir);
            return new StartupUpdateRecoveryResult(null, err);
        }

        // Interrupted mid-update (power loss or process killed during Applying / RollingBack)!
        // Check whether this running GoldWolf.exe is already the target version or still the old version.
        string runningVer = UpdateService.CurrentVersionText;
        UpdateService.AppendUpdateLog(updateLogPath,
            $"interrupted update detected: phase={state.Phase} running={runningVer} old={state.OldVersion} target={state.TargetVersion}");

        if (string.Equals(state.Phase, "Applying", StringComparison.OrdinalIgnoreCase)
            && string.Equals(runningVer, state.TargetVersion, StringComparison.OrdinalIgnoreCase)
            && !string.IsNullOrWhiteSpace(state.StagedDir)
            && UpdateService.FindStagedPackageRoot(state.StagedDir) is not null)
        {
            // Running binary is already the new version: finish remaining non-locked files cleanly!
            try
            {
                FinishRemainingFiles(installDir, state, msg => UpdateService.AppendUpdateLog(updateLogPath, msg));
                CleanupWorkArtifacts(installDir, state.StagedDir);
                UpdateService.AppendUpdateLog(updateLogPath, $"recovered interrupted update by finishing {state.TargetVersion}");
                return new StartupUpdateRecoveryResult(state.TargetVersion, null);
            }
            catch (Exception ex)
            {
                UpdateService.AppendUpdateLog(updateLogPath, $"finish recovery failed: {ex.Message}");
            }
        }

        // Roll back every backed-up file (skipping our own running GoldWolf.exe if it is already OldVersion!)
        // and remove any newly added files so the install is 100% consistent.
        RollbackFiles(installDir, state, msg => UpdateService.AppendUpdateLog(updateLogPath, msg), skipRunningExeIfMatchesOld: true);
        CleanupWorkArtifacts(installDir, state.StagedDir);
        string recoveredMsg = "An interrupted update was rolled back. Your previous version is intact.";
        UpdateService.AppendUpdateLog(updateLogPath, "recovered interrupted update via rollback");
        return new StartupUpdateRecoveryResult(null, recoveredMsg);
    }

    private static void FinishRemainingFiles(string installDir, UpdateTransactionState state, Action<string> log)
    {
        var stagedFiles = CollectManagedFiles(state.StagedDir);
        var oldManifest = ReadManifest(Path.Combine(state.BackupDir, ManifestFileName));
        if (oldManifest.Count == 0)
        {
            oldManifest = ReadManifest(Path.Combine(installDir, ManifestFileName));
        }

        var newManifest = ReadManifest(Path.Combine(state.StagedDir, ManifestFileName));

        foreach (string rel in stagedFiles)
        {
            if (IsForbiddenPath(rel))
            {
                continue;
            }

            string src = Path.Combine(state.StagedDir, rel);
            string dst = Path.Combine(installDir, rel);
            if (File.Exists(dst) && FilesAreIdentical(src, dst))
            {
                continue;
            }

            ReplaceFileWithRetries(src, dst);
            log($"recovery finished file: {rel}");
        }

        foreach (string rel in oldManifest)
        {
            if (IsForbiddenPath(rel) || newManifest.Contains(rel))
            {
                continue;
            }

            string dst = Path.Combine(installDir, rel);
            if (File.Exists(dst))
            {
                DeleteFileWithRetries(dst);
                log($"recovery removed dropped file: {rel}");
            }
        }
    }

    private static void RollbackFiles(
        string installDir,
        UpdateTransactionState state,
        Action<string> log,
        bool skipRunningExeIfMatchesOld = false)
    {
        // 1. Delete files newly added during the failed update.
        foreach (string rel in state.AddedFiles)
        {
            if (IsForbiddenPath(rel))
            {
                continue;
            }

            string dst = Path.Combine(installDir, rel);
            if (File.Exists(dst))
            {
                try
                {
                    DeleteFileWithRetries(dst);
                    log($"rollback deleted added file: {rel}");
                }
                catch (Exception ex)
                {
                    log($"rollback could not delete {rel}: {ex.Message}");
                }
            }
        }

        // 2. Restore every backed-up file.
        foreach (string rel in state.BackedUpFiles)
        {
            if (IsForbiddenPath(rel))
            {
                continue;
            }

            if (skipRunningExeIfMatchesOld && rel.Equals("GoldWolf.exe", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            string bak = Path.Combine(state.BackupDir, rel);
            string dst = Path.Combine(installDir, rel);
            if (File.Exists(bak))
            {
                try
                {
                    ReplaceFileWithRetries(bak, dst);
                    log($"rollback restored: {rel}");
                }
                catch (Exception ex)
                {
                    log($"rollback could not restore {rel}: {ex.Message}");
                }
            }
        }
    }

    private static void MergeSwapLogIntoDataLog(string installDir, string updateLogPath)
    {
        try
        {
            string swapLog = GetSwapLogPath(installDir);
            if (!File.Exists(swapLog))
            {
                return;
            }

            string? dir = Path.GetDirectoryName(updateLogPath);
            if (!string.IsNullOrEmpty(dir))
            {
                Directory.CreateDirectory(dir);
            }

            string text = File.ReadAllText(swapLog, Encoding.UTF8);
            File.AppendAllText(updateLogPath, text, new UTF8Encoding(false));
        }
        catch
        {
        }
    }

    private static void CleanupWorkArtifacts(string installDir, string? stagedDir)
    {
        try
        {
            string workDir = GetWorkDir(installDir);
            if (Directory.Exists(workDir))
            {
                Directory.Delete(workDir, recursive: true);
            }
        }
        catch
        {
        }

        try
        {
            if (!string.IsNullOrWhiteSpace(stagedDir))
            {
                // stagedDir is typically %TEMP%\GoldWolf-update\<tag>\unpacked[ \sub ]; clean <tag> folder safely.
                string tempRoot = Path.GetFullPath(UpdateService.GetUpdateTempRoot());
                string fullStaged = Path.GetFullPath(stagedDir);
                if (fullStaged.StartsWith(tempRoot, StringComparison.OrdinalIgnoreCase) && Directory.Exists(tempRoot))
                {
                    Directory.Delete(tempRoot, recursive: true);
                }
            }
        }
        catch
        {
        }
    }

    private static void StartInstalledLauncher(string installDir, Action<string> log)
    {
        try
        {
            string exe = Path.Combine(installDir, "GoldWolf.exe");
            if (File.Exists(exe))
            {
                Process.Start(new ProcessStartInfo(exe)
                {
                    WorkingDirectory = installDir,
                    UseShellExecute = false,
                });
                log("restarted installed GoldWolf.exe");
            }
        }
        catch (Exception ex)
        {
            log($"could not restart installed launcher: {ex.Message}");
        }
    }

    private static void WaitForPidExit(int pid, TimeSpan timeout)
    {
        try
        {
            using var proc = Process.GetProcessById(pid);
            proc.WaitForExit((int)timeout.TotalMilliseconds);
        }
        catch
        {
            // Already exited.
        }
    }

    private static bool IsEngineRunningFromFolder(string installDir)
    {
        string normDir = Path.GetFullPath(installDir).TrimEnd('\\') + "\\";
        foreach (string name in new[] { "oldwolf", "game_scarlett_master" })
        {
            Process[] procs = [];
            try
            {
                procs = Process.GetProcessesByName(name);
                foreach (var p in procs)
                {
                    try
                    {
                        string? path = p.MainModule?.FileName;
                        if (!string.IsNullOrEmpty(path) && path.StartsWith(normDir, StringComparison.OrdinalIgnoreCase))
                        {
                            return true;
                        }
                    }
                    catch
                    {
                    }
                }
            }
            catch
            {
            }
            finally
            {
                foreach (var p in procs) p.Dispose();
            }
        }

        return false;
    }

    private static bool IsForbiddenPath(string relativePath)
    {
        string norm = relativePath.Replace('/', '\\').TrimStart('\\');
        return UpdateService.IsProtectedDataPath(norm)
            || norm.Equals(WorkFolderName, StringComparison.OrdinalIgnoreCase)
            || norm.StartsWith(WorkFolderName + "\\", StringComparison.OrdinalIgnoreCase);
    }

    private static List<string> CollectManagedFiles(string rootDir)
    {
        var list = new List<string>();
        foreach (string file in Directory.EnumerateFiles(rootDir, "*", SearchOption.AllDirectories))
        {
            string rel = Path.GetRelativePath(rootDir, file).Replace('/', '\\');
            if (!IsForbiddenPath(rel))
            {
                list.Add(rel);
            }
        }

        // Replace GoldWolf.exe last so if killed earlier, old exe is still intact unless almost done.
        list.Sort((a, b) =>
        {
            bool aExe = a.Equals("GoldWolf.exe", StringComparison.OrdinalIgnoreCase);
            bool bExe = b.Equals("GoldWolf.exe", StringComparison.OrdinalIgnoreCase);
            if (aExe != bExe) return aExe ? 1 : -1;
            return StringComparer.OrdinalIgnoreCase.Compare(a, b);
        });
        return list;
    }

    private static HashSet<string> ReadManifest(string manifestPath)
    {
        var set = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        try
        {
            if (!File.Exists(manifestPath))
            {
                return set;
            }

            foreach (string raw in File.ReadAllLines(manifestPath, Encoding.UTF8))
            {
                string line = raw.Trim().Replace('/', '\\').TrimStart('\\');
                if (line.Length > 0 && !line.StartsWith('#') && !IsForbiddenPath(line))
                {
                    set.Add(line);
                }
            }
        }
        catch
        {
        }

        return set;
    }

    private static bool FilesAreIdentical(string pathA, string pathB)
    {
        try
        {
            var fa = new FileInfo(pathA);
            var fb = new FileInfo(pathB);
            if (fa.Length != fb.Length)
            {
                return false;
            }

            using var sa = File.OpenRead(pathA);
            using var sb = File.OpenRead(pathB);
            byte[] ha = SHA256.HashData(sa);
            byte[] hb = SHA256.HashData(sb);
            return ha.AsSpan().SequenceEqual(hb);
        }
        catch
        {
            return false;
        }
    }

    private static void CopyWithRetries(string src, string dst)
    {
        string? dir = Path.GetDirectoryName(dst);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }

        RetryIo(() => File.Copy(src, dst, overwrite: true));
    }

    private static void ReplaceFileWithRetries(string src, string dst)
    {
        string? dir = Path.GetDirectoryName(dst);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }

        RetryIo(() =>
        {
            string tmp = dst + ".gwnew";
            File.Copy(src, tmp, overwrite: true);
            File.Move(tmp, dst, overwrite: true);
        });
    }

    private static void DeleteFileWithRetries(string path)
    {
        RetryIo(() =>
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        });
    }

    private static void RetryIo(Action action)
    {
        int maxAttempts = 20; // ~5 seconds for antivirus file locks
        if (int.TryParse(Environment.GetEnvironmentVariable("GOLDWOLF_UPDATE_RETRY_ATTEMPTS"), out int custom) && custom > 0)
        {
            maxAttempts = custom;
        }

        Exception? last = null;
        for (int i = 0; i < maxAttempts; i++)
        {
            try
            {
                action();
                return;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                last = ex;
                Thread.Sleep(250);
            }
        }

        throw last ?? new IOException("A file could not be replaced because it is in use.");
    }

    private static void SaveState(string path, UpdateTransactionState state)
    {
        string? dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }

        string tmp = path + ".tmp";
        File.WriteAllText(tmp, JsonSerializer.Serialize(state, JsonOptions), new UTF8Encoding(false));
        File.Move(tmp, path, overwrite: true);
    }

    private static UpdateTransactionState? LoadState(string path)
    {
        try
        {
            return JsonSerializer.Deserialize<UpdateTransactionState>(File.ReadAllText(path, Encoding.UTF8), JsonOptions);
        }
        catch
        {
            return null;
        }
    }
}
