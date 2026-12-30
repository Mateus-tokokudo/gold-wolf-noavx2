using System.IO;

namespace GoldWolf.Services;

/// Portable paths relative to the package folder containing GoldWolf.exe.
public sealed class PackagePaths
{
    public const string GameExecutableName = "game_scarlett_master.exe";
    public const string EngineExecutableName = "oldwolf.exe";

    public string RootDir { get; }
    public string EngineDir { get; }
    public string EngineExePath { get; }
    public string ProfileJsonPath { get; }
    public string ListsDir { get; }
    public string DataDir { get; }
    public string ShadersDir { get; }
    public string SavesDir { get; }
    public string LegacySavesDir { get; }
    public string SavesBackupDir { get; }
    public string LogsDir { get; }
    public string UpdateLogPath { get; }
    public string EngineEnvLogPath { get; }
    public string EngineLegacyFaultPath { get; }
    public string SettingsPath { get; }
    public string LiveFilePath { get; }

    public PackagePaths(string? rootOverride = null)
    {
        string rawRoot = !string.IsNullOrWhiteSpace(rootOverride)
            ? rootOverride
            : Environment.GetEnvironmentVariable("GOLDWOLF_ROOT") is { Length: > 0 } envRoot
                ? envRoot
                : AppContext.BaseDirectory;

        RootDir = Path.GetFullPath(rawRoot).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        EngineDir = Path.Combine(RootDir, "engine");
        EngineExePath = Path.Combine(EngineDir, EngineExecutableName);
        ProfileJsonPath = Path.Combine(EngineDir, "profile.json");
        ListsDir = Path.Combine(EngineDir, "lists");
        DataDir = Path.Combine(RootDir, "data");
        ShadersDir = Path.Combine(DataDir, "shaders");
        SavesDir = Path.Combine(EngineDir, "oldwolf-title", "data", "saves");
        LegacySavesDir = Path.Combine(DataDir, "saves");
        SavesBackupDir = Path.Combine(DataDir, "saves-backup");
        LogsDir = Path.Combine(DataDir, "logs");
        UpdateLogPath = Path.Combine(LogsDir, "update.log");
        EngineEnvLogPath = Path.Combine(LogsDir, "engine-env.txt");
        EngineLegacyFaultPath = Path.Combine(EngineDir, "oldwolf.gpu-fault.txt");
        SettingsPath = Path.Combine(DataDir, "settings.json");
        LiveFilePath = Path.Combine(DataDir, "live.txt");
    }

    public void EnsureDataDirectories()
    {
        Directory.CreateDirectory(DataDir);
        Directory.CreateDirectory(ShadersDir);
        Directory.CreateDirectory(LogsDir);
    }

    /// Removes obsolete *.clean3-*.owc files inside data\shaders\native ONLY after *.clean4-*.owc files exist.
    public static int CleanupObsoleteClean3Shaders(string shadersDir)
    {
        try
        {
            string nativeDir = Path.Combine(shadersDir, "native");
            if (!Directory.Exists(nativeDir))
            {
                return 0;
            }

            if (!Directory.EnumerateFiles(nativeDir, "*.clean4-*.owc", SearchOption.TopDirectoryOnly).Any())
            {
                return 0;
            }

            int removed = 0;
            foreach (string oldFile in Directory.EnumerateFiles(nativeDir, "*.clean3-*.owc", SearchOption.TopDirectoryOnly))
            {
                try
                {
                    File.Delete(oldFile);
                    removed++;
                }
                catch
                {
                }
            }

            return removed;
        }
        catch
        {
            return 0;
        }
    }

    /// Computes a lightweight fingerprint of engine\oldwolf.exe so engine updates trigger shader re-preparation.
    public string ComputeEngineFingerprint()
    {
        try
        {
            if (!File.Exists(EngineExePath))
            {
                return string.Empty;
            }

            var fi = new FileInfo(EngineExePath);
            return $"{fi.Length}:{fi.LastWriteTimeUtc.Ticks}";
        }
        catch
        {
            return string.Empty;
        }
    }
}

public enum GameFolderStatus
{
    NotSet,
    Valid,
    DriveUnavailable,
    FolderMissing,
    MissingExecutable,
}

public sealed record GameFolderCheck(GameFolderStatus Status, string Path, string Message);

public static class GameFolderValidator
{
    public static GameFolderCheck Validate(string? folderPath)
    {
        if (string.IsNullOrWhiteSpace(folderPath))
        {
            return new GameFolderCheck(
                GameFolderStatus.NotSet,
                string.Empty,
                "No game folder selected. Pick the folder that contains game_scarlett_master.exe.");
        }

        string trimmed = folderPath.Trim();
        try
        {
            string? root = Path.GetPathRoot(trimmed);
            if (!string.IsNullOrEmpty(root) && root.Length >= 2 && root[1] == ':')
            {
                var drive = new DriveInfo(root);
                if (!drive.IsReady)
                {
                    return new GameFolderCheck(
                        GameFolderStatus.DriveUnavailable,
                        trimmed,
                        $"Drive {root.TrimEnd('\\')} is not connected or not ready. Reconnect the drive or pick another game folder.");
                }
            }
        }
        catch
        {
            return new GameFolderCheck(
                GameFolderStatus.DriveUnavailable,
                trimmed,
                "The drive for the game folder is not available. Reconnect it or pick another folder.");
        }

        if (!Directory.Exists(trimmed))
        {
            return new GameFolderCheck(
                GameFolderStatus.FolderMissing,
                trimmed,
                "The saved game folder no longer exists. Pick the game folder again.");
        }

        string gameExe = Path.Combine(trimmed, PackagePaths.GameExecutableName);
        if (!File.Exists(gameExe))
        {
            return new GameFolderCheck(
                GameFolderStatus.MissingExecutable,
                trimmed,
                $"This folder does not contain {PackagePaths.GameExecutableName}. Pick the folder with the Xbox Series game files.");
        }

        return new GameFolderCheck(GameFolderStatus.Valid, trimmed, "Game folder verified.");
    }
}
