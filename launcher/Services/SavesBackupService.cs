using System.Globalization;
using System.IO;
using GoldWolf.Models;

namespace GoldWolf.Services;

public sealed record SavesBackupResult(bool Ran, int FilesCopied, string? BackupPath, string? Error);

/// Copies existing saves before the first game start. Never deletes or overwrites any save file.
public static class SavesBackupService
{
    public static SavesBackupResult BackupBeforeFirstStart(PackagePaths paths, LauncherSettings settings, string gameFolder)
    {
        if (settings.InitialSavesBackedUp)
        {
            return new SavesBackupResult(false, 0, null, null);
        }

        try
        {
            paths.EnsureDataDirectories();

            var sources = new List<(string Label, string Dir)>();
            var seenDirs = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            void AddSource(string label, string dir)
            {
                if (string.IsNullOrWhiteSpace(dir) || !Directory.Exists(dir))
                {
                    return;
                }

                string full = Path.GetFullPath(dir).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
                if (seenDirs.Add(full))
                {
                    sources.Add((label, dir));
                }
            }

            AddSource("title-saves", paths.SavesDir);
            AddSource("data-saves", paths.LegacySavesDir);
            AddSource("game-saves", Path.Combine(gameFolder, "saves"));

            var filesToCopy = new List<(string Label, string SourceRoot, string FilePath)>();
            foreach (var (label, dir) in sources)
            {
                foreach (string file in Directory.EnumerateFiles(dir, "*", SearchOption.AllDirectories))
                {
                    filesToCopy.Add((label, dir, file));
                }
            }

            if (filesToCopy.Count == 0)
            {
                settings.InitialSavesBackedUp = true;
                settings.Save(paths.SettingsPath);
                return new SavesBackupResult(true, 0, null, null);
            }

            Directory.CreateDirectory(paths.SavesBackupDir);
            string stamp = DateTime.Now.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture);
            string backupRoot = Path.Combine(paths.SavesBackupDir, $"first-start-{stamp}");
            int suffix = 1;
            while (Directory.Exists(backupRoot))
            {
                backupRoot = Path.Combine(paths.SavesBackupDir, $"first-start-{stamp}-{suffix++}");
            }

            Directory.CreateDirectory(backupRoot);
            int copied = 0;
            foreach (var (label, sourceRoot, filePath) in filesToCopy)
            {
                string rel = Path.GetRelativePath(sourceRoot, filePath);
                string dest = Path.Combine(backupRoot, label, rel);
                string? destDir = Path.GetDirectoryName(dest);
                if (!string.IsNullOrEmpty(destDir))
                {
                    Directory.CreateDirectory(destDir);
                }

                // Never overwrite any existing file.
                if (!File.Exists(dest))
                {
                    File.Copy(filePath, dest, overwrite: false);
                    copied++;
                }
            }

            settings.InitialSavesBackedUp = true;
            settings.Save(paths.SettingsPath);
            return new SavesBackupResult(true, copied, backupRoot, null);
        }
        catch (Exception ex)
        {
            return new SavesBackupResult(false, 0, null, ex.Message);
        }
    }
}
