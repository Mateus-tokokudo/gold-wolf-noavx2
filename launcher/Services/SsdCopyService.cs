using System.IO;
using GoldWolf.Models;

namespace GoldWolf.Services;

/// The copy on an SSD of what the game reads from a hard drive. Only there when the player picks a
/// size; it lies in the data folder of Gold Wolf, and "Off" deletes it.
public static class SsdCopyService
{
    /// Left free on the drive in any case; the engine keeps to the same number.
    public const int KeepFreeGb = 20;

    private static readonly string[] Files = ["hdd-copy.bin", "hdd-copy.idx", "hdd-copy.new"];

    public static string FolderOf(PackagePaths paths) => Path.Combine(paths.DataDir, "hdd-copy");

    /// Of use only with the game on a hard drive and Gold Wolf on a drive that is none.
    public static bool IsOffered(bool hddMode, bool? dataOnHdd) => hddMode && dataOnHdd == false;

    /// The sizes that fit, with what an earlier copy already takes counted as free.
    public static IReadOnlyList<int> SizesThatFit(double freeGb, double copyGb) =>
        [.. LauncherSettings.SsdCopySizes.Where(gb => gb == 0 || freeGb + copyGb >= gb + KeepFreeGb)];

    public static IReadOnlyList<int> SizesThatFit(PackagePaths paths)
    {
        try
        {
            var drive = new DriveInfo(Path.GetPathRoot(Path.GetFullPath(paths.DataDir))!);
            return SizesThatFit(drive.AvailableFreeSpace / (double)(1L << 30), SizeOf(paths) / (double)(1L << 30));
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException)
        {
            return [0];
        }
    }

    public static long SizeOf(PackagePaths paths)
    {
        long bytes = 0;
        foreach (string name in Files)
        {
            var file = new FileInfo(Path.Combine(FolderOf(paths), name));
            bytes += file.Exists ? file.Length : 0;
        }

        return bytes;
    }

    /// For the start of the game.
    public static void Apply(IDictionary<string, string> env, PackagePaths paths, int gb, bool offered)
    {
        if (!offered || gb == 0)
        {
            env.Remove("OLDWOLF_SSD_COPY_GB");
            env.Remove("OLDWOLF_SSD_COPY_DIR");
            return;
        }

        env["OLDWOLF_SSD_COPY_GB"] = gb.ToString(System.Globalization.CultureInfo.InvariantCulture);
        env["OLDWOLF_SSD_COPY_DIR"] = FolderOf(paths);
    }

    /// Takes away our own files and nothing else. False while the game holds them.
    public static bool Delete(PackagePaths paths)
    {
        try
        {
            string folder = FolderOf(paths);
            if (!Directory.Exists(folder))
            {
                return true;
            }

            foreach (string name in Files)
            {
                File.Delete(Path.Combine(folder, name));
            }

            if (!Directory.EnumerateFileSystemEntries(folder).Any())
            {
                Directory.Delete(folder);
            }

            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }
}
