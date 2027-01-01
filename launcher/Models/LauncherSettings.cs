using System.IO;
using System.Text.Json;

namespace GoldWolf.Models;

public sealed class LauncherSettings
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
    };

    public string GameFolder { get; set; } = string.Empty;
    public string Language { get; set; } = string.Empty;

    public bool CheckForUpdates { get; set; } = true;
    public string SkippedUpdate { get; set; } = string.Empty;

    // Launcher-only game start switches (written to process env on Play, never live.txt).
    public string HudMode { get; set; } = "off"; // "off", "compact", "full"
    public bool TrainerEnabled { get; set; }
    // The small trainer of 0.1.5 and before instead of Kerosene.
    public bool OldTrainer { get; set; }

    // Hard drive mode: "auto" follows the drive the game is on, "on" and "off" are the player's word.
    public string HddMode { get; set; } = "auto";

    public static string NormalizeHddMode(string? raw) => (raw ?? string.Empty).Trim().ToLowerInvariant() switch
    {
        "on" => "on",
        "off" => "off",
        _ => "auto",
    };

    /// A drive Windows does not know the kind of (null) counts as no hard drive.
    public bool UseHddMode(bool? gameOnHdd) => NormalizeHddMode(HddMode) switch
    {
        "on" => true,
        "off" => false,
        _ => gameOnHdd == true,
    };

    // GB on the SSD for a copy of what is read from the hard drive; 0: none. Only the player turns it on.
    public int SsdCopyGb { get; set; }

    public static readonly int[] SsdCopySizes = [0, 10, 20, 40];

    public static int NormalizeSsdCopy(int gb) => SsdCopySizes.Contains(gb) ? gb : 0;

    // The title's own upscaler instead of FSR (red glow over people), picked here by the player for
    // a PC where the game does not start with FSR. live.txt alone does not say who picked it: the
    // presets of the in-game menu write UPSCALER=0 too.
    public bool TitleUpscaler { get; set; }

    public bool PrepareCompleted { get; set; }
    public bool PrepareInProgress { get; set; }
    public int PrepareStepIndex { get; set; }
    public int PrepareLastDone { get; set; }
    public int PrepareLastTotal { get; set; }
    public string PrepareStageName { get; set; } = string.Empty;

    public string PreparedEngineVersion { get; set; } = string.Empty;
    public string PreparedEngineFingerprint { get; set; } = string.Empty;
    public string PreparedDriverVersion { get; set; } = string.Empty;

    public bool InitialSavesBackedUp { get; set; }

    public static LauncherSettings Load(string path)
    {
        try
        {
            if (!File.Exists(path))
            {
                return new LauncherSettings();
            }

            string json = File.ReadAllText(path);
            return JsonSerializer.Deserialize<LauncherSettings>(json, JsonOptions) ?? new LauncherSettings();
        }
        catch
        {
            return new LauncherSettings();
        }
    }

    public void Save(string path)
    {
        try
        {
            string? dir = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(dir))
            {
                Directory.CreateDirectory(dir);
            }

            string tmp = path + ".tmp";
            string json = JsonSerializer.Serialize(this, JsonOptions);
            File.WriteAllText(tmp, json);
            File.Move(tmp, path, overwrite: true);
        }
        catch
        {
            // Keep running even if disk write fails; caller surfaces disk space checks separately.
        }
    }
}
