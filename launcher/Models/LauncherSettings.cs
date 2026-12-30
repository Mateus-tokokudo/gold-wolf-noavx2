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
