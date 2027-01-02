using System.Globalization;
using System.IO;
using System.Text;

namespace GoldWolf.Services;

public enum QualityPreset
{
    Potato,
    Balanced,
    Console,
    Custom,
}

public sealed record GameLiveSettings(
    int Upscaler,
    int RenderScale,
    int FrameGen,
    int FrameGenerator,
    QualityPreset QualityPreset,
    IReadOnlyDictionary<string, int> LookValues);

/// Reads and writes data\live.txt shared with the in-game menu.
/// Preserves every foreign line, comment, blank line, and line ending byte-for-byte.
public static class LiveSettingsService
{
    public const string KeyUpscaler = "UPSCALER";
    public const string KeyRenderScale = "RENDER_SCALE";
    public const string KeyFrameGen = "FRAME_GEN";
    public const string KeyFrameGenerator = "FRAME_GENERATOR";

    public const int DefaultUpscaler = 1;
    public const int DefaultRenderScale = 66;
    public static readonly int[] ValidRenderScales = [20, 33, 50, 66, 0, 75, 100];
    public static readonly int[] ValidUpscalers = [0, 1];
    public static readonly int[] ValidFrameGens = [0, 2, 3, 4, 5, 6];
    public static readonly int[] ValidFrameGenerators = [0, 1];

    public static bool NeedsRenderRoom(int renderScale) => renderScale is 75 or 100;

    public sealed record LookSpec(string Key, int ConsoleDefault, int Potato, int Balanced, int Min, int Max);

    // Exact 12 LOOK_* definitions from engine hud/menu.rs (LOOKS[0..11]) and live.rs (DEFS),
    // plus LOOK_AMBIENT_OUTSIDE (0..100, default 0 in all three presets).
    public static readonly LookSpec[] LookSpecs =
    [
        new("LOOK_OBJECTS",         100,  10,  50,  0,  400),
        new("LOOK_TREES",           100,  10,  50,  0,  400),
        new("LOOK_TREE_LEVEL",       -1,   0,   1, -1,    3),
        new("LOOK_VEHICLES",        100,  10,  50,  0,  400),
        new("LOOK_SKYLINE",         100,   0,  50,  0,  400),
        new("LOOK_SMALL",           100, 500, 150,  0, 1000),
        new("LOOK_LIGHTS",          100,  10,  50,  0,  400),
        new("LOOK_DETAIL_LEVEL",     -1,   0,  -1, -1,    3),
        new("LOOK_CROWD",           100,  25,  75,  0,  150),
        new("LOOK_TRAFFIC",         100,  25,  75,  0,  150),
        new("LOOK_AMBIENT",           5,   5,   5,  0,  400),
        new("LOOK_AMBIENT_OUTSIDE",   0,   0,   0,  0,  100),
    ];

    private static readonly Dictionary<string, LookSpec> LookByKey =
        LookSpecs.ToDictionary(s => s.Key, StringComparer.OrdinalIgnoreCase);

    public static GameLiveSettings Defaults()
    {
        var looks = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        foreach (var spec in LookSpecs)
        {
            looks[spec.Key] = spec.ConsoleDefault;
        }

        return new GameLiveSettings(DefaultUpscaler, DefaultRenderScale, 0, 0, QualityPreset.Console, looks);
    }

    public static GameLiveSettings Read(string liveFilePath)
    {
        int upscaler = DefaultUpscaler;
        int renderScale = DefaultRenderScale;
        int frameGen = 0;
        int frameGenerator = 0;
        var looks = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        foreach (var spec in LookSpecs)
        {
            looks[spec.Key] = spec.ConsoleDefault;
        }

        try
        {
            if (!File.Exists(liveFilePath))
            {
                return new GameLiveSettings(upscaler, renderScale, frameGen, frameGenerator, QualityPreset.Console, looks);
            }

            string text = File.ReadAllText(liveFilePath, Encoding.UTF8);
            foreach (string rawLine in text.Split('\n'))
            {
                string line = rawLine.TrimEnd('\r');
                int hash = line.IndexOf('#');
                if (hash >= 0)
                {
                    line = line[..hash];
                }

                line = line.Trim();
                if (line.Length == 0)
                {
                    continue;
                }

                int eq = line.IndexOf('=');
                if (eq <= 0)
                {
                    continue;
                }

                string key = NormalizeKey(line[..eq]);
                string valStr = line[(eq + 1)..].Trim();
                if (!int.TryParse(valStr, NumberStyles.Integer, CultureInfo.InvariantCulture, out int val))
                {
                    continue;
                }

                if (key.Equals(KeyUpscaler, StringComparison.OrdinalIgnoreCase))
                {
                    upscaler = Array.IndexOf(ValidUpscalers, val) >= 0 ? val : DefaultUpscaler;
                }
                else if (key.Equals(KeyRenderScale, StringComparison.OrdinalIgnoreCase))
                {
                    renderScale = Array.IndexOf(ValidRenderScales, val) >= 0 ? val : DefaultRenderScale;
                }
                else if (key.Equals(KeyFrameGen, StringComparison.OrdinalIgnoreCase))
                {
                    frameGen = Array.IndexOf(ValidFrameGens, val) >= 0 ? val : 0;
                }
                else if (key.Equals(KeyFrameGenerator, StringComparison.OrdinalIgnoreCase))
                {
                    frameGenerator = Array.IndexOf(ValidFrameGenerators, val) >= 0 ? val : 0;
                }
                else if (LookByKey.TryGetValue(key, out var spec))
                {
                    looks[spec.Key] = (val >= spec.Min && val <= spec.Max) ? val : spec.ConsoleDefault;
                }
            }
        }
        catch
        {
            return Defaults();
        }

        return new GameLiveSettings(upscaler, renderScale, frameGen, frameGenerator, DetectPreset(looks), looks);
    }

    public static QualityPreset DetectPreset(IReadOnlyDictionary<string, int> looks)
    {
        bool isConsole = true;
        bool isBalanced = true;
        bool isPotato = true;

        foreach (var spec in LookSpecs)
        {
            int v = looks.TryGetValue(spec.Key, out int found) ? found : spec.ConsoleDefault;
            if (v != spec.ConsoleDefault) isConsole = false;
            if (v != spec.Balanced) isBalanced = false;
            if (v != spec.Potato) isPotato = false;
        }

        if (isConsole) return QualityPreset.Console;
        if (isBalanced) return QualityPreset.Balanced;
        if (isPotato) return QualityPreset.Potato;
        return QualityPreset.Custom;
    }

    public static Dictionary<string, int> PresetLookValues(QualityPreset preset)
    {
        var map = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        foreach (var spec in LookSpecs)
        {
            map[spec.Key] = preset switch
            {
                QualityPreset.Potato => spec.Potato,
                QualityPreset.Balanced => spec.Balanced,
                _ => spec.ConsoleDefault,
            };
        }

        return map;
    }

    public static void WriteSingle(string liveFilePath, string key, int value)
    {
        WriteUpdates(liveFilePath, new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase) { [key] = value });
    }

    public static void WriteQualityPreset(string liveFilePath, QualityPreset preset)
    {
        if (preset == QualityPreset.Custom)
        {
            return;
        }

        WriteUpdates(liveFilePath, PresetLookValues(preset));
    }

    public static void WriteAllDefaults(string liveFilePath)
    {
        var updates = PresetLookValues(QualityPreset.Console);
        updates[KeyUpscaler] = DefaultUpscaler;
        updates[KeyRenderScale] = DefaultRenderScale;
        updates[KeyFrameGen] = 0;
        updates[KeyFrameGenerator] = 0;
        WriteUpdates(liveFilePath, updates);
    }

    /// Updates ONLY the keys in `updates`; every other line, comment, blank line, and foreign key stays byte-for-byte intact.
    /// Writes UTF-8 without BOM to a temporary file beside `liveFilePath` and replaces atomically.
    public static void WriteUpdates(string liveFilePath, IReadOnlyDictionary<string, int> updates)
    {
        if (updates.Count == 0)
        {
            return;
        }

        string? dir = Path.GetDirectoryName(liveFilePath);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }

        var utf8NoBom = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
        var writtenKeys = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var output = new StringBuilder();
        string defaultNewLine = "\n";

        if (File.Exists(liveFilePath))
        {
            byte[] rawBytes = File.ReadAllBytes(liveFilePath);
            // Strip UTF-8 BOM only if present on input; output is always UTF-8 without BOM.
            int offset = rawBytes.Length >= 3 && rawBytes[0] == 0xEF && rawBytes[1] == 0xBB && rawBytes[2] == 0xBF ? 3 : 0;
            string existing = utf8NoBom.GetString(rawBytes, offset, rawBytes.Length - offset);
            if (existing.Contains("\r\n", StringComparison.Ordinal))
            {
                defaultNewLine = "\r\n";
            }

            // Walk line by line preserving exact original line endings for every untouched line.
            int pos = 0;
            while (pos < existing.Length)
            {
                int lf = existing.IndexOf('\n', pos);
                int lineEnd = lf >= 0 ? lf : existing.Length;
                bool hasCr = lineEnd > pos && existing[lineEnd - 1] == '\r';
                int contentEnd = hasCr ? lineEnd - 1 : lineEnd;
                string lineContent = existing[pos..contentEnd];
                string lineEnding = lf >= 0 ? (hasCr ? "\r\n" : "\n") : string.Empty;

                if (TryExtractAssignmentKey(lineContent, out string key) && updates.TryGetValue(key, out int newVal))
                {
                    if (!writtenKeys.Contains(key))
                    {
                        output.Append(CanonicalKey(key));
                        output.Append('=');
                        output.Append(newVal.ToString(CultureInfo.InvariantCulture));
                        output.Append(lineEnding);
                        writtenKeys.Add(key);
                    }
                    // If duplicate lines for the same managed key existed, keep only the first updated line.
                }
                else
                {
                    output.Append(lineContent);
                    output.Append(lineEnding);
                }

                pos = lf >= 0 ? lf + 1 : existing.Length;
            }

            if (output.Length > 0 && output[^1] != '\n' && updates.Keys.Any(k => !writtenKeys.Contains(k)))
            {
                output.Append(defaultNewLine);
            }
        }

        // Append any updated keys that were not yet present in the file, in deterministic order.
        foreach (string key in OrderedKeys(updates.Keys))
        {
            if (writtenKeys.Add(key))
            {
                output.Append(CanonicalKey(key));
                output.Append('=');
                output.Append(updates[key].ToString(CultureInfo.InvariantCulture));
                output.Append(defaultNewLine);
            }
        }

        string tmpPath = liveFilePath + ".tmp";
        File.WriteAllText(tmpPath, output.ToString(), utf8NoBom);
        File.Move(tmpPath, liveFilePath, overwrite: true);
    }

    private static bool TryExtractAssignmentKey(string lineContent, out string key)
    {
        key = string.Empty;
        string active = lineContent;
        int hash = active.IndexOf('#');
        if (hash >= 0)
        {
            active = active[..hash];
        }

        active = active.Trim();
        if (active.Length == 0)
        {
            return false;
        }

        int eq = active.IndexOf('=');
        if (eq <= 0)
        {
            return false;
        }

        key = NormalizeKey(active[..eq]);
        return key.Length > 0;
    }

    private static string NormalizeKey(string raw)
    {
        string k = raw.Trim();
        if (k.StartsWith("OLDWOLF_", StringComparison.OrdinalIgnoreCase))
        {
            k = k[8..];
        }

        return k;
    }

    private static string CanonicalKey(string key) => key.ToUpperInvariant();

    private static IEnumerable<string> OrderedKeys(IEnumerable<string> keys)
    {
        var set = new HashSet<string>(keys, StringComparer.OrdinalIgnoreCase);
        string[] order =
        [
            KeyUpscaler,
            KeyRenderScale,
            KeyFrameGen,
            KeyFrameGenerator,
            .. LookSpecs.Select(s => s.Key),
        ];

        foreach (string k in order)
        {
            if (set.Remove(k))
            {
                yield return k;
            }
        }

        foreach (string extra in set)
        {
            yield return extra;
        }
    }
}
