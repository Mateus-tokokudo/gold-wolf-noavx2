using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;
using GoldWolf.Services;

namespace GoldWolf.Models;

public sealed class EngineProfile
{
    [JsonPropertyName("version")]
    public string Version { get; set; } = string.Empty;

    [JsonPropertyName("prepare")]
    public List<List<string>> Prepare { get; set; } = [];

    [JsonPropertyName("play")]
    public List<string> Play { get; set; } = [];

    [JsonPropertyName("env")]
    public Dictionary<string, string> Env { get; set; } = [];

    [JsonPropertyName("env_ram16")]
    public Dictionary<string, string> EnvRam16 { get; set; } = [];

    /// <summary>For a game folder on a hard drive: its one head reads one thing at a time.</summary>
    [JsonPropertyName("env_hdd")]
    public Dictionary<string, string> EnvHdd { get; set; } = [];

    public IReadOnlyList<string> ExpandArguments(IReadOnlyList<string> templateArgs, PackagePaths paths, string gameFolder)
    {
        var result = new List<string>(templateArgs.Count);
        foreach (string arg in templateArgs)
        {
            result.Add(ExpandTokens(arg, paths, gameFolder));
        }

        return result;
    }

    public Dictionary<string, string> BuildEnvironment(PackagePaths paths, string gameFolder, bool under24GbRam, bool gameOnHdd = false)
    {
        var map = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        if (Env is not null)
        {
            foreach (var (key, value) in Env)
            {
                if (string.IsNullOrWhiteSpace(key))
                {
                    continue;
                }

                string raw = value ?? string.Empty;
                string expanded = ExpandTokens(raw, paths, gameFolder);
                if (IsMissingOptionalEngineFile(raw, expanded))
                {
                    continue;
                }

                map[key] = expanded;
            }
        }

        if (under24GbRam && EnvRam16 is not null)
        {
            foreach (var (key, value) in EnvRam16)
            {
                if (string.IsNullOrWhiteSpace(key))
                {
                    continue;
                }

                string raw = value ?? string.Empty;
                string expanded = ExpandTokens(raw, paths, gameFolder);
                if (IsMissingOptionalEngineFile(raw, expanded))
                {
                    continue;
                }

                map[key] = expanded;
            }
        }

        if (gameOnHdd && EnvHdd is not null)
        {
            foreach (var (key, value) in EnvHdd)
            {
                if (string.IsNullOrWhiteSpace(key))
                {
                    continue;
                }

                string raw = value ?? string.Empty;
                string expanded = ExpandTokens(raw, paths, gameFolder);
                if (IsMissingOptionalEngineFile(raw, expanded))
                {
                    continue;
                }

                map[key] = expanded;
            }
        }

        return map;
    }

    private static bool IsMissingOptionalEngineFile(string templateValue, string expanded)
    {
        if (templateValue.Contains("{engine}\\lists\\", StringComparison.OrdinalIgnoreCase)
            || templateValue.Contains("{engine}/lists/", StringComparison.OrdinalIgnoreCase))
        {
            return !File.Exists(expanded);
        }

        return false;
    }

    private static string ExpandTokens(string value, PackagePaths paths, string gameFolder)
    {
        string normalizedGame = gameFolder.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        return value
            .Replace("{game}", normalizedGame, StringComparison.OrdinalIgnoreCase)
            .Replace("{engine}", paths.EngineDir, StringComparison.OrdinalIgnoreCase)
            .Replace("{data}", paths.DataDir, StringComparison.OrdinalIgnoreCase);
    }
}

public sealed record ProfileLoadResult(EngineProfile? Profile, string? ErrorTitle, string? ErrorDetail)
{
    public bool IsOk => Profile is not null;
}

public static class EngineProfileLoader
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true,
        PropertyNameCaseInsensitive = true,
    };

    public static ProfileLoadResult Load(PackagePaths paths)
    {
        if (!File.Exists(paths.ProfileJsonPath))
        {
            return new ProfileLoadResult(
                null,
                "Engine profile is missing",
                "engine\\profile.json was not found. Re-extract the Gold Wolf package folder so the engine folder is complete.");
        }

        try
        {
            string raw = File.ReadAllText(paths.ProfileJsonPath);
            if (string.IsNullOrWhiteSpace(raw))
            {
                return new ProfileLoadResult(
                    null,
                    "Engine profile is empty",
                    "engine\\profile.json is empty. Re-extract the Gold Wolf package folder.");
            }

            var profile = JsonSerializer.Deserialize<EngineProfile>(raw, JsonOptions);
            if (profile is null)
            {
                return new ProfileLoadResult(
                    null,
                    "Engine profile is broken",
                    "engine\\profile.json could not be read. Re-extract the Gold Wolf package folder.");
            }

            if (string.IsNullOrWhiteSpace(profile.Version))
            {
                return new ProfileLoadResult(
                    null,
                    "Engine profile is broken",
                    "engine\\profile.json is missing its version field.");
            }

            if (profile.Play is null || profile.Play.Count == 0 || profile.Play.Any(string.IsNullOrWhiteSpace))
            {
                return new ProfileLoadResult(
                    null,
                    "Engine profile is broken",
                    "engine\\profile.json is missing a valid play command.");
            }

            profile.Prepare ??= [];
            profile.Env ??= [];
            profile.EnvRam16 ??= [];
            profile.EnvHdd ??= [];
            foreach (var step in profile.Prepare)
            {
                if (step is null || step.Count == 0 || step.Any(string.IsNullOrWhiteSpace))
                {
                    return new ProfileLoadResult(
                        null,
                        "Engine profile is broken",
                        "engine\\profile.json has an empty prepare step.");
                }
            }

            return new ProfileLoadResult(profile, null, null);
        }
        catch (JsonException ex)
        {
            return new ProfileLoadResult(
                null,
                "Engine profile is broken",
                $"engine\\profile.json is not valid JSON ({ex.Message}). Re-extract the package folder.");
        }
        catch (Exception ex)
        {
            return new ProfileLoadResult(
                null,
                "Engine profile could not be read",
                $"Could not open engine\\profile.json ({ex.Message}).");
        }
    }
}
