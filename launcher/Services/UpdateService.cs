using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace GoldWolf.Services;

public sealed record UpdateInfo(
    Version Version,
    string Tag,
    string PageUrl,
    string ZipUrl,
    long ZipBytes,
    string? Sha256);

public enum UpdateCheckStatus
{
    UpdateFound,
    UpToDate,
    Failed,
}

public sealed record UpdateCheckResult(UpdateCheckStatus Status, UpdateInfo? Info);

public readonly record struct UpdateDownloadProgress(long DoneBytes, long TotalBytes, double Fraction);

/// Checks GitHub releases, downloads with HTTP Range resume, verifies mandatory SHA-256 digest, and unpacks safely.
public static class UpdateService
{
    public const string Repo = "bymsec/gold-wolf";
    public const string AssetName = "GoldWolf-win-x64.zip";

    private const string ClientUserAgent = "GoldWolf-launcher";
    private const double BytesPerGb = 1024.0 * 1024.0 * 1024.0;
    private const long DiskSafetyBufferBytes = 100L * 1024 * 1024;

    private static readonly HttpClient CheckHttp = CreateClient(TimeSpan.FromSeconds(15));

    private static HttpClient CreateClient(TimeSpan timeout)
    {
        var http = new HttpClient { Timeout = timeout };
        http.DefaultRequestHeaders.UserAgent.ParseAdd(ClientUserAgent);
        http.DefaultRequestHeaders.Accept.ParseAdd("application/vnd.github+json");
        return http;
    }

    public static Version CurrentVersion
    {
        get
        {
            var v = Assembly.GetEntryAssembly()?.GetName().Version ?? new Version(0, 1, 0, 0);
            return new Version(v.Major, v.Minor, Math.Max(v.Build, 0), Math.Max(v.Revision, 0));
        }
    }

    public static string FormatVersion(Version v) =>
        v.Revision > 0 ? v.ToString(4) : v.ToString(3);

    public static string CurrentVersionText => FormatVersion(CurrentVersion);

    public static bool IsDevBuild(string installDir) =>
        installDir.Contains(@"\bin\Release\", StringComparison.OrdinalIgnoreCase)
        || installDir.Contains(@"\bin\Debug\", StringComparison.OrdinalIgnoreCase);

    /// Accepts GOLDWOLF_UPDATE_TEST_URL ONLY if it is http://127.0.0.1:<port>/. No other bypass.
    public static string? GetValidatedTestBaseUrl()
    {
        string? raw = Environment.GetEnvironmentVariable("GOLDWOLF_UPDATE_TEST_URL");
        if (string.IsNullOrWhiteSpace(raw))
        {
            return null;
        }

        if (!Uri.TryCreate(raw.Trim(), UriKind.Absolute, out var uri))
        {
            return null;
        }

        if (!string.Equals(uri.Scheme, "http", StringComparison.OrdinalIgnoreCase)
            || !string.Equals(uri.Host, "127.0.0.1", StringComparison.Ordinal)
            || uri.Port <= 0
            || uri.IsDefaultPort)
        {
            return null;
        }

        return $"http://127.0.0.1:{uri.Port}/";
    }

    public static async Task<UpdateCheckResult> CheckAsync(CancellationToken ct = default)
    {
        try
        {
            string? testBase = GetValidatedTestBaseUrl();
            string releasesUrl = testBase is not null
                ? $"{testBase}releases?per_page=15"
                : $"https://api.github.com/repos/{Repo}/releases?per_page=15";

            string allowedAssetPrefix = testBase is not null
                ? testBase
                : $"https://github.com/{Repo}/releases/download/";

            using var response = await CheckHttp.GetAsync(releasesUrl, ct);
            if (!response.IsSuccessStatusCode)
            {
                return new UpdateCheckResult(UpdateCheckStatus.Failed, null);
            }

            await using var stream = await response.Content.ReadAsStreamAsync(ct);
            using var doc = await JsonDocument.ParseAsync(stream, cancellationToken: ct);
            if (doc.RootElement.ValueKind != JsonValueKind.Array)
            {
                return new UpdateCheckResult(UpdateCheckStatus.Failed, null);
            }

            Version current = CurrentVersion;
            UpdateInfo? best = null;

            foreach (var release in doc.RootElement.EnumerateArray())
            {
                if (release.TryGetProperty("draft", out var draftProp) && draftProp.ValueKind == JsonValueKind.True)
                {
                    continue;
                }

                string tag = release.TryGetProperty("tag_name", out var tagProp) ? (tagProp.GetString() ?? string.Empty) : string.Empty;
                if (!TryParseTag(tag, out var version) || version <= current)
                {
                    continue;
                }

                if (best is not null && version <= best.Version)
                {
                    continue;
                }

                if (!release.TryGetProperty("assets", out var assetsProp) || assetsProp.ValueKind != JsonValueKind.Array)
                {
                    continue;
                }

                string pageUrl = release.TryGetProperty("html_url", out var htmlProp) && htmlProp.ValueKind == JsonValueKind.String
                    ? (htmlProp.GetString() ?? $"https://github.com/{Repo}/releases")
                    : $"https://github.com/{Repo}/releases";

                foreach (var asset in assetsProp.EnumerateArray())
                {
                    string name = asset.TryGetProperty("name", out var nameProp) ? (nameProp.GetString() ?? string.Empty) : string.Empty;
                    if (!string.Equals(name, AssetName, StringComparison.OrdinalIgnoreCase))
                    {
                        continue;
                    }

                    string url = asset.TryGetProperty("browser_download_url", out var urlProp) ? (urlProp.GetString() ?? string.Empty) : string.Empty;
                    if (!url.StartsWith(allowedAssetPrefix, StringComparison.OrdinalIgnoreCase))
                    {
                        continue;
                    }

                    long size = asset.TryGetProperty("size", out var sizeProp) && sizeProp.TryGetInt64(out long s) ? s : 0;
                    string? sha = ParseSha256Digest(asset);
                    best = new UpdateInfo(version, tag, pageUrl, url, size, sha);
                    break;
                }
            }

            return best is not null
                ? new UpdateCheckResult(UpdateCheckStatus.UpdateFound, best)
                : new UpdateCheckResult(UpdateCheckStatus.UpToDate, null);
        }
        catch
        {
            return new UpdateCheckResult(UpdateCheckStatus.Failed, null);
        }
    }

    private static string? ParseSha256Digest(JsonElement asset)
    {
        if (!asset.TryGetProperty("digest", out var digestProp) || digestProp.ValueKind != JsonValueKind.String)
        {
            return null;
        }

        string raw = (digestProp.GetString() ?? string.Empty).Trim();
        if (!raw.StartsWith("sha256:", StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }

        string hex = raw["sha256:".Length..].Trim().ToLowerInvariant();
        if (hex.Length != 64)
        {
            return null;
        }

        foreach (char c in hex)
        {
            bool isHex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
            if (!isHex)
            {
                return null;
            }
        }

        return hex;
    }

    public static bool TryParseTag(string tag, out Version version)
    {
        string t = tag.Trim().TrimStart('v', 'V');
        int cut = t.IndexOfAny(['-', '+', ' ']);
        if (cut >= 0)
        {
            t = t[..cut];
        }

        if (Version.TryParse(t, out var v) && v is not null)
        {
            version = new Version(v.Major, v.Minor, Math.Max(v.Build, 0), Math.Max(v.Revision, 0));
            return true;
        }

        version = new Version(0, 0, 0, 0);
        return false;
    }

    public static bool IsInstallDirWritable(string installDir)
    {
        if (Environment.GetEnvironmentVariable("GOLDWOLF_INSTALL_READONLY") == "1")
        {
            return false;
        }

        try
        {
            string probe = Path.Combine(installDir, $".goldwolf-write-test-{Environment.ProcessId}");
            File.WriteAllText(probe, "");
            File.Delete(probe);
            return true;
        }
        catch
        {
            return false;
        }
    }

    public static double? CheckMissingDiskSpaceGb(string installDir, long zipBytes)
    {
        long zipSize = Math.Max(zipBytes, 50L * 1024 * 1024);
        long unpackedEstimate = (long)(zipSize * 1.4);
        long oldInstallBytes = ComputeNonDataInstallBytes(installDir);

        string tempDir = GetUpdateTempRoot();
        string? tempRoot = Path.GetPathRoot(Path.GetFullPath(tempDir));
        string? installRoot = Path.GetPathRoot(Path.GetFullPath(installDir));
        bool sameDrive = string.Equals(tempRoot, installRoot, StringComparison.OrdinalIgnoreCase);

        if (sameDrive)
        {
            long needed = zipSize + unpackedEstimate + oldInstallBytes + DiskSafetyBufferBytes;
            long free = GetDriveFreeBytes(installDir);
            if (free >= 0 && free < needed)
            {
                return Math.Max(0.1, (needed - free) / BytesPerGb);
            }

            return null;
        }

        long tempNeeded = zipSize + unpackedEstimate + DiskSafetyBufferBytes;
        long tempFree = GetDriveFreeBytes(tempDir);
        if (tempFree >= 0 && tempFree < tempNeeded)
        {
            return Math.Max(0.1, (tempNeeded - tempFree) / BytesPerGb);
        }

        long installNeeded = unpackedEstimate + oldInstallBytes + DiskSafetyBufferBytes;
        long installFree = GetDriveFreeBytes(installDir);
        if (installFree >= 0 && installFree < installNeeded)
        {
            return Math.Max(0.1, (installNeeded - installFree) / BytesPerGb);
        }

        return null;
    }

    private static long GetDriveFreeBytes(string path)
    {
        string? ov = Environment.GetEnvironmentVariable("GOLDWOLF_UPDATE_FREE_GB_OVERRIDE");
        if (!string.IsNullOrWhiteSpace(ov)
            && double.TryParse(ov, NumberStyles.Float, CultureInfo.InvariantCulture, out double forcedGb))
        {
            return (long)(Math.Max(0, forcedGb) * BytesPerGb);
        }

        try
        {
            string? root = Path.GetPathRoot(Path.GetFullPath(path));
            if (string.IsNullOrEmpty(root))
            {
                return -1;
            }

            var drive = new DriveInfo(root);
            return drive.IsReady ? drive.AvailableFreeSpace : -1;
        }
        catch
        {
            return -1;
        }
    }

    private static long ComputeNonDataInstallBytes(string installDir)
    {
        long total = 0;
        try
        {
            if (!Directory.Exists(installDir))
            {
                return 0;
            }

            foreach (string file in Directory.EnumerateFiles(installDir, "*", SearchOption.AllDirectories))
            {
                string rel = Path.GetRelativePath(installDir, file);
                if (IsProtectedDataPath(rel) || rel.StartsWith(".goldwolf-update", StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                try { total += new FileInfo(file).Length; } catch { }
            }
        }
        catch
        {
        }

        return total;
    }

    public static bool IsProtectedDataPath(string relativePath)
    {
        string norm = relativePath.Replace('/', '\\').TrimStart('\\');
        return norm.Equals("data", StringComparison.OrdinalIgnoreCase)
            || norm.StartsWith(@"data\", StringComparison.OrdinalIgnoreCase)
            || norm.Equals(@"engine\oldwolf-title", StringComparison.OrdinalIgnoreCase)
            || norm.StartsWith(@"engine\oldwolf-title\", StringComparison.OrdinalIgnoreCase);
    }

    public static string GetUpdateTempRoot()
    {
        string? custom = Environment.GetEnvironmentVariable("GOLDWOLF_UPDATE_TEMP_DIR");
        return !string.IsNullOrWhiteSpace(custom)
            ? custom
            : Path.Combine(Path.GetTempPath(), "GoldWolf-update");
    }

    public static void AppendUpdateLog(string logPath, string line)
    {
        try
        {
            string? dir = Path.GetDirectoryName(logPath);
            if (!string.IsNullOrEmpty(dir))
            {
                Directory.CreateDirectory(dir);
            }

            string entry = $"[{DateTime.Now:yyyy-MM-dd HH:mm:ss}] {line}{Environment.NewLine}";
            File.AppendAllText(logPath, entry, new UTF8Encoding(false));
        }
        catch
        {
        }
    }

    /// Downloads with HTTP Range resume, enforces mandatory SHA-256 digest, unpacks beside the zip,
    /// and validates GoldWolf.exe + engine\profile.json exist. Returns the unpacked package root directory.
    public static async Task<string> DownloadAndStageAsync(
        UpdateInfo update,
        string installDir,
        string logPath,
        IProgress<UpdateDownloadProgress> progress,
        CancellationToken ct)
    {
        // Mandatory SHA-256 digest: no digest = no install.
        if (string.IsNullOrWhiteSpace(update.Sha256))
        {
            AppendUpdateLog(logPath, $"refused {update.Tag}: missing SHA-256 digest");
            throw new InvalidDataException("This release has no SHA-256 checksum. Update refused.");
        }

        double? missingGb = CheckMissingDiskSpaceGb(installDir, update.ZipBytes);
        if (missingGb is double need)
        {
            AppendUpdateLog(logPath, string.Create(CultureInfo.InvariantCulture, $"refused {update.Tag}: missing {need:0.0} GB free space"));
            throw new IOException(string.Create(CultureInfo.InvariantCulture,
                $"Not enough free disk space. Free up {need:0.0} GB more and try again."));
        }

        string safeTag = SanitizePathSegment(update.Tag);
        string workDir = Path.Combine(GetUpdateTempRoot(), safeTag);
        Directory.CreateDirectory(workDir);

        string partPath = Path.Combine(workDir, AssetName + ".part");
        string zipPath = Path.Combine(workDir, AssetName);

        long existingBytes = 0;
        if (File.Exists(partPath))
        {
            existingBytes = new FileInfo(partPath).Length;
            if (update.ZipBytes > 0 && existingBytes > update.ZipBytes)
            {
                File.Delete(partPath);
                existingBytes = 0;
            }
        }

        AppendUpdateLog(logPath, $"download start {update.Tag} resume_from={existingBytes} total={update.ZipBytes}");

        bool alreadyComplete = update.ZipBytes > 0 && existingBytes == update.ZipBytes;
        if (!alreadyComplete)
        {
            using var downloadHttp = CreateClient(TimeSpan.FromMinutes(30));
            using var req = new HttpRequestMessage(HttpMethod.Get, update.ZipUrl);
            if (existingBytes > 0)
            {
                req.Headers.Range = new RangeHeaderValue(existingBytes, null);
            }

            using var response = await downloadHttp.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct);

            FileMode fileMode;
            long startOffset;
            long totalBytes;

            if (response.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable && update.ZipBytes > 0 && existingBytes == update.ZipBytes)
            {
                alreadyComplete = true;
                fileMode = FileMode.Open;
                startOffset = existingBytes;
                totalBytes = update.ZipBytes;
            }
            else if (existingBytes > 0 && response.StatusCode == HttpStatusCode.PartialContent)
            {
                fileMode = FileMode.Append;
                startOffset = existingBytes;
                totalBytes = response.Content.Headers.ContentRange?.Length
                    ?? (response.Content.Headers.ContentLength is long rem ? existingBytes + rem : update.ZipBytes);
                AppendUpdateLog(logPath, $"download resumed via HTTP 206 at {existingBytes} / {totalBytes}");
            }
            else
            {
                response.EnsureSuccessStatusCode();
                fileMode = FileMode.Create;
                startOffset = 0;
                totalBytes = response.Content.Headers.ContentLength ?? update.ZipBytes;
            }

            if (!alreadyComplete)
            {
                long done = startOffset;
                progress.Report(new UpdateDownloadProgress(done, totalBytes, totalBytes > 0 ? Math.Min(1.0, (double)done / totalBytes) : 0));

                await using var from = await response.Content.ReadAsStreamAsync(ct);
                await using var to = new FileStream(partPath, fileMode, FileAccess.Write, FileShare.None, 65536, useAsync: true);
                var buffer = new byte[65536];
                int read;
                try
                {
                    while ((read = await from.ReadAsync(buffer, ct)) > 0)
                    {
                        await to.WriteAsync(buffer.AsMemory(0, read), ct);
                        done += read;
                        progress.Report(new UpdateDownloadProgress(
                            done,
                            totalBytes,
                            totalBytes > 0 ? Math.Min(1.0, (double)done / totalBytes) : 0));
                    }

                    await to.FlushAsync(ct);
                }
                catch (OperationCanceledException)
                {
                    AppendUpdateLog(logPath, $"download cancelled at {done} bytes");
                    throw;
                }

                if (totalBytes > 0 && done < totalBytes)
                {
                    AppendUpdateLog(logPath, $"download cut off at {done} / {totalBytes} bytes (kept .part for resume)");
                    throw new IOException("The download was cut off. Click Update again to continue where it stopped.");
                }
            }
        }

        // Verify SHA-256 checksum on the downloaded file before unpacking.
        string actualSha;
        await using (var fs = File.OpenRead(partPath))
        {
            byte[] hash = await SHA256.HashDataAsync(fs, ct);
            actualSha = Convert.ToHexString(hash).ToLowerInvariant();
        }

        if (!string.Equals(actualSha, update.Sha256, StringComparison.OrdinalIgnoreCase))
        {
            try { File.Delete(partPath); } catch { }
            AppendUpdateLog(logPath, $"SHA-256 mismatch: expected {update.Sha256}, got {actualSha}");
            throw new InvalidDataException("The downloaded file does not match the release checksum. Nothing was changed.");
        }

        if (File.Exists(zipPath))
        {
            File.Delete(zipPath);
        }

        File.Move(partPath, zipPath);
        AppendUpdateLog(logPath, $"SHA-256 verified ({actualSha[..12]}...)");

        string unpackedDir = Path.Combine(workDir, "unpacked");
        if (Directory.Exists(unpackedDir))
        {
            Directory.Delete(unpackedDir, recursive: true);
        }

        Directory.CreateDirectory(unpackedDir);
        try
        {
            ExtractZipSafely(zipPath, unpackedDir);
        }
        catch (InvalidDataException ex) when (ex.Message != "The update archive contains an unsafe file path.")
        {
            try { File.Delete(zipPath); } catch { }
            try { Directory.Delete(unpackedDir, recursive: true); } catch { }
            AppendUpdateLog(logPath, $"corrupt zip: {ex.Message}");
            throw new InvalidDataException("The update archive is damaged and could not be unpacked. Nothing was changed.", ex);
        }

        string? stagedRoot = FindStagedPackageRoot(unpackedDir);
        if (stagedRoot is null)
        {
            try { Directory.Delete(unpackedDir, recursive: true); } catch { }
            AppendUpdateLog(logPath, "zip validation failed: missing GoldWolf.exe or engine\\profile.json");
            throw new InvalidDataException("The update archive is missing GoldWolf.exe or engine\\profile.json. Nothing was changed.");
        }

        AppendUpdateLog(logPath, $"unpacked and verified at {stagedRoot}");
        return stagedRoot;
    }

    private static void ExtractZipSafely(string zipPath, string destinationDir)
    {
        string destFull = Path.GetFullPath(destinationDir);
        if (!destFull.EndsWith(Path.DirectorySeparatorChar))
        {
            destFull += Path.DirectorySeparatorChar;
        }

        using var archive = ZipFile.OpenRead(zipPath);
        foreach (var entry in archive.Entries)
        {
            string target = Path.GetFullPath(Path.Combine(destFull, entry.FullName));
            if (!target.StartsWith(destFull, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidDataException("The update archive contains an unsafe file path.");
            }

            if (string.IsNullOrEmpty(entry.Name))
            {
                Directory.CreateDirectory(target);
            }
            else
            {
                string? parent = Path.GetDirectoryName(target);
                if (!string.IsNullOrEmpty(parent))
                {
                    Directory.CreateDirectory(parent);
                }

                entry.ExtractToFile(target, overwrite: true);
            }
        }
    }

    public static string? FindStagedPackageRoot(string unpackedDir)
    {
        static bool HasRequiredFiles(string dir) =>
            File.Exists(Path.Combine(dir, "GoldWolf.exe"))
            && File.Exists(Path.Combine(dir, "engine", "profile.json"));

        if (HasRequiredFiles(unpackedDir))
        {
            return unpackedDir;
        }

        foreach (string sub in Directory.EnumerateDirectories(unpackedDir))
        {
            if (HasRequiredFiles(sub))
            {
                return sub;
            }
        }

        return null;
    }

    private static string SanitizePathSegment(string raw)
    {
        var sb = new StringBuilder(raw.Length);
        foreach (char c in raw)
        {
            sb.Append(char.IsLetterOrDigit(c) || c is '.' or '-' or '_' ? c : '_');
        }

        return sb.Length > 0 ? sb.ToString() : "latest";
    }
}
