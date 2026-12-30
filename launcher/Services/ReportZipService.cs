using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Text;
using System.Text.RegularExpressions;

namespace GoldWolf.Services;

public sealed record ReportZipResult(bool Ok, string? ZipPath, string? Error);

/// Creates a local zip of crash/session data on the Desktop with the Windows user name removed. Nothing is uploaded.
public static class ReportZipService
{
    private const int MaxLogFiles = 10;
    private const int MaxGpuFaultFiles = 5;
    public const long LogHeadBytes = 1L * 1024 * 1024;
    public const long LogTailBytes = 5L * 1024 * 1024;
    public const long LogFullMaxBytes = LogHeadBytes + LogTailBytes;

    public static ReportZipResult CreateReport(
        PackagePaths paths,
        HardwareReport? hardware,
        string launcherVersion,
        string engineVersion,
        ExitReport? lastExit,
        UserNameRedactor? redactorOverride = null)
    {
        try
        {
            string desktop = Environment.GetEnvironmentVariable("GOLDWOLF_DESKTOP_DIR") is { Length: > 0 } overrideDir
                ? overrideDir
                : Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);

            if (string.IsNullOrWhiteSpace(desktop))
            {
                desktop = paths.DataDir;
            }

            Directory.CreateDirectory(desktop);
            string stamp = DateTime.Now.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture);
            string zipPath = Path.Combine(desktop, $"GoldWolf-report-{stamp}.zip");
            int suffix = 1;
            while (File.Exists(zipPath))
            {
                zipPath = Path.Combine(desktop, $"GoldWolf-report-{stamp}-{suffix++}.zip");
            }

            var redactor = redactorOverride ?? new UserNameRedactor();
            var addedEntries = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

            using (var zip = ZipFile.Open(zipPath, ZipArchiveMode.Create))
            {
                string summary = BuildSystemSummary(launcherVersion, engineVersion, hardware, lastExit);
                WriteUniqueEntry(zip, addedEntries, "system-summary.txt", redactor.Sanitize(summary));

                if (Directory.Exists(paths.LogsDir))
                {
                    var dirInfo = new DirectoryInfo(paths.LogsDir);

                    // 1. Logs (*.log, newest 10 + always update.log if present)
                    var logFiles = dirInfo
                        .EnumerateFiles("*.log", SearchOption.TopDirectoryOnly)
                        .OrderByDescending(f => f.LastWriteTimeUtc)
                        .Take(MaxLogFiles)
                        .ToList();

                    if (File.Exists(paths.UpdateLogPath)
                        && !logFiles.Any(f => f.Name.Equals("update.log", StringComparison.OrdinalIgnoreCase)))
                    {
                        logFiles.Add(new FileInfo(paths.UpdateLogPath));
                    }

                    foreach (var fi in logFiles)
                    {
                        string? content = TryReadHeadAndTail(fi.FullName);
                        if (content is null)
                        {
                            continue;
                        }

                        string safeName = SanitizeEntryFileName(redactor.Sanitize(fi.Name));
                        WriteUniqueEntry(zip, addedEntries, $"logs/{safeName}", redactor.Sanitize(content));
                    }

                    // 2. GPU fault files (newest 5 *.gpu-fault.txt from data\logs)
                    var faultFiles = dirInfo
                        .EnumerateFiles("*.gpu-fault.txt", SearchOption.TopDirectoryOnly)
                        .OrderByDescending(f => f.LastWriteTimeUtc)
                        .Take(MaxGpuFaultFiles)
                        .ToList();

                    foreach (var fi in faultFiles)
                    {
                        string? content = TryReadHeadAndTail(fi.FullName);
                        if (content is null)
                        {
                            continue;
                        }

                        string safeName = SanitizeEntryFileName(redactor.Sanitize(fi.Name));
                        WriteUniqueEntry(zip, addedEntries, $"logs/{safeName}", redactor.Sanitize(content));
                    }
                }

                // 3. Legacy GPU fault file from engine folder if present
                if (File.Exists(paths.EngineLegacyFaultPath))
                {
                    string? legacyFault = TryReadHeadAndTail(paths.EngineLegacyFaultPath);
                    if (legacyFault is not null)
                    {
                        WriteUniqueEntry(zip, addedEntries, "logs/oldwolf.gpu-fault.txt", redactor.Sanitize(legacyFault));
                    }
                }

                // 4. Settings: data\live.txt and data\logs\engine-env.txt
                if (File.Exists(paths.LiveFilePath))
                {
                    string? liveText = TryReadHeadAndTail(paths.LiveFilePath);
                    if (liveText is not null)
                    {
                        WriteUniqueEntry(zip, addedEntries, "settings/live.txt", redactor.Sanitize(liveText));
                    }
                }

                if (File.Exists(paths.EngineEnvLogPath))
                {
                    string? envText = TryReadHeadAndTail(paths.EngineEnvLogPath);
                    if (envText is not null)
                    {
                        WriteUniqueEntry(zip, addedEntries, "settings/engine-env.txt", redactor.Sanitize(envText));
                    }
                }
            }

            return new ReportZipResult(true, zipPath, null);
        }
        catch (Exception ex)
        {
            return new ReportZipResult(false, null, ex.Message);
        }
    }

    private static void WriteUniqueEntry(ZipArchive zip, HashSet<string> added, string entryName, string content)
    {
        string name = entryName;
        int n = 1;
        while (!added.Add(name))
        {
            string ext = Path.GetExtension(entryName);
            string stem = entryName[..^ext.Length];
            name = $"{stem}-{n++}{ext}";
        }

        var entry = zip.CreateEntry(name, CompressionLevel.Optimal);
        using var stream = entry.Open();
        using var writer = new StreamWriter(stream, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
        writer.Write(content);
    }

    private static string SanitizeEntryFileName(string name)
    {
        // Replace angle brackets from "<user>" placeholder with valid zip/Windows filename chars.
        return name.Replace("<user>", "user", StringComparison.OrdinalIgnoreCase);
    }

    /// Reads files <= 6 MB in full; for larger files keeps the first 1 MB and last 5 MB cut at line boundaries
    /// without reading the full file into memory and without splitting UTF-8 characters.
    public static string ReadHeadAndTail(string path, long headMaxBytes = LogHeadBytes, long tailMaxBytes = LogTailBytes)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        long length = fs.Length;
        if (length == 0)
        {
            return string.Empty;
        }

        if (length <= headMaxBytes + tailMaxBytes)
        {
            using var reader = new StreamReader(fs, Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
            return reader.ReadToEnd();
        }

        // 1. Read first headMaxBytes and cut cleanly at the last newline (pure ASCII 0x0A, never inside UTF-8).
        int headToRead = (int)Math.Min(headMaxBytes, length);
        byte[] headBuf = new byte[headToRead];
        int headRead = ReadExactUpTo(fs, headBuf, headToRead);
        int headStart = (headRead >= 3 && headBuf[0] == 0xEF && headBuf[1] == 0xBB && headBuf[2] == 0xBF) ? 3 : 0;

        int headCut = Array.LastIndexOf(headBuf, (byte)'\n', headRead - 1);
        int headEnd;
        if (headCut >= headStart)
        {
            headEnd = headCut + 1; // Include the '\n'
        }
        else
        {
            headEnd = TrimIncompleteTrailingUtf8(headBuf, headStart, headRead);
        }

        string headText = Encoding.UTF8.GetString(headBuf, headStart, Math.Max(0, headEnd - headStart));

        // 2. Seek to last tailMaxBytes and start cleanly right after the first newline (never inside UTF-8).
        long tailSeek = Math.Max(headEnd, length - tailMaxBytes);
        fs.Seek(tailSeek, SeekOrigin.Begin);
        int tailToRead = (int)(length - tailSeek);
        byte[] tailBuf = new byte[tailToRead];
        int tailRead = ReadExactUpTo(fs, tailBuf, tailToRead);

        int tailOffset = 0;
        if (tailSeek > headEnd)
        {
            int firstNl = Array.IndexOf(tailBuf, (byte)'\n', 0, tailRead);
            if (firstNl >= 0 && firstNl + 1 < tailRead)
            {
                tailOffset = firstNl + 1;
            }
            else
            {
                tailOffset = SkipLeadingUtf8Continuations(tailBuf, tailRead);
            }
        }

        long omittedBytes = Math.Max(0, (tailSeek + tailOffset) - headEnd);
        string tailText = Encoding.UTF8.GetString(tailBuf, tailOffset, Math.Max(0, tailRead - tailOffset));

        var sb = new StringBuilder(headText.Length + tailText.Length + 128);
        sb.Append(headText);
        if (sb.Length > 0 && sb[^1] != '\n')
        {
            sb.Append('\n');
        }

        sb.Append(string.Create(
            CultureInfo.InvariantCulture,
            $"[... {omittedBytes:N0} bytes omitted ({omittedBytes / (1024.0 * 1024.0):0.00} MB) ...]\n"));
        sb.Append(tailText);
        return sb.ToString();
    }

    private static string? TryReadHeadAndTail(string path)
    {
        try
        {
            return ReadHeadAndTail(path);
        }
        catch
        {
            return null;
        }
    }

    private static int ReadExactUpTo(Stream stream, byte[] buffer, int count)
    {
        int total = 0;
        while (total < count)
        {
            int n = stream.Read(buffer, total, count - total);
            if (n <= 0)
            {
                break;
            }

            total += n;
        }

        return total;
    }

    private static int TrimIncompleteTrailingUtf8(byte[] buf, int start, int end)
    {
        if (end <= start)
        {
            return start;
        }

        // Back up at most 3 bytes if ending inside a multi-byte UTF-8 sequence.
        int i = end - 1;
        int cont = 0;
        while (i >= start && (buf[i] & 0xC0) == 0x80 && cont < 3)
        {
            i--;
            cont++;
        }

        if (i < start)
        {
            return start;
        }

        byte lead = buf[i];
        int expectedLen = lead < 0x80 ? 1
            : (lead & 0xE0) == 0xC0 ? 2
            : (lead & 0xF0) == 0xE0 ? 3
            : (lead & 0xF8) == 0xF0 ? 4
            : 1;

        return (end - i) < expectedLen ? i : end;
    }

    private static int SkipLeadingUtf8Continuations(byte[] buf, int len)
    {
        int i = 0;
        while (i < len && (buf[i] & 0xC0) == 0x80)
        {
            i++;
        }

        return i;
    }

    private static string BuildSystemSummary(
        string launcherVersion,
        string engineVersion,
        HardwareReport? hardware,
        ExitReport? lastExit)
    {
        var inv = CultureInfo.InvariantCulture;
        var sb = new StringBuilder();
        sb.AppendLine("Gold Wolf local report (nothing is uploaded automatically)");
        sb.AppendLine(string.Create(inv, $"Created (UTC): {DateTime.UtcNow:yyyy-MM-dd HH:mm:ss}Z"));
        sb.AppendLine($"Launcher version: {launcherVersion}");
        sb.AppendLine($"Engine profile version: {(string.IsNullOrWhiteSpace(engineVersion) ? "unknown" : engineVersion)}");
        sb.AppendLine($"OS: {Environment.OSVersion}");

        var mem = SystemMemory.Sample(null);
        double pageFileGb = Math.Max(0, mem.CommitLimitGb - mem.TotalPhysicalGb);
        sb.AppendLine(string.Create(inv, $"Page file: {pageFileGb:0.0} GB (commit limit {mem.CommitLimitGb:0.0} GB)"));

        if (hardware is not null)
        {
            sb.AppendLine(string.Create(inv, $"GPU: {hardware.GpuName} ({hardware.VramGb:0.#} GB)"));
            sb.AppendLine($"Driver: {hardware.DriverVersion}");
            sb.AppendLine($"Vulkan 1.3: {(hardware.HasVulkan13 ? "yes" : "no")}");
            sb.AppendLine(string.Create(inv, $"RAM: {hardware.RamGb:0.#} GB"));
            sb.AppendLine($"Game drive HDD: {(hardware.GameOnHdd is bool h ? (h ? "yes" : "no") : "unknown")}");
            sb.AppendLine(string.Create(inv, $"Data drive free: {hardware.DataDriveFreeGb:0.#} GB"));
        }

        if (lastExit is not null)
        {
            sb.AppendLine(string.Create(inv, $"Last run duration: {(int)lastExit.RunTime.TotalMinutes} min {lastExit.RunTime.Seconds} s"));
            sb.AppendLine("Last run end: " + (lastExit.StoppedByUser ? "closed by launcher" : "ended by itself"));
            sb.AppendLine(string.Create(inv, $"Last exit code: {lastExit.ExitCode} (0x{unchecked((uint)lastExit.ExitCode):X8})"));
            sb.AppendLine($"Summary: {lastExit.Headline}");
        }

        return sb.ToString();
    }

    /// Removes the Windows user name and user profile paths (case-insensitive including Turkish I/i/İ/ı,
    /// spaces, both slash styles, and URL-encoded forms).
    public sealed class UserNameRedactor
    {
        private static readonly CultureInfo TurkishCulture = CultureInfo.GetCultureInfo("tr-TR");
        private readonly List<(Regex Pattern, string Replacement)> _rules = [];
        private readonly List<(string Literal, string Replacement)> _cultureLiterals = [];

        public UserNameRedactor(string? userNameOverride = null, string? userProfileOverride = null)
        {
            // Always redact the real OS user/profile, plus any explicit override or test env identity.
            string realProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            string realUser = Environment.UserName;
            AddIdentity(realUser, realProfile);
            AddMachineName(Environment.MachineName);

            string? envUser = Environment.GetEnvironmentVariable("GOLDWOLF_TEST_USERNAME");
            string? envProfile = Environment.GetEnvironmentVariable("GOLDWOLF_TEST_USERPROFILE");
            if (!string.IsNullOrWhiteSpace(envUser) || !string.IsNullOrWhiteSpace(envProfile))
            {
                AddIdentity(envUser, envProfile);
            }

            if (!string.IsNullOrWhiteSpace(userNameOverride) || !string.IsNullOrWhiteSpace(userProfileOverride))
            {
                AddIdentity(userNameOverride, userProfileOverride);
            }
        }

        private void AddIdentity(string? user, string? profile)
        {
            if (!string.IsNullOrWhiteSpace(profile))
            {
                string norm = profile.TrimEnd('\\', '/');
                AddCaseInsensitiveLiteral(norm, @"C:\Users\<user>");
                AddCaseInsensitiveLiteral(norm.Replace('\\', '/'), "C:/Users/<user>");
                string profileLeaf = Path.GetFileName(norm);
                if (!string.IsNullOrWhiteSpace(profileLeaf)
                    && profileLeaf.Length >= 2
                    && !string.Equals(profileLeaf, user, StringComparison.OrdinalIgnoreCase))
                {
                    AddCaseInsensitiveLiteral($@"Users\{profileLeaf}", @"Users\<user>");
                    AddCaseInsensitiveLiteral($"Users/{profileLeaf}", "Users/<user>");
                }
            }

            if (!string.IsNullOrWhiteSpace(user) && user.Length >= 2)
            {
                AddCaseInsensitiveLiteral($@"Users\{user}", @"Users\<user>");
                AddCaseInsensitiveLiteral($"Users/{user}", "Users/<user>");

                string escaped = Uri.EscapeDataString(user);
                if (!string.Equals(escaped, user, StringComparison.OrdinalIgnoreCase))
                {
                    AddCaseInsensitiveLiteral(escaped, "<user>");
                }

                // For names with spaces, non-ASCII letters, or >= 4 chars, replace everywhere (including inside filenames).
                // For very short 2-3 char ASCII names, require Unicode letter boundaries so normal English words stay readable.
                bool needsBoundary = user.Length <= 3 && user.All(c => c < 128 && char.IsLetterOrDigit(c));
                if (needsBoundary)
                {
                    _rules.Add((new Regex($@"(?<!\p{{L}}){Regex.Escape(user)}(?!\p{{L}})",
                        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant), "<user>"));
                }
                else
                {
                    AddCaseInsensitiveLiteral(user, "<user>");
                }
            }
        }

        private void AddMachineName(string? machineName)
        {
            if (string.IsNullOrWhiteSpace(machineName) || machineName.Length < 4)
            {
                return;
            }

            _rules.Add((new Regex($@"(?<![\p{{L}}\p{{Nd}}]){Regex.Escape(machineName)}(?![\p{{L}}\p{{Nd}}])",
                RegexOptions.IgnoreCase | RegexOptions.CultureInvariant), "<pc>"));
        }

        private void AddCaseInsensitiveLiteral(string literal, string replacement)
        {
            if (string.IsNullOrEmpty(literal))
            {
                return;
            }

            _rules.Add((new Regex(Regex.Escape(literal), RegexOptions.IgnoreCase | RegexOptions.CultureInvariant), replacement));
            // Also track Turkish case-folding variants (e.g. İ <-> i, I <-> ı) cleanly.
            _cultureLiterals.Add((literal, replacement));
        }

        public string Sanitize(string text)
        {
            if (string.IsNullOrEmpty(text))
            {
                return text;
            }

            string result = text;
            foreach (var (pattern, replacement) in _rules)
            {
                result = pattern.Replace(result, replacement);
            }

            foreach (var (literal, replacement) in _cultureLiterals)
            {
                result = ReplaceWithCultureIgnoreCase(result, literal, replacement, TurkishCulture);
            }

            return result;
        }

        private static string ReplaceWithCultureIgnoreCase(string source, string find, string replace, CultureInfo culture)
        {
            var cmp = culture.CompareInfo;
            int idx = cmp.IndexOf(source, find, 0, CompareOptions.IgnoreCase);
            if (idx < 0)
            {
                return source;
            }

            var sb = new StringBuilder(source.Length);
            int pos = 0;
            while (idx >= 0)
            {
                sb.Append(source, pos, idx - pos);
                sb.Append(replace);
                pos = idx + find.Length;
                if (pos >= source.Length)
                {
                    break;
                }

                idx = cmp.IndexOf(source, find, pos, CompareOptions.IgnoreCase);
            }

            if (pos < source.Length)
            {
                sb.Append(source, pos, source.Length - pos);
            }

            return sb.ToString();
        }
    }
}
