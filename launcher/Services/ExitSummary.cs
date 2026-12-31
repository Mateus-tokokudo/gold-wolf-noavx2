using System.Diagnostics.Eventing.Reader;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;

namespace GoldWolf.Services;

public sealed record ExitReport(
    int ExitCode,
    bool IsNormalExit,
    bool StoppedByUser,
    TimeSpan RunTime,
    string Headline,
    string Detail,
    string LogBlock);

public static partial class ExitSummary
{
    public sealed record Input(
        int ExitCode,
        TimeSpan RunTime,
        DateTime StartedUtc,
        bool StoppedByUser,
        MemorySnapshot? LastSample,
        double? LowestCommitHeadroomGb,
        double? HighestPrivateGb,
        IReadOnlyList<string> LogTail,
        int? DriverResetCountOverride = null,
        bool StoodStill = false,
        double? CommitHeadroomAfterLastLineGb = null,
        int? ProcessId = null);

    [GeneratedRegex(@"os error (?<code>\d+)", RegexOptions.IgnoreCase)]
    private static partial Regex OsErrorRegex();

    [GeneratedRegex(@"0x(?<hr>[0-9A-Fa-f]{8})")]
    private static partial Regex HresultRegex();

    private static readonly Dictionary<int, string> OsErrors = new()
    {
        [2] = "The system cannot find the file specified.",
        [3] = "The system cannot find the path specified.",
        [5] = "Access is denied.",
        [8] = "Not enough memory resources are available.",
        [14] = "Not enough memory resources are available.",
        [32] = "The file is being used by another process.",
        [112] = "There is not enough space on the disk.",
        [1450] = "Insufficient system resources exist.",
        [1455] = "The paging file is too small for this operation.",
        [87] = "The parameter is incorrect.",
    };

    private static readonly Dictionary<uint, string> Codes = new()
    {
        [0x00000000] = "closed normally",
        [0x00000001] = "stopped with an error (exit code 1)",
        [0x00000065] = "stopped on an internal error (exit code 101)",
        [0xC0000005] = "access violation",
        [0x80000003] = "fatal internal check (breakpoint)",
        [0xC0000409] = "fatal abort (stack buffer overrun)",
        [0xC00000FD] = "stack overflow",
        [0xC0000017] = "out of memory",
        [0xC000012D] = "out of memory (commit limit reached)",
        [0xC0000374] = "heap corruption",
        [0xC000001D] = "illegal instruction",
        [0x887A0005] = "GPU device removed (the engine gave up on the card; a driver reset only if event 4101 above is not 0)",
        [0x887A0006] = "GPU device hung",
        [0x887A0007] = "GPU device reset",
        [0x8007000E] = "out of GPU memory",
    };

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern int FormatMessageW(uint flags, nint source, uint messageId, uint languageId, StringBuilder buffer, int size, nint args);

    private static string OsErrorText(int code)
    {
        if (OsErrors.TryGetValue(code, out string? known))
        {
            return known;
        }

        var sb = new StringBuilder(512);
        int n = FormatMessageW(0x00001000 | 0x00000200, 0, (uint)code, 0x0409, sb, sb.Capacity, 0);
        return n > 0 ? sb.ToString().Trim() : $"Windows error {code}";
    }

    private static int DriverResets(DateTime sinceUtc)
    {
        try
        {
            string since = sinceUtc.AddSeconds(-5).ToString("yyyy-MM-ddTHH:mm:ss.fffZ", CultureInfo.InvariantCulture);
            var query = new EventLogQuery("System", PathType.LogName,
                $"*[System[Provider[@Name='Display'] and (EventID=4101) and TimeCreated[@SystemTime>='{since}']]]");
            using var reader = new EventLogReader(query);
            int count = 0;
            for (EventRecord? e = reader.ReadEvent(); e is not null; e = reader.ReadEvent())
            {
                e.Dispose();
                count++;
            }

            return count;
        }
        catch
        {
            return -1;
        }
    }

    /// Where Windows says the program stopped: the module and the offset in it, never a path.
    private static string? FaultingModule(DateTime sinceUtc, int processId)
    {
        try
        {
            string since = sinceUtc.AddSeconds(-5).ToString("yyyy-MM-ddTHH:mm:ss.fffZ", CultureInfo.InvariantCulture);
            var query = new EventLogQuery("Application", PathType.LogName,
                $"*[System[Provider[@Name='Application Error'] and (EventID=1000) and TimeCreated[@SystemTime>='{since}']]]");
            using var reader = new EventLogReader(query);
            for (EventRecord? e = reader.ReadEvent(); e is not null; e = reader.ReadEvent())
            {
                using (e)
                {
                    // Program, version, stamp, module, version, stamp, code, offset, process.
                    string Field(int i) => i < e.Properties.Count
                        ? Convert.ToString(e.Properties[i].Value, CultureInfo.InvariantCulture) ?? string.Empty
                        : string.Empty;
                    static bool Hex(string s, out ulong v) => ulong.TryParse(
                        s.StartsWith("0x", StringComparison.OrdinalIgnoreCase) ? s[2..] : s,
                        NumberStyles.HexNumber, CultureInfo.InvariantCulture, out v);
                    if (Hex(Field(8), out ulong pid) && pid == (ulong)processId && Hex(Field(7), out ulong offset))
                    {
                        return $"{Path.GetFileName(Field(3))}+0x{offset:x} (0x{Field(6)})";
                    }
                }
            }
        }
        catch
        {
        }

        return null;
    }

    public static ExitReport Build(Input input)
    {
        var inv = CultureInfo.InvariantCulture;
        uint code = unchecked((uint)input.ExitCode);
        string meaning = Codes.TryGetValue(code, out string? m) ? m : "unexpected exit code";
        // Whoever ends a frozen game leaves code 0 behind: that is no normal exit.
        bool frozen = input.StoodStill && !input.StoppedByUser;
        if (frozen && code == 0)
        {
            meaning = "closed while it was frozen";
        }

        var osCodes = new SortedSet<int>();
        var hresults = new SortedSet<uint>();
        string? panicLine = null;
        bool deviceLost = false;
        bool outOfDeviceMem = false;
        bool precompileDiskFull = false;
        bool precompileWrongVersion = false;
        bool changedGameExe = false;

        foreach (string line in input.LogTail)
        {
            foreach (Match mm in OsErrorRegex().Matches(line))
            {
                if (int.TryParse(mm.Groups["code"].Value, out int c))
                {
                    osCodes.Add(c);
                }
            }

            foreach (Match mm in HresultRegex().Matches(line))
            {
                uint hr = uint.Parse(mm.Groups["hr"].Value, NumberStyles.HexNumber, inv);
                if (Codes.ContainsKey(hr) && hr >= 0x80000000)
                {
                    hresults.Add(hr);
                }
            }

            if (line.Contains("panicked", StringComparison.OrdinalIgnoreCase))
            {
                panicLine = line.Trim();
            }

            if (line.Contains("DEVICE_LOST", StringComparison.OrdinalIgnoreCase)
                || line.Contains("device removed", StringComparison.OrdinalIgnoreCase)
                || line.Contains("VK_ERROR_DEVICE_LOST", StringComparison.OrdinalIgnoreCase))
            {
                deviceLost = true;
            }

            if (line.Contains("OUT_OF_DEVICE_MEMORY", StringComparison.OrdinalIgnoreCase)
                || line.Contains("OUT_OF_HOST_MEMORY", StringComparison.OrdinalIgnoreCase))
            {
                outOfDeviceMem = true;
            }

            if (line.Contains("oldwolf precompile stopped | the disk is full", StringComparison.OrdinalIgnoreCase))
            {
                precompileDiskFull = true;
            }

            if (line.Contains("oldwolf precompile stopped | these game files are another version", StringComparison.OrdinalIgnoreCase))
            {
                precompileWrongVersion = true;
            }

            if (line.Contains("off: unknown build hash", StringComparison.OrdinalIgnoreCase))
            {
                changedGameExe = true;
            }
        }

        int resets = input.StoppedByUser || (code == 0 && !frozen)
            ? 0
            : (input.DriverResetCountOverride ?? DriverResets(input.StartedUtc));

        bool memoryError = osCodes.Overlaps([8, 14, 1450, 1455])
            || code is 0xC0000017 or 0xC000012D
            || (input.LowestCommitHeadroomGb is double low && low < 1.0);
        bool gpuMemError = outOfDeviceMem || hresults.Contains(0x8007000E);
        bool gpuDriverError = resets > 0;
        bool internalEngineError = !gpuDriverError
            && (code == 0x80000003
                || deviceLost
                || hresults.Overlaps([0x887A0005u, 0x887A0006u, 0x887A0007u])
                || code is 0x887A0005 or 0x887A0006 or 0x887A0007);

        bool isNormal = input.StoppedByUser || (code == 0 && !frozen);
        string headline;
        string detail;

        if (isNormal)
        {
            headline = !input.StoppedByUser ? "Game closed normally."
                : input.StoodStill ? "Game stopped. The picture was frozen." : "Game stopped.";
            detail = string.Empty;
        }
        else if (precompileWrongVersion)
        {
            headline = "These game files are a different version.";
            detail = "The game folder does not match the supported build. Check that you selected the right game folder.";
        }
        else if (changedGameExe && input.RunTime < TimeSpan.FromMinutes(1))
        {
            headline = "The game's program file is not the original one.";
            detail = "game_scarlett_master.exe differs from the supported 1.0.2.1 file. It may be patched or damaged. Put the original file back and try again.";
        }
        else if (precompileDiskFull || osCodes.Contains(112) || osCodes.Contains(39))
        {
            headline = "The disk ran out of free space.";
            detail = "Free up space on the drive where Gold Wolf is stored and try again.";
        }
        else if (gpuMemError)
        {
            headline = "The graphics card ran out of memory.";
            detail = "Close other apps that use the GPU (browsers with video, overlays) and try again. Make a report if this keeps happening.";
        }
        else if (memoryError)
        {
            headline = "The PC ran out of memory (RAM + page file).";
            detail = "Close heavy background apps and set a larger page file on an SSD, then restart the PC.";
        }
        else if (gpuDriverError)
        {
            headline = "The graphics driver reset or crashed.";
            detail = "Update your graphics driver, remove any GPU overclock, and reboot if resets repeat.";
        }
        else if (internalEngineError)
        {
            headline = "The engine stopped after an internal error.";
            detail = "Make a report zip to collect the logs on your desktop. Your Windows user name is removed automatically.";
        }
        else if (frozen)
        {
            headline = "The game was frozen when it closed.";
            detail = "Make a report zip to collect the logs on your desktop. Your Windows user name is removed automatically.";
        }
        else
        {
            headline = $"The game closed unexpectedly (exit code 0x{code:X8}).";
            detail = "Make a report zip to collect the logs on your desktop. Your Windows user name is removed automatically.";
        }

        var sb = new StringBuilder();
        sb.AppendLine();
        sb.AppendLine("==================== EXIT SUMMARY (written by Gold Wolf) ====================");
        sb.AppendLine(string.Create(inv, $"exit code: {input.ExitCode} (0x{code:X8}) = {meaning}"));
        sb.AppendLine(string.Create(inv, $"ran for: {(int)input.RunTime.TotalMinutes} min {input.RunTime.Seconds} s"));
        sb.AppendLine("stopped by: " + (input.StoppedByUser ? "the user" : "itself"));
        if (input.StoodStill)
        {
            sb.AppendLine("picture: stood still when the game ended");
        }

        if (input.LastSample is MemorySnapshot s)
        {
            string priv = s.ProcessPrivateGb is double p ? p.ToString("0.0", inv) + " GB" : "--";
            sb.AppendLine(string.Create(inv,
                $"memory: process {priv} (peak {input.HighestPrivateGb ?? 0:0.0} GB), free RAM {s.FreePhysicalGb:0.0} GB, commit left {s.CommitHeadroomGb:0.0} GB (lowest {input.LowestCommitHeadroomGb ?? s.CommitHeadroomGb:0.0} GB)"));
            if (input.CommitHeadroomAfterLastLineGb is double late && late < (input.LowestCommitHeadroomGb ?? s.CommitHeadroomGb) - 1.0)
            {
                // Windows copies a program that crashed while it writes its report, all its memory with it.
                sb.AppendLine(string.Create(inv, $"commit left after the engine's last line: {late:0.0} GB (Windows copies a crashed game for its report)"));
            }

            sb.AppendLine(string.Create(inv, $"PC: RAM {s.TotalPhysicalGb:0} GB, commit limit {s.CommitLimitGb:0} GB"));
        }

        if (!isNormal)
        {
            sb.AppendLine("GPU driver resets (event 4101): " + (resets < 0 ? "could not read" : resets.ToString(inv)));
            if (code >= 0x80000000 && input.ProcessId is int pid && FaultingModule(input.StartedUtc, pid) is string where)
            {
                sb.AppendLine("Windows says it stopped in: " + where);
            }
        }

        if (osCodes.Count > 0 || hresults.Count > 0 || panicLine is not null || deviceLost)
        {
            sb.AppendLine("detected errors:");
            foreach (int c in osCodes)
            {
                sb.AppendLine(string.Create(inv, $"  os error {c}: {OsErrorText(c)}"));
            }

            foreach (uint hr in hresults)
            {
                sb.AppendLine(string.Create(inv, $"  0x{hr:X8}: {Codes[hr]}"));
            }

            if (deviceLost)
            {
                sb.AppendLine("  GPU device lost");
            }

            if (panicLine is not null)
            {
                sb.AppendLine("  " + (panicLine.Length > 300 ? panicLine[..300] : panicLine));
            }
        }

        sb.AppendLine("summary: " + headline);
        sb.AppendLine("=============================================================================");

        return new ExitReport(input.ExitCode, isNormal, input.StoppedByUser, input.RunTime, headline, detail, sb.ToString());
    }
}
