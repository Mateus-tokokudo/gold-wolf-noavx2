using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;

namespace GoldWolf.Services;

public sealed record PrepareProgress(
    string Stage,
    int Done,
    int Total,
    int? Built,
    int? Cached,
    int? Fail,
    double Percent,
    double? EtaSeconds);

public sealed record EngineStartError(string Title, string Detail, bool IsAntivirusOrMissing);

/// Manages engine child processes for Prepare and Play. Kills ONLY the exact process started by this launcher.
public sealed partial class EngineSessionService : IDisposable
{
    private readonly object _sync = new();
    private Process? _process;
    private int? _ownedPid;
    private DateTime _ownedStartUtc;
    private StreamWriter? _logWriter;
    /// Only while the game runs; a preparation is written whole.
    private LogThinner? _thinner;
    private CancellationTokenSource? _monitorCts;
    private readonly Queue<string> _tail = new();

    private DateTime _startedUtc;
    private DateTime _lastOutputUtc;
    private bool _stopRequested;
    private bool _isPrepareMode;
    private MemorySnapshot? _lastSample;
    private double? _lowestCommit;
    /// The lowest since the engine's last line: what came after a crash is not the game's.
    private double? _commitSinceLine;
    private double? _highestPrivate;
    /// The engine said that the picture stands still, and not yet that it moves again.
    private bool _standsStill;

    // Real-rate ETA tracker (resets on stage change; never counts cached instant jump as build speed).
    private string _rateStage = string.Empty;
    private int? _baselineDone;
    private DateTime _baselineUtc;
    private double? _emaItemsPerSec;
    private int _prevDone;
    private DateTime _prevSampleUtc;

    public bool IsRunning
    {
        get
        {
            lock (_sync)
            {
                return _process is { HasExited: false };
            }
        }
    }

    public string? CurrentLogPath { get; private set; }
    public DateTime LastOutputUtc => _lastOutputUtc;

    public event Action<PrepareProgress>? PrepareProgressReceived;
    public event Action<int, bool, ExitReport>? SessionEnded;

    // Example: oldwolf precompile stage=graphics done=15872/19739 built=8267 cached=7605 resume=0 fail=0
    [GeneratedRegex(@"stage=(?<stage>[A-Za-z0-9_-]+)\s+done=(?<done>\d+)/(?<total>\d+)", RegexOptions.IgnoreCase)]
    private static partial Regex StageDoneRegex();

    [GeneratedRegex(@"\bbuilt=(?<v>\d+)", RegexOptions.IgnoreCase)]
    private static partial Regex BuiltRegex();

    [GeneratedRegex(@"\bcached=(?<v>\d+)", RegexOptions.IgnoreCase)]
    private static partial Regex CachedRegex();

    [GeneratedRegex(@"\bfail=(?<v>\d+)", RegexOptions.IgnoreCase)]
    private static partial Regex FailRegex();

    public EngineStartError? Start(
        string engineExePath,
        string workingDir,
        IReadOnlyList<string> arguments,
        IReadOnlyDictionary<string, string> envVars,
        string logsDir,
        bool isPrepare)
    {
        if (!File.Exists(engineExePath))
        {
            return new EngineStartError(
                "Engine is missing",
                "engine\\oldwolf.exe was not found. It may have been removed by antivirus or the package is incomplete.",
                IsAntivirusOrMissing: true);
        }

        lock (_sync)
        {
            if (_process is { HasExited: false })
            {
                return new EngineStartError(
                    "The game is already running.",
                    "Wait for the active session to finish or end it first.",
                    IsAntivirusOrMissing: false);
            }

            Directory.CreateDirectory(logsDir);
            string prefix = isPrepare ? "prepare" : "run";
            string stamp = DateTime.Now.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture);
            string stem = $"{prefix}-{stamp}";
            string logFile = Path.Combine(logsDir, stem + ".log");
            int logSuffix = 1;
            while (File.Exists(logFile) || File.Exists(Path.Combine(logsDir, stem + ".gpu-fault.txt")))
            {
                stem = $"{prefix}-{stamp}-{logSuffix++}";
                logFile = Path.Combine(logsDir, stem + ".log");
            }

            string faultFile = Path.Combine(logsDir, stem + ".gpu-fault.txt");
            CurrentLogPath = logFile;

            var utf8 = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
            var logStream = new FileStream(logFile, FileMode.Create, FileAccess.Write, FileShare.ReadWrite | FileShare.Delete);
            _logWriter = new StreamWriter(logStream, utf8) { AutoFlush = true };

            var psi = new ProcessStartInfo
            {
                FileName = engineExePath,
                WorkingDirectory = Directory.Exists(workingDir) ? workingDir : Path.GetDirectoryName(engineExePath) ?? string.Empty,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8,
                CreateNoWindow = true,
            };

            // Strip inherited engine env vars so only profile.json and launcher settings apply.
            var strip = psi.Environment.Keys
                .Where(k => k.StartsWith("OLDWOLF_", StringComparison.OrdinalIgnoreCase)
                         || k.StartsWith("VICTORY_", StringComparison.OrdinalIgnoreCase)
                         || k.StartsWith("SHVI_", StringComparison.OrdinalIgnoreCase))
                .ToList();
            foreach (string key in strip)
            {
                psi.Environment.Remove(key);
            }

            // Build sorted launcher-set environment (including per-run GPU fault path) and persist it to data\logs\engine-env.txt.
            var appliedEnv = new SortedDictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            foreach (var (key, value) in envVars)
            {
                appliedEnv[key] = value;
            }

            appliedEnv["OLDWOLF_DEVICE_FAULT_PATH"] = faultFile;

            foreach (var (key, value) in appliedEnv)
            {
                psi.Environment[key] = value;
            }

            WriteEngineEnvFile(Path.Combine(logsDir, "engine-env.txt"), appliedEnv);

            foreach (string arg in arguments)
            {
                psi.ArgumentList.Add(arg);
            }

            var process = new Process
            {
                StartInfo = psi,
                EnableRaisingEvents = true,
            };

            _isPrepareMode = isPrepare;
            _stopRequested = false;
            _startedUtc = DateTime.UtcNow;
            _lastOutputUtc = _startedUtc;
            _lastSample = null;
            _lowestCommit = null;
            _commitSinceLine = null;
            _highestPrivate = null;
            _standsStill = false;
            ResetRateTracker();
            lock (_tail) { _tail.Clear(); }

            // GOLDWOLF_FULL_LOG=1: every line goes into the file, as before.
            _thinner = _isPrepareMode ? null : new LogThinner(WriteLogLine, Environment.GetEnvironmentVariable("GOLDWOLF_FULL_LOG") == "1");
            WriteLogLine($"[launcher] start: {Path.GetFileName(engineExePath)} {string.Join(' ', arguments)}");

            process.OutputDataReceived += (_, e) => HandleLine(e.Data);
            process.ErrorDataReceived += (_, e) => HandleLine(e.Data);
            process.Exited += (_, _) => HandleExited(process);

            try
            {
                if (!process.Start())
                {
                    Cleanup();
                    return new EngineStartError(
                        "Engine could not start",
                        "Windows did not start engine\\oldwolf.exe.",
                        IsAntivirusOrMissing: true);
                }

                if (isPrepare)
                {
                    try { process.PriorityClass = ProcessPriorityClass.BelowNormal; } catch { }
                }
            }
            catch (Win32Exception ex)
            {
                Cleanup();
                return ClassifyStartFailure(ex);
            }
            catch (Exception ex)
            {
                Cleanup();
                return new EngineStartError(
                    "Engine could not start",
                    $"Could not start engine\\oldwolf.exe ({ex.Message}).",
                    IsAntivirusOrMissing: false);
            }

            _process = process;
            _ownedPid = process.Id;
            try { _ownedStartUtc = process.StartTime.ToUniversalTime(); } catch { _ownedStartUtc = _startedUtc; }

            process.BeginOutputReadLine();
            process.BeginErrorReadLine();

            _monitorCts = new CancellationTokenSource();
            var token = _monitorCts.Token;
            _ = Task.Run(async () =>
            {
                while (!token.IsCancellationRequested && !process.HasExited)
                {
                    var sample = SystemMemory.Sample(process);
                    _lastSample = sample;
                    lock (_tail)
                    {
                        _commitSinceLine = Math.Min(_commitSinceLine ?? double.MaxValue, sample.CommitHeadroomGb);
                    }

                    if (sample.ProcessPrivateGb is double pv)
                    {
                        _highestPrivate = Math.Max(_highestPrivate ?? 0, pv);
                    }

                    try { await Task.Delay(2000, token); } catch (TaskCanceledException) { break; }
                }
            }, token);

            return null;
        }
    }

    /// Ends ONLY the process started by this launcher instance. Never touches external processes.
    public bool StopOwnedProcess()
    {
        lock (_sync)
        {
            if (_process is null || _ownedPid is null)
            {
                return false;
            }

            try
            {
                if (_process.HasExited || _process.Id != _ownedPid.Value)
                {
                    return false;
                }

                _stopRequested = true;
                WriteLogLine("[launcher] stop requested by user");
                _process.Kill(entireProcessTree: true);
                return true;
            }
            catch
            {
                return false;
            }
        }
    }

    public bool IsExternalGameRunning()
    {
        int? ownPid;
        lock (_sync)
        {
            ownPid = _process is { HasExited: false } ? _ownedPid : null;
        }

        string[] names = ["oldwolf", "game_scarlett_master"];
        foreach (string name in names)
        {
            Process[] procs = [];
            try
            {
                procs = Process.GetProcessesByName(name);
                foreach (var p in procs)
                {
                    if (ownPid is null || p.Id != ownPid.Value)
                    {
                        return true;
                    }
                }
            }
            catch
            {
            }
            finally
            {
                foreach (var p in procs)
                {
                    p.Dispose();
                }
            }
        }

        return false;
    }

    private void HandleLine(string? line)
    {
        if (line is null)
        {
            return;
        }

        _lastOutputUtc = DateTime.UtcNow;
        if (_thinner is { } thinner)
        {
            thinner.Add(line, _lastOutputUtc);
        }
        else
        {
            WriteLogLine(line);
        }

        if (line.StartsWith("oldwolf stall | the picture stands still", StringComparison.Ordinal))
        {
            _standsStill = true;
            _thinner?.WriteLastMinute();
        }
        else if (line.StartsWith("oldwolf stall | the picture moves again", StringComparison.Ordinal))
        {
            _standsStill = false;
        }

        lock (_tail)
        {
            if (_commitSinceLine is double commit)
            {
                _lowestCommit = Math.Min(_lowestCommit ?? double.MaxValue, commit);
                _commitSinceLine = null;
            }

            _tail.Enqueue(line);
            while (_tail.Count > 300)
            {
                _tail.Dequeue();
            }
        }

        if (!_isPrepareMode)
        {
            return;
        }

        var progress = TryParseProgress(line);
        if (progress is not null)
        {
            PrepareProgressReceived?.Invoke(progress);
        }
    }

    private PrepareProgress? TryParseProgress(string line)
    {
        var m = StageDoneRegex().Match(line);
        if (!m.Success)
        {
            return null;
        }

        string stage = m.Groups["stage"].Value;
        if (!int.TryParse(m.Groups["done"].Value, out int done)
            || !int.TryParse(m.Groups["total"].Value, out int total)
            || total <= 0)
        {
            return null;
        }

        int? built = TryInt(BuiltRegex().Match(line));
        int? cached = TryInt(CachedRegex().Match(line));
        int? fail = TryInt(FailRegex().Match(line));
        double pct = Math.Clamp(done * 100.0 / total, 0.0, 100.0);

        double? eta = UpdateRealRateEta(stage, done, total);
        return new PrepareProgress(stage, done, total, built, cached, fail, pct, eta);
    }

    private double? UpdateRealRateEta(string stage, int done, int total)
    {
        DateTime now = DateTime.UtcNow;
        if (!string.Equals(_rateStage, stage, StringComparison.OrdinalIgnoreCase))
        {
            _rateStage = stage;
            _baselineDone = done;
            _baselineUtc = now;
            _prevDone = done;
            _prevSampleUtc = now;
            _emaItemsPerSec = null;
            return null;
        }

        if (_baselineDone is null)
        {
            _baselineDone = done;
            _baselineUtc = now;
            _prevDone = done;
            _prevSampleUtc = now;
            return null;
        }

        int remaining = Math.Max(0, total - done);
        if (remaining == 0)
        {
            return 0;
        }

        int deltaDone = done - _prevDone;
        double deltaSec = (now - _prevSampleUtc).TotalSeconds;
        if (deltaDone > 0 && deltaSec >= 0.4)
        {
            double instRate = deltaDone / deltaSec;
            _emaItemsPerSec = _emaItemsPerSec is double prev
                ? (prev * 0.65) + (instRate * 0.35)
                : instRate;
            _prevDone = done;
            _prevSampleUtc = now;
        }

        double totalElapsed = (now - _baselineUtc).TotalSeconds;
        int totalAdvanced = done - _baselineDone.Value;

        // Show no ETA until there is real measured progress over real time.
        if (totalAdvanced <= 0 || totalElapsed < 1.2)
        {
            return null;
        }

        double rate = _emaItemsPerSec ?? (totalAdvanced / totalElapsed);
        if (rate <= 0.0001)
        {
            return null;
        }

        return remaining / rate;
    }

    private void ResetRateTracker()
    {
        _rateStage = string.Empty;
        _baselineDone = null;
        _emaItemsPerSec = null;
        _prevDone = 0;
    }

    private void HandleExited(Process proc)
    {
        int code = -1;
        try { proc.WaitForExit(2000); } catch { }
        try { code = proc.ExitCode; } catch { }

        bool stoppedByUser = _stopRequested;
        List<string> tail;
        lock (_tail) { tail = [.. _tail]; }

        var report = ExitSummary.Build(new ExitSummary.Input(
            code,
            DateTime.UtcNow - _startedUtc,
            _startedUtc,
            stoppedByUser,
            _lastSample,
            _lowestCommit,
            _highestPrivate,
            tail,
            StoodStill: _standsStill,
            CommitHeadroomAfterLastLineGb: _commitSinceLine,
            ProcessId: _ownedPid));

        _thinner?.WriteLastMinute();
        if (!_isPrepareMode || code != 0)
        {
            WriteLogLine(report.LogBlock);
        }

        Cleanup();
        SessionEnded?.Invoke(code, stoppedByUser, report);
    }

    private static EngineStartError ClassifyStartFailure(Win32Exception ex)
    {
        return ex.NativeErrorCode switch
        {
            2 or 3 => new EngineStartError(
                "Engine is missing",
                "engine\\oldwolf.exe was not found. It may have been removed by antivirus or the package is incomplete.",
                true),
            5 or 225 or 226 => new EngineStartError(
                "Engine was blocked",
                "Windows or your antivirus blocked engine\\oldwolf.exe. Allow it in Windows Security or re-extract the package.",
                true),
            32 => new EngineStartError(
                "Engine file is locked",
                "Another program (such as antivirus) is holding engine\\oldwolf.exe. Wait a moment and try again.",
                true),
            193 => new EngineStartError(
                "Engine file is damaged",
                "engine\\oldwolf.exe is not a valid Windows executable. Re-extract the Gold Wolf package.",
                true),
            _ => new EngineStartError(
                "Engine could not start",
                $"Could not start engine\\oldwolf.exe (Windows error {ex.NativeErrorCode}: {ex.Message}).",
                false),
        };
    }

    private static int? TryInt(Match m) =>
        m.Success && int.TryParse(m.Groups["v"].Value, out int v) ? v : null;

    private static void WriteEngineEnvFile(string path, SortedDictionary<string, string> env)
    {
        try
        {
            var sb = new StringBuilder();
            foreach (var (key, value) in env)
            {
                sb.Append(key);
                sb.Append('=');
                sb.AppendLine(value);
            }

            string tmp = path + ".tmp";
            File.WriteAllText(tmp, sb.ToString(), new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
            File.Move(tmp, path, overwrite: true);
        }
        catch
        {
        }
    }

    private void WriteLogLine(string line)
    {
        lock (_sync)
        {
            try { _logWriter?.WriteLine(line); } catch { }
        }
    }

    private void Cleanup()
    {
        lock (_sync)
        {
            try { _monitorCts?.Cancel(); } catch { }
            _monitorCts?.Dispose();
            _monitorCts = null;

            try { _logWriter?.Dispose(); } catch { }
            _logWriter = null;

            _process?.Dispose();
            _process = null;
            _ownedPid = null;
        }
    }

    public void Dispose()
    {
        StopOwnedProcess();
        Cleanup();
    }
}
