using System.Text.RegularExpressions;

namespace GoldWolf.Services;

/// The engine reports its state every 30 frames, which made a log of 38 MB in an hour. The file gets that report once in
/// 30 seconds, and everything else at once. The last minute is kept whole here and goes into the file when the game ends or stands still.
public sealed partial class LogThinner(Action<string> write, bool everything = false)
{
    public const string LastMinuteHeader = "==================== THE LAST MINUTE IN FULL (lines above may come again) ====================";
    public const string LastMinuteFooter = "==================== END OF THE LAST MINUTE ====================";

    private static readonly TimeSpan Every = TimeSpan.FromSeconds(30);
    /// One report can have more lines of a kind; they come together.
    private static readonly TimeSpan OneReport = TimeSpan.FromMilliseconds(500);
    private static readonly TimeSpan Kept = TimeSpan.FromSeconds(60);
    private const int KeptChars = 3_000_000;

    private readonly object _sync = new();
    private readonly Dictionary<string, DateTime> _reportStart = [];
    private readonly Queue<(DateTime At, string Line)> _last = new();
    private int _lastChars;
    private bool _heldBack;

    [GeneratedRegex(@"^oldwolf (?<kind>[^|]{1,60})\| frame=\d", RegexOptions.CultureInvariant)]
    private static partial Regex ReportRegex();

    [GeneratedRegex("stall|lost|crash|fail|error|panic|refused", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex TroubleRegex();

    private static readonly string[] OtherReports =
        ["oldwolf hot vram", "oldwolf metrics title-render-window", "oldwolf frame gen |", "oldwolf ambient light |", "oldwolf ambient stand-in |", "oldwolf hud cost |"];

    /// One line for each draw that is set up: only of use beside a crash.
    private static readonly string[] OnlyLastMinute = ["oldwolf native draw resolve |", "oldwolf native compute |"];

    public void Add(string line, DateTime now)
    {
        lock (_sync)
        {
            if (everything)
            {
                write(line);
                return;
            }

            string? kind = ReportKind(line);
            bool onlyLast = kind is null && StartsWithAny(line, OnlyLastMinute) is not null;

            _last.Enqueue((now, line));
            _lastChars += line.Length;
            // Only a running game pushes old lines out: of a picture that stands still, the minute before it is what counts.
            while (_lastChars > KeptChars || (kind is not null && now - _last.Peek().At > Kept))
            {
                _lastChars -= _last.Dequeue().Line.Length;
            }

            if (onlyLast || (kind is not null && !IsDue(kind, now)))
            {
                _heldBack = true;
                return;
            }

            write(line);
        }
    }

    public void WriteLastMinute()
    {
        lock (_sync)
        {
            if (_heldBack)
            {
                write(LastMinuteHeader);
                foreach (var (_, line) in _last)
                {
                    write(line);
                }

                write(LastMinuteFooter);
            }

            _last.Clear();
            _lastChars = 0;
            _heldBack = false;
        }
    }

    private bool IsDue(string kind, DateTime now)
    {
        if (_reportStart.TryGetValue(kind, out var start) && now - start < Every)
        {
            return now - start < OneReport;
        }

        _reportStart[kind] = now;
        return true;
    }

    private static string? ReportKind(string line)
    {
        var m = ReportRegex().Match(line);
        string? kind = m.Success ? m.Groups["kind"].Value : StartsWithAny(line, OtherReports) is not null ? line.Split('|', 2)[0] : null;
        return kind is null || TroubleRegex().IsMatch(kind) ? null : kind;
    }

    private static string? StartsWithAny(string line, string[] starts) =>
        Array.Find(starts, s => line.StartsWith(s, StringComparison.Ordinal));
}
