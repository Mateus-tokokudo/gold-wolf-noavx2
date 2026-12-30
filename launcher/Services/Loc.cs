using System.Globalization;
using System.IO;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Media;
using System.Windows.Threading;

namespace GoldWolf.Services;

/// Launcher localization (English and Turkish). English strings act as keys; Lang/tr.json maps to Turkish.
public static class Loc
{
    public static readonly (string Code, string Name)[] Languages =
    [
        ("en", "English"),
        ("tr", "Türkçe"),
    ];

    public static string Code { get; private set; } = "en";
    public static event Action? Changed;

    private static Dictionary<string, string> _exact = new(StringComparer.Ordinal);
    private static List<(Regex Pattern, string Target)> _templates = [];
    private static HashSet<string> _outputs = new(StringComparer.Ordinal);

    private sealed class Source
    {
        public readonly Dictionary<DependencyProperty, (string English, string Shown)> Values = [];
    }

    private static readonly ConditionalWeakTable<DependencyObject, Source> Sources = new();
    private static readonly List<WeakReference<Window>> Windows = [];
    private static bool _toolTipHooked;

    public static string Pick(string? saved, CultureInfo? uiCulture = null)
    {
        if (!string.IsNullOrEmpty(saved) && Languages.Any(l => l.Code == saved))
        {
            return saved;
        }

        string system = (uiCulture ?? CultureInfo.CurrentUICulture).TwoLetterISOLanguageName;
        return string.Equals(system, "tr", StringComparison.OrdinalIgnoreCase) ? "tr" : "en";
    }

    public static void Init(string code)
    {
        if (!_toolTipHooked)
        {
            _toolTipHooked = true;
            EventManager.RegisterClassHandler(typeof(FrameworkElement), ToolTipService.ToolTipOpeningEvent,
                new ToolTipEventHandler((s, _) =>
                {
                    if (s is FrameworkElement fe)
                    {
                        Track(fe, FrameworkElement.ToolTipProperty);
                    }
                }));
        }

        Load(code);
    }

    public static void Attach(Window window)
    {
        lock (Windows)
        {
            Windows.Add(new WeakReference<Window>(window));
        }

        bool queued = false;
        void Queue()
        {
            if (queued)
            {
                return;
            }

            queued = true;
            window.Dispatcher.BeginInvoke(DispatcherPriority.Loaded, () =>
            {
                queued = false;
                Scan(window);
            });
        }

        window.LayoutUpdated += (_, _) => Queue();
        window.Loaded += (_, _) => Scan(window);
        Scan(window);
    }

    public static void Set(string code)
    {
        if (code == Code)
        {
            return;
        }

        Load(code);
        lock (Windows)
        {
            Windows.RemoveAll(w => !w.TryGetTarget(out _));
            foreach (var w in Windows)
            {
                if (w.TryGetTarget(out var window))
                {
                    Scan(window);
                }
            }
        }

        Changed?.Invoke();
    }

    public static string T(string english) => Translate(english, 0);

    private static void Load(string code)
    {
        Code = Languages.Any(l => l.Code == code) ? code : "en";
        _exact = new(StringComparer.Ordinal);
        _templates = [];
        _outputs = new(StringComparer.Ordinal);
        if (Code == "en")
        {
            return;
        }

        try
        {
            using Stream? s = Assembly.GetExecutingAssembly().GetManifestResourceStream($"GoldWolf.Lang.{Code}.json");
            if (s is null)
            {
                return;
            }

            var map = JsonSerializer.Deserialize<Dictionary<string, string>>(s) ?? [];
            foreach (var (en, tr) in map)
            {
                if (string.IsNullOrWhiteSpace(tr) || en.StartsWith("//", StringComparison.Ordinal))
                {
                    continue;
                }

                if (Regex.IsMatch(en, @"\{\d+\}"))
                {
                    string pattern = "^" + Regex.Replace(Regex.Escape(en), @"\\\{(\d+)}", m => $"(?<a{m.Groups[1].Value}>.+?)") + "$";
                    _templates.Add((new Regex(pattern, RegexOptions.Singleline | RegexOptions.CultureInvariant), tr));
                }
                else
                {
                    _exact[en] = tr;
                }
            }

            _outputs = new HashSet<string>(_exact.Values, StringComparer.Ordinal);
            _templates.Sort((a, b) => b.Pattern.ToString().Length.CompareTo(a.Pattern.ToString().Length));
        }
        catch
        {
            _exact.Clear();
            _templates.Clear();
        }
    }

    private static string Translate(string english, int depth)
    {
        if (string.IsNullOrWhiteSpace(english) || Code == "en")
        {
            return english;
        }

        if (_exact.TryGetValue(english, out var exact))
        {
            return exact;
        }

        string trimmed = english.Trim();
        if (trimmed.Length != english.Length && trimmed.Length > 0 && _exact.TryGetValue(trimmed, out var inner))
        {
            return english.Replace(trimmed, inner);
        }

        if (depth < 2)
        {
            foreach (var (pattern, target) in _templates)
            {
                var m = pattern.Match(english);
                if (!m.Success)
                {
                    continue;
                }

                string result = target;
                foreach (Group g in m.Groups)
                {
                    if (g.Name.StartsWith('a'))
                    {
                        result = result.Replace("{" + g.Name[1..] + "}", Translate(g.Value, depth + 1));
                    }
                }

                return result;
            }
        }

        return english;
    }

    private static void Scan(DependencyObject root)
    {
        var seen = new HashSet<DependencyObject>(ReferenceEqualityComparer.Instance);
        var stack = new Stack<DependencyObject>();
        stack.Push(root);
        while (stack.Count > 0)
        {
            var d = stack.Pop();
            if (!seen.Add(d))
            {
                continue;
            }

            Visit(d);

            foreach (object child in LogicalTreeHelper.GetChildren(d))
            {
                if (child is DependencyObject c)
                {
                    stack.Push(c);
                }
            }

            if (d is Visual or System.Windows.Media.Media3D.Visual3D)
            {
                int n = VisualTreeHelper.GetChildrenCount(d);
                for (int i = 0; i < n; i++)
                {
                    stack.Push(VisualTreeHelper.GetChild(d, i));
                }
            }
        }
    }

    private static void Visit(DependencyObject d)
    {
        switch (d)
        {
            case TextBox or PasswordBox:
                return;
            case TextBlock tb:
                if (tb.Inlines.Count <= 1 && tb.Inlines.FirstInline is null or Run)
                {
                    Track(tb, TextBlock.TextProperty);
                }

                break;
            case Run run:
                if (run.Parent is not TextBlock { Inlines.Count: <= 1 })
                {
                    Track(run, Run.TextProperty);
                }

                break;
            case HeaderedContentControl { Header: string }:
                Track(d, HeaderedContentControl.HeaderProperty);
                break;
        }

        if (d is ContentControl { Content: string } and not ToolTip)
        {
            Track(d, ContentControl.ContentProperty);
        }

        if (d is FrameworkElement { ToolTip: string } fe)
        {
            Track(fe, FrameworkElement.ToolTipProperty);
        }
    }

    private static void Track(DependencyObject d, DependencyProperty property)
    {
        if (d.GetValue(property) is not string current || current.Length == 0)
        {
            return;
        }

        var source = Sources.GetOrCreateValue(d);
        string english = source.Values.TryGetValue(property, out var known) && known.Shown == current
            ? known.English
            : current;
        if (english == current && _outputs.Contains(current))
        {
            return;
        }

        string shown = Translate(english, 0);
        source.Values[property] = (english, shown);
        if (!string.Equals(current, shown, StringComparison.Ordinal))
        {
            d.SetCurrentValue(property, shown);
        }
    }
}
