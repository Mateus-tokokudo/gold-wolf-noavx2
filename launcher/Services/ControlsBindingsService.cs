using System.Globalization;
using System.IO;
using System.Text;
using System.Windows.Input;

namespace GoldWolf.Services;

public sealed record ControlActionSpec(
    string Id,
    string LabelKey,
    string[] DefaultKeys);

public sealed class ControlsBindingsDocument
{
    public string Sensitivity { get; set; } = ControlsBindingsService.DefaultSensitivity;
    public Dictionary<string, List<string>> Bindings { get; } = new(StringComparer.OrdinalIgnoreCase);
    public List<string> SkippedLines { get; } = new();
}

/// Reads and writes `%LOCALAPPDATA%\victory-rx580\bindings.ini` in the exact format
/// parsed by `crates/victory-hle/src/modules/mnk.rs`.
public static class ControlsBindingsService
{
    public const string DefaultSensitivity = "0.135";

    public static readonly IReadOnlyList<ControlActionSpec> Actions =
    [
        new("MoveUp", "Move forward / Accelerate", ["W"]),
        new("MoveDown", "Move back / Brake", ["S"]),
        new("MoveLeft", "Move left", ["A"]),
        new("MoveRight", "Move right", ["D"]),
        new("RT", "Shoot (RT)", ["Mouse1"]),
        new("LT", "Aim (LT)", ["Mouse2"]),
        new("A", "Sprint / Accept (A)", ["Shift", "Enter"]),
        new("B", "Reload / Back (B)", ["R", "Backspace"]),
        new("X", "Jump / Climb (X)", ["Space"]),
        new("Y", "Enter vehicle / Interact (Y)", ["F"]),
        new("LB", "Weapon wheel (LB)", ["Tab"]),
        new("RB", "Cover (RB)", ["Q"]),
        new("LS", "Crouch / Horn (LS)", ["Ctrl"]),
        new("RS", "Look behind (RS)", ["Mouse3"]),
        new("Menu", "Pause / Map (Menu)", ["Esc"]),
        new("View", "Camera view (View)", ["V"]),
        new("DpadUp", "D-pad Up", ["Up"]),
        new("DpadDown", "D-pad Down", ["Down"]),
        new("DpadLeft", "D-pad Left", ["Left"]),
        new("DpadRight", "D-pad Right", ["Right"]),
    ];

    private static readonly Dictionary<string, ControlActionSpec> ActionsById =
        Actions.ToDictionary(a => a.Id, StringComparer.OrdinalIgnoreCase);

    private static readonly Dictionary<string, string> NamedTokens = new(StringComparer.OrdinalIgnoreCase)
    {
        ["Mouse1"] = "Mouse1",
        ["Mouse2"] = "Mouse2",
        ["Mouse3"] = "Mouse3",
        ["Mouse4"] = "Mouse4",
        ["Mouse5"] = "Mouse5",
        ["WheelUp"] = "WheelUp",
        ["WheelDown"] = "WheelDown",
        ["Backspace"] = "Backspace",
        ["Tab"] = "Tab",
        ["Enter"] = "Enter",
        ["Shift"] = "Shift",
        ["Ctrl"] = "Ctrl",
        ["Alt"] = "Alt",
        ["CapsLock"] = "CapsLock",
        ["Caps"] = "CapsLock",
        ["Esc"] = "Esc",
        ["Space"] = "Space",
        ["PageUp"] = "PageUp",
        ["PgUp"] = "PageUp",
        ["PageDown"] = "PageDown",
        ["PgDn"] = "PageDown",
        ["End"] = "End",
        ["Home"] = "Home",
        ["Left"] = "Left",
        ["Up"] = "Up",
        ["Right"] = "Right",
        ["Down"] = "Down",
        ["Insert"] = "Insert",
        ["Ins"] = "Insert",
        ["Delete"] = "Delete",
        ["Del"] = "Delete",
        ["Numpad0"] = "Numpad0",
        ["Numpad1"] = "Numpad1",
        ["Numpad2"] = "Numpad2",
        ["Numpad3"] = "Numpad3",
        ["Numpad4"] = "Numpad4",
        ["Numpad5"] = "Numpad5",
        ["Numpad6"] = "Numpad6",
        ["Numpad7"] = "Numpad7",
        ["Numpad8"] = "Numpad8",
        ["Numpad9"] = "Numpad9",
        ["F1"] = "F1",
        ["F2"] = "F2",
        ["F3"] = "F3",
        ["F4"] = "F4",
        ["F5"] = "F5",
        ["F6"] = "F6",
        ["F7"] = "F7",
        ["F8"] = "F8",
        ["F9"] = "F9",
        ["F10"] = "F10",
        ["F11"] = "F11",
        ["F12"] = "F12",
        ["LShift"] = "LShift",
        ["RShift"] = "RShift",
        ["LCtrl"] = "LCtrl",
        ["RCtrl"] = "RCtrl",
        ["LAlt"] = "LAlt",
        ["RAlt"] = "RAlt",
    };

    /// Resolves `%LOCALAPPDATA%\victory-rx580\bindings.ini` (or explicit env override).
    public static string ResolveBindingsPath()
    {
        string? testOverride = Environment.GetEnvironmentVariable("GOLDWOLF_BINDINGS_FILE");
        if (!string.IsNullOrWhiteSpace(testOverride))
        {
            return Path.GetFullPath(testOverride.Trim());
        }

        string? explicitPath = Environment.GetEnvironmentVariable("VICTORY_MNK_BINDINGS");
        if (!string.IsNullOrWhiteSpace(explicitPath))
        {
            return Path.GetFullPath(explicitPath.Trim());
        }

        string? dataDir = Environment.GetEnvironmentVariable("VICTORY_DATA_DIR");
        if (!string.IsNullOrWhiteSpace(dataDir))
        {
            return Path.Combine(Path.GetFullPath(dataDir.Trim()), "bindings.ini");
        }

        string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        return Path.Combine(localAppData, "victory-rx580", "bindings.ini");
    }

    public static ControlsBindingsDocument CreateDefaults()
    {
        var doc = new ControlsBindingsDocument { Sensitivity = DefaultSensitivity };
        foreach (var action in Actions)
        {
            doc.Bindings[action.Id] = new List<string>(action.DefaultKeys);
        }

        return doc;
    }

    public static ControlsBindingsDocument Load(string path)
    {
        if (!File.Exists(path))
        {
            return CreateDefaults();
        }

        string text;
        try
        {
            text = File.ReadAllText(path, Encoding.UTF8);
        }
        catch
        {
            return CreateDefaults();
        }

        return Parse(text);
    }

    public static ControlsBindingsDocument Parse(string text)
    {
        var doc = new ControlsBindingsDocument { Sensitivity = DefaultSensitivity };
        var specified = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        string[] lines = text.Replace("\r\n", "\n", StringComparison.Ordinal).Split('\n');
        for (int i = 0; i < lines.Length; i++)
        {
            string raw = lines[i];
            int hash = raw.IndexOf('#');
            string line = (hash >= 0 ? raw[..hash] : raw).Trim();
            if (line.Length == 0)
            {
                continue;
            }

            int eq = line.IndexOf('=');
            if (eq < 0)
            {
                doc.SkippedLines.Add($"line {i + 1}: {line}");
                continue;
            }

            string actionKey = line[..eq].Trim();
            string valuePart = line[(eq + 1)..].Trim();

            if (actionKey.Equals("Sensitivity", StringComparison.OrdinalIgnoreCase))
            {
                if (float.TryParse(valuePart, NumberStyles.Float, CultureInfo.InvariantCulture, out float sens)
                    && float.IsFinite(sens) && sens > 0f)
                {
                    doc.Sensitivity = sens.ToString("0.#####", CultureInfo.InvariantCulture);
                }
                else
                {
                    doc.SkippedLines.Add($"line {i + 1}: {line}");
                }

                continue;
            }

            if (!ActionsById.TryGetValue(actionKey, out var spec))
            {
                doc.SkippedLines.Add($"line {i + 1}: {line}");
                continue;
            }

            if (valuePart.Length == 0)
            {
                if (!specified.Contains(spec.Id))
                {
                    doc.Bindings[spec.Id] = new List<string>();
                }

                specified.Add(spec.Id);
                continue;
            }

            string[] parts = valuePart.Split(',');
            var parsedKeys = new List<string>(parts.Length);
            bool bad = false;
            foreach (string p in parts)
            {
                string? norm = NormalizeToken(p);
                if (norm is null)
                {
                    bad = true;
                    break;
                }

                parsedKeys.Add(norm);
            }

            if (bad)
            {
                doc.SkippedLines.Add($"line {i + 1}: {line}");
                continue;
            }

            if (!doc.Bindings.TryGetValue(spec.Id, out var list) || !specified.Contains(spec.Id))
            {
                list = new List<string>();
                doc.Bindings[spec.Id] = list;
            }

            foreach (string k in parsedKeys)
            {
                if (!list.Contains(k, StringComparer.OrdinalIgnoreCase))
                {
                    list.Add(k);
                }
            }

            specified.Add(spec.Id);
        }

        // Fill any action omitted from a partial file with its default keys.
        foreach (var action in Actions)
        {
            if (!specified.Contains(action.Id))
            {
                doc.Bindings[action.Id] = new List<string>(action.DefaultKeys);
            }
        }

        return doc;
    }

    public static string Serialize(ControlsBindingsDocument doc)
    {
        var sb = new StringBuilder();
        sb.Append("# Edit while the game is closed, or save for your next launch.\n");
        sb.Append("# Multiple keys for one button are separated by commas. Mouse1 = left, Mouse2 = right.\n");
        sb.Append("# A-Z, 0-9, named keys below, or Windows virtual key codes such as 0xA2.\n");
        sb.Append("# WheelUp and WheelDown are the mouse wheel: each notch is one short press (about 70 ms,\n");
        sb.Append("# 40 ms apart when queued), e.g. \"DpadUp = Up, WheelUp\".\n");
        sb.Append("# Sensitivity is stick deflection per cursor pixel over an 8 ms polling interval.\n");

        string sens = string.IsNullOrWhiteSpace(doc.Sensitivity) ? DefaultSensitivity : doc.Sensitivity.Trim();
        sb.Append("Sensitivity = ").Append(sens).Append('\n');

        foreach (var action in Actions)
        {
            var keys = doc.Bindings.TryGetValue(action.Id, out var list) ? list : [];
            if (keys.Count == 0)
            {
                sb.Append(action.Id).Append(" =\n");
            }
            else
            {
                sb.Append(action.Id).Append(" = ").Append(string.Join(", ", keys)).Append('\n');
            }
        }

        return sb.ToString();
    }

    public static void Save(string path, ControlsBindingsDocument doc)
    {
        string? dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }

        string content = Serialize(doc);
        var utf8NoBom = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
        string tmp = path + ".tmp";
        try
        {
            File.WriteAllText(tmp, content, utf8NoBom);
            File.Move(tmp, path, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tmp)) File.Delete(tmp); } catch { }
            File.WriteAllText(path, content, utf8NoBom);
        }
    }

    public static string? NormalizeToken(string raw)
    {
        string trimmed = raw.Trim();
        if (trimmed.Length == 0)
        {
            return null;
        }

        if (trimmed.Length == 1)
        {
            char c = char.ToUpperInvariant(trimmed[0]);
            if ((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'))
            {
                return c.ToString();
            }

            return null;
        }

        if (trimmed.StartsWith("0x", StringComparison.OrdinalIgnoreCase))
        {
            if (byte.TryParse(trimmed.AsSpan(2), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out byte vk)
                && vk > 0 && vk < 255)
            {
                return $"0x{vk:X2}";
            }

            return null;
        }

        return NamedTokens.TryGetValue(trimmed, out string? canonical) ? canonical : null;
    }

    /// Converts a WPF keyboard key to a `bindings.ini` token accepted by `mnk.rs`.
    public static string? TokenFromKey(Key key)
    {
        if (key is >= Key.A and <= Key.Z)
        {
            return ((char)('A' + (key - Key.A))).ToString();
        }

        if (key is >= Key.D0 and <= Key.D9)
        {
            return ((char)('0' + (key - Key.D0))).ToString();
        }

        if (key is >= Key.NumPad0 and <= Key.NumPad9)
        {
            return $"Numpad{key - Key.NumPad0}";
        }

        if (key is >= Key.F1 and <= Key.F12)
        {
            return $"F{(key - Key.F1) + 1}";
        }

        switch (key)
        {
            case Key.LeftShift:
            case Key.RightShift:
                return "Shift";
            case Key.LeftCtrl:
            case Key.RightCtrl:
                return "Ctrl";
            case Key.LeftAlt:
            case Key.RightAlt:
                return "Alt";
            case Key.Back:
                return "Backspace";
            case Key.Tab:
                return "Tab";
            case Key.Return:
                return "Enter";
            case Key.Escape:
                return "Esc";
            case Key.Space:
                return "Space";
            case Key.Left:
                return "Left";
            case Key.Up:
                return "Up";
            case Key.Right:
                return "Right";
            case Key.Down:
                return "Down";
            case Key.CapsLock:
                return "CapsLock";
            case Key.Insert:
                return "Insert";
            case Key.Delete:
                return "Delete";
            case Key.Home:
                return "Home";
            case Key.End:
                return "End";
            case Key.PageUp:
                return "PageUp";
            case Key.PageDown:
                return "PageDown";
            case Key.None:
            case Key.System:
            case Key.DeadCharProcessed:
            case Key.ImeProcessed:
                return null;
        }

        int vk = KeyInterop.VirtualKeyFromKey(key);
        if (vk >= 0x08 && vk <= 0xFE)
        {
            return $"0x{vk:X2}";
        }

        return null;
    }

    public static string? TokenFromMouseButton(MouseButton button) => button switch
    {
        MouseButton.Left => "Mouse1",
        MouseButton.Right => "Mouse2",
        MouseButton.Middle => "Mouse3",
        MouseButton.XButton1 => "Mouse4",
        MouseButton.XButton2 => "Mouse5",
        _ => null,
    };

    public static string? TokenFromMouseWheel(int delta) => delta switch
    {
        > 0 => "WheelUp",
        < 0 => "WheelDown",
        _ => null,
    };

    public static void ReplaceKey(ControlsBindingsDocument doc, string actionId, int slotIndex, string token)
    {
        if (!ActionsById.ContainsKey(actionId))
        {
            return;
        }

        if (!doc.Bindings.TryGetValue(actionId, out var list))
        {
            list = new List<string>();
            doc.Bindings[actionId] = list;
        }

        if (slotIndex < 0 || slotIndex >= list.Count)
        {
            AddKey(doc, actionId, token);
            return;
        }

        list[slotIndex] = token;
        // Deduplicate within the same action while preserving the edited slot.
        for (int i = list.Count - 1; i >= 0; i--)
        {
            if (i != slotIndex && list[i].Equals(token, StringComparison.OrdinalIgnoreCase))
            {
                list.RemoveAt(i);
            }
        }
    }

    public static void AddKey(ControlsBindingsDocument doc, string actionId, string token)
    {
        if (!ActionsById.ContainsKey(actionId))
        {
            return;
        }

        if (!doc.Bindings.TryGetValue(actionId, out var list))
        {
            list = new List<string>();
            doc.Bindings[actionId] = list;
        }

        if (!list.Contains(token, StringComparer.OrdinalIgnoreCase))
        {
            list.Add(token);
        }
    }

    public static void RemoveKey(ControlsBindingsDocument doc, string actionId, int slotIndex)
    {
        if (!doc.Bindings.TryGetValue(actionId, out var list))
        {
            return;
        }

        if (slotIndex >= 0 && slotIndex < list.Count)
        {
            list.RemoveAt(slotIndex);
        }
    }

    public static void ResetToDefaults(ControlsBindingsDocument doc)
    {
        doc.Sensitivity = DefaultSensitivity;
        doc.SkippedLines.Clear();
        doc.Bindings.Clear();
        foreach (var action in Actions)
        {
            doc.Bindings[action.Id] = new List<string>(action.DefaultKeys);
        }
    }

    /// Canonical key identity used to detect duplicates across actions (e.g. LShift/Shift).
    public static string CanonicalCompareKey(string token) => token.ToUpperInvariant() switch
    {
        "LSHIFT" or "RSHIFT" or "0XA0" or "0XA1" or "0X10" => "SHIFT",
        "LCTRL" or "RCTRL" or "0XA2" or "0XA3" or "0X11" => "CTRL",
        "LALT" or "RALT" or "0XA4" or "0XA5" or "0X12" => "ALT",
        "0X01" => "MOUSE1",
        "0X02" => "MOUSE2",
        "0X04" => "MOUSE3",
        "0X05" => "MOUSE4",
        "0X06" => "MOUSE5",
        "0X0E" => "WHEELUP",
        "0X0F" => "WHEELDOWN",
        string other => other,
    };

    /// Returns tokens bound to two or more distinct actions (canonical key -> list of action IDs).
    public static Dictionary<string, List<string>> FindDuplicateKeys(ControlsBindingsDocument doc)
    {
        var owners = new Dictionary<string, (string DisplayToken, List<string> ActionIds)>(StringComparer.OrdinalIgnoreCase);

        foreach (var action in Actions)
        {
            if (!doc.Bindings.TryGetValue(action.Id, out var keys))
            {
                continue;
            }

            var seenInAction = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (string token in keys)
            {
                string canon = CanonicalCompareKey(token);
                if (!seenInAction.Add(canon))
                {
                    continue;
                }

                if (!owners.TryGetValue(canon, out var entry))
                {
                    entry = (token, new List<string>());
                    owners[canon] = entry;
                }

                entry.ActionIds.Add(action.Id);
            }
        }

        var duplicates = new Dictionary<string, List<string>>(StringComparer.OrdinalIgnoreCase);
        foreach (var (_, (displayToken, actionIds)) in owners)
        {
            if (actionIds.Count >= 2)
            {
                duplicates[displayToken] = actionIds;
            }
        }

        return duplicates;
    }

    /// Localized, player-readable display name for a `bindings.ini` key token.
    public static string FormatKeyDisplay(string token) => token.ToUpperInvariant() switch
    {
        "MOUSE1" => Loc.T("Left click"),
        "MOUSE2" => Loc.T("Right click"),
        "MOUSE3" => Loc.T("Middle click"),
        "MOUSE4" => Loc.T("Mouse 4"),
        "MOUSE5" => Loc.T("Mouse 5"),
        "WHEELUP" => Loc.T("Wheel up"),
        "WHEELDOWN" => Loc.T("Wheel down"),
        "SPACE" => Loc.T("Space"),
        "UP" => Loc.T("Up"),
        "DOWN" => Loc.T("Down"),
        "LEFT" => Loc.T("Left"),
        "RIGHT" => Loc.T("Right"),
        _ => token,
    };
}
