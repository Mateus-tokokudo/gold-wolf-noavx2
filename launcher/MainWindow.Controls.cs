using System.Globalization;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using GoldWolf.Services;

namespace GoldWolf;

public partial class MainWindow
{
    private ControlsBindingsDocument _controlsDoc = ControlsBindingsService.CreateDefaults();
    private string? _capturingActionId;
    private int _capturingSlotIndex = -1; // -1 means adding a new key

    internal string ControlsBindingsFilePath => ControlsBindingsService.ResolveBindingsPath();
    internal bool IsCapturingControl => _capturingActionId is not null;

    private void LoadControlsIntoUi()
    {
        _controlsDoc = ControlsBindingsService.Load(ControlsBindingsFilePath);
        CancelControlCapture(rerender: false);
        RenderControlsList();
    }

    private void RenderControlsList()
    {
        if (ControlsListPanel is null)
        {
            return;
        }

        ControlsListPanel.Children.Clear();
        var duplicates = ControlsBindingsService.FindDuplicateKeys(_controlsDoc);
        var duplicateCanon = new HashSet<string>(
            duplicates.Keys.Select(ControlsBindingsService.CanonicalCompareKey),
            StringComparer.OrdinalIgnoreCase);

        if (duplicates.Count > 0)
        {
            string sharedKeys = string.Join(", ", duplicates.Keys.Select(ControlsBindingsService.FormatKeyDisplay));
            ControlsDuplicateWarningText.Text = string.Format(
                CultureInfo.InvariantCulture,
                Loc.T("Same key on multiple actions: {0}"),
                sharedKeys);
            ControlsDuplicateWarningBorder.Visibility = Visibility.Visible;
        }
        else
        {
            ControlsDuplicateWarningText.Text = string.Empty;
            ControlsDuplicateWarningBorder.Visibility = Visibility.Collapsed;
        }

        if (_capturingActionId is not null)
        {
            var spec = ControlsBindingsService.Actions.FirstOrDefault(a => a.Id == _capturingActionId);
            string actionName = spec is not null ? Loc.T(spec.LabelKey) : _capturingActionId;
            ControlsCaptureText.Text = string.Format(
                CultureInfo.InvariantCulture,
                Loc.T("Press a key, mouse button, or wheel for {0}..."),
                actionName);
            ControlsCaptureBanner.Visibility = Visibility.Visible;
        }
        else
        {
            ControlsCaptureBanner.Visibility = Visibility.Collapsed;
        }

        for (int i = 0; i < ControlsBindingsService.Actions.Count; i++)
        {
            var action = ControlsBindingsService.Actions[i];
            if (i > 0)
            {
                ControlsListPanel.Children.Add(new Border
                {
                    Height = 1,
                    Background = (Brush)FindResource("BorderSubtleBrush"),
                });
            }

            var row = new Grid { Margin = new Thickness(0, 6, 0, 6) };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            var label = new TextBlock
            {
                Text = Loc.T(action.LabelKey),
                FontSize = 13,
                FontWeight = FontWeights.SemiBold,
                Foreground = (Brush)FindResource("TextPrimaryBrush"),
                VerticalAlignment = VerticalAlignment.Center,
                Margin = new Thickness(0, 0, 12, 0),
                TextTrimming = TextTrimming.CharacterEllipsis,
            };
            Grid.SetColumn(label, 0);
            row.Children.Add(label);

            var chipsPanel = new WrapPanel
            {
                Orientation = Orientation.Horizontal,
                VerticalAlignment = VerticalAlignment.Center,
                HorizontalAlignment = HorizontalAlignment.Right,
            };
            Grid.SetColumn(chipsPanel, 1);

            var keys = _controlsDoc.Bindings.TryGetValue(action.Id, out var list) ? list : [];
            if (keys.Count == 0)
            {
                chipsPanel.Children.Add(new TextBlock
                {
                    Text = Loc.T("Not bound"),
                    FontSize = 12,
                    Foreground = (Brush)FindResource("TextMutedBrush"),
                    VerticalAlignment = VerticalAlignment.Center,
                    Margin = new Thickness(0, 0, 8, 0),
                });
            }

            for (int slot = 0; slot < keys.Count; slot++)
            {
                string token = keys[slot];
                int capturedSlot = slot;
                bool isThisCapturing = _capturingActionId == action.Id && _capturingSlotIndex == slot;
                bool isDup = duplicateCanon.Contains(ControlsBindingsService.CanonicalCompareKey(token));

                var chipBorder = new Border
                {
                    CornerRadius = new CornerRadius(5),
                    Background = (Brush)FindResource(isThisCapturing ? "BgHoverBrush" : "BgPressedBrush"),
                    BorderBrush = (Brush)FindResource(isThisCapturing
                        ? "BorderFocusBrush"
                        : isDup
                            ? "StatusWarnBrush"
                            : "BorderLineBrush"),
                    BorderThickness = new Thickness(isThisCapturing ? 1.5 : 1),
                    Margin = new Thickness(0, 2, 6, 2),
                };

                var chipGrid = new StackPanel { Orientation = Orientation.Horizontal };

                var keyBtn = new Button
                {
                    Style = (Style)FindResource("GhostButton"),
                    Content = isThisCapturing
                        ? Loc.T("Press a key...")
                        : ControlsBindingsService.FormatKeyDisplay(token),
                    FontSize = 12,
                    FontWeight = FontWeights.SemiBold,
                    Foreground = (Brush)FindResource(isThisCapturing
                        ? "GoldLightBrush"
                        : isDup
                            ? "StatusWarnBrush"
                            : "TextPrimaryBrush"),
                    Padding = new Thickness(10, 4, 8, 4),
                    MinWidth = 48,
                };
                AutomationProperties.SetAutomationId(keyBtn, $"ControlKey_{action.Id}_{slot}");
                keyBtn.Click += (_, _) => BeginControlCapture(action.Id, capturedSlot);
                chipGrid.Children.Add(keyBtn);

                var removeBtn = new Button
                {
                    Style = (Style)FindResource("GhostButton"),
                    Content = "\u00D7",
                    FontSize = 13,
                    Foreground = (Brush)FindResource("TextSecondaryBrush"),
                    Padding = new Thickness(6, 2, 8, 3),
                    ToolTip = Loc.T("Remove key"),
                };
                AutomationProperties.SetAutomationId(removeBtn, $"ControlRemove_{action.Id}_{slot}");
                removeBtn.Click += (_, _) => RemoveControlKey(action.Id, capturedSlot);
                chipGrid.Children.Add(removeBtn);

                chipBorder.Child = chipGrid;
                chipsPanel.Children.Add(chipBorder);
            }

            bool isAddingHere = _capturingActionId == action.Id && _capturingSlotIndex == -1;
            var addBtn = new Button
            {
                Style = (Style)FindResource("SecondaryButton"),
                Content = isAddingHere ? Loc.T("Press a key...") : "+",
                Height = 28,
                MinWidth = isAddingHere ? 92 : 30,
                Padding = isAddingHere ? new Thickness(10, 0, 10, 0) : new Thickness(0),
                FontSize = isAddingHere ? 12 : 14,
                Margin = new Thickness(0, 2, 0, 2),
                ToolTip = Loc.T("Add key"),
            };
            if (isAddingHere)
            {
                addBtn.BorderBrush = (Brush)FindResource("BorderFocusBrush");
                addBtn.Foreground = (Brush)FindResource("GoldLightBrush");
            }

            AutomationProperties.SetAutomationId(addBtn, $"ControlAdd_{action.Id}");
            addBtn.Click += (_, _) => BeginControlCapture(action.Id, -1);
            chipsPanel.Children.Add(addBtn);

            row.Children.Add(chipsPanel);
            ControlsListPanel.Children.Add(row);
        }
    }

    internal void BeginControlCapture(string actionId, int slotIndex)
    {
        _capturingActionId = actionId;
        _capturingSlotIndex = slotIndex;
        RenderControlsList();
    }

    internal void CancelControlCapture(bool rerender = true)
    {
        if (_capturingActionId is null)
        {
            return;
        }

        _capturingActionId = null;
        _capturingSlotIndex = -1;
        if (rerender)
        {
            RenderControlsList();
        }
    }

    internal bool ApplyCapturedToken(string token)
    {
        if (_capturingActionId is null)
        {
            return false;
        }

        string actionId = _capturingActionId;
        int slotIndex = _capturingSlotIndex;
        _capturingActionId = null;
        _capturingSlotIndex = -1;

        if (slotIndex >= 0)
        {
            ControlsBindingsService.ReplaceKey(_controlsDoc, actionId, slotIndex, token);
        }
        else
        {
            ControlsBindingsService.AddKey(_controlsDoc, actionId, token);
        }

        ControlsBindingsService.Save(ControlsBindingsFilePath, _controlsDoc);
        RenderControlsList();
        return true;
    }

    internal void RemoveControlKey(string actionId, int slotIndex)
    {
        CancelControlCapture(rerender: false);
        ControlsBindingsService.RemoveKey(_controlsDoc, actionId, slotIndex);
        ControlsBindingsService.Save(ControlsBindingsFilePath, _controlsDoc);
        RenderControlsList();
    }

    internal void ResetControlsToDefaults()
    {
        CancelControlCapture(rerender: false);
        ControlsBindingsService.ResetToDefaults(_controlsDoc);
        ControlsBindingsService.Save(ControlsBindingsFilePath, _controlsDoc);
        RenderControlsList();
    }

    private void ControlsResetDefaults_Click(object sender, RoutedEventArgs e) => ResetControlsToDefaults();

    private void ControlsCancelCapture_Click(object sender, RoutedEventArgs e) => CancelControlCapture(rerender: true);

    private void Window_PreviewKeyDown(object sender, KeyEventArgs e)
    {
        if (_capturingActionId is null)
        {
            return;
        }

        Key actualKey = e.Key == Key.System ? e.SystemKey : e.Key;
        string? token = ControlsBindingsService.TokenFromKey(actualKey);
        e.Handled = true;
        if (token is not null)
        {
            ApplyCapturedToken(token);
        }
    }

    private void Window_PreviewMouseDown(object sender, MouseButtonEventArgs e)
    {
        if (_capturingActionId is null)
        {
            return;
        }

        if (IsDescendantOf(e.OriginalSource as DependencyObject, ControlsCancelCaptureButton))
        {
            return;
        }

        string? token = ControlsBindingsService.TokenFromMouseButton(e.ChangedButton);
        e.Handled = true;
        if (token is not null)
        {
            ApplyCapturedToken(token);
        }
    }

    private void Window_PreviewMouseWheel(object sender, MouseWheelEventArgs e)
    {
        if (_capturingActionId is null)
        {
            return;
        }

        string? token = ControlsBindingsService.TokenFromMouseWheel(e.Delta);
        e.Handled = true;
        if (token is not null)
        {
            ApplyCapturedToken(token);
        }
    }

    private static bool IsDescendantOf(DependencyObject? child, DependencyObject? ancestor)
    {
        if (child is null || ancestor is null)
        {
            return false;
        }

        var current = child;
        while (current is not null)
        {
            if (ReferenceEquals(current, ancestor))
            {
                return true;
            }

            current = VisualTreeHelper.GetParent(current);
        }

        return false;
    }
}
