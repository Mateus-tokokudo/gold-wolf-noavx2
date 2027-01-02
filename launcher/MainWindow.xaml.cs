using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Animation;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using System.Windows.Threading;
using GoldWolf.Models;
using GoldWolf.Services;
using Microsoft.Win32;
using Path = System.IO.Path;

namespace GoldWolf;

public partial class MainWindow : Window
{
    private const string DiscordUrl = "https://discord.gg/YWc5pZ2jN";
    private const string GitHubUrl = "https://github.com/bymsec/gold-wolf";

    private enum HomeActionMode
    {
        Play,
        Prepare,
        ResumePrepare,
        UpdateShaders,
        Disabled,
    }

    private enum AlertActionKind
    {
        None,
        PickFolder,
        OpenEngineFolder,
        Recheck,
        PrepareAgain,
    }

    private readonly PackagePaths _paths;
    private readonly LauncherSettings _settings;
    private readonly EngineSessionService _session = new();
    private readonly DispatcherTimer _hangTimer;
    private readonly string _launcherVersion;

    private readonly string? _previewMode;
    private readonly string? _screenshotPath;
    private readonly string? _langOverride;
    private readonly string? _sizeOverride;
    private readonly bool _startMaximized;
    private readonly StartupUpdateRecoveryResult? _startupRecovery;

    private ProfileLoadResult _profileResult = new(null, null, null);
    private HardwareReport _hardware;
    private GameFolderCheck _folderCheck;

    private UIElement _activeScreen;
    private UIElement _screenBeforeSettings;
    private Storyboard? _ambientStoryboard;
    private bool _ambientRunning;

    private bool _initializing = true;
    private bool _loadingGameSettings;
    private bool _isLaunching;
    private DateTime _lastPlayClickUtc = DateTime.MinValue;
    private bool _inPrepareFlow;
    private bool _preparePaused;
    private bool _prepareCancelled;
    private int _activePrepareStep;
    private double _hangThresholdSeconds = 45.0;

    private HomeActionMode _homeActionMode = HomeActionMode.Disabled;
    private AlertActionKind _alertActionKind = AlertActionKind.None;
    private ExitReport? _lastCrashReport;

    public MainWindow(
        string? previewMode = null,
        string? screenshotPath = null,
        string? langOverride = null,
        string? rootOverride = null,
        string? sizeOverride = null,
        bool startMaximized = false,
        StartupUpdateRecoveryResult? startupRecovery = null)
    {
        InitializeComponent();

        _previewMode = previewMode;
        _screenshotPath = screenshotPath;
        _langOverride = langOverride;
        _sizeOverride = sizeOverride;
        _startMaximized = startMaximized;
        _startupRecovery = startupRecovery;
        _paths = new PackagePaths(rootOverride);
        _paths.EnsureDataDirectories();
        _settings = LauncherSettings.Load(_paths.SettingsPath);
        _activeScreen = HomeView;
        _screenBeforeSettings = HomeView;

        _launcherVersion = UpdateService.CurrentVersionText;

        if (double.TryParse(Environment.GetEnvironmentVariable("GOLDWOLF_HANG_SECONDS"),
            NumberStyles.Float, CultureInfo.InvariantCulture, out double customHang) && customHang > 0)
        {
            _hangThresholdSeconds = customHang;
        }

        _folderCheck = GameFolderValidator.Validate(_settings.GameFolder);
        _hardware = HardwareCheck.Run(_settings.GameFolder, _paths.DataDir);

        _session.PrepareProgressReceived += OnPrepareProgressReceived;
        _session.SessionEnded += OnSessionEnded;

        _hangTimer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(2) };
        _hangTimer.Tick += HangTimer_Tick;

        Loaded += MainWindow_Loaded;
        ContentRendered += MainWindow_ContentRendered;
        Closing += MainWindow_Closing;
        StateChanged += MainWindow_StateChanged;
        IsVisibleChanged += (_, _) => UpdateAmbientAnimation();
    }

    private void MainWindow_Loaded(object sender, RoutedEventArgs e)
    {
        _ambientStoryboard = TryFindResource("AmbientGlowStoryboard") as Storyboard;
        ApplyWindowSizeOverride();
        ClampToWorkArea();
        InitLanguage();
        TitleVersionText.Text = _launcherVersion;

        if (!string.IsNullOrWhiteSpace(_previewMode))
        {
            ApplyPreview(_previewMode);
            _initializing = false;
            UpdateAmbientAnimation();
            return;
        }

        RefreshAllState();
        _initializing = false;

        if (_folderCheck.Status == GameFolderStatus.NotSet && !_settings.PrepareCompleted)
        {
            ShowScreen(FirstStartView);
        }
        else
        {
            ShowScreen(HomeView);
        }

        if (_startupRecovery is not null)
        {
            ApplyStartupUpdateRecovery(_startupRecovery);
        }

        _ = StartBackgroundUpdateCheckAsync();
        UpdateAmbientAnimation();
    }

    private void MainWindow_StateChanged(object? sender, EventArgs e)
    {
        bool maximized = WindowState == WindowState.Maximized;
        RootBorder.Margin = maximized ? new Thickness(7) : new Thickness(0);
        MaximizeChromeButton.Content = maximized ? "\uE923" : "\uE922";
        MaximizeChromeButton.ToolTip = Loc.T(maximized ? "Restore" : "Maximize");
        UpdateAmbientAnimation();
    }

    /// Runs the subtle backdrop animation only when visible, not minimized, and not running the game.
    private void UpdateAmbientAnimation()
    {
        if (_ambientStoryboard is null)
        {
            return;
        }

        bool gameRunning = _session.IsRunning && !_inPrepareFlow;
        bool shouldRun = IsVisible
            && WindowState != WindowState.Minimized
            && !gameRunning
            && string.IsNullOrWhiteSpace(_screenshotPath);

        if (shouldRun && !_ambientRunning)
        {
            _ambientStoryboard.Begin(this, isControllable: true);
            _ambientRunning = true;
        }
        else if (!shouldRun && _ambientRunning)
        {
            _ambientStoryboard.Stop(this);
            _ambientRunning = false;
        }
    }

    private void MainWindow_ContentRendered(object? sender, EventArgs e)
    {
        if (string.IsNullOrWhiteSpace(_screenshotPath))
        {
            return;
        }

        Dispatcher.BeginInvoke(() =>
        {
            SaveScreenshot(_screenshotPath);
            Close();
        }, DispatcherPriority.ApplicationIdle);
    }

    private void MainWindow_Closing(object? sender, System.ComponentModel.CancelEventArgs e)
    {
        _hangTimer.Stop();
        if (_ambientRunning && _ambientStoryboard is not null)
        {
            _ambientStoryboard.Stop(this);
            _ambientRunning = false;
        }

        if (_session.IsRunning)
        {
            if (_inPrepareFlow)
            {
                _prepareCancelled = true;
                _settings.PrepareInProgress = true;
                _settings.PrepareStepIndex = _activePrepareStep;
                _settings.Save(_paths.SettingsPath);
            }

            _session.StopOwnedProcess();
        }

        _session.Dispose();
    }

    public void HandleSecondInstanceWake()
    {
        if (WindowState == WindowState.Minimized)
        {
            WindowState = WindowState.Normal;
        }

        Activate();
        Topmost = true;
        Topmost = false;
        Focus();

        if (HomeView.Visibility == Visibility.Visible)
        {
            ShowHomeAlert(
                Loc.T("Gold Wolf is already open."),
                Loc.T("You can only run one Gold Wolf window at a time."),
                CheckLevel.Info,
                AlertActionKind.None,
                null);
        }
    }

    private void InitLanguage()
    {
        string? envLang = Environment.GetEnvironmentVariable("GOLDWOLF_LANG");
        string preferred = !string.IsNullOrWhiteSpace(_langOverride)
            ? _langOverride
            : !string.IsNullOrWhiteSpace(envLang)
                ? envLang
                : _settings.Language;

        CultureInfo? uiCulture = null;
        string? envCulture = Environment.GetEnvironmentVariable("GOLDWOLF_UI_CULTURE");
        if (!string.IsNullOrWhiteSpace(envCulture))
        {
            try { uiCulture = new CultureInfo(envCulture); } catch { }
        }

        string code = Loc.Pick(preferred, uiCulture);
        Loc.Init(code);

        SettingsLanguageCombo.Items.Clear();
        foreach (var (c, name) in Loc.Languages)
        {
            SettingsLanguageCombo.Items.Add(new ComboBoxItem { Content = name, Tag = c });
        }

        SettingsLanguageCombo.SelectedIndex = Math.Max(0, Array.FindIndex(Loc.Languages, l => l.Code == Loc.Code));
        Loc.Attach(this);
    }

    private void ApplyWindowSizeOverride()
    {
        if (_startMaximized)
        {
            WindowState = WindowState.Maximized;
            return;
        }

        if (!string.IsNullOrWhiteSpace(_sizeOverride))
        {
            string[] parts = _sizeOverride.Split('x', 'X');
            if (parts.Length == 2
                && double.TryParse(parts[0], out double w)
                && double.TryParse(parts[1], out double h))
            {
                Width = Math.Max(MinWidth, w);
                Height = Math.Max(MinHeight, h);
            }
        }
    }

    private void ClampToWorkArea()
    {
        if (WindowState == WindowState.Maximized)
        {
            return;
        }

        var work = SystemParameters.WorkArea;
        if (Width > work.Width - 16)
        {
            Width = Math.Max(MinWidth, work.Width - 16);
        }

        if (Height > work.Height - 16)
        {
            Height = Math.Max(MinHeight, work.Height - 16);
        }

        Left = work.Left + Math.Max(0, (work.Width - Width) / 2);
        Top = work.Top + Math.Max(0, (work.Height - Height) / 2);
    }

    private void RefreshAllState()
    {
        _profileResult = EngineProfileLoader.Load(_paths);
        _folderCheck = GameFolderValidator.Validate(_settings.GameFolder);
        _hardware = HardwareCheck.Run(_settings.GameFolder, _paths.DataDir);

        UpdateFooterSummary();
        UpdateFirstStartView();
        UpdateSettingsView();
        UpdateHomeView();
    }

    private void UpdateFooterSummary()
    {
        string engineVersion = _profileResult.Profile?.Version ?? string.Empty;
        string hwCompact = _hardware.CompactSummary();

        var parts = new List<string> { $"Gold Wolf {_launcherVersion}" };
        if (!string.IsNullOrWhiteSpace(engineVersion))
        {
            parts.Add(string.Format(CultureInfo.InvariantCulture, Loc.T("Engine {0}"), engineVersion));
        }

        if (!string.IsNullOrWhiteSpace(hwCompact))
        {
            parts.Add(hwCompact);
        }

        FooterVersionText.Text = string.Join(" · ", parts);
    }

    private void UpdateFirstStartView()
    {
        SetupFolderPathText.Text = string.IsNullOrWhiteSpace(_settings.GameFolder)
            ? Loc.T("No folder selected")
            : _settings.GameFolder;

        SetupFolderStatusText.Text = Loc.T(_folderCheck.Message);
        SetupFolderStatusText.Foreground = (Brush)FindResource(_folderCheck.Status switch
        {
            GameFolderStatus.Valid => "StatusOkBrush",
            GameFolderStatus.NotSet => "TextSecondaryBrush",
            _ => "StatusErrBrush",
        });

        var setupItems = new List<HardwareItem>(_hardware.Items);
        if (!_profileResult.IsOk)
        {
            setupItems.Insert(0, new HardwareItem(
                "Engine profile",
                Loc.T(_profileResult.ErrorTitle ?? "Missing"),
                CheckLevel.Block,
                _profileResult.ErrorDetail ?? "engine\\profile.json is missing or broken."));
        }

        if (!File.Exists(_paths.EngineExePath))
        {
            setupItems.Insert(0, new HardwareItem(
                "Engine",
                Loc.T("Engine is missing"),
                CheckLevel.Block,
                "engine\\oldwolf.exe was not found. It may have been removed by antivirus or the package is incomplete."));
        }

        RenderHardwareChecks(SetupChecksPanel, _hardware with { Items = setupItems }, compact: true);

        bool engineExists = File.Exists(_paths.EngineExePath);
        bool canContinue = _folderCheck.Status == GameFolderStatus.Valid
            && _profileResult.IsOk
            && engineExists
            && !_hardware.Blocks;

        SetupContinueButton.IsEnabled = canContinue;
        SetupContinueLabel.Text = Loc.T(_profileResult.Profile is { Prepare.Count: 0 } ? "Continue" : "Prepare shaders");
    }

    private void UpdateSettingsView()
    {
        SettingsGameFolderText.Text = string.IsNullOrWhiteSpace(_settings.GameFolder)
            ? Loc.T("Not selected")
            : _settings.GameFolder;

        SettingsShadersStatusText.Text = GetShadersStateSummary();
        SettingsCheckUpdatesToggle.IsChecked = _settings.CheckForUpdates;

        bool busy = _session.IsRunning || _inPrepareFlow;
        SettingsChangeFolderButton.IsEnabled = !busy;
        SettingsPrepareAgainButton.IsEnabled = !busy
            && _folderCheck.Status == GameFolderStatus.Valid
            && _profileResult.IsOk
            && File.Exists(_paths.EngineExePath)
            && !_hardware.Blocks;

        RenderHardwareChecks(SettingsChecksPanel, _hardware, compact: false);
        LoadGameSettingsIntoUi();
        LoadControlsIntoUi();
    }

    private void LoadGameSettingsIntoUi()
    {
        var live = LiveSettingsService.Read(_paths.LiveFilePath);
        string hudMode = NormalizeHudMode(_settings.HudMode);
        string trainer = !_settings.TrainerEnabled ? "off" : _settings.OldTrainer ? "old" : "kerosene";
        bool gameRunning = _session.IsRunning && !_inPrepareFlow;

        _loadingGameSettings = true;
        try
        {
            PopulateCombo(GameUpscalerCombo,
                [(0, Loc.T("Game's own")), (1, Loc.T("FSR 3.1"))],
                _settings.TitleUpscaler ? 0 : 1);

            PopulateCombo(GameRenderScaleCombo,
                [
                    (20, Loc.T("20%")),
                    (33, Loc.T("33%")),
                    (50, Loc.T("50%")),
                    (66, Loc.T("66% (1280x720)")),
                    (0, Loc.T("Auto (67%)")),
                    (75, Loc.T("75%")),
                    (100, Loc.T("100%")),
                ],
                live.RenderScale);

            var qualityChoices = new List<(QualityPreset, string)>
            {
                (QualityPreset.Potato, Loc.T("Potato")),
                (QualityPreset.Balanced, Loc.T("Balanced")),
                (QualityPreset.Console, Loc.T("Console")),
            };
            if (live.QualityPreset == QualityPreset.Custom)
            {
                qualityChoices.Add((QualityPreset.Custom, Loc.T("Custom")));
            }
            PopulateCombo(GameQualityCombo, qualityChoices, live.QualityPreset);

            PopulateCombo(GameFrameGenCombo,
                [(0, Loc.T("Off")), (2, "2x"), (3, "3x"), (4, "4x"), (5, "5x"), (6, "6x (MVFG-style)")],
                live.FrameGen);

            PopulateCombo(GameFrameGeneratorCombo,
                [(0, "FSR"), (1, "MVFG")],
                live.FrameGenerator);

            PopulateCombo(GameHudCombo,
                [("off", Loc.T("Off")), ("compact", Loc.T("Compact")), ("full", Loc.T("Full"))],
                hudMode);

            PopulateCombo(GameTrainerCombo,
                [("off", Loc.T("Off")), ("kerosene", "Kerosene"), ("old", Loc.T("Old trainer"))],
                trainer);

            PopulateCombo(GameHddCombo,
                [
                    ("auto", Loc.T(_hardware?.GameOnHdd == true ? "Auto (on)" : "Auto (off)")),
                    ("on", Loc.T("On")),
                    ("off", Loc.T("Off")),
                ],
                LauncherSettings.NormalizeHddMode(_settings.HddMode));
            LoadSsdCopyIntoUi();

            SettingsGameRunningNotice.Visibility = gameRunning ? Visibility.Visible : Visibility.Collapsed;
        }
        finally
        {
            _loadingGameSettings = false;
        }
    }

    private static void PopulateCombo<T>(ComboBox combo, IReadOnlyList<(T Value, string Label)> items, T selected)
    {
        combo.Items.Clear();
        int selectedIndex = 0;
        for (int i = 0; i < items.Count; i++)
        {
            combo.Items.Add(new ComboBoxItem { Content = items[i].Label, Tag = items[i].Value });
            if (EqualityComparer<T>.Default.Equals(items[i].Value, selected))
            {
                selectedIndex = i;
            }
        }

        combo.SelectedIndex = selectedIndex;
    }

    private static string NormalizeHudMode(string? raw) => (raw ?? string.Empty).Trim().ToLowerInvariant() switch
    {
        "compact" => "compact",
        "full" => "full",
        _ => "off",
    };

    private void UpdateHomeView()
    {
        if (_session.IsRunning && !_inPrepareFlow)
        {
            HomeStatusDot.Fill = (Brush)FindResource("StatusOkBrush");
            HomeStatusText.Text = Loc.T("Game is running");
            HomePlayButton.Visibility = Visibility.Collapsed;
            HomeEndGameButton.Visibility = Visibility.Visible;
            HideHomeAlert();
            RefreshUpdateBannerBusyState();
            return;
        }

        HomePlayButton.Visibility = Visibility.Visible;
        HomeEndGameButton.Visibility = Visibility.Collapsed;
        RefreshUpdateBannerBusyState();

        // 1. Critical blockers
        if (!_profileResult.IsOk)
        {
            SetHomeState(CheckLevel.Block, Loc.T(_profileResult.ErrorTitle ?? "Engine profile is broken"), HomeActionMode.Disabled, "Play", "\uE768");
            ShowHomeAlert(
                Loc.T(_profileResult.ErrorTitle ?? "Engine profile is broken"),
                Loc.T(_profileResult.ErrorDetail ?? "Re-extract the Gold Wolf package folder."),
                CheckLevel.Block,
                AlertActionKind.OpenEngineFolder,
                Loc.T("Open engine folder"));
            return;
        }

        if (!File.Exists(_paths.EngineExePath))
        {
            SetHomeState(CheckLevel.Block, Loc.T("Engine is missing"), HomeActionMode.Disabled, "Play", "\uE768");
            ShowHomeAlert(
                Loc.T("Engine is missing"),
                Loc.T("engine\\oldwolf.exe was not found. It may have been removed by antivirus or the package is incomplete."),
                CheckLevel.Block,
                AlertActionKind.OpenEngineFolder,
                Loc.T("Open engine folder"));
            return;
        }

        if (_folderCheck.Status != GameFolderStatus.Valid)
        {
            SetHomeState(CheckLevel.Block, Loc.T("Game folder"), HomeActionMode.Disabled, "Play", "\uE768");
            ShowHomeAlert(
                Loc.T("Game folder"),
                Loc.T(_folderCheck.Message),
                CheckLevel.Block,
                AlertActionKind.PickFolder,
                Loc.T("Pick folder"));
            return;
        }

        var blocker = _hardware.Items.FirstOrDefault(i => i.Level == CheckLevel.Block);
        if (blocker is not null)
        {
            SetHomeState(CheckLevel.Block, Loc.T(blocker.Label), HomeActionMode.Disabled, "Play", "\uE768");
            ShowHomeAlert(
                $"{Loc.T(blocker.Label)}: {Loc.T(blocker.Value)}",
                Loc.T(blocker.Hint),
                CheckLevel.Block,
                AlertActionKind.Recheck,
                Loc.T("Check again"));
            return;
        }

        // 2. Shader preparation state
        bool hasPrepareSteps = _profileResult.Profile!.Prepare.Count > 0;
        if (hasPrepareSteps && _settings.PrepareInProgress)
        {
            SetHomeState(CheckLevel.Warn, Loc.T("Shader preparation incomplete"), HomeActionMode.ResumePrepare, "Resume preparing", "\uE768");
            ShowHomeAlert(
                Loc.T("Shader preparation incomplete"),
                Loc.T("Paused. Progress is saved on disk and will continue from where it stopped."),
                CheckLevel.Warn,
                AlertActionKind.None,
                null);
            return;
        }

        if (hasPrepareSteps && !_settings.PrepareCompleted)
        {
            SetHomeState(CheckLevel.Warn, Loc.T("Shaders need to be prepared"), HomeActionMode.Prepare, "Prepare shaders", "\uE768");
            ShowHardwareWarningIfAny();
            return;
        }

        if (hasPrepareSteps && HasDriverChanged())
        {
            SetHomeState(CheckLevel.Warn, Loc.T("Graphics driver updated"), HomeActionMode.UpdateShaders, "Update shaders", "\uE72C");
            ShowHomeAlert(
                Loc.T("Graphics driver updated"),
                Loc.T("Your graphics driver changed since shaders were prepared. Prepare shaders again for the new driver."),
                CheckLevel.Warn,
                AlertActionKind.None,
                null);
            return;
        }

        if (hasPrepareSteps && HasEngineChanged())
        {
            SetHomeState(CheckLevel.Warn, Loc.T("Engine updated"), HomeActionMode.UpdateShaders, "Update shaders", "\uE72C");
            ShowHomeAlert(
                Loc.T("Engine updated"),
                Loc.T("The engine changed since shaders were prepared. Prepare shaders again before playing."),
                CheckLevel.Warn,
                AlertActionKind.None,
                null);
            return;
        }

        // 3. Ready to play
        SetHomeState(CheckLevel.Ok, Loc.T("Ready to play · Shaders ready"), HomeActionMode.Play, "Play", "\uE768");
        ShowHardwareWarningIfAny();
    }

    private void ShowHardwareWarningIfAny()
    {
        var warnings = _hardware.Items.Where(i => i.Level == CheckLevel.Warn).ToList();
        if (warnings.Count == 0)
        {
            HideHomeAlert();
            return;
        }

        var first = warnings[0];
        string detail = warnings.Count == 1
            ? Loc.T(first.Hint)
            : string.Join(" ", warnings.Select(w => Loc.T(w.Hint)));

        ShowHomeAlert(
            $"{Loc.T(first.Label)}: {Loc.T(first.Value)}",
            detail,
            CheckLevel.Warn,
            AlertActionKind.None,
            null);
    }

    private void SetHomeState(CheckLevel level, string statusText, HomeActionMode actionMode, string buttonLabel, string iconGlyph)
    {
        _homeActionMode = actionMode;
        HomeStatusDot.Fill = (Brush)FindResource(level switch
        {
            CheckLevel.Block => "StatusErrBrush",
            CheckLevel.Warn => "StatusWarnBrush",
            _ => "StatusOkBrush",
        });
        HomeStatusText.Text = statusText;
        HomePlayIcon.Text = iconGlyph;
        HomePlayLabel.Text = Loc.T(buttonLabel);
        HomePlayButton.IsEnabled = actionMode != HomeActionMode.Disabled && !_isLaunching;
    }

    private void ShowHomeAlert(string title, string message, CheckLevel level, AlertActionKind action, string? actionLabel)
    {
        _alertActionKind = action;
        HomeAlertBar.Background = (Brush)FindResource(level switch
        {
            CheckLevel.Block => "StatusErrBrush",
            CheckLevel.Warn => "StatusWarnBrush",
            _ => "StatusOkBrush",
        });
        HomeAlertTitle.Text = title;
        HomeAlertMessage.Text = message;
        if (action != AlertActionKind.None && !string.IsNullOrWhiteSpace(actionLabel))
        {
            HomeAlertActionButton.Content = actionLabel;
            HomeAlertActionButton.Visibility = Visibility.Visible;
        }
        else
        {
            HomeAlertActionButton.Visibility = Visibility.Collapsed;
        }

        HomeAlertBanner.Visibility = Visibility.Visible;
    }

    private void HideHomeAlert()
    {
        _alertActionKind = AlertActionKind.None;
        HomeAlertBanner.Visibility = Visibility.Collapsed;
    }

    private bool HasDriverChanged()
    {
        if (string.IsNullOrWhiteSpace(_settings.PreparedDriverVersion) || string.IsNullOrWhiteSpace(_hardware.DriverVersion))
        {
            return false;
        }

        return !string.Equals(_settings.PreparedDriverVersion, _hardware.DriverVersion, StringComparison.OrdinalIgnoreCase);
    }

    private bool HasEngineChanged()
    {
        string currentVersion = _profileResult.Profile?.Version ?? string.Empty;
        if (!string.IsNullOrWhiteSpace(_settings.PreparedEngineVersion)
            && !string.IsNullOrWhiteSpace(currentVersion)
            && !string.Equals(_settings.PreparedEngineVersion, currentVersion, StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        string currentFp = _paths.ComputeEngineFingerprint();
        if (!string.IsNullOrWhiteSpace(_settings.PreparedEngineFingerprint)
            && !string.IsNullOrWhiteSpace(currentFp)
            && !string.Equals(_settings.PreparedEngineFingerprint, currentFp, StringComparison.Ordinal))
        {
            return true;
        }

        return false;
    }

    private string GetShadersStateSummary()
    {
        if (_inPrepareFlow && _session.IsRunning)
        {
            return Loc.T("Preparing shaders");
        }

        if (_settings.PrepareInProgress)
        {
            return Loc.T("Shader preparation incomplete");
        }

        if (!_settings.PrepareCompleted)
        {
            return Loc.T("Shaders need to be prepared");
        }

        if (HasDriverChanged())
        {
            return Loc.T("Graphics driver updated");
        }

        if (HasEngineChanged())
        {
            return Loc.T("Engine updated");
        }

        return Loc.T("Ready");
    }

    private void RenderHardwareChecks(StackPanel panel, HardwareReport report, bool compact)
    {
        panel.Children.Clear();
        double rowGap = compact ? 5 : 8;
        for (int i = 0; i < report.Items.Count; i++)
        {
            var item = report.Items[i];
            if (i > 0)
            {
                panel.Children.Add(new Border
                {
                    Height = 1,
                    Background = (Brush)FindResource("BorderSubtleBrush"),
                    Margin = new Thickness(0, rowGap, 0, rowGap),
                });
            }

            var row = new Grid();
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            var dot = new Ellipse
            {
                Width = 8,
                Height = 8,
                Fill = (Brush)FindResource(item.Level switch
                {
                    CheckLevel.Block => "StatusErrBrush",
                    CheckLevel.Warn => "StatusWarnBrush",
                    _ => "StatusOkBrush",
                }),
                VerticalAlignment = VerticalAlignment.Top,
                Margin = new Thickness(0, 5, 16, 0),
            };
            Grid.SetColumn(dot, 0);

            var textStack = new StackPanel();
            textStack.Children.Add(new TextBlock
            {
                Text = Loc.T(item.Label),
                FontSize = 13,
                FontWeight = FontWeights.SemiBold,
                Foreground = (Brush)FindResource("TextPrimaryBrush"),
            });
            if (item.Level is CheckLevel.Warn or CheckLevel.Block)
            {
                textStack.Children.Add(new TextBlock
                {
                    Text = Loc.T(item.Hint),
                    FontSize = 12,
                    Foreground = (Brush)FindResource(item.Level == CheckLevel.Block ? "StatusErrBrush" : "TextSecondaryBrush"),
                    TextWrapping = TextWrapping.Wrap,
                    Margin = new Thickness(0, 2, 16, 0),
                });
            }
            Grid.SetColumn(textStack, 1);

            var val = new TextBlock
            {
                Text = Loc.T(item.Value),
                FontSize = 12,
                Foreground = (Brush)FindResource("TextSecondaryBrush"),
                VerticalAlignment = VerticalAlignment.Top,
                Margin = new Thickness(16, 1, 0, 0),
            };
            Grid.SetColumn(val, 2);

            row.Children.Add(dot);
            row.Children.Add(textStack);
            row.Children.Add(val);
            panel.Children.Add(row);
        }
    }

    // ==================== PREPARE SHADERS FLOW ====================

    private void StartPrepareFlow(bool restartFromStepZero)
    {
        RefreshAllState();
        if (!_profileResult.IsOk || _folderCheck.Status != GameFolderStatus.Valid || _hardware.Blocks)
        {
            ShowScreen(HomeView);
            return;
        }

        var profile = _profileResult.Profile!;
        if (profile.Prepare.Count == 0)
        {
            MarkPrepareCompleted(profile);
            RefreshAllState();
            ShowScreen(HomeView);
            return;
        }

        if (restartFromStepZero || _settings.PrepareStepIndex < 0 || _settings.PrepareStepIndex >= profile.Prepare.Count)
        {
            _activePrepareStep = 0;
        }
        else
        {
            _activePrepareStep = _settings.PrepareStepIndex;
        }

        _inPrepareFlow = true;
        _preparePaused = false;
        _prepareCancelled = false;

        ShowScreen(PrepareView);
        LaunchPrepareStep(_activePrepareStep);
    }

    private void LaunchPrepareStep(int stepIndex)
    {
        var profile = _profileResult.Profile;
        if (profile is null || stepIndex >= profile.Prepare.Count)
        {
            return;
        }

        _activePrepareStep = stepIndex;
        _preparePaused = false;
        _prepareCancelled = false;

        _settings.PrepareInProgress = true;
        _settings.PrepareCompleted = false;
        _settings.PrepareStepIndex = stepIndex;
        _settings.Save(_paths.SettingsPath);

        string stepSuffix = profile.Prepare.Count > 1
            ? $" ({string.Format(CultureInfo.InvariantCulture, Loc.T("Step {0} of {1}"), stepIndex + 1, profile.Prepare.Count)})"
            : string.Empty;

        PrepareStageText.Text = Loc.T("Starting engine...") + stepSuffix;
        PrepareCountText.Text = _settings.PrepareLastTotal > 0 && _settings.PrepareLastDone > 0
            ? $"{_settings.PrepareLastDone:N0} / {_settings.PrepareLastTotal:N0}"
            : string.Empty;
        PrepareProgressBar.IsIndeterminate = true;
        PrepareProgressBar.Value = 0;
        PrepareDetailText.Text = string.Empty;
        PrepareEtaText.Text = _settings.PrepareLastTotal > 0 && _settings.PrepareLastDone > 0
            ? FormatRemaining(_settings.PrepareLastDone, _settings.PrepareLastTotal)
            : string.Empty;
        SetPrepareNotice(null, CheckLevel.Warn, showKillButton: false);
        UpdatePrepareButtons(running: true);

        var args = profile.ExpandArguments(profile.Prepare[stepIndex], _paths, _settings.GameFolder);
        var env = profile.BuildEnvironment(_paths, _settings.GameFolder, _hardware.Under24GbRam, _settings.UseHddMode(_hardware.GameOnHdd), _hardware.RamGb is > 0 and < 12);
        var startErr = _session.Start(_paths.EngineExePath, _paths.EngineDir, args, env, _paths.LogsDir, isPrepare: true);
        if (startErr is not null)
        {
            _hangTimer.Stop();
            PrepareProgressBar.IsIndeterminate = false;
            SetPrepareNotice($"{Loc.T(startErr.Title)}: {Loc.T(startErr.Detail)}", CheckLevel.Block, showKillButton: false);
            UpdatePrepareButtons(running: false);
            return;
        }

        _hangTimer.Start();
        UpdateSettingsView();
        RefreshUpdateBannerBusyState();
    }

    private void OnPrepareProgressReceived(PrepareProgress progress)
    {
        Dispatcher.BeginInvoke(() =>
        {
            if (!_inPrepareFlow)
            {
                return;
            }

            var profile = _profileResult.Profile;
            string stageTitle = FormatStageName(progress.Stage);
            if (PrepareSteps.NumberOf(progress.Stage) is int step)
            {
                // The bar begins again at each of them: without the number it looks like the same work twice.
                stageTitle = $"{string.Format(CultureInfo.InvariantCulture, Loc.T("Step {0} of {1}"), step, PrepareSteps.Count)} · {stageTitle}";
            }

            if (profile is { Prepare.Count: > 1 })
            {
                stageTitle += $" ({string.Format(CultureInfo.InvariantCulture, Loc.T("Step {0} of {1}"), _activePrepareStep + 1, profile.Prepare.Count)})";
            }

            PrepareStageText.Text = stageTitle;
            PrepareCountText.Text = $"{progress.Done:N0} / {progress.Total:N0}";
            PrepareProgressBar.IsIndeterminate = false;
            PrepareProgressBar.Value = progress.Percent;

            var detailParts = new List<string> { $"{progress.Percent:0}%" };
            if (progress.Built is int b)
            {
                detailParts.Add(string.Format(CultureInfo.InvariantCulture, Loc.T("{0} built"), b.ToString("N0", CultureInfo.CurrentCulture)));
            }

            if (progress.Cached is int c)
            {
                detailParts.Add(string.Format(CultureInfo.InvariantCulture, Loc.T("{0} cached"), c.ToString("N0", CultureInfo.CurrentCulture)));
            }

            PrepareDetailText.Text = string.Join(" · ", detailParts);
            PrepareEtaText.Text = FormatRemaining(progress.Done, progress.Total);

            _settings.PrepareLastDone = progress.Done;
            _settings.PrepareLastTotal = progress.Total;
            _settings.PrepareStageName = progress.Stage;

            if (PrepareKillHangButton.Visibility == Visibility.Visible)
            {
                SetPrepareNotice(null, CheckLevel.Warn, showKillButton: false);
            }
        });
    }

    private void HangTimer_Tick(object? sender, EventArgs e)
    {
        if (!_inPrepareFlow || !_session.IsRunning)
        {
            _hangTimer.Stop();
            return;
        }

        double silentSeconds = (DateTime.UtcNow - _session.LastOutputUtc).TotalSeconds;
        if (silentSeconds >= _hangThresholdSeconds)
        {
            SetPrepareNotice(
                Loc.T("The engine has not reported progress for a while. You can keep waiting or end the process."),
                CheckLevel.Warn,
                showKillButton: true);
        }
    }

    private void SetPrepareNotice(string? text, CheckLevel level, bool showKillButton)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            PrepareNoticePanel.Visibility = Visibility.Collapsed;
            PrepareKillHangButton.Visibility = Visibility.Collapsed;
            return;
        }

        PrepareNoticeText.Text = text;
        PrepareNoticeText.Foreground = (Brush)FindResource(level == CheckLevel.Block ? "StatusErrBrush" : "StatusWarnBrush");
        PrepareKillHangButton.Visibility = showKillButton ? Visibility.Visible : Visibility.Collapsed;
        PrepareNoticePanel.Visibility = Visibility.Visible;
    }

    private void UpdatePrepareButtons(bool running)
    {
        PreparePauseButton.Visibility = running ? Visibility.Visible : Visibility.Collapsed;
        PrepareResumeButton.Visibility = running ? Visibility.Collapsed : Visibility.Visible;
        PrepareCancelButton.IsEnabled = true;
        RefreshUpdateBannerBusyState();
    }

    private void MarkPrepareCompleted(EngineProfile profile)
    {
        PackagePaths.CleanupObsoleteClean3Shaders(_paths.ShadersDir);
        _settings.PrepareCompleted = true;
        _settings.PrepareInProgress = false;
        _settings.PrepareStepIndex = 0;
        _settings.PreparedEngineVersion = profile.Version;
        _settings.PreparedEngineFingerprint = _paths.ComputeEngineFingerprint();
        _settings.PreparedDriverVersion = _hardware.DriverVersion;
        _settings.Save(_paths.SettingsPath);
    }

    // ==================== PLAY FLOW ====================

    private void StartPlayFlow()
    {
        if (_isLaunching || _session.IsRunning || (DateTime.UtcNow - _lastPlayClickUtc).TotalMilliseconds < 600)
        {
            return;
        }

        _lastPlayClickUtc = DateTime.UtcNow;
        _isLaunching = true;
        HomePlayButton.IsEnabled = false;

        try
        {
            RefreshAllState();
            if (!_profileResult.IsOk || _folderCheck.Status != GameFolderStatus.Valid || _hardware.Blocks)
            {
                return;
            }

            if (_session.IsExternalGameRunning())
            {
                ShowHomeAlert(
                    Loc.T("The game is already running."),
                    Loc.T("Close the running game before starting another session."),
                    CheckLevel.Warn,
                    AlertActionKind.None,
                    null);
                return;
            }

            SavesBackupService.BackupBeforeFirstStart(_paths, _settings, _settings.GameFolder);

            var profile = _profileResult.Profile!;
            var args = profile.ExpandArguments(profile.Play, _paths, _settings.GameFolder);
            var env = profile.BuildEnvironment(_paths, _settings.GameFolder, _hardware.Under24GbRam, _settings.UseHddMode(_hardware.GameOnHdd), _hardware.RamGb is > 0 and < 12);
            SsdCopyService.Apply(env, _paths, LauncherSettings.NormalizeSsdCopy(_settings.SsdCopyGb), SsdCopyOffered());
            if (_settings.SsdCopyGb == 0)
            {
                // Turned off while the game still held it.
                SsdCopyService.Delete(_paths);
            }
            var live = LiveSettingsService.Read(_paths.LiveFilePath) with { Upscaler = _settings.TitleUpscaler ? 0 : 1 };
            if (LiveSettingsService.NeedsRenderRoom(live.RenderScale))
            {
                env["VICTORY_RENDER_ROOM"] = "1";
            }
            else
            {
                env.Remove("VICTORY_RENDER_ROOM");
            }
            // What the settings page shows is what the game gets. Without these lines the engine
            // takes its own default, the title's upscaler, which draws a red glow over the picture.
            try
            {
                LiveSettingsService.WriteUpdates(_paths.LiveFilePath, new Dictionary<string, int>
                {
                    [LiveSettingsService.KeyUpscaler] = live.Upscaler,
                    [LiveSettingsService.KeyRenderScale] = live.RenderScale,
                });
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                env["OLDWOLF_UPSCALER"] = live.Upscaler.ToString(System.Globalization.CultureInfo.InvariantCulture);
                env["OLDWOLF_RENDER_SCALE"] = live.RenderScale.ToString(System.Globalization.CultureInfo.InvariantCulture);
            }
            env["OLDWOLF_LIVE_FILE"] = _paths.LiveFilePath;
            env["OLDWOLF_HUD"] = NormalizeHudMode(_settings.HudMode);
            if (_settings.TrainerEnabled)
            {
                env["OLDWOLF_TRAINER"] = "1";
                env["OLDWOLF_TRAINER_MENU"] = _settings.OldTrainer ? "shvi" : "";
                PrepareKerosene();
            }
            else
            {
                env.Remove("OLDWOLF_TRAINER");
            }

            HomeStatusText.Text = Loc.T("Starting game...");
            var startErr = _session.Start(_paths.EngineExePath, _paths.EngineDir, args, env, _paths.LogsDir, isPrepare: false);
            if (startErr is not null)
            {
                ShowHomeAlert(
                    Loc.T(startErr.Title),
                    Loc.T(startErr.Detail),
                    CheckLevel.Block,
                    startErr.IsAntivirusOrMissing ? AlertActionKind.OpenEngineFolder : AlertActionKind.Recheck,
                    startErr.IsAntivirusOrMissing ? Loc.T("Open engine folder") : Loc.T("Check again"));
                return;
            }

            _inPrepareFlow = false;
            UpdateHomeView();
            UpdateSettingsView();
            UpdateAmbientAnimation();
        }
        finally
        {
            _isLaunching = false;
            if (!_session.IsRunning)
            {
                HomePlayButton.IsEnabled = _homeActionMode != HomeActionMode.Disabled;
            }
        }
    }

    private void OnSessionEnded(int exitCode, bool stoppedByUser, ExitReport report)
    {
        Dispatcher.BeginInvoke(() =>
        {
            _hangTimer.Stop();
            UpdateAmbientAnimation();

            _lastCrashReport = report;
            if (_inPrepareFlow)
            {
                HandlePrepareStepEnded(exitCode, stoppedByUser, report);
                return;
            }

            RefreshAllState();
            if (report.IsNormalExit)
            {
                if (_activeScreen == SettingsView)
                {
                    _screenBeforeSettings = HomeView;
                }
                else
                {
                    ShowScreen(HomeView);
                }

                return;
            }

            CrashTitleText.Text = Loc.T("The game closed unexpectedly");
            CrashCauseText.Text = Loc.T(report.Headline);
            CrashDetailText.Text = Loc.T(report.Detail);
            CrashReportDivider.Visibility = Visibility.Collapsed;
            CrashReportResultText.Visibility = Visibility.Collapsed;
            CrashMakeReportButton.IsEnabled = true;
            ShowScreen(CrashView);
        });
    }

    private void HandlePrepareStepEnded(int exitCode, bool stoppedByUser, ExitReport report)
    {
        if (_prepareCancelled)
        {
            _inPrepareFlow = false;
            _settings.PrepareInProgress = true;
            _settings.PrepareStepIndex = _activePrepareStep;
            _settings.Save(_paths.SettingsPath);
            RefreshAllState();
            if (_activeScreen == SettingsView)
            {
                _screenBeforeSettings = HomeView;
            }
            else
            {
                ShowScreen(HomeView);
            }

            return;
        }

        if (_preparePaused || stoppedByUser)
        {
            PrepareProgressBar.IsIndeterminate = false;
            PrepareEtaText.Text = string.Empty;
            _settings.PrepareInProgress = true;
            _settings.PrepareStepIndex = _activePrepareStep;
            _settings.Save(_paths.SettingsPath);
            SetPrepareNotice(
                Loc.T("Paused. Progress is saved on disk and will continue from where it stopped."),
                CheckLevel.Warn,
                showKillButton: false);
            UpdatePrepareButtons(running: false);
            UpdateSettingsView();
            return;
        }

        if (exitCode == 0 && _profileResult.Profile is { } profile)
        {
            int nextStep = _activePrepareStep + 1;
            if (nextStep < profile.Prepare.Count)
            {
                _settings.PrepareLastDone = 0;
                _settings.PrepareLastTotal = 0;
                LaunchPrepareStep(nextStep);
                return;
            }

            _inPrepareFlow = false;
            MarkPrepareCompleted(profile);
            RefreshAllState();
            if (_activeScreen == SettingsView)
            {
                _screenBeforeSettings = HomeView;
            }
            else
            {
                ShowScreen(HomeView);
            }

            return;
        }

        PrepareProgressBar.IsIndeterminate = false;
        PrepareEtaText.Text = string.Empty;
        _settings.PrepareInProgress = true;
        _settings.PrepareStepIndex = _activePrepareStep;
        _settings.Save(_paths.SettingsPath);
        SetPrepareNotice(
            // The summary knows why (disk full, wrong game version, memory): without it the player cannot fix it.
            Loc.T("Preparation stopped with an error. Progress so far is kept; press Resume to continue.")
                + $"\n{Loc.T(report.Headline)} {Loc.T(report.Detail)}",
            CheckLevel.Block,
            showKillButton: false);
        UpdatePrepareButtons(running: false);
        UpdateSettingsView();
    }

    // ==================== UI ACTIONS ====================

    private void BrowseGameFolder_Click(object sender, RoutedEventArgs e)
    {
        if (_session.IsRunning || _inPrepareFlow)
        {
            return;
        }

        var dialog = new OpenFolderDialog
        {
            Title = Loc.T("Game folder"),
            Multiselect = false,
        };
        if (!string.IsNullOrWhiteSpace(_settings.GameFolder) && Directory.Exists(_settings.GameFolder))
        {
            dialog.InitialDirectory = _settings.GameFolder;
        }

        if (dialog.ShowDialog(this) != true || string.IsNullOrWhiteSpace(dialog.FolderName))
        {
            return;
        }

        var check = GameFolderValidator.Validate(dialog.FolderName);
        if (check.Status == GameFolderStatus.Valid)
        {
            _settings.GameFolder = check.Path;
            _settings.Save(_paths.SettingsPath);
            RefreshAllState();
        }
        else
        {
            _folderCheck = check;
            SetupFolderPathText.Text = check.Path;
            SetupFolderStatusText.Text = Loc.T(check.Message);
            SetupFolderStatusText.Foreground = (Brush)FindResource("StatusErrBrush");
            SetupContinueButton.IsEnabled = false;
            if (HomeView.Visibility == Visibility.Visible)
            {
                ShowHomeAlert(Loc.T("Game folder"), Loc.T(check.Message), CheckLevel.Block, AlertActionKind.PickFolder, Loc.T("Pick folder"));
            }
        }
    }

    private void RecheckSystem_Click(object sender, RoutedEventArgs e) => RefreshAllState();

    private void SetupContinue_Click(object sender, RoutedEventArgs e) => StartPrepareFlow(restartFromStepZero: false);

    private void HomeMainAction_Click(object sender, RoutedEventArgs e)
    {
        switch (_homeActionMode)
        {
            case HomeActionMode.Play:
                StartPlayFlow();
                break;
            case HomeActionMode.Prepare:
            case HomeActionMode.UpdateShaders:
                StartPrepareFlow(restartFromStepZero: true);
                break;
            case HomeActionMode.ResumePrepare:
                StartPrepareFlow(restartFromStepZero: false);
                break;
        }
    }

    private void HomeEndGame_Click(object sender, RoutedEventArgs e) => _session.StopOwnedProcess();

    private void HomeAlertAction_Click(object sender, RoutedEventArgs e)
    {
        switch (_alertActionKind)
        {
            case AlertActionKind.PickFolder:
                BrowseGameFolder_Click(sender, e);
                break;
            case AlertActionKind.OpenEngineFolder:
                Directory.CreateDirectory(_paths.EngineDir);
                OpenInShell(_paths.EngineDir);
                break;
            case AlertActionKind.Recheck:
                RefreshAllState();
                break;
            case AlertActionKind.PrepareAgain:
                StartPrepareFlow(restartFromStepZero: true);
                break;
        }
    }

    private void PreparePause_Click(object sender, RoutedEventArgs e)
    {
        _preparePaused = true;
        _session.StopOwnedProcess();
    }

    private void PrepareResume_Click(object sender, RoutedEventArgs e) => LaunchPrepareStep(_activePrepareStep);

    private void PrepareCancel_Click(object sender, RoutedEventArgs e)
    {
        _prepareCancelled = true;
        if (_session.IsRunning)
        {
            _session.StopOwnedProcess();
        }
        else
        {
            _inPrepareFlow = false;
            RefreshAllState();
            ShowScreen(HomeView);
        }
    }

    private void PrepareEndHung_Click(object sender, RoutedEventArgs e)
    {
        _preparePaused = true;
        _session.StopOwnedProcess();
    }

    private void TopNav_Click(object sender, RoutedEventArgs e)
    {
        if (_activeScreen == SettingsView)
        {
            if (!_inPrepareFlow)
            {
                RefreshAllState();
            }

            ShowScreen(_screenBeforeSettings);
        }
        else
        {
            _screenBeforeSettings = _activeScreen;
            SettingsTabGame.IsChecked = true;
            UpdateSettingsView();
            ShowScreen(SettingsView);
        }
    }

    private void LanguageCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_initializing || SettingsLanguageCombo.SelectedItem is not ComboBoxItem { Tag: string code })
        {
            return;
        }

        Loc.Set(code);
        _settings.Language = code;
        _settings.Save(_paths.SettingsPath);
        if (_availableUpdate is { } update && HomeUpdateBanner.Visibility == Visibility.Visible && UpdateAvailableButtons.Visibility == Visibility.Visible)
        {
            ShowUpdateAvailableBanner(update);
        }

        if (_inPrepareFlow)
        {
            UpdateFooterSummary();
            UpdateSettingsView();
            TopNavLabel.Text = Loc.T(_activeScreen == SettingsView ? "Back" : "Settings");
        }
        else
        {
            RefreshAllState();
            TopNavLabel.Text = Loc.T(_activeScreen == SettingsView ? "Back" : "Settings");
        }
    }

    private void SettingsTab_Changed(object sender, RoutedEventArgs e)
    {
        if (SettingsGamePanel is null || SettingsControlsPanel is null || SettingsLauncherPanel is null)
        {
            return;
        }

        CancelControlCapture(rerender: false);
        bool showGame = SettingsTabGame.IsChecked == true;
        bool showControls = SettingsTabControls.IsChecked == true;
        SettingsGamePanel.Visibility = showGame ? Visibility.Visible : Visibility.Collapsed;
        SettingsControlsPanel.Visibility = showControls ? Visibility.Visible : Visibility.Collapsed;
        SettingsLauncherPanel.Visibility = (!showGame && !showControls) ? Visibility.Visible : Visibility.Collapsed;
        if (showControls)
        {
            LoadControlsIntoUi();
        }
    }

    private void GameUpscalerCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_initializing || _loadingGameSettings || GameUpscalerCombo.SelectedItem is not ComboBoxItem { Tag: int val })
        {
            return;
        }

        _settings.TitleUpscaler = val == 0;
        _settings.Save(_paths.SettingsPath);
        LiveSettingsService.WriteSingle(_paths.LiveFilePath, LiveSettingsService.KeyUpscaler, val);
    }

    private void GameRenderScaleCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_initializing || _loadingGameSettings || GameRenderScaleCombo.SelectedItem is not ComboBoxItem { Tag: int val })
        {
            return;
        }

        LiveSettingsService.WriteSingle(_paths.LiveFilePath, LiveSettingsService.KeyRenderScale, val);
    }

    private void GameQualityCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_initializing || _loadingGameSettings || GameQualityCombo.SelectedItem is not ComboBoxItem { Tag: QualityPreset preset })
        {
            return;
        }

        if (preset == QualityPreset.Custom)
        {
            return;
        }

        LiveSettingsService.WriteQualityPreset(_paths.LiveFilePath, preset);
        // Remove Custom item if it was shown.
        if (GameQualityCombo.Items.Count > 3)
        {
            LoadGameSettingsIntoUi();
        }
    }

    private void GameFrameGenCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_initializing || _loadingGameSettings || GameFrameGenCombo.SelectedItem is not ComboBoxItem { Tag: int val })
        {
            return;
        }

        LiveSettingsService.WriteSingle(_paths.LiveFilePath, LiveSettingsService.KeyFrameGen, val);
    }

    private void GameFrameGeneratorCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_initializing || _loadingGameSettings || GameFrameGeneratorCombo.SelectedItem is not ComboBoxItem { Tag: int val })
        {
            return;
        }

        LiveSettingsService.WriteSingle(_paths.LiveFilePath, LiveSettingsService.KeyFrameGenerator, val);
    }

    private void GameHudCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_initializing || _loadingGameSettings || GameHudCombo.SelectedItem is not ComboBoxItem { Tag: string mode })
        {
            return;
        }

        _settings.HudMode = NormalizeHudMode(mode);
        _settings.Save(_paths.SettingsPath);
    }

    private void GameTrainerCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_initializing || _loadingGameSettings || GameTrainerCombo.SelectedItem is not ComboBoxItem { Tag: string trainer })
        {
            return;
        }

        _settings.TrainerEnabled = trainer != "off";
        _settings.OldTrainer = trainer == "old";
        _settings.Save(_paths.SettingsPath);
    }

    /// Kerosene's first settings: F4 as in our texts, F3 left to our own display, and no look for
    /// updates. Only where it has none, so that the player's own stay through an update of ours.
    private void PrepareKerosene()
    {
        try
        {
            string dir = Path.Combine(_paths.EngineDir, "trainer", "kerosene", "Kerosene");
            string file = Path.Combine(dir, "settings.ini");
            if (Directory.Exists(dir) && !File.Exists(file))
            {
                File.WriteAllText(file, "menu_key=F4\nghost_key=none\nupdate_check=0\n");
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // It starts with its own keys then.
        }
    }

    private void GameHddCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_initializing || _loadingGameSettings || GameHddCombo.SelectedItem is not ComboBoxItem { Tag: string mode })
        {
            return;
        }

        _settings.HddMode = LauncherSettings.NormalizeHddMode(mode);
        _settings.Save(_paths.SettingsPath);
        _loadingGameSettings = true;
        try
        {
            LoadSsdCopyIntoUi();
        }
        finally
        {
            _loadingGameSettings = false;
        }
    }

    private bool SsdCopyOffered() =>
        SsdCopyService.IsOffered(_settings.UseHddMode(_hardware?.GameOnHdd), HardwareCheck.IsHardDrive(_paths.DataDir));

    private void LoadSsdCopyIntoUi()
    {
        // A copy that is there stays in sight, so that it can be turned off.
        int picked = LauncherSettings.NormalizeSsdCopy(_settings.SsdCopyGb);
        GameSsdCopyRow.Visibility = picked != 0 || SsdCopyOffered() ? Visibility.Visible : Visibility.Collapsed;
        var sizes = SsdCopyService.SizesThatFit(_paths).Append(picked).Distinct().Order();
        PopulateCombo(GameSsdCopyCombo, [.. sizes.Select(gb => (gb, gb == 0 ? Loc.T("Off") : $"{gb} GB"))], picked);
    }

    private void GameSsdCopyCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_initializing || _loadingGameSettings || GameSsdCopyCombo.SelectedItem is not ComboBoxItem { Tag: int gb })
        {
            return;
        }

        _settings.SsdCopyGb = LauncherSettings.NormalizeSsdCopy(gb);
        _settings.Save(_paths.SettingsPath);
        if (_settings.SsdCopyGb == 0)
        {
            SsdCopyService.Delete(_paths);
        }
    }

    private void GameSettingsDefault_Click(object sender, RoutedEventArgs e)
    {
        LiveSettingsService.WriteAllDefaults(_paths.LiveFilePath);
        _settings.HudMode = "off";
        _settings.TrainerEnabled = false;
        _settings.OldTrainer = false;
        _settings.HddMode = "auto";
        _settings.SsdCopyGb = 0;
        SsdCopyService.Delete(_paths);
        _settings.TitleUpscaler = false;
        _settings.Save(_paths.SettingsPath);
        LoadGameSettingsIntoUi();
    }

    private void PrepareAgain_Click(object sender, RoutedEventArgs e) => StartPrepareFlow(restartFromStepZero: true);

    private void OpenLogs_Click(object sender, RoutedEventArgs e)
    {
        Directory.CreateDirectory(_paths.LogsDir);
        OpenInShell(_paths.LogsDir);
    }

    private void OpenSaves_Click(object sender, RoutedEventArgs e)
    {
        Directory.CreateDirectory(_paths.SavesDir);
        OpenInShell(_paths.SavesDir);
    }

    private void CrashBackHome_Click(object sender, RoutedEventArgs e)
    {
        RefreshAllState();
        ShowScreen(HomeView);
    }

    private void MakeReport_Click(object sender, RoutedEventArgs e)
    {
        CrashMakeReportButton.IsEnabled = false;
        CrashReportDivider.Visibility = Visibility.Visible;
        CrashMakeReportButton.IsEnabled = !MakeReport(CrashReportResultText);
    }

    /// <summary>For what is no crash: a wrong picture, a start that hangs.</summary>
    private void SettingsMakeReport_Click(object sender, RoutedEventArgs e) => MakeReport(SettingsReportResultText);

    private bool MakeReport(TextBlock said)
    {
        string engineVer = _profileResult.Profile?.Version ?? string.Empty;
        var result = ReportZipService.CreateReport(_paths, _hardware, _launcherVersion, engineVer, _lastCrashReport);
        bool ok = result.Ok && result.ZipPath is not null;
        said.Visibility = Visibility.Visible;
        said.Foreground = (Brush)FindResource(ok ? "StatusOkBrush" : "StatusErrBrush");
        said.Text = ok
            ? string.Format(CultureInfo.InvariantCulture, Loc.T("Report saved to desktop: {0}"), Path.GetFileName(result.ZipPath))
            : result.Error ?? Loc.T("Could not create report.");
        return ok;
    }

    private void Minimize_Click(object sender, RoutedEventArgs e) => WindowState = WindowState.Minimized;

    private void Maximize_Click(object sender, RoutedEventArgs e) =>
        WindowState = WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;

    private void Close_Click(object sender, RoutedEventArgs e) => Close();
    private void OpenDiscord_Click(object sender, RoutedEventArgs e) => OpenInShell(DiscordUrl);
    private void OpenGitHub_Click(object sender, RoutedEventArgs e) => OpenInShell(GitHubUrl);

    // ==================== HELPERS & PREVIEW ====================

    private void ShowScreen(UIElement screen)
    {
        CancelControlCapture(rerender: false);
        _activeScreen = screen;
        FirstStartView.Visibility = ReferenceEquals(screen, FirstStartView) ? Visibility.Visible : Visibility.Collapsed;
        PrepareView.Visibility = ReferenceEquals(screen, PrepareView) ? Visibility.Visible : Visibility.Collapsed;
        HomeView.Visibility = ReferenceEquals(screen, HomeView) ? Visibility.Visible : Visibility.Collapsed;
        SettingsView.Visibility = ReferenceEquals(screen, SettingsView) ? Visibility.Visible : Visibility.Collapsed;
        CrashView.Visibility = ReferenceEquals(screen, CrashView) ? Visibility.Visible : Visibility.Collapsed;

        bool isSettings = ReferenceEquals(screen, SettingsView);
        // Settings is reachable from EVERY screen (First start, Prepare, Home, Crash).
        TopNavButton.Visibility = Visibility.Visible;
        TopNavIcon.Text = isSettings ? "\uE72B" : "\uE713";
        TopNavLabel.Text = Loc.T(isSettings ? "Back" : "Settings");
    }

    private static string FormatStageName(string stage) => stage.ToLowerInvariant() switch
    {
        "graphics" => Loc.T("Graphics pipelines"),
        "compute" => Loc.T("Compute pipelines"),
        "translate" or "used" => Loc.T("Shader translation"),
        "rest" => Loc.T("Extra shaders"),
        "" => Loc.T("Preparing"),
        _ => char.ToUpperInvariant(stage[0]) + stage[1..],
    };

    private static string FormatRemaining(int done, int total)
    {
        int remaining = Math.Max(0, total - done);
        return string.Format(
            CultureInfo.InvariantCulture,
            Loc.T("{0} remaining"),
            remaining.ToString("N0", CultureInfo.CurrentCulture));
    }

    private void ApplyPreview(string mode)
    {
        var sampleHw = new HardwareReport(
            [
                new HardwareItem("Graphics card", "Radeon RX 580 (8 GB)", CheckLevel.Ok, "Tested card."),
                new HardwareItem("Vulkan 1.3", "Vulkan 1.3.280", CheckLevel.Ok, "Supported."),
                new HardwareItem("Memory", "32 GB RAM", CheckLevel.Ok, "Recommended."),
                new HardwareItem("Game drive", "SSD", CheckLevel.Ok, "SSD detected."),
                new HardwareItem("Free space", "26 GB free", CheckLevel.Ok, "Enough space for shaders and logs."),
            ],
            "Radeon RX 580", 8, "31.0.21921.1000", true, 32, false, false, 26);

        FooterVersionText.Text = string.Join(" · ",
            $"Gold Wolf {_launcherVersion}",
            string.Format(CultureInfo.InvariantCulture, Loc.T("Engine {0}"), "0.1.0"),
            sampleHw.CompactSummary());

        switch (mode.ToLowerInvariant())
        {
            case "first-start":
                ShowScreen(FirstStartView);
                SetupFolderPathText.Text = @"D:\Games\GTA6";
                SetupFolderStatusText.Text = Loc.T("Game folder verified.");
                SetupFolderStatusText.Foreground = (Brush)FindResource("StatusOkBrush");
                RenderHardwareChecks(SetupChecksPanel, sampleHw, compact: true);
                SetupContinueButton.IsEnabled = true;
                break;

            case "prepare":
                ShowScreen(PrepareView);
                PrepareStageText.Text = $"{string.Format(CultureInfo.InvariantCulture, Loc.T("Step {0} of {1}"), 4, PrepareSteps.Count)} · {Loc.T("Graphics pipelines")}";
                PrepareCountText.Text = "15,872 / 19,739";
                PrepareProgressBar.IsIndeterminate = false;
                PrepareProgressBar.Value = 80.4;
                PrepareDetailText.Text = string.Join(" · ",
                    "80%",
                    string.Format(CultureInfo.InvariantCulture, Loc.T("{0} built"), "8,267"),
                    string.Format(CultureInfo.InvariantCulture, Loc.T("{0} cached"), "7,605"));
                PrepareEtaText.Text = FormatRemaining(15872, 19739);
                UpdatePrepareButtons(running: true);
                break;

            case "settings":
            case "settings-game":
                ShowScreen(SettingsView);
                SettingsTabGame.IsChecked = true;
                SettingsGameFolderText.Text = @"D:\Games\GTA6";
                SettingsShadersStatusText.Text = Loc.T("Ready");
                RenderHardwareChecks(SettingsChecksPanel, sampleHw, compact: false);
                LoadGameSettingsIntoUi();
                break;

            case "settings-controls":
                ShowScreen(SettingsView);
                SettingsTabControls.IsChecked = true;
                SettingsGameFolderText.Text = @"D:\Games\GTA6";
                SettingsShadersStatusText.Text = Loc.T("Ready");
                RenderHardwareChecks(SettingsChecksPanel, sampleHw, compact: false);
                LoadGameSettingsIntoUi();
                LoadControlsIntoUi();
                break;

            case "settings-launcher":
                ShowScreen(SettingsView);
                SettingsTabLauncher.IsChecked = true;
                SettingsGameFolderText.Text = @"D:\Games\GTA6";
                SettingsShadersStatusText.Text = Loc.T("Ready");
                RenderHardwareChecks(SettingsChecksPanel, sampleHw, compact: false);
                LoadGameSettingsIntoUi();
                break;

            case "crash":
                ShowScreen(CrashView);
                CrashTitleText.Text = Loc.T("The game closed unexpectedly");
                CrashCauseText.Text = Loc.T("The graphics driver reset or crashed.");
                CrashDetailText.Text = Loc.T("Update your graphics driver, remove any GPU overclock, and reboot if resets repeat.");
                break;

            case "update-banner":
                ShowScreen(HomeView);
                SetHomeState(CheckLevel.Ok, Loc.T("Ready to play · Shaders ready"), HomeActionMode.Play, "Play", "\uE768");
                ShowUpdateAvailableBanner(new UpdateInfo(new Version(0, 2, 0, 0), "v0.2.0", GitHubUrl, "", 71_777_100, new string('a', 64)));
                break;

            case "update-downloading":
                ShowScreen(HomeView);
                SetHomeState(CheckLevel.Ok, Loc.T("Ready to play · Shaders ready"), HomeActionMode.Play, "Play", "\uE768");
                UpdateBannerBar.Background = (Brush)FindResource("GoldMidBrush");
                UpdateBannerBorder.BorderBrush = new SolidColorBrush(Color.FromRgb(0x4A, 0x3B, 0x1C));
                UpdateBannerTitleText.Text = string.Format(CultureInfo.InvariantCulture, Loc.T("Downloading Gold Wolf {0}..."), "0.2.0");
                UpdateBannerDetailText.Text = string.Empty;
                UpdateAvailableButtons.Visibility = Visibility.Collapsed;
                UpdateErrorButtons.Visibility = Visibility.Collapsed;
                UpdateDoneDismissButton.Visibility = Visibility.Collapsed;
                UpdateDownloadProgressBar.IsIndeterminate = false;
                UpdateDownloadProgressBar.Value = 52;
                UpdateDownloadMetricsText.Text = string.Format(CultureInfo.InvariantCulture, Loc.T("{0}% · {1} / {2}"), 52, "35.6 MB", "68.5 MB");
                UpdateProgressPanel.Visibility = Visibility.Visible;
                HomeUpdateBanner.Visibility = Visibility.Visible;
                break;

            case "update-updated":
                ShowScreen(HomeView);
                SetHomeState(CheckLevel.Ok, Loc.T("Ready to play · Shaders ready"), HomeActionMode.Play, "Play", "\uE768");
                ShowUpdatedConfirmationBanner("0.2.0");
                break;

            case "update-error":
                ShowScreen(HomeView);
                SetHomeState(CheckLevel.Ok, Loc.T("Ready to play · Shaders ready"), HomeActionMode.Play, "Play", "\uE768");
                _availableUpdate = new UpdateInfo(new Version(0, 2, 0, 0), "v0.2.0", GitHubUrl, "", 71_777_100, new string('a', 64));
                ShowUpdateErrorBanner(
                    Loc.T("The downloaded file does not match the release checksum. Nothing was changed."),
                    GitHubUrl,
                    canRetry: true);
                break;

            default:
                ShowScreen(HomeView);
                SetHomeState(CheckLevel.Ok, Loc.T("Ready to play · Shaders ready"), HomeActionMode.Play, "Play", "\uE768");
                break;
        }
    }

    private void SaveScreenshot(string path)
    {
        string? dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }

        var dpi = VisualTreeHelper.GetDpi(this);
        var root = RootBorder;
        int pixelW = Math.Max(1, (int)Math.Ceiling(root.ActualWidth * dpi.DpiScaleX));
        int pixelH = Math.Max(1, (int)Math.Ceiling(root.ActualHeight * dpi.DpiScaleY));
        var rtb = new RenderTargetBitmap(pixelW, pixelH, dpi.PixelsPerInchX, dpi.PixelsPerInchY, PixelFormats.Pbgra32);
        rtb.Render(root);

        var encoder = new PngBitmapEncoder();
        encoder.Frames.Add(BitmapFrame.Create(rtb));
        using var fs = File.Create(path);
        encoder.Save(fs);
    }

    private static void OpenInShell(string pathOrUrl)
    {
        try
        {
            Process.Start(new ProcessStartInfo(pathOrUrl) { UseShellExecute = true });
        }
        catch
        {
        }
    }
}
