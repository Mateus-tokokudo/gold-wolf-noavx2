using System.Globalization;
using System.Windows;
using GoldWolf.Models;
using GoldWolf.Services;

namespace GoldWolf;

public partial class App : Application
{
    private SingleInstanceService? _singleInstance;

    protected override void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);

        bool applyUpdate = false;
        int oldPid = 0;
        string? installDir = null;
        string? stagedDir = null;
        string? targetVersion = null;
        string? oldVersion = null;

        string? preview = null;
        string? screenshotPath = null;
        string? langOverride = null;
        string? rootOverride = null;
        string? sizeOverride = null;
        bool startMaximized = false;
        bool allowMulti = Environment.GetEnvironmentVariable("GOLDWOLF_ALLOW_MULTI") == "1";

        for (int i = 0; i < e.Args.Length; i++)
        {
            string arg = e.Args[i];
            if (string.Equals(arg, "--apply-update", StringComparison.OrdinalIgnoreCase))
            {
                applyUpdate = true;
            }
            else if (string.Equals(arg, "--pid", StringComparison.OrdinalIgnoreCase) && i + 1 < e.Args.Length)
            {
                int.TryParse(e.Args[++i], out oldPid);
            }
            else if (string.Equals(arg, "--install-dir", StringComparison.OrdinalIgnoreCase) && i + 1 < e.Args.Length)
            {
                installDir = e.Args[++i];
            }
            else if (string.Equals(arg, "--staged-dir", StringComparison.OrdinalIgnoreCase) && i + 1 < e.Args.Length)
            {
                stagedDir = e.Args[++i];
            }
            else if (string.Equals(arg, "--target-version", StringComparison.OrdinalIgnoreCase) && i + 1 < e.Args.Length)
            {
                targetVersion = e.Args[++i];
            }
            else if (string.Equals(arg, "--old-version", StringComparison.OrdinalIgnoreCase) && i + 1 < e.Args.Length)
            {
                oldVersion = e.Args[++i];
            }
            else if (string.Equals(arg, "--preview", StringComparison.OrdinalIgnoreCase) && i + 1 < e.Args.Length)
            {
                preview = e.Args[++i];
            }
            else if (string.Equals(arg, "--screenshot", StringComparison.OrdinalIgnoreCase) && i + 1 < e.Args.Length)
            {
                screenshotPath = e.Args[++i];
            }
            else if (string.Equals(arg, "--lang", StringComparison.OrdinalIgnoreCase) && i + 1 < e.Args.Length)
            {
                langOverride = e.Args[++i];
            }
            else if (string.Equals(arg, "--root", StringComparison.OrdinalIgnoreCase) && i + 1 < e.Args.Length)
            {
                rootOverride = e.Args[++i];
            }
            else if (string.Equals(arg, "--size", StringComparison.OrdinalIgnoreCase) && i + 1 < e.Args.Length)
            {
                sizeOverride = e.Args[++i];
            }
            else if (string.Equals(arg, "--maximized", StringComparison.OrdinalIgnoreCase))
            {
                startMaximized = true;
            }
        }

        // Mode 1: Running out of staged folder to replace installed launcher files cleanly without PowerShell.
        if (applyUpdate && !string.IsNullOrWhiteSpace(installDir) && !string.IsNullOrWhiteSpace(stagedDir))
        {
            InitUpdateWindowLanguage(installDir, langOverride);
            var progressWin = new UpdateProgressWindow(targetVersion);
            MainWindow = progressWin;
            progressWin.Show();

            _ = Task.Run(() =>
            {
                UpdateApplier.RunApply(
                    oldPid,
                    installDir,
                    stagedDir,
                    targetVersion ?? UpdateService.CurrentVersionText,
                    oldVersion ?? string.Empty,
                    (status, pct) => progressWin.ReportProgress(status, pct));

                Dispatcher.BeginInvoke(() => Shutdown(0));
            });
            return;
        }

        // Mode 2: Preview screenshot of the small gold replacing window.
        if (string.Equals(preview, "updating", StringComparison.OrdinalIgnoreCase))
        {
            InitUpdateWindowLanguage(null, langOverride);
            var progressWin = new UpdateProgressWindow("0.2.0", screenshotPath);
            progressWin.SetPreviewState();
            MainWindow = progressWin;
            progressWin.Show();
            return;
        }

        bool isVisualCapture = !string.IsNullOrEmpty(preview) || !string.IsNullOrEmpty(screenshotPath);
        if (!isVisualCapture && !allowMulti)
        {
            _singleInstance = new SingleInstanceService();
            bool acquired = _singleInstance.TryAcquire(() =>
            {
                Dispatcher.BeginInvoke(() =>
                {
                    if (MainWindow is MainWindow mw)
                    {
                        mw.HandleSecondInstanceWake();
                    }
                });
            });

            if (!acquired)
            {
                _singleInstance.Dispose();
                _singleInstance = null;
                Shutdown(2);
                return;
            }
        }

        StartupUpdateRecoveryResult? recovery = null;
        if (string.IsNullOrEmpty(preview))
        {
            var paths = new PackagePaths(rootOverride);
            recovery = UpdateApplier.RecoverOrFinalizeOnStartup(paths.RootDir, paths.UpdateLogPath);
        }

        var window = new MainWindow(preview, screenshotPath, langOverride, rootOverride, sizeOverride, startMaximized, recovery);
        MainWindow = window;
        window.Show();
    }

    private static void InitUpdateWindowLanguage(string? installDir, string? langOverride)
    {
        string? saved = null;
        if (!string.IsNullOrWhiteSpace(installDir))
        {
            var paths = new PackagePaths(installDir);
            saved = LauncherSettings.Load(paths.SettingsPath).Language;
        }

        string? envLang = Environment.GetEnvironmentVariable("GOLDWOLF_LANG");
        string? preferred = !string.IsNullOrWhiteSpace(langOverride)
            ? langOverride
            : !string.IsNullOrWhiteSpace(envLang)
                ? envLang
                : saved;

        CultureInfo? uiCulture = null;
        string? envCulture = Environment.GetEnvironmentVariable("GOLDWOLF_UI_CULTURE");
        if (!string.IsNullOrWhiteSpace(envCulture))
        {
            try { uiCulture = new CultureInfo(envCulture); } catch { }
        }

        Loc.Init(Loc.Pick(preferred, uiCulture));
    }

    protected override void OnExit(ExitEventArgs e)
    {
        _singleInstance?.Dispose();
        _singleInstance = null;
        base.OnExit(e);
    }
}
