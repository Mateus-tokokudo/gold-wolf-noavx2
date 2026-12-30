using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Media;
using GoldWolf.Services;

namespace GoldWolf;

/// One-click update banner on Home + Settings > Launcher update controls.
public partial class MainWindow
{
    private UpdateInfo? _availableUpdate;
    private CancellationTokenSource? _updateDownloadCts;
    private bool _isDownloadingUpdate;
    private bool _isCheckingUpdate;
    private string? _updateErrorReleaseUrl;

    private void ApplyStartupUpdateRecovery(StartupUpdateRecoveryResult recovery)
    {
        if (!string.IsNullOrWhiteSpace(recovery.UpdatedToVersion))
        {
            ShowUpdatedConfirmationBanner(recovery.UpdatedToVersion);
        }
        else if (!string.IsNullOrWhiteSpace(recovery.UpdateErrorMessage))
        {
            ShowUpdateErrorBanner(recovery.UpdateErrorMessage, releasePageUrl: null, canRetry: false);
        }
    }

    private async Task StartBackgroundUpdateCheckAsync()
    {
        if (!_settings.CheckForUpdates)
        {
            return;
        }

        try
        {
            int delayMs = UpdateService.GetValidatedTestBaseUrl() is not null ? 300 : 2000;
            await Task.Delay(delayMs);
            if (!IsLoaded || _isDownloadingUpdate)
            {
                return;
            }

            var result = await UpdateService.CheckAsync();
            if (result.Status != UpdateCheckStatus.UpdateFound || result.Info is null)
            {
                // Silent on 404, rate limit, no network, or up to date.
                return;
            }

            if (string.Equals(_settings.SkippedUpdate, result.Info.Tag, StringComparison.OrdinalIgnoreCase))
            {
                return;
            }

            ShowUpdateAvailableBanner(result.Info);
        }
        catch
        {
        }
    }

    private async void CheckUpdatesNow_Click(object sender, RoutedEventArgs e)
    {
        if (_isCheckingUpdate || _isDownloadingUpdate)
        {
            return;
        }

        _isCheckingUpdate = true;
        SettingsCheckNowButton.IsEnabled = false;
        SettingsUpdateStatusText.Text = Loc.T("Checking for updates...");
        SettingsUpdateStatusText.Foreground = (Brush)FindResource("TextSecondaryBrush");

        try
        {
            var result = await UpdateService.CheckAsync();
            switch (result.Status)
            {
                case UpdateCheckStatus.UpdateFound when result.Info is not null:
                    string ver = UpdateService.FormatVersion(result.Info.Version);
                    SettingsUpdateStatusText.Text = string.Format(CultureInfo.InvariantCulture, Loc.T("Gold Wolf {0} is out"), ver);
                    SettingsUpdateStatusText.Foreground = (Brush)FindResource("GoldMidBrush");
                    ShowUpdateAvailableBanner(result.Info);
                    break;

                case UpdateCheckStatus.UpToDate:
                    SettingsUpdateStatusText.Text = Loc.T("You are up to date");
                    SettingsUpdateStatusText.Foreground = (Brush)FindResource("StatusOkBrush");
                    break;

                default:
                    SettingsUpdateStatusText.Text = Loc.T("Could not check");
                    SettingsUpdateStatusText.Foreground = (Brush)FindResource("TextSecondaryBrush");
                    break;
            }
        }
        finally
        {
            _isCheckingUpdate = false;
            SettingsCheckNowButton.IsEnabled = true;
        }
    }

    private void CheckUpdatesToggle_Changed(object sender, RoutedEventArgs e)
    {
        if (_initializing)
        {
            return;
        }

        _settings.CheckForUpdates = SettingsCheckUpdatesToggle.IsChecked == true;
        _settings.Save(_paths.SettingsPath);
    }

    private void ShowUpdateAvailableBanner(UpdateInfo info)
    {
        _availableUpdate = info;
        _updateErrorReleaseUrl = info.PageUrl;

        string newVer = UpdateService.FormatVersion(info.Version);
        string curVer = UpdateService.CurrentVersionText;
        string sizeText = info.ZipBytes > 0
            ? FormatMb(info.ZipBytes)
            : string.Empty;

        UpdateBannerBar.Background = (Brush)FindResource("GoldMidBrush");
        UpdateBannerBorder.BorderBrush = new SolidColorBrush(Color.FromRgb(0x4A, 0x3B, 0x1C));
        UpdateBannerTitleText.Text = string.Format(CultureInfo.InvariantCulture, Loc.T("Gold Wolf {0} is out"), newVer);
        UpdateBannerDetailText.Text = !string.IsNullOrEmpty(sizeText)
            ? string.Format(CultureInfo.InvariantCulture, Loc.T("You have {0} · {1} · Your saves and settings stay"), curVer, sizeText)
            : string.Format(CultureInfo.InvariantCulture, Loc.T("You have {0} · Your saves and settings stay"), curVer);

        UpdateProgressPanel.Visibility = Visibility.Collapsed;
        UpdateErrorButtons.Visibility = Visibility.Collapsed;
        UpdateDoneDismissButton.Visibility = Visibility.Collapsed;
        UpdateAvailableButtons.Visibility = Visibility.Visible;

        RefreshUpdateBannerBusyState();
        HomeUpdateBanner.Visibility = Visibility.Visible;
    }

    private void RefreshUpdateBannerBusyState()
    {
        if (_availableUpdate is null || _isDownloadingUpdate || UpdateAvailableButtons.Visibility != Visibility.Visible)
        {
            UpdateBusyReasonText.Visibility = Visibility.Collapsed;
            return;
        }

        if (_session.IsRunning && !_inPrepareFlow)
        {
            UpdateNowButton.IsEnabled = false;
            UpdateBusyReasonText.Text = Loc.T("Close the game before updating.");
            UpdateBusyReasonText.Visibility = Visibility.Visible;
        }
        else if (_inPrepareFlow && _session.IsRunning)
        {
            UpdateNowButton.IsEnabled = false;
            UpdateBusyReasonText.Text = Loc.T("Wait for shader prep to finish before updating.");
            UpdateBusyReasonText.Visibility = Visibility.Visible;
        }
        else
        {
            UpdateNowButton.IsEnabled = true;
            UpdateBusyReasonText.Visibility = Visibility.Collapsed;
        }
    }

    private void ShowUpdatedConfirmationBanner(string versionText)
    {
        UpdateBannerBar.Background = (Brush)FindResource("StatusOkBrush");
        UpdateBannerBorder.BorderBrush = new SolidColorBrush(Color.FromRgb(0x28, 0x5A, 0x45));
        UpdateBannerTitleText.Text = string.Format(CultureInfo.InvariantCulture, Loc.T("Updated to Gold Wolf {0}"), versionText);
        UpdateBannerDetailText.Text = Loc.T("Your saves and settings stayed intact.");
        UpdateBusyReasonText.Visibility = Visibility.Collapsed;
        UpdateAvailableButtons.Visibility = Visibility.Collapsed;
        UpdateProgressPanel.Visibility = Visibility.Collapsed;
        UpdateErrorButtons.Visibility = Visibility.Collapsed;
        UpdateDoneDismissButton.Visibility = Visibility.Visible;
        HomeUpdateBanner.Visibility = Visibility.Visible;
    }

    private void ShowUpdateErrorBanner(string message, string? releasePageUrl, bool canRetry)
    {
        _updateErrorReleaseUrl = releasePageUrl ?? _availableUpdate?.PageUrl;

        UpdateBannerBar.Background = (Brush)FindResource("StatusErrBrush");
        UpdateBannerBorder.BorderBrush = new SolidColorBrush(Color.FromRgb(0x5A, 0x2B, 0x2B));
        UpdateBannerTitleText.Text = Loc.T("Update did not finish");
        UpdateBannerDetailText.Text = message;
        UpdateBusyReasonText.Visibility = Visibility.Collapsed;
        UpdateAvailableButtons.Visibility = Visibility.Collapsed;
        UpdateProgressPanel.Visibility = Visibility.Collapsed;
        UpdateDoneDismissButton.Visibility = Visibility.Collapsed;
        UpdateErrorRetryButton.Visibility = canRetry && _availableUpdate is not null ? Visibility.Visible : Visibility.Collapsed;
        UpdateErrorReleaseButton.Visibility = !string.IsNullOrWhiteSpace(_updateErrorReleaseUrl) ? Visibility.Visible : Visibility.Collapsed;
        UpdateErrorButtons.Visibility = Visibility.Visible;
        HomeUpdateBanner.Visibility = Visibility.Visible;
    }

    private async void UpdateNow_Click(object sender, RoutedEventArgs e)
    {
        if (_availableUpdate is null || _isDownloadingUpdate)
        {
            return;
        }

        if (_session.IsRunning)
        {
            RefreshUpdateBannerBusyState();
            return;
        }

        var info = _availableUpdate;
        if (UpdateService.IsDevBuild(_paths.RootDir) && UpdateService.GetValidatedTestBaseUrl() is null)
        {
            OpenInShell(info.PageUrl);
            return;
        }

        // Check writable folder BEFORE downloading (e.g. Program Files).
        if (!UpdateService.IsInstallDirWritable(_paths.RootDir))
        {
            UpdateService.AppendUpdateLog(_paths.UpdateLogPath, $"refused {info.Tag}: install folder not writable ({_paths.RootDir})");
            ShowUpdateErrorBanner(
                Loc.T("Gold Wolf cannot write to its folder (for example Program Files). Download the new version from the release page."),
                info.PageUrl,
                canRetry: false);
            return;
        }

        // Check mandatory SHA-256 digest BEFORE downloading.
        if (string.IsNullOrWhiteSpace(info.Sha256))
        {
            UpdateService.AppendUpdateLog(_paths.UpdateLogPath, $"refused {info.Tag}: missing SHA-256 digest");
            ShowUpdateErrorBanner(
                Loc.T("This release has no SHA-256 checksum. Update refused."),
                info.PageUrl,
                canRetry: false);
            return;
        }

        // Check free disk space BEFORE downloading.
        double? missingGb = UpdateService.CheckMissingDiskSpaceGb(_paths.RootDir, info.ZipBytes);
        if (missingGb is double need)
        {
            UpdateService.AppendUpdateLog(_paths.UpdateLogPath, string.Create(CultureInfo.InvariantCulture, $"refused {info.Tag}: missing {need:0.0} GB free space"));
            string needStr = need.ToString("0.0", CultureInfo.CurrentCulture);
            ShowUpdateErrorBanner(
                string.Format(CultureInfo.InvariantCulture, Loc.T("Not enough free disk space. Free up {0} GB more and try again."), needStr),
                info.PageUrl,
                canRetry: true);
            return;
        }

        _isDownloadingUpdate = true;
        _updateDownloadCts = new CancellationTokenSource();
        string newVer = UpdateService.FormatVersion(info.Version);

        UpdateBannerBar.Background = (Brush)FindResource("GoldMidBrush");
        UpdateBannerBorder.BorderBrush = new SolidColorBrush(Color.FromRgb(0x4A, 0x3B, 0x1C));
        UpdateBannerTitleText.Text = string.Format(CultureInfo.InvariantCulture, Loc.T("Downloading Gold Wolf {0}..."), newVer);
        UpdateBannerDetailText.Text = string.Empty;
        UpdateBusyReasonText.Visibility = Visibility.Collapsed;
        UpdateAvailableButtons.Visibility = Visibility.Collapsed;
        UpdateErrorButtons.Visibility = Visibility.Collapsed;
        UpdateDoneDismissButton.Visibility = Visibility.Collapsed;
        UpdateDownloadProgressBar.IsIndeterminate = info.ZipBytes <= 0;
        UpdateDownloadProgressBar.Value = 0;
        UpdateDownloadMetricsText.Text = string.Empty;
        UpdateProgressPanel.Visibility = Visibility.Visible;

        try
        {
            var progress = new Progress<UpdateDownloadProgress>(p =>
            {
                if (p.TotalBytes > 0)
                {
                    UpdateDownloadProgressBar.IsIndeterminate = false;
                    UpdateDownloadProgressBar.Value = p.Fraction * 100.0;
                    int pct = (int)Math.Round(p.Fraction * 100.0);
                    string doneMb = FormatMb(p.DoneBytes);
                    string totalMb = FormatMb(p.TotalBytes);
                    UpdateDownloadMetricsText.Text = string.Format(
                        CultureInfo.InvariantCulture,
                        Loc.T("{0}% · {1} / {2}"),
                        pct, doneMb, totalMb);
                }
                else
                {
                    UpdateDownloadProgressBar.IsIndeterminate = true;
                    UpdateDownloadMetricsText.Text = FormatMb(p.DoneBytes);
                }
            });

            string stagedDir = await UpdateService.DownloadAndStageAsync(
                info,
                _paths.RootDir,
                _paths.UpdateLogPath,
                progress,
                _updateDownloadCts.Token);

            // Re-verify no game started while downloading.
            if (_session.IsRunning)
            {
                _isDownloadingUpdate = false;
                ShowUpdateAvailableBanner(info);
                return;
            }

            UpdateBannerTitleText.Text = string.Format(CultureInfo.InvariantCulture, Loc.T("Updating to Gold Wolf {0}..."), newVer);
            UpdateDownloadMetricsText.Text = Loc.T("Starting updater...");
            UpdateService.AppendUpdateLog(_paths.UpdateLogPath, $"launching staged applier from {stagedDir}");

            UpdateApplier.LaunchStagedApplier(stagedDir, _paths.RootDir, newVer, UpdateService.CurrentVersionText);
            await Task.Delay(250);
            Application.Current.Shutdown();
        }
        catch (OperationCanceledException)
        {
            _isDownloadingUpdate = false;
            ShowUpdateAvailableBanner(info);
        }
        catch (Exception ex)
        {
            _isDownloadingUpdate = false;
            ShowUpdateErrorBanner(Loc.T(ex.Message), info.PageUrl, canRetry: true);
        }
        finally
        {
            _updateDownloadCts?.Dispose();
            _updateDownloadCts = null;
        }
    }

    private void UpdateCancelDownload_Click(object sender, RoutedEventArgs e)
    {
        try { _updateDownloadCts?.Cancel(); } catch { }
    }

    private void UpdateWhatsNew_Click(object sender, RoutedEventArgs e)
    {
        string? url = _availableUpdate?.PageUrl ?? _updateErrorReleaseUrl;
        if (!string.IsNullOrWhiteSpace(url))
        {
            OpenInShell(url);
        }
    }

    private void UpdateLater_Click(object sender, RoutedEventArgs e)
    {
        if (!_isDownloadingUpdate)
        {
            HomeUpdateBanner.Visibility = Visibility.Collapsed;
        }
    }

    private void UpdateSkip_Click(object sender, RoutedEventArgs e)
    {
        if (_availableUpdate is null || _isDownloadingUpdate)
        {
            return;
        }

        _settings.SkippedUpdate = _availableUpdate.Tag;
        _settings.Save(_paths.SettingsPath);
        HomeUpdateBanner.Visibility = Visibility.Collapsed;
    }

    private void UpdateDismiss_Click(object sender, RoutedEventArgs e)
    {
        if (!_isDownloadingUpdate)
        {
            HomeUpdateBanner.Visibility = Visibility.Collapsed;
        }
    }

    private void UpdateErrorRetry_Click(object sender, RoutedEventArgs e)
    {
        if (_availableUpdate is not null)
        {
            UpdateNow_Click(sender, e);
        }
    }

    private static string FormatMb(long bytes)
    {
        double mb = bytes / (1024.0 * 1024.0);
        return string.Create(CultureInfo.CurrentCulture, $"{mb:0.0} MB");
    }
}
