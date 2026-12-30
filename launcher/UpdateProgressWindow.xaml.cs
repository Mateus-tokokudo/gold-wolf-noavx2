using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using GoldWolf.Services;

namespace GoldWolf;

public partial class UpdateProgressWindow : Window
{
    private readonly string? _screenshotPath;

    public UpdateProgressWindow(string? targetVersion = null, string? screenshotPath = null)
    {
        InitializeComponent();
        _screenshotPath = screenshotPath;

        if (!string.IsNullOrWhiteSpace(targetVersion))
        {
            TitleText.Text = string.Format(
                CultureInfo.InvariantCulture,
                Loc.T("Updating to Gold Wolf {0}..."),
                targetVersion);
        }

        Loc.Attach(this);
        ContentRendered += UpdateProgressWindow_ContentRendered;
    }

    public void SetPreviewState()
    {
        TitleText.Text = string.Format(CultureInfo.InvariantCulture, Loc.T("Updating to Gold Wolf {0}..."), "0.2.0");
        DetailText.Text = Loc.T("Replacing files. Your saves and settings stay.");
        StatusText.Text = Loc.T("Replacing files...");
        ProgressBar.IsIndeterminate = false;
        ProgressBar.Value = 64;
    }

    public void ReportProgress(string statusKey, double? percent)
    {
        Dispatcher.BeginInvoke(() =>
        {
            StatusText.Text = Loc.T(statusKey);
            if (percent is double p)
            {
                ProgressBar.IsIndeterminate = false;
                ProgressBar.Value = Math.Clamp(p, 0, 100);
            }
            else
            {
                ProgressBar.IsIndeterminate = true;
            }
        });
    }

    private void UpdateProgressWindow_ContentRendered(object? sender, EventArgs e)
    {
        if (string.IsNullOrWhiteSpace(_screenshotPath))
        {
            return;
        }

        Dispatcher.BeginInvoke(() =>
        {
            string? dir = Path.GetDirectoryName(_screenshotPath);
            if (!string.IsNullOrEmpty(dir))
            {
                Directory.CreateDirectory(dir);
            }

            var dpi = VisualTreeHelper.GetDpi(this);
            int pixelW = Math.Max(1, (int)Math.Ceiling(RootBorder.ActualWidth * dpi.DpiScaleX));
            int pixelH = Math.Max(1, (int)Math.Ceiling(RootBorder.ActualHeight * dpi.DpiScaleY));
            var rtb = new RenderTargetBitmap(pixelW, pixelH, dpi.PixelsPerInchX, dpi.PixelsPerInchY, PixelFormats.Pbgra32);
            rtb.Render(RootBorder);

            var encoder = new PngBitmapEncoder();
            encoder.Frames.Add(BitmapFrame.Create(rtb));
            using (var fs = File.Create(_screenshotPath))
            {
                encoder.Save(fs);
            }

            Close();
        }, DispatcherPriority.ApplicationIdle);
    }
}
