using System.Collections;
using System.Globalization;
using System.Text;
using System.Text.Json;

Console.OutputEncoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);

string shaderDir = Environment.GetEnvironmentVariable("OLDWOLF_SHADER_DIR")
    ?? Path.Combine(AppContext.BaseDirectory, "fake-shaders");
Directory.CreateDirectory(shaderDir);

// Record exact args and env vars for verification tests.
var envDump = new SortedDictionary<string, string>(StringComparer.OrdinalIgnoreCase);
foreach (DictionaryEntry de in Environment.GetEnvironmentVariables())
{
    if (de.Key is string k && de.Value is string v
        && (k.StartsWith("OLDWOLF_", StringComparison.OrdinalIgnoreCase)
            || k.StartsWith("VICTORY_", StringComparison.OrdinalIgnoreCase)
            || k.StartsWith("SHVI_", StringComparison.OrdinalIgnoreCase)
            || k.StartsWith("GOLDWOLF_", StringComparison.OrdinalIgnoreCase)))
    {
        envDump[k] = v;
    }
}

string command = args.Length > 0 ? args[0].ToLowerInvariant() : "unknown";
var record = new
{
    timestampUtc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
    command,
    args,
    workingDirectory = Environment.CurrentDirectory,
    env = envDump,
};
File.WriteAllText(
    Path.Combine(shaderDir, $"last-{command}.json"),
    JsonSerializer.Serialize(record, new JsonSerializerOptions { WriteIndented = true }),
    new UTF8Encoding(false));

// Mode can be set via control file fake-mode.txt inside shaderDir so profile.json stays untouched.
string modeFile = Path.Combine(shaderDir, "fake-mode.txt");
string mode = File.Exists(modeFile) ? File.ReadAllText(modeFile).Trim().ToLowerInvariant() : "normal";

if (command == "precompile")
{
    return RunPrecompile(shaderDir, mode);
}

if (command == "run-title")
{
    return RunTitle(args, mode);
}

Console.WriteLine($"oldwolf unknown command: {command}");
return 1;

static int RunPrecompile(string shaderDir, string mode)
{
    const int total = 200;
    string cacheFile = Path.Combine(shaderDir, "fake-cache.txt");
    int cached = 0;
    if (File.Exists(cacheFile) && int.TryParse(File.ReadAllText(cacheFile).Trim(), out int saved))
    {
        cached = Math.Clamp(saved, 0, total);
    }

    int built = 0;
    int step = mode == "slow" ? 10 : 25;
    int delayMs = mode switch
    {
        "slow" => 350,
        "hang" => 100,
        _ => 120,
    };

    Console.WriteLine($"oldwolf precompile stage=graphics done={cached}/{total} built=0 cached={cached} resume={(cached > 0 ? 1 : 0)} fail=0");
    Console.Out.Flush();

    if (mode == "hang")
    {
        // Hang indefinitely until the launcher ends this process.
        Thread.Sleep(Timeout.Infinite);
        return 0;
    }

    int done = cached;
    while (done < total)
    {
        Thread.Sleep(delayMs);
        int delta = Math.Min(step, total - done);
        done += delta;
        built += delta;
        File.WriteAllText(cacheFile, done.ToString(CultureInfo.InvariantCulture));
        Console.WriteLine($"oldwolf precompile stage=graphics done={done}/{total} built={built} cached={cached} resume={(cached > 0 ? 1 : 0)} fail=0");
        Console.Out.Flush();

        if (mode == "fail" && done >= 50)
        {
            Console.Error.WriteLine("oldwolf precompile error: simulated shader compile failure");
            return 1;
        }

        if (mode == "crash" && done >= 50)
        {
            Console.Error.WriteLine("thread 'main' panicked at simulated crash");
            return 101;
        }
    }

    Console.WriteLine($"oldwolf precompile complete done={total}/{total} built={built} cached={cached}");
    return 0;
}

static int RunTitle(string[] args, string mode)
{
    string exeArg = args.Length > 1 ? args[1] : string.Empty;
    Console.WriteLine($"oldwolf run-title target={exeArg}");
    Console.WriteLine($"user profile check: {Environment.GetFolderPath(Environment.SpecialFolder.UserProfile)}");
    Console.Out.Flush();

    if (mode == "hang")
    {
        Console.WriteLine("oldwolf run-title hanging for test");
        Console.Out.Flush();
        Thread.Sleep(Timeout.Infinite);
        return 0;
    }

    if (mode == "crash")
    {
        Thread.Sleep(300);
        Console.Error.WriteLine("VK_ERROR_DEVICE_LOST: simulated GPU driver reset");
        Console.Error.WriteLine($"path in log: {Environment.GetFolderPath(Environment.SpecialFolder.UserProfile)}\\AppData\\Local\\test");
        WriteGpuFault("VK_ERROR_DEVICE_LOST: simulated GPU driver reset");
        return unchecked((int)0x887A0005);
    }

    if (mode == "reports")
    {
        // The engine's state report, faster than in the game: 6 reports of two kinds, a line for each draw, then a crash.
        for (int i = 1; i <= 6; i++)
        {
            Console.WriteLine($"oldwolf core2 per frame | frame={i * 30} wall_ms=80");
            Console.WriteLine($"oldwolf hot vram | card_mib={i}");
            Console.WriteLine($"oldwolf native draw resolve | draw{i}");
            Console.WriteLine($"oldwolf title frame timing | frames=120 fps={i}");
            Console.Out.Flush();
            Thread.Sleep(350);
        }

        Console.WriteLine("VIctory: unhandled exception 0xc0000005 at oldwolf.exe+0x104379c");
        Console.Out.Flush();
        return unchecked((int)0xC0000005);
    }

    if (mode == "big-crash")
    {
        Console.WriteLine("FIRST_LINE_MARKER_CARD_DRIVER_SWITCHES gpu=Radeon_RX_580 driver=31.0.21921.1000 switches=fsr,hud");
        // Write > 40 MB of UTF-8 lines including Turkish multi-byte chars near boundaries.
        string payloadChunk = new string('A', 1800) + " turkce_utf8=şğıöüİÇŞĞÜÖ " + new string('B', 140);
        var batch = new StringBuilder(64 * 1024);
        long writtenBytes = 0;
        int lineNum = 0;
        const long targetBytes = 41L * 1024 * 1024;
        while (writtenBytes < targetBytes)
        {
            batch.Clear();
            for (int i = 0; i < 30 && writtenBytes < targetBytes; i++)
            {
                string line = $"[trace {lineNum:D6}] {payloadChunk}\n";
                batch.Append(line);
                writtenBytes += Encoding.UTF8.GetByteCount(line);
                lineNum++;
            }

            Console.Write(batch.ToString());
        }

        Console.WriteLine("LAST_LINE_MARKER_CRASH_STACK exception=0xC0000005 module=oldwolf.exe+0x0012ABCD");
        Console.Out.Flush();
        WriteGpuFault("EXCEPTION_ACCESS_VIOLATION 0xC0000005: simulated device fault with big log");
        return unchecked((int)0xC0000005);
    }

    if (mode == "fail")
    {
        Thread.Sleep(200);
        Console.Error.WriteLine("thread 'main' panicked at simulated runtime error");
        return 101;
    }

    if (mode == "edit-live")
    {
        string? liveFile = Environment.GetEnvironmentVariable("OLDWOLF_LIVE_FILE");
        if (!string.IsNullOrWhiteSpace(liveFile))
        {
            string? dir = Path.GetDirectoryName(liveFile);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            File.WriteAllText(liveFile,
                "# written by simulated in-game menu\nUPSCALER=1\nRENDER_SCALE=50\nFRAME_GEN=2\nLOOK_OBJECTS=150\n",
                new UTF8Encoding(false));
        }
        Thread.Sleep(250);
        Console.WriteLine("oldwolf run-title updated live file and closed cleanly");
        return 0;
    }

    Thread.Sleep(mode == "slow" ? 2500 : 400);
    Console.WriteLine("oldwolf run-title closed cleanly");
    return 0;
}

static void WriteGpuFault(string reason)
{
    string? faultPath = Environment.GetEnvironmentVariable("OLDWOLF_DEVICE_FAULT_PATH");
    if (string.IsNullOrWhiteSpace(faultPath))
    {
        return;
    }

    string? dir = Path.GetDirectoryName(faultPath);
    if (!string.IsNullOrEmpty(dir))
    {
        Directory.CreateDirectory(dir);
    }

    string body =
        $"gpu-fault pid={Environment.ProcessId} utc={DateTime.UtcNow:O}\n" +
        $"reason={reason}\n" +
        $"profile={Environment.GetFolderPath(Environment.SpecialFolder.UserProfile)}\\AppData\\Local\\Temp\\shader.bin\n";
    File.WriteAllText(faultPath, body, new UTF8Encoding(false));
}
