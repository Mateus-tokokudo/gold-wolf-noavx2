using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using Microsoft.Win32;

namespace GoldWolf.Services;

public enum CheckLevel
{
    Ok,
    Info,
    Warn,
    Block,
}

public sealed record HardwareItem(string Label, string Value, CheckLevel Level, string Hint);

public sealed record HardwareReport(
    IReadOnlyList<HardwareItem> Items,
    string GpuName,
    double VramGb,
    string DriverVersion,
    bool HasVulkan13,
    double RamGb,
    bool Under24GbRam,
    bool? GameOnHdd,
    double DataDriveFreeGb)
{
    public bool Blocks => Items.Any(i => i.Level == CheckLevel.Block);
    public CheckLevel Worst => Items.Count == 0 ? CheckLevel.Ok : Items.Max(i => i.Level);

    public string CompactSummary()
    {
        var parts = new List<string>();
        if (!string.IsNullOrWhiteSpace(GpuName))
        {
            parts.Add(VramGb > 0 ? $"{GpuName} {VramGb:0.#} GB" : GpuName);
        }

        if (RamGb > 0)
        {
            parts.Add($"{RamGb:0} GB RAM");
        }

        return string.Join(" · ", parts);
    }
}

/// Checks GPU, VRAM, Vulkan 1.3 driver, RAM, game drive (SSD/HDD), and free disk space without running GPU work.
public static class HardwareCheck
{
    private const double Gb = 1024.0 * 1024.0 * 1024.0;
    private const double MinFreeDiskBlockGb = 3.0;
    private const double MinFreeDiskWarnGb = 6.0;

    public static HardwareReport Run(string? gameFolder, string dataDir)
    {
        var overrides = ParseOverrides(Environment.GetEnvironmentVariable("GOLDWOLF_HW_OVERRIDE"));
        bool skipGpuProbe = overrides.Count > 0 || Environment.GetEnvironmentVariable("GOLDWOLF_NO_GPU_PROBE") == "1";

        var items = new List<HardwareItem>();

        // 1. CPU (AVX2)
        bool hasAvx2 = overrides.TryGetValue("avx2", out string? ovAvx2)
            ? ovAvx2 != "0"
            : Avx2.IsSupported;
        if (!hasAvx2)
        {
            // No-AVX2 fork: the engine's Ivy Bridge translator rewrites the
            // title's AVX2/FMA/BMI code at load time, so this is a warning
            // (slower CPU side), not a block. GOLDWOLF_IVY_BRIDGE=0 in the
            // engine environment turns the translator off.
            items.Add(new HardwareItem(
                "CPU",
                "No AVX2 (Ivy Bridge translator)",
                CheckLevel.Warn,
                "This CPU lacks AVX2. The Ivy Bridge translator will rewrite the game's AVX2/FMA/BMI instructions; expect lower CPU performance."));
        }

        // 2. GPU & VRAM
        string rawGpuName = string.Empty;
        double vramGb = 0;
        string regDriver = string.Empty;

        if (!skipGpuProbe)
        {
            var adapter = Dxgi.BestAdapter();
            if (adapter is not null)
            {
                rawGpuName = adapter.Name;
                vramGb = adapter.DedicatedBytes / Gb;
            }

            regDriver = ReadRegistryDriverVersion(rawGpuName);
        }

        if (overrides.TryGetValue("gpu", out string? ovGpu))
        {
            rawGpuName = ovGpu;
        }

        if (overrides.TryGetValue("vram", out string? ovVram)
            && double.TryParse(ovVram, NumberStyles.Float, CultureInfo.InvariantCulture, out double parsedVram))
        {
            vramGb = parsedVram;
        }

        if (overrides.TryGetValue("driver", out string? ovDriver))
        {
            regDriver = ovDriver;
        }

        string gpuShort = ShortenGpuName(rawGpuName);
        bool isRx580 = rawGpuName.Contains("RX 580", StringComparison.OrdinalIgnoreCase);
        bool isNvidia = new[] { "NVIDIA", "GeForce", "Quadro" }.Any(n => rawGpuName.Contains(n, StringComparison.OrdinalIgnoreCase));

        if (string.IsNullOrWhiteSpace(gpuShort))
        {
            items.Add(new HardwareItem(
                "Graphics card",
                "Not detected",
                CheckLevel.Warn,
                "Not tested on this card. You can still continue."));
        }
        else if (isNvidia)
        {
            items.Add(new HardwareItem(
                "Graphics card",
                vramGb > 0 ? $"{gpuShort} ({vramGb:0.#} GB)" : gpuShort,
                CheckLevel.Warn,
                "Nvidia cards do not work yet: the game stays on the start screen."));
        }
        else if (vramGb > 0 && vramGb < 3.0)
        {
            items.Add(new HardwareItem(
                "Graphics card",
                $"{gpuShort} ({vramGb:0.#} GB)",
                CheckLevel.Warn,
                "Too little video memory: the game needs more than 5 GB and will most likely not start."));
        }
        else if (vramGb > 0 && vramGb < 5.0)
        {
            items.Add(new HardwareItem(
                "Graphics card",
                $"{gpuShort} ({vramGb:0.#} GB)",
                CheckLevel.Warn,
                "4 GB cards are not supported yet. You can try, but expect crashes and missing textures."));
        }
        else if (isRx580 && vramGb >= 7.0)
        {
            items.Add(new HardwareItem(
                "Graphics card",
                $"{gpuShort} ({vramGb:0} GB)",
                CheckLevel.Ok,
                "Tested card."));
        }
        else
        {
            string label = vramGb > 0 ? $"{gpuShort} ({vramGb:0.#} GB)" : gpuShort;
            items.Add(new HardwareItem(
                "Graphics card",
                label,
                CheckLevel.Warn,
                "Not tested on this card. You can still continue."));
        }

        // 3. Vulkan 1.3 driver
        bool hasVulkan13;
        string vkVersionText;
        string vkDriverVersion = string.Empty;

        if (overrides.TryGetValue("vulkan", out string? ovVk))
        {
            hasVulkan13 = CompareVersionAtLeast(ovVk, 1, 3);
            vkVersionText = string.IsNullOrWhiteSpace(ovVk) || ovVk == "0" ? "Missing" : $"Vulkan {ovVk}";
        }
        else if (skipGpuProbe)
        {
            hasVulkan13 = true;
            vkVersionText = "Vulkan 1.3";
        }
        else
        {
            var vk = VulkanProbe.Check();
            hasVulkan13 = vk.HasVulkan13;
            vkVersionText = vk.VersionText;
            vkDriverVersion = vk.DriverVersion;
        }

        string driverFingerprint = BuildDriverFingerprint(regDriver, vkDriverVersion);

        items.Add(hasVulkan13
            ? new HardwareItem("Vulkan 1.3", vkVersionText, CheckLevel.Ok, "Supported.")
            : new HardwareItem("Vulkan 1.3", vkVersionText, CheckLevel.Block, "No Vulkan 1.3 driver found. Update your graphics driver."));

        // 4. RAM & page file
        var mem = SystemMemory.Sample(null);
        double ramGb = mem.TotalPhysicalGb;
        double commitLimitGb = mem.CommitLimitGb;

        if (overrides.TryGetValue("ram", out string? ovRam)
            && double.TryParse(ovRam, NumberStyles.Float, CultureInfo.InvariantCulture, out double parsedRam))
        {
            ramGb = parsedRam;
        }

        if (overrides.TryGetValue("commit", out string? ovCommit)
            && double.TryParse(ovCommit, NumberStyles.Float, CultureInfo.InvariantCulture, out double parsedCommit))
        {
            commitLimitGb = parsedCommit;
        }

        bool under24Gb = ramGb < 23.5;
        if (ramGb < 15.0)
        {
            items.Add(new HardwareItem(
                "Memory",
                $"{ramGb:0} GB RAM",
                CheckLevel.Warn,
                "Under 16 GB RAM. The game may close out of memory."));
        }
        else if (under24Gb)
        {
            string val = commitLimitGb > 0
                ? $"{ramGb:0} GB RAM (commit {commitLimitGb:0} GB)"
                : $"{ramGb:0} GB RAM";
            items.Add(new HardwareItem(
                "Memory",
                val,
                CheckLevel.Warn,
                "16 GB RAM is experimental. Set a large page file (at least 24 GB) on an SSD."));
        }
        else
        {
            items.Add(new HardwareItem(
                "Memory",
                $"{ramGb:0} GB RAM",
                CheckLevel.Ok,
                "Recommended."));
        }

        // 5. Game drive: SSD vs HDD
        bool? gameOnHdd = null;
        if (overrides.TryGetValue("hdd", out string? ovHdd))
        {
            gameOnHdd = ovHdd == "1" || ovHdd.Equals("true", StringComparison.OrdinalIgnoreCase);
        }
        else if (!string.IsNullOrWhiteSpace(gameFolder) && Directory.Exists(gameFolder))
        {
            gameOnHdd = StorageProbe.IsHardDrive(gameFolder);
        }

        if (gameOnHdd == true)
        {
            items.Add(new HardwareItem(
                "Game drive",
                "HDD",
                CheckLevel.Warn,
                "The game is on a hard drive (HDD). Loading will be slow. Move it to an SSD if you can."));
        }
        else if (gameOnHdd == false)
        {
            items.Add(new HardwareItem(
                "Game drive",
                "SSD",
                CheckLevel.Ok,
                "SSD detected."));
        }

        // 6. Free disk space on data drive
        double freeGb = GetFreeDiskGb(dataDir);
        if (overrides.TryGetValue("free_gb", out string? ovFree)
            && double.TryParse(ovFree, NumberStyles.Float, CultureInfo.InvariantCulture, out double parsedFree))
        {
            freeGb = parsedFree;
        }

        if (freeGb >= 0)
        {
            if (freeGb < MinFreeDiskBlockGb)
            {
                items.Add(new HardwareItem(
                    "Free space",
                    $"{freeGb:0.0} GB free",
                    CheckLevel.Block,
                    "Not enough free disk space for shaders and logs. Free up space and check again."));
            }
            else if (freeGb < MinFreeDiskWarnGb)
            {
                items.Add(new HardwareItem(
                    "Free space",
                    $"{freeGb:0.0} GB free",
                    CheckLevel.Warn,
                    "Low free disk space. At least 6 GB is recommended for shaders and logs."));
            }
            else
            {
                items.Add(new HardwareItem(
                    "Free space",
                    $"{freeGb:0} GB free",
                    CheckLevel.Ok,
                    "Enough space for shaders and logs."));
            }
        }

        return new HardwareReport(
            items,
            gpuShort,
            vramGb,
            driverFingerprint,
            hasVulkan13,
            ramGb,
            under24Gb,
            gameOnHdd,
            freeGb);
    }

    private static string BuildDriverFingerprint(string regDriver, string vkDriver)
    {
        if (!string.IsNullOrWhiteSpace(regDriver) && !string.IsNullOrWhiteSpace(vkDriver))
        {
            return $"{regDriver} (vk {vkDriver})";
        }

        return !string.IsNullOrWhiteSpace(regDriver) ? regDriver : vkDriver;
    }

    private static Dictionary<string, string> ParseOverrides(string? raw)
    {
        var map = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        if (string.IsNullOrWhiteSpace(raw))
        {
            return map;
        }

        foreach (string part in raw.Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            int eq = part.IndexOf('=');
            if (eq > 0)
            {
                map[part[..eq].Trim()] = part[(eq + 1)..].Trim();
            }
        }

        return map;
    }

    private static bool CompareVersionAtLeast(string text, int reqMajor, int reqMinor)
    {
        string[] parts = text.Split('.', StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length < 2
            || !int.TryParse(parts[0], out int maj)
            || !int.TryParse(parts[1], out int min))
        {
            return false;
        }

        return maj > reqMajor || (maj == reqMajor && min >= reqMinor);
    }

    private static double GetFreeDiskGb(string path)
    {
        try
        {
            string? root = Path.GetPathRoot(Path.GetFullPath(path));
            if (string.IsNullOrEmpty(root))
            {
                return -1;
            }

            var drive = new DriveInfo(root);
            return drive.IsReady ? drive.AvailableFreeSpace / Gb : -1;
        }
        catch
        {
            return -1;
        }
    }

    private static string ShortenGpuName(string name) =>
        name.Replace("AMD ", "", StringComparison.OrdinalIgnoreCase)
            .Replace("NVIDIA ", "", StringComparison.OrdinalIgnoreCase)
            .Replace("(TM)", "", StringComparison.OrdinalIgnoreCase)
            .Replace("Series", "", StringComparison.OrdinalIgnoreCase)
            .Trim();

    private static string ReadRegistryDriverVersion(string gpuName)
    {
        try
        {
            using var cls = Registry.LocalMachine.OpenSubKey(@"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}");
            if (cls is null)
            {
                return string.Empty;
            }

            string fallback = string.Empty;
            foreach (string subName in cls.GetSubKeyNames())
            {
                if (subName.Length != 4 || !char.IsDigit(subName[0]))
                {
                    continue;
                }

                using var sub = cls.OpenSubKey(subName);
                if (sub is null)
                {
                    continue;
                }

                string desc = sub.GetValue("DriverDesc") as string ?? string.Empty;
                string ver = sub.GetValue("DriverVersion") as string ?? string.Empty;
                if (string.IsNullOrWhiteSpace(ver))
                {
                    continue;
                }

                if (string.IsNullOrEmpty(fallback))
                {
                    fallback = ver;
                }

                if (!string.IsNullOrWhiteSpace(gpuName)
                    && (desc.Equals(gpuName, StringComparison.OrdinalIgnoreCase)
                        || desc.Contains(gpuName, StringComparison.OrdinalIgnoreCase)
                        || gpuName.Contains(desc, StringComparison.OrdinalIgnoreCase)))
                {
                    return ver;
                }
            }

            return fallback;
        }
        catch
        {
            return string.Empty;
        }
    }

    private sealed record AdapterInfo(string Name, ulong DedicatedBytes, uint VendorId);

    private static unsafe class Dxgi
    {
        [StructLayout(LayoutKind.Sequential)]
        private struct AdapterDesc1
        {
            public fixed char Description[128];
            public uint VendorId;
            public uint DeviceId;
            public uint SubSysId;
            public uint Revision;
            public nuint DedicatedVideoMemory;
            public nuint DedicatedSystemMemory;
            public nuint SharedSystemMemory;
            public uint LuidLow;
            public int LuidHigh;
            public uint Flags;
        }

        [DllImport("dxgi.dll")]
        private static extern int CreateDXGIFactory1(in Guid riid, out nint factory);

        private static readonly Guid IidFactory1 = new("770aae78-f26f-4dba-a829-253c83d1b387");

        public static AdapterInfo? BestAdapter()
        {
            try
            {
                if (CreateDXGIFactory1(IidFactory1, out nint factory) < 0 || factory == 0)
                {
                    return null;
                }

                var list = new List<AdapterInfo>();
                try
                {
                    var vt = *(nint**)factory;
                    var enumAdapters1 = (delegate* unmanaged[Stdcall]<nint, uint, nint*, int>)vt[12];
                    for (uint i = 0; ; i++)
                    {
                        nint adapter;
                        if (enumAdapters1(factory, i, &adapter) < 0 || adapter == 0)
                        {
                            break;
                        }

                        try
                        {
                            var avt = *(nint**)adapter;
                            var getDesc1 = (delegate* unmanaged[Stdcall]<nint, AdapterDesc1*, int>)avt[10];
                            AdapterDesc1 desc;
                            if (getDesc1(adapter, &desc) >= 0 && (desc.Flags & 2) == 0)
                            {
                                string name = new string(desc.Description).TrimEnd('\0');
                                list.Add(new AdapterInfo(name, desc.DedicatedVideoMemory, desc.VendorId));
                            }
                        }
                        finally
                        {
                            Marshal.Release(adapter);
                        }
                    }
                }
                finally
                {
                    Marshal.Release(factory);
                }

                return list.OrderByDescending(a => a.DedicatedBytes).FirstOrDefault();
            }
            catch
            {
                return null;
            }
        }
    }

    private sealed record VulkanProbeResult(bool HasVulkan13, string VersionText, string DriverVersion);

    private static unsafe class VulkanProbe
    {
        private const uint VkApiVersion13 = (1u << 22) | (3u << 12);

        [StructLayout(LayoutKind.Sequential)]
        private struct VkApplicationInfo
        {
            public int sType;
            public nint pNext;
            public nint pApplicationName;
            public uint applicationVersion;
            public nint pEngineName;
            public uint engineVersion;
            public uint apiVersion;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct VkInstanceCreateInfo
        {
            public int sType;
            public nint pNext;
            public uint flags;
            public nint pApplicationInfo;
            public uint enabledLayerCount;
            public nint ppEnabledLayerNames;
            public uint enabledExtensionCount;
            public nint ppEnabledExtensionNames;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct VkPhysicalDevicePropertiesHead
        {
            public uint apiVersion;
            public uint driverVersion;
            public uint vendorID;
            public uint deviceID;
            public uint deviceType;
            public fixed byte deviceName[256];
            public fixed byte pad[1024];
        }

        public static VulkanProbeResult Check()
        {
            if (!NativeLibrary.TryLoad("vulkan-1.dll", out nint lib))
            {
                return new VulkanProbeResult(false, "Not installed", string.Empty);
            }

            try
            {
                uint loaderVer = (1u << 22);
                if (NativeLibrary.TryGetExport(lib, "vkEnumerateInstanceVersion", out nint enumVerPtr))
                {
                    var fn = (delegate* unmanaged[Stdcall]<uint*, int>)enumVerPtr;
                    fn(&loaderVer);
                }

                if (loaderVer < VkApiVersion13)
                {
                    return new VulkanProbeResult(false, FormatApiVersion(loaderVer), string.Empty);
                }

                if (!NativeLibrary.TryGetExport(lib, "vkCreateInstance", out nint createPtr)
                    || !NativeLibrary.TryGetExport(lib, "vkDestroyInstance", out nint destroyPtr)
                    || !NativeLibrary.TryGetExport(lib, "vkEnumeratePhysicalDevices", out nint enumDevPtr)
                    || !NativeLibrary.TryGetExport(lib, "vkGetPhysicalDeviceProperties", out nint getPropsPtr))
                {
                    return new VulkanProbeResult(false, "Incomplete loader", string.Empty);
                }

                var vkCreateInstance = (delegate* unmanaged[Stdcall]<VkInstanceCreateInfo*, nint, nint*, int>)createPtr;
                var vkDestroyInstance = (delegate* unmanaged[Stdcall]<nint, nint, void>)destroyPtr;
                var vkEnumeratePhysicalDevices = (delegate* unmanaged[Stdcall]<nint, uint*, nint*, int>)enumDevPtr;
                var vkGetPhysicalDeviceProperties = (delegate* unmanaged[Stdcall]<nint, VkPhysicalDevicePropertiesHead*, void>)getPropsPtr;

                var appInfo = new VkApplicationInfo
                {
                    sType = 0, // VK_STRUCTURE_TYPE_APPLICATION_INFO
                    apiVersion = VkApiVersion13,
                };
                var createInfo = new VkInstanceCreateInfo
                {
                    sType = 1, // VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
                    pApplicationInfo = (nint)(&appInfo),
                };

                nint instance = 0;
                if (vkCreateInstance(&createInfo, 0, &instance) != 0 || instance == 0)
                {
                    return new VulkanProbeResult(false, FormatApiVersion(loaderVer), string.Empty);
                }

                try
                {
                    uint count = 0;
                    if (vkEnumeratePhysicalDevices(instance, &count, null) != 0 || count == 0)
                    {
                        return new VulkanProbeResult(false, "No Vulkan GPU", string.Empty);
                    }

                    uint capped = Math.Min(count, 8);
                    nint* devices = stackalloc nint[(int)capped];
                    if (vkEnumeratePhysicalDevices(instance, &capped, devices) < 0 || capped == 0)
                    {
                        return new VulkanProbeResult(false, "No Vulkan GPU", string.Empty);
                    }

                    uint bestApi = 0;
                    uint bestDriver = 0;
                    bool foundDiscrete = false;

                    for (uint i = 0; i < capped; i++)
                    {
                        VkPhysicalDevicePropertiesHead props;
                        vkGetPhysicalDeviceProperties(devices[i], &props);
                        bool discrete = props.deviceType == 2; // VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
                        if ((discrete && !foundDiscrete) || (discrete == foundDiscrete && props.apiVersion > bestApi))
                        {
                            foundDiscrete = discrete;
                            bestApi = props.apiVersion;
                            bestDriver = props.driverVersion;
                        }
                    }

                    return new VulkanProbeResult(
                        bestApi >= VkApiVersion13,
                        FormatApiVersion(bestApi),
                        $"0x{bestDriver:X}");
                }
                finally
                {
                    vkDestroyInstance(instance, 0);
                }
            }
            catch
            {
                return new VulkanProbeResult(false, "Check failed", string.Empty);
            }
            finally
            {
                NativeLibrary.Free(lib);
            }
        }

        private static string FormatApiVersion(uint v)
        {
            uint major = (v >> 22) & 0x7Fu;
            uint minor = (v >> 12) & 0x3FFu;
            uint patch = v & 0xFFFu;
            return $"Vulkan {major}.{minor}.{patch}";
        }
    }

    /// True: a hard drive, false: an SSD, null: not known.
    public static bool? IsHardDrive(string path) => StorageProbe.IsHardDrive(path);

    private static class StorageProbe
    {
        private const uint FileShareRead = 0x1;
        private const uint FileShareWrite = 0x2;
        private const uint OpenExisting = 3;
        private const uint IoctlStorageQueryProperty = 0x002D1400;

        [StructLayout(LayoutKind.Sequential)]
        private struct StoragePropertyQuery
        {
            public uint PropertyId;
            public uint QueryType;
            public uint AdditionalParameters;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct DeviceSeekPenaltyDescriptor
        {
            public uint Version;
            public uint Size;
            [MarshalAs(UnmanagedType.U1)]
            public bool IncursSeekPenalty;
        }

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern nint CreateFileW(
            string lpFileName,
            uint dwDesiredAccess,
            uint dwShareMode,
            nint lpSecurityAttributes,
            uint dwCreationDisposition,
            uint dwFlagsAndAttributes,
            nint hTemplateFile);

        [DllImport("kernel32.dll", SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool DeviceIoControl(
            nint hDevice,
            uint dwIoControlCode,
            ref StoragePropertyQuery lpInBuffer,
            uint nInBufferSize,
            out DeviceSeekPenaltyDescriptor lpOutBuffer,
            uint nOutBufferSize,
            out uint lpBytesReturned,
            nint lpOverlapped);

        [DllImport("kernel32.dll", SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool CloseHandle(nint hObject);

        /// Returns true if the volume is a spinning HDD, false if SSD, null if unknown. Works without admin rights.
        public static bool? IsHardDrive(string path)
        {
            try
            {
                string? root = Path.GetPathRoot(Path.GetFullPath(path));
                if (string.IsNullOrEmpty(root) || root.Length < 2 || root[1] != ':')
                {
                    return null;
                }

                string volumePath = $@"\\.\{root[0]}:";
                nint handle = CreateFileW(volumePath, 0, FileShareRead | FileShareWrite, 0, OpenExisting, 0, 0);
                if (handle == -1 || handle == 0)
                {
                    return null;
                }

                try
                {
                    var query = new StoragePropertyQuery
                    {
                        PropertyId = 7, // StorageDeviceSeekPenaltyProperty
                        QueryType = 0,  // PropertyStandardQuery
                    };

                    if (DeviceIoControl(
                        handle,
                        IoctlStorageQueryProperty,
                        ref query,
                        (uint)Marshal.SizeOf<StoragePropertyQuery>(),
                        out var result,
                        (uint)Marshal.SizeOf<DeviceSeekPenaltyDescriptor>(),
                        out _,
                        0))
                    {
                        return result.IncursSeekPenalty;
                    }

                    return null;
                }
                finally
                {
                    CloseHandle(handle);
                }
            }
            catch
            {
                return null;
            }
        }
    }
}
