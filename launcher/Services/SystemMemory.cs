using System.Diagnostics;
using System.Runtime.InteropServices;

namespace GoldWolf.Services;

public readonly record struct MemorySnapshot(
    double TotalPhysicalGb,
    double FreePhysicalGb,
    double CommitHeadroomGb,
    double CommitLimitGb,
    double? ProcessPrivateGb);

public static class SystemMemory
{
    private const double BytesPerGb = 1024.0 * 1024.0 * 1024.0;

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
    private struct MemoryStatusEx
    {
        public uint dwLength;
        public uint dwMemoryLoad;
        public ulong ullTotalPhys;
        public ulong ullAvailPhys;
        public ulong ullTotalPageFile;
        public ulong ullAvailPageFile;
        public ulong ullTotalVirtual;
        public ulong ullAvailVirtual;
        public ulong ullAvailExtendedVirtual;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GlobalMemoryStatusEx(ref MemoryStatusEx lpBuffer);

    public static MemorySnapshot Sample(Process? childProcess)
    {
        var status = new MemoryStatusEx { dwLength = (uint)Marshal.SizeOf<MemoryStatusEx>() };
        double totalGb = 0;
        double freeGb = 0;
        double commitHeadroomGb = 0;
        double commitLimitGb = 0;

        if (GlobalMemoryStatusEx(ref status))
        {
            totalGb = status.ullTotalPhys / BytesPerGb;
            freeGb = status.ullAvailPhys / BytesPerGb;
            commitHeadroomGb = status.ullAvailPageFile / BytesPerGb;
            commitLimitGb = status.ullTotalPageFile / BytesPerGb;
        }

        double? privateGb = null;
        if (childProcess is not null)
        {
            try
            {
                if (!childProcess.HasExited)
                {
                    childProcess.Refresh();
                    privateGb = childProcess.PrivateMemorySize64 / BytesPerGb;
                }
            }
            catch
            {
            }
        }

        return new MemorySnapshot(totalGb, freeGb, commitHeadroomGb, commitLimitGb, privateGb);
    }
}
