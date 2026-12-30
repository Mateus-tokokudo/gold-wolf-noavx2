using System.Threading;

namespace GoldWolf.Services;

/// Prevents a second Gold Wolf launcher instance from running at the same time (no admin rights required).
public sealed class SingleInstanceService : IDisposable
{
    private const string MutexName = @"Local\GoldWolfLauncher_SingleInstance";
    private const string WakeEventName = @"Local\GoldWolfLauncher_Wake";

    private Mutex? _mutex;
    private EventWaitHandle? _wakeEvent;
    private RegisteredWaitHandle? _registeredWait;
    private bool _ownsMutex;

    public bool TryAcquire(Action onSecondInstanceAttempt)
    {
        try
        {
            _mutex = new Mutex(initiallyOwned: true, MutexName, out _ownsMutex);
            if (!_ownsMutex)
            {
                SignalExistingInstance();
                return false;
            }

            _wakeEvent = new EventWaitHandle(false, EventResetMode.AutoReset, WakeEventName);
            _registeredWait = ThreadPool.RegisterWaitForSingleObject(
                _wakeEvent,
                (_, _) => onSecondInstanceAttempt(),
                null,
                Timeout.Infinite,
                executeOnlyOnce: false);
            return true;
        }
        catch
        {
            return true;
        }
    }

    private static void SignalExistingInstance()
    {
        try
        {
            if (EventWaitHandle.TryOpenExisting(WakeEventName, out var ev))
            {
                using (ev)
                {
                    ev.Set();
                }
            }
        }
        catch
        {
        }
    }

    public void Dispose()
    {
        try { _registeredWait?.Unregister(null); } catch { }
        _registeredWait = null;

        try { _wakeEvent?.Dispose(); } catch { }
        _wakeEvent = null;

        if (_mutex is not null)
        {
            if (_ownsMutex)
            {
                try { _mutex.ReleaseMutex(); } catch { }
            }

            _mutex.Dispose();
            _mutex = null;
        }
    }
}
