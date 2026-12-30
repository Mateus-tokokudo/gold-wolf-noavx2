# Gold Wolf launcher

A .NET 8 WPF program that checks the game folder, prepares the shaders, starts the engine, updates itself and packs crash reports.

```powershell
.\package.ps1 -EngineExe C:\path\to\oldwolf.exe -Out C:\path\to\GoldWolf
```

Tests (they use a stand-in engine, no game needed):

```powershell
dotnet run --project tools/UpdateTests
```

Third-party parts: [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).
