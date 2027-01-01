# Builds a self-contained portable Gold Wolf package folder + GoldWolf-win-x64.zip (without data\):
#   GoldWolf.exe             the launcher (self-contained win-x64 single-file, no .NET install needed)
#   goldwolf-files.txt       manifest of files shipped by this version (used by self-updater)
#   engine\oldwolf.exe       the engine (or stand-in engine when -UseFakeEngine is passed)
#   engine\profile.json      start settings
#   engine\lists\            shader lists
#   engine\trainer\          the trainer (F4 in game)
#   LICENSE, THIRD_PARTY_NOTICES.txt
# Version is read from GoldWolf.csproj (single source of truth). Uploads nothing.
param(
    [string]$EngineExe   = "",
    [string]$ProfileJson = "$PSScriptRoot\Templates\profile.json",
    [string]$ListsDir    = "$PSScriptRoot\Templates\lists",
    [string]$Out         = "$PSScriptRoot\dist\GoldWolf",
    [string]$VersionOverride = "",
    [switch]$UseFakeEngine,
    [switch]$Zip
)
$ErrorActionPreference = 'Stop'

function Invoke-DotNetBelowNormal {
    param([string[]]$DotNetArgs)
    $outFile = Join-Path $env:TEMP ("gw_dotnet_out_" + [Guid]::NewGuid().ToString("N") + ".txt")
    $errFile = Join-Path $env:TEMP ("gw_dotnet_err_" + [Guid]::NewGuid().ToString("N") + ".txt")
    try {
        $p = Start-Process -FilePath 'dotnet' -ArgumentList $DotNetArgs -PassThru -NoNewWindow `
            -RedirectStandardOutput $outFile -RedirectStandardError $errFile
        try { $p.PriorityClass = [System.Diagnostics.ProcessPriorityClass]::BelowNormal } catch {}
        $p.WaitForExit()
        if (Test-Path $outFile) { Get-Content $outFile | Out-Host }
        if (Test-Path $errFile) { Get-Content $errFile | Out-Host }
        if ($p.ExitCode -ne 0) { throw "dotnet failed with exit code $($p.ExitCode)" }
    }
    finally {
        Remove-Item $outFile, $errFile -Force -ErrorAction SilentlyContinue
    }
}

# Read version from GoldWolf.csproj (single place).
[xml]$csprojXml = Get-Content "$PSScriptRoot\GoldWolf.csproj"
$csprojVersion = ($csprojXml.Project.PropertyGroup.Version | Where-Object { $_ } | Select-Object -First 1).Trim()
$buildVersion = if (-not [string]::IsNullOrWhiteSpace($VersionOverride)) { $VersionOverride.Trim() } else { $csprojVersion }
if ([string]::IsNullOrWhiteSpace($buildVersion)) { throw "Version missing in GoldWolf.csproj" }

if (-not (Test-Path $ProfileJson)) { throw "missing profile.json: $ProfileJson" }
if (-not $UseFakeEngine -and ([string]::IsNullOrWhiteSpace($EngineExe) -or -not (Test-Path $EngineExe))) {
    throw "missing engine executable: pass -EngineExe <path-to-oldwolf.exe> or -UseFakeEngine"
}

if (Test-Path $Out) { Remove-Item $Out -Recurse -Force }
New-Item -ItemType Directory -Force $Out, "$Out\engine", "$Out\engine\lists" | Out-Null

# Wipe Release intermediates so no local PDB paths remain in published binaries.
$LauncherObj = Join-Path $PSScriptRoot 'obj\Release'
if (Test-Path $LauncherObj) { Remove-Item $LauncherObj -Recurse -Force }

# Self-contained win-x64 single-file publish (WPF: no trimming).
Invoke-DotNetBelowNormal @(
    'publish', "$PSScriptRoot\GoldWolf.csproj",
    '-c', 'Release', '-r', 'win-x64', '--self-contained', 'true', '-m:2', '--nologo',
    "-p:Version=$buildVersion",
    "-p:AssemblyVersion=$buildVersion",
    "-p:FileVersion=$buildVersion",
    '-p:PublishSingleFile=true',
    '-p:IncludeNativeLibrariesForSelfExtract=true',
    '-p:EnableCompressionInSingleFile=true',
    '-p:PublishTrimmed=false',
    '-p:DebugType=none', '-p:DebugSymbols=false', '-p:Deterministic=true',
    '-o', $Out
)

if ($UseFakeEngine) {
    $FakeProj = Join-Path $PSScriptRoot 'tools\FakeEngine\FakeEngine.csproj'
    $FakeObj = Join-Path $PSScriptRoot 'tools\FakeEngine\obj\Release'
    if (Test-Path $FakeObj) { Remove-Item $FakeObj -Recurse -Force }
    Invoke-DotNetBelowNormal @(
        'publish', $FakeProj,
        '-c', 'Release', '-r', 'win-x64', '--self-contained', 'true', '-m:2', '--nologo',
        '-p:PublishSingleFile=true',
        '-p:IncludeNativeLibrariesForSelfExtract=true',
        '-p:EnableCompressionInSingleFile=true',
        '-p:DebugType=none', '-p:DebugSymbols=false', '-p:Deterministic=true',
        '-o', "$Out\engine"
    )
}
else {
    Copy-Item $EngineExe "$Out\engine\oldwolf.exe" -Force
}

Copy-Item $ProfileJson "$Out\engine\profile.json" -Force

if (-not [string]::IsNullOrWhiteSpace($ListsDir) -and (Test-Path $ListsDir)) {
    Copy-Item "$ListsDir\*" "$Out\engine\lists\" -Recurse -Force
}

# The trainer (F4), used only when the player switches it on.
Copy-Item "$PSScriptRoot\Templates\trainer" "$Out\engine\trainer" -Recurse -Force
if (-not (Test-Path "$Out\engine\trainer\shvi\shvi_core.dll")) { throw 'the trainer is missing in the package' }
# The list of the preparation has to be the one the engine holds (world.z: 4 bytes of length, then zlib).
$worldList = Join-Path $PSScriptRoot '..\crates\oldwolf\src\direct\graphics\world.z'
$packed = [IO.File]::ReadAllBytes($worldList)
$inflate = [IO.Compression.ZLibStream]::new([IO.MemoryStream]::new($packed, 4, $packed.Length - 4), [IO.Compression.CompressionMode]::Decompress)
$inEngine = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($inflate))
if ($inEngine -ne (Get-FileHash "$Out\engine\lists\graphics.bin" -Algorithm SHA256).Hash) { throw 'lists\graphics.bin is not the list of this engine' }

if (-not (Test-Path "$Out\engine\trainer\kerosene\ViceHook.dll")) { throw 'Kerosene is missing in the package' }

foreach ($doc in @('LICENSE', 'THIRD_PARTY_NOTICES.txt')) {
    $p = Join-Path $PSScriptRoot $doc
    if (Test-Path $p) { Copy-Item $p "$Out\$doc" -Force }
}

# Remove any stray PDBs or accidental data\ / engine\oldwolf-title\ directories (never ship player data/saves).
Get-ChildItem $Out -Recurse -Filter '*.pdb' -ErrorAction SilentlyContinue | Remove-Item -Force
if (Test-Path "$Out\data") { Remove-Item "$Out\data" -Recurse -Force }
if (Test-Path "$Out\engine\oldwolf-title") { Remove-Item "$Out\engine\oldwolf-title" -Recurse -Force }

# Write goldwolf-files.txt manifest of every shipped file (UTF-8 without BOM, excluding data\ and engine\oldwolf-title\).
$manifestPath = Join-Path $Out 'goldwolf-files.txt'
$shipped = @(Get-ChildItem $Out -Recurse -File | ForEach-Object {
    $_.FullName.Substring($Out.Length + 1).Replace('\', '/')
} | Where-Object {
    $_ -ne 'goldwolf-files.txt' `
    -and -not $_.StartsWith('data/', [StringComparison]::OrdinalIgnoreCase) `
    -and -not $_.StartsWith('engine/oldwolf-title/', [StringComparison]::OrdinalIgnoreCase)
} | Sort-Object)
$shipped += 'goldwolf-files.txt'
[IO.File]::WriteAllText($manifestPath, (($shipped | Sort-Object) -join "`n") + "`n", (New-Object Text.UTF8Encoding($false)))

# Fast case-insensitive ASCII + UTF-16LE scan to refuse shipping this PC's Windows user name.
$userName = Split-Path $env:USERPROFILE -Leaf
$leaks = foreach ($f in Get-ChildItem $Out -Recurse -File) {
    $bytes = [IO.File]::ReadAllBytes($f.FullName)
    $asciiHit = [Text.Encoding]::Latin1.GetString($bytes).IndexOf($userName, [StringComparison]::OrdinalIgnoreCase) -ge 0
    $utf16Even = [Text.Encoding]::Unicode.GetString($bytes, 0, $bytes.Length - ($bytes.Length % 2)).IndexOf($userName, [StringComparison]::OrdinalIgnoreCase) -ge 0
    $utf16Odd = ($bytes.Length -gt 2) -and ([Text.Encoding]::Unicode.GetString($bytes, 1, ($bytes.Length - 1) - (($bytes.Length - 1) % 2)).IndexOf($userName, [StringComparison]::OrdinalIgnoreCase) -ge 0)
    if ($asciiHit -or $utf16Even -or $utf16Odd) {
        $f.FullName.Substring($Out.Length + 1)
    }
}
if ($leaks) { throw "user name found in: $($leaks -join ', ') (nothing zipped)" }
Write-Host "name scan: clean"
Write-Host "version: $buildVersion"
Write-Host "package: $Out"

# Always build GoldWolf-win-x64.zip beside $Out (without data\), print size and SHA-256.
$outParent = Split-Path $Out -Parent
$zipPath = Join-Path $outParent 'GoldWolf-win-x64.zip'
if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
Compress-Archive -Path "$Out\*" -DestinationPath $zipPath
$zipInfo = Get-Item $zipPath
$zipSha = (Get-FileHash -Path $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
Write-Host "zip: $zipPath"
Write-Host "zip size: $($zipInfo.Length) bytes ($([Math]::Round($zipInfo.Length / 1MB, 2)) MB)"
Write-Host "zip sha256: $zipSha"
