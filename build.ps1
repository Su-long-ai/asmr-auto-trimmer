param([string]$Version = "0.7.8", [switch]$LocalPreview)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Dist = Join-Path $Root "dist"
$Runtime = Join-Path $Root "runtime"
$Launcher = Join-Path $Root "launcher\Program.cs"
$LauncherManifest = Join-Path $Root "launcher\app.manifest"
if (-not (Test-Path -LiteralPath $LauncherManifest)) { throw "Launcher manifest not found." }
if ((Get-Content -LiteralPath (Join-Path $Runtime "VERSION") -Raw).Trim() -ne $Version) { throw "Runtime VERSION and requested launcher version must match." }
if (-not (Select-String -LiteralPath $Launcher -SimpleMatch ('const string AppVersion = "' + $Version + '";') -Quiet)) { throw "Launcher version mismatch." }
if ((Test-Path -LiteralPath $Dist) -and @(Get-ChildItem -LiteralPath $Dist -Force).Count -ne 0) { throw "dist is not empty. Preserve or move the previous artifacts before rebuilding." }
New-Item -ItemType Directory -Force -Path $Dist | Out-Null
$exeName = if ($LocalPreview) { "ASMR-Auto-Trimmer-v$Version-multi-preview.exe" } else { "ASMR-Auto-Trimmer-v$Version.exe" }
$Exe = Join-Path $Dist $exeName
$defines = @()
if ($LocalPreview) { $defines += "/define:LOCAL_PREVIEW" }
$RuntimeZip = Join-Path $Dist "runtime-v$Version.zip"
$Index = Join-Path $Dist "runtime.identity.tsv"
$cscCandidates = @("$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe", "$env:WINDIR\Microsoft.NET\Framework\v4.0.30319\csc.exe")
$csc = $cscCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $csc) { throw "C# compiler (csc.exe) not found." }
# Only tracked runtime files from a clean/staged checkout. Local environments,
# untracked downloads, cache files and research data cannot enter the archive.
$payload = @(& git -C $Root ls-files --cached -- runtime | Sort-Object -Unique)
if ($LASTEXITCODE -ne 0 -or $payload.Count -eq 0) { throw "Unable to enumerate tracked runtime payload." }
$files = [ordered]@{}
$lines = [Collections.Generic.List[string]]::new()
$lines.Add("VERSION`t$Version")
foreach ($rel in $payload) {
    if (-not $rel.StartsWith("runtime/")) { throw "Unexpected payload path." }
    $inside = $rel.Substring(8)
    if ($inside -eq "runtime.identity.tsv" -or $inside.Contains("\") -or $inside.Contains(":") -or ($inside.Split('/') -contains '..')) { throw "Unsafe payload member." }
    $src = Join-Path $Root ($rel.Replace("/", "\"))
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) { throw "Missing tracked runtime file: $rel" }
    $files.Add($inside,$src)
    $digest = (Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash.ToLowerInvariant()
    $lines.Add("$digest`t$inside")
}
[IO.File]::WriteAllText($Index,($lines -join "`n")+"`n",[Text.UTF8Encoding]::new($false))
$files.Add("runtime.identity.tsv",$Index)
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [IO.Compression.ZipFile]::Open($RuntimeZip,[IO.Compression.ZipArchiveMode]::Create)
try {
    foreach ($name in $files.Keys) {
        [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive,[string]$files[$name],[string]$name,[IO.Compression.CompressionLevel]::Optimal) | Out-Null
    }
} finally { $archive.Dispose() }
& $csc @defines /nologo /target:winexe /optimize+ /platform:anycpu /reference:System.dll /reference:System.Core.dll /reference:System.Drawing.dll /reference:System.Windows.Forms.dll /reference:System.IO.Compression.dll /reference:System.IO.Compression.FileSystem.dll "/win32manifest:$LauncherManifest" "/resource:$Index,ASMRRuntimeIdentity" /out:$Exe $Launcher
if ($LASTEXITCODE -ne 0) { throw "Launcher compilation failed." }
$exeHash = (Get-FileHash -LiteralPath $Exe -Algorithm SHA256).Hash.ToLowerInvariant()
$zipHash = (Get-FileHash -LiteralPath $RuntimeZip -Algorithm SHA256).Hash.ToLowerInvariant()
@"
ASMR Auto Trimmer v$Version
$exeName  SHA256 $exeHash
runtime-v$Version.zip            SHA256 $zipHash
"@ | Set-Content -Encoding UTF8 (Join-Path $Dist "SHA256SUMS.txt")
Get-ChildItem $Dist | Select-Object Name,Length,LastWriteTime
