param([string]$Version = "0.1.0")

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Dist = Join-Path $Root "dist"
$Runtime = Join-Path $Root "runtime"
$Launcher = Join-Path $Root "launcher\Program.cs"
$Exe = Join-Path $Dist "ASMR-Auto-Trimmer-v$Version.exe"
$RuntimeZip = Join-Path $Dist "runtime-v$Version.zip"

Remove-Item $Dist -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem $Runtime -Directory -Filter __pycache__ -Recurse -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $Dist | Out-Null

$cscCandidates = @(
    "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe",
    "$env:WINDIR\Microsoft.NET\Framework\v4.0.30319\csc.exe"
)
$csc = $cscCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $csc) { throw "C# compiler (csc.exe) not found." }

& $csc /nologo /target:winexe /optimize+ /platform:anycpu /reference:System.dll /reference:System.Core.dll /reference:System.Drawing.dll /reference:System.Windows.Forms.dll /reference:System.IO.Compression.dll /reference:System.IO.Compression.FileSystem.dll /out:$Exe $Launcher
if ($LASTEXITCODE -ne 0) { throw "Launcher compilation failed." }

if (Test-Path $RuntimeZip) { Remove-Item $RuntimeZip -Force }
Compress-Archive -Path (Join-Path $Runtime "*") -DestinationPath $RuntimeZip -CompressionLevel Optimal

$exeHash = (Get-FileHash $Exe -Algorithm SHA256).Hash.ToLowerInvariant()
$zipHash = (Get-FileHash $RuntimeZip -Algorithm SHA256).Hash.ToLowerInvariant()
@"
ASMR Auto Trimmer v$Version
ASMR-Auto-Trimmer-v$Version.exe  SHA256 $exeHash
runtime-v$Version.zip            SHA256 $zipHash
"@ | Set-Content -Encoding UTF8 (Join-Path $Dist "SHA256SUMS.txt")

Get-ChildItem $Dist | Select-Object Name,Length,LastWriteTime
