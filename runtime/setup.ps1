param([switch]$Force)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Version = "0.7.4"
$Ready = Join-Path $Root ".ready-v$Version"
$Tools = Join-Path $Root "tools"
$Uv = Join-Path $Tools "uv.exe"
$Venv = Join-Path $Root ".venv"
$Python = Join-Path $Venv "Scripts\python.exe"
$Vendor = Join-Path $Root "vendor"
$M2dDir = Join-Path $Vendor "m2d"
$AudioSetFitDir = Join-Path $Vendor "audiosetfit"
$ModelRoot = Join-Path $Root "models\m2d_clap_2025"
$ModelDir = Join-Path $ModelRoot "m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025"
$Weight = Join-Path $ModelDir "checkpoint-30.pth"
$RuntimeWeight = Join-Path $ModelDir "checkpoint-30.runtime-backbone.pth"
$RuntimeTorchScript = Join-Path $ModelDir "checkpoint-30.runtime-m2d.ts"

function Say($Text) { Write-Host "[setup] $Text" }
function Download($Url,$OutFile) {
    Say "Downloading $Url (resumable)"
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $OutFile) | Out-Null
    $Part = "$OutFile.part"
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -L --fail --retry 3 --retry-delay 2 -C - -o $Part $Url
        if ($LASTEXITCODE -eq 33) {
            Say "Server rejected resume; restarting this file."
            Remove-Item $Part -Force -ErrorAction SilentlyContinue
            & curl.exe -L --fail --retry 3 --retry-delay 2 -o $Part $Url
        }
        if ($LASTEXITCODE -ne 0) { throw "Download failed: $Url" }
        Move-Item $Part $OutFile -Force
    } else {
        # Fallback has no byte-range resume, but the launcher can still stop/restart
        # the setup process and uv/HuggingFace caches remain reusable.
        $wc = New-Object System.Net.WebClient
        $wc.Headers.Add("User-Agent","ASMR-Auto-Trimmer/$Version")
        $wc.DownloadFile($Url,$Part)
        Move-Item $Part $OutFile -Force
    }
}
function ExpandSingleRoot($Zip,$Destination) {
    $tmp = Join-Path $env:TEMP ("asmr-expand-" + [guid]::NewGuid().ToString("N"))
    Expand-Archive -LiteralPath $Zip -DestinationPath $tmp -Force
    $root = Get-ChildItem $tmp -Directory | Select-Object -First 1
    if (-not $root) { throw "Unexpected archive layout: $Zip" }
    Remove-Item $Destination -Recurse -Force -ErrorAction SilentlyContinue
    Move-Item $root.FullName $Destination
    Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
}

if ((Test-Path $Ready) -and -not $Force) {
    Say "Runtime is already ready."
    exit 0
}
if (-not (Get-Command ffmpeg.exe -ErrorAction SilentlyContinue) -or
    -not (Get-Command ffprobe.exe -ErrorAction SilentlyContinue)) {
    if (Get-Command winget.exe -ErrorAction SilentlyContinue) {
        Say "FFmpeg not found; installing Gyan.FFmpeg..."
        & winget.exe install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
        if ($LASTEXITCODE -ne 0) { throw "FFmpeg installation failed" }
        $machine=[Environment]::GetEnvironmentVariable("Path","Machine")
        $user=[Environment]::GetEnvironmentVariable("Path","User")
        $env:Path="$machine;$user;$env:Path"
    } else {
        throw "FFmpeg/ffprobe are required and winget is unavailable."
    }
}
if (-not (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue)) {
    throw "v0.7.4 requires an NVIDIA CUDA-capable GPU."
}
& nvidia-smi.exe -L *> $null
if ($LASTEXITCODE -ne 0) { throw "NVIDIA GPU/driver is not available." }

New-Item -ItemType Directory -Force -Path $Tools,$Vendor,$ModelRoot | Out-Null
if (-not (Test-Path $Uv)) {
    $zip=Join-Path $env:TEMP "asmr-auto-trimmer-uv.zip"
    $tmp=Join-Path $env:TEMP "asmr-auto-trimmer-uv"
    Download "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" $zip
    Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
    Expand-Archive -LiteralPath $zip -DestinationPath $tmp -Force
    $found=Get-ChildItem $tmp -Recurse -Filter uv.exe | Select-Object -First 1
    if (-not $found) { throw "uv.exe missing from archive" }
    Copy-Item $found.FullName $Uv -Force
    Remove-Item $zip -Force -ErrorAction SilentlyContinue
    Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
}

Say "Ensuring managed Python 3.11.18..."
& $Uv python install 3.11.18
if ($LASTEXITCODE -ne 0) { throw "uv Python install failed" }
if (-not (Test-Path $Python)) {
    & $Uv venv --python 3.11.18 $Venv
    if ($LASTEXITCODE -ne 0) { throw "uv venv failed" }
}

Say "Installing validated CUDA PyTorch 2.13.0 + torchvision 0.28.0..."
& $Uv pip install --python $Python "torch==2.13.0+cu126" "torchvision==0.28.0+cu126" --index-url https://download.pytorch.org/whl/cu126
if ($LASTEXITCODE -ne 0) { throw "Pinned CUDA PyTorch installation failed" }

Say "Installing Core dependencies..."
& $Uv pip install --python $Python -r (Join-Path $Root "requirements-core.txt")
if ($LASTEXITCODE -ne 0) { throw "Core dependency installation failed" }

$M2dRevision = "3d0c4de9447c404a8d3f9f37e04f53bc902e09b3"
$M2dRevisionMarker = Join-Path $M2dDir ".asmr_source_revision"
$M2dPortable = Join-Path $M2dDir "examples\portable_m2d.py"
$M2dSourceOk = (Test-Path $M2dPortable) -and (Test-Path $M2dRevisionMarker) -and
    ((Get-Content -LiteralPath $M2dRevisionMarker -Raw).Trim() -eq $M2dRevision)
if (-not $M2dSourceOk) {
    Say "Installing pinned M2D source $M2dRevision..."
    $zip=Join-Path $env:TEMP "asmr-m2d-$M2dRevision.zip"
    Download "https://github.com/nttcslab/m2d/archive/$M2dRevision.zip" $zip
    ExpandSingleRoot $zip $M2dDir
    Set-Content -LiteralPath $M2dRevisionMarker -Encoding ASCII -NoNewline -Value $M2dRevision
    Remove-Item $zip -Force -ErrorAction SilentlyContinue
}
# PyTorch 2.6+ defaults torch.load(..., weights_only=True). The trusted pinned
# M2D checkpoint includes argparse.Namespace metadata, so keep legacy loading.
$M2dLoaderFiles = @(
    (Join-Path $M2dDir "examples\portable_m2d.py"),
    (Join-Path $M2dDir "m2d\runtime_audio.py")
)
foreach ($LoaderFile in $M2dLoaderFiles) {
    if (Test-Path $LoaderFile) {
        $LoaderText = Get-Content -LiteralPath $LoaderFile -Raw
        $LoaderText = $LoaderText.Replace(
            "torch.load(weight_file, map_location='cpu')",
            "torch.load(weight_file, map_location='cpu', weights_only=False)"
        )
        Set-Content -LiteralPath $LoaderFile -Encoding UTF8 -NoNewline -Value $LoaderText
    }
}

$AudioSetFitRevision = "85dd7e5ab2f4e912cd5a3dec8e4a510b3cf8a1f3"
$AudioSetFitRevisionMarker = Join-Path $AudioSetFitDir ".asmr_source_revision"
$AudioSetFitSourceOk = (Test-Path (Join-Path $AudioSetFitDir "src")) -and
    (Test-Path $AudioSetFitRevisionMarker) -and
    ((Get-Content -LiteralPath $AudioSetFitRevisionMarker -Raw).Trim() -eq $AudioSetFitRevision)
if (-not $AudioSetFitSourceOk) {
    Say "Installing pinned AudioSetFit source $AudioSetFitRevision..."
    $zip=Join-Path $env:TEMP "asmr-audiosetfit-$AudioSetFitRevision.zip"
    Download "https://github.com/iljab/audiosetfit/archive/$AudioSetFitRevision.zip" $zip
    ExpandSingleRoot $zip $AudioSetFitDir
    Set-Content -LiteralPath $AudioSetFitRevisionMarker -Encoding ASCII -NoNewline -Value $AudioSetFitRevision
    Remove-Item $zip -Force -ErrorAction SilentlyContinue
}
& $Uv pip install --python $Python -e $AudioSetFitDir
if ($LASTEXITCODE -ne 0) { throw "AudioSetFit install failed" }

$ExpectedWeightBytes = 1694677655
$WeightOk = (Test-Path $Weight) -and ((Get-Item $Weight).Length -eq $ExpectedWeightBytes)
if (-not $WeightOk) {
    Say "Installing M2D-CLAP-2025 checkpoint..."
    $zip=Join-Path $env:TEMP "m2d_clap_2025.zip"
    if (-not (Test-Path $zip) -or (Get-Item $zip).Length -lt 1000000000) {
        Download "https://github.com/nttcslab/m2d/releases/download/v0.5.0/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025.zip" $zip
    } else {
        Say "Reusing previously downloaded M2D-CLAP archive."
    }
    Remove-Item $ModelDir -Recurse -Force -ErrorAction SilentlyContinue
    Expand-Archive -LiteralPath $zip -DestinationPath $ModelRoot -Force
    $WeightOk = (Test-Path $Weight) -and ((Get-Item $Weight).Length -eq $ExpectedWeightBytes)
    if (-not $WeightOk) { throw "M2D checkpoint install failed or was incomplete" }
    Remove-Item $zip -Force -ErrorAction SilentlyContinue
}

$RuntimeWeightOk = (Test-Path $RuntimeWeight) -and ((Get-Item $RuntimeWeight).Length -gt 100000000) -and
    ((Get-Item $RuntimeWeight).LastWriteTimeUtc -ge (Get-Item $Weight).LastWriteTimeUtc)
$RuntimeTorchScriptOk = (Test-Path $RuntimeTorchScript) -and ((Get-Item $RuntimeTorchScript).Length -gt 100000000) -and
    ((Get-Item $RuntimeTorchScript).LastWriteTimeUtc -ge (Get-Item $Weight).LastWriteTimeUtc)
if (-not ($RuntimeWeightOk -and $RuntimeTorchScriptOk)) {
    Say "Preparing optimized M2D runtime artifacts (one-time, no extra download)..."
    & $Python (Join-Path $Root "prepare_m2d_runtime_checkpoint.py") `
        --source $Weight --output $RuntimeWeight --m2d-repo $M2dDir `
        --torchscript-output $RuntimeTorchScript
    if ($LASTEXITCODE -ne 0) { throw "M2D runtime artifact preparation failed" }
}

Say "Downloading pinned model snapshots..."
& $Python (Join-Path $Root "prefetch_models.py")
if ($LASTEXITCODE -ne 0) { throw "Model prefetch failed" }

Say "Verifying installation..."
$env:ASMR_PYTHON=$Python
$env:ASMR_V9_PYTHON=$Python
$env:ASMR_V10_PYTHON=$Python
& $Python (Join-Path $Root "verify_install.py")
if ($LASTEXITCODE -ne 0) { throw "Runtime verification failed" }

Set-Content -Encoding ASCII -Path $Ready -Value ("ready " + (Get-Date -Format o))
Say "Runtime v$Version is ready."
