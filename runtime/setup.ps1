param([switch]$Force)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Version = "0.8.0"
$Ready = Join-Path $Root ".ready-v$Version"
$Tools = Join-Path $Root "tools"
$Uv = Join-Path $Tools "uv.exe"
$Venv = Join-Path $Root ".venv"
$Python = Join-Path $Venv "Scripts\python.exe"
$Vendor = Join-Path $Root "vendor"
$M2dDir = Join-Path $Vendor "m2d"
$ModelRoot = Join-Path $Root "models\m2d_clap_2025"
$ModelDir = Join-Path $ModelRoot "m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025"
$Weight = Join-Path $ModelDir "checkpoint-30.pth"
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
        # the setup process; existing managed Python installations remain reusable.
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
    if(Test-Path -LiteralPath $Destination){throw "Existing source directory is not the pinned revision; refusing to overwrite $Destination"}
    Move-Item -LiteralPath $root.FullName -Destination $Destination
    Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
}

if ((Test-Path -LiteralPath $Ready) -and -not $Force -and (Test-Path -LiteralPath $Python) -and (Test-Path -LiteralPath $RuntimeTorchScript)) {
    & $Python (Join-Path $Root "verify_install.py") --check-trace $RuntimeTorchScript
    if($LASTEXITCODE -eq 0){Say "Runtime is already ready.";exit 0}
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
    throw "v0.8.0 requires an NVIDIA CUDA-capable GPU."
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

Say "Installing validated CUDA PyTorch 2.13.0..."
& $Uv pip install --no-cache --python $Python "torch==2.13.0+cu126" --index-url https://download.pytorch.org/whl/cu126
if ($LASTEXITCODE -ne 0) { throw "Pinned CUDA PyTorch installation failed" }

Say "Installing Core dependencies..."
& $Uv pip install --no-cache --python $Python -r (Join-Path $Root "requirements-core.txt")
if ($LASTEXITCODE -ne 0) { throw "Core dependency installation failed" }

$TraceReceipt = [IO.Path]::ChangeExtension($RuntimeTorchScript,".receipt.json")
$TraceReady = $false
if ((Test-Path -LiteralPath $RuntimeTorchScript -PathType Leaf) -and (Test-Path -LiteralPath $TraceReceipt -PathType Leaf)) {
    & $Python (Join-Path $Root "verify_install.py") --check-trace $RuntimeTorchScript
    $TraceReady = ($LASTEXITCODE -eq 0)
}
$OwnedWeightMarker = Join-Path $ModelDir ".setup-owned-pinned-checkpoint"
$Build = Join-Path $Root (".m2d-builder-"+[Guid]::NewGuid().ToString("N"))
if (-not $TraceReady) {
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

    $ExpectedWeightBytes=1694677655
    $ExpectedWeightHash="238521603c04862ab151cdd80980b591cb36ebe844d43203992fac9ef085c8a1"
    $WeightOk=(Test-Path -LiteralPath $Weight -PathType Leaf) -and ((Get-Item -LiteralPath $Weight).Length -eq $ExpectedWeightBytes) -and ((Get-FileHash -LiteralPath $Weight -Algorithm SHA256).Hash.ToLowerInvariant() -eq $ExpectedWeightHash)
    if (-not $WeightOk) {
        if (Test-Path -LiteralPath $Weight) { throw "Existing M2D source checkpoint is invalid; refusing to overwrite it." }
        Say "Downloading pinned original M2D checkpoint only for one-time trace compilation..."
        $zip=Join-Path $Tools "m2d_clap_2025.zip"
        Download "https://github.com/nttcslab/m2d/releases/download/v0.5.0/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025.zip" $zip
        $stage=Join-Path $Root (".m2d-source-stage-"+[Guid]::NewGuid().ToString("N"))
        Expand-Archive -LiteralPath $zip -DestinationPath $stage
        $candidate=@(Get-ChildItem -LiteralPath $stage -Recurse -File -Filter "checkpoint-30.pth")
        if($candidate.Count -ne 1 -or $candidate[0].Length -ne $ExpectedWeightBytes -or (Get-FileHash -LiteralPath $candidate[0].FullName -Algorithm SHA256).Hash.ToLowerInvariant() -ne $ExpectedWeightHash){throw "Pinned original checkpoint digest mismatch"}
        New-Item -ItemType Directory -Force -Path $ModelDir|Out-Null
        Move-Item -LiteralPath $candidate[0].FullName -Destination $Weight
        Set-Content -LiteralPath $OwnedWeightMarker -Encoding ASCII -Value $ExpectedWeightHash
        if((Resolve-Path -LiteralPath $stage).Path.StartsWith((Resolve-Path -LiteralPath $Root).Path+"\.m2d-source-stage-",[StringComparison]::OrdinalIgnoreCase)){Remove-Item -LiteralPath $stage -Recurse -Force}
        Remove-Item -LiteralPath $zip -Force
    }
    Say "Installing one-time M2D compiler dependencies outside runtime Python..."
    New-Item -ItemType Directory -Force -Path $Build|Out-Null
    & $Uv pip install --no-cache --python $Python --target $Build --no-deps "torchvision==0.28.0+cu126" --index-url https://download.pytorch.org/whl/cu126
    if($LASTEXITCODE -ne 0){throw "M2D compiler torchvision install failed"}
    & $Uv pip install --no-cache --python $Python --target $Build --no-deps -r (Join-Path $Root "requirements-m2d-build.txt")
    if($LASTEXITCODE -ne 0){throw "M2D compiler dependencies failed"}
    $oldPyPath=$env:PYTHONPATH
    try {
        $env:PYTHONPATH=$Build
        & $Python (Join-Path $Root "prepare_m2d_runtime_checkpoint.py") --source $Weight --m2d-repo $M2dDir --torchscript-output $RuntimeTorchScript --force
        if($LASTEXITCODE -ne 0){throw "Exact M2D trace compilation failed"}
    } finally { $env:PYTHONPATH=$oldPyPath }
    & $Python (Join-Path $Root "verify_install.py") --check-trace $RuntimeTorchScript
    if($LASTEXITCODE -ne 0){throw "Trace receipt verification failed"}
}
# No Whisper, CLAP, VoiceCLAP, VocalBurst, AudioSetFit or other legacy model prefetch.
Say "Verifying lean NextGen from exact trace..."
$env:ASMR_PYTHON=$Python
$env:ASMR_MODEL_ROOT=Join-Path $Root "models"
$env:ASMR_M2D_TORCHSCRIPT=$RuntimeTorchScript
& $Python (Join-Path $Root "verify_install.py")
if($LASTEXITCODE -ne 0){throw "Lean runtime verification failed"}
# Retire only the exact source checkpoint owned by this setup invocation/history;
# never remove an externally reused model or a directory junction.
if((Test-Path -LiteralPath $OwnedWeightMarker -PathType Leaf) -and (Test-Path -LiteralPath $Weight -PathType Leaf)) {
    $resolvedRoot=(Resolve-Path -LiteralPath $Root).Path
    $resolvedWeight=(Resolve-Path -LiteralPath $Weight).Path
    $expectedPath=Join-Path $resolvedRoot "models\m2d_clap_2025\m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025\checkpoint-30.pth"
    $chain=@($Weight,$ModelDir,$ModelRoot,(Join-Path $Root "models"),$Root)
    $redirected=@($chain|Where-Object { (Get-Item -LiteralPath $_ -Force).Attributes -band [IO.FileAttributes]::ReparsePoint }).Count -ne 0
    if(-not $redirected -and $resolvedWeight -eq $expectedPath -and (Get-Content -LiteralPath $OwnedWeightMarker -Raw).Trim() -eq "238521603c04862ab151cdd80980b591cb36ebe844d43203992fac9ef085c8a1" -and (Get-FileHash -LiteralPath $Weight -Algorithm SHA256).Hash.ToLowerInvariant() -eq "238521603c04862ab151cdd80980b591cb36ebe844d43203992fac9ef085c8a1") {
        Remove-Item -LiteralPath $Weight -Force
        Remove-Item -LiteralPath $OwnedWeightMarker -Force
    }
}
if(Test-Path -LiteralPath $Build -PathType Container){
    $actual=(Resolve-Path -LiteralPath $Build).Path
    $expected=Join-Path (Resolve-Path -LiteralPath $Root).Path (Split-Path -Leaf $Build)
    if($actual -eq $expected -and -not ((Get-Item -LiteralPath $Build -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)){Remove-Item -LiteralPath $Build -Recurse -Force}
}
Set-Content -Encoding ASCII -Path $Ready -Value ("ready " + (Get-Date -Format o))
Say "Runtime v$Version is ready."
