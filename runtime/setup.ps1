param([switch]$Force)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Version = "0.2.0"
$Ready = Join-Path $Root ".ready-v$Version"
$Tools = Join-Path $Root "tools"
$Uv = Join-Path $Tools "uv.exe"
$Venv = Join-Path $Root ".venv"
$Python = Join-Path $Venv "Scripts\python.exe"
$ThirdParty = Join-Path $Root "third_party"
$M2dDir = Join-Path $ThirdParty "m2d"
$External = Join-Path $Root "external\m2d_clap_2025"
$WeightDir = Join-Path $External "m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025"
$Weight = Join-Path $WeightDir "checkpoint-30.pth"

function Say($Text) { Write-Host "[setup] $Text" }

function Download($Url, $OutFile) {
    Say "Downloading $Url"
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $OutFile) | Out-Null
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -L --fail --retry 3 --retry-delay 2 -o $OutFile $Url
        if ($LASTEXITCODE -ne 0) { throw "Download failed: $Url" }
    } else {
        $wc = New-Object System.Net.WebClient
        $wc.Headers.Add("User-Agent", "ASMR-Auto-Trimmer/$Version")
        $wc.DownloadFile($Url, $OutFile)
    }
}

if ((Test-Path $Ready) -and -not $Force) {
    Say "Runtime is already ready."
    exit 0
}

New-Item -ItemType Directory -Force -Path $Tools, $ThirdParty, $External | Out-Null

if (-not (Test-Path $Uv)) {
    $uvZip = Join-Path $env:TEMP "asmr-auto-trimmer-uv.zip"
    Download "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" $uvZip
    $uvTmp = Join-Path $env:TEMP "asmr-auto-trimmer-uv"
    Remove-Item $uvTmp -Recurse -Force -ErrorAction SilentlyContinue
    Expand-Archive -Path $uvZip -DestinationPath $uvTmp -Force
    $found = Get-ChildItem $uvTmp -Recurse -Filter uv.exe | Select-Object -First 1
    if (-not $found) { throw "uv.exe was not found in downloaded archive." }
    Copy-Item $found.FullName $Uv -Force
    Remove-Item $uvZip -Force -ErrorAction SilentlyContinue
    Remove-Item $uvTmp -Recurse -Force -ErrorAction SilentlyContinue
}

Say "Ensuring managed Python 3.11..."
& $Uv python install 3.11
if ($LASTEXITCODE -ne 0) { throw "uv python install failed" }

if (-not (Test-Path $Python)) {
    Say "Creating virtual environment..."
    & $Uv venv --python 3.11 $Venv
    if ($LASTEXITCODE -ne 0) { throw "uv venv failed" }
}

$hasNvidia = $false
if (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue) {
    & nvidia-smi.exe -L *> $null
    if ($LASTEXITCODE -eq 0) { $hasNvidia = $true }
}

if ($hasNvidia) {
    Say "NVIDIA GPU detected. Installing PyTorch CUDA 12.6 build..."
    & $Uv pip install --python $Python torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
    if ($LASTEXITCODE -ne 0) {
        Say "CUDA wheel installation failed; falling back to CPU wheels."
        & $Uv pip install --python $Python torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
        if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed" }
    }
} else {
    Say "No NVIDIA GPU detected. Installing CPU PyTorch (functional but slower)..."
    & $Uv pip install --python $Python torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed" }
}

Say "Installing reproducible runtime dependencies..."
& $Uv pip install --python $Python "numpy==1.26.4" "joblib==1.5.3" "scikit-learn==1.9.0" "timm==1.0.31" "nnAudio==0.3.4" "funasr==1.4.1" "modelscope==1.39.0" "einops" "imageio-ffmpeg" "sentencepiece" "transformers==5.2.0" "librosa==0.10.1" "soundfile>=0.12"
if ($LASTEXITCODE -ne 0) { throw "Python dependency installation failed" }

if (-not (Test-Path (Join-Path $M2dDir "examples\portable_m2d.py"))) {
    Say "Downloading official M2D source..."
    $m2dZip = Join-Path $env:TEMP "asmr-auto-trimmer-m2d-master.zip"
    $m2dTmp = Join-Path $env:TEMP "asmr-auto-trimmer-m2d"
    Download "https://github.com/nttcslab/m2d/archive/refs/tags/v0.5.0.zip" $m2dZip
    Remove-Item $m2dTmp -Recurse -Force -ErrorAction SilentlyContinue
    Expand-Archive -Path $m2dZip -DestinationPath $m2dTmp -Force
    Remove-Item $M2dDir -Recurse -Force -ErrorAction SilentlyContinue
    $src = Get-ChildItem $m2dTmp -Directory | Select-Object -First 1
    if (-not $src) { throw "M2D archive layout was unexpected." }
    Move-Item $src.FullName $M2dDir
    Remove-Item $m2dZip -Force -ErrorAction SilentlyContinue
    Remove-Item $m2dTmp -Recurse -Force -ErrorAction SilentlyContinue
}

if (-not (Test-Path $Weight)) {
    Say "Downloading official M2D-CLAP-2025 weights (~1.36 GiB)..."
    $weightZip = Join-Path $env:TEMP "m2d_clap_2025.zip"
    Download "https://github.com/nttcslab/m2d/releases/download/v0.5.0/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025.zip" $weightZip
    New-Item -ItemType Directory -Force -Path $External | Out-Null
    Expand-Archive -Path $weightZip -DestinationPath $External -Force
    Remove-Item $weightZip -Force -ErrorAction SilentlyContinue
    if (-not (Test-Path $Weight)) {
        throw "M2D checkpoint not found after extraction: $Weight"
    }
}

Say "Warming up imports..."
& $Python -c "import torch, numpy, sklearn, joblib, timm, nnAudio, funasr, modelscope, imageio_ffmpeg, librosa, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"
if ($LASTEXITCODE -ne 0) { throw "Runtime import test failed" }

Say "Preparing official LAION CLAP model used by the V9 stereo preference veto..."
& $Python -c "from transformers import ClapProcessor, ClapModel; m='laion/clap-htsat-unfused'; ClapProcessor.from_pretrained(m); ClapModel.from_pretrained(m); print('LAION CLAP ready')"
if ($LASTEXITCODE -ne 0) { throw "LAION CLAP model setup failed" }

@"
ASMR Auto Trimmer runtime $Version
Installed: $(Get-Date -Format o)
M2D source: https://github.com/nttcslab/m2d
M2D weights: v0.5.0 official release
LAION CLAP: laion/clap-htsat-unfused downloaded from Hugging Face
SenseVoice: downloaded on first actual inference by FunASR/ModelScope
"@ | Set-Content -Encoding UTF8 $Ready

Say "Ready."
