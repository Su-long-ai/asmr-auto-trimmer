param([switch]$Force)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Uv = Join-Path $Root "tools\uv.exe"
$Repo = Join-Path $Root "vendor\PretrainedSED"
$CheckpointDir = Join-Path $Root "models\atst"
$Checkpoint = Join-Path $CheckpointDir "ATST-F_strong_1.pt"
$Ready = Join-Path $Root ".precise-ready"
$CheckpointUrl = "https://github.com/fschmid56/PretrainedSED/releases/download/v0.0.1/ATST-F_strong_1.pt"
$ExpectedBytes = 344480550
$ExpectedSha256 = "fbf2577958e3648d55ee8cea7e0e5260c4505fb0c13964e1ec81bc367cee5eda"

function Say($Text) { Write-Host "[precise] $Text" }

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Managed runtime is not ready. Run the normal ASMR Auto Trimmer setup first."
}
if (-not (Test-Path -LiteralPath $Uv -PathType Leaf)) {
    throw "uv.exe is missing. Run the normal ASMR Auto Trimmer setup first."
}
if (-not (Test-Path -LiteralPath (Join-Path $Repo "LICENSE") -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $Repo "models\atstframe\ATSTF_wrapper.py") -PathType Leaf)) {
    throw "Vendored PretrainedSED ATST runtime is missing or incomplete."
}

# The precise path only needs torchaudio's spectrogram transforms. Keep it out
# of the normal setup and install it here without allowing pip to alter the
# validated torch build.
$taOk = $false
& $Python -c "import torchaudio; from torchaudio.transforms import AmplitudeToDB, MelSpectrogram; print(torchaudio.__version__)" *> $null
if ($LASTEXITCODE -eq 0) { $taOk = $true }
if (-not $taOk) {
    Say "Installing optional torchaudio transforms (no torch dependency changes)..."
    & $Uv pip install --python $Python --no-deps "torchaudio==2.11.0+cpu" --index-url "https://download.pytorch.org/whl/cpu"
    if ($LASTEXITCODE -ne 0) { throw "Optional torchaudio installation failed." }
}

function Test-Checkpoint {
    if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) { return $false }
    if ((Get-Item -LiteralPath $Checkpoint).Length -ne $ExpectedBytes) { return $false }
    $hash=(Get-FileHash -LiteralPath $Checkpoint -Algorithm SHA256).Hash.ToLowerInvariant()
    return ($hash -eq $ExpectedSha256)
}

if ($Force -or -not (Test-Checkpoint)) {
    New-Item -ItemType Directory -Force -Path $CheckpointDir | Out-Null
    $Part = "$Checkpoint.part"
    Say "Downloading optional ATST checkpoint (~344 MB, resumable)..."
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -L --fail --retry 3 --retry-delay 2 -C - -o $Part $CheckpointUrl
        if ($LASTEXITCODE -eq 33) {
            Say "Server rejected resume; restarting the checkpoint download."
            Remove-Item $Part -Force -ErrorAction SilentlyContinue
            & curl.exe -L --fail --retry 3 --retry-delay 2 -o $Part $CheckpointUrl
        }
        if ($LASTEXITCODE -ne 0) { throw "Checkpoint download failed." }
    } else {
        $wc=New-Object System.Net.WebClient
        $wc.Headers.Add("User-Agent","ASMR-Auto-Trimmer-Precise-Pack")
        $wc.DownloadFile($CheckpointUrl,$Part)
    }
    Move-Item -LiteralPath $Part -Destination $Checkpoint -Force
}

Say "Verifying checkpoint bytes and SHA256..."
if (-not (Test-Checkpoint)) {
    Remove-Item $Checkpoint -Force -ErrorAction SilentlyContinue
    throw "ATST checkpoint verification failed."
}

$env:ASMR_ATST_REPO=$Repo
$env:ASMR_ATST_CHECKPOINT=$Checkpoint
Say "Running precise model-pack smoke test..."
$verify = @'
import pathlib, sys
root=pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
from nextgen_atst_shadow import precise_model_pack_status, _load_atst
s=precise_model_pack_status()
assert s["ready"], s
torch, model, artifact = _load_atst()
assert model is not None and artifact
print("ready", s["checkpoint"])
'@
& $Python -c $verify $Root
if ($LASTEXITCODE -ne 0) { throw "Precise model-pack smoke test failed." }

Set-Content -LiteralPath $Ready -Encoding ASCII -Value ("ready " + (Get-Date -Format o))
Say "NextGen precise model pack is ready."
