param([switch]$Force,[switch]$M2dEvaluationConsent,[string]$ReuseTrace="",[string]$ReuseWeight="")
$ErrorActionPreference="Stop"
$ProgressPreference="SilentlyContinue"
$Root=(Resolve-Path -LiteralPath (Split-Path -Parent $MyInvocation.MyCommand.Path)).Path
$Version="0.8.1"
$Ready=Join-Path $Root ".ready-v$Version"
$Tools=Join-Path $Root "tools"
$Uv=Join-Path $Tools "uv.exe"
$PythonHome=Join-Path $Root "python"
$Venv=Join-Path $Root ".venv"
$Python=Join-Path $Venv "Scripts\python.exe"
$ModelDir=Join-Path $Root "models\m2d_clap_2025\m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025"
$Graph=Join-Path $ModelDir "checkpoint-30.runtime-m2d.onnx"
$Receipt=[IO.Path]::ChangeExtension($Graph,".receipt.json")
$Build=Join-Path $Root ".m2d-cpu-builder"
$BuildOwner=Join-Path $Build ".asmr-owned-directml-compiler"
$Builder=Join-Path $Build "venv\Scripts\python.exe"
$ExpectedWeightBytes=1694677655
$ExpectedWeightHash="238521603c04862ab151cdd80980b591cb36ebe844d43203992fac9ef085c8a1"
$M2dRevision="3d0c4de9447c404a8d3f9f37e04f53bc902e09b3"
$env:UV_PYTHON_INSTALL_DIR=$PythonHome
$env:ASMR_BACKEND="directml"
$env:ASMR_M2D_ONNX=$Graph
$env:ASMR_MODEL_ROOT=Join-Path $Root "models"
$env:ASMR_PYTHON=$Python
function Say($Text){Write-Host "[setup] $Text"}
function Download($Url,$OutFile){
    if(Test-Path -LiteralPath $OutFile -PathType Leaf){return}
    Say "Downloading $Url (resumable)"
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $OutFile)|Out-Null
    $Part="$OutFile.part"
    & curl.exe -L --fail --retry 3 --retry-delay 2 -C - -o $Part $Url
    if($LASTEXITCODE -eq 33){Remove-Item -LiteralPath $Part -Force -ErrorAction SilentlyContinue;& curl.exe -L --fail --retry 3 --retry-delay 2 -o $Part $Url}
    if($LASTEXITCODE -ne 0){throw "Download failed: $Url"}
    Move-Item -LiteralPath $Part -Destination $OutFile
}
function CheckOwnedBuilder {
    if(!(Test-Path -LiteralPath $BuildOwner -PathType Leaf)){throw "Unowned compiler folder; refusing to alter it."}
    $actual=(Resolve-Path -LiteralPath $Build).Path
    if($actual -ne (Join-Path $Root ".m2d-cpu-builder") -or ((Get-Item -LiteralPath $Build -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) -or ((Get-Item -LiteralPath $Root -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) -or (Get-Content -LiteralPath $BuildOwner -Raw).Trim() -ne "asmr-local-directml-builder-v1"){throw "Unsafe compiler directory."}
}
function TestPinnedWeight($Path){
    if([string]::IsNullOrWhiteSpace($Path) -or !(Test-Path -LiteralPath $Path -PathType Leaf)){return $false}
    return ((Get-Item -LiteralPath $Path).Length -eq $ExpectedWeightBytes) -and ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() -eq $ExpectedWeightHash)
}
if(!(Get-Command ffmpeg.exe -ErrorAction SilentlyContinue) -or !(Get-Command ffprobe.exe -ErrorAction SilentlyContinue)){
    if(!(Get-Command winget.exe -ErrorAction SilentlyContinue)){throw "FFmpeg/ffprobe are required; install FFmpeg and retry."}
    Say "FFmpeg not found; installing Gyan.FFmpeg."
    & winget.exe install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
    if($LASTEXITCODE -ne 0){throw "FFmpeg installation failed"}
    $env:Path=[Environment]::GetEnvironmentVariable("Path","Machine")+";"+[Environment]::GetEnvironmentVariable("Path","User")+";"+$env:Path
}
if(!(Get-Command curl.exe -ErrorAction SilentlyContinue)){throw "curl.exe required"}
if((Test-Path -LiteralPath $Ready) -and !$Force -and (Test-Path -LiteralPath $Python) -and (Test-Path -LiteralPath $Graph) -and (Test-Path -LiteralPath $Receipt)){
    & $Python (Join-Path $Root "verify_install.py")
    if($LASTEXITCODE -eq 0){Say "Runtime is already ready (DirectML).";exit 0}
}
New-Item -ItemType Directory -Force -Path $Tools,$ModelDir|Out-Null
if(!(Test-Path -LiteralPath $Uv -PathType Leaf)){
    $zip=Join-Path $Tools "uv-windows.zip";Download "https://github.com/astral-sh/uv/releases/download/0.12.1/uv-x86_64-pc-windows-msvc.zip" $zip
    $st=Join-Path $Tools "uv-extract";New-Item -ItemType Directory -Force -Path $st|Out-Null
    Expand-Archive -LiteralPath $zip -DestinationPath $st -Force
    $f=Get-ChildItem -LiteralPath $st -Recurse -File -Filter uv.exe|Select-Object -First 1
    if(!$f){throw "uv.exe missing"}
    Copy-Item -LiteralPath $f.FullName -Destination $Uv
    if((Resolve-Path -LiteralPath $st).Path -eq (Join-Path $Tools "uv-extract")){Remove-Item -LiteralPath $st -Recurse -Force}
    Remove-Item -LiteralPath $zip -Force
}
Say "Preparing isolated Python 3.11..."
& $Uv python install --no-bin --no-registry 3.11.9
if($LASTEXITCODE -ne 0){throw "managed Python install failed"}
if(!(Test-Path -LiteralPath $Python -PathType Leaf)){
    & $Uv venv --managed-python --python 3.11.9 $Venv
    if($LASTEXITCODE -ne 0){throw "runtime venv creation failed"}
}
Say "Installing only DirectML runtime and NumPy closure (no CUDA PyTorch)."
& $Uv pip install --no-cache --python $Python --index-url https://pypi.org/simple -r (Join-Path $Root "requirements-core.txt")
if($LASTEXITCODE -ne 0){throw "DirectML core dependencies failed"}
$GraphReady=$false
if((Test-Path -LiteralPath $Graph -PathType Leaf) -and (Test-Path -LiteralPath $Receipt -PathType Leaf)){
    & $Python (Join-Path $Root "verify_install.py") --check-onnx $Graph
    $GraphReady=($LASTEXITCODE -eq 0)
    if(!$GraphReady){throw "Existing ONNX graph/receipt invalid; refusing to overwrite it."}
}
if(!$GraphReady){
    if(!$M2dEvaluationConsent){throw "Review upstream NTT M2D evaluation-only license before obtaining and locally converting the model: https://github.com/nttcslab/m2d/blob/master/LICENSE.pdf"}
    if(!(Test-Path -LiteralPath $Build)){
        New-Item -ItemType Directory -Path $Build|Out-Null
        Set-Content -LiteralPath $BuildOwner -Value "asmr-local-directml-builder-v1" -Encoding ASCII
    }
    CheckOwnedBuilder
    Say "Installing temporary CPU-only model converter; no CUDA toolkit."
    if(!(Test-Path -LiteralPath $Builder -PathType Leaf)){
        & $Uv venv --managed-python --python 3.11.9 (Join-Path $Build "venv")
        if($LASTEXITCODE -ne 0){throw "compiler venv creation failed"}
    }
    & $Uv pip install --no-cache --python $Builder --index-url https://download.pytorch.org/whl/cpu "torch==2.13.0+cpu" "torchvision==0.28.0+cpu"
    if($LASTEXITCODE -ne 0){throw "CPU-only PyTorch converter failed"}
    & $Uv pip install --no-cache --python $Builder --index-url https://pypi.org/simple "numpy==1.26.4" -r (Join-Path $Root "requirements-m2d-build.txt")
    if($LASTEXITCODE -ne 0){throw "CPU converter dependencies failed"}
    $BuildArgs=@()
    if(![string]::IsNullOrWhiteSpace($ReuseTrace) -and (Test-Path -LiteralPath $ReuseTrace -PathType Leaf)){
        & $Python (Join-Path $Root "verify_install.py") --check-trace $ReuseTrace
        if($LASTEXITCODE -eq 0){$BuildArgs=@("--trace",$ReuseTrace);Say "Verified previous local trace reused read-only."}
    }
    if($BuildArgs.Count -eq 0){
        $srcDir=Join-Path $Build "source"
        $marker=Join-Path $srcDir ".asmr_source_revision"
        if(!(Test-Path -LiteralPath (Join-Path $srcDir "examples\portable_m2d.py"))){
            $srcZip=Join-Path $Build "m2d-source.zip"
            Download "https://github.com/nttcslab/m2d/archive/$M2dRevision.zip" $srcZip
            $tmp=Join-Path $Build "source-stage";New-Item -ItemType Directory -Force -Path $tmp|Out-Null
            Expand-Archive -LiteralPath $srcZip -DestinationPath $tmp -Force
            $sourceRoot=Get-ChildItem -LiteralPath $tmp -Directory|Select-Object -First 1
            if(!$sourceRoot -or !(Test-Path -LiteralPath (Join-Path $sourceRoot.FullName "examples\portable_m2d.py"))){throw "Unexpected source archive"}
            if(Test-Path -LiteralPath $srcDir){throw "Existing source directory not safely replaceable"}
            Move-Item -LiteralPath $sourceRoot.FullName -Destination $srcDir
            Set-Content -LiteralPath $marker -Value $M2dRevision -Encoding ASCII -NoNewline
        }
        if(!(Test-Path -LiteralPath $marker) -or (Get-Content -LiteralPath $marker -Raw).Trim() -ne $M2dRevision){throw "Pinned source revision not verified"}
        $canonicalName="m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025"
        $ownedModelDir=Join-Path $Build $canonicalName
        New-Item -ItemType Directory -Force -Path $ownedModelDir|Out-Null
        if((TestPinnedWeight $ReuseWeight) -and (Split-Path -Leaf (Split-Path -Parent $ReuseWeight)) -eq $canonicalName){$weight=$ReuseWeight;Say "Verified original local weight reused read-only."}
        else {
            $weight=Join-Path $ownedModelDir "checkpoint-30.pth"
            if(!(TestPinnedWeight $weight) -and (TestPinnedWeight $ReuseWeight)){
                if(Test-Path -LiteralPath $weight){throw "Existing compiler weight hash invalid"}
                Copy-Item -LiteralPath $ReuseWeight -Destination $weight
                if(!(TestPinnedWeight $weight)){throw "Local weight copy verification failed"}
            }
            if(!(TestPinnedWeight $weight)){
                if(Test-Path -LiteralPath $weight){throw "Existing compiler weight hash invalid"}
                $weightsZip=Join-Path $Build "m2d-original.zip"
                Download "https://github.com/nttcslab/m2d/releases/download/v0.5.0/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025.zip" $weightsZip
                $stage=Join-Path $Build "weight-stage";New-Item -ItemType Directory -Force -Path $stage|Out-Null
                Expand-Archive -LiteralPath $weightsZip -DestinationPath $stage -Force
                $found=@(Get-ChildItem -LiteralPath $stage -Recurse -File -Filter "checkpoint-30.pth")
                if($found.Count -ne 1 -or !(TestPinnedWeight $found[0].FullName)){throw "Pinned upstream checkpoint SHA-256 mismatch"}
                Move-Item -LiteralPath $found[0].FullName -Destination $weight
            }
        }
        $BuildArgs=@("--source",$weight,"--m2d-repo",$srcDir)
    }
    $cal=Join-Path $Build "reference-calibration.npz"
    Say "Converting FP32 evaluation graph locally; no third-party graph is shipped."
    & $Builder (Join-Path $Root "prepare_m2d_onnx.py") @BuildArgs --graph $Graph --calibration $cal
    if($LASTEXITCODE -ne 0){throw "CPU ONNX export failed"}
    Say "Comparing local graph with CPU reference on real DirectML GPU..."
    & $Python (Join-Path $Root "verify_install.py") --verify-onnx-build $Graph $cal
    if($LASTEXITCODE -ne 0){throw "DirectML calibration failed"}
}
& $Python (Join-Path $Root "verify_install.py")
if($LASTEXITCODE -ne 0){throw "DirectML end-to-end environment verification failed"}
# Only retire the compiler tree owned by this version, never external assets.
if(Test-Path -LiteralPath $Build){CheckOwnedBuilder;Remove-Item -LiteralPath $Build -Recurse -Force}
Set-Content -LiteralPath $Ready -Encoding ASCII -Value ("ready directml "+(Get-Date -Format o))
Say "Runtime v$Version is ready (DirectML)."