param(
    [Parameter(Mandatory=$true)]
    [string]$TargetVenvVllmDir,
    [string]$SourceRoot = "C:\Users\lenha\.gemini\antigravity\scratch\vllm-win-sm120\vllm-source",
    [int]$GpuDevice = 0,
    [switch]$RunAutoTune,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$files = @(
    "vllm\_C_stable_libtorch.pyd",
    "vllm\_expert_direct_C.pyd",
    "vllm\dstorage.dll",
    "vllm\dstoragecore.dll",
    "vllm\entrypoints\serve\aiko_dashboard\state.py",
    "vllm\entrypoints\serve\aiko_dashboard\api_router.py",
    "vllm\entrypoints\serve\aiko_dashboard\telemetry.py",
    "vllm\entrypoints\serve\aiko_dashboard\web\topbar.js",
    "vllm\entrypoints\serve\aiko_dashboard\web\bench.js",
    "vllm\entrypoints\serve\aiko_dashboard\web\share.js",
    "vllm\entrypoints\serve\aiko_dashboard\web\i18n-en.js",
    "vllm\models\mistral\mistral_large5\nvidia\moe.py",
    "vllm\models\mistral\mistral_large5\nvidia\mlp.py",
    "vllm\models\mistral\mistral_large5\nvidia\mtp.py",
    "vllm\models\mistral\mistral_large5\nvidia\gdp.py",
    "vllm\models\mistral\mistral_large5\nvidia\bf16_c12.py",
    "vllm\v1\worker\gpu\spec_decode\l2_persist.py",
    "vllm\models\mistral\mistral_large5\nvidia\sparse_mqa.py",
    "vllm\models\mistral\mistral_large5\nvidia\mxfp4_routed_experts.py",
    "vllm\models\mistral\mistral_large5\nvidia\expert_direct_storage.py",
    "vllm\models\mistral\mistral_large5\nvidia\wide_residual.py",
    "vllm\model_executor\kernels\linear\mxfp8\pytorch.py",
    "vllm\distributed\heterogeneous_pp.py",
    "vllm\distributed\device_communicators\win_shm_communicator.py",
    "vllm\v1\kv_offload\cpu\policies\sensitivity.py",
    "vllm\v1\spec_decode\dynamic\adaptive_mtp.py",
    "vllm\v1\worker\gpu\model_runner.py",
    "vllm\models\qwen4_exp\nvidia\screened_lm_head.py"
)

Write-Host "=== Aiko Super Inference Engine Upgrade Deployer ==="
Write-Host "Source: $SourceRoot"
Write-Host "Target: $TargetVenvVllmDir"

$copied = 0
$pyToCheck = @()

foreach ($rel in $files) {
    $src = Join-Path $SourceRoot $rel
    $relInner = $rel.Substring(5) # strip leading "vllm\"
    $dst = Join-Path $TargetVenvVllmDir $relInner
    if (-not (Test-Path $src)) {
        Write-Warning "Skipping missing source: $src"
        continue
    }
    $srcHash = (Get-FileHash $src -Algorithm SHA256).Hash
    if ($DryRun) {
        Write-Host "[DRYRUN] $rel -> $dst ($($srcHash.Substring(0,12)))"
        continue
    }
    $dstDir = Split-Path -Parent $dst
    if (-not (Test-Path $dstDir)) {
        New-Item -ItemType Directory -Force -Path $dstDir | Out-Null
    }
    Copy-Item -Force -Path $src -Destination $dst
    $dstHash = (Get-FileHash $dst -Algorithm SHA256).Hash
    if ($srcHash -ne $dstHash) {
        throw "SHA256 mismatch after copy for $rel!"
    }
    Write-Host "[OK] $rel ($($srcHash.Substring(0,12)))"
    $copied++
    if ($dst.EndsWith(".py")) { $pyToCheck += $dst }
}

if (-not $DryRun) {
    $venvScripts = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $TargetVenvVllmDir))
    $pyExe = Join-Path $venvScripts "Scripts\python.exe"
    if ((Test-Path $pyExe) -and ($pyToCheck.Count -gt 0)) {
        Write-Host "=== Compiling Python syntax check ($($pyToCheck.Count) files) ==="
        & $pyExe -m py_compile @pyToCheck
        if ($LASTEXITCODE -ne 0) { throw "py_compile failed!" }
        Write-Host "py_compile PASSED."
    }
    Write-Host "Deployed $copied files with SHA256 parity."

    if ($RunAutoTune -and (Test-Path $pyExe)) {
        Write-Host "=== Running Auto-Tuner on GPU $GpuDevice ==="
        & $pyExe (Join-Path $SourceRoot "win-sm120\tune_sm120.py") --device $GpuDevice
    }
}
