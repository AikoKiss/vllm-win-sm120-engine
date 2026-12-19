$ErrorActionPreference = "Stop"
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "0"
$env:TEMP = "D:\t"
$env:TMP = "D:\t"

$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$py = Join-Path (Split-Path -Parent $repoRoot) ".venv\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "serve_nemochonk_nano_mtp.py"
$rustServe = if ($env:VLLM_RUST_SERVE_BIN) { $env:VLLM_RUST_SERVE_BIN } else { "D:\Serving\Mistral 5 Nano\vllm-rust-serve.exe" }

& $rustServe `
    --host 127.0.0.1 `
    --port 8105 `
    --backend-host 127.0.0.1 `
    --backend-port 8106 `
    --gpu 0 `
    --launch-python $py `
    --launch-script $script `
    @args
