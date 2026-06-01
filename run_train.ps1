# 训练启动脚本（Windows）— 设置 UTF-8 并启动 QLoRA 训练
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"

Set-Location $PSScriptRoot
& ".\venv\Scripts\Activate.ps1"

Write-Host ">>> Preparing dataset..." -ForegroundColor Cyan
python scripts/prepare_dataset.py

Write-Host ">>> Starting LoRA training..." -ForegroundColor Cyan
python scripts/train_lora.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ">>> Done. Adapter saved to outputs/lora_adapter" -ForegroundColor Green
