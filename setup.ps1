# Windows 一键环境初始化
# 用法: .\setup.ps1

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"

Write-Host ">>> Creating venv..." -ForegroundColor Cyan
python -m venv venv

Write-Host ">>> Activating venv..." -ForegroundColor Cyan
& ".\venv\Scripts\Activate.ps1"

Write-Host ">>> Installing PyTorch (CUDA 12.8 for RTX 50 series)..." -ForegroundColor Cyan
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

Write-Host ">>> Installing project dependencies..." -ForegroundColor Cyan
pip install -r requirements.txt

Write-Host ">>> Verifying CUDA..." -ForegroundColor Cyan
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

Write-Host ">>> Preparing dataset..." -ForegroundColor Cyan
python scripts/prepare_dataset.py

Write-Host ""
Write-Host "Setup complete! Next steps:" -ForegroundColor Green
Write-Host "  .\venv\Scripts\Activate.ps1"
Write-Host "  python scripts/train_lora.py"
