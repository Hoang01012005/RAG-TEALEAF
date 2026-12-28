$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $RootDir "backend"
$FrontendDir = Join-Path $RootDir "frontend"

Write-Host "=== Tea Leaf AI - Khoi dong Backend & Frontend ===" -ForegroundColor Green

# Kiem tra nhanh LM Studio Local Server (port 1234)
try {
    $null = Invoke-RestMethod -Uri "http://127.0.0.1:1234/v1/models" -TimeoutSec 2
    Write-Host "[OK] LM Studio Local Server dang chay tai http://127.0.0.1:1234" -ForegroundColor Cyan
} catch {
    Write-Host "[Canh bao] Chua ket noi duoc LM Studio tai http://127.0.0.1:1234." -ForegroundColor Yellow
    Write-Host "           Hay bat Developer -> Start Server trong LM Studio neu dung LLM local." -ForegroundColor Yellow
}

# Mo cua so Backend (FastAPI + DenseNet121 + Hybrid RAG)
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$BackendDir'; uvicorn main:app --host 0.0.0.0 --port 8000"
)

# Mo cua so Frontend (React + Vite)
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$FrontendDir'; npm run dev"
)

Write-Host ""
Write-Host "Da mo 2 cua so terminal cho Backend va Frontend:" -ForegroundColor Green
Write-Host "  - Web App  : http://localhost:5173"
Write-Host "  - API Docs : http://127.0.0.1:8000/docs"
Write-Host "  - Health   : http://127.0.0.1:8000/health"
Write-Host ""
Write-Host "De dung server, bam Ctrl + C trong tung cua so." -ForegroundColor DarkGray
