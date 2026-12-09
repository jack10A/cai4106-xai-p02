# One-click launcher for the P02 Medical Fact Tracer.
#
# Starts the FastAPI backend and the Next.js frontend in separate PowerShell
# windows (so their logs stay visible), waits until both respond, and opens the
# browser. Safe to run when one of the services is already up: it will reuse it.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\run.ps1
#   powershell -ExecutionPolicy Bypass -File .\run.ps1 -Fresh   # stop old servers first
#   powershell -ExecutionPolicy Bypass -File .\run.ps1 -NoBrowser

param(
    [switch]$Fresh,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$frontend = Join-Path $root "web\frontend"

function Write-Step([string]$Message) { Write-Host "==> $Message" -ForegroundColor Cyan }
function Write-Ok([string]$Message) { Write-Host "    $Message" -ForegroundColor Green }
function Write-Warn([string]$Message) { Write-Host "    $Message" -ForegroundColor Yellow }

function Test-Listening([int]$Port) {
    return [bool](Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
}

function Stop-Port([int]$Port) {
    $owners = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique
    foreach ($processId in $owners) {
        if ($processId -and $processId -ne 0) {
            Write-Warn "Stopping PID $processId on port $Port"
            taskkill /PID $processId /T /F 2>&1 | Out-Null
        }
    }
}

function Start-InNewWindow([string]$Command) {
    # EncodedCommand avoids every quoting problem with paths that contain spaces.
    $encoded = [Convert]::ToBase64String([System.Text.Encoding]::Unicode.GetBytes($Command))
    Start-Process -FilePath "powershell.exe" -ArgumentList @("-NoExit", "-EncodedCommand", $encoded) | Out-Null
}

function Wait-Http([string]$Url, [int]$TimeoutSeconds = 180) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $response = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3
            if ($response.StatusCode -ge 200 -and $response.StatusCode -lt 500) { return $true }
        } catch {
            # not ready yet
        }
        Start-Sleep -Milliseconds 750
    }
    return $false
}

Write-Step "Project: $root"

if ($Fresh) {
    Write-Step "Stopping anything already listening on ports 8000 and 3000"
    Stop-Port 8000
    Stop-Port 3000
    Start-Sleep -Seconds 1
}

# Prefer a project virtualenv if one exists, otherwise the Python on PATH.
$python = "python"
foreach ($candidate in @(
    (Join-Path $root ".venv\Scripts\python.exe"),
    (Join-Path $root "venv\Scripts\python.exe")
)) {
    if (Test-Path -LiteralPath $candidate) { $python = $candidate; break }
}

$mediumPath = Join-Path $root "weights\gpt2-medium"
$largePath = Join-Path $root "weights\gpt2-large"
$envSetup = ""
if (Test-Path -LiteralPath $mediumPath) { $envSetup += "`$env:GPT2_MEDIUM_PATH = '$mediumPath'; " }
if (Test-Path -LiteralPath $largePath) { $envSetup += "`$env:GPT2_LARGE_PATH = '$largePath'; " }

# --- Backend ---------------------------------------------------------------
if (Test-Listening 8000) {
    Write-Ok "Backend already running on http://127.0.0.1:8000"
} else {
    Write-Step "Starting FastAPI backend on port 8000"
    if ($envSetup) { Write-Ok "Using local weights in .\weights" }
    $backendCommand = "$envSetup Set-Location -LiteralPath '$root'; Write-Host 'Backend: http://127.0.0.1:8000' -ForegroundColor Cyan; & '$python' -m uvicorn web.backend.main:app --host 127.0.0.1 --port 8000"
    Start-InNewWindow $backendCommand
}

# --- Frontend --------------------------------------------------------------
if (Test-Listening 3000) {
    Write-Ok "Frontend already running on http://127.0.0.1:3000"
} else {
    Write-Step "Starting Next.js frontend on port 3000"
    $frontendCommand = "Set-Location -LiteralPath '$frontend'; Write-Host 'Frontend: http://127.0.0.1:3000' -ForegroundColor Cyan; npm run dev"
    Start-InNewWindow $frontendCommand
}

# --- Wait for both ---------------------------------------------------------
Write-Step "Waiting for the backend to answer /api/health (first model load can take a while)"
if (Wait-Http "http://127.0.0.1:8000/api/health" 240) {
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/health" -TimeoutSec 8
        Write-Ok "Backend ready (device: $($health.device), active model: $($health.active_model))"
    } catch {
        Write-Ok "Backend ready"
    }
} else {
    Write-Warn "Backend did not answer within 4 minutes. Check its window for errors."
}

Write-Step "Waiting for the frontend to compile"
if (Wait-Http "http://127.0.0.1:3000" 240) {
    Write-Ok "Frontend ready"
} else {
    Write-Warn "Frontend did not answer within 4 minutes. Check its window for errors."
}

if (-not $NoBrowser) {
    Write-Step "Opening http://localhost:3000"
    Start-Process "http://localhost:3000"
}

Write-Host ""
Write-Host "Medical Fact Tracer is running." -ForegroundColor Green
Write-Host "  UI:       http://localhost:3000"
Write-Host "  API docs: http://127.0.0.1:8000/docs"
Write-Host "Close the two service windows (or run .\run.ps1 -Fresh) to stop everything."
