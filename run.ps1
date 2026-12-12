# Starts the whole system: Python env, Ollama, job catalog and the desktop UI (Tkinter).
#   .\run.ps1                   or double-click run.bat
#   .\run.ps1 -RebuildCatalog   rebuild output/catalog from the job ads
param([switch]$RebuildCatalog)

Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
$model = "qwen3:4b-instruct"

function Stop-WithError($message) {
    Write-Host "GRESKA: $message" -ForegroundColor Red
    exit 1
}

# 1. Python environment and packages
if (-not (Test-Path $py)) {
    Write-Host "[1/4] Creating .venv ..."
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { Stop-WithError "python not found (Python 3.12 needed)" }
}
& $py -c "import ollama, pydantic, pypdf, docx, rapidfuzz, sentence_transformers, faiss, tkinter" *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[1/4] Installing packages (first time takes a few minutes) ..."
    & $py -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { Stop-WithError "pip install failed" }
} else {
    Write-Host "[1/4] Python packages OK"
}

# 2. Ollama server and model
$ollama = (Get-Command ollama -ErrorAction SilentlyContinue).Source
if (-not $ollama) { $ollama = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" }
if (-not (Test-Path $ollama)) { Stop-WithError "Ollama is not installed: winget install --id Ollama.Ollama -e" }

function Get-OllamaModels {
    try { return (Invoke-RestMethod "http://127.0.0.1:11434/api/tags" -TimeoutSec 2).models.name } catch { return $null }
}
$models = Get-OllamaModels
if ($null -eq $models) {
    Write-Host "[2/4] Starting Ollama ..."
    Start-Process $ollama -ArgumentList "serve" -WindowStyle Hidden
    for ($i = 0; $i -lt 30 -and $null -eq $models; $i++) { Start-Sleep 1; $models = Get-OllamaModels }
    if ($null -eq $models) { Stop-WithError "Ollama did not start on port 11434" }
}
if (@($models) -notcontains $model) {
    Write-Host "[2/4] Downloading $model (~2.5 GB) ..."
    & $ollama pull $model
    if ($LASTEXITCODE -ne 0) { Stop-WithError "ollama pull $model failed" }
}
Write-Host "[2/4] Ollama OK ($model)"

# 3. Job catalog (LLM extraction of the ads, ~3 min)
if ($RebuildCatalog -or -not (Test-Path "output\catalog\jobs.jsonl")) {
    Write-Host "[3/4] Building job catalog ..."
    & $py -m pipeline build-catalog --ads extraction/gold/job --profiles matching/mock_data/jobs.json
    if ($LASTEXITCODE -ne 0) { Stop-WithError "build-catalog failed" }
} else {
    Write-Host "[3/4] Job catalog OK (output\catalog, -RebuildCatalog to rebuild)"
}

# 4. Desktop UI (closes when the window is closed)
Write-Host "[4/4] Opening the app window ..."
& $py ui/app.py
