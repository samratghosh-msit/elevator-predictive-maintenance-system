Set-Location -Path $PSScriptRoot

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "Starting Elevator Predictive Maintenance System..." -ForegroundColor Green
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "Directory: $(Get-Location)"
Write-Host ""

if (Test-Path ".\.venv\Scripts\streamlit.exe") {
    Write-Host "Launching with virtual environment Streamlit..." -ForegroundColor Yellow
    & ".\.venv\Scripts\streamlit.exe" run app.py
} elseif (Test-Path ".\.venv\Scripts\python.exe") {
    Write-Host "Launching with virtual environment Python..." -ForegroundColor Yellow
    & ".\.venv\Scripts\python.exe" -m streamlit run app.py
} else {
    Write-Host "Launching with system Streamlit..." -ForegroundColor Yellow
    streamlit run app.py
}

Write-Host "`nProcess exited."
Read-Host "Press Enter to close this window"
