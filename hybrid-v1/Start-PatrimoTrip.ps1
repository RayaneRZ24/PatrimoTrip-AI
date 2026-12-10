$ErrorActionPreference = "Stop"
$env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
Set-Location -LiteralPath $PSScriptRoot
$taskPython = Get-Command python -ErrorAction SilentlyContinue
if ($taskPython) {
    & $taskPython.Source .\app_local.py --open
} elseif (Test-Path -LiteralPath '.\.visual-venv\Scripts\python.exe') {
    & '.\.visual-venv\Scripts\python.exe' .\app_local.py --open
} else {
    py .\app_local.py --open
}
