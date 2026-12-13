param(
    [switch]$Integration
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$runPrefix = if (Test-Path (Join-Path $repoRoot ".venv")) { @("run", "--no-sync") } else { @("run") }

function Invoke-GateStep {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string[]]$ArgsList
    )
    Write-Host "==> $Name" -ForegroundColor Cyan
    & uv @($runPrefix + $ArgsList)
    if ($LASTEXITCODE -ne 0) {
        Write-Error "$Name failed (exit code $LASTEXITCODE)"
        exit $LASTEXITCODE
    }
}

Invoke-GateStep -Name "Ruff Lint" -ArgsList @("ruff", "check", ".")
Invoke-GateStep -Name "Mypy Typecheck" -ArgsList @("mypy", "src")
Invoke-GateStep -Name "Pytest Unit" -ArgsList @("pytest", "tests/unit")

if ($Integration) {
    Invoke-GateStep -Name "Pytest Integration" -ArgsList @("pytest", "tests/integration")
}

Write-Host "All checks passed." -ForegroundColor Green
exit 0
