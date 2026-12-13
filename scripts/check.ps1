param(
    [switch]$Integration
)

$ErrorActionPreference = "Stop"

function Invoke-GateStep {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string[]]$ArgsList
    )
    Write-Host "==> $Name" -ForegroundColor Cyan
    & uv @ArgsList
    if ($LASTEXITCODE -ne 0) {
        Write-Error "$Name failed (exit code $LASTEXITCODE)"
        exit $LASTEXITCODE
    }
}

Invoke-GateStep -Name "Ruff Lint" -ArgsList @("run", "ruff", "check", ".")
Invoke-GateStep -Name "Mypy Typecheck" -ArgsList @("run", "mypy", "src")
Invoke-GateStep -Name "Pytest Unit" -ArgsList @("run", "pytest", "tests/unit")

if ($Integration) {
    Invoke-GateStep -Name "Pytest Integration" -ArgsList @("run", "pytest", "tests/integration")
}

Write-Host "All checks passed." -ForegroundColor Green
exit 0
