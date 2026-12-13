param(
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8000,
    [string]$DataRoot = "",
    [bool]$StartOllama = $true
)

$ErrorActionPreference = "Stop"

# Refresh PATH from Windows Registry if ffmpeg or uv is missing in the current session
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue) -or -not (Get-Command uv -ErrorAction SilentlyContinue)) {
    $machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = @($machinePath, $userPath) -join ";"
}

$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot
try {
    if ($DataRoot -and $DataRoot.Trim().Length -gt 0) {
        $resolvedRoot = [System.IO.Path]::GetFullPath($DataRoot.Trim())
        $modelsDir = Join-Path $resolvedRoot "models"
        $cacheDir = Join-Path $modelsDir "cache"
        $hfHome = Join-Path $cacheDir "huggingface"
        $torchHome = Join-Path $cacheDir "torch"
        $xdgCache = Join-Path $cacheDir "xdg"
        $ollamaModels = Join-Path $modelsDir "ollama"
        $workDir = Join-Path $resolvedRoot "work"
        $voiceBankDir = Join-Path $resolvedRoot "assets\voice_bank"

        foreach ($dir in @($modelsDir, $hfHome, $torchHome, $xdgCache, $ollamaModels, $workDir, $voiceBankDir)) {
            if (-not (Test-Path $dir)) {
                New-Item -ItemType Directory -Path $dir -Force | Out-Null
            }
        }

        $env:MODELS_DIR = $modelsDir
        $env:WORK_DIR = $workDir
        $env:VOICE_BANK_DIR = $voiceBankDir
        $env:HF_HOME = $hfHome
        $env:TORCH_HOME = $torchHome
        $env:XDG_CACHE_HOME = $xdgCache
        $env:OLLAMA_MODELS = $ollamaModels
        Write-Host "==> DataRoot configured: $resolvedRoot" -ForegroundColor Cyan
    }

    if ($StartOllama) {
        $llmBase = if ($env:LOCAL_LLM_BASE_URL) { $env:LOCAL_LLM_BASE_URL.TrimEnd("/") } else { "http://127.0.0.1:11434/v1" }
        if ($llmBase.EndsWith("/v1")) {
            $ollamaBase = $llmBase.Substring(0, $llmBase.Length - 3)
        } else {
            $ollamaBase = $llmBase
        }
        $tagsUrl = "$ollamaBase/api/tags"

        $ollamaReady = $false
        try {
            $null = Invoke-RestMethod -Uri $tagsUrl -Method Get -TimeoutSec 2
            $ollamaReady = $true
        } catch {
            $ollamaReady = $false
        }

        if (-not $ollamaReady) {
            $ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
            if ($ollamaCmd) {
                Write-Host "==> Starting ollama serve in background..." -ForegroundColor Cyan
                Start-Process -FilePath $ollamaCmd.Source -ArgumentList "serve" -WindowStyle Hidden | Out-Null
                for ($i = 0; $i -lt 15; $i++) {
                    Start-Sleep -Seconds 1
                    try {
                        $null = Invoke-RestMethod -Uri $tagsUrl -Method Get -TimeoutSec 2
                        $ollamaReady = $true
                        break
                    } catch {
                        $ollamaReady = $false
                    }
                }
                if ($ollamaReady) {
                    Write-Host "==> Ollama ready at $tagsUrl" -ForegroundColor Green
                } else {
                    Write-Warning "Ollama did not respond at $tagsUrl within 15s; continuing startup."
                }
            } else {
                Write-Warning "ollama CLI not found in PATH; skipping automatic Ollama startup."
            }
        } else {
            Write-Host "==> Ollama already running at $tagsUrl" -ForegroundColor Green
        }
    }

    # Warn if binding to a non-loopback address without UI/API auth configured
    $isLoopback = $HostAddr -in @("127.0.0.1", "localhost", "::1")
    if (-not $isLoopback) {
        $hasEnvAuth = ($env:CINE_UI_PASSWORD -and $env:CINE_UI_PASSWORD.Trim()) -or ($env:CINE_API_TOKEN -and $env:CINE_API_TOKEN.Trim())
        $hasDotEnvAuth = $false
        $dotEnvPath = Join-Path $repoRoot ".env"
        if (Test-Path $dotEnvPath) {
            $dotEnvLines = Get-Content -Path $dotEnvPath -ErrorAction SilentlyContinue
            foreach ($line in $dotEnvLines) {
                if ($line -match '^\s*(CINE_UI_PASSWORD|CINE_API_TOKEN)\s*=\s*\S+') {
                    $hasDotEnvAuth = $true
                    break
                }
            }
        }
        $effectiveWork = if ($env:WORK_DIR) { $env:WORK_DIR } else { Join-Path $repoRoot "work" }
        $secretsPath = Join-Path $effectiveWork ".secrets.json"
        $hasSecretsAuth = $false
        if (Test-Path $secretsPath) {
            try {
                $secObj = Get-Content -Path $secretsPath -Raw | ConvertFrom-Json
                if (($secObj.CINE_UI_PASSWORD -and "$($secObj.CINE_UI_PASSWORD)".Trim()) -or ($secObj.CINE_API_TOKEN -and "$($secObj.CINE_API_TOKEN)".Trim())) {
                    $hasSecretsAuth = $true
                }
            } catch {
                $hasSecretsAuth = $false
            }
        }

        if (-not ($hasEnvAuth -or $hasDotEnvAuth -or $hasSecretsAuth)) {
            Write-Warning "Binding to '$HostAddr' without CINE_UI_PASSWORD or CINE_API_TOKEN! Set one of them or bind to 127.0.0.1 with an SSH tunnel."
        }
    }

    Write-Host "==> Starting cine-pipeline UI on http://${HostAddr}:${Port}" -ForegroundColor Cyan
    & uv run --no-sync cine-pipeline ui --host $HostAddr --port $Port
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
