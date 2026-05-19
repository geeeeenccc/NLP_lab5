# Remove Lab 5 LLM artifacts (vLLM pip, HF Qwen cache, Ollama Qwen models)
# Does NOT touch Lab 3 checkpoints (qwen-sft-multitask etc.) outside this script.

param(
    [switch]$Ollama,
    [switch]$VllmPip,
    [switch]$HuggingFace,
    [switch]$All
)

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot\..

if ($All) {
    $Ollama = $VllmPip = $HuggingFace = $true
}

if (-not ($Ollama -or $VllmPip -or $HuggingFace)) {
    Write-Host "Usage: .\scripts\cleanup_qwen.ps1 -All" -ForegroundColor Cyan
    Write-Host "   or: -VllmPip -HuggingFace -Ollama"
    Write-Host ""
    Write-Host "Current status on this machine:"
    $hf = "$env:USERPROFILE\.cache\huggingface\hub"
    if (Test-Path $hf) {
        Get-ChildItem $hf -Directory | Where-Object { $_.Name -match 'Qwen|qwen' } | ForEach-Object {
            Write-Host "  HF: $($_.Name)"
        }
    } else {
        Write-Host "  HF: no hub cache"
    }
    if (Get-Command ollama -ErrorAction SilentlyContinue) {
        Write-Host "  Ollama models:"
        ollama list
    } else {
        Write-Host "  Ollama: CLI not in PATH (use Ollama app UI to delete models)"
    }
    $pip = & .\.venv\Scripts\pip.exe show vllm 2>$null
    if ($pip) { Write-Host "  vllm: installed in .venv" } else { Write-Host "  vllm: not in .venv" }
    exit 0
}

if ($VllmPip) {
    Write-Host "Removing vllm from lab5 .venv (Windows vLLM usually broken anyway)..." -ForegroundColor Yellow
    & .\.venv\Scripts\pip.exe uninstall -y vllm 2>$null
    Write-Host "Done. Agent will use Ollama instead (LAB5_USE_OLLAMA=1)."
}

if ($HuggingFace) {
    $hub = "$env:USERPROFILE\.cache\huggingface\hub"
    $removed = 0
    if (Test-Path $hub) {
        Get-ChildItem $hub -Directory | Where-Object { $_.Name -match 'Qwen|qwen' } | ForEach-Object {
            Write-Host "Deleting HF cache: $($_.Name)" -ForegroundColor Yellow
            Remove-Item $_.FullName -Recurse -Force
            $removed++
        }
    }
    if ($removed -eq 0) {
        Write-Host "No Qwen folders in $hub"
    }
}

if ($Ollama) {
    if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
        Write-Host "ollama not in PATH. In Ollama app: delete models manually." -ForegroundColor Red
        Write-Host "Or add Ollama to PATH and run: ollama rm qwen3.5:4b"
    } else {
        Write-Host "Ollama models before:" -ForegroundColor Cyan
        ollama list
        foreach ($m in @("qwen3.5:4b", "qwen3.5", "qwen2.5:3b", "qwen2.5")) {
            Write-Host "Trying: ollama rm $m"
            ollama rm $m 2>$null
        }
        Write-Host "After:" -ForegroundColor Cyan
        ollama list
    }
}

Write-Host "`nLab5 API cache (arxiv, not LLM) kept at .cache/research_mcp/" -ForegroundColor Green
