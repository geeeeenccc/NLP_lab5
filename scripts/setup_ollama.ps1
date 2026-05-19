# Ollama setup for Lab 5 agent (recommended on Windows — vLLM often fails on Win)
# Install Ollama first: https://ollama.com/download/windows

param(
    [string]$Model = "qwen3.5:4b"
)

Write-Host "=== Lab 5 — Ollama (Qwen3.5-4B) ===" -ForegroundColor Cyan
Write-Host ""
Write-Host "1) Ensure Ollama app is running (tray icon)."
Write-Host "2) Pull model (first time only, ~2.5 GB):"
Write-Host "     ollama pull $Model"
Write-Host ""
Write-Host "3) Run agent (Ollama is default — no env vars needed):"
Write-Host '     py -m agent --no-fetch "What is arXiv paper 1706.03762 about?"' -ForegroundColor Yellow
Write-Host ""
Write-Host "Optional: different Ollama model tag:"
Write-Host "     `$env:LAB5_MODEL_ID = `"$Model`""
Write-Host ""

if (Get-Command ollama -ErrorAction SilentlyContinue) {
    Write-Host "Checking Ollama..." -ForegroundColor Green
    ollama list
    Write-Host ""
    $pull = Read-Host "Pull $Model now? (y/n)"
    if ($pull -eq "y") {
        ollama pull $Model
    }
} else {
    Write-Host "ollama CLI not in PATH — install from https://ollama.com" -ForegroundColor Red
}
