# Start Qwen3.5-4B via vLLM (Linux/WSL with NVIDIA GPU — NOT reliable on native Windows)
param(
    [int]$Port = 8000,
    [int]$MaxLen = 32768
)

Write-Host "NOTE: vLLM on native Windows often fails (No module named 'vllm._C')." -ForegroundColor Yellow
Write-Host "On Windows use Ollama instead: .\scripts\setup_ollama.ps1" -ForegroundColor Yellow
Write-Host ""
Write-Host "Starting vLLM with Qwen/Qwen3.5-4B on port $Port ..."

vllm serve Qwen/Qwen3.5-4B `
    --port $Port `
    --max-model-len $MaxLen `
    --language-model-only
