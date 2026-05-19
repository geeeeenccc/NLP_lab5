# Run literature research agent (Qwen3.5-4B via OpenAI-compatible API)
param(
    [Parameter(Mandatory = $true)]
    [string]$Question,
    [string]$ThreadId = "cli-run-1"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

if (-not $env:OPENAI_BASE_URL) {
    Write-Host "Set OPENAI_BASE_URL first, e.g.:"
    Write-Host '  $env:OPENAI_BASE_URL = "http://localhost:8000/v1"'
    Write-Host '  vllm serve Qwen/Qwen3.5-4B --port 8000 --max-model-len 32768 --language-model-only'
}

py -m agent $Question --thread-id $ThreadId
