# Run Lab 5 pytest suite
param(
    [switch]$Live,   # include tests that need vLLM
    [switch]$Fast    # skip slow MCP subprocess tests
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

$mark = "not live"
if ($Fast) {
    $mark = "not live and not slow"
}
if ($Live) {
    $mark = "live"
}

Write-Host "pytest -m `"$mark`""
py -m pytest tests -v --tb=short -m $mark
