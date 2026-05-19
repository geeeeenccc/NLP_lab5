# Start custom research MCP server (stdio) — keep this terminal open during demo.
$Lab5Root = Split-Path -Parent $PSScriptRoot
Set-Location $Lab5Root
$env:PYTHONPATH = $Lab5Root
py research_mcp/research_server/server.py
