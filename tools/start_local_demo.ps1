param([ValidateRange(1024,65535)][int]$Port = 8502)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $projectRoot
$pythonPath = Join-Path $workspaceRoot 'ai-memory-graph-main/.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    $pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
}
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'The project Python environment is missing.' }
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    throw "Port $Port is already in use. Leave the existing process intact and check its website."
}
$logFolder = Join-Path $workspaceRoot 'output/progress/local-demo'
New-Item -ItemType Directory -Path $logFolder -Force | Out-Null
$env:APP_ENV = 'local'
$env:APP_AUTH_REQUIRED = '0'
$env:APP_DEFAULT_WORKSPACE = 'demo'
$env:APP_ACCOUNT_DB = Join-Path $workspaceRoot 'tmp/browser-check-nov5/accounts.sqlite3'
$env:ALLOW_WEB_SEARCH = '0'
$env:PIPELINE_ENGINE = 'direct'
$env:QUERY_PROFILE = 'cpu'
$process = Start-Process -FilePath $pythonPath -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru `
    -ArgumentList @('-m','streamlit','run','app/chatbot_app.py',"--server.port=$Port",'--server.address=127.0.0.1','--server.headless=true','--browser.gatherUsageStats=false') `
    -RedirectStandardOutput (Join-Path $logFolder 'stdout.log') `
    -RedirectStandardError (Join-Path $logFolder 'stderr.log')
$ready = $false
for ($attempt = 0; $attempt -lt 20; $attempt++) {
    if ($process.HasExited) { throw "Local website stopped. Inspect $logFolder/stderr.log." }
    try {
        $response = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/_stcore/health" -TimeoutSec 1
        if ($response.StatusCode -eq 200) { $ready = $true; break }
    } catch { }
    Start-Sleep -Milliseconds 300
}
if (-not $ready) { throw "Website is starting but not ready yet. Inspect $logFolder/stderr.log." }
@{pid=$process.Id; url="http://127.0.0.1:$Port/"; mode='scripted_demo'; started_at=(Get-Date).ToString('o')} |
    ConvertTo-Json | Set-Content -LiteralPath (Join-Path $logFolder 'server.json') -Encoding utf8
Write-Output "Local demo ready: http://127.0.0.1:$Port/ (process $($process.Id)); AWS is unchanged."
