param(
    [Parameter(Mandatory = $true)]
    [string]$PythonExe
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$BackendDir = Join-Path $Root 'backend'
$LogDir = Join-Path $Root 'logs'
$StdoutLog = Join-Path $LogDir 'backend-stdout.log'
$StderrLog = Join-Path $LogDir 'backend-stderr.log'
$Port = 8000
$BaseUrl = "http://127.0.0.1:$Port"

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Test-OmniMeshApi {
    try {
        $response = Invoke-RestMethod -Uri "$BaseUrl/api/health" -Method Get -TimeoutSec 2
        return ($response.status -eq 'ok' -and $response.service -eq 'OMNIMESH' -and $response.version -eq '0.6.2')
    }
    catch {
        return $false
    }
}

# If OMNIMESH is already running, reuse it instead of starting a second copy.
if (Test-OmniMeshApi) {
    Write-Host 'OMNIMESH backend is already running. Opening the website...'
    Start-Process $BaseUrl
    exit 0
}

# Give a clear error if another application occupies the required local port.
$portInUse = $false
$client = [System.Net.Sockets.TcpClient]::new()
try {
    $connect = $client.BeginConnect('127.0.0.1', $Port, $null, $null)
    $completed = $connect.AsyncWaitHandle.WaitOne(500)
    $portInUse = $completed -and $client.Connected
    if ($portInUse) { $client.EndConnect($connect) }
}
catch {
    $portInUse = $false
}
finally {
    $client.Close()
}

if ($portInUse) {
    Write-Host "ERROR: Port $Port is already used by another program." -ForegroundColor Red
    Write-Host 'Close the other local server and run Start.bat again.'
    exit 1
}

Remove-Item $StdoutLog, $StderrLog -Force -ErrorAction SilentlyContinue
$arguments = "-m uvicorn app.main:app --app-dir `"$BackendDir`" --host 127.0.0.1 --port $Port --log-level info"

try {
    $backendProcess = Start-Process `
        -FilePath $PythonExe `
        -ArgumentList $arguments `
        -WorkingDirectory $Root `
        -WindowStyle Minimized `
        -RedirectStandardOutput $StdoutLog `
        -RedirectStandardError $StderrLog `
        -PassThru
}
catch {
    Write-Host "Could not launch Python backend: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}

# Do not open the browser until the backend returns a valid OMNIMESH health response.
$deadline = (Get-Date).AddSeconds(45)
$ready = $false
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Milliseconds 500
    if (Test-OmniMeshApi) {
        $ready = $true
        break
    }
    $backendProcess.Refresh()
    if ($backendProcess.HasExited) { break }
}

if (-not $ready) {
    Write-Host 'OMNIMESH backend failed to become ready.' -ForegroundColor Red
    Write-Host "Backend stdout: $StdoutLog"
    Write-Host "Backend stderr: $StderrLog"
    if (Test-Path $StderrLog) {
        Write-Host '--- BACKEND ERROR ---' -ForegroundColor Yellow
        Get-Content $StderrLog -Tail 80
    }
    if (Test-Path $StdoutLog) {
        Write-Host '--- BACKEND OUTPUT ---' -ForegroundColor Yellow
        Get-Content $StdoutLog -Tail 40
    }
    exit 1
}

Write-Host 'OMNIMESH backend is ready. Opening the website...'
Start-Process $BaseUrl
exit 0
