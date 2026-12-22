param([ValidateRange(1024,65535)][int]$Port = 8000)
Set-Location $PSScriptRoot
. .\scripts\env.ps1
if (!(Test-Path $python)) { throw 'Run .\setup.ps1 first' }
$ready = $false
foreach ($candidate in $Port..([Math]::Min(65535, $Port + 10))) {
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $candidate)
    try {
        $listener.Start()
        $ready = $true
        break
    } catch [System.Net.Sockets.SocketException] {
        Write-Host "Port $candidate unavailable. Trying the next local port."
    } finally {
        $listener.Stop()
    }
}
if (!$ready) { throw 'No local port available. Try another range with .\start.ps1 -Port 8100' }
Write-Host "Canopy at http://127.0.0.1:$candidate"
& $python -m uvicorn backend.main:app --host 127.0.0.1 --port $candidate
if ($LASTEXITCODE) { throw 'Canopy stopped with a server error.' }
