Set-Location $PSScriptRoot
. .\scripts\env.ps1
$env:UV_HTTP_TIMEOUT = '600'
$env:UV_CONCURRENT_DOWNLOADS = '6'
if (!(Test-Path $python)) {
    uv venv --python 3.11 .venv
    if ($LASTEXITCODE) { throw 'Python installation failed' }
}
uv pip install --python $python -r scripts/lab.txt -c scripts/locked.txt
if ($LASTEXITCODE) { throw 'Dependency installation failed' }
& $python scripts/download.py
if ($LASTEXITCODE) { throw 'Model installation failed' }
