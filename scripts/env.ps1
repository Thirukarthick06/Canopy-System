$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot)
foreach ($dir in '.cache/tmp','models/audio','models/image','uploads','results','logs','samples/audio','samples/images') {
    New-Item -Force -ItemType Directory $dir | Out-Null
}
foreach ($key in 'UV_CACHE_DIR','UV_PYTHON_INSTALL_DIR','KAGGLEHUB_CACHE','HF_HOME','TORCH_HOME','MPLCONFIGDIR','YOLO_CONFIG_DIR','KERAS_HOME','XDG_CACHE_HOME') {
    Set-Item "Env:$key" "$PWD\.cache\$key"
}
$env:TEMP = $env:TMP = "$PWD\.cache\tmp"
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '4'
$env:TF_ENABLE_ONEDNN_OPTS = '1'
$python = "$PWD\.venv\Scripts\python.exe"
