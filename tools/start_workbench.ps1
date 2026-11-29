param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8011,
    [ValidateSet('auto', 'cpu', 'cuda')]
    [string]$Device = 'auto'
)

$projectRoot = Split-Path $PSScriptRoot -Parent
$previousPath = $env:PYTHONPATH
$previousDevice = $env:GGP_DEVICE
$previousUtf8 = $env:PYTHONUTF8
$localRuntime = @('outputs/geo-runtime', 'outputs/.wv3-deps') | ForEach-Object {
    $candidate = Join-Path $projectRoot $_
    if (Test-Path -LiteralPath $candidate -PathType Container) { $candidate }
}

Push-Location -LiteralPath $projectRoot
try {
    $pathEntries = @($localRuntime) + @($previousPath) | Where-Object { $_ }
    $env:PYTHONPATH = $pathEntries -join [IO.Path]::PathSeparator
    $env:GGP_DEVICE = $Device
    $env:PYTHONUTF8 = '1'
    python -m uvicorn app:app --host 127.0.0.1 --port $Port
} finally {
    Pop-Location
    $env:PYTHONPATH = $previousPath
    $env:GGP_DEVICE = $previousDevice
    $env:PYTHONUTF8 = $previousUtf8
}
