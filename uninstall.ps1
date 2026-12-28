# Removes SpareCore engine. Run the copy in its folder:  powershell -ExecutionPolicy Bypass -File uninstall.ps1
# Downloaded models are kept, and the folder they are in is shown.
$ErrorActionPreference = 'Stop'
$dir = $PSScriptRoot.TrimEnd('\')
if (-not (Test-Path "$dir\app\cli.py") -or -not (Test-Path "$dir\python\python.exe")) { throw "$dir is not an installed SpareCore engine." }
$running = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith("$dir\", 'OrdinalIgnoreCase') }
if ($running) { throw 'SpareCore engine is running. Stop it (Ctrl+C in its window) and try again.' }
$models = & "$dir\python\python.exe" "$dir\app\cli.py" models
$key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
try {
    $path = [string]$key.GetValue('Path', '', 'DoNotExpandEnvironmentNames')
    $keep = $path -split ';' | Where-Object { $_ -and $_.TrimEnd('\') -ne $dir }
    if (($path -split ';' | ForEach-Object { $_.TrimEnd('\') }) -contains $dir) { $key.SetValue('Path', $keep -join ';', 'ExpandString') }
} finally { $key.Close() }
Set-Location $env:TEMP
Remove-Item -LiteralPath $dir -Recurse -Force
Write-Host 'SpareCore engine is removed.'
Write-Host "$models. Delete that folder yourself if you no longer want them."
