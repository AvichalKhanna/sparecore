# Installs SpareCore engine for this Windows user. No admin rights, nothing outside its own folder and the user's PATH.
#
#   irm https://raw.githubusercontent.com/AvichalKhanna/sparecore/main/install.ps1 | iex
#
# Set before running, all optional:
#   $env:SPARECORE_VERSION  a release tag such as v0.1.0 (default: the newest)
#   $env:SPARECORE_ZIP      a zip already on this PC, with its .sha256 file beside it (no download)
#   $env:SPARECORE_DIR      the folder to install into
#   $env:SPARECORE_NO_START 1: do not start SpareCore when the install is done
& {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'   # Windows PowerShell's progress bar makes downloads many times slower
    $repo = 'AvichalKhanna/sparecore'
    $file = 'sparecore-engine-windows-x64.zip'
    $dir = if ($env:SPARECORE_DIR) { $env:SPARECORE_DIR } else { Join-Path $env:LOCALAPPDATA 'Programs\SpareCore Engine' }
    $dir = [IO.Path]::GetFullPath($dir).TrimEnd('\')
    $new = "$dir.new"; $old = "$dir.old"

    function Stop-Install($why) { throw "SpareCore engine was not installed: $why" }

    # --- can this PC run it?
    if ($env:OS -ne 'Windows_NT' -or -not [Environment]::Is64BitOperatingSystem) { Stop-Install 'it needs 64-bit Windows 10 or 11.' }
    if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { Stop-Install 'Windows on ARM is not supported.' }
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        $card = & $smi.Source --query-gpu=name,driver_version --format=csv,noheader 2>$null | Select-Object -First 1
        Write-Host "Graphics card: $card"
    } else {
        Write-Host 'No NVIDIA driver was found. The engine will run on the processor only, which is much slower.' -ForegroundColor Yellow
        Write-Host 'With an NVIDIA card (GTX 16 series or newer), install its driver from nvidia.com/drivers.'
    }
    $drive = New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($dir))
    if ($drive.AvailableFreeSpace -lt 300MB) { Stop-Install "drive $($drive.Name) has less than 300 MB free. Set `$env:SPARECORE_DIR to a folder on another drive." }
    $prefix = "$dir\"
    $running = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith($prefix, 'OrdinalIgnoreCase') }
    if ($running) { Stop-Install 'it is running now. Stop it (Ctrl+C in its window) and try again.' }
    if ((Test-Path $dir) -and (Get-ChildItem $dir -Force | Select-Object -First 1) -and -not (Test-Path "$dir\app\cli.py")) {
        Stop-Install "$dir already holds something else."
    }

    # --- the download and its checksum
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("sparecore-" + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory $tmp | Out-Null
    try {
        if ($env:SPARECORE_ZIP) {
            $zip = (Resolve-Path -LiteralPath $env:SPARECORE_ZIP).Path
            $sums = "$zip.sha256"
        } else {
            [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
            $from = if ($env:SPARECORE_VERSION) { "https://github.com/$repo/releases/download/$($env:SPARECORE_VERSION)" }
                    else { "https://github.com/$repo/releases/latest/download" }
            $zip = Join-Path $tmp $file
            $sums = "$zip.sha256"
            Write-Host "Downloading $from/$file"
            Invoke-WebRequest "$from/$file" -OutFile $zip -UseBasicParsing
            Invoke-WebRequest "$from/$file.sha256" -OutFile $sums -UseBasicParsing
        }
        $want = ((Get-Content -LiteralPath $sums -TotalCount 1) -split '\s+')[0]
        $have = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
        if ($want -notmatch '^[0-9a-fA-F]{64}$' -or $have -ne $want) { Stop-Install 'the download does not match its checksum.' }

        # --- unpack beside the old version, then swap, so a failure leaves the old one working
        foreach ($d in $new, $old) { if (Test-Path $d) { Remove-Item -LiteralPath $d -Recurse -Force } }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [IO.Compression.ZipFile]::ExtractToDirectory($zip, $new)
        $version = & "$new\python\python.exe" "$new\app\cli.py" --version
        if ($LASTEXITCODE -ne 0) { Stop-Install 'the program does not start on this PC.' }
        if (Test-Path $dir) { Move-Item -LiteralPath $dir $old }
        try { Move-Item -LiteralPath $new $dir }
        catch { if (Test-Path $old) { Move-Item -LiteralPath $old $dir }; throw }
        if (Test-Path $old) { Remove-Item -LiteralPath $old -Recurse -Force }
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
        if (Test-Path $new) { Remove-Item -LiteralPath $new -Recurse -Force -ErrorAction SilentlyContinue }
    }

    # --- the sparecore command: the folder goes on the user's PATH, whose %VARIABLES% stay as they are
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
    try {
        $path = [string]$key.GetValue('Path', '', 'DoNotExpandEnvironmentNames')
        if (($path -split ';' | ForEach-Object { $_.TrimEnd('\') }) -notcontains $dir) {
            $key.SetValue('Path', (@($path.TrimEnd(';'), $dir) | Where-Object { $_ }) -join ';', 'ExpandString')
            [Environment]::SetEnvironmentVariable('SPARECORE_PATH_CHANGED', $null, 'User')   # tells open programs
        }
    } finally { $key.Close() }
    if (($env:Path -split ';') -notcontains $dir) { $env:Path = "$env:Path;$dir" }

    Write-Host ''
    Write-Host "$version is installed in $dir" -ForegroundColor Green
    $first = Get-Command sparecore -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($first -and $first.Source -ne "$dir\sparecore.cmd") {
        Write-Host "Another program already answers to 'sparecore': $($first.Source)" -ForegroundColor Yellow
        Write-Host "This one is: & '$dir\sparecore.cmd'"
    }
    # the commands, then SpareCore itself with the best model on this PC
    if ($env:SPARECORE_NO_START -ne '1' -and [Environment]::UserInteractive -and -not [Console]::IsInputRedirected) {
        & "$dir\sparecore.cmd" start
    } else {
        & "$dir\sparecore.cmd" help
    }
}
