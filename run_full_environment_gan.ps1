param([string]$OutputDirectory = '')
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$experimentPython = 'D:\anaconda\python.exe'
if (-not $OutputDirectory) {
    $runClock = [System.TimeZoneInfo]::ConvertTimeBySystemTimeZoneId([DateTime]::UtcNow,'China Standard Time')
    $OutputDirectory = Join-Path (Join-Path $PSScriptRoot 'outputs') ('full_environment_gan_' + $runClock.ToString('yyyyMMdd_HHmmss'))
}
& $experimentPython -m unittest discover -s (Join-Path $PSScriptRoot 'tests') -v
if ($LASTEXITCODE -ne 0) { throw 'Core checks failed' }
& $experimentPython (Join-Path $PSScriptRoot 'run_full_environment_gan.py') --output $OutputDirectory
if ($LASTEXITCODE -ne 0) { throw 'Full environmental GAN experiment failed' }
& $experimentPython (Join-Path $PSScriptRoot 'report_full_environment_gan.py') --output $OutputDirectory
if ($LASTEXITCODE -ne 0) { throw 'Full environmental GAN report failed' }
& $experimentPython (Join-Path $PSScriptRoot 'diagnose_full_gan_diversity.py') --output $OutputDirectory
if ($LASTEXITCODE -ne 0) { throw 'GAN noise diversity diagnosis failed' }
& $experimentPython (Join-Path $PSScriptRoot 'verify_and_package_full_gan.py') --output $OutputDirectory
if ($LASTEXITCODE -ne 0) { throw 'Saved experiment verification failed' }
Write-Output ('Completed full environmental GAN experiment: ' + $OutputDirectory)
