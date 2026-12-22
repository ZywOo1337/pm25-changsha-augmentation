param([string]$OutputDirectory = '')
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$experimentPython = 'D:\anaconda\python.exe'
if (-not $OutputDirectory) {
    $runClock = [System.TimeZoneInfo]::ConvertTimeBySystemTimeZoneId([DateTime]::UtcNow,'China Standard Time')
    $OutputDirectory = Join-Path (Join-Path $PSScriptRoot 'outputs') ('checkpoint_optimization_' + $runClock.ToString('yyyyMMdd_HHmmss'))
}
& $experimentPython -m unittest discover -s (Join-Path $PSScriptRoot 'tests') -v
if ($LASTEXITCODE -ne 0) { throw 'Core checks failed' }
& $experimentPython (Join-Path $PSScriptRoot 'run_gan_checkpoint_reconstruction.py') --output $OutputDirectory
if ($LASTEXITCODE -ne 0) { throw 'Reconstruction/checkpoint experiment failed' }
& $experimentPython (Join-Path $PSScriptRoot 'report_gan_checkpoint_reconstruction.py') --output $OutputDirectory
if ($LASTEXITCODE -ne 0) { throw 'Checkpoint report failed' }
& $experimentPython (Join-Path $PSScriptRoot 'diagnose_checkpoint_noise.py') --output $OutputDirectory
if ($LASTEXITCODE -ne 0) { throw 'Paired GAN noise diagnosis failed' }
$denseOutput = Join-Path $OutputDirectory 'dense_early'
& $experimentPython (Join-Path $PSScriptRoot 'run_dense_early_checkpoint.py') --batch $OutputDirectory --output $denseOutput
if ($LASTEXITCODE -ne 0) { throw 'Dense early checkpoint diagnosis failed' }
$scalingOutput = Join-Path $OutputDirectory 'svr_scaling'
& $experimentPython (Join-Path $PSScriptRoot 'compare_svr_scaling.py') --source $OutputDirectory --output $scalingOutput
if ($LASTEXITCODE -ne 0) { throw 'SVR preprocessing control failed' }
& $experimentPython (Join-Path $PSScriptRoot 'verify_checkpoint_round.py') --batch $OutputDirectory --dense $denseOutput --scaling $scalingOutput
if ($LASTEXITCODE -ne 0) { throw 'Result verification and packaging failed' }
Write-Output ('Completed checkpoint/reconstruction optimization: ' + $OutputDirectory)
