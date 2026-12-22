param([string]$OutputDirectory = '')
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$modelPython = 'D:\anaconda\python.exe'
if (-not $OutputDirectory) {
    $localRunTime = [System.TimeZoneInfo]::ConvertTimeBySystemTimeZoneId([DateTime]::UtcNow,'China Standard Time')
    $runName = 'optimization_' + $localRunTime.ToString('yyyyMMdd_HHmmss')
    $OutputDirectory = Join-Path (Join-Path $PSScriptRoot 'outputs') $runName
}
& $modelPython (Join-Path $PSScriptRoot 'tests\test_core.py')
if ($LASTEXITCODE -ne 0) { throw 'Core checks failed' }
& $modelPython (Join-Path $PSScriptRoot 'optimize_experiment.py') --output $OutputDirectory
if ($LASTEXITCODE -ne 0) { throw 'Optimization failed' }
& $modelPython (Join-Path $PSScriptRoot 'report_optimization.py') --output $OutputDirectory
if ($LASTEXITCODE -ne 0) { throw 'Optimization report failed' }
$acceptanceOutput = Join-Path $OutputDirectory 'physical_acceptance_round'
& $modelPython (Join-Path $PSScriptRoot 'optimize_physical_acceptance.py') --batch $OutputDirectory --output $acceptanceOutput
if ($LASTEXITCODE -ne 0) { throw 'Physical acceptance round failed' }
& $modelPython (Join-Path $PSScriptRoot 'report_physical_acceptance.py') --output $acceptanceOutput
if ($LASTEXITCODE -ne 0) { throw 'Physical acceptance report failed' }
Write-Output ('Completed optimization batch: ' + $OutputDirectory)
