param([string]$OutputDirectory = '')
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$experimentPython = 'D:\anaconda\python.exe'
if (-not $OutputDirectory) {
    $runClock = [System.TimeZoneInfo]::ConvertTimeBySystemTimeZoneId([DateTime]::UtcNow,'China Standard Time')
    $OutputDirectory = Join-Path (Join-Path $PSScriptRoot 'outputs') ('quota_alignment_' + $runClock.ToString('yyyyMMdd_HHmmss'))
}
& $experimentPython (Join-Path $PSScriptRoot 'tests\test_core.py')
if ($LASTEXITCODE -ne 0) { throw 'Core checks failed' }
& $experimentPython (Join-Path $PSScriptRoot 'optimize_quota_alignment.py') --output $OutputDirectory
if ($LASTEXITCODE -ne 0) { throw 'Quota alignment experiment failed' }
& $experimentPython (Join-Path $PSScriptRoot 'rolling_baseline_diagnosis.py') --output (Join-Path $OutputDirectory 'historical_rolling')
if ($LASTEXITCODE -ne 0) { throw 'Historical rolling diagnosis failed' }
$followupOutput = Join-Path $OutputDirectory 'fixed_followup'
& $experimentPython (Join-Path $PSScriptRoot 'followup_fixed_diagnoses.py') --round4 $OutputDirectory --output $followupOutput
if ($LASTEXITCODE -ne 0) { throw 'Fixed follow-up diagnosis failed' }
& $experimentPython (Join-Path $PSScriptRoot 'report_optimization_diagnoses.py') --round4 $OutputDirectory --rolling (Join-Path $OutputDirectory 'historical_rolling') --followup $followupOutput --report (Join-Path $OutputDirectory '本轮优化结论与下一轮路线.md')
if ($LASTEXITCODE -ne 0) { throw 'Diagnostic summary report failed' }
Write-Output ('Completed quota alignment, rolling validation, fixed follow-up and reports: ' + $OutputDirectory)
