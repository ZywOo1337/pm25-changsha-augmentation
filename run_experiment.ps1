param(
    [ValidateSet('pilot','full','controlled_pilot','controlled_stable_pilot','controlled_stable_full')]
    [string]$Profile = 'controlled_stable_pilot',
    [string]$OutputDirectory = ''
)
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$artifactPython = 'C:\Users\Public\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
$modelPython = 'D:\anaconda\python.exe'
if (-not $OutputDirectory) {
    $runName = $Profile + '_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
    $OutputDirectory = Join-Path (Join-Path $PSScriptRoot 'outputs') $runName
}
& $artifactPython (Join-Path $PSScriptRoot 'prepare_dataset.py')
if ($LASTEXITCODE -ne 0) { throw 'Dataset preparation failed' }
& $modelPython (Join-Path $PSScriptRoot 'tests\test_core.py')
if ($LASTEXITCODE -ne 0) { throw 'Core checks failed' }
& $modelPython (Join-Path $PSScriptRoot 'run_experiment.py') --config (Join-Path $PSScriptRoot ('configs\' + $Profile + '.json')) --output $OutputDirectory
if ($LASTEXITCODE -ne 0) { throw 'Experiment failed' }
& $modelPython (Join-Path $PSScriptRoot 'analyze_results.py') --output $OutputDirectory --fixed-ratio 0.25
if ($LASTEXITCODE -ne 0) { throw 'Result analysis failed' }
Write-Output ('Completed experiment: ' + $OutputDirectory)
