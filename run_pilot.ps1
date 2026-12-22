$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$artifactPython = 'C:\Users\Public\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
$modelPython = 'D:\anaconda\python.exe'
& $artifactPython (Join-Path $PSScriptRoot 'prepare_dataset.py')
if ($LASTEXITCODE -ne 0) { throw 'Dataset preparation failed' }
& $modelPython (Join-Path $PSScriptRoot 'tests\test_core.py')
if ($LASTEXITCODE -ne 0) { throw 'Core checks failed' }
& $modelPython (Join-Path $PSScriptRoot 'run_experiment.py') --config (Join-Path $PSScriptRoot 'configs\pilot.json') --output (Join-Path $PSScriptRoot 'outputs\pilot')
if ($LASTEXITCODE -ne 0) { throw 'Experiment failed' }
