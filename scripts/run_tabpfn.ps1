# Resumable runner for the TabPFN grid (finished cells are skipped). GPU.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:TABPFN_GPU_WORKERS = "2"
$env:PYTHONUNBUFFERED = "1"
$py = ".venv\Scripts\python.exe"
$env:TABPFN_RATES = "0.1"
& $py -u src\tabpfn_exp.py main *>> results\tabpfn_progress.log
$env:TABPFN_RATES = ""
& $py -u src\tabpfn_exp.py main *>> results\tabpfn_progress.log
& $py -u src\tabpfn_exp.py nobias *>> results\tabpfn_progress.log
& $py -u src\tabpfn_exp.py recovery *>> results\tabpfn_progress.log
