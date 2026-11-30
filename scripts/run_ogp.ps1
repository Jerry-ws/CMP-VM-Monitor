# Resumable runner for the OGP-style baseline and its GP-setting ablation. CPU only.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:OGP_WORKERS = "6"
$env:PYTHONUNBUFFERED = "1"
$py = ".venv\Scripts\python.exe"
& $py -u src\ogp_exp.py run ogp *>> results\ogp_progress.log
& $py -u src\ogp_exp.py run ogpabl *>> results\ogp_progress.log
