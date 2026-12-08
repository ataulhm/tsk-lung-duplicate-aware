# Run every Paper 1 experiment with the PyTorch backend (Windows PowerShell).
# Usage, from the repository folder with your PyTorch environment active:
#     .\run_all_torch.ps1                 # GPU if PyTorch sees one
#     .\run_all_torch.ps1 -Device cpu     # force CPU (often as fast for these small models)
param([string]$Device = "", [string]$Out = "results_torch")
$ErrorActionPreference = "Stop"
$env:NF_BACKEND = "torch"   # default backend; set explicitly for clarity
if ($Device -ne "") { $env:NF_DEVICE = $Device }
$root = $PSScriptRoot
$o = Join-Path $root $Out
Push-Location (Join-Path $root "src")
try {
    python check_torch.py
    python duplicate_audit.py "$o\main"
    python run_cv_experiments.py D2 "$o\main"
    python run_cv_experiments.py D1 "$o\main"
    python summarize_results.py "$o\main"
    python make_figure1.py "$o\main" "$o\figures"
    python es_sensitivity.py D2 "$o\es_sensitivity"
    python es_sensitivity.py D1 "$o\es_sensitivity"
    foreach ($d in "D1", "D2") {
        python rule_stability_shap.py $d "$o\main"
        python rule_stability_shap.py $d "$o\main" 8
        python consensus_rules.py $d "$o\consensus"
    }
    if (Test-Path "..\data\pairing\cv_cnn_features.npy") { python ct_pairing_control.py "$o\pairing" }
    else { Write-Host "Skipping the CT pairing control: data\pairing\cv_cnn_features.npy not found." }
}
finally { Pop-Location }
Write-Host "Done. Results in $o"
