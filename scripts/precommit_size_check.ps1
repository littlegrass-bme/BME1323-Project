# Pre-commit size and safety gate for BME1323-Project
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\precommit_size_check.ps1
#
# Blocks the commit (exit 1) when a staged file:
#   1. is larger than 5 MB,
#   2. lives under a raw-data / cache / weights path,
#   3. has a forbidden data or archive extension,
#   4. is one of the regenerable per-image intermediates that must stay local.
#
# Installed through scripts/git-hooks/pre-commit (POSIX shell wrapper).
# PowerShell 5.1 compatible: no ternaries, no `??`, no `5 MB` with a space.

$ErrorActionPreference = "Stop"

$MaxBytes = 5MB
$Forbidden = @("ddi_data/", "DermaCon_data/", "cache/", "weights/", "checkpoints/", "data/", "归档/")
$ForbiddenExt = @(".npy", ".npz", ".pth", ".pt", ".bin", ".ckpt", ".safetensors", ".onnx", ".pkl", ".joblib", ".h5", ".zip", ".tar", ".gz", ".7z", ".rar")

# Regenerable per-image intermediates under outputs/predictions/.
# They are rebuildable from src/03_run_cv.py and src/05_robustness.py, so they
# must never enter the remote. The core deliverable oof_probabilities.csv is
# deliberately absent from this list and stays tracked.
$RegenerableNames = @(
    "inner_oof_probs.csv",
    "oof_by_threshold.csv",
    "per_image_runtime.csv",
    "fold_params.json"
)
$RegenerablePrefix = "outputs/predictions/"

# Always operate on the repository root, no matter where the caller stands.
$RepoRoot = $null
try {
    $RepoRoot = (git rev-parse --show-toplevel 2>$null)
} catch {
    $RepoRoot = $null
}
if (-not $RepoRoot) {
    $RepoRoot = Split-Path -Parent $PSScriptRoot
}
Set-Location -LiteralPath $RepoRoot

$staged = git diff --cached --name-only --diff-filter=ACMR
if (-not $staged) {
    Write-Host "[gate] staged set is empty, nothing to check."
    exit 0
}

$failed = $false
$total = 0
$largest = 0
$largestPath = ""
$rows = @()
foreach ($f in $staged) {
    $norm = $f -replace '\\', '/'
    $full = Join-Path $RepoRoot $f
    if (-not (Test-Path -LiteralPath $full)) { continue }
    $len = (Get-Item -LiteralPath $full).Length
    $total += $len
    $rows += [pscustomobject]@{ MB = [math]::Round($len / 1MB, 3); Path = $norm }
    if ($len -gt $largest) {
        $largest = $len
        $largestPath = $norm
    }

    if ($len -gt $MaxBytes) {
        Write-Host "[gate] FAIL oversized (>5 MB): $norm  $([math]::Round($len/1MB,2)) MB" -ForegroundColor Red
        $failed = $true
    }
    foreach ($p in $Forbidden) {
        if ($norm.StartsWith($p)) {
            Write-Host "[gate] FAIL forbidden path: $norm" -ForegroundColor Red
            $failed = $true
        }
    }
    $ext = [System.IO.Path]::GetExtension($norm).ToLower()
    if ($ForbiddenExt -contains $ext) {
        Write-Host "[gate] FAIL forbidden extension: $norm" -ForegroundColor Red
        $failed = $true
    }
    # Regenerable prediction intermediates: match the four exact filenames only
    # under outputs/predictions/, so unrelated files with the same name elsewhere
    # are not blocked.
    if ($norm.StartsWith($RegenerablePrefix)) {
        $base = $norm.Substring($RegenerablePrefix.Length)
        if ($RegenerableNames -contains $base) {
            Write-Host "[gate] FAIL regenerable prediction intermediate must not be committed: $norm" -ForegroundColor Red
            $failed = $true
        }
    }
}

$rows | Sort-Object MB -Descending | Select-Object -First 15 | Format-Table -AutoSize | Out-String | Write-Host
if ($largestPath -ne "") {
    Write-Host ("[gate] largest staged blob: {0} ({1:N2} MB)" -f $largestPath, ($largest / 1MB))
} else {
    Write-Host "[gate] largest staged blob: none (all staged paths missing from the worktree)"
}
Write-Host ("[gate] staged files: {0}, total: {1:N2} MB" -f $staged.Count, ($total / 1MB))

if ($failed) {
    Write-Host "[gate] BLOCKED. Fix .gitignore or unstage the offending files." -ForegroundColor Red
    exit 1
}
Write-Host "[gate] PASS." -ForegroundColor Green
exit 0
