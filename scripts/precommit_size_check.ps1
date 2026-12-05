# Pre-commit size and safety gate for BME1323-Project
# Usage: pwsh -File scripts\precommit_size_check.ps1
# Exits 1 if any staged file is > 5 MB or lives in a forbidden data path.

$ErrorActionPreference = "Stop"

$MaxBytes = 5 MB
$Forbidden = @("ddi_data/", "DermaCon_data/", "cache/", "weights/", "checkpoints/", "data/", "归档/")
$ForbiddenExt = @(".npy", ".npz", ".pth", ".pt", ".bin", ".ckpt", ".safetensors", ".onnx", ".pkl", ".joblib", ".h5", ".zip", ".tar", ".gz", ".7z", ".rar")

$staged = git diff --cached --name-only --diff-filter=ACMR
if (-not $staged) {
    Write-Host "[gate] staged set is empty, nothing to check."
    exit 0
}

$failed = $false
$total = 0
$rows = @()
foreach ($f in $staged) {
    $full = Join-Path (Get-Location) $f
    if (-not (Test-Path -LiteralPath $full)) { continue }
    $len = (Get-Item -LiteralPath $full).Length
    $total += $len
    $norm = $f -replace '\\', '/'
    $rows += [pscustomobject]@{ MB = [math]::Round($len / 1MB, 3); Path = $norm }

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
}

$rows | Sort-Object MB -Descending | Select-Object -First 15 | Format-Table -AutoSize | Out-String | Write-Host
Write-Host ("[gate] staged files: {0}, total: {1:N2} MB" -f $staged.Count, ($total / 1MB))

if ($failed) {
    Write-Host "[gate] BLOCKED. Fix .gitignore or unstage the offending files." -ForegroundColor Red
    exit 1
}
Write-Host "[gate] PASS." -ForegroundColor Green
exit 0
