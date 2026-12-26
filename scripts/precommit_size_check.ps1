# Check the staged tree only. Run directly or through scripts/git-hooks/pre-commit.
# The script uses Windows PowerShell 5.1-compatible APIs.
$ErrorActionPreference = "Stop"

$maxBytes = 5MB
$privateFolder = '(^|/)(ddi_data|PAD-UFES-20|DermaCon_data|data|cache|weights|checkpoints|models|归档)/'
$privateExt = '\.(npy|npz|pth|pt|bin|ckpt|safetensors|onnx|pkl|joblib|h5|hdf5|zip|tar|tgz|gz|7z|rar)$'
$predictionFolder = '^outputs/(?:(?:pad|fairness|archive/dermacon)/predictions|reviewed/(?:[^/]+/)*predictions)/'
$publicDdiPrediction = '^outputs/ddi/predictions/(oof_probabilities|inclusion_manifest)\.csv$'
$publicPadParams = '^outputs/pad/predictions/pad_fold_params\.json$'
$patientToken = '(?i)\b(?:PAT[_-]?\d+|SUB\d{4,})(?:[|_-][a-z0-9][a-z0-9_.-]*)*\b'
$identifierKey = '(?:patient_id|subject_id|lesion_key|img_id)'
$identifierField = '(?im)"' + $identifierKey + '"\s*:\s*("(?!")[^"\r\n]+?"|\d+)\s*[,}]'
$identifierHeader = '(?i)(^|[,;|\t])\s*"?' + $identifierKey + '"?\s*(?=[,;|\t]|$)'
$dermaconImages = '(?i)"[^"\r\n/\\]+\.(?:jpg|jpeg|png)"'
$textTypes = @('.csv', '.tsv', '.json', '.jsonl', '.md', '.txt', '.html', '.py')

function Read-Git([string]$Arguments) {
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName = "git"
    $info.Arguments = $Arguments
    $info.WorkingDirectory = (Get-Location).ProviderPath
    $info.UseShellExecute = $false
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $info.StandardOutputEncoding = [Text.Encoding]::UTF8
    $process = [Diagnostics.Process]::Start($info)
    try {
        $errorRead = $process.StandardError.ReadToEndAsync()
        $output = $process.StandardOutput.ReadToEnd()
        $process.WaitForExit()
        $null = $errorRead.GetAwaiter().GetResult()
        if ($process.ExitCode -ne 0) {
            throw "Git $($Arguments.Split(' ')[0]) failed (exit $($process.ExitCode))."
        }
        return $output
    } finally {
        $process.Dispose()
    }
}

function Get-RecordSignals([string]$Blob, [string]$Path) {
    $pattern = $patientToken
    if ($Path -match '\.jsonl?$') {
        $pattern += '|' + $identifierField
    }
    if ($Path -match '^outputs/archive/dermacon/') {
        $pattern += '|' + $dermaconImages
    }
    $signals = @{}
    foreach ($match in [regex]::Matches($Blob, $pattern)) {
        if ($match.Value -match '^"lesion_key"\s*:\s*"patient_id\s*(?:\+|\|)\s*lesion_id"\s*[,}]$') {
            continue
        }
        $signals[$match.Value]++
    }
    if ($Path -match '\.(?:csv|tsv)$') {
        $lines = $Blob.TrimStart([char]0xFEFF) -split '\r?\n', 2
        if ($lines.Length -gt 1 -and $lines[0] -match $identifierHeader) {
            # These columns identify records even when the values use an unknown format.
            $signals['[identifier column]'] = [regex]::Matches($lines[1], '(?m)^\S.*$').Count
        }
    }
    return $signals
}

$raw = Read-Git 'diff --cached --raw -z --no-abbrev --no-renames --no-ext-diff --diff-filter=AMT'
$entries = $raw.Split([char]0)
if ($entries.Count -eq 1) {
    Write-Host "[gate] staged set is empty, nothing to check."
    exit 0
}

$failed = $false
$total = [int64]0
$largest = [int64]0
$count = 0
for ($i = 0; $i -lt $entries.Count - 1; $i += 2) {
    $record = $entries[$i]
    $path = $entries[$i + 1]
    if ($record -notmatch '^:\d{6} (\d{6}) ([a-f0-9]{40,64}) ([a-f0-9]{40,64}) [AMT]$') {
        throw "Unexpected staged diff record."
    }
    $mode, $oldObject, $newObject = $Matches[1], $Matches[2], $Matches[3]
    $displayPath = ([regex]::Replace($path, $patientToken, '[record identifier]') -replace '[\r\n\t]', ' ')
    $reasons = @()
    $count++
    if ($path -match $privateFolder) { $reasons += "raw-data or cache directory" }
    if ($path -match $privateExt) { $reasons += "private data/model/archive extension" }
    if (($path -match $predictionFolder -and $path -notmatch $publicPadParams) -or
        ($path -match '^outputs/(ddi/)?predictions/' -and $path -notmatch $publicDdiPrediction)) {
        $reasons += "private prediction directory"
    }

    if ($mode -ne '160000') {
        $len = [int64](Read-Git "cat-file -s $newObject").Trim()
        $total += $len
        $largest = [Math]::Max($largest, $len)
        if ($len -gt $maxBytes) { $reasons += "staged blob exceeds 5 MiB" }
        if ($reasons.Count -eq 0 -and $textTypes -contains [IO.Path]::GetExtension($path)) {
            $signals = Get-RecordSignals (Read-Git "cat-file blob $newObject") $path
            if ($signals.Count -gt 0) {
                $priorSignals = @{}
                if ($oldObject -notmatch '^0+$') {
                    $priorSignals = Get-RecordSignals (Read-Git "cat-file blob $oldObject") $path
                }
                foreach ($signal in $signals.Keys) {
                    if ($signals[$signal] -gt [int]$priorSignals[$signal]) {
                        $reasons += "new or expanded record identifiers"
                        break
                    }
                }
            }
        }
    }

    if ($reasons.Count -gt 0) {
        Write-Host "[gate] FAIL $displayPath ($($reasons -join ', '))" -ForegroundColor Red
        $failed = $true
    }
}

Write-Host ("[gate] staged files: {0}, total: {1:N2} MiB, largest blob: {2:N2} MiB" -f $count, ($total / 1MB), ($largest / 1MB))
if ($failed) { exit 1 }
Write-Host "[gate] PASS." -ForegroundColor Green
exit 0
