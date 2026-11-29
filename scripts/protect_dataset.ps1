<#
.SYNOPSIS
    Protects the raw dataset in data/raw/ from accidental modification.
.DESCRIPTION
    1. Marks all CSV and ZIP files in data/raw/ as Read-Only (+R).
    2. Verifies SHA-256 checksums against data/raw/checksums.sha256 (if present).
    3. Installs a Git pre-commit hook to block accidental edits/deletions to data/raw/.
#>

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$RawDir = Join-Path $RepoRoot "data\raw"
$ChecksumFile = Join-Path $RawDir "checksums.sha256"

Write-Host "Applying Read-Only (+R) attribute to raw dataset files..."
Get-ChildItem -Path $RawDir -Recurse -File -Include *.csv, *.zip | ForEach-Object {
    attrib +R $_.FullName
    Write-Host "  Locked: $($_.FullName)"
}

if (Test-Path $ChecksumFile) {
    Write-Host "`nVerifying SHA-256 checksums..."
    $lines = Get-Content $ChecksumFile | Where-Object { $_.Trim() -ne "" }
    foreach ($line in $lines) {
        $parts = $line -split "\s+", 2
        $expectedHash = $parts[0].Trim().ToUpper()
        $relPath = $parts[1].Trim()
        $fullPath = Join-Path $RepoRoot $relPath
        if (-not (Test-Path $fullPath)) {
            throw "Missing dataset file: $relPath"
        }
        $actualHash = (Get-FileHash -Path $fullPath -Algorithm SHA256).Hash.ToUpper()
        if ($actualHash -ne $expectedHash) {
            throw "Checksum mismatch for $relPath! Expected $expectedHash, got $actualHash"
        }
        Write-Host "  OK: $relPath"
    }
}

$HookDir = Join-Path $RepoRoot ".git\hooks"
if (Test-Path $HookDir) {
    $HookPath = Join-Path $HookDir "pre-commit"
    $HookContent = @'
#!/bin/sh
# Block accidental modifications or deletions of tracked files in data/raw/
changed_raw=$(git diff --cached --name-status -- data/raw/ | grep -E '^(M|D|R)' || true)
if [ -n "$changed_raw" ]; then
    echo "ERROR: Attempted to modify or delete protected raw dataset files in data/raw/:"
    echo "$changed_raw"
    echo "If this is intentional, bypass with: git commit --no-verify"
    exit 1
fi
'@
    [System.IO.File]::WriteAllText($HookPath, ($HookContent -replace "`r`n", "`n"))
    Write-Host "`nInstalled Git pre-commit hook at .git/hooks/pre-commit"
}

Write-Host "`nDataset protection complete."
