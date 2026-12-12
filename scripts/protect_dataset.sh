#!/usr/bin/env bash
# macOS/Linux counterpart to scripts/protect_dataset.ps1
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW_DIR="$REPO_ROOT/data/raw"
CHECKSUM_FILE="$RAW_DIR/checksums.sha256"

echo "Setting raw CSV files to read-only..."
find "$RAW_DIR" -type f \( -name '*.csv' -o -name '*.zip' \) -exec chmod a-w {} +

if [ -f "$CHECKSUM_FILE" ]; then
  echo "Verifying SHA-256 checksums..."
  while read -r expected rel; do
    [ -z "${expected:-}" ] && continue
    rel="$(echo "$rel" | tr -d '\r' | sed 's|\\|/|g')"
    actual="$(shasum -a 256 "$REPO_ROOT/$rel" | awk '{print toupper($1)}')"
    expected_up="$(echo "$expected" | sed 's/^\xef\xbb\xbf//' | tr -cd '0-9A-Fa-f' | tr '[:lower:]' '[:upper:]')"
    if [ "$actual" != "$expected_up" ]; then
      echo "ERROR: Checksum mismatch for $rel" >&2
      exit 1
    fi
    echo "  OK: $rel"
  done < "$CHECKSUM_FILE"
fi

HOOK_PATH="$REPO_ROOT/.git/hooks/pre-commit"
cat > "$HOOK_PATH" <<'HOOK'
#!/bin/sh
changed_raw=$(git diff --cached --name-status -- data/raw/ | grep -E '^(M|D|R)' || true)
if [ -n "$changed_raw" ]; then
    echo "ERROR: Attempted to modify or delete protected raw dataset files in data/raw/:"
    echo "$changed_raw"
    echo "If this is intentional, bypass with: git commit --no-verify"
    exit 1
fi
HOOK
chmod +x "$HOOK_PATH"
echo "Installed Git pre-commit hook at .git/hooks/pre-commit"
