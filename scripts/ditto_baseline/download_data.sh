#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM="$ROOT/data/raw/ditto_upstream"
ARCHIVE="$ROOT/data/raw/demonstration_data.tar.gz"
URL='https://ditto.cs.uni-freiburg.de/download/demonstration_data.tar.gz'

[[ -d "$UPSTREAM/.git" ]] || { echo 'Run setup_linux.sh first.' >&2; exit 1; }
mkdir -p "$ROOT/data/raw"
curl --fail --location --retry 5 --retry-delay 10 --retry-all-errors \
  --continue-at - --output "$ARCHIVE" "$URL"

echo 'Checking the archive; this may take several minutes.'
tar -tzf "$ARCHIVE" >/dev/null
echo 'Extracting into the upstream DITTO checkout.'
tar -xzf "$ARCHIVE" -C "$UPSTREAM"
[[ -d "$UPSTREAM/demonstrations" ]] || {
  echo 'Expected demonstrations/ folder was not found after extraction.' >&2
  exit 1
}
echo "Dataset ready: $UPSTREAM/demonstrations"
