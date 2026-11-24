#!/usr/bin/env bash
# Shared Azure Blob Storage for gitignored artifacts (warehouse, processed data, checkpoints).
#
#   scripts/azure_storage.sh login             # sign in with your own SJSU account
#   scripts/azure_storage.sh ls [prefix]       # list blobs
#   scripts/azure_storage.sh push [path ...]   # upload (default: DEFAULT_PATHS)
#   scripts/azure_storage.sh pull [path ...]   # download (default: DEFAULT_PATHS)
#
# Settings come from configs/azure.env (gitignored; copy configs/azure.env.example
# and get the values from Liza). Access needs the "Storage Blob Data
# Contributor" role on the storage account (ask Liza). data/raw (~800 GB) is
# never synced unless you name it explicitly.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${ZUPA_AZURE_CONFIG:-$ROOT/configs/azure.env}"
DEFAULT_PATHS=(data/processed data/warehouse checkpoints)
export PYTHONWARNINGS=ignore   # azure-cli emits SyntaxWarnings on Python 3.12

die() { echo "azure_storage: $*" >&2; exit 1; }

command -v az >/dev/null || die "Azure CLI not found. Install: uv tool install azure-cli (or brew install azure-cli)"
[[ -f "$CONFIG" ]] || die "missing $CONFIG. Copy configs/azure.env.example to configs/azure.env and fill in the values from Liza."
# shellcheck disable=SC1090
set -a; source "$CONFIG"; set +a
for v in AZURE_TENANT_ID AZURE_STORAGE_ACCOUNT AZURE_STORAGE_CONTAINER; do
  [[ -n "${!v:-}" ]] || die "$v is empty in $CONFIG"
done

blob() { az storage blob "$@" --account-name "$AZURE_STORAGE_ACCOUNT" --auth-mode login --only-show-errors; }

check_path() {   # repo-relative, no '..'
  [[ "$1" != /* && "$1" != *..* ]] || die "use a repo-relative path without '..': $1"
}

cmd="${1:-}"; shift || true
case "$cmd" in
  login)
    az login --tenant "$AZURE_TENANT_ID" --only-show-errors -o none
    echo "Signed in as $(az account show --query user.name -o tsv)."
    blob list --container-name "$AZURE_STORAGE_CONTAINER" --num-results 1 -o none \
      && echo "Access to $AZURE_STORAGE_ACCOUNT/$AZURE_STORAGE_CONTAINER: ok" \
      || die "signed in, but no blob access yet. Ask Liza for the Storage Blob Data Contributor role (it can take ~5 min to apply)."
    ;;
  ls)
    blob list --container-name "$AZURE_STORAGE_CONTAINER" ${1:+--prefix "$1"} \
      --query "[].{name:name, bytes:properties.contentLength, modified:properties.lastModified}" -o table
    ;;
  push)
    paths=("$@"); [[ ${#paths[@]} -gt 0 ]] || paths=("${DEFAULT_PATHS[@]}")
    for p in "${paths[@]}"; do
      check_path "$p"
      [[ -e "$ROOT/$p" ]] || { echo "skip $p (not present locally)"; continue; }
      echo "push $p"
      if [[ -d "$ROOT/$p" ]]; then
        blob upload-batch --destination "$AZURE_STORAGE_CONTAINER" --destination-path "$p" \
          --source "$ROOT/$p" --overwrite -o none
      else
        blob upload --container-name "$AZURE_STORAGE_CONTAINER" --name "$p" \
          --file "$ROOT/$p" --overwrite -o none
      fi
    done
    ;;
  pull)
    paths=("$@"); [[ ${#paths[@]} -gt 0 ]] || paths=("${DEFAULT_PATHS[@]}")
    for p in "${paths[@]}"; do
      check_path "$p"
      echo "pull $p"
      blob download-batch --source "$AZURE_STORAGE_CONTAINER" --destination "$ROOT" \
        --pattern "${p%/}/*" --overwrite -o none
    done
    ;;
  *)
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
    [[ -z "$cmd" ]] || exit 2
    ;;
esac
