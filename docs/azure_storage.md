# Shared Azure storage

Git does not store the warehouse, processed episodes or model checkpoints. The
team keeps them in one Azure Blob Storage container. You use the Azure CLI from
this repo to download what others pushed and to upload your own results.

You sign in with your own `@sjsu.edu` account. There are no shared keys or
passwords. Account-key access and public access are turned off, so only people
who have an Azure role on the storage account can read or write.

The storage account details are kept out of the repo. They live in
`configs/azure.env`, which Git ignores, and you create it in setup step 2.

## One-time setup

1. **Get access.** Send Liza your `@sjsu.edu` email. She grants you the
   *Storage Blob Data Contributor* role on the team storage account. It can
   take about 5 minutes to apply.
2. **Create your local config.** Run the command below, then fill in the three
   values Liza sends you privately:
   ```bash
   cp configs/azure.env.example configs/azure.env
   ```
   Never commit this file. Git already ignores it.
3. **Install the Azure CLI.** Use either command:
   ```bash
   brew install azure-cli          # macOS with Homebrew
   uv tool install azure-cli       # any OS with uv
   ```
   Windows: use `winget install Microsoft.AzureCLI` and run the commands below
   in Git Bash or WSL.
4. **Sign in.** Run this from the repo root:
   ```bash
   make azure-login
   ```
   A browser window opens. Sign in with your SJSU account. The command ends
   with `Access to <account>/<container>: ok`. If it reports no blob access
   instead, your role hasn't been granted or hasn't applied yet.

## Everyday use

```bash
make azure-pull                          # download data/processed, data/warehouse, checkpoints
make azure-push                          # upload the same three folders
make azure-pull PATHS="checkpoints"      # just one folder
make azure-push PATHS="checkpoints/m2_diffusion.pt"
make azure-ls                            # list everything
make azure-ls PREFIX="checkpoints/"
```

These are thin wrappers around `scripts/azure_storage.sh`, which you can also
run directly.

Things to know:

- **Push and pull overwrite.** A push replaces any blob with the same path,
  and a pull replaces your local copy. Before you push a shared file such as
  `data/warehouse/zupa.duckdb`, tell the team, so you don't overwrite someone
  else's newer copy.
- **`data/raw` is about 800 GB and is never synced by default.** Push it only
  on purpose, with an explicit path. Storage is billed against the student
  credit.
- Paths are relative to the repo root, and a blob's name is its repo path. A
  file pushed from `checkpoints/x.pt` pulls back to `checkpoints/x.pt`.

## For Liza: managing access

```bash
source configs/azure.env
SA=$(az storage account show -n "$AZURE_STORAGE_ACCOUNT" --query id -o tsv)

# grant
az role assignment create --assignee someone@sjsu.edu \
  --role "Storage Blob Data Contributor" --scope "$SA"

# read-only instead
az role assignment create --assignee someone@sjsu.edu \
  --role "Storage Blob Data Reader" --scope "$SA"

# list / revoke
az role assignment list --scope "$SA" --include-inherited -o table
az role assignment delete --assignee someone@sjsu.edu \
  --role "Storage Blob Data Contributor" --scope "$SA"
```

The SJSU tenant does not let students create app registrations. So there is no
service principal, and every teammate signs in as themselves.
