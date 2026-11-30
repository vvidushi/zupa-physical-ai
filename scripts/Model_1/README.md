# Model 1: GPU lab guide

Model 1 is a demo-conditioned action-chunk policy. A frozen ResNet-18 encodes the demonstration and the current image; a transformer head predicts the next 16 bimanual actions (14 values per action). The runner trains on the development release, validates by garment split, and writes checkpoints and progress to Azure. The image encoder is frozen; the action head is trained.

## Files

- `run_m1.py`: the entry point. Stages data, caches image features, trains, evaluates, and uploads results.
- `train.py`: action scaling, transformer head, and loss.
- `policy.py`: loads `best.pt` for inference.
- `requirements-lab.txt`: Python dependencies.

The runner also needs shared code in `scripts/interfaces/`, the Azure client in `scripts/warehouse_design/azure_warehouse/`, and `configs/splits.yaml`. **Do not copy only `scripts/Model_1/`**. The portable `model1_gpu_lab_bundle.zip` includes those shared files and this guide; the full repository also works.

## 1. Prepare the lab environment

Unzip `model1_gpu_lab_bundle.zip` and enter the resulting `zupa-model1` directory, or enter the root of the full repository containing these changes. Run all commands below from that directory.

Use Python 3.10 or newer, an NVIDIA GPU with a working CUDA driver, and writable scratch space. Install a compatible CUDA-enabled PyTorch and torchvision according to the lab's setup; then install the other dependencies:

```bash
python -m pip install -r scripts/Model_1/requirements-lab.txt
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
```

Do not start the GPU run until the command reports CUDA available. The first run also needs access to the pretrained ResNet-18 weights, or those weights must already be in the machine's torchvision cache. `--no-pretrained` uses a random encoder and is appropriate for a smoke test, not the planned pretrained experiment.

## 2. Configure Azure

Storage account: `zupawarehouse01`. Zoheb needs **read/list** access to `team-dev` and **read/list/write** access to `results-private`. No access to the sealed test container is needed. Use the lab's approved Entra ID or scoped SAS credentials. Credentials are not included in the bundle.

```bash
cp scripts/warehouse_design/azure_warehouse/.env.example scripts/warehouse_design/azure_warehouse/.env
```

For Entra ID, set `AZURE_AUTH_MODE=default_credential` and `AZURE_STORAGE_ACCOUNT_NAME=zupawarehouse01` in `.env`, then authenticate with `az login` if the machine has Azure CLI. For SAS, set `AZURE_AUTH_MODE=sas`, `AZURE_STORAGE_ACCOUNT_URL`, and `AZURE_STORAGE_SAS_TOKEN`. Environment variables may be used instead of `.env`. Keep credentials private and never commit them.

## 3. Start the full run

Choose a writable scratch location with space for the roughly 1.4 GiB development release, feature cache, and multiple checkpoints. Set a unique run name to make the Azure results easy to find:

```bash
python scripts/Model_1/run_m1.py \
  --release prod-v1 --epochs 60 --device cuda \
  --data-dir /scratch/$USER/zupa --out-dir /scratch/$USER/zupa-runs \
  --run-name m1_prod_v1_seed0
```

Replace `/scratch/$USER/` if the lab uses a different scratch path. The runner downloads from `team-dev/releases/prod-v1/`, verifies the manifest, catalogs and episode bundle hashes, then trains. It does not download sealed test data. It uses 16 RGB keyframes per episode; Flat'n'Fold and SoftGym with nonzero actions are execution targets, while FoldDemo-60 is demo-only. The separately published hand annotations are not used by this model.

The default is up to 60 epochs with early stopping after 15 epochs without validation improvement. `--patience 0` disables early stopping. Do not use `--max-episodes` for the full experiment.

## 4. Watch progress and checkpoints

Local output is `/scratch/$USER/zupa-runs/m1_prod_v1_seed0/` for the command above. Follow the log in another terminal:

```bash
tail -f /scratch/$USER/zupa-runs/m1_prod_v1_seed0/train.log
```

The Azure destination is `results-private/model_1/m1_prod_v1_seed0/`. Files:

- `config.json`: command settings; uploaded before training to check write access.
- `train.log`: readable progress, losses, and upload warnings.
- `metrics.jsonl`: one JSON record per epoch, including `train_l1`, `val_l1`, `val_zero_l1`, and per-source validation losses when present.
- `last.pt`: latest epoch, including model, optimizer, encoder and release identity; use it to resume.
- `best.pt`: checkpoint with the lowest validation L1; use it for inference.

The runner saves `last.pt` every epoch and `best.pt` on improvement, and attempts to upload checkpoints and logs after each epoch. Checkpoints are written locally via a temporary file before replacement. A failed upload produces a warning and is retried at the end; a failed final upload makes the process exit with an error. If a node stops during an epoch or upload, the latest completed upload can be older than the local checkpoint. Keep the local run directory until Azure contains the expected files.

Watch `val_l1` against `val_zero_l1` and the per-source losses. Validation loss measures action prediction, not successful physical folding; the prior local smoke run showed a much larger Flat'n'Fold error than SoftGym, so report those separately.

## 5. Resume after interruption

Keep `last.pt` and `best.pt` together in the original run directory. To continue the example run with its existing logs and Azure prefix:

```bash
python scripts/Model_1/run_m1.py \
  --release prod-v1 --epochs 60 --device cuda \
  --data-dir /scratch/$USER/zupa --out-dir /scratch/$USER/zupa-runs \
  --run-name m1_prod_v1_seed0 \
  --resume /scratch/$USER/zupa-runs/m1_prod_v1_seed0/last.pt
```

`--epochs` is the total target, not the number of additional epochs. Keep the original release, seed, split, batch size, and model settings; the runner checks these and the release manifest. If local scratch was lost, download both checkpoints from the run's Azure prefix into the same local folder first. Resume restores model, optimizer, encoder and epoch, but not the random-number generator or early-stopping counter, so it is not bit-for-bit identical to uninterrupted training.

## Troubleshooting

- Azure permission error: verify credentials and the two container permissions above; `--no-upload` is only for a local test.
- Missing ImageNet weights or internet: arrange the pretrained weights in the torchvision cache. `--no-pretrained` changes the experiment.
- CUDA out of memory: lower `--batch-size` for a new run and record the change. Resume requires the original batch size.
- Checksum mismatch: re-stage the affected file from Azure; do not train on a damaged bundle.
- Run name already exists: choose a new `--run-name`, unless deliberately resuming that run.
- Run `python scripts/Model_1/run_m1.py --help` for all options.

To load a checkpoint from the full repository or extracted bundle:

```bash
PYTHONPATH=scripts python -c "from Model_1.policy import load_policy; policy = load_policy('/path/to/best.pt', device='cpu')"
```
