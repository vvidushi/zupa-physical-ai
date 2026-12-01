"""Staged, rerunnable warehouse pipeline: sources -> staging/QC -> curated -> gold release.

    PYTHONPATH=scripts python -m warehouse_design.pipeline --root data/processed/gpu_warehouse \
        --sources flatnfold vrfolding agilex sim --release gpu-v1

Stages, per source:

  1. ingest     list the source's episodes (``units``); skip every episode the ledger
                already holds as accepted or quarantined under this transform version;
                fetch the rest a batch at a time (only the bytes an episode needs)
  2. validate   reason-coded checks (``quality.py``); a failed episode is quarantined
                with every failed reason, never silently dropped or clipped
  3. curate     accepted episodes are written once to ``curated/<source>/`` as an
                immutable ``payload.npz`` named by its idempotency key
  4. ledger     each batch appends Parquet parts to ``ledger/<table>/``, so a crash
                loses at most one batch and the next run resumes
  5. split      each ``garment_group`` gets exactly one split (80/10/10), assigned once
                and frozen in ``ledger/split_assignment``; a garment never moves
  6. gold       ``releases/<release_id>/`` (train/val) plus
                ``evaluation/test_sealed/<release_id>/`` (sealed test), with
                ``manifest.json`` and ``READY.json`` written last

Rerunning is safe: known episodes are skipped, the split is frozen, and an identical
release is left untouched. Rules ported from the earlier ``zupa/pipeline`` (commit
0129f1f) onto the Parquet layout of ``docs/WAREHOUSE_DESIGN_STRATEGY.md``.
"""
from warehouse_design.pipeline.run import RunResult, run_pipeline

__all__ = ["RunResult", "run_pipeline"]
