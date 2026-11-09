"""The ZUPA data pipeline: sources -> validated, transformed episodes -> DuckDB warehouse.

    python -m zupa.pipeline                     # all sources, incremental
    python -m zupa.pipeline --inject-bad 3      # demo: corrupt 3 records to show quarantine
    make pipeline

Stages, per source (Workbook 2 §3.1 / §4.5):

  1. ingest     simulator episodes are generated and cached under data/raw/sim/;
                VR-Folding and Flat'n'Fold go through their ingest adapters
                (zupa.data, 298-71 / 298-89) from data/raw/<source>/, or the
                adapters' built-in samples until the real files are downloaded
  2. validate   hard checks per record and a pass-rate gate per source;
                failures are quarantined with a reason, never silently dropped
  3. transform  into the shared data contract (.npz under data/processed/<source>/)
  4. load       upsert into data/warehouse/zupa.duckdb; a record whose content
                hash is already loaded is skipped, so re-running is safe
  5. monitor    run log + runs/pipeline/report.html

Raw, processed and warehouse files are gitignored; only code is committed.
"""
from zupa.pipeline.run import PipelineResult, run_pipeline

__all__ = ["PipelineResult", "run_pipeline"]
