"""Append-only Parquet ledger: the pipeline's memory between runs.

Each table is a folder of immutable parts (``ledger/<table>/<part>.parquet``). A part
is written to a temporary file and renamed into place, so a crash never leaves a
half-written part. The latest row for a record wins; parts sort by name, and part
names start with the run id (a UTC timestamp).
"""
from __future__ import annotations

import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from warehouse_design.schemas import INGEST_EVENT_SCHEMA

STAGING_SCHEMA = pa.schema([
    ("record_id", pa.string()),
    ("source", pa.string()),
    ("sub_source", pa.string()),
    ("procedure_id", pa.string()),
    ("garment_group", pa.string()),
    ("raw_uri", pa.string()),
    ("raw_sha256", pa.string()),
    ("raw_bytes", pa.int64()),
    ("idempotency_key", pa.string()),
    ("transform_version", pa.string()),
    ("status", pa.string()),               # accepted | quarantined
    ("reason", pa.string()),               # "; "-joined failed checks, "" when accepted
    ("payload_key", pa.string()),          # curated/<source>/<name>.npz, "" when quarantined
    ("payload_sha256", pa.string()),
    ("action_space", pa.string()),
    ("backend", pa.string()),
    ("n_states", pa.int32()),
    ("n_actions", pa.int32()),
    ("fps", pa.float32()),
    ("has_rgb", pa.bool_()),
    ("has_depth", pa.bool_()),
    ("outcome_tag", pa.string()),
    ("run_id", pa.string()),
    ("batch_id", pa.string()),
    ("staged_at", pa.string()),
])

QUARANTINE_SCHEMA = pa.schema([
    ("record_id", pa.string()),
    ("source", pa.string()),
    ("idempotency_key", pa.string()),
    ("check_name", pa.string()),
    ("reason", pa.string()),
    ("run_id", pa.string()),
    ("quarantined_at", pa.string()),
])

QUALITY_CHECK_SCHEMA = pa.schema([
    ("check_id", pa.string()),
    ("event_id", pa.string()),
    ("record_id", pa.string()),
    ("check_name", pa.string()),
    ("passed", pa.bool_()),
    ("observed", pa.float64()),
    ("limit", pa.float64()),
    ("reason", pa.string()),
])

SPLIT_ASSIGNMENT_SCHEMA = pa.schema([
    ("garment_group", pa.string()),
    ("stratum", pa.string()),
    ("split", pa.string()),                # train | val | test_sealed
    ("assigned_run_id", pa.string()),
])

RUN_SCHEMA = pa.schema([
    ("run_id", pa.string()),
    ("started_at", pa.string()),
    ("finished_at", pa.string()),
    ("status", pa.string()),               # ok | gate_failed
    ("sources", pa.string()),
    ("n_accepted", pa.int32()),
    ("n_quarantined", pa.int32()),
    ("n_deferred", pa.int32()),
    ("n_unchanged", pa.int32()),
    ("release_id", pa.string()),
    ("release_status", pa.string()),       # created | unchanged | replaced
    ("gates_json", pa.string()),
])

TABLES = {
    "staging": STAGING_SCHEMA,
    "quarantine": QUARANTINE_SCHEMA,
    "ingest_event": INGEST_EVENT_SCHEMA,
    "quality_check": QUALITY_CHECK_SCHEMA,
    "split_assignment": SPLIT_ASSIGNMENT_SCHEMA,
    "runs": RUN_SCHEMA,
}


def write_table(rows: list[dict], schema: pa.Schema, path: Path) -> None:
    """Write ``rows`` with exactly ``schema``; a missing or extra column is an error."""
    names = set(schema.names)
    for r in rows:
        if set(r) != names:
            raise KeyError(f"{path.name}: row columns differ from schema: "
                           f"missing {sorted(names - set(r))}, extra {sorted(set(r) - names)}")
    table = pa.table({n: pa.array([r[n] for r in rows], type=schema.field(n).type) for n in schema.names},
                     schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, tmp, compression="snappy")
    os.replace(tmp, path)


class Ledger:
    def __init__(self, root: Path):
        self.dir = Path(root) / "ledger"

    def append(self, table: str, rows: list[dict], part: str) -> None:
        if rows:
            write_table(rows, TABLES[table], self.dir / table / f"{part}.parquet")

    def read(self, table: str) -> list[dict]:
        folder = self.dir / table
        if not folder.is_dir():
            return []
        out: list[dict] = []
        for p in sorted(folder.glob("*.parquet")):
            out.extend(pq.read_table(p).to_pylist())
        return out

    def latest_staging(self) -> dict[str, dict]:
        """Latest staging row per record_id."""
        return {r["record_id"]: r for r in self.read("staging")}

    def split_assignments(self) -> dict[str, str]:
        return {r["garment_group"]: r["split"] for r in self.read("split_assignment")}


class RunLock:
    """One pipeline run per warehouse root at a time."""

    def __init__(self, root: Path):
        self.path = Path(root) / "ledger" / ".lock"

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise RuntimeError(
                f"Another run holds {self.path}. If no run is active (e.g. after a crash), "
                "delete that file and run again.") from None
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return self

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)
