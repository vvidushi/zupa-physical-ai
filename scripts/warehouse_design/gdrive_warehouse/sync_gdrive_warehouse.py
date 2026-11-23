"""Publish & stage the ZUPA Parquet Warehouse on Google Drive via rclone.

Targets folder ID: 1XtlOoZwB9Zk31p7NIercF55nWD-bRZnx
Uploads READY.json LAST so readers never see a partial release.

Commands:
  python scripts/warehouse_design/gdrive_warehouse/sync_gdrive_warehouse.py publish \
      --local-root scripts/warehouse_design/local_sample/warehouse_root --release dev-v1
  python scripts/warehouse_design/gdrive_warehouse/sync_gdrive_warehouse.py stage-local \
      --release dev-v1 --dest /tmp/zupa_gpu_cache
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_FOLDER_ID = "1XtlOoZwB9Zk31p7NIercF55nWD-bRZnx"
DEFAULT_REMOTE = "gdrive"


def run_rclone(args: list[str]) -> int:
    if shutil.which("rclone") is None:
        raise RuntimeError("rclone not found on PATH.")
    cmd = ["rclone", *args]
    print("$", " ".join(cmd))
    return subprocess.run(cmd).returncode


def cmd_publish(args: argparse.Namespace) -> int:
    local_root = Path(args.local_root).resolve()
    release_id = args.release
    ready_file = local_root / "releases" / release_id / "READY.json"
    if not ready_file.is_file():
        raise FileNotFoundError(f"Missing {ready_file}. Run build_local_warehouse.py first.")

    base_flags = [
        "--drive-root-folder-id", args.folder_id,
        "--transfers", "4",
        "--exclude", ".DS_Store",
    ]
    if args.dry_run:
        base_flags.append("--dry-run")

    # 1. Upload everything EXCEPT READY.json first
    rc = run_rclone([
        "copy", str(local_root), f"{args.remote}:",
        *base_flags, "--exclude", f"releases/{release_id}/READY.json",
    ])
    if rc != 0:
        return rc

    # 2. Upload READY.json LAST
    return run_rclone([
        "copyto", str(ready_file), f"{args.remote}:releases/{release_id}/READY.json",
        "--drive-root-folder-id", args.folder_id,
        *(["--dry-run"] if args.dry_run else []),
    ])


def cmd_stage_local(args: argparse.Namespace) -> int:
    dest = Path(args.dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    flags = ["--drive-root-folder-id", args.folder_id]
    if args.dry_run:
        flags.append("--dry-run")

    for sub in (f"releases/{args.release}", "curated"):
        rc = run_rclone(["copy", f"{args.remote}:{sub}", str(dest / sub), *flags])
        if rc != 0:
            return rc
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ZUPA Google Drive Warehouse CLI (via rclone)")
    parser.add_argument("--remote", default=DEFAULT_REMOTE, help="rclone remote name (default: gdrive)")
    parser.add_argument("--folder-id", default=DEFAULT_FOLDER_ID, help="Google Drive folder ID")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pub = sub.add_parser("publish", help="Upload verified local warehouse to Google Drive (READY.json last).")
    p_pub.add_argument("--local-root", required=True)
    p_pub.add_argument("--release", default="dev-v1")
    p_pub.add_argument("--dry-run", action="store_true")

    p_st = sub.add_parser("stage-local", help="Download pinned release from Google Drive to local scratch.")
    p_st.add_argument("--release", default="dev-v1")
    p_st.add_argument("--dest", required=True)
    p_st.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "publish":
        return cmd_publish(args)
    if args.cmd == "stage-local":
        return cmd_stage_local(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
