"""Azure Blob + Parquet Serverless Warehouse Publisher & Staging Client.

Implements the Azure Blob Storage layout from:
  - docs/original_understanding/Astra/298B_WAREHOUSE_DESIGN.md
  - docs/original_understanding/Astra/298B_CLOUD_COST.md

Container boundaries:
  - raw-private     : Bronze immutable raw assets (custodian writes)
  - team-dev        : Staging QC, Curated Silver bundles, Gold releases/dev-v1/ (dev reads)
  - eval-private    : Sealed held-out takes & scoring targets (evaluator only)
  - results-private : Trial traces, metrics, and approved summaries

Commands:
  python scripts/warehouse_design/azure_warehouse/azure_blob_warehouse.py bootstrap
  python scripts/warehouse_design/azure_warehouse/azure_blob_warehouse.py publish \
      --local-root scripts/warehouse_design/local_sample/warehouse_root --release dev-v1
  python scripts/warehouse_design/azure_warehouse/azure_blob_warehouse.py verify --release dev-v1
  python scripts/warehouse_design/azure_warehouse/azure_blob_warehouse.py stage-local \
      --release dev-v1 --dest /tmp/zupa_gpu_cache
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
load_dotenv(SCRIPT_DIR / ".env")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_blob_service_client(**options):
    """Authenticate to Azure Blob Storage using Entra ID, Connection String, or SAS."""
    try:
        from azure.storage.blob import BlobServiceClient
    except ImportError as exc:
        raise RuntimeError(
            "Missing Azure SDK. Run: pip install -r "
            "scripts/warehouse_design/azure_warehouse/requirements.txt"
        ) from exc

    auth_mode = os.getenv("AZURE_AUTH_MODE", "default_credential").strip().lower()

    if auth_mode == "connection_string":
        conn_str = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
        if not conn_str:
            raise ValueError("Set AZURE_STORAGE_CONNECTION_STRING in .env")
        return BlobServiceClient.from_connection_string(conn_str, **options)

    if auth_mode == "sas":
        account_url = os.getenv("AZURE_STORAGE_ACCOUNT_URL")
        sas_token = os.getenv("AZURE_STORAGE_SAS_TOKEN")
        if not account_url or not sas_token:
            raise ValueError("Set AZURE_STORAGE_ACCOUNT_URL and AZURE_STORAGE_SAS_TOKEN in .env")
        return BlobServiceClient(account_url=account_url, credential=sas_token, **options)

    # Default: Entra ID (az login / Managed Identity / Service Principal env vars)
    from azure.identity import DefaultAzureCredential

    account_name = os.getenv("AZURE_STORAGE_ACCOUNT_NAME")
    if not account_name:
        raise ValueError("Set AZURE_STORAGE_ACCOUNT_NAME in .env")
    account_url = f"https://{account_name}.blob.core.windows.net"
    return BlobServiceClient(account_url=account_url, credential=DefaultAzureCredential(), **options)


def container_names() -> dict[str, str]:
    return {
        "raw": os.getenv("AZURE_CONTAINER_RAW", "raw-private"),
        "dev": os.getenv("AZURE_CONTAINER_DEV", "team-dev"),
        "eval": os.getenv("AZURE_CONTAINER_EVAL", "eval-private"),
        "results": os.getenv("AZURE_CONTAINER_RESULTS", "results-private"),
    }


def tier_for(path: Path) -> str:
    """Keep Parquet/JSON metadata Hot; place large immutable .npz/.zarr shards in Cool."""
    meta_tier = os.getenv("AZURE_METADATA_TIER", "Hot")
    bulk_tier = os.getenv("AZURE_BULK_TIER", "Cool")
    if path.suffix.lower() in {".npz", ".zip", ".mp4", ".bin"}:
        return bulk_tier
    return meta_tier


def upload_file(client, container: str, blob_name: str, local_path: Path, dry_run: bool = False) -> None:
    tier = tier_for(local_path)
    digest = sha256_file(local_path)
    if dry_run:
        print(f"  [DRY-RUN] {local_path.name} -> {container}/{blob_name} (tier={tier}, sha256={digest[:12]})")
        return
    from azure.storage.blob import StandardBlobTier

    blob_client = client.get_blob_client(container=container, blob=blob_name)
    tier_enum = StandardBlobTier.COOL if tier.lower() == "cool" else StandardBlobTier.HOT
    with local_path.open("rb") as data:
        blob_client.upload_blob(
            data,
            overwrite=True,
            standard_blob_tier=tier_enum,
            metadata={"sha256": digest},
        )
    print(f"  [UPLOADED] {container}/{blob_name} ({local_path.stat().st_size:,} B, tier={tier})")


def cmd_bootstrap(args: argparse.Namespace) -> int:
    containers = container_names()
    if args.dry_run:
        print("[DRY-RUN] Would create private Azure Blob containers:")
        for role, name in containers.items():
            print(f"  - {role}: {name}")
        return 0

    client = get_blob_service_client()
    for role, name in containers.items():
        cc = client.get_container_client(name)
        if not cc.exists():
            cc.create_container()  # private by default (no public access)
            print(f"Created container: {name} ({role})")
        else:
            print(f"Container exists : {name} ({role})")
    return 0


def cmd_publish(args: argparse.Namespace) -> int:
    local_root = Path(args.local_root).resolve()
    release_id = args.release
    ready_local = local_root / "releases" / release_id / "READY.json"
    if not ready_local.is_file():
        raise FileNotFoundError(
            f"Local release not ready ({ready_local} missing). Run warehouse_stage_and_gold.ipynb first."
        )

    containers = container_names()
    client = None if args.dry_run else get_blob_service_client()

    # Map local zones -> isolated Azure containers
    if getattr(args, "prod_only", False):
        zone_map = [
            (f"releases/{release_id}", containers["dev"], f"releases/{release_id}/"),
            ("evaluation/test_sealed", containers["eval"], "test_sealed/"),
        ]
    else:
        zone_map = [
            ("raw-private", containers["raw"], ""),
            ("staging", containers["dev"], "staging/"),
            ("curated", containers["dev"], "curated/"),
            (f"releases/{release_id}", containers["dev"], f"releases/{release_id}/"),
            ("evaluation", containers["eval"], ""),
        ]

    ready_upload = None
    total_files = 0
    for local_sub, target_container, prefix in zone_map:
        src_dir = local_root / local_sub
        if not src_dir.exists():
            continue
        for fpath in sorted(p for p in src_dir.rglob("*") if p.is_file() and p.name != ".DS_Store"):
            rel = fpath.relative_to(src_dir).as_posix()
            blob_name = f"{prefix}{rel}"
            # Hold READY.json until every other file has finished uploading.
            if fpath == ready_local:
                ready_upload = (target_container, blob_name, fpath)
                continue
            upload_file(client, target_container, blob_name, fpath, dry_run=args.dry_run)
            total_files += 1

    if ready_upload is not None:
        upload_file(client, *ready_upload, dry_run=args.dry_run)
        total_files += 1

    print(f"\nPublish complete: {total_files} files processed for release '{release_id}' (READY.json written last).")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    containers = container_names()
    client = get_blob_service_client()
    dev = containers["dev"]
    release_id = args.release

    ready_blob = client.get_blob_client(dev, f"releases/{release_id}/READY.json")
    ready = json.loads(ready_blob.download_blob().readall().decode("utf-8"))
    assert ready.get("ready") is True, "Release READY.json is not marked ready"

    manifest_blob = client.get_blob_client(dev, f"releases/{release_id}/manifest.json")
    manifest_bytes = manifest_blob.download_blob().readall()
    assert hashlib.sha256(manifest_bytes).hexdigest() == ready["manifest_sha256"], "manifest SHA-256 mismatch"
    manifest = json.loads(manifest_bytes.decode("utf-8"))

    for name, info in manifest["artifacts"].items():
        rel_path = info["relative_path"]
        # raw-private assets live in raw container; staging/releases live in dev container
        if rel_path.startswith("raw-private/"):
            continue
        bc = client.get_blob_client(dev, rel_path)
        assert bc.exists(), f"Missing blob in {dev}: {rel_path}"
        props = bc.get_blob_properties()
        stored_sha = (props.metadata or {}).get("sha256")
        if stored_sha:
            assert stored_sha == info["sha256"], f"Metadata SHA mismatch on {rel_path}"

    split_policy = manifest.get("split_policy", {})
    if split_policy:
        assert split_policy.get("test_disclosed_in_prod") is False, "Sealed test must not be disclosed in prod"
        print(
            f"Split policy: train={split_policy.get('train_frac')}, "
            f"val={split_policy.get('val_frac')}, test={split_policy.get('test_frac')} (sealed)"
        )

    print(f"Azure release '{release_id}' verified in container '{dev}' ({len(manifest['artifacts'])} artifacts).")
    return 0


def cmd_stage_local(args: argparse.Namespace) -> int:
    """Download a pinned release from team-dev to local GPU lab scratch and verify checksums."""
    containers = container_names()
    client = get_blob_service_client()
    dev = containers["dev"]
    release_id = args.release
    dest_root = Path(args.dest).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    cc = client.get_container_client(dev)
    prefixes = [f"releases/{release_id}/", "curated/"]
    downloaded = 0
    for prefix in prefixes:
        for blob in cc.list_blobs(name_starts_with=prefix):
            out_path = dest_root / blob.name
            out_path.parent.mkdir(parents=True, exist_ok=True)
            data = cc.get_blob_client(blob.name).download_blob().readall()
            out_path.write_bytes(data)
            downloaded += 1

    ready = json.loads((dest_root / f"releases/{release_id}/READY.json").read_text())
    manifest_path = dest_root / f"releases/{release_id}/manifest.json"
    assert sha256_file(manifest_path) == ready["manifest_sha256"], "Staged manifest SHA-256 mismatch!"
    print(f"Staged {downloaded} blobs for release '{release_id}' -> {dest_root} (manifest verified).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ZUPA Azure Blob + Parquet Warehouse CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_boot = sub.add_parser("bootstrap", help="Create the 4 isolated Azure Blob containers.")
    p_boot.add_argument("--dry-run", action="store_true")

    p_pub = sub.add_parser("publish", help="Upload a verified local warehouse release to Azure Blob.")
    p_pub.add_argument("--local-root", required=True, help="Path to local warehouse root.")
    p_pub.add_argument("--release", default=os.getenv("ZUPA_RELEASE_ID", "dev-v1"))
    p_pub.add_argument("--prod-only", action="store_true",
                       help="Upload only Prod (team-dev/releases/<release>/ + eval-private/test_sealed/), skipping raw/staging.")
    p_pub.add_argument("--dry-run", action="store_true")

    p_ver = sub.add_parser("verify", help="Verify READY.json and manifest digests on Azure Blob.")
    p_ver.add_argument("--release", default=os.getenv("ZUPA_RELEASE_ID", "dev-v1"))

    p_stage = sub.add_parser("stage-local", help="Stage pinned release from Azure to local GPU scratch.")
    p_stage.add_argument("--release", default=os.getenv("ZUPA_RELEASE_ID", "dev-v1"))
    p_stage.add_argument("--dest", required=True, help="Local GPU scratch directory.")

    args = parser.parse_args(argv)
    if args.cmd == "bootstrap":
        return cmd_bootstrap(args)
    if args.cmd == "publish":
        return cmd_publish(args)
    if args.cmd == "verify":
        return cmd_verify(args)
    if args.cmd == "stage-local":
        return cmd_stage_local(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
