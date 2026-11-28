"""Version, verify, publish, and stage dev-only demonstration annotations."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pyarrow.parquet as pq


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise ValueError(f"invalid identifier {value!r}")
    return value


def validate_path(path: str) -> None:
    parts = Path(path).parts
    if len(parts) != 2 or parts[0] not in {"hands", "landmarks"}:
        raise ValueError(f"invalid annotation path: {path!r}")
    if not re.fullmatch(r"[A-Za-z0-9_-]+\.(npz|json)", parts[1]):
        raise ValueError(f"invalid annotation filename: {path!r}")
    if (parts[0], Path(path).suffix) not in {("hands", ".npz"), ("landmarks", ".json")}:
        raise ValueError(f"invalid annotation type: {path!r}")


def create_manifest(release: Path, annotations: Path, version: str) -> dict:
    safe_id(version)
    ready = json.loads((release / "READY.json").read_text())
    release_sha = digest(release / "manifest.json")
    if not ready.get("ready") or ready.get("manifest_sha256") != release_sha:
        raise ValueError("source release is not ready or its manifest does not match")
    source_manifest = json.loads((release / "manifest.json").read_text())
    member_info = source_manifest["artifacts"]["release_member"]
    if digest(release / "catalog/release_member.parquet") != member_info["sha256"]:
        raise ValueError("release member catalog checksum mismatch")
    rows = pq.read_table(release / "catalog/release_member.parquet").to_pylist()
    if any(r["split"] not in ("train", "val") for r in rows):
        raise ValueError("source release contains non-development members")
    allowed = {r["episode_id"] for r in rows}
    files = {}
    for folder, suffix in (("hands", ".npz"), ("landmarks", ".json")):
        for path in sorted((annotations / folder).glob(f"*{suffix}")):
            if path.stem not in allowed:
                raise ValueError(f"annotation is not a development member: {path.name}")
            relative = path.relative_to(annotations).as_posix()
            validate_path(relative)
            files[relative] = {"sha256": digest(path), "bytes": path.stat().st_size}
    if not files:
        raise ValueError("no annotation files found")
    return {"version": version, "release": safe_id(release.name),
            "release_manifest_sha256": release_sha, "files": files}


def verify(annotations: Path, release: Path) -> dict:
    manifest_path = annotations / "manifest.json"
    ready = json.loads((annotations / "READY.json").read_text())
    if not ready.get("ready") or digest(manifest_path) != ready.get("manifest_sha256"):
        raise ValueError("annotation manifest is not ready or its checksum is invalid")
    manifest = json.loads(manifest_path.read_text())
    safe_id(manifest["version"])
    if manifest["release"] != release.name or manifest["release_manifest_sha256"] != digest(release / "manifest.json"):
        raise ValueError("annotations belong to a different warehouse release")
    expected = create_manifest(release, annotations, manifest["version"])
    if manifest != expected:
        raise ValueError("annotation files or checksums do not match the manifest")
    return manifest


def package(release: Path, annotations: Path, version: str) -> dict:
    manifest = create_manifest(release, annotations, version)
    manifest_path = annotations / "manifest.json"
    ready_path = annotations / "READY.json"
    if manifest_path.exists() or ready_path.exists():
        raise FileExistsError("annotation manifest or READY already exists")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    ready_path.write_text(json.dumps({"ready": True, "manifest_sha256": digest(manifest_path)}, indent=2) + "\n")
    return verify(annotations, release)


def publish(release: Path, annotations: Path, dry_run: bool) -> None:
    manifest = verify(annotations, release)
    prefix = f"annotations/{safe_id(manifest['release'])}/{safe_id(manifest['version'])}/"
    paths = [*sorted(manifest["files"]), "manifest.json", "READY.json"]
    print(f"{'Would publish' if dry_run else 'Publishing'} {len(paths)} files to team-dev/{prefix}")
    if dry_run:
        return
    from warehouse_design.azure_warehouse.azure_blob_warehouse import container_names, get_blob_service_client

    container = get_blob_service_client().get_container_client(container_names()["dev"])
    if next(iter(container.list_blobs(name_starts_with=prefix)), None) is not None:
        raise FileExistsError(f"Azure annotation version already exists: {prefix}")
    for path in paths[:-1]:
        with (annotations / path).open("rb") as f:
            container.upload_blob(prefix + path, f, overwrite=False)
        uploaded = container.download_blob(prefix + path).readall()
        if hashlib.sha256(uploaded).hexdigest() != digest(annotations / path):
            raise ValueError(f"uploaded annotation checksum mismatch: {path}")
    with (annotations / "READY.json").open("rb") as f:
        container.upload_blob(prefix + "READY.json", f, overwrite=False)


def stage(release: Path, output: Path, version: str) -> None:
    from warehouse_design.azure_warehouse.azure_blob_warehouse import container_names, get_blob_service_client

    safe_id(version)
    prefix = f"annotations/{safe_id(release.name)}/{version}/"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"annotation destination is not empty: {output}")
    container = get_blob_service_client().get_container_client(container_names()["dev"])
    ready_bytes = container.download_blob(prefix + "READY.json").readall()
    ready = json.loads(ready_bytes)
    manifest_bytes = container.download_blob(prefix + "manifest.json").readall()
    if not ready.get("ready") or hashlib.sha256(manifest_bytes).hexdigest() != ready.get("manifest_sha256"):
        raise ValueError("remote annotation manifest checksum mismatch")
    manifest = json.loads(manifest_bytes)
    if manifest["version"] != version or manifest["release"] != release.name or manifest["release_manifest_sha256"] != digest(release / "manifest.json"):
        raise ValueError("remote annotations belong to another release or version")
    output.mkdir(parents=True, exist_ok=True)
    for path, info in manifest["files"].items():
        validate_path(path)
        data = container.download_blob(prefix + path).readall()
        if len(data) != info["bytes"] or hashlib.sha256(data).hexdigest() != info["sha256"]:
            raise ValueError(f"annotation checksum mismatch: {path}")
        dest = output / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    (output / "manifest.json").write_bytes(manifest_bytes)
    (output / "READY.json").write_bytes(ready_bytes)
    verify(output, release)
    print(f"Staged and verified {len(manifest['files'])} annotations to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("package", "verify", "publish", "stage"))
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--version", default="human-hands-v1")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.action == "package":
        m = package(args.release, args.annotations, args.version)
        print(f"Packaged {len(m['files'])} files for {m['release']}/{m['version']}")
    elif args.action == "verify":
        m = verify(args.annotations, args.release)
        print(f"Verified {len(m['files'])} annotation files")
    elif args.action == "publish":
        publish(args.release, args.annotations, args.dry_run)
    else:
        stage(args.release, args.annotations, args.version)


if __name__ == "__main__":
    main()
