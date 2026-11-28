import hashlib
import json

import pytest

from test_load_demo import _make_fake_release
from warehouse_design.annotation_release import package, publish, stage, verify


def test_package_binds_annotation_files_and_catalog_to_release(tmp_path):
    release = _make_fake_release(tmp_path)
    member = release / "catalog/release_member.parquet"
    release_manifest = {"artifacts": {"release_member": {"sha256": hashlib.sha256(member.read_bytes()).hexdigest()}}}
    (release / "manifest.json").write_text(json.dumps(release_manifest))
    release_hash = hashlib.sha256((release / "manifest.json").read_bytes()).hexdigest()
    (release / "READY.json").write_text(json.dumps({"ready": True, "manifest_sha256": release_hash}))
    overlay = tmp_path / "overlay"
    (overlay / "landmarks").mkdir(parents=True)
    landmark = overlay / "landmarks/ep_fnf_0000.json"
    landmark.write_text('{}')
    manifest = package(release, overlay, "human-hands-v1")
    assert manifest["release_manifest_sha256"] == release_hash
    assert len(manifest["files"]) == 1
    publish(release, overlay, dry_run=True)
    landmark.write_text('{"changed": true}')
    with pytest.raises(ValueError, match="checksums"):
        verify(overlay, release)


def test_reject_non_dev_annotation(tmp_path):
    release = _make_fake_release(tmp_path)
    member = release / "catalog/release_member.parquet"
    (release / "manifest.json").write_text(json.dumps({"artifacts": {"release_member": {"sha256": hashlib.sha256(member.read_bytes()).hexdigest()}}}))
    sha = hashlib.sha256((release / "manifest.json").read_bytes()).hexdigest()
    (release / "READY.json").write_text(json.dumps({"ready": True, "manifest_sha256": sha}))
    overlay = tmp_path / "overlay"
    (overlay / "landmarks").mkdir(parents=True)
    (overlay / "landmarks/unknown.json").write_text('{}')
    with pytest.raises(ValueError, match="not a development member"):
        package(release, overlay, "v1")


def test_stage_verifies_downloaded_artifacts(tmp_path, monkeypatch):
    from warehouse_design.azure_warehouse import azure_blob_warehouse as azure

    release = _make_fake_release(tmp_path)
    member = release / "catalog/release_member.parquet"
    (release / "manifest.json").write_text(json.dumps({"artifacts": {"release_member": {"sha256": hashlib.sha256(member.read_bytes()).hexdigest()}}}))
    (release / "READY.json").write_text(json.dumps({"ready": True, "manifest_sha256": hashlib.sha256((release / "manifest.json").read_bytes()).hexdigest()}))
    source = tmp_path / "source"
    (source / "hands").mkdir(parents=True)
    (source / "hands/ep_fnf_0000.npz").write_bytes(b"test annotation")
    package(release, source, "v1")

    class Download:
        def __init__(self, path):
            self.path = path

        def readall(self):
            return (source / self.path.removeprefix("annotations/prod-v1/v1/")).read_bytes()

    class Container:
        def download_blob(self, path):
            return Download(path)

    class Client:
        def get_container_client(self, name):
            return Container()

    monkeypatch.setattr(azure, "get_blob_service_client", lambda: Client())
    destination = tmp_path / "staged"
    stage(release, destination, "v1")
    assert verify(destination, release)["version"] == "v1"
    (destination / "hands/ep_fnf_0000.npz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksums"):
        verify(destination, release)


def test_publish_checks_files_before_ready(tmp_path, monkeypatch):
    from warehouse_design.azure_warehouse import azure_blob_warehouse as azure

    release = _make_fake_release(tmp_path)
    member = release / "catalog/release_member.parquet"
    (release / "manifest.json").write_text(json.dumps({"artifacts": {"release_member": {"sha256": hashlib.sha256(member.read_bytes()).hexdigest()}}}))
    (release / "READY.json").write_text(json.dumps({"ready": True, "manifest_sha256": hashlib.sha256((release / "manifest.json").read_bytes()).hexdigest()}))
    overlay = tmp_path / "overlay"
    (overlay / "landmarks").mkdir(parents=True)
    (overlay / "landmarks/ep_fnf_0000.json").write_text('{}')
    package(release, overlay, "v1")
    blobs = {}
    order = []

    class Container:
        def list_blobs(self, name_starts_with):
            return (k for k in blobs if k.startswith(name_starts_with))

        def upload_blob(self, name, data, overwrite):
            assert not overwrite and name not in blobs
            blobs[name] = data.read()
            order.append(name)

        def download_blob(self, name):
            class Download:
                def readall(self):
                    return blobs[name]
            return Download()

    class Client:
        def get_container_client(self, name):
            return Container()

    monkeypatch.setattr(azure, "get_blob_service_client", lambda: Client())
    publish(release, overlay, dry_run=False)
    assert order[-1].endswith("/READY.json")
    with pytest.raises(FileExistsError):
        publish(release, overlay, dry_run=False)
