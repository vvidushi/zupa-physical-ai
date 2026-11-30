"""Stream only development tracker CSVs and the fingertip calibration from OneDrive."""
from __future__ import annotations

import argparse
import base64
import json
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
from warehouse_design.azure_warehouse.build_prod_from_raw import ONEDRIVE_SHARE_URL
from warehouse_design.ingest.onedrive import API, _get, _headers
from warehouse_design.ingest.remote_zip import RemoteZip
from warehouse_design.prepare_demo_annotations import dev_takes, prepare


def children(parent: dict, headers: dict) -> list[dict]:
    url = f"{API}/drives/{parent['parentReference']['driveId']}/items/{parent['id']}?$expand=children"
    return _get(url, headers).get("children", [])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    takes = dev_takes(args.release)
    episodes = pq.read_table(args.release / "catalog/episode.parquet").to_pylist()
    human_ids = {r["episode_id"] for r in episodes
                 if r["source_name"] == "flatnfold" and r["subject_group"] == "human"}
    needed = {name for name, episode in takes.items() if episode in human_ids
              and not (args.output / "hands" / f"{episode}.npz").exists()}
    share = "u!" + base64.urlsafe_b64encode(ONEDRIVE_SHARE_URL.encode()).decode().rstrip("=")
    headers = _headers()
    root = _get(f"{API}/shares/{share}/driveitem?$expand=children", headers)
    folders = {c["name"]: c for c in root["children"]}
    grasp_files = children(folders["Grasping_Point"], headers)
    grasp = next(c for c in grasp_files if c["name"] == "grasp_point.zip")
    archive = RemoteZip([grasp["@content.downloadUrl"]])
    calibration = next(m for m in archive.members()
                       if m.name == "grasp_point/combined_all_gripper_changes.csv")
    with tempfile.TemporaryDirectory(prefix="zupa_tracks_") as temp:
        temp_dir = Path(temp)
        grasp_csv = temp_dir / "grasp.csv"
        grasp_csv.write_bytes(archive.read(calibration))
        human_files = children(folders["Human_Demonstration"], headers)
        for item in human_files:
            if not needed:
                break
            if not item["name"].endswith(".zip"):
                continue
            print(f"Indexing {item['name']}", flush=True)
            archive = RemoteZip([item["@content.downloadUrl"]])
            wanted = [m for m in archive.members()
                      if m.name.endswith("/tracker_total_zed_modified.csv")
                      and m.name.split("/")[0] in needed]
            for member, data in zip(wanted, archive.read_many(wanted)):
                path = temp_dir / "raw" / member.name.split("/")[0] / "bag" / "tracker_total_zed_modified.csv"
                if path.exists():
                    raise ValueError(f"duplicate tracker take: {member.name}")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                needed.remove(member.name.split("/")[0])
            print(f"  read {len(wanted)} development trackers", flush=True)
        result = prepare(args.release, args.output, raw_dir=temp_dir / "raw", grasp_csv=grasp_csv)
        result["missing_human_takes"] = sorted(needed)
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
