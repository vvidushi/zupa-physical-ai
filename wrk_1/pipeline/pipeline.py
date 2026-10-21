"""Phase-0 data pipeline: download -> extract (interim) -> clean (processed) -> manifests."""
from __future__ import annotations

import argparse
import json
import time
from datetime import date

import pandas as pd

from zupa_pipeline import clean, download, extract
from zupa_pipeline.manifest import (
    INTERIM,
    MANIFESTS,
    PROCESSED,
    RAW,
    file_record,
    write_json,
    write_manifest,
)
from zupa_pipeline.sources import RETRIEVED, SOURCES


def stage_download(n_vrf_episodes: int, seed: int) -> pd.DataFrame:
    rows = download.fetch_vrfolding(n_vrf_episodes, seed)
    rows += download.fetch_agilex()
    rows += download.fetch_flatnfold()
    return write_manifest(rows, "raw_manifest")


def stage_extract() -> list[dict]:
    rows = extract.extract_agilex() + extract.extract_vrfolding() + extract.extract_flatnfold()
    write_manifest(rows, "extract_log")
    manifest = []
    for p in sorted(INTERIM.rglob("*")):
        if p.is_file():
            src = p.relative_to(INTERIM).parts[0]
            manifest.append(file_record(p, src, SOURCES[src].licence, SOURCES[src].url, INTERIM))
    write_manifest(manifest, "interim_manifest")
    return rows


def stage_clean(extract_rows: list[dict]) -> dict[str, pd.DataFrame]:
    by_source = {s: [r for r in extract_rows if r["source"] == s] for s in SOURCES}
    kept, dropped = [], []
    for fn, src in ((clean.clean_agilex, "agilex_fold"), (clean.clean_vrfolding, "vrfolding"),
                    (clean.clean_flatnfold, "flatnfold")):
        k, d = fn(by_source[src])
        kept += k
        dropped += d
    episodes = write_manifest(kept, "processed_episodes")
    drops = write_manifest(dropped, "dropped_episodes")
    if drops.empty:
        drops = pd.DataFrame(columns=["episode_id", "source", "reason", "detail"])
        drops.to_csv(MANIFESTS / "dropped_episodes.csv", index=False)
    return {"episodes": episodes, "dropped": drops}


def summarise(extract_rows: list[dict], tables: dict[str, pd.DataFrame]) -> dict:
    episodes, dropped = tables["episodes"], tables["dropped"]
    index = json.loads((MANIFESTS / "vrfolding_index_stats.json").read_text())
    counts = [{"source": "vrfolding (index of last archive parts)", "unit": "episodes",
               "n_in": index["episodes_in_index"],
               "n_dropped": index["episodes_in_index"] - index["episodes_fully_fetchable"],
               "n_out": index["episodes_fully_fetchable"]}]
    for src in ("agilex_fold", "vrfolding"):
        n_in = sum(r["source"] == src for r in extract_rows)
        n_drop = int((dropped["source"] == src).sum()) if len(dropped) else 0
        counts.append({"source": src, "unit": "episodes", "n_in": n_in, "n_dropped": n_drop,
                       "n_out": int((episodes["source"] == src).sum())})
    fn = [r for r in extract_rows if r["source"] == "flatnfold"]
    fn_drop = dropped[dropped["source"] == "flatnfold"]
    for r in fn:
        n_drop = 0
        row_drop = fn_drop[fn_drop["episode_id"] == r["episode_id"]]
        if len(row_drop):
            n_drop = int(row_drop["detail"].str.extract(r"^(\d+)")[0].astype(int).sum())
        counts.append({"source": f"flatnfold ({r['episode_id'].split('_')[1]})",
                       "unit": "grasp-event rows", "n_in": r["n_events"], "n_dropped": n_drop,
                       "n_out": r["n_events"] - n_drop})
    counts_df = write_manifest(counts, "pipeline_counts")
    raw = pd.read_csv(MANIFESTS / "raw_manifest.csv")
    ep = episodes[episodes["source"].isin(["agilex_fold", "vrfolding"])]
    summary = {
        "date_run": date.today().isoformat(),
        "sources_verified_on": RETRIEVED,
        "raw_files": len(raw),
        "raw_bytes": int(raw["bytes"].sum()),
        "episodes_out": len(ep),
        "video_duration_s": float(ep["duration_s"].sum()),
        "steps_out": int(ep["n_steps"].sum()),
        "dir_bytes": {d.name: _dir_size(d) for d in (RAW, INTERIM, PROCESSED)},
        "counts": counts_df.to_dict(orient="records"),
    }
    write_json(summary, "pipeline_summary.json")
    return summary


def _dir_size(path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-vrf-episodes", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    if not args.skip_download:
        stage_download(args.n_vrf_episodes, args.seed)
    rows = stage_extract()
    tables = stage_clean(rows)
    summary = summarise(rows, tables)
    print(pd.DataFrame(summary["counts"]).to_string(index=False))
    print(f"dropped:\n{tables['dropped'].to_string(index=False)}")
    print({k: v for k, v in summary.items() if k != "counts"})
    print(f"pipeline finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
