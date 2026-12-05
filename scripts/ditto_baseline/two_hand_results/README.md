# DITTO two-hand results

Raw results behind `../REPORT.md`, sections 5 to 7. Each run folder has a `summary.md`, and most also have a
`summary.json` plus one `results.csv` per model (or one `results.csv` / `trials.csv` for the human-demo runs). The
scripts are in `../experiments/`; run them from `scripts/` with `PYTHONPATH=.`. Each script rewrites its folder here.

| Folder | Step | Script | What it is | Headline |
|---|---|---|---|---|
| `step1_no_alignment/` | 1 | `run_step1.py` | DITTO replay with no landmark fit, against scripted, at L0 and L1 | 19% at L0, 0% at L1 |
| `step2_alignment/` | 2 | `run_step2.py` | `ditto`, `ditto_no_align` and scripted, L0-L3, 7 procedures, no disturbances | 49% / 5% / 79% |
| `step3_l2_ablation/` | 3 | `step3_l2_ablation.py` | The same L2 scenes, one change switched off at a time | No size change: 19% to 43% |
| `step3b_size_correction/` | 3b | `step3b_size_correction.py` | Extra `ditto_scale` against `ditto` and scripted | 51% against 49%; IoU 0.890 against 0.834 |
| `step4_perturbations/` | 4 | `step4_perturbations.py` | The 5 disturbances, before PR #35 | `ditto` 26%, scripted 34% |
| `step4b_perturbations_after_fix/` | 4b | `step4b_perturbations_after_fix.py` | The 5 disturbances, after PR #35 | `ditto` 28%, scripted 39% |
| `step5a_human_demos_with_shake_out/` | 5a | (`step5_human_demos.py` before the shake-out skip) | The 7 clean human demos, replayed whole | 0/84, IoU 0.014 |
| `step5_human_demos/` | 5 | `step5_human_demos.py` | The 7 human demos with `ditto` and `ditto_scale`, plus references | 0/84 for both |
| `step5b_human_demos_affine/` | 5b | `step5b_human_demos_affine.py` | Extra `ditto_affine` on the same scenes | 0/84 |
| `step5c_diagnosis/` | 5c | `step5c_diagnosis.py` | Fold labels per take; fit error, grasp catches and where the garment ends up (L0, seeds 0-2) | Humans fold hem-up; the answer key is collar-down |
| `landmarks.json` | | | Shirt landmarks from our Flat'n'Fold scans (the input to the first 5 warehouse landmark files) | |

Other scripts in `../experiments/`:

| Script | What it does |
|---|---|
| `verify_sim_unchanged.py` | Checks that the human-demo handling leaves every simulator plan unchanged (252 of 252 identical) |
| `check_v3_demos.py` | The table of the 17 landmark takes in `human-hands-v3` (report section 4.2) |
| `check_jumps.py` | Counts tracker jumps over 0.25 m in the hand tracks |
| `measure_frame.py` | Table height and tilt, shirt centre and size in the tracker frame (the constants of PR #38) |
| `check_sim_frame.py` | Checks `load_demo(frame="sim")` on the 7 clean takes |
| `inspect_grasps.py` | Every grasp of the 7 clean takes: time, height, distance (it shows the shake-out) |
| `diagnose_human.py`, `diagnose_affine.py`, `diagnose_where.py` | First single-scene diagnoses, later superseded by `step5c_diagnosis.py` |
| `report_stats.py` | Per-procedure and per-level tables used in the report |

The human-demo scripts need the staged warehouse data: `data/warehouse/releases/prod-v1` and
`data/warehouse-annotations-v3` (report, Appendix A.4).
