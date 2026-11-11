"""Tests for the preliminary Flat'n'Fold T-shirt source-quality screen."""

import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from scripts.audit_298_80_tshirt_sources import audit_action_csv, audit_sources, render_report

HEADER = "time,left_pos,left_ori,left_gripper,right_pos,right_ori,right_gripper\n"
POS = "{'x': 0.1, 'y': 0.2, 'z': 0.3}"
ORI = "{'x': 0.0, 'y': 0.0, 'z': 0.0, 'w': 1.0}"


def action_row(stamp: int, left_pos: str = POS) -> str:
    return f'{stamp},"{left_pos}","{ORI}",0,"{POS}","{ORI}",1\n'


class SourceQualityTests(unittest.TestCase):
    def test_action_csv_screens_timestamps_and_pose_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "actions.zip"
            with ZipFile(path, "w") as zf:
                zf.writestr("actions.csv", HEADER + action_row(10) +
                            action_row(10) + action_row(9, "not a pose"))
            with ZipFile(path) as zf:
                audit = audit_action_csv(zf, "actions.csv")
            self.assertTrue(audit["header_valid"])
            self.assertEqual(audit["rows"], 3)
            self.assertEqual(audit["duplicate_timestamp_rows"], 1)
            self.assertEqual(audit["decreasing_timestamp_rows"], 1)
            self.assertEqual(audit["bad_pose_rows"], 1)
            self.assertEqual(audit["bad_gripper_rows"], 0)

    def test_audit_keeps_source_quality_separate_from_episode_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            folder = repo / "data/raw/flatnfold/Human_Demonstration"
            folder.mkdir(parents=True)
            path = folder / "human_sstshirt_sample.zip"
            member_root = "a_sstshirt_green"
            rgb_stamp = 1_000_000_000_000_000_000
            action_stamp = rgb_stamp
            with ZipFile(path, "w") as zf:
                zf.writestr(f"{member_root}/bag_images/rgb/{rgb_stamp}.png", b"image")
                zf.writestr(f"{member_root}/bag_images/depth/{rgb_stamp}.png", b"depth")
                zf.writestr(f"{member_root}/sstshirt_green_bag/tracker_total_zed_modified.csv",
                            HEADER + action_row(action_stamp))
            relative = str(path.relative_to(repo))
            index = {
                "version": "0.2-source-index",
                "archives": [{"path": relative, "bytes": path.stat().st_size}],
                "sessions": [{
                    "session_id": "human:a_sstshirt_green",
                    "archive": relative,
                    "member_root": member_root,
                    "garment_key": "sstshirt_green",
                    "split": "train",
                    "sample_error": None,
                    "paired_timestamps": 1,
                }],
            }
            audit = audit_sources(index, repo)
            self.assertEqual(audit["status"],
                             "preliminary_source_screen_not_processed_episode_release")
            self.assertEqual(len(audit["sessions"]), 1)
            self.assertEqual(audit["sessions"][0]["screen_reasons"], [])
            self.assertTrue(audit["sessions"][0]["action_rgb_time_overlap"])
            report = render_report(audit)
            self.assertIn("not a processed Episode release", report)
            self.assertIn("Sessions with no flagged findings: 1", report)


if __name__ == "__main__":
    unittest.main()
