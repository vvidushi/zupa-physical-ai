"""Unit tests for the 298-80 source-index pilot (standard library only)."""

import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from zipfile import ZipFile

from scripts.build_298_80_release import garment_key, index_archive, split_garments


def png(width=2, height=3):
    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    pixels = b"".join(b"\x00" + b"\x00\x00\x00" * width for _ in range(height))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + \
        chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")


class ReleaseIndexTests(unittest.TestCase):
    def test_garment_key_ignores_operator_and_take(self):
        self.assertEqual(garment_key("lp_daily_sstshirt_whitenf_8"), "sstshirt_whitenf")
        self.assertEqual(garment_key("napkin_pink30_3"), "napkin_pink30")

    def test_splits_are_deterministic_and_keep_garments_together(self):
        keys = {f"sstshirt_color{n}" for n in range(5)} | \
            {f"napkin_color{n}" for n in range(10)}
        first = split_garments(keys)
        self.assertEqual(first, split_garments(set(reversed(sorted(keys)))))
        self.assertEqual({name: list(first.values()).count(name) for name in
                          ("train", "val", "test")}, {"train": 9, "val": 3, "test": 3})

    def test_indexes_human_rgb_depth_and_action_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Human_Demonstration"
            root.mkdir()
            archive = root / "sample.zip"
            with ZipFile(archive, "w") as zf:
                stem = "a_sstshirt_green"
                zf.writestr(f"{stem}/bag_images/rgb/1000000000000000000.png", png())
                zf.writestr(f"{stem}/bag_images/depth/1000000000000000000.png", png())
                zf.writestr(f"{stem}/bag_images/rgb/1000000001000000000.png", png())
                zf.writestr(f"{stem}/bag/tracker_total_zed_modified.csv", "time\n")
            _, rows = index_archive(archive, Path(tmp))
            row = rows[0]
            self.assertEqual((row["rgb_frames"], row["depth_frames"],
                              row["paired_timestamps"], row["rgb_only_timestamps"]),
                             (2, 1, 1, 1))
            self.assertEqual(row["capture_span_s"], 1.0)
            self.assertEqual(row["sample_rgb_hw"], [3, 2])
            self.assertIsNone(row["sample_error"])
            self.assertTrue(row["has_action_csv"])

    def test_indexes_robot_root_without_counting_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Robot_Demonstration"
            root.mkdir()
            archive = root / "robot_sweater_resize.zip"
            with ZipFile(archive, "w") as zf:
                stem = "robot_sweater_resize/sweater_blue_1"
                zf.writestr(f"{stem}/bag_top_images/rgb/1000000000000000000.png", png())
                zf.writestr(f"{stem}/bag_top_images/depth/1000000000000000000.png", png())
                zf.writestr(f"{stem}/processed_output.csv", "time\n")
                zf.writestr("__MACOSX/._junk", "ignored")
            _, rows = index_archive(archive, Path(tmp))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["garment_key"], "sweater_blue")
            self.assertEqual(rows[0]["paired_timestamps"], 1)

    def test_indexes_alternate_human_image_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Human_Demonstration"
            root.mkdir()
            archive = root / "sample.zip"
            with ZipFile(archive, "w") as zf:
                stem = "tai_daily_sstshirt_black"
                prefix = f"{stem}/sstshirt_black_bag_images"
                zf.writestr(f"{prefix}/rgb/1000000000000000000.png", png())
                zf.writestr(f"{prefix}/depth/1000000000000000000.png", png())
            _, rows = index_archive(archive, Path(tmp))
            self.assertEqual(rows[0]["paired_timestamps"], 1)
            self.assertIsNone(rows[0]["sample_error"])


if __name__ == "__main__":
    unittest.main()
