"""Offline tests for interrupted downloads and selecting exactly the intended shards."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import incomplete_files, load_config, select_shards, sha256_file


class IntegrityTests(unittest.TestCase):
    def test_config_covers_all_21_shards(self):
        config, _ = load_config()
        self.assertEqual(len(config["dataset"]["shards"]), 21)

    def test_same_count_but_wrong_shard_is_rejected(self):
        config, _ = load_config()
        names = config["dataset"]["shards"]
        siblings = [SimpleNamespace(rfilename="shards/" + name, size=10, lfs=None) for name in names]
        siblings[-1].rfilename = "shards/unrelated.tar"
        with self.assertRaisesRegex(ValueError, "missing shards"):
            select_shards(siblings, names)

    def test_interrupted_and_missing_downloads_stay_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "complete.tar").write_bytes(b"abc")
            (root / "interrupted.tar").write_bytes(b"a")
            records = [{"path": name, "bytes": 3} for name in ["complete.tar", "interrupted.tar", "missing.tar"]]
            self.assertEqual([item["path"] for item in incomplete_files(root, records)], ["interrupted.tar", "missing.tar"])

    def test_hash_detects_corruption_that_preserves_size(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "archive.tar"
            path.write_bytes(b"abc")
            before = sha256_file(path)
            path.write_bytes(b"abd")
            self.assertNotEqual(before, sha256_file(path))


if __name__ == "__main__":
    unittest.main()
