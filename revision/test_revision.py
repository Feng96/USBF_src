"""Fast, offline contract checks. Run with Python 3.11 from the project root."""
import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run
from seven.tools import archive, paper


class RevisionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.results = self.root / "results"
        shutil.copytree(run.PACKAGE / "expected", self.results)

    def test_complete_tables(self):
        self.assertEqual(len(run.compare(self.results)), 29)
        archive.run(self.results)
        folder = paper.run(self.results)
        run.national_table(self.results, folder)
        with (folder / "checks.csv").open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 28)
        self.assertTrue(all(r["Result"] == "PASS" for r in rows))
        run.separate_history(self.results)
        self.assertNotIn("submitted5", (self.results / "site_scores.csv").read_text("utf8"))
        self.assertIn("submitted5", (self.results / "historical/site_scores.csv").read_text("utf8"))
        self.assertEqual(json.loads((run.PACKAGE / "metadata/manifest.json").read_text("utf8"))["version"],
                         "v0.2.0")

    def test_missing_and_changed_reference(self):
        test = self.results / "table_6.csv"
        test.write_text("changed", encoding="utf8")
        with patch.object(run, "PACKAGE", self.root):
            shutil.copytree(run.ROOT / "seven/metadata", self.root / "metadata")
            self.results.rename(self.root / "expected")
            with self.assertRaisesRegex(ValueError, "Altered"):
                run.expected_files()
            (self.root / "expected/table_6.csv").unlink()
            with self.assertRaisesRegex(ValueError, "manifest"):
                run.expected_files()

    def test_incorrect_count_rejected(self):
        file = self.results / "table_6.csv"
        file.write_text(file.read_text("utf8").replace("gba,16,", "gba,17,"), encoding="utf8")
        with self.assertRaises(AssertionError):
            run.compare(self.results)

    def test_reprojection_slivers_only_use_area_tolerance(self):
        path = self.results / "changed_area_support.csv"
        with path.open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))

        def save():
            with path.open("w", encoding="utf8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

        row = next(r for r in rows if r["site_slug"] == "ada")
        fraction = float(row["removed_outside_fraction"]) + 0.00005
        row["removed_outside_fraction"] = str(fraction)
        row["removed_outside_reference_m2"] = str(fraction * float(row["removed_m2"]))
        save()
        run.compare(self.results)
        row["removed_outside_fraction"] = "0.1"
        save()
        with self.assertRaises(AssertionError):
            run.compare(self.results)
        row["removed_outside_fraction"] = str(fraction)
        next(r for r in rows if r["site_slug"] == "seven")["removed_outside_fraction"] = "0.6888"
        save()
        with self.assertRaises(AssertionError):
            run.compare(self.results)

    def test_wrong_archive_rejected(self):
        file = self.root / "wrong.zip"
        with ZipFile(file, "w") as z:
            z.writestr("unrelated.txt", "wrong inputs")
        with self.assertRaises(ValueError):
            run.local_input(file, self.root)
        with self.assertRaises(FileNotFoundError), patch.object(run, "PACKAGE", self.root):
            run.obtain(None, self.root, offline=True)


if __name__ == "__main__":
    unittest.main()
