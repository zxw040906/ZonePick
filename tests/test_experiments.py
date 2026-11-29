import csv
import json
from pathlib import Path
import tempfile
import unittest

from zonepick.experiments import INDEX, export_run, invalidate, seal_run


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.archive = self.root / "experiments"
        self.archive.mkdir()
        (self.archive / "INDEX.csv").write_text(",".join(INDEX) + "\n")
        self.note = self.root / "review.md"
        self.note.write_text("# Real test evidence\n")

    def bundle(self, run_id, *, protocol="development-v1", config=None, seal=True):
        run = Path(tempfile.mkdtemp(dir=self.root))
        metadata = dict(
            run_id=run_id, date="2026-11-29", code_commit="a" * 40,
            dataset_version="pilot-test", split_hash="b" * 64,
            evaluation_protocol=protocol, mic_counts=[8, 2], algorithms={"das": {}},
            model={}, checkpoint=None, seed=1, environment={"python": "3.10"},
            training_steps=None, splits={"test": 1}, status="completed",
            development_validation=True,
        )
        (run / "metadata.json").write_text(json.dumps(metadata))
        (run / "config.json").write_text(json.dumps(config or {"seed": 1}))
        (run / "summary.csv").write_text("algorithm,mic_count,si_sdr_db\ndas,8,-1\n")
        if seal:
            seal_run(run)
        return run

    def publish(self, run, experiment=None):
        return export_run(run, self.archive, "benchmark", "test-run", self.note, experiment)

    def test_retry_repetition_and_invalidation(self):
        first = self.bundle("first")
        directory = self.publish(first)
        self.assertEqual(self.publish(first), directory)
        self.assertEqual(self.publish(self.bundle("second"), "EXP-0001"), directory)
        self.assertEqual({path.name for path in (directory / "repetitions").iterdir()}, {"first", "second"})
        invalidate(self.archive, "EXP-0001", self.note)
        with (self.archive / "INDEX.csv").open() as stream:
            entries = list(csv.DictReader(stream))
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["status"], "invalidated")
        self.assertTrue((directory / "repetitions/first/summary.csv").is_file())

    def test_rejects_modified_files_private_config_and_mixed_protocols(self):
        first = self.bundle("first")
        self.publish(first)
        with self.assertRaises(ValueError):
            self.publish(self.bundle("first", config={"seed": 2}))
        with self.assertRaises(ValueError):
            self.publish(self.bundle("second", protocol="another"), "EXP-0001")
        with self.assertRaises(ValueError):
            seal_run(self.bundle("private", config={"api_key": "private"}, seal=False))
        (first / "summary.csv").write_text("algorithm,mic_count,si_sdr_db\ndas,8,0\n")
        with self.assertRaises(ValueError):
            self.publish(first)
