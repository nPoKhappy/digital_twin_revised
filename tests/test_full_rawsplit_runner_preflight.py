"""Exercise real rawsplit manifests without overwriting completed runs."""
from pathlib import Path
import json
import unittest
from unittest.mock import patch

from scripts.training import run_retrain_lhs10_23_full_80_10_10 as runner


class FullRawsplitRunnerPreflightTests(unittest.TestCase):
    def test_all_seed_configs_and_sources_pass_preflight(self):
        jobs = json.loads(runner.MANIFEST.read_text(encoding="utf-8"))
        protected = {
            (runner.ROOT / job[key]).resolve()
            for job in jobs
            for key in ("checkpoint", "results")
        }
        protected.update(
            (runner.RESULT_ROOT / f"seed{seed}" / "_batch_run.json").resolve()
            for seed in (42, 43, 44)
        )
        original_exists = Path.exists

        def exists_without_completed_artifacts(path):
            if path.resolve() in protected:
                return False
            return original_exists(path)

        # Only the already-completed output existence guard is simulated. The
        # config, inputs, teacher, shared source reference and all SHA checks
        # remain real; prepare itself does not write or train anything.
        with patch.object(Path, "exists", exists_without_completed_artifacts):
            for seed in (42, 43, 44):
                selected, sources = runner.prepare(seed)
                self.assertEqual(21, len(selected))
                self.assertEqual({seed}, {job["seed"] for job in selected})
                self.assertEqual(21, len({job["alias"] for job in selected}))
                self.assertGreater(len(sources), 63)

    def test_completed_model_cannot_be_overwritten(self):
        with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
            runner.prepare(42)


if __name__ == "__main__":
    unittest.main()
