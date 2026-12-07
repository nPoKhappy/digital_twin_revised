"""Check completed-run verification and the DG argument safety contract."""
from copy import deepcopy
import unittest

from scripts.prediction import validate_rawsplit_63
from scripts.training import check_retrain_lhs10_23_full_80_10_10 as check


class CompletedRawsplitIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs, cls.configs, _, cls.protocol = validate_rawsplit_63.preflight()

    def test_real_completed_experiments(self):
        self.assertEqual(63, len(self.jobs))
        self.assertGreater(len(self.protocol["sources_sha256"]), 63)
        check.check_job_settings(self.jobs, self.configs)

    def test_rejects_dg_cli_ratio_or_cap_mismatch(self):
        jobs = deepcopy(self.jobs)
        job = next(j for j in jobs if j["family"] == "difficult_gradnorm")
        job["cli_args"][job["cli_args"].index("--max-scale") + 1] = "50"
        with self.assertRaisesRegex(ValueError, "DG arguments and configuration disagree"):
            check.check_job_settings(jobs, self.configs)

    def test_rejects_missing_steady_state_source_flag(self):
        jobs = deepcopy(self.jobs)
        job = next(j for j in jobs if j["family"] == "difficult_gradnorm")
        job["cli_args"].remove("--use-config-steady-state-source")
        with self.assertRaisesRegex(ValueError, "Missing or repeated DG CLI flags"):
            check.check_job_settings(jobs, self.configs)


if __name__ == "__main__":
    unittest.main()
