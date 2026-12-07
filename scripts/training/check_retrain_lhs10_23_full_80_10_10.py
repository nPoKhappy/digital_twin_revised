"""Read-only integrity check for the 63 completed rawsplit experiments.

Unlike the training launcher's --check-only, this checks completed artifacts
without trying to reserve their output paths or launching training.
"""
from collections import Counter
from glob import glob
from math import isclose, isfinite
from pathlib import Path

from scripts.prediction import validate_rawsplit_63 as validation
from scripts.training import run_retrain_lhs10_23_full_80_10_10 as runner


DG_SETTINGS = {
    "dg_ratio0p015": (0.015, 1000),
    "dg_ratio0p15": (0.15, 20000),
    "dg_ratio1p5": (1.5, 500000),
    "dg_ratio15": (15.0, 10000000),
    "dg_ratio150": (150.0, 500000000),
}
FAMILY_COUNTS = {"no_gain": 1, "gain": 5, "ss_only": 5, "gain_ss": 5, "difficult_gradnorm": 5}


def check_job_settings(jobs, configs):
    expected_counts = {(seed, family): count for seed in (42, 43, 44)
                       for family, count in FAMILY_COUNTS.items()}
    if Counter((job["seed"], job["family"]) for job in jobs) != expected_counts:
        raise ValueError("Unexpected model family/seed counts")
    for job in jobs:
        seed, family, alias = job["seed"], job["family"], job["alias"]
        cfg = configs[(seed, alias)]
        train, data = cfg["training"], cfg["data"]
        if job["module"] != runner.MODULES[family] or train["seed"] != seed:
            raise ValueError(f"Trainer or seed mismatch: {alias}/{seed}")
        if (set(data["training_files"]) != runner.DYNAMIC_NAMES
                or data["path"] != "./data/Claus_dynamic/"
                or not data.get("split_before_downsample")
                or not isclose(float(data["test_data_split"]), 0.1)
                or not isclose(float(data["valid_data_split"]), 1 / 9)
                or train.get("scaler_fit_scope") != "train_only"):
            raise ValueError(f"Unexpected split or scaler: {alias}/{seed}")
        args = job.get("cli_args", [])
        if family != "difficult_gradnorm":
            if args:
                raise ValueError(f"Unexpected extra training arguments: {alias}/{seed}")
            continue
        if alias not in DG_SETTINGS or not job["exp_name"].endswith("_difficult_group_gradnorm_no_ss"):
            raise ValueError(f"Unexpected DG experiment: {alias}/{seed}")
        flags = ("--no-ss", "--use-config-steady-state-source", "--target-ratio", "--max-scale")
        if len(args) != 6 or any(args.count(flag) != 1 for flag in flags):
            raise ValueError(f"Missing or repeated DG CLI flags: {alias}/{seed}")
        try:
            ratio = float(args[args.index("--target-ratio") + 1])
            cap = float(args[args.index("--max-scale") + 1])
        except (IndexError, ValueError) as exc:
            raise ValueError(f"Invalid DG CLI value: {alias}/{seed}") from exc
        expected_ratio, expected_cap = DG_SETTINGS[alias]
        if (not all(isfinite(x) for x in (ratio, cap)) or ratio <= 0 or cap <= 0
                or not isclose(ratio, expected_ratio) or not isclose(cap, expected_cap)
                or not isclose(ratio, float(train["dg_target_ratio"]))
                or not isclose(cap, float(train["dg_max_scale"]))
                or float(train["ss_loss_weight"]) != 0):
            raise ValueError(f"DG arguments and configuration disagree: {alias}/{seed}")
        path_pattern = runner.ROOT / train["steady_state_source_path"]
        files = {Path(path).name for path in glob(str(path_pattern))}
        if files != runner.LHS_NAMES:
            raise ValueError(f"DG steady-state source does not match the 11 ANN files: {alias}/{seed}")


def main():
    jobs, configs, _, protocol = validation.preflight()
    check_job_settings(jobs, configs)
    print(f"PASS: {len(jobs)} completed configurations and checkpoints; "
          f"{len(protocol['sources_sha256'])} source/artifact hashes verified.")
    print("PASS: raw split and train-only scaler; DG ratios, caps and CLI flags.")
    print("Read-only: no training was started and no result was changed.")


if __name__ == "__main__":
    main()
