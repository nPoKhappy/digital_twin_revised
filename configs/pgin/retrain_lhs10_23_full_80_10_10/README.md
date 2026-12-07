# Full-trajectory 80/10/10 retraining

This separate experiment trains the same five model families and three seeds
using the complete R5, R5-1, R5-2, and R5-6 dynamic CSVs. For each raw
trajectory, the first 80% is training, the next 10% is the training-time
validation set for checkpoint selection and early stopping, and the last 10%
is held out from training. Each segment is downsampled independently after
splitting, and dynamic scaler statistics are fitted only on the training
segment. The existing `*_test_split.csv` files match the raw held-out segments.
These previously used test cases are not a fresh blind test.

Each seed has 21 configurations: No-Gain (1), Gain (5), SS-only (5), Gain+SS
(5), and Difficult-GradNorm (5). Existing hyperparameters, including DG caps
estimated from the previous training protocol, are retained; the caps have not
been recalibrated for this split. The shared ANN teacher is unchanged.

From the repository root, check or run one seed at a time per terminal:

```powershell
.\.venv\Scripts\python.exe -u -m scripts.training.run_retrain_lhs10_23_full_80_10_10 --seed 42 --check-only
.\.venv\Scripts\python.exe -u -m scripts.training.run_retrain_lhs10_23_full_80_10_10 --seed 42
```

Replace `42` with `43` or `44`. Runs write new checkpoints and outputs without
overwriting the earlier experiment. A failed or interrupted batch does not
automatically resume; inspect its record and active processes before retrying.
The `--check-only` option performs the same overwrite checks as an actual
launch. If that seed already has checkpoints, result directories, or a batch
record, it intentionally raises `FileExistsError`; it is not a health check
for completed models. Do not delete or overwrite a completed run to make this
check pass. To inspect completed checkpoints and scalers, use the separate
read-only integrity check:

```powershell
.\.venv\Scripts\python.exe -m scripts.training.check_retrain_lhs10_23_full_80_10_10
```

This checks all 63 completed configurations, source hashes, model/scaler
artifacts, and DG manifest arguments. It does not start training or overwrite
any result.

For Difficult-GradNorm, do not launch the trainer with only `--config`.
The trainer's CLI defaults do not read the configured DG ratio and cap, and
without an explicit source flag it uses an older eight-file steady-state
source. The batch launcher reads each job's `cli_args` from the manifest and
supplies `--no-ss`, `--target-ratio`, `--max-scale`, and
`--use-config-steady-state-source`; it also supplies an empty experiment suffix
to avoid appending the DG suffix twice. Use those manifest arguments if a
separately managed single-model run is ever needed, and choose a safe output
location with a documented provenance process.

The per-model prediction entry point is
`scripts.prediction.predict_full_80_10_10`, which checks checkpoint and scaler
hashes before inference. The rawsplit multi-model validation and selected-test
entry points are `scripts.prediction.validate_rawsplit_63` and
`scripts.prediction.compare_rawsplit_selected_test`, respectively. They write
to the rawsplit result directories and verify their recorded inputs.

The configuration preparation tool reads its original templates from Git
commit `b2d3876ec61a1a866d334ead742e9f9e060333d8`, so that commit must be
available when regenerating configurations. Already-prepared training and
prediction configurations do not require the old configuration directory.
