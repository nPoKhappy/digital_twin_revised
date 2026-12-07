"""Plot precomputed Aspen/ANN directional validation, without rerunning inference."""

from pathlib import Path, PureWindowsPath
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/evaluation/ann_retrain_lhs10_23_large_step_validation"
OUTPUT = ROOT / "results/visualization/ann_aspen_step_change_validation"
PAIRS = [
    ("air2_SP", "B35_H2S", r"Air2 $\rightarrow$ H$_2$S"),
    ("HEATER2_output_T_SP", "B35_H2S", r"T2 $\rightarrow$ H$_2$S"),
    ("air2_SP", "B35_SO2", r"Air2 $\rightarrow$ SO$_2$"),
    ("HEATER2_output_T_SP", "B35_SO2", r"T2 $\rightarrow$ SO$_2$"),
]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def plot(summary, comparison, filename):
    subset = summary[summary.comparison == comparison]
    plt.rcParams.update({"font.family": "Arial", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, (region, heading) in zip(axes, [("core", "(a) In-range"), ("soft_ood", "(b) Soft-OOD")]):
        data = subset[subset.region == region].set_index(["mv", "target"])
        values = [data.loc[(mv, target), "agreement_percent"] for mv, target, _ in PAIRS]
        y = np.arange(len(PAIRS))
        ax.barh(y, values, color="#0072B2", height=0.60)
        for yi, value in zip(y, values):
            ax.text(value + 1.2, yi, f"{value:.1f}%", va="center", fontsize=8)
        ax.set_yticks(y, [label for _, _, label in PAIRS])
        ax.set_xlim(0, 115)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Direction agreement (%)")
        ax.set_title(heading, loc="left", fontsize=10)
        ax.grid(axis="x", alpha=0.25, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=2.2)
    for suffix in ["pdf", "png"]:
        fig.savefig(OUTPUT / f"{filename}.{suffix}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    comparison_path = SOURCE / "gain_comparisons.csv"
    status_path = SOURCE / "pair_status.csv"
    protocol_path = SOURCE / "evaluation_protocol.json"
    df = pd.read_csv(comparison_path)
    statuses = pd.read_csv(status_path)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))

    # The saved comparisons describe paired, one-MV experiments. Each valid
    # base pair appears once for each of its two output variables.
    assert len(statuses) == 2500 and statuses.base_id.is_unique
    assert (df.pair_status == "valid").all()
    assert len(df) == 2 * statuses.pair_status.eq("valid").sum()
    assert df.groupby("base_id").size().eq(2).all()
    assert df.delta_mv.ne(0).all()
    for name in ("aspen", "ann"):
        suffix = "" if name == "aspen" else "_float32"
        assert np.allclose(df[f"{name}_gain{suffix}"], df[f"{name}_delta_y{suffix}"] / df.delta_mv)
    assert np.array_equal(np.sign(df.aspen_gain), df.aspen_sign)
    assert np.array_equal(np.sign(df.ann_gain_float32), df.ann_sign_float32)

    # No data-dependent dead zone: exact zero is a separate, nonmatching
    # category, as in the original evaluation. This input has no zero values.
    assert (df.aspen_gain != 0).all() and (df.ann_gain_float32 != 0).all()
    assert (df.ann_local_gradient_float32 != 0).all()
    df["finite_match"] = np.sign(df.aspen_gain) == np.sign(df.ann_gain_float32)
    df["local_match"] = np.sign(df.aspen_gain) == np.sign(df.ann_local_gradient_float32)
    assert (df.finite_match == df.finite_step_comparison.eq("match")).all()
    assert (df.local_match == df.local_gradient_vs_aspen.eq("match")).all()

    rows = []
    for region in ("core", "soft_ood"):
        for mv, target, label in PAIRS:
            data = df[(df.region == region) & (df.mv == mv) & (df.target == target)]
            planned = statuses[(statuses.region == region) & (statuses.mv == mv)]
            valid = planned.pair_status.eq("valid").sum()
            assert len(data) == valid
            for comparison, column in [("finite_step", "finite_match"), ("ann_local_gradient", "local_match")]:
                matches = int(data[column].sum())
                rows.append({"comparison": comparison, "region": region, "mv": mv, "target": target,
                    "planned_pairs": len(planned), "valid_pairs": len(data), "matches": matches,
                    "mismatches": len(data) - matches, "agreement_percent": 100 * matches / len(data),
                    "valid_pair_percent": 100 * len(data) / len(planned),
                    "cross_region_valid_pairs": int(data.crosses_core_boundary.sum()),
                    "aspen_zero": int(data.aspen_gain.eq(0).sum()),
                    "ann_zero": int((data.ann_gain_float32 if comparison == "finite_step" else data.ann_local_gradient_float32).eq(0).sum())})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT / "direction_agreement_by_pair.csv", index=False, float_format="%.8f")
    plot(summary, "finite_step", "finite_step_direction_agreement")
    plot(summary, "ann_local_gradient", "local_gradient_direction_agreement")
    pd.read_csv(SOURCE / "coverage_by_stratum.csv").to_csv(OUTPUT / "coverage_by_stratum.csv", index=False)

    hashes = {}
    for path in (comparison_path, status_path, protocol_path, SOURCE / "coverage_by_stratum.csv"):
        hashes[str(path.relative_to(ROOT)).replace("\\", "/")] = sha256(path)
    protected = {}
    for absolute, recorded in protocol["protected_sha256"].items():
        win = PureWindowsPath(absolute)
        parts = win.parts
        if "digital_twin_revised" not in parts:
            continue
        rel = Path(*parts[parts.index("digital_twin_revised") + 1:])
        current = ROOT / rel
        protected[str(rel).replace("\\", "/")] = {"recorded_sha256": recorded, "current_sha256": sha256(current) if current.is_file() else None}
    (OUTPUT / "provenance.json").write_text(json.dumps({"evaluation_source_sha256": hashes,
        "protected_recorded_and_current": protected, "input_pairs": len(statuses), "valid_pairs": int(statuses.pair_status.eq("valid").sum()),
        "region_definition": "base operating point; endpoints may cross region boundaries",
        "gain_definition": "(step output - base output) / signed delta MV",
        "zero_policy": "exact sign, no near-zero filtering; zeros separately identified and not treated as a directional match",
        "step_magnitudes": protocol["step_magnitudes"], "recomputed_ANN_inference": False}, indent=2), encoding="utf-8")
    (OUTPUT / "figure_captions.md").write_text(
        "# Figure captions and scope\n\n"
        "**Finite-step direction.** Direction agreement between Aspen and the ANN over paired steady-state operating points. For both, gain is (step output − base output) / signed MV step. The two panels classify operating regions by the **baseline** point; some stepped endpoints cross a region boundary. Air2 step magnitude is 22.2431 and T2 step magnitude is 10.7080 °C, with both signs represented. Percentages use valid completed Aspen pairs only. Exact sign is used without a near-zero exclusion; all plotted Aspen and ANN gains are nonzero. Full match and denominator counts, planned-pair coverage, and cross-region counts are in `direction_agreement_by_pair.csv`. No error bars are shown.\n\n"
        "**ANN local-gradient direction.** Direction agreement between the ANN gradient at the baseline point and Aspen finite-step gain, calculated from the same valid pairs. This is not a comparison against an Aspen infinitesimal derivative. Exact sign is used without the ANN gain threshold used by other KCI analyses. All ANN gradients and Aspen finite-step gains in this dataset are nonzero.\n\n"
        "The dataset comprises 2,500 planned pairs, of which 1,335 have both endpoints marked Run Completed. Core: 876/1,250; soft-OOD: 459/1,250. Completion varies strongly by sampling stratum; see `coverage_by_stratum.csv`. A completed solver status is not independent confirmation of convergence. This analysis concerns steady-state endpoint responses; it does not validate dynamic trajectories or closed-loop behavior. Percentages describe the observed completed pairs, not an unbiased estimate for all planned conditions.\n\n"
        "Source: `results/evaluation/ann_retrain_lhs10_23_large_step_validation/`. Its existing outputs were plotted without rerunning inference. The source protocol records input and ANN/scaler hashes; see `provenance.json` for current comparison.\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
