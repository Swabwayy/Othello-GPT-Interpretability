"""Plot results from the Othello-GPT probing and intervention experiments.

Run:
    pip install pandas matplotlib numpy
    python plot_othello_results.py

Put this file beside dual_parity_probe_results.csv and the othello_b3_results/
folder. The script will also look beside itself for intervention CSVs if you
moved them out of othello_b3_results/.

Inputs (produced by your existing experiments):
    dual_parity_probe_results.csv
    othello_b3_results/summary_by_magnitude.csv
    othello_b3_results/all_interventions.csv

Outputs: numbered PNG figures saved in othello_figures/.

The probing experiment uses Empty/Mine/Theirs (player-relative labels), while
intervention probes use Empty/Black/White (absolute color). The target array
index in both experiments is [2, 1]; keep that convention explicit in a report.
"""

from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")  # Save figures even without a graphical desktop.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
DETAIL_FRACTION = 0.20  # For the final per-position behavioral plot.


def locate(filename, given_path=None):
    """Find each CSV in the normal output folder or beside this script."""
    candidates = ([Path(given_path)] if given_path else [
        HERE / "othello_b3_results" / filename,
        HERE / filename,
    ])
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Could not find {filename}. Looked in: " + ", ".join(map(str, candidates))
    )


def setup_axis(ax, xlabel="", ylabel=""):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)


def save(fig, output_dir, filename):
    path = output_dir / filename
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_probes(probes, output_dir):
    probes = probes.sort_values("layer")
    layers = probes["layer"].to_numpy()

    # Figure 1: Overall and class-balanced linear decodability by layer.
    fig, ax = plt.subplots(figsize=(8, 5))
    for col, label in [
        ("test_accuracy", "3-class test accuracy"),
        ("balanced_accuracy", "Balanced accuracy"),
        ("occupied_accuracy", "Accuracy on occupied squares"),
    ]:
        ax.plot(layers, 100 * probes[col], marker="o", label=label)
    baseline = 100 * probes["majority_baseline"].iloc[0]
    ax.text(0.02, 0.03, f"Majority-class baseline: {baseline:.1f}% (below axis)",
            transform=ax.transAxes, fontsize=9)
    ax.set_ylim(75, 101)
    ax.set_xticks(layers)
    ax.set_title("Linear probing: target square state by transformer layer")
    setup_axis(ax, "Transformer block (0-indexed)", "Accuracy (%)")
    save(fig, output_dir, "01_probe_accuracy_by_layer.png")

    # Figure 2: The two separately trained parity-specific probes.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(layers, 100 * probes["even_test_accuracy"], marker="o", label="Even-position probe")
    ax.plot(layers, 100 * probes["odd_test_accuracy"], marker="s", label="Odd-position probe")
    ax.set_ylim(85, 101)
    ax.set_xticks(layers)
    ax.set_title("Test accuracy of the even- and odd-position probes")
    setup_axis(ax, "Transformer block (0-indexed)", "Test accuracy (%)")
    save(fig, output_dir, "02_probe_even_vs_odd.png")


def plot_interventions(summary, output_dir):
    summary = summary.sort_values("fraction")
    f = summary["fraction"].to_numpy(dtype=float)

    # Figure 3: How a Layer-5 edit affects the Layer-6 probe margin.
    fig, ax = plt.subplots(figsize=(8, 5))
    actual = summary["mean_real_l6_shift"].to_numpy(dtype=float)
    spread = summary["std_real_l6_shift"].to_numpy(dtype=float)
    ax.plot(f, actual, marker="o", label="Observed Layer-6 margin shift")
    ax.fill_between(f, actual-spread, actual+spread, alpha=0.13,
                    label="Observed ±1 SD across positions")
    ax.plot(f, summary["mean_skip_predicted_shift"], marker="s",
            label="Predicted residual carry-through")
    ax.plot(f, summary["mean_control_l6_shift"], marker="^",
            label="Orthogonal random-control mean")
    ax.axhline(0, linewidth=0.8)
    ax.set_title("Downstream effect of intervening at Layer 5")
    setup_axis(ax, "Intervention fraction × activation norm",
               "Layer-6 Black-minus-White probe margin shift")
    save(fig, output_dir, "03_layer6_margin_propagation.png")

    # Figure 4: Both mean and median KL, because means can hide rare large effects.
    fig, ax = plt.subplots(figsize=(8, 5))
    for col, label in [
        ("mean_full_kl_real", "Real intervention: mean"),
        ("median_full_kl_real", "Real intervention: median"),
        ("mean_full_kl_control", "Random controls: mean"),
        ("median_full_kl_control", "Random controls: median"),
    ]:
        ax.plot(f, np.maximum(summary[col].to_numpy(dtype=float), 1e-12),
                marker="o", label=label)
    ax.set_yscale("log")
    ax.set_title("How much do next-move probabilities change?")
    setup_axis(ax, "Intervention fraction × activation norm",
               "Full-vocabulary KL divergence (log scale)")
    save(fig, output_dir, "04_output_kl_mean_and_median.png")

    # Figure 5: How often probe predictions themselves flip classes.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(f, 100 * summary["fraction_l5_class_flip"], marker="o",
            label="Layer-5 probe changes class")
    ax.plot(f, 100 * summary["fraction_l6_class_flip"], marker="s",
            label="Layer-6 probe changes class")
    ax.set_ylim(0, 100)
    ax.set_title("Fraction of positions where the probe prediction changes")
    setup_axis(ax, "Intervention fraction × activation norm",
               "Held-out positions with class change (%)")
    save(fig, output_dir, "05_probe_classification_flips.png")

    # Figure 6: Does the model stop assigning probability to legal moves?
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(f, 100 * summary["mean_abs_legal_mass_delta_real"], marker="o",
            label="Real intervention")
    ax.plot(f, 100 * summary["mean_abs_legal_mass_delta_control"], marker="s",
            label="Orthogonal random controls")
    ax.set_title("Change in total probability assigned to legal moves")
    setup_axis(ax, "Intervention fraction × activation norm",
               "Mean absolute change (percentage points)")
    save(fig, output_dir, "06_legal_move_probability_change.png")


def plot_position_sensitivity(details, output_dir, fraction=DETAIL_FRACTION):
    """Compare each real intervention's KL with its 30 controls at one strength."""
    mask = np.isclose(details["fraction"].to_numpy(dtype=float), fraction)
    subset = details.loc[mask]
    real = subset.loc[subset["kind"] == "real", ["game_idx", "step", "kl_full"]]
    controls = subset.loc[subset["kind"] == "orthogonal_control"]
    if real.empty or controls.empty:
        print(f"No detailed results for fraction {fraction:+.2f}; skipping position plot")
        return
    by_pos = controls.groupby(["game_idx", "step"])["kl_full"].quantile(0.95)
    plotted = real.set_index(["game_idx", "step"]).join(by_pos.rename("control_95"))
    plotted = plotted.rename(columns={"kl_full": "real_kl"}).dropna()
    plotted = plotted.sort_values("real_kl", ascending=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    position_numbers = np.arange(1, len(plotted) + 1)
    ax.scatter(position_numbers, np.maximum(plotted["real_kl"], 1e-12),
               s=24, label="Real intervention")
    ax.scatter(position_numbers, np.maximum(plotted["control_95"], 1e-12),
               s=24, label="95th percentile of matched random controls")
    ax.set_yscale("log")
    ax.set_title(f"Position-dependent output sensitivity at fraction {fraction:+.2f}")
    setup_axis(ax, "Held-out positions, sorted by real KL (largest first)",
               "Full-vocabulary KL divergence (log scale)")
    save(fig, output_dir, "07_position_specific_kl.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", help="Path to dual_parity_probe_results.csv")
    parser.add_argument("--summary", help="Path to summary_by_magnitude.csv")
    parser.add_argument("--details", help="Path to all_interventions.csv")
    parser.add_argument("--output", help="Folder to save PNG files")
    args = parser.parse_args()

    output_dir = Path(args.output) if args.output else HERE / "othello_figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    probes = pd.read_csv(locate("dual_parity_probe_results.csv", args.probe))
    summary = pd.read_csv(locate("summary_by_magnitude.csv", args.summary))
    details = pd.read_csv(locate("all_interventions.csv", args.details))

    plot_probes(probes, output_dir)
    plot_interventions(summary, output_dir)
    plot_position_sensitivity(details, output_dir)
    print(f"\nFinished. Find all seven figures in: {output_dir}")


if __name__ == "__main__":
    main()
