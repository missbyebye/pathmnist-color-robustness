"""Render the PathMNIST test summary as a vector figure for the CVPR paper."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parent
    with (root / "results_gamma_ckpt" / "summary.csv").open(newline="") as source:
        rows = {
            (row["condition"], row["metric"], row["arm"]): row
            for row in csv.DictReader(source)
        }

    conditions = ("clean", "mild", "moderate")
    arms = (
        ("baseline", "Baseline", "#AE4318", "s", "--"),
        ("color_aug", "Color augmentation", "#005981", "o", "-"),
    )
    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True}):
        figure, axes = plt.subplots(1, 2, figsize=(6.75, 2.22), sharey=True,
                                    layout="constrained")
        for axis, (metric, title) in zip(axes, (("macro_f1", "(a) Macro-F1"),
                                               ("accuracy", "(b) Accuracy"))):
            for arm, label, color, marker, linestyle in arms:
                values = [rows[condition, metric, arm] for condition in conditions]
                if any(int(row["n_seeds"]) != 3 for row in values):
                    raise ValueError("The manuscript figure expects three seeds per condition.")
                axis.errorbar(
                    range(3), [100 * float(row["mean"]) for row in values],
                    yerr=[100 * float(row["sample_sd"]) for row in values],
                    label=label, color=color, marker=marker, linestyle=linestyle,
                    linewidth=1.5, markersize=4.5, capsize=3,
                )
                gamma = rows["gamma", metric, arm]
                if int(gamma["n_seeds"]) != 3:
                    raise ValueError("The gamma figure expects three seeds per arm.")
                axis.errorbar(
                    3.35, 100 * float(gamma["mean"]),
                    yerr=100 * float(gamma["sample_sd"]), color=color, marker=marker,
                    linestyle="none", linewidth=1.5, markersize=4.5, capsize=3,
                )
            axis.axvline(2.66, color="#89939B", linewidth=0.65, linestyle=":")
            axis.set(title=title, xlim=(-0.24, 3.66), ylim=(0, 80),
                     yticks=range(0, 81, 20))
            axis.set_xticks([0, 1, 2, 3.35], ["Original", "Mild", "Moderate", "Gamma"])
            axis.grid(axis="y", color="#D9E0E6", linewidth=0.6)
        axes[0].set_ylabel("Test score (%)")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside upper center", ncols=2,
                      frameon=False)
        figure.savefig(root / "robustness.pdf", facecolor="white")
        plt.close(figure)


if __name__ == "__main__":
    main()
