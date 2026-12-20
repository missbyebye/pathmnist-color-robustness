"""Export reproducible PathMNIST manuscript figures from the saved experiment."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARMS = (
    ("baseline", "No augmentation", "#343C46", "o", "-"),
    ("color_weak", "Half strength", "#0072B2", "s", "--"),
    ("color_aug", "Original strength", "#AA4414", "^", "-."),
)
SEEDS = (11, 22, 33)
CONDITIONS = ("clean", "mild", "moderate", "gamma")
CLASS_NAMES = {3: "Lymphocytes", 7: "Cancer-associated\nstroma", 8: "Adenocarcinoma\nepithelium"}
STYLE = {
    "font.size": 8.5, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.labelcolor": "#20252A", "text.color": "#20252A",
}


def load_patches(path):
    with np.load(path, allow_pickle=False) as archive:
        if "test_images" in archive:
            labels = archive["test_labels"].ravel()
            indices = np.array([np.flatnonzero(labels == label)[0] for label in CLASS_NAMES])
            return archive["test_images"][indices], labels[indices], indices
        return archive["images"], archive["labels"], archive["indices"]


def patch_panel(patches, config):
    images, labels, indices = patches
    x = images.astype(np.float32) / 255
    panels = [("Original", x)]
    for name in ("mild", "moderate"):
        severity = config["severity"][name]
        for index, (gains, offsets) in enumerate(zip(config["shift_gains"], config["shift_offsets"])):
            gain = 1 + severity * (np.asarray(gains, dtype=np.float32) - 1)
            offset = severity * np.asarray(offsets, dtype=np.float32)
            panels.append((f"{name.capitalize()}\nRGB {'AB'[index]}",
                           (x * gain + offset).clip(0, 1)))
    for gamma, caption in zip(config["gamma_test_exponents"],
                              ("Gamma\n$\\gamma=2/3$", "Gamma\n$\\gamma=1.5$")):
        panels.append((caption, x ** gamma))

    fig, axes = plt.subplots(
        len(images), len(panels) + 1, figsize=(6.9, 3.0), layout="constrained",
        gridspec_kw={"width_ratios": [1.85] + [1] * len(panels)},
    )
    fig.get_layout_engine().set(w_pad=0.025, h_pad=0.025, wspace=0.02, hspace=0.02)
    for i, (label, index) in enumerate(zip(labels, indices)):
        axes[i, 0].set_axis_off()
        axes[i, 0].text(0.96, 0.56, CLASS_NAMES[int(label)], transform=axes[i, 0].transAxes,
                        ha="right", va="center", fontsize=8)
        axes[i, 0].text(0.96, 0.26, f"Test index {index}", transform=axes[i, 0].transAxes,
                        ha="right", va="center", fontsize=7, color="#505C68")
        for j, (heading, pixels) in enumerate(panels, start=1):
            axes[i, j].imshow(pixels[i], interpolation="nearest")
            axes[i, j].set_axis_off()
            if i == 0:
                axes[i, j].set_title(heading, fontsize=7.6, pad=4)
    return fig


def load_scores(results):
    with (results / "per_seed.csv").open(newline="") as handle:
        return {(row["condition"], row["arm"], int(row["seed"])): row
                for row in csv.DictReader(handle)}


def draw_performance(ax, values, metric, title, ylim=(0, 82)):
    positions = np.array([0, 1, 2, 3.30])
    for group, (arm, label, color, marker, _) in enumerate(ARMS):
        points = np.array([[100 * float(values[c, arm, seed][metric]) for seed in SEEDS]
                           for c in CONDITIONS])
        positions_arm = positions + (group - 1) * 0.22
        for seed_index, displacement in enumerate((-0.056, 0.0, 0.056)):
            ax.scatter(positions_arm + displacement, points[:, seed_index], marker=marker,
                       s=9, color=color, alpha=0.43, linewidths=0)
        ax.errorbar(positions_arm, points.mean(axis=1), points.std(axis=1, ddof=1),
                    fmt=marker, color=color, markerfacecolor="white", markersize=4.5,
                    linewidth=1.15, capsize=2, label=label)
    ax.axvline(2.64, linestyle=":", linewidth=0.8, color="#82909D")
    ax.set(title=title, xlim=(-0.42, 3.72), ylim=ylim, yticks=range(0, ylim[1] + 1, 20))
    ax.set_xticks(positions, ("Original", "Mild RGB", "Moderate\nRGB", "Gamma"))
    ax.grid(axis="y", color="#DDE3EA", linewidth=0.65)


def performance_panel(results):
    values = load_scores(results)
    figure, axes = plt.subplots(1, 2, figsize=(6.9, 2.7), sharey=True, layout="constrained")
    for ax, (metric, title) in zip(axes, (("macro_f1", "(a) Macro-F1"),
                                         ("accuracy", "(b) Accuracy"))):
        draw_performance(ax, values, metric, title)
    axes[0].set_ylabel("Test score (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    return figure


def draw_loss(ax, results):
    for arm, label, color, marker, style in ARMS:
        histories = [json.loads((results / f"{arm}_seed_{seed}.json").read_text())["epochs"]
                     for seed in SEEDS]
        epochs = [row["epoch"] for row in histories[0]]
        assert all([row["epoch"] for row in h] == epochs for h in histories)
        loss = np.array([[row["train_loss"] for row in history] for history in histories])
        for trajectory in loss:
            ax.plot(epochs, trajectory, linestyle=style, color=color, lw=0.75, alpha=0.27)
        ax.plot(epochs, loss.mean(axis=0), linestyle=style, color=color, lw=1.35,
                marker=marker, markevery=4, markersize=3, label=label)
    ax.set(xlabel="Training epoch", xticks=(1, 5, 10, 15, 20),
           xlim=(0.55, 20.45), ylim=(0, 2.0))
    ax.grid(axis="y", color="#DDE3EA", linewidth=0.65)


def loss_panel(results):
    figure, ax = plt.subplots(figsize=(3.45, 2.4), layout="constrained")
    draw_loss(ax, results)
    ax.set_ylabel("Training cross-entropy")
    ax.legend(loc="upper right", frameon=False, fontsize=7.5)
    return figure


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "figure_test_patches.npz",
                        help="the full PathMNIST archive or the three-patch subset")
    parser.add_argument("--results", type=Path, default=root / "results_strength")
    parser.add_argument("--output", type=Path, default=root / "figures_strength")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.results / "config.json").read_text())
    with plt.rc_context(STYLE):
        for name, fig in (
            ("perturbation_examples", patch_panel(load_patches(args.data), config)),
            ("strength_comparison", performance_panel(args.results)),
            ("training_loss", loss_panel(args.results)),
        ):
            for extension in ("pdf", "png"):
                fig.savefig(args.output / f"{name}.{extension}", dpi=400, facecolor="white")
            plt.close(fig)


if __name__ == "__main__":
    main()
