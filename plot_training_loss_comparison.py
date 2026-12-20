"""Plot the saved training loss histories for both microscopy datasets."""

from pathlib import Path

from make_strength_figures import STYLE, draw_loss, plt


def main():
    root = Path(__file__).resolve().parent
    output = root / "figures_strength"
    output.mkdir(exist_ok=True)
    panels = (
        ("results_strength", "(a) PathMNIST"),
        ("results_bloodmnist", "(b) BloodMNIST"),
    )
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.65), sharey=True, layout="constrained")
        for ax, (results, title) in zip(axes, panels):
            draw_loss(ax, root / results)
            ax.set_title(title)
        axes[0].set_ylabel("Training cross-entropy")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
        for extension in ("pdf", "png"):
            fig.savefig(output / f"training_loss_comparison.{extension}", dpi=400, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
