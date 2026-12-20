"""Summarize paired class-level F1 from the saved PathMNIST confusion matrices."""

import csv
import json
from pathlib import Path
from statistics import mean, stdev


# Class IDs follow the official MedMNIST PathMNIST label mapping.
CLASSES = (
    "Adipose", "Background", "Debris", "Lymphocytes", "Mucus", "Smooth muscle",
    "Normal colon mucosa", "Cancer-associated stroma",
    "Colorectal adenocarcinoma epithelium",
)
CONDITIONS = ("clean", "mild", "moderate", "gamma")
ARMS = ("baseline", "color_aug")


def class_f1(matrix, class_id):
    true_count = sum(matrix[class_id])
    predicted_count = sum(row[class_id] for row in matrix)
    denominator = true_count + predicted_count
    return 2 * matrix[class_id][class_id] / denominator if denominator else 0.0


def main():
    root = Path(__file__).resolve().parent
    source = root / "results_gamma_ckpt"
    seeds = json.loads((source / "config.json").read_text())["seeds"]
    runs = {
        (seed, arm): json.loads((source / f"{arm}_seed_{seed}.json").read_text())["tests"]
        for seed in seeds for arm in ARMS
    }
    rows = []
    for condition in CONDITIONS:
        for class_id, class_name in enumerate(CLASSES):
            arm_scores = {}
            supports = set()
            for arm in ARMS:
                scores = []
                for seed in seeds:
                    matrices = runs[seed, arm][condition]["confusions"]
                    if len(matrices) != (1 if condition == "clean" else 2):
                        raise ValueError(f"Unexpected transformation count for {condition}")
                    supports.update(sum(matrix[class_id]) for matrix in matrices)
                    scores.append(mean(class_f1(matrix, class_id) for matrix in matrices))
                arm_scores[arm] = scores
            if len(supports) != 1:
                raise ValueError(f"Test support differs between runs for {class_name}")
            baseline, augmented = (arm_scores[arm] for arm in ARMS)
            differences = [100 * (a - b) for a, b in zip(augmented, baseline)]
            rows.append({
                "condition": condition, "class_id": class_id, "class_name": class_name,
                "n_test_patches": supports.pop(), "n_seeds": len(seeds),
                "baseline_mean_f1_pct": f"{100 * mean(baseline):.6f}",
                "augmented_mean_f1_pct": f"{100 * mean(augmented):.6f}",
                "paired_mean_delta_pp": f"{mean(differences):.6f}",
                "paired_sample_sd_pp": f"{stdev(differences):.6f}",
                "n_seeds_augmented_higher": sum(delta > 0 for delta in differences),
            })
    output = root / "class_f1.csv"
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} class-condition rows to {output.name}")


if __name__ == "__main__":
    main()
