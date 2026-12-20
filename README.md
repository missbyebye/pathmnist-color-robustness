# PathMNIST color robustness

This study compares three training-time RGB augmentation strengths on original PathMNIST patches, two severities of affine RGB perturbation, and a test-only nonlinear gamma perturbation. All three arms use the same stratified training subset, architecture, optimizer, and training order within each paired seed.

## Latest results

Test macro-F1 (%), mean ± sample standard deviation over three paired seeds.

| Test condition | No augmentation | Half strength | Original strength |
| --- | ---: | ---: | ---: |
| Original | 62.67 ± 1.38 | 63.92 ± 2.74 | 52.14 ± 3.33 |
| Mild affine RGB | 19.82 ± 2.72 | 61.95 ± 2.26 | 52.28 ± 3.92 |
| Moderate affine RGB | 6.19 ± 2.83 | 49.81 ± 8.96 | 51.85 ± 4.93 |
| Nonlinear gamma | 51.02 ± 3.98 | 48.43 ± 1.08 | 45.71 ± 2.64 |

Half-strength augmentation achieved the highest mean on the original and mildly shifted patches. At moderate severity, the original strength had the higher mean and the ordering varied by seed. Both augmentation arms scored below the baseline on the gamma test. These are descriptive results for three paired seeds and synthetic perturbations on a fixed test set.

[Full summary including accuracy](results_strength/summary.csv) · [Per-seed scores](results_strength/per_seed.csv) · [Paired effects](results_strength/paired_effects.csv) · [Run configuration](results_strength/config.json).

## Reproduce the three-strength experiment

The formal run used Python 3.12.3, NumPy 2.1.3 and PyTorch 2.5.1+cu124. Download the 28 × 28 PathMNIST archive from the [official MedMNIST Zenodo release](https://zenodo.org/records/10519652/files/pathmnist.npz?download=1). The entry point checks the archive against the published MD5. Use fresh output paths for each run.

```sh
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
python experiment_strength.py --data pathmnist.npz --output runs/sanity \
  --train-size 1000 --seeds 11 --epochs 1 --weak-arm --gamma-test
python experiment_strength.py --data pathmnist.npz --output runs/strength \
  --weak-arm --gamma-test --save-weights
```

On the original AutoDL instance, the dependencies are already installed. Run from `/root/autodl-tmp/pathmnist-color-robustness` with `/root/miniconda3/bin/python` and `--data ../pathmnist.npz`. The full dataset and model checkpoints are excluded by `.gitignore`. The reproduction command writes nine final state dictionaries to `runs/strength/weights/`. The original run's checkpoints are under `results_strength/weights/` in the synced workspaces.

The formal protocol uses 10,000 training patches, three paired training seeds (11, 22, 33), a fixed subset seed (2026), 20 epochs, batch size 256, AdamW with learning rate 0.001 and weight decay 0.01. The CNN uses three 3 × 3 convolutions with 32, 64, and 128 output channels, batch normalization and ReLU, with 2 × 2 max pooling after the first two blocks. Global average pooling and a linear layer produce nine logits. The final epoch is evaluated on the complete official validation and test partitions. The validation score is descriptive and does not select a checkpoint.

The original-strength arm samples per-image, per-channel gains from uniform [0.80, 1.20] and offsets from uniform [−0.055, 0.055]. The half-strength arm uses [0.90, 1.10] and [−0.0275, 0.0275]. Both clamp pixels to [0, 1]. At test time, each affine severity uses two fixed RGB palettes on the same 7,180 test patches. Mild uses half of the deviation from the identity used for moderate. The nonlinear shift applies `x ** gamma` with exponents 2/3 and 1.5 shared across channels. Each shifted score averages the two transformation-specific scores.

The script writes the selected training indices, configuration, per-run logs and confusion matrices, a CSV of per-seed scores, and aggregate and paired-effect CSVs. A positive drop reduction means augmentation reduced the clean-to-shift performance drop. Standard deviations are sample standard deviations across three seeds. They describe run-to-run variation on a fixed dataset.

## Independent BloodMNIST experiment

[BloodMNIST](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py) is an eight-class RGB blood-cell classification task. We use the official 28 × 28 split of 11,959 training, 1,712 validation, and 3,421 test images. The protocol trains separate models on a fixed stratified subset of 10,000 BloodMNIST training patches using the same three augmentation strengths, three paired seeds, and four evaluation conditions. The classifier output and confusion matrices have eight classes. This experiment measures whether the augmentation trade-off recurs on a different microscopy task.

Download the [official BloodMNIST archive](https://zenodo.org/records/10519652/files/bloodmnist.npz?download=1) and run:

```sh
python experiment_bloodmnist.py --data bloodmnist.npz --output runs/bloodmnist \
  --weak-arm --gamma-test --save-weights
```

On the AutoDL instance use `/root/miniconda3/bin/python` and `--data ../bloodmnist.npz`.

| BloodMNIST test condition | No augmentation | Half strength | Original strength |
| --- | ---: | ---: | ---: |
| Original | 74.34 ± 5.97 | 72.31 ± 3.56 | 72.39 ± 6.53 |
| Mild affine RGB | 29.95 ± 10.96 | 68.44 ± 1.16 | 71.41 ± 6.64 |
| Moderate affine RGB | 8.42 ± 3.17 | 59.26 ± 5.16 | 67.63 ± 8.33 |
| Nonlinear gamma | 28.64 ± 5.43 | 40.74 ± 1.52 | 45.67 ± 10.41 |

Values are macro-F1 (%) with sample standard deviations over three paired seeds. Both data sets show higher mean macro-F1 after RGB augmentation under affine shifts. The gamma comparison differs by task. On BloodMNIST, half-strength and original-strength augmentation improve absolute gamma macro-F1 by 12.10 and 17.03 percentage points, respectively, versus the unaugmented baseline. On PathMNIST the corresponding paired differences are −2.60 and −5.32 points. This check describes the tested tasks and perturbations.

[BloodMNIST summary](results_bloodmnist/summary.csv) · [Per-seed scores](results_bloodmnist/per_seed.csv) · [Paired effects](results_bloodmnist/paired_effects.csv) · [Configuration](results_bloodmnist/config.json). We recalculated accuracy and macro-F1 from all saved confusion matrices. Nine checkpoints were saved in `results_bloodmnist/weights/` on AutoDL and in the synced local working copy.

## Earlier two-arm experiments

`experiment.py` and `experiment_gamma.py` reproduce the earlier runs recorded in `results/` and `results_gamma_ckpt/`, respectively. Their exact source versions are preserved for provenance. Start with `experiment_strength.py` for the latest PathMNIST study.

All six formal AutoDL training runs completed. The scores in [results/summary.csv](results/summary.csv) and paired differences in [results/paired_effects.csv](results/paired_effects.csv) were recomputed independently from the saved confusion matrices. Each palette had 7,180 test patches, and the saved configuration fingerprint matched the local training script.

| Test condition | Baseline macro-F1 (%) | Augmented macro-F1 (%) | Baseline accuracy (%) | Augmented accuracy (%) |
| --- | ---: | ---: | ---: | ---: |
| Original | 62.67 ± 1.38 | 52.14 ± 3.33 | 70.59 ± 1.53 | 61.99 ± 1.62 |
| Mild shift | 19.82 ± 2.72 | 52.28 ± 3.92 | 24.78 ± 1.33 | 61.94 ± 1.81 |
| Moderate shift | 6.19 ± 2.83 | 51.85 ± 4.93 | 12.10 ± 1.69 | 61.01 ± 2.26 |

Across paired runs, augmentation changed macro-F1 by −10.53 percentage points on original images, +32.46 under the mild shift, and +45.66 under the moderate shift. The clean-to-shift macro-F1 drop was reduced by 43.00 and 56.20 points at the two tested severities, respectively.

## Exploratory test-only gamma perturbation

After inspecting the original results, we added a nonlinear test-time transform, `x ** gamma`, on pixels scaled to [0, 1]. The two prespecified exponents, 2/3 and 1.5, brighten and darken the images, respectively. A single exponent applies to all three channels. Each transform uses the same 7,180 held-out test patches and the gamma score averages the two directions. Training still uses only the original baseline or the original channel-wise affine augmentation. The gamma experiment checks transfer to nonlinear tone changes and does not simulate a laboratory stain protocol.

We rerun the original training protocol to obtain checkpoints, save each final model as a PyTorch state dictionary, and repeat all original test conditions to check reproducibility. Run the same extension with:

```sh
python experiment_gamma.py --data pathmnist.npz --output gamma_reproduction --gamma-test --save-weights
```

The command writes checkpoints to `gamma_reproduction/weights/`. Load a checkpoint into `model_for(device)` with `torch.load(path, map_location=device, weights_only=True)` followed by `model.load_state_dict(...)`. The saved results used in the manuscript are in `results_gamma_ckpt/`.

| Gamma evaluation | Baseline (%) | Color augmentation (%) | Paired augmented minus baseline (pp) |
| --- | ---: | ---: | ---: |
| Macro-F1 | 51.02 ± 3.98 | 45.71 ± 2.64 | −5.32 ± 3.03 |
| Accuracy | 59.47 ± 2.78 | 54.04 ± 2.85 | −5.43 ± 0.15 |

Color augmentation reduced the clean-to-gamma macro-F1 drop by 5.22 ± 2.34 percentage points, while absolute gamma macro-F1 remained lower for the augmented model. Thus the absolute advantage under the original affine RGB shifts did not extend to the tested gamma shifts. All 18 original per-seed rows matched the rerun exactly. All six state dictionaries loaded successfully, and re-evaluation from the first checkpoint reproduced its stored gamma confusion matrices and metrics. See [gamma summary](results_gamma_ckpt/summary.csv) and [paired effects](results_gamma_ckpt/paired_effects.csv).

## Regenerate figures and class-level results

These commands use CPU and the included results. The latest figures can be regenerated without downloading the full dataset. `figure_test_patches.npz` contains three 28 × 28 examples from the official test set. See [figure captions and data provenance](FIGURE_NOTES.md).

```sh
python -m pip install numpy==2.1.3 matplotlib==3.11.2
python make_strength_figures.py
python plot_cross_dataset.py
python plot_training_loss_comparison.py

# Optional two-arm analysis and original figure
python analyze_class_f1.py
python plot_robustness.py
```

| Latest figure | Contents |
| --- | --- |
| [Perturbation examples](figures_strength/perturbation_examples.pdf) | The same three real patches under all test transformations |
| [Strength comparison](figures_strength/strength_comparison.pdf) | Macro-F1 and accuracy, with individual seeds and mean ± SD |
| [Training loss](figures_strength/training_loss.pdf) | Epoch cross-entropy for each arm and seed |
| [Cross-dataset comparison](figures_strength/cross_dataset_comparison.pdf) | Matched Macro-F1 panels for PathMNIST and BloodMNIST |
| [Cross-dataset training loss](figures_strength/training_loss_comparison.pdf) | Epoch cross-entropy for each arm and seed on both datasets |

[`class_f1.csv`](class_f1.csv) contains one row per condition and class, using the [official PathMNIST label mapping](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py). Class F1 is calculated separately for each transformation, then averaged within each seed and arm. The paired difference is augmented minus baseline in percentage points. The CSV also reports patch counts, the sample standard deviation of the paired differences, and the number of seeds favoring augmentation. `plot_robustness.py` reads `results_gamma_ckpt/summary.csv` and writes `robustness.pdf` to the repository root.

## Workflow provenance

The existing paper plan and draft supplied the comparison and reporting protocol. Implementation and deployment follow the [ARIS experiment-bridge workflow](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/main/skills/experiment-bridge) in Codex through protocol extraction, implementation, an initial small run, and formal result collection. The code was checked in this session and exercised with the small run. Independent cross-model review was not performed.
