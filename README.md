# PathMNIST color robustness experiment

The comparison estimates the effect of training-time RGB augmentation on original and synthetically shifted patches. Both arms use the same fixed stratified training subset, model, training order within each paired seed, and optimizer. Results describe the held-out PathMNIST test patches and two predefined synthetic shift directions. The shifts approximate color variation without modeling a particular laboratory's staining process.

## Reproduce

Python 3.12 with NumPy and CUDA-enabled PyTorch is sufficient. The AutoDL run uses PyTorch 2.5.1+cu124. Get the 28 × 28 PathMNIST archive from the [official MedMNIST Zenodo release](https://zenodo.org/records/10519652/files/pathmnist.npz?download=1). The entry point checks the archive against the published MD5. Run from the project directory using fresh output paths.

```sh
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
python experiment.py --data pathmnist.npz --output sanity --train-size 1000 --seeds 11 --epochs 1
python experiment.py --data pathmnist.npz --output results/reproduction
```

On the AutoDL instance used for this study, use `/root/miniconda3/bin/python` and `--data ../pathmnist.npz` from the project directory. The archive is kept outside the repository. The example installation command is for a fresh environment. The existing AutoDL environment already has the dependencies.

The formal protocol uses 10,000 training patches, three paired training seeds (11, 22, 33), a fixed subset seed (2026), 20 epochs, batch size 256, AdamW with learning rate 0.001 and weight decay 0.01. The CNN uses three 3 × 3 convolutions with 32, 64, and 128 output channels, batch normalization and ReLU, with 2 × 2 max pooling after the first two blocks. Global average pooling and a linear layer produce nine logits. The final epoch is evaluated on the complete official validation and test partitions. The validation score is descriptive and does not select a checkpoint.

The treatment samples gains independently from uniform [0.80, 1.20] and offsets independently from uniform [−0.055, 0.055] for each image and RGB channel, then clamps pixels to [0, 1]. At test time, each shifted condition evaluates two fixed RGB palettes on the same 7,180 unique patches. Mild uses half of the gain deviation from 1 and half of the offset used for moderate. Exact palettes are stored in `config.json`. The score for a shifted condition averages the two palette-specific scores. Each palette contributes one confusion matrix and uses the same labels.

The script writes the selected training indices, configuration, per-run logs and confusion matrices, a CSV of per-seed scores, and aggregate and paired-effect CSVs. A positive drop reduction means augmentation reduced the clean-to-shift performance drop. Standard deviations are sample standard deviations across three seeds. They describe run-to-run variation on a fixed dataset.

## Completed run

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

## Reproduce the category analysis and paper figure

Run these commands from the repository directory using the saved results. The analysis and plot run on CPU and use the included confusion matrices and summary CSV.

```sh
python analyze_class_f1.py
python -m pip install matplotlib==3.11.2
python plot_robustness.py
```

[`class_f1.csv`](class_f1.csv) contains one row per condition and class, using the [official PathMNIST label mapping](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py). Class F1 is calculated separately for each transformation, then averaged within each seed and arm. The paired difference is augmented minus baseline in percentage points. The CSV also reports patch counts, the sample standard deviation of the paired differences, and the number of seeds favoring augmentation. `plot_robustness.py` reads `results_gamma_ckpt/summary.csv` and writes `robustness.pdf` to the repository root.

## Workflow provenance

The existing paper plan and draft supplied the comparison and reporting protocol. Implementation and deployment follow the [ARIS experiment-bridge workflow](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/main/skills/experiment-bridge) in Codex through protocol extraction, implementation, an initial small run, and formal result collection. The code was checked in this session and exercised with the small run. Independent cross-model review was not performed.
