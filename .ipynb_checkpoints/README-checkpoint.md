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

## Workflow provenance

The existing paper plan and draft supplied the comparison and reporting protocol. Implementation and deployment follow the [ARIS experiment-bridge workflow](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/main/skills/experiment-bridge) in Codex through protocol extraction, implementation, an initial small run, and formal result collection. The code was checked in this session and exercised with the small run. Independent cross-model review was not performed.
