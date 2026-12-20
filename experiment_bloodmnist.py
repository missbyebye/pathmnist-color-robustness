"""Paired BloodMNIST color augmentation strength experiment."""
import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


EXPECTED_MD5 = "7053d0359d879ad8a5505303e11de1dc"
NUM_CLASSES = 8
TRAIN_COUNT = 11959
ARMS = ("baseline", "color_aug")
STRENGTH_ARMS = ("baseline", "color_weak", "color_aug")
CONDITIONS = ("clean", "mild", "moderate")
SHIFT_GAINS = ((1.16, 0.90, 0.84), (0.84, 0.94, 1.16))
SHIFT_OFFSETS = ((0.035, -0.025, -0.040), (-0.035, -0.015, 0.040))
SEVERITY = {"mild": 0.5, "moderate": 1.0}
GAMMA_EXPONENTS = (2 / 3, 1.5)


def stratified_subset(labels, size, seed):
    rng = np.random.default_rng(seed)
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    quotas = counts * (size / len(labels))
    allocation = quotas.astype(int)
    by_remainder = np.argsort(-(quotas - allocation), kind="stable")
    allocation[by_remainder[:size - allocation.sum()]] += 1
    return np.sort(np.concatenate([
        rng.choice(np.flatnonzero(labels == label), allocation[label], replace=False)
        for label in range(NUM_CLASSES)
    ]))


def images_to_device(images, device):
    return torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().to(device)


def model_for(device):
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, NUM_CLASSES),
    ).to(device)


def augment(images, rng, strength=1.0):
    shape = (len(images), 3, 1, 1)
    gain_range = 0.20 * strength
    offset_range = 0.055 * strength
    gains = (1 - gain_range) + (2 * gain_range) * torch.rand(
        shape, generator=rng, device=images.device)
    offsets = -offset_range + (2 * offset_range) * torch.rand(
        shape, generator=rng, device=images.device)
    return (images * gains + offsets).clamp(0, 1)


@torch.inference_mode()
def evaluate(model, images, labels, batch_size, severity=0.0, gammas=(1.0,)):
    model.eval()
    confusions = []
    palettes = list(zip(SHIFT_GAINS, SHIFT_OFFSETS)) if severity else [
        ((1.0, 1.0, 1.0), (0.0, 0.0, 0.0))
    ]
    transformations = [(gain, offset, gamma) for gain, offset in palettes for gamma in gammas]
    for gains, offsets, gamma in transformations:
        gain = 1 + severity * (torch.tensor(gains, device=images.device) - 1)
        offset = severity * torch.tensor(offsets, device=images.device)
        predictions = []
        for batch in images.split(batch_size):
            x = batch.float().div_(255)
            x = (x * gain[None, :, None, None] + offset[None, :, None, None]).clamp_(0, 1)
            if gamma != 1.0:
                x.pow_(gamma)
            predictions.append(model(x).argmax(1))
        pairs = labels * NUM_CLASSES + torch.cat(predictions)
        confusion = torch.bincount(
            pairs.cpu(), minlength=NUM_CLASSES ** 2
        ).reshape(NUM_CLASSES, NUM_CLASSES).numpy()
        confusions.append(confusion)
    scores = []
    for cm in confusions:
        tp = cm.diagonal()
        totals = cm.sum(axis=0) + cm.sum(axis=1)
        f1 = np.divide(2 * tp, totals, where=totals > 0,
                       out=np.zeros(NUM_CLASSES, dtype=float)).mean()
        scores.append((tp.sum() / cm.sum(), f1))
    accuracy, macro_f1 = np.mean(scores, axis=0)
    return {"accuracy": float(accuracy), "macro_f1": float(macro_f1),
            "n_images": len(labels), "n_palettes": len(transformations),
            "confusions": [cm.tolist() for cm in confusions]}


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_pair(args, seed, data, device, output):
    train_images, train_labels, val_images, val_labels, test_images, test_labels = data
    runs = []
    for arm in STRENGTH_ARMS if args.weak_arm else ARMS:
        torch.manual_seed(seed)
        order_rng = torch.Generator().manual_seed(seed)
        color_rng = torch.Generator(device=device).manual_seed(seed + 10000)
        model = model_for(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        epoch_log = []
        start = time.perf_counter()
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []
            permutation = torch.randperm(len(train_labels), generator=order_rng).to(device)
            for indices in permutation.split(args.batch_size):
                images = train_images[indices].float().div_(255)
                if arm == "color_aug":
                    images = augment(images, color_rng)
                elif arm == "color_weak":
                    images = augment(images, color_rng, strength=0.5)
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(images), train_labels[indices])
                loss.backward()
                optimizer.step()
                losses.append(loss.detach() * len(indices))
            mean_loss = torch.stack(losses).sum().item() / len(train_labels)
            epoch_log.append({"epoch": epoch, "train_loss": mean_loss})
            if epoch == 1 or epoch == args.epochs or epoch % 5 == 0:
                print(f"seed={seed} {arm} epoch={epoch}/{args.epochs} loss={mean_loss:.4f}", flush=True)

        if args.save_weights:
            checkpoint = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
            torch.save(checkpoint, output / "weights" / f"{arm}_seed_{seed}.pt")
        validation = evaluate(model, val_images, val_labels, args.batch_size)
        tests = {condition: evaluate(model, test_images, test_labels, args.batch_size,
                                     SEVERITY.get(condition, 0.0))
                 for condition in CONDITIONS}
        if args.gamma_test:
            tests["gamma"] = evaluate(model, test_images, test_labels, args.batch_size,
                                      gammas=GAMMA_EXPONENTS)
        record = {"seed": seed, "arm": arm, "train_size": len(train_labels),
                  "elapsed_seconds": round(time.perf_counter() - start, 3),
                  "epochs": epoch_log, "validation": validation, "tests": tests}
        (output / f"{arm}_seed_{seed}.json").write_text(json.dumps(record, indent=2) + "\n")
        print(f"seed={seed} {arm} " + " ".join(
            f"{name}:F1={result['macro_f1']:.4f}" for name, result in tests.items()), flush=True)
        runs.append(record)
    return runs


def summarize(output, runs, seeds):
    lookup = {(run["seed"], run["arm"]): run["tests"] for run in runs}
    arms = tuple(dict.fromkeys(run["arm"] for run in runs))
    rows, summary, effects = [], [], []
    for run in runs:
        for condition, result in run["tests"].items():
            rows.append({"seed": run["seed"], "arm": run["arm"], "condition": condition,
                         **{key: value for key, value in result.items() if key != "confusions"}})
    write_csv(output / "per_seed.csv", rows)
    for condition in runs[0]["tests"]:
        for metric in ("macro_f1", "accuracy"):
            def scores(arm, name):
                return [lookup[seed, arm][name][metric] for seed in seeds]

            for arm in arms:
                summary.append({"condition": condition, "metric": metric, "arm": arm,
                                **descriptive_stats(scores(arm, condition))})
            comparisons = [("baseline", "color_aug", "aug")]
            if "color_weak" in arms:
                comparisons.extend([("baseline", "color_weak", "weak"),
                                    ("color_aug", "color_weak", "weak")])
            for reference, arm, label in comparisons:
                ref_label = "baseline" if reference == "baseline" else "aug"
                delta = [a - b for a, b in zip(scores(arm, condition),
                                               scores(reference, condition))]
                effects.append({"condition": condition, "metric": metric,
                                "effect": f"{label}_minus_{ref_label}",
                                **descriptive_stats(delta)})
                if condition != "clean":
                    clean_delta = [a - b for a, b in zip(scores(arm, "clean"),
                                                         scores(reference, "clean"))]
                    effects.append({
                        "condition": condition, "metric": metric,
                        "effect": f"{ref_label}_drop_minus_{label}_drop",
                        **descriptive_stats([shift - clean for shift, clean in
                                            zip(delta, clean_delta)]),
                    })
    write_csv(output / "summary.csv", summary)
    write_csv(output / "paired_effects.csv", effects)


def descriptive_stats(values):
    return {"n_seeds": len(values), "mean": statistics.mean(values),
            "sample_sd": statistics.stdev(values) if len(values) > 1 else ""}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-size", type=int, default=10000)
    parser.add_argument("--subset-seed", type=int, default=2026)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--gamma-test", action="store_true",
                        help="include the test-only nonlinear gamma perturbation")
    parser.add_argument("--save-weights", action="store_true",
                        help="save a final CPU state_dict for each model")
    parser.add_argument("--weak-arm", action="store_true",
                        help="compare half-strength RGB augmentation with the original two arms")
    args = parser.parse_args()
    if not NUM_CLASSES <= args.train_size <= TRAIN_COUNT or min(args.epochs, args.batch_size, args.lr) <= 0:
        parser.error("invalid training size, epochs, batch size or learning rate")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be unique")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu for local checks")
    with args.data.open("rb") as stream:
        data_md5 = hashlib.file_digest(stream, "md5").hexdigest()
    if data_md5 != EXPECTED_MD5:
        parser.error("dataset does not match the official BloodMNIST 28×28 archive")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.save_weights:
        (args.output / "weights").mkdir()
    with np.load(args.data, allow_pickle=False) as archive:
        labels = archive["train_labels"].ravel()
        indices = stratified_subset(labels, args.train_size, args.subset_seed)
        np.save(args.output / "train_indices.npy", indices)
        data = [images_to_device(archive["train_images"][indices], device),
                torch.as_tensor(labels[indices], device=device, dtype=torch.long)]
        for split in ("val", "test"):
            data.extend((images_to_device(archive[f"{split}_images"], device),
                         torch.as_tensor(archive[f"{split}_labels"].ravel(),
                                         device=device, dtype=torch.long)))
    config = {"dataset": "BloodMNIST", "num_classes": NUM_CLASSES,
              "official_split_counts": {"train": TRAIN_COUNT, "val": 1712, "test": 3421},
              "train_size": args.train_size, "subset_seed": args.subset_seed,
              "seeds": args.seeds, "epochs": args.epochs, "batch_size": args.batch_size,
              "lr": args.lr, "weight_decay": 0.01, "data_md5": data_md5,
              "severity": SEVERITY, "shift_gains": SHIFT_GAINS, "shift_offsets": SHIFT_OFFSETS,
              "gamma_test_exponents": GAMMA_EXPONENTS if args.gamma_test else [],
              "save_weights": args.save_weights,
              "augmentation_strength": {"baseline": 0.0, "color_aug": 1.0,
                                        **({"color_weak": 0.5} if args.weak_arm else {})},
              "python": platform.python_version(), "torch": torch.__version__,
              "numpy": np.__version__, "cuda": torch.version.cuda,
              "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    runs = []
    for seed in args.seeds:
        runs.extend(train_pair(args, seed, data, device, args.output))
    summarize(args.output, runs, args.seeds)


if __name__ == "__main__":
    main()
