"""Compare clean and noise-augmented training on the saved stage 10 selections."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SOURCE = RESULTS / "validation_baselines_20261120_024839_285519"
SEEDS = [11, 22, 33, 44, 55]
TRAIN_SIGMA = 0.06
BATCH_SIZE = 32


def load_ids(labels):
    split = RESULTS / "validation_split_v1"
    details = json.loads((SOURCE / "run_details.json").read_text(encoding="utf-8"))
    for name in ("validation_ids.npy", "pool_ids.npy"):
        digest = hashlib.sha256((split / name).read_bytes()).hexdigest()
        if digest != details["split"]["sha256"][name]:
            raise ValueError(f"{name} does not match the stage 10 run.")

    validation = np.load(split / "validation_ids.npy")
    pool = np.load(split / "pool_ids.npy")
    known = np.flatnonzero(np.isin(labels, np.arange(8)))
    if (len(validation) != 400 or len(pool) != 39600
            or not np.array_equal(np.sort(np.r_[validation, pool]), known)):
        raise ValueError("Invalid stage 09 split.")

    selections = {}
    for seed in SEEDS:
        ids = np.load(SOURCE / f"resnet18_{seed}_Entropy_20_ids.npy")
        if ids.shape != (7600,) or len(np.unique(ids)) != 7600 or not np.isin(ids, pool).all():
            raise ValueError(f"Invalid stage 10 training IDs for seed {seed}.")
        selections[seed] = ids
    return validation, selections


def mild_noise_features(model, preprocess, train, ids, device):
    import torch

    batches = []
    with torch.inference_mode():
        for start in range(0, len(ids), BATCH_SIZE):
            images = []
            for index in ids[start:start + BATCH_SIZE]:
                rgb = train.data[index].astype(np.float32) / 255
                rng = np.random.default_rng(900 + int(index))
                noisy = np.clip(rgb + rng.normal(0, TRAIN_SIGMA, rgb.shape), 0, 1)
                image = Image.fromarray((255 * noisy).round().astype(np.uint8))
                images.append(preprocess(image))
            batches.append(model(torch.stack(images).to(device)).cpu().numpy())
            if start % (100 * BATCH_SIZE) == 0:
                print(f"Noisy training features: {min(start + BATCH_SIZE, len(ids))}/{len(ids)}", flush=True)
    return np.concatenate(batches)


def fit_head(features, labels, weights=None):
    for solver in ("lbfgs", "newton-cg"):
        head = LogisticRegression(C=1, solver=solver, max_iter=3000)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                head.fit(features, labels, sample_weight=weights)
            return head
        except ConvergenceWarning as warning:
            print(f"{solver}: {warning}", flush=True)
    raise RuntimeError("Both solvers reached the iteration limit.")


def save_chart(table, folder):
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table.clean_f1_delta_pp, 0.4, label="Clean validation", color="#087E83")
    ax.bar(x + 0.2, table.noise_f1_delta_pp, 0.4, label="Noisy validation", color="#CF603B")
    ax.axhline(0, color="gray", linewidth=1)
    ax.set_xticks(x, table.seed.astype(str))
    ax.set(xlabel="Acquisition seed", ylabel="Macro-F1 change (percentage points)",
           title="Effect of mild training noise at the 20% label budget")
    ax.legend(frameon=False)
    fig.tight_layout()
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "paired_f1_change.png", dpi=160)
    plt.close(fig)


def main():
    import torch
    from torchvision.datasets import CIFAR10
    from evaluation_metrics import assess
    from image_features import extract_features, load_encoder

    train = CIFAR10(root=str(ROOT / "data"), train=True, download=False)
    labels = np.asarray(train.targets)
    validation, selections = load_ids(labels)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = load_encoder("resnet18", device)
    # A training image can belong to several seeds. Extract each view once.
    unique_ids = np.unique(np.concatenate(list(selections.values())))
    print(f"Extracting clean features for {len(unique_ids)} training images on {device}.", flush=True)
    clean = extract_features(model, preprocess, train, unique_ids, device, BATCH_SIZE)
    mild = mild_noise_features(model, preprocess, train, unique_ids, device)
    views = {}
    for domain in ("clean", "noise"):
        views[domain] = extract_features(model, preprocess, train, validation, device, BATCH_SIZE,
                                         noisy=(domain == "noise"))

    run = datetime.now().strftime("noise_augmented_training_%Y%m%d_%H%M%S_%f")
    output = RESULTS / run
    output.mkdir(parents=True)
    details = dict(source_run=SOURCE.name, seeds=SEEDS, train_sigma=TRAIN_SIGMA,
                   validation_sigma=0.12, device=device, weight_per_augmented_view=0.5)
    (output / "run_details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    metrics = []
    pairs = []
    for seed, ids in selections.items():
        print(f"Fitting both heads for seed {seed}", flush=True)
        pos = np.searchsorted(unique_ids, ids)
        y = labels[ids]
        clean_head = fit_head(clean[pos], y)
        augmented_head = fit_head(np.concatenate([clean[pos], mild[pos]]),
                                  np.tile(y, 2), np.full(2 * len(y), 0.5))
        pair = {"seed": seed}
        for domain, features in views.items():
            for method, head in [("baseline", clean_head), ("augmented", augmented_head)]:
                scores = assess(head.predict_proba(features), labels[validation])
                metrics.append(dict(seed=seed, domain=domain, method=method, solver=head.solver, **scores))
                pair[f"{domain}_{method}_f1"] = scores["f1"]
                pair[f"{domain}_{method}_ece"] = scores["ece"]
            pair[f"{domain}_f1_delta_pp"] = 100 * (pair[f"{domain}_augmented_f1"] - pair[f"{domain}_baseline_f1"])
        pairs.append(pair)
        pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
        pd.DataFrame(pairs).to_csv(output / "paired_by_seed.csv", index=False)

    table = pd.DataFrame(pairs)
    save_chart(table, ROOT / "assets" / Path(__file__).stem / run)
    print(table[["seed", "clean_f1_delta_pp", "noise_f1_delta_pp"]].round(3).to_string(index=False))
    print("Mean noisy macro-F1 change (pp):", round(table.noise_f1_delta_pp.mean(), 3))
    print("Output:", output)


if __name__ == "__main__":
    main()
