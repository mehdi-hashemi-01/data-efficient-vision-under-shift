"""Compare Random and Entropy selection with and without training noise."""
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
        for policy in ("Random", "Entropy"):
            path = SOURCE / f"resnet18_{seed}_{policy}_20_ids.npy"
            ids = np.load(path, allow_pickle=False)
            if (ids.shape != (7600,) or not np.issubdtype(ids.dtype, np.integer)
                    or len(np.unique(ids)) != 7600 or not np.isin(ids, pool).all()):
                raise ValueError(f"Invalid training IDs in {path.name}.")
            selections[seed, policy] = ids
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


def compare_policies(metrics):
    pairs = metrics.pivot(index=["seed", "domain", "training"], columns="policy", values="f1")
    pairs["entropy_minus_random_pp"] = 100 * (pairs["Entropy"] - pairs["Random"])
    return pairs.reset_index()


def save_chart(pairs, folder):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, domain in zip(axes, ("clean", "noise")):
        subset = pairs[pairs.domain == domain]
        table = subset.pivot(index="seed", columns="training", values="entropy_minus_random_pp")
        table[["baseline", "augmented"]].plot.bar(ax=ax, rot=0, color=["#838F98", "#087E83"])
        ax.axhline(0, color="gray", linewidth=1)
        ax.set(title=f"{domain.title()} validation", xlabel="Acquisition seed")
        ax.legend(title="Training", frameon=False)
    axes[0].set_ylabel("Entropy minus Random macro-F1 (pp)")
    fig.tight_layout()
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "paired_sampling_effect.png", dpi=160)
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

    run = datetime.now().strftime("sampling_with_augmentation_%Y%m%d_%H%M%S_%f")
    output = RESULTS / run
    output.mkdir(parents=True)
    details = dict(source_run=SOURCE.name, seeds=SEEDS, train_sigma=TRAIN_SIGMA,
                   validation_sigma=0.12, device=device, weight_per_augmented_view=0.5)
    (output / "run_details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    metrics = []
    for (seed, policy), ids in selections.items():
        print(f"Seed {seed} | {policy} | fitting both heads", flush=True)
        pos = np.searchsorted(unique_ids, ids)
        y = labels[ids]
        clean_head = fit_head(clean[pos], y)
        augmented_head = fit_head(np.concatenate([clean[pos], mild[pos]]),
                                  np.tile(y, 2), np.full(2 * len(y), 0.5))
        for training, head in [("baseline", clean_head), ("augmented", augmented_head)]:
            for domain, features in views.items():
                scores = assess(head.predict_proba(features), labels[validation])
                metrics.append(dict(seed=seed, policy=policy, training=training, domain=domain,
                                    solver=head.solver, iterations=int(head.n_iter_.max()), **scores))
        pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)

    pairs = compare_policies(pd.DataFrame(metrics))
    pairs.to_csv(output / "paired_by_seed.csv", index=False)
    summary = pairs.groupby(["domain", "training"]).entropy_minus_random_pp.agg(
        ["count", "mean", "std", "min", "max"]
    )
    summary.to_csv(output / "paired_summary.csv")
    save_chart(pairs, ROOT / "assets" / Path(__file__).stem / run)
    print(summary.round(3))
    print("Primary comparison: Entropy minus Random with augmented training on noisy validation")
    print(f"Mean macro-F1 difference: {summary.loc[('noise', 'augmented'), 'mean']:+.3f} pp")
    print("Output:", output)


if __name__ == "__main__":
    main()

