"""Evaluate fixed ResNet18 classifiers under noise, blur and JPEG compression."""
from datetime import datetime
from io import BytesIO
import hashlib
import json
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SOURCE = RESULTS / "validation_baselines_20261120_024839_285519"
SEEDS = [11, 22, 33, 44, 55]
TRAIN_SIGMA = 0.06
BATCH_SIZE = 32
CONDITIONS = {
    "clean": [0],
    "noise": [0.06, 0.12, 0.18],
    "blur": [0.5, 1.0, 1.5],
    "jpeg": [75, 40, 15],
}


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


def change_image(array, index, kind, level):
    image = Image.fromarray(array)
    if kind == "clean":
        return image
    if kind == "noise":
        rng = np.random.default_rng(900 + int(index))
        noisy = array.astype(np.float32) / 255 + rng.normal(0, level, array.shape)
        return Image.fromarray((255 * noisy.clip(0, 1)).round().astype(np.uint8))
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=level))
    if kind == "jpeg":
        with BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=level, subsampling=2)
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                return decoded.convert("RGB")
    raise ValueError(f"Unknown condition: {kind}")


def view_features(model, preprocess, train, ids, device, kind, level):
    import torch

    batches = []
    with torch.inference_mode():
        for start in range(0, len(ids), BATCH_SIZE):
            images = []
            for index in ids[start:start + BATCH_SIZE]:
                image = change_image(train.data[index], index, kind, level)
                images.append(preprocess(image))
            batches.append(model(torch.stack(images).to(device)).cpu().numpy())
            if len(ids) > 400 and start % (100 * BATCH_SIZE) == 0:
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


def save_comparisons(data, output, figures):
    index = ["seed", "condition", "level"]
    comparisons = []
    for policy, part in data.groupby("policy"):
        scores = part.pivot(index=index, columns="training", values="f1")
        delta = 100 * (scores["augmented"] - scores["baseline"])
        comparisons.append(delta.rename("delta_pp").reset_index().assign(comparison=f"augmentation_gain_{policy}"))
    augmented = data[data.training == "augmented"]
    scores = augmented.pivot(index=index, columns="policy", values="f1")
    delta = 100 * (scores["Entropy"] - scores["Random"])
    comparisons.append(delta.rename("delta_pp").reset_index().assign(comparison="entropy_minus_random_augmented"))
    paired = pd.concat(comparisons, ignore_index=True)
    paired.to_csv(output / "paired_by_seed.csv", index=False)
    summary = paired.groupby(["comparison", "condition", "level"]).delta_pp.agg(["mean", "std", "min", "max"])
    summary.to_csv(output / "paired_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, kind in zip(axes, ["noise", "blur", "jpeg"]):
        levels = CONDITIONS[kind]
        for (policy, training), group in data.groupby(["policy", "training"]):
            clean_score = group.loc[group.condition == "clean", "f1"].mean()
            means = group[group.condition == kind].groupby("level").f1.mean()
            ax.plot(range(4), [clean_score, *means.loc[levels]], marker="o",
                    color="#087E83" if policy == "Random" else "#CF603B",
                    linestyle="-" if training == "augmented" else "--", label=f"{policy} / {training}")
        ax.set_xticks(range(4), ["Clean", *map(str, levels)])
        ax.set(title=kind.upper(), ylim=(0, 1))
    axes[0].set_ylabel("Mean validation macro-F1")
    axes[0].set_xlabel("Noise standard deviation")
    axes[1].set_xlabel("Blur radius (pixels)")
    axes[2].set_xlabel("JPEG quality")
    axes[2].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures / "corruption_curves.png", dpi=160)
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
    mild = view_features(model, preprocess, train, unique_ids, device, "noise", TRAIN_SIGMA)
    views = {}
    for kind, levels in CONDITIONS.items():
        for level in levels:
            print(f"Validation features: {kind} {level}", flush=True)
            views[kind, level] = view_features(model, preprocess, train, validation, device, kind, level)

    run = datetime.now().strftime("corruption_transfer_%Y%m%d_%H%M%S_%f")
    output = RESULTS / run
    output.mkdir(parents=True)
    details = dict(source_run=SOURCE.name, seeds=SEEDS, train_sigma=TRAIN_SIGMA,
                   conditions=CONDITIONS, device=device, weight_per_augmented_view=0.5)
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
            for (kind, level), features in views.items():
                scores = assess(head.predict_proba(features), labels[validation])
                metrics.append(dict(seed=seed, policy=policy, training=training, condition=kind, level=level,
                                    solver=head.solver, iterations=int(head.n_iter_.max()), **scores))
        pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)

    figures = ROOT / "assets" / Path(__file__).stem / run
    save_comparisons(pd.DataFrame(metrics), output, figures)
    print("Results:", output)
    print("Figures:", figures)


if __name__ == "__main__":
    main()

