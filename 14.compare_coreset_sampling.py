"""Evaluate diversity sampling with the same training recipe as stage 13."""
import json
import runpy
from datetime import datetime
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REFERENCE = RESULTS / "corruption_transfer_20261203_004004_582598"
# The numbered script exposes the fitting and image functions without running main().
previous = runpy.run_path(str(ROOT / "13.evaluate_corruption_transfer.py"))
SEEDS = previous["SEEDS"]
CONDITIONS = previous["CONDITIONS"]


def select_coreset(features, initial, target):
    # With unit vectors, the farthest point has the smallest nearest-center similarity.
    chosen = list(initial)
    nearest = np.full(len(features), -np.inf, dtype=np.float32)
    with threadpool_limits(limits=1, user_api="blas"):
        for start in range(0, len(initial), 128):
            centers = features[initial[start:start + 128]]
            best = (features @ centers.T).max(axis=1)
            np.maximum(nearest, best, out=nearest)
        nearest[initial] = np.inf
        while len(chosen) < target:
            row = int(np.argmin(nearest))
            chosen.append(row)
            np.maximum(nearest, features @ features[row], out=nearest)
            nearest[row] = np.inf
            if len(chosen) % 1000 == 0:
                print(f"Core-set: {len(chosen):,}/{target:,}", flush=True)
    return np.asarray(chosen)


def read_reference():
    details = json.loads((REFERENCE / "run_details.json").read_text(encoding="utf-8"))
    if (details["source_run"] != previous["SOURCE"].name or details["conditions"] != CONDITIONS
            or details["train_sigma"] != previous["TRAIN_SIGMA"] or details["weight_per_augmented_view"] != 0.5):
        raise ValueError("The reference run uses different training or validation settings.")
    scores = pd.read_csv(REFERENCE / "metrics.csv")
    scores = scores[scores.training == "augmented"].copy()
    expected = {(seed, policy, kind, level) for seed in SEEDS for policy in ("Random", "Entropy")
                for kind, levels in CONDITIONS.items() for level in levels}
    keys = scores[["seed", "policy", "condition", "level"]]
    if len(scores) != len(expected) or set(keys.itertuples(index=False, name=None)) != expected:
        raise ValueError("Incomplete or duplicated stage 13 reference rows.")
    return scores


def summarize(scores, output, figures):
    pairs = scores.pivot(index=["seed", "condition", "level"], columns="policy", values="f1")
    differences = []
    for reference in ("Random", "Entropy"):
        column = f"coreset_minus_{reference.lower()}_pp"
        pairs[column] = 100 * (pairs["Core-set"] - pairs[reference])
        differences.append(column)
    pairs.to_csv(output / "paired_by_seed.csv")
    summary = pairs.groupby(["condition", "level"])[differences].agg(["mean", "std", "min", "max"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary.to_csv(output / "paired_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, kind in zip(axes, ["noise", "blur", "jpeg"]):
        levels = CONDITIONS[kind]
        for policy, part in scores.groupby("policy"):
            clean = part.loc[part.condition == "clean", "f1"].mean()
            curve = part[part.condition == kind].groupby("level").f1.mean()
            ax.plot(range(4), [clean, *curve.loc[levels]], marker="o", label=policy)
        ax.set_xticks(range(4), ["Clean", *map(str, levels)])
        ax.set(title=kind.upper(), ylim=(0, 1))
    axes[0].set_ylabel("Mean validation macro-F1")
    axes[-1].legend(frameon=False)
    fig.tight_layout()
    figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures / "coreset_comparison.png", dpi=160)
    plt.close(fig)
    primary = pairs.xs(("noise", 0.12), level=("condition", "level"))
    print(primary.round(4))
    print(f"Mean Core-set minus Random: {primary[differences[0]].mean():+.2f} pp")


def main():
    import torch
    from torchvision.datasets import CIFAR10
    from evaluation_metrics import assess
    from image_features import extract_features, load_encoder

    reference = read_reference()
    train = CIFAR10(root=str(ROOT / "data"), train=True, download=False)
    labels = np.asarray(train.targets)
    validation, saved = previous["load_ids"](labels)
    pool = np.load(RESULTS / "validation_split_v1" / "pool_ids.npy")
    if np.any(np.diff(pool) <= 0):
        raise ValueError("Expected sorted pool IDs from stage 09.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = load_encoder("resnet18", device)
    run = datetime.now().strftime("coreset_sampling_%Y%m%d_%H%M%S_%f")
    output = RESULTS / run
    output.mkdir(parents=True)
    print(f"Extracting clean features on {device}. Output: {output}", flush=True)
    clean = extract_features(model, preprocess, train, pool, device, previous["BATCH_SIZE"])
    norms = np.linalg.norm(clean, axis=1, keepdims=True)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise ValueError("Cannot normalize the pool features.")
    unit = np.ascontiguousarray(clean / norms, dtype=np.float32)
    selections = {}
    seconds = {}
    for seed in SEEDS:
        initial = np.load(previous["SOURCE"] / f"resnet18_{seed}_Shared_5_ids.npy")
        if initial.shape != (1600,) or any(not np.array_equal(initial, saved[seed, p][:1600])
                                           for p in ("Random", "Entropy")):
            raise ValueError(f"Different initial selections for seed {seed}.")
        print(f"Selecting images for seed {seed}", flush=True)
        start = perf_counter()
        rows = select_coreset(unit, np.searchsorted(pool, initial), 7600)
        seconds[seed] = perf_counter() - start
        selections[seed] = pool[rows]
        for budget, count in [(10, 3600), (20, 7600)]:
            np.save(output / f"resnet18_{seed}_Core-set_{budget}_ids.npy", pool[rows[:count]])
    del unit
    details = dict(reference_run=REFERENCE.name, selection_seconds=seconds, device=device,
                   selection="farthest-first on clean L2-normalized features, smallest ID breaks ties",
                   conditions=CONDITIONS, seeds=SEEDS, train_sigma=previous["TRAIN_SIGMA"])
    (output / "run_details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    ids = np.unique(np.concatenate(list(selections.values())))
    features = previous["view_features"]
    noisy = features(model, preprocess, train, ids, device, "noise", previous["TRAIN_SIGMA"])
    views = {}
    for kind, levels in CONDITIONS.items():
        for level in levels:
            print(f"Validation features: {kind} {level}", flush=True)
            views[kind, level] = features(model, preprocess, train, validation, device, kind, level)

    metrics = []
    for seed, selected in selections.items():
        print(f"Fitting augmented head for seed {seed}", flush=True)
        x = np.concatenate([clean[np.searchsorted(pool, selected)], noisy[np.searchsorted(ids, selected)]])
        y = np.tile(labels[selected], 2)
        head = previous["fit_head"](x, y, np.full(len(y), 0.5))
        for (kind, level), view in views.items():
            scores = assess(head.predict_proba(view), labels[validation])
            metrics.append(dict(seed=seed, policy="Core-set", training="augmented", condition=kind,
                                level=level, solver=head.solver, iterations=int(head.n_iter_.max()), **scores))
        combined = pd.concat([reference, pd.DataFrame(metrics)], ignore_index=True)
        combined.to_csv(output / "metrics.csv", index=False)
    summarize(combined, output, ROOT / "assets" / Path(__file__).stem / run)


if __name__ == "__main__":
    main()
