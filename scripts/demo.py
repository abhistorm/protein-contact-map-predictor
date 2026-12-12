#!/usr/bin/env python3
"""End-to-end demo: generate, train, evaluate, plot, write results.

Pipeline (all data synthetic -- see contact_map/generator.py):

1. Generate 600 synthetic proteins with a fixed seed.
2. Split BY PROTEIN into train / validation / test (400 / 100 / 100),
   so no protein -- and none of its pairs -- appears in two splits.
3. Build residue-pair features (sequence, window, separation and
   synthetic-MSA co-evolution features).
4. Train the from-scratch MLP with balanced pair sampling, early
   stopping on validation precision@L/5.
5. Evaluate the MLP and three single-signal baselines on ALL test
   pairs (ROC-AUC, PR-AUC, precision@L/5, L/2, L), plus long-range
   (separation >= 24) metrics.
6. Write docs/results.json and exactly three figures to docs/images/.

Run from the repository root:  python3 scripts/demo.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contact_map.baseline import (  # noqa: E402
    SeparationLogisticRegression,
    hydrophobicity_product_scores,
    mutual_information_scores,
)
from contact_map.features import (  # noqa: E402
    FEATURE_NAMES,
    Standardizer,
    build_pair_features,
)
from contact_map.generator import GeneratorConfig, generate_dataset  # noqa: E402
from contact_map.metrics import evaluate_dataset, precision_at_k  # noqa: E402
from contact_map.model import MLPClassifier  # noqa: E402
from contact_map.plotting import (  # noqa: E402
    plot_contact_maps,
    plot_precision_at_k,
    plot_precision_recall,
)

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261212
N_PROTEINS = 600
N_TRAIN, N_VAL = 400, 100


def prepare(proteins):
    """Pair features/labels per protein plus stacked arrays."""
    per_protein = [build_pair_features(p) for p in proteins]
    X = np.vstack([item[0] for item in per_protein])
    y = np.concatenate([item[1] for item in per_protein])
    return per_protein, X, y


def main() -> None:
    started = time.time()
    config = GeneratorConfig()
    print(f"Generating {N_PROTEINS} synthetic proteins (seed {SEED}) ...")
    proteins = generate_dataset(N_PROTEINS, seed=SEED, config=config)

    # Split by protein: shuffle protein indices, never split a protein.
    rng = np.random.default_rng(SEED)
    order = rng.permutation(N_PROTEINS)
    train_proteins = [proteins[k] for k in order[:N_TRAIN]]
    val_proteins = [proteins[k] for k in order[N_TRAIN:N_TRAIN + N_VAL]]
    test_proteins = [proteins[k] for k in order[N_TRAIN + N_VAL:]]
    print(f"Split by protein: train {len(train_proteins)}, "
          f"val {len(val_proteins)}, test {len(test_proteins)}")

    print("Building pair features ...")
    train_pp, X_train_raw, y_train = prepare(train_proteins)
    val_pp, _, _ = prepare(val_proteins)
    test_pp, _, _ = prepare(test_proteins)

    standardizer = Standardizer().fit(X_train_raw)
    X_train = standardizer.transform(X_train_raw)
    val_X = [standardizer.transform(item[0]) for item in val_pp]
    test_X = [standardizer.transform(item[0]) for item in test_pp]

    val_X_stacked = np.vstack(val_X)
    val_boundaries = np.cumsum([0] + [len(item[1]) for item in val_pp])

    def validation_precision_at_l5(model: MLPClassifier) -> float:
        stacked_scores = model.predict_scores(val_X_stacked)
        scores = [precision_at_k(
                      stacked_scores[val_boundaries[k]:val_boundaries[k + 1]],
                      item[1], max(1, protein.length // 5))
                  for k, (item, protein) in enumerate(zip(val_pp,
                                                          val_proteins))]
        return float(np.mean(scores))

    print(f"Training MLP ({len(FEATURE_NAMES)} features -> 128 -> 64 -> 1) "
          f"on {len(y_train):,} train pairs "
          f"({int(y_train.sum()):,} contacts, {y_train.mean():.2%}) ...")
    model = MLPClassifier(input_dim=len(FEATURE_NAMES),
                          hidden_dims=(128, 64), seed=SEED,
                          learning_rate=1e-3, weight_decay=1e-4)
    model.fit(X_train, y_train, epochs=40, batch_size=512, seed=SEED,
              validation_metric=validation_precision_at_l5, patience=7)
    for record in model.history:
        print(f"  epoch {int(record['epoch']):2d}  "
              f"loss {record['train_loss']:.4f}  "
              f"val P@L/5 {record['validation_metric']:.4f}")
    best_epoch = int(max(model.history,
                         key=lambda r: r["validation_metric"])["epoch"])

    print("Training separation-only logistic regression baseline ...")
    separation_baseline = SeparationLogisticRegression().fit(
        X_train_raw, y_train)

    # ---- Evaluate every method on all test pairs -------------------------
    def collect(score_fn):
        return [(score_fn(protein, X, item), item[1], protein.length)
                for protein, X, item in zip(test_proteins, test_X, test_pp)]

    methods = {
        "MLP (all features)": collect(
            lambda protein, X, item: model.predict_scores(X)),
        "Hydrophobicity product": collect(
            lambda protein, X, item: hydrophobicity_product_scores(protein)),
        "Mutual information (APC)": collect(
            lambda protein, X, item: mutual_information_scores(protein)),
        "Logistic regression (separation only)": collect(
            lambda protein, X, item: separation_baseline.predict_scores(
                item[0])),
    }
    results = {name: evaluate_dataset(rows) for name, rows in methods.items()}

    # Long-range contacts only (separation >= 24): the hard, valuable
    # subset in real contact prediction.
    def long_range_rows(rows):
        # Proteins with no long-range contacts cannot contribute
        # ranking metrics and are excluded (counted in n_proteins).
        filtered = []
        for (scores, labels, length), item in zip(rows, test_pp):
            mask = (item[3] - item[2]) >= 24
            if labels[mask].sum() > 0:
                filtered.append((scores[mask], labels[mask], length))
        return filtered

    long_range = {
        name: evaluate_dataset(long_range_rows(rows))
        for name, rows in methods.items()
    }

    # ---- Figures ----------------------------------------------------------
    images_dir = ROOT / "docs" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    # Representative test protein: length closest to the test median.
    median_length = float(np.median([p.length for p in test_proteins]))
    example_idx = int(np.argmin([abs(p.length - median_length)
                                 for p in test_proteins]))
    example = test_proteins[example_idx]
    example_scores = methods["MLP (all features)"][example_idx][0]
    plot_contact_maps(example, example_scores,
                      test_pp[example_idx][2], test_pp[example_idx][3],
                      images_dir / "contact_maps.png")

    pooled = {
        name: (np.concatenate([row[0] for row in rows]),
               np.concatenate([row[1] for row in rows]))
        for name, rows in methods.items()
    }
    test_contact_rate = results["MLP (all features)"]["contact_rate"]
    plot_precision_recall(pooled, test_contact_rate,
                          images_dir / "precision_recall.png")
    plot_precision_at_k(results, images_dir / "precision_at_k.png")

    # ---- Results file -----------------------------------------------------
    def split_stats(split_proteins, per_protein):
        labels = np.concatenate([item[1] for item in per_protein])
        return {
            "n_proteins": len(split_proteins),
            "n_pairs": int(len(labels)),
            "n_contacts": int(labels.sum()),
            "contact_rate": float(labels.mean()),
            "mean_length": float(np.mean([p.length
                                          for p in split_proteins])),
        }

    payload = {
        "synthetic_data": True,
        "note": ("All proteins are synthetic, generated in code from a "
                 "latent 3D structure model. No real PDB data; metrics "
                 "describe this toy benchmark only."),
        "seed": SEED,
        "generator_config": vars(config),
        "dataset": {
            "n_proteins": N_PROTEINS,
            "train": split_stats(train_proteins, train_pp),
            "validation": split_stats(val_proteins, val_pp),
            "test": split_stats(test_proteins, test_pp),
        },
        "model": {
            "architecture": f"{len(FEATURE_NAMES)} -> 128 -> 64 -> 1 MLP, "
                            "ReLU, Adam, balanced pair sampling",
            "n_features": len(FEATURE_NAMES),
            "feature_names": FEATURE_NAMES,
            "epochs_run": len(model.history),
            "best_epoch_by_validation_precision_at_l5": best_epoch,
            "validation_precision_at_l5": float(max(
                r["validation_metric"] for r in model.history)),
        },
        "test_metrics": results,
        "test_metrics_long_range_separation_ge_24": long_range,
        "example_protein": {
            "selection": "test protein with length closest to test median",
            "length": example.length,
            "n_contacts": example.n_contacts,
            "sequence": example.sequence,
        },
        "runtime_seconds": round(time.time() - started, 1),
    }
    results_path = ROOT / "docs" / "results.json"
    results_path.write_text(json.dumps(payload, indent=2) + "\n")

    # ---- Console summary --------------------------------------------------
    print("\nTest metrics (mean over test proteins; pooled AUCs in JSON):")
    header = (f"{'method':42s} {'ROC-AUC':>8s} {'PR-AUC':>8s} "
              f"{'P@L/5':>7s} {'P@L/2':>7s} {'P@L':>7s}")
    print(header)
    for name, metrics in results.items():
        print(f"{name:42s} {metrics['roc_auc']:8.4f} "
              f"{metrics['pr_auc']:8.4f} "
              f"{metrics['precision_at_l5']:7.4f} "
              f"{metrics['precision_at_l2']:7.4f} "
              f"{metrics['precision_at_l']:7.4f}")
    print(f"\nWrote {results_path} and 3 figures in {images_dir} "
          f"({payload['runtime_seconds']}s total)")


if __name__ == "__main__":
    main()
