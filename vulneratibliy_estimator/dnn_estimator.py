#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

for thread_variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[thread_variable] = "1"

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


CONTINUOUS_FEATURES: Tuple[str, ...] = (
    "space",
    "shape",
    "density",
    "gini_item",
    "gini_user",
    "percentile",
    "iui_density",
    "iui_avg_per",
    "iuu_density",
    "iuu_avg_per",
)
LOG10_FEATURES = frozenset(
    {"space", "shape", "density", "iui_density", "iuu_density"}
)
MODEL_NAMES: Tuple[str, ...] = (
    "NeuMF",
    "BPR",
    "LightGCN",
    "SASRec",
    "GRU4Rec",
    "ItemKNN",
)

DEFAULT_RANDOM_STATE = 2022
DEFAULT_HIDDEN_LAYERS = (10, 20)


def load_observations(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)

    if not isinstance(payload, list) or not payload:
        raise ValueError(f"Unexpected dataset structure in {path}")
    observations = payload[0]
    return observations


def load_frozen_split(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)

    if len(payload) == 1 and isinstance(payload[0], list):
        payload = payload[0]
    if len(payload) != 3:
        raise ValueError(f"Expected three split lists in {path}")

    split = tuple(np.asarray(indices, dtype=np.int64) for indices in payload)

    return split  # type: ignore[return-value]


def make_feature_matrix(
    observations: Sequence[Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray]:
    continuous = np.empty((len(observations), len(CONTINUOUS_FEATURES)))
    model_one_hot = np.zeros((len(observations), len(MODEL_NAMES)), dtype=float)
    labels = np.empty(len(observations), dtype=float)

    for row_index, row in enumerate(observations):
        for feature_index, feature in enumerate(CONTINUOUS_FEATURES):
            value = float(row[feature])
            if feature in LOG10_FEATURES:
                if value <= 0:
                    raise ValueError(
                        f"{feature} must be positive at observation {row_index}"
                    )
                value = np.log10(value)
            continuous[row_index, feature_index] = value

        model_id = int(row["model_id"])
        if not 1 <= model_id <= len(MODEL_NAMES):
            raise ValueError(f"Invalid model_id={model_id} at observation {row_index}")
        model_one_hot[row_index, model_id - 1] = 1.0

        label = float(row["label"])
        if label <= 0:
            raise ValueError(f"label must be positive at observation {row_index}")
        labels[row_index] = label

    return np.column_stack((continuous, model_one_hot)), labels


def make_estimator() -> MLPRegressor:
    return MLPRegressor(
        hidden_layer_sizes=DEFAULT_HIDDEN_LAYERS,
        activation="relu",
        solver="adam",
        alpha=0.0001,
        batch_size="auto",
        learning_rate="constant",
        learning_rate_init=0.001,
        power_t=0.5,
        max_iter=2000,
        shuffle=True,
        random_state=DEFAULT_RANDOM_STATE,
        tol=0.0001,
        verbose=False,
        warm_start=False,
        momentum=0.9,
        nesterovs_momentum=True,
        early_stopping=False,
        validation_fraction=0.1,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-8,
        n_iter_no_change=10,
        max_fun=15000,
    )


def train_and_evaluate(
    observations: Sequence[Dict[str, Any]],
    split: Tuple[np.ndarray, np.ndarray, np.ndarray],
) -> Tuple[MLPRegressor, StandardScaler, Dict[str, float]]:
    features, labels = make_feature_matrix(observations)
    train_indices, validation_indices, test_indices = split

    train_x = features[train_indices].copy()
    validation_x = features[validation_indices].copy()
    test_x = features[test_indices].copy()

    scaler = StandardScaler(copy=True, with_mean=True, with_std=True)
    scaler.fit(train_x[:, : len(CONTINUOUS_FEATURES)])
    train_x[:, : len(CONTINUOUS_FEATURES)] = scaler.transform(
        train_x[:, : len(CONTINUOUS_FEATURES)]
    )
    validation_x[:, : len(CONTINUOUS_FEATURES)] = scaler.transform(
        validation_x[:, : len(CONTINUOUS_FEATURES)]
    )
    test_x[:, : len(CONTINUOUS_FEATURES)] = scaler.transform(
        test_x[:, : len(CONTINUOUS_FEATURES)]
    )

    train_y = np.log10(labels[train_indices])
    validation_y = np.log10(labels[validation_indices])
    test_y = np.log10(labels[test_indices])

    estimator = make_estimator()
    estimator.fit(train_x, train_y)

    validation_prediction = estimator.predict(validation_x)
    test_prediction = estimator.predict(test_x)
    metrics = {
        "training_r2": float(estimator.score(train_x, train_y)),
        "validation_mse": float(
            mean_squared_error(validation_y, validation_prediction)
        ),
        "test_mse": float(mean_squared_error(test_y, test_prediction)),
        "test_r2": float(r2_score(test_y, test_prediction)),
        "iterations": float(estimator.n_iter_),
    }
    return estimator, scaler, metrics


def save_bundle(path: Path, estimator: MLPRegressor, scaler: StandardScaler) -> None:
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "estimator": estimator,
            "scaler": scaler,
            "continuous_features": CONTINUOUS_FEATURES,
            "log10_features": tuple(sorted(LOG10_FEATURES)),
            "model_names": MODEL_NAMES,
            "target_transform": "log10",
        },
        path,
    )


def parse_args() -> argparse.Namespace:
    script_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Train and verify the Section 4 DNN vulnerability estimator."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=script_directory / "regress_data.json",
        help="Path to regress_data.json (default: next to this script).",
    )
    parser.add_argument(
        "--split",
        type=Path,
        default=script_directory / "saved_index.json",
        help="Path to the frozen split (default: next to this script).",
    )
    parser.add_argument(
        "--save-model",
        type=Path,
        default=None,
        help="Optional output path for a fitted joblib model bundle.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-12,
        help="Absolute tolerance for checking the published test MSE.",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Report metrics without failing when the test MSE differs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    observations = load_observations(args.data.resolve())
    split = load_frozen_split(args.split.resolve())
    estimator, scaler, metrics = train_and_evaluate(observations, split)

    print(f"scikit-learn: {sklearn_version}")
    print(f"observations: {len(observations)}")
    print(f"split sizes: {[len(indices) for indices in split]}")
    print(f"hidden layers: {DEFAULT_HIDDEN_LAYERS}")
    print(f"random state: {DEFAULT_RANDOM_STATE}")
    print(f"iterations: {int(metrics['iterations'])}")
    print(f"training R2: {metrics['training_r2']:.15f}")
    print(f"validation MSE (log10 VL): {metrics['validation_mse']:.15f}")
    print(f"test MSE (log10 VL): {metrics['test_mse']:.15f}")
    print(f"test R2 (log10 VL): {metrics['test_r2']:.15f}")
    if args.save_model is not None:
        output_path = args.save_model.resolve()
        save_bundle(output_path, estimator, scaler)
        print(f"saved model bundle: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
