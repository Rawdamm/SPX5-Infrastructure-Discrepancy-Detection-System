#!/usr/bin/env python3
"""
SPX5 Severity Classifier — Training Pipeline

The model learns:  real operational features  →  human-approved severity label
NOT:               discrepancy_type           →  predefined rule

Feature contract (must match inference in spx5_pipeline.py):
    Categorical : field_name, zone, operational_impact
    Numeric     : planned_value, actual_value, delta, delta_percentage,
                  previous_occurrences, repair_time, repair_cost
    Target      : human_severity_label  (CRITICAL | HIGH | MEDIUM | LOW)
"""
import argparse
import json
import logging
import os
import pickle
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_DIR   = os.environ.get("DATA_DIR",   "/opt/data")
MODELS_DIR = os.environ.get("MODELS_DIR", "/opt/models")
os.makedirs(MODELS_DIR, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

# Changing these lists is a breaking change — bump MODEL_VERSION and retrain.
CATEGORICAL_FEATURES = ["field_name", "zone", "operational_impact"]
NUMERIC_FEATURES     = [
    "planned_value", "actual_value", "delta", "delta_percentage",
    "previous_occurrences", "repair_time", "repair_cost",
]
ALL_FEATURES     = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET           = "human_severity_label"
SEVERITY_CLASSES = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
MODEL_VERSION    = "2.0.0"

_ZONES = [
    "RECEIVE", "INDUCT", "SORT", "STAGE",
    "DISPATCH", "PROBLEM_SOLVE", "RETURNS",
]
_FIELD_NAMES = [
    "rack_count", "workstation_count", "power_drops_120v", "power_drops_240v",
    "circuit_capacity_kw", "hvac_units", "network_ports", "floor_area_sqft",
    "ceiling_height_ft", "emergency_exits", "fire_suppression_heads",
]
_OPERATIONAL_IMPACTS = [
    "SAFETY_RISK", "OPERATIONAL_HALT", "DEGRADED_OPS",
    "MINOR_DISRUPTION", "NO_IMPACT",
]


def _load_real_training_data() -> pd.DataFrame | None:
    path = os.path.join(DATA_DIR, "historical_training_data.csv")
    if not os.path.exists(path):
        log.info(
            "No historical training data at %s — using synthetic fallback. "
            "Add operator-reviewed records to improve production accuracy.",
            path,
        )
        return None

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        log.warning("Could not parse %s: %s — falling back to synthetic data", path, exc)
        return None

    missing = (set(ALL_FEATURES) | {TARGET}) - set(df.columns)
    if missing:
        log.warning(
            "historical_training_data.csv missing columns: %s — skipping real data",
            sorted(missing),
        )
        return None

    before = len(df)
    df = df.dropna(subset=[TARGET])
    df = df[df[TARGET].isin(SEVERITY_CLASSES)]
    dropped = before - len(df)
    if dropped:
        log.warning("Dropped %d/%d rows: null or unrecognised label", dropped, before)

    if df.empty:
        log.warning(
            "historical_training_data.csv has no usable rows — "
            "check that labels are one of %s", SEVERITY_CLASSES,
        )
        return None

    log.info("Loaded %d real training samples", len(df))
    log.info("Real data label distribution:\n%s", df[TARGET].value_counts().to_string())
    return df[ALL_FEATURES + [TARGET]]


def _generate_test_data(n: int = 6000) -> pd.DataFrame:
    """
    Synthetic fallback. Severity is scored from operational signals only —
    discrepancy_type is not a parameter. 5% label noise prevents over-fitting.
    """
    rng = np.random.default_rng(42)
    records = []

    for _ in range(n):
        field_name         = str(rng.choice(_FIELD_NAMES))
        zone               = str(rng.choice(_ZONES))
        operational_impact = str(rng.choice(_OPERATIONAL_IMPACTS))
        planned_value      = float(rng.uniform(2, 100))
        repair_cost        = float(abs(rng.normal(3000, 4000)))
        repair_time        = float(abs(rng.normal(5, 8)))
        previous_occurrences = int(rng.poisson(1.5))
        direction          = float(rng.choice([-1.0, 1.0]))
        delta_percentage   = direction * float(abs(rng.exponential(12)))
        delta              = round(planned_value * delta_percentage / 100, 2)
        actual_value       = round(planned_value + delta, 2)

        label = _derive_synthetic_label(
            repair_cost, repair_time, operational_impact,
            abs(delta_percentage), previous_occurrences,
        )
        if rng.random() < 0.05:
            label = str(rng.choice(SEVERITY_CLASSES))

        records.append({
            "field_name":           field_name,
            "zone":                 zone,
            "planned_value":        round(planned_value, 2),
            "actual_value":         round(actual_value, 2),
            "delta":                round(delta, 2),
            "delta_percentage":     round(delta_percentage, 2),
            "previous_occurrences": previous_occurrences,
            "repair_time":          round(repair_time, 1),
            "repair_cost":          round(repair_cost, 2),
            "operational_impact":   operational_impact,
            TARGET:                 label,
        })

    df = pd.DataFrame(records)
    log.info("Generated %d synthetic samples", len(df))
    log.info("Synthetic label distribution:\n%s", df[TARGET].value_counts().to_string())
    return df


def _derive_synthetic_label(
    repair_cost: float,
    repair_time: float,
    operational_impact: str,
    abs_delta_pct: float,
    previous_occurrences: int,
) -> str:
    """
    Score-based label derivation. discrepancy_type is intentionally absent —
    the same physical field gets different severity depending on actual cost,
    repair time, operational risk, and recurrence.
    """
    if operational_impact == "SAFETY_RISK":
        return "CRITICAL"

    score = {"OPERATIONAL_HALT": 3, "DEGRADED_OPS": 2, "MINOR_DISRUPTION": 1}.get(
        operational_impact, 0
    )

    if repair_cost > 10_000:   score += 3
    elif repair_cost > 4_000:  score += 2
    elif repair_cost > 800:    score += 1

    if repair_time > 24:   score += 2
    elif repair_time > 8:  score += 1

    if abs_delta_pct > 40:   score += 2
    elif abs_delta_pct > 20: score += 1

    if previous_occurrences >= 5:   score += 2
    elif previous_occurrences >= 3: score += 1

    if score >= 7: return "CRITICAL"
    if score >= 4: return "HIGH"
    if score >= 2: return "MEDIUM"
    return "LOW"


def _build_training_dataset() -> tuple[pd.DataFrame, int]:
    """
    Real data is the primary source. Synthetic data augments up to 3× real count.
    Returns (DataFrame, real_sample_count).
    """
    real  = _load_real_training_data()
    synth = _generate_test_data(6000)

    if real is not None and not real.empty:
        max_synth    = min(len(synth), len(real) * 3)
        synth_subset = synth.sample(n=max_synth, random_state=42)
        combined     = pd.concat([real, synth_subset], ignore_index=True)
        log.info(
            "Training set: %d real + %d synthetic = %d total",
            len(real), len(synth_subset), len(combined),
        )
        return combined, len(real)

    log.warning(
        "Training on SYNTHETIC DATA ONLY. "
        "Add operator-approved records to %s/historical_training_data.csv "
        "for production accuracy.",
        DATA_DIR,
    )
    return synth, 0


def _build_model(model_type: str = "random_forest") -> Pipeline:
    """
    To add a new algorithm: add an elif branch here, install the library
    in ml/requirements.txt, and pass --model <name> at training time.
    All training and inference code is model-agnostic.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(
                    categories=[_FIELD_NAMES, _ZONES, _OPERATIONAL_IMPACTS],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )

    if model_type == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    # elif model_type == "xgboost":
    #     from xgboost import XGBClassifier
    #     classifier = XGBClassifier(
    #         n_estimators=300, max_depth=8, learning_rate=0.05,
    #         eval_metric="mlogloss", n_jobs=-1,
    #     )
    # elif model_type == "lightgbm":
    #     from lightgbm import LGBMClassifier
    #     classifier = LGBMClassifier(n_estimators=300, num_leaves=63, n_jobs=-1)
    else:
        raise ValueError(
            f"Unknown model_type: {model_type!r}. "
            "Supported: 'random_forest'. See commented examples for XGBoost/LightGBM."
        )

    return Pipeline(steps=[("prep", preprocessor), ("clf", classifier)])


def _save_metadata(
    model_type: str,
    sample_count: int,
    real_count: int,
    cv_mean: float,
    cv_std: float,
    test_f1: float,
) -> None:
    metadata = {
        "model_version":          MODEL_VERSION,
        "model_type":             model_type,
        "training_date":          datetime.now(timezone.utc).isoformat(),
        "sample_count":           sample_count,
        "real_sample_count":      real_count,
        "synthetic_sample_count": sample_count - real_count,
        "features_used":          ALL_FEATURES,
        "categorical_features":   CATEGORICAL_FEATURES,
        "numeric_features":       NUMERIC_FEATURES,
        "target_column":          TARGET,
        "class_labels":           SEVERITY_CLASSES,
        "metrics": {
            "cv_f1_weighted_mean": round(cv_mean, 4),
            "cv_f1_weighted_std":  round(cv_std,  4),
            "test_f1_weighted":    round(test_f1,  4),
        },
    }
    path = os.path.join(MODELS_DIR, "model_metadata.json")
    with open(path, "w") as fh:
        json.dump(metadata, fh, indent=2)
    log.info("Metadata saved → %s", path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the SPX5 severity classifier")
    parser.add_argument(
        "--model", default="random_forest",
        help="Classifier type (default: random_forest)",
    )
    args = parser.parse_args()

    log.info("=== SPX5 Severity Classifier Training  model=%s ===", args.model)

    df, real_count = _build_training_dataset()
    log.info(
        "Final training set: %d rows  (%d real, %d synthetic)",
        len(df), real_count, len(df) - real_count,
    )
    log.info("Label distribution:\n%s", df[TARGET].value_counts().to_string())

    X = df[ALL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    pipeline = _build_model(args.model)

    log.info("Fitting %s on %d training samples …", args.model, len(X_train))
    pipeline.fit(X_train, y_train)

    y_pred  = pipeline.predict(X_test)
    test_f1 = f1_score(y_test, y_pred, average="weighted")
    log.info("Test set report:\n%s", classification_report(y_test, y_pred))

    log.info("Running 5-fold cross-validation …")
    cv = cross_val_score(pipeline, X, y, cv=5, scoring="f1_weighted", n_jobs=-1)
    log.info("CV F1 weighted: %.3f ± %.3f", cv.mean(), cv.std())

    model_path = os.path.join(MODELS_DIR, "severity_classifier.pkl")
    with open(model_path, "wb") as fh:
        pickle.dump(pipeline, fh)
    log.info("Model saved → %s", model_path)

    labels_path = os.path.join(MODELS_DIR, "class_labels.txt")
    with open(labels_path, "w") as fh:
        fh.write("\n".join(pipeline.classes_))

    _save_metadata(
        model_type=args.model,
        sample_count=len(df),
        real_count=real_count,
        cv_mean=float(cv.mean()),
        cv_std=float(cv.std()),
        test_f1=float(test_f1),
    )

    log.info("=== Training complete ===")


if __name__ == "__main__":
    main()
