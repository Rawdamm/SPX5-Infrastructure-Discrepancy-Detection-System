import pandas as pd
import pytest

from train_classifier import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SEVERITY_CLASSES,
    TARGET,
    _build_model,
    _derive_synthetic_label,
    _generate_test_data,
    _load_real_training_data,
)


def _minimal_training_df() -> pd.DataFrame:
    base = {
        "field_name": "rack_count", "zone": "SORT",
        "planned_value": 10.0, "actual_value": 8.0,
        "delta": -2.0, "delta_percentage": -20.0,
        "previous_occurrences": 1, "repair_time": 5.0,
        "repair_cost": 1000.0,
    }
    rows = []
    for label, impact in [
        ("CRITICAL", "SAFETY_RISK"),
        ("HIGH",     "OPERATIONAL_HALT"),
        ("MEDIUM",   "DEGRADED_OPS"),
        ("LOW",      "NO_IMPACT"),
    ]:
        for _ in range(12):
            rows.append({**base, "operational_impact": impact, TARGET: label})
    return pd.DataFrame(rows)


class TestDeriveSyntheticLabel:
    def test_safety_risk_always_critical(self):
        assert _derive_synthetic_label(0, 0, "SAFETY_RISK", 0, 0) == "CRITICAL"

    def test_safety_risk_overrides_low_signals(self):
        assert _derive_synthetic_label(50, 0.5, "SAFETY_RISK", 1, 0) == "CRITICAL"

    def test_high_score_is_critical(self):
        # OPERATIONAL_HALT(3) + repair_cost>10k(3) + repair_time>24(2) = 8 >= 7
        assert _derive_synthetic_label(15_000, 30, "OPERATIONAL_HALT", 0, 0) == "CRITICAL"

    def test_mid_score_is_high(self):
        # DEGRADED_OPS(2) + repair_cost>4k(2) = 4 >= 4
        assert _derive_synthetic_label(5_000, 0, "DEGRADED_OPS", 0, 0) == "HIGH"

    def test_low_score_is_medium(self):
        # MINOR_DISRUPTION(1) + repair_cost>800(1) = 2 >= 2
        assert _derive_synthetic_label(900, 0, "MINOR_DISRUPTION", 0, 0) == "MEDIUM"

    def test_no_signals_is_low(self):
        # repair_cost=100 (<800), repair_time=1 (<8), delta_pct=5 (<20), occurrences=0
        assert _derive_synthetic_label(100, 1, "NO_IMPACT", 5, 0) == "LOW"

    def test_high_recurrence_bumps_score(self):
        # NO_IMPACT(0) + occurrences>=5(2) = 2 → MEDIUM
        assert _derive_synthetic_label(100, 1, "NO_IMPACT", 5, 5) == "MEDIUM"

    def test_large_delta_pct_contributes(self):
        # DEGRADED_OPS(2) + delta_pct>40(2) = 4 → HIGH
        assert _derive_synthetic_label(0, 0, "DEGRADED_OPS", 45, 0) == "HIGH"

    def test_all_outputs_are_valid_severity_classes(self):
        cases = [
            (0,      0,   "SAFETY_RISK",      0,  0),
            (15_000, 30,  "OPERATIONAL_HALT", 50, 6),
            (5_000,  0,   "DEGRADED_OPS",     0,  0),
            (900,    0,   "MINOR_DISRUPTION",  0,  0),
            (100,    1,   "NO_IMPACT",         5,  0),
        ]
        for args in cases:
            assert _derive_synthetic_label(*args) in SEVERITY_CLASSES


class TestGenerateTestData:
    def test_returns_dataframe(self):
        assert isinstance(_generate_test_data(n=50), pd.DataFrame)

    def test_correct_row_count(self):
        assert len(_generate_test_data(n=80)) == 80

    def test_all_feature_and_target_columns_present(self):
        df = _generate_test_data(n=50)
        for col in ALL_FEATURES + [TARGET]:
            assert col in df.columns, f"Missing column: {col}"

    def test_all_labels_are_valid(self):
        df = _generate_test_data(n=200)
        assert set(df[TARGET].unique()).issubset(set(SEVERITY_CLASSES))

    def test_discrepancy_type_is_not_a_column(self):
        # discrepancy_type is intentionally excluded from training features
        df = _generate_test_data(n=50)
        assert "discrepancy_type" not in df.columns

    def test_no_nulls_in_feature_columns(self):
        df = _generate_test_data(n=200)
        assert df[ALL_FEATURES].isnull().sum().sum() == 0


class TestLoadRealTrainingData:
    def test_returns_none_when_file_missing(self, tmp_path, monkeypatch):
        monkeypatch.setattr("train_classifier.DATA_DIR", str(tmp_path))
        assert _load_real_training_data() is None

    def test_loads_valid_csv(self, tmp_path, monkeypatch):
        monkeypatch.setattr("train_classifier.DATA_DIR", str(tmp_path))
        row = {
            "field_name": "rack_count", "zone": "SORT",
            "planned_value": 10, "actual_value": 8, "delta": -2,
            "delta_percentage": -20, "previous_occurrences": 1,
            "repair_time": 5, "repair_cost": 1000,
            "operational_impact": "DEGRADED_OPS",
            "human_severity_label": "HIGH",
        }
        pd.DataFrame([row]).to_csv(tmp_path / "historical_training_data.csv", index=False)
        result = _load_real_training_data()
        assert result is not None
        assert len(result) == 1
        assert result.iloc[0][TARGET] == "HIGH"

    def test_returns_none_when_required_columns_missing(self, tmp_path, monkeypatch):
        monkeypatch.setattr("train_classifier.DATA_DIR", str(tmp_path))
        pd.DataFrame([{"field_name": "x", "zone": "SORT"}]).to_csv(
            tmp_path / "historical_training_data.csv", index=False
        )
        assert _load_real_training_data() is None

    def test_drops_rows_with_unrecognised_labels(self, tmp_path, monkeypatch):
        monkeypatch.setattr("train_classifier.DATA_DIR", str(tmp_path))
        base = {
            "field_name": "rack_count", "zone": "SORT", "planned_value": 10,
            "actual_value": 8, "delta": -2, "delta_percentage": -20,
            "previous_occurrences": 1, "repair_time": 5, "repair_cost": 1000,
            "operational_impact": "DEGRADED_OPS",
        }
        rows = [
            {**base, "human_severity_label": "HIGH"},
            {**base, "human_severity_label": "UNKNOWN_LABEL"},
        ]
        pd.DataFrame(rows).to_csv(tmp_path / "historical_training_data.csv", index=False)
        result = _load_real_training_data()
        assert result is not None
        assert len(result) == 1
        assert result.iloc[0][TARGET] == "HIGH"


class TestBuildModel:
    def test_returns_sklearn_pipeline(self):
        from sklearn.pipeline import Pipeline
        assert isinstance(_build_model("random_forest"), Pipeline)

    def test_invalid_model_type_raises(self):
        with pytest.raises(ValueError, match="Unknown model_type"):
            _build_model("neural_net")

    def test_model_predicts_valid_severity_classes(self):
        df = _minimal_training_df()
        model = _build_model("random_forest")
        model.fit(df[ALL_FEATURES], df[TARGET])
        for pred in model.predict(df[ALL_FEATURES][:8]):
            assert pred in SEVERITY_CLASSES

    def test_predict_proba_sums_to_one(self):
        df = _minimal_training_df()
        model = _build_model("random_forest")
        model.fit(df[ALL_FEATURES], df[TARGET])
        proba = model.predict_proba(df[ALL_FEATURES][:5])
        assert proba.shape == (5, len(SEVERITY_CLASSES))
        for row_proba in proba:
            assert abs(row_proba.sum() - 1.0) < 1e-6


class TestFeatureContract:
    def test_all_features_equals_categorical_plus_numeric(self):
        assert ALL_FEATURES == CATEGORICAL_FEATURES + NUMERIC_FEATURES

    def test_no_duplicate_features(self):
        assert len(ALL_FEATURES) == len(set(ALL_FEATURES))

    def test_discrepancy_type_not_in_features(self):
        assert "discrepancy_type" not in ALL_FEATURES

    def test_target_not_in_features(self):
        assert TARGET not in ALL_FEATURES
