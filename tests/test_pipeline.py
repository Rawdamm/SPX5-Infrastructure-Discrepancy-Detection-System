import csv
import os

import pytest

from spx5_pipeline import (
    CROSSREF_MAP,
    DELTA_THRESHOLD_PCT,
    FIELD_REPORTS_REQUIRED,
    NUMERIC_REPORT_FIELDS,
    NUMERIC_SPEC_FIELDS,
    PLANNED_SPECS_REQUIRED,
    SEVERITY_RULES,
    _OPERATIONAL_IMPACT_MAP,
    _filter_blank_numerics,
    _validate_csv,
)

_COLS = {"id", "zone", "value"}


def _write_csv(path: str, rows: list, fieldnames: list = None) -> None:
    fieldnames = fieldnames or (list(rows[0].keys()) if rows else [])
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class TestValidateCsv:
    def test_missing_file_raises_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="not found"):
            _validate_csv(str(tmp_path / "missing.csv"), _COLS)

    def test_empty_file_raises(self, tmp_path):
        p = tmp_path / "empty.csv"
        p.write_text("")
        with pytest.raises(ValueError, match="empty"):
            _validate_csv(str(p), _COLS)

    def test_header_only_file_raises(self, tmp_path):
        p = tmp_path / "header_only.csv"
        p.write_text("id,zone,value\n")
        with pytest.raises(ValueError, match="zero data rows"):
            _validate_csv(str(p), _COLS)

    def test_missing_columns_raises(self, tmp_path):
        p = tmp_path / "bad_cols.csv"
        _write_csv(str(p), [{"id": "1", "zone": "SORT"}])
        with pytest.raises(ValueError):
            _validate_csv(str(p), _COLS)

    def test_error_names_the_missing_column(self, tmp_path):
        p = tmp_path / "bad.csv"
        _write_csv(str(p), [{"id": "1", "zone": "SORT"}])
        with pytest.raises(ValueError) as exc_info:
            _validate_csv(str(p), {"id", "zone", "value"})
        assert "value" in str(exc_info.value)

    def test_valid_file_returns_all_rows(self, tmp_path):
        p = tmp_path / "valid.csv"
        rows = [
            {"id": "1", "zone": "SORT",   "value": "10"},
            {"id": "2", "zone": "INDUCT", "value": "5"},
        ]
        _write_csv(str(p), rows)
        result = _validate_csv(str(p), _COLS)
        assert len(result) == 2
        assert result[0]["id"] == "1"

    def test_extra_columns_are_accepted(self, tmp_path):
        p = tmp_path / "extra.csv"
        _write_csv(str(p), [{"id": "1", "zone": "SORT", "value": "10", "extra": "x"}])
        result = _validate_csv(str(p), _COLS)
        assert len(result) == 1


class TestFilterBlankNumerics:
    def test_all_rows_pass_when_complete(self):
        rows = [
            {"id": "1", "count": "10", "area": "500"},
            {"id": "2", "count": "5",  "area": "300"},
        ]
        result = _filter_blank_numerics(rows, ["count", "area"], "id")
        assert len(result) == 2

    def test_drops_row_with_blank_field(self):
        rows = [
            {"id": "1", "count": "10", "area": "500"},
            {"id": "2", "count": "",   "area": "300"},
        ]
        result = _filter_blank_numerics(rows, ["count", "area"], "id")
        assert len(result) == 1
        assert result[0]["id"] == "1"

    def test_drops_row_with_whitespace_only(self):
        rows = [{"id": "1", "count": "  ", "area": "300"}]
        result = _filter_blank_numerics(rows, ["count", "area"], "id")
        assert len(result) == 0

    def test_drops_row_with_missing_key(self):
        # A row missing the key entirely is treated the same as blank.
        rows = [{"id": "1", "area": "300"}]
        result = _filter_blank_numerics(rows, ["count", "area"], "id")
        assert len(result) == 0

    def test_empty_input_returns_empty(self):
        assert _filter_blank_numerics([], ["count"], "id") == []

    def test_preserves_row_order(self):
        rows = [{"id": str(i), "v": str(i)} for i in range(5)]
        result = _filter_blank_numerics(rows, ["v"], "id")
        assert [r["id"] for r in result] == ["0", "1", "2", "3", "4"]


class TestConfigConsistency:
    def test_all_crossref_disc_types_have_severity_rule(self):
        for field, (_, disc_type) in CROSSREF_MAP.items():
            assert disc_type in SEVERITY_RULES, (
                f"{disc_type} (from field '{field}') is missing from SEVERITY_RULES"
            )

    def test_all_crossref_disc_types_have_operational_impact(self):
        for field, (_, disc_type) in CROSSREF_MAP.items():
            assert disc_type in _OPERATIONAL_IMPACT_MAP, (
                f"{disc_type} (from field '{field}') is missing from _OPERATIONAL_IMPACT_MAP"
            )

    def test_severity_rules_use_valid_severity_strings(self):
        valid = {"CRITICAL", "HIGH", "MEDIUM", "LOW"}
        for disc_type, (severity, threshold) in SEVERITY_RULES.items():
            assert severity in valid, f"{disc_type} has invalid severity {severity!r}"
            assert isinstance(threshold, float), f"{disc_type} threshold is not a float"
            assert threshold >= 0

    def test_operational_impact_values_are_known_categories(self):
        known = {"SAFETY_RISK", "OPERATIONAL_HALT", "DEGRADED_OPS", "MINOR_DISRUPTION", "NO_IMPACT"}
        for disc_type, impact in _OPERATIONAL_IMPACT_MAP.items():
            assert impact in known, f"{disc_type} maps to unknown impact {impact!r}"

    def test_delta_threshold_is_positive(self):
        assert DELTA_THRESHOLD_PCT > 0

    def test_planned_specs_required_contains_module_id(self):
        assert "module_id" in PLANNED_SPECS_REQUIRED

    def test_field_reports_required_contains_key_columns(self):
        assert "report_id" in FIELD_REPORTS_REQUIRED
        assert "survey_status" in FIELD_REPORTS_REQUIRED
        assert "module_id" in FIELD_REPORTS_REQUIRED

    def test_numeric_spec_fields_are_strings(self):
        assert all(isinstance(f, str) for f in NUMERIC_SPEC_FIELDS)

    def test_numeric_report_fields_are_strings(self):
        assert all(isinstance(f, str) for f in NUMERIC_REPORT_FIELDS)
