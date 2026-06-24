import csv
import json
import logging
import os
import pickle
from collections import Counter
from contextlib import contextmanager
from datetime import timedelta

import pandas as pd
from airflow.decorators import dag, task
from airflow.operators.python import get_current_context
from airflow.providers.postgres.hooks.postgres import PostgresHook
from airflow.sensors.python import PythonSensor
from airflow.utils.dates import days_ago

log = logging.getLogger(__name__)

DATA_DIR   = os.environ.get("DATA_DIR",   "/opt/data")
MODELS_DIR = os.environ.get("MODELS_DIR", "/opt/models")

# spec_field → (field_report_column, discrepancy_type)
CROSSREF_MAP = {
    "rack_count":             ("surveyed_rack_count",              "RACK_MISMATCH"),
    "workstation_count":      ("surveyed_workstation_count",       "WORKSTATION_MISMATCH"),
    "power_drops_120v":       ("surveyed_power_drops_120v",        "MISSING_POWER_DROP_120V"),
    "power_drops_240v":       ("surveyed_power_drops_240v",        "MISSING_POWER_DROP_240V"),
    "circuit_capacity_kw":    ("surveyed_circuit_capacity_kw",     "CAPACITY_ISSUE"),
    "hvac_units":             ("surveyed_hvac_units",              "HVAC_MISMATCH"),
    "network_ports":          ("surveyed_network_ports",           "NETWORK_SHORTFALL"),
    "floor_area_sqft":        ("measured_floor_area_sqft",         "DIMENSION_ERROR"),
    "ceiling_height_ft":      ("measured_ceiling_height_ft",       "CEILING_HEIGHT_ERROR"),
    "emergency_exits":        ("surveyed_emergency_exits",         "MISSING_EMERGENCY_EXIT"),
    "fire_suppression_heads": ("surveyed_fire_suppression_heads",  "FIRE_SUPPRESSION_ISSUE"),
}

# Rule-based severity used when the ML model file is absent.
SEVERITY_RULES = {
    "MISSING_EMERGENCY_EXIT":   ("CRITICAL", 0.0),
    "MISSING_POWER_DROP_120V":  ("HIGH",     5.0),
    "MISSING_POWER_DROP_240V":  ("HIGH",     5.0),
    "CAPACITY_ISSUE":           ("HIGH",    10.0),
    "HVAC_MISMATCH":            ("HIGH",     5.0),
    "RACK_MISMATCH":            ("MEDIUM",  10.0),
    "WORKSTATION_MISMATCH":     ("MEDIUM",  10.0),
    "NETWORK_SHORTFALL":        ("MEDIUM",  10.0),
    "FIRE_SUPPRESSION_ISSUE":   ("MEDIUM",   5.0),
    "DIMENSION_ERROR":          ("LOW",      3.0),
    "CEILING_HEIGHT_ERROR":     ("LOW",      3.0),
}

# Deltas below this percentage are treated as measurement noise and skipped.
DELTA_THRESHOLD_PCT = 2.0

# discrepancy_type → operational_impact for ML inference.
# Safety-critical types map to SAFETY_RISK so the model can weight them
# correctly without a direct type → severity shortcut.
_OPERATIONAL_IMPACT_MAP = {
    "MISSING_EMERGENCY_EXIT":   "SAFETY_RISK",
    "FIRE_SUPPRESSION_ISSUE":   "SAFETY_RISK",
    "CAPACITY_ISSUE":           "OPERATIONAL_HALT",
    "HVAC_MISMATCH":            "OPERATIONAL_HALT",
    "MISSING_POWER_DROP_240V":  "DEGRADED_OPS",
    "MISSING_POWER_DROP_120V":  "DEGRADED_OPS",
    "NETWORK_SHORTFALL":        "DEGRADED_OPS",
    "RACK_MISMATCH":            "MINOR_DISRUPTION",
    "WORKSTATION_MISMATCH":     "MINOR_DISRUPTION",
    "DIMENSION_ERROR":          "MINOR_DISRUPTION",
    "CEILING_HEIGHT_ERROR":     "NO_IMPACT",
}

PLANNED_SPECS_REQUIRED = {
    "module_id", "zone", "rack_count", "workstation_count",
    "power_drops_120v", "power_drops_240v", "circuit_capacity_kw",
    "hvac_units", "network_ports", "floor_area_sqft", "ceiling_height_ft",
    "emergency_exits", "fire_suppression_heads",
}

FIELD_REPORTS_REQUIRED = {
    "report_id", "module_id", "zone",
    "surveyed_rack_count", "surveyed_workstation_count",
    "surveyed_power_drops_120v", "surveyed_power_drops_240v",
    "surveyed_circuit_capacity_kw", "surveyed_hvac_units",
    "surveyed_network_ports", "measured_floor_area_sqft",
    "measured_ceiling_height_ft", "surveyed_emergency_exits",
    "surveyed_fire_suppression_heads", "surveyor_id",
    "survey_date", "survey_status",
}

NUMERIC_SPEC_FIELDS = [
    "rack_count", "workstation_count", "power_drops_120v", "power_drops_240v",
    "circuit_capacity_kw", "hvac_units", "network_ports", "floor_area_sqft",
    "ceiling_height_ft", "emergency_exits", "fire_suppression_heads",
]

NUMERIC_REPORT_FIELDS = [
    "surveyed_rack_count", "surveyed_workstation_count",
    "surveyed_power_drops_120v", "surveyed_power_drops_240v",
    "surveyed_circuit_capacity_kw", "surveyed_hvac_units",
    "surveyed_network_ports", "measured_floor_area_sqft",
    "measured_ceiling_height_ft", "surveyed_emergency_exits",
    "surveyed_fire_suppression_heads",
]


def _hook() -> PostgresHook:
    return PostgresHook(postgres_conn_id="spx5_postgres")


@contextmanager
def _db_conn():
    conn = _hook().get_conn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _validate_csv(path: str, required_cols: set) -> list:
    """
    Raises FileNotFoundError or ValueError with operator-readable messages.
    Returns the full list of row dicts on success.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Expected data file not found: {path}. "
            "Upload the file via the Streamlit dashboard before triggering the DAG."
        )

    size_bytes = os.path.getsize(path)
    if size_bytes == 0:
        raise ValueError(f"File is empty (0 bytes): {path}")

    log.info("Reading %s — %.1f KB", path, size_bytes / 1024)

    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        actual_cols = set(reader.fieldnames or [])

    if not rows:
        raise ValueError(f"File has a header row but zero data rows: {path}")

    missing_cols = required_cols - actual_cols
    if missing_cols:
        raise ValueError(
            f"Required columns missing from {os.path.basename(path)}: "
            f"{sorted(missing_cols)}"
        )

    log.info(
        "File OK — %d rows, %d columns (%d required, %d extra)",
        len(rows), len(actual_cols), len(required_cols), len(actual_cols - required_cols),
    )
    return rows


def _filter_blank_numerics(rows: list, numeric_fields: list, id_field: str) -> list:
    valid, dropped = [], 0
    for row in rows:
        blank = [f for f in numeric_fields if str(row.get(f, "")).strip() == ""]
        if blank:
            log.warning(
                "Dropping row %s=%r — blank numeric fields: %s",
                id_field, row.get(id_field, "?"), blank,
            )
            dropped += 1
        else:
            valid.append(row)

    if dropped:
        log.warning("Pre-validation: dropped %d/%d rows", dropped, len(rows))
    else:
        log.info("Pre-validation: all %d rows passed", len(rows))

    return valid


@dag(
    dag_id="spx5_discrepancy_pipeline",
    description="SPX5 Building Spec vs Field Survey Cross-Reference Pipeline",
    schedule_interval="@daily",
    start_date=days_ago(1),
    catchup=False,
    tags=["spx5", "infrastructure", "discrepancy"],
    default_args={
        "owner":       "spx5-ops",
        "retries":     2,
        "retry_delay": timedelta(minutes=5),
    },
)
def spx5_pipeline():

    wait_specs = PythonSensor(
        task_id="wait_for_planned_specs",
        python_callable=os.path.exists,
        op_args=[os.path.join(DATA_DIR, "planned_specs.csv")],
        poke_interval=20,
        timeout=600,
        mode="reschedule",
    )

    wait_reports = PythonSensor(
        task_id="wait_for_field_reports",
        python_callable=os.path.exists,
        op_args=[os.path.join(DATA_DIR, "field_reports.csv")],
        poke_interval=20,
        timeout=600,
        mode="reschedule",
    )

    @task()
    def ingest_planned_specs() -> int:
        path = os.path.join(DATA_DIR, "planned_specs.csv")
        log.info("=== ingest_planned_specs: reading %s", path)

        rows = _validate_csv(path, PLANNED_SPECS_REQUIRED)
        rows = _filter_blank_numerics(rows, NUMERIC_SPEC_FIELDS, "module_id")

        if not rows:
            raise ValueError(
                "No valid rows remain after pre-validation — "
                "check planned_specs.csv for blank numeric fields."
            )

        try:
            with _db_conn() as conn:
                cur = conn.cursor()
                cur.executemany(
                    """
                    INSERT INTO planned_specs (
                        module_id, zone, rack_count, workstation_count,
                        power_drops_120v, power_drops_240v, circuit_capacity_kw,
                        hvac_units, network_ports, floor_area_sqft, ceiling_height_ft,
                        emergency_exits, fire_suppression_heads, spec_version, spec_date
                    ) VALUES (
                        %(module_id)s, %(zone)s, %(rack_count)s, %(workstation_count)s,
                        %(power_drops_120v)s, %(power_drops_240v)s, %(circuit_capacity_kw)s,
                        %(hvac_units)s, %(network_ports)s, %(floor_area_sqft)s,
                        %(ceiling_height_ft)s, %(emergency_exits)s,
                        %(fire_suppression_heads)s, %(spec_version)s, %(spec_date)s
                    )
                    ON CONFLICT (module_id) DO UPDATE SET
                        zone                   = EXCLUDED.zone,
                        rack_count             = EXCLUDED.rack_count,
                        workstation_count      = EXCLUDED.workstation_count,
                        power_drops_120v       = EXCLUDED.power_drops_120v,
                        power_drops_240v       = EXCLUDED.power_drops_240v,
                        circuit_capacity_kw    = EXCLUDED.circuit_capacity_kw,
                        hvac_units             = EXCLUDED.hvac_units,
                        network_ports          = EXCLUDED.network_ports,
                        floor_area_sqft        = EXCLUDED.floor_area_sqft,
                        ceiling_height_ft      = EXCLUDED.ceiling_height_ft,
                        emergency_exits        = EXCLUDED.emergency_exits,
                        fire_suppression_heads = EXCLUDED.fire_suppression_heads,
                        spec_version           = EXCLUDED.spec_version,
                        spec_date              = EXCLUDED.spec_date,
                        ingested_at            = NOW()
                    """,
                    rows,
                )
        except Exception as exc:
            log.error("Database write failed in ingest_planned_specs: %s", exc)
            raise

        log.info("ingest_planned_specs complete — %d rows upserted", len(rows))
        return len(rows)

    @task()
    def ingest_field_reports() -> int:
        path = os.path.join(DATA_DIR, "field_reports.csv")
        log.info("=== ingest_field_reports: reading %s", path)

        rows = _validate_csv(path, FIELD_REPORTS_REQUIRED)

        # Strip testing-only debug column — real survey exports will not have it.
        for row in rows:
            row.pop("injected_discrepancies", None)

        rows = _filter_blank_numerics(rows, NUMERIC_REPORT_FIELDS, "report_id")

        if not rows:
            raise ValueError(
                "No valid rows remain after pre-validation — "
                "check field_reports.csv for blank numeric fields."
            )

        status_counts = Counter(row.get("survey_status", "UNKNOWN") for row in rows)
        for status, count in sorted(status_counts.items()):
            log.info("  survey_status=%s → %d rows", status, count)

        partial_count = status_counts.get("PARTIAL", 0)
        if partial_count:
            log.warning(
                "%d PARTIAL surveys stored but excluded from cross-reference "
                "until survey_status becomes COMPLETE.",
                partial_count,
            )

        try:
            with _db_conn() as conn:
                cur = conn.cursor()
                cur.executemany(
                    """
                    INSERT INTO field_reports (
                        report_id, module_id, zone,
                        surveyed_rack_count, surveyed_workstation_count,
                        surveyed_power_drops_120v, surveyed_power_drops_240v,
                        surveyed_circuit_capacity_kw, surveyed_hvac_units,
                        surveyed_network_ports, measured_floor_area_sqft,
                        measured_ceiling_height_ft, surveyed_emergency_exits,
                        surveyed_fire_suppression_heads, surveyor_id,
                        survey_date, survey_status, discrepancy_notes
                    ) VALUES (
                        %(report_id)s, %(module_id)s, %(zone)s,
                        %(surveyed_rack_count)s, %(surveyed_workstation_count)s,
                        %(surveyed_power_drops_120v)s, %(surveyed_power_drops_240v)s,
                        %(surveyed_circuit_capacity_kw)s, %(surveyed_hvac_units)s,
                        %(surveyed_network_ports)s, %(measured_floor_area_sqft)s,
                        %(measured_ceiling_height_ft)s, %(surveyed_emergency_exits)s,
                        %(surveyed_fire_suppression_heads)s, %(surveyor_id)s,
                        %(survey_date)s, %(survey_status)s, %(discrepancy_notes)s
                    )
                    ON CONFLICT (report_id) DO UPDATE SET
                        module_id                       = EXCLUDED.module_id,
                        zone                            = EXCLUDED.zone,
                        surveyed_rack_count             = EXCLUDED.surveyed_rack_count,
                        surveyed_workstation_count      = EXCLUDED.surveyed_workstation_count,
                        surveyed_power_drops_120v       = EXCLUDED.surveyed_power_drops_120v,
                        surveyed_power_drops_240v       = EXCLUDED.surveyed_power_drops_240v,
                        surveyed_circuit_capacity_kw    = EXCLUDED.surveyed_circuit_capacity_kw,
                        surveyed_hvac_units             = EXCLUDED.surveyed_hvac_units,
                        surveyed_network_ports          = EXCLUDED.surveyed_network_ports,
                        measured_floor_area_sqft        = EXCLUDED.measured_floor_area_sqft,
                        measured_ceiling_height_ft      = EXCLUDED.measured_ceiling_height_ft,
                        surveyed_emergency_exits        = EXCLUDED.surveyed_emergency_exits,
                        surveyed_fire_suppression_heads = EXCLUDED.surveyed_fire_suppression_heads,
                        surveyor_id                     = EXCLUDED.surveyor_id,
                        survey_date                     = EXCLUDED.survey_date,
                        survey_status                   = EXCLUDED.survey_status,
                        discrepancy_notes               = EXCLUDED.discrepancy_notes,
                        ingested_at                     = NOW()
                    """,
                    rows,
                )
        except Exception as exc:
            log.error("Database write failed in ingest_field_reports: %s", exc)
            raise

        log.info(
            "ingest_field_reports complete — %d rows upserted (%d COMPLETE, %d PARTIAL)",
            len(rows), status_counts.get("COMPLETE", 0), partial_count,
        )
        return len(rows)

    @task()
    def run_cross_reference(specs_loaded: int, reports_loaded: int) -> int:
        log.info(
            "=== run_cross_reference: %d spec rows, %d report rows",
            specs_loaded, reports_loaded,
        )

        try:
            with _db_conn() as conn:
                cur = conn.cursor()
                cur.execute("DELETE FROM discrepancies")
                log.info("Cleared existing discrepancies")

                cur.execute(
                    """
                    SELECT
                        ps.module_id, ps.zone, fr.report_id,
                        ps.rack_count,             fr.surveyed_rack_count,
                        ps.workstation_count,      fr.surveyed_workstation_count,
                        ps.power_drops_120v,       fr.surveyed_power_drops_120v,
                        ps.power_drops_240v,       fr.surveyed_power_drops_240v,
                        ps.circuit_capacity_kw,    fr.surveyed_circuit_capacity_kw,
                        ps.hvac_units,             fr.surveyed_hvac_units,
                        ps.network_ports,          fr.surveyed_network_ports,
                        ps.floor_area_sqft,        fr.measured_floor_area_sqft,
                        ps.ceiling_height_ft,      fr.measured_ceiling_height_ft,
                        ps.emergency_exits,        fr.surveyed_emergency_exits,
                        ps.fire_suppression_heads, fr.surveyed_fire_suppression_heads
                    FROM planned_specs ps
                    JOIN field_reports fr
                      ON ps.module_id = fr.module_id
                     AND fr.survey_status = 'COMPLETE'
                    """
                )
                rows = cur.fetchall()
                cols = [d[0] for d in cur.description]

        except Exception as exc:
            log.error("Database read failed in run_cross_reference: %s", exc)
            raise

        if not rows:
            log.warning(
                "JOIN returned 0 rows — no modules have both a planned spec and "
                "a COMPLETE field report. Check survey_status in field_reports.csv."
            )
            return 0

        log.info("Found %d module/report pairs with COMPLETE status", len(rows))

        discrepancies = []
        type_counts   = Counter()
        sev_counts    = Counter()
        skipped_noise = 0
        skipped_zero  = 0

        for row in rows:
            data      = dict(zip(cols, row))
            module_id = data["module_id"]
            zone      = data["zone"]
            report_id = data["report_id"]

            for spec_field, (report_field, disc_type) in CROSSREF_MAP.items():
                planned = float(data.get(spec_field)  or 0)
                actual  = float(data.get(report_field) or 0)

                if planned == 0:
                    skipped_zero += 1
                    continue

                delta     = actual - planned
                delta_pct = round((delta / planned) * 100, 2)

                if abs(delta_pct) < DELTA_THRESHOLD_PCT:
                    skipped_noise += 1
                    continue

                default_sev, threshold = SEVERITY_RULES.get(disc_type, ("LOW", 5.0))
                severity = default_sev if abs(delta_pct) >= threshold else "LOW"

                type_counts[disc_type] += 1
                sev_counts[severity]   += 1

                discrepancies.append((
                    module_id, zone, report_id, spec_field, disc_type,
                    round(planned, 2), round(actual, 2),
                    round(delta, 2), delta_pct, severity,
                ))

        log.info(
            "Delta analysis: %d discrepancies, %d noise-skipped, %d zero-planned-skipped",
            len(discrepancies), skipped_noise, skipped_zero,
        )
        if discrepancies:
            log.info("Severity: %s", dict(sev_counts))
            log.info("Top types: %s", type_counts.most_common(5))
        else:
            log.warning(
                "Zero discrepancies — data may be clean or threshold "
                "(%.1f%%) may be too high.", DELTA_THRESHOLD_PCT
            )

        try:
            with _db_conn() as conn:
                cur = conn.cursor()
                cur.executemany(
                    """
                    INSERT INTO discrepancies (
                        module_id, zone, report_id, field_name, discrepancy_type,
                        planned_value, field_value, delta, delta_pct, severity
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    discrepancies,
                )
        except Exception as exc:
            log.error("Database write failed in run_cross_reference: %s", exc)
            raise

        log.info("run_cross_reference complete — %d discrepancies written", len(discrepancies))
        return len(discrepancies)

    @task()
    def run_ml_predictions(discrepancy_count: int) -> int:
        log.info("=== run_ml_predictions: %d discrepancies to score", discrepancy_count)

        model_path    = os.path.join(MODELS_DIR, "severity_classifier.pkl")
        metadata_path = os.path.join(MODELS_DIR, "model_metadata.json")

        if not os.path.exists(model_path):
            log.warning(
                "Model not found at %s — skipping ML predictions. "
                "Run the ml-trainer container to generate the model.",
                model_path,
            )
            return 0

        model_version = "unknown"
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path) as fh:
                    meta = json.load(fh)
                model_version = meta.get("model_version", "unknown")
                log.info(
                    "Model: version=%s  type=%s  trained=%s  samples=%d (real=%d)  cv_f1=%.3f",
                    model_version, meta.get("model_type"),
                    meta.get("training_date", "")[:10],
                    meta.get("sample_count", 0), meta.get("real_sample_count", 0),
                    meta.get("metrics", {}).get("cv_f1_weighted_mean", 0),
                )
            except Exception:
                log.warning("Could not read model_metadata.json — model_version will be 'unknown'")

        log.info(
            "Loading model from %s (%.1f KB)",
            model_path, os.path.getsize(model_path) / 1024,
        )

        try:
            with open(model_path, "rb") as fh:
                pipeline = pickle.load(fh)
        except Exception as exc:
            log.error("Failed to deserialise model: %s", exc)
            raise

        try:
            with _db_conn() as conn:
                cur = conn.cursor()
                cur.execute(
                    """
                    SELECT
                        d.id,
                        d.field_name,
                        d.discrepancy_type,
                        d.zone,
                        d.planned_value,
                        d.field_value            AS actual_value,
                        d.delta,
                        d.delta_pct              AS delta_percentage,
                        COALESCE(p.occurrence_count, 0) AS previous_occurrences
                    FROM discrepancies d
                    LEFT JOIN discrepancy_patterns p
                      ON d.zone             = p.zone
                     AND d.discrepancy_type = p.discrepancy_type
                    WHERE d.ml_severity IS NULL
                    """
                )
                rows = cur.fetchall()
        except Exception as exc:
            log.error("Database read failed in run_ml_predictions: %s", exc)
            raise

        if not rows:
            log.info("No unscored discrepancies — nothing to predict")
            return 0

        df = pd.DataFrame(rows, columns=[
            "id", "field_name", "discrepancy_type", "zone",
            "planned_value", "actual_value", "delta", "delta_percentage",
            "previous_occurrences",
        ])
        df[["planned_value", "actual_value", "delta",
            "delta_percentage", "previous_occurrences"]] = (
            df[["planned_value", "actual_value", "delta",
                "delta_percentage", "previous_occurrences"]].astype(float)
        )

        df["operational_impact"] = (
            df["discrepancy_type"]
            .map(_OPERATIONAL_IMPACT_MAP)
            .fillna("MINOR_DISRUPTION")
        )

        # repair_time and repair_cost are only known post-repair; default to 0.0
        # so the feature schema matches what the model was trained on.
        df["repair_time"] = 0.0
        df["repair_cost"] = 0.0

        FEATURES = [
            "field_name", "zone", "operational_impact",
            "planned_value", "actual_value", "delta", "delta_percentage",
            "previous_occurrences", "repair_time", "repair_cost",
        ]
        features = df[FEATURES]

        null_cols = [c for c in features.columns if features[c].isna().all()]
        if null_cols:
            log.error(
                "Feature columns entirely null: %s — aborting ML prediction.", null_cols
            )
            return 0

        try:
            preds       = pipeline.predict(features)
            proba       = pipeline.predict_proba(features)
            confidences = proba.max(axis=1)
        except Exception as exc:
            log.error(
                "Model prediction failed: %s — model may need retraining.", exc
            )
            return 0

        log.info("Prediction distribution: %s", dict(Counter(preds.tolist())))

        low_conf_count = int((confidences < 0.6).sum())
        log.info(
            "Confidence — mean: %.3f  min: %.3f  low-conf (<60%%): %d/%d",
            float(confidences.mean()), float(confidences.min()),
            low_conf_count, len(confidences),
        )
        if low_conf_count:
            log.warning(
                "%d predictions below 60%% confidence — review in the dashboard.",
                low_conf_count,
            )

        updates = list(zip(
            preds.tolist(),
            confidences.round(4).tolist(),
            [model_version] * len(df),
            df["id"].tolist(),
        ))

        try:
            with _db_conn() as conn:
                cur = conn.cursor()
                cur.executemany(
                    """
                    UPDATE discrepancies
                    SET ml_severity      = %s,
                        ml_confidence    = %s,
                        ml_model_version = %s,
                        ml_predicted_at  = NOW()
                    WHERE id = %s
                    """,
                    updates,
                )
        except Exception as exc:
            log.error("Database write failed in run_ml_predictions: %s", exc)
            raise

        log.info("run_ml_predictions complete — %d discrepancies scored", len(updates))
        return len(updates)

    @task()
    def detect_patterns(predicted_count: int) -> int:
        log.info(
            "=== detect_patterns: aggregating patterns (%d ML-scored rows)", predicted_count
        )

        try:
            with _db_conn() as conn:
                cur = conn.cursor()
                cur.execute(
                    """
                    INSERT INTO discrepancy_patterns (
                        pattern_key, zone, discrepancy_type,
                        occurrence_count, avg_delta, avg_delta_pct, most_recent, updated_at
                    )
                    SELECT
                        zone || '::' || discrepancy_type AS pattern_key,
                        zone,
                        discrepancy_type,
                        COUNT(*),
                        ROUND(AVG(delta)::NUMERIC, 2),
                        ROUND(AVG(delta_pct)::NUMERIC, 2),
                        MAX(detected_at),
                        NOW()
                    FROM discrepancies
                    GROUP BY zone, discrepancy_type
                    ON CONFLICT (pattern_key) DO UPDATE SET
                        occurrence_count = EXCLUDED.occurrence_count,
                        avg_delta        = EXCLUDED.avg_delta,
                        avg_delta_pct    = EXCLUDED.avg_delta_pct,
                        most_recent      = EXCLUDED.most_recent,
                        updated_at       = EXCLUDED.updated_at
                    """
                )
                cur.execute(
                    """
                    SELECT zone, discrepancy_type, occurrence_count, avg_delta_pct
                    FROM discrepancy_patterns
                    ORDER BY occurrence_count DESC
                    LIMIT 5
                    """
                )
                top = cur.fetchall()
                cur.execute("SELECT COUNT(*) FROM discrepancy_patterns")
                total = cur.fetchone()[0]

        except Exception as exc:
            log.error("Database error in detect_patterns: %s", exc)
            raise

        log.info("Pattern table updated — %d distinct patterns tracked", total)
        if top:
            log.info("Top 5 recurring patterns:")
            for zone, dtype, count, avg_pct in top:
                log.info(
                    "  %-20s %-30s  count=%-4d  avg_delta_pct=%+.1f%%",
                    zone, dtype, count, float(avg_pct or 0),
                )

        return total

    @task()
    def log_pipeline_run(
        specs_loaded: int,
        reports_loaded: int,
        discrepancies_found: int,
        patterns_updated: int,
    ) -> None:
        context    = get_current_context()
        dag_run_id = context.get("run_id", "unknown")
        started_at = context.get("execution_date")

        log.info(
            "=== log_pipeline_run: dag_run_id=%s  specs=%d  reports=%d  "
            "discrepancies=%d  patterns=%d",
            dag_run_id, specs_loaded, reports_loaded,
            discrepancies_found, patterns_updated,
        )

        try:
            with _db_conn() as conn:
                cur = conn.cursor()
                cur.execute(
                    """
                    INSERT INTO pipeline_runs (
                        dag_run_id, specs_loaded, reports_loaded,
                        discrepancies_found, patterns_updated,
                        started_at, completed_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, NOW())
                    """,
                    (dag_run_id, specs_loaded, reports_loaded,
                     discrepancies_found, patterns_updated, started_at),
                )
        except Exception as exc:
            log.error("Failed to write pipeline_run record: %s", exc)
            raise

        log.info("Pipeline run recorded — dag_run_id=%s", dag_run_id)

    # Task wiring
    specs_count   = ingest_planned_specs()
    reports_count = ingest_field_reports()

    wait_specs   >> specs_count
    wait_reports >> reports_count

    disc_count    = run_cross_reference(specs_count, reports_count)
    pred_count    = run_ml_predictions(disc_count)
    pattern_count = detect_patterns(pred_count)

    log_pipeline_run(specs_count, reports_count, disc_count, pattern_count)


dag_instance = spx5_pipeline()
