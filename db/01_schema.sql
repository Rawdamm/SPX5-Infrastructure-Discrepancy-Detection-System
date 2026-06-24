\c spx5

-- ============================================================
-- SPX5 Infrastructure Discrepancy Tracking Schema
-- ============================================================

CREATE TABLE IF NOT EXISTS planned_specs (
    id                      SERIAL PRIMARY KEY,
    module_id               VARCHAR(20) UNIQUE NOT NULL,
    zone                    VARCHAR(30) NOT NULL,
    rack_count              INTEGER,
    workstation_count       INTEGER,
    power_drops_120v        INTEGER,
    power_drops_240v        INTEGER,
    circuit_capacity_kw     NUMERIC(10,2),
    hvac_units              INTEGER,
    network_ports           INTEGER,
    floor_area_sqft         NUMERIC(10,1),
    ceiling_height_ft       NUMERIC(5,1),
    emergency_exits         INTEGER,
    fire_suppression_heads  INTEGER,
    spec_version            VARCHAR(10),
    spec_date               DATE,
    ingested_at             TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS field_reports (
    id                              SERIAL PRIMARY KEY,
    report_id                       VARCHAR(20) UNIQUE NOT NULL,
    module_id                       VARCHAR(20) NOT NULL,
    zone                            VARCHAR(30),
    surveyed_rack_count             INTEGER,
    surveyed_workstation_count      INTEGER,
    surveyed_power_drops_120v       INTEGER,
    surveyed_power_drops_240v       INTEGER,
    surveyed_circuit_capacity_kw    NUMERIC(10,2),
    surveyed_hvac_units             INTEGER,
    surveyed_network_ports          INTEGER,
    measured_floor_area_sqft        NUMERIC(10,1),
    measured_ceiling_height_ft      NUMERIC(5,1),
    surveyed_emergency_exits        INTEGER,
    surveyed_fire_suppression_heads INTEGER,
    surveyor_id                     VARCHAR(20),
    survey_date                     DATE,
    survey_status                   VARCHAR(20) DEFAULT 'COMPLETE',
    discrepancy_notes               TEXT,
    ingested_at                     TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT fk_module FOREIGN KEY (module_id) REFERENCES planned_specs(module_id)
);

CREATE TABLE IF NOT EXISTS discrepancies (
    id                  SERIAL PRIMARY KEY,
    module_id           VARCHAR(20) NOT NULL,
    zone                VARCHAR(30),
    report_id           VARCHAR(20),
    field_name          VARCHAR(50) NOT NULL,
    discrepancy_type    VARCHAR(60),
    planned_value       NUMERIC(12,2),
    field_value         NUMERIC(12,2),
    delta               NUMERIC(12,2),
    delta_pct           NUMERIC(8,2),
    severity            VARCHAR(20),
    ml_severity         VARCHAR(20),
    ml_confidence       NUMERIC(5,4),
    ml_model_version    VARCHAR(20),
    ml_predicted_at     TIMESTAMPTZ,
    detected_at         TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS discrepancy_patterns (
    id               SERIAL PRIMARY KEY,
    pattern_key      VARCHAR(120) UNIQUE NOT NULL,
    zone             VARCHAR(30),
    discrepancy_type VARCHAR(60),
    occurrence_count INTEGER DEFAULT 0,
    avg_delta        NUMERIC(12,2),
    avg_delta_pct    NUMERIC(8,2),
    most_recent      TIMESTAMPTZ,
    updated_at       TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    id                  SERIAL PRIMARY KEY,
    dag_run_id          VARCHAR(200),
    specs_loaded        INTEGER,
    reports_loaded      INTEGER,
    discrepancies_found INTEGER,
    patterns_updated    INTEGER,
    started_at          TIMESTAMPTZ,
    completed_at        TIMESTAMPTZ
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_disc_module   ON discrepancies(module_id);
CREATE INDEX IF NOT EXISTS idx_disc_zone     ON discrepancies(zone);
CREATE INDEX IF NOT EXISTS idx_disc_type     ON discrepancies(discrepancy_type);
CREATE INDEX IF NOT EXISTS idx_disc_severity ON discrepancies(severity);
CREATE INDEX IF NOT EXISTS idx_fr_module     ON field_reports(module_id);

-- Grants
GRANT ALL ON ALL TABLES    IN SCHEMA public TO spx5;
GRANT ALL ON ALL SEQUENCES IN SCHEMA public TO spx5;
