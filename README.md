# SPX5 Discrepancy Detection

Built from experience doing manual cross-reference work at an Amazon SPX5 facility. The job was comparing what the building was supposed to have (racks, power drops, HVAC units, exits) against what surveyors actually measured — and then figuring out which gaps were actually a problem and which were noise. This tool automates that.

Upload your planned specs and field survey exports, click run, get a severity-ranked list of discrepancies with ML confidence scores. The whole pipeline runs in about a minute.

---

## How it works

```
Dashboard (upload CSVs + trigger)
        ↓
Airflow DAG
  ├── wait for both files to exist
  ├── validate + ingest into PostgreSQL
  ├── JOIN specs to surveys, compute per-field deltas
  ├── ML severity prediction (RandomForest, 10 features)
  ├── update recurring pattern counts
  └── write audit record
        ↓
Results appear in dashboard
```

The dashboard is three steps: upload the two CSV files, hit Run Analysis, review the results. The Airflow scheduler handles the rest in the background.

---

## Running it

You need Docker with at least 4 GB of RAM allocated (Airflow is the heavy part).

```bash
git clone <repo-url>
cd amazon-spx5
docker compose up --build
```

First run takes a few minutes — it trains the ML model before starting Airflow. After that:

| | URL | Login |
|---|---|---|
| Dashboard | http://localhost:8501 | — |
| Airflow | http://localhost:8080 | admin / admin |

The dashboard is all you need day-to-day. Airflow is there if you want to see task-level logs or debug a failed run.

---

## Input files

**`planned_specs.csv`** — one row per module, columns:
```
module_id, zone, rack_count, workstation_count, power_drops_120v,
power_drops_240v, circuit_capacity_kw, hvac_units, network_ports,
floor_area_sqft, ceiling_height_ft, emergency_exits, fire_suppression_heads
```

**`field_reports.csv`** — one row per survey, columns:
```
report_id, module_id, zone, surveyed_rack_count, surveyed_workstation_count,
surveyed_power_drops_120v, surveyed_power_drops_240v, surveyed_circuit_capacity_kw,
surveyed_hvac_units, surveyed_network_ports, measured_floor_area_sqft,
measured_ceiling_height_ft, surveyed_emergency_exits, surveyed_fire_suppression_heads,
surveyor_id, survey_date, survey_status
```

Set `survey_status = COMPLETE` for finished surveys. Anything else gets stored but skipped during cross-reference — useful for PARTIAL surveys you want to track but not act on yet.

Extra columns are ignored. Missing required columns will fail early with a message telling you exactly which ones.

---

## Testing with fake data

If you don't have real files yet:

```bash
OUTPUT_DIR=./data python testing/data_generator.py
```

This generates ~79 modules across 7 zones (RECEIVE, SORT, INDUCT, STAGE, DISPATCH, PROBLEM_SOLVE, RETURNS) with realistic discrepancy rates injected. Upload those files through the dashboard and run the pipeline to see the full flow.

---

## The ML model

The first version of this used a lookup table: `MISSING_EMERGENCY_EXIT → CRITICAL`, `HVAC_MISMATCH → HIGH`, and so on. That's not a model, it's just the rules dressed up as predictions.

The current model doesn't use discrepancy type as a feature at all. It learns from operational context — how much the repair cost, how long it took to fix, what the operational impact category was, whether the same issue has shown up before in that zone. The idea is that a rack count shortfall in SORT that's happened four times and costs $12k to fix should read differently than a first-time rack count shortfall in DISPATCH that costs $350.

Training uses `data/historical_training_data.csv` — rows where a human engineer looked at the resolved discrepancy and labelled it. There are 29 real examples in there right now. The model fills the rest with synthetic data generated from the same operational feature logic, but real labelled rows always take priority. Add more as you resolve actual issues and the predictions will improve.

To retrain:
```bash
docker compose run --rm ml-trainer
```

---

## Project structure

```
amazon-spx5/
├── airflow/dags/spx5_pipeline.py   — the full DAG
├── dashboard/app.py                — Streamlit UI
├── ml/train_classifier.py          — training script
├── data/
│   └── historical_training_data.csv — real training labels, add to this
├── db/
│   ├── 01_schema.sql               — table definitions
│   └── 02_add_ml_columns.sql       — migration for existing databases
├── models/
│   ├── severity_classifier.pkl     — trained model
│   └── model_metadata.json         — version, metrics, feature list
├── testing/data_generator.py       — fake data for local testing
└── docker-compose.yml
```

---

## Stack

Python 3.11, Apache Airflow 2.9, PostgreSQL 15, scikit-learn, Streamlit, Plotly, Docker Compose.
