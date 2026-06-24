#!/usr/bin/env python3
# TESTING ONLY — Generated data is only for testing.
# Production receives real uploaded survey/specification data.
# Upload real planned_specs.csv and field_reports.csv through the
# Streamlit dashboard (http://localhost:8501) instead of running this script.
#
# Usage (local testing only):
#   OUTPUT_DIR=./data python testing/data_generator.py
"""
SPX5 Building Specification & Field Survey Data Generator

Generates planned_specs.csv and field_reports.csv with realistic Amazon
delivery-station infrastructure data and injected discrepancies that mirror
real mismatches found during manual cross-reference work.
"""
import csv
import json
import os
import random
from datetime import date, timedelta

random.seed(42)

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/opt/data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Zone definitions — aisle prefix, module count, infrastructure ranges
ZONES = {
    "RECEIVE":       {"pfx": "RCV", "n": 12, "racks": (20, 40), "ws": ( 8, 15), "area": (2000, 4000), "ceil": 32.0},
    "INDUCT":        {"pfx": "IND", "n":  8, "racks": ( 5, 15), "ws": (12, 20), "area": (1500, 3000), "ceil": 28.0},
    "SORT":          {"pfx": "SRT", "n": 15, "racks": ( 0,  5), "ws": (15, 30), "area": (3000, 6000), "ceil": 32.0},
    "STAGE":         {"pfx": "STG", "n": 20, "racks": (10, 25), "ws": ( 4, 10), "area": (2500, 5000), "ceil": 30.0},
    "DISPATCH":      {"pfx": "DSP", "n": 10, "racks": ( 5, 15), "ws": ( 6, 12), "area": (1800, 3500), "ceil": 30.0},
    "PROBLEM_SOLVE": {"pfx": "PS",  "n":  6, "racks": (15, 30), "ws": (10, 18), "area": (1000, 2000), "ceil": 24.0},
    "RETURNS":       {"pfx": "RET", "n":  8, "racks": (20, 35), "ws": ( 8, 15), "area": (1500, 3000), "ceil": 28.0},
}

# Likelihood that a module in this zone has at least one discrepancy.
# SORT is newer construction with more active issues; DISPATCH is well-established.
ZONE_DISC_RATE = {
    "RECEIVE": 0.32, "INDUCT": 0.28, "SORT": 0.48,
    "STAGE": 0.38, "DISPATCH": 0.18, "PROBLEM_SOLVE": 0.42, "RETURNS": 0.30,
}

SURVEYORS = [f"SRV-{i:03d}" for i in range(101, 116)]
SURVEY_START = date(2024, 6, 1)
SURVEY_END   = date(2024, 9, 30)

def _rand_date():
    delta = (SURVEY_END - SURVEY_START).days
    return SURVEY_START + timedelta(days=random.randint(0, delta))


# ---------------------------------------------------------------------------
# Spec generation
# ---------------------------------------------------------------------------

def _derive_spec(zone_key: str, cfg: dict, idx: int) -> dict:
    area  = round(random.uniform(*cfg["area"]), 1)
    racks = random.randint(*cfg["racks"])
    ws    = random.randint(*cfg["ws"])

    drops_120v   = ws + int(racks / 2) + max(2, int(area / 600))
    drops_240v   = int(racks / 3) + 2
    circuit_kw   = round(ws * 0.5 + racks * 1.2 + area * 0.015, 1)
    hvac         = max(1, round(area / 1500))
    net_ports    = ws * 2 + racks + 4
    exits        = max(2, int(area / 2500) + 2)
    fire_heads   = int(area / 150)

    return {
        "module_id":              f"{cfg['pfx']}-{idx:02d}",
        "zone":                   zone_key,
        "rack_count":             racks,
        "workstation_count":      ws,
        "power_drops_120v":       drops_120v,
        "power_drops_240v":       drops_240v,
        "circuit_capacity_kw":    circuit_kw,
        "hvac_units":             hvac,
        "network_ports":          net_ports,
        "floor_area_sqft":        area,
        "ceiling_height_ft":      cfg["ceil"],
        "emergency_exits":        exits,
        "fire_suppression_heads": fire_heads,
        "spec_version":           "v2.4",
        "spec_date":              "2024-01-15",
    }


# ---------------------------------------------------------------------------
# Discrepancy injection rules
# Each entry: (weight, spec_field, disc_type, severity, mutation_fn)
# ---------------------------------------------------------------------------
INJECTION_RULES = [
    (3, "power_drops_120v",       "MISSING_POWER_DROP_120V",   "HIGH",
     lambda v: max(0, v - random.randint(1, 4))),
    (2, "power_drops_240v",       "MISSING_POWER_DROP_240V",   "HIGH",
     lambda v: max(0, v - random.randint(1, 3))),
    (3, "workstation_count",      "EXCESS_WORKSTATION",         "MEDIUM",
     lambda v: v + random.randint(1, 5)),
    (3, "workstation_count",      "MISSING_WORKSTATION",        "MEDIUM",
     lambda v: max(1, v - random.randint(1, 4))),
    (2, "rack_count",             "RACK_MISMATCH",              "MEDIUM",
     lambda v: max(0, v + random.choice([-1, 1]) * random.randint(1, 6))),
    (2, "hvac_units",             "MISSING_HVAC",               "HIGH",
     lambda v: max(0, v - random.randint(1, 2))),
    (2, "network_ports",          "NETWORK_SHORTFALL",          "MEDIUM",
     lambda v: max(0, v - random.randint(2, 8))),
    (4, "floor_area_sqft",        "DIMENSION_ERROR",            "LOW",
     lambda v: round(v + random.choice([-1, 1]) * random.uniform(50, 200), 1)),
    (2, "ceiling_height_ft",      "CEILING_HEIGHT_ERROR",       "LOW",
     lambda v: round(v + random.choice([-1, 1]) * random.uniform(0.5, 2.0), 1)),
    (1, "emergency_exits",        "MISSING_EMERGENCY_EXIT",     "CRITICAL",
     lambda v: max(1, v - 1)),
    (2, "circuit_capacity_kw",    "CAPACITY_OVERLOAD",          "HIGH",
     lambda v: round(max(1.0, v - random.uniform(5.0, 20.0)), 1)),
    (1, "fire_suppression_heads", "FIRE_SUPPRESSION_ISSUE",     "MEDIUM",
     lambda v: max(0, v - random.randint(2, 6))),
]

# Map: spec_field → field_report column name
_FIELD_MAP = {
    "rack_count":             "surveyed_rack_count",
    "workstation_count":      "surveyed_workstation_count",
    "power_drops_120v":       "surveyed_power_drops_120v",
    "power_drops_240v":       "surveyed_power_drops_240v",
    "circuit_capacity_kw":    "surveyed_circuit_capacity_kw",
    "hvac_units":             "surveyed_hvac_units",
    "network_ports":          "surveyed_network_ports",
    "floor_area_sqft":        "measured_floor_area_sqft",
    "ceiling_height_ft":      "measured_ceiling_height_ft",
    "emergency_exits":        "surveyed_emergency_exits",
    "fire_suppression_heads": "surveyed_fire_suppression_heads",
}

_WEIGHTS = [r[0] for r in INJECTION_RULES]


def _pick_discrepancies(spec: dict, zone: str) -> list:
    if random.random() > ZONE_DISC_RATE[zone]:
        return []

    count   = random.choices([1, 2, 3], weights=[6, 3, 1])[0]
    used    = set()
    chosen  = []
    pool    = list(INJECTION_RULES)
    random.shuffle(pool)

    for _, field, disc_type, severity, mutate in pool:
        if len(chosen) >= count:
            break
        if field not in used and spec.get(field, 0) > 0:
            used.add(field)
            chosen.append((field, disc_type, severity, mutate))

    return chosen


# ---------------------------------------------------------------------------
# Field report generation
# ---------------------------------------------------------------------------

def _generate_report(spec: dict, report_idx: int) -> dict:
    zone    = spec["zone"]
    to_inject = _pick_discrepancies(spec, zone)

    report = {
        "report_id":                        f"RPT-{report_idx:04d}",
        "module_id":                        spec["module_id"],
        "zone":                             zone,
        "surveyed_rack_count":              spec["rack_count"],
        "surveyed_workstation_count":       spec["workstation_count"],
        "surveyed_power_drops_120v":        spec["power_drops_120v"],
        "surveyed_power_drops_240v":        spec["power_drops_240v"],
        "surveyed_circuit_capacity_kw":     spec["circuit_capacity_kw"],
        "surveyed_hvac_units":              spec["hvac_units"],
        "surveyed_network_ports":           spec["network_ports"],
        "measured_floor_area_sqft":         spec["floor_area_sqft"],
        "measured_ceiling_height_ft":       spec["ceiling_height_ft"],
        "surveyed_emergency_exits":         spec["emergency_exits"],
        "surveyed_fire_suppression_heads":  spec["fire_suppression_heads"],
        "surveyor_id":                      random.choice(SURVEYORS),
        "survey_date":                      _rand_date().isoformat(),
        "survey_status":                    "COMPLETE",
        "discrepancy_notes":               "",
        "injected_discrepancies":           "[]",
    }

    notes    = []
    injected = []

    for field, disc_type, severity, mutate in to_inject:
        original       = spec[field]
        mutated        = mutate(original)
        report_col     = _FIELD_MAP[field]
        report[report_col] = mutated
        notes.append(f"{disc_type}: spec={original}, field={mutated}")
        injected.append({
            "type": disc_type, "field": field,
            "spec": original, "field_val": mutated, "severity": severity,
        })

    report["discrepancy_notes"]     = "; ".join(notes)
    report["injected_discrepancies"] = json.dumps(injected)

    if random.random() < 0.05:
        report["survey_status"] = "PARTIAL"

    return report


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Build planned specs
    specs = []
    for zone_key, cfg in ZONES.items():
        for i in range(1, cfg["n"] + 1):
            specs.append(_derive_spec(zone_key, cfg, i))

    spec_path = os.path.join(OUTPUT_DIR, "planned_specs.csv")
    with open(spec_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(specs[0].keys()))
        writer.writeheader()
        writer.writerows(specs)
    print(f"[generator] Wrote {len(specs)} planned specs → {spec_path}")

    # Build field reports (one per module)
    reports = [_generate_report(s, i) for i, s in enumerate(specs, start=1)]

    report_path = os.path.join(OUTPUT_DIR, "field_reports.csv")
    with open(report_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(reports[0].keys()))
        writer.writeheader()
        writer.writerows(reports)
    print(f"[generator] Wrote {len(reports)} field reports → {report_path}")

    # Ground truth (for evaluation / model training reference)
    gt = []
    for r in reports:
        for disc in json.loads(r["injected_discrepancies"]):
            gt.append({
                "module_id": r["module_id"],
                "zone":      r["zone"],
                "report_id": r["report_id"],
                **disc,
            })

    gt_path = os.path.join(OUTPUT_DIR, "ground_truth_discrepancies.csv")
    if gt:
        with open(gt_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(gt[0].keys()))
            writer.writeheader()
            writer.writerows(gt)
        print(f"[generator] Wrote {len(gt)} ground-truth labels → {gt_path}")

    affected = sum(1 for r in reports if json.loads(r["injected_discrepancies"]))
    print(f"[generator] Done. {affected}/{len(reports)} modules have injected discrepancies.")


if __name__ == "__main__":
    main()
