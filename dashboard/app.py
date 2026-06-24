#!/usr/bin/env python3
"""
SPX5 Infrastructure Discrepancy Dashboard

Three-step daily operator workflow:
  Step 1 — Upload planned_specs.csv + field_reports.csv
  Step 2 — Trigger the Airflow cross-reference pipeline
  Step 3 — Review discrepancy results and ML severity predictions
"""
import os

import pandas as pd
import plotly.express as px
import psycopg2
import requests
import streamlit as st

st.set_page_config(
    page_title="SPX5 Discrepancy Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

DB = dict(
    host=os.environ.get("DB_HOST", "localhost"),
    port=int(os.environ.get("DB_PORT", 5432)),
    dbname=os.environ.get("DB_NAME", "spx5"),
    user=os.environ.get("DB_USER", "spx5"),
    password=os.environ.get("DB_PASS", "spx5"),
)

SEVERITY_COLOR = {
    "CRITICAL": "#d62728",
    "HIGH":     "#ff7f0e",
    "MEDIUM":   "#ffcc00",
    "LOW":      "#2ca02c",
}
SEVERITY_ORDER = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]

DATA_DIR     = os.environ.get("DATA_DIR",        "/opt/data")
AIRFLOW_API  = os.environ.get("AIRFLOW_API_URL",  "http://localhost:8080")
AIRFLOW_USER = os.environ.get("AIRFLOW_USER",     "admin")
AIRFLOW_PASS = os.environ.get("AIRFLOW_PASS",     "admin")
DAG_ID       = "spx5_discrepancy_pipeline"

@st.cache_data(ttl=60, show_spinner=False)
def _query(sql: str) -> pd.DataFrame:
    with psycopg2.connect(**DB) as conn:
        return pd.read_sql(sql, conn)


def load_discrepancies() -> pd.DataFrame:
    return _query(
        """
        SELECT
            d.id, d.module_id, d.zone, d.report_id,
            d.field_name, d.discrepancy_type,
            d.planned_value, d.field_value, d.delta, d.delta_pct,
            d.severity, d.ml_severity, d.ml_confidence,
            d.ml_model_version, d.ml_predicted_at,
            d.detected_at,
            fr.surveyor_id, fr.survey_date
        FROM discrepancies d
        LEFT JOIN field_reports fr ON d.report_id = fr.report_id
        ORDER BY
            CASE d.severity
                WHEN 'CRITICAL' THEN 1
                WHEN 'HIGH'     THEN 2
                WHEN 'MEDIUM'   THEN 3
                ELSE 4
            END,
            d.detected_at DESC
        """
    )


def load_patterns() -> pd.DataFrame:
    return _query(
        """
        SELECT zone, discrepancy_type, occurrence_count,
               avg_delta, avg_delta_pct, most_recent
        FROM discrepancy_patterns
        ORDER BY occurrence_count DESC
        """
    )


def load_spec_summary() -> pd.DataFrame:
    return _query(
        """
        SELECT
            zone,
            COUNT(*)                                          AS modules,
            SUM(workstation_count)                            AS workstations,
            SUM(rack_count)                                   AS racks,
            SUM(power_drops_120v + power_drops_240v)          AS power_drops,
            ROUND(SUM(floor_area_sqft)::NUMERIC / 1000, 1)   AS floor_area_k_sqft
        FROM planned_specs
        GROUP BY zone
        ORDER BY zone
        """
    )


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters")

    zones     = sorted(df["zone"].dropna().unique())
    sel_zones = st.sidebar.multiselect("Zone", zones, default=zones)

    sel_sev = st.sidebar.multiselect(
        "Severity", SEVERITY_ORDER, default=SEVERITY_ORDER
    )

    disc_types = sorted(df["discrepancy_type"].dropna().unique())
    sel_types  = st.sidebar.multiselect("Discrepancy Type", disc_types, default=disc_types)

    st.sidebar.divider()
    st.sidebar.caption("Results refresh every 60 s.")

    mask = (
        df["zone"].isin(sel_zones)
        & df["severity"].isin(sel_sev)
        & df["discrepancy_type"].isin(sel_types)
    )
    return df[mask]


def _fmt_disc_type(raw: str) -> str:
    """MISSING_EMERGENCY_EXIT  →  Missing Emergency Exit"""
    return raw.replace("_", " ").title() if raw else "—"


def _fmt_version(raw) -> str:
    """'2.0.0' → 'v2.0.0',  None / NaN / '' → '—'"""
    s = str(raw).strip() if raw is not None else ""
    if s in ("", "None", "nan"):
        return "—"
    return s if s.startswith("v") else f"v{s}"


def _save_upload(uploaded_file, filename: str) -> tuple[bool, str]:
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        path = os.path.join(DATA_DIR, filename)
        with open(path, "wb") as fh:
            fh.write(uploaded_file.getbuffer())
        return True, path
    except Exception as exc:
        return False, str(exc)


def _trigger_dag() -> tuple[bool, str]:
    try:
        resp = requests.post(
            f"{AIRFLOW_API}/api/v1/dags/{DAG_ID}/dagRuns",
            json={"conf": {}},
            auth=(AIRFLOW_USER, AIRFLOW_PASS),
            timeout=10,
        )
        if resp.status_code in (200, 409):
            return True, resp.json().get("dag_run_id", "triggered")
        return False, f"HTTP {resp.status_code}: {resp.text[:200]}"
    except Exception as exc:
        return False, str(exc)


def _get_dag_runs() -> list[dict]:
    try:
        resp = requests.get(
            f"{AIRFLOW_API}/api/v1/dags/{DAG_ID}/dagRuns",
            params={"order_by": "-execution_date", "limit": 5},
            auth=(AIRFLOW_USER, AIRFLOW_PASS),
            timeout=10,
        )
        return resp.json().get("dag_runs", []) if resp.ok else []
    except Exception:
        return []


def render_section_upload():
    col_specs, col_reports = st.columns(2)

    with col_specs:
        with st.container(border=True):
            st.markdown("**Planned Specifications**")
            st.caption("planned_specs.csv  —  building design specs from your ERP / CAD export")
            specs_file = st.file_uploader(
                "planned_specs.csv", type="csv",
                key="upload_specs", label_visibility="collapsed",
            )
            if specs_file is not None:
                ok, detail = _save_upload(specs_file, "planned_specs.csv")
                if ok:
                    st.success(f"Saved — {specs_file.size:,} bytes")
                else:
                    st.error(f"Save failed: {detail}")
            elif os.path.exists(os.path.join(DATA_DIR, "planned_specs.csv")):
                st.info("File on disk from a previous upload — re-upload to replace.")

    with col_reports:
        with st.container(border=True):
            st.markdown("**Field Survey Reports**")
            st.caption("field_reports.csv  —  surveyor measurements from the field app")
            reports_file = st.file_uploader(
                "field_reports.csv", type="csv",
                key="upload_reports", label_visibility="collapsed",
            )
            if reports_file is not None:
                ok, detail = _save_upload(reports_file, "field_reports.csv")
                if ok:
                    st.success(f"Saved — {reports_file.size:,} bytes")
                else:
                    st.error(f"Save failed: {detail}")
            elif os.path.exists(os.path.join(DATA_DIR, "field_reports.csv")):
                st.info("File on disk from a previous upload — re-upload to replace.")


def render_section_pipeline():
    specs_ready   = os.path.exists(os.path.join(DATA_DIR, "planned_specs.csv"))
    reports_ready = os.path.exists(os.path.join(DATA_DIR, "field_reports.csv"))
    ready         = specs_ready and reports_ready

    col_btn, col_status = st.columns([1, 2])

    with col_btn:
        with st.container(border=True):
            if not ready:
                missing = [
                    name for name, ok in [
                        ("planned_specs.csv",  specs_ready),
                        ("field_reports.csv",  reports_ready),
                    ]
                    if not ok
                ]
                st.warning(f"Upload required: {', '.join(missing)}")

            if st.button(
                "Run Analysis",
                type="primary",
                disabled=not ready,
                use_container_width=True,
            ):
                ok, result = _trigger_dag()
                if ok:
                    st.success("Pipeline triggered")
                    st.caption(f"Run ID: `{result}`")
                else:
                    st.error(f"Could not trigger pipeline: {result}")

    with col_status:
        with st.container(border=True):
            st.markdown("**Recent Pipeline Runs**")
            _STATE_COLOR = {
                "success": "green",
                "running": "blue",
                "queued":  "orange",
                "failed":  "red",
            }
            runs = _get_dag_runs()
            if runs:
                for run in runs[:3]:
                    state   = run.get("state", "unknown")
                    color   = _STATE_COLOR.get(state, "gray")
                    exec_dt = (run.get("execution_date") or "")[:10]
                    run_id  = run.get("dag_run_id", "")
                    st.markdown(f":{color}[**{state.upper()}**]  `{exec_dt}`")
                    st.caption(f"  {run_id}")
            else:
                st.caption("No runs found — Airflow may not be reachable yet.")


def render_summary_kpis(raw: pd.DataFrame, filtered: pd.DataFrame, specs: pd.DataFrame):
    total_modules    = int(specs["modules"].sum()) if not specs.empty else 0
    affected_modules = filtered["module_id"].nunique()
    total_disc       = len(filtered)
    critical         = int((filtered["severity"] == "CRITICAL").sum())
    high             = int((filtered["severity"] == "HIGH").sum())
    clean_pct        = (
        f"{(total_modules - affected_modules) / total_modules * 100:.0f}%"
        if total_modules else "—"
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Modules",    total_modules)
    c2.metric("Affected Modules", affected_modules,
              delta=f"{affected_modules / total_modules * 100:.0f}% of facility" if total_modules else None,
              delta_color="inverse")
    c3.metric("Discrepancies",    total_disc)
    c4.metric("Critical",         critical, delta_color="inverse")
    c5.metric("High",             high,     delta_color="inverse")
    c6.metric("Clean Modules",    clean_pct)


def render_severity_chart(filtered: pd.DataFrame):
    sev_df = (
        filtered["severity"]
        .value_counts()
        .reindex(SEVERITY_ORDER)
        .dropna()
        .reset_index()
    )
    sev_df.columns = ["severity", "count"]

    fig = px.bar(
        sev_df, x="severity", y="count",
        color="severity",
        color_discrete_map=SEVERITY_COLOR,
        title="Severity Distribution",
        labels={"count": "Count", "severity": ""},
        text="count",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, height=300, margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)


def render_ml_confidence_panel(filtered: pd.DataFrame):
    ml_df = filtered[filtered["ml_confidence"].notna()]
    if ml_df.empty:
        st.info("Run the pipeline to see ML confidence scores.")
        return

    avg_conf  = ml_df["ml_confidence"].mean() * 100
    high_conf = int((ml_df["ml_confidence"] >= 0.9).sum())
    low_conf  = int((ml_df["ml_confidence"] < 0.6).sum())

    c1, c2, c3 = st.columns(3)
    c1.metric("Avg Confidence",  f"{avg_conf:.1f}%")
    c2.metric("High (≥ 90%)",    high_conf)
    c3.metric("Low (< 60%)",     low_conf, delta_color="inverse",
              help="Review these manually in the detail table")

    fig = px.histogram(
        ml_df, x="ml_confidence", nbins=15,
        title="Confidence Distribution",
        labels={"ml_confidence": "Confidence", "count": ""},
        color_discrete_sequence=["#1f77b4"],
    )
    fig.add_vline(x=0.6, line_dash="dash", line_color="red",
                  annotation_text="60% threshold")
    fig.update_layout(height=200, margin=dict(t=40, b=10), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)


def render_operator_table(filtered: pd.DataFrame):
    """
    Primary daily-ops view.
    Columns: Module | Zone | Issue | Severity | Confidence | Date
    """
    if filtered.empty:
        st.info("No discrepancies match the current filters.")
        return

    keep = ["module_id", "zone", "discrepancy_type",
            "severity", "ml_confidence", "survey_date"]
    display = filtered[[c for c in keep if c in filtered.columns]].copy()

    display = display.rename(columns={
        "module_id":        "Module",
        "zone":             "Zone",
        "discrepancy_type": "Issue",
        "severity":         "Severity",
        "ml_confidence":    "Confidence",
        "survey_date":      "Date",
    })

    if "Issue" in display.columns:
        display["Issue"] = display["Issue"].apply(_fmt_disc_type)

    if "Confidence" in display.columns:
        display["Confidence"] = display["Confidence"].apply(
            lambda x: f"{float(x) * 100:.0f}%" if pd.notna(x) else "—"
        )

    if "Date" in display.columns:
        display["Date"] = (
            pd.to_datetime(display["Date"], errors="coerce")
            .dt.strftime("%b %d, %Y")
            .fillna("—")
        )

    _SEV_STYLE = {
        "CRITICAL": "color: #dc2626; font-weight: 700",
        "HIGH":     "color: #ea580c; font-weight: 700",
        "MEDIUM":   "color: #ca8a04; font-weight: 700",
        "LOW":      "color: #16a34a; font-weight: 700",
    }

    styled = display.style.map(
        lambda v: _SEV_STYLE.get(str(v), ""),
        subset=["Severity"],
    )

    st.dataframe(styled, use_container_width=True, height=420, hide_index=True)

    csv_bytes = display.to_csv(index=False).encode()
    st.download_button(
        "Download CSV",
        data=csv_bytes,
        file_name="spx5_discrepancies.csv",
        mime="text/csv",
    )


def render_section_results(
    raw_disc: pd.DataFrame,
    filtered: pd.DataFrame,
    patterns: pd.DataFrame,
    specs_sum: pd.DataFrame,
):
    render_summary_kpis(raw_disc, filtered, specs_sum)
    st.divider()

    col_sev, col_ml = st.columns(2)
    with col_sev:
        render_severity_chart(filtered)
    with col_ml:
        st.markdown("**ML Confidence**")
        render_ml_confidence_panel(filtered)

    st.divider()

    st.subheader("Discrepancies")
    render_operator_table(filtered)

    st.divider()
    with st.expander("Advanced Analytics", expanded=False):
        render_breakdown(filtered)
        st.divider()
        render_heatmap(filtered)
        st.divider()
        render_severity_by_zone(filtered)
        st.divider()
        render_ml_panel(filtered)
        st.divider()
        render_prediction_cards(filtered)
        st.divider()
        render_patterns(patterns)
        st.divider()
        render_detail_table(filtered)
        st.divider()
        render_spec_summary(specs_sum)


def render_breakdown(filtered: pd.DataFrame):
    st.subheader("Discrepancy Breakdown")
    col_sev, col_type = st.columns(2)

    with col_sev:
        sev_df = (
            filtered["severity"]
            .value_counts()
            .reindex(SEVERITY_ORDER)
            .dropna()
            .reset_index()
        )
        sev_df.columns = ["severity", "count"]
        fig = px.bar(
            sev_df, x="severity", y="count",
            color="severity",
            color_discrete_map=SEVERITY_COLOR,
            title="Count by Severity",
            labels={"count": "Discrepancies", "severity": ""},
            text="count",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, height=340, margin=dict(t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col_type:
        type_df = (
            filtered["discrepancy_type"]
            .value_counts()
            .head(12)
            .reset_index()
        )
        type_df.columns = ["type", "count"]
        fig = px.bar(
            type_df, x="count", y="type", orientation="h",
            title="Top Discrepancy Types",
            labels={"count": "Count", "type": ""},
            color="count",
            color_continuous_scale="OrRd",
            text="count",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            showlegend=False, height=340,
            yaxis={"categoryorder": "total ascending"},
            coloraxis_showscale=False,
            margin=dict(t=50, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)


def render_heatmap(filtered: pd.DataFrame):
    st.subheader("Zone × Discrepancy Type Heatmap")

    pivot = (
        filtered
        .groupby(["discrepancy_type", "zone"])
        .size()
        .reset_index(name="count")
        .pivot(index="discrepancy_type", columns="zone", values="count")
        .fillna(0)
        .astype(int)
    )

    if pivot.empty:
        st.info("No data for heatmap with current filters.")
        return

    fig = px.imshow(
        pivot,
        color_continuous_scale="YlOrRd",
        title="Discrepancy Count (rows = type, columns = zone)",
        labels={"color": "Count"},
        aspect="auto",
        text_auto=True,
    )
    fig.update_layout(height=420, margin=dict(t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)


def render_severity_by_zone(filtered: pd.DataFrame):
    st.subheader("Severity Distribution per Zone")

    zone_sev = (
        filtered
        .groupby(["zone", "severity"])
        .size()
        .reset_index(name="count")
    )
    zone_sev["severity"] = pd.Categorical(
        zone_sev["severity"], SEVERITY_ORDER, ordered=True
    )
    zone_sev = zone_sev.sort_values("severity")

    fig = px.bar(
        zone_sev, x="zone", y="count", color="severity",
        color_discrete_map=SEVERITY_COLOR,
        barmode="stack",
        title="Stacked Severity Count per Zone",
        labels={"count": "Discrepancies", "zone": "Zone", "severity": "Severity"},
        category_orders={"severity": SEVERITY_ORDER},
    )
    fig.update_layout(height=360, margin=dict(t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)


def render_ml_panel(filtered: pd.DataFrame):
    ml_df = filtered[filtered["ml_severity"].notna()].copy()
    if ml_df.empty:
        st.info("ML predictions not yet available — trigger the Airflow DAG first.")
        return

    st.subheader("ML Severity Predictions")

    ml_df["agreement"] = ml_df["severity"] == ml_df["ml_severity"]
    agreement_pct = ml_df["agreement"].mean() * 100
    avg_conf      = ml_df["ml_confidence"].mean() * 100
    low_conf      = int((ml_df["ml_confidence"] < 0.6).sum())

    c1, c2, c3 = st.columns(3)
    c1.metric("Rule / ML Agreement",  f"{agreement_pct:.1f}%")
    c2.metric("Avg Confidence",       f"{avg_conf:.1f}%")
    c3.metric("Low-confidence Flags", low_conf,
              help="Predictions with confidence < 60% — review manually",
              delta_color="inverse")

    col_conf, col_disc = st.columns(2)

    with col_conf:
        fig = px.histogram(
            ml_df, x="ml_confidence", nbins=20,
            title="Confidence Score Distribution",
            labels={"ml_confidence": "Confidence", "count": "Count"},
            color_discrete_sequence=["#1f77b4"],
        )
        fig.add_vline(x=0.6, line_dash="dash", line_color="red",
                      annotation_text="60% threshold")
        fig.update_layout(height=300, margin=dict(t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col_disc:
        disagree = ml_df[~ml_df["agreement"]]
        if not disagree.empty:
            disc_cnt = disagree["discrepancy_type"].value_counts().head(8).reset_index()
            disc_cnt.columns = ["type", "count"]
            fig = px.bar(
                disc_cnt, x="count", y="type", orientation="h",
                title="Types with Rule / ML Disagreement",
                labels={"count": "Disagreements", "type": ""},
                color_discrete_sequence=["#d62728"],
            )
            fig.update_layout(
                height=300, yaxis={"categoryorder": "total ascending"},
                margin=dict(t=50, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("No disagreements between rule-based and ML severity.")


_CARD_COLOR = {
    "CRITICAL": "red",
    "HIGH":     "orange",
    "MEDIUM":   "orange",
    "LOW":      "green",
}


def render_prediction_cards(filtered: pd.DataFrame):
    ml_df = filtered[filtered["ml_severity"].notna()].copy()
    if ml_df.empty:
        return

    st.subheader("ML Prediction Cards")
    st.caption(
        "Top predictions sorted by severity then confidence."
    )

    _ord = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    ml_df["_sev_ord"] = ml_df["ml_severity"].map(_ord).fillna(4)
    ml_df = ml_df.sort_values(
        ["_sev_ord", "ml_confidence"], ascending=[True, False]
    ).drop(columns=["_sev_ord"])

    cols = st.columns(3)
    for i, (_, row) in enumerate(ml_df.head(9).iterrows()):
        sev    = row.get("ml_severity", "—")
        conf   = row.get("ml_confidence")
        conf_s = f"{float(conf) * 100:.0f}%" if conf is not None else "—"
        ver    = _fmt_version(row.get("ml_model_version"))
        issue  = _fmt_disc_type(str(row.get("discrepancy_type", "")))
        color  = _CARD_COLOR.get(sev, "gray")

        with cols[i % 3]:
            with st.container(border=True):
                st.markdown(f"**Module:** {row.get('module_id', '—')}")
                st.markdown(f"**Zone:** {row.get('zone', '—')}")
                st.markdown(f"**Issue:** {issue}")
                st.markdown(f"**Severity:** :{color}[**{sev}**]")
                st.markdown(f"**Confidence:** {conf_s}")
                st.markdown(f"**Model:** {ver}")
                predicted_at = row.get("ml_predicted_at")
                if predicted_at is not None:
                    try:
                        ts = pd.Timestamp(predicted_at)
                        st.caption(f"Predicted {ts.strftime('%b %d, %Y %H:%M')}")
                    except Exception:
                        pass


def render_patterns(patterns: pd.DataFrame):
    if patterns.empty:
        return

    st.subheader("Recurring Patterns")
    st.caption("Patterns are zone × discrepancy-type combinations that appear repeatedly.")

    fig = px.scatter(
        patterns,
        x="zone", y="discrepancy_type",
        size="occurrence_count",
        color="avg_delta_pct",
        color_continuous_scale="RdYlGn_r",
        color_continuous_midpoint=0,
        title="Pattern Map — bubble size = frequency, colour = avg Δ%",
        labels={
            "occurrence_count": "Occurrences",
            "avg_delta_pct":    "Avg Δ%",
            "zone":             "Zone",
            "discrepancy_type": "Type",
        },
        size_max=50,
        hover_data={"avg_delta": True, "avg_delta_pct": True},
    )
    fig.update_layout(height=420, margin=dict(t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)


def render_detail_table(filtered: pd.DataFrame):
    st.subheader("Full Detail Table")

    cols = [
        "module_id", "zone", "discrepancy_type", "field_name",
        "planned_value", "field_value", "delta", "delta_pct",
        "severity", "ml_severity", "ml_confidence",
        "ml_model_version", "ml_predicted_at",
        "survey_date", "surveyor_id",
    ]
    display = filtered[[c for c in cols if c in filtered.columns]].copy()
    display["delta_pct"] = display["delta_pct"].round(1).astype(str) + "%"
    if "ml_confidence" in display.columns:
        display["ml_confidence"] = (
            (display["ml_confidence"] * 100).round(1).astype(str) + "%"
        )
    if "ml_model_version" in display.columns:
        display["ml_model_version"] = display["ml_model_version"].apply(_fmt_version)
    if "ml_predicted_at" in display.columns:
        display["ml_predicted_at"] = (
            pd.to_datetime(display["ml_predicted_at"], errors="coerce")
            .dt.strftime("%b %d %Y %H:%M")
            .fillna("—")
        )

    _SEV_STYLE = {
        "CRITICAL": "color: #dc2626; font-weight: 700",
        "HIGH":     "color: #ea580c; font-weight: 700",
        "MEDIUM":   "color: #ca8a04; font-weight: 700",
        "LOW":      "color: #16a34a; font-weight: 700",
    }

    sev_cols = [c for c in ["severity", "ml_severity"] if c in display.columns]
    styled = display.style.map(
        lambda v: _SEV_STYLE.get(str(v), ""),
        subset=sev_cols,
    )

    st.dataframe(styled, use_container_width=True, height=420)

    csv_bytes = display.to_csv(index=False).encode()
    st.download_button(
        "Download filtered CSV",
        data=csv_bytes,
        file_name="spx5_discrepancies_filtered.csv",
        mime="text/csv",
    )


def render_spec_summary(specs: pd.DataFrame):
    st.subheader("Facility Spec Summary by Zone")
    st.dataframe(specs, use_container_width=True, hide_index=True)


def main():
    st.title("SPX5 Discrepancy Dashboard")
    st.caption("Daily cross-reference: planned specifications vs field survey results")

    st.markdown("---")
    st.header("Step 1 — Upload Data")
    st.caption(
        "Upload the two CSV files exported from your survey system. "
        "Files are saved to the shared data directory and picked up by the pipeline."
    )
    render_section_upload()

    st.markdown("---")
    st.header("Step 2 — Run Pipeline")
    st.caption(
        "Trigger the cross-reference analysis. "
        "Both files must be on disk before running."
    )
    render_section_pipeline()

    st.markdown("---")
    st.header("Step 3 — Results")

    try:
        raw_disc  = load_discrepancies()
        patterns  = load_patterns()
        specs_sum = load_spec_summary()
    except Exception as exc:
        st.error(f"Database connection failed: {exc}")
        st.caption(
            "Ensure the stack is running: "
            "`docker compose up airflow-scheduler airflow-webserver dashboard`"
        )
        return

    if raw_disc.empty:
        st.info(
            "No results yet. "
            "Complete Steps 1 and 2 — results appear here once the pipeline finishes."
        )
        return

    filtered = apply_filters(raw_disc)

    render_section_results(raw_disc, filtered, patterns, specs_sum)


if __name__ == "__main__":
    main()
