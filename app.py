import os
import itertools
import numpy as np
import pandas as pd
import streamlit as st
import skfuzzy as fuzz
from skfuzzy import control as ctrl

st.set_page_config(page_title="Motorcycle Maintenance Prioritization", page_icon="", layout="wide")

# ---------------------------------------------------------------------
# Paths and data loading
# Keep these CSV files in the same GitHub repository as app.py.
# ---------------------------------------------------------------------
DATA_DIR = os.path.dirname(os.path.abspath(__file__))

VEHICLE_FILE = os.path.join(DATA_DIR, "Motorcycle_Vehicle_Master_Synthetic_500.csv")
HISTORY_FILE = os.path.join(DATA_DIR, "Motorcycle_Service_History_Synthetic_3000.csv")
ACTUAL_EVIDENCE_FILE = os.path.join(DATA_DIR, "actual_component_evidence.csv")
MODEL_MAP_FILE = os.path.join(DATA_DIR, "component_vehicle_map.csv")
MAINTENANCE_REFERENCE_FILE = os.path.join(DATA_DIR, "motorcycle_maintenance_dataset.csv")

COMPONENTS = [
    "Engine Oil", "Gear Oil", "Air Filter", "Spark Plug",
    "Front Brake Pads", "Rear Brake Shoes / Pads",
    "Brake Fluid", "Coolant", "Battery", "Tyres"
]

USAGE_VALUES = {"Low": 10, "Medium": 50, "High": 90}
CONDITION_VALUES = {"Good": 10, "Moderate": 50, "Poor": 90}

@st.cache_data
def load_data():
    required = [VEHICLE_FILE, HISTORY_FILE]
    missing = [os.path.basename(p) for p in required if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Required dataset file(s) missing: " + ", ".join(missing)
        )

    vehicles = pd.read_csv(VEHICLE_FILE)
    history = pd.read_csv(HISTORY_FILE)
    actual_evidence = (
        pd.read_csv(ACTUAL_EVIDENCE_FILE)
        if os.path.exists(ACTUAL_EVIDENCE_FILE) else pd.DataFrame()
    )
    model_map = (
        pd.read_csv(MODEL_MAP_FILE)
        if os.path.exists(MODEL_MAP_FILE) else pd.DataFrame()
    )
    maintenance_ref = (
        pd.read_csv(MAINTENANCE_REFERENCE_FILE)
        if os.path.exists(MAINTENANCE_REFERENCE_FILE) else pd.DataFrame()
    )

    history["Service_Date"] = pd.to_datetime(history["Service_Date"], errors="coerce")
    history["Odometer_KM"] = pd.to_numeric(history["Odometer_KM"], errors="coerce")
    vehicles["Current_Odometer_KM"] = pd.to_numeric(
        vehicles["Current_Odometer_KM"], errors="coerce"
    )
    return vehicles, history, actual_evidence, model_map, maintenance_ref

# ---------------------------------------------------------------------
# Automatic history classification
# Coverage is computed from available vs expected visits, not selected
# manually by the app user. Thresholds are prototype assumptions.
# ---------------------------------------------------------------------
def classify_history(available_visits, expected_visits):
    if pd.isna(expected_visits) or expected_visits <= 0 or available_visits <= 0:
        return "Missing", 90, 0.0
    coverage = min(available_visits / expected_visits, 1.0)
    if coverage >= 0.90:
        return "Complete", 10, coverage
    return "Partial", 50, coverage

def build_fuzzy_system():
    universe = np.arange(0, 101, 1)

    condition = ctrl.Antecedent(universe, "condition")
    usage = ctrl.Antecedent(universe, "usage")
    history_uncertainty = ctrl.Antecedent(universe, "history")
    service_gap = ctrl.Antecedent(universe, "service_gap")
    priority = ctrl.Consequent(universe, "priority")

    low_mf = fuzz.trapmf(universe, [0, 0, 20, 40])
    medium_mf = fuzz.trimf(universe, [25, 50, 75])
    high_mf = fuzz.trapmf(universe, [60, 80, 100, 100])

    condition["good"] = low_mf
    condition["moderate"] = medium_mf
    condition["poor"] = high_mf

    for variable in [usage, history_uncertainty, service_gap, priority]:
        variable["low"] = low_mf
        variable["medium"] = medium_mf
        variable["high"] = high_mf

    # 81 rules: 3 terms for each of the 4 inputs.
    # This is a transparent expert-designed policy, not a learned rule base.
    rules = []
    terms = ["low", "medium", "high"]
    for c, u, h, g in itertools.product(terms, repeat=4):
        if c == "high":  # Poor component condition
            result = "high"
        elif c == "medium":  # Moderate condition
            result = "high" if (u == "high" or h == "high" or g == "high") else "medium"
        else:  # Good condition
            result = "medium" if (u == "high" or h == "high" or g == "high") else "low"

        rules.append(
            ctrl.Rule(
                condition[c] & usage[u] & history_uncertainty[h] & service_gap[g],
                priority[result]
            )
        )

    system = ctrl.ControlSystem(rules)
    return system

FUZZY_SYSTEM = build_fuzzy_system()

def calculate_priority(condition_value, usage_value, history_value, gap_value):
    simulation = ctrl.ControlSystemSimulation(FUZZY_SYSTEM)
    simulation.input["condition"] = float(condition_value)
    simulation.input["usage"] = float(usage_value)
    simulation.input["history"] = float(history_value)
    simulation.input["service_gap"] = float(gap_value)
    simulation.compute()

    score = float(simulation.output["priority"])
    category = "Low" if score < 40 else "Medium" if score < 70 else "High"
    return round(score, 2), category

def get_component_history(vehicle_history, component, current_odo):
    rows = vehicle_history[
        vehicle_history["Component"].astype(str).str.strip() == component
    ].copy()
    rows = rows.dropna(subset=["Odometer_KM"]).sort_values(
        ["Service_Date", "Odometer_KM"]
    )

    if rows.empty:
        return {
            "last_service_km": None,
            "last_service_date": None,
            "event_count": 0,
            "history_uncertainty": 90,
            "history_label": "No component record",
            "interval_km": None,
            "gap_km": None,
            "gap_ratio": 100
        }

    latest = rows.iloc[-1]
    last_km = float(latest["Odometer_KM"])
    gap_km = max(float(current_odo) - last_km, 0.0)
    interval = pd.to_numeric(
        pd.Series([latest.get("Recommended_Interval_KM_Reference")]),
        errors="coerce"
    ).iloc[0]

    # Ratio is converted to a 0-100 fuzzy input:
    # 0% of interval -> 0; 100% -> 50; 200% or more -> 100.
    if pd.isna(interval) or interval <= 0:
        gap_ratio = 50  # neutral fallback when no interval reference exists
    else:
        gap_ratio = min((gap_km / float(interval)) * 50.0, 100.0)

    return {
        "last_service_km": int(last_km),
        "last_service_date": (
            latest["Service_Date"].date().isoformat()
            if pd.notna(latest["Service_Date"]) else "Unknown"
        ),
        "event_count": int(len(rows)),
        "history_uncertainty": None,  # assigned using vehicle-level coverage below
        "history_label": None,
        "interval_km": int(interval) if pd.notna(interval) else None,
        "gap_km": int(gap_km),
        "gap_ratio": round(gap_ratio, 2)
    }

# ---------------------------------------------------------------------
# Streamlit interface
# ---------------------------------------------------------------------
st.title("Motorcycle Maintenance Prioritization System")
st.caption(
    "A Fuzzy Logic-Based Approach for Motorcycle Maintenance "
    "Prioritization with Incomplete Service History"
)

try:
    vehicles, history, actual_evidence, model_map, maintenance_ref = load_data()
except Exception as exc:
    st.error(str(exc))
    st.stop()

st.header("1. Vehicle Identification")
vehicle_ids = sorted(vehicles["Vehicle_ID"].dropna().astype(str).unique())
selected_vehicle_id = st.selectbox("Enter / Select Vehicle ID", vehicle_ids)

vehicle = vehicles[
    vehicles["Vehicle_ID"].astype(str) == selected_vehicle_id
].iloc[0]

col1, col2, col3 = st.columns(3)
col1.metric("Vehicle Model", str(vehicle["Vehicle_Model"]))
col2.metric("Purchase Date", str(vehicle["Purchase_Date"]))
saved_odo = int(vehicle["Current_Odometer_KM"])
col3.metric("Registered Odometer", f"{saved_odo:,} km")

current_odo = st.number_input(
    "Current Odometer Reading (KM)",
    min_value=0,
    max_value=300000,
    value=saved_odo,
    step=500,
    help="The saved value is prefilled. Update it to the motorcycle's current meter reading."
)
if current_odo < saved_odo:
    st.warning("Current odometer is lower than the saved vehicle profile reading. Please verify the entry.")

vehicle_history = history[
    history["Vehicle_ID"].astype(str) == selected_vehicle_id
].copy()

available_visits = int(vehicle.get("Available_Historical_Visits", len(vehicle_history)))
expected_visits = int(vehicle.get("Expected_Historical_Visits", 0))
history_label, vehicle_history_uncertainty, coverage = classify_history(
    available_visits, expected_visits
)

st.subheader("2. Automatically Retrieved Service History")
h1, h2, h3 = st.columns(3)
h1.metric("History Status", history_label)
h2.metric("Available Visits", f"{available_visits} / {expected_visits}")
h3.metric("History Coverage", f"{coverage * 100:.0f}%")

if not vehicle_history.empty:
    st.dataframe(
        vehicle_history.sort_values("Service_Date", ascending=False),
        use_container_width=True,
        hide_index=True
    )
else:
    st.info("No service-history records are available for this vehicle.")

usage_label = st.selectbox("Usage Severity", ["Low", "Medium", "High"], index=1)
usage_value = USAGE_VALUES[usage_label]

st.divider()
st.header("3. Actual Honda Dataset Evidence")

if not model_map.empty and "type_motor" in model_map.columns:
    model_evidence = model_map[
        model_map["type_motor"].astype(str).str.upper().str.strip()
        == str(vehicle["Vehicle_Model"]).upper().strip()
    ]
else:
    model_evidence = pd.DataFrame()

if not model_evidence.empty:
    st.success("Actual Honda model-wise component evidence found.")
    show_cols = [c for c in ["Component", "Usage_Records", "Unique_Work_Orders"] if c in model_evidence.columns]
    st.dataframe(model_evidence[show_cols], use_container_width=True, hide_index=True)
elif not actual_evidence.empty:
    st.info(
        "Model-wise actual evidence file is not available for this deployment. "
        "Showing overall Honda component evidence instead."
    )
    st.dataframe(actual_evidence, use_container_width=True, hide_index=True)
else:
    st.warning(
        "Actual Honda evidence CSV was not found. The vehicle workflow can still run, "
        "but upload actual_component_evidence.csv to show real dataset-level evidence."
    )

st.divider()
st.header("4. Mechanic Component Inspection")
st.write("Select the observed physical condition of each component.")

inspection_inputs = {}
cols = st.columns(2)
for idx, comp in enumerate(COMPONENTS):
    with cols[idx % 2]:
        inspection_inputs[comp] = st.selectbox(
            comp,
            ["Good", "Moderate", "Poor"],
            index=1,
            key=f"inspection_{comp}"
        )

if st.button("Generate Maintenance Priority Report", type="primary"):
    report_rows = []

    for comp in COMPONENTS:
        detail = get_component_history(vehicle_history, comp, current_odo)

        # No component-specific service record means history is uncertain.
        # Otherwise use the automatically calculated vehicle record coverage.
        if detail["event_count"] == 0:
            history_value = 90
            component_history_label = "No component record"
        else:
            history_value = vehicle_history_uncertainty
            component_history_label = history_label

        score, category = calculate_priority(
            CONDITION_VALUES[inspection_inputs[comp]],
            USAGE_VALUES[usage_label],
            history_value,
            detail["gap_ratio"]
        )

        report_rows.append({
            "Component": comp,
            "Last Service KM": detail["last_service_km"],
            "Last Service Date": detail["last_service_date"],
            "Service Events": detail["event_count"],
            "History Status": component_history_label,
            "Current KM": int(current_odo),
            "Distance Since Last Service KM": detail["gap_km"],
            "Reference Interval KM": detail["interval_km"],
            "Service Gap Ratio (0-100)": detail["gap_ratio"],
            "Condition": inspection_inputs[comp],
            "Usage Severity": usage_label,
            "History Uncertainty (0-100)": history_value,
            "Priority Score": score,
            "Priority Category": category
        })

    report = pd.DataFrame(report_rows).sort_values(
        "Priority Score", ascending=False
    ).reset_index(drop=True)

    st.divider()
    st.header("5. Final Maintenance Priority Report")
    st.write(f"**Vehicle ID:** {selected_vehicle_id}")
    st.write(f"**Model:** {vehicle['Vehicle_Model']}")
    st.write(f"**Current Odometer:** {current_odo:,} KM")
    st.write(f"**Overall Service History:** {history_label}")

    st.dataframe(report, use_container_width=True, hide_index=True)
    st.subheader("Component-wise Maintenance Priority")
    st.bar_chart(report.set_index("Component")[["Priority Score"]])

    st.subheader("Service Gap")
    st.bar_chart(report.set_index("Component")[["Distance Since Last Service KM"]])

    csv = report.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Maintenance Report",
        data=csv,
        file_name=f"maintenance_report_{selected_vehicle_id}.csv",
        mime="text/csv"
    )

    st.warning(
        "Prototype limitation: vehicle and service records are synthetic. "
        "History coverage labels are derived from the generated expected/available visit counts. "
        "The service interval values are illustrative assumptions, not verified manufacturer schedules. "
        "Use mechanic inspection and verified service schedules before real maintenance decisions."
    )
