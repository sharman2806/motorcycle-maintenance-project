import os
import ast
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
RULE_FILE = os.path.join(DATA_DIR, "fuzzy_rule_base.csv")
MEMBERSHIP_FILE = os.path.join(DATA_DIR, "membership_function_parameters.csv")

COMPONENTS = [
    "Engine Oil", "Gear Oil", "Air Filter", "Spark Plug",
    "Front Brake Pads", "Rear Brake Shoes / Pads",
    "Brake Fluid", "Coolant", "Battery", "Tyres"
]

USAGE_VALUES = {"Low": 10, "Medium": 50, "High": 90}
CONDITION_VALUES = {"Good": 10, "Moderate": 50, "Poor": 90}

@st.cache_data
def load_data():
    required = [VEHICLE_FILE, HISTORY_FILE, RULE_FILE, MEMBERSHIP_FILE]
    missing = [os.path.basename(p) for p in required if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Required dataset file(s) missing: " + ", ".join(missing)
        )

    vehicles = pd.read_csv(VEHICLE_FILE)
    history = pd.read_csv(HISTORY_FILE)
    rules_df = pd.read_csv(RULE_FILE)
    membership_df = pd.read_csv(MEMBERSHIP_FILE)
    history["Service_Date"] = pd.to_datetime(history["Service_Date"], errors="coerce")
    history["Odometer_KM"] = pd.to_numeric(history["Odometer_KM"], errors="coerce")
    vehicles["Current_Odometer_KM"] = pd.to_numeric(
        vehicles["Current_Odometer_KM"], errors="coerce"
    )
    return vehicles, history, rules_df, membership_df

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

def build_fuzzy_system(rules_df, membership_df):
    """Build the Mamdani FIS from the notebook-exported CSV files."""
    universe = np.arange(0, 101, 1)

    variables = {
        "Component Condition": ctrl.Antecedent(universe, "condition"),
        "Usage Severity": ctrl.Antecedent(universe, "usage"),
        "History Uncertainty": ctrl.Antecedent(universe, "history"),
        "Service Gap / Interval Ratio": ctrl.Antecedent(universe, "service_gap"),
        "Maintenance Priority": ctrl.Consequent(universe, "priority")
    }

    required_mf_cols = {"Variable", "Fuzzy Set", "Function Type", "Parameters"}
    if not required_mf_cols.issubset(membership_df.columns):
        raise ValueError(
            "membership_function_parameters.csv must contain: "
            + ", ".join(sorted(required_mf_cols))
        )

    for _, row in membership_df.iterrows():
        variable_name = str(row["Variable"]).strip()
        term_name = str(row["Fuzzy Set"]).strip().lower()
        function_type = str(row["Function Type"]).strip().lower()
        if variable_name not in variables:
            raise ValueError(f"Unknown fuzzy variable in membership CSV: {variable_name}")
        try:
            params = ast.literal_eval(str(row["Parameters"]))
            params = [float(value) for value in params]
        except Exception as exc:
            raise ValueError(
                f"Invalid membership parameters for {variable_name}/{term_name}: {row['Parameters']}"
            ) from exc

        if "trapezoidal" in function_type:
            membership = fuzz.trapmf(universe, params)
        elif "triangular" in function_type:
            membership = fuzz.trimf(universe, params)
        else:
            raise ValueError(f"Unsupported membership function type: {row['Function Type']}")

        variables[variable_name][term_name] = membership

    required_rule_cols = {
        "Component Condition", "Usage Severity", "History Uncertainty",
        "Service Gap Ratio", "Maintenance Priority"
    }
    if not required_rule_cols.issubset(rules_df.columns):
        raise ValueError(
            "fuzzy_rule_base.csv must contain: "
            + ", ".join(sorted(required_rule_cols))
        )

    fuzzy_rules = []
    for _, row in rules_df.iterrows():
        try:
            antecedent = (
                variables["Component Condition"][str(row["Component Condition"]).strip().lower()]
                & variables["Usage Severity"][str(row["Usage Severity"]).strip().lower()]
                & variables["History Uncertainty"][str(row["History Uncertainty"]).strip().lower()]
                & variables["Service Gap / Interval Ratio"][str(row["Service Gap Ratio"]).strip().lower()]
            )
            consequent = variables["Maintenance Priority"][
                str(row["Maintenance Priority"]).strip().lower()
            ]
            fuzzy_rules.append(ctrl.Rule(antecedent, consequent))
        except KeyError as exc:
            raise ValueError(f"Rule contains an unknown fuzzy term: {exc}") from exc

    if len(fuzzy_rules) != 81:
        raise ValueError(f"Expected 81 fuzzy rules, found {len(fuzzy_rules)}")

    return ctrl.ControlSystem(fuzzy_rules)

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
    vehicles, history, rules_df, membership_df = load_data()
    FUZZY_SYSTEM = build_fuzzy_system(rules_df, membership_df)
except Exception as exc:
    st.error(str(exc))
    st.stop()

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

# ---------------------------------------------------------------------
# Fleet-wide service-history overview
# ---------------------------------------------------------------------
st.header("Service History Overview")

vehicles["History_Status_Display"] = vehicles.apply(
    lambda row: classify_history(
        int(row.get("Available_Historical_Visits", 0)),
        int(row.get("Expected_Historical_Visits", 0))
    )[0],
    axis=1
)

status_counts = vehicles["History_Status_Display"].value_counts()
complete_count = int(status_counts.get("Complete", 0))
partial_count = int(status_counts.get("Partial", 0))
missing_count = int(status_counts.get("Missing", 0))

s1, s2, s3, s4 = st.columns(4)
s1.metric("Total Vehicles", len(vehicles))
s2.metric("Complete History", complete_count)
s3.metric("Partial History", partial_count)
s4.metric("Missing History", missing_count)

with st.expander("View vehicles by history status"):
    status_filter = st.selectbox(
        "Filter vehicles by history status",
        ["Partial", "Missing", "Complete"],
        key="fleet_history_filter"
    )
    filtered_vehicles = vehicles[
        vehicles["History_Status_Display"] == status_filter
    ][[
        "Vehicle_ID", "Vehicle_Model", "Available_Historical_Visits",
        "Expected_Historical_Visits", "History_Status_Display"
    ]].rename(columns={
        "Available_Historical_Visits": "Available Visits",
        "Expected_Historical_Visits": "Expected Visits",
        "History_Status_Display": "History Status"
    })
    st.dataframe(filtered_vehicles, use_container_width=True, hide_index=True)

st.divider()
st.header("1. Vehicle Details")
vehicle_ids = sorted(
    vehicles["Vehicle_ID"].dropna().astype(str).str.strip().str.upper().unique()
)

vehicle_search = st.text_input(
    "Type Vehicle ID",
    placeholder="Start typing, e.g. SYN_MH_002"
).strip().upper()

if not vehicle_search:
    st.info("Type a few characters of the Vehicle ID. Matching vehicles will appear below.")
    st.stop()

matching_vehicle_ids = [
    vehicle_id for vehicle_id in vehicle_ids
    if vehicle_search in vehicle_id
]

if not matching_vehicle_ids:
    st.warning("No matching Vehicle ID found. Check the characters and try again.")
    st.stop()

selected_vehicle_id = st.selectbox(
    "Select Matching Vehicle",
    matching_vehicle_ids,
    key="matching_vehicle_select"
)

vehicle = vehicles[
    vehicles["Vehicle_ID"].astype(str).str.strip().str.upper() == selected_vehicle_id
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

st.subheader("2. Service History")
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
st.header("3. Mechanic Component Inspection")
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
    st.header("4. Final Maintenance Priority Report")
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

