
import streamlit as st
import pandas as pd
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import os
import itertools

st.set_page_config(
    page_title="Motorcycle Maintenance Prioritization",
    page_icon="",
    layout="wide"
)

DATA_DIR = "."

# Load project datasets
@st.cache_data
def load_data():
    component_master = pd.read_csv(
        f"{DATA_DIR}/component_master.csv"
    )
    vehicle_map = pd.read_csv(
        f"{DATA_DIR}/component_vehicle_map.csv"
    )
    profiles = pd.read_csv(
        f"{DATA_DIR}/synthetic_vehicle_profiles.csv"
    )
    history = pd.read_csv(
        f"{DATA_DIR}/synthetic_service_history.csv"
    )
    rules_df = pd.read_csv(
        f"{DATA_DIR}/fuzzy_rule_base.csv"
    )
    return component_master, vehicle_map, profiles, history, rules_df

component_master, vehicle_map, profiles, history, rules_df = load_data()

# Build Mamdani Fuzzy Inference System
universe = np.arange(0, 101, 1)

condition = ctrl.Antecedent(universe, "condition")
usage = ctrl.Antecedent(universe, "usage")
history_input = ctrl.Antecedent(universe, "history")
priority = ctrl.Consequent(universe, "priority")

condition["good"] = fuzz.trapmf(universe, [0, 0, 20, 40])
condition["moderate"] = fuzz.trimf(universe, [25, 50, 75])
condition["poor"] = fuzz.trapmf(universe, [60, 80, 100, 100])

for variable in [usage, history_input, priority]:
    variable["low"] = fuzz.trapmf(universe, [0, 0, 20, 40])
    variable["medium"] = fuzz.trimf(universe, [25, 50, 75])
    variable["high"] = fuzz.trapmf(universe, [60, 80, 100, 100])

fuzzy_rules = []

for _, row in rules_df.iterrows():
    fuzzy_rules.append(
        ctrl.Rule(
            condition[row["Component Condition"].lower()]
            & usage[row["Usage Severity"].lower()]
            & history_input[row["History Uncertainty"].lower()],
            priority[row["Maintenance Priority"].lower()]
        )
    )

control_system = ctrl.ControlSystem(fuzzy_rules)

def calculate_priority(condition_value, usage_value, history_value):
    simulation = ctrl.ControlSystemSimulation(control_system)
    simulation.input["condition"] = condition_value
    simulation.input["usage"] = usage_value
    simulation.input["history"] = history_value
    simulation.compute()

    score = float(simulation.output["priority"])
    category = (
        "Low" if score < 40
        else "Medium" if score < 70
        else "High"
    )
    return round(score, 2), category

# Application interface


st.title("Motorcycle Maintenance Prioritization System")
st.caption(
    "A Fuzzy Logic-Based Approach for Motorcycle Maintenance "
    "Prioritization with Incomplete Service History"
)

st.divider()

st.header("1. Vehicle Registration")

model_list = sorted(
    profiles["Vehicle_Model"].dropna().unique().tolist()
)

selected_model = st.selectbox(
    "Select Motorcycle Model",
    model_list
)

odometer = st.number_input(
    "Current Odometer (KM)",
    min_value=0,
    max_value=300000,
    value=20000,
    step=500
)

usage_label = st.selectbox(
    "Usage Severity",
    ["Low", "Medium", "High"]
)

history_label = st.selectbox(
    "Service History Availability",
    ["Complete", "Partial", "Missing"]
)

usage_values = {"Low": 10, "Medium": 50, "High": 90}
history_values = {"Complete": 10, "Partial": 50, "Missing": 90}

usage_value = usage_values[usage_label]
history_value = history_values[history_label]

st.divider()

st.header("2. Actual Honda Dataset Evidence")

model_evidence = vehicle_map[
    vehicle_map["type_motor"].astype(str).str.upper().str.strip()
    == selected_model.upper().strip()
]

if not model_evidence.empty:
    st.success("Model-wise component evidence found in the Honda dataset.")
    st.dataframe(
        model_evidence[["Component", "Usage_Records", "Unique_Work_Orders"]],
        use_container_width=True
    )
else:
    st.warning(
        "No model-wise component evidence found. "
        "Overall Honda component evidence is shown for reference."
    )
    st.dataframe(component_master, use_container_width=True)

st.divider()

st.header("3. Mechanic Component Inspection")

components = [
    "Engine Oil",
    "Gear Oil",
    "Air Filter",
    "Spark Plug",
    "Front Brake Pads",
    "Rear Brake Shoes / Pads",
    "Brake Fluid",
    "Coolant",
    "Battery",
    "Tyres"
]

st.write(
    "Enter the current physical condition of each component "
    "based on mechanic inspection."
)

condition_values = {
    "Good": 10,
    "Moderate": 50,
    "Poor": 90
}

inspection_inputs = {}

for comp in components:
    inspection_inputs[comp] = st.selectbox(
        comp,
        ["Good", "Moderate", "Poor"],
        key=f"condition_{comp}"
    )

if st.button("Generate Maintenance Priority Report", type="primary"):

    results = []

    for comp in components:
        condition_label = inspection_inputs[comp]
        condition_value = condition_values[condition_label]

        score, category = calculate_priority(
            condition_value,
            usage_value,
            history_value
        )

        evidence = model_evidence[
            model_evidence["Component"] == comp
        ]

        records = (
            int(evidence["Usage_Records"].sum())
            if not evidence.empty else 0
        )

        results.append({
            "Component": comp,
            "Honda Dataset Records": records,
            "Current Condition": condition_label,
            "Priority Score": score,
            "Priority Category": category
        })

    report = pd.DataFrame(results).sort_values(
        "Priority Score",
        ascending=False
    ).reset_index(drop=True)

    st.divider()
    st.header("4. Final Maintenance Priority Report")

    st.write("Vehicle Model:", selected_model)
    st.write("Odometer:", f"{odometer:,} KM")
    st.write("Usage Severity:", usage_label)
    st.write("History Availability:", history_label)

    st.dataframe(report, use_container_width=True)

    st.subheader("Priority Score Visualisation")

    chart_data = report.set_index("Component")[["Priority Score"]]
    st.bar_chart(chart_data)

    csv = report.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Maintenance Report",
        data=csv,
        file_name="maintenance_priority_report.csv",
        mime="text/csv"
    )

    st.info(
        "This system provides decision support. "
        "Final maintenance decisions must be made by the mechanic "
        "after physical inspection."
    )
