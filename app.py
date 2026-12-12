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
    history["Service_Date"] = pd.to_datetime(history["Service_Date"], errors="coerce")
    history["Odometer_KM"] = pd.to_numeric(history["Odometer_KM"], errors="coerce")
    vehicles["Current_Odometer_KM"] = pd.to_numeric(
        vehicles["Current_Odometer_KM"], errors="coerce"
    )
    return vehicles, history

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
