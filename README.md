# Motorcycle Maintenance Prioritization System

A student project that uses a **4-input Mamdani Fuzzy Inference System
(FIS)** to assign a maintenance priority score to motorcycle components.

The application combines vehicle usage, service-history availability,
service-gap information, and a mechanic's physical inspection.

## Project Features

-   Select a motorcycle using its Vehicle ID.
-   View the vehicle profile and available synthetic service history.
-   Calculate service-history coverage.
-   Display supporting component-level evidence from the actual Honda
    workshop dataset, when the evidence CSV is provided.
-   Let a mechanic select the condition of each component.
-   Calculate a priority score from 0 to 100 for each component.
-   Display component-wise priority and service-gap charts.
-   Download the generated maintenance report as a CSV file.

## Fuzzy Logic Model

The system uses one Mamdani FIS with four inputs:

1.  **Component Condition:** Good, Moderate, Poor
2.  **Usage Severity:** Low, Medium, High
3.  **History Uncertainty:** Low, Medium, High
4.  **Service Gap / Interval Ratio:** Low, Medium, High

The output is a **Maintenance Priority Score (0--100)**, grouped into
Low, Medium, or High priority.

Each input has three linguistic terms, giving the rule base:

`3 × 3 × 3 × 3 = 81 rules`

The membership functions and rules are manually designed for this
prototype. They are not trained from labelled failure data.

## Repository Files

Keep `app.py`, `requirements.txt`, and the required CSV files together
in the repository root.

  ---------------------------------------------------------------------------------------
  File                                                Purpose
  --------------------------------------------------- -----------------------------------
  `app.py`                                            Streamlit application and fuzzy
                                                      inference logic

  `requirements.txt`                                  Python package dependencies

  `Motorcycle_Vehicle_Master_Synthetic_500.csv`       500 synthetic motorcycle profiles

  `Motorcycle_Service_History_Synthetic_3000.csv`     3,000 synthetic service-history
                                                      records

  `actual_component_evidence.csv`                     Optional summary evidence from the
                                                      actual Honda workshop data

  `component_vehicle_map.csv`                         Optional model-wise component
                                                      evidence for the selected vehicle
                                                      model

  `motorcycle_maintenance_dataset.csv`                Optional maintenance reference
                                                      data; verify applicability before
                                                      use

  `SC_Mini_Project_Hybrid_4Input_FIS_Cleaned.ipynb`   Optional notebook containing the
                                                      project workflow
  ---------------------------------------------------------------------------------------

The two synthetic CSV files are required by the application. The other
three evidence/reference CSV files are optional. If
`component_vehicle_map.csv` is absent, the app can show the overall
actual component evidence when `actual_component_evidence.csv` is
available.

## Run Locally

### 1. Clone the repository

``` bash
git clone <YOUR-GITHUB-REPOSITORY-URL>
cd <YOUR-REPOSITORY-FOLDER>
```

### 2. Install dependencies

``` bash
pip install -r requirements.txt
```

### 3. Check the required files

Make sure these files are in the same folder as `app.py`:

-   `Motorcycle_Vehicle_Master_Synthetic_500.csv`
-   `Motorcycle_Service_History_Synthetic_3000.csv`

### 4. Start the application

``` bash
streamlit run app.py
```

Streamlit will display a local URL in the terminal. Open that URL in
your browser.

## Deploy on Streamlit Community Cloud

1.  Push the project files to a GitHub repository.
2.  Open Streamlit Community Cloud.
3.  Connect your GitHub account and select the repository.
4.  Choose `app.py` as the main file.
5.  Deploy the application.

Keep the two required synthetic CSV files in the repository root
alongside `app.py`.

## Data Sources and Limitations

-   The actual Honda workshop dataset contains work-order identifiers,
    not a persistent motorcycle identifier. It therefore cannot
    reconstruct an individual motorcycle's complete service history.
-   The 500 vehicle profiles and 3,000 service records are synthetic
    demonstration data. They are not real customer or vehicle records.
-   Synthetic service intervals are illustrative assumptions, not
    verified manufacturer-recommended schedules.
-   Actual Honda component counts represent workshop records. They
    should not be interpreted as component failure counts, unique
    motorcycles, or failure probabilities.
-   The history completeness labels are calculated from generated
    expected and available visit counts.
-   The FIS rules and membership functions are manually specified. The
    system has not been trained or validated against labelled real-world
    failure outcomes.
-   The priority score is a decision-support output. It is not a failure
    probability, diagnosis, or prediction of the exact date a component
    will fail.
-   Always use a mechanic's inspection and the correct manufacturer
    service schedule before making real maintenance decisions.

## Project Objective

The objective is to demonstrate how fuzzy logic can support
component-wise motorcycle maintenance prioritization when service
history is incomplete or uncertain.
