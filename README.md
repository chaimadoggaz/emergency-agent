# AI Agent for Hospital Emergency Departments

A university project building an integrated AI agent for managing hospital
emergency departments. The system runs on simulated data to support
decision-making and is not a real medical diagnostic tool.

## Project layout

```text
emergency-agent/
├── README.md
├── requirements.txt
├── contracts.md
├── .gitignore
├── data/                 # ML/DL training data
│   ├── labeled_data_for_ml/
│   ├── tabular/
│   └── timeseries/
├── environment/          # M1: data model, state, events
├── logic/                # M2: knowledge base, unification, resolution
├── ml/                   # M3: Machine Learning
├── dl/                   # M4: Deep Learning
├── search/               # M5: search
├── planning/             # M5: planner
├── agent/                # M1: integration and main loop
├── tests/
├── demo/                 # Demo inputs
│   ├── scenarios/        # Initial hospital states
│   └── events/           # JSON events for the CLI (--event)
└── report/
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
# Windows:
# .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the minimal interface

From the project root:

```bash
python -m agent demo/scenarios/three_patients_one_critical.json
```

To apply a JSON event after the scenario is loaded:

```bash
python -m agent demo/scenarios/three_patients_one_critical.json --event demo/events/new_critical_patient_p4.json
```

The scenarios, the events that work with them, and their format are described
in [demo/README.md](demo/README.md). In the UI, an event is entered from
**Events** (forms or the **Import JSON** tab).

## Visual interface

The Streamlit interface accepts any `.json` file that follows the format
described in [contracts.md](contracts.md), not only the scenarios shipped in
`demo/scenarios/`.

```bash
streamlit run app.py
```

To try scenario C in the UI, import
`demo/scenarios/single_patient_deterioration.json`, open **Events**, choose
**Vital signs** for `P2`, then enter HR `110`, BP `95` and SpO2 `91`. The new
plan should transfer P2 to `ICU1`.

With `full_hospital_12_patients.json`, the resources from the initial cycle are
all occupied or unavailable. To get a new allocation after P2 deteriorates,
apply the following in order, going back to **Events** between each action:

1. **Vital signs**: P2, HR `110`, BP `95`, SpO2 `91`.
2. **Resource available**: category **Beds**, resource `ICU2`.
3. **Discharge**: P12, which frees doctor D3.

The agent can then execute the new plan and assign P2 to D3 and ICU2.
If you want to use D7 instead, first make ICU2 available, then D7.
If D7 has already been assigned to P3, make ICU2 available and then discharge
P3: this frees D7 and lets P2, which has priority and can now be allocated,
receive D7 and ICU2.
