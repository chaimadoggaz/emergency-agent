# Demo

`scenarios/` = initial hospital state. `events/` = one change applied after the first cycle.

## Scenarios

| File | What it is |
|---|---|
| `three_patients_one_critical.json` | 3 patients: P1 critical cardiac, P2 fever, P3 abdominal pain. 2 doctors, 1 ICU bed. Resources run out after the first cycle. |
| `single_patient_deterioration.json` | 1 stable patient (P2), 1 doctor, 1 free ICU bed. Used to show a patient getting worse. |
| `full_hospital_12_patients.json` | 12 patients, 7 doctors, 14 beds, equipment and rooms, some unavailable. Full-load demo. |

## Events

An event only works with a scenario that contains the IDs it uses.

| Event | Use with | Expected result |
|---|---|---|
| `p2_vitals_deterioration.json` | `single_patient_deterioration` | ML Medium / DL Critical → P2 moved to ICU1 |
| `new_critical_patient_p4.json` | `three_patients_one_critical` | P4 critical but nothing free → stays unallocated |
| `p1_discharged.json` | `three_patients_one_critical`, `full_hospital_12_patients` | P1's doctor is freed and given to a waiting patient |
| `icu1_unavailable.json` | any | ICU1 removed; whoever holds it goes back to waiting |

Wrong pairs are rejected with a message, e.g. `p1_discharged` on `single_patient_deterioration` → "Patient inconnu : P1".

## Run

```bash
# CLI
python -m agent demo/scenarios/single_patient_deterioration.json --event demo/events/p2_vitals_deterioration.json

# UI: import a scenario, then Événements → Importer JSON (or fill a form)
streamlit run app.py
```

## Event format

```json
{"type": "VITALS_UPDATE", "time": 1, "payload": {"patient_id": "P2", "hr": 110, "bp": 95, "spo2": 91}}
```

| `type` | `payload` |
|---|---|
| `NEW_PATIENT` | `{"patient": {"id", "age", "hr", "bp", "spo2", "temp", "resp_rate"?, "symptoms"?, "vitals_history"?}}` |
| `VITALS_UPDATE` | `{"patient_id", "hr", "bp", "spo2", "temp"?, "resp_rate"?}` |
| `PATIENT_DISCHARGED` | `{"patient_id"}` |
| `RESOURCE_UNAVAILABLE` / `RESOURCE_AVAILABLE` | `{"resource": "ICU1"}` |

`time` must not be earlier than the current time. Accepted vitals: HR 20–250, BP 40–250, SpO2 50–100, temp 30–45, resp. rate 5–60, age 0–120.
