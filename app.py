"""Streamlit interface for the emergency department agent, split into short views."""

import hashlib
import json
from html import escape
from typing import Any, Dict

import streamlit as st

from agent.agent import Agent
from environment.events import detect_changes
from environment.loader import load_scenario_data
from ml.predict import RANGES


SYMPTOMS = [
    "ChestPain",
    "ShortnessOfBreath",
    "Fever",
    "AbdominalPain",
    "Headache",
    "Dizziness",
    "Trauma",
]

EVENT_LABELS = {
    "NEW_PATIENT": "Patient arrival",
    "RESOURCE_UNAVAILABLE": "Resource unavailable",
    "RESOURCE_AVAILABLE": "Resource available",
    "VITALS_UPDATE": "Vital signs update",
    "PATIENT_DISCHARGED": "Patient discharge",
}

CHANGE_LABELS = {
    "patients_changed": "patient list changed",
    "patient_status_changed": "a patient's status changed",
    "patient_monitoring_changed": "a patient's monitoring changed",
    "vitals_updated": "a patient's vital signs changed",
    "resources_changed": "resource list changed",
    "resource_availability_changed": "a resource's availability changed",
    "assignments_changed": "assignments changed",
    "time_changed": "simulation time advanced",
}

RISK_LEVELS = ("Critical", "High", "Medium", "Low")

NAV_STEPS = [
    "Overview",
    "Patients",
    "Resources",
    "Reasoning",
    "Decision",
    "Events",
]


def _apply_app_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --navy: #13293d;
            --teal: #0b7a75;
            --teal-dark: #08615d;
            --teal-soft: #e8f4f3;
            --ink: #1f3346;
            --muted: #627589;
            --line: #e1e8ee;
            --surface: #ffffff;
            --canvas: #f5f7fa;
        }
        #MainMenu, footer { visibility: hidden; }
        [data-testid="stAppViewContainer"] {
            background: var(--canvas);
            color: var(--ink);
        }
        [data-testid="stHeader"] {
            background: rgba(245, 247, 250, 0.9);
        }
        .block-container {
            max-width: 1360px;
            padding-top: 1.6rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3 {
            color: var(--navy);
            letter-spacing: -0.015em;
        }
        h3 {
            margin-top: 0.6rem;
            font-size: 1.15rem;
            font-weight: 700;
        }
        [data-testid="stCaptionContainer"] {
            color: var(--muted);
        }
        .app-hero {
            display: flex;
            align-items: center;
            gap: 1rem;
            margin: 0 0 1rem;
            padding: 1.3rem 1.6rem;
            border-radius: 14px;
            background: linear-gradient(115deg, #13293d 0%, #154a5c 60%, #0b7a75 100%);
            color: white;
        }
        .app-hero-icon {
            display: grid;
            flex: 0 0 46px;
            width: 46px;
            height: 46px;
            place-items: center;
            border: 1px solid rgba(255, 255, 255, 0.22);
            border-radius: 12px;
            background: rgba(255, 255, 255, 0.1);
        }
        .app-hero-icon svg { width: 22px; height: 22px; }
        .app-hero-copy { flex: 1; }
        .app-hero-kicker {
            margin: 0 0 0.2rem;
            color: #a9dcd6;
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }
        .app-hero h1 {
            margin: 0;
            padding: 0;
            color: white;
            font-size: clamp(1.35rem, 2.6vw, 1.85rem);
            line-height: 1.2;
        }
        .app-hero-copy p {
            margin: 0.3rem 0 0;
            color: #d6e6ec;
            font-size: 0.9rem;
        }
        .scenario-strip {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem 1.5rem;
            margin: 0.2rem 0 0.9rem;
            padding: 0.65rem 1rem;
            border: 1px solid var(--line);
            border-radius: 10px;
            background: var(--surface);
            color: var(--muted);
            font-size: 0.86rem;
        }
        .scenario-strip strong { color: var(--ink); font-weight: 650; }
        .scenario-live {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            color: #0b7a5c;
            font-weight: 650;
        }
        .scenario-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #1f9f73;
            box-shadow: 0 0 0 3px #dcf2e8;
        }
        .section-label {
            margin: 1.4rem 0 0.55rem;
            color: var(--muted);
            font-size: 0.72rem;
            font-weight: 750;
            letter-spacing: 0.09em;
            text-transform: uppercase;
        }
        /* Navigation: horizontal radio rendered as a segmented control */
        div[role="radiogroup"]:has(> label) {
            gap: 0.25rem;
            padding: 0.25rem;
            border: 1px solid var(--line);
            border-radius: 11px;
            background: var(--surface);
            width: fit-content;
            max-width: 100%;
            flex-wrap: wrap;
        }
        div[role="radiogroup"] > label {
            margin: 0 !important;
            padding: 0.4rem 0.95rem;
            border-radius: 8px;
            cursor: pointer;
            transition: background 120ms ease;
        }
        div[role="radiogroup"] > label > div:first-child { display: none; }
        div[role="radiogroup"] > label p {
            color: var(--muted);
            font-size: 0.9rem;
            font-weight: 600;
        }
        div[role="radiogroup"] > label:hover { background: var(--teal-soft); }
        div[role="radiogroup"] > label:has(input:checked) {
            background: var(--teal);
        }
        div[role="radiogroup"] > label:has(input:checked) p { color: white; }
        [data-testid="stMetric"] {
            min-height: 96px;
            padding: 0.9rem 1rem;
            border: 1px solid var(--line);
            border-radius: 12px;
            background: var(--surface);
        }
        [data-testid="stMetricLabel"] p {
            color: var(--muted);
            font-size: 0.82rem;
            font-weight: 600;
        }
        [data-testid="stMetricValue"] {
            color: var(--navy);
            font-size: 1.65rem;
            font-weight: 700;
        }
        .risk-card {
            min-height: 108px;
            padding: 0.9rem 1rem;
            border: 1px solid var(--line);
            border-left: 4px solid var(--risk);
            border-radius: 12px;
            background: var(--surface);
        }
        .risk-critical { --risk: #c0392b; --risk-bg: #fdeeec; }
        .risk-high { --risk: #c96a00; --risk-bg: #fdf3e6; }
        .risk-medium { --risk: #3570b0; --risk-bg: #ecf3fc; }
        .risk-low { --risk: #23805a; --risk-bg: #ebf6f0; }
        .risk-heading {
            color: var(--risk);
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }
        .risk-count {
            margin-top: 0.3rem;
            color: var(--navy);
            font-size: 1.85rem;
            font-weight: 750;
            line-height: 1.15;
        }
        .risk-note {
            margin-top: 0.15rem;
            color: var(--muted);
            font-size: 0.78rem;
        }
        .queue-summary {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem 0.8rem;
            margin: 0.1rem 0 0.8rem;
            color: var(--muted);
            font-size: 0.86rem;
        }
        .queue-count {
            display: inline-flex;
            align-items: center;
            min-height: 26px;
            padding: 0.15rem 0.65rem;
            border-radius: 999px;
            background: var(--teal-soft);
            color: var(--teal-dark);
            font-weight: 700;
        }
        .queue-card {
            margin: 0 0 0.6rem;
            padding: 0.7rem 0.8rem;
            border: 1px solid var(--line);
            border-left: 4px solid var(--risk);
            border-radius: 12px;
            background: var(--surface);
        }
        .queue-card-header {
            display: flex;
            align-items: center;
            gap: 0.55rem;
        }
        .queue-rank {
            display: grid;
            flex: 0 0 26px;
            width: 26px;
            height: 26px;
            place-items: center;
            border-radius: 7px;
            background: var(--risk-bg);
            color: var(--risk);
            font-size: 0.72rem;
            font-weight: 800;
        }
        .queue-patient {
            display: flex;
            flex: 1;
            min-width: 0;
            align-items: baseline;
            gap: 0.5rem;
        }
        .queue-patient-id {
            color: var(--navy);
            font-size: 0.98rem;
            font-weight: 750;
        }
        .queue-risk {
            padding: 0.05rem 0.45rem;
            border-radius: 999px;
            background: var(--risk-bg);
            color: var(--risk);
            font-size: 0.7rem;
            font-weight: 700;
            white-space: nowrap;
        }
        .queue-priority {
            color: var(--muted);
            font-size: 0.75rem;
            font-weight: 650;
            white-space: nowrap;
        }
        .queue-priority strong { color: var(--ink); }
        .queue-section-label {
            margin: 0.55rem 0 0.25rem;
            color: var(--muted);
            font-size: 0.66rem;
            font-weight: 750;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        .queue-needs, .queue-assigned {
            display: flex;
            flex-wrap: wrap;
            gap: 0.3rem;
            margin: 0;
            padding: 0;
            list-style: none;
        }
        .queue-need, .queue-resource {
            display: inline-flex;
            align-items: center;
            margin: 0;
            padding: 0.2rem 0.45rem;
            border: 1px solid #efdcbc;
            border-radius: 6px;
            background: #fffaf1;
            color: #7a521a;
            font-size: 0.72rem;
            line-height: 1.25;
        }
        .queue-resource {
            border-color: #cfe6dc;
            background: #f0f8f4;
            color: #22634b;
        }
        .queue-complete {
            margin: 0;
            padding: 0.25rem 0.5rem;
            border: 1px solid #cfe6dc;
            border-radius: 6px;
            background: #f0f8f4;
            color: #22634b;
            font-size: 0.74rem;
            font-weight: 600;
        }
        [data-testid="stDataFrame"] {
            overflow: hidden;
            border: 1px solid var(--line);
            border-radius: 12px;
            background: white;
        }
        [data-testid="stTabs"] button[role="tab"] p {
            color: var(--muted);
            font-weight: 600;
        }
        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] p {
            color: var(--teal);
        }
        [data-testid="stFileUploader"] section {
            border: 1px dashed #a7bfc8;
            border-radius: 12px;
            background: var(--surface);
        }
        [data-testid="stExpander"] details {
            border-color: var(--line);
            border-radius: 12px;
            background: var(--surface);
        }
        [data-testid="stCode"] pre, .stCodeBlock pre {
            border: 1px solid var(--line);
            border-radius: 10px;
        }
        .stButton > button,
        [data-testid="stFormSubmitButton"] > button {
            border: 0;
            border-radius: 9px;
            background: var(--teal);
            color: white;
            font-weight: 650;
            transition: background 120ms ease;
        }
        .stButton > button:hover,
        [data-testid="stFormSubmitButton"] > button:hover,
        .stButton > button:focus,
        [data-testid="stFormSubmitButton"] > button:focus {
            border: 0;
            background: var(--teal-dark);
            color: white;
        }
        .app-footer {
            margin-top: 2.5rem;
            padding-top: 0.9rem;
            border-top: 1px solid var(--line);
            color: var(--muted);
            font-size: 0.78rem;
        }
        @media (max-width: 700px) {
            .app-hero { align-items: flex-start; padding: 1.1rem; }
            .app-hero-icon { flex-basis: 40px; width: 40px; height: 40px; }
            .app-hero p { font-size: 0.84rem; }
            .block-container { padding-top: 1rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _section_label(text: str) -> None:
    st.markdown(
        f'<div class="section-label">{escape(text)}</div>',
        unsafe_allow_html=True,
    )


def _event_description(event: dict, old_state: Any, new_state: Any) -> str:
    """Describes the state values changed by the event."""
    event_type = event["type"]
    payload = event["payload"]
    if event_type == "NEW_PATIENT":
        patient = new_state.patients[payload["patient"]["id"]]
        return (
            f"Patient {patient.id} arrived; status after the new plan: "
            f"**{_patient_status(patient.status)}**."
        )
    if event_type in {"RESOURCE_UNAVAILABLE", "RESOURCE_AVAILABLE"}:
        resource_id = payload["resource"]
        resource = new_state.get_resource(resource_id)
        requested_status = (
            "available" if event_type == "RESOURCE_AVAILABLE" else "unavailable"
        )
        if (
            event_type == "RESOURCE_AVAILABLE"
            and not resource.available
            and any(
                resource_id in assignment.values()
                for assignment in new_state.assignments.values()
            )
        ):
            return (
                f"Resource {resource_id} became available and was then "
                "reassigned by the new plan."
            )
        return f"Resource {resource_id} is now {requested_status}."
    patient_id = payload["patient_id"]
    before = old_state.patients[patient_id]
    after = new_state.patients[patient_id]
    if event_type == "VITALS_UPDATE":
        return (
            f"Patient {patient_id}: HR {before.hr} → {after.hr}, "
            f"SBP {before.bp} → {after.bp}, "
            f"SpO₂ {before.spo2}% → {after.spo2}%. "
            f"Status: {_patient_status(before.status)} → "
            f"{_patient_status(after.status)}."
        )
    return (
        f"Patient {patient_id}: status {_patient_status(before.status)} → "
        f"{_patient_status(after.status)}. "
        "Any resources held by the patient were released."
    )


def _render_patients(state: Any, requirements: dict) -> None:
    _render_risk_summary(requirements)
    _render_patient_queue(state, requirements)
    st.subheader("Patient records")
    rows = []
    for patient in state.patients.values():
        need = requirements.get(patient.id, {})
        assignment = state.assignments.get(patient.id, {})
        rows.append(
            {
                "ID": patient.id,
                "Status": _patient_status(patient.status),
                "Risk": need.get("risk", "-"),
                "Priority": need.get("priority", "-"),
                "Symptoms": ", ".join(patient.symptoms) or "-",
                "Doctor": assignment.get("doctor") or "-",
                "Bed": assignment.get("bed") or "-",
                "Room": assignment.get("room") or "-",
            }
        )
    if not rows:
        st.info("No patients in this scenario.")
        return

    st.dataframe(rows, width="stretch", hide_index=True)
    st.subheader("Vital signs")
    selected_id = st.selectbox(
        "Patient",
        list(state.patients),
        format_func=lambda patient_id: (
            f"{patient_id} — "
            f"{requirements.get(patient_id, {}).get('risk', 'no risk estimate')}"
        ),
        key="patient_detail",
    )
    patient = state.patients[selected_id]
    details = st.columns(6)
    details[0].metric("Age", patient.age)
    details[1].metric("Heart rate", f"{patient.hr} bpm")
    details[2].metric("Systolic BP", f"{patient.bp} mmHg")
    details[3].metric("SpO₂", f"{patient.spo2}%")
    details[4].metric("Temperature", f"{patient.temp} °C")
    details[5].metric("Resp. rate", f"{patient.resp_rate} /min")
    st.caption(
        f"Symptoms of {selected_id}: "
        f"{', '.join(patient.symptoms) or 'none reported'}"
    )


def _patient_status(status: str) -> str:
    return {
        "waiting": "Waiting",
        "under_treatment": "Under treatment",
        "transferred": "Transferred to ICU",
        "discharged": "Discharged",
    }.get(status, status)


def _risk_order(risk: str) -> int:
    return {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}.get(risk, 0)


def _resource_type_label(resource_type: str) -> str:
    return {
        "General": "General medicine",
        "EMERGENCY": "Emergency",
    }.get(resource_type, resource_type)


def _render_risk_summary(requirements: dict) -> None:
    st.subheader("Estimated risk levels")
    st.caption("Combined from the ML/DL predictions and the knowledge-base rules.")
    counts = {
        risk: sum(need.get("risk") == risk for need in requirements.values())
        for risk in RISK_LEVELS
    }
    columns = st.columns(4)
    for column, risk in zip(columns, counts):
        noun = "patient" if counts[risk] == 1 else "patients"
        column.markdown(
            f"""
            <div class="risk-card risk-{risk.lower()}">
                <div class="risk-heading">{risk}</div>
                <div class="risk-count">{counts[risk]}</div>
                <div class="risk-note">{noun} at this level</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _free(count: int) -> str:
    return f"{count} free"


def _missing_resources(state: Any, patient_id: str, need: dict) -> list:
    """Lists the required resources that are not assigned yet."""
    assignment = state.assignments.get(patient_id, {})
    missing = []

    if not assignment.get("doctor"):
        specialty = need.get("specialty") or "General"
        available_doctors = [
            doctor for doctor in state.doctors.values() if doctor.available
        ]
        matching = sum(
            doctor.specialty == specialty for doctor in available_doctors
        )
        detail = f"{_resource_type_label(specialty)} doctor — {_free(matching)}"
        other_specialties = len(available_doctors) - matching
        if specialty != "General" and other_specialties:
            other_label = "doctor" if other_specialties == 1 else "doctors"
            detail += (
                f"; other specialties: {other_specialties} free {other_label}"
            )
        missing.append(detail)

    bed_type = need.get("bed")
    if bed_type and not assignment.get("bed"):
        available_beds = sum(
            bed.available and bed.type == bed_type
            for bed in state.beds.values()
        )
        missing.append(f"{bed_type} bed — {_free(available_beds)}")

    room_type = need.get("room")
    if room_type and not assignment.get("room"):
        available_rooms = sum(
            room.available and room.type == room_type
            for room in state.rooms.values()
        )
        missing.append(
            f"{_resource_type_label(room_type)} room — {_free(available_rooms)}"
        )

    return missing


def _render_patient_queue(state: Any, requirements: dict) -> None:
    waiting = [
        patient
        for patient in state.patients.values()
        if patient.status == "waiting"
    ]
    waiting.sort(
        key=lambda patient: (
            -_risk_order(requirements.get(patient.id, {}).get("risk", "Low")),
            -requirements.get(patient.id, {}).get("priority", 0),
            patient.id,
        )
    )
    st.subheader("Waiting queue")
    if not waiting:
        st.success("No patients are waiting.")
        return

    noun = "patient" if len(waiting) == 1 else "patients"
    st.markdown(
        f"""
        <div class="queue-summary">
            <span class="queue-count">{len(waiting)} {noun} waiting</span>
            <span>Sorted by risk and computed priority. Each card shows the resources already held and those still missing.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for row_start in range(0, len(waiting), 2):
        columns = st.columns(2)
        patients_in_row = waiting[row_start : row_start + 2]
        for offset, (column, patient) in enumerate(
            zip(columns, patients_in_row)
        ):
            need = requirements.get(patient.id, {})
            risk = need.get("risk", "Low")
            risk_class = risk.lower() if risk in RISK_LEVELS else "low"
            assignment = state.assignments.get(patient.id, {})
            missing = _missing_resources(state, patient.id, need)
            allocated = [
                f"{label} {assignment[key]}"
                for key, label in (
                    ("doctor", "Doctor"),
                    ("bed", "Bed"),
                    ("room", "Room"),
                )
                if assignment.get(key)
            ]
            missing_html = "".join(
                f'<li class="queue-need">{escape(item)}</li>'
                for item in missing
            )
            if not missing_html:
                missing_html = (
                    '<li class="queue-complete">'
                    "All required resources are assigned"
                    "</li>"
                )
            allocated_html = "".join(
                f'<span class="queue-resource">{escape(item)}</span>'
                for item in allocated
            )
            allocated_section = (
                f"""
                <div class="queue-section-label">Already assigned</div>
                <div class="queue-assigned">{allocated_html}</div>
                """
                if allocated_html
                else ""
            )
            priority = escape(str(need.get("priority", "—")))
            with column:
                st.markdown(
                    f"""
                    <div class="queue-card risk-{risk_class}">
                        <div class="queue-card-header">
                            <span class="queue-rank">{row_start + offset + 1:02d}</span>
                            <div class="queue-patient">
                                <div class="queue-patient-id">{escape(patient.id)}</div>
                                <div class="queue-risk">{escape(risk)}</div>
                            </div>
                            <span class="queue-priority">Priority <strong>{priority}</strong></span>
                        </div>
                        <div class="queue-section-label">Still needed</div>
                        <ul class="queue-needs">{missing_html}</ul>
                        {allocated_section}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def _resource_groups(state: Any) -> Dict[str, Dict[str, Any]]:
    return {
        "Doctors": state.doctors,
        "Nurses": state.nurses,
        "Beds": state.beds,
        "Equipment": state.equipment,
        "Rooms": state.rooms,
    }


def _resource_kind(resource: Any) -> str:
    return getattr(resource, "specialty", getattr(resource, "type", "General"))


def _render_resources(state: Any) -> None:
    groups = _resource_groups(state)
    categories = [name for name, items in groups.items() if items]
    if not categories:
        st.info("No resources in this scenario.")
        return

    st.subheader("Resource dashboard")
    st.caption(
        "Availability by category and type. Assigned resources show the "
        "patient holding them."
    )
    patient_by_resource = {
        resource_id: patient_id
        for patient_id, assignment in state.assignments.items()
        for resource_id in assignment.values()
        if resource_id is not None
    }
    tabs = st.tabs(categories)
    for tab, category in zip(tabs, categories):
        with tab:
            resources = groups[category]
            grouped: Dict[str, list] = {}
            for resource in resources.values():
                grouped.setdefault(_resource_kind(resource), []).append(resource)

            columns = st.columns(min(4, len(grouped)))
            for index, (group, items) in enumerate(sorted(grouped.items())):
                available = sum(resource.available for resource in items)
                columns[index % len(columns)].metric(
                    f"{_resource_type_label(group)} · free / total",
                    f"{available} / {len(items)}",
                    delta=f"{len(items) - available} in use",
                    delta_color="off",
                )

            rows = []
            for resource in resources.values():
                patient_id = patient_by_resource.get(resource.id)
                rows.append(
                    {
                        "Resource": resource.id,
                        "Type": _resource_type_label(_resource_kind(resource)),
                        "Status": (
                            f"Assigned to {patient_id}"
                            if patient_id
                            else "Free"
                            if resource.available
                            else "Unavailable"
                        ),
                    }
                )
            st.dataframe(rows, width="stretch", hide_index=True)


def _render_reasoning(agent: Agent, result: dict) -> None:
    kb = agent.knowledge_base
    derived, trace = result["inference"] or ([], [])

    metrics = st.columns(4)
    metrics[0].metric("Risk predictions", len(result["predictions"]))
    metrics[1].metric("Base facts", len(kb.facts))
    metrics[2].metric("Derived facts", len(derived))
    metrics[3].metric("Rules", len(kb.rules))

    for conflict in kb.conflicts:
        st.warning(conflict)

    st.subheader("Risk predictions")
    st.caption("Facts produced by the ML and DL models and added to the knowledge base.")
    predictions = result["predictions"]
    if predictions:
        st.code("\n".join(predictions), language="text")
    else:
        st.info("No predictions for the current state.")

    st.subheader("Derived conclusions")
    st.caption("Obtained by forward chaining over the rules until a fixed point.")
    if derived:
        st.code("\n".join(derived), language="text")
    else:
        st.info("No facts derived for the current state.")

    with st.expander("Inference trace"):
        st.code("\n".join(trace) or "No trace.", language="text")

    with st.expander("Explain a conclusion"):
        if derived:
            fact = st.selectbox("Fact to explain", derived, key="explain_fact")
            st.code("\n".join(kb.explain(fact)), language="text")
        else:
            st.info("No conclusion to explain.")

    with st.expander("Prove a query by resolution"):
        st.caption(
            "Example: RequiresICU(P1). Variables are allowed, "
            "e.g. RequiresSpecialist(P1,s)."
        )
        with st.form("query_form"):
            query = st.text_input("Query", value="RequiresICU(P1)")
            submitted = st.form_submit_button("Prove")
        if submitted:
            try:
                proved, proof_trace = kb.query(query)
            except ValueError as error:
                st.error(f"Invalid query: {error}")
            else:
                if proved:
                    st.success(f"{query} is proved.")
                else:
                    st.warning(f"{query} does not follow from the knowledge base.")
                st.code("\n".join(proof_trace), language="text")

    with st.expander("Rules"):
        st.code("\n".join(rule.labelled() for rule in kb.rules), language="text")


def _allocation_rows(allocation: dict, state: Any = None) -> list:
    return [
        {
            "Patient": patient_id,
            "Doctor": assignment.get("doctor") or "-",
            "Bed": assignment.get("bed") or "-",
            "Room": assignment.get("room") or "-",
        }
        for patient_id, assignment in allocation.items()
        if isinstance(assignment, dict)
        and (state is None or patient_id in state.patients)
    ]


def _numbered(actions: list) -> str:
    return "\n".join(f"{index}. {action}" for index, action in enumerate(actions, 1))


def _render_decision(state: Any, result: dict) -> None:
    requirements = result["requirements"]
    allocation = result["allocation"]
    execution = result.get("execution", {})
    st.subheader("Inferred needs")
    if requirements:
        rows = [
            {
                "Patient": patient_id,
                "Risk": need["risk"],
                "Priority": need["priority"],
                "Urgent": "Yes" if need["urgent"] else "No",
                "Bed": need["bed"] or "-",
                "Specialty": need["specialty"],
                "Room": need["room"] or "-",
            }
            for patient_id, need in sorted(
                requirements.items(),
                key=lambda item: -item[1]["priority"],
            )
        ]
        st.dataframe(rows, width="stretch", hide_index=True)
    else:
        st.info("No needs inferred.")

    st.subheader(
        "Applied assignments" if execution.get("executed") else "Proposed allocation"
    )
    assignments = _allocation_rows(allocation)
    if assignments:
        summary = st.columns(4)
        summary[0].metric("Cost", allocation.get("cost", "-"))
        summary[1].metric("States expanded", allocation.get("expanded", "-"))
        summary[2].metric("Method", allocation.get("method", "-"))
        summary[3].metric("Unallocated", len(allocation.get("unallocated", [])))
        st.dataframe(assignments, width="stretch", hide_index=True)
        if allocation.get("unallocated"):
            st.warning(
                "Patients without resources: "
                + ", ".join(allocation["unallocated"])
            )
    else:
        st.info("No allocation produced.")

    st.subheader(
        "Executed plan" if execution.get("executed") else "Plan and validation"
    )
    plan = result["plan"]
    if plan:
        st.code(_numbered(plan), language="text")
    else:
        st.info("The current plan has no actions.")

    validation = result["plan_valid"]
    if validation is not None:
        valid, reason = validation
        if valid and execution.get("executed"):
            st.success("Plan validated and executed in the simulation.")
        elif valid:
            st.success(reason)
        else:
            st.error(reason)


def _render_last_event_report(state: Any) -> None:
    report = st.session_state.get("last_event_report")
    if not report:
        return

    st.subheader("Last event and replanning")
    st.info(
        f"**{EVENT_LABELS[report['event']['type']]}** · "
        f"time {report['event']['time']}"
    )
    st.markdown(report["description"])
    detected = [
        CHANGE_LABELS.get(change, change)
        for change in report["changes"]
        if change != "time_changed"
    ]
    if detected:
        st.caption("Detected changes: " + "; ".join(detected) + ".")

    old_plan_validation = report["previous_plan_validation"]
    if old_plan_validation is not None:
        old_valid, old_reason = old_plan_validation
        if old_valid:
            st.caption(f"Previous plan after the event: {old_reason}.")
        else:
            st.warning(f"Previous plan invalidated: {old_reason}.")

    columns = st.columns(2)
    previous_executed = report.get("previous_execution", {}).get("executed")
    columns[0].markdown(
        "**Previous plan (already executed)**"
        if previous_executed
        else "**Previous plan**"
    )
    if report["previous_plan"]:
        columns[0].code(_numbered(report["previous_plan"]), language="text")
    else:
        columns[0].caption("No previous plan.")

    columns[1].markdown(
        "**New plan (executed)**"
        if report.get("new_execution", {}).get("executed")
        else "**New plan (recomputed)**"
    )
    if report["new_plan"]:
        columns[1].code(_numbered(report["new_plan"]), language="text")
    else:
        columns[1].caption("The new plan has no actions.")

    validation = report["new_plan_validation"]
    if validation is not None:
        valid, reason = validation
        if valid and report.get("new_execution", {}).get("executed"):
            st.success("New plan validated and executed in the simulation.")
        elif valid:
            st.success(f"New plan is valid: {reason}.")
        else:
            st.error(f"New plan is invalid: {reason}.")

    allocation_rows = _allocation_rows(report["new_allocation"], state)
    if allocation_rows:
        st.markdown("**New allocation**")
        st.dataframe(allocation_rows, width="stretch", hide_index=True)


def _render_event_form(agent: Agent, state: Any) -> None:
    st.subheader("Simulate an event")
    st.caption(
        "Each event updates the environment; the agent then re-runs its "
        "perception, reasoning and planning cycle."
    )
    tab_labels = {
        "NEW_PATIENT": "New patient",
        "RESOURCE_UNAVAILABLE": "Resource unavailable",
        "RESOURCE_AVAILABLE": "Resource available",
        "VITALS_UPDATE": "Vital signs",
        "PATIENT_DISCHARGED": "Discharge",
    }
    tabs = st.tabs(list(tab_labels.values()) + ["Import JSON"])
    for tab, event_type in zip(tabs, tab_labels):
        with tab:
            _render_event_form_for_type(agent, state, event_type)
    with tabs[-1]:
        _render_event_import(agent, state)


def _vital_input(container: Any, label: str, name: str, value: Any, key: str) -> Any:
    """Numeric input bounded by the ranges accepted by the ML model."""
    lo, hi = RANGES[name]
    is_float = isinstance(lo, float)
    cast = float if is_float else int
    return container.number_input(
        label,
        min_value=cast(lo),
        max_value=cast(hi),
        value=min(max(cast(value), cast(lo)), cast(hi)),
        step=0.1 if is_float else 1,
        key=key,
    )


def _check_event(state: Any, event: Any) -> str:
    """Returns an error message if the event is inconsistent, otherwise ''."""
    if not isinstance(event, dict):
        return "The file must contain a JSON object."
    if event.get("type") not in EVENT_LABELS:
        return (
            f"Unknown type: {event.get('type')}. "
            f"Valid types: {', '.join(EVENT_LABELS)}."
        )
    event_time = event.get("time")
    if not isinstance(event_time, int) or isinstance(event_time, bool):
        return "'time' must be an integer."
    if event_time < state.time:
        return f"Time {event_time} is earlier than the current time {state.time}."
    payload = event.get("payload")
    if not isinstance(payload, dict):
        return "'payload' must be an object."
    if event["type"] == "NEW_PATIENT":
        patient = payload.get("patient")
        if not isinstance(patient, dict):
            return "payload.patient must be an object."
        missing = [k for k in ("id", "age", "hr", "bp", "spo2", "temp") if k not in patient]
        if missing:
            return f"Missing patient fields: {', '.join(missing)}."
    if event["type"] in {"VITALS_UPDATE", "PATIENT_DISCHARGED"}:
        patient_id = payload.get("patient_id")
        patient = state.patients.get(patient_id) if isinstance(patient_id, str) else None
        if patient is not None and patient.status == "discharged":
            return f"Patient {patient.id} has already been discharged."
    return ""


def _submit_event(agent: Agent, event: dict) -> None:
    """Applies the event; restores the previous state if it is rejected."""
    error = _check_event(agent.state, event)
    if error:
        st.error(f"Event rejected: {error}")
        return
    previous_result = st.session_state.last_result
    old_state = agent.state.copy()
    try:
        new_result = agent.handle_event(event)
    except (TypeError, ValueError, KeyError) as error:
        # handle_event records the state before the cycle: restore it so a
        # rejected event does not block the following ones.
        agent.state = old_state
        st.error(f"Event rejected: {error}")
        return
    previous_plan = previous_result["plan"]
    previous_execution = previous_result.get("execution", {})
    old_plan_validation = None
    if previous_plan and not previous_execution.get("executed"):
        old_plan_validation = agent.validate_plan_function(
            previous_plan, agent.state
        )
    st.session_state.last_result = new_result
    st.session_state.last_event_report = {
        "event": event,
        "description": _event_description(event, old_state, agent.state),
        "changes": detect_changes(old_state, agent.state),
        "previous_plan": previous_plan,
        "previous_execution": previous_execution,
        "previous_plan_validation": old_plan_validation,
        "new_plan": new_result["plan"],
        "new_allocation": new_result["allocation"],
        "new_plan_validation": new_result["plan_valid"],
        "new_execution": new_result.get("execution", {}),
    }
    st.session_state.redirect_to_overview = True
    st.rerun()


def _render_event_import(agent: Agent, state: Any) -> None:
    st.caption(
        'Format: {"type": ..., "time": ..., "payload": {...}}. '
        "Examples are in demo/events/ (see demo/README.md)."
    )
    uploaded = st.file_uploader(
        "Event file", type="json", key="event_json_upload"
    )
    if uploaded is None:
        return
    try:
        event = json.loads(uploaded.getvalue().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        st.error(f"Invalid JSON: {error}")
        return
    st.json(event)
    if st.button("Apply and replan", key="submit_event_json"):
        _submit_event(agent, event)


def _render_event_form_for_type(
    agent: Agent, state: Any, selected_event: str
) -> None:
    groups = _resource_groups(state)
    category_resources = {}
    if selected_event in {"RESOURCE_UNAVAILABLE", "RESOURCE_AVAILABLE"}:
        categories = [name for name, items in groups.items() if items]
        if not categories:
            st.warning("There are no resources to modify.")
            return
        category = st.selectbox(
            "Resource category",
            categories,
            key=f"event_resource_category_{selected_event}",
        )
        category_resources = groups[category]
        assigned_resource_ids = {
            resource_id
            for assignment in state.assignments.values()
            for resource_id in assignment.values()
            if resource_id is not None
        }

    vitals_patient = None
    if selected_event == "VITALS_UPDATE":
        # Outside the form: changing patient reloads their current vitals.
        active = {
            patient_id: patient
            for patient_id, patient in state.patients.items()
            if patient.status != "discharged"
        }
        if not active:
            st.info("No active patient to update.")
            return
        vitals_patient = active[
            st.selectbox(
                "Patient",
                list(active),
                format_func=lambda item: (
                    f"{item} — {_patient_status(active[item].status)} | "
                    f"HR {active[item].hr}, SBP {active[item].bp}, "
                    f"SpO₂ {active[item].spo2}%"
                ),
                key="event_patient_VITALS_UPDATE",
            )
        ]

    with st.form(f"event_form_{selected_event}"):
        event_time = st.number_input(
            "Simulation time",
            min_value=state.time,
            value=state.time + 1,
            step=1,
            key=f"event_time_{selected_event}",
        )

        if selected_event == "NEW_PATIENT":
            columns = st.columns([1, 1, 3])
            patient_id = columns[0].text_input("Patient ID", value="")
            patient_age = _vital_input(columns[1], "Age", "age", 50, "new_age")
            symptoms = columns[2].multiselect("Symptoms", SYMPTOMS)
            columns = st.columns(5)
            patient_hr = _vital_input(columns[0], "Heart rate", "hr", 90, "new_hr")
            patient_bp = _vital_input(columns[1], "Systolic BP", "bp", 120, "new_bp")
            patient_spo2 = _vital_input(columns[2], "SpO₂", "spo2", 98, "new_spo2")
            patient_temp = _vital_input(columns[3], "Temperature", "temp", 37.0, "new_temp")
            patient_resp = _vital_input(
                columns[4], "Resp. rate", "resp_rate", 16, "new_resp"
            )
        elif selected_event in {"RESOURCE_UNAVAILABLE", "RESOURCE_AVAILABLE"}:
            if selected_event == "RESOURCE_UNAVAILABLE":
                candidates = {
                    resource_id: resource
                    for resource_id, resource in category_resources.items()
                    if resource.available or resource_id in assigned_resource_ids
                }
                state_label = "available or assigned"
            else:
                candidates = {
                    resource_id: resource
                    for resource_id, resource in category_resources.items()
                    if not resource.available
                    and resource_id not in assigned_resource_ids
                }
                state_label = "unavailable and unassigned"
            if candidates:
                holders = {
                    assigned_id: patient_id
                    for patient_id, assignment in state.assignments.items()
                    for assigned_id in assignment.values()
                }
                resource_id = st.selectbox(
                    f"Resource ({state_label})",
                    list(candidates),
                    format_func=lambda item: (
                        f"{item} — ⚠ assigned to {holders[item]}: this patient "
                        "will return to the waiting queue"
                        if item in holders
                        else f"{item} — {state_label}"
                    ),
                    key=f"event_resource_{selected_event}",
                )
            else:
                resource_id = None
                st.info(f"No {state_label} resource in this category.")
        elif selected_event == "VITALS_UPDATE":
            # Defaults = the selected patient's current vitals.
            patient_id = vitals_patient.id
            p = vitals_patient
            columns = st.columns(5)
            update_hr = _vital_input(columns[0], "Heart rate", "hr", p.hr, f"upd_hr_{p.id}")
            update_bp = _vital_input(columns[1], "Systolic BP", "bp", p.bp, f"upd_bp_{p.id}")
            update_spo2 = _vital_input(
                columns[2], "SpO₂", "spo2", p.spo2, f"upd_spo2_{p.id}"
            )
            update_temp = _vital_input(
                columns[3], "Temperature", "temp", p.temp, f"upd_temp_{p.id}"
            )
            update_resp = _vital_input(
                columns[4], "Resp. rate", "resp_rate",
                p.resp_rate, f"upd_resp_{p.id}"
            )
        else:
            candidates = {
                patient_id: patient
                for patient_id, patient in state.patients.items()
                if patient.status != "discharged"
            }
            if candidates:
                patient_id = st.selectbox(
                    "Patient to discharge",
                    list(candidates),
                    format_func=lambda item: (
                        f"{item} — {_patient_status(candidates[item].status)}"
                    ),
                    key="event_patient_PATIENT_DISCHARGED",
                )
            else:
                patient_id = None
                st.info("No patient to discharge.")

        submitted = st.form_submit_button(
            "Apply and replan",
            key=f"submit_event_{selected_event}",
        )

    if not submitted:
        return

    if selected_event == "NEW_PATIENT":
        if not patient_id.strip():
            st.error("Enter a patient ID.")
            return
        payload = {
            "patient": {
                "id": patient_id.strip(),
                "age": int(patient_age),
                "hr": int(patient_hr),
                "bp": int(patient_bp),
                "spo2": int(patient_spo2),
                "temp": float(patient_temp),
                "resp_rate": int(patient_resp),
                "symptoms": symptoms,
                "vitals_history": [],
            }
        }
    elif selected_event in {"RESOURCE_UNAVAILABLE", "RESOURCE_AVAILABLE"}:
        if resource_id is None:
            st.error("No resource matches this action.")
            return
        payload = {"resource": resource_id}
    elif selected_event == "VITALS_UPDATE":
        if patient_id is None:
            st.error("No patient to update.")
            return
        payload = {
            "patient_id": patient_id,
            "hr": int(update_hr),
            "bp": int(update_bp),
            "spo2": int(update_spo2),
            "temp": float(update_temp),
            "resp_rate": int(update_resp),
        }
    else:
        if patient_id is None:
            st.error("No patient to discharge.")
            return
        payload = {"patient_id": patient_id}

    event = {
        "type": selected_event,
        "time": int(event_time),
        "payload": payload,
    }
    _submit_event(agent, event)


def _render_overview(state: Any, result: dict) -> None:
    requirements = result["requirements"]
    patients = list(state.patients.values())

    _section_label("Patients")
    patient_statuses = {
        "Waiting": sum(p.status == "waiting" for p in patients),
        "Under treatment": sum(p.status == "under_treatment" for p in patients),
        "Transferred to ICU": sum(p.status == "transferred" for p in patients),
        "Discharged": sum(p.status == "discharged" for p in patients),
    }
    summary = st.columns(4)
    for column, (label, count) in zip(summary, patient_statuses.items()):
        column.metric(label, count)

    _section_label("Resource availability (free / total)")
    beds_by_type = {
        bed_type: [bed for bed in state.beds.values() if bed.type == bed_type]
        for bed_type in ("ICU", "ER")
    }
    resource_metrics = [
        ("Doctors", state.doctors.values()),
        ("Nurses", state.nurses.values()),
        ("ICU beds", beds_by_type["ICU"]),
        ("ER beds", beds_by_type["ER"]),
        ("Rooms", state.rooms.values()),
        ("Equipment", state.equipment.values()),
    ]
    columns = st.columns(len(resource_metrics))
    for column, (label, items) in zip(columns, resource_metrics):
        items = list(items)
        column.metric(label, f"{sum(item.available for item in items)} / {len(items)}")

    _render_risk_summary(requirements)
    _render_patient_queue(state, requirements)

    st.subheader("Current hospital state")
    current_assignments = [
        {
            "Patient": patient_id,
            "Status": _patient_status(state.patients[patient_id].status),
            "Risk": requirements.get(patient_id, {}).get("risk", "-"),
            "Doctor": assignment.get("doctor") or "-",
            "Bed": assignment.get("bed") or "-",
            "Room": assignment.get("room") or "-",
        }
        for patient_id, assignment in state.assignments.items()
        if patient_id in state.patients
    ]
    if current_assignments:
        st.dataframe(current_assignments, width="stretch", hide_index=True)
    else:
        st.caption(
            "No assignments executed in the current state. "
            "Proposed allocations are shown in the Decision view."
        )

    _render_last_event_report(state)

    if result["plan_valid"] is not None:
        valid, reason = result["plan_valid"]
        if valid and result.get("execution", {}).get("executed"):
            st.success("Plan is valid and was executed; the hospital state has been updated.")
        elif valid:
            st.success(reason)
        else:
            st.error(reason)


def main() -> None:
    st.set_page_config(
        page_title="Emergency Department Agent",
        page_icon="🏥",
        layout="wide",
    )
    _apply_app_styles()
    st.markdown(
        """
        <div class="app-hero">
            <div class="app-hero-icon">
                <svg viewBox="0 0 24 24" fill="white" aria-hidden="true">
                    <path d="M9 2h6v7h7v6h-7v7H9v-7H2V9h7z"/>
                </svg>
            </div>
            <div class="app-hero-copy">
                <div class="app-hero-kicker">Simulation · Decision support</div>
                <h1>Emergency Department Agent</h1>
                <p>Track patients, resources and the agent's decisions in one place.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Load a JSON scenario",
        type=["json"],
        help="The file must follow the format described in contracts.md.",
    )
    if uploaded_file is None:
        st.info(
            "Load a JSON scenario to start. Sample scenarios are in demo/scenarios/."
        )
        _render_footer()
        return

    content = uploaded_file.getvalue()
    try:
        scenario: Dict[str, Any] = json.loads(content.decode("utf-8"))
        initial_state = load_scenario_data(scenario)
    except UnicodeDecodeError:
        st.error("The file must be UTF-8 encoded.")
        return
    except json.JSONDecodeError as error:
        st.error(f"Invalid JSON: {error}")
        return
    except (KeyError, TypeError, ValueError) as error:
        st.error(f"Invalid scenario format: {error}")
        return

    scenario_key = hashlib.sha256(content).hexdigest()
    if st.session_state.get("scenario_key") != scenario_key:
        st.session_state.scenario_key = scenario_key
        st.session_state.agent = Agent.with_project_modules(initial_state)
        st.session_state.last_result = st.session_state.agent.run_cycle()
        st.session_state.pop("last_event_report", None)
        st.session_state.pop("redirect_to_overview", None)

    agent = st.session_state.agent
    state = agent.state
    result = st.session_state.last_result
    st.markdown(
        f"""
        <div class="scenario-strip">
            <span class="scenario-live"><span class="scenario-dot"></span>Simulation running</span>
            <span><strong>Scenario:</strong> {escape(uploaded_file.name)}</span>
            <span><strong>Simulation time:</strong> {state.time}</span>
            <span><strong>Patients:</strong> {len(state.patients)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.pop("redirect_to_overview", False):
        st.session_state["app_step"] = "Overview"
    if st.session_state.get("app_step") not in NAV_STEPS:
        st.session_state["app_step"] = "Overview"

    step = st.radio(
        "Navigation",
        NAV_STEPS,
        horizontal=True,
        label_visibility="collapsed",
        key="app_step",
    )

    if step == "Overview":
        _render_overview(state, result)
    elif step == "Patients":
        _render_patients(state, result["requirements"])
    elif step == "Resources":
        _render_resources(state)
    elif step == "Reasoning":
        _render_reasoning(agent, result)
    elif step == "Decision":
        _render_decision(state, result)
    else:
        _render_event_form(agent, state)

    _render_footer()


def _render_footer() -> None:
    st.markdown(
        '<div class="app-footer">Educational simulation only — '
        "not for real medical diagnosis or treatment decisions.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
