"""Streamlit interface for the emergency department agent, split into short views."""

import hashlib
import json
import re
from html import escape
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st

from agent.agent import Agent
from environment.events import detect_changes
from environment.loader import load_scenario_data
from ml.predict import RANGES, ml_predict_proba
from ui.components import render_hospital_3d, render_intake_preview, render_monitor_wall
from ui.hospital_config import (
    CATEGORIES,
    apply_config,
    config_from_state,
    describe_report,
    kind_choices,
    state_to_scenario,
)
from ui.insights import (
    new_timeline,
    plan_diff,
    record_snapshot,
    wait_rows,
    waiting_reasons,
)
from ui.payload import build_hospital_payload, entity_locations


DEMO_SCENARIOS = Path(__file__).resolve().parent / "demo" / "scenarios"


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
    "Dashboard",
    "Hospital 3D",
    "Monitors",
    "Admit patient",
    "Patients",
    "Resources",
    "Reasoning",
    "Decision",
    "Events",
    "Settings",
]

SEARCH_METHODS = {
    "astar": "A* (heuristic, faster)",
    "ucs": "Uniform-cost search",
}

# Demo presets for the intake form: (age, hr, bp, spo2, temp, resp_rate, symptoms)
INTAKE_PRESETS = {
    "Stable": (30, 78, 122, 98, 36.9, 14, ["Headache"]),
    "Respiratory distress": (67, 118, 102, 87, 38.4, 28, ["ShortnessOfBreath", "Fever"]),
    "Cardiac emergency": (72, 132, 82, 89, 37.2, 24, ["ChestPain", "ShortnessOfBreath"]),
    "Trauma": (25, 110, 95, 95, 36.8, 20, ["Trauma"]),
}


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
        /* Keep native Streamlit text dark on the light surfaces, even if the
           viewer's Streamlit/OS theme is dark. */
        [data-testid="stMarkdownContainer"],
        [data-testid="stText"],
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label,
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p,
        [data-testid="stFileUploader"] section,
        [data-testid="stFileUploader"] small,
        [data-testid="stFileUploader"] span,
        [data-testid="stCheckbox"] p,
        [data-testid="stRadio"] label p,
        [data-testid="stAlert"] p,
        [data-testid="stMetricDelta"],
        [data-testid="stSidebar"] {
            color: var(--ink);
        }
        .stButton > button [data-testid="stMarkdownContainer"],
        .stButton > button p,
        [data-testid="stFormSubmitButton"] > button [data-testid="stMarkdownContainer"],
        [data-testid="stFormSubmitButton"] > button p,
        .app-hero [data-testid="stMarkdownContainer"] {
            color: white;
        }
        [data-testid="stSidebar"] {
            background: var(--surface);
        }
        input, textarea,
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-baseweb="textarea"] > div {
            background: var(--surface) !important;
            color: var(--ink) !important;
            -webkit-text-fill-color: var(--ink);
        }
        input::placeholder, textarea::placeholder {
            color: var(--muted) !important;
            -webkit-text-fill-color: var(--muted);
        }
        [data-baseweb="popover"] li,
        [data-baseweb="menu"] li {
            background: var(--surface);
            color: var(--ink);
        }
        [data-testid="stCode"] pre, .stCodeBlock pre, code {
            background: #eef2f6;
            color: var(--ink);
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
        .queue-why {
            color: var(--ink);
            font-size: 0.76rem;
            line-height: 1.4;
        }
        .queue-fixes {
            margin: 0.3rem 0 0;
            padding-left: 1.05rem;
            color: var(--muted);
            font-size: 0.72rem;
            line-height: 1.4;
        }
        .queue-fixes li { margin: 0.1rem 0; }
        .diff-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 0.35rem;
            margin: 0.2rem 0 0.6rem;
        }
        .diff-chip {
            padding: 0.2rem 0.5rem;
            border: 1px solid var(--line);
            border-radius: 6px;
            background: #ffffff;
            color: var(--ink);
            font-size: 0.76rem;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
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
        .step-head {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            margin: 0.1rem 0 0.55rem;
            animation: fade-up 0.45s cubic-bezier(.2,.8,.2,1) both;
            animation-delay: var(--delay, 0ms);
        }
        .step-num {
            display: grid;
            flex: 0 0 28px;
            width: 28px;
            height: 28px;
            place-items: center;
            border-radius: 8px;
            background: var(--teal);
            color: white;
            font-size: 0.85rem;
            font-weight: 800;
        }
        .step-title { color: var(--navy); font-weight: 700; line-height: 1.1; }
        .step-hint { color: var(--muted); font-size: 0.8rem; }
        @keyframes fade-up {
            from { opacity: 0; transform: translateY(10px); }
        }
        .view-intro {
            margin: 0.2rem 0 0.8rem;
            color: var(--muted);
            font-size: 0.9rem;
            animation: fade-up 0.4s both;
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


def _render_patients(state: Any, requirements: dict, agent: Any = None) -> None:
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
    if agent is not None:
        if patient.status == "discharged":
            st.caption(f"{selected_id} has been discharged.")
        elif st.button(f"Discharge {selected_id} and replan", key=f"discharge_{selected_id}"):
            _submit_event(agent, _discharge_event(state, selected_id), redirect="Patients")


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
    reasons = waiting_reasons(state, requirements)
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
            reason = reasons.get(patient.id)
            why_section = ""
            if reason:
                fixes_html = "".join(
                    f"<li>{escape(fix)}</li>" for fix in reason["fixes"]
                )
                why_section = (
                    '<div class="queue-section-label">Why waiting</div>'
                    f'<div class="queue-why">{escape(reason["summary"])}</div>'
                    + (f'<ul class="queue-fixes">{fixes_html}</ul>' if fixes_html else "")
                )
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
                        {allocated_section}{why_section}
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
    _render_plan_diff(report.get("plan_diff"))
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


def _submit_event(agent: Agent, event: dict, redirect: str = "Overview") -> bool:
    """Applies the event; restores the previous state if it is rejected.

    Returns False if the event was rejected (on success the app reruns).
    """
    error = _check_event(agent.state, event)
    if error:
        st.error(f"Event rejected: {error}")
        return False
    previous_result = st.session_state.last_result
    old_state = agent.state.copy()
    old_locations = entity_locations(old_state)
    try:
        new_result = agent.handle_event(event)
    except (TypeError, ValueError, KeyError) as error:
        # handle_event records the state before the cycle: restore it so a
        # rejected event does not block the following ones.
        agent.state = old_state
        st.error(f"Event rejected: {error}")
        return False
    previous_plan = previous_result["plan"]
    previous_execution = previous_result.get("execution", {})
    old_plan_validation = None
    if previous_plan and not previous_execution.get("executed"):
        old_plan_validation = agent.validate_plan_function(
            previous_plan, agent.state
        )
    st.session_state.last_result = new_result
    _record_history(agent.state, new_result, _event_short_label(event))
    st.session_state.last_event_report = {
        "event": event,
        "plan_diff": plan_diff(old_state, agent.state),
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
    st.session_state.ui_previous_locations = old_locations
    st.session_state.redirect_to = redirect
    st.rerun()
    return True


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


def _event_short_label(event: dict) -> str:
    payload = event.get("payload", {})
    subject = (
        payload.get("patient_id")
        or payload.get("resource")
        or (payload.get("patient") or {}).get("id")
        or ""
    )
    return f"{EVENT_LABELS.get(event['type'], event['type'])} {subject}".strip()


def _record_history(state: Any, result: dict, label: str) -> None:
    """Adds the indicators after a replan to the dashboard timeline."""
    timeline = st.session_state.setdefault("timeline", new_timeline())
    record_snapshot(timeline, state, result["requirements"], label)


def _render_plan_diff(diff: Any) -> None:
    """What the event / configuration change did to patients and resources."""
    if not diff:
        return
    st.markdown("**What changed**")
    if not diff["patients"] and not diff["handoffs"]:
        st.caption("No patient changed status and no resource changed hands.")
        return
    if diff["handoffs"]:
        chips = "".join(
            f'<span class="diff-chip">{escape(line)}</span>' for line in diff["handoffs"]
        )
        st.markdown(f'<div class="diff-chips">{chips}</div>', unsafe_allow_html=True)
    if diff["patients"]:
        st.dataframe(diff["patients"], width="stretch", hide_index=True)


def _render_why_waiting_list(state: Any, requirements: dict) -> None:
    """Compact list of blocked patients, used below the 3D view."""
    reasons = waiting_reasons(state, requirements)
    if not reasons:
        return
    ordered = sorted(
        reasons.items(), key=lambda item: (-_risk_order(item[1]["risk"]), item[0])
    )
    noun = "patient is" if len(reasons) == 1 else "patients are"
    with st.expander(f"Why {len(reasons)} {noun} still waiting", expanded=False):
        for patient_id, reason in ordered:
            st.markdown(f"**{patient_id}** · {reason['risk']} — {reason['summary']}")
            for fix in reason["fixes"]:
                st.caption(f"→ {fix}")


# Categorical slots 1-4 of the reference data-viz palette (fixed order).
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
RISK_COLORS = {"Critical": "#c0392b", "High": "#c96a00", "Medium": "#3570b0", "Low": "#23805a"}


def _fmt_pct(value: Any) -> str:
    return "n/a" if value is None else f"{value:.0f}%"


def _pct_delta(now: Any, before: Any) -> Any:
    if now is None or before is None or now == before:
        return None
    return f"{now - before:+.0f} pts"


def _int_delta(now: Any, before: Any) -> Any:
    if before is None or now == before:
        return None
    return f"{now - before:+g}"


def _chart_axis_config(chart: Any) -> Any:
    return (
        chart.configure_view(strokeWidth=0)
        .configure_axis(
            labelColor="#627589", titleColor="#627589", gridColor="#eef2f5",
            domainColor="#d5dde4", tickColor="#d5dde4", labelFontSize=11, titleFontSize=11,
        )
        .configure_legend(
            labelColor="#1f3346", titleColor="#627589", orient="top", labelFontSize=12,
            titleFontSize=11, symbolSize=120,
        )
    )


def _render_dashboard(state: Any, result: dict) -> None:
    import altair as alt

    timeline = st.session_state.setdefault("timeline", new_timeline())
    if not timeline["snapshots"]:
        _record_history(state, result, "Current state")
    snapshots = timeline["snapshots"]
    now = snapshots[-1]
    before = snapshots[-2] if len(snapshots) > 1 else None

    _intro(
        "Key indicators of the department, recorded after every decision cycle (scenario "
        "load, each event and each settings change). Waits are measured in simulation "
        "time units, from arrival until treatment starts. Deltas compare with the "
        "previous cycle."
    )
    previous = before or {}
    _section_label("Patient flow")
    flow = st.columns(4)
    flow[0].metric(
        "Waiting now", now["Waiting"],
        delta=_int_delta(now["Waiting"], previous.get("Waiting")), delta_color="inverse",
    )
    flow[1].metric(
        "Critical / High waiting", now["urgent_waiting"],
        delta=_int_delta(now["urgent_waiting"], previous.get("urgent_waiting")),
        delta_color="inverse",
        help="Waiting patients estimated Critical or High risk. Should stay at 0.",
    )
    flow[2].metric(
        "Average wait to treatment", f"{now['avg_wait']:g} t",
        delta=_int_delta(now["avg_wait"], previous.get("avg_wait")), delta_color="inverse",
        help="Mean of (treatment start − arrival) over patients treated so far.",
    )
    flow[3].metric(
        "Longest current wait", f"{now['longest_wait']} t",
        delta=_int_delta(now["longest_wait"], previous.get("longest_wait")),
        delta_color="inverse",
    )
    _section_label("Capacity in use (of in-service units)")
    capacity_keys = ["ICU beds", "ER beds", "Doctors", "Rooms"]
    capacity = st.columns(4)
    for column, key in zip(capacity, capacity_keys):
        column.metric(
            key, _fmt_pct(now[key]), delta=_pct_delta(now[key], previous.get(key)),
            delta_color="off",
        )

    frame = pd.DataFrame(snapshots)
    frame["cycle"] = frame.apply(lambda r: f"{r['step']} · t{r['time']} · {r['event']}", axis=1)
    if len(snapshots) == 1:
        st.caption(
            "Only one cycle recorded so far — admit, discharge or change resources to "
            "build the history."
        )

    left, right = st.columns(2)
    statuses = ["Under treatment", "Waiting", "Transferred to ICU", "Discharged"]
    status_long = frame.melt(
        id_vars=["step", "cycle"], value_vars=statuses, var_name="Status", value_name="Patients"
    )
    status_long["order"] = status_long["Status"].map(statuses.index)
    status_chart = (
        alt.Chart(status_long)
        .mark_bar(stroke="#ffffff", strokeWidth=2, cornerRadiusEnd=0)
        .encode(
            x=alt.X("step:O", title="Decision cycle", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("sum(Patients):Q", title="Patients", stack="zero",
                    axis=alt.Axis(tickMinStep=1)),
            color=alt.Color(
                "Status:N", scale=alt.Scale(domain=statuses, range=SERIES_COLORS),
                legend=alt.Legend(title=None),
            ),
            order=alt.Order("order:Q"),
            tooltip=[
                alt.Tooltip("cycle:N", title="Cycle"),
                alt.Tooltip("Status:N"),
                alt.Tooltip("Patients:Q"),
            ],
        )
        .properties(height=280)
    )
    with left:
        st.markdown("**Patients by status**")
        st.altair_chart(_chart_axis_config(status_chart), width="stretch")

    capacity_long = frame.melt(
        id_vars=["step", "cycle"], value_vars=capacity_keys, var_name="Resource",
        value_name="In use (%)",
    ).dropna()
    color = alt.Color(
        "Resource:N", scale=alt.Scale(domain=capacity_keys, range=SERIES_COLORS),
        legend=alt.Legend(title=None),
    )
    base = alt.Chart(capacity_long).encode(
        x=alt.X("step:O", title="Decision cycle", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("In use (%):Q", scale=alt.Scale(domain=[0, 100]), title="In use (%)"),
        color=color,
        tooltip=[
            alt.Tooltip("cycle:N", title="Cycle"),
            alt.Tooltip("Resource:N"),
            alt.Tooltip("In use (%):Q", format=".0f"),
        ],
    )
    capacity_chart = (
        base.mark_line(strokeWidth=2)
        + base.mark_point(filled=True, size=70, stroke="#ffffff", strokeWidth=2, opacity=1)
    ).properties(height=280)
    with right:
        st.markdown("**Capacity in use**")
        st.altair_chart(_chart_axis_config(capacity_chart), width="stretch")

    waits = pd.DataFrame(wait_rows(timeline, state, result["requirements"]))
    st.markdown("**Wait per patient**")
    st.caption(
        "Treated: time from arrival to start of treatment. Still waiting: time so far "
        "(lighter bars). Colour shows the estimated risk."
    )
    if waits.empty:
        st.caption("No patients yet.")
    else:
        risks = [r for r in RISK_COLORS if r in set(waits["Risk"])]
        waits["label"] = waits["Patient"] + " · " + waits["Risk"]
        waits["value"] = waits.apply(
            lambda r: f"{r['Wait']} t" + (" · still waiting" if r["Phase"] == "Still waiting" else ""),
            axis=1,
        )
        max_wait = max(1, int(waits["Wait"].max()))
        wait_base = alt.Chart(waits).encode(
            y=alt.Y("label:N", title=None,
                    sort=alt.EncodingSortField("Wait", order="descending")),
            x=alt.X("Wait:Q", title="Wait (simulation time units)",
                    scale=alt.Scale(domain=[0, max_wait * 1.25]),
                    axis=alt.Axis(values=list(range(0, max_wait + 1)), format="d")),
            tooltip=["Patient", "Risk", "Phase", alt.Tooltip("Wait:Q", title="Wait (t)")],
        )
        wait_bars = wait_base.mark_bar(cornerRadiusEnd=4, height={"band": 0.7}).encode(
            color=alt.Color(
                "Risk:N",
                scale=alt.Scale(domain=risks, range=[RISK_COLORS[r] for r in risks]),
                legend=alt.Legend(title=None),
            ),
            opacity=alt.Opacity(
                "Phase:N",
                scale=alt.Scale(domain=["Treated", "Still waiting"], range=[1, 0.45]),
                legend=None,
            ),
        )
        wait_labels = wait_base.mark_text(
            align="left", dx=6, fontSize=11, color="#627589"
        ).encode(text="value:N")
        wait_chart = (wait_bars + wait_labels).properties(height=max(120, 26 * len(waits)))
        st.altair_chart(_chart_axis_config(wait_chart), width="stretch")

    with st.expander("History table"):
        table = frame[
            ["step", "time", "event", "Waiting", "Under treatment", "Transferred to ICU",
             "Discharged", "urgent_waiting", "avg_wait", "longest_wait", *capacity_keys]
        ].rename(
            columns={
                "step": "Cycle", "time": "Time", "event": "Trigger",
                "urgent_waiting": "Critical/High waiting", "avg_wait": "Avg wait",
                "longest_wait": "Longest wait",
            }
        )
        st.dataframe(table, width="stretch", hide_index=True)

    if now["Waiting"]:
        _render_why_waiting_list(state, result["requirements"])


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


def _intro(text: str) -> None:
    st.markdown(f'<div class="view-intro">{escape(text)}</div>', unsafe_allow_html=True)


def _step_head(number: int, title: str, hint: str, delay_ms: int = 0) -> None:
    st.markdown(
        f"""
        <div class="step-head" style="--delay:{delay_ms}ms">
            <span class="step-num">{number}</span>
            <div><div class="step-title">{escape(title)}</div>
            <div class="step-hint">{escape(hint)}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _hospital_payload(state: Any, result: dict) -> dict:
    return build_hospital_payload(
        state, result, st.session_state.get("ui_previous_locations")
    )


def _discharge_event(state: Any, patient_id: str) -> dict:
    return {
        "type": "PATIENT_DISCHARGED",
        "time": state.time + 1,
        "payload": {"patient_id": patient_id},
    }


def _discharge_bar(agent: Agent, state: Any, result: dict, view: str) -> None:
    """Pick any active patient and discharge them; the agent replans at once."""
    active = [p for p in state.patients.values() if p.status != "discharged"]
    if not active:
        return
    requirements = result["requirements"]
    with st.container(border=True):
        columns = st.columns([1.3, 3, 1.3], vertical_alignment="bottom")
        columns[0].markdown("**Discharge a patient**")
        patient_id = columns[1].selectbox(
            "Patient to discharge",
            [p.id for p in active],
            format_func=lambda pid: (
                f"{pid} — {_patient_status(state.patients[pid].status)} · "
                f"{requirements.get(pid, {}).get('risk', 'no risk estimate')}"
                + (
                    " · holds " + ", ".join(
                        v for v in state.assignments.get(pid, {}).values() if v
                    )
                    if state.assignments.get(pid)
                    else ""
                )
            ),
            key=f"discharge_pick_{view}",
            label_visibility="collapsed",
        )
        if columns[2].button("Discharge and replan", key=f"discharge_go_{view}", width="stretch"):
            _submit_event(agent, _discharge_event(state, patient_id), redirect=view)
        st.caption(
            "The patient leaves, their doctor, bed and room are released, and the agent "
            "immediately reallocates them to the waiting queue."
        )


def _render_hospital_3d(agent: Agent, state: Any, result: dict) -> None:
    _intro(
        "Live floor plan of the emergency department. Drag to orbit, scroll to zoom, "
        "hover a patient to open their record, click to focus. After each event, "
        "patients and doctors walk from where they were to where the new plan puts them."
    )
    render_hospital_3d(_hospital_payload(state, result))
    _discharge_bar(agent, state, result, "Hospital 3D")
    report = st.session_state.get("last_event_report")
    if report:
        st.markdown(
            f"**Last event · {EVENT_LABELS[report['event']['type']]}** "
            f"(time {report['event']['time']}): {report['description']}"
        )
        _render_plan_diff(report.get("plan_diff"))
    _render_why_waiting_list(state, result["requirements"])


def _render_monitors(agent: Agent, state: Any, result: dict) -> None:
    _intro(
        "Bedside monitors for every patient. Waveforms run at each patient's heart and "
        "breathing rate; values outside safe ranges blink. Use “Replay history” to step "
        "through the recorded readings the DL model reads."
    )
    _discharge_bar(agent, state, result, "Monitors")
    render_monitor_wall(_hospital_payload(state, result))


def _next_patient_id(state: Any) -> str:
    numbers = [
        int(match.group(1))
        for patient_id in state.patients
        if (match := re.fullmatch(r"P(\d+)", patient_id))
    ]
    return f"P{max(numbers, default=0) + 1}"


def _pretty_symptom(symptom: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", " ", symptom).capitalize()


def _render_admit(agent: Agent, state: Any) -> None:
    form_id = st.session_state.setdefault("intake_n", 0)

    def key(name: str) -> str:
        return f"intake_{name}_{form_id}"

    def load_preset(name: str) -> None:
        age, hr, bp, spo2, temp, resp, symptoms = INTAKE_PRESETS[name]
        st.session_state.update(
            {
                key("age"): age, key("hr"): hr, key("bp"): bp, key("spo2"): spo2,
                key("temp"): temp, key("resp"): resp, key("symptoms"): symptoms,
            }
        )

    # Defaults live in session state (not in value=) so quick-fill presets can overwrite them.
    defaults = {
        "id": _next_patient_id(state), "age": 50, "time": state.time + 1,
        "symptoms": [], "hr": 90, "bp": 120, "spo2": 98, "temp": 37.0, "resp": 16,
    }
    for name, value in defaults.items():
        st.session_state.setdefault(key(name), value)
    if st.session_state[key("time")] < state.time:
        st.session_state[key("time")] = state.time + 1

    _intro(
        "Register an arrival. The preview on the right updates as you type: it runs the "
        "same ML model the agent uses, before the patient is admitted."
    )
    presets = st.columns(len(INTAKE_PRESETS) + 1)
    presets[0].caption("Quick fill:")
    for column, name in zip(presets[1:], INTAKE_PRESETS):
        column.button(name, key=f"preset_{name}_{form_id}", on_click=load_preset,
                      args=(name,), width="stretch")

    form_column, preview_column = st.columns([1.1, 1], gap="large")
    with form_column:
        with st.container(border=True):
            _step_head(1, "Identity & arrival", "Unique ID, age and simulation time")
            cols = st.columns([1.2, 1, 1])
            patient_id = cols[0].text_input("Patient ID", key=key("id")).strip()
            age = cols[1].number_input(
                "Age", min_value=RANGES["age"][0], max_value=RANGES["age"][1],
                step=1, key=key("age"),
            )
            arrival = cols[2].number_input(
                "Arrival time", min_value=state.time, step=1, key=key("time"),
            )
        with st.container(border=True):
            _step_head(2, "Presenting symptoms", "Select all that apply", 80)
            symptoms = st.pills(
                "Symptoms", SYMPTOMS, selection_mode="multi",
                format_func=_pretty_symptom, key=key("symptoms"),
                label_visibility="collapsed",
            ) or []
        with st.container(border=True):
            _step_head(3, "Vital signs", "Measured at triage", 160)
            left, right = st.columns(2)
            hr = left.slider("Heart rate (bpm)", *RANGES["hr"], key=key("hr"))
            bp = left.slider("Systolic BP (mmHg)", *RANGES["bp"], key=key("bp"))
            spo2 = left.slider("SpO₂ (%)", *RANGES["spo2"], key=key("spo2"))
            temp = right.slider(
                "Temperature (°C)", float(RANGES["temp"][0]), float(RANGES["temp"][1]),
                step=0.1, key=key("temp"),
            )
            resp = right.slider(
                "Respiratory rate (/min)", *RANGES["resp_rate"], key=key("resp")
            )

    id_error = ""
    if not patient_id:
        id_error = "Enter a patient ID."
    elif not re.fullmatch(r"[A-Za-z0-9_-]+", patient_id):
        id_error = "The ID may only contain letters, digits, '-' and '_'."
    elif patient_id in state.patients:
        id_error = f"{patient_id} already exists."

    features = {
        "age": int(age), "hr": int(hr), "bp": int(bp), "spo2": int(spo2),
        "temp": float(temp), "resp_rate": int(resp), "symptoms": list(symptoms),
    }
    try:
        proba, ml_error = ml_predict_proba(features), ""
    except (ValueError, FileNotFoundError) as error:
        proba, ml_error = None, str(error)

    with preview_column:
        _step_head(4, "Triage preview", "What the agent will see on arrival", 240)
        render_intake_preview(
            {
                "id": patient_id, "age": int(age), "symptoms": list(symptoms),
                "vitals": {k: features[k] for k in ("hr", "bp", "spo2", "temp", "resp_rate")},
                "proba": proba, "error": ml_error,
            }
        )
        if id_error:
            st.warning(id_error)
        admit = st.button(
            "Admit patient and replan", type="primary", disabled=bool(id_error),
            width="stretch", key=key("admit"),
        )
        st.caption("After admission you are taken to the 3D view to watch the patient arrive.")

    if admit:
        event = {
            "type": "NEW_PATIENT",
            "time": int(arrival),
            "payload": {"patient": {**features, "id": patient_id, "vitals_history": []}},
        }
        st.session_state.intake_n = form_id + 1  # fresh form next time
        if not _submit_event(agent, event, redirect="Hospital 3D"):
            st.session_state.intake_n = form_id


def _resource_editor(category: str, rows: list, version: int, choices: Any) -> list:
    spec = CATEGORIES[category]
    frame = pd.DataFrame(rows, columns=["id", "kind", "in_service", "held_by"])
    frame["in_service"] = frame["in_service"].astype(bool)
    config = {
        "id": st.column_config.TextColumn(
            "ID", help="Leave empty to number it automatically", max_chars=24
        ),
        "in_service": st.column_config.CheckboxColumn(
            "In service", default=True,
            help="Unticking a resource held by a patient sends that patient back to the queue",
        ),
        "held_by": st.column_config.TextColumn("Held by", disabled=True),
    }
    if spec["kind_label"] is None:
        frame = frame.drop(columns=["kind"])
    elif choices:
        config["kind"] = st.column_config.SelectboxColumn(
            spec["kind_label"], options=choices, required=True, default=choices[0],
        )
    else:
        config["kind"] = st.column_config.TextColumn(spec["kind_label"], required=True)
    edited = st.data_editor(
        frame, column_config=config, num_rows="dynamic", hide_index=True,
        width="stretch", key=f"settings_{category}_{version}",
    )
    return edited.to_dict("records")


def _render_settings(agent: Agent, state: Any) -> None:
    version = st.session_state.setdefault("settings_version", 0)
    flash = st.session_state.pop("settings_flash", None)
    flash_diff = st.session_state.pop("settings_flash_diff", None)
    if flash:
        st.success("Configuration applied and the agent replanned.  \n" + "  \n".join(flash))
        if flash_diff:
            _render_plan_diff(flash_diff)

    _section_label("Hospital resources")
    _intro(
        "Add, remove or take resources out of service. Add a row at the bottom of a "
        "table (leave the ID empty to number it automatically). Changes are previewed "
        "before they are applied."
    )
    config = config_from_state(state)
    tabs = st.tabs(
        [f"{spec['label']} · {len(config[category])}" for category, spec in CATEGORIES.items()]
    )
    edited = {}
    for tab, category in zip(tabs, CATEGORIES):
        with tab:
            edited[category] = _resource_editor(
                category, config[category], version, kind_choices(state, category)
            )

    try:
        new_state, report = apply_config(state, edited)
    except ValueError as error:
        st.error(str(error))
        new_state, report = None, None
    if report is not None and report.has_changes:
        with st.container(border=True):
            st.markdown("**Pending changes**")
            st.markdown("\n".join(f"- {line}" for line in describe_report(report)))
            if st.button("Apply changes and replan", type="primary", key=f"apply_cfg_{version}"):
                st.session_state.ui_previous_locations = entity_locations(state)
                agent.state = new_state
                st.session_state.last_result = agent.run_cycle()
                _record_history(agent.state, st.session_state.last_result, "Settings changed")
                st.session_state.settings_version = version + 1
                st.session_state.settings_flash = describe_report(report)
                st.session_state.settings_flash_diff = plan_diff(state, agent.state)
                st.rerun()
    elif report is not None:
        st.caption("No pending changes.")

    _section_label("Decision engine")
    current = st.session_state.get("search_method", "astar")
    columns = st.columns([2, 1])
    method = columns[0].radio(
        "Allocation search", list(SEARCH_METHODS), format_func=SEARCH_METHODS.get,
        index=list(SEARCH_METHODS).index(current), horizontal=True, key="search_choice",
    )
    if method != current and columns[1].button("Use this method", key="apply_search"):
        st.session_state.search_method = method
        st.session_state.agent = Agent.with_project_modules(agent.state, search_method=method)
        st.session_state.last_result = st.session_state.agent.run_cycle()
        st.rerun()
    st.caption(
        "Both find the cheapest allocation; A* uses a heuristic to expand fewer states. "
        "The method applies from the next decision cycle."
    )

    _section_label("Simulation")
    columns = st.columns(2)
    columns[0].download_button(
        "Download hospital as scenario JSON",
        data=json.dumps(state_to_scenario(state), indent=2),
        file_name="hospital_scenario.json",
        mime="application/json",
        width="stretch",
    )
    if columns[1].button("Restart scenario from the beginning", width="stretch"):
        st.session_state.pop("scenario_key", None)
        st.rerun()


def _load_scenario_source() -> tuple:
    """Returns (bytes, display name) of the chosen scenario, or (None, None)."""
    source_column, picker_column = st.columns([1, 2.4])
    with source_column:
        source = st.radio(
            "Scenario source", ["Built-in demo", "Upload JSON"], horizontal=True,
            key="scenario_source", label_visibility="collapsed",
        )
    with picker_column:
        if source == "Built-in demo":
            files = sorted(DEMO_SCENARIOS.glob("*.json"))
            if not files:
                st.warning("No built-in scenarios found in demo/scenarios/.")
                return None, None
            chosen = st.selectbox(
                "Scenario", files, label_visibility="collapsed",
                format_func=lambda path: path.stem.replace("_", " ").capitalize(),
                key="scenario_builtin",
            )
            return chosen.read_bytes(), chosen.name
        uploaded = st.file_uploader(
            "Load a JSON scenario", type=["json"], label_visibility="collapsed",
            help="The file must follow the format described in contracts.md.",
        )
        if uploaded is None:
            return None, None
        return uploaded.getvalue(), uploaded.name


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

    content, scenario_name = _load_scenario_source()
    if content is None:
        st.info(
            "Load a JSON scenario to start, or pick a built-in demo. "
            "Sample scenarios are in demo/scenarios/."
        )
        _render_footer()
        return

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
        # Opening animation in the 3D view: patients walk in from the
        # entrance, doctors start at the triage desk.
        st.session_state.ui_previous_locations = {
            "patients": {},
            "doctors": entity_locations(initial_state)["doctors"],
        }
        st.session_state.agent = Agent.with_project_modules(
            initial_state,
            search_method=st.session_state.get("search_method", "astar"),
        )
        st.session_state.last_result = st.session_state.agent.run_cycle()
        st.session_state.timeline = new_timeline()
        _record_history(
            st.session_state.agent.state, st.session_state.last_result, "Scenario loaded"
        )
        st.session_state.pop("last_event_report", None)
        st.session_state.pop("redirect_to", None)
        st.session_state["settings_version"] = (
            st.session_state.get("settings_version", 0) + 1
        )

    agent = st.session_state.agent
    state = agent.state
    result = st.session_state.last_result
    st.markdown(
        f"""
        <div class="scenario-strip">
            <span class="scenario-live"><span class="scenario-dot"></span>Simulation running</span>
            <span><strong>Scenario:</strong> {escape(scenario_name)}</span>
            <span><strong>Simulation time:</strong> {state.time}</span>
            <span><strong>Patients:</strong> {len(state.patients)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    redirect = st.session_state.pop("redirect_to", None)
    if redirect in NAV_STEPS:
        st.session_state["app_step"] = redirect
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
    elif step == "Dashboard":
        _render_dashboard(state, result)
    elif step == "Hospital 3D":
        _render_hospital_3d(agent, state, result)
    elif step == "Monitors":
        _render_monitors(agent, state, result)
    elif step == "Admit patient":
        _render_admit(agent, state)
    elif step == "Settings":
        _render_settings(agent, state)
    elif step == "Patients":
        _render_patients(state, result["requirements"], agent)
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
