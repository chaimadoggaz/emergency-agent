"""Interface Streamlit en vues courtes pour l'agent d'urgences."""

import hashlib
import json
from html import escape
from typing import Any, Dict

import streamlit as st

from agent.agent import Agent
from environment.events import detect_changes
from environment.loader import load_scenario_data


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
    "NEW_PATIENT": "Arrivée d'un patient",
    "RESOURCE_UNAVAILABLE": "Ressource indisponible",
    "RESOURCE_AVAILABLE": "Ressource disponible",
    "VITALS_UPDATE": "Mise à jour des constantes",
    "PATIENT_DISCHARGED": "Sortie d'un patient",
}

CHANGE_LABELS = {
    "patients_changed": "La liste des patients a changé",
    "patient_status_changed": "Le statut d'un patient a changé",
    "patient_monitoring_changed": "La surveillance d'un patient a changé",
    "vitals_updated": "Les constantes d'un patient ont changé",
    "resources_changed": "La liste des ressources a changé",
    "resource_availability_changed": "La disponibilité d'une ressource a changé",
    "assignments_changed": "Les affectations ont changé",
    "time_changed": "Le temps de simulation a avancé",
}


def _apply_app_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --navy: #14324b;
            --teal: #087e78;
            --teal-soft: #e7f5f3;
            --ink: #203449;
            --muted: #64788b;
            --line: #dce7ec;
            --surface: #ffffff;
        }
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(180deg, #f1f7f8 0%, #f7f9fb 44%, #f4f7fa 100%);
            color: var(--ink);
        }
        [data-testid="stHeader"] {
            background: rgba(241, 247, 248, 0.88);
        }
        .block-container {
            max-width: 1440px;
            padding-top: 1.8rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3 {
            color: var(--navy);
            letter-spacing: -0.025em;
        }
        [data-testid="stCaptionContainer"] {
            color: var(--muted);
        }
        .app-hero {
            display: flex;
            align-items: center;
            gap: 1.1rem;
            margin: 0 0 1.25rem;
            padding: 1.55rem 1.8rem;
            border: 1px solid rgba(255, 255, 255, 0.18);
            border-radius: 20px;
            background: linear-gradient(118deg, #14324b 0%, #155a68 58%, #087e78 100%);
            box-shadow: 0 14px 34px rgba(20, 50, 75, 0.16);
            color: white;
        }
        .app-hero-icon {
            display: grid;
            flex: 0 0 54px;
            width: 54px;
            height: 54px;
            place-items: center;
            border: 1px solid rgba(255, 255, 255, 0.24);
            border-radius: 16px;
            background: rgba(255, 255, 255, 0.12);
            font-size: 1.8rem;
        }
        .app-hero-copy { flex: 1; }
        .app-hero-kicker {
            margin: 0 0 0.25rem;
            color: #b9e8e1;
            font-size: 0.72rem;
            font-weight: 750;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }
        .app-hero h1 {
            margin: 0;
            color: white;
            font-size: clamp(1.5rem, 3vw, 2.15rem);
            line-height: 1.2;
        }
        .app-hero-copy p {
            margin: 0.4rem 0 0;
            color: #e1eef2;
            font-size: 0.94rem;
        }
        .scenario-strip {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.65rem 1.25rem;
            margin: 0.3rem 0 1.1rem;
            padding: 0.8rem 1rem;
            border: 1px solid var(--line);
            border-radius: 13px;
            background: rgba(255, 255, 255, 0.82);
            color: var(--muted);
            font-size: 0.9rem;
        }
        .scenario-live {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            color: #087e62;
            font-weight: 700;
        }
        .scenario-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #20a879;
            box-shadow: 0 0 0 4px #dff5eb;
        }
        [data-testid="stMetric"] {
            min-height: 112px;
            padding: 1rem 1.05rem;
            border: 1px solid var(--line);
            border-radius: 15px;
            background: var(--surface);
            box-shadow: 0 5px 16px rgba(20, 50, 75, 0.045);
        }
        [data-testid="stMetricLabel"] p {
            color: var(--muted);
            font-size: 0.86rem;
            font-weight: 650;
        }
        [data-testid="stMetricValue"] {
            color: var(--navy);
            font-weight: 750;
        }
        .risk-card {
            min-height: 132px;
            padding: 1rem 1.1rem;
            border: 1px solid var(--line);
            border-left: 4px solid var(--risk);
            border-radius: 15px;
            background: linear-gradient(145deg, var(--risk-bg), #ffffff 78%);
            box-shadow: 0 5px 16px rgba(20, 50, 75, 0.045);
        }
        .risk-critical { --risk: #c0393a; --risk-bg: #fff0ef; }
        .risk-high { --risk: #d97706; --risk-bg: #fff6e8; }
        .risk-medium { --risk: #3974b8; --risk-bg: #eef5ff; }
        .risk-low { --risk: #23805a; --risk-bg: #edf8f1; }
        .risk-heading {
            color: var(--risk);
            font-size: 0.92rem;
            font-weight: 750;
        }
        .risk-count {
            margin-top: 0.35rem;
            color: var(--navy);
            font-size: 2rem;
            font-weight: 780;
            line-height: 1.15;
        }
        .risk-note {
            margin-top: 0.25rem;
            color: var(--muted);
            font-size: 0.78rem;
        }
        .queue-summary {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem 0.8rem;
            margin: 0.15rem 0 0.9rem;
            color: var(--muted);
            font-size: 0.88rem;
        }
        .queue-count {
            display: inline-flex;
            align-items: center;
            min-height: 28px;
            padding: 0.2rem 0.65rem;
            border: 1px solid #cfe2e5;
            border-radius: 999px;
            background: #eaf5f5;
            color: #155e66;
            font-weight: 750;
        }
        .queue-card {
            margin: 0 0 0.55rem;
            padding: 0.58rem 0.68rem;
            border: 1px solid var(--line);
            border-top: 2px solid var(--risk);
            border-radius: 12px;
            background: linear-gradient(150deg, var(--risk-bg), #ffffff 48%);
            box-shadow: 0 4px 12px rgba(20, 50, 75, 0.045);
        }
        .queue-card-header {
            display: flex;
            align-items: center;
            gap: 0.42rem;
        }
        .queue-rank {
            display: grid;
            flex: 0 0 26px;
            width: 26px;
            height: 26px;
            place-items: center;
            border-radius: 8px;
            background: var(--risk-bg);
            color: var(--risk);
            font-size: 0.7rem;
            font-weight: 800;
        }
        .queue-patient {
            display: flex;
            flex: 1;
            min-width: 0;
            align-items: baseline;
            gap: 0.4rem;
        }
        .queue-patient-id {
            color: var(--navy);
            font-size: 0.95rem;
            font-weight: 800;
        }
        .queue-risk {
            color: var(--risk);
            font-size: 0.7rem;
            font-weight: 700;
            white-space: nowrap;
        }
        .queue-priority {
            padding: 0.18rem 0.38rem;
            border: 1px solid var(--line);
            border-radius: 999px;
            background: white;
            color: var(--ink);
            font-size: 0.7rem;
            font-weight: 750;
            white-space: nowrap;
        }
        .queue-section-label {
            margin: 0.42rem 0 0.2rem;
            color: var(--muted);
            font-size: 0.66rem;
            font-weight: 800;
            letter-spacing: 0.07em;
            text-transform: uppercase;
        }
        .queue-needs, .queue-assigned {
            display: flex;
            flex-wrap: wrap;
            gap: 0.25rem;
            margin: 0;
            padding: 0;
            list-style: none;
        }
        .queue-need, .queue-resource {
            display: inline-flex;
            align-items: center;
            padding: 0.19rem 0.35rem;
            border: 1px solid #ead8b8;
            border-radius: 7px;
            background: #fffaf0;
            color: #79531b;
            font-size: 0.7rem;
            line-height: 1.2;
        }
        .queue-resource {
            border-color: #cce5db;
            background: #eff8f4;
            color: #24644d;
        }
        .queue-complete {
            padding: 0.3rem 0.45rem;
            border: 1px solid #cce5db;
            border-radius: 8px;
            background: #eff8f4;
            color: #24644d;
            font-size: 0.73rem;
            font-weight: 650;
        }
        [data-testid="stDataFrame"] {
            overflow: hidden;
            border: 1px solid var(--line);
            border-radius: 14px;
            background: white;
            box-shadow: 0 5px 16px rgba(20, 50, 75, 0.04);
        }
        [data-testid="stTabs"] button[role="tab"] {
            border-radius: 10px 10px 0 0;
            color: var(--muted);
            font-weight: 650;
        }
        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            color: var(--teal);
        }
        [data-testid="stFileUploader"] section {
            border: 1px dashed #9bb9c2;
            border-radius: 15px;
            background: rgba(255, 255, 255, 0.78);
        }
        [data-testid="stExpander"] {
            border-color: var(--line);
            border-radius: 13px;
            background: rgba(255, 255, 255, 0.72);
        }
        .stButton > button,
        [data-testid="stFormSubmitButton"] > button {
            border: 0;
            border-radius: 10px;
            background: var(--teal);
            color: white;
            font-weight: 700;
            transition: background 120ms ease, transform 120ms ease;
        }
        .stButton > button:hover,
        [data-testid="stFormSubmitButton"] > button:hover {
            border: 0;
            background: #06665f;
            color: white;
            transform: translateY(-1px);
        }
        @media (max-width: 700px) {
            .app-hero { align-items: flex-start; padding: 1.2rem; }
            .app-hero-icon { flex-basis: 44px; width: 44px; height: 44px; }
            .app-hero p { font-size: 0.85rem; }
            .block-container { padding-top: 1rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _event_description(event: dict, old_state: Any, new_state: Any) -> str:
    """Décrit les valeurs d'état modifiées par l'événement."""
    event_type = event["type"]
    payload = event["payload"]
    if event_type == "NEW_PATIENT":
        patient = new_state.patients[payload["patient"]["id"]]
        return (
            f"Le patient {patient.id} est arrivé; son statut après le plan "
            f"est « {patient.status} »."
        )
    if event_type in {"RESOURCE_UNAVAILABLE", "RESOURCE_AVAILABLE"}:
        resource_id = payload["resource"]
        resource = new_state.get_resource(resource_id)
        requested_status = (
            "disponible"
            if event_type == "RESOURCE_AVAILABLE"
            else "indisponible"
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
                f"La ressource {resource_id} a été rendue disponible, puis "
                "réaffectée par le nouveau plan."
            )
        return (
            f"L'événement a rendu la ressource {resource_id} "
            f"{requested_status}."
        )
    patient_id = payload["patient_id"]
    before = old_state.patients[patient_id]
    after = new_state.patients[patient_id]
    if event_type == "VITALS_UPDATE":
        return (
            f"Patient {patient_id} — FC {before.hr} → {after.hr}, "
            f"TA {before.bp} → "
            f"{after.bp}, SpO2 {before.spo2}% → {after.spo2}%. "
            f"Statut : {before.status} → {after.status}."
        )
    return (
        f"Patient {patient_id} : statut « {before.status} » → "
        f"« {after.status} ». "
        "Ses affectations ont été libérées si elles existaient."
    )


def _render_patients(state: Any, requirements: dict) -> None:
    _render_risk_summary(requirements)
    _render_patient_queue(state, requirements)
    st.subheader("Dossier des patients")
    rows = []
    for patient in state.patients.values():
        need = requirements.get(patient.id, {})
        assignment = state.assignments.get(patient.id, {})
        rows.append(
            {
                "ID": patient.id,
                "Statut": _patient_status(patient.status),
                "Risque": _risk_label(need.get("risk", "-")),
                "Priorité": need.get("priority", "-"),
                "Symptômes": ", ".join(patient.symptoms) or "-",
                "Médecin affecté": assignment.get("doctor") or "-",
                "Lit affecté": assignment.get("bed") or "-",
                "Salle affectée": assignment.get("room") or "-",
            }
        )
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
        selected_id = st.selectbox(
            "Consulter les constantes",
            list(state.patients),
            format_func=lambda patient_id: (
                f"{patient_id} — "
                f"{_risk_label(requirements.get(patient_id, {}).get('risk', '-'))}"
            ),
            key="patient_detail",
        )
        patient = state.patients[selected_id]
        details = st.columns(3)
        details[0].metric("Âge", patient.age)
        details[1].metric("Fréquence cardiaque", patient.hr)
        details[2].metric("TA systolique", patient.bp)
        details = st.columns(3)
        details[0].metric("SpO₂", f"{patient.spo2}%")
        details[1].metric("Température", f"{patient.temp} °C")
        details[2].metric("Fréq. respiratoire", patient.resp_rate)
        st.caption(
            f"Symptômes de {selected_id} : "
            f"{', '.join(patient.symptoms) or 'aucun renseigné'}"
        )
    else:
        st.info("Aucun patient dans ce scénario.")


def _patient_status(status: str) -> str:
    return {
        "waiting": "En attente",
        "under_treatment": "En traitement",
        "transferred": "Transféré en soins intensifs",
        "discharged": "Sorti",
    }.get(status, status)


def _risk_order(risk: str) -> int:
    return {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}.get(risk, 0)


def _risk_label(risk: str) -> str:
    return {
        "Critical": "Critique",
        "High": "Élevé",
        "Medium": "Modéré",
        "Low": "Faible",
    }.get(risk, risk)


def _resource_type_label(resource_type: str) -> str:
    return {
        "Cardiology": "Cardiologie",
        "General": "Médecine générale",
        "Neurology": "Neurologie",
        "Pulmonology": "Pneumologie",
        "Surgery": "Chirurgie",
        "Orthopedics": "Orthopédie",
        "ICU": "Soins intensifs (ICU)",
        "ER": "Urgences (ER)",
        "EMERGENCY": "Urgences",
        "Exam": "Examen",
        "Radiology": "Radiologie",
    }.get(resource_type, resource_type)


def _render_risk_summary(requirements: dict) -> None:
    st.subheader("Niveau de risque estimé")
    st.caption("Évaluation issue des prédictions ML/DL et des règles du système.")
    counts = {
        risk: sum(need.get("risk") == risk for need in requirements.values())
        for risk in ("Critical", "High", "Medium", "Low")
    }
    columns = st.columns(4)
    for column, risk in zip(columns, counts):
        column.markdown(
            f"""
            <div class="risk-card risk-{risk.lower()}">
                <div class="risk-heading">{_risk_label(risk)}</div>
                <div class="risk-count">{counts[risk]}</div>
                <div class="risk-note">patient(s) à ce niveau estimé</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _missing_resources(state: Any, patient_id: str, need: dict) -> list:
    """Liste les ressources requises qui ne sont pas encore affectées."""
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
        matching_label = "libre" if matching == 1 else "libres"
        detail = (
            f"Médecin {_resource_type_label(specialty)} — "
            f"{matching} {matching_label}"
        )
        other_specialties = len(available_doctors) - matching
        if specialty != "General" and other_specialties:
            other_label = (
                "médecin libre"
                if other_specialties == 1
                else "médecins libres"
            )
            detail += (
                f"; autres spécialités : {other_specialties} {other_label}"
            )
        missing.append(detail)

    bed_type = need.get("bed")
    if bed_type and not assignment.get("bed"):
        available_beds = sum(
            bed.available and bed.type == bed_type
            for bed in state.beds.values()
        )
        bed_label = "soins intensifs" if bed_type == "ICU" else "urgences"
        bed_availability = "libre" if available_beds == 1 else "libres"
        missing.append(f"Lit {bed_label} — {available_beds} {bed_availability}")

    room_type = need.get("room")
    if room_type and not assignment.get("room"):
        available_rooms = sum(
            room.available and room.type == room_type
            for room in state.rooms.values()
        )
        room_availability = "libre" if available_rooms == 1 else "libres"
        missing.append(
            f"Salle {_resource_type_label(room_type)} — "
            f"{available_rooms} {room_availability}"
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
    st.subheader("File d'attente — priorité et besoins restants")
    if not waiting:
        st.success("Aucun patient en attente.")
        return

    st.markdown(
        f"""
        <div class="queue-summary">
            <span class="queue-count">{len(waiting)} patient(s) en attente</span>
            <span>Triés selon la priorité calculée; les cartes montrent les ressources mobilisées et celles qui manquent.</span>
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
            risk_class = risk.lower() if risk in {
                "Critical",
                "High",
                "Medium",
                "Low",
            } else "low"
            assignment = state.assignments.get(patient.id, {})
            missing = _missing_resources(state, patient.id, need)
            allocated = [
                f"{label} {assignment[key]}"
                for key, label in (
                    ("doctor", "Médecin"),
                    ("bed", "Lit"),
                    ("room", "Salle"),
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
                    "Toutes les ressources requises sont affectées"
                    "</li>"
                )
            allocated_html = "".join(
                f'<span class="queue-resource">{escape(item)}</span>'
                for item in allocated
            )
            allocated_section = (
                f"""
                <div class="queue-section-label">Déjà mobilisé</div>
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
                                <div class="queue-risk">{escape(_risk_label(risk))}</div>
                            </div>
                            <span class="queue-priority">Priorité {priority}</span>
                        </div>
                        <div class="queue-section-label">Encore nécessaire</div>
                        <ul class="queue-needs">{missing_html}</ul>
                        {allocated_section}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def _render_resources(state: Any) -> None:
    groups = {
        "Médecins": state.doctors,
        "Infirmiers": state.nurses,
        "Lits": state.beds,
        "Équipements": state.equipment,
        "Salles": state.rooms,
    }
    categories = [name for name, items in groups.items() if items]
    if not categories:
        st.info("Aucune ressource dans ce scénario.")
        return

    st.subheader("Tableau de bord des ressources")
    st.caption(
        "Consultez les disponibilités par catégorie et par type; "
        "les ressources déjà affectées sont reliées à leur patient."
    )
    tabs = st.tabs(categories)
    for tab, category in zip(tabs, categories):
        with tab:
            resources = groups[category]
            grouped = {}
            for resource in resources.values():
                group = getattr(
                    resource,
                    "specialty",
                    getattr(resource, "type", "Général"),
                )
                grouped.setdefault(group, []).append(resource)

            columns = st.columns(min(4, len(grouped)))
            for index, (group, items) in enumerate(sorted(grouped.items())):
                available = sum(resource.available for resource in items)
                columns[index % len(columns)].metric(
                    f"{_resource_type_label(group)} · libres / total",
                    f"{available} / {len(items)}",
                    delta=f"{len(items) - available} occupée(s)",
                    delta_color="off",
                )

            patient_by_resource = {
                resource_id: patient_id
                for patient_id, assignment in state.assignments.items()
                for resource_id in assignment.values()
                if resource_id is not None
            }
            rows = []
            for resource in resources.values():
                patient_id = patient_by_resource.get(resource.id)
                rows.append(
                    {
                        "Type": _resource_type_label(
                            getattr(
                                resource,
                                "specialty",
                                getattr(resource, "type", "Général"),
                            )
                        ),
                        "Ressource": resource.id,
                        "État": (
                            f"Affectée à {patient_id}"
                            if patient_id
                            else "Libre"
                            if resource.available
                            else "Indisponible"
                        ),
                    }
                )
            st.dataframe(rows, use_container_width=True, hide_index=True)


def _render_reasoning(agent: Agent, result: dict) -> None:
    st.subheader("Prédictions de risque")
    predictions = result["predictions"]
    if predictions:
        st.code("\n".join(predictions), language="text")
    else:
        st.info("Aucune prédiction disponible pour cet état.")

    kb = agent.knowledge_base
    derived, trace = result["inference"] or ([], [])
    for conflict in kb.conflicts:
        st.warning(conflict)

    metrics = st.columns(3)
    metrics[0].metric("Faits de base", len(kb.facts))
    metrics[1].metric("Faits dérivés", len(derived))
    metrics[2].metric("Règles", len(kb.rules))

    if derived:
        st.markdown("**Conclusions déduites**")
        st.code("\n".join(derived), language="text")
    else:
        st.info("Aucun fait dérivé pour l'état courant.")

    with st.expander("Voir la trace d'inférence"):
        st.code("\n".join(trace) or "Aucune trace.", language="text")

    with st.expander("Expliquer une conclusion"):
        if derived:
            fact = st.selectbox("Fait à expliquer", derived, key="explain_fact")
            st.code("\n".join(kb.explain(fact)), language="text")
        else:
            st.info("Aucune conclusion à expliquer.")

    with st.expander("Tester une requête par résolution"):
        st.caption(
            "Exemple : RequiresICU(P1). Une variable peut être utilisée, "
            "par exemple RequiresSpecialist(P1,s)."
        )
        with st.form("query_form"):
            query = st.text_input("Requête", value="RequiresICU(P1)")
            submitted = st.form_submit_button("Prouver")
        if submitted:
            try:
                proved, proof_trace = kb.query(query)
            except ValueError as error:
                st.error(f"Requête invalide : {error}")
            else:
                if proved:
                    st.success(f"{query} est prouvé.")
                else:
                    st.warning(f"{query} ne découle pas de la base.")
                st.code("\n".join(proof_trace), language="text")

    with st.expander("Voir les règles"):
        st.code("\n".join(rule.labelled() for rule in kb.rules), language="text")


def _render_decision(state: Any, result: dict) -> None:
    requirements = result["requirements"]
    allocation = result["allocation"]
    execution = result.get("execution", {})
    st.subheader("Besoins déduits")
    if requirements:
        rows = [
            {
                "Patient": patient_id,
                "Risque": need["risk"],
                "Priorité": need["priority"],
                "Urgent": "Oui" if need["urgent"] else "Non",
                "Lit requis": need["bed"] or "-",
                "Spécialité": need["specialty"],
                "Salle": need["room"] or "-",
            }
            for patient_id, need in sorted(
                requirements.items(),
                key=lambda item: -item[1]["priority"],
            )
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.info("Aucun besoin déduit.")

    st.subheader(
        "Affectations appliquées"
        if execution.get("executed")
        else "Allocation proposée"
    )
    assignments = [
        {
            "Patient": patient_id,
            "Médecin": assignment.get("doctor") or "-",
            "Lit": assignment.get("bed") or "-",
            "Salle": assignment.get("room") or "-",
        }
        for patient_id, assignment in allocation.items()
        if isinstance(assignment, dict)
    ]
    if assignments:
        st.dataframe(assignments, use_container_width=True, hide_index=True)
        summary = st.columns(4)
        summary[0].metric("Coût", allocation.get("cost", "-"))
        summary[1].metric("États explorés", allocation.get("expanded", "-"))
        summary[2].metric("Méthode", allocation.get("method", "-"))
        summary[3].metric(
            "Non alloués", len(allocation.get("unallocated", []))
        )
        if allocation.get("unallocated"):
            st.warning(
                "Patients sans ressources : "
                + ", ".join(allocation["unallocated"])
            )
    else:
        st.info("Aucune allocation produite.")

    st.subheader(
        "Actions du plan exécuté"
        if execution.get("executed")
        else "Plan et validation"
    )
    plan = result["plan"]
    if plan:
        st.code(
            "\n".join(f"{index}. {action}" for index, action in enumerate(plan, 1)),
            language="text",
        )
    else:
        st.info("Aucune action dans le plan courant.")

    validation = result["plan_valid"]
    if validation is not None:
        valid, reason = validation
        if valid and execution.get("executed"):
            st.success("Plan validé et exécuté dans la simulation.")
        elif valid:
            st.success(reason)
        else:
            st.error(reason)

def _render_last_event_report(state: Any) -> None:
    report = st.session_state.get("last_event_report")
    if not report:
        return

    st.subheader("Changements effectués et nouveau plan")
    st.info(
        f"{EVENT_LABELS[report['event']['type']]} · "
        f"temps {report['event']['time']}"
    )
    st.write(report["description"])
    detected = [
        CHANGE_LABELS.get(change, change)
        for change in report["changes"]
        if change != "time_changed"
    ]
    if detected:
        st.caption("Changements détectés : " + " ; ".join(detected))

    old_plan_validation = report["previous_plan_validation"]
    if old_plan_validation is not None:
        old_valid, old_reason = old_plan_validation
        if old_valid:
            st.caption(f"Ancien plan après l'événement : {old_reason}.")
        else:
            st.warning(f"Ancien plan invalidé : {old_reason}.")

    columns = st.columns(2)
    previous_executed = report.get("previous_execution", {}).get("executed")
    columns[0].markdown(
        "**Plan précédent (déjà exécuté)**"
        if previous_executed
        else "**Plan précédent**"
    )
    if report["previous_plan"]:
        columns[0].code(
            "\n".join(report["previous_plan"]),
            language="text",
        )
    else:
        columns[0].caption("Aucun plan précédent.")

    columns[1].markdown(
        "**Nouveau plan exécuté**"
        if report.get("new_execution", {}).get("executed")
        else "**Nouveau plan recalculé**"
    )
    if report["new_plan"]:
        columns[1].code(
            "\n".join(
                f"{index}. {action}"
                for index, action in enumerate(report["new_plan"], 1)
            ),
            language="text",
        )
    else:
        columns[1].caption("Aucune action dans le nouveau plan.")

    validation = report["new_plan_validation"]
    if validation is not None:
        valid, reason = validation
        if valid and report.get("new_execution", {}).get("executed"):
            st.success("Nouveau plan validé et exécuté dans la simulation.")
        elif valid:
            st.success(f"Nouveau plan valide : {reason}.")
        else:
            st.error(f"Nouveau plan invalide : {reason}.")

    allocation_rows = [
        {
            "Patient": patient_id,
            "Médecin": assignment.get("doctor") or "-",
            "Lit": assignment.get("bed") or "-",
            "Salle": assignment.get("room") or "-",
        }
        for patient_id, assignment in report["new_allocation"].items()
        if isinstance(assignment, dict) and patient_id in state.patients
    ]
    if allocation_rows:
        st.markdown("**Nouvelle allocation**")
        st.dataframe(
            allocation_rows,
            use_container_width=True,
            hide_index=True,
        )


def _render_event_form(agent: Agent, state: Any) -> None:
    st.subheader("Simuler un événement")
    tab_labels = {
        "NEW_PATIENT": "Arrivée patient",
        "RESOURCE_UNAVAILABLE": "Rendre indisponible",
        "RESOURCE_AVAILABLE": "Rendre disponible",
        "VITALS_UPDATE": "Constantes",
        "PATIENT_DISCHARGED": "Sortie patient",
    }
    tabs = st.tabs(list(tab_labels.values()))
    for tab, event_type in zip(tabs, tab_labels):
        with tab:
            st.markdown(f"**{EVENT_LABELS[event_type]}**")
            _render_event_form_for_type(agent, state, event_type)


def _render_event_form_for_type(
    agent: Agent, state: Any, selected_event: str
) -> None:

    groups = {
        "Médecins": state.doctors,
        "Infirmiers": state.nurses,
        "Lits": state.beds,
        "Équipements": state.equipment,
        "Salles": state.rooms,
    }
    category_resources = {}
    if selected_event in {"RESOURCE_UNAVAILABLE", "RESOURCE_AVAILABLE"}:
        categories = [name for name, items in groups.items() if items]
        if not categories:
            st.warning("Aucune ressource ne peut être modifiée.")
            return
        category = st.selectbox(
            "Catégorie de ressource",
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

    with st.form(f"event_form_{selected_event}"):
        event_time = st.number_input(
            "Temps simulé",
            min_value=state.time,
            value=state.time + 1,
            step=1,
            key=f"event_time_{selected_event}",
        )

        if selected_event == "NEW_PATIENT":
            st.markdown("**Informations du nouveau patient**")
            patient_id = st.text_input("Identifiant", value="")
            patient_age = st.number_input("Âge", min_value=0, value=50)
            symptoms = st.multiselect("Symptômes", SYMPTOMS)
            columns = st.columns(5)
            patient_hr = columns[0].number_input("FC", min_value=0, value=90)
            patient_bp = columns[1].number_input(
                "TA systolique", min_value=0, value=120
            )
            patient_spo2 = columns[2].number_input(
                "SpO2", min_value=0, max_value=100, value=98
            )
            patient_temp = columns[3].number_input("Température", value=37.0)
            patient_resp = columns[4].number_input(
                "Fréq. respiratoire", min_value=0, value=16
            )
        elif selected_event in {"RESOURCE_UNAVAILABLE", "RESOURCE_AVAILABLE"}:
            if selected_event == "RESOURCE_UNAVAILABLE":
                candidates = {
                    resource_id: resource
                    for resource_id, resource in category_resources.items()
                    if resource.available or resource_id in assigned_resource_ids
                }
                state_label = "disponible ou affectée"
            else:
                candidates = {
                    resource_id: resource
                    for resource_id, resource in category_resources.items()
                    if not resource.available
                    and resource_id not in assigned_resource_ids
                }
                state_label = "indisponible et non affectée"
            if candidates:
                resource_id = st.selectbox(
                    f"Ressource {state_label}",
                    list(candidates),
                    format_func=lambda item: (
                        f"{item} — {state_label}"
                    ),
                    key=f"event_resource_{selected_event}",
                )
            else:
                resource_id = None
                st.info(f"Aucune ressource {state_label} dans cette catégorie.")
        elif selected_event == "VITALS_UPDATE":
            candidates = {
                patient_id: patient
                for patient_id, patient in state.patients.items()
                if patient.status != "discharged"
            }
            if not candidates:
                st.info("Aucun patient actif à mettre à jour.")
                patient_id = None
            else:
                patient_id = st.selectbox(
                    "Patient",
                    list(candidates),
                    format_func=lambda item: (
                        f"{item} — {candidates[item].status} | "
                        f"FC {candidates[item].hr}, "
                        f"TA {candidates[item].bp}, "
                        f"SpO2 {candidates[item].spo2}%"
                    ),
                    key="event_patient_VITALS_UPDATE",
                )
            columns = st.columns(5)
            update_hr = columns[0].number_input("Nouvelle FC", min_value=0, value=90)
            update_bp = columns[1].number_input(
                "Nouvelle TA", min_value=0, value=120
            )
            update_spo2 = columns[2].number_input(
                "Nouvelle SpO2", min_value=0, max_value=100, value=98
            )
            update_temp = columns[3].number_input(
                "Nouvelle température", value=37.0
            )
            update_resp = columns[4].number_input(
                "Nouvelle fréquence respiratoire", min_value=0, value=16
            )
        else:
            candidates = {
                patient_id: patient
                for patient_id, patient in state.patients.items()
                if patient.status != "discharged"
            }
            if candidates:
                patient_id = st.selectbox(
                    "Patient à sortir",
                    list(candidates),
                    format_func=lambda item: (
                        f"{item} — "
                        f"{candidates[item].status}"
                    ),
                    key="event_patient_PATIENT_DISCHARGED",
                )
            else:
                patient_id = None
                st.info("Aucun patient à sortir.")

        submitted = st.form_submit_button(
            "Appliquer et recalculer",
            key=f"submit_event_{selected_event}",
        )

    if not submitted:
        return

    if selected_event == "NEW_PATIENT":
        if not patient_id.strip():
            st.error("Saisissez l'identifiant du patient.")
            return
        payload = {
            "patient": {
                "id": patient_id,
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
            st.error("Aucune ressource ne correspond à cette action.")
            return
        payload = {"resource": resource_id}
    elif selected_event == "VITALS_UPDATE":
        if patient_id is None:
            st.error("Aucun patient à mettre à jour.")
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
            st.error("Aucun patient à sortir.")
            return
        payload = {"patient_id": patient_id}

    event = {
        "type": selected_event,
        "time": int(event_time),
        "payload": payload,
    }
    previous_result = st.session_state.last_result
    old_state = agent.state.copy()
    try:
        new_result = agent.handle_event(event)
    except (TypeError, ValueError, KeyError) as error:
        st.error(f"Événement refusé : {error}")
    else:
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


def main() -> None:
    st.set_page_config(
        page_title="Emergency Agent",
        page_icon="🏥",
        layout="wide",
    )
    _apply_app_styles()
    st.markdown(
        """
        <div class="app-hero">
            <div class="app-hero-icon">🏥</div>
            <div class="app-hero-copy">
                <div class="app-hero-kicker">Simulation · aide à la décision</div>
                <h1>Gestion intelligente des urgences</h1>
                <p>Suivre les patients, les ressources et les décisions dans un même espace.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Outil pédagogique de simulation uniquement — aucun diagnostic médical réel."
    )

    uploaded_file = st.file_uploader(
        "Importer un scénario JSON",
        type=["json"],
        help="Le fichier doit respecter le format décrit dans contracts.md.",
    )
    if uploaded_file is None:
        st.info("Importez un scénario JSON pour commencer.")
        return

    content = uploaded_file.getvalue()
    try:
        scenario: Dict[str, Any] = json.loads(content.decode("utf-8"))
        initial_state = load_scenario_data(scenario)
    except UnicodeDecodeError:
        st.error("Le fichier doit être encodé en UTF-8.")
        return
    except json.JSONDecodeError as error:
        st.error(f"JSON invalide : {error}")
        return
    except (KeyError, TypeError, ValueError) as error:
        st.error(f"Format de scénario invalide : {error}")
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
            <span class="scenario-live"><span class="scenario-dot"></span>Simulation active</span>
            <span><strong>Scénario :</strong> {escape(uploaded_file.name)}</span>
            <span><strong>Temps simulé :</strong> {state.time}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.pop("redirect_to_overview", False):
        st.session_state["app_step"] = "Vue d'ensemble"

    step = st.radio(
        "Navigation",
        [
            "Vue d'ensemble",
            "Patients",
            "Ressources",
            "Raisonnement",
            "Décision",
            "Événements",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="app_step",
    )

    if step == "Vue d'ensemble":
        patient_statuses = {
            "En attente": sum(p.status == "waiting" for p in state.patients.values()),
            "En traitement": sum(
                p.status == "under_treatment" for p in state.patients.values()
            ),
            "Transférés": sum(
                p.status == "transferred" for p in state.patients.values()
            ),
            "Sortis": sum(
                p.status == "discharged" for p in state.patients.values()
            ),
        }
        summary = st.columns(4)
        for column, (label, count) in zip(summary, patient_statuses.items()):
            column.metric(label, count)

        requirements = result["requirements"]
        _render_risk_summary(requirements)

        resource_status = st.columns(3)
        resource_status[0].metric(
            "Médecins libres",
            f"{sum(d.available for d in state.doctors.values())}/{len(state.doctors)}",
        )
        for index, bed_type in enumerate(("ICU", "ER"), start=1):
            bed_label = "Soins intensifs" if bed_type == "ICU" else "Urgences"
            beds = [bed for bed in state.beds.values() if bed.type == bed_type]
            resource_status[index].metric(
                f"Lits {bed_label}",
                f"{sum(bed.available for bed in beds)}/{len(beds)} libres",
            )

        other_resources = st.columns(3)
        other_resources[0].metric(
            "Infirmiers libres",
            f"{sum(n.available for n in state.nurses.values())}/{len(state.nurses)}",
        )
        other_resources[1].metric(
            "Salles libres",
            f"{sum(room.available for room in state.rooms.values())}/{len(state.rooms)}",
        )
        other_resources[2].metric(
            "Équipements libres",
            f"{sum(e.available for e in state.equipment.values())}/{len(state.equipment)}",
        )

        _render_patient_queue(state, requirements)

        st.subheader("État hospitalier actuel")
        current_assignments = [
            {
                "Patient": patient_id,
                "Statut": _patient_status(state.patients[patient_id].status),
                "Risque": _risk_label(
                    result["requirements"].get(patient_id, {}).get("risk", "-")
                ),
                "Médecin": assignment.get("doctor") or "-",
                "Lit": assignment.get("bed") or "-",
                "Salle": assignment.get("room") or "-",
            }
            for patient_id, assignment in state.assignments.items()
            if patient_id in state.patients
        ]
        if current_assignments:
            st.dataframe(
                current_assignments,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption(
                "Aucune affectation exécutée dans l'état courant. "
                "Les allocations proposées sont visibles dans l'étape Décision."
            )

        _render_last_event_report(state)

        if result["plan_valid"] is not None:
            valid, reason = result["plan_valid"]
            if valid and result.get("execution", {}).get("executed"):
                st.success(
                    "Plan valide et exécuté; l'état hospitalier a été mis à jour."
                )
            elif valid:
                st.success(reason)
            else:
                st.error(reason)
        st.caption(
            "Utilisez les étapes ci-dessus pour consulter les détails, "
            "la décision et les événements."
        )
    elif step == "Patients":
        _render_patients(state, result["requirements"])
    elif step == "Ressources":
        _render_resources(state)
    elif step == "Raisonnement":
        _render_reasoning(agent, result)
    elif step == "Décision":
        _render_decision(state, result)
    else:
        _render_event_form(agent, state)


if __name__ == "__main__":
    main()
