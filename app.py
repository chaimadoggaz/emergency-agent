"""Interface visuelle Streamlit pour charger un scénario JSON."""

import json
from typing import Any, Dict

import streamlit as st

from agent.agent import Agent
from dl import dl_predict
from environment.loader import load_scenario_data
from logic import KnowledgeBase


st.set_page_config(
    page_title="Emergency Agent",
    page_icon="🏥",
    layout="wide",
)
st.title("Agent IA - Gestion des urgences")
st.caption("Simulation d'aide à la décision, sans diagnostic médical réel.")

uploaded_file = st.file_uploader(
    "Importer un scénario JSON",
    type=["json"],
    help="Le fichier doit respecter le format décrit dans contracts.md.",
)

if uploaded_file is None:
    st.info("Importez un fichier JSON pour commencer.")
    st.stop()

try:
    raw_data = uploaded_file.getvalue().decode("utf-8")
    scenario: Dict[str, Any] = json.loads(raw_data)
    state = load_scenario_data(scenario)
except UnicodeDecodeError:
    st.error("Le fichier doit être encodé en UTF-8.")
    st.stop()
except json.JSONDecodeError as error:
    st.error(f"JSON invalide : {error}")
    st.stop()
except (KeyError, TypeError, ValueError) as error:
    st.error(f"Format de scénario invalide : {error}")
    st.stop()

scenario_key = f"{uploaded_file.name}:{uploaded_file.size}"
if st.session_state.get("scenario_key") != scenario_key:
    st.session_state.scenario_key = scenario_key
    st.session_state.agent = Agent(
        state, dl_predictor=dl_predict, knowledge_base=KnowledgeBase()
    )
    st.session_state.last_result = st.session_state.agent.run_cycle()

agent = st.session_state.agent
result = st.session_state.last_result

st.success(f"Scénario chargé : {uploaded_file.name}")

summary_columns = st.columns(5)
summary_columns[0].metric("Patients", len(state.patients))
summary_columns[1].metric("Médecins", len(state.doctors))
summary_columns[2].metric("Lits", len(state.beds))
summary_columns[3].metric("Équipements", len(state.equipment))
summary_columns[4].metric("Salles", len(state.rooms))

st.subheader("Patients")
st.dataframe(
    [
        {
            "ID": patient.id,
            "Âge": patient.age,
            "FC": patient.hr,
            "TA systolique": patient.bp,
            "SpO2": patient.spo2,
            "Température": patient.temp,
            "Symptômes": ", ".join(patient.symptoms),
            "Statut": patient.status,
        }
        for patient in state.patients.values()
    ],
    use_container_width=True,
    hide_index=True,
)

st.subheader("Ressources")
resource_columns = st.columns(5)
resource_columns[0].write("**Médecins**")
resource_columns[0].dataframe(
    [
        {"ID": doctor.id, "Spécialité": doctor.specialty,
         "Disponible": doctor.available}
        for doctor in state.doctors.values()
    ],
    use_container_width=True,
    hide_index=True,
)
resource_columns[1].write("**Lits**")
resource_columns[1].dataframe(
    [
        {"ID": bed.id, "Type": bed.type, "Disponible": bed.available}
        for bed in state.beds.values()
    ],
    use_container_width=True,
    hide_index=True,
)
resource_columns[2].write("**Infirmiers**")
resource_columns[2].dataframe(
    [
        {"ID": nurse.id, "Disponible": nurse.available}
        for nurse in state.nurses.values()
    ],
    use_container_width=True,
    hide_index=True,
)
resource_columns[3].write("**Salles**")
resource_columns[3].dataframe(
    [
        {"ID": room.id, "Type": room.type, "Disponible": room.available}
        for room in state.rooms.values()
    ],
    use_container_width=True,
    hide_index=True,
)
resource_columns[4].write("**Équipements**")
resource_columns[4].dataframe(
    [
        {"ID": equipment.id, "Type": equipment.type,
         "Disponible": equipment.available}
        for equipment in state.equipment.values()
    ],
    use_container_width=True,
    hide_index=True,
)

st.subheader("Faits générés")
st.code("\n".join(result["facts"]), language="text")

st.subheader("Prédictions ML / DL")
if result["predictions"]:
    st.code("\n".join(result["predictions"]), language="text")
else:
    st.info(
        "Aucune prédiction : modèle ML non connecté, et le DL exige au "
        "moins 3 mesures dans l'historique."
    )

st.subheader("Base de connaissances et inférence")
kb: KnowledgeBase = agent.knowledge_base

with st.expander("Preuves ML / DL saisies à la main (test M2)"):
    st.caption(
        "En attendant les modèles M3/M4, ajoutez un fait par ligne, par "
        "exemple DL_Risk(P1,Critical,0.91). Ils sont ajoutés aux faits du "
        "cycle courant pour le raisonnement affiché ci-dessous."
    )
    manual_text = st.text_area(
        "Faits de preuve",
        key="manual_evidence",
        placeholder="ML_Risk(P1,High,0.87)\nDL_Risk(P1,Critical,0.91)",
    )

manual_facts = [
    line.strip() for line in manual_text.splitlines() if line.strip()
]
requirements = result["requirements"]
derived, chain_trace = (
    result["inference"] if result["inference"] else ([], [])
)
if manual_facts:
    try:
        kb.reset_facts()
        kb.add_facts(result["facts"] + manual_facts)
        derived, chain_trace = kb.forward_chain()
        requirements = kb.get_requirements()
        st.caption(f"{len(manual_facts)} fait(s) de preuve manuel(s) pris en compte.")
    except ValueError as error:
        st.error(f"Fait invalide : {error}")
        kb.reset_facts()
        kb.add_facts(result["facts"])
        derived, chain_trace = kb.forward_chain()
        requirements = kb.get_requirements()

for conflict in kb.conflicts:
    st.warning(conflict)

kb_columns = st.columns(3)
kb_columns[0].metric("Faits de base", len(kb.facts))
kb_columns[1].metric("Faits dérivés", len(derived))
kb_columns[2].metric("Règles", len(kb.rules))

(
    derived_tab,
    trace_tab,
    explain_tab,
    query_tab,
    rules_tab,
) = st.tabs(
    [
        "Faits dérivés",
        "Trace du chaînage avant",
        "Explication",
        "Requête (résolution)",
        "Règles",
    ]
)

with derived_tab:
    if derived:
        st.code("\n".join(derived), language="text")
    else:
        st.info("Aucun fait dérivé pour l'état courant.")

with trace_tab:
    st.code("\n".join(chain_trace) or "Aucune trace.", language="text")

with explain_tab:
    if derived:
        explained_fact = st.selectbox(
            "Fait à expliquer", options=derived, key="explain_fact"
        )
        st.code("\n".join(kb.explain(explained_fact)), language="text")
    else:
        st.info("Aucun fait dérivé à expliquer.")

with query_tab:
    st.caption(
        "La requête est niée puis réfutée par résolution. Une variable "
        "(minuscule) peut être utilisée, par exemple RequiresSpecialist(P1,s)."
    )
    with st.form("query_form"):
        query_text = st.text_input("Requête", value="RequiresICU(P1)")
        query_submitted = st.form_submit_button("Prouver")
    if query_submitted:
        try:
            proved, proof_trace = kb.query(query_text)
        except ValueError as error:
            st.error(f"Requête invalide : {error}")
        else:
            if proved:
                st.success(f"{query_text} est prouvé (clause vide obtenue).")
            else:
                st.error(f"{query_text} ne découle pas de la base.")
            st.code("\n".join(proof_trace), language="text")

with rules_tab:
    st.code("\n".join(rule.labelled() for rule in kb.rules), language="text")
    with st.expander("Forme clausale"):
        st.code("\n".join(kb.clauses()), language="text")

st.subheader("Requirements déduits")
if requirements:
    st.dataframe(
        [
            {
                "Patient": patient_id,
                "Risque": need["risk"],
                "Priorité": need["priority"],
                "Urgent": need["urgent"],
                "USI": need["icu"],
                "Lit": need["bed"] or "-",
                "Spécialité": need["specialty"],
                "Autres spécialités": ", ".join(need["specialties"][1:]) or "-",
                "Salle": need["room"] or "-",
            }
            for patient_id, need in sorted(
                requirements.items(),
                key=lambda item: -item[1]["priority"],
            )
        ],
        use_container_width=True,
        hide_index=True,
    )
    with st.expander("Format JSON transmis à M5"):
        st.json(requirements)
else:
    st.info("Aucun requirement : aucun patient dans la base.")

st.subheader("Allocation des ressources")
if result["allocation"]:
    st.json(result["allocation"])
else:
    st.info("En cours de développement : recherche M5 non connectée.")

st.subheader("Plan d'actions")
if result["plan"]:
    st.code("\n".join(result["plan"]), language="text")
else:
    st.info("En cours de développement : planning M5 non connecté.")

st.subheader("Validation du plan")
if result["plan_valid"] is not None:
    valid, reason = result["plan_valid"]
    if valid:
        st.success("Plan valide")
    else:
        st.error(f"Plan invalide : {reason}")
else:
    st.info("En cours de développement : validation du plan non connectée.")

st.subheader("Événements et replanification")
event_labels = {
    "NEW_PATIENT": "Arrivée d'un patient",
    "RESOURCE_UNAVAILABLE": "Ressource indisponible",
    "RESOURCE_AVAILABLE": "Ressource disponible",
    "VITALS_UPDATE": "Mise à jour des constantes",
    "PATIENT_DISCHARGED": "Sortie d'un patient",
}

if "show_event_form" not in st.session_state:
    st.session_state.show_event_form = False

if st.button("Événements", type="primary"):
    st.session_state.show_event_form = not st.session_state.show_event_form

if st.session_state.get("event_message"):
    st.success(st.session_state.pop("event_message"))

if not st.session_state.show_event_form:
    st.info("Cliquez sur « Événements » pour modifier l'état du scénario.")
else:
    st.markdown("### Nouveau changement d'état")
    st.caption(
        "Choisissez un type d'événement : seuls les champs nécessaires "
        "à ce cas seront affichés."
    )

    selected_event = st.selectbox(
        "1. Type d'événement",
        options=list(event_labels),
        format_func=lambda value: event_labels[value],
    )

    resource_groups = {
        "Médecins": state.doctors,
        "Infirmiers": state.nurses,
        "Lits": state.beds,
        "Équipements": state.equipment,
        "Salles": state.rooms,
    }
    resource_category = None
    category_resources = {}
    if selected_event in {"RESOURCE_UNAVAILABLE", "RESOURCE_AVAILABLE"}:
        resource_category = st.selectbox(
            "2. Catégorie de ressource",
            options=[
                category
                for category, resources in resource_groups.items()
                if resources
            ],
        )
        category_resources = resource_groups[resource_category]

    with st.form("event_form"):
        event_time = st.number_input(
            "3. Temps de l'événement"
            if selected_event in {
                "RESOURCE_UNAVAILABLE",
                "RESOURCE_AVAILABLE",
            }
            else "2. Temps de l'événement",
            min_value=0,
            value=int(state.time) + 1,
            step=1,
        )

        if selected_event == "NEW_PATIENT":
            st.markdown("#### Informations du nouveau patient")
            patient_id = st.text_input("Identifiant", value="P13")
            patient_age = st.number_input("Âge", min_value=0, value=50, step=1)
            patient_symptoms = st.multiselect(
                "Symptômes",
                [
                    "ChestPain",
                    "ShortnessOfBreath",
                    "Fever",
                    "AbdominalPain",
                    "Headache",
                    "Dizziness",
                    "Trauma",
                ],
            )
            patient_columns = st.columns(5)
            patient_hr = patient_columns[0].number_input(
                "FC", min_value=0, value=90
            )
            patient_bp = patient_columns[1].number_input(
                "TA systolique", min_value=0, value=120
            )
            patient_spo2 = patient_columns[2].number_input(
                "SpO2", min_value=0, max_value=100, value=98
            )
            patient_temp = patient_columns[3].number_input(
                "Température", value=37.0
            )
            patient_resp = patient_columns[4].number_input(
                "Fréq. respiratoire", min_value=0, value=16
            )
        elif selected_event in {"RESOURCE_UNAVAILABLE", "RESOURCE_AVAILABLE"}:
            st.markdown("#### Ressource concernée")
            expected_availability = selected_event == "RESOURCE_UNAVAILABLE"
            matching_resources = {
                resource_id: resource
                for resource_id, resource in category_resources.items()
                if resource.available == expected_availability
            }
            if not matching_resources:
                state_label = (
                    "disponible"
                    if expected_availability
                    else "indisponible"
                )
                st.warning(
                    f"Aucune ressource {state_label} dans cette catégorie."
                )
                resource_id = None
            else:
                resource_id = st.selectbox(
                    "Identifiant de la ressource",
                    options=list(matching_resources),
                    format_func=lambda resource: (
                        f"{resource} — "
                        f"{'disponible' if matching_resources[resource].available else 'indisponible'}"
                    ),
                )
        elif selected_event == "VITALS_UPDATE":
            st.markdown("#### Nouvelles constantes du patient")
            update_patient_id = st.selectbox(
                "Patient",
                options=list(state.patients),
                format_func=lambda patient_id: (
                    f"{patient_id} — {state.patients[patient_id].status} | "
                    f"FC {state.patients[patient_id].hr}, "
                    f"TA {state.patients[patient_id].bp}, "
                    f"SpO2 {state.patients[patient_id].spo2}%"
                ),
            )
            vitals_columns = st.columns(5)
            update_hr = vitals_columns[0].number_input(
                "FC", min_value=0, value=90
            )
            update_bp = vitals_columns[1].number_input(
                "TA systolique", min_value=0, value=120
            )
            update_spo2 = vitals_columns[2].number_input(
                "SpO2", min_value=0, max_value=100, value=98
            )
            update_temp = vitals_columns[3].number_input(
                "Température", value=37.0
            )
            update_resp = vitals_columns[4].number_input(
                "Fréq. respiratoire", min_value=0, value=16
            )
        else:
            st.markdown("#### Patient sortant")
            discharge_patients = {
                patient_id: patient
                for patient_id, patient in state.patients.items()
                if patient.status != "discharged"
            }
            discharge_patient_id = st.selectbox(
                "Patient",
                options=list(discharge_patients),
                format_func=lambda patient_id: (
                    f"{patient_id} — "
                    f"{discharge_patients[patient_id].status}"
                ),
            )

        submitted = st.form_submit_button("Appliquer l'événement")

    if submitted:
        if selected_event == "NEW_PATIENT":
            event_data = {
                "type": selected_event,
                "time": int(event_time),
                "payload": {
                    "patient": {
                        "id": patient_id,
                        "age": int(patient_age),
                        "hr": int(patient_hr),
                        "bp": int(patient_bp),
                        "spo2": int(patient_spo2),
                        "temp": float(patient_temp),
                        "resp_rate": int(patient_resp),
                        "symptoms": patient_symptoms,
                        "vitals_history": [],
                    }
                },
            }
        elif selected_event in {"RESOURCE_UNAVAILABLE", "RESOURCE_AVAILABLE"}:
            if resource_id is None:
                st.error("Sélectionnez une ressource correspondant à l'action.")
                st.stop()
            event_data = {
                "type": selected_event,
                "time": int(event_time),
                "payload": {"resource": resource_id},
            }
        elif selected_event == "VITALS_UPDATE":
            event_data = {
                "type": selected_event,
                "time": int(event_time),
                "payload": {
                    "patient_id": update_patient_id,
                    "hr": int(update_hr),
                    "bp": int(update_bp),
                    "spo2": int(update_spo2),
                    "temp": float(update_temp),
                    "resp_rate": int(update_resp),
                },
            }
        else:
            event_data = {
                "type": selected_event,
                "time": int(event_time),
                "payload": {"patient_id": discharge_patient_id},
            }

        try:
            st.session_state.last_result = agent.handle_event(event_data)
            st.session_state.event_message = (
                "Événement appliqué et état recalculé."
            )
            st.rerun()
        except (TypeError, ValueError) as error:
            st.error(f"Événement refusé : {error}")
