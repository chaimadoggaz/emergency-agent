# Contrats partagés

> Tout nom de prédicat doit être écrit exactement comme dans ce fichier. Toute
> modification est annoncée à l'équipe.

## Prédicats v1

### Entités

- `Patient(p)`
- `Doctor(d)`
- `Nurse(n)`
- `Bed(b)`
- `Equipment(e)`
- `Room(r)`

### Propriétés

- `Age(p,n)`
- `HeartRate(p,n)`
- `OxygenSaturation(p,n)`
- `Temperature(p,n)`
- `RespRate(p,n)`
- `LowBloodPressure(p)`
- `HasSymptom(p,s)`
- `Specialty(d,s)`
- `Type(b,ICU|ER)`

### Tension artérielle

`bp` représente la tension systolique en mmHg. `LowBloodPressure(p)` est
produit si `bp < 90`.

### État

- `PatientWaiting(p)`
- `Available(x)`
- `NotAvailable(x)`
- `DoctorAssigned(p,d)`
- `BedAssigned(p,b)`
- `PatientAssignedToICU(p)`
- `InICU(p)`
- `Monitored(p)`

### Preuves

- `ML_Risk(p,label,prob)`
- `DL_Risk(p,label,prob)`

### Faits dérivés

- `HighRisk(p)`
- `CriticalRisk(p)`
- `RequiresUrgentEvaluation(p)`
- `RequiresICU(p)`
- `RequiresSpecialist(p,s)`
- `RequiresBed(p)`
- `RequiresRoom(p,t)`

### Labels de risque

Les labels exacts sont : `Low`, `Medium`, `High`, `Critical`.

## Constantes autorisées

### Spécialités

`General`, `Cardiology`, `Pulmonology`, `Neurology`, `Surgery`,
`Orthopedics`

### Symptômes

`ChestPain`, `ShortnessOfBreath`, `Fever`, `AbdominalPain`, `Headache`,
`Dizziness`, `Trauma`

### Types de salle

`Exam`, `Radiology`

## Signatures partagées

### M1 — Environment et agent

```python
load_scenario(path) -> State
apply_event(state, event) -> State
state_to_facts(state) -> list[str]
execute_plan(state, plan) -> State
detect_changes(old_state, new_state)
plan_still_valid(plan, state)
```

Après validation réussie par M5, M1 applique les actions du plan à une copie
de l'état : affectations, disponibilité des ressources et statut des patients.
Le plan invalide n'est jamais appliqué.

### M3 — Machine Learning

```python
ml_predict(features: dict) -> ("High", 0.87)
```

### M4 — Deep Learning

```python
dl_predict(sequence: list) -> ("Critical", 0.91)
```

`sequence` est `patient.vitals_history` : des lignes `[hr, bp_sys, spo2]`,
de la plus ancienne à la plus récente, sans colonne de temps.

- 5 mesures ou plus : les 5 dernières sont utilisées (les ajouts de
  `VITALS_UPDATE` sont donc acceptés) ;
- 3 ou 4 mesures : complétées à gauche en répétant la plus ancienne ;
- 0 à 2 mesures : `InsufficientHistoryError` (sous-classe de `ValueError`).
  L'agent n'ajoute alors aucun `DL_Risk` pour ce patient, la KB produit
  `NoDLConflict(x)` et le ML décide seul.

La probabilité est arrondie à 2 décimales et plafonnée à 0.99. Détails :
`dl/README.md`.

### M2 — Logique

```python
kb = KnowledgeBase()
kb.add_facts(list[str])
kb.add_rules(rules)
kb.forward_chain() -> faits dérivés + trace
kb.query("RequiresICU(P1)") -> (bool, trace)
kb.get_requirements() -> {
    "P1": {"icu": True, "specialty": "Cardiology", "priority": 10}
}
```

Priorités : `Critical` = 10, `High` = 6, `Medium` = 3, `Low` = 1. Une
valeur plus grande indique une urgence plus élevée.

### M5 — Recherche et planification

```python
search(
    requirements,
    state,
    method="astar"|"ucs",
) -> {
    "P1": {"doctor": "D1", "bed": "ICU1"},
    "...": "...",
    "unallocated": ["P3"],
    "cost": 14,
    "expanded": 97,
    "duration_ms": 1.25,
    "method": "astar",
}
make_plan(allocation, state) -> liste ordonnée d'actions
validate_plan(plan, state) -> (ok, reason)
```

Si les ressources ne permettent pas de servir tous les patients en attente,
la recherche retourne la meilleure allocation faisable selon le coût pondéré
par priorité et énumère les patients omis dans `unallocated`. Ces patients
restent en attente et ne reçoivent aucune action dans le plan.

## Format de scénario JSON

```json
{
  "patients": [
    {
      "id": "P1",
      "age": 65,
      "hr": 110,
      "bp": 90,
      "spo2": 88,
      "temp": 38.2,
      "resp_rate": 24,
      "symptoms": ["ChestPain"],
      "vitals_history": []
    }
  ],
  "doctors": [{"id": "D1", "specialty": "Cardiology"}],
  "beds": [{"id": "ICU1", "type": "ICU"}],
  "equipment": [],
  "rooms": []
}
```

Les champs attendus sont `patients` (`id`, `age`, `hr`, `bp`, `spo2`, `temp`,
`resp_rate`, `symptoms`, `vitals_history`). L'identifiant `id` est la seule
information d'identité du patient partagée entre les modules. `doctors` contient
`id` et `specialty`,
`beds` (`id`, `type` avec `ICU|ER`), `equipment` et `rooms` (`id`, `type`
avec `Exam|Radiology`).

## Événements

Les types d'événements sont `NEW_PATIENT`, `RESOURCE_UNAVAILABLE`,
`RESOURCE_AVAILABLE`, `VITALS_UPDATE` et `PATIENT_DISCHARGED`. Chaque événement
contient `type`, `time` et `payload`.

```json
{
  "type": "RESOURCE_UNAVAILABLE",
  "time": 12,
  "payload": {"resource": "ICU1"}
}
```

Les payloads utilisent `patient` pour `NEW_PATIENT`, `patient_id` pour
`VITALS_UPDATE` et `PATIENT_DISCHARGED`, et `resource` pour les changements de
disponibilité. Une mise à jour des constantes contient `hr`, `bp` et `spo2`,
avec `temp` et `resp_rate` optionnels. Elle remet un patient actif en attente
de réévaluation; un patient sorti ne peut pas recevoir de mise à jour.

Un événement `RESOURCE_UNAVAILABLE` sur une ressource affectée retire cette
affectation et remet le patient en attente afin que l'agent puisse replanifier.
`RESOURCE_AVAILABLE` ne peut pas rendre disponible une ressource qui est encore
affectée.

## Règles v1

```text
DL_Risk(x,Critical,p) AND p>0.8 -> CriticalRisk(x)
ML_Risk(x,Critical,p) AND p>0.8 AND NoDLConflict(x) -> CriticalRisk(x)
ML_Risk(x,High,p) AND p>0.7 -> HighRisk(x)
DL_Risk(x,High,p) AND p>0.7 -> HighRisk(x)
HasSymptom(x,ChestPain) AND LowBloodPressure(x) -> HighRisk(x)
HighRisk(x) -> RequiresUrgentEvaluation(x)
CriticalRisk(x) -> RequiresUrgentEvaluation(x)
CriticalRisk(x) -> RequiresICU(x)
RequiresUrgentEvaluation(x) -> RequiresBed(x)
HasSymptom(x,ChestPain) -> RequiresSpecialist(x,Cardiology)
HasSymptom(x,ShortnessOfBreath) -> RequiresSpecialist(x,Pulmonology)
HasSymptom(x,Headache) -> RequiresSpecialist(x,Neurology)
HasSymptom(x,Dizziness) -> RequiresSpecialist(x,Neurology)
HasSymptom(x,AbdominalPain) -> RequiresSpecialist(x,Surgery)
HasSymptom(x,Trauma) -> RequiresSpecialist(x,Orthopedics)
HasSymptom(x,AbdominalPain) -> RequiresRoom(x,Exam)
HasSymptom(x,Trauma) -> RequiresRoom(x,Radiology)
ML_Risk(x,Critical,p) AND DL_Risk(x,High,q) -> HighRisk(x)
DL_Risk(x,Critical,p) -> HighRisk(x)
```

En cas de divergence entre les prédictions ML et DL, la prédiction DL prime
pour déterminer la criticité.

Mise en œuvre (M2) : le fait auxiliaire `NoDLConflict(x)` est produit par la
KB lorsqu'aucun `DL_Risk` n'existe pour `x` ou que le DL prédit aussi
`Critical`. Ainsi un `ML_Risk(x,Critical,_)` contredit par le DL ne produit
pas `CriticalRisk(x)`.

Filet de sécurité (R18, R19) : un ML `Critical` contredit par un DL `High`
donne au moins `HighRisk`, et un DL `Critical` sous le seuil de 0.8 donne
`HighRisk` (urgent, lit ER, pas d'ICU). Un DL `Low` confiant continue de
primer sur un ML `Critical`.

### Format de `get_requirements()` (M2 -> M5)

```python
{
  "P1": {
    "icu": True,                 # RequiresICU(P1)
    "bed": "ICU",                # "ICU" | "ER" (RequiresBed) | None
    "specialty": "Cardiology",   # spécialité principale ("General" par défaut)
    "specialties": ["Cardiology", "Pulmonology"],
    "room": None,                # "Exam" | "Radiology" | None
    "urgent": True,              # RequiresUrgentEvaluation(P1)
    "waiting": True,             # PatientWaiting(P1)
    "risk": "Critical",
    "priority": 10,
  }
}
```

La KB doit être reconstruite à chaque cycle : appeler `kb.reset_facts()` (ou
créer une nouvelle `KnowledgeBase()`) avant `kb.add_facts(...)`.
