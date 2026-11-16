# Vocabulaire partagé des prédicats

> Tout nom de prédicat doit être écrit exactement comme dans ce fichier. Toute
> modification doit être validée par l'équipe.

## Faits d'entrée

| Nom | Arguments | Signification | Produit par |
|---|---|---|---|
| `Patient` | `(p)` | Identifie un patient | `env/facts.py` (M1) |
| `Age` | `(p,n)` | Âge du patient | `env/facts.py` (M1) |
| `HeartRate` | `(p,n)` | Fréquence cardiaque du patient | `env/facts.py` (M1) |
| `OxygenSaturation` | `(p,n)` | Saturation en oxygène du patient | `env/facts.py` (M1) |
| `Temperature` | `(p,n)` | Température du patient | `env/facts.py` (M1) |
| `RespRate` | `(p,n)` | Fréquence respiratoire du patient | `env/facts.py` (M1) |
| `LowBloodPressure` | `(p)` | Pression artérielle basse | `env/facts.py` (M1) |
| `NormalBloodPressure` | `(p)` | Pression artérielle normale | `env/facts.py` (M1) |
| `HighBloodPressure` | `(p)` | Pression artérielle élevée | `env/facts.py` (M1) |
| `HasSymptom` | `(p,s)` | Symptôme présenté par le patient | `env/facts.py` (M1) |
| `Doctor` | `(d)` | Identifie un médecin | `env/facts.py` (M1) |
| `Specialty` | `(d,s)` | Spécialité d'un médecin | `env/facts.py` (M1) |
| `Nurse` | `(n)` | Identifie un infirmier ou une infirmière | `env/facts.py` (M1) |
| `Bed` | `(b)` | Identifie un lit | `env/facts.py` (M1) |
| `Type` | `(b,t)` | Type d'un lit | `env/facts.py` (M1) |
| `Available` | `(r)` | Ressource disponible | `env/facts.py` (M1) |
| `NotAvailable` | `(r)` | Ressource indisponible | `env/facts.py` (M1) |
| `PatientWaiting` | `(p)` | Patient en attente | `env/facts.py` (M1) |
| `UnderTreatment` | `(p)` | Patient en cours de traitement | `env/facts.py` (M1) |
| `DoctorAssigned` | `(p,d)` | Médecin affecté au patient | `env/facts.py` (M1) |
| `PatientAssignedToICU` | `(p)` | Patient affecté aux soins intensifs | `env/facts.py` (M1) |
| `PatientAssignedToBed` | `(p,b)` | Patient affecté à un lit | `env/facts.py` (M1) |

## Faits d'apprentissage

| Nom | Arguments | Signification | Produit par |
|---|---|---|---|
| `ML_Risk` | `(p,label,prob)` | Risque prédit par le modèle ML | M3 via l'agent |
| `DL_Risk` | `(p,label,prob)` | Risque prédit par le modèle DL | M4 via l'agent |

`label` doit être l'une des constantes `Low`, `Medium`, `High` ou `Critical`.

## Faits dérivés

| Nom | Arguments | Signification | Produit par |
|---|---|---|---|
| `HighRisk` | `(p)` | Patient présentant un risque élevé | Règles de M2 |
| `CriticalRisk` | `(p)` | Patient présentant un risque critique | Règles de M2 |
| `RequiresUrgentEvaluation` | `(p)` | Patient nécessitant une évaluation urgente | Règles de M2 |
| `RequiresICU` | `(p)` | Patient nécessitant les soins intensifs | Règles de M2 |
| `RequiresSpecialist` | `(p,specialty)` | Patient nécessitant un spécialiste | Règles de M2 |
| `RequiresEmergencyBed` | `(p)` | Patient nécessitant un lit d'urgence | Règles de M2 |
| `RequiresDoctor` | `(p)` | Patient nécessitant un médecin | Règles de M2 |

## Constantes autorisées

### Symptômes

`ChestPain`, `ShortnessOfBreath`, `Fever`, `AbdominalPain`, `Headache`,
`Dizziness`

### Spécialités

`Cardiology`, `General`, `Neurology`

### Types de lit

`ICU`, `EMERGENCY`
