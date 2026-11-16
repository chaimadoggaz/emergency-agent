# Vocabulaire partagé des prédicats

> Tout nom de prédicat doit être écrit exactement comme dans ce fichier. Toute
> modification doit être validée par l'équipe.

## Faits d'entrée

| Nom | Arguments | Signification |
|---|---|---|
| `Patient` | `(p)` | Identifie un patient |
| `Age` | `(p,n)` | Âge du patient |
| `HeartRate` | `(p,n)` | Fréquence cardiaque du patient |
| `OxygenSaturation` | `(p,n)` | Saturation en oxygène du patient |
| `Temperature` | `(p,n)` | Température du patient |
| `RespRate` | `(p,n)` | Fréquence respiratoire du patient |
| `LowBloodPressure` | `(p)` | Pression artérielle basse |
| `NormalBloodPressure` | `(p)` | Pression artérielle normale |
| `HighBloodPressure` | `(p)` | Pression artérielle élevée |
| `HasSymptom` | `(p,s)` | Symptôme présenté par le patient |
| `Doctor` | `(d)` | Identifie un médecin |
| `Specialty` | `(d,s)` | Spécialité d'un médecin |
| `Nurse` | `(n)` | Identifie un infirmier ou une infirmière |
| `Bed` | `(b)` | Identifie un lit |
| `Type` | `(b,t)` | Type d'un lit |
| `Available` | `(r)` | Ressource disponible |
| `NotAvailable` | `(r)` | Ressource indisponible |
| `PatientWaiting` | `(p)` | Patient en attente |
| `UnderTreatment` | `(p)` | Patient en cours de traitement |
| `DoctorAssigned` | `(p,d)` | Médecin affecté au patient |
| `PatientAssignedToICU` | `(p)` | Patient affecté aux soins intensifs |
| `PatientAssignedToBed` | `(p,b)` | Patient affecté à un lit |

## Faits d'apprentissage

| Nom | Arguments | Signification |
|---|---|---|
| `ML_Risk` | `(p,label,prob)` | Risque prédit par le modèle ML |
| `DL_Risk` | `(p,label,prob)` | Risque prédit par le modèle DL |

`label` doit être l'une des constantes `Low`, `Medium`, `High` ou `Critical`.

## Faits dérivés

| Nom | Arguments | Signification |
|---|---|---|
| `HighRisk` | `(p)` | Patient présentant un risque élevé |
| `CriticalRisk` | `(p)` | Patient présentant un risque critique |
| `RequiresUrgentEvaluation` | `(p)` | Patient nécessitant une évaluation urgente |
| `RequiresICU` | `(p)` | Patient nécessitant les soins intensifs |
| `RequiresSpecialist` | `(p,specialty)` | Patient nécessitant un spécialiste |
| `RequiresEmergencyBed` | `(p)` | Patient nécessitant un lit d'urgence |
| `RequiresDoctor` | `(p)` | Patient nécessitant un médecin |

## Constantes autorisées

### Symptômes

`ChestPain`, `ShortnessOfBreath`, `Fever`, `AbdominalPain`, `Headache`,
`Dizziness`

### Spécialités

`Cardiology`, `General`, `Neurology`

### Types de lit

`ICU`, `EMERGENCY`
