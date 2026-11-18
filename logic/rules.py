"""Base de règles v1 (propriété de M2, revue par toute l'équipe).

Ajouts par rapport à la liste initiale de ``contracts.md`` :
- R2 contient ``NoDLConflict(x)`` : application de la politique de conflit
  (le DL prime sur le ML pour la criticité) ;
- R4 : ``DL_Risk(x,High,p) AND p>0.7 -> HighRisk(x)`` (symétrie avec R3) ;
- R9 : ``RequiresUrgentEvaluation(x) -> RequiresBed(x)`` pour produire
  ``RequiresBed`` déjà présent dans le vocabulaire.
"""

RULES_V1 = [
    # Preuves ML / DL -> niveau de risque
    "DL_Risk(x,Critical,p) AND p>0.8 -> CriticalRisk(x)",
    "ML_Risk(x,Critical,p) AND p>0.8 AND NoDLConflict(x) -> CriticalRisk(x)",
    "ML_Risk(x,High,p) AND p>0.7 -> HighRisk(x)",
    "DL_Risk(x,High,p) AND p>0.7 -> HighRisk(x)",
    # Connaissance explicite
    "HasSymptom(x,ChestPain) AND LowBloodPressure(x) -> HighRisk(x)",
    # Risque -> besoins
    "HighRisk(x) -> RequiresUrgentEvaluation(x)",
    "CriticalRisk(x) -> RequiresUrgentEvaluation(x)",
    "CriticalRisk(x) -> RequiresICU(x)",
    "RequiresUrgentEvaluation(x) -> RequiresBed(x)",
    # Symptômes -> spécialiste
    "HasSymptom(x,ChestPain) -> RequiresSpecialist(x,Cardiology)",
    "HasSymptom(x,ShortnessOfBreath) -> RequiresSpecialist(x,Pulmonology)",
    "HasSymptom(x,Headache) -> RequiresSpecialist(x,Neurology)",
    "HasSymptom(x,Dizziness) -> RequiresSpecialist(x,Neurology)",
    "HasSymptom(x,AbdominalPain) -> RequiresSpecialist(x,Surgery)",
    "HasSymptom(x,Trauma) -> RequiresSpecialist(x,Orthopedics)",
    # Symptômes -> salle
    "HasSymptom(x,AbdominalPain) -> RequiresRoom(x,Exam)",
    "HasSymptom(x,Trauma) -> RequiresRoom(x,Radiology)",
]

# Priorités partagées avec M5 (plus grand = plus urgent).
PRIORITIES = {"Critical": 10, "High": 6, "Medium": 3, "Low": 1}

# Quand plusieurs spécialistes sont requis, le premier de cette liste est la
# spécialité principale transmise à la recherche.
SPECIALTY_ORDER = [
    "Cardiology",
    "Pulmonology",
    "Neurology",
    "Surgery",
    "Orthopedics",
    "General",
]

RISK_LABELS = ("Low", "Medium", "High", "Critical")
