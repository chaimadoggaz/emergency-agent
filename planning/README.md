# planning/ : planification d'actions (M5)

Ce module transforme une allocation en **séquence ordonnée d'actions** et vérifie qu'elle est valide. La recherche choisit *quelle* configuration obtenir ; le planificateur détermine *comment* y arriver en respectant les préconditions.

## Utilisation

```python
from planning import make_plan, validate_plan

plan = make_plan(allocation, state)          # liste de chaînes
ok, reason = validate_plan(plan, state)      # (True, "Plan valide") ou (False, raison)
```

`allocation` est la sortie de `search()`. Les clés qui ne sont pas des patients (`cost`, `expanded`, `duration_ms`, `method`, `unallocated`) sont ignorées. Les patients non servis ne reçoivent aucune action.

### Exemple de plan

```
AssignDoctor(P1,D1)
ReserveICUBed(P1,ICU1)
UrgentEvaluation(P1)
TransferToICU(P1)
StartMonitoring(P1)
AssignDoctor(P3,D2)
AssignRoom(P3,EXAM1)
UrgentEvaluation(P3)
```

## Actions

| Action | Préconditions | Effets |
|---|---|---|
| `AssignDoctor(p,d)` | Patient en attente, `d` est un médecin disponible, pas encore de médecin pour `p` | `DoctorAssigned(p,d)`, `d` indisponible |
| `ReserveICUBed(p,b)` | Patient en attente, `b` est un lit ICU disponible | `BedAssigned(p,b)`, `PatientAssignedToICU(p)`, `b` indisponible |
| `ReserveBed(p,b)` | Patient en attente, `b` est un lit disponible | `BedAssigned(p,b)`, `b` indisponible |
| `AssignRoom(p,s)` | Patient en attente, `s` est une salle disponible | `RoomAssigned(p,s)`, `s` indisponible |
| `UrgentEvaluation(p)` | Patient en attente, médecin affecté | `Evaluated(p)` |
| `TransferToICU(p)` | Lit ICU réservé, patient évalué | `InICU(p)`, statut `transferred` |
| `StartMonitoring(p)` | Lit réservé, patient évalué | `Monitored(p)` |
| `CancelReservation(p,r)` | `r` est actuellement réservée pour `p` | `r` redevient disponible |

Les schémas complets sont dans `actions.py` ; `python -m planning.actions` génère le tableau en Markdown.
Après validation réussie, l'agent M1 exécute les actions sur une copie de
l'état et conserve les affectations ainsi que les changements de disponibilité.

## Construction du plan (`make_plan`)

1. **Annulations d'abord** : pour chaque patient en attente qui détient une ressource différente de celle de la nouvelle allocation, `CancelReservation` est émise (cas du re-planning après un changement).
2. **Puis, patient par patient** (par priorité décroissante) : affectation du médecin, réservation du lit (ICU ou non), de la salle, évaluation, transfert ICU si besoin, surveillance.
3. Une ressource **déjà détenue** par le patient n'est pas réservée une seconde fois.
4. Un patient sans lit n'a ni réservation de lit, ni transfert, ni surveillance.

## Validation (`validate_plan`)

Le plan est rejoué sur une **copie** de l'état. La première action dont une précondition échoue est rejetée avec la raison : patient ou ressource inconnus, ressource indisponible, mauvais type de ressource (médecin, lit, salle, lit ICU), patient non en attente, ressource déjà affectée, annulation d'une réservation inexistante, transfert ou surveillance avant évaluation, évaluation sans médecin.

## Limites connues

- `make_plan` ne reçoit pas les besoins du patient (signature figée dans `contracts.md`) : `UrgentEvaluation` est donc émise pour tout patient servi.
- La précondition `CriticalRisk(p)` de `ReserveICUBed` n'est pas vérifiée ici. Elle est garantie en amont, car la recherche ne propose un lit ICU qu'aux patients qui le requièrent.
- `RoomAssigned` et `Evaluated` sont des prédicats internes au planificateur : ils n'apparaissent pas dans `contracts.md`.

## Tests

```bash
python -m pytest tests/ -v
```