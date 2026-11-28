# M2 — Moteur logique

Le module `logic/` permet à l'agent de **raisonner** sur ce qu'il sait et
d'**expliquer** ses conclusions. Il reçoit des faits (environnement M1 +
prédictions ML/DL de M3/M4), applique des règles, et produit les besoins de
chaque patient pour la recherche (M5).

Tout est écrit en Python pur : unification, chaînage avant et résolution sont
implémentés à la main, sans bibliothèque de logique (exigence du guide, §5.5).

> Système de simulation et d'aide à la décision à but pédagogique. Il ne
> fournit aucun diagnostic ni recommandation médicale réelle.

---

## Sommaire

1. [Place dans l'agent](#1-place-dans-lagent)
2. [Démarrage rapide](#2-démarrage-rapide)
   - [Lancer une démo pour tester le module](#lancer-une-démo-pour-tester-le-module)
   - [Exemple d'exécution de demo.py](#exemple-dexécution-de-demopy)
3. [API](#3-api)
4. [Syntaxe des faits et des règles](#4-syntaxe-des-faits-et-des-règles)
5. [Organisation des fichiers](#5-organisation-des-fichiers)
6. [Unification](#6-unification)
7. [Chaînage avant (déduction)](#7-chaînage-avant-déduction)
8. [Résolution par réfutation](#8-résolution-par-réfutation)
9. [Base de règles v1](#9-base-de-règles-v1)
10. [Politique de conflit ML / DL](#10-politique-de-conflit-ml--dl)
11. [Besoins transmis à M5](#11-besoins-transmis-à-m5)
12. [Intégration avec l'agent (M1)](#12-intégration-avec-lagent-m1)
13. [Tests](#13-tests)
14. [Limites connues](#14-limites-connues)

---

## 1. Place dans l'agent

```text
M1 state_to_facts ─┐
                   ├─► KnowledgeBase ─► chaînage avant ─► get_requirements() ─► M5 search
M3/M4 ML_Risk,     │        │
      DL_Risk ─────┘        └─► query() : preuve par résolution (traces pour le rapport/démo)
```

- Le **chaînage avant** répond à « que puis-je conclure de tout ce que je
  sais ? ». Il tourne à chaque cycle de l'agent.
- La **résolution** répond à « cette affirmation précise est-elle prouvable,
  et comment ? ». Elle sert aux preuves formelles et aux explications.

## 2. Démarrage rapide

```python
from logic import KnowledgeBase

kb = KnowledgeBase()                       # charge automatiquement RULES_V1
kb.add_facts([
    "Patient(P1)",
    "HasSymptom(P1,ChestPain)",
    "LowBloodPressure(P1)",
    "DL_Risk(P1,Critical,0.91)",
])

derived, trace = kb.forward_chain()        # faits dérivés + trace
ok, proof = kb.query("RequiresICU(P1)")    # (True, trace de résolution)
print("\n".join(kb.explain("RequiresICU(P1)")))
print(kb.get_requirements())
```

### Lancer une démo pour tester le module

Toutes les commandes se lancent **depuis la racine du projet**
(`emergency-agent/`), après `pip install -r requirements.txt`.

**1. Démo en console (aucune dépendance en dehors de Python)**

```bash
python -m logic.demo
```

Le script charge le scénario A (`demo/scenarios/three_patients_one_critical.json`) avec le
loader de M1, ajoute des prédictions ML/DL écrites à la main (en attendant
M3/M4), puis affiche dans l'ordre :

| Section | Contenu |
|---|---|
| 1 | 3 exemples d'unification (2 succès, 1 échec) |
| 2 | Conversion de chaque règle en clause |
| 3 | Trace complète du chaînage avant |
| 4 | 3 arbres de déduction (`explain`) |
| 5 | 3 preuves par résolution : vraie, fausse, avec variable |
| 6 | Politique de conflit ML/DL |
| 7 | Besoins transmis à M5 (JSON) |

Pour garder les traces dans un fichier (utile pour le rapport) :

```bash
python -m logic.demo > report/traces_m2.txt
```

Sous Windows, si la console affiche mal les accents :

```powershell
$env:PYTHONIOENCODING="utf-8"; python -m logic.demo
```

**2. Tests automatiques**

```bash
python -m pytest tests/test_logic.py -v
```

**3. Démo dans l'interface graphique**

```bash
streamlit run app.py
```

1. Importer `demo/scenarios/three_patients_one_critical.json`.
2. Section **Base de connaissances et inférence** : ouvrir *Preuves ML / DL
   saisies à la main* et coller :
   ```text
   ML_Risk(P1,High,0.87)
   DL_Risk(P1,Critical,0.91)
   ```
3. Parcourir les onglets : *Faits dérivés*, *Trace du chaînage avant*,
   *Explication* (choisir `RequiresICU(P1)`), *Requête (résolution)* (taper
   `RequiresICU(P1)` puis **Prouver**), *Règles*.
4. Vérifier le tableau **Requirements déduits** : P1 doit être `Critical`,
   priorité 10, USI.
5. Tester le conflit ML/DL : remplacer les preuves par
   `ML_Risk(P1,Critical,0.95)` et `DL_Risk(P1,Medium,0.7)`. Un avertissement
   de conflit apparaît et P1 n'est plus critique par ce chemin (il reste
   `High` grâce à douleur thoracique + TA basse).
6. Tester la replanification : bouton **Événements**, puis
   *Mise à jour des constantes* ; la KB est reconstruite et les conclusions
   recalculées.

**4. Petit test interactif en Python**

```python
from logic import KnowledgeBase

kb = KnowledgeBase()
kb.add_facts(["Patient(P1)", "DL_Risk(P1,Critical,0.91)"])
ok, trace = kb.query("RequiresICU(P1)")
print(ok)                 # True
print("\n".join(trace))   # trace de résolution
```

### Exemple d'exécution de demo.py

Sortie réelle de `python -m logic.demo` (extraits ; les parties coupées sont
signalées par `...`) :

```text
======================================================================
1. Unification
======================================================================
Unifier RequiresSpecialist(x,Cardiology) et RequiresSpecialist(P1,Cardiology)
  x := P1
  Cardiology = Cardiology : déjà identiques
  succès : theta = {x/P1}

Unifier DL_Risk(x,Critical,p) et DL_Risk(P1,Critical,0.91)
  x := P1
  Critical = Critical : déjà identiques
  p := 0.91
  succès : theta = {p/0.91, x/P1}

Unifier HasSymptom(x,ChestPain) et HasSymptom(P2,Fever)
  x := P2
  échec : constantes différentes ChestPain != Fever

======================================================================
2. Règles en forme clausale
======================================================================
R1: DL_Risk(x,Critical,p) AND p>0.8 -> CriticalRisk(x)
    = ~(DL_Risk(x,Critical,p) AND p>0.8) | CriticalRisk(x)
    = ~DL_Risk(x,Critical,p) | ~(p>0.8) | CriticalRisk(x)
R2: ML_Risk(x,Critical,p) AND p>0.8 AND NoDLConflict(x) -> CriticalRisk(x)
    = ~(ML_Risk(x,Critical,p) AND p>0.8 AND NoDLConflict(x)) | CriticalRisk(x)
    = ~ML_Risk(x,Critical,p) | ~(p>0.8) | ~NoDLConflict(x) | CriticalRisk(x)
...

======================================================================
3. Chaînage avant (scénario A)
======================================================================
=== Chaînage avant ===
Faits de politique : NoDLConflict(P1)
[itération 1] R1: DL_Risk(x,Critical,p) AND p>0.8 -> CriticalRisk(x)
    theta = {p/0.91, x/P1}
    à partir de DL_Risk(P1,Critical,0.91), 0.91>0.8
    => CriticalRisk(P1)
[itération 1] R3: ML_Risk(x,High,p) AND p>0.7 -> HighRisk(x)
    theta = {p/0.87, x/P1}
    à partir de ML_Risk(P1,High,0.87), 0.87>0.7
    => HighRisk(P1)
[itération 1] R6: HighRisk(x) -> RequiresUrgentEvaluation(x)
    theta = {x/P1}
    à partir de HighRisk(P1)
    => RequiresUrgentEvaluation(P1)
[itération 1] R8: CriticalRisk(x) -> RequiresICU(x)
    theta = {x/P1}
    à partir de CriticalRisk(P1)
    => RequiresICU(P1)
...
[itération 1] R16: HasSymptom(x,AbdominalPain) -> RequiresRoom(x,Exam)
    theta = {x/P3}
    à partir de HasSymptom(P3,AbdominalPain)
    => RequiresRoom(P3,Exam)
Point fixe atteint après 2 itération(s) : 9 fait(s) dérivé(s).

======================================================================
4. Arbres de déduction
======================================================================
RequiresICU(P1)   [R8, theta = {x/P1}]
  CriticalRisk(P1)   [R1, theta = {p/0.91, x/P1}]
    DL_Risk(P1,Critical,0.91)   [fait]
    0.91>0.8   [prédicat intégré : vrai]

RequiresSpecialist(P1,Cardiology)   [R10, theta = {x/P1}]
  HasSymptom(P1,ChestPain)   [fait]

RequiresRoom(P3,Exam)   [R16, theta = {x/P3}]
  HasSymptom(P3,AbdominalPain)   [fait]

======================================================================
5. Résolution
======================================================================
Requête : RequiresICU(P1) ?
On ajoute la négation de la requête à la KB : ~RequiresICU(P1)
Recherche d'une réfutation (résolution linéaire) :
Étape 1 :
  clause but    : ~RequiresICU(P1)
  résolue avec  : ~CriticalRisk(x_1) | RequiresICU(x_1)   [R8]
  unificateur   : {x_1/P1}
  résolvante    : ~CriticalRisk(P1)
Étape 2 :
  clause but    : ~CriticalRisk(P1)
  résolue avec  : ~DL_Risk(x_2,Critical,p_2) | ~(p_2>0.8) | CriticalRisk(x_2)   [R1]
  unificateur   : {x_2/P1}
  résolvante    : ~DL_Risk(P1,Critical,p_2) | ~(p_2>0.8)
Étape 3 :
  clause but    : ~DL_Risk(P1,Critical,p_2) | ~(p_2>0.8)
  résolue avec  : DL_Risk(P1,Critical,0.91)   [fait]
  unificateur   : {p_2/0.91}
  résolvante    : ~(0.91>0.8)
Étape 4 :
  clause but    : ~(0.91>0.8)
  résolue avec  : prédicat intégré : 0.91>0.8 est VRAI
  unificateur   : {}
  résolvante    : [] (clause vide)
Clause vide obtenue : KB AND ~Q est insatisfiable, donc KB |= RequiresICU(P1)
--> résultat : True

Requête : RequiresICU(P2) ?
On ajoute la négation de la requête à la KB : ~RequiresICU(P2)
Recherche d'une réfutation (résolution linéaire) :
Exploration :
  ~RequiresICU(P2) résolu avec R8
    ~CriticalRisk(P2) résolu avec R1
      aucune clause ne contient DL_Risk(P2,Critical,p_2) positif -> échec de la branche
    ~CriticalRisk(P2) résolu avec R2
      aucune clause ne contient ML_Risk(P2,Critical,p_3) positif -> échec de la branche
Aucune clause vide n'a pu être dérivée : RequiresICU(P2) ne découle pas de la KB.
--> résultat : False

Requête : RequiresSpecialist(P3,s) ?
...
Réponse : RequiresSpecialist(P3,Surgery)   {s/Surgery}
--> résultat : True

======================================================================
6. Politique de conflit ML/DL
======================================================================
=== Chaînage avant ===
Conflit P9 : ML=Critical, DL=Medium -> politique : le DL prime, le Critical du ML est ignoré pour la criticité.
Point fixe atteint après 1 itération(s) : 0 fait(s) dérivé(s).
CriticalRisk(P9) dérivé ? False

======================================================================
7. Besoins transmis à la recherche (M5)
======================================================================
{
  "P1": {
    "icu": true,
    "bed": "ICU",
    "specialty": "Cardiology",
    "specialties": ["Cardiology", "Pulmonology"],
    "room": null,
    "urgent": true,
    "waiting": true,
    "risk": "Critical",
    "priority": 10
  },
  "P2": { "icu": false, "bed": null, "specialty": "General", "risk": "Medium", "priority": 3, ... },
  "P3": { "icu": false, "bed": null, "specialty": "Surgery", "room": "Exam", "risk": "Low", "priority": 1, ... }
}
```

**Comment lire ce résultat :**

- Section 3 : la prédiction DL (`0.91 > 0.8`) rend P1 critique, ce qui
  entraîne l'USI ; les symptômes donnent les spécialistes et la salle.
- Section 5 : la preuve de `RequiresICU(P1)` remonte jusqu'au fait
  `DL_Risk(P1,Critical,0.91)` (critère « done when » du guide pour M2).
- Section 6 : un ML `Critical` contredit par le DL ne rend pas le patient
  critique.
- Section 7 : P1 passe en premier (priorité 10) et demande l'USI et un
  cardiologue.

## 3. API

Signatures conformes à [contracts.md](../contracts.md).

| Méthode | Retour | Rôle |
|---|---|---|
| `KnowledgeBase(rules=None, load_default_rules=True)` | — | Crée la KB ; charge `RULES_V1` par défaut |
| `add_fact(str)` / `add_facts(list[str])` | — | Ajoute des faits clos ; doublons ignorés |
| `add_rule(str)` / `add_rules(list[str])` | — | Ajoute des règles, nommées `R1`, `R2`, … ; doublons ignorés |
| `reset_facts()` | — | Vide les faits, garde les règles (à appeler à chaque cycle) |
| `forward_chain()` | `(list[str], list[str])` | Faits dérivés + trace de déduction |
| `query("RequiresICU(P1)")` | `(bool, list[str])` | Preuve par résolution + trace |
| `explain("RequiresICU(P1)")` | `list[str]` | Arbre de déduction d'un fait dérivé |
| `get_requirements()` | `dict` | Besoins par patient pour M5 (§11) |
| `clauses()` | `list[str]` | Conversion des règles en forme clausale |
| `ask("RequiresSpecialist(P1,s)")` | `list[str]` | Tous les faits connus qui s'unifient au motif |
| `facts` / `all_facts()` | `list[str]` | Faits de base / tous les faits connus |
| `conflicts` | `list[str]` | Conflits ML/DL détectés au dernier chaînage |

`get_requirements()`, `explain()`, `ask()` et `all_facts()` lancent le
chaînage avant automatiquement si des faits ou règles ont changé : impossible
d'obtenir un résultat périmé.

## 4. Syntaxe des faits et des règles

Convention de type Prolog :

| Élément | Règle | Exemples |
|---|---|---|
| Variable | commence par une minuscule | `x`, `p`, `s` |
| Constante | commence par une majuscule, ou est un nombre | `P1`, `ChestPain`, `Critical`, `72`, `0.91` |
| Prédicat | commence par une majuscule | `HasSymptom`, `DL_Risk` |
| Comparaison | `> < >= <= = !=` entre deux termes | `p>0.8` |
| Règle | prémisses séparées par `AND` (ou `&`), puis `->` | `A(x) AND p>0.8 -> B(x)` |

- Les nombres deviennent de vrais `int`/`float` : `0.91>0.8` est une
  comparaison numérique.
- Un **fait** ne peut pas contenir de variable (`Patient(x)` est refusé).
- Une **règle** doit être *sûre* : toute variable de la conclusion ou d'une
  comparaison doit apparaître dans une prémisse ordinaire.
  `Patient(x) -> RequiresSpecialist(x,s)` est refusée car rien ne fixe `s`.

## 5. Organisation des fichiers

| Fichier | Contenu |
|---|---|
| [terms.py](terms.py) | Classes `Var`, `Const`, `Atom`, `Comparison`, `Rule` ; parseur ; substitutions (`walk`, `substitute`) ; choix du prochain littéral (`select_literal`) |
| [unify.py](unify.py) | Algorithme d'unification avec trace |
| [rules.py](rules.py) | `RULES_V1`, `PRIORITIES`, `SPECIALTY_ORDER` |
| [kb.py](kb.py) | `KnowledgeBase` : faits, chaînage avant, politique ML/DL, `query`, `explain`, `get_requirements` |
| [resolution.py](resolution.py) | Conversion en clauses, négation de la requête, résolution linéaire avec trace |
| [demo.py](demo.py) | Affiche toutes les traces demandées pour le rapport |

Tous les objets logiques sont des `dataclass` **immuables** (`frozen=True`) :
ils sont hachables, on peut donc les mettre dans des ensembles et
dictionnaires pour tester en O(1) si un fait est déjà connu.

### Substitutions

Une substitution est un dictionnaire `{Var: Terme}`, affiché `{x/P1, p/0.91}`.

- `walk(t, theta)` suit les chaînes de liaisons : si `x → y` et `y → P1`,
  alors `walk(x) = P1`.
- `substitute(atome, theta)` remplace les variables :
  `CriticalRisk(x)` avec `{x/P1}` donne `CriticalRisk(P1)`.

### Prédicats intégrés (comparaisons)

`Comparison.evaluate(theta)` renvoie :

| Résultat | Signification | Exemple |
|---|---|---|
| `True` | la comparaison est vraie | `p>0.8` avec `{p/0.91}` |
| `False` | fausse, ou sans sens (comparer un symbole à un nombre) | `p>0.8` avec `{p/0.75}` ; `s>0.8` avec `{s/Cardiology}` |
| `None` | une variable est encore libre : à évaluer plus tard | `p>0.8` avec `{}` |

`=` et `!=` fonctionnent sur tout type de constante ; `>`, `<`, `>=`, `<=`
uniquement sur des nombres.

`select_literal` utilise le `None` pour traiter d'abord les atomes : dans
`DL_Risk(x,Critical,p) AND p>0.8`, on unifie `DL_Risk(...)` (ce qui lie `p`)
avant d'évaluer `p>0.8`.

## 6. Unification

**Objectif :** trouver la substitution la plus générale qui rend deux
expressions identiques.

**Algorithme** (Robinson, version termes plats) :

1. prédicats ou arités différents → échec ;
2. sinon on compare les arguments deux à deux, en appliquant les liaisons déjà
   trouvées (`walk`) :
   - termes identiques → on continue ;
   - un des deux est une variable → on la lie (`x := P1`) ;
   - deux constantes différentes → échec.

La substitution passée en entrée n'est jamais modifiée (copie), ce qui permet
à la résolution de revenir en arrière et d'essayer une autre branche.

**Exemples** (sortie réelle de `python -m logic.demo`) :

```text
Unifier RequiresSpecialist(x,Cardiology) et RequiresSpecialist(P1,Cardiology)
  x := P1
  Cardiology = Cardiology : déjà identiques
  succès : theta = {x/P1}

Unifier DL_Risk(x,Critical,p) et DL_Risk(P1,Critical,0.91)
  x := P1
  Critical = Critical : déjà identiques
  p := 0.91
  succès : theta = {p/0.91, x/P1}

Unifier HasSymptom(x,ChestPain) et HasSymptom(P2,Fever)
  x := P2
  échec : constantes différentes ChestPain != Fever
```

### Le test d'occurrence

En logique du premier ordre complète, unifier `x` avec `f(x)` donnerait
`x := f(x)`, soit le terme infini `f(f(f(...)))`. Le *test d'occurrence*
refuse de lier une variable à un terme qui la contient.

Nos termes sont **plats** : uniquement des variables et des constantes, sans
symbole de fonction. Une variable `x` ne peut donc « apparaître » dans l'autre
terme que si cet autre terme **est** `x` lui-même, et ce cas est traité avant
toute liaison (« déjà identiques »). Aucune substitution cyclique ne peut
apparaître.

Exemple avec chaîne : unifier `Same(x,y)` avec `Same(y,x)`.

1. `x` avec `y` : variables différentes → `x := y`.
2. `y` avec `x` : `walk(x) = y`, donc `y` avec `y` → identiques, rien à lier.

Résultat `{x/y}`. Sans `walk`, l'étape 2 aurait créé la boucle `x → y → x`.

> Si des symboles de fonction étaient ajoutés plus tard, il faudrait ajouter
> un test d'occurrence explicite dans `_bind`.

## 7. Chaînage avant (déduction)

**Objectif :** dériver tous les faits qui découlent des faits et des règles.

```text
1. charger les faits de base (provenance : « fait »)
2. ajouter les faits de politique (NoDLConflict, §10)
3. répéter :
       pour chaque règle :
           trouver TOUTES les substitutions qui satisfont ses prémisses
           construire la conclusion
           si elle est nouvelle : la mémoriser avec (règle, theta, faits utilisés)
   jusqu'à ce qu'un passage complet n'ajoute rien  ← point fixe
```

La recherche des substitutions (`_match`) est un petit retour arrière :
prendre la prochaine prémisse (via `select_literal`) ; si c'est une
comparaison, l'évaluer ; si c'est un atome, l'unifier avec chaque fait du même
prédicat (index par prédicat), puis continuer avec les prémisses restantes.

**Terminaison :** les règles n'inventent jamais de nouvelles constantes ; le
nombre de faits possibles est donc fini et le point fixe est toujours atteint.

**Trace** (extrait réel, scénario A) :

```text
[itération 1] R1: DL_Risk(x,Critical,p) AND p>0.8 -> CriticalRisk(x)
    theta = {p/0.91, x/P1}
    à partir de DL_Risk(P1,Critical,0.91), 0.91>0.8
    => CriticalRisk(P1)
[itération 1] R8: CriticalRisk(x) -> RequiresICU(x)
    theta = {x/P1}
    à partir de CriticalRisk(P1)
    => RequiresICU(P1)
```

### Arbre de déduction (`explain`)

Chaque fait dérivé mémorise sa règle et ses faits support ; `explain`
remonte donc la preuve jusqu'aux faits de départ :

```text
RequiresICU(P1)   [R8, theta = {x/P1}]
  CriticalRisk(P1)   [R1, theta = {p/0.91, x/P1}]
    DL_Risk(P1,Critical,0.91)   [fait]
    0.91>0.8   [prédicat intégré : vrai]
```

On voit directement la prédiction DL alimenter le raisonnement logique.

## 8. Résolution par réfutation

**Principe :** pour prouver `Q`, on suppose `~Q` et on montre que cela mène à
une contradiction (la clause vide `[]`). Si `KB ∧ ¬Q` est insatisfiable,
alors `KB ⊨ Q`.

### Étape 1 : conversion en clauses

`A ∧ B → C` ≡ `¬(A ∧ B) ∨ C` (élimination de l'implication) ≡ `¬A ∨ ¬B ∨ C`
(De Morgan). Affiché par `kb.clauses()` :

```text
R1: DL_Risk(x,Critical,p) AND p>0.8 -> CriticalRisk(x)
    = ~(DL_Risk(x,Critical,p) AND p>0.8) | CriticalRisk(x)
    = ~DL_Risk(x,Critical,p) | ~(p>0.8) | CriticalRisk(x)
```

Un fait est une clause à un seul littéral positif. La requête niée `~Q` est
la clause but de départ.

### Étape 2 : résolution

On prend un littéral négatif de la clause but, on cherche une clause contenant
le même littéral **positif**, on les unifie, on supprime la paire et on fusionne
le reste. On recommence jusqu'à la clause vide.

### Choix d'implémentation

- **Résolution linéaire (SLD)** : chaque étape résout la dernière clause but
  avec une règle ou un fait. C'est la stratégie de Prolog ; elle est
  **complète pour les clauses de Horn** (toutes nos règles le sont) et donne
  une trace lisible.
- **Renommage des variables** : à chaque utilisation, les variables d'une
  règle sont renommées (`x_1`, `x_2`, …) pour éviter de mélanger les liaisons
  de deux usages différents.
- **Retour arrière** : `solve()` est un générateur ; si une branche échoue,
  on essaie le fait ou la règle suivante.
- **Comparaisons** : un but `~(0.91>0.8)` n'est pas résolu contre une clause,
  il est **évalué** ; vrai → supprimé, faux → la branche échoue.
- **Faits de base seulement** : `query` part des faits d'origine, pas des
  résultats du chaînage avant. Sinon la preuve serait une simple lecture de
  `RequiresICU(P1)` ; ici elle doit remonter jusqu'à `DL_Risk`.
- **Limites de sécurité** de profondeur et de nombre d'étapes, au cas où une
  règle récursive serait ajoutée.

### Trace d'une preuve réussie

```text
Requête : RequiresICU(P1) ?
On ajoute la négation de la requête à la KB : ~RequiresICU(P1)
Recherche d'une réfutation (résolution linéaire) :
Étape 1 :
  clause but    : ~RequiresICU(P1)
  résolue avec  : ~CriticalRisk(x_1) | RequiresICU(x_1)   [R8]
  unificateur   : {x_1/P1}
  résolvante    : ~CriticalRisk(P1)
Étape 2 :
  clause but    : ~CriticalRisk(P1)
  résolue avec  : ~DL_Risk(x_2,Critical,p_2) | ~(p_2>0.8) | CriticalRisk(x_2)   [R1]
  unificateur   : {x_2/P1}
  résolvante    : ~DL_Risk(P1,Critical,p_2) | ~(p_2>0.8)
Étape 3 :
  clause but    : ~DL_Risk(P1,Critical,p_2) | ~(p_2>0.8)
  résolue avec  : DL_Risk(P1,Critical,0.91)   [fait]
  unificateur   : {p_2/0.91}
  résolvante    : ~(0.91>0.8)
Étape 4 :
  clause but    : ~(0.91>0.8)
  résolue avec  : prédicat intégré : 0.91>0.8 est VRAI
  unificateur   : {}
  résolvante    : [] (clause vide)
Clause vide obtenue : KB AND ~Q est insatisfiable, donc KB |= RequiresICU(P1)
```

### Trace d'un échec

Quand aucune réfutation n'existe, la trace montre l'arbre exploré et la
raison de chaque échec :

```text
Requête : RequiresICU(P2) ?
Exploration :
  ~RequiresICU(P2) résolu avec R8
    ~CriticalRisk(P2) résolu avec R1
      aucune clause ne contient DL_Risk(P2,Critical,p_2) positif -> échec de la branche
    ~CriticalRisk(P2) résolu avec R2
      aucune clause ne contient ML_Risk(P2,Critical,p_3) positif -> échec de la branche
Aucune clause vide n'a pu être dérivée : RequiresICU(P2) ne découle pas de la KB.
```

### Requête avec variable

La résolution trouve aussi la valeur des variables :

```text
Requête : RequiresSpecialist(P3,s) ?
...
Réponse : RequiresSpecialist(P3,Surgery)   {s/Surgery}
```

### Chaînage avant ou résolution ?

| | Chaînage avant | Résolution |
|---|---|---|
| Question | Que puis-je conclure ? | Q est-elle prouvable ? |
| Direction | des faits vers les conclusions | de la requête vers les faits |
| Usage dans l'agent | à chaque cycle, pour `get_requirements` | preuves et explications (rapport, démo) |
| Trace | règles déclenchées + arbres `explain` | étapes de résolution jusqu'à `[]` |

## 9. Base de règles v1

Définie dans [rules.py](rules.py) ; les règles sont numérotées dans l'ordre.

| # | Règle | Origine |
|---|---|---|
| R1 | `DL_Risk(x,Critical,p) AND p>0.8 -> CriticalRisk(x)` | contrat |
| R2 | `ML_Risk(x,Critical,p) AND p>0.8 AND NoDLConflict(x) -> CriticalRisk(x)` | contrat, **modifiée** (§10) |
| R3 | `ML_Risk(x,High,p) AND p>0.7 -> HighRisk(x)` | contrat |
| R4 | `DL_Risk(x,High,p) AND p>0.7 -> HighRisk(x)` | **ajoutée** : sinon un DL « High » serait ignoré |
| R5 | `HasSymptom(x,ChestPain) AND LowBloodPressure(x) -> HighRisk(x)` | contrat |
| R6 | `HighRisk(x) -> RequiresUrgentEvaluation(x)` | contrat |
| R7 | `CriticalRisk(x) -> RequiresUrgentEvaluation(x)` | contrat |
| R8 | `CriticalRisk(x) -> RequiresICU(x)` | contrat |
| R9 | `RequiresUrgentEvaluation(x) -> RequiresBed(x)` | **ajoutée** : `RequiresBed` existait sans règle qui le produise |
| R10–R15 | symptôme → `RequiresSpecialist(x,…)` | contrat |
| R16–R17 | symptôme → `RequiresRoom(x,Exam\|Radiology)` | contrat |

Constantes associées :

- `PRIORITIES = {Critical: 10, High: 6, Medium: 3, Low: 1}` (accord M2/M5) ;
- `SPECIALTY_ORDER = [Cardiology, Pulmonology, Neurology, Surgery,
  Orthopedics, General]` : ordre de gravité pour choisir la spécialité
  principale (§11).

Pour ajouter une règle : l'écrire dans `RULES_V1`, ajouter un test, puis
mettre à jour [contracts.md](../contracts.md) et prévenir l'équipe.

## 10. Politique de conflit ML / DL

**Règle d'équipe :** quand ML et DL ne sont pas d'accord, **le DL prime pour
la criticité**.

**Justification :** le modèle ML ne voit qu'une photo de l'état actuel ; le
LSTM/GRU voit les 5 dernières mesures et donc la **tendance**. Un patient peut
sembler stable maintenant mais se dégrader rapidement, ou paraître critique
sur une mesure bruitée tout en étant stable. Pour la criticité, l'information
temporelle est plus fiable.

**Mise en œuvre :** une clause de Horn ne peut pas exprimer « s'il n'existe
**pas** de fait DL contradictoire » (c'est une négation). Cette vérification
est donc faite en Python (`_policy_facts`), sous l'hypothèse du monde clos
(*négation par échec*), puis exposée comme un fait ordinaire :

- aucun `DL_Risk` pour le patient → `NoDLConflict(P)` ;
- le DL dit aussi `Critical` → `NoDLConflict(P)` ;
- le DL dit autre chose → pas de `NoDLConflict(P)`, et le conflit est
  journalisé.

R2 exige `NoDLConflict(x)` : le ML ne peut rendre un patient critique que si
le DL ne le contredit pas. La règle reste une clause de Horn ; chaînage avant
et résolution fonctionnent normalement.

| Faits | `NoDLConflict` | R2 | Résultat |
|---|---|---|---|
| `ML_Risk(P,Critical,0.92)`, pas de DL | oui | se déclenche | **CriticalRisk** |
| `ML_Risk(P,Critical,0.92)`, `DL_Risk(P,Critical,0.6)` | oui (accord) | se déclenche | **CriticalRisk** |
| `ML_Risk(P,Critical,0.95)`, `DL_Risk(P,Medium,0.7)` | **non** | bloquée | pas critique : le DL prime |
| `ML_Risk(P,Critical,0.65)`, pas de DL | oui | non (0.65 ≤ 0.8) | pas critique |
| `ML_Risk(P,High,0.87)`, `DL_Risk(P,Critical,0.91)` | oui | non | **CriticalRisk** via R1 |

Trace d'un conflit :

```text
Conflit P9 : ML=Critical, DL=Medium -> politique : le DL prime, le Critical du ML est ignoré pour la criticité.
```

## 11. Besoins transmis à M5

`get_requirements()` renvoie, pour chaque `Patient(P)` :

```python
{
  "P1": {
    "icu": True,                                 # RequiresICU(P1)
    "bed": "ICU",                                # "ICU" | "ER" (RequiresBed) | None
    "specialty": "Cardiology",                   # spécialité principale
    "specialties": ["Cardiology", "Pulmonology"],# toutes, triées par gravité
    "room": None,                                # "Exam" | "Radiology" | None
    "urgent": True,                              # RequiresUrgentEvaluation(P1)
    "waiting": True,                             # PatientWaiting(P1)
    "risk": "Critical",
    "priority": 10,
  }
}
```

**Calcul du risque :** `Critical` si `CriticalRisk(P)` ; sinon `High` si
`HighRisk(P)` ; sinon `Medium` si un `ML_Risk` ou `DL_Risk` vaut `Medium` ;
sinon `Low`. La priorité vient de `PRIORITIES`.

**Pourquoi une spécialité principale *et* une liste ?**

- le contrat et l'allocation de M5 attribuent **un** médecin par patient
  (`{"doctor": "D1"}`, action `AssignDoctor(P1,D1)`) ;
- exiger toutes les spécialités pourrait rendre le problème insoluble : le
  scénario A n'a pas de pneumologue, P1 n'aurait alors aucune allocation ;
- choisir la plus grave est une décision de connaissance, donc du ressort de
  M2, et rend le résultat déterministe ;
- la liste complète permet à M5 de pénaliser finement les écarts : spécialité
  principale = 0, autre spécialité de la liste = petite pénalité, généraliste
  = pénalité plus forte.

Résultat réel du scénario A :

| Patient | risk | priority | icu | bed | specialty | room |
|---|---|---|---|---|---|---|
| P1 | Critical | 10 | True | ICU | Cardiology | — |
| P2 | Medium | 3 | False | — | General | — |
| P3 | Low | 1 | False | — | Surgery | Exam |

## 12. Intégration avec l'agent (M1)

L'agent ([agent/agent.py](../agent/agent.py)) appelle déjà
`add_facts → forward_chain → get_requirements`. Les règles v1 étant chargées
par le constructeur, `KnowledgeBase()` suffit :

```python
from logic import KnowledgeBase
agent = Agent(state, knowledge_base=KnowledgeBase(), ...)
```

**Important :** la KB doit être reconstruite à **chaque cycle**. Si ICU1
devient indisponible ou si les constantes de P2 changent, les anciens faits
doivent disparaître. C'est fait dans `Agent.run_cycle` :

```python
if hasattr(self.knowledge_base, "reset_facts"):
    self.knowledge_base.reset_facts()
self.knowledge_base.add_facts(all_facts)
```

L'interface Streamlit ([app.py](../app.py)) crée l'agent avec
`KnowledgeBase()` et affiche : faits dérivés, trace du chaînage avant,
explication d'un fait, requête par résolution, règles et forme clausale,
conflits ML/DL et tableau des requirements. Un champ permet de saisir à la
main des faits `ML_Risk` / `DL_Risk` tant que M3/M4 ne sont pas branchés.

`forward_chain()` renvoie `(dérivés, trace)` : c'est ce tuple que l'agent
stocke dans `result["inference"]`.

## 13. Tests

[tests/test_logic.py](../tests/test_logic.py) — 18 tests :

| Domaine | Ce qui est vérifié |
|---|---|
| Parseur | nombres et constantes ; comparaison dans une règle ; règle non sûre refusée ; fait avec variable refusé |
| Unification | variable/constante ; échec sur constantes différentes ; respect des liaisons existantes |
| Chaînage avant | `DL_Risk` → `CriticalRisk` → `RequiresICU` ; seuil 0.8 (0.75 ne suffit pas) ; douleur thoracique + TA basse → `HighRisk` |
| Politique ML/DL | DL contredit ML → pas critique ; ML seul → critique |
| Cycle | `reset_facts` supprime les conclusions obsolètes |
| Résolution | preuve vraie remontant à `DL_Risk` ; échec ; requête avec variable |
| Besoins | format de `get_requirements` ; intégration avec `state_to_facts` de M1 |

```bash
python -m pytest tests/test_logic.py -v
```

## 14. Limites connues

- **Pas de symboles de fonction** : termes plats uniquement (suffisant pour
  le vocabulaire du contrat).
- **Pas de négation dans les règles** : la seule négation nécessaire
  (politique ML/DL) est calculée en monde clos hors des règles.
- **Chaînage avant naïf** : chaque passage réévalue toutes les règles. Avec
  quelques dizaines de faits par scénario c'est instantané ; un algorithme
  semi-naïf ou Rete serait utile à plus grande échelle.
- **Résolution en profondeur d'abord** : complète ici car les règles ne sont
  pas récursives ; des limites de profondeur protègent contre une future règle
  récursive.
- **Seuils fixes** (0.8, 0.7) : choisis par l'équipe, non calibrés sur des
  données réelles. Les prédictions proviennent de modèles entraînés sur des
  données synthétiques.
