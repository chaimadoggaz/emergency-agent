# M2 — Logic engine

The `logic/` module lets the agent **reason** about what it knows and
**explain** its conclusions. It receives facts (M1 environment + ML/DL
predictions from M3/M4), applies rules, and produces each patient's
requirements for search (M5).

Everything is written in pure Python: unification, forward chaining and
resolution are implemented by hand, with no logic library (a requirement of the
project guide, §5.5).

> An educational simulation and decision-support system. It does not provide
> any real diagnosis or medical recommendation.

---

## Contents

1. [Role in the agent](#1-role-in-the-agent)
2. [Quick start](#2-quick-start)
   - [Run a demo to test the module](#run-a-demo-to-test-the-module)
   - [Example run of demo.py](#example-run-of-demopy)
3. [API](#3-api)
4. [Fact and rule syntax](#4-fact-and-rule-syntax)
5. [File layout](#5-file-layout)
6. [Unification](#6-unification)
7. [Forward chaining (deduction)](#7-forward-chaining-deduction)
8. [Resolution by refutation](#8-resolution-by-refutation)
9. [Rule base v1](#9-rule-base-v1)
10. [ML / DL conflict policy](#10-ml--dl-conflict-policy)
11. [Requirements passed to M5](#11-requirements-passed-to-m5)
12. [Integration with the agent (M1)](#12-integration-with-the-agent-m1)
13. [Tests](#13-tests)
14. [Known limitations](#14-known-limitations)

---

## 1. Role in the agent

```text
M1 state_to_facts ─┐
                   ├─► KnowledgeBase ─► forward chaining ─► get_requirements() ─► M5 search
M3/M4 ML_Risk,     │        │
      DL_Risk ─────┘        └─► query(): proof by resolution (traces for the report/demo)
```

- **Forward chaining** answers "what can I conclude from everything I
  know?". It runs on every agent cycle.
- **Resolution** answers "is this specific statement provable, and how?". It
  is used for formal proofs and explanations.

## 2. Quick start

```python
from logic import KnowledgeBase

kb = KnowledgeBase()                       # loads RULES_V1 automatically
kb.add_facts([
    "Patient(P1)",
    "HasSymptom(P1,ChestPain)",
    "LowBloodPressure(P1)",
    "DL_Risk(P1,Critical,0.91)",
])

derived, trace = kb.forward_chain()        # derived facts + trace
ok, proof = kb.query("RequiresICU(P1)")    # (True, resolution trace)
print("\n".join(kb.explain("RequiresICU(P1)")))
print(kb.get_requirements())
```

### Run a demo to test the module

All commands are run **from the project root** (`emergency-agent/`), after
`pip install -r requirements.txt`.

**1. Console demo (no dependencies beyond Python)**

```bash
python -m logic.demo
```

The script loads scenario A (`demo/scenarios/three_patients_one_critical.json`)
with the M1 loader, adds hand-written ML/DL predictions (so the demo does not
depend on the M3/M4 models), then prints, in order:

| Section | Content |
|---|---|
| 1 | 3 unification examples (2 successes, 1 failure) |
| 2 | Conversion of each rule into a clause |
| 3 | Full forward-chaining trace |
| 4 | 3 derivation trees (`explain`) |
| 5 | 3 resolution proofs: true, false, with a variable |
| 6 | ML/DL conflict policy |
| 7 | Requirements passed to M5 (JSON) |

To save the traces to a file (useful for the report):

```bash
python -m logic.demo > report/traces_m2.txt
```

On Windows, if the console garbles non-ASCII characters:

```powershell
$env:PYTHONIOENCODING="utf-8"; python -m logic.demo
```

**2. Automated tests**

```bash
python -m pytest tests/test_logic.py -v
```

**3. Demo in the graphical interface**

```bash
streamlit run app.py
```

1. Import `demo/scenarios/three_patients_one_critical.json`.
2. Open the **Reasoning** step. **Risk predictions** lists the `ML_Risk` /
   `DL_Risk` facts produced by the M3/M4 models, and **Derived conclusions**
   lists the facts obtained by forward chaining. Any ML/DL conflict is shown
   as a warning.
3. Expand the sections below: *Inference trace*, *Explain a conclusion*
   (choose `RequiresICU(P1)` if it was derived), *Prove a query by resolution*
   (type `RequiresICU(P1)` and click **Prove**), and *Rules*.
4. Check the **Inferred needs** table: each patient's risk, priority, ICU
   need, specialty and room.
5. To see the ML/DL conflict policy with fixed values, run
   `python -m logic.demo` (section 6).
6. Test replanning: go to **Events**, then *Vital signs*; the KB is rebuilt
   and the conclusions are recomputed.

**4. Quick interactive test in Python**

```python
from logic import KnowledgeBase

kb = KnowledgeBase()
kb.add_facts(["Patient(P1)", "DL_Risk(P1,Critical,0.91)"])
ok, trace = kb.query("RequiresICU(P1)")
print(ok)                 # True
print("\n".join(trace))   # resolution trace
```

### Example run of demo.py

Actual output of `python -m logic.demo` (excerpts; omitted parts are marked
with `...`):

```text
======================================================================
1. Unification
======================================================================
Unify RequiresSpecialist(x,Cardiology) and RequiresSpecialist(P1,Cardiology)
  x := P1
  Cardiology = Cardiology: already identical
  success: theta = {x/P1}

Unify DL_Risk(x,Critical,p) and DL_Risk(P1,Critical,0.91)
  x := P1
  Critical = Critical: already identical
  p := 0.91
  success: theta = {p/0.91, x/P1}

Unify HasSymptom(x,ChestPain) and HasSymptom(P2,Fever)
  x := P2
  failure: different constants ChestPain != Fever

======================================================================
2. Rules in clausal form
======================================================================
R1: DL_Risk(x,Critical,p) AND p>0.8 -> CriticalRisk(x)
    = ~(DL_Risk(x,Critical,p) AND p>0.8) | CriticalRisk(x)
    = ~DL_Risk(x,Critical,p) | ~(p>0.8) | CriticalRisk(x)
R2: ML_Risk(x,Critical,p) AND p>0.8 AND NoDLConflict(x) -> CriticalRisk(x)
    = ~(ML_Risk(x,Critical,p) AND p>0.8 AND NoDLConflict(x)) | CriticalRisk(x)
    = ~ML_Risk(x,Critical,p) | ~(p>0.8) | ~NoDLConflict(x) | CriticalRisk(x)
...

======================================================================
3. Forward chaining (scenario A)
======================================================================
=== Forward chaining ===
Policy facts: NoDLConflict(P1)
[iteration 1] R1: DL_Risk(x,Critical,p) AND p>0.8 -> CriticalRisk(x)
    theta = {p/0.91, x/P1}
    from DL_Risk(P1,Critical,0.91), 0.91>0.8
    => CriticalRisk(P1)
[iteration 1] R3: ML_Risk(x,High,p) AND p>0.7 -> HighRisk(x)
    theta = {p/0.87, x/P1}
    from ML_Risk(P1,High,0.87), 0.87>0.7
    => HighRisk(P1)
[iteration 1] R6: HighRisk(x) -> RequiresUrgentEvaluation(x)
    theta = {x/P1}
    from HighRisk(P1)
    => RequiresUrgentEvaluation(P1)
[iteration 1] R8: CriticalRisk(x) -> RequiresICU(x)
    theta = {x/P1}
    from CriticalRisk(P1)
    => RequiresICU(P1)
...
[iteration 1] R16: HasSymptom(x,AbdominalPain) -> RequiresRoom(x,Exam)
    theta = {x/P3}
    from HasSymptom(P3,AbdominalPain)
    => RequiresRoom(P3,Exam)
Fixed point reached after 2 iteration(s): 9 derived fact(s).

======================================================================
4. Derivation trees
======================================================================
RequiresICU(P1)   [R8, theta = {x/P1}]
  CriticalRisk(P1)   [R1, theta = {p/0.91, x/P1}]
    DL_Risk(P1,Critical,0.91)   [fact]
    0.91>0.8   [built-in predicate: true]

RequiresSpecialist(P1,Cardiology)   [R10, theta = {x/P1}]
  HasSymptom(P1,ChestPain)   [fact]

RequiresRoom(P3,Exam)   [R16, theta = {x/P3}]
  HasSymptom(P3,AbdominalPain)   [fact]

======================================================================
5. Resolution
======================================================================
Query: RequiresICU(P1)?
Add the negated query to the KB: ~RequiresICU(P1)
Searching for a refutation (linear resolution):
Step 1:
  goal clause   : ~RequiresICU(P1)
  resolved with : ~CriticalRisk(x_1) | RequiresICU(x_1)   [R8]
  unifier       : {x_1/P1}
  resolvent     : ~CriticalRisk(P1)
Step 2:
  goal clause   : ~CriticalRisk(P1)
  resolved with : ~DL_Risk(x_2,Critical,p_2) | ~(p_2>0.8) | CriticalRisk(x_2)   [R1]
  unifier       : {x_2/P1}
  resolvent     : ~DL_Risk(P1,Critical,p_2) | ~(p_2>0.8)
Step 3:
  goal clause   : ~DL_Risk(P1,Critical,p_2) | ~(p_2>0.8)
  resolved with : DL_Risk(P1,Critical,0.91)   [fact]
  unifier       : {p_2/0.91}
  resolvent     : ~(0.91>0.8)
Step 4:
  goal clause   : ~(0.91>0.8)
  resolved with : built-in predicate: 0.91>0.8 is TRUE
  unifier       : {}
  resolvent     : [] (empty clause)
Empty clause derived: KB AND ~Q is unsatisfiable, therefore KB |= RequiresICU(P1)
--> result: True

Query: RequiresICU(P2)?
Add the negated query to the KB: ~RequiresICU(P2)
Searching for a refutation (linear resolution):
Exploration:
  ~RequiresICU(P2) resolved with R8
    ~CriticalRisk(P2) resolved with R1
      no clause contains DL_Risk(P2,Critical,p_2) as a positive literal -> branch fails
    ~CriticalRisk(P2) resolved with R2
      no clause contains ML_Risk(P2,Critical,p_3) as a positive literal -> branch fails
No empty clause could be derived: RequiresICU(P2) does not follow from the KB.
--> result: False

Query: RequiresSpecialist(P3,s)?
...
Answer: RequiresSpecialist(P3,Surgery)   {s/Surgery}
--> result: True

======================================================================
6. ML/DL conflict policy
======================================================================
=== Forward chaining ===
Conflict P9: ML=Critical, DL=Medium -> policy: DL takes precedence, the ML Critical label is ignored for criticality.
Fixed point reached after 1 iteration(s): 0 derived fact(s).
CriticalRisk(P9) derived? False

======================================================================
7. Requirements passed to search (M5)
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

**How to read this output:**

- Section 3: the DL prediction (`0.91 > 0.8`) makes P1 critical, which leads
  to the ICU; the symptoms give the specialists and the room.
- Section 5: the proof of `RequiresICU(P1)` goes all the way back to the fact
  `DL_Risk(P1,Critical,0.91)` (the guide's "done when" criterion for M2).
- Section 6: an ML `Critical` contradicted by the DL does not make the patient
  critical.
- Section 7: P1 goes first (priority 10) and needs the ICU and a
  cardiologist.

## 3. API

Signatures follow [contracts.md](../contracts.md).

| Method | Returns | Purpose |
|---|---|---|
| `KnowledgeBase(rules=None, load_default_rules=True)` | — | Creates the KB; loads `RULES_V1` by default |
| `add_fact(str)` / `add_facts(list[str])` | — | Adds ground facts; duplicates are ignored |
| `add_rule(str)` / `add_rules(list[str])` | — | Adds rules, named `R1`, `R2`, …; duplicates are ignored |
| `reset_facts()` | — | Clears the facts, keeps the rules (call it on every cycle) |
| `forward_chain()` | `(list[str], list[str])` | Derived facts + deduction trace |
| `query("RequiresICU(P1)")` | `(bool, list[str])` | Proof by resolution + trace |
| `explain("RequiresICU(P1)")` | `list[str]` | Derivation tree of a derived fact |
| `get_requirements()` | `dict` | Per-patient requirements for M5 (§11) |
| `clauses()` | `list[str]` | Conversion of the rules into clausal form |
| `ask("RequiresSpecialist(P1,s)")` | `list[str]` | All known facts that unify with the pattern |
| `facts` / `all_facts()` | `list[str]` | Base facts / all known facts |
| `conflicts` | `list[str]` | ML/DL conflicts detected during the last chaining |

`get_requirements()`, `explain()`, `ask()` and `all_facts()` run forward
chaining automatically if facts or rules have changed, so a stale result is
impossible.

## 4. Fact and rule syntax

Prolog-style convention:

| Element | Rule | Examples |
|---|---|---|
| Variable | starts with a lowercase letter | `x`, `p`, `s` |
| Constant | starts with an uppercase letter, or is a number | `P1`, `ChestPain`, `Critical`, `72`, `0.91` |
| Predicate | starts with an uppercase letter | `HasSymptom`, `DL_Risk` |
| Comparison | `> < >= <= = !=` between two terms | `p>0.8` |
| Rule | premises separated by `AND` (or `&`), then `->` | `A(x) AND p>0.8 -> B(x)` |

- Numbers become real `int`/`float` values: `0.91>0.8` is a numeric
  comparison.
- A **fact** cannot contain a variable (`Patient(x)` is rejected).
- A **rule** must be *safe*: every variable in the conclusion or in a
  comparison must appear in an ordinary premise.
  `Patient(x) -> RequiresSpecialist(x,s)` is rejected because nothing binds `s`.

## 5. File layout

| File | Contents |
|---|---|
| [terms.py](terms.py) | Classes `Var`, `Const`, `Atom`, `Comparison`, `Rule`; parser; substitutions (`walk`, `substitute`); choice of the next literal (`select_literal`) |
| [unify.py](unify.py) | Unification algorithm with trace |
| [rules.py](rules.py) | `RULES_V1`, `PRIORITIES`, `SPECIALTY_ORDER` |
| [kb.py](kb.py) | `KnowledgeBase`: facts, forward chaining, ML/DL policy, `query`, `explain`, `get_requirements` |
| [resolution.py](resolution.py) | Conversion to clauses, query negation, linear resolution with trace |
| [demo.py](demo.py) | Prints all the traces required for the report |

All logic objects are **immutable** `dataclass`es (`frozen=True`): they are
hashable, so they can be put in sets and dictionaries to check in O(1)
whether a fact is already known.

### Substitutions

A substitution is a dictionary `{Var: Term}`, displayed as `{x/P1, p/0.91}`.

- `walk(t, theta)` follows chains of bindings: if `x → y` and `y → P1`,
  then `walk(x) = P1`.
- `substitute(atom, theta)` replaces variables:
  `CriticalRisk(x)` with `{x/P1}` gives `CriticalRisk(P1)`.

### Built-in predicates (comparisons)

`Comparison.evaluate(theta)` returns:

| Result | Meaning | Example |
|---|---|---|
| `True` | the comparison is true | `p>0.8` with `{p/0.91}` |
| `False` | false, or meaningless (comparing a symbol with a number) | `p>0.8` with `{p/0.75}`; `s>0.8` with `{s/Cardiology}` |
| `None` | a variable is still unbound: evaluate later | `p>0.8` with `{}` |

`=` and `!=` work on any kind of constant; `>`, `<`, `>=`, `<=` only on
numbers.

`select_literal` uses the `None` result to handle atoms first: in
`DL_Risk(x,Critical,p) AND p>0.8`, `DL_Risk(...)` is unified first (which binds
`p`) before `p>0.8` is evaluated.

## 6. Unification

**Goal:** find the most general substitution that makes two expressions
identical.

**Algorithm** (Robinson, flat-term version):

1. different predicates or arities → failure;
2. otherwise compare the arguments pairwise, applying the bindings found so far
   (`walk`):
   - identical terms → continue;
   - one of them is a variable → bind it (`x := P1`);
   - two different constants → failure.

The input substitution is never modified (it is copied), which lets resolution
backtrack and try another branch.

**Examples** (actual output of `python -m logic.demo`):

```text
Unify RequiresSpecialist(x,Cardiology) and RequiresSpecialist(P1,Cardiology)
  x := P1
  Cardiology = Cardiology: already identical
  success: theta = {x/P1}

Unify DL_Risk(x,Critical,p) and DL_Risk(P1,Critical,0.91)
  x := P1
  Critical = Critical: already identical
  p := 0.91
  success: theta = {p/0.91, x/P1}

Unify HasSymptom(x,ChestPain) and HasSymptom(P2,Fever)
  x := P2
  failure: different constants ChestPain != Fever
```

### The occurs check

In full first-order logic, unifying `x` with `f(x)` would give `x := f(x)`,
i.e. the infinite term `f(f(f(...)))`. The *occurs check* refuses to bind a
variable to a term that contains it.

Our terms are **flat**: only variables and constants, with no function
symbols. A variable `x` can therefore only "occur" in the other term if that
other term **is** `x` itself, and that case is handled before any binding
("already identical"). No cyclic substitution can arise.

Example with a chain: unify `Same(x,y)` with `Same(y,x)`.

1. `x` with `y`: different variables → `x := y`.
2. `y` with `x`: `walk(x) = y`, so `y` with `y` → identical, nothing to bind.

Result `{x/y}`. Without `walk`, step 2 would have created the loop `x → y → x`.

> If function symbols were added later, an explicit occurs check would need
> to be added in `_bind`.

## 7. Forward chaining (deduction)

**Goal:** derive every fact that follows from the facts and the rules.

```text
1. load the base facts (provenance: "fact")
2. add the policy facts (NoDLConflict, §10)
3. repeat:
       for each rule:
           find ALL substitutions that satisfy its premises
           build the conclusion
           if it is new: store it with (rule, theta, facts used)
   until a full pass adds nothing  ← fixed point
```

The search for substitutions (`_match`) is a small backtracking procedure:
take the next premise (via `select_literal`); if it is a comparison, evaluate
it; if it is an atom, unify it with each fact of the same predicate (indexed by
predicate), then continue with the remaining premises.

**Termination:** rules never invent new constants, so the number of possible
facts is finite and the fixed point is always reached.

**Trace** (actual excerpt, scenario A):

```text
[iteration 1] R1: DL_Risk(x,Critical,p) AND p>0.8 -> CriticalRisk(x)
    theta = {p/0.91, x/P1}
    from DL_Risk(P1,Critical,0.91), 0.91>0.8
    => CriticalRisk(P1)
[iteration 1] R8: CriticalRisk(x) -> RequiresICU(x)
    theta = {x/P1}
    from CriticalRisk(P1)
    => RequiresICU(P1)
```

### Derivation tree (`explain`)

Each derived fact stores its rule and supporting facts, so `explain` traces
the proof back to the starting facts:

```text
RequiresICU(P1)   [R8, theta = {x/P1}]
  CriticalRisk(P1)   [R1, theta = {p/0.91, x/P1}]
    DL_Risk(P1,Critical,0.91)   [fact]
    0.91>0.8   [built-in predicate: true]
```

You can see the DL prediction feeding directly into the logical reasoning.

## 8. Resolution by refutation

**Principle:** to prove `Q`, assume `~Q` and show that it leads to a
contradiction (the empty clause `[]`). If `KB ∧ ¬Q` is unsatisfiable, then
`KB ⊨ Q`.

### Step 1: conversion to clauses

`A ∧ B → C` ≡ `¬(A ∧ B) ∨ C` (implication elimination) ≡ `¬A ∨ ¬B ∨ C`
(De Morgan). Shown by `kb.clauses()`:

```text
R1: DL_Risk(x,Critical,p) AND p>0.8 -> CriticalRisk(x)
    = ~(DL_Risk(x,Critical,p) AND p>0.8) | CriticalRisk(x)
    = ~DL_Risk(x,Critical,p) | ~(p>0.8) | CriticalRisk(x)
```

A fact is a clause with a single positive literal. The negated query `~Q` is
the initial goal clause.

### Step 2: resolution

Take a negative literal from the goal clause, find a clause containing the same
**positive** literal, unify them, remove the pair and merge the rest. Repeat
until the empty clause is reached.

### Implementation choices

- **Linear (SLD) resolution**: each step resolves the latest goal clause
  against a rule or a fact. This is Prolog's strategy; it is **complete for
  Horn clauses** (all our rules are Horn clauses) and produces a readable
  trace.
- **Variable renaming**: each time a rule is used, its variables are renamed
  (`x_1`, `x_2`, …) so that bindings from two different uses do not get mixed.
- **Backtracking**: `solve()` is a generator; if a branch fails, the next fact
  or rule is tried.
- **Comparisons**: a goal `~(0.91>0.8)` is not resolved against a clause, it
  is **evaluated**; true → removed, false → the branch fails.
- **Base facts only**: `query` starts from the original facts, not from the
  results of forward chaining. Otherwise the proof would simply read
  `RequiresICU(P1)`; here it has to go back to `DL_Risk`.
- **Safety limits** on depth and number of steps, in case a recursive rule is
  added.

### Trace of a successful proof

```text
Query: RequiresICU(P1)?
Add the negated query to the KB: ~RequiresICU(P1)
Searching for a refutation (linear resolution):
Step 1:
  goal clause   : ~RequiresICU(P1)
  resolved with : ~CriticalRisk(x_1) | RequiresICU(x_1)   [R8]
  unifier       : {x_1/P1}
  resolvent     : ~CriticalRisk(P1)
Step 2:
  goal clause   : ~CriticalRisk(P1)
  resolved with : ~DL_Risk(x_2,Critical,p_2) | ~(p_2>0.8) | CriticalRisk(x_2)   [R1]
  unifier       : {x_2/P1}
  resolvent     : ~DL_Risk(P1,Critical,p_2) | ~(p_2>0.8)
Step 3:
  goal clause   : ~DL_Risk(P1,Critical,p_2) | ~(p_2>0.8)
  resolved with : DL_Risk(P1,Critical,0.91)   [fact]
  unifier       : {p_2/0.91}
  resolvent     : ~(0.91>0.8)
Step 4:
  goal clause   : ~(0.91>0.8)
  resolved with : built-in predicate: 0.91>0.8 is TRUE
  unifier       : {}
  resolvent     : [] (empty clause)
Empty clause derived: KB AND ~Q is unsatisfiable, therefore KB |= RequiresICU(P1)
```

### Trace of a failure

When no refutation exists, the trace shows the explored tree and the reason
for each failure:

```text
Query: RequiresICU(P2)?
Exploration:
  ~RequiresICU(P2) resolved with R8
    ~CriticalRisk(P2) resolved with R1
      no clause contains DL_Risk(P2,Critical,p_2) as a positive literal -> branch fails
    ~CriticalRisk(P2) resolved with R2
      no clause contains ML_Risk(P2,Critical,p_3) as a positive literal -> branch fails
No empty clause could be derived: RequiresICU(P2) does not follow from the KB.
```

### Query with a variable

Resolution also finds the value of variables:

```text
Query: RequiresSpecialist(P3,s)?
...
Answer: RequiresSpecialist(P3,Surgery)   {s/Surgery}
```

### Forward chaining or resolution?

| | Forward chaining | Resolution |
|---|---|---|
| Question | What can I conclude? | Is Q provable? |
| Direction | from facts to conclusions | from the query to the facts |
| Use in the agent | on every cycle, for `get_requirements` | proofs and explanations (report, demo) |
| Trace | fired rules + `explain` trees | resolution steps down to `[]` |

## 9. Rule base v1

Defined in [rules.py](rules.py); rules are numbered in order.

| # | Rule | Origin |
|---|---|---|
| R1 | `DL_Risk(x,Critical,p) AND p>0.8 -> CriticalRisk(x)` | contract |
| R2 | `ML_Risk(x,Critical,p) AND p>0.8 AND NoDLConflict(x) -> CriticalRisk(x)` | contract, **modified** (§10) |
| R3 | `ML_Risk(x,High,p) AND p>0.7 -> HighRisk(x)` | contract |
| R4 | `DL_Risk(x,High,p) AND p>0.7 -> HighRisk(x)` | **added**: otherwise a DL "High" would be ignored |
| R5 | `HasSymptom(x,ChestPain) AND LowBloodPressure(x) -> HighRisk(x)` | contract |
| R6 | `HighRisk(x) -> RequiresUrgentEvaluation(x)` | contract |
| R7 | `CriticalRisk(x) -> RequiresUrgentEvaluation(x)` | contract |
| R8 | `CriticalRisk(x) -> RequiresICU(x)` | contract |
| R9 | `RequiresUrgentEvaluation(x) -> RequiresBed(x)` | **added**: `RequiresBed` existed with no rule producing it |
| R10–R15 | symptom → `RequiresSpecialist(x,…)` | contract |
| R16–R17 | symptom → `RequiresRoom(x,Exam\|Radiology)` | contract |
| R18 | `ML_Risk(x,Critical,p) AND DL_Risk(x,High,q) -> HighRisk(x)` | **added**: safety net of the conflict policy (§10) |
| R19 | `DL_Risk(x,Critical,p) -> HighRisk(x)` | **added**: a DL Critical below the ICU threshold is still urgent (§10) |

Associated constants:

- `PRIORITIES = {Critical: 10, High: 6, Medium: 3, Low: 1}` (agreed between
  M2 and M5);
- `SPECIALTY_ORDER = [Cardiology, Pulmonology, Neurology, Surgery,
  Orthopedics, General]`: severity order used to choose the main specialty
  (§11).

To add a rule: write it in `RULES_V1`, add a test, then update
[contracts.md](../contracts.md) and let the team know.

## 10. ML / DL conflict policy

**Team rule:** when ML and DL disagree, **DL takes precedence for
criticality**.

**Rationale:** the ML model only sees a snapshot of the current state; the
LSTM/GRU sees the last 5 readings and therefore the **trend**. A patient can
look stable now but deteriorate quickly, or look critical on a noisy reading
while actually being stable. For criticality, temporal information is more
reliable.

**Implementation:** a Horn clause cannot express "if there is **no**
contradicting DL fact" (that is a negation). This check is therefore done in
Python (`_policy_facts`), under the closed-world assumption (*negation as
failure*), and then exposed as an ordinary fact:

- no `DL_Risk` for the patient → `NoDLConflict(P)`;
- the DL also says `Critical` → `NoDLConflict(P)`;
- the DL says something else → no `NoDLConflict(P)`, and the conflict is
  logged.

R2 requires `NoDLConflict(x)`: ML can only make a patient critical if the DL
does not contradict it. The rule remains a Horn clause; forward chaining and
resolution work as usual.

| Facts | `NoDLConflict` | R2 | Result |
|---|---|---|---|
| `ML_Risk(P,Critical,0.92)`, no DL | yes | fires | **CriticalRisk** |
| `ML_Risk(P,Critical,0.92)`, `DL_Risk(P,Critical,0.6)` | yes (agreement) | fires | **CriticalRisk** |
| `ML_Risk(P,Critical,0.95)`, `DL_Risk(P,Medium,0.7)` | **no** | blocked | not critical: DL takes precedence |
| `ML_Risk(P,Critical,0.65)`, no DL | yes | no (0.65 ≤ 0.8) | not critical |
| `ML_Risk(P,High,0.87)`, `DL_Risk(P,Critical,0.91)` | yes | no | **CriticalRisk** via R1 |
| `ML_Risk(P,Critical,0.95)`, `DL_Risk(P,High,0.6)` | **no** | blocked | **HighRisk** via R18 (was Low) |
| `ML_Risk(P,Low,0.9)`, `DL_Risk(P,Critical,0.7)` | yes | no | **HighRisk** via R19 (was Low) |
| `ML_Risk(P,Critical,0.95)`, `DL_Risk(P,Low,0.9)` | **no** | blocked | Low: DL takes precedence (recovering patient) |

**Safety net (R18, R19).** The veto removes the ML's Critical label, but it
must not drop a serious patient to Low:

- R18: ML says Critical and DL says High (at any confidence) → at least
  High. Before, a DL High at p ≤ 0.7 satisfied neither R2 nor R4, so the
  patient ended up Low.
- R19: DL says Critical below the ICU threshold (p ≤ 0.8) → High (urgent,
  ER bed, no ICU). Above 0.8, R1 still gives CriticalRisk.
- A confident DL Low still overrides an ML Critical (typically a recovering
  patient whose current reading still looks bad).

**Why R19 needs no extra condition.** The DL returns a probability for each
of the four levels; the KB only receives the largest one. When that is
"Critical, p ≤ 0.8", the rest of the probability goes to High, not to
Medium or Low: P(High) + P(Critical) ≥ 0.989 for every such prediction
(108 of 6,000 fresh sequences). The model's doubt is "Critical or High?",
never "Critical or Low?", so "at least High" is a safe conclusion on its own.

Two alternatives were tested and rejected:

- *Require the ML to agree (High or Critical).* When the ML says High with
  p > 0.7, R3 already gives HighRisk, so R19 only matters when the ML says
  Low or Medium. These are mostly deteriorating patients whose current
  values still look acceptable: the ML sees the snapshot, the DL sees the
  trend. Requiring agreement would cancel R19 in exactly those cases (38 of
  102 in the evaluation, all truly High or Critical).
- *Require a minimum DL confidence (p > 0.6).* It left 7 truly Critical
  patients at Low or Medium.

This property is checked by
`test_unsure_critical_doubt_is_about_high_not_lower_levels` in
[tests/test_dl.py](../tests/test_dl.py). If a retrained DL model starts
hesitating between Critical and Low/Medium, that test fails. R19 should
then check the probability explicitly: the agent adds a fact
`DL_AtLeastHigh(x,q)` with q = P(High) + P(Critical), and the rule becomes
`DL_Risk(x,Critical,p) AND DL_AtLeastHigh(x,q) AND q>0.7 -> HighRisk(x)`.

Both rules were checked on 6,000 unseen patients run through ML and DL:
truly Critical patients sent to Low/Medium dropped from 178 to 108, with no
additional false alarms and no additional ICU use.

Trace of a conflict:

```text
Conflict P9: ML=Critical, DL=Medium -> policy: DL takes precedence, the ML Critical label is ignored for criticality.
```

## 11. Requirements passed to M5

`get_requirements()` returns, for each `Patient(P)`:

```python
{
  "P1": {
    "icu": True,                                 # RequiresICU(P1)
    "bed": "ICU",                                # "ICU" | "ER" (RequiresBed) | None
    "specialty": "Cardiology",                   # main specialty
    "specialties": ["Cardiology", "Pulmonology"],# all of them, sorted by severity
    "room": None,                                # "Exam" | "Radiology" | None
    "urgent": True,                              # RequiresUrgentEvaluation(P1)
    "waiting": True,                             # PatientWaiting(P1)
    "risk": "Critical",
    "priority": 10,
  }
}
```

**Risk computation:** `Critical` if `CriticalRisk(P)`; otherwise `High` if
`HighRisk(P)`; otherwise `Medium` if an `ML_Risk` or `DL_Risk` is `Medium`;
otherwise `Low`. The priority comes from `PRIORITIES`.

**Why a main specialty *and* a list?**

- the contract and M5's allocation assign **one** doctor per patient
  (`{"doctor": "D1"}`, action `AssignDoctor(P1,D1)`);
- requiring every specialty could make the problem unsolvable: scenario A has
  no pulmonologist, so P1 would get no allocation at all;
- choosing the most severe one is a knowledge decision, so it belongs to M2,
  and it makes the result deterministic;
- the full list lets M5 penalise mismatches precisely: main specialty = 0,
  another specialty from the list = small penalty, general practitioner =
  larger penalty.

Actual result for scenario A:

| Patient | risk | priority | icu | bed | specialty | room |
|---|---|---|---|---|---|---|
| P1 | Critical | 10 | True | ICU | Cardiology | — |
| P2 | Medium | 3 | False | — | General | — |
| P3 | Low | 1 | False | — | Surgery | Exam |

## 12. Integration with the agent (M1)

The agent ([agent/agent.py](../agent/agent.py)) calls
`add_facts → forward_chain → get_requirements`. Since the v1 rules are loaded
by the constructor, `KnowledgeBase()` is enough:

```python
from logic import KnowledgeBase
agent = Agent(state, knowledge_base=KnowledgeBase(), ...)
```

**Important:** the KB must be rebuilt on **every cycle**. If ICU1 becomes
unavailable or P2's vital signs change, the old facts must disappear. This is
done in `Agent.run_cycle`:

```python
if hasattr(self.knowledge_base, "reset_facts"):
    self.knowledge_base.reset_facts()
self.knowledge_base.add_facts(all_facts)
```

The Streamlit interface ([app.py](../app.py)) creates the agent with
`KnowledgeBase()` and, on the **Reasoning** step, shows: the ML/DL risk
predictions, derived facts, the forward-chaining trace, the explanation of a
fact, resolution queries, the rules, and any ML/DL conflicts. The
**Inferred needs** table shows the requirements.

`forward_chain()` returns `(derived, trace)`: this is the tuple the agent
stores in `result["inference"]`.

## 13. Tests

[tests/test_logic.py](../tests/test_logic.py) — 18 tests:

| Area | What is checked |
|---|---|
| Parser | numbers and constants; comparison inside a rule; unsafe rule rejected; fact with a variable rejected |
| Unification | variable/constant; failure on different constants; existing bindings respected |
| Forward chaining | `DL_Risk` → `CriticalRisk` → `RequiresICU`; 0.8 threshold (0.75 is not enough); chest pain + low BP → `HighRisk` |
| ML/DL policy | DL contradicts ML → not critical; ML alone → critical |
| Cycle | `reset_facts` removes stale conclusions |
| Resolution | true proof going back to `DL_Risk`; failure; query with a variable |
| Requirements | `get_requirements` format; integration with M1's `state_to_facts` |

```bash
python -m pytest tests/test_logic.py -v
```

## 14. Known limitations

- **No function symbols**: flat terms only (enough for the contract's
  vocabulary).
- **No negation in rules**: the only negation needed (the ML/DL policy) is
  computed under the closed-world assumption, outside the rules.
- **Naive forward chaining**: each pass re-evaluates every rule. With a few
  dozen facts per scenario this is instantaneous; a semi-naive or Rete
  algorithm would help at larger scale.
- **Depth-first resolution**: complete here because the rules are not
  recursive; depth limits protect against a future recursive rule.
- **Fixed thresholds** (0.8, 0.7): chosen by the team, not calibrated on real
  data. The predictions come from models trained on synthetic data.
