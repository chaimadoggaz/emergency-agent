# M2 Logic Engine: Step-by-Step Plan

## Overview

Build the plain-Python logic module that turns environment and ML/DL facts into
explainable requirements for M5. The team guide sets the M2 sequence as parsing
and unification, forward chaining, resolution queries, then integration and
evidence for the report. Treat the repository's `contracts.md` as the shared
interface unless the team explicitly agrees to change it.

## Scope and dependencies

- **M2 owns:** `logic/`, the v1 rule base, inference/query traces, and the M2
  report section.
- **Inputs:** predicate strings from M1 and risk facts from M3/M4.
- **Output:** derived facts and `get_requirements()` data consumed by M5.
- Implement unification and resolution directly in Python; do not delegate
  reasoning to a logic library.
- Rebuild the knowledge base from the current facts each agent cycle if M1 does
  so, to avoid stale derived facts after events.

Dependency order:

1. Contract check, parser, terms/atoms/rules, unification.
2. Forward chaining and derivation traces.
3. Resolution-based `query()` and resolution traces.
4. Prediction ingestion and `get_requirements()` integration.
5. Dynamic-scenario checks, report evidence, and handoff.

## Plan by date

### By Tue, Nov 17 — Freeze the interface and build the generic core

- Confirm predicate spellings, signatures, labels, and numeric formatting with
  M1 and the rest of the team. Announce any proposed contract changes before
  editing `contracts.md`.
- Implement parsing for predicate strings, variables, constants, and rules.
- Implement unification that returns consistent substitutions or failure.
- Prove it on small, domain-independent examples (the guide suggests family
  relations), including repeated variables and failed matches.

**Gate:** M2 can parse and unify toy facts/rules without depending on M1 data.

### Wed, Nov 18–Thu, Nov 19 — Forward chaining

- Load the agreed v1 rules and repeatedly apply matching rules until no new
  facts are produced.
- Evaluate built-in numeric comparisons such as `p > 0.8`; test the threshold
  boundary as well as a value above it.
- Return derived facts and a readable derivation trace that links each
  conclusion to its premises and rule.

**Gate:** toy tests and contract-based tests demonstrate a complete derivation.

### Fri, Nov 20–Sat, Nov 21 — Resolution queries

- Implement first-order resolution for the supported rule/term forms, including
  variable substitution and negation of the query.
- Make `query("RequiresICU(P1)")` return `(bool, trace)` and show the resolution
  steps for both a successful and unsuccessful query.
- Test that query results agree with the facts/rules and that traces are
  readable.

**Gate:** at least two resolution examples are ready to show the team.

### Sun, Nov 22–Mon, Nov 23 — Predictions and M5 requirements

- Ingest M3/M4 facts in the exact contract format, including risk labels and
  probabilities.
- Implement `get_requirements()` with the agreed priority mapping:
  Critical 10, High 6, Medium 3, Low 1.
- Pair with M5 to verify the returned patient/resource requirement shape, and
  with M1 to verify the agent rebuilds the KB for each cycle.

**Gate:** M2-to-M5 integration test passes using real or stubbed predictions.

### Tue, Nov 24–Wed, Nov 25 — Conflict policy and dynamic scenarios

- Agree with M1, M3, and M4 on what “DL takes precedence” means when DL predicts
  a non-critical label but ML predicts Critical; record the decision and test
  it. Do not silently let both rules derive contradictory criticality.
- Run the complete and dynamic scenarios. After a vital-sign/resource event,
  confirm the new facts produce current requirements and no stale conclusions.
- Fix integration defects; avoid changing the shared interface without team
  agreement.

**Gate:** the deterioration and resource-change demos produce explainable,
updated requirements.

### Thu, Nov 26–Fri, Nov 27 — Feature freeze and M2 evidence

- Stop adding features at the Nov 26 freeze; focus on bug fixes and
  reproducibility.
- Capture at least three unification examples, three deduction traces, and two
  resolution traces.
- Write the M2 “Logic” report section by Nov 27, explaining the KB, unification,
  deduction, resolution, conflict policy, and limitations.
- Ensure `logic/` has at least three tests and a short usage block in the
  project's README, as required by the team guide.

**Gate:** M2's report evidence is reproducible and ready for M1 to assemble.

### Nov 28–Dec 1 — Integration support and submission

- Help M1 debug end-to-end issues; keep changes small and focused on fixes.
- Verify the final demo logs include the inference/query explanation.
- Confirm the module works from a clean checkout and hand off the final status
  to the team before submission on Dec 1.

## Contract questions to resolve early

1. The team guide's v1 derived-predicate list mentions `RequiresBed`, while
   `contracts.md` also defines `RequiresRoom` and room-related rules. Confirm
   which predicates M2 must emit and whether M5's requirements object needs room
   requirements; keep the shared file and implementation aligned.
2. The DL-precedence sentence does not specify whether a non-critical DL label
   vetoes an ML Critical label. Agree on the exact policy with M1/M3/M4 and add
   tests for disagreement cases.
3. `get_requirements()` in `contracts.md` specifies ICU, specialty, and
   priority. Confirm with M5 whether any additional field is needed before
   changing that shape.

## Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Shared predicate/signature drift | M1/M3/M4/M5 integration breaks | Use `contracts.md` as the single source and announce changes |
| Starting with hospital-specific assumptions | Core work blocked while other modules are unfinished | Prove parser and unification on toy examples first |
| Ambiguous ML/DL disagreement behavior | Contradictory or surprising risk requirements | Agree on an explicit policy and test each disagreement case |
| Stale facts after events | Old conclusions can affect the new allocation | Rebuild the KB from current-cycle facts and test dynamic scenarios |
| Traces are hard to explain | Demo/report cannot show why a decision was derived | Capture readable premise/rule/query steps as part of each feature |
