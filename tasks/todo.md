# M2 Logic Engine Checklist

Work in dependency order. Keep the team updated at the daily standup and push
small commits on the `m2-logic` branch. Do not push directly to `main`.

## By Tue, Nov 17 — Generic core

- [ ] Compare the team-guide predicates and function signatures with
      `contracts.md`; tell the team about mismatches before changing the
      contract.
- [ ] Ask M5 whether it needs room requirements in addition to ICU, specialty,
      and priority.
- [ ] Agree with M1/M3/M4 on the exact DL-vs-ML criticality rule, especially
      DL non-critical versus ML Critical.
- [ ] Add term/atom/rule parsing for the shared predicate-string format.
- [ ] Implement unification with substitutions and failure for incompatible
      terms.
- [ ] Add toy tests, including repeated variables and failed unification.
- [ ] Push a small, working checkpoint and share the core API with M1/M2 buddy.

## Wed, Nov 18–Thu, Nov 19 — Deduction

- [ ] Load the agreed v1 rules.
- [ ] Implement forward chaining to a fixpoint.
- [ ] Evaluate numeric comparisons such as `p > 0.8`, including the exact
      boundary.
- [ ] Return a readable trace for each derived fact.
- [ ] Test chained rules and prove that repeated chaining stops when no new
      facts are produced.

## Fri, Nov 20–Sat, Nov 21 — Query / resolution

- [ ] Implement resolution for the supported first-order rules and terms.
- [ ] Implement `query(query_string) -> (bool, trace)`.
- [ ] Test successful and unsuccessful queries and inspect their traces.
- [ ] Save at least two clear resolution examples for the demo/report.

## Sun, Nov 22–Mon, Nov 23 — Requirements integration

- [ ] Ingest ML and DL prediction facts using the exact shared syntax.
- [ ] Implement `get_requirements()` and priorities: Critical 10, High 6,
      Medium 3, Low 1.
- [ ] Add tests for every v1 rule and the agreed conflict policy.
- [ ] Pair-test the requirements shape with M5 and the KB refresh with M1.

## Tue, Nov 24–Wed, Nov 25 — Dynamic scenarios

- [ ] Run the complete scenario and the deterioration/resource-change scenario.
- [ ] Verify events do not leave stale facts or derived requirements in the KB.
- [ ] Confirm traces still explain updated decisions after a rebuild.
- [ ] Fix integration issues and report blockers the same day.

## Thu, Nov 26–Fri, Nov 27 — Freeze and report

- [ ] Feature-freeze on Nov 26; make bug fixes only afterward.
- [ ] Capture three unification examples, three deduction traces, and two
      resolution traces.
- [ ] Ensure there are at least three tests for `logic/`.
- [ ] Add a short M2 usage block to `README.md`.
- [ ] Submit the M2 logic section by Nov 27, including limitations and the
      agreed conflict policy.

## Nov 28–Dec 1 — Final handoff

- [ ] Help with end-to-end fixes and verify the demo explanation output.
- [ ] Confirm the module runs from a clean checkout.
- [ ] Hand M1 the final status and evidence before the Dec 1 submission.
