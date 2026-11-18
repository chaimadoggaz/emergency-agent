# `dl/` — Deep Learning risk from vital-sign evolution (M4)

The DL component looks at **how** HR, systolic BP and SpO2 evolve over the last
readings and returns a risk label. ML (M3) judges the **current** state; DL
judges the **trend**. Simulation only, not a clinical tool.

## Interface (contract)

```python
from dl import dl_predict, dl_predict_proba, has_enough_history, InsufficientHistoryError, MIN_READINGS

dl_predict(patient.vitals_history)        # -> ("Critical", 0.91)
dl_predict_proba(patient.vitals_history)  # -> {"Low": 0.0, "Medium": 0.0, "High": 0.09, "Critical": 0.91}  (UI only)
has_enough_history(patient.vitals_history)  # -> bool
```

- Input: list of readings `[hr, bp_sys, spo2]`, oldest first, no time column
  (exactly `Patient.vitals_history`). Ints or floats.
- Output: label in `Low | Medium | High | Critical`; probability = calibrated
  confidence in that label, **2 decimals, capped at 0.99**.
- Fast CPU inference (< 1 ms after the first call; the model loads once, about 1 s).

### History length rule

| Real readings | Behaviour |
|---|---|
| ≥ 5 | uses the **last 5** (so `VITALS_UPDATE` appends are fine) |
| 3–4 | left-padded by repeating the earliest reading |
| 0–2 | raises `InsufficientHistoryError` (subclass of `ValueError`) → **skip DL, use ML only** |

Why: padding a single reading would invent a "stable" trend, and DL has
precedence over ML for criticality, so a fake trend could wrongly override ML.

Invalid readings (not 3 numbers, out of range: HR 20–250, BP 40–250, SpO2 50–100) raise `ValueError`.

## Integration with the other modules

- **Agent (M1):** `Agent._predict` calls `dl_predictor(patient.vitals_history)` for every
  patient and catches `InsufficientHistoryError`: no `DL_Risk` fact is emitted for that patient.
  `app.py` and `agent/cli.py` pass `dl_predictor=dl_predict`. The KB is rebuilt every cycle
  (`reset_facts()`), so an old `DL_Risk` never survives a `VITALS_UPDATE`.
- **Logic (M2):** DL precedence is enforced by the policy fact `NoDLConflict(x)` (produced by
  the KB when there is no `DL_Risk` for `x`, or when DL also says Critical), required by R2:

  ```text
  DL_Risk(x,Critical,p) AND p>0.8                     -> CriticalRisk(x)
  ML_Risk(x,Critical,p) AND p>0.8 AND NoDLConflict(x) -> CriticalRisk(x)
  ```

  So DL can overrule an ML Critical, and when DL is skipped (short history) ML decides alone.
- **Contract:** the history length rule above is documented in `contracts.md` (M4 section).

**Scenario C (demo):** a single `VITALS_UPDATE` for P2 such as
`{"patient_id": "P2", "hr": 110, "bp": 95, "spo2": 91}` turns P2 from
`Low (0.97)` into `Critical (0.99)`. A milder `{hr: 95, bp: 110, spo2: 94}` gives `High (0.53)`.

## Commands (from repo root)

```bash
python -m dl.generator     # rebuild data/timeseries/vitals_sequences.csv (40k, seed 42)
python -m dl.experiments   # model selection -> dl/models/best_config.json, report/dl_experiments.md (~16 min, parallel)
python -m dl.train         # final GRU + LSTM, 5 seeds each, best on validation -> dl/models/{gru,lstm}.pt (~2 min)
python -m dl.evaluate      # tables -> report/dl_results.md, figures -> report/figures/dl/
python -m pytest tests/test_dl.py tests/test_agent.py
```

`dl_predict` uses the model named `main_model` in `best_config.json` (currently LSTM).

Trained models and the dataset are committed, so a clean checkout works without training.
Dependencies: `torch`, `numpy`, `scikit-learn`, `matplotlib` (evaluation only), all in `requirements.txt`.

## Design decisions (for the report)

- **Data:** 40,000 synthetic 5-step sequences from 6 patterns (stable normal,
  stable abnormal, recovering, slow / rapid deterioration, acute late event), with measurement
  noise (SD: HR 2, BP 3, SpO2 0.6). 20% have only 3–4 real readings (padded as at inference).
  Fixed stratified 70/15/15 split, seed 42; 20,000 training sequences used (learning curve plateaus there).
- **Labels:** from a documented rule, not from the pattern name:
  `score = level(last reading, NEWS2-inspired bands) + trend(slope over window) + acute(last-step jump)`;
  thresholds `<3 Low, <6 Medium, <10 High, else Critical`; 3% label noise.
  The same last reading can therefore be Medium (recovering), High (flat) or Critical (worsening).
- **Protocol:** weights learned on train; validation picks training size, hyperparameters
  (grid of 24 configs × 3 seeds), best epoch (early stopping on macro-F1), best seed and the
  calibration temperature; test is only reported. GRU and LSTM get the identical pipeline.
- **Model:** 2-layer LSTM, hidden 32, no dropout, lr 1e-3, over 6 channels (z-scored values +
  scaled step differences); weighted cross-entropy for class imbalance. Chosen by a rule fixed in
  advance (GRU unless LSTM is better on validation by > 1 seed std): gap +0.0025 vs std 0.0021, so
  in practice the two are tied (`report/dl_experiments.md`).
- **Results (test set):** LSTM accuracy 0.900, macro-F1 0.890, Critical recall 0.93, ECE 0.012.
  RF on last reading 0.59 F1; RF on flattened window 0.87. Same-last-reading test:
  LSTM 0.86 / GRU 0.87 vs RF-last 0.32 vs RF-flat 0.80. Full tables: `report/dl_results.md`.
- **Why not higher:** 92% of errors are sequences whose rule score sits exactly on a class
  cut-off (accuracy 0.77 there, ≥ 0.98 elsewhere), and every error is to an adjacent class.
  More data and capacity no longer help; pushing further would only mean memorising our own formula.
- **Limitations:** synthetic data and rule-defined labels (the model learns our rule,
  so this is not clinical validity); readings assumed evenly spaced (no timestamps); short window.

## Files

`constants.py` (labels, `MIN_READINGS`, paths) · `generator.py` (data + labelling rule) ·
`dataset.py` (split, normalisation, features) · `model.py` · `train.py` · `baselines.py` ·
`evaluate.py` · `predict.py` (public API) · `models/` (checkpoints incl. normaliser + temperature).
