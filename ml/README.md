# M3 Machine Learning

## Public function

```python
from ml import ml_predict

label, probability = ml_predict({
    "age": 72,
    "hr": 125,
    "bp": 84,
    "spo2": 88,
    "temp": 39.0,
    "resp_rate": 24,
    "symptoms": ["ChestPain", "ShortnessOfBreath"],
})
# ("High", 0.87)
```

The function returns one of `Low`, `Medium`, `High`, or `Critical` and a
probability rounded to two decimal places and capped at `0.99`.

## Feature contract

- `age`: integer years
- `hr`: heart rate in beats per minute
- `bp`: systolic blood pressure in mmHg
- `spo2`: oxygen saturation in percent
- `temp`: temperature in degrees Celsius
- `resp_rate`: breaths per minute
- `symptoms`: list using `ChestPain`, `ShortnessOfBreath`, `Fever`,
  `AbdominalPain`, `Headache`, `Dizziness`, or `Trauma`

## Run and benchmark

```powershell
python -m ml.decision_tree
python -m ml.knn
python -m ml.logistic_regression
python -m ml.svm
python -m ml.benchmark
```
