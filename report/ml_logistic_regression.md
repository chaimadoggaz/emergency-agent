# M3 Logistic Regression benchmark

Features: **hr, bp, resp_rate, spo2**
Selected parameters: **C=10.0**
Validation macro-F1: **0.6742**
Validation accuracy: **0.6800**
Test accuracy: **0.6667**
Test macro precision: **0.6575**
Test macro recall: **0.6597**
Test macro-F1: **0.6577**

## Test classification report

```text
              precision    recall  f1-score   support

         Low     0.6023    0.6163    0.6092        86
      Medium     0.5588    0.4914    0.5229       116
        High     0.6370    0.6992    0.6667       123
    Critical     0.8320    0.8320    0.8320       125

    accuracy                         0.6667       450
   macro avg     0.6575    0.6597    0.6577       450
weighted avg     0.6644    0.6667    0.6646       450
```

## Candidate results

| Candidate | Accuracy | Macro-F1 |
|---|---:|---:|
| `C=0.01` | 0.6733 | 0.6658 |
| `C=0.1` | 0.6622 | 0.6544 |
| `C=1.0` | 0.6756 | 0.6695 |
| `C=10.0` | 0.6800 | 0.6742 |
| `C=100.0` | 0.6800 | 0.6742 |
