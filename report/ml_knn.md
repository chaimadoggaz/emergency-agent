# M3 KNN benchmark

Features: **hr, bp, resp_rate, spo2**
Selected parameters: **k=9**, weights=uniform
Validation macro-F1: **0.6553**
Validation accuracy: **0.6622**
Test accuracy: **0.6422**
Test macro precision: **0.6368**
Test macro recall: **0.6422**
Test macro-F1: **0.6370**

## Test classification report

```text
              precision    recall  f1-score   support

         Low     0.5566    0.6860    0.6146        86
      Medium     0.5248    0.4569    0.4885       116
        High     0.6111    0.6260    0.6185       123
    Critical     0.8547    0.8000    0.8264       125

    accuracy                         0.6422       450
   macro avg     0.6368    0.6422    0.6370       450
weighted avg     0.6461    0.6422    0.6420       450
```

## Candidate results

| Candidate | Accuracy | Macro-F1 |
|---|---:|---:|
| `k=3, weights=uniform` | 0.6489 | 0.6453 |
| `k=5, weights=uniform` | 0.6356 | 0.6319 |
| `k=7, weights=uniform` | 0.6444 | 0.6416 |
| `k=9, weights=uniform` | 0.6622 | 0.6553 |
| `k=11, weights=uniform` | 0.6489 | 0.6413 |
| `k=15, weights=uniform` | 0.6400 | 0.6317 |
| `k=21, weights=uniform` | 0.6467 | 0.6372 |
| `k=3, weights=distance` | 0.6400 | 0.6357 |
| `k=5, weights=distance` | 0.6289 | 0.6242 |
| `k=7, weights=distance` | 0.6311 | 0.6279 |
| `k=9, weights=distance` | 0.6578 | 0.6510 |
| `k=11, weights=distance` | 0.6444 | 0.6376 |
| `k=15, weights=distance` | 0.6489 | 0.6422 |
| `k=21, weights=distance` | 0.6511 | 0.6426 |
