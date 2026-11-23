# M3 SVM benchmark

Features: **hr, bp, resp_rate, spo2**
Selected parameters: **C=100.0**, kernel=rbf
Validation macro-F1: **0.6816**
Validation accuracy: **0.6889**
Test accuracy: **0.6622**
Test macro precision: **0.6562**
Test macro recall: **0.6712**
Test macro-F1: **0.6534**

## Test classification report

```text
              precision    recall  f1-score   support

         Low     0.5714    0.8372    0.6792        86
      Medium     0.5926    0.4138    0.4873       116
        High     0.6303    0.6098    0.6198       123
    Critical     0.8306    0.8240    0.8273       125

    accuracy                         0.6622       450
   macro avg     0.6562    0.6712    0.6534       450
weighted avg     0.6650    0.6622    0.6547       450
```

## Candidate results

| Candidate | Accuracy | Macro-F1 |
|---|---:|---:|
| `C=0.1, kernel=linear` | 0.6733 | 0.6578 |
| `C=1.0, kernel=linear` | 0.6800 | 0.6712 |
| `C=10.0, kernel=linear` | 0.6822 | 0.6731 |
| `C=100.0, kernel=linear` | 0.6822 | 0.6731 |
| `C=0.1, kernel=rbf` | 0.6822 | 0.6674 |
| `C=1.0, kernel=rbf` | 0.6867 | 0.6771 |
| `C=10.0, kernel=rbf` | 0.6822 | 0.6771 |
| `C=100.0, kernel=rbf` | 0.6889 | 0.6816 |
