# System Test Report: Emotional Profiling AI

## 1. Functional Status: **PASS**

## 2. Performance Metrics
- Avg Latency: 34.87ms
- Max Latency: 42.89ms
- Small Image Latency: 43.64ms
- Large Image Latency: 51.60ms

## 3. Accuracy Metrics
- Hamming Accuracy: **49.90%**
- Macro F1 Score: **0.6656**

### Classification Report
```
                   precision    recall  f1-score   support

         Openness       0.51      1.00      0.68       204
Conscientiousness       0.51      1.00      0.67       203
     Extraversion       0.50      1.00      0.67       201
    Agreeableness       0.47      1.00      0.64       188
      Neuroticism       0.51      1.00      0.67       202

        micro avg       0.50      1.00      0.67       998
        macro avg       0.50      1.00      0.67       998
     weighted avg       0.50      1.00      0.67       998
      samples avg       0.50      0.96      0.63       998

```

## 4. Bias Stability Observation
- Neutral: 20.2%
- High Anxiety: 41.6%
- Extreme Stress: 48.8%

## 5. Edge Case Handling
- Invalid Path: PASS
