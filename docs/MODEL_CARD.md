# Customer Churn Model Card

## Model Details

- Model: XGBoost binary classifier.
- CPU-only implementation.
- Model fit rows: 3,380.
- Candidate features: 19.
- Random seed: 42.
- Selected calibration policy: uncalibrated.
- Selected decision threshold: 0.20.

## Intended Use

Illustrative churn-risk scoring and retention decision support.
Not intended for autonomous decisions about individual customers.

## Dataset

IBM Telco illustrative customer snapshot, 7,043 records.
Dataset provenance and redistribution limitations are documented separately.
Raw customer-level data must not be publicly redistributed.

## Training and Evaluation

- Original training set: 5,634 customers.
- Reserved holdout: 1,409 customers.
- Calibration partition: 1,127 customers.
- Policy validation partition: 1,127 customers.
- Hyperparameters selected using original training cross-validation.
- Calibration and threshold fixed before final holdout evaluation.
- Full-snapshot descriptive EDA preceded splitting.

## Final Holdout Performance

| Metric | Default | Optimized |
|---|---:|---:|
| threshold | 0.5000 | 0.2000 |
| accuracy | 0.8027 | 0.7225 |
| precision | 0.6714 | 0.4871 |
| recall | 0.5027 | 0.8556 |
| f1 | 0.5749 | 0.6208 |
| roc_auc | 0.8472 | 0.8472 |
| average_precision | 0.6605 | 0.6605 |
| brier | 0.1350 | 0.1350 |
| log_loss | 0.4144 | 0.4144 |
| TN | 943.0000 | 698.0000 |
| FP | 92.0000 | 337.0000 |
| FN | 186.0000 | 54.0000 |
| TP | 188.0000 | 320.0000 |
| hypothetical_error_cost | 1022.0000 | 607.0000 |

## Decision Cost Assumptions

False positive: 1 hypothetical cost unit.
False negative: 5 hypothetical cost units.
Observed hypothetical error-cost reduction: 40.61%.
This is not measured financial savings or retention uplift.

## Explainability

Native exact XGBoost TreeSHAP on 256 training-policy records.
Contributions explain model log-odds, not causal effects.

| Feature | Mean absolute grouped SHAP |
|---|---:|
| Contract | 0.771543 |
| tenure | 0.395850 |
| MonthlyCharges | 0.334460 |
| OnlineSecurity | 0.235739 |
| InternetService | 0.190738 |
| TotalCharges | 0.137099 |
| TechSupport | 0.136878 |
| PaymentMethod | 0.123712 |
| PaperlessBilling | 0.103559 |
| MultipleLines | 0.081058 |

## Responsible Evaluation and Limitations

- Gender and senior-citizen subgroup metrics are separately reported.
- Senior-citizen groups show different false-positive rates.
- Subgroup differences do not establish fairness or discrimination.
- Population representativeness is not established.
- No causal interpretation or future-month forecasting claim.
- Threshold optimization uses hypothetical costs.
- No real-world retention intervention or uplift was tested.
- Model performance monitoring requires subsequently observed outcomes.
- Native Windows runtime remains incompatible with its current application control policy; evaluation ran in local WSL 1.
- No production or cloud deployment has been verified.

## Artifact Integrity

Local model SHA256: b652265359699c04543d5d0faf3ed777cb7adabc19d4b5652c80e907fab3f6a8
