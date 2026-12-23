# Data Dictionary

**Project:** Customer Churn Prediction & Retention Intelligence System

**Version:** 1.0

## Dataset Overview

- Dataset: IBM Telco Customer Churn.
- Dataset structure: 7,043 rows and 21 columns.
- Unit of observation: One customer record.
- Unique customer identifiers: 7,043.
- Exact duplicate rows: 0.
- Missing cells: 11, all in TotalCharges.
- Dataset type: Illustrative customer snapshot.
- Local source: `data/Telco-Customer-Churn.csv`.
- Provenance: `data/dataset_provenance.json`.

## Field Definitions

| Column | Description | Raw Pandas Type | Logical Type | Role | Observed Nonblank Domain | Blank Count | Distinct Nonblank Count |
|---|---|---|---|---|---|---:|---:|
| customerID | Unique customer identifier | str | String | Identifier | Unique nonblank identifier | 0 | 7043 |
| gender | Customer gender | str | Category | Candidate feature | Female, Male | 0 | 2 |
| SeniorCitizen | Senior citizen indicator | int64 | Binary integer | Candidate feature | 0, 1 | 0 | 2 |
| Partner | Whether the customer has a partner | str | Category | Candidate feature | No, Yes | 0 | 2 |
| Dependents | Whether the customer has dependents | str | Category | Candidate feature | No, Yes | 0 | 2 |
| tenure | Months with the company | int64 | Integer | Candidate feature | 0 to 72 | 0 | 73 |
| PhoneService | Phone service subscription | str | Category | Candidate feature | No, Yes | 0 | 2 |
| MultipleLines | Multiple phone lines | str | Category | Candidate feature | No, No phone service, Yes | 0 | 3 |
| InternetService | Internet service type | str | Category | Candidate feature | DSL, Fiber optic, No | 0 | 3 |
| OnlineSecurity | Online security subscription | str | Category | Candidate feature | No, No internet service, Yes | 0 | 3 |
| OnlineBackup | Online backup subscription | str | Category | Candidate feature | No, No internet service, Yes | 0 | 3 |
| DeviceProtection | Device protection subscription | str | Category | Candidate feature | No, No internet service, Yes | 0 | 3 |
| TechSupport | Technical support subscription | str | Category | Candidate feature | No, No internet service, Yes | 0 | 3 |
| StreamingTV | Television streaming subscription | str | Category | Candidate feature | No, No internet service, Yes | 0 | 3 |
| StreamingMovies | Movie streaming subscription | str | Category | Candidate feature | No, No internet service, Yes | 0 | 3 |
| Contract | Customer contract type | str | Category | Candidate feature | Month-to-month, One year, Two year | 0 | 3 |
| PaperlessBilling | Paperless billing indicator | str | Category | Candidate feature | No, Yes | 0 | 2 |
| PaymentMethod | Customer payment method | str | Category | Candidate feature | Bank transfer (automatic), Credit card (automatic), Electronic check, Mailed check | 0 | 4 |
| MonthlyCharges | Monthly service charges | float64 | Numeric | Candidate feature | 18.25 to 118.75 | 0 | 1585 |
| TotalCharges | Accumulated customer charges | str | Nullable numeric | Candidate feature | 18.8 to 8684.8 | 11 | 6530 |
| Churn | Whether the customer has churned | str | Binary category | Target | No, Yes | 0 | 2 |

## Target Distribution

| Churn | Count | Percentage |
|---|---:|---:|
| Yes | 1,869 | 26.54% |
| No | 5,174 | 73.46% |

The target distribution is imbalanced. Subsequent model evaluation
must include metrics beyond accuracy.

## Data Quality and Preprocessing Decisions

- customerID is an identifier and is excluded from candidate model inputs.
- SeniorCitizen represents a binary categorical indicator.
- tenure represents customer relationship duration.
- TotalCharges is stored as text in the raw Pandas inventory but has an intended numeric meaning.
- TotalCharges contains 11 blank cells.
- The blank TotalCharges records were previously observed in zero-tenure customer records.
- This association does not establish the cause of missingness.
- Missing-value treatment must be justified and implemented in an approved later phase.
- Target encoding and feature transformations have not been applied.
- Candidate feature suitability and potential leakage remain subject to evaluation.
- Observed domains describe this snapshot and are not automatically universal business constraints.

## Dataset Limitations

- The illustrative dataset does not establish causal relationships.
- The dataset cannot independently validate future-month churn forecasts.
- No real-world retention uplift can be claimed from this snapshot.
- Raw data and customer-level derivatives must not be publicly redistributed under the current project use policy.

## Validation Status

- Dataset provenance and file integrity verified in prior checkpoints.
- Field inventory reconciled with Step 03.04A.
- Formal Pandera schema and validation tests remain pending.
- No cleaning, imputation, training, or data transformation was performed in this step.
