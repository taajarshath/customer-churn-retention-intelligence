# Retention Intelligence Simulator

## Purpose

Illustrative customer prioritization and limited-budget retention planning.

## Decision policy

- Reuse frozen registered XGBoost model version 1.
- Preserve decision threshold of 0.20.
- Use synthetic customer profiles only for dashboard demonstrations.
- Eligible customers must exceed or equal the threshold and have
  positive hypothetical net benefit.
- Rank eligible customers by descending hypothetical net benefit.
- Allocate contacts within the available budget.

## Scenario calculations

Hypothetical retained contribution:

Monthly charges × assumed contribution months × assumed margin

Hypothetical avoided churn:

Model score × assumed relative intervention effect

Expected hypothetical benefit:

Hypothetical avoided churn × hypothetical retained contribution

Expected hypothetical net benefit:

Expected hypothetical benefit − contact cost

With equal contact costs, descending positive net benefit maximizes
the modeled net benefit within the stated capacity constraint.

## Limitations

The snapshot dataset does not establish future churn probabilities,
causal intervention effects, real savings, or actual retention uplift.

The frozen probability model is uncalibrated. Scenario outputs are
illustrative, assumption-dependent estimates, not validated forecasts.

The contribution window, margin, contact costs and intervention
effect are user-controlled assumptions rather than company evidence.

The model includes demographic variables and has documented subgroup
error disparities. Human oversight and fairness evaluation are required
before any actual operational targeting.

Only locally generated, checksum-verified model artifacts are loaded.
No real customer-level data are exported by this demonstration.

The dashboard environment report identifies whether Streamlit is
available or temporarily deferred in favor of an offline Plotly report.
