# Graduate Admission Chance Prediction — Regression

Prospective students want a realistic estimate of their odds. This project predicts the continuous **Chance of Admit** from test scores and profile strength using **linear and ensemble regressors**.

---

## Dataset

`data/Admission_Predict.csv` — **500 applicants**, 7 features: GRE, TOEFL, University Rating, SOP, LOR, CGPA, Research.

| Target distribution | Correlations |
|---|---|
| ![Target](images/target_distribution.png) | ![Correlation heatmap](images/correlation_heatmap.png) |

![GRE vs admit](images/gre_vs_admit.png)

CGPA, GRE and TOEFL are the strongest linear correlates of admission chance.

---

## Approach

1. Drop the ID column, standard-scale features.
2. 80 / 20 train / test split.
3. Compare **Linear Regression, Ridge, Lasso, Random Forest**.
4. Inspect standardized coefficients for interpretability.

![Feature coefficients](images/feature_coefficients.png)

---

## Results

A plain **linear regression already explains ~80% of the variance** on held-out applicants (metrics computed in this repo):

| Metric | Score |
|---|---|
| R² | **0.80** |
| RMSE | 0.060 |
| MAE | 0.042 |

![Predicted vs actual](images/predicted_vs_actual.png)

**CGPA is by far the dominant driver**, followed by GRE and TOEFL scores and the strength of the statement of purpose / research experience.

---

## Run it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/admission_regression.ipynb
```

**Stack:** Python · scikit-learn · pandas · seaborn
