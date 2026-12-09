# Data-Driven Prediction of Liquid Oil Yield from Pyrolysis of Waste Plastics

**Machine Learning course project — Stage 1 (Problem Definition) and Stage 2 (ML Pipeline)**
Group: Muhammad Saad Cheema · _Member 2_

📄 **Full report:** [ML_Project_Stage1_Stage2_Report.pdf](ML_Project_Stage1_Stage2_Report.pdf)

## Problem

The project predicts the **liquid oil yield (wt % of feed)** from thermal and catalytic pyrolysis of waste plastics. This is a supervised **regression** task.

- **Inputs:**
  - feed composition: HDPE, LDPE, PP, PS, PVC, PET (wt %)
  - temperature, heating rate, particle size, feed mass
  - catalyst (yes/no) and reactor type
- **Data:** 315 experiments compiled from 36 published studies. After cleaning, 263 experiments from 33 studies remain.

## Pipeline (`stage2_ml_pipeline.py`)

1. **Cleaning:** text entries are converted to numbers (ranges, "?", "±", "<0.1"), and reactor names are grouped into 6 classes.
2. **Missing values:** columns with more than 50 % missing are dropped; the rest are filled with the median plus a missing-indicator flag.
3. **Outliers:** runs that fail the mass balance (oil + gas + char outside 90–110 %) are removed. Real extreme operating conditions are kept.
4. **Features:** feed mass and particle size are log-transformed, inputs are standardised, and reactor type is one-hot encoded.
5. **Split:** 80/20, stratified on oil yield, with 5-fold cross-validation on the training set.
6. **Models:** Ridge (reference), default Random Forest (**baseline**), and tuned Random Forest and Gradient Boosting (RandomizedSearchCV).
7. **Evaluation:** R², RMSE and MAE, physical interpretation, and a leave-papers-out generalisation test.

## Results

| Model | Test R² | Test RMSE (wt %) | Test MAE (wt %) |
|---|---|---|---|
| Ridge regression (reference) | 0.42 | 15.3 | 11.1 |
| Random Forest, default (baseline) | 0.60 | 12.7 | 8.3 |
| Random Forest, tuned | 0.63 | 12.1 | 8.3 |
| **Gradient Boosting, tuned (selected)** | 0.60 | 12.6 | 8.8 |

The selected model has the lowest cross-validation error. Tuning lowered the CV RMSE from 13.7 to 13.0 wt % and reduced overfitting.

The model also reproduces known pyrolysis behaviour:
- PS gives the most oil (≈94 %) and PET the least.
- Oil yield falls above ≈700 °C because of secondary cracking into gas.

![Parity plot](results/fig5_parity_baseline_vs_tuned.png)
![Temperature sensitivity](results/fig8_temperature_sensitivity.png)

## How to run

```bash
pip install pandas numpy scikit-learn scipy matplotlib joblib
python stage2_ml_pipeline.py
```

The script runs in about 1 minute. It prints every step and metric, then saves the figures and the trained model (`final_model.joblib`) to `results/`.

## Repository contents

| File | Description |
|---|---|
| `ML_Project_Stage1_Stage2_Report.pdf` | Full Stage 1 + Stage 2 report |
| `stage2_ml_pipeline.py` | Complete ML pipeline |
| `Raw_Literature_Dataset.csv` | Raw dataset |
| `results/fig1–fig8 *.png` | Figures (missing data, mass balance, model comparison, parity, residuals, feature importance, sensitivity) |
| `results/final_model.joblib` | Trained model for the Stage 3 web app |
