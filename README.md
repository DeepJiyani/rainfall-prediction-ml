# Rainfall Prediction

A machine learning model that predicts whether it will rain on a given day from daily weather measurements.

## Results

Evaluated on a held-out test set of 74 days (20% of the data, never used for training or tuning):

| Metric | Score |
|---|---|
| ROC-AUC | 0.928 |
| Accuracy | 81.1% |
| Precision (rain) | 89.1% |
| Recall (rain) | 82.0% |
| F1 (rain) | 0.854 |

5-fold cross-validation on the training set: ROC-AUC 0.856, log loss 0.462.

The most informative features are **cloud cover**, **sunshine hours** and **humidity**.

Full numbers are in `reports/metrics.json`; figures are in `reports/figures/`.

## Approach

1. **Cleaning**: fixed column names (stray spaces, a misspelling), mapped the target to 1/0, dropped the day-of-month column. Two missing values are filled with the median inside the model pipeline, so nothing leaks from the test set.
2. **Exploration**: class balance (68% rain days), feature distributions by class, correlation analysis.
3. **Feature selection**: `maxtemp`, `temperature`, `mintemp` and `dewpoint` are 90–99% correlated, so only `dewpoint` is kept. Final features: pressure, dewpoint, humidity, cloud, sunshine, wind direction, wind speed.
4. **Model comparison**: Logistic Regression, Random Forest and Gradient Boosting, each as a full preprocessing + model pipeline, compared with stratified 5-fold cross-validation. Class weighting handles the imbalance.
5. **Tuning**: grid search on the best model (Logistic Regression), optimising log loss so the predicted probabilities stay meaningful.
6. **Evaluation**: one final evaluation on the test set: confusion matrix, ROC curve and permutation feature importance.
7. **Deployment**: the trained pipeline is saved with joblib and used by a command-line prediction script.

## Project structure

```
rainfall-prediction/
├── data/rainfall.csv                  # 366 daily weather records
├── notebooks/rainfall_prediction.ipynb  # full analysis, training and evaluation
├── src/predict.py                     # command-line predictions with the saved model
├── models/rainfall_model.joblib       # trained pipeline (created by the notebook)
├── reports/metrics.json               # final metrics
├── reports/figures/                   # plots saved by the notebook
└── requirements.txt
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# Re-run the full analysis and retrain the model
jupyter notebook notebooks/rainfall_prediction.ipynb

# Predict for one day
python src/predict.py --pressure 1012 --dewpoint 22 --humidity 90 --cloud 88 --sunshine 0.5 --winddirection 60 --windspeed 20
# -> Rain probability: 86.3%  ->  Rain

# Predict for every row of a CSV file
python src/predict.py --csv data/rainfall.csv --out predictions.csv
```

## Limitations

- The dataset is small (366 days), so the test set has only 74 days and its scores carry wide uncertainty. The cross-validation scores are the steadier estimate.
- The rows are consecutive days from one year, and the split is random. A time-based split (train on earlier months, test on later ones) would be a stricter test of forecasting future days.
