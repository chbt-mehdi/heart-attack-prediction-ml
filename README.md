# Heart Attack Prediction with Machine Learning

> Five classification models compared on a 302-patient clinical dataset with scikit-learn and XGBoost. The tuned XGBoost model reached an F1 score of 0.835 and a recall of 0.917 on the test set.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

![XGBoost feature importances](images/feature-importance.png)

## Business Question

Heart attacks often happen without warning, so early risk assessment matters. Using routine clinical measurements (age, chest pain type, blood pressure, cholesterol, ECG and exercise test results), can a model tell which patients have heart disease?

1. Which of five common classifiers predicts heart disease best on this dataset?
2. Which clinical variables carry the most weight in the best model?

Missing a real case is the costly error here, so the models are ranked on **F1 score first, recall second**.

## Data

- **Source:** [Heart Disease Dataset on Kaggle](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset), included as `heart.csv`.
- **Size:** 1,025 rows x 14 columns, no missing values. 723 rows are duplicates; after removing them 302 unique patients remain.
- **Target:** `target` (1 = heart disease, 0 = no disease). 54.3% of the 302 patients are positive, so the classes are roughly balanced.
- **Key fields:** `age`, `sex`, `cp` (chest pain type), `trestbps` (resting blood pressure), `chol` (cholesterol), `thalach` (maximum heart rate), `exang` (exercise-induced angina), `oldpeak` (ST depression), `slope`, `ca` (number of major vessels), `thal` (thalassemia).

## Approach

The notebook follows the PACE framework (Plan, Analyze, Construct, Execute).

1. **Cleaning** (pandas): check types, missing values and duplicates; drop the 723 duplicate rows.
2. **Exploration:** `ydata-profiling` report and a correlation heatmap (seaborn).
3. **Preparation:** 75/25 train/test split (226 / 76 patients), features scaled with `StandardScaler`.
4. **Models** (scikit-learn, XGBoost): Logistic Regression, Gaussian Naive Bayes, Decision Tree, Random Forest, XGBoost.
5. **Tuning:** `GridSearchCV` with 4-fold cross-validation, refit on F1, for the three tree-based models.
6. **Evaluation:** precision, recall, F1, accuracy and AUC on the 76 test patients; confusion matrix and feature importances for the best model.

## Key Results

**Test set (76 patients)**

| Model                | Precision | Recall  | F1       | Accuracy | AUC      |
|----------------------|-----------|---------|----------|----------|----------|
| Logistic Regression  | 0.711111  | 0.888889| 0.790123 | 0.776316 | 0.781944 |
| Gaussian Naive Bayes | 0.794872  | 0.861111| 0.826667 | 0.828947 | 0.830556 |
| Decision Tree        | 0.742857  | 0.722222| 0.732394 | 0.750000 | 0.748611 |
| Decision Tree Test   | 0.692308  | 0.750000| 0.720000 | 0.723684 | 0.725000 |
| Random Forest Test   | 0.756098  | 0.861111| 0.805195 | 0.802632 | 0.805556 |
| XGBoost Test         | 0.767442  | 0.916667| 0.835443 | 0.828947 | 0.833333 |

"Decision Tree" is the untuned tree; the rows ending in "Test" are the models tuned with `GridSearchCV`.

**Cross-validation on the training set (4 folds)**

| Model            | Precision | Recall   | F1       | Accuracy | AUC      |
|------------------|-----------|----------|----------|----------|----------|
| Decision Tree cv | 0.824261  | 0.804688 | 0.814212 | 0.791902 | 0.830983 |
| Random Forest cv | 0.821034  | 0.921875 | 0.868267 | 0.840617 | 0.874271 |
| XGBoost cv       | 0.815922  | 0.898438 | 0.854739 | 0.827381 | 0.900885 |

- **XGBoost is the selected model.** It has the best recall (0.917), F1 (0.835) and AUC (0.833) on the test set. Gaussian Naive Bayes has the best precision (0.795) and the same accuracy (0.829).
- **Confusion matrix of XGBoost on the test set:** 33 true positives, 30 true negatives, 10 false positives, 3 false negatives. It found 33 of the 36 patients with heart disease.
- **Most important features in the XGBoost model:** `thal`, `cp` (chest pain type) and `ca` (number of major vessels), followed by `slope`, `oldpeak` and `exang`.
- **Limit:** the test set has only 76 patients, so differences of a few points between models correspond to a handful of patients.

![Confusion matrix of the XGBoost model on the test set](images/xgboost-confusion-matrix.png)

![Correlation heatmap of the clinical variables](images/correlation-heatmap.png)

## Repository Structure

```
heart-attack-prediction-ml/
├── heart_attack_pred.ipynb    full analysis: cleaning, exploration, five models, evaluation
├── heart_attack_pred.pdf      PDF export of the notebook
├── heart.csv                  dataset (1,025 rows x 14 columns)
├── PACE_stages.png            PACE framework diagram displayed in the notebook
├── R2.png                     illustration displayed in the notebook introduction
├── images/                    figures used in this README
└── README.md
```

## How to Run

1. Install Python 3 and the libraries: `pip install pandas numpy matplotlib seaborn plotly scikit-learn xgboost ydata-profiling jupyter`.
2. Clone the repository and open `heart_attack_pred.ipynb` in Jupyter.
3. Run all cells. The notebook reads `heart.csv` from the same folder, so no path needs to change.

If you only want to read the analysis, open `heart_attack_pred.pdf`.

## Author

**Mehdi Chaibat** — Data Analyst

[Portfolio](https://c-mehdi.netlify.app/) · [LinkedIn](https://www.linkedin.com/in/chaibat-mehdi-data-analyst/) · [GitHub](https://github.com/chbt-mehdi)
