# Supervised Machine Learning Projects

A collection of three supervised learning mini-projects built with Python and Scikit-learn, covering **regression**, **classification** and **hyperparameter tuning**.

| # | Project | Task | Best Result |
|---|---|---|---|
| 1 | Medical Insurance Cost Prediction | Regression | R² = **0.80** |
| 2 | Titanic Survival Prediction | Binary classification | **82.6%** accuracy (82.9% 5-fold CV) |
| 3 | Iris Classification + GridSearchCV | Multi-class classification, tuning | 100% on test split |

---

## 1. Medical Insurance Cost Prediction

Predicts individual medical insurance **charges** from personal attributes using **Linear Regression**.

**Dataset:** `insurance.csv`, 1,338 records with `age`, `sex`, `bmi`, `children`, `smoker`, `region`, `charges`.

**Steps**
- Exploratory data analysis: histograms, count plots, box plots, correlation heatmap
- Removed 1 duplicate row, no missing values
- Encoded `sex` and `smoker` as binary, one-hot encoded `region`
- Feature engineering: created BMI categories (underweight / normal / overweight / obese)
- Standardized `age`, `bmi` and `children` with `StandardScaler`
- 80/20 train-test split, trained `LinearRegression`

**Result**

| Metric | Score |
|---|---|
| R² | 0.805 |
| Adjusted R² | 0.796 |

---

## 2. Titanic Survival Prediction

Predicts whether a passenger survived using the Titanic dataset (loaded from Seaborn).

**Steps**
- Dropped redundant columns (`deck`, `embark_town`, `alive`, `class`, `who`, `adult_male`)
- Filled missing `age` values, dropped 2 rows with missing `embarked`
- Label encoded `sex` and `embarked`
- 80/20 train-test split (`random_state=42`), scaling for distance-based models
- Compared five classifiers using accuracy, confusion matrix, precision, recall and F1-score
- Validated the best model with 5-fold cross-validation

**Results**

| Model | Test Accuracy |
|---|---|
| Logistic Regression | 80.34% |
| K-Nearest Neighbors (k=5) | 77.53% |
| Gaussian Naive Bayes | 77.53% |
| Decision Tree | 74.72% |
| **SVM (RBF kernel)** | **82.58%** |

5-fold cross-validation (SVM): mean accuracy **82.91%**

---

## 3. Iris Classification with GridSearchCV

Classifies iris flowers into *setosa*, *versicolor* and *virginica*, and demonstrates **hyperparameter tuning**.

**Steps**
- Trained **KNN** (k=5) and **SVM** classifiers on the Iris dataset (80/20 split)
- Both reached 100% accuracy on the 30-sample test split
- Ran `cross_val_score` (5-fold) on SVM: mean accuracy 0.95
- Tuned SVM parameters `C` (1, 10, 20, 30) and `kernel` (rbf, linear) using **GridSearchCV** and **RandomizedSearchCV**
- Inspected results through `cv_results_` in a DataFrame

---

## Tech Stack

- **Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
- **Tools:** Jupyter Notebook

## How to Run

```bash
git clone https://github.com/ns4390037-debug/supervised-ml-projects.git
cd supervised-ml-projects

pip install pandas numpy matplotlib seaborn scikit-learn jupyter

jupyter notebook
```

Open the notebook of the project you want to run. The insurance project needs `insurance.csv` in the same folder; the Titanic and Iris datasets load directly from Seaborn.

## Project Structure

```
supervised-ml-projects/
├── insurance-cost-prediction/
│   ├── insurance_cost_prediction.ipynb
│   └── insurance.csv
├── titanic-survival-prediction/
│   └── titanic_survival_prediction.ipynb
├── iris-gridsearchcv/
│   └── iris_gridsearchcv.ipynb
└── README.md
```

## Future Improvements

- Try Ridge/Lasso, Random Forest and Gradient Boosting models
- Use scikit-learn `Pipeline` to keep preprocessing inside cross-validation
- Run GridSearchCV on the training split and report final test performance
- Add feature importance and residual analysis for the insurance model

## Author

**Nishant Sharma** · [GitHub](https://github.com/ns4390037-debug) · [LinkedIn](https://www.linkedin.com/in/nishant-sharma-412984338/)
