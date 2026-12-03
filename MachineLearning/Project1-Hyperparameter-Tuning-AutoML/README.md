# Hyperparameter Tuning & AutoML Benchmark

## Problem Statement
Default machine learning configurations often leave predictive performance on the table or require extensive manual trial-and-error. This project compares manual hyperparameter optimization strategies (Grid Search and Random Search) against Automated Machine Learning (AutoML) on multi-class classification.

## Approach
1. **Baseline Model:** Trained a default `RandomForestClassifier` on a 70/30 train-test split (`random_state=1`) to establish a benchmark.
2. **Grid Search (`GridSearchCV`):** Exhaustively evaluated 9 parameter combinations across `n_estimators` (`50, 100, 200`) and `max_depth` (`5, 10, None`) using 5-fold cross-validation.
3. **Random Search (`RandomizedSearchCV`):** Sampled 10 random combinations across a broader hyperparameter distribution (`n_estimators` 50–500, `max_depth`, and `min_samples_split`) using 5-fold cross-validation.
4. **AutoML (`AutoGluon`):** Trained and ensembled 11 diverse tabular models (including CatBoost, LightGBM, XGBoost, ExtraTrees, and Neural Networks) within a 60-second time budget.

## Results & Key Findings

| Method / Model | Key Parameters / Notes | Score |
| :--- | :--- | :--- |
| **Baseline Random Forest** | Default hyperparameters | **95.56%** (Test Accuracy) |
| **Grid Search CV** | `max_depth=5`, `n_estimators=200` | **94.29%** (5-Fold CV) |
| **Random Search CV** | `n_estimators=450`, `max_depth=5`, `min_samples_split=5` | **95.24%** (5-Fold CV) |
| **AutoGluon (CatBoost / NeuralNet)** | Automated preprocessing & model selection | **97.78%** (Test Accuracy) |

- **Key Finding:** Random Search achieved a higher 5-fold CV score (`95.24%`) than Grid Search (`94.29%`) by exploring a wider parameter space, while AutoGluon outperformed all single tuned models by reaching **97.78% test accuracy** across multiple architectures.

## Dataset
This project uses the **Iris dataset** (150 samples, 4 continuous features, 3 target classes), loaded programmatically via Scikit-learn:
```python
from sklearn.datasets import load_iris
iris = load_iris()
```

## Technologies Used
- Python 3.13
- Scikit-learn (`RandomForestClassifier`, `GridSearchCV`, `RandomizedSearchCV`)
- AutoGluon (`TabularPredictor`)
- Pandas, NumPy

## How to Run
1. Open `Module_11_Lab_Hyperparameter_Tuning_AutoML.ipynb` in **Google Colab** or **Jupyter Notebook**.
2. Install AutoGluon if running in a fresh environment (`pip install autogluon.tabular`).
3. Run all cells sequentially (`Runtime` → `Run all`) to reproduce the tuning runs and AutoGluon leaderboard.
