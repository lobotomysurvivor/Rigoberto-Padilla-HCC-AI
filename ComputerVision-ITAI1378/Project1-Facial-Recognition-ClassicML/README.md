# Facial Recognition Using Classic Machine Learning (ITAI 1378)

## Problem Statement
Facial recognition requires extracting discriminative visual features from raw pixel arrays while preventing model overfitting on high-dimensional image data. This project evaluates how different hand-crafted feature descriptors and classical machine learning classifiers perform on multi-class facial identification.

## Approach
1. **Preprocessing & Feature Extraction:** Extracted Histogram of Oriented Gradients (HOG) and Local Binary Patterns (LBP) features to capture edge structure and local texture.
2. **Model Training & Tuning:** Trained and compared multiple classifiers—including Support Vector Machines (SVM), Random Forest, k-Nearest Neighbors (k-NN), and Naive Bayes—using controlled random seeds and hyperparameter optimization (Grid Search / Random Search).
3. **Evaluation:** Compared training versus validation accuracy, overfitting gaps, and confusion matrices across feature-model combinations.

## Results & Key Findings
- **Top Performing Pipeline:** **SVM paired with HOG features** achieved the strongest balance of validation accuracy and generalization, outperforming raw pixel baselines and tree-based models on high-dimensional gradient features.
- **Overfitting Analysis:** High-capacity models showed larger train-to-validation gaps on raw features, demonstrating that structured gradient descriptors (HOG) significantly improve generalization on facial data.

## Dataset
This project uses the **Olivetti Faces dataset** (400 grayscale facial images across 40 subjects). Per repository guidelines, the dataset is not stored directly in GitHub and is loaded programmatically via Scikit-learn:
```python
from sklearn.datasets import fetch_olivetti_faces
faces = fetch_olivetti_faces()
```

## Technologies Used
- Python 3
- Scikit-learn (`SVC`, `RandomForestClassifier`, `KNeighborsClassifier`, `GaussianNB`)
- Scikit-image / OpenCV (HOG & LBP feature extraction)
- NumPy, Matplotlib, Seaborn

## How to Run
1. Open the `.ipynb` notebook in **Google Colab** or **Jupyter Notebook**.
2. Run all cells sequentially (`Runtime` → `Run all`) to reproduce the feature extraction, model training, and evaluation plots.
