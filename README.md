# Machine Learning on Imbalanced Data: Fraud Detection

## Overview

This project explores different Machine Learning techniques for handling imbalanced datasets, with a primary focus on fraud detection.

The project demonstrates how traditional classification models can struggle when the minority class (fraud transactions) is significantly smaller than the majority class (normal transactions).

It also explores Support Vector Machines (SVM) and Gaussian Mixture Models (GMM) to understand classification boundaries and anomaly detection.

## Objectives

- Understand the challenges of imbalanced datasets.
- Build a Random Forest classifier for fraud detection.
- Compare baseline, balanced, and hyperparameter-tuned models.
- Improve fraud detection using classification threshold tuning.
- Understand different SVM kernels and decision boundaries.
- Perform anomaly detection using Gaussian Mixture Models.
- Evaluate models using appropriate performance metrics and visualizations.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Project Structure

```text
Machine-Learning-Projects/
│
├── Random_Forest_on_imbalanced_(fraud)_data.ipynb
│
└── README.md
```

## 1. Random Forest on Imbalanced Fraud Data

A synthetic transaction dataset containing 30,000 samples and 20 features is generated using Scikit-learn.

Only approximately 1% of the transactions belong to the fraud class, making it a highly imbalanced classification problem.

### Steps Performed

- Generated an imbalanced dataset.
- Explored class distribution through visualizations.
- Split the data into training and testing sets using stratification.
- Built a baseline Random Forest classifier.
- Applied class weighting using `balanced_subsample`.
- Performed hyperparameter tuning using RandomizedSearchCV.
- Used StratifiedKFold for cross-validation.
- Optimized the classification threshold using training data.
- Compared different models using evaluation metrics.
- Visualized feature importance and confusion matrices.

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- PR-AUC
- ROC-AUC

**Important:** Accuracy alone is not a reliable metric for highly imbalanced datasets. Precision, Recall, F1-Score and PR-AUC provide better insights into fraud detection performance.

## 2. Support Vector Machine (SVM)

This section explores how Support Vector Machines classify non-linear datasets using different kernels.

### Concepts Covered

- Linear Kernel
- Polynomial Kernel
- RBF Kernel
- Decision Boundaries
- Support Vectors
- Hyperparameter C
- Gamma
- Feature Scaling
- GridSearchCV

### Datasets Used

- Moons Dataset
- Circles Dataset

Different kernels are compared to understand how they handle non-linearly separable data.

Visualizations demonstrate the impact of kernel selection and hyperparameter tuning on classification boundaries.

## 3. Gaussian Mixture Model (GMM) for Anomaly Detection

Gaussian Mixture Models are used to identify unusual data points based on their probability distribution.

### Steps Performed

- Generated clustered data with artificial anomalies.
- Tested different covariance types.
- Compared models using AIC and BIC.
- Selected the best configuration using BIC.
- Calculated log-likelihood scores.
- Identified potential anomalies using a threshold.
- Evaluated anomaly detection performance using a confusion matrix and classification metrics.

### Additional Experiment: Fraud Detection Using GMM

GMM is also applied to the fraud detection dataset using an unsupervised approach.

The experiment uses:

- StandardScaler
- Principal Component Analysis (PCA)
- Gaussian Mixture Model
- Anomaly scoring
- Precision-Recall Curve
- ROC-AUC

The model learns patterns from normal transactions and identifies potentially suspicious transactions without using fraud labels during training.

## Results

### Random Forest Model Comparison

| Model | Precision | Recall | F1-Score | PR-AUC |
|---|---:|---:|---:|---:|
| Baseline Random Forest | 0.9130 | 0.2593 | 0.4038 | 0.6087 |
| Balanced Random Forest | 0.7931 | 0.2840 | 0.4182 | 0.5859 |
| Tuned Random Forest | 0.9000 | 0.1111 | 0.1978 | 0.5350 |
| Tuned + Threshold Adjustment | 0.5789 | 0.5432 | 0.5605 | 0.5350 |

The threshold-adjusted Random Forest achieved a better balance between precision and recall compared to the default threshold.

### GMM Anomaly Detection

The synthetic anomaly detection experiment achieved:

- Precision: 0.84
- Recall: 0.90
- F1-Score: 0.87
- ROC-AUC: 0.9944

The GMM experiment on the fraud dataset also demonstrates the challenges of detecting fraud using an unsupervised approach.

## Visualizations

The notebook includes several visualizations:

- Class distribution plots
- Precision-Recall curves
- Confusion matrices
- Feature importance plots
- SVM decision boundaries
- Kernel comparison plots
- Hyperparameter tuning heatmaps
- GMM density plots
- Anomaly score distributions

## Installation and Setup

Clone the repository:

```bash
git clone <repository-url>
```

Navigate to the project directory:

```bash
cd Machine-Learning-Projects
```

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebook and run the cells sequentially.

## Key Learnings

- Why accuracy can be misleading for imbalanced datasets.
- How class weighting affects model performance.
- Why threshold tuning is important in fraud detection.
- How different SVM kernels handle non-linear data.
- How hyperparameter tuning improves model selection.
- How GMM can identify anomalies using probability distributions.
- How PCA can reduce dimensionality before anomaly detection.

## Conclusion

This project provides practical experience with classification, imbalanced learning, hyperparameter optimization, and anomaly detection.

It highlights the importance of selecting appropriate evaluation metrics and understanding the trade-offs between precision and recall when building fraud detection systems.

---

**Author:** Your Name

**Tools:** Python | Scikit-learn | Pandas | NumPy | Matplotlib | Seaborn
