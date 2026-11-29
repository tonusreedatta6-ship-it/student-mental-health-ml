# Student Mental Health Classification (Practice Pipeline)

This repository contains my practice workflow for handling tabular survey data, performing exploratory data analysis (EDA), and training machine learning models to predict student depression. I built this baseline pipeline using a public Kaggle dataset to prepare for an upcoming primary survey study on university students.

## Repository Structure
- `dataset/Student Mental health.csv` - Public survey dataset sourced from [Kaggle](https://www.kaggle.com/datasets/shariful07/student-mental-health) (101 responses, 11 columns).
- `mental_health_ml_practice.ipynb` - Google Colab notebook covering data cleaning, visualization, baseline models, and balanced evaluation.
- `requirements.txt` - Python libraries used in this notebook.

## Workflow Summary
1. **Data Cleaning:** Removed the `Timestamp` column, filled the missing value in `Age` using the median, fixed inconsistent text labels (such as `year 1` vs `Year 1`), and grouped rare academic courses under `Other`.
2. **Exploratory Analysis:** Plotted depression counts against gender, year of study, and CGPA ranges to observe class distribution.
3. **Encoding & Splitting:** Converted binary `Yes/No` responses to `1/0`, applied one-hot encoding to multi-category columns, and used an 80/20 stratified train-test split.
4. **Model Comparison & Imbalance Handling:** Because the dataset has fewer positive depression cases, I tested `StandardScaler` and `SMOTE` inside a 5-fold stratified cross-validation pipeline across five classifiers to evaluate minority-class detection.

## Results Overview

| Model | ROC-AUC Score | Key Observation |
| :--- | :---: | :--- |
| Decision Tree | 0.85 | Best generalization on small sample size |
| Logistic Regression | 0.79 | Strong linear baseline |
| Random Forest | 0.78 | 13/14 Non-Depressed, 4/7 Depressed identified |
| SVM (RBF) | 0.76 | Kernel-based margin classifier |
| XGBoost | 0.72 | Tends to overfit on limited rows (N = 101) |

*Note: On a small sample size (N = 101), simpler models like Decision Tree and Logistic Regression generalized better than XGBoost. Permutation importance analysis also showed that `Marital_Status` had the largest impact on prediction error (+22.86% error increase when shuffled).*
