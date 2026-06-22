# Week 4 — Advanced ML Optimization

Advanced machine learning project for **Telco Customer Churn Prediction**. Covers feature engineering, multiple classifier comparison, hyperparameter tuning, cross-validation, and a production-ready Streamlit application.

## Dataset

**IBM Telco Customer Churn** — real-world classification dataset with ~7,000 customer records and 20+ features including demographics, services, and billing information.

| Property | Value |
|----------|-------|
| Target | `Churn` (Yes/No) |
| Type | Binary Classification |
| Imbalance | ~27% churn rate |

## Project Structure

```
Week4-Advanced-ML-Optimization/
├── data/                          # Raw & engineered datasets
├── models/                        # Trained models (joblib)
├── notebooks/
│   └── advanced_models.ipynb      # Full ML workflow notebook
├── feature_engineering/
│   └── preprocess.py                # Feature engineering pipeline
├── screenshots/                   # Output visualizations
├── app.py                         # Streamlit web application
├── train_pipeline.py              # End-to-end training script
├── model_comparison.ipynb         # Model comparison report
├── requirements.txt
└── README.md
```

## Models Trained

| Model | Description |
|-------|-------------|
| Logistic Regression | Linear baseline classifier |
| Decision Tree | Non-linear tree-based model |
| Random Forest | Ensemble of decision trees |
| K-Nearest Neighbors | Instance-based learning |
| Support Vector Machine | Kernel-based classifier |

## Feature Engineering

- Missing value imputation (median / mode)
- One-hot encoding for categorical variables
- StandardScaler for numeric features
- IQR-based outlier capping
- Domain features: `ChargePerMonth`, `ChargeRatio`, `NumAddOnServices`, `IsMonthToMonth`, `TenureGroup`

## Evaluation Metrics

- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- ROC Curve & AUC
- 5-Fold Cross-Validation

## Hyperparameter Tuning

- **GridSearchCV** for Random Forest, Decision Tree, SVM, KNN
- **RandomizedSearchCV** for Logistic Regression
- Parameters tuned: `max_depth`, `n_estimators`, `min_samples_split`, `C`, `kernel`, `n_neighbors`

## Quick Start

### 1. Install dependencies

```bash
cd Week4-Advanced-ML-Optimization
pip install -r requirements.txt
```

### 2. Train models

```bash
python train_pipeline.py
```

This will:
- Download the dataset
- Run feature engineering
- Train all 5 models
- Perform hyperparameter tuning on the best model
- Save models to `models/` and results to `models/comparison_results.json`

### 3. Launch Streamlit app

```bash
streamlit run app.py
```

### 4. Run notebooks

```bash
jupyter notebook notebooks/advanced_models.ipynb
jupyter notebook model_comparison.ipynb
```

## Streamlit App Features

- **Dataset Overview** — explore raw and engineered data
- **Model Comparison** — side-by-side metrics and charts
- **Predict Churn** — real-time predictions with probability gauge
- **Performance Charts** — ROC curves, confusion matrices, CV box plots

## Model Comparison Results

| Model | Accuracy | F1 Score | ROC AUC | CV F1 (mean) |
|-------|----------|----------|---------|--------------|
| **Logistic Regression** | **0.803** | **0.587** | **0.846** | **0.592** |
| SVM | 0.797 | 0.560 | 0.800 | 0.568 |
| KNN | 0.760 | 0.542 | 0.779 | 0.548 |
| Random Forest | 0.775 | 0.536 | 0.819 | 0.541 |
| Decision Tree | 0.721 | 0.475 | 0.642 | 0.505 |

**Best Model:** Logistic Regression (selected by F1 score, tuned with RandomizedSearchCV)

Results are saved in `models/comparison_results.json`. Screenshots are in `screenshots/`.

## Technologies

- Python 3.11+
- Scikit-learn
- Pandas / NumPy
- Matplotlib / Seaborn / Plotly
- Streamlit
- Joblib

## Learning Outcomes

- Build and compare advanced ML models
- Apply professional feature engineering
- Tune hyperparameters with GridSearchCV / RandomizedSearchCV
- Validate model stability with K-Fold cross-validation
- Deploy a production-ready ML web application

## Author

DawoodTech — Week 4 Internship Task

## Submission Checklist

| Deliverable | Location |
|-------------|----------|
| ML Notebook (Advanced Models) | `notebooks/advanced_models.ipynb` |
| Feature Engineered Dataset | `data/telco_churn_engineered.csv` |
| Streamlit Application | `app.py` |
| Model Comparison Report | `model_comparison.ipynb` + `models/comparison_results.json` |
| Screenshots | `screenshots/` |
| Trained Models | `models/*.joblib` |

### GitHub Repository

Repository is initialized and committed locally. To push to your existing GitHub repo:

```bash
cd Week4-Advanced-ML-Optimization
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

Replace the URL with your GitHub repository link, then add it here for submission.

### Reproduce the full workflow

```bash
cd Week4-Advanced-ML-Optimization
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_pipeline.py
streamlit run app.py
```

### Dataset

IBM Telco Customer Churn — binary classification, ~7,000 records, ~27% churn rate.

### Best Model

Logistic Regression (F1 = 0.587, ROC AUC = 0.846), tuned with RandomizedSearchCV.
