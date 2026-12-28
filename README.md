# ðŸ¦ CreditPathAI â€” Intelligent Credit Risk Analytics

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange)
![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-purple)
![Version](https://img.shields.io/badge/Version-6.0-green)
![Status](https://img.shields.io/badge/Status-Development%20Complete-brightgreen)

## ðŸ“Œ Project Overview

CreditPathAI is an end-to-end machine learning and credit risk analytics platform designed to analyze loan default risk using applicant financial information.

The platform combines predictive machine learning, explainable artificial intelligence, interactive scenario simulation, batch processing, portfolio analytics, probability calibration assessment and demographic fairness auditing into a unified Streamlit dashboard.

## ðŸŽ¯ Project Objectives

- Predict loan default risk using supervised machine learning.
- Compare multiple classification algorithms.
- Improve model transparency through SHAP explanations.
- Simulate alternative financial scenarios.
- Automate batch loan risk predictions.
- Analyze portfolio-level risk distributions.
- Evaluate model reliability and demographic performance disparities.

## ðŸ“Š Project Highlights

| Parameter | Details |
|---|---|
| Dataset records | 148,670 |
| Original dataset columns | 34 |
| Selected input features | 12 |
| Machine learning models | 3 |
| Training records | 118,936 |
| Testing records | 29,734 |
| Random Forest test accuracy | 88.51% |
| Random Forest ROC-AUC | 0.8653 |
| Configured batch processing limit | 10,000 records |
| Application version | 6.0 |

## ðŸš€ Key Features

### 1. Credit Risk Assessment

- Interactive applicant information form.
- Multiple machine learning model selection.
- Default risk score estimation.
- Low, Moderate and High risk categorization.
- Automatic Loan-to-Value ratio calculation.
- Downloadable applicant assessment reports.

### 2. Explainable AI (SHAP)

- Individual prediction explanations.
- Feature contribution visualization.
- Positive and negative risk factors.
- Baseline versus applicant score comparison.
- Improved model interpretability.

### 3. What-If Risk Simulator

- Interactive financial parameter modification.
- Income and loan amount simulation.
- Credit score and debt-to-income analysis.
- Original versus simulated risk comparison.
- Downloadable scenario reports.

### 4. Batch Loan Prediction

- CSV-based applicant data upload.
- Automated input validation.
- Vectorized machine learning predictions.
- Portfolio risk distribution.
- Default score visualization.
- Risk category filtering.
- Downloadable batch prediction reports.

### 5. Model Performance Analytics

- Accuracy, Precision, Recall and F1 Score.
- ROC-AUC comparison.
- Average Precision comparison.
- Training time analysis.
- Interactive performance visualizations.

### 6. Model Reliability and Fairness

- Confusion matrix heatmaps.
- ROC curves.
- Precision-recall curves.
- Probability calibration curves.
- Brier score comparison.
- Gender and age-group performance auditing.
- True positive and false positive rate disparities.
- Downloadable evaluation reports.

## ðŸ—ï¸ System Architecture

```mermaid
flowchart TD
    A[Loan Default Dataset] --> B[Data Preprocessing]
    B --> C[Feature Selection]
    C --> D[Stratified Train-Test Split]
    D --> E[Training Data]
    D --> F[Test Data]
    E --> G[Preprocessing and ML Pipelines]
    G --> H[Logistic Regression]
    G --> I[Decision Tree]
    G --> J[Random Forest]
    H --> K[Trained Model Artifacts]
    I --> K
    J --> K
    K --> L[Model Evaluation]
    F --> L
    L --> M[Evaluation Reports]
    K --> N[Streamlit Application]
    M --> N
    N --> O[Risk Assessment and SHAP]
    N --> P[What-If Simulation]
    N --> Q[Batch Prediction]
    N --> R[Model Analytics]
    N --> S[Reliability and Fairness]
```

## ðŸ› ï¸ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning and preprocessing |
| SHAP | Explainable artificial intelligence |
| Matplotlib | Data visualization |
| Streamlit | Interactive web application |
| Joblib | Model serialization |
| Jupyter Notebook | Exploratory analysis |
| Git and GitHub | Version control |

## ðŸ“‚ Dataset Description

The project uses a loan default dataset containing 148,670 records and 34 original attributes.

The prediction target is `Status`:

- `0` â€” Non-default
- `1` â€” Default

### Class Distribution

| Class | Records |
|---|---:|
| Non-default | 112,031 |
| Default | 36,639 |
| Total | 148,670 |

### Selected Features

| Feature | Description |
|---|---|
| loan_amount | Loan amount |
| income | Applicant income |
| Credit_Score | Applicant credit score |
| term | Loan repayment term |
| property_value | Property valuation |
| dtir1 | Debt-to-income ratio |
| LTV | Loan-to-value ratio |
| loan_type | Loan category |
| loan_purpose | Purpose of loan |
| credit_type | Credit information category |
| Credit_Worthiness | Creditworthiness category |
| occupancy_type | Property occupancy category |

Gender and age are excluded from direct prediction inputs and used separately for descriptive fairness evaluation.

Dataset provenance, categorical definitions and redistribution permissions require verification.

## âš™ï¸ Machine Learning Pipeline

```mermaid
flowchart LR
    A[Raw Features] --> B[ColumnTransformer]
    B --> C[Numerical Imputation]
    B --> D[Categorical Imputation]
    C --> E[Standard Scaling]
    D --> F[One-Hot Encoding]
    E --> G[Classifier]
    F --> G
    G --> H[Prediction and Default Score]
```

The preprocessing pipeline includes:

- Median imputation for numerical features.
- Most-frequent imputation for categorical features.
- Standard scaling.
- One-hot encoding.
- Unknown-category handling.
- Stratified 80:20 train-test splitting.
- Class-weight balancing.
- Reproducible model training.

## ðŸ¤– Machine Learning Models

### Logistic Regression

A baseline classification algorithm used to estimate default scores and establish comparative performance.

### Decision Tree

A tree-based classification algorithm capable of learning nonlinear decision boundaries.

### Random Forest

An ensemble learning algorithm that combines multiple decision trees to improve predictive performance.

## ðŸ“ˆ Model Performance

Previously recorded held-out test results:

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest | 88.51% | 84.73% | 65.12% | 73.64% | 0.8653 |
| Decision Tree | 86.04% | 74.89% | 65.23% | 69.73% | 0.8466 |
| Logistic Regression | 82.34% | 67.49% | 54.67% | 60.40% | 0.7989 |

Random Forest achieved the highest recorded accuracy, F1 Score and ROC-AUC among the three evaluated models.

These results represent internal test-set performance and do not establish external validity or production readiness.

## ðŸ§  Explainable Artificial Intelligence

CreditPathAI integrates SHAP (SHapley Additive exPlanations) to estimate individual feature contributions to model predictions.

The explanation module identifies factors that increase or decrease the model's estimated default score relative to 50 synthetic reference applicant profiles.

SHAP explanations describe model behavior and should not be interpreted as causal relationships.

## ðŸ”¬ What-If Analysis

The scenario simulation module enables users to explore how changes in financial parameters affect model predictions.

```mermaid
flowchart LR
    A[Original Applicant] --> B[Original Risk Score]
    A --> C[Modify Financial Parameters]
    C --> D[Recalculate LTV]
    D --> E[Generate New Prediction]
    B --> F[Compare Results]
    E --> F
```

## ðŸ“Š Portfolio Risk Analytics

The batch prediction module supports:

- Multiple applicant records.
- Automated data validation.
- Risk category segmentation.
- Portfolio-level score analysis.
- Interactive filtering.
- CSV report generation.

## âš–ï¸ Model Reliability and Fairness

The evaluation module assesses classification errors, ranking performance, probability reliability and demographic group differences.

Fairness analysis compares:

- Group-level accuracy.
- Actual default rates.
- Predicted default rates.
- True positive rates.
- False positive rates.
- Performance disparity gaps.

The audit is descriptive and does not establish that the models are unbiased or compliant with lending regulations.

## ðŸ“¸ Application Screenshots

### Credit Risk Assessment

![Credit Risk Assessment](screenshots/risk_assessment.png)

### Explainable AI

![SHAP Explanation](screenshots/explainable_ai.png)

### What-If Analysis

![What-If Analysis](screenshots/what_if_analysis.png)

### Batch Prediction

![Batch Prediction](screenshots/batch_prediction.png)

### Model Analytics

![Model Analytics](screenshots/model_analytics.png)

### Model Reliability and Fairness

![Model Reliability](screenshots/model_reliability.png)

## ðŸ’» Installation and Setup

### Clone the repository

```bash
git clone https://github.com/Ritm05/loan-risk-prediction-ml.git
cd loan-risk-prediction-ml
```

### Create a virtual environment

```bash
python -m venv .venv
```

### Activate the virtual environment on Windows

```powershell
.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
python -m pip install -r streamlit_app/requirements.txt
```

### Train the models (optional)

Requires the original dataset in the project root.

```bash
python train_models.py
```

### Generate advanced evaluation reports (optional)

```bash
python evaluate_models.py
```

### Launch the application

```bash
python -m streamlit run streamlit_app/app.py
```

Open the application at:

http://localhost:8501

The SHAP explanation module generates 50 synthetic reference applicant profiles and does not require the original dataset at runtime.

## ðŸ“ Repository Structure

```text
loan-risk-prediction-ml/
â”‚
â”œâ”€â”€ streamlit_app/
â”‚   â”œâ”€â”€ app.py
â”‚   â”œâ”€â”€ utils.py
â”‚   â”œâ”€â”€ explainability.py
â”‚   â”œâ”€â”€ what_if.py
â”‚   â”œâ”€â”€ batch_prediction.py
â”‚   â”œâ”€â”€ model_reliability.py
â”‚   â”œâ”€â”€ requirements.txt
â”‚   â”‚
â”‚   â”œâ”€â”€ models/
â”‚   â”‚   â”œâ”€â”€ logistic_regression_pipeline.joblib
â”‚   â”‚   â”œâ”€â”€ decision_tree_pipeline.joblib
â”‚   â”‚   â”œâ”€â”€ random_forest_pipeline.joblib
â”‚   â”‚   â””â”€â”€ model_performance_summary.csv
â”‚   â”‚
â”‚   â””â”€â”€ evaluation/
â”‚       â”œâ”€â”€ advanced_metrics.csv
â”‚       â”œâ”€â”€ confusion_matrices.csv
â”‚       â”œâ”€â”€ roc_curves.csv
â”‚       â”œâ”€â”€ precision_recall_curves.csv
â”‚       â”œâ”€â”€ calibration_curves.csv
â”‚       â””â”€â”€ fairness_report.csv
â”‚
â”œâ”€â”€ screenshots/
â”œâ”€â”€ microsoft_notebooks/
â”œâ”€â”€ model/
â”œâ”€â”€ train_models.py
â”œâ”€â”€ evaluate_models.py
â”œâ”€â”€ Loan_default.csv
â”œâ”€â”€ README.md
â”œâ”€â”€ .gitignore
â””â”€â”€ LICENSE
```

Original exploratory notebooks and supporting files are also retained in the repository.

## ðŸŒ Deployment

Streamlit Community Cloud deployment is planned.

A public application link will be added after successful deployment.

## âš ï¸ Limitations

- External dataset validation is pending.
- Model probabilities have not been recalibrated.
- Risk thresholds are illustrative.
- Historical bias and proxy variables may remain.
- Further data leakage investigation is required.
- SHAP explanations do not establish causation.
- Maximum batch processing capacity requires benchmarking.
- Only synthetic or appropriately anonymized applicant information should be used.

This application is an academic prototype and is not intended for automated loan approval, rejection or other real-world lending decisions.

## ðŸ”® Future Enhancements

- Hyperparameter optimization.
- Cross-validation and external validation.
- Probability recalibration.
- Model drift monitoring.
- Automated testing and CI/CD.
- REST API integration.
- Database integration.
- Docker containerization.
- Advanced fairness mitigation techniques.

## ðŸ‘©â€ðŸ’» Developer

**Ritwika Mukherjee**

Computer Science and Business Systems

Aspiring Software Development Engineer

GitHub: [Ritm05](https://github.com/Ritm05)

## ðŸ“„ License

Refer to the LICENSE file for repository licensing information. Third-party datasets may be subject to separate licensing conditions.

---

If you find this project useful, consider giving the repository a â­.

## Dataset Licensing and Privacy

The verified dataset source is the [Loan Default Dataset on Kaggle](https://www.kaggle.com/datasets/yasserh/loan-default-dataset), listed under the [CC0 1.0 Universal Public Domain Dedication](https://creativecommons.org/publicdomain/zero/1.0/).

The training dataset was verified against the downloaded Kaggle dataset using an exact comparison of parsed values, columns and row order.

The deployment repository excludes the original borrower-level dataset and legacy borrower and loan files.

The application uses:

- Pre-trained machine learning pipelines
- Synthetic reference profiles for SHAP explanations
- Synthetic applicant examples for demonstration
- Precomputed model evaluation reports

The original dataset is required for retraining and reproducing the evaluation reports, but not for running the deployed application.

CreditPathAI is an educational machine learning prototype and is not intended for automated lending decisions.

### Evaluation Privacy Precautions

- Original borrower-level datasets are excluded from this repository.
- SHAP explanations use 50 synthetic reference applicant profiles.
- Fairness statistics are suppressed for groups containing fewer than 100 applicants or fewer than 20 actual positive or negative cases.
- These precautions reduce disclosure risks but do not constitute a formal privacy guarantee.
- CreditPathAI is an educational prototype, not a production lending system.

The published ROC and precision-recall curves contain up to 100 representative points per model. Full-resolution evaluation curves are retained locally. Reported ROC-AUC and Average Precision metrics are calculated from the original evaluation results.

## Live Application

CreditPathAI is deployed on Streamlit Community Cloud.

[Launch CreditPathAI](https://creditpathai.streamlit.app)

The application supports interactive credit risk assessment,
explainable AI, what-if simulations, batch predictions,
model comparison and fairness analysis.

This application is intended for educational and demonstration
purposes only. Use synthetic applicant information.
