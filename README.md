# Credit Card Fraud Detection Pipeline
### Supervised Machine Learning | Classification | Imbalanced Data Analysis

## Project Overview

Credit card fraud detection is a critical application of machine learning in the financial services industry. With the increasing volume of digital transactions, identifying fraudulent activities accurately while minimizing false alarms is essential for protecting financial ecosystems.

This project develops a supervised machine learning pipeline to identify potentially fraudulent credit card transactions using classification algorithms. It addresses the challenge of highly imbalanced datasets through Synthetic Minority Over-sampling Technique (SMOTE) and evaluates model performance using Precision, Recall, and ROC-AUC.

The objective is to build, optimize, and evaluate classification models capable of distinguishing fraudulent transactions from legitimate ones.

## Objectives

- Analyze and understand an imbalanced credit card transaction dataset.
- Perform data preprocessing and feature scaling.
- Address class imbalance using SMOTE.
- Implement Logistic Regression and Random Forest classifiers.
- Optimize model hyperparameters using cross-validation.
- Evaluate model performance using Precision, Recall, F1-score, and ROC-AUC.
- Save trained models for future predictions.

## Dataset

**Dataset:** Credit Card Fraud Detection Dataset

**Source:** [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The dataset contains anonymized credit card transactions made by European cardholders.

**Key features:**

| Feature | Description |
|---|---|
| Time | Seconds elapsed between each transaction and the first transaction |
| V1–V28 | Anonymized numerical features obtained through PCA |
| Amount | Transaction amount |
| Class | Target variable indicating fraud or legitimate transactions |

**Target Variable:**
- `0` – Legitimate transaction
- `1` – Fraudulent transaction

The dataset is highly imbalanced, with legitimate transactions significantly outnumbering fraudulent transactions.

## Technology Stack

- **Programming Language:** Python
- **Development Environment:** Jupyter Notebook
- **Data Manipulation:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Imbalanced Data Handling:** Imbalanced-learn (SMOTE)
- **Model Persistence:** Joblib
- **Version Control:** Git and GitHub

## Methodology

### 1. Data Exploration and Analysis
- Loaded and examined the transaction dataset.
- Inspected dataset dimensions, columns, and data types.
- Identified missing values and duplicate records.
- Analyzed the distribution of legitimate and fraudulent transactions.
- Visualized class imbalance and transaction amounts.

### 2. Data Preprocessing
- Separated independent features and the target variable.
- Split the dataset into training and testing sets using stratified sampling.
- Applied StandardScaler to numerical features.
- Preserved the original distribution in the test dataset.

### 3. Handling Class Imbalance – SMOTE

Implemented Synthetic Minority Over-sampling Technique (SMOTE) to generate synthetic samples of the minority fraud class.

SMOTE was applied exclusively to the training dataset to prevent test-data contamination.

### 4. Model Development

Implemented two supervised classification algorithms:

**Logistic Regression**
- Established a baseline classification model.
- Applied hyperparameter tuning to optimize regularization.

**Random Forest Classifier**
- Implemented an ensemble learning approach using multiple decision trees.
- Tuned parameters such as the number of estimators and maximum tree depth.

### 5. Hyperparameter Optimization

Used RandomizedSearchCV with cross-validation to identify suitable model hyperparameters efficiently.

The tuning process used a smaller sample of the SMOTE-resampled training data to reduce computational overhead.

### 6. Model Evaluation

Evaluated the models using the following metrics:

| Metric | Purpose |
|---|---|
| Precision | Measures how many predicted fraud cases are actually fraudulent |
| Recall | Measures how many actual fraud cases are successfully detected |
| F1-score | Balances Precision and Recall |
| ROC-AUC | Measures the model's ability to distinguish between the two classes |

Precision, Recall, and ROC-AUC are prioritized over Accuracy because of the highly imbalanced nature of the dataset.

Confusion matrices and model comparison visualizations were also generated.

### 7. Model Persistence

Saved the trained models and preprocessing scaler using Joblib for reuse and future inference.

### 8. Fraud Prediction

Generated predictions and fraud probabilities on the original test dataset and exported the results into a CSV file.

## Project Structure

```text
DecodeLabs_Project2/
│
├── dataset/
│   └── creditcard.csv
│
├── notebooks/
│   └── fraud_detection.ipynb
│
├── outputs/
│   ├── class_distribution.png
│   ├── transaction_amount.png
│   ├── smote_class_distribution.png
│   ├── confusion_matrices.png
│   ├── tuned_confusion_matrices.png
│   ├── model_comparison.png
│   ├── model_evaluation.csv
│   ├── final_model_comparison.csv
│   └── fraud_predictions.csv
│
├── models/
│   ├── logistic_regression_model.pkl
│   ├── random_forest_model.pkl
│   ├── standard_scaler.pkl
│   └── model_information.pkl
│
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone <your-github-repository-url>
cd DecodeLabs_Project2
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Download the Dataset

Download `creditcard.csv` from Kaggle and place it inside the `dataset/` directory.

### 5. Run the Notebook

```bash
jupyter notebook
```

Open `notebooks/fraud_detection.ipynb` and execute the cells sequentially.

## Key Learnings

- Practical implementation of supervised classification algorithms.
- Understanding and handling highly imbalanced datasets.
- Applying SMOTE for minority-class oversampling.
- Feature scaling and data preprocessing.
- Model optimization using cross-validation.
- Evaluating classification performance using Precision, Recall, F1-score, and ROC-AUC.
- Saving and reusing machine learning models.
- Developing an end-to-end fraud detection workflow.

## Future Enhancements

- Implement an imbalanced-learn Pipeline to integrate preprocessing, SMOTE, and model training within cross-validation.
- Explore advanced anomaly detection techniques.
- Experiment with XGBoost and other ensemble classifiers.
- Perform decision-threshold optimization based on financial risk and false-positive costs.
- Deploy the final model through a FastAPI application.
- Integrate real-time transaction monitoring and fraud alerts.

## Conclusion

This project demonstrates the application of supervised machine learning to a real-world financial fraud detection problem.

By combining data preprocessing, SMOTE-based class balancing, Logistic Regression, Random Forest, and hyperparameter optimization, the project establishes a structured classification workflow for detecting fraudulent transactions.

The emphasis on Precision, Recall, and ROC-AUC highlights the importance of selecting meaningful evaluation metrics when working with highly imbalanced datasets.

---

**Project:** Decode Labs – Project 2  
**Domain:** Data Science | Machine Learning | Financial Fraud Detection  
**Focus:** Supervised Learning and Classification  
**Author:** Ananya Harish Kanchan
