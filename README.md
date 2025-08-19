# Loan Default Prediction API

A REST API for predicting loan default risk using machine learning. The system analyzes borrower characteristics and loan details to estimate the probability of default and classify risk levels.

## Setup Instructions

1. **Environment Setup**
   ```bash
   # Clone the repository after forking a copy of this repo
   git clone <repository-url>
   cd repo_name

   # Create a virtual environment (optional but recommended)
   python -m venv venv
   # On Windows
   .\venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the API**
   ```bash
   uvicorn api.main:app --reload
   ```

The API will be running at `http://127.0.0.1:8000`.

You can access the interactive API documentation at `http://127.0.0.1:8000/docs`.

## API Usage

### 1. Predict Risk Score

This endpoint accepts borrower details and returns a risk score (probability of default) and risk level.

- **URL**: `http://127.0.0.1:8000/predict`
- **Method**: `POST`
- **Body**: `raw` (JSON)

  ```json
  {
    "Age": 35,
    "Income": 60000,
    "LoanAmount": 15000,
    "CreditScore": 680,
    "MonthsEmployed": 48,
    "NumCreditLines": 3,
    "InterestRate": 8.5,
    "LoanTerm": 36,
    "DTIRatio": 0.28,
    "Education": 2,
    "EmploymentType": 1,
    "MaritalStatus": 1,
    "HasMortgage": 0,
    "HasDependents": 1,
    "LoanPurpose": 2,
    "HasCoSigner": 0
  }
  ```

- **Response**:
  ```json
  {
    "risk_score": 0.3923375904560089,
    "risk_level": "Medium"
  }
  ```

### 2. Get Model Performance

This endpoint returns model performance metrics and feature importance.

- **URL**: `http://127.0.0.1:8000/performance`
- **Method**: `GET`
- **Response**: A JSON object containing model performance metrics and feature importance.

## Dataset Insights

The loan default prediction model is built on a dataset with the following characteristics:

- **Size**: Contains information on thousands of loan applicants
- **Features**: 16 features including financial data (income, loan amount, credit score), personal information (age, education), and loan details (interest rate, term)
- **Target**: Binary classification (0: No Default, 1: Default)
- **Class Imbalance**: The dataset shows significant imbalance with more non-default cases than defaults
- **Categorical Features**: Several categorical features are encoded using scikit-learn's LabelEncoder
- **Data Quality**: Analysis shows no outliers in numerical features, with all features showing well-distributed values within expected ranges

### Label Encoding Reference

The following categorical features are encoded using scikit-learn's LabelEncoder:

1. **HasCoSigner**
   - Yes → 1
   - No → 0

2. **LoanPurpose**
   - Auto → 0
   - Business → 1
   - Education → 2
   - Home → 3
   - Other → 4

3. **HasDependents**
   - Yes → 1
   - No → 0

4. **HasMortgage**
   - Yes → 1
   - No → 0

5. **MaritalStatus**
   - Divorced → 0
   - Married → 1
   - Single → 2

6. **EmploymentType**
   - Full-time → 0
   - Part-time → 1
   - Self-employed → 2
   - Unemployed → 3

7. **Education**
   - Bachelor's → 0
   - High School → 1
   - Master's → 2
   - PhD → 3

### Feature Scaling: Why StandardScaler Was Used

StandardScaler was applied to numerical features despite no outliers for three key reasons:

1. **Vastly Different Scales**: Features range from small values (`Age`: 18-69) to large values (`Income`: 15K-150K, `LoanAmount`: 5K-250K)

2. **Algorithm Optimization**: 
   - Distance-based models (KNN) perform better with normalized features
   - Gradient-based methods (LogisticRegression, XGBoost) converge faster
   - More reliable feature importance comparisons

3. **Numerical Stability**: Prevents computation issues with differently scaled features

StandardScaler transforms each feature to a mean of 0 and standard deviation of 1, preserving distribution shape while enabling fair comparisons.

### Why Label Encoding Instead of One-Hot Encoding

Label encoding was chosen over one-hot encoding for categorical variables for these reasons:

1. **Efficiency for Binary Features**: For binary variables, label encoding (0/1) is equivalent but more memory-efficient

2. **Tree-Based Model Compatibility**: XGBoost and Random Forest handle label-encoded features well without artificial ordering issues

3. **Dimensionality Control**: One-hot encoding would expand 7 categorical columns to 16 binary columns:
   - `LoanPurpose` (5 categories), `MaritalStatus` (3), `EmploymentType` (4), `Education` (4)
   - Avoids curse of dimensionality and improves training speed

For production environments with linear models, one-hot encoding would be recommended for non-binary features.

### Key Patterns and Trends

- **Credit Score**: Strong negative correlation with default risk
- **DTI Ratio**: Higher debt-to-income ratios correlate with increased default probability
- **Interest Rate**: Higher rates are associated with higher risk borrowers
- **Income**: Higher income generally indicates lower default risk
- **Loan Purpose**: Certain purposes (e.g., education, home improvement) show different default patterns

## Model Performance

The system evaluates multiple ML models including:
- XGBoost
- Random Forest
- Logistic Regression
- K-Nearest Neighbors
- Gaussian Naive Bayes
- Decision Tree

Performance metrics include:
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

The best performing model is selected based on cross-validation results and comprehensive evaluation metrics, with XGBoost chosen as the primary model despite Random Forest showing higher raw accuracy.

## Retraining Steps

To retrain the model with new data:

1. **Prepare Your Data**
   - Ensure it follows the same structure as the original dataset
   - Place it in the `data/` directory

2. **Run the Training Notebook**
   ```bash
   jupyter notebook notebooks/loan_default_prediction.ipynb
   ```

3. **Execute All Cells**
   - The notebook contains data preprocessing, model training, and evaluation
   - New model files will be saved to the `model/` directory

> **Note:** The Random Forest Classifier model file (`randomforestclassifier_model.joblib`) exceeds GitHub's file size limit of 100MB and has been excluded from the repository. You will need to retrain this model locally.

> **Important:** When using the saved models, always use the XGBoost model (`xgbclassifier_model.joblib` or `loan_default_model.joblib`) as it's the primary production model. Other models are included for comparison purposes but may suffer from overfitting or reduced generalization ability.

4. **Restart the API**
   ```bash
   uvicorn api.main:app --reload
   ```

The API will automatically use the newly trained models.

## Model Selection: Why XGBoost?

Although several models demonstrated higher cross-validation accuracy than XGBoost (73.66%), including Random Forest (98.97%) and Decision Tree (93.69%), XGBoost was deliberately selected as the primary model for this loan default prediction system. Here's a comparative analysis explaining this decision:

### Comparison with Higher-Accuracy Models

| Model | CV Accuracy | Why XGBoost Was Preferred |
|-------|-------------|---------------------------|
| Random Forest | 98.97% | Extremely high accuracy suggests severe overfitting; likely memorizing training data patterns rather than learning generalizable rules |
| Decision Tree | 93.69% | Prone to overfitting; less robust to noise; unstable predictions with minor data changes |
| KNN | 83.87% | Performance degrades with higher-dimensional data; computationally expensive for large datasets; sensitive to irrelevant features |

### Key Advantages of XGBoost

1. **Better Generalization**: Avoids overfitting through balanced complexity, preventing the model from simply memorizing training data

2. **Strong Regularization**: Built-in L1/L2 regularization controls model complexity and improves performance on unseen data

3. **Sequential Learning**: Progressively improves by fixing errors from previous iterations, ideal for financial data with complex patterns

4. **Class Imbalance Handling**: Performs well with imbalanced datasets where defaults are the minority class

5. **Efficiency & Consistency**: More computationally efficient at scale and maintains consistent behavior across platforms

This selection prioritizes real-world applicability, generalization capability, and model robustness over raw accuracy metrics a critical consideration in financial risk assessment where the cost of false predictions can be substantial.

## Charts and Visualizations

### Feature Distributions
#### Histograms of numerical features
<img width="1586" height="1190" alt="output2" src="https://github.com/user-attachments/assets/a24d7416-8518-4e87-ab13-81d487f978e3" />

#### Distribution of categorical variables
<img width="721" height="470" alt="output1" src="https://github.com/user-attachments/assets/17bcc956-aa1d-4b7d-8168-cf40209f0441" />


### Correlation Analysis
#### Heatmap of feature correlations
<img width="1424" height="1327" alt="output3" src="https://github.com/user-attachments/assets/14e26e7d-0e57-4e4c-884d-cb9a222457d2" />

#### Feature importance plots
<img width="1189" height="790" alt="output7" src="https://github.com/user-attachments/assets/04bbd3a0-3f4e-447a-8f1c-8c34d5935af0" />


### Model Performance
#### ROC curves
<img width="789" height="590" alt="output6" src="https://github.com/user-attachments/assets/3fa565c1-080f-46a6-b561-d55cc774607b" />

#### Confusion matrices
<img width="759" height="590" alt="output5" src="https://github.com/user-attachments/assets/52f097e4-9376-4fb1-b454-5215280b068b" />

#### Model comparison charts
<img width="1189" height="590" alt="output4" src="https://github.com/user-attachments/assets/69edf0ce-28d9-41f5-86c6-83271871bf16" />


### Risk Segmentation
#### Distribution of risk scores and Risk category breakdown
<img width="1117" height="390" alt="output8" src="https://github.com/user-attachments/assets/28c32ef1-1b66-4e82-990d-7d2af21af75c" />

These visualizations help in understanding the dataset patterns and model performance characteristics.
