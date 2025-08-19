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
    "risk_score": 0.25,
    "risk_level": "Low"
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

The best performing model is selected based on cross-validation results and comprehensive evaluation metrics.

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

> **Note:** The Random Forest Classifier model file (`randomforestclassifier_model.joblib`) exceeds GitHub's file size limit of 100MB and has been excluded from the repository. You will need to retrain this model locally or download it from an alternative source.

4. **Restart the API**
   ```bash
   uvicorn api.main:app --reload
   ```

The API will automatically use the newly trained models.

## Charts and Visualizations

### Feature Distributions
#### Histograms of numerical features
<img width="1586" height="1190" alt="output2" src="https://github.com/user-attachments/assets/be0c971b-775c-43c5-8ad3-c66f96af2acb" />

#### Distribution of categorical variables
<img width="721" height="470" alt="output1" src="https://github.com/user-attachments/assets/22905e15-2911-49f6-8f0f-4481bb6993d2" />


### Correlation Analysis
#### Heatmap of feature correlations
<img width="1424" height="1327" alt="output3" src="https://github.com/user-attachments/assets/da19cfc7-9ed9-450a-9ec5-dd7c2eaf2ca2" />

#### Feature importance plots
<img width="1189" height="790" alt="output7" src="https://github.com/user-attachments/assets/18027d1e-44da-42ab-b2b9-3657249952e7" />


### Model Performance
#### ROC curves
<img width="789" height="590" alt="output6" src="https://github.com/user-attachments/assets/6e87e2ff-6260-49fb-a5c0-2083a860c79d" />

#### Confusion matrices
<img width="759" height="590" alt="output5" src="https://github.com/user-attachments/assets/2c7da027-0e1a-4b8f-a9bb-1548dab1daf2" />

#### Model comparison charts
<img width="1189" height="590" alt="output4" src="https://github.com/user-attachments/assets/31200e42-526a-4a24-a134-5bc680019182" />


### Risk Segmentation
#### Distribution of risk scores and Risk category breakdown
<img width="1117" height="390" alt="output8" src="https://github.com/user-attachments/assets/5107eebc-7b22-44e7-95ab-1dbae7cc1ea6" />

These visualizations help in understanding the dataset patterns and model performance characteristics.
