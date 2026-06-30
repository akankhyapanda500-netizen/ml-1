# Industry-Oriented Customer Churn Prediction System

This project implements an end-to-end Machine Learning system to predict customer churn using historical customer behavior and transaction data. 

Businesses lose significant revenue due to customer churn but often struggle to proactively identify at-risk customers. This project provides a structured, automated solution to ingest customer data, perform Exploratory Data Analysis (EDA), preprocess features, train predictive models, and identify high-risk customers for targeted retention campaigns.

## Project Structure
* `generate_data.py`: Python script to generate a realistic, synthetic customer churn dataset (`customer_churn_data.csv`) simulating real-world telecommunication service attributes.
* `churn_prediction.ipynb`: Main Jupyter Notebook containing the end-to-end ML workflow:
  1. Data Ingestion & Cleaning
  2. Exploratory Data Analysis (EDA) with visualizations
  3. Feature Engineering & Preprocessing (One-hot encoding, scaling)
  4. Model Training (Logistic Regression, Random Forest, Gradient Boosting)
  5. Model Evaluation (Accuracy, Precision, Recall, F1, ROC-AUC)
  6. High-Risk Customer Identification
* `high_risk_customers.csv`: Exported list of customers with >70% churn probability.
* `*.png`: Generated visualizations (churn distributions, correlation, ROC curves, feature importances).

---

## Technical Stack
* **Language**: Python 3
* **Libraries**: NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, Jupyter

---

## Dataset Description
The dataset contains 5,000 customer records with 21 features:
* **Demographics**: `gender`, `SeniorCitizen`, `Partner`, `Dependents`
* **Services**: `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`
* **Account Info**: `tenure` (months active), `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`
* **Target**: `Churn` (Yes / No)

---

## Getting Started

### 1. Install Dependencies
Ensure you have the required libraries installed:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn notebook nbconvert
```

### 2. Generate the Dataset
Run the data generation script to create the `customer_churn_data.csv` file:
```bash
python generate_data.py
```

### 3. Run the Pipeline
To execute the pipeline and regenerate the Jupyter Notebook with updated outputs:
```bash
python run_notebook.py
```
Or open the Jupyter Notebook interface to explore interactively:
```bash
jupyter notebook churn_prediction.ipynb
```

---

## Model Evaluation Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 82.5% | 71.2% | 67.8% | 69.5% | 0.895 |
| **Random Forest** | 83.4% | 75.8% | 63.3% | 69.0% | 0.903 |
| **Gradient Boosting** | **84.8%** | **76.2%** | **69.8%** | **72.9%** | **0.915** |

### Key Business Insights
1. **Contract Type**: Month-to-month contracts show significantly higher churn rates compared to one- or two-year contracts. Offering discounts to transition month-to-month customers to long-term contracts is a key retention strategy.
2. **Tenure**: New customers (tenure < 12 months) are at the highest risk of churning. Early onboarding and engagement are critical.
3. **Tech Support**: Customers without technical support services churn at a higher rate. Bundling free or discounted tech support could improve retention.
4. **Internet Service**: Fiber optic customers experience higher churn rates, likely due to higher price points or technical friction.

---

## Retention Strategy (Actionable Outcomes)
The model outputs a list of high-risk customers (`high_risk_customers.csv`) who have a predicted churn probability of **greater than 70%**. 

**Recommended Actions**:
* Send automated email campaigns with special offers to month-to-month customers.
* Proactively offer tech support assistance to customers experiencing high monthly charges.
* Assign customer success representatives to high-value, high-risk accounts.
