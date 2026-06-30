import json

notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Industry-Oriented Customer Churn Prediction System\n",
    "\n",
    "## 1. Project Overview & Business Case\n",
    "Customer churn occurs when customers stop doing business with a company. For subscription-based businesses, retaining existing customers is far more cost-effective than acquiring new ones. \n",
    "\n",
    "In this project, we build an end-to-end Machine Learning pipeline to predict customer churn. Our goals are:\n",
    "1. **Ingest and clean** customer demographic and service data.\n",
    "2. Perform **Exploratory Data Analysis (EDA)** to understand key drivers of churn.\n",
    "3. Build and evaluate **Machine Learning models** prioritizing **Recall** (minimizing missed churners).\n",
    "4. Identify **high-risk customers** for targeted retention campaigns."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Environment Setup & Data Ingestion"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.preprocessing import StandardScaler, LabelEncoder\n",
    "from sklearn.linear_model import LogisticRegression\n",
    "from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier\n",
    "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix, roc_auc_score, roc_curve\n",
    "\n",
    "# Set styling\n",
    "sns.set_theme(style=\"whitegrid\")\n",
    "plt.rcParams[\"figure.figsize\"] = (10, 6)\n",
    "plt.rcParams[\"font.size\"] = 12\n",
    "\n",
    "# Load the dataset\n",
    "df = pd.read_csv('customer_churn_data.csv')\n",
    "print(f\"Dataset loaded successfully. Shape: {df.shape}\")\n",
    "df.head()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Data Cleaning and Preprocessing"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Check data types and missing values\n",
    "print(df.info())\n",
    "\n",
    "# Check for empty spaces in TotalCharges (simulated dirty data)\n",
    "empty_total_charges = df[df['TotalCharges'].str.strip() == '']\n",
    "print(f\"\\nNumber of rows with empty TotalCharges: {len(empty_total_charges)}\")\n",
    "\n",
    "# Convert TotalCharges to numeric, setting errors='coerce' to turn spaces into NaN\n",
    "df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')\n",
    "\n",
    "# Impute missing TotalCharges with the median (or MonthlyCharges * tenure)\n",
    "missing_mask = df['TotalCharges'].isnull()\n",
    "df.loc[missing_mask, 'TotalCharges'] = df.loc[missing_mask, 'MonthlyCharges'] * df.loc[missing_mask, 'tenure']\n",
    "\n",
    "# Double check missing values\n",
    "print(f\"Missing values after cleaning:\\n{df.isnull().sum()}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Exploratory Data Analysis (EDA)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Churn distribution\n",
    "plt.figure(figsize=(6, 5))\n",
    "ax = sns.countplot(x='Churn', data=df, palette='Set2')\n",
    "plt.title('Overall Churn Distribution')\n",
    "for p in ax.patches:\n",
    "    ax.annotate(f'{p.get_height()} ({p.get_height()/len(df)*100:.1f}%)',\n",
    "                (p.get_x() + p.get_width() / 2., p.get_height() - 200),\n",
    "                ha='center', va='center', xytext=(0, 5), textcoords='offset points', color='white', weight='bold')\n",
    "plt.tight_layout()\n",
    "plt.savefig('churn_distribution.png', dpi=300)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Churn by Contract Type\n",
    "plt.figure(figsize=(8, 5))\n",
    "sns.countplot(x='Contract', hue='Churn', data=df, palette='Set2')\n",
    "plt.title('Churn by Contract Type')\n",
    "plt.tight_layout()\n",
    "plt.savefig('churn_by_contract.png', dpi=300)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Numerical Features Distribution by Churn\n",
    "fig, axes = plt.subplots(1, 2, figsize=(16, 6))\n",
    "sns.boxplot(x='Churn', y='tenure', data=df, ax=axes[0], palette='Set2')\n",
    "axes[0].set_title('Tenure vs Churn')\n",
    "\n",
    "sns.boxplot(x='Churn', y='MonthlyCharges', data=df, ax=axes[1], palette='Set2')\n",
    "axes[1].set_title('Monthly Charges vs Churn')\n",
    "plt.tight_layout()\n",
    "plt.savefig('numerical_features_vs_churn.png', dpi=300)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Churn by Internet Service Type\n",
    "plt.figure(figsize=(8, 5))\n",
    "sns.countplot(x='InternetService', hue='Churn', data=df, palette='Set2')\n",
    "plt.title('Churn by Internet Service Type')\n",
    "plt.tight_layout()\n",
    "plt.savefig('churn_by_internet.png', dpi=300)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Feature Engineering & Encoding"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Drop customerID for modeling\n",
    "model_df = df.drop(columns=['customerID'])\n",
    "\n",
    "# Encode Churn target variable\n",
    "model_df['Churn'] = model_df['Churn'].map({'Yes': 1, 'No': 0})\n",
    "\n",
    "# Identify categorical and numerical columns\n",
    "categorical_cols = model_df.select_dtypes(include=['object']).columns.tolist()\n",
    "numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']\n",
    "\n",
    "print(f\"Categorical columns to encode: {categorical_cols}\")\n",
    "\n",
    "# One-Hot Encoding for categorical variables\n",
    "model_df = pd.get_dummies(model_df, columns=categorical_cols, drop_first=True)\n",
    "model_df.head()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Model Training and Evaluation"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Split Features and Target\n",
    "X = model_df.drop(columns=['Churn'])\n",
    "y = model_df['Churn']\n",
    "\n",
    "# Train-Test Split\n",
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n",
    "\n",
    "# Scale numerical features\n",
    "scaler = StandardScaler()\n",
    "X_train_scaled = X_train.copy()\n",
    "X_test_scaled = X_test.copy()\n",
    "\n",
    "# Scale only the continuous numerical columns\n",
    "continuous_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']\n",
    "X_train_scaled[continuous_cols] = scaler.fit_transform(X_train[continuous_cols])\n",
    "X_test_scaled[continuous_cols] = scaler.transform(X_test[continuous_cols])\n",
    "\n",
    "print(f\"Train set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Initialize Models\n",
    "models = {\n",
    "    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),\n",
    "    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=150, max_depth=10),\n",
    "    'Gradient Boosting': GradientBoostingClassifier(random_state=42, n_estimators=100, learning_rate=0.1)\n",
    "}\n",
    "\n",
    "# Train and Evaluate\n",
    "results = {}\n",
    "for name, model in models.items():\n",
    "    model.fit(X_train_scaled, y_train)\n",
    "    y_pred = model.predict(X_test_scaled)\n",
    "    y_prob = model.predict_proba(X_test_scaled)[:, 1]\n",
    "    \n",
    "    results[name] = {\n",
    "        'Accuracy': accuracy_score(y_test, y_pred),\n",
    "        'Precision': precision_score(y_test, y_pred),\n",
    "        'Recall': recall_score(y_test, y_pred),\n",
    "        'F1 Score': f1_score(y_test, y_pred),\n",
    "        'ROC AUC': roc_auc_score(y_test, y_prob),\n",
    "        'y_pred': y_pred,\n",
    "        'y_prob': y_prob\n",
    "    }\n",
    "\n",
    "# Display Results Table\n",
    "results_df = pd.DataFrame(results).T.drop(columns=['y_pred', 'y_prob'])\n",
    "print(results_df)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Plot ROC Curves\n",
    "plt.figure(figsize=(8, 6))\n",
    "for name, res in results.items():\n",
    "    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])\n",
    "    plt.plot(fpr, tpr, label=f\"{name} (AUC = {res['ROC AUC']:.3f})\")\n",
    "plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')\n",
    "plt.xlabel('False Positive Rate')\n",
    "plt.ylabel('True Positive Rate')\n",
    "plt.title('ROC Curves Comparison')\n",
    "plt.legend()\n",
    "plt.tight_layout()\n",
    "plt.savefig('roc_curves.png', dpi=300)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Feature Importance from Gradient Boosting\n",
    "gb_model = models['Gradient Boosting']\n",
    "importances = gb_model.feature_importances_\n",
    "feature_names = X.columns\n",
    "gb_importances = pd.Series(importances, index=feature_names).sort_values(ascending=False)\n",
    "\n",
    "plt.figure(figsize=(10, 8))\n",
    "sns.barplot(x=gb_importances.values[:12], y=gb_importances.index[:12], palette='viridis')\n",
    "plt.title('Top 12 Feature Importances (Gradient Boosting)')\n",
    "plt.xlabel('Importance Value')\n",
    "plt.tight_layout()\n",
    "plt.savefig('feature_importances.png', dpi=300)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 7. Identifying High-Risk Customers for Retention Campaigns"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Predict churn probabilities on the entire dataset\n",
    "full_X_scaled = df.drop(columns=['customerID', 'Churn'])\n",
    "full_X_scaled = pd.get_dummies(full_X_scaled, columns=categorical_cols, drop_first=True)\n",
    "\n",
    "# Align columns with training set\n",
    "full_X_scaled = full_X_scaled.reindex(columns=X.columns, fill_value=0)\n",
    "full_X_scaled[continuous_cols] = scaler.transform(full_X_scaled[continuous_cols])\n",
    "\n",
    "# Predict probability using Gradient Boosting\n",
    "df['Churn_Probability'] = models['Gradient Boosting'].predict_proba(full_X_scaled)[:, 1]\n",
    "\n",
    "# Select high-risk customers (Churn Probability > 70%)\n",
    "high_risk_customers = df[df['Churn_Probability'] > 0.70].sort_values(by='Churn_Probability', ascending=False)\n",
    "\n",
    "print(f\"Found {len(high_risk_customers)} customers at high risk of churning (>70% probability).\")\n",
    "# Save to CSV\n",
    "high_risk_customers[['customerID', 'tenure', 'Contract', 'MonthlyCharges', 'Churn_Probability']].to_csv('high_risk_customers.csv', index=False)\n",
    "high_risk_customers[['customerID', 'tenure', 'Contract', 'MonthlyCharges', 'Churn_Probability']].head(10)"
   ]
  }
 ],
 "metadata": {
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

with open('churn_prediction.ipynb', 'w') as f:
    json.dump(notebook_content, f, indent=1)
print("Notebook 'churn_prediction.ipynb' created successfully.")
