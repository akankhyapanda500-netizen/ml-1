import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve

def main():
    # Set styling
    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.figsize"] = (10, 6)
    plt.rcParams["font.size"] = 12

    # Load the dataset
    print("Loading dataset...")
    df = pd.read_csv('customer_churn_data.csv')
    print(f"Dataset loaded. Shape: {df.shape}")

    # Data Cleaning
    print("Cleaning data...")
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    missing_mask = df['TotalCharges'].isnull()
    df.loc[missing_mask, 'TotalCharges'] = df.loc[missing_mask, 'MonthlyCharges'] * df.loc[missing_mask, 'tenure']

    # 1. Churn Distribution Plot
    print("Generating Churn Distribution Plot...")
    plt.figure(figsize=(6, 5))
    ax = sns.countplot(x='Churn', data=df, palette='Set2')
    plt.title('Overall Churn Distribution')
    for p in ax.patches:
        ax.annotate(f'{p.get_height()} ({p.get_height()/len(df)*100:.1f}%)',
                    (p.get_x() + p.get_width() / 2., p.get_height() - 200),
                    ha='center', va='center', xytext=(0, 5), textcoords='offset points', color='white', weight='bold')
    plt.tight_layout()
    plt.savefig('churn_distribution.png', dpi=300)
    plt.close()

    # 2. Churn by Contract Type Plot
    print("Generating Churn by Contract Plot...")
    plt.figure(figsize=(8, 5))
    sns.countplot(x='Contract', hue='Churn', data=df, palette='Set2')
    plt.title('Churn by Contract Type')
    plt.tight_layout()
    plt.savefig('churn_by_contract.png', dpi=300)
    plt.close()

    # 3. Numerical Features Plot
    print("Generating Numerical Features Plot...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.boxplot(x='Churn', y='tenure', data=df, ax=axes[0], palette='Set2')
    axes[0].set_title('Tenure vs Churn')
    sns.boxplot(x='Churn', y='MonthlyCharges', data=df, ax=axes[1], palette='Set2')
    axes[1].set_title('Monthly Charges vs Churn')
    plt.tight_layout()
    plt.savefig('numerical_features_vs_churn.png', dpi=300)
    plt.close()

    # 4. Churn by Internet Service Plot
    print("Generating Churn by Internet Service Plot...")
    plt.figure(figsize=(8, 5))
    sns.countplot(x='InternetService', hue='Churn', data=df, palette='Set2')
    plt.title('Churn by Internet Service Type')
    plt.tight_layout()
    plt.savefig('churn_by_internet.png', dpi=300)
    plt.close()

    # Feature Engineering & Preprocessing
    print("Preprocessing features...")
    model_df = df.drop(columns=['customerID'])
    model_df['Churn'] = model_df['Churn'].map({'Yes': 1, 'No': 0})
    categorical_cols = model_df.select_dtypes(include=['object']).columns.tolist()
    continuous_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

    model_df = pd.get_dummies(model_df, columns=categorical_cols, drop_first=True)

    X = model_df.drop(columns=['Churn'])
    y = model_df['Churn']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[continuous_cols] = scaler.fit_transform(X_train[continuous_cols])
    X_test_scaled[continuous_cols] = scaler.transform(X_test[continuous_cols])

    # Model Training
    print("Training models...")
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=150, max_depth=10),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42, n_estimators=100, learning_rate=0.1)
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        
        results[name] = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1 Score': f1_score(y_test, y_pred),
            'ROC AUC': roc_auc_score(y_test, y_prob),
            'y_prob': y_prob
        }

    # Print Results Table
    results_df = pd.DataFrame(results).T.drop(columns=['y_prob'])
    print("\nModel Evaluation Summary:")
    print(results_df.to_string())

    # 5. ROC Curves Plot
    print("\nGenerating ROC Curves Plot...")
    plt.figure(figsize=(8, 6))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
        plt.plot(fpr, tpr, label=f"{name} (AUC = {res['ROC AUC']:.3f})")
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison')
    plt.legend()
    plt.tight_layout()
    plt.savefig('roc_curves.png', dpi=300)
    plt.close()

    # 6. Feature Importance Plot
    print("Generating Feature Importance Plot...")
    gb_model = models['Gradient Boosting']
    importances = gb_model.feature_importances_
    gb_importances = pd.Series(importances, index=X.columns).sort_values(ascending=False)

    plt.figure(figsize=(10, 8))
    sns.barplot(x=gb_importances.values[:12], y=gb_importances.index[:12], palette='viridis')
    plt.title('Top 12 Feature Importances (Gradient Boosting)')
    plt.xlabel('Importance Value')
    plt.tight_layout()
    plt.savefig('feature_importances.png', dpi=300)
    plt.close()

    # Predict High Risk Customers
    print("Identifying high-risk customers...")
    full_X_scaled = df.drop(columns=['customerID', 'Churn'])
    full_X_scaled = pd.get_dummies(full_X_scaled, columns=categorical_cols, drop_first=True)
    full_X_scaled = full_X_scaled.reindex(columns=X.columns, fill_value=0)
    full_X_scaled[continuous_cols] = scaler.transform(full_X_scaled[continuous_cols])

    df['Churn_Probability'] = models['Gradient Boosting'].predict_proba(full_X_scaled)[:, 1]
    high_risk_customers = df[df['Churn_Probability'] > 0.70].sort_values(by='Churn_Probability', ascending=False)
    
    high_risk_customers[['customerID', 'tenure', 'Contract', 'MonthlyCharges', 'Churn_Probability']].to_csv('high_risk_customers.csv', index=False)
    print(f"Found {len(high_risk_customers)} high-risk customers. Saved to 'high_risk_customers.csv'.")
    print("Pipeline execution complete!")

if __name__ == '__main__':
    main()
