import numpy as np
import pandas as pd

def generate_churn_dataset(num_samples=5000, random_seed=42):
    np.random.seed(random_seed)
    
    # Generate Customer IDs
    customer_ids = [f"{np.random.randint(1000, 9999)}-{np.random.choice(['A','B','C','D','E'])}{np.random.choice(['X','Y','Z','W'])}" for _ in range(num_samples)]
    
    # Demographics
    gender = np.random.choice(['Female', 'Male'], size=num_samples, p=[0.49, 0.51])
    senior_citizen = np.random.choice([0, 1], size=num_samples, p=[0.84, 0.16])
    partner = np.random.choice(['Yes', 'No'], size=num_samples, p=[0.48, 0.52])
    dependents = np.random.choice(['Yes', 'No'], size=num_samples, p=[0.30, 0.70])
    
    # Account & Contract Details
    contract = np.random.choice(['Month-to-month', 'One year', 'Two year'], size=num_samples, p=[0.55, 0.21, 0.24])
    
    # Tenure depends on contract
    tenure = np.zeros(num_samples, dtype=int)
    for i in range(num_samples):
        if contract[i] == 'Month-to-month':
            tenure[i] = np.random.randint(1, 24)
        elif contract[i] == 'One year':
            tenure[i] = np.random.randint(12, 48)
        else:
            tenure[i] = np.random.randint(24, 72)
            
    paperless_billing = np.random.choice(['Yes', 'No'], size=num_samples, p=[0.59, 0.41])
    payment_method = np.random.choice(
        ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'],
        size=num_samples,
        p=[0.34, 0.23, 0.22, 0.21]
    )
    
    # Services
    phone_service = np.random.choice(['Yes', 'No'], size=num_samples, p=[0.90, 0.10])
    
    multiple_lines = []
    for p in phone_service:
        if p == 'No':
            multiple_lines.append('No phone service')
        else:
            multiple_lines.append(np.random.choice(['Yes', 'No'], p=[0.45, 0.55]))
            
    internet_service = np.random.choice(['DSL', 'Fiber optic', 'No'], size=num_samples, p=[0.34, 0.44, 0.22])
    
    # Helper to generate internet sub-services
    def get_internet_subservice(is_active):
        if is_active == 'No':
            return 'No internet service'
        return np.random.choice(['Yes', 'No'], p=[0.40, 0.60])
        
    online_security = [get_internet_subservice(x) for x in internet_service]
    online_backup = [get_internet_subservice(x) for x in internet_service]
    device_protection = [get_internet_subservice(x) for x in internet_service]
    tech_support = [get_internet_subservice(x) for x in internet_service]
    streaming_tv = [get_internet_subservice(x) for x in internet_service]
    streaming_movies = [get_internet_subservice(x) for x in internet_service]
    
    # Calculate Monthly Charges based on services
    monthly_charges = np.zeros(num_samples)
    for i in range(num_samples):
        charge = 20.0 # Base charge
        if phone_service[i] == 'Yes':
            charge += 10.0
            if multiple_lines[i] == 'Yes':
                charge += 15.0
        if internet_service[i] == 'DSL':
            charge += 30.0
        elif internet_service[i] == 'Fiber optic':
            charge += 55.0
            
        if internet_service[i] != 'No':
            if online_security[i] == 'Yes': charge += 8.0
            if online_backup[i] == 'Yes': charge += 8.0
            if device_protection[i] == 'Yes': charge += 8.0
            if tech_support[i] == 'Yes': charge += 10.0
            if streaming_tv[i] == 'Yes': charge += 12.0
            if streaming_movies[i] == 'Yes': charge += 12.0
            
        # Add some noise
        charge += np.random.normal(0, 2.5)
        monthly_charges[i] = max(15.0, round(charge, 2))
        
    # Calculate Total Charges (with some small missing value simulation)
    total_charges = []
    for i in range(num_samples):
        # 0.2% chance of missing value to simulate dirty data
        if np.random.rand() < 0.002:
            total_charges.append(" ")
        else:
            total_charges.append(str(round(monthly_charges[i] * tenure[i] + np.random.normal(0, 10), 2)))
            
    # Calculate Churn Probability based on features
    # Higher churn: Month-to-month contract, low tenure, Fiber optic, No tech support, high charges, Senior citizen
    churn_prob = np.zeros(num_samples)
    for i in range(num_samples):
        prob = 0.15 # baseline
        
        # Contract effect
        if contract[i] == 'Month-to-month':
            prob += 0.35
        elif contract[i] == 'One year':
            prob += 0.05
        else:
            prob -= 0.10
            
        # Tenure effect
        if tenure[i] < 6:
            prob += 0.25
        elif tenure[i] < 12:
            prob += 0.15
        elif tenure[i] > 36:
            prob -= 0.15
            
        # Internet service & Tech support
        if internet_service[i] == 'Fiber optic':
            prob += 0.15
        if internet_service[i] != 'No' and tech_support[i] == 'No':
            prob += 0.10
            
        # Senior Citizen
        if senior_citizen[i] == 1:
            prob += 0.08
            
        # Payment method
        if payment_method[i] == 'Electronic check':
            prob += 0.12
            
        # Normalize probability to [0.01, 0.99]
        prob = min(max(prob, 0.01), 0.99)
        churn_prob[i] = prob
        
    churn = np.where(np.random.rand(num_samples) < churn_prob, 'Yes', 'No')
    
    df = pd.DataFrame({
        'customerID': customer_ids,
        'gender': gender,
        'SeniorCitizen': senior_citizen,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges,
        'Churn': churn
    })
    
    return df

if __name__ == '__main__':
    df = generate_churn_dataset()
    df.to_csv('customer_churn_data.csv', index=False)
    print(f"Generated dataset with {df.shape[0]} rows and {df.shape[1]} columns.")
    print("Saved to 'customer_churn_data.csv'.")
