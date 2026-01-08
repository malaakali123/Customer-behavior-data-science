"""
Sample Data Generator
Creates synthetic customer segmentation dataset for testing
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os


def generate_customer_data(n_customers=1000, output_path=None):
    """
    Generate synthetic customer dataset
    
    Args:
        n_customers (int): Number of customers to generate
        output_path (str): Path to save CSV file
        
    Returns:
        pd.DataFrame: Generated customer data
    """
    print(f"\nGenerating {n_customers} synthetic customer records...")
    
    np.random.seed(42)
    
    # Generate CustomerID
    customer_ids = [f'CUST{str(i).zfill(6)}' for i in range(1, n_customers + 1)]
    
    # Generate Age (18-70, normal distribution around 40)
    ages = np.random.normal(40, 12, n_customers).astype(int)
    ages = np.clip(ages, 18, 70)
    
    # Generate Gender
    genders = np.random.choice(['Male', 'Female'], n_customers, p=[0.48, 0.52])
    
    # Generate Annual Income (20k-150k, log-normal distribution)
    incomes = np.random.lognormal(10.8, 0.5, n_customers)
    incomes = np.clip(incomes, 20000, 150000).astype(int)
    
    # Generate Spending Score (1-100, influenced by income)
    # Higher income tends to have higher spending, but with variation
    income_normalized = (incomes - incomes.min()) / (incomes.max() - incomes.min())
    spending_base = income_normalized * 60 + 20  # Base spending 20-80
    spending_noise = np.random.normal(0, 15, n_customers)
    spending_scores = np.clip(spending_base + spending_noise, 1, 100).astype(int)
    
    # Generate Purchase History (0-50 purchases)
    # Correlated with spending score
    purchase_base = (spending_scores / 100) * 40
    purchase_noise = np.random.poisson(5, n_customers)
    purchase_history = np.clip(purchase_base + purchase_noise, 0, 50).astype(int)
    
    # Generate Visit Frequency (1-30 visits per month)
    # Correlated with purchase history
    visit_base = (purchase_history / 50) * 20 + 5
    visit_noise = np.random.normal(0, 3, n_customers)
    visit_frequency = np.clip(visit_base + visit_noise, 1, 30).astype(int)
    
    # Generate Last Purchase Date (within last 180 days)
    # More recent for high-frequency customers
    days_ago = np.random.exponential(30, n_customers)
    days_ago = np.clip(days_ago, 0, 180).astype(int)
    last_purchase_dates = [(datetime.now() - timedelta(days=int(d))).strftime('%Y-%m-%d') 
                          for d in days_ago]
    
    # Create DataFrame
    df = pd.DataFrame({
        'CustomerID': customer_ids,
        'Age': ages,
        'Gender': genders,
        'Annual_Income': incomes,
        'Spending_Score': spending_scores,
        'Purchase_History': purchase_history,
        'Visit_Frequency': visit_frequency,
        'Last_Purchase_Date': last_purchase_dates
    })
    
    print(f"Generated dataset with {len(df)} rows and {len(df.columns)} columns")
    print(f"\nDataset Summary:")
    print(f"  Age range: {df['Age'].min()} - {df['Age'].max()}")
    print(f"  Income range: ${df['Annual_Income'].min():,} - ${df['Annual_Income'].max():,}")
    print(f"  Spending Score range: {df['Spending_Score'].min()} - {df['Spending_Score'].max()}")
    print(f"  Gender distribution: {df['Gender'].value_counts().to_dict()}")
    
    # Save to CSV
    if output_path is None:
        output_path = 'customer_segmentation.csv'
    
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to: {output_path}")
    
    return df


if __name__ == "__main__":
    # Generate sample data
    output_file = os.path.join('..', 'data', 'customer_segmentation.csv')
    generate_customer_data(1000, output_file)
