import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# --- Configuration & Styling ---
sns.set_theme(style="whitegrid")
OUTPUT_DIR = "analysis_results"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def run_analysis():
    print("🚀 Starting Data Analysis Project...")

    # --- 1. Data Loading ---
    try:
        sales = pd.read_csv('sales_data.csv')
        churn = pd.read_csv('customer_analysis.csv')
        print("✅ Datasets loaded successfully.")
    except FileNotFoundError as e:
        print(f"❌ Error: {e}. Please ensure CSV files are in the script directory.")
        return

    # --- 2. Data Cleaning ---
    # Convert dates and handle missing values
    sales['Date'] = pd.to_datetime(sales['Date'])
    sales.dropna(inplace=True)
    churn.dropna(inplace=True)

    # --- 3. Sales Analysis ---
    print("📊 Generating Sales Insights...")
    
    # Revenue by Product
    plt.figure(figsize=(10, 6))
    top_p = sales.groupby('Product')['Total_Sales'].sum().sort_values(ascending=False)
    sns.barplot(x=top_p.index, y=top_p.values, palette='magma')
    plt.title('Product Performance by Total Revenue')
    plt.ylabel('Revenue ($)')
    plt.savefig(f"{OUTPUT_DIR}/product_revenue.png")
    plt.close()

    # Regional Sales Distribution
    plt.figure(figsize=(8, 8))
    region_data = sales.groupby('Region')['Total_Sales'].sum()
    plt.pie(region_data, labels=region_data.index, autopct='%1.1f%%', colors=sns.color_palette('pastel'))
    plt.title('Market Share by Region')
    plt.savefig(f"{OUTPUT_DIR}/regional_share.png")
    plt.close()

    # --- 4. Customer Churn Analysis ---
    print("📉 Analyzing Customer Retention...")

    # Churn vs Contract Type
    plt.figure(figsize=(10, 6))
    sns.countplot(data=churn, x='Contract', hue='Churn', palette='viridis')
    plt.title('Customer Churn by Contract Category')
    plt.savefig(f"{OUTPUT_DIR}/churn_by_contract.png")
    plt.close()

    # Billing Impact (Boxplot)
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='Churn', y='MonthlyCharges', data=churn, palette='Set2')
    plt.title('Impact of Monthly Charges on Customer Loss')
    plt.xlabel('Churned (0=No, 1=Yes)')
    plt.savefig(f"{OUTPUT_DIR}/billing_impact.png")
    plt.close()

    # --- 5. Correlation & Summary ---
    # Heatmap
    plt.figure(figsize=(12, 8))
    numeric_churn = churn.select_dtypes(include=[np.number])
    sns.heatmap(numeric_churn.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Factor Correlation Matrix')
    plt.savefig(f"{OUTPUT_DIR}/correlation_matrix.png")
    plt.close()

    # Save summary report
    summary = {
        'Metric': ['Total Revenue', 'Average Monthly Charge', 'Total Customers', 'Overall Churn Rate (%)'],
        'Value': [
            f"${sales['Total_Sales'].sum():,.2f}",
            f"${churn['MonthlyCharges'].mean():.2f}",
            len(churn),
            f"{(churn['Churn'].mean() * 100):.2f}%"
        ]
    }
    pd.DataFrame(summary).to_csv(f"{OUTPUT_DIR}/executive_summary.csv", index=False)

    print(f"✨ Analysis Complete! Files saved in the '{OUTPUT_DIR}' folder.")

if __name__ == "__main__":
    run_analysis()