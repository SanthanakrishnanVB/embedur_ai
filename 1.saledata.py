import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# mock csv generation
np.random.seed(42)
n_rows = 150
categories = ['Electronics', 'Clothing', 'Home & Kitchen', 'Books', 'Beauty']
customer_ids = [f"CUST-{i:03d}" for i in range(1, 21)]  # 20 unique customers

#  year's worth of random dates
start_date = datetime(2025, 1, 1)
dates = [start_date + timedelta(days=int(np.random.randint(0, 365))) for _ in range(n_rows)]

data = {
    'TransactionID': range(1001, 1001 + n_rows),
    'CustomerID': np.random.choice(customer_ids, n_rows),
    'Date': dates,
    'ProductCategory': np.random.choice(categories, n_rows),
    # Injecting ~5% missing values (NaNs) to simulate messy data
    'Quantity': np.random.choice([1, 2, 3, 4, 5, np.nan], n_rows, p=[0.3, 0.3, 0.2, 0.1, 0.05, 0.05]), 
    'UnitPrice': np.random.choice([10.0, 25.0, 50.0, 150.0, 300.0, np.nan], n_rows, p=[0.3, 0.3, 0.2, 0.1, 0.05, 0.05])
}

df_raw = pd.DataFrame(data)
df_raw.to_csv('sales_data.csv', index=False)
print("Step 1: Mock 'sales_data.csv' generated with messy data.")

# dataset loading
df = pd.read_csv('sales_data.csv')

# Clean Missing Values & Prep 
# date column to Datetime
#print(df['Date'])
df['Date'] = pd.to_datetime(df['Date'])
#print(df['Date'])
# Handle missing values:
# missing Quantities with the median quantity
df['Quantity'] = df['Quantity'].fillna(df['Quantity'].median())

# missing UnitPrices with the median price of that specific Product Category
category_medians = df.groupby('ProductCategory')['UnitPrice'].transform('median')
df['UnitPrice'] = df['UnitPrice'].fillna(category_medians)

# Calculate Revenue (Quantity * UnitPrice)
df['Revenue'] = df['Quantity'] * df['UnitPrice']
print("Step 2: Cleaned missing values and calculated 'Revenue'.\n")

# Compute Summary Statistics 
# Total Revenue by Product Category
revenue_by_cat = df.groupby('ProductCategory')['Revenue'].sum().reset_index()
revenue_by_cat = revenue_by_cat.sort_values(by='Revenue', ascending=False)

# Identify the Top 10 Customers
top_10_customers = df.groupby('CustomerID')['Revenue'].sum().reset_index()
top_10_customers = top_10_customers.sort_values(by='Revenue', ascending=False).head(10)

# Process Monthly Sales for Visualization
df['YearMonth'] = df['Date'].dt.to_period('M')
monthly_sales = df.groupby('YearMonth')['Revenue'].sum().reset_index()
monthly_sales['YearMonth'] = monthly_sales['YearMonth'].dt.to_timestamp() # Convert back to timestamp for easier plotting

# Print 
print("PRODUCT CATEGORY REVENUE")
# index false for hiding index number
print(revenue_by_cat.to_string(index=False))
print("\n TOP 10 CUSTOMERS BY REVENUE")
print(top_10_customers.to_string(index=False))

# Data Visualization 
plt.figure(figsize=(14, 6))

# Monthly Sales Trend Line Plot
plt.subplot(1, 2, 1)
plt.plot(monthly_sales['YearMonth'], monthly_sales['Revenue'], marker='o', color='#2b5c8f', linestyle='-', linewidth=2)
plt.title('Monthly Sales Trend (2025)', fontsize=14, fontweight='bold', pad=12)
plt.xlabel('Month', fontsize=11)
plt.ylabel('Total Revenue ($)', fontsize=11)
plt.grid(True, linestyle='--', alpha=0.5)
plt.xticks(rotation=45)

#  Total Revenue by Product Category Bar Plot
plt.subplot(1, 2, 2)
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
plt.bar(revenue_by_cat['ProductCategory'], revenue_by_cat['Revenue'], color=colors, edgecolor='black', alpha=0.8)
plt.title('Revenue by Product Category', fontsize=14, fontweight='bold', pad=12)
plt.xlabel('Category', fontsize=11)
plt.ylabel('Total Revenue ($)', fontsize=11)
plt.xticks(rotation=15)
plt.grid(axis='y', linestyle='--', alpha=0.5)

# Show and save the plots
plt.tight_layout()
plt.savefig('sales_analysis_plots.png', dpi=300)
plt.show()