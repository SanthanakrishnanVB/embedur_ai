import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# Data Loading 
# Pointing directly to the directory from your screenshot
file_path = r"D:\embedur\AI\archive (1)\customer_churn_dataset-training-master.csv"

print(f"Step 1: Loading dataset from {file_path}...")
df = pd.read_csv(file_path)

# 2. Data Cleaning 
print("Step 2: Cleaning data...")
# Drop completely empty rows or rows with missing target variables
df = df.dropna()

# Drop 'CustomerID' as it has no predictive power
if 'CustomerID' in df.columns:
    df = df.drop('CustomerID', axis=1)

# Format column names for consistency
df.columns = [col.strip().replace(' ', '_') for col in df.columns]

# Exploratory Data Analysis (EDA) & Visualization 
print("Step 3: Generating EDA Visualizations...")
os.makedirs("output_visuals", exist_ok=True)

# Churn by Contract Length
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x='Contract_Length', hue='Churn', palette='Set2')
plt.title('Churn Count by Contract Length')
plt.tight_layout()
plt.savefig('output_visuals/churn_by_contract.png')
plt.close()

#  Correlation Heatmap (Numerical only)
plt.figure(figsize=(10, 8))
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
sns.heatmap(df[numeric_cols].corr(), annot=True, fmt=".2f", cmap='coolwarm', cbar=False)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('output_visuals/correlation_heatmap.png')
plt.close()

# Data Preprocessing 
print("Step 4: Preprocessing and Encoding...")
# Separate Features (X) and Target (y)
X = df.drop('Churn', axis=1)
y = df['Churn']

# One-Hot Encoding for categorical variables (Gender, Subscription_Type, Contract_Length)
X_encoded = pd.get_dummies(X, drop_first=True)

# Train-Test Split 80 - 20
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model Training 
print("Step 5: Training Random Forest Classifier...")
rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf_model.fit(X_train_scaled, y_train)

# Evaluation & Error Analysis 
print("Step 6: Evaluating Model...")
y_pred = rf_model.predict(X_test_scaled)
y_prob = rf_model.predict_proba(X_test_scaled)[:, 1]

print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(y_test, y_pred, target_names=['Retained (0)', 'Churned (1)']))

print("--- CONFUSION MATRIX ---")
cm = confusion_matrix(y_test, y_pred)
print(f"True Retained : {cm[0][0]} | False Churn Alarms: {cm[0][1]}")
print(f"Missed Churns : {cm[1][0]} | True Churn Caught : {cm[1][1]}")
print(f"ROC-AUC Score : {roc_auc_score(y_test, y_prob):.4f}\n")

#  Feature Importance 
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]
features = X_encoded.columns

plt.figure(figsize=(10, 6))
plt.title("Key Drivers of Customer Churn", fontsize=14, fontweight='bold')
plt.bar(range(X_encoded.shape[1]), importances[indices], align="center", color='#2b5c8f')
plt.xticks(range(X_encoded.shape[1]), [features[i] for i in indices], rotation=45, ha='right')
plt.xlim([-1, X_encoded.shape[1]])
plt.tight_layout()
plt.savefig('output_visuals/feature_importance.png')
plt.close()

print("Pipeline execution complete. Visuals saved to the 'output_visuals' folder.")