import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# Mock Titanic Dataset Generation 
np.random.seed(42)
n_passengers = 250

mock_data = {
    'PassengerId': range(1, n_passengers + 1),
    'Survived': np.random.choice([0, 1], size=n_passengers, p=[0.60, 0.40]),
    'Pclass': np.random.choice([1, 2, 3], size=n_passengers, p=[0.25, 0.25, 0.50]),
    'Sex': np.random.choice(['male', 'female'], size=n_passengers, p=[0.60, 0.40]),
    'Age': np.random.choice([np.nan, 22, 38, 26, 35, 54, 2, 27, 14, 4], size=n_passengers, p=[0.15] + [0.09]*8 + [0.13]),
    'SibSp': np.random.choice([0, 1, 2, 3], size=n_passengers, p=[0.70, 0.20, 0.05, 0.05]),
    'Parch': np.random.choice([0, 1, 2], size=n_passengers, p=[0.80, 0.10, 0.10]),
    'Fare': np.random.uniform(7.25, 150.00, size=n_passengers),
    'Embarked': np.random.choice(['S', 'C', 'Q', np.nan], size=n_passengers, p=[0.70, 0.20, 0.08, 0.02])
}

df = pd.DataFrame(mock_data)
print("Step 1: Generated local mock Titanic dataset.\n")

# EDA
print("--- QUICK EDA SHOWCASE ---")
print(f"Dataset Shape: {df.shape}")
print("\nMissing Values Count:")
print(df.isnull().sum()[df.isnull().sum() > 0])
print("\nSurvival Rate by Gender:")
print(df.groupby('Sex')['Survived'].mean().to_string())
print("-" * 30 + "\n")

#  Data Cleaning 

df['Age'] = df['Age'].fillna(df['Age'].median())

# Impute missing Embarked values with the most frequent port 
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Feature Engineering 

df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

# Create a binary feature
df['IsAlone'] = np.where(df['FamilySize'] == 1, 1, 0)

# Encode categorical variables into numeric format
df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)

# Drop columns that are not needed
X = df.drop(columns=['PassengerId', 'Survived'])
y = df['Survived']

# Split data 80- 20
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Model Training & Evaluation 
# Logistic Regression
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train, y_train)
y_pred_log = log_reg.predict(X_test)

# Random Forest
rand_forest = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rand_forest.fit(X_train, y_train)
y_pred_rf = rand_forest.predict(X_test)

# Compile Evaluation Metrics 
metrics = {
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
    'Logistic Regression': [
        accuracy_score(y_test, y_pred_log),
        precision_score(y_test, y_pred_log),
        recall_score(y_test, y_pred_log),
        f1_score(y_test, y_pred_log)
    ],
    'Random Forest': [
        accuracy_score(y_test, y_pred_rf),
        precision_score(y_test, y_pred_rf),
        recall_score(y_test, y_pred_rf),
        f1_score(y_test, y_pred_rf)
    ]
}

metrics_df = pd.DataFrame(metrics)
print("--- MODEL PERFORMANCE COMPARISON ---")
print(metrics_df.to_string(index=False))