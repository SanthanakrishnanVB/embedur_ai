import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load  MNIST Dataset 

# fetch_openml returns values from 0-255; as_frame=False returns numpy arrays directly
X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False, parser='auto')

# Subsampling 10,000 for speed
X_subset = X[:10000]
y_subset = y[:10000]

# Normalize pixel values to be between 0.0 and 1.0
X_subset = X_subset / 255.0

# Split  80% - 20% 
X_train, X_test, y_train, y_test = train_test_split(
    X_subset, y_subset, test_size=0.2, random_state=42, stratify=y_subset
)

#  Train the Logistic Regression Model
print("Training Logistic Regression model...")
# 'lbfgs' handles multinomial loss cleanly; max_iter=500 ensures convergence
model = LogisticRegression(solver='lbfgs', max_iter=500, random_state=42)
model.fit(X_train, y_train)

# Evaluate Accuracy 
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print("\n--- MODEL PERFORMANCE ---")
print(f"Training Accuracy : {train_acc * 100:.2f}%")
print(f"Test Accuracy     : {test_acc * 100:.2f}%")

# Identify Correct and Incorrect Predictions 
# Get indices of matches and mismatches
correct_indices = np.where(y_test_pred == y_test)[0]
incorrect_indices = np.where(y_test_pred != y_test)[0]

# Visualize Results (5 Correct vs 5 Incorrect) 
fig, axes = plt.subplots(2, 5, figsize=(12, 6))
fig.suptitle('MNIST Classification Results (Logistic Regression)', fontsize=16, fontweight='bold')

# Top 5 Correct Predictions
for i, idx in enumerate(correct_indices[:5]):
    ax = axes[0, i]
    ax.imshow(X_test[idx].reshape(28, 28), cmap='gray')
    ax.set_title(f"True: {y_test[idx]}\nPred: {y_test_pred[idx]}", color='green', fontsize=10)
    ax.axis('off')
if i == 0:
    axes[0, 0].set_ylabel("Correct", fontsize=12, fontweight='bold')

# Bottom 5 Incorrect Predictions
for i, idx in enumerate(incorrect_indices[:5]):
    ax = axes[1, i]
    ax.imshow(X_test[idx].reshape(28, 28), cmap='gray')
    ax.set_title(f"True: {y_test[idx]}\nPred: {y_test_pred[idx]}", color='red', fontsize=10)
    ax.axis('off')
if i == 0:
    axes[1, 0].set_ylabel("Incorrect", fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('mnist_predictions_evaluation.png', dpi=300)
plt.show()