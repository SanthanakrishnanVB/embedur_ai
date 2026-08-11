from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load the classic Iris dataset
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

# 2. Split 70 - 30
# random_state=1 ensures reproducibility 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

# train Decision Tree Classifier
clf = DecisionTreeClassifier(random_state=1)
clf.fit(X_train, y_train)

# Predict test data
y_pred = clf.predict(X_test)

# Output Evaluation Metrics
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print(f"Model Accuracy: {accuracy:.4f}\n")
print("Confusion Matrix:")
print(conf_matrix)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=target_names))