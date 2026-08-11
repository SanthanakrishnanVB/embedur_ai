import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score, f1_score

# Mock Email Dataset 
raw_emails = [
    # Ham (Non-Spam)
    ("Hey, are we still on for lunch today at 12:30?", "ham"),
    ("Please find attached the project status report for Q3.", "ham"),
    ("Can you review the code changes before the merge?", "ham"),
    ("Great catching up yesterday! Let me know when you're free next week.", "ham"),
    ("The team meeting has been rescheduled to tomorrow morning.", "ham"),
    ("Don't forget to submit your timesheets by Friday afternoon.", "ham"),
    ("Thanks for the update, I will look into this right away.", "ham"),
    ("Are you coming to the tech talk in conference room B?", "ham"),
    
    # Spam
    ("CONGRATULATIONS! You have won a free $1000 Walmart gift card! Click here!", "spam"),
    ("URGENT: Your account access has been restricted. Verify your details now.", "spam"),
    ("Get rich quick working from home! Only a few spots left, sign up today!", "spam"),
    ("Lose weight fast with this one weird trick! Guaranteed results.", "spam"),
    ("Dear Winner, you have been selected for a luxury cruise holiday!", "spam"),
    ("Cheap pharma online. Buy generic medication without a prescription now.", "spam"),
    ("Double your income in 30 days! Click this link to claim your bonus.", "spam"),
    ("Act now! Special promotional offer ends in 2 hours. Buy 1 get 1 free.", "spam")
]

# Expand dataset slightly to ensure split works reliably
mock_data = raw_emails * 5  # 80 total sample rows
df = pd.DataFrame(mock_data, columns=['EmailText', 'Label'])

# Encode labels: ham = 0, spam = 1
df['Label'] = df['Label'].map({'ham': 0, 'spam': 1})


# Train/Test Split 
X_train, X_test, y_train, y_test = train_test_split(
    df['EmailText'], df['Label'], test_size=0.25, random_state=42, stratify=df['Label']
)


#  Feature Extraction (TF-IDF Vectorization) 
# stop_words='english' filters out non-informative filler words like 'the', 'is', 'at'
tfidf = TfidfVectorizer(stop_words='english', lowercase=True)

# Fit on training data and transform both sets
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)


#  Train the Naive Bayes Classifier 
# MultinomialNB is specifically optimized for discrete count-based or frequency data like text tokens
nb_classifier = MultinomialNB()
nb_classifier.fit(X_train_tfidf, y_train)


# Predict and Evaluate 
y_pred = nb_classifier.predict(X_test_tfidf)

# Calculate individual metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)


#  Output the Deliverables 
print("--- CLASSIFIER TRAINING STATUS ---")
print(f"Vocabulary size extracted: {len(tfidf.vocabulary_)} unique words.")
print("Model trained successfully.\n")

print("--- EVALUATION REPORT ---")
print(f"Overall Accuracy: {accuracy * 100:.2f}%")
print(f"Precision       : {precision * 100:.2f}%")
print(f"Recall          : {recall * 100:.2f}%")
print(f"F1-Score        : {f1 * 100:.2f}%\n")

print("Detailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))