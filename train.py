import pandas as pd

# Load the SMS dataset
data = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Display first 5 messages
print(data.head())

# Display dataset size
print("\nDataset Shape:")
print(data.shape)

# Count spam and normal messages
print("\nMessage Counts:")
print(data["label"].value_counts())
# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Remove duplicate messages
data = data.drop_duplicates()

# Convert labels into numbers
data["label"] = data["label"].map({
    "ham": 0,
    "spam": 1
})

# Display cleaned dataset
print("\nCleaned Dataset:")
print(data.head())

print("\nFinal Dataset Shape:")
print(data.shape)
from sklearn.feature_extraction.text import TfidfVectorizer

# Convert messages into numerical features
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# Split original text data
X_train_text, X_test_text, y_train, y_test = train_test_split(
    data["message"],
    data["label"],
    test_size=0.2,
    random_state=42,
    stratify=data["label"]
)

# Create TF-IDF vectorizer
tfidf = TfidfVectorizer()

# Learn from training messages
X_train = tfidf.fit_transform(X_train_text)

# Convert testing messages
X_test = tfidf.transform(X_test_text)

print("Data preparation completed!")
from sklearn.naive_bayes import MultinomialNB

# Create the model
model = MultinomialNB()

# Train the model
model.fit(X_train, y_train)

print("\nModel Training Completed!")
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(accuracy * 100, "%")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
from sklearn.linear_model import LogisticRegression

# Create Logistic Regression model
lr_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000
)

# Train the model
lr_model.fit(X_train, y_train)

# Predict test data
lr_pred = lr_model.predict(X_test)

# Evaluate the model
print("\nLogistic Regression Results:")

print(classification_report(y_test, lr_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, lr_pred))
import os
import joblib

# Create model folder
os.makedirs("model", exist_ok=True)

# Save trained Logistic Regression model
joblib.dump(lr_model, "model/spam_model.pkl")

# Save TF-IDF vectorizer
joblib.dump(tfidf, "model/tfidf_vectorizer.pkl")

print("\nModel Saved Successfully!")