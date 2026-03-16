# Credit Card Fraud Detection using Machine Learning

# Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load Dataset
data = pd.read_csv("creditcard.csv")

# Separate Features and Target
X = data.drop("Class", axis=1)
y = data["Class"]

# Split Dataset into Train and Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Machine Learning Model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Make Predictions
predictions = model.predict(X_test)

# Model Evaluation
print("Accuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Test with one sample transaction
sample = X_test.iloc[0:1]
result = model.predict(sample)

print("\nSample Transaction Result:")

if result[0] == 1:
    print("Fraudulent Transaction")
else:
    print("Legitimate Transaction")
