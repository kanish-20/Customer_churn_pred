import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv", on_bad_lines='skip')

# Select only 4 features + target
df = df[['tenure', 'MonthlyCharges', 'Contract', 'InternetService', 'Churn']]

# Encode categorical features
for col in ['Contract', 'InternetService']:
    df[col] = LabelEncoder().fit_transform(df[col])

# Encode target
df['Churn'] = LabelEncoder().fit_transform(df['Churn'])  # No=0, Yes=1

# Features and target
X = df.drop('Churn', axis=1)
y = df['Churn']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Gradient Boosting
model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save model
joblib.dump(model, "gradient_boosting_churn_simple.pkl")
print("Model saved successfully!")
