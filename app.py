from flask import Flask, request, render_template
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# Load trained model
model = joblib.load("gradient_boosting_churn_simple.pkl")

columns = ['tenure', 'MonthlyCharges', 'Contract', 'InternetService']
cat_cols = ['Contract', 'InternetService']

@app.route('/')
def home():
    return render_template('index.html', columns=columns)

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        input_data = []
        for col in columns:
            val = request.form[col]
            if col in cat_cols:
                val = str(val)
            else:
                val = float(val)
            input_data.append(val)
        
        # Convert to DataFrame
        input_df = pd.DataFrame([input_data], columns=columns)
        
        # Encode categorical columns
        for col in cat_cols:
            input_df[col] = LabelEncoder().fit_transform(input_df[col])
        
        # Predict
        prediction = model.predict(input_df)[0]
        
        # Friendly message
        if prediction == 1:
            prediction_text = "The customer is likely to churn"
        else:
            prediction_text = "The customer is likely to stay"
        
        return render_template('index.html', columns=columns, prediction_text=prediction_text)

if __name__ == "__main__":
    app.run(debug=True)
