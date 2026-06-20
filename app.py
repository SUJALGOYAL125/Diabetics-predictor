from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# Load model and scaler
model_path = 'model.pkl'
scaler_path = 'scaler.pkl'

try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    print("Model and scaler loaded successfully.")
except Exception as e:
    print(f"Error loading model/scaler: {e}")
    model, scaler = None, None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return jsonify({'error': 'Server configuration error: Model not loaded.', 'success': False}), 500

    try:
        # Extract features from form submission
        features = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
        
        # Get values and handle potential missing ones or wrong format
        input_data = []
        for feature in features:
            val = request.form.get(feature)
            if not val:
                return jsonify({'error': f'Missing value for {feature}', 'success': False}), 400
            input_data.append(float(val))

        # Convert to DataFrame to maintain feature names internally
        input_df = pd.DataFrame([input_data], columns=features)
        
        # Scale the data
        input_scaled = scaler.transform(input_df)
        
        # Predict probability
        prediction = model.predict(input_scaled)
        probability = model.predict_proba(input_scaled)[0][1] * 100
        
        # Classify
        result = "Positive for Diabetes" if prediction[0] == 1 else "Negative for Diabetes"
        
        return jsonify({
            'success': True,
            'prediction': result,
            'probability': f"{probability:.2f}%",
            'is_diabetic': bool(prediction[0] == 1)
        })

    except Exception as e:
        return jsonify({'error': str(e), 'success': False}), 500

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=7860, debug=False)
