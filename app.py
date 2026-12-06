import numpy as np
import joblib
from flask import Flask, request, jsonify

# Initialize Flask application
app = Flask(__name__)

# Load the saved model and scaler artifacts using absolute paths
try:
    model = joblib.load('/content/logistic_regression_model.pkl')
    scaler = joblib.load('/content/scaler.pkl')
    print("Model and scaler loaded successfully!")
except Exception as e:
    print(f"Error loading artifacts: {str(e)}")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data from POST request
        data = request.get_json(force=True)
        
        # Expected input format is a list or array of features:
        # ['Occurrence_1990_1999', 'Total_deaths_1990_1999', 'Persons_affected_1990_1999',
        #  'Occurrence_2000_2009', 'Total_deaths_2000_2009', 'Persons_affected_2000_2009']
        features = np.array(data['features']).reshape(1, -1)
        
        # Standardize the features using the loaded training scaler
        features_scaled = scaler.transform(features)
        
        # Perform prediction and extract probabilities
        prediction = int(model.predict(features_scaled)[0])
        probability = float(model.predict_proba(features_scaled)[0][1])
        
        # Return structured prediction payload
        return jsonify({
            'status': 'success',
            'prediction': prediction,
            'risk_level': 'High Risk' if prediction == 1 else 'Low Risk',
            'high_risk_probability': round(probability, 4)
        })
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
