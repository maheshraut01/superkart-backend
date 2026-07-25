from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import os

app = Flask(__name__)
CORS(app)  # Required for cross-origin requests from the frontend

model        = joblib.load('superkart_model.pkl')
preprocessor = joblib.load('superkart_preprocessor.pkl')

FEATURE_COLUMNS = [
    'Product_Weight', 'Product_Sugar_Content', 'Product_Allocated_Area',
    'Product_Type', 'Product_MRP', 'Store_Id', 'Store_Age', 'MRP_per_kg',
    'Store_Size', 'Store_Location_City_Type', 'Store_Type'
]

def prepare_input(data):
    """Accept raw user inputs (original fields) and derive engineered features."""
    # Accept either Store_Age directly or Store_Establishment_Year
    if 'Store_Establishment_Year' in data and 'Store_Age' not in data:
        data['Store_Age'] = 2024 - int(data['Store_Establishment_Year'])
    # Derive MRP_per_kg if not provided
    if 'MRP_per_kg' not in data:
        data['MRP_per_kg'] = float(data['Product_MRP']) / float(data['Product_Weight'])
    # Fix typo
    if data.get('Product_Sugar_Content') == 'reg':
        data['Product_Sugar_Content'] = 'Regular'
    return data

@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'message' : 'SuperKart Sales Forecasting API',
        'status'  : 'running',
        'endpoints': {
            'single_prediction': 'POST /predict  — body: JSON object',
            'batch_prediction' : 'POST /predict  — body: JSON array'
        },
        'required_fields': [
            'Product_Weight', 'Product_Sugar_Content', 'Product_Allocated_Area',
            'Product_Type', 'Product_MRP', 'Store_Id', 'Store_Establishment_Year',
            'Store_Size', 'Store_Location_City_Type', 'Store_Type'
        ]
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        payload = request.get_json(force=True)

        # Support both single dict and list of dicts (batch)
        if isinstance(payload, dict):
            records = [payload]
            single  = True
        elif isinstance(payload, list):
            records = payload
            single  = False
        else:
            return jsonify({'error': 'Payload must be a JSON object or array'}), 400

        prepared = [prepare_input(r) for r in records]
        input_df = pd.DataFrame(prepared)[FEATURE_COLUMNS]
        processed   = preprocessor.transform(input_df)
        predictions = model.predict(processed)

        results = [round(float(p), 2) for p in predictions]

        if single:
            return jsonify({'predicted_sales_total': results[0], 'currency': 'INR'})
        else:
            return jsonify({'predictions': results, 'count': len(results), 'currency': 'INR'})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
