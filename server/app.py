from flask import Flask, jsonify, request
from flask_restx import Api, Resource, fields
from flask_cors import CORS
import pandas as pd
import numpy as np
import os
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

# Configure Swagger UI
api = Api(
    app,
    version='1.0',
    title='Flight Delay Prediction API',
    description='API for predicting flight delays and retrieving airport information',
    doc='/api/docs'
)

# Define namespaces
ns_airports = api.namespace('api/airports', description='Airport operations')
ns_predict = api.namespace('api/predict', description='Flight delay prediction')

# Load the trained Random Forest model
model = None
model_path = os.path.join(os.path.dirname(__file__), '..', 'flight_delay_model_rf.pkl')

try:
    import joblib
    
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print(f"✓ Random Forest model loaded successfully from {model_path}")
    else:
        print(f"⚠ Warning: Model not found at {model_path}")
        print(f"  Run 'python3 save_rf_model.py' to create the model")
        model = None
    
except Exception as e:
    print(f"⚠ Warning: Could not load model")
    print(f"  Error: {str(e)}")
    print(f"  The API will still run, but predictions will not be available.")
    model = None

# Load airports data
airports_path = os.path.join(os.path.dirname(__file__), '..', 'airports.csv')
airports_df = pd.read_csv(airports_path)

# Define API models for Swagger documentation
airport_model = api.model('Airport', {
    'AirportID': fields.Integer(required=True, description='Airport ID'),
    'AirportName': fields.String(required=True, description='Airport Name'),
    'City': fields.String(required=True, description='City'),
    'State': fields.String(required=True, description='State')
})

prediction_input = api.model('PredictionInput', {
    'Month': fields.Integer(required=True, description='Month (1-12)', min=1, max=12),
    'DayofMonth': fields.Integer(required=True, description='Day of month (1-31)', min=1, max=31),
    'DayOfWeek': fields.Integer(required=True, description='Day of week (1-7)', min=1, max=7),
    'OriginAirportID': fields.Integer(required=True, description='Origin airport ID'),
    'DestAirportID': fields.Integer(required=True, description='Destination airport ID'),
    'CRSDepTime': fields.Integer(required=True, description='Scheduled departure time (HHMM format, e.g., 1430 for 2:30 PM)', min=0, max=2359)
})

prediction_output = api.model('PredictionOutput', {
    'delayed': fields.Boolean(description='Is flight predicted to be delayed?'),
    'probability': fields.Float(description='Probability of delay (0-1)'),
    'confidence': fields.String(description='Confidence level')
})


@ns_airports.route('')
class AirportList(Resource):
    @api.doc('list_airports')
    @api.marshal_list_with(airport_model)
    def get(self):
        '''Get all airports sorted alphabetically by name'''
        # Sort airports by name alphabetically
        sorted_airports = airports_df.sort_values('AirportName')
        
        # Convert to list of dictionaries
        airports_list = sorted_airports.to_dict('records')
        
        return airports_list


@ns_airports.route('/<int:airport_id>')
@api.param('airport_id', 'The airport identifier')
class Airport(Resource):
    @api.doc('get_airport')
    @api.marshal_with(airport_model)
    def get(self, airport_id):
        '''Get a specific airport by ID'''
        airport = airports_df[airports_df['AirportID'] == airport_id]
        
        if airport.empty:
            api.abort(404, f"Airport {airport_id} not found")
        
        return airport.to_dict('records')[0]


@ns_predict.route('')
class FlightDelayPredictor(Resource):
    @api.doc('predict_delay')
    @api.expect(prediction_input)
    @api.marshal_with(prediction_output)
    def post(self):
        '''Predict if a flight will be delayed'''
        if model is None:
            api.abort(503, "Prediction model is not available. Please check server logs.")
        
        try:
            # Get input data from request
            data = request.json
            
            # Prepare features in the correct order for Random Forest
            # Random Forest doesn't need scaling
            features = np.array([[
                data['Month'],
                data['DayofMonth'],
                data['DayOfWeek'],
                data['OriginAirportID'],
                data['DestAirportID'],
                data['CRSDepTime']
            ]])
            
            # Make prediction with Random Forest
            # predict_proba returns [probability_no_delay, probability_delay]
            prediction_proba = model.predict_proba(features)[0]
            prediction_prob = prediction_proba[1]  # Probability of delay (class 1)
            
            # Convert probability to boolean (threshold = 0.5)
            is_delayed = bool(prediction_prob > 0.5)
            
            # Determine confidence level
            if prediction_prob > 0.7 or prediction_prob < 0.3:
                confidence = 'high'
            elif prediction_prob > 0.6 or prediction_prob < 0.4:
                confidence = 'medium'
            else:
                confidence = 'low'
            
            return {
                'delayed': is_delayed,
                'probability': float(prediction_prob),
                'confidence': confidence
            }
            
        except KeyError as e:
            api.abort(400, f"Missing required field: {str(e)}")
        except Exception as e:
            api.abort(500, f"Prediction error: {str(e)}")


@app.route('/api/health')
def health_check():
    '''Health check endpoint'''
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'airports_count': len(airports_df)
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
