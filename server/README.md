# Flight Delay API Server

Flask-based REST API for predicting flight delays using a trained machine learning model.

## Features

- **GET /api/airports** - Returns list of all airports sorted alphabetically
- **GET /api/airports/{id}** - Get specific airport by ID
- **POST /api/predict** - Predict flight delay probability
- **GET /api/health** - Health check endpoint
- **GET /api/docs** - Interactive Swagger UI documentation

## Installation

1. Navigate to the server directory:
```bash
cd server
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Running the Server

```bash
python app.py
```

The server will start on `http://localhost:5000`

## API Documentation

Once the server is running, visit:
- Swagger UI: http://localhost:5000/api/docs
- API endpoints: http://localhost:5000/api/

## Example Usage

### Get all airports:
```bash
curl http://localhost:5000/api/airports
```

### Get specific airport:
```bash
curl http://localhost:5000/api/airports/10140
```

### Predict flight delay:
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "DayOfWeek": 3,
    "OriginAirportID": 10397,
    "DestAirportID": 11298,
    "DepHour": 14,
    "Distance": 500.5
  }'
```

Response:
```json
{
  "delayed": false,
  "probability": 0.23,
  "confidence": "high"
}
```

## API Endpoints Details

### Airports Endpoint
- **URL**: `/api/airports`
- **Method**: GET
- **Response**: JSON array of airports sorted by name

### Prediction Endpoint
- **URL**: `/api/predict`
- **Method**: POST
- **Body Parameters**:
  - `DayOfWeek` (integer, 1-7): Day of the week
  - `OriginAirportID` (integer): Origin airport ID
  - `DestAirportID` (integer): Destination airport ID
  - `DepHour` (integer, 0-23): Departure hour
  - `Distance` (float): Flight distance in miles
- **Response**: Prediction result with probability and confidence level
