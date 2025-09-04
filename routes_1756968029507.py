"""
Flask routes for the crime analysis web application
"""

from flask import render_template, request, jsonify
from app import app
from ml_models import model_manager
from models import CrimeData, PredictionResult
import logging
from datetime import datetime, timedelta
import numpy as np

@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html')

@app.route('/forecast')
def forecast():
    """Crime forecasting page"""
    return render_template('forecast.html')

@app.route('/classify')
def classify():
    """Crime classification page"""
    return render_template('classify.html')

@app.route('/hotspots')
def hotspots():
    """Crime hotspots page"""
    return render_template('hotspots.html')

@app.route('/anomalies')
def anomalies():
    """Anomaly detection page"""
    return render_template('anomalies.html')

# API Routes
@app.route('/api/stats')
def api_stats():
    """Get dashboard statistics"""
    try:
        # Generate mock statistics for demonstration
        # In a real application, these would come from a database
        np.random.seed(42)
        
        stats = {
            'total_crimes_last_30_days': np.random.randint(3000, 5000),
            'average_daily_crimes': np.random.randint(100, 200),
            'crimes_by_hour': {str(i): np.random.randint(50, 300) for i in range(24)},
            'crimes_by_day_of_week': {str(i): np.random.randint(400, 800) for i in range(7)},
            'most_common_crime_types': {
                'THEFT': np.random.randint(800, 1200),
                'BATTERY': np.random.randint(600, 1000),
                'CRIMINAL DAMAGE': np.random.randint(400, 800),
                'ASSAULT': np.random.randint(300, 600),
                'BURGLARY': np.random.randint(200, 400)
            }
        }
        
        return jsonify(stats)
    except Exception as e:
        logging.error(f"Error getting stats: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/forecast')
def api_forecast():
    """Generate crime forecast using N-BEATS model"""
    try:
        n_days = request.args.get('n_days', 7, type=int)
        if n_days < 1 or n_days > 30:
            return jsonify({'error': 'n_days must be between 1 and 30'}), 400
        
        # Use ML model manager to generate forecast
        result = model_manager.forecast_crimes(n_days=n_days)
        
        return jsonify(result)
    except Exception as e:
        logging.error(f"Error generating forecast: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/classify', methods=['POST'])
def api_classify():
    """Classify crime type using XGBoost model"""
    try:
        data = request.get_json()
        
        # Validate input data
        required_fields = ['latitude', 'longitude', 'hour', 'day_of_week', 'month']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Create crime data object
        crime_data = CrimeData(
            latitude=float(data['latitude']),
            longitude=float(data['longitude']),
            hour=int(data['hour']),
            day_of_week=int(data['day_of_week']),
            month=int(data['month']),
            district=data.get('district', 1),
            ward=data.get('ward', 1),
            beat=data.get('beat', 1),
            community_area=data.get('community_area', 1)
        )
        
        # Use ML model manager to classify
        result = model_manager.classify_crime(crime_data.to_dict())
        
        return jsonify(result)
    except Exception as e:
        logging.error(f"Error in classification: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/hotspots')
def api_hotspots():
    """Detect crime hotspots using ConvLSTM model"""
    try:
        time_range = request.args.get('time_range', 7, type=int)
        risk_level = request.args.get('risk_level', 'ALL')
        
        # Use ML model manager to detect hotspots
        result = model_manager.detect_hotspots(time_range=time_range)
        
        # Filter by risk level if specified
        if risk_level != 'ALL':
            result['hotspots'] = [h for h in result['hotspots'] if h['risk_level'] == risk_level]
            result['total_hotspots'] = len(result['hotspots'])
            if risk_level == 'HIGH':
                result['high_risk_areas'] = len(result['hotspots'])
        
        return jsonify(result)
    except Exception as e:
        logging.error(f"Error detecting hotspots: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/anomalies')
def api_anomalies():
    """Detect anomalies using Autoencoder model"""
    try:
        days_back = request.args.get('days_back', 7, type=int)
        if days_back < 1 or days_back > 30:
            return jsonify({'error': 'days_back must be between 1 and 30'}), 400
        
        # Use ML model manager to detect anomalies
        result = model_manager.detect_anomalies([], days_back=days_back)
        
        return jsonify(result)
    except Exception as e:
        logging.error(f"Error detecting anomalies: {e}")
        return jsonify({'error': str(e)}), 500

@app.errorhandler(404)
def not_found_error(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    logging.error(f"Internal server error: {error}")
    return render_template('500.html'), 500
