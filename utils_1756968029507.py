"""
Utility functions for the crime analysis application
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Any, Tuple
import h3
import logging

def validate_coordinates(latitude: float, longitude: float) -> bool:
    """
    Validate if coordinates are within Chicago bounds
    
    Args:
        latitude: Latitude coordinate
        longitude: Longitude coordinate
        
    Returns:
        bool: True if coordinates are valid Chicago coordinates
    """
    # Chicago approximate bounds
    CHICAGO_BOUNDS = {
        'lat_min': 41.6,
        'lat_max': 42.1,
        'lng_min': -88.0,
        'lng_max': -87.5
    }
    
    return (CHICAGO_BOUNDS['lat_min'] <= latitude <= CHICAGO_BOUNDS['lat_max'] and
            CHICAGO_BOUNDS['lng_min'] <= longitude <= CHICAGO_BOUNDS['lng_max'])

def validate_time_features(hour: int, day_of_week: int, month: int) -> bool:
    """
    Validate time-based features
    
    Args:
        hour: Hour of day (0-23)
        day_of_week: Day of week (0-6)
        month: Month (1-12)
        
    Returns:
        bool: True if all features are valid
    """
    return (0 <= hour <= 23 and
            0 <= day_of_week <= 6 and
            1 <= month <= 12)

def generate_h3_grid(resolution: int = 8) -> List[str]:
    """
    Generate H3 hexagonal grid for Chicago area
    
    Args:
        resolution: H3 resolution level
        
    Returns:
        List of H3 indices covering Chicago
    """
    try:
        # Chicago center
        chicago_center = (41.8781, -87.6298)
        
        # Generate hexagons within radius
        center_cell = h3.latlng_to_cell(chicago_center[0], chicago_center[1], resolution)
        chicago_hexagons = h3.grid_disk(center_cell, 20)
        
        return list(chicago_hexagons)
    except Exception as e:
        logging.error(f"Error generating H3 grid: {e}")
        return []

def calculate_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate haversine distance between two points
    
    Args:
        lat1, lon1: First point coordinates
        lat2, lon2: Second point coordinates
        
    Returns:
        Distance in kilometers
    """
    from math import radians, cos, sin, asin, sqrt
    
    # Convert to radians
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    
    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    
    # Radius of earth in kilometers
    r = 6371
    
    return c * r

def normalize_features(features: np.ndarray, feature_ranges: Dict[str, Tuple[float, float]]) -> np.ndarray:
    """
    Normalize features to [0, 1] range
    
    Args:
        features: Feature array
        feature_ranges: Dictionary of (min, max) values for each feature
        
    Returns:
        Normalized feature array
    """
    normalized = features.copy()
    
    for i, (feature_name, (min_val, max_val)) in enumerate(feature_ranges.items()):
        if i < len(features):
            normalized[i] = (features[i] - min_val) / (max_val - min_val)
    
    return normalized

def get_time_features(timestamp: datetime) -> Dict[str, int]:
    """
    Extract time-based features from timestamp
    
    Args:
        timestamp: Datetime object
        
    Returns:
        Dictionary of time features
    """
    return {
        'hour': timestamp.hour,
        'day_of_week': timestamp.weekday(),
        'month': timestamp.month,
        'day_of_month': timestamp.day,
        'week_of_year': timestamp.isocalendar()[1],
        'is_weekend': 1 if timestamp.weekday() >= 5 else 0
    }

def create_spatial_grid(bounds: Dict[str, float], grid_size: int = 20) -> np.ndarray:
    """
    Create spatial grid for ConvLSTM model
    
    Args:
        bounds: Dictionary with lat/lng bounds
        grid_size: Size of the grid (grid_size x grid_size)
        
    Returns:
        Grid coordinate arrays
    """
    lat_range = np.linspace(bounds['lat_min'], bounds['lat_max'], grid_size)
    lng_range = np.linspace(bounds['lng_min'], bounds['lng_max'], grid_size)
    
    lat_grid, lng_grid = np.meshgrid(lat_range, lng_range)
    
    return lat_grid, lng_grid

def aggregate_crimes_to_grid(crimes: List[Dict[str, Any]], grid_size: int = 20) -> np.ndarray:
    """
    Aggregate crime data to spatial grid
    
    Args:
        crimes: List of crime records with lat/lng
        grid_size: Size of the output grid
        
    Returns:
        Grid with crime counts
    """
    # Chicago bounds
    bounds = {
        'lat_min': 41.6,
        'lat_max': 42.1,
        'lng_min': -88.0,
        'lng_max': -87.5
    }
    
    grid = np.zeros((grid_size, grid_size))
    
    for crime in crimes:
        lat = crime.get('latitude')
        lng = crime.get('longitude')
        
        if lat and lng and validate_coordinates(lat, lng):
            # Convert to grid coordinates
            lat_idx = int((lat - bounds['lat_min']) / (bounds['lat_max'] - bounds['lat_min']) * (grid_size - 1))
            lng_idx = int((lng - bounds['lng_min']) / (bounds['lng_max'] - bounds['lng_min']) * (grid_size - 1))
            
            # Ensure indices are within bounds
            lat_idx = max(0, min(grid_size - 1, lat_idx))
            lng_idx = max(0, min(grid_size - 1, lng_idx))
            
            grid[lat_idx, lng_idx] += 1
    
    return grid

def calculate_risk_level(intensity: float, percentiles: Tuple[float, float, float]) -> str:
    """
    Calculate risk level based on intensity and percentiles
    
    Args:
        intensity: Predicted crime intensity
        percentiles: (25th, 50th, 75th) percentile values
        
    Returns:
        Risk level: 'LOW', 'MEDIUM', or 'HIGH'
    """
    p25, p50, p75 = percentiles
    
    if intensity > p75:
        return 'HIGH'
    elif intensity > p25:
        return 'MEDIUM'
    else:
        return 'LOW'

def format_prediction_results(predictions: Any, model_type: str) -> Dict[str, Any]:
    """
    Format model predictions for API response
    
    Args:
        predictions: Raw model predictions
        model_type: Type of model ('nbeats', 'xgboost', 'convlstm', 'autoencoder')
        
    Returns:
        Formatted results dictionary
    """
    timestamp = datetime.now().isoformat()
    
    base_result = {
        'model_type': model_type,
        'timestamp': timestamp,
        'status': 'success'
    }
    
    if model_type == 'nbeats':
        base_result.update({
            'forecast_horizon': len(predictions) if hasattr(predictions, '__len__') else 7,
            'predictions': predictions.tolist() if hasattr(predictions, 'tolist') else predictions
        })
    elif model_type == 'xgboost':
        base_result.update({
            'prediction': predictions,
            'prediction_type': 'classification'
        })
    elif model_type == 'convlstm':
        base_result.update({
            'spatial_predictions': predictions.tolist() if hasattr(predictions, 'tolist') else predictions,
            'prediction_type': 'spatial_temporal'
        })
    elif model_type == 'autoencoder':
        base_result.update({
            'reconstruction_error': predictions.tolist() if hasattr(predictions, 'tolist') else predictions,
            'prediction_type': 'anomaly_detection'
        })
    
    return base_result

def log_prediction_request(model_type: str, input_data: Dict[str, Any]) -> None:
    """
    Log prediction request for monitoring
    
    Args:
        model_type: Type of model used
        input_data: Input data for the prediction
    """
    logging.info(f"Prediction request - Model: {model_type}, Input: {input_data}")

def handle_model_error(model_type: str, error: Exception) -> Dict[str, Any]:
    """
    Handle and format model errors
    
    Args:
        model_type: Type of model that failed
        error: Exception that occurred
        
    Returns:
        Error response dictionary
    """
    error_message = f"Error in {model_type} model: {str(error)}"
    logging.error(error_message)
    
    return {
        'model_type': model_type,
        'status': 'error',
        'error': error_message,
        'timestamp': datetime.now().isoformat()
    }
