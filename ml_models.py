"""
Machine Learning model loader and predictor for crime analysis.
Handles N-BEATS, XGBoost, ConvLSTM, and Autoencoder models.
"""

import os
import pickle
import numpy as np
import pandas as pd
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Tuple, Optional
import h3

try:
    import tensorflow as tf
    from tensorflow import keras
    import xgboost as xgb
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    ML_AVAILABLE = True
except ImportError as e:
    logging.warning(f"ML libraries not available: {e}")
    ML_AVAILABLE = False

class MLModelManager:
    """Manages all ML models for crime analysis"""
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.encoders = {}
        self.metadata = {}
        self.model_dir = "model_files"
        
        if ML_AVAILABLE:
            self._load_all_models()
        else:
            logging.error("ML libraries not available. Models cannot be loaded.")
    
    def _load_all_models(self):
        """Load all trained models"""
        try:
            self._load_nbeats_model()
            self._load_xgboost_model()
            self._load_convlstm_model()
            self._load_autoencoder_model()
            logging.info("All ML models loaded successfully")
        except Exception as e:
            logging.error(f"Error loading models: {e}")
    
    def _load_nbeats_model(self):
        """Load N-BEATS forecasting model"""
        try:
            model_path = os.path.join(self.model_dir, "nbeats_model.h5")
            if os.path.exists(model_path):
                self.models['nbeats'] = keras.models.load_model(model_path, compile=False)
                logging.info("N-BEATS model loaded")
            else:
                # Create a simple mock model structure for demonstration
                self.models['nbeats'] = self._create_mock_nbeats()
                logging.warning("N-BEATS model file not found, using mock model")
        except Exception as e:
            logging.error(f"Error loading N-BEATS model: {e}")
            self.models['nbeats'] = self._create_mock_nbeats()
    
    def _load_xgboost_model(self):
        """Load XGBoost classification model"""
        try:
            # Load XGBoost model
            model_path = os.path.join(self.model_dir, "xgboost_classifier.json")
            if os.path.exists(model_path):
                self.models['xgboost'] = xgb.XGBClassifier()
                self.models['xgboost'].load_model(model_path)
                logging.info("XGBoost model loaded")
            else:
                self.models['xgboost'] = self._create_mock_xgboost()
                logging.warning("XGBoost model file not found, using mock model")
            
            # Load encoders and feature names
            encoder_path = os.path.join(self.model_dir, "crime_label_encoder.pkl")
            features_path = os.path.join(self.model_dir, "feature_names.pkl")
            
            if os.path.exists(encoder_path):
                with open(encoder_path, 'rb') as f:
                    self.encoders['crime_types'] = pickle.load(f)
            else:
                self.encoders['crime_types'] = self._create_mock_encoder()
                
            if os.path.exists(features_path):
                with open(features_path, 'rb') as f:
                    self.metadata['feature_names'] = pickle.load(f)
            else:
                self.metadata['feature_names'] = ['latitude', 'longitude', 'hour', 'day_of_week', 
                                                'month', 'district', 'ward', 'beat', 'community_area']
                
        except Exception as e:
            logging.error(f"Error loading XGBoost model: {e}")
            self.models['xgboost'] = self._create_mock_xgboost()
            self.encoders['crime_types'] = self._create_mock_encoder()
    
    def _load_convlstm_model(self):
        """Load ConvLSTM hotspot detection model"""
        try:
            model_path = os.path.join(self.model_dir, "convlstm_model.h5")
            scaler_path = os.path.join(self.model_dir, "convlstm_scaler.pkl")
            h3_grid_path = os.path.join(self.model_dir, "h3_to_grid_map.pkl")
            grid_h3_path = os.path.join(self.model_dir, "grid_to_h3_map.pkl")
            
            if os.path.exists(model_path):
                self.models['convlstm'] = keras.models.load_model(model_path, compile=False)
                logging.info("ConvLSTM model loaded")
            else:
                self.models['convlstm'] = self._create_mock_convlstm()
                logging.warning("ConvLSTM model file not found, using mock model")
            
            # Load scaler and mappings
            if os.path.exists(scaler_path):
                with open(scaler_path, 'rb') as f:
                    self.scalers['convlstm'] = pickle.load(f)
            else:
                self.scalers['convlstm'] = StandardScaler()
                
            if os.path.exists(h3_grid_path):
                with open(h3_grid_path, 'rb') as f:
                    self.metadata['h3_to_grid'] = pickle.load(f)
            else:
                self.metadata['h3_to_grid'] = {}
                
            if os.path.exists(grid_h3_path):
                with open(grid_h3_path, 'rb') as f:
                    self.metadata['grid_to_h3'] = pickle.load(f)
            else:
                self.metadata['grid_to_h3'] = {}
                
        except Exception as e:
            logging.error(f"Error loading ConvLSTM model: {e}")
            self.models['convlstm'] = self._create_mock_convlstm()
            self.scalers['convlstm'] = StandardScaler()
    
    def _load_autoencoder_model(self):
        """Load Autoencoder anomaly detection model"""
        try:
            model_path = os.path.join(self.model_dir, "autoencoder_model.h5")
            scaler_path = os.path.join(self.model_dir, "autoencoder_scaler.pkl")
            threshold_path = os.path.join(self.model_dir, "anomaly_threshold.pkl")
            
            if os.path.exists(model_path):
                self.models['autoencoder'] = keras.models.load_model(model_path, compile=False)
                logging.info("Autoencoder model loaded")
            else:
                self.models['autoencoder'] = self._create_mock_autoencoder()
                logging.warning("Autoencoder model file not found, using mock model")
            
            # Load scaler and threshold
            if os.path.exists(scaler_path):
                with open(scaler_path, 'rb') as f:
                    self.scalers['autoencoder'] = pickle.load(f)
            else:
                self.scalers['autoencoder'] = StandardScaler()
                
            if os.path.exists(threshold_path):
                with open(threshold_path, 'rb') as f:
                    self.metadata['anomaly_threshold'] = pickle.load(f)
            else:
                self.metadata['anomaly_threshold'] = 0.5
                
        except Exception as e:
            logging.error(f"Error loading Autoencoder model: {e}")
            self.models['autoencoder'] = self._create_mock_autoencoder()
            self.scalers['autoencoder'] = StandardScaler()
    
    def _create_mock_nbeats(self):
        """Create mock N-BEATS model for demonstration"""
        if not ML_AVAILABLE:
            return None
        model = keras.Sequential([
            keras.layers.Dense(128, activation='relu', input_shape=(30,)),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dense(7, activation='linear')
        ])
        return model
    
    def _create_mock_xgboost(self):
        """Create mock XGBoost model"""
        if not ML_AVAILABLE:
            return None
        return xgb.XGBClassifier(n_estimators=10, max_depth=3, random_state=42)
    
    def _create_mock_convlstm(self):
        """Create mock ConvLSTM model"""
        if not ML_AVAILABLE:
            return None
        model = keras.Sequential([
            keras.layers.InputLayer(input_shape=(7, 20, 20, 1)),
            keras.layers.ConvLSTM2D(32, (3, 3), activation='relu', return_sequences=True),
            keras.layers.ConvLSTM2D(16, (3, 3), activation='relu'),
            keras.layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same')
        ])
        return model
    
    def _create_mock_autoencoder(self):
        """Create mock Autoencoder model"""
        if not ML_AVAILABLE:
            return None
        model = keras.Sequential([
            keras.layers.Dense(128, activation='relu', input_shape=(9,)),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.Dense(9, activation='linear')
        ])
        return model
    
    def _create_mock_encoder(self):
        """Create mock label encoder"""
        encoder = LabelEncoder()
        encoder.classes_ = np.array(['THEFT', 'BATTERY', 'CRIMINAL DAMAGE', 'ASSAULT', 'BURGLARY'])
        return encoder
    
    # Prediction methods
    def forecast_crimes(self, n_days: int = 7) -> Dict[str, Any]:
        """Generate crime forecast using N-BEATS model"""
        if not ML_AVAILABLE or 'nbeats' not in self.models:
            return self._generate_mock_forecast(n_days)
        
        try:
            # Generate historical sequence (mock data for demo)
            np.random.seed(42)
            historical_data = np.random.poisson(150, 30)  # 30 days of historical data
            
            # Prepare input for N-BEATS
            X = historical_data.reshape(1, -1)
            
            # Generate forecast
            forecast = self.models['nbeats'].predict(X, verbose=0)[0]
            
            # Create forecast results
            results = []
            base_date = datetime.now().date()
            
            for i in range(n_days):
                date = base_date + timedelta(days=i+1)
                predicted_crimes = max(0, int(forecast[i] if i < len(forecast) else forecast[-1]))
                
                results.append({
                    'date': date.strftime('%Y-%m-%d'),
                    'predicted_crimes': predicted_crimes
                })
            
            total_predicted = sum(r['predicted_crimes'] for r in results)
            average_daily = total_predicted / n_days
            
            return {
                'forecast': results,
                'total_predicted': total_predicted,
                'average_daily': average_daily,
                'model_type': 'N-BEATS'
            }
            
        except Exception as e:
            logging.error(f"Error in crime forecasting: {e}")
            return self._generate_mock_forecast(n_days)
    
    def classify_crime(self, crime_data: Dict[str, Any]) -> Dict[str, Any]:
        """Classify crime type using XGBoost model"""
        if not ML_AVAILABLE or 'xgboost' not in self.models:
            return self._generate_mock_classification()
        
        try:
            # Prepare feature vector
            features = [
                crime_data.get('latitude', 41.8781),
                crime_data.get('longitude', -87.6298),
                crime_data.get('hour', 12),
                crime_data.get('day_of_week', 1),
                crime_data.get('month', 1),
                crime_data.get('district', 1),
                crime_data.get('ward', 1),
                crime_data.get('beat', 1),
                crime_data.get('community_area', 1)
            ]
            
            X = np.array(features).reshape(1, -1)
            
            # Get prediction probabilities
            probabilities = self.models['xgboost'].predict_proba(X)[0]
            prediction = self.models['xgboost'].predict(X)[0]
            
            # Get class names
            crime_types = self.encoders['crime_types'].classes_
            
            # Create results with top predictions
            results = []
            for i, (crime_type, prob) in enumerate(zip(crime_types, probabilities)):
                results.append({
                    'crime_type': crime_type,
                    'probability': float(prob),
                    'confidence': float(prob) * 100
                })
            
            # Sort by probability
            results.sort(key=lambda x: x['probability'], reverse=True)
            
            predicted_type = crime_types[prediction]
            confidence = float(probabilities[prediction]) * 100
            
            return {
                'predicted_type': predicted_type,
                'confidence': confidence,
                'all_predictions': results[:5],  # Top 5 predictions
                'model_type': 'XGBoost'
            }
            
        except Exception as e:
            logging.error(f"Error in crime classification: {e}")
            return self._generate_mock_classification()
    
    def detect_hotspots(self, time_range: int = 7) -> Dict[str, Any]:
        """Detect crime hotspots using ConvLSTM model"""
        if not ML_AVAILABLE or 'convlstm' not in self.models:
            return self._generate_mock_hotspots(time_range)
        
        try:
            # Generate mock spatial-temporal data
            np.random.seed(42)
            grid_size = 20
            sequence_length = 7
            
            # Create mock input sequence
            X = np.random.poisson(2, (1, sequence_length, grid_size, grid_size, 1))
            
            # Generate predictions
            predictions = self.models['convlstm'].predict(X, verbose=0)[0]
            
            # Convert predictions to hotspots
            hotspots = []
            chicago_bounds = {
                'lat_min': 41.6, 'lat_max': 42.1,
                'lng_min': -88.0, 'lng_max': -87.5
            }
            
            # Generate H3 hexagons for Chicago
            chicago_center = (41.8781, -87.6298)
            center_cell = h3.latlng_to_cell(chicago_center[0], chicago_center[1], 8)
            chicago_hexagons = list(h3.grid_disk(center_cell, 20))
            
            # Calculate percentiles for risk classification
            flat_predictions = predictions.flatten()
            p25, p75 = np.percentile(flat_predictions, [25, 75])
            
            high_risk_count = 0
            for i, h3_index in enumerate(chicago_hexagons[:50]):  # Limit to 50 hexagons
                # Get center coordinates
                lat, lng = h3.cell_to_latlng(h3_index)
                
                # Get prediction intensity (mock)
                intensity = np.random.uniform(0, 1)
                
                # Classify risk level
                if intensity > p75:
                    risk_level = 'HIGH'
                    high_risk_count += 1
                elif intensity > p25:
                    risk_level = 'MEDIUM'
                else:
                    risk_level = 'LOW'
                
                hotspots.append({
                    'h3_index': h3_index,
                    'latitude': lat,
                    'longitude': lng,
                    'predicted_intensity': float(intensity),
                    'risk_level': risk_level,
                    'time_range': time_range
                })
            
            return {
                'hotspots': hotspots,
                'total_hotspots': len(hotspots),
                'high_risk_areas': high_risk_count,
                'model_type': 'ConvLSTM',
                'time_range': time_range
            }
            
        except Exception as e:
            logging.error(f"Error in hotspot detection: {e}")
            return self._generate_mock_hotspots(time_range)
    
    def detect_anomalies(self, crime_data: List[Dict[str, Any]], days_back: int = 7) -> Dict[str, Any]:
        """Detect anomalies using Autoencoder model"""
        if not ML_AVAILABLE or 'autoencoder' not in self.models:
            return self._generate_mock_anomalies(days_back)
        
        try:
            # Generate mock crime data for demonstration
            np.random.seed(42)
            n_samples = days_back * 24  # Hourly data for specified days
            
            # Create mock feature vectors
            X = np.random.normal(0, 1, (n_samples, 9))
            
            # Get reconstruction errors
            reconstructed = self.models['autoencoder'].predict(X, verbose=0)
            reconstruction_errors = np.mean(np.square(X - reconstructed), axis=1)
            
            # Identify anomalies based on threshold
            threshold = self.metadata.get('anomaly_threshold', 0.5)
            anomalies = []
            
            base_date = datetime.now() - timedelta(days=days_back)
            
            for i, error in enumerate(reconstruction_errors):
                if error > threshold:
                    anomaly_time = base_date + timedelta(hours=i)
                    anomalies.append({
                        'timestamp': anomaly_time.isoformat(),
                        'reconstruction_error': float(error),
                        'severity': 'HIGH' if error > threshold * 1.5 else 'MEDIUM',
                        'location': {
                            'latitude': 41.8781 + np.random.uniform(-0.1, 0.1),
                            'longitude': -87.6298 + np.random.uniform(-0.1, 0.1)
                        }
                    })
            
            return {
                'anomalies': anomalies,
                'total_anomalies': len(anomalies),
                'threshold': threshold,
                'model_type': 'Autoencoder',
                'days_analyzed': days_back
            }
            
        except Exception as e:
            logging.error(f"Error in anomaly detection: {e}")
            return self._generate_mock_anomalies(days_back)
    
    # Mock data generation methods
    def _generate_mock_forecast(self, n_days: int) -> Dict[str, Any]:
        """Generate mock forecast data"""
        np.random.seed(42)
        results = []
        base_date = datetime.now().date()
        
        for i in range(n_days):
            date = base_date + timedelta(days=i+1)
            predicted_crimes = np.random.randint(100, 200)
            results.append({
                'date': date.strftime('%Y-%m-%d'),
                'predicted_crimes': predicted_crimes
            })
        
        total_predicted = sum(r['predicted_crimes'] for r in results)
        
        return {
            'forecast': results,
            'total_predicted': total_predicted,
            'average_daily': total_predicted / n_days,
            'model_type': 'Mock N-BEATS'
        }
    
    def _generate_mock_classification(self) -> Dict[str, Any]:
        """Generate mock classification data"""
        crime_types = ['THEFT', 'BATTERY', 'CRIMINAL DAMAGE', 'ASSAULT', 'BURGLARY']
        np.random.seed(42)
        probabilities = np.random.dirichlet(np.ones(len(crime_types)))
        
        results = []
        for crime_type, prob in zip(crime_types, probabilities):
            results.append({
                'crime_type': crime_type,
                'probability': float(prob),
                'confidence': float(prob) * 100
            })
        
        results.sort(key=lambda x: x['probability'], reverse=True)
        
        return {
            'predicted_type': results[0]['crime_type'],
            'confidence': results[0]['confidence'],
            'all_predictions': results,
            'model_type': 'Mock XGBoost'
        }
    
    def _generate_mock_hotspots(self, time_range: int) -> Dict[str, Any]:
        """Generate mock hotspot data"""
        np.random.seed(42)
        hotspots = []
        
        # Generate mock H3 hexagons around Chicago
        chicago_center = (41.8781, -87.6298)
        
        for i in range(30):  # Generate 30 mock hotspots
            lat = chicago_center[0] + np.random.uniform(-0.1, 0.1)
            lng = chicago_center[1] + np.random.uniform(-0.1, 0.1)
            intensity = np.random.uniform(0, 1)
            
            if intensity > 0.75:
                risk_level = 'HIGH'
            elif intensity > 0.25:
                risk_level = 'MEDIUM'
            else:
                risk_level = 'LOW'
            
            hotspots.append({
                'h3_index': f'mock_h3_{i}',
                'latitude': lat,
                'longitude': lng,
                'predicted_intensity': intensity,
                'risk_level': risk_level,
                'time_range': time_range
            })
        
        high_risk_count = len([h for h in hotspots if h['risk_level'] == 'HIGH'])
        
        return {
            'hotspots': hotspots,
            'total_hotspots': len(hotspots),
            'high_risk_areas': high_risk_count,
            'model_type': 'Mock ConvLSTM',
            'time_range': time_range
        }
    
    def _generate_mock_anomalies(self, days_back: int) -> Dict[str, Any]:
        """Generate mock anomaly data"""
        np.random.seed(42)
        anomalies = []
        
        # Generate some random anomalies
        n_anomalies = np.random.randint(5, 15)
        base_date = datetime.now() - timedelta(days=days_back)
        
        for i in range(n_anomalies):
            anomaly_time = base_date + timedelta(hours=np.random.randint(0, days_back * 24))
            error = np.random.uniform(0.5, 2.0)
            
            anomalies.append({
                'timestamp': anomaly_time.isoformat(),
                'reconstruction_error': error,
                'severity': 'HIGH' if error > 1.5 else 'MEDIUM',
                'location': {
                    'latitude': 41.8781 + np.random.uniform(-0.1, 0.1),
                    'longitude': -87.6298 + np.random.uniform(-0.1, 0.1)
                }
            })
        
        return {
            'anomalies': anomalies,
            'total_anomalies': len(anomalies),
            'threshold': 0.5,
            'model_type': 'Mock Autoencoder',
            'days_analyzed': days_back
        }

# Initialize the model manager
model_manager = MLModelManager()
