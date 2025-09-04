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
                'top_predictions': results[:3],
                'all_predictions': results,
                'model_type': 'XGBoost'
            }
            
        except Exception as e:
            logging.error(f"Error in crime classification: {e}")
            return self._generate_mock_classification()
    
    def detect_hotspots(self, time_range: int = 7) -> Dict[str, Any]:
        """Detect crime hotspots using ConvLSTM model"""
        if not ML_AVAILABLE or 'convlstm' not in self.models:
            return self._generate_mock_hotspots()
        
        try:
            # Generate mock grid data for Chicago (20x20 grid)
            np.random.seed(42)
            grid_size = 20
            sequence_length = 7
            
            # Create spatial-temporal input
            X = np.random.poisson(2, (1, sequence_length, grid_size, grid_size, 1))
            
            # Get predictions
            predictions = self.models['convlstm'].predict(X, verbose=0)[0]
            
            # Ensure predictions have correct shape
            if len(predictions.shape) == 3 and predictions.shape[2] == 1:
                predictions = predictions[:, :, 0]  # Remove the last dimension
            elif len(predictions.shape) != 2:
                # Fallback to mock data if shape is unexpected
                return self._generate_mock_hotspots()
            
            # Process predictions to find hotspots
            hotspots = []
            risk_threshold_high = np.percentile(predictions, 75)
            risk_threshold_medium = np.percentile(predictions, 25)
            
            # Chicago bounds (approximate)
            lat_min, lat_max = 41.6, 42.1
            lng_min, lng_max = -88.0, -87.5
            
            high_risk_count = 0
            total_count = 0
            
            # Make sure we don't exceed array bounds
            actual_height, actual_width = predictions.shape
            for i in range(min(grid_size, actual_height)):
                for j in range(min(grid_size, actual_width)):
                    intensity = predictions[i, j]
                    
                    if intensity > risk_threshold_medium:  # Only include significant hotspots
                        # Convert grid to lat/lng
                        lat = lat_min + (i / grid_size) * (lat_max - lat_min)
                        lng = lng_min + (j / grid_size) * (lng_max - lng_min)
                        
                        # Determine risk level
                        if intensity > risk_threshold_high:
                            risk_level = 'HIGH'
                            high_risk_count += 1
                        else:
                            risk_level = 'MEDIUM'
                        
                        # Generate H3 index for the location
                        h3_index = h3.latlng_to_cell(lat, lng, 8)
                        
                        hotspots.append({
                            'h3_index': h3_index,
                            'latitude': lat,
                            'longitude': lng,
                            'predicted_intensity': float(intensity),
                            'risk_level': risk_level,
                            'grid_i': i,
                            'grid_j': j
                        })
                        
                        total_count += 1
            
            return {
                'hotspots': hotspots,
                'total_hotspots': total_count,
                'high_risk_areas': high_risk_count,
                'model_type': 'ConvLSTM',
                'time_range': time_range
            }
            
        except Exception as e:
            logging.error(f"Error in hotspot detection: {e}")
            return self._generate_mock_hotspots()
    
    def detect_anomalies(self, crime_data_list: List[Dict[str, Any]], days_back: int = 7) -> Dict[str, Any]:
        """Detect anomalies using Autoencoder model"""
        if not ML_AVAILABLE or 'autoencoder' not in self.models:
            return self._generate_mock_anomalies(days_back)
        
        try:
            # If no data provided, generate some mock recent data
            if not crime_data_list:
                np.random.seed(42)
                crime_data_list = []
                base_date = datetime.now() - timedelta(days=days_back)
                
                for i in range(days_back * 50):  # 50 crimes per day on average
                    crime_data_list.append({
                        'latitude': np.random.uniform(41.6, 42.1),
                        'longitude': np.random.uniform(-88.0, -87.5),
                        'hour': np.random.randint(0, 24),
                        'day_of_week': np.random.randint(0, 7),
                        'month': (base_date + timedelta(days=i//50)).month,
                        'district': np.random.randint(1, 26),
                        'ward': np.random.randint(1, 51),
                        'beat': np.random.randint(1, 2501),
                        'community_area': np.random.randint(1, 78)
                    })
            
            # Prepare feature matrix
            features = []
            for data in crime_data_list:
                feature_vector = [
                    data.get('latitude', 41.8781),
                    data.get('longitude', -87.6298),
                    data.get('hour', 12),
                    data.get('day_of_week', 1),
                    data.get('month', 1),
                    data.get('district', 1),
                    data.get('ward', 1),
                    data.get('beat', 1),
                    data.get('community_area', 1)
                ]
                features.append(feature_vector)
            
            X = np.array(features)
            
            # Scale features - fit the scaler first if not already fitted
            if not hasattr(self.scalers['autoencoder'], 'scale_'):
                self.scalers['autoencoder'].fit(X)
            X_scaled = self.scalers['autoencoder'].transform(X)
            
            # Get reconstructions
            reconstructions = self.models['autoencoder'].predict(X_scaled, verbose=0)
            
            # Calculate reconstruction errors
            mse = np.mean(np.square(X_scaled - reconstructions), axis=1)
            
            # Get threshold
            threshold = self.metadata.get('anomaly_threshold', np.percentile(mse, 95))
            
            # Identify anomalies
            anomalies = []
            anomaly_indices = np.where(mse > threshold)[0]
            
            for idx in anomaly_indices:
                anomaly_score = float(mse[idx])
                anomaly_data = crime_data_list[idx].copy()
                anomaly_data.update({
                    'anomaly_score': anomaly_score,
                    'threshold': float(threshold),
                    'severity': 'HIGH' if anomaly_score > threshold * 1.5 else 'MEDIUM'
                })
                anomalies.append(anomaly_data)
            
            return {
                'anomalies': anomalies,
                'total_anomalies': len(anomalies),
                'total_records': len(crime_data_list),
                'anomaly_rate': len(anomalies) / len(crime_data_list) * 100,
                'threshold': float(threshold),
                'model_type': 'Autoencoder',
                'days_analyzed': days_back
            }
            
        except Exception as e:
            logging.error(f"Error in anomaly detection: {e}")
            return self._generate_mock_anomalies(days_back)
    
    # Mock data generators for fallback
    def _generate_mock_forecast(self, n_days: int) -> Dict[str, Any]:
        """Generate mock forecast data"""
        np.random.seed(42)
        results = []
        base_date = datetime.now().date()
        
        for i in range(n_days):
            date = base_date + timedelta(days=i+1)
            # Simulate realistic crime numbers with weekly patterns
            base_crimes = 120 + np.random.poisson(30)
            if date.weekday() >= 5:  # Weekend
                base_crimes += np.random.poisson(20)
            
            results.append({
                'date': date.strftime('%Y-%m-%d'),
                'predicted_crimes': max(0, base_crimes)
            })
        
        total_predicted = sum(r['predicted_crimes'] for r in results)
        average_daily = total_predicted / n_days
        
        return {
            'forecast': results,
            'total_predicted': total_predicted,
            'average_daily': average_daily,
            'model_type': 'Mock N-BEATS'
        }
    
    def _generate_mock_classification(self) -> Dict[str, Any]:
        """Generate mock classification data"""
        crime_types = ['THEFT', 'BATTERY', 'CRIMINAL DAMAGE', 'ASSAULT', 'BURGLARY']
        np.random.seed(42)
        probabilities = np.random.dirichlet([1, 1, 1, 1, 1])
        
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
            'top_predictions': results[:3],
            'all_predictions': results,
            'model_type': 'Mock XGBoost'
        }
    
    def _generate_mock_hotspots(self) -> Dict[str, Any]:
        """Generate mock hotspot data"""
        np.random.seed(42)
        hotspots = []
        
        # Chicago bounds
        lat_min, lat_max = 41.6, 42.1
        lng_min, lng_max = -88.0, -87.5
        
        high_risk_count = 0
        
        for i in range(25):  # Generate 25 hotspots
            lat = np.random.uniform(lat_min, lat_max)
            lng = np.random.uniform(lng_min, lng_max)
            intensity = np.random.uniform(0.3, 1.0)
            
            risk_level = 'HIGH' if intensity > 0.7 else 'MEDIUM' if intensity > 0.5 else 'LOW'
            if risk_level == 'HIGH':
                high_risk_count += 1
            
            h3_index = h3.latlng_to_cell(lat, lng, 8)
            
            hotspots.append({
                'h3_index': h3_index,
                'latitude': lat,
                'longitude': lng,
                'predicted_intensity': intensity,
                'risk_level': risk_level
            })
        
        return {
            'hotspots': hotspots,
            'total_hotspots': len(hotspots),
            'high_risk_areas': high_risk_count,
            'model_type': 'Mock ConvLSTM'
        }
    
    def _generate_mock_anomalies(self, days_back: int) -> Dict[str, Any]:
        """Generate mock anomaly data"""
        np.random.seed(42)
        anomalies = []
        total_records = days_back * 50  # 50 crimes per day
        
        # Generate 5% anomalies
        num_anomalies = int(total_records * 0.05)
        
        for i in range(num_anomalies):
            anomaly = {
                'latitude': np.random.uniform(41.6, 42.1),
                'longitude': np.random.uniform(-88.0, -87.5),
                'hour': np.random.randint(0, 24),
                'day_of_week': np.random.randint(0, 7),
                'month': np.random.randint(1, 13),
                'anomaly_score': np.random.uniform(0.8, 2.0),
                'threshold': 0.75,
                'severity': np.random.choice(['MEDIUM', 'HIGH'], p=[0.7, 0.3])
            }
            anomalies.append(anomaly)
        
        return {
            'anomalies': anomalies,
            'total_anomalies': num_anomalies,
            'total_records': total_records,
            'anomaly_rate': 5.0,
            'threshold': 0.75,
            'model_type': 'Mock Autoencoder',
            'days_analyzed': days_back
        }

# Global model manager instance
model_manager = MLModelManager()
