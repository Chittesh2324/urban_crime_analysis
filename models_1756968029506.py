"""
Database models for the crime analysis application.
Note: This application focuses on ML model predictions rather than storing historical data.
"""

from datetime import datetime
from typing import Dict, List, Any

class CrimeData:
    """Represents crime data structure for ML models"""
    
    def __init__(self, latitude: float, longitude: float, hour: int, day_of_week: int, 
                 month: int, district: int = None, ward: int = None, beat: int = None,
                 community_area: int = None):
        self.latitude = latitude
        self.longitude = longitude
        self.hour = hour
        self.day_of_week = day_of_week
        self.month = month
        self.district = district or 1
        self.ward = ward or 1
        self.beat = beat or 1
        self.community_area = community_area or 1
        self.timestamp = datetime.now()
    
    def to_feature_vector(self) -> List[float]:
        """Convert to feature vector for ML models"""
        return [
            self.latitude,
            self.longitude,
            self.hour,
            self.day_of_week,
            self.month,
            self.district,
            self.ward,
            self.beat,
            self.community_area
        ]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'latitude': self.latitude,
            'longitude': self.longitude,
            'hour': self.hour,
            'day_of_week': self.day_of_week,
            'month': self.month,
            'district': self.district,
            'ward': self.ward,
            'beat': self.beat,
            'community_area': self.community_area,
            'timestamp': self.timestamp.isoformat()
        }

class PredictionResult:
    """Represents prediction results from ML models"""
    
    def __init__(self, model_type: str, prediction: Any, confidence: float = None,
                 metadata: Dict[str, Any] = None):
        self.model_type = model_type
        self.prediction = prediction
        self.confidence = confidence
        self.metadata = metadata or {}
        self.timestamp = datetime.now()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON response"""
        return {
            'model_type': self.model_type,
            'prediction': self.prediction,
            'confidence': self.confidence,
            'metadata': self.metadata,
            'timestamp': self.timestamp.isoformat()
        }
