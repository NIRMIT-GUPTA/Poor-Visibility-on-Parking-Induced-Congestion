"""
Analytics & Machine Learning Module for Parking Intelligence System
Implements hotspot detection, traffic impact quantification, and enforcement prioritization.
"""

import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
import logging
from typing import Dict, List, Tuple
from dataclasses import dataclass
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Hotspot:
    """Data class for parking violation hotspot."""
    hotspot_id: int
    latitude: float
    longitude: float
    violation_count: int
    density_per_km2: float
    vehicles: List[str]
    violation_types: List[str]
    peak_hours: List[int]
    peak_day: str
    avg_dwell_minutes: float
    severity_score: float
    priority_rank: int
    address: str = None


class HotspotDetectionEngine:
    """Detects parking violation hotspots using spatial clustering."""
    
    def __init__(self, eps_km: float = 0.5, min_samples: int = 10):
        """
        Initialize hotspot detection.
        
        Args:
            eps_km: Search radius in kilometers for DBSCAN
            min_samples: Minimum violations in radius to form cluster
        """
        self.eps_km = eps_km
        self.min_samples = min_samples
        self.eps_degrees = self._km_to_degrees(eps_km)
        self.hotspots = []
        self.noise_points = None
        self.cluster_labels = None
        
    @staticmethod
    def _km_to_degrees(km: float) -> float:
        """Convert kilometers to degrees (approximate for Bangalore ~13°N)."""
        # 1 degree latitude ≈ 111 km
        # 1 degree longitude ≈ 111 * cos(latitude) km
        # For Bangalore at ~13°N: cos(13°) ≈ 0.974
        return km / 111.0
    
    def detect_hotspots(self, df: pd.DataFrame) -> List[Hotspot]:
        """
        Detect hotspots from violation data.
        
        Args:
            df: DataFrame with columns: latitude, longitude, violation_type_clean, 
                vehicle_type_clean, hour, day_of_week, dwell_minutes, location
        
        Returns:
            List of Hotspot objects
        """
        logger.info(f"Detecting hotspots with eps={self.eps_km}km, min_samples={self.min_samples}")
        
        # Prepare coordinates
        coords = df[['latitude', 'longitude']].values
        
        # Apply DBSCAN
        clustering = DBSCAN(eps=self.eps_degrees, min_samples=self.min_samples, metric='euclidean')
        self.cluster_labels = clustering.fit_predict(coords)
        
        n_clusters = len(set(self.cluster_labels)) - (1 if -1 in self.cluster_labels else 0)
        n_noise = list(self.cluster_labels).count(-1)
        
        logger.info(f"Found {n_clusters} hotspots and {n_noise} noise points")
        
        # Extract hotspots
        hotspots = []
        df_copy = df.copy()
        df_copy['cluster_id'] = self.cluster_labels
        
        for cluster_id in sorted(set(self.cluster_labels)):
            if cluster_id == -1:  # Skip noise
                continue
            
            cluster_data = df_copy[df_copy['cluster_id'] == cluster_id]
            hotspot = self._create_hotspot(cluster_id, cluster_data)
            hotspots.append(hotspot)
        
        # Sort by severity
        hotspots.sort(key=lambda h: h.severity_score, reverse=True)
        for i, h in enumerate(hotspots, 1):
            h.priority_rank = i
        
        self.hotspots = hotspots
        logger.info(f"Created {len(hotspots)} ranked hotspots")
        return hotspots
    
    def _create_hotspot(self, cluster_id: int, cluster_data: pd.DataFrame) -> Hotspot:
        """Create a Hotspot object from cluster data."""
        center_lat = cluster_data['latitude'].mean()
        center_lon = cluster_data['longitude'].mean()
        
        # Calculate cluster radius in km
        distances = cdist(
            [[center_lat, center_lon]],
            cluster_data[['latitude', 'longitude']].values,
            metric='euclidean'
        )[0]
        radius_degrees = distances.max()
        radius_km = radius_degrees * 111.0
        
        # Calculate density (violations per km²)
        area_km2 = np.pi * (radius_km ** 2)
        density = len(cluster_data) / area_km2 if area_km2 > 0 else 0
        
        # Extract statistics
        vehicles = cluster_data['vehicle_type_clean'].value_counts().index.tolist()[:5]
        violation_types = cluster_data['violation_type_clean'].value_counts().index.tolist()[:3]
        
        # Peak hours and days
        peak_hours = cluster_data.groupby('hour').size().nlargest(3).index.tolist()
        peak_day = cluster_data['day_of_week'].mode()[0] if len(cluster_data['day_of_week'].mode()) > 0 else 'Unknown'
        
        avg_dwell = cluster_data['dwell_minutes'].mean()
        
        # Severity score: combination of density, violation count, and peak hour concentration
        peak_hour_ratio = cluster_data['is_peak_hour'].sum() / len(cluster_data)
        severity_score = (density * 10) + (len(cluster_data) * 0.1) + (peak_hour_ratio * 50)
        
        primary_address = cluster_data['location'].mode()[0] if 'location' in cluster_data.columns else 'Unknown'
        
        hotspot = Hotspot(
            hotspot_id=cluster_id,
            latitude=center_lat,
            longitude=center_lon,
            violation_count=len(cluster_data),
            density_per_km2=density,
            vehicles=vehicles,
            violation_types=violation_types,
            peak_hours=peak_hours,
            peak_day=peak_day,
            avg_dwell_minutes=avg_dwell,
            severity_score=severity_score,
            priority_rank=0,
            address=primary_address
        )
        return hotspot
    
    def get_top_hotspots(self, n: int = 15) -> List[Hotspot]:
        """Get top N hotspots by priority."""
        return self.hotspots[:n]


class TrafficImpactAnalyzer:
    """Analyzes traffic impact of parking violations."""
    
    VEHICLE_WEIGHT = {
        'CAR': 1.5,
        'SCOOTER': 0.8,
        'MOTORCYCLE': 0.9,
        'AUTO': 2.0,
        'BUS': 3.0,
        'TRUCK': 2.5,
        'VAN': 2.0,
        'TANKER': 3.0,
        'OTHER': 1.0,
    }
    
    def __init__(self, df: pd.DataFrame, hotspots: List[Hotspot]):
        """
        Initialize impact analyzer.
        
        Args:
            df: Full violation dataset
            hotspots: List of detected hotspots
        """
        self.df = df
        self.hotspots = hotspots
        self.impact_scores = {}
        
    def analyze_impact(self) -> pd.DataFrame:
        """
        Calculate traffic impact for each hotspot.
        
        Returns:
            DataFrame with impact metrics
        """
        logger.info("Analyzing traffic impact for hotspots...")
        
        impact_data = []
        
        for hotspot in self.hotspots:
            # Get violations in hotspot vicinity
            nearby_violations = self.df[
                (abs(self.df['latitude'] - hotspot.latitude) < 0.01) &
                (abs(self.df['longitude'] - hotspot.longitude) < 0.01)
            ]
            
            # Calculate impact metrics
            impact_metrics = self._calculate_impact_metrics(hotspot, nearby_violations)
            impact_data.append(impact_metrics)
        
        impact_df = pd.DataFrame(impact_data)
        impact_df = impact_df.sort_values('impact_score', ascending=False)
        
        logger.info(f"Impact analysis complete. Top impact score: {impact_df['impact_score'].max():.2f}")
        return impact_df
    
    def _calculate_impact_metrics(self, hotspot: Hotspot, violations_df: pd.DataFrame) -> Dict:
        """Calculate impact metrics for a hotspot."""
        
        # Base impact from density
        density_impact = hotspot.density_per_km2
        
        # Time impact: violations during peak hours
        peak_hour_count = violations_df['is_peak_hour'].sum()
        peak_hour_impact = (peak_hour_count / len(violations_df)) * 100 if len(violations_df) > 0 else 0
        
        # Vehicle type impact (weighted by vehicle type)
        vehicle_impact = 0
        for vehicle_type, count in violations_df['vehicle_type_clean'].value_counts().items():
            weight = self.VEHICLE_WEIGHT.get(vehicle_type, 1.0)
            vehicle_impact += count * weight
        
        # Congestion factor: spillover clustering (violations extending beyond hotspot)
        congestion_factor = min(len(violations_df) / 20.0, 2.5)  # Cap at 2.5x
        
        # Final impact score
        impact_score = (
            density_impact * 3.0 +
            peak_hour_impact * 1.5 +
            (vehicle_impact / len(violations_df) if len(violations_df) > 0 else 0) * 2.0 +
            congestion_factor * 2.0
        )
        
        return {
            'hotspot_id': hotspot.hotspot_id,
            'latitude': hotspot.latitude,
            'longitude': hotspot.longitude,
            'violation_count': len(violations_df),
            'density_impact': density_impact,
            'peak_hour_impact': peak_hour_impact,
            'vehicle_impact': vehicle_impact,
            'congestion_factor': congestion_factor,
            'impact_score': impact_score,
            'address': hotspot.address
        }


class EnforcementPrioritizationEngine:
    """Prioritizes hotspots for targeted enforcement."""
    
    def __init__(self, impact_df: pd.DataFrame, hotspots: List[Hotspot]):
        """
        Initialize prioritization engine.
        
        Args:
            impact_df: Impact analysis results
            hotspots: List of hotspots
        """
        self.impact_df = impact_df
        self.hotspots = {h.hotspot_id: h for h in hotspots}
        
    def generate_enforcement_recommendations(self, num_zones: int = 10) -> pd.DataFrame:
        """
        Generate enforcement prioritization recommendations.
        
        Returns:
            DataFrame with top enforcement zones and recommendations
        """
        logger.info(f"Generating enforcement recommendations for top {num_zones} zones...")
        
        recommendations = self.impact_df.head(num_zones).copy()
        recommendations['recommendation'] = recommendations.apply(
            self._generate_recommendation, axis=1
        )
        recommendations['enforcement_strategy'] = recommendations.apply(
            self._select_strategy, axis=1
        )
        recommendations['estimated_vehicles_per_hour'] = (
            recommendations['violation_count'] / 24
        )
        
        return recommendations
    
    def _generate_recommendation(self, row) -> str:
        """Generate recommendation text for a hotspot."""
        if row['impact_score'] > 100:
            return "CRITICAL: Requires immediate enforcement intervention"
        elif row['impact_score'] > 75:
            return "HIGH: Priority enforcement zone"
        elif row['impact_score'] > 50:
            return "MEDIUM: Regular monitoring and periodic enforcement"
        else:
            return "LOW: Occasional monitoring"
    
    def _select_strategy(self, row) -> str:
        """Select enforcement strategy based on metrics."""
        peak_hour_ratio = row['peak_hour_impact']
        
        if peak_hour_ratio > 60:
            return "Peak-hour focused patrols (8-10am, 5-7pm)"
        elif row['congestion_factor'] > 2.0:
            return "Spillover management + main zone patrols"
        elif row['vehicle_impact'] > 50:
            return "Heavy vehicle enforcement focus"
        else:
            return "General enforcement patrols"
    
    def forecast_next_period(self, lookback_days: int = 30) -> pd.DataFrame:
        """
        Forecast hotspot trends for next period.
        
        Args:
            lookback_days: Days to analyze for trend
        
        Returns:
            DataFrame with trend predictions
        """
        logger.info("Forecasting hotspot trends for next period...")
        
        # Trend analysis: if increasing, forecast increase; if stable, forecast stable
        trends = []
        for hotspot_id in self.impact_df['hotspot_id'].unique():
            trend = {
                'hotspot_id': hotspot_id,
                'expected_trend': 'STABLE',  # Placeholder for more sophisticated forecasting
                'confidence': 0.75,
                'recommended_action': 'MAINTAIN'
            }
            trends.append(trend)
        
        return pd.DataFrame(trends)


class TemporalAnalyzer:
    """Analyzes temporal patterns in parking violations."""
    
    def __init__(self, df: pd.DataFrame):
        """Initialize temporal analyzer."""
        self.df = df
        
    def analyze_hour_patterns(self) -> pd.DataFrame:
        """Analyze violations by hour."""
        return (
            self.df.groupby('hour').agg({
                'id': 'count',
                'is_peak_hour': 'mean',
                'dwell_minutes': 'mean'
            }).reset_index().rename(columns={'id': 'violation_count'})
        )
    
    def analyze_day_patterns(self) -> pd.DataFrame:
        """Analyze violations by day of week."""
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        df_day = (
            self.df.groupby('day_of_week').agg({
                'id': 'count',
                'is_peak_hour': 'mean'
            }).reset_index().rename(columns={'id': 'violation_count'})
        )
        df_day['day_of_week'] = pd.Categorical(df_day['day_of_week'], categories=day_order, ordered=True)
        return df_day.sort_values('day_of_week')
    
    def analyze_month_patterns(self) -> pd.DataFrame:
        """Analyze violations by month."""
        return (
            self.df.groupby(['month', 'month_name']).agg({
                'id': 'count',
                'dwell_minutes': 'mean'
            }).reset_index().rename(columns={'id': 'violation_count'})
            .sort_values('month')
        )
    
    def get_peak_hours(self, n: int = 5) -> List[int]:
        """Get top N peak hours."""
        return self.df['hour'].value_counts().head(n).index.tolist()


def run_analytics_pipeline(df: pd.DataFrame) -> Tuple[List[Hotspot], pd.DataFrame, pd.DataFrame]:
    """
    Run complete analytics pipeline.
    
    Returns:
        Tuple of (hotspots, impact_df, recommendations_df)
    """
    # 1. Detect hotspots
    detector = HotspotDetectionEngine(eps_km=0.5, min_samples=10)
    hotspots = detector.detect_hotspots(df)
    
    # 2. Analyze traffic impact
    impact_analyzer = TrafficImpactAnalyzer(df, hotspots)
    impact_df = impact_analyzer.analyze_impact()
    
    # 3. Generate enforcement recommendations
    prioritizer = EnforcementPrioritizationEngine(impact_df, hotspots)
    recommendations_df = prioritizer.generate_enforcement_recommendations(num_zones=15)
    
    logger.info("=" * 60)
    logger.info("ANALYTICS PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Hotspots detected: {len(hotspots)}")
    logger.info(f"Top hotspot impact score: {impact_df['impact_score'].max():.2f}")
    logger.info(f"Recommendations generated: {len(recommendations_df)}")
    logger.info("=" * 60)
    
    return hotspots, impact_df, recommendations_df


if __name__ == "__main__":
    print("Analytics module loaded successfully")
    print("Import and use: HotspotDetectionEngine, TrafficImpactAnalyzer, EnforcementPrioritizationEngine")
