"""
Data Processing Pipeline for Parking Violation Intelligence System
Handles data ingestion, cleaning, feature engineering, and storage.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import logging
from typing import Tuple, Dict, List
import sqlite3
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ParkingDataPipeline:
    """Main data processing pipeline for parking violation dataset."""
    
    def __init__(self, data_dir: str = "data", output_dir: str = "processed_data"):
        """
        Initialize pipeline.
        
        Args:
            data_dir: Directory containing raw CSV files
            output_dir: Directory to save processed data
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.df = None
        self.db_path = self.output_dir / "parking_intelligence.db"
        
    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load raw CSV data."""
        logger.info(f"Loading data from {filepath}")
        try:
            self.df = pd.read_csv(filepath, low_memory=False)
            logger.info(f"Loaded {len(self.df)} records with {len(self.df.columns)} columns")
            return self.df
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def clean_data(self) -> pd.DataFrame:
        """Data cleaning and validation."""
        logger.info("Starting data cleaning...")
        
        if self.df is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        df = self.df.copy()
        initial_rows = len(df)
        
        # 1. Remove duplicate records
        df = df.drop_duplicates(subset=['id'])
        logger.info(f"Removed {initial_rows - len(df)} duplicates")
        
        # 2. Validate coordinates
        invalid_coords = (
            (df['latitude'].isna()) | (df['longitude'].isna()) |
            (df['latitude'] < 10) | (df['latitude'] > 15) |  # Bangalore bounds
            (df['longitude'] < 77) | (df['longitude'] > 78)
        )
        df = df[~invalid_coords]
        logger.info(f"Removed {invalid_coords.sum()} records with invalid coordinates")
        
        # 3. Parse datetime fields
        datetime_cols = ['created_datetime', 'closed_datetime', 'modified_datetime', 
                        'action_taken_timestamp', 'data_sent_to_scita_timestamp', 'validation_timestamp']
        for col in datetime_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        
        # 4. Parse violation_type (JSON array to string)
        df['violation_type_clean'] = df['violation_type'].apply(self._parse_violation_type)
        
        # 5. Standardize vehicle types
        df['vehicle_type_clean'] = df['vehicle_type'].apply(self._standardize_vehicle_type)
        
        # 6. Create date features from created_datetime
        df['date'] = df['created_datetime'].dt.date
        df['hour'] = df['created_datetime'].dt.hour
        df['day_of_week'] = df['created_datetime'].dt.day_name()
        df['week_number'] = df['created_datetime'].dt.isocalendar().week
        df['month'] = df['created_datetime'].dt.month
        df['month_name'] = df['created_datetime'].dt.month_name()
        df['is_peak_hour'] = df['hour'].isin([8, 9, 10, 17, 18, 19]).astype(int)
        
        # 7. Calculate dwell time (if closed_datetime exists)
        # Remove timezone info to avoid tz-aware/tz-naive mismatch
        if df['closed_datetime'].dtype != 'object':
            df['closed_datetime'] = df['closed_datetime'].dt.tz_localize(None) if df['closed_datetime'].dt.tz is not None else df['closed_datetime']
            df['created_datetime'] = df['created_datetime'].dt.tz_localize(None) if df['created_datetime'].dt.tz is not None else df['created_datetime']
        
        df['dwell_minutes'] = (df['closed_datetime'] - df['created_datetime']).dt.total_seconds() / 60
        df['dwell_minutes'] = df['dwell_minutes'].clip(lower=0)  # Remove negative values
        
        # 8. Create location bins for spatial analysis (for analysis only, not saving to DB)
        # Skip saving these to SQLite as Interval types aren't supported
        # df['lat_bin'] = pd.cut(df['latitude'], bins=50)
        # df['lon_bin'] = pd.cut(df['longitude'], bins=50)
        
        self.df = df
        logger.info(f"Data cleaning complete. Final dataset: {len(df)} records")
        return df
    
    @staticmethod
    def _parse_violation_type(violation_str) -> str:
        """Parse violation type from JSON array string."""
        if pd.isna(violation_str) or violation_str == 'NULL':
            return 'UNKNOWN'
        try:
            # Handle JSON array format
            if isinstance(violation_str, str) and violation_str.startswith('['):
                violations = json.loads(violation_str)
                return violations[0] if violations else 'UNKNOWN'
            return str(violation_str)
        except:
            return 'UNKNOWN'
    
    @staticmethod
    def _standardize_vehicle_type(vehicle_type) -> str:
        """Standardize vehicle type values."""
        if pd.isna(vehicle_type) or vehicle_type == 'NULL':
            return 'UNKNOWN'
        
        vehicle_type = str(vehicle_type).upper().strip()
        
        # Grouping logic
        if any(x in vehicle_type for x in ['CAR', 'TAXI', 'SEDAN']):
            return 'CAR'
        elif any(x in vehicle_type for x in ['SCOOTER', 'SCOOTY']):
            return 'SCOOTER'
        elif any(x in vehicle_type for x in ['BIKE', 'MOTORCYCLE', 'MOTOR CYCLE']):
            return 'MOTORCYCLE'
        elif any(x in vehicle_type for x in ['AUTO', 'PASSENGER AUTO']):
            return 'AUTO'
        elif any(x in vehicle_type for x in ['BUS', 'COACH']):
            return 'BUS'
        elif any(x in vehicle_type for x in ['TRUCK', 'GOODS', 'VEHICLE']):
            return 'TRUCK'
        elif any(x in vehicle_type for x in ['VAN', 'TEMPO']):
            return 'VAN'
        elif any(x in vehicle_type for x in ['TANKER']):
            return 'TANKER'
        else:
            return 'OTHER'
    
    def create_aggregations(self) -> Dict[str, pd.DataFrame]:
        """Create useful aggregations for analysis."""
        logger.info("Creating data aggregations...")
        
        if self.df is None:
            raise ValueError("No data available. Call clean_data() first.")
        
        aggregations = {}
        
        # 1. Violations by hour
        aggregations['violations_by_hour'] = (
            self.df.groupby('hour').size().reset_index(name='violation_count')
        )
        
        # 2. Violations by day of week
        aggregations['violations_by_day'] = (
            self.df.groupby('day_of_week').size().reset_index(name='violation_count')
        )
        
        # 3. Violations by vehicle type
        aggregations['violations_by_vehicle'] = (
            self.df.groupby('vehicle_type_clean').size().reset_index(name='violation_count')
            .sort_values('violation_count', ascending=False)
        )
        
        # 4. Violations by violation type
        aggregations['violations_by_type'] = (
            self.df.groupby('violation_type_clean').size().reset_index(name='violation_count')
            .sort_values('violation_count', ascending=False)
        )
        
        # 5. Violations by month
        aggregations['violations_by_month'] = (
            self.df.groupby(['month', 'month_name']).size().reset_index(name='violation_count')
            .sort_values('month')
        )
        
        # 6. Heatmap: Hour vs Day of Week
        aggregations['heatmap_hour_day'] = pd.crosstab(
            self.df['hour'], self.df['day_of_week'], margins=False
        )
        
        # 7. Location-based aggregation (for hotspot detection)
        aggregations['location_violations'] = (
            self.df.groupby(['latitude', 'longitude', 'location']).agg({
                'id': 'count',
                'vehicle_type_clean': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'UNKNOWN',
                'violation_type_clean': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'UNKNOWN',
                'dwell_minutes': 'mean'
            }).reset_index().rename(columns={'id': 'violation_count'})
        ).sort_values('violation_count', ascending=False)
        
        self.aggregations = aggregations
        logger.info(f"Created {len(aggregations)} aggregation tables")
        return aggregations
    
    def save_to_sqlite(self) -> None:
        """Save processed data to SQLite database."""
        logger.info(f"Saving data to SQLite: {self.db_path}")
        
        try:
            with sqlite3.connect(self.db_path) as conn:
                # Save main dataframe
                self.df.to_sql('violations', conn, if_exists='replace', index=False)
                
                # Save aggregations
                for table_name, agg_df in self.aggregations.items():
                    agg_df.to_sql(table_name, conn, if_exists='replace', index=False)
                
                logger.info(f"Data saved successfully to {self.db_path}")
        except Exception as e:
            logger.error(f"Error saving to SQLite: {e}")
            raise
    
    def save_to_csv(self, output_path: str = None) -> str:
        """Save cleaned data to CSV."""
        if output_path is None:
            output_path = self.output_dir / "parking_violations_cleaned.csv"
        
        logger.info(f"Saving cleaned data to CSV: {output_path}")
        self.df.to_csv(output_path, index=False)
        return str(output_path)
    
    def get_summary_statistics(self) -> Dict:
        """Generate summary statistics."""
        if self.df is None:
            raise ValueError("No data available.")
        
        try:
            # Get date range safely
            date_min = self.df['created_datetime'].min()
            date_max = self.df['created_datetime'].max()
            date_range = f"{date_min.date() if hasattr(date_min, 'date') else date_min} to {date_max.date() if hasattr(date_max, 'date') else date_max}"
            
            summary = {
                'total_violations': len(self.df),
                'date_range': date_range,
                'unique_locations': self.df['location'].nunique(),
                'unique_vehicles': self.df['vehicle_number'].nunique(),
                'avg_dwell_minutes': self.df['dwell_minutes'].mean(),
                'top_violation_type': self.df['violation_type_clean'].value_counts().index[0] if len(self.df['violation_type_clean'].value_counts()) > 0 else 'UNKNOWN',
                'top_vehicle_type': self.df['vehicle_type_clean'].value_counts().index[0] if len(self.df['vehicle_type_clean'].value_counts()) > 0 else 'UNKNOWN',
                'peak_hour': int(self.df['hour'].mode()[0]) if len(self.df['hour'].mode()) > 0 else 0,
                'peak_day': self.df['day_of_week'].mode()[0] if len(self.df['day_of_week'].mode()) > 0 else 'Unknown',
            }
            return summary
        except Exception as e:
            logger.warning(f"Error calculating summary statistics: {e}")
            return {
                'total_violations': len(self.df),
                'date_range': 'Unknown',
                'unique_locations': self.df['location'].nunique(),
                'unique_vehicles': self.df['vehicle_number'].nunique(),
                'avg_dwell_minutes': 0,
                'top_violation_type': 'UNKNOWN',
                'top_vehicle_type': 'UNKNOWN',
                'peak_hour': 0,
                'peak_day': 'Unknown',
            }


def run_pipeline(input_csv: str, output_dir: str = "processed_data") -> Tuple[pd.DataFrame, Dict]:
    """
    Run complete data pipeline.
    
    Returns:
        Tuple of (cleaned_dataframe, aggregations_dict)
    """
    pipeline = ParkingDataPipeline(output_dir=output_dir)
    
    # Execute pipeline steps
    pipeline.load_data(input_csv)
    pipeline.clean_data()
    pipeline.create_aggregations()
    pipeline.save_to_sqlite()
    pipeline.save_to_csv()
    
    # Print summary
    summary = pipeline.get_summary_statistics()
    logger.info("=" * 60)
    logger.info("DATA PIPELINE SUMMARY")
    logger.info("=" * 60)
    for key, value in summary.items():
        logger.info(f"{key}: {value}")
    logger.info("=" * 60)
    
    return pipeline.df, pipeline.aggregations


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python 1_data_pipeline.py <input_csv_path>")
        sys.exit(1)
    
    input_file = sys.argv[1]
    df, aggs = run_pipeline(input_file)
    print(f"\nProcessed dataset shape: {df.shape}")
    print(f"Available aggregations: {list(aggs.keys())}")
