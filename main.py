"""
Main Orchestration Script for Parking Intelligence System
Runs complete pipeline: data processing → analytics → visualization.
"""

import argparse
import logging
from pathlib import Path
import json
import sys
from datetime import datetime
import pandas as pd

# Import pipeline modules
from data_pipeline import ParkingDataPipeline, run_pipeline as run_data_pipeline
from analytics import (
    HotspotDetectionEngine,
    TrafficImpactAnalyzer,
    EnforcementPrioritizationEngine,
    TemporalAnalyzer,
    run_analytics_pipeline
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ParkingIntelligencePipeline:
    """Main orchestration class for parking intelligence system."""
    
    def __init__(self, input_csv: str, output_dir: str = "processed_data"):
        """
        Initialize pipeline.
        
        Args:
            input_csv: Path to input CSV file
            output_dir: Directory for processed outputs
        """
        self.input_csv = input_csv
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.df = None
        self.aggregations = None
        self.hotspots = None
        self.impact_df = None
        self.recommendations_df = None
        self.results = {}
        
    def run_complete_pipeline(self) -> None:
        """Execute complete pipeline."""
        logger.info("=" * 80)
        logger.info("STARTING PARKING INTELLIGENCE PIPELINE")
        logger.info("=" * 80)
        
        try:
            # Stage 1: Data Pipeline
            self._run_data_pipeline()
            
            # Stage 2: Analytics Pipeline
            self._run_analytics_pipeline()
            
            # Stage 3: Generate Reports
            self._generate_reports()
            
            # Stage 4: Summary
            self._print_summary()
            
            logger.info("=" * 80)
            logger.info("PIPELINE EXECUTION COMPLETED SUCCESSFULLY")
            logger.info("=" * 80)
            
        except Exception as e:
            logger.error(f"Pipeline execution failed: {e}", exc_info=True)
            sys.exit(1)
    
    def _run_data_pipeline(self) -> None:
        """Run data processing pipeline."""
        logger.info("\n" + "=" * 80)
        logger.info("STAGE 1: DATA PROCESSING PIPELINE")
        logger.info("=" * 80)
        
        try:
            self.df, self.aggregations = run_data_pipeline(self.input_csv, str(self.output_dir))
            
            # Store summary statistics from loaded data
            if self.df is not None and len(self.df) > 0:
                try:
                    summary = {
                        'total_violations': len(self.df),
                        'date_range': f"{self.df['created_datetime'].min()} to {self.df['created_datetime'].max()}",
                        'unique_locations': self.df['location'].nunique(),
                        'unique_vehicles': self.df['vehicle_number'].nunique(),
                        'avg_dwell_minutes': self.df['dwell_minutes'].mean(),
                        'top_violation_type': self.df['violation_type_clean'].value_counts().index[0] if len(self.df['violation_type_clean'].value_counts()) > 0 else 'UNKNOWN',
                        'top_vehicle_type': self.df['vehicle_type_clean'].value_counts().index[0] if len(self.df['vehicle_type_clean'].value_counts()) > 0 else 'UNKNOWN',
                        'peak_hour': int(self.df['hour'].mode()[0]) if len(self.df['hour'].mode()) > 0 else 0,
                        'peak_day': self.df['day_of_week'].mode()[0] if len(self.df['day_of_week'].mode()) > 0 else 'Unknown',
                    }
                    self.results['data_summary'] = summary
                except Exception as e:
                    logger.warning(f"Error calculating summary: {e}")
                    self.results['data_summary'] = {'total_violations': len(self.df)}
            
            logger.info(f"✓ Data pipeline completed")
            if self.df is not None:
                logger.info(f"  - Records processed: {len(self.df):,}")
                logger.info(f"  - Unique locations: {self.df['location'].nunique():,}")
            
        except Exception as e:
            logger.error(f"Data pipeline failed: {e}")
            raise
    
    def _run_analytics_pipeline(self) -> None:
        """Run analytics pipeline."""
        logger.info("\n" + "=" * 80)
        logger.info("STAGE 2: ANALYTICS & ML PIPELINE")
        logger.info("=" * 80)
        
        try:
            # Run analytics
            self.hotspots, self.impact_df, self.recommendations_df = run_analytics_pipeline(self.df)
            
            # Store results
            self.results['hotspots_count'] = len(self.hotspots)
            self.results['top_hotspot_score'] = self.impact_df['impact_score'].max()
            self.results['avg_hotspot_density'] = self.impact_df['density_impact'].mean()
            
            logger.info(f"✓ Analytics pipeline completed")
            logger.info(f"  - Hotspots detected: {len(self.hotspots)}")
            logger.info(f"  - Top impact score: {self.results['top_hotspot_score']:.2f}")
            logger.info(f"  - Recommendations generated: {len(self.recommendations_df)}")
            
            # Save detailed results
            self._save_analytics_results()
            
        except Exception as e:
            logger.error(f"Analytics pipeline failed: {e}")
            raise
    
    def _save_analytics_results(self) -> None:
        """Save analytics results to files."""
        # Save hotspots to CSV
        hotspots_df = pd.DataFrame([{
            'hotspot_id': h.hotspot_id,
            'latitude': h.latitude,
            'longitude': h.longitude,
            'violation_count': h.violation_count,
            'density_per_km2': h.density_per_km2,
            'severity_score': h.severity_score,
            'priority_rank': h.priority_rank,
            'address': h.address,
            'peak_hours': str(h.peak_hours),
            'peak_day': h.peak_day
        } for h in self.hotspots[:50]])  # Top 50
        
        hotspots_csv = self.output_dir / "hotspots.csv"
        hotspots_df.to_csv(hotspots_csv, index=False)
        logger.info(f"  - Saved hotspots to {hotspots_csv}")
        
        # Save impact analysis
        impact_csv = self.output_dir / "impact_analysis.csv"
        self.impact_df.to_csv(impact_csv, index=False)
        logger.info(f"  - Saved impact analysis to {impact_csv}")
        
        # Save recommendations
        recommendations_csv = self.output_dir / "enforcement_recommendations.csv"
        self.recommendations_df.to_csv(recommendations_csv, index=False)
        logger.info(f"  - Saved recommendations to {recommendations_csv}")
    
    def _generate_reports(self) -> None:
        """Generate summary reports."""
        logger.info("\n" + "=" * 80)
        logger.info("STAGE 3: REPORT GENERATION")
        logger.info("=" * 80)
        
        try:
            # Executive summary report
            report_path = self.output_dir / "EXECUTIVE_SUMMARY.txt"
            self._write_executive_summary(report_path)
            logger.info(f"✓ Generated executive summary: {report_path}")
            
            # JSON results
            json_path = self.output_dir / "pipeline_results.json"
            self._write_json_results(json_path)
            logger.info(f"✓ Generated JSON results: {json_path}")
            
        except Exception as e:
            logger.error(f"Report generation failed: {e}")
            raise
    
    def _write_executive_summary(self, filepath: Path) -> None:
        """Write executive summary report."""
        with open(filepath, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("PARKING INTELLIGENCE SYSTEM - EXECUTIVE SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Data summary
            f.write("DATASET OVERVIEW\n")
            f.write("-" * 80 + "\n")
            summary = self.results['data_summary']
            f.write(f"Total Violations Analyzed: {summary['total_violations']:,}\n")
            f.write(f"Date Range: {summary['date_range']}\n")
            f.write(f"Unique Locations: {summary['unique_locations']:,}\n")
            f.write(f"Unique Vehicles: {summary['unique_vehicles']:,}\n")
            f.write(f"Peak Hour: {summary['peak_hour']}:00\n")
            f.write(f"Peak Day: {summary['peak_day']}\n")
            f.write(f"Avg Dwell Time: {summary['avg_dwell_minutes']:.1f} minutes\n\n")
            
            # Analytics summary
            f.write("ANALYTICS RESULTS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Hotspots Detected: {self.results['hotspots_count']}\n")
            f.write(f"Top Hotspot Impact Score: {self.results['top_hotspot_score']:.2f}\n")
            f.write(f"Average Hotspot Density: {self.results['avg_hotspot_density']:.2f} violations/km²\n\n")
            
            # Top recommendations
            f.write("TOP ENFORCEMENT RECOMMENDATIONS\n")
            f.write("-" * 80 + "\n")
            for idx, row in self.recommendations_df.head(10).iterrows():
                f.write(f"\n{idx+1}. {row['address']}\n")
                f.write(f"   Violations: {row['violation_count']}\n")
                f.write(f"   Impact Score: {row['impact_score']:.2f}\n")
                f.write(f"   Strategy: {row['enforcement_strategy']}\n")
                f.write(f"   Recommendation: {row['recommendation']}\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("END OF REPORT\n")
            f.write("=" * 80 + "\n")
    
    def _write_json_results(self, filepath: Path) -> None:
        """Write results as JSON."""
        results = {
            'execution_timestamp': datetime.now().isoformat(),
            'data_summary': self.results.get('data_summary', {}),
            'analytics_results': {
                'hotspots_detected': self.results['hotspots_count'],
                'top_impact_score': self.results['top_hotspot_score'],
                'avg_density': self.results['avg_hotspot_density']
            },
            'output_files': {
                'database': str(self.output_dir / "parking_intelligence.db"),
                'hotspots': str(self.output_dir / "hotspots.csv"),
                'impact_analysis': str(self.output_dir / "impact_analysis.csv"),
                'recommendations': str(self.output_dir / "enforcement_recommendations.csv"),
                'executive_summary': str(self.output_dir / "EXECUTIVE_SUMMARY.txt")
            }
        }
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
    
    def _print_summary(self) -> None:
        """Print final summary to console."""
        logger.info("\n" + "=" * 80)
        logger.info("EXECUTION SUMMARY")
        logger.info("=" * 80)
        
        logger.info(f"\n✓ Data Processing:")
        logger.info(f"  - Violations processed: {self.results['data_summary']['total_violations']:,}")
        logger.info(f"  - Locations identified: {self.results['data_summary']['unique_locations']:,}")
        
        logger.info(f"\n✓ Analytics:")
        logger.info(f"  - Hotspots detected: {self.results['hotspots_count']}")
        logger.info(f"  - Top impact score: {self.results['top_hotspot_score']:.2f}")
        
        logger.info(f"\n✓ Output Files:")
        logger.info(f"  - Database: {self.output_dir / 'parking_intelligence.db'}")
        logger.info(f"  - Hotspots: {self.output_dir / 'hotspots.csv'}")
        logger.info(f"  - Recommendations: {self.output_dir / 'enforcement_recommendations.csv'}")
        logger.info(f"  - Summary: {self.output_dir / 'EXECUTIVE_SUMMARY.txt'}")
        
        logger.info(f"\n✓ Next Steps:")
        logger.info(f"  1. Review enforcement_recommendations.csv for top priority zones")
        logger.info(f"  2. Run dashboard: streamlit run 3_dashboard.py")
        logger.info(f"  3. Deploy enforcement operations in identified hotspots")
        
        logger.info("\n" + "=" * 80)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Parking Intelligence System - Complete Pipeline Execution',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py path/to/data.csv
  python main.py path/to/data.csv --output results/
  python main.py path/to/data.csv --output results/ --log-level DEBUG
        """
    )
    
    parser.add_argument(
        'input_csv',
        help='Path to input parking violations CSV file'
    )
    parser.add_argument(
        '--output',
        default='processed_data',
        help='Output directory for processed data (default: processed_data)'
    )
    parser.add_argument(
        '--log-level',
        default='INFO',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help='Logging level (default: INFO)'
    )
    
    args = parser.parse_args()
    
    # Validate input file
    if not Path(args.input_csv).exists():
        logger.error(f"Input file not found: {args.input_csv}")
        sys.exit(1)
    
    # Run pipeline
    pipeline = ParkingIntelligencePipeline(args.input_csv, args.output)
    pipeline.run_complete_pipeline()


if __name__ == "__main__":
    main()
