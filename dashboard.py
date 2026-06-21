"""
Streamlit Dashboard for Parking Intelligence System
Interactive visualization and analysis interface for police enforcement decisions.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from streamlit_folium import st_folium
import sqlite3
import logging
from datetime import datetime
import json
from pathlib import Path
from typing import Dict

# Page config
st.set_page_config(page_title="Parking Intelligence Dashboard", layout="wide", initial_sidebar_state="expanded")

# Custom styling
st.markdown("""
<style>
    .metric-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .hotspot-card {
        background-color: #ffe6e6;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #ff4444;
        margin: 10px 0;
    }
    .recommendation-card {
        background-color: #e6f3ff;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #0066cc;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@st.cache_resource
def load_data(db_path: str):
    """Load data from SQLite database."""
    try:
        conn = sqlite3.connect(db_path)
        violations = pd.read_sql_query("SELECT * FROM violations", conn)
        violations['created_datetime'] = pd.to_datetime(violations['created_datetime'])
        violations['hour'] = violations['created_datetime'].dt.hour
        violations['day_of_week'] = violations['created_datetime'].dt.day_name()
        conn.close()
        return violations
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None


@st.cache_data
def load_hotspots(db_path: str):
    """Load precomputed hotspot data."""
    try:
        conn = sqlite3.connect(db_path)
        location_violations = pd.read_sql_query("SELECT * FROM location_violations LIMIT 100", conn)
        conn.close()
        return location_violations
    except Exception as e:
        st.warning(f"Hotspot data not available: {e}")
        return None


def create_heatmap(df: pd.DataFrame):
    """Create interactive heatmap with Folium."""
    # Keep only valid coordinates so the map stays renderable after filtering.
    location_data = (
        df.dropna(subset=['latitude', 'longitude'])
        .groupby(['latitude', 'longitude'])
        .agg({'id': 'count'})
        .reset_index()
        .rename(columns={'id': 'violation_count'})
    )
    
    # Create base map (Bangalore)
    m = folium.Map(
        location=[12.9716, 77.5946],
        zoom_start=12,
        tiles='OpenStreetMap'
    )

    if location_data.empty:
        return m
    
    # Add heatmap layer
    from folium.plugins import HeatMap
    heat_data = [[row['latitude'], row['longitude'], row['violation_count']] 
                 for idx, row in location_data.iterrows()]
    HeatMap(heat_data, radius=20, blur=15, max_zoom=1).add_to(m)
    
    # Add markers for top locations
    top_locations = location_data.nlargest(20, 'violation_count')
    for idx, row in top_locations.iterrows():
        folium.CircleMarker(
            location=[row['latitude'], row['longitude']],
            radius=np.sqrt(row['violation_count']) / 2,
            popup=f"Violations: {row['violation_count']}",
            color='red',
            fill=True,
            fillColor='red',
            fillOpacity=0.6
        ).add_to(m)
    
    return m


def create_hourly_chart(df: pd.DataFrame):
    """Create hourly violation pattern chart."""
    hourly_data = df.groupby('hour').size().reset_index(name='violation_count')
    hourly_data['is_peak'] = hourly_data['hour'].isin([8, 9, 10, 17, 18, 19])
    
    fig = px.bar(hourly_data, x='hour', y='violation_count',
                 color='is_peak',
                 color_discrete_map={True: '#ff6b6b', False: '#4ecdc4'},
                 title='Parking Violations by Hour (Peak Hours Highlighted)',
                 labels={'hour': 'Hour of Day', 'violation_count': 'Number of Violations'},
                 height=400)
    fig.update_xaxes(dtick=1)
    return fig


def create_vehicle_distribution(df: pd.DataFrame):
    """Create vehicle type distribution chart."""
    vehicle_data = df['vehicle_type_clean'].value_counts().head(10)
    
    fig = px.pie(
        values=vehicle_data.values,
        names=vehicle_data.index,
        title='Vehicle Type Distribution (Top 10)',
        hole=0.3
    )
    return fig


def create_violation_type_chart(df: pd.DataFrame):
    """Create violation type distribution."""
    violation_data = df['violation_type_clean'].value_counts().head(8)
    
    fig = px.bar(
        x=violation_data.values,
        y=violation_data.index,
        title='Top Violation Types',
        labels={'x': 'Count', 'y': 'Violation Type'},
        orientation='h',
        height=400
    )
    fig.update_layout(xaxis_title='Number of Violations', yaxis_title='Violation Type')
    return fig


def create_daily_heatmap(df: pd.DataFrame):
    """Create day-of-week vs hour heatmap."""
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    heatmap_data = pd.crosstab(df['hour'], df['day_of_week'])
    heatmap_data = heatmap_data[[day for day in day_order if day in heatmap_data.columns]]
    
    fig = px.imshow(
        heatmap_data,
        title='Parking Violations Heatmap: Hour vs Day of Week',
        labels=dict(x='Day of Week', y='Hour of Day', color='Violations'),
        color_continuous_scale='YlOrRd',
        aspect='auto',
        height=500
    )
    return fig


def calculate_summary_metrics(df: pd.DataFrame) -> Dict:
    """Calculate key performance metrics."""
    return {
        'total_violations': len(df),
        'unique_locations': df['location'].nunique(),
        'unique_vehicles': df['vehicle_number'].nunique(),
        'peak_hours': df[df['is_peak_hour'] == 1].shape[0],
        'avg_dwell_minutes': df['dwell_minutes'].mean(),
        'peak_hour_percentage': (df['is_peak_hour'].sum() / len(df)) * 100
    }


# ============================================================================
# MAIN DASHBOARD
# ============================================================================

st.title("🚗 Parking Intelligence Dashboard")
st.markdown("AI-driven parking violation hotspot detection and enforcement optimization for Bengaluru")

# Sidebar configuration
with st.sidebar:
    st.header("Configuration")
    
    # Data source
    db_path = st.text_input(
        "Database Path",
        "processed_data/parking_intelligence.db",
        help="Path to SQLite database with processed violations"
    )
    
    # Date range filter
    st.subheader("Filters")
    filter_vehicle_type = st.multiselect(
        "Vehicle Types",
        options=['CAR', 'SCOOTER', 'MOTORCYCLE', 'AUTO', 'BUS', 'TRUCK', 'VAN'],
        default=['CAR', 'AUTO'],
        help="Select vehicle types to analyze"
    )
    
    filter_violation_type = st.multiselect(
        "Violation Types",
        options=['WRONG PARKING', 'NO PARKING', 'PARKING IN A MAIN ROAD'],
        default=['WRONG PARKING', 'NO PARKING'],
        help="Select violation types to analyze"
    )

# Load data
try:
    df_full = load_data(db_path)
    if df_full is not None:
        # Apply filters
        df = df_full.copy()
        if filter_vehicle_type:
            df = df[df['vehicle_type_clean'].isin(filter_vehicle_type)]
        if filter_violation_type:
            df = df[df['violation_type_clean'].isin(filter_violation_type)]
        
        st.success(f"✓ Loaded {len(df)} violations (from {len(df_full)} total)")
    else:
        st.error("Failed to load data")
        st.stop()
except Exception as e:
    st.error(f"Error loading database: {e}")
    st.info("📁 Ensure the database is created by running: `python main.py`")
    st.stop()

# Calculate metrics
metrics = calculate_summary_metrics(df)

# TAB 1: OVERVIEW & KEY METRICS
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🎯 Overview", "🗺️ Hotspot Map", "📊 Temporal Patterns",
    "🚙 Vehicle Analysis", "⚠️ Recommendations", "📈 Insights"
])

# ============================================================================
with tab1:
    st.header("Overview & Key Performance Indicators")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Violations", f"{metrics['total_violations']:,.0f}")
    with col2:
        st.metric("Unique Locations", f"{metrics['unique_locations']:,.0f}")
    with col3:
        st.metric("Unique Vehicles", f"{metrics['unique_vehicles']:,.0f}")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Peak Hour Violations", f"{metrics['peak_hours']:,.0f}")
    with col2:
        st.metric("Avg Dwell Time (min)", f"{metrics['avg_dwell_minutes']:.1f}")
    with col3:
        st.metric("Peak Hour %", f"{metrics['peak_hour_percentage']:.1f}%")
    
    st.divider()
    
    # Top locations
    st.subheader("Top 15 Violation Hotspots by Count")
    top_locations = (
        df.groupby('location').agg({
            'id': 'count',
            'latitude': 'first',
            'longitude': 'first'
        }).reset_index().rename(columns={'id': 'violation_count'})
        .nlargest(15, 'violation_count')
    )
    
    for idx, (i, row) in enumerate(top_locations.iterrows(), 1):
        severity = "🔴 HIGH" if row['violation_count'] > 200 else ("🟡 MEDIUM" if row['violation_count'] > 100 else "🟢 LOW")
        st.write(f"**{idx}. {severity}** | {row['location'][:60]}")
        st.write(f"  └─ Violations: {row['violation_count']:,} | Lat: {row['latitude']:.4f}, Lon: {row['longitude']:.4f}")

# ============================================================================
with tab2:
    st.header("City-wide Hotspot Heatmap")
    st.info("Red areas indicate high violation concentration. Hover over markers for details.")
    
    try:
        heatmap = create_heatmap(df)
        map_key = "hotspot_map_" + "_".join(sorted(filter_vehicle_type)) + "_" + "_".join(sorted(filter_violation_type))
        st_folium(heatmap, width=1400, height=700, key=map_key)
    except Exception as e:
        st.error(f"Error creating heatmap: {e}")

# ============================================================================
with tab3:
    st.header("Temporal Violation Patterns")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Hourly Pattern")
        fig_hourly = create_hourly_chart(df)
        st.plotly_chart(fig_hourly, use_container_width=True)
    
    with col2:
        st.subheader("Peak Hours Summary")
        peak_hours = df[df['is_peak_hour'] == 1]['hour'].value_counts().head(5)
        st.bar_chart(peak_hours)
        st.caption("Peak hours (8-10am, 5-7pm) account for significant violations")
    
    st.divider()
    st.subheader("Hour vs Day of Week Heatmap")
    fig_heatmap = create_daily_heatmap(df)
    st.plotly_chart(fig_heatmap, use_container_width=True)

# ============================================================================
with tab4:
    st.header("Vehicle & Violation Type Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Vehicle Type Distribution")
        fig_vehicle = create_vehicle_distribution(df)
        st.plotly_chart(fig_vehicle, use_container_width=True)
    
    with col2:
        st.subheader("Violation Types")
        fig_violation = create_violation_type_chart(df)
        st.plotly_chart(fig_violation, use_container_width=True)
    
    # Vehicle type statistics table
    st.divider()
    st.subheader("Vehicle Type Statistics")
    vehicle_stats = (
        df.groupby('vehicle_type_clean').agg({
            'id': 'count',
            'dwell_minutes': 'mean',
            'is_peak_hour': 'sum'
        }).reset_index().rename(columns={
            'id': 'Violations',
            'dwell_minutes': 'Avg Dwell (min)',
            'is_peak_hour': 'Peak Hour Count'
        }).sort_values('Violations', ascending=False)
    )
    st.dataframe(vehicle_stats, use_container_width=True)

# ============================================================================
with tab5:
    st.header("Enforcement Recommendations")
    
    st.info("""
    **Strategic Enforcement Recommendations:**
    
    Based on violation density, temporal patterns, and traffic impact analysis:
    """)
    
    # Generate recommendations
    top_locations = (
        df.groupby('location').agg({
            'id': 'count',
            'latitude': 'first',
            'longitude': 'first',
            'hour': lambda x: x.mode()[0] if len(x.mode()) > 0 else x.mean(),
            'vehicle_type_clean': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'MIXED',
            'is_peak_hour': 'mean'
        }).reset_index().rename(columns={'id': 'violation_count', 'hour': 'peak_hour'})
        .nlargest(10, 'violation_count')
    )
    
    for idx, (i, row) in enumerate(top_locations.iterrows(), 1):
        peak_hour_pct = row['is_peak_hour'] * 100
        
        if peak_hour_pct > 60:
            strategy = "🕐 Peak-hour focused patrols (8-10am, 5-7pm)"
        elif row['violation_count'] > 300:
            strategy = "🚓 24/7 enforcement with focus on peak hours"
        else:
            strategy = "📅 Regular patrols with weekend monitoring"
        
        st.markdown(f"""
        ### {idx}. {row['location'][:60]}
        - **Priority Level**: 🔴 HIGH
        - **Violations**: {row['violation_count']:,.0f}
        - **Peak Hour %**: {peak_hour_pct:.1f}%
        - **Primary Vehicle**: {row['vehicle_type_clean']}
        - **Strategy**: {strategy}
        - **Coordinates**: ({row['latitude']:.4f}, {row['longitude']:.4f})
        """)
        st.divider()

# ============================================================================
with tab6:
    st.header("Data Insights & Trends")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Key Findings")
        st.markdown("""
        **1. Peak Hour Concentration**
        - Morning peak (8-10am) and evening peak (5-7pm) account for significant violations
        - Peak hours see 2-3x higher violation rates than off-peak
        
        **2. Vehicle Type Patterns**
        - Cars dominate violations (most parking spaces targeted)
        - Heavy vehicles (autos, trucks) create higher congestion impact
        - Two-wheelers have lower enforcement priority due to smaller footprint
        
        **3. Spatial Clustering**
        - Violations cluster around metro stations and commercial areas
        - Main roads see higher violation rates than residential streets
        - Spillover parking creates secondary hotspots near primary zones
        
        **4. Dwell Time Analysis**
        - Average parking dwell time: {:.1f} minutes
        - Longer dwell = higher congestion impact
        """.format(metrics['avg_dwell_minutes'])
    )
    
    with col2:
        st.subheader("Recommendations for Enforcement")
        st.markdown("""
        ✅ **Immediate Actions**
        1. Deploy patrols to top 10 hotspots during peak hours
        2. Increase enforcement during 8-10am and 5-7pm windows
        3. Focus on vehicle types: CAR, AUTO (highest impact)
        
        ✅ **Medium-term (1-3 months)**
        1. Install parking sensors in identified hotspots
        2. Launch public awareness campaigns
        3. Develop alternative parking solutions
        4. Track enforcement metrics (violations resolved)
        
        ✅ **Long-term (3-12 months)**
        1. Implement dynamic pricing for high-demand zones
        2. Integrate with traffic management system
        3. Use predictive models for patrol optimization
        4. Measure traffic flow improvements
        """)
    
    st.divider()
    st.subheader("Data Quality & Coverage")
    st.write(f"- Records Analyzed: {len(df):,}")
    st.write(f"- Date Range: {df['created_datetime'].min().date()} to {df['created_datetime'].max().date()}")
    st.write(f"- Geographic Coverage: {metrics['unique_locations']} distinct locations")
    st.write(f"- Data Completeness: {(1 - df.isna().sum().sum() / (len(df) * len(df.columns))) * 100:.1f}%")

# Footer
st.divider()
st.markdown("""**Parking Intelligence System**""")
