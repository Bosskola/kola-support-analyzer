"""
Dashboard Generator Module for Customer Support AI System.

This module creates interactive dashboards and trend analysis reports
from the analyzed ticket data. It generates HTML reports with charts,
metrics, and actionable insights.

Author: Customer Support AI Team
Version: 1.0.0
"""

import logging
from typing import List, Dict, Any, Tuple, Optional
from datetime import datetime, timedelta
from pathlib import Path
import json

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import config, OUTPUT_DIR


# =============================================================================
# LOGGING SETUP
# =============================================================================

logger = logging.getLogger(__name__)


# =============================================================================
# TREND ANALYZER
# =============================================================================

class TrendAnalyzer:
    """
    Analyzes trends in customer support ticket data.
    
    Computes time-series metrics, identifies patterns, and generates
    trend insights for the dashboard.
    """
    
    def __init__(self):
        """Initialize the trend analyzer."""
        self.dashboard_config = config.dashboard
        logger.info("Initialized TrendAnalyzer")
    
    def analyze(
        self,
        df: pd.DataFrame,
        date_column: str = "created_at",
        sentiment_column: str = "sentiment_score",
        urgency_column: str = "urgency_score",
        category_column: str = "category",
        window_days: int = 7
    ) -> Dict[str, Any]:
        """
        Perform comprehensive trend analysis.
        
        Args:
            df: DataFrame with analyzed ticket data
            date_column: Column containing dates
            sentiment_column: Column containing sentiment scores
            urgency_column: Column containing urgency scores
            category_column: Column containing categories
            window_days: Rolling window size in days
            
        Returns:
            Dictionary containing trend analysis results
        """
        logger.info("Starting trend analysis...")
        
        # Ensure date column is datetime
        df[date_column] = pd.to_datetime(df[date_column], errors='coerce')
        df = df.dropna(subset=[date_column])
        
        # Daily aggregations
        daily_metrics = self._compute_daily_metrics(
            df, date_column, sentiment_column, urgency_column
        )
        
        # Rolling averages
        rolling_metrics = self._compute_rolling_metrics(
            daily_metrics, window_days
        )
        
        # Trend detection
        trends = self._detect_trends(daily_metrics, rolling_metrics)
        
        # Category trends
        category_trends = self._analyze_category_trends(
            df, date_column, category_column
        )
        
        # Urgency trends
        urgency_trends = self._analyze_urgency_trends(
            df, date_column, urgency_column
        )
        
        # Sentiment trends
        sentiment_trends = self._analyze_sentiment_trends(
            df, date_column, sentiment_column
        )
        
        # Churn risk trends
        churn_trends = self._analyze_churn_trends(df, date_column)
        
        return {
            "daily_metrics": daily_metrics,
            "rolling_metrics": rolling_metrics,
            "trends": trends,
            "category_trends": category_trends,
            "urgency_trends": urgency_trends,
            "sentiment_trends": sentiment_trends,
            "churn_trends": churn_trends,
            "analysis_date": datetime.now().isoformat(),
            "date_range": {
                "start": df[date_column].min().isoformat() if len(df) > 0 else None,
                "end": df[date_column].max().isoformat() if len(df) > 0 else None
            }
        }
    
    def _compute_daily_metrics(
        self,
        df: pd.DataFrame,
        date_column: str,
        sentiment_column: str,
        urgency_column: str
    ) -> pd.DataFrame:
        """
        Compute daily aggregated metrics.
        
        Args:
            df: Input DataFrame
            date_column: Date column name
            sentiment_column: Sentiment column name
            urgency_column: Urgency column name
            
        Returns:
            DataFrame with daily metrics
        """
        # Add date column (without time)
        df = df.copy()
        df['date'] = df[date_column].dt.date
        
        # Aggregate by date
        daily = df.groupby('date').agg({
            'ticket_id': 'count',
            sentiment_column: 'mean',
            urgency_column: 'mean'
        }).reset_index()
        
        daily.columns = ['date', 'ticket_count', 'avg_sentiment', 'avg_urgency']
        daily['date'] = pd.to_datetime(daily['date'])
        
        # Fill missing dates
        if len(daily) > 0:
            date_range = pd.date_range(
                start=daily['date'].min(),
                end=daily['date'].max(),
                freq='D'
            )
            daily = daily.set_index('date').reindex(date_range).fillna(0).reset_index()
            daily.columns = ['date', 'ticket_count', 'avg_sentiment', 'avg_urgency']
        
        return daily
    
    def _compute_rolling_metrics(
        self,
        daily_metrics: pd.DataFrame,
        window_days: int
    ) -> pd.DataFrame:
        """
        Compute rolling average metrics.
        
        Args:
            daily_metrics: Daily metrics DataFrame
            window_days: Rolling window size
            
        Returns:
            DataFrame with rolling metrics
        """
        rolling = daily_metrics.copy()
        
        rolling['ticket_count_ma'] = rolling['ticket_count'].rolling(
            window=window_days, min_periods=1
        ).mean()
        
        rolling['sentiment_ma'] = rolling['avg_sentiment'].rolling(
            window=window_days, min_periods=1
        ).mean()
        
        rolling['urgency_ma'] = rolling['avg_urgency'].rolling(
            window=window_days, min_periods=1
        ).mean()
        
        return rolling
    
    def _detect_trends(
        self,
        daily_metrics: pd.DataFrame,
        rolling_metrics: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Detect overall trends in the data.
        
        Args:
            daily_metrics: Daily metrics DataFrame
            rolling_metrics: Rolling metrics DataFrame
            
        Returns:
            Dictionary of trend indicators
        """
        trends = {}
        
        if len(rolling_metrics) < 2:
            return {
                "ticket_volume": "stable",
                "sentiment": "stable",
                "urgency": "stable"
            }
        
        # Ticket volume trend
        recent_tickets = rolling_metrics['ticket_count'].tail(7).mean()
        previous_tickets = rolling_metrics['ticket_count'].head(7).mean()
        
        if previous_tickets > 0:
            ticket_change = (recent_tickets - previous_tickets) / previous_tickets
            if ticket_change > 0.1:
                trends["ticket_volume"] = "increasing"
                trends["ticket_volume_change"] = f"+{ticket_change:.1%}"
            elif ticket_change < -0.1:
                trends["ticket_volume"] = "decreasing"
                trends["ticket_volume_change"] = f"{ticket_change:.1%}"
            else:
                trends["ticket_volume"] = "stable"
                trends["ticket_volume_change"] = f"{ticket_change:.1%}"
        
        # Sentiment trend
        recent_sentiment = rolling_metrics['avg_sentiment'].tail(7).mean()
        previous_sentiment = rolling_metrics['avg_sentiment'].head(7).mean()
        
        sentiment_change = recent_sentiment - previous_sentiment
        if sentiment_change > 0.1:
            trends["sentiment"] = "improving"
        elif sentiment_change < -0.1:
            trends["sentiment"] = "declining"
        else:
            trends["sentiment"] = "stable"
        trends["sentiment_change"] = sentiment_change
        
        # Urgency trend
        recent_urgency = rolling_metrics['avg_urgency'].tail(7).mean()
        previous_urgency = rolling_metrics['avg_urgency'].head(7).mean()
        
        urgency_change = recent_urgency - previous_urgency
        if urgency_change > 0.05:
            trends["urgency"] = "increasing"
        elif urgency_change < -0.05:
            trends["urgency"] = "decreasing"
        else:
            trends["urgency"] = "stable"
        trends["urgency_change"] = urgency_change
        
        return trends
    
    def _analyze_category_trends(
        self,
        df: pd.DataFrame,
        date_column: str,
        category_column: str
    ) -> Dict[str, Any]:
        """
        Analyze trends by category.
        
        Args:
            df: Input DataFrame
            date_column: Date column name
            category_column: Category column name
            
        Returns:
            Category trend analysis
        """
        if category_column not in df.columns:
            return {}
        
        df = df.copy()
        df['date'] = df[date_column].dt.date
        
        # Category distribution over time
        category_daily = df.groupby(['date', category_column]).size().unstack(fill_value=0)
        
        # Top categories
        category_counts = df[category_column].value_counts().to_dict()
        
        # Recent vs previous comparison
        if len(category_daily) > 7:
            recent = category_daily.tail(7).sum()
            previous = category_daily.head(7).sum()
            
            changes = {}
            for cat in category_counts.keys():
                if cat in recent.index and cat in previous.index:
                    prev_val = previous[cat] if previous[cat] > 0 else 1
                    changes[cat] = (recent[cat] - previous[cat]) / prev_val
                else:
                    changes[cat] = 0
        else:
            changes = {cat: 0 for cat in category_counts.keys()}
        
        return {
            "distribution": category_counts,
            "changes": changes,
            "time_series": category_daily.to_dict() if len(category_daily) > 0 else {}
        }
    
    def _analyze_urgency_trends(
        self,
        df: pd.DataFrame,
        date_column: str,
        urgency_column: str
    ) -> Dict[str, Any]:
        """
        Analyze urgency trends over time.
        
        Args:
            df: Input DataFrame
            date_column: Date column name
            urgency_column: Urgency column name
            
        Returns:
            Urgency trend analysis
        """
        if "urgency_level" not in df.columns:
            return {}
        
        df = df.copy()
        df['date'] = df[date_column].dt.date
        
        # Urgency distribution over time
        urgency_daily = df.groupby(['date', 'urgency_level']).size().unstack(fill_value=0)
        
        # Current distribution
        urgency_dist = df['urgency_level'].value_counts().to_dict()
        
        # Critical ticket trend
        critical_col = 'Critical' if 'Critical' in urgency_daily.columns else None
        if critical_col:
            critical_trend = urgency_daily[critical_col].tolist()
        else:
            critical_trend = []
        
        return {
            "distribution": urgency_dist,
            "critical_trend": critical_trend,
            "time_series": urgency_daily.to_dict() if len(urgency_daily) > 0 else {}
        }
    
    def _analyze_sentiment_trends(
        self,
        df: pd.DataFrame,
        date_column: str,
        sentiment_column: str
    ) -> Dict[str, Any]:
        """
        Analyze sentiment trends over time.
        
        Args:
            df: Input DataFrame
            date_column: Date column name
            sentiment_column: Sentiment column name
            
        Returns:
            Sentiment trend analysis
        """
        if "sentiment_label" not in df.columns:
            return {}
        
        df = df.copy()
        df['date'] = df[date_column].dt.date
        
        # Sentiment distribution over time
        sentiment_daily = df.groupby(['date', 'sentiment_label']).size().unstack(fill_value=0)
        
        # Current distribution
        sentiment_dist = df['sentiment_label'].value_counts().to_dict()
        
        # Negative sentiment trend
        neg_cols = ['Very Negative', 'Negative']
        negative_daily = sentiment_daily[[c for c in neg_cols if c in sentiment_daily.columns]].sum(axis=1)
        
        return {
            "distribution": sentiment_dist,
            "negative_trend": negative_daily.tolist(),
            "time_series": sentiment_daily.to_dict() if len(sentiment_daily) > 0 else {}
        }
    
    def _analyze_churn_trends(
        self,
        df: pd.DataFrame,
        date_column: str
    ) -> Dict[str, Any]:
        """
        Analyze churn risk trends.
        
        Args:
            df: Input DataFrame
            date_column: Date column name
            
        Returns:
            Churn risk trend analysis
        """
        if "customer_risk_level" not in df.columns:
            return {}
        
        df = df.copy()
        df['date'] = df[date_column].dt.date
        
        # Risk distribution
        risk_dist = df['customer_risk_level'].value_counts().to_dict()
        
        # At-risk customer count
        at_risk = df[df['customer_risk_level'].isin(['Very High', 'High'])]
        at_risk_count = at_risk['customer_id'].nunique() if 'customer_id' in df.columns else len(at_risk)
        
        return {
            "distribution": risk_dist,
            "at_risk_count": at_risk_count,
            "at_risk_percentage": (at_risk_count / df['customer_id'].nunique() * 100) if 'customer_id' in df.columns else 0
        }


# =============================================================================
# DASHBOARD GENERATOR
# =============================================================================

class DashboardGenerator:
    """
    Generates interactive HTML dashboards from analysis results.
    
    Creates comprehensive reports with charts, metrics, and insights
    for stakeholders.
    """
    
    def __init__(self, output_dir: Path = None):
        """
        Initialize the dashboard generator.
        
        Args:
            output_dir: Directory for output files
        """
        self.output_dir = output_dir or OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.trend_analyzer = TrendAnalyzer()
        logger.info(f"Initialized DashboardGenerator with output: {self.output_dir}")
    
    def generate(
        self,
        df: pd.DataFrame,
        analysis_results: Dict[str, Any],
        output_filename: str = "dashboard_report.html"
    ) -> Path:
        """
        Generate complete dashboard report.
        
        Args:
            df: Analyzed ticket DataFrame
            analysis_results: Dictionary of analysis results
            output_filename: Output HTML filename
            
        Returns:
            Path to generated dashboard file
        """
        logger.info("Generating dashboard report...")
        
        # Perform trend analysis
        trend_results = self.trend_analyzer.analyze(df)
        
        # Calculate summary metrics
        summary_metrics = self._calculate_summary_metrics(df, analysis_results)
        
        # Generate HTML report
        html_content = self._generate_html(
            df, 
            analysis_results, 
            trend_results, 
            summary_metrics
        )
        
        # Save to file
        output_path = self.output_dir / output_filename
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        logger.info(f"Dashboard generated: {output_path}")
        return output_path
    
    def _calculate_summary_metrics(
        self,
        df: pd.DataFrame,
        analysis_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Calculate summary metrics for the dashboard.
        
        Args:
            df: Analyzed DataFrame
            analysis_results: Analysis results dictionary
            
        Returns:
            Dictionary of summary metrics
        """
        metrics = {
            "total_tickets": len(df),
            "unique_customers": df['customer_id'].nunique() if 'customer_id' in df.columns else 0,
            "date_range_days": 0,
            "avg_sentiment": 0.0,
            "at_risk_customers": 0,
            "critical_tickets": 0,
            "top_category": "N/A",
            "avg_response_time": 0.0
        }
        
        # Date range
        if 'created_at' in df.columns:
            dates = pd.to_datetime(df['created_at'], errors='coerce')
            if not dates.isna().all():
                metrics['date_range_days'] = (dates.max() - dates.min()).days + 1
        
        # Sentiment
        if 'sentiment_score' in df.columns:
            metrics['avg_sentiment'] = float(df['sentiment_score'].mean())
        
        # At-risk customers
        if 'customer_risk_level' in df.columns:
            at_risk = df[df['customer_risk_level'].isin(['Very High', 'High'])]
            metrics['at_risk_customers'] = at_risk['customer_id'].nunique() if 'customer_id' in df.columns else len(at_risk)
        
        # Critical tickets
        if 'urgency_level' in df.columns:
            metrics['critical_tickets'] = int((df['urgency_level'] == 'Critical').sum())
        
        # Top category
        if 'category' in df.columns:
            top_cat = df['category'].value_counts()
            if len(top_cat) > 0:
                metrics['top_category'] = top_cat.index[0]
        
        # Response time
        if 'response_time_hours' in df.columns:
            metrics['avg_response_time'] = float(df['response_time_hours'].mean())
        
        return metrics
    
    def _generate_html(
        self,
        df: pd.DataFrame,
        analysis_results: Dict[str, Any],
        trend_results: Dict[str, Any],
        summary_metrics: Dict[str, Any]
    ) -> str:
        """
        Generate HTML content for the dashboard.
        
        Args:
            df: Analyzed DataFrame
            analysis_results: Analysis results
            trend_results: Trend analysis results
            summary_metrics: Summary metrics
            
        Returns:
            HTML string
        """
        # Generate chart data as JSON
        chart_data = self._prepare_chart_data(df, trend_results)
        
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Customer Support AI Dashboard</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: #e4e4e4;
            min-height: 100vh;
        }}
        .header {{
            background: rgba(255,255,255,0.05);
            padding: 20px 40px;
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }}
        .header h1 {{
            font-size: 28px;
            font-weight: 600;
            color: #fff;
        }}
        .header .subtitle {{
            color: #888;
            margin-top: 5px;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            padding: 30px;
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        .metric-card {{
            background: rgba(255,255,255,0.05);
            border-radius: 12px;
            padding: 25px;
            border: 1px solid rgba(255,255,255,0.1);
        }}
        .metric-card h3 {{
            font-size: 14px;
            color: #888;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 10px;
        }}
        .metric-card .value {{
            font-size: 36px;
            font-weight: 700;
            color: #fff;
        }}
        .metric-card .change {{
            font-size: 14px;
            margin-top: 8px;
        }}
        .metric-card .change.positive {{ color: #22c55e; }}
        .metric-card .change.negative {{ color: #ef4444; }}
        .metric-card .change.warning {{ color: #f59e0b; }}
        .charts-grid {{
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 20px;
            margin-bottom: 30px;
        }}
        .chart-card {{
            background: rgba(255,255,255,0.05);
            border-radius: 12px;
            padding: 25px;
            border: 1px solid rgba(255,255,255,0.1);
        }}
        .chart-card h3 {{
            font-size: 16px;
            margin-bottom: 20px;
            color: #fff;
        }}
        .chart-container {{
            position: relative;
            height: 300px;
        }}
        .section {{
            background: rgba(255,255,255,0.05);
            border-radius: 12px;
            padding: 25px;
            border: 1px solid rgba(255,255,255,0.1);
            margin-bottom: 30px;
        }}
        .section h2 {{
            font-size: 20px;
            margin-bottom: 20px;
            color: #fff;
        }}
        .insights-list {{
            list-style: none;
        }}
        .insights-list li {{
            padding: 15px;
            background: rgba(255,255,255,0.03);
            border-radius: 8px;
            margin-bottom: 10px;
            border-left: 3px solid #3b82f6;
        }}
        .insights-list li.critical {{
            border-left-color: #ef4444;
        }}
        .insights-list li.warning {{
            border-left-color: #f59e0b;
        }}
        .insights-list li.success {{
            border-left-color: #22c55e;
        }}
        .table-container {{
            overflow-x: auto;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
        }}
        th, td {{
            padding: 12px 15px;
            text-align: left;
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }}
        th {{
            background: rgba(255,255,255,0.05);
            font-weight: 600;
            color: #888;
            text-transform: uppercase;
            font-size: 12px;
            letter-spacing: 1px;
        }}
        td {{
            color: #e4e4e4;
        }}
        tr:hover {{
            background: rgba(255,255,255,0.03);
        }}
        .badge {{
            display: inline-block;
            padding: 4px 10px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 600;
        }}
        .badge-critical {{ background: #dc2626; color: white; }}
        .badge-high {{ background: #ea580c; color: white; }}
        .badge-medium {{ background: #ca8a04; color: white; }}
        .badge-low {{ background: #16a34a; color: white; }}
        .footer {{
            text-align: center;
            padding: 30px;
            color: #666;
            font-size: 14px;
        }}
        @media (max-width: 768px) {{
            .charts-grid {{
                grid-template-columns: 1fr;
            }}
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🎯 Customer Support AI Dashboard</h1>
        <p class="subtitle">Generated on {datetime.now().strftime("%B %d, %Y at %H:%M")}</p>
    </div>
    
    <div class="container">
        <!-- Summary Metrics -->
        <div class="metrics-grid">
            <div class="metric-card">
                <h3>Total Tickets</h3>
                <div class="value">{summary_metrics['total_tickets']:,}</div>
                <div class="change">{summary_metrics['date_range_days']} days analyzed</div>
            </div>
            <div class="metric-card">
                <h3>Unique Customers</h3>
                <div class="value">{summary_metrics['unique_customers']:,}</div>
                <div class="change">Avg {summary_metrics['total_tickets']/max(summary_metrics['unique_customers'],1):.1f} tickets/customer</div>
            </div>
            <div class="metric-card">
                <h3>Average Sentiment</h3>
                <div class="value">{summary_metrics['avg_sentiment']:.2f}</div>
                <div class="change {'negative' if summary_metrics['avg_sentiment'] < 0 else 'positive'}">
                    {'Negative trend' if summary_metrics['avg_sentiment'] < 0 else 'Positive trend'}
                </div>
            </div>
            <div class="metric-card">
                <h3>At-Risk Customers</h3>
                <div class="value">{summary_metrics['at_risk_customers']}</div>
                <div class="change warning">Requires immediate attention</div>
            </div>
            <div class="metric-card">
                <h3>Critical Tickets</h3>
                <div class="value">{summary_metrics['critical_tickets']}</div>
                <div class="change {'negative' if summary_metrics['critical_tickets'] > 10 else ''}">
                    {summary_metrics['critical_tickets']/max(summary_metrics['total_tickets'],1)*100:.1f}% of total
                </div>
            </div>
            <div class="metric-card">
                <h3>Top Category</h3>
                <div class="value" style="font-size: 24px;">{summary_metrics['top_category']}</div>
                <div class="change">Most frequent issue type</div>
            </div>
        </div>
        
        <!-- Charts -->
        <div class="charts-grid">
            <div class="chart-card">
                <h3>📈 Ticket Volume Trend</h3>
                <div class="chart-container">
                    <canvas id="ticketVolumeChart"></canvas>
                </div>
            </div>
            <div class="chart-card">
                <h3>😊 Sentiment Distribution</h3>
                <div class="chart-container">
                    <canvas id="sentimentChart"></canvas>
                </div>
            </div>
            <div class="chart-card">
                <h3>🔥 Urgency Distribution</h3>
                <div class="chart-container">
                    <canvas id="urgencyChart"></canvas>
                </div>
            </div>
            <div class="chart-card">
                <h3>📂 Category Distribution</h3>
                <div class="chart-container">
                    <canvas id="categoryChart"></canvas>
                </div>
            </div>
        </div>
        
        <!-- Key Insights -->
        <div class="section">
            <h2>💡 Key Insights & Recommendations</h2>
            <ul class="insights-list">
                {self._generate_insights_html(df, trend_results, summary_metrics)}
            </ul>
        </div>
        
        <!-- At-Risk Customers -->
        {self._generate_at_risk_table(df)}
        
        <!-- Trend Analysis -->
        <div class="section">
            <h2>📊 Trend Analysis</h2>
            <div class="metrics-grid">
                <div class="metric-card">
                    <h3>Ticket Volume</h3>
                    <div class="value" style="font-size: 24px;">{trend_results.get('trends', {}).get('ticket_volume', 'Stable').title()}</div>
                    <div class="change">{trend_results.get('trends', {}).get('ticket_volume_change', '0%')}</div>
                </div>
                <div class="metric-card">
                    <h3>Sentiment Trend</h3>
                    <div class="value" style="font-size: 24px;">{trend_results.get('trends', {}).get('sentiment', 'Stable').title()}</div>
                    <div class="change">{'Improving' if trend_results.get('trends', {}).get('sentiment_change', 0) > 0 else 'Declining' if trend_results.get('trends', {}).get('sentiment_change', 0) < 0 else 'Stable'}</div>
                </div>
                <div class="metric-card">
                    <h3>Urgency Trend</h3>
                    <div class="value" style="font-size: 24px;">{trend_results.get('trends', {}).get('urgency', 'Stable').title()}</div>
                    <div class="change">{'More critical issues' if trend_results.get('trends', {}).get('urgency_change', 0) > 0 else 'Fewer critical issues' if trend_results.get('trends', {}).get('urgency_change', 0) < 0 else 'Consistent urgency'}</div>
                </div>
            </div>
        </div>
    </div>
    
    <div class="footer">
        <p>Customer Support AI Dashboard | Generated by AI Analysis Pipeline</p>
        <p>© 2024 Customer Support AI Team | For internal use only</p>
    </div>
    
    <script>
        // Chart Data
        const chartData = {json.dumps(chart_data)};
        
        // Ticket Volume Chart
        new Chart(document.getElementById('ticketVolumeChart'), {{
            type: 'line',
            data: {{
                labels: chartData.dates,
                datasets: [{{
                    label: 'Tickets',
                    data: chartData.ticket_counts,
                    borderColor: '#3b82f6',
                    backgroundColor: 'rgba(59, 130, 246, 0.1)',
                    fill: true,
                    tension: 0.4
                }}]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                plugins: {{ legend: {{ display: false }} }},
                scales: {{
                    y: {{ beginAtZero: true, grid: {{ color: 'rgba(255,255,255,0.1)' }}, ticks: {{ color: '#888' }} }},
                    x: {{ grid: {{ display: false }}, ticks: {{ color: '#888' }} }}
                }}
            }}
        }});
        
        // Sentiment Chart
        new Chart(document.getElementById('sentimentChart'), {{
            type: 'doughnut',
            data: {{
                labels: chartData.sentiment_labels,
                datasets: [{{
                    data: chartData.sentiment_values,
                    backgroundColor: ['#dc2626', '#f97316', '#6b7280', '#22c55e', '#15803d']
                }}]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                plugins: {{ legend: {{ position: 'right', labels: {{ color: '#e4e4e4' }} }} }}
            }}
        }});
        
        // Urgency Chart
        new Chart(document.getElementById('urgencyChart'), {{
            type: 'bar',
            data: {{
                labels: chartData.urgency_labels,
                datasets: [{{
                    label: 'Tickets',
                    data: chartData.urgency_values,
                    backgroundColor: ['#dc2626', '#ea580c', '#ca8a04', '#16a34a']
                }}]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                plugins: {{ legend: {{ display: false }} }},
                scales: {{
                    y: {{ beginAtZero: true, grid: {{ color: 'rgba(255,255,255,0.1)' }}, ticks: {{ color: '#888' }} }},
                    x: {{ grid: {{ display: false }}, ticks: {{ color: '#888' }} }}
                }}
            }}
        }});
        
        // Category Chart
        new Chart(document.getElementById('categoryChart'), {{
            type: 'bar',
            data: {{
                labels: chartData.category_labels,
                datasets: [{{
                    label: 'Tickets',
                    data: chartData.category_values,
                    backgroundColor: '#3b82f6'
                }}]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                indexAxis: 'y',
                plugins: {{ legend: {{ display: false }} }},
                scales: {{
                    x: {{ beginAtZero: true, grid: {{ color: 'rgba(255,255,255,0.1)' }}, ticks: {{ color: '#888' }} }},
                    y: {{ grid: {{ display: false }}, ticks: {{ color: '#888' }} }}
                }}
            }}
        }});
    </script>
</body>
</html>"""
        
        return html
    
    def _prepare_chart_data(
        self,
        df: pd.DataFrame,
        trend_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Prepare data for charts.
        
        Args:
            df: Analyzed DataFrame
            trend_results: Trend analysis results
            
        Returns:
            Dictionary of chart data
        """
        # Dates for time series
        daily_metrics = trend_results.get('daily_metrics', pd.DataFrame())
        
        if len(daily_metrics) > 0:
            dates = daily_metrics['date'].dt.strftime('%Y-%m-%d').tolist()
            ticket_counts = daily_metrics['ticket_count'].tolist()
        else:
            dates = []
            ticket_counts = []
        
        # Sentiment distribution
        sentiment_dist = trend_results.get('sentiment_trends', {}).get('distribution', {})
        sentiment_labels = list(sentiment_dist.keys())
        sentiment_values = list(sentiment_dist.values())
        
        # Urgency distribution
        urgency_dist = trend_results.get('urgency_trends', {}).get('distribution', {})
        urgency_labels = list(urgency_dist.keys())
        urgency_values = list(urgency_dist.values())
        
        # Category distribution
        category_dist = trend_results.get('category_trends', {}).get('distribution', {})
        # Sort and limit to top 10
        sorted_cats = sorted(category_dist.items(), key=lambda x: x[1], reverse=True)[:10]
        category_labels = [c[0] for c in sorted_cats]
        category_values = [c[1] for c in sorted_cats]
        
        return {
            "dates": dates,
            "ticket_counts": ticket_counts,
            "sentiment_labels": sentiment_labels,
            "sentiment_values": sentiment_values,
            "urgency_labels": urgency_labels,
            "urgency_values": urgency_values,
            "category_labels": category_labels,
            "category_values": category_values
        }
    
    def _generate_insights_html(
        self,
        df: pd.DataFrame,
        trend_results: Dict[str, Any],
        summary_metrics: Dict[str, Any]
    ) -> str:
        """
        Generate HTML for insights list.
        
        Args:
            df: Analyzed DataFrame
            trend_results: Trend analysis results
            summary_metrics: Summary metrics
            
        Returns:
            HTML string for insights
        """
        insights = []
        
        # Critical tickets insight
        critical_count = summary_metrics['critical_tickets']
        if critical_count > 10:
            insights.append((
                "critical",
                f"🚨 <strong>High Alert:</strong> {critical_count} critical tickets require immediate attention. Consider escalating to senior support staff."
            ))
        elif critical_count > 5:
            insights.append((
                "warning",
                f"⚠️ <strong>Attention Needed:</strong> {critical_count} critical tickets pending. Monitor closely for escalation."
            ))
        
        # At-risk customers insight
        at_risk = summary_metrics['at_risk_customers']
        if at_risk > 5:
            insights.append((
                "critical",
                f"👤 <strong>Churn Risk Alert:</strong> {at_risk} customers identified as high churn risk. Implement retention strategies immediately."
            ))
        elif at_risk > 0:
            insights.append((
                "warning",
                f"👁️ <strong>Monitor:</strong> {at_risk} customers showing churn signals. Proactive outreach recommended."
            ))
        
        # Sentiment insight
        avg_sentiment = summary_metrics['avg_sentiment']
        if avg_sentiment < -0.2:
            insights.append((
                "critical",
                f"📉 <strong>Negative Sentiment Trend:</strong> Average sentiment is {avg_sentiment:.2f}. Review recent tickets for systemic issues."
            ))
        elif avg_sentiment < 0:
            insights.append((
                "warning",
                f"📊 <strong>Sentiment Watch:</strong> Slightly negative sentiment ({avg_sentiment:.2f}). Monitor for improvement opportunities."
            ))
        else:
            insights.append((
                "success",
                f"✅ <strong>Positive Outlook:</strong> Healthy sentiment score of {avg_sentiment:.2f}. Keep up the good work!"
            ))
        
        # Top category insight
        top_category = summary_metrics['top_category']
        if top_category != "N/A":
            insights.append((
                "success",
                f"📂 <strong>Top Issue Category:</strong> '{top_category}' is the most common issue type. Consider creating targeted help documentation."
            ))
        
        # Volume trend insight
        volume_trend = trend_results.get('trends', {}).get('ticket_volume', 'stable')
        if volume_trend == 'increasing':
            insights.append((
                "warning",
                "📈 <strong>Increasing Ticket Volume:</strong> Consider adding support staff or improving self-service options."
            ))
        elif volume_trend == 'decreasing':
            insights.append((
                "success",
                "📉 <strong>Decreasing Ticket Volume:</strong> Fewer tickets may indicate improved product stability or better self-service."
            ))
        
        # Generate HTML
        html = ""
        for insight_type, text in insights:
            html += f'<li class="{insight_type}">{text}</li>\n'
        
        return html
    
    def _generate_at_risk_table(self, df: pd.DataFrame) -> str:
        """
        Generate HTML table for at-risk customers.
        
        Args:
            df: Analyzed DataFrame
            
        Returns:
            HTML string for table
        """
        if 'customer_risk_level' not in df.columns:
            return ""
        
        # Get at-risk customers
        at_risk = df[df['customer_risk_level'].isin(['Very High', 'High'])].copy()
        
        if len(at_risk) == 0:
            return """
        <div class="section">
            <h2>👥 At-Risk Customers</h2>
            <p style="color: #22c55e;">✅ No high-risk customers identified at this time.</p>
        </div>
        """
        
        # Aggregate by customer
        customer_summary = at_risk.groupby('customer_id').agg({
            'ticket_id': 'count',
            'sentiment_score': 'mean',
            'urgency_score': 'mean',
            'customer_risk_level': 'first',
            'customer_churn_probability': 'first'
        }).reset_index()
        
        customer_summary.columns = [
            'Customer ID', 'Ticket Count', 'Avg Sentiment', 
            'Avg Urgency', 'Risk Level', 'Churn Probability'
        ]
        
        # Sort by churn probability
        customer_summary = customer_summary.sort_values(
            'Churn Probability', ascending=False
        ).head(10)
        
        # Generate table HTML
        table_rows = ""
        for _, row in customer_summary.iterrows():
            badge_class = "badge-critical" if row['Risk Level'] == 'Very High' else "badge-high"
            table_rows += f"""
                <tr>
                    <td>{row['Customer ID']}</td>
                    <td>{row['Ticket Count']}</td>
                    <td>{row['Avg Sentiment']:.2f}</td>
                    <td>{row['Avg Urgency']:.2f}</td>
                    <td><span class="badge {badge_class}">{row['Risk Level']}</span></td>
                    <td>{row['Churn Probability']:.1%}</td>
                </tr>
            """
        
        return f"""
        <div class="section">
            <h2>👥 Top At-Risk Customers (Immediate Action Required)</h2>
            <div class="table-container">
                <table>
                    <thead>
                        <tr>
                            <th>Customer ID</th>
                            <th>Tickets</th>
                            <th>Avg Sentiment</th>
                            <th>Avg Urgency</th>
                            <th>Risk Level</th>
                            <th>Churn Probability</th>
                        </tr>
                    </thead>
                    <tbody>
                        {table_rows}
                    </tbody>
                </table>
            </div>
        </div>
        """


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def generate_dashboard(
    df: pd.DataFrame,
    analysis_results: Dict[str, Any],
    output_dir: Path = None
) -> Path:
    """
    Generate dashboard from analyzed data.
    
    Args:
        df: Analyzed DataFrame
        analysis_results: Analysis results dictionary
        output_dir: Output directory
        
    Returns:
        Path to generated dashboard
    """
    generator = DashboardGenerator(output_dir=output_dir)
    return generator.generate(df, analysis_results)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("=" * 60)
    print("Dashboard Generator Test")
    print("=" * 60)
    
    from config import initialize_project
    initialize_project()
    
    # Check for processed data
    from config import PROCESSED_DATA_PATH
    
    if PROCESSED_DATA_PATH.exists():
        df = pd.read_csv(PROCESSED_DATA_PATH)
        generator = DashboardGenerator()
        
        output_path = generator.generate(df, {})
        print(f"\nDashboard generated: {output_path}")
    else:
        print(f"\nNo processed data found at: {PROCESSED_DATA_PATH}")
        print("Run main.py to process data first")
