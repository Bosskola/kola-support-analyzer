"""
Churn Risk Prediction Module for Customer Support AI System.

This module predicts customer churn risk based on sentiment analysis,
ticket urgency, response times, and historical patterns. It identifies
at-risk customers for proactive retention efforts.

Author: Customer Support AI Team
Version: 1.0.0
"""

import logging
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import config


# =============================================================================
# LOGGING SETUP
# =============================================================================

logger = logging.getLogger(__name__)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class ChurnRiskResult:
    """
    Represents churn risk prediction for a customer.
    
    Attributes:
        customer_id: Unique identifier for the customer
        risk_level: Predicted churn risk level
        risk_score: Numerical risk score (0-1)
        confidence: Confidence in the prediction
        risk_factors: Factors contributing to churn risk
        retention_priority: Priority for retention efforts
        recommended_actions: Suggested retention actions
        predicted_churn_probability: Probability of churn
    """
    customer_id: str
    risk_level: str = "Low"
    risk_score: float = 0.0
    confidence: float = 0.0
    risk_factors: List[str] = field(default_factory=list)
    retention_priority: int = 3
    recommended_actions: List[str] = field(default_factory=list)
    predicted_churn_probability: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert churn risk result to dictionary format.
        
        Returns:
            Dictionary representation of the churn risk result
        """
        return {
            "risk_level": self.risk_level,
            "risk_score": round(self.risk_score, 4),
            "confidence": round(self.confidence, 4),
            "risk_factors": self.risk_factors,
            "retention_priority": self.retention_priority,
            "recommended_actions": self.recommended_actions,
            "churn_probability": round(self.predicted_churn_probability, 4)
        }


@dataclass
class CustomerMetrics:
    """
    Aggregated metrics for a single customer.
    
    Attributes:
        customer_id: Unique identifier
        total_tickets: Total number of tickets
        avg_sentiment: Average sentiment score
        avg_urgency: Average urgency score
        avg_response_time: Average response time in hours
        open_tickets: Number of open tickets
        unresolved_issues: Number of unresolved issues
        last_ticket_date: Date of most recent ticket
        ticket_frequency: Tickets per month
        negative_ticket_ratio: Ratio of negative sentiment tickets
        escalation_count: Number of escalated tickets
    """
    customer_id: str
    total_tickets: int = 0
    avg_sentiment: float = 0.0
    avg_urgency: float = 0.0
    avg_response_time: float = 0.0
    open_tickets: int = 0
    unresolved_issues: int = 0
    last_ticket_date: Optional[datetime] = None
    ticket_frequency: float = 0.0
    negative_ticket_ratio: float = 0.0
    escalation_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert customer metrics to dictionary.
        
        Returns:
            Dictionary representation
        """
        return {
            "total_tickets": self.total_tickets,
            "avg_sentiment": round(self.avg_sentiment, 4),
            "avg_urgency": round(self.avg_urgency, 4),
            "avg_response_time_hours": round(self.avg_response_time, 2),
            "open_tickets": self.open_tickets,
            "unresolved_issues": self.unresolved_issues,
            "ticket_frequency": round(self.ticket_frequency, 2),
            "negative_ticket_ratio": round(self.negative_ticket_ratio, 4),
            "escalation_count": self.escalation_count
        }


# =============================================================================
# CUSTOMER METRICS AGGREGATOR
# =============================================================================

class CustomerMetricsAggregator:
    """
    Aggregates ticket data to customer-level metrics.
    
    Processes individual ticket records to compute customer-level
    statistics used for churn prediction.
    """
    
    def __init__(self):
        """Initialize the metrics aggregator."""
        self.churn_config = config.churn
        logger.info("Initialized CustomerMetricsAggregator")
    
    def aggregate(
        self, 
        df: pd.DataFrame,
        customer_id_column: str = "customer_id",
        sentiment_column: str = "sentiment_score",
        urgency_column: str = "urgency_score",
        response_time_column: str = "response_time_hours",
        status_column: str = "status",
        created_at_column: str = "created_at"
    ) -> Dict[str, CustomerMetrics]:
        """
        Aggregate ticket data to customer-level metrics.
        
        Args:
            df: DataFrame with ticket data
            customer_id_column: Column name for customer IDs
            sentiment_column: Column name for sentiment scores
            urgency_column: Column name for urgency scores
            response_time_column: Column name for response times
            status_column: Column name for ticket status
            created_at_column: Column name for creation dates
            
        Returns:
            Dictionary mapping customer IDs to CustomerMetrics
        """
        metrics = {}
        
        # Group by customer
        grouped = df.groupby(customer_id_column)
        
        for customer_id, group in tqdm(grouped, desc="Aggregating customer metrics"):
            # Calculate aggregate metrics
            total_tickets = len(group)
            
            # Average sentiment
            avg_sentiment = group[sentiment_column].mean() if sentiment_column in group.columns else 0.0
            
            # Average urgency
            avg_urgency = group[urgency_column].mean() if urgency_column in group.columns else 0.0
            
            # Average response time
            avg_response = group[response_time_column].mean() if response_time_column in group.columns else 0.0
            
            # Open/unresolved tickets
            open_tickets = 0
            if status_column in group.columns:
                open_tickets = (group[status_column].isin(["Open", "Pending", "New"])).sum()
            
            # Negative ticket ratio
            negative_tickets = 0
            if sentiment_column in group.columns:
                negative_tickets = (group[sentiment_column] < -0.2).sum()
            
            negative_ratio = negative_tickets / total_tickets if total_tickets > 0 else 0.0
            
            # Last ticket date
            last_ticket_date = None
            if created_at_column in group.columns:
                dates = pd.to_datetime(group[created_at_column], errors='coerce')
                if not dates.isna().all():
                    last_ticket_date = dates.max()
            
            # Ticket frequency (tickets per month)
            if created_at_column in group.columns and total_tickets > 1:
                dates = pd.to_datetime(group[created_at_column], errors='coerce')
                if not dates.isna().all():
                    date_range = (dates.max() - dates.min()).days
                    if date_range > 0:
                        ticket_frequency = (total_tickets / date_range) * 30
                    else:
                        ticket_frequency = total_tickets
                else:
                    ticket_frequency = 1.0
            else:
                ticket_frequency = 1.0 if total_tickets == 1 else 0.0
            
            # Escalation count (high urgency tickets)
            escalation_count = 0
            if urgency_column in group.columns:
                escalation_count = (group[urgency_column] > 0.6).sum()
            
            metrics[customer_id] = CustomerMetrics(
                customer_id=customer_id,
                total_tickets=total_tickets,
                avg_sentiment=float(avg_sentiment),
                avg_urgency=float(avg_urgency),
                avg_response_time=float(avg_response),
                open_tickets=int(open_tickets),
                unresolved_issues=int(open_tickets),  # Same as open for simplicity
                last_ticket_date=last_ticket_date,
                ticket_frequency=float(ticket_frequency),
                negative_ticket_ratio=float(negative_ratio),
                escalation_count=int(escalation_count)
            )
        
        logger.info(f"Aggregated metrics for {len(metrics)} customers")
        return metrics


# =============================================================================
# CHURN RISK PREDICTOR
# =============================================================================

class ChurnRiskPredictor:
    """
    Predicts customer churn risk using weighted factors.
    
    Combines sentiment, urgency, response time, and historical patterns
    to identify at-risk customers.
    """
    
    # Risk factor definitions
    HIGH_RISK_INDICATORS = [
        "multiple_negative_tickets",
        "high_ticket_frequency",
        "slow_response_times",
        "unresolved_issues",
        "escalation_pattern",
        "recent_negative_sentiment",
        "threatening_language",
        "competitor_mentions"
    ]
    
    # Retention action templates
    RETENTION_ACTIONS = {
        "Very High": [
            "Immediate outreach from senior support manager",
            "Personalized apology and compensation offer",
            "Account review and service improvement plan",
            "Executive escalation and follow-up call"
        ],
        "High": [
            "Priority follow-up within 24 hours",
            "Customer success team notification",
            "Service credit or discount offer",
            "Personalized resolution plan"
        ],
        "Medium": [
            "Proactive check-in from support team",
            "Resolution timeline communication",
            "Service improvement notification",
            "Feedback request and follow-up"
        ],
        "Low": [
            "Standard follow-up after resolution",
            "Satisfaction survey",
            "Feature update notifications",
            "Quarterly check-in"
        ]
    }
    
    def __init__(self):
        """Initialize the churn risk predictor."""
        self.churn_config = config.churn
        self.metrics_aggregator = CustomerMetricsAggregator()
        logger.info("Initialized ChurnRiskPredictor")
    
    def predict(
        self,
        customer_id: str,
        metrics: CustomerMetrics,
        additional_factors: List[str] = None
    ) -> ChurnRiskResult:
        """
        Predict churn risk for a single customer.
        
        Args:
            customer_id: Customer identifier
            metrics: Aggregated customer metrics
            additional_factors: Additional risk factors
            
        Returns:
            ChurnRiskResult with prediction
        """
        risk_factors = []
        
        # Calculate weighted risk score
        risk_score = 0.0
        
        # 1. Sentiment factor (35% weight)
        sentiment_score = self._calculate_sentiment_risk(metrics.avg_sentiment)
        risk_score += sentiment_score * self.churn_config.sentiment_weight
        
        if metrics.avg_sentiment < -0.3:
            risk_factors.append(f"Highly negative sentiment (avg: {metrics.avg_sentiment:.2f})")
        elif metrics.avg_sentiment < -0.1:
            risk_factors.append(f"Negative sentiment trend (avg: {metrics.avg_sentiment:.2f})")
        
        # 2. Urgency factor (25% weight)
        urgency_score = self._calculate_urgency_risk(metrics.avg_urgency)
        risk_score += urgency_score * self.churn_config.urgency_weight
        
        if metrics.avg_urgency > 0.7:
            risk_factors.append(f"Critical urgency pattern (avg: {metrics.avg_urgency:.2f})")
        elif metrics.avg_urgency > 0.5:
            risk_factors.append(f"Elevated urgency (avg: {metrics.avg_urgency:.2f})")
        
        # 3. Response time factor (20% weight)
        response_score = self._calculate_response_time_risk(metrics.avg_response_time)
        risk_score += response_score * self.churn_config.response_time_weight
        
        if metrics.avg_response_time > 48:
            risk_factors.append(f"Very slow response times (avg: {metrics.avg_response_time:.1f}h)")
        elif metrics.avg_response_time > 24:
            risk_factors.append(f"Slow response times (avg: {metrics.avg_response_time:.1f}h)")
        
        # 4. Ticket frequency factor (15% weight)
        frequency_score = self._calculate_frequency_risk(metrics.ticket_frequency)
        risk_score += frequency_score * self.churn_config.ticket_frequency_weight
        
        if metrics.ticket_frequency > 3:
            risk_factors.append(f"Very high ticket frequency ({metrics.ticket_frequency:.1f}/month)")
        elif metrics.ticket_frequency > 1.5:
            risk_factors.append(f"Elevated ticket frequency ({metrics.ticket_frequency:.1f}/month)")
        
        # 5. Resolution status factor (5% weight)
        resolution_score = self._calculate_resolution_risk(
            metrics.open_tickets, 
            metrics.total_tickets
        )
        risk_score += resolution_score * self.churn_config.resolution_status_weight
        
        if metrics.open_tickets > 3:
            risk_factors.append(f"Multiple unresolved tickets ({metrics.open_tickets})")
        elif metrics.open_tickets > 1:
            risk_factors.append(f"Outstanding tickets ({metrics.open_tickets})")
        
        # Add negative ratio factor
        if metrics.negative_ticket_ratio > 0.5:
            risk_factors.append(f"High negative ticket ratio ({metrics.negative_ticket_ratio:.0%})")
            risk_score += 0.1
        
        # Add escalation factor
        if metrics.escalation_count > 2:
            risk_factors.append(f"Multiple escalations ({metrics.escalation_count})")
            risk_score += 0.15
        elif metrics.escalation_count > 0:
            risk_factors.append(f"Escalated tickets ({metrics.escalation_count})")
            risk_score += 0.05
        
        # Add additional factors
        if additional_factors:
            risk_factors.extend(additional_factors)
        
        # Determine risk level
        risk_score = min(1.0, risk_score)  # Cap at 1.0
        
        if risk_score >= self.churn_config.high_risk_threshold:
            risk_level = "Very High"
            retention_priority = 1
        elif risk_score >= self.churn_config.medium_risk_threshold:
            risk_level = "High"
            retention_priority = 2
        elif risk_score >= 0.25:
            risk_level = "Medium"
            retention_priority = 3
        else:
            risk_level = "Low"
            retention_priority = 4
        
        # Calculate churn probability (calibrated)
        churn_probability = self._calibrate_churn_probability(risk_score)
        
        # Get recommended actions
        recommended_actions = self.RETENTION_ACTIONS.get(risk_level, self.RETENTION_ACTIONS["Medium"])
        
        # Calculate confidence
        confidence = self._calculate_confidence(metrics, risk_factors)
        
        return ChurnRiskResult(
            customer_id=customer_id,
            risk_level=risk_level,
            risk_score=risk_score,
            confidence=confidence,
            risk_factors=risk_factors[:5],  # Limit to top 5
            retention_priority=retention_priority,
            recommended_actions=recommended_actions,
            predicted_churn_probability=churn_probability
        )
    
    def _calculate_sentiment_risk(self, avg_sentiment: float) -> float:
        """
        Calculate risk component from sentiment.
        
        Args:
            avg_sentiment: Average sentiment score (-1 to 1)
            
        Returns:
            Risk score component (0 to 1)
        """
        # Convert sentiment (-1 to 1) to risk (0 to 1)
        # Very negative = high risk, positive = low risk
        risk = (1 - avg_sentiment) / 2
        return min(1.0, max(0.0, risk))
    
    def _calculate_urgency_risk(self, avg_urgency: float) -> float:
        """
        Calculate risk component from urgency.
        
        Args:
            avg_urgency: Average urgency score (0 to 1)
            
        Returns:
            Risk score component (0 to 1)
        """
        # Higher urgency = higher risk
        return min(1.0, avg_urgency * 1.2)
    
    def _calculate_response_time_risk(self, avg_response_time: float) -> float:
        """
        Calculate risk component from response time.
        
        Args:
            avg_response_time: Average response time in hours
            
        Returns:
            Risk score component (0 to 1)
        """
        # Longer response times = higher risk
        if avg_response_time <= 4:
            return 0.1
        elif avg_response_time <= 12:
            return 0.25
        elif avg_response_time <= 24:
            return 0.4
        elif avg_response_time <= 48:
            return 0.6
        elif avg_response_time <= 72:
            return 0.8
        else:
            return 1.0
    
    def _calculate_frequency_risk(self, ticket_frequency: float) -> float:
        """
        Calculate risk component from ticket frequency.
        
        Args:
            ticket_frequency: Tickets per month
            
        Returns:
            Risk score component (0 to 1)
        """
        # Higher frequency may indicate issues
        if ticket_frequency <= 0.5:
            return 0.2
        elif ticket_frequency <= 1.0:
            return 0.3
        elif ticket_frequency <= 2.0:
            return 0.5
        elif ticket_frequency <= 3.0:
            return 0.7
        else:
            return 1.0
    
    def _calculate_resolution_risk(
        self, 
        open_tickets: int, 
        total_tickets: int
    ) -> float:
        """
        Calculate risk component from resolution status.
        
        Args:
            open_tickets: Number of open tickets
            total_tickets: Total ticket count
            
        Returns:
            Risk score component (0 to 1)
        """
        if total_tickets == 0:
            return 0.0
        
        open_ratio = open_tickets / total_tickets
        
        if open_ratio <= 0.1:
            return 0.1
        elif open_ratio <= 0.25:
            return 0.3
        elif open_ratio <= 0.5:
            return 0.5
        else:
            return 0.8
    
    def _calibrate_churn_probability(self, risk_score: float) -> float:
        """
        Calibrate risk score to actual churn probability.
        
        Args:
            risk_score: Risk score (0 to 1)
            
        Returns:
            Calibrated churn probability
        """
        # Apply sigmoid-like calibration
        # This is a simplified model; real-world would use historical data
        probability = 1 / (1 + np.exp(-8 * (risk_score - 0.4)))
        return min(0.95, max(0.05, probability))
    
    def _calculate_confidence(
        self, 
        metrics: CustomerMetrics, 
        risk_factors: List[str]
    ) -> float:
        """
        Calculate confidence in the prediction.
        
        Args:
            metrics: Customer metrics
            risk_factors: Identified risk factors
            
        Returns:
            Confidence score (0 to 1)
        """
        # More data points = higher confidence
        data_confidence = min(1.0, metrics.total_tickets / 10)
        
        # More risk factors = higher confidence in risk assessment
        factor_confidence = min(1.0, len(risk_factors) / 5)
        
        # Combine
        confidence = 0.6 * data_confidence + 0.4 * factor_confidence
        
        # Minimum confidence based on having at least some data
        if metrics.total_tickets >= 1:
            confidence = max(0.3, confidence)
        
        return confidence


# =============================================================================
# CHURN PREDICTION PIPELINE
# =============================================================================

class ChurnPredictionPipeline:
    """
    Pipeline for batch churn risk prediction.
    
    Orchestrates metrics aggregation and risk prediction for
    efficient batch processing.
    """
    
    def __init__(self):
        """Initialize the churn prediction pipeline."""
        self.predictor = ChurnRiskPredictor()
        self.metrics_aggregator = CustomerMetricsAggregator()
        logger.info("Initialized ChurnPredictionPipeline")
    
    def analyze(
        self,
        df: pd.DataFrame,
        customer_id_column: str = "customer_id",
        show_progress: bool = True
    ) -> Tuple[pd.DataFrame, Dict[str, ChurnRiskResult]]:
        """
        Perform complete churn risk analysis.
        
        Args:
            df: DataFrame with ticket data
            customer_id_column: Column name for customer IDs
            show_progress: Whether to show progress bar
            
        Returns:
            Tuple of (enriched DataFrame, customer risk results)
        """
        logger.info("Starting churn risk analysis...")
        
        # Aggregate customer metrics
        customer_metrics = self.metrics_aggregator.aggregate(df, customer_id_column)
        
        # Predict churn risk for each customer
        risk_results = {}
        
        customers = list(customer_metrics.keys())
        iterator = tqdm(customers, desc="Predicting churn risk") if show_progress else customers
        
        for customer_id in iterator:
            metrics = customer_metrics[customer_id]
            result = self.predictor.predict(customer_id, metrics)
            risk_results[customer_id] = result
        
        # Create customer-level DataFrame
        customer_df = self._create_customer_dataframe(customer_metrics, risk_results)
        
        # Add risk columns to original DataFrame
        enriched_df = self._enrich_ticket_dataframe(df, risk_results, customer_id_column)
        
        logger.info(f"Churn analysis complete. {len(risk_results)} customers analyzed.")
        
        return enriched_df, risk_results
    
    def _create_customer_dataframe(
        self,
        metrics: Dict[str, CustomerMetrics],
        risks: Dict[str, ChurnRiskResult]
    ) -> pd.DataFrame:
        """
        Create customer-level DataFrame with metrics and risks.
        
        Args:
            metrics: Customer metrics dictionary
            risks: Churn risk results dictionary
            
        Returns:
            Customer-level DataFrame
        """
        records = []
        
        for customer_id in metrics.keys():
            record = {
                "customer_id": customer_id,
                **metrics[customer_id].to_dict(),
                **risks[customer_id].to_dict()
            }
            records.append(record)
        
        return pd.DataFrame(records)
    
    def _enrich_ticket_dataframe(
        self,
        df: pd.DataFrame,
        risks: Dict[str, ChurnRiskResult],
        customer_id_column: str
    ) -> pd.DataFrame:
        """
        Add churn risk columns to ticket DataFrame.
        
        Args:
            df: Original ticket DataFrame
            risks: Churn risk results
            customer_id_column: Customer ID column name
            
        Returns:
            Enriched DataFrame
        """
        enriched_df = df.copy()
        
        # Map customer risk to tickets
        enriched_df["customer_risk_level"] = enriched_df[customer_id_column].map(
            lambda x: risks.get(x, ChurnRiskResult(customer_id=x)).risk_level
        )
        enriched_df["customer_risk_score"] = enriched_df[customer_id_column].map(
            lambda x: risks.get(x, ChurnRiskResult(customer_id=x)).risk_score
        )
        enriched_df["customer_churn_probability"] = enriched_df[customer_id_column].map(
            lambda x: risks.get(x, ChurnRiskResult(customer_id=x)).predicted_churn_probability
        )
        
        return enriched_df
    
    def get_at_risk_customers(
        self,
        risks: Dict[str, ChurnRiskResult],
        min_risk_level: str = "Medium"
    ) -> List[ChurnRiskResult]:
        """
        Get list of at-risk customers.
        
        Args:
            risks: Dictionary of churn risk results
            min_risk_level: Minimum risk level to include
            
        Returns:
            List of at-risk customer results
        """
        risk_order = ["Very High", "High", "Medium", "Low"]
        min_index = risk_order.index(min_risk_level)
        
        at_risk = [
            result for result in risks.values()
            if risk_order.index(result.risk_level) <= min_index
        ]
        
        # Sort by risk score descending
        at_risk.sort(key=lambda x: x.risk_score, reverse=True)
        
        return at_risk
    
    def get_summary_statistics(
        self,
        risks: Dict[str, ChurnRiskResult]
    ) -> Dict[str, Any]:
        """
        Generate summary statistics for churn analysis.
        
        Args:
            risks: Dictionary of churn risk results
            
        Returns:
            Dictionary of summary statistics
        """
        risk_df = pd.DataFrame([r.to_dict() for r in risks.values()])
        
        stats = {
            "total_customers": len(risks),
            "risk_distribution": risk_df["risk_level"].value_counts().to_dict(),
            "avg_risk_score": float(risk_df["risk_score"].mean()),
            "avg_churn_probability": float(risk_df["churn_probability"].mean()),
            "very_high_risk_count": int((risk_df["risk_level"] == "Very High").sum()),
            "high_risk_count": int((risk_df["risk_level"] == "High").sum()),
            "at_risk_total": int((risk_df["risk_level"].isin(["Very High", "High"])).sum()),
            "at_risk_percentage": float(
                (risk_df["risk_level"].isin(["Very High", "High"])).mean() * 100
            ),
            "priority_1_customers": int((risk_df["retention_priority"] == 1).sum()),
            "priority_2_customers": int((risk_df["retention_priority"] == 2).sum())
        }
        
        return stats


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def predict_churn_risk(
    customer_id: str,
    metrics: CustomerMetrics
) -> ChurnRiskResult:
    """
    Predict churn risk for a single customer.
    
    Args:
        customer_id: Customer identifier
        metrics: Customer metrics
        
    Returns:
        ChurnRiskResult
    """
    predictor = ChurnRiskPredictor()
    return predictor.predict(customer_id, metrics)


def analyze_churn(
    df: pd.DataFrame,
    customer_id_column: str = "customer_id"
) -> Tuple[pd.DataFrame, Dict[str, ChurnRiskResult]]:
    """
    Perform churn analysis on ticket data.
    
    Args:
        df: DataFrame with ticket data
        customer_id_column: Customer ID column name
        
    Returns:
        Tuple of (enriched DataFrame, risk results)
    """
    pipeline = ChurnPredictionPipeline()
    return pipeline.analyze(df, customer_id_column)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Test the churn predictor
    print("=" * 60)
    print("Churn Risk Predictor Test")
    print("=" * 60)
    
    # Create sample customer metrics
    test_metrics = [
        CustomerMetrics(
            customer_id="CUS-001",
            total_tickets=15,
            avg_sentiment=-0.4,
            avg_urgency=0.7,
            avg_response_time=36,
            open_tickets=4,
            ticket_frequency=2.5,
            negative_ticket_ratio=0.6,
            escalation_count=3
        ),
        CustomerMetrics(
            customer_id="CUS-002",
            total_tickets=3,
            avg_sentiment=0.3,
            avg_urgency=0.3,
            avg_response_time=8,
            open_tickets=0,
            ticket_frequency=0.5,
            negative_ticket_ratio=0.1,
            escalation_count=0
        ),
        CustomerMetrics(
            customer_id="CUS-003",
            total_tickets=8,
            avg_sentiment=-0.2,
            avg_urgency=0.5,
            avg_response_time=24,
            open_tickets=2,
            ticket_frequency=1.2,
            negative_ticket_ratio=0.3,
            escalation_count=1
        )
    ]
    
    predictor = ChurnRiskPredictor()
    
    print("\nAnalyzing test customers:")
    for metrics in test_metrics:
        result = predictor.predict(metrics.customer_id, metrics)
        print(f"\n[Customer: {metrics.customer_id}]")
        print(f"  Risk Level: {result.risk_level} (Score: {result.risk_score:.3f})")
        print(f"  Churn Probability: {result.predicted_churn_probability:.1%}")
        print(f"  Confidence: {result.confidence:.2f}")
        print(f"  Priority: {result.retention_priority}")
        if result.risk_factors:
            print(f"  Risk Factors: {', '.join(result.risk_factors)}")
        print(f"  Top Action: {result.recommended_actions[0]}")
    
    print("\n" + "=" * 60)
    print("Test Complete!")
