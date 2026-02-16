"""
Urgency Classification Module for Customer Support AI System.

This module provides urgency level classification for customer support
tickets using keyword matching, sentiment analysis, and machine learning
to predict ticket urgency (Critical/High/Medium/Low).

Author: Customer Support AI Team
Version: 1.0.0
"""

import logging
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, field
import re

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
class UrgencyResult:
    """
    Represents urgency classification results for a single ticket.
    
    Attributes:
        ticket_id: Unique identifier for the ticket
        urgency_level: Predicted urgency level
        urgency_score: Numerical urgency score (0-1)
        confidence: Confidence score for the prediction
        contributing_factors: Factors that contributed to the classification
        recommended_action: Suggested action based on urgency
        response_sla: Recommended response time in hours
    """
    ticket_id: str
    urgency_level: str = "Medium"
    urgency_score: float = 0.5
    confidence: float = 0.0
    contributing_factors: List[str] = field(default_factory=list)
    recommended_action: str = "Standard response time"
    response_sla: int = 24
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert urgency result to dictionary format.
        
        Returns:
            Dictionary representation of the urgency result
        """
        return {
            "urgency_level": self.urgency_level,
            "urgency_score": round(self.urgency_score, 4),
            "confidence": round(self.confidence, 4),
            "contributing_factors": self.contributing_factors,
            "recommended_action": self.recommended_action,
            "response_sla": self.response_sla
        }


# =============================================================================
# URGENCY KEYWORD CLASSIFIER
# =============================================================================

class UrgencyKeywordClassifier:
    """
    Classifies ticket urgency based on keyword matching.
    
    Uses weighted keyword matching to determine urgency levels,
    with special attention to business-critical terms.
    """
    
    # Urgency keyword patterns with weights
    CRITICAL_PATTERNS = {
        # Service outages
        r"\b(systems?\s+down|outage|server\s+down|services?\s+down)\b": 1.0,
        r"\b(production\s+down|site\s+down|website\s+down|app\s+down)\b": 1.0,
        
        # Security issues
        r"\b(security\s+breach|hacked|unauthorized\s+access|data\s+leak)\b": 1.0,
        r"\b(malware|ransomware|phishing|vulnerability)\b": 1.0,
        
        # Data loss
        r"\b(data\s+loss|lost\s+data|deleted\s+data|corrupt)\b": 1.0,
        
        # Payment failures
        r"\b(payment\s+failed|cannot\s+pay|billing\s+error)\b": 0.9,
        
        # Urgency indicators
        r"\b(urgent|emergency|critical|asap|immediately)\b": 0.85,
        r"\b(escalate|escalation|escalating)\b": 0.8,
        
        # Access issues
        r"\b(cannot\s+access|locked\s+out|access\s+denied)\b": 0.85,
        
        # Customer threats
        r"\b(cancel\s+subscription|legal\s+action|lawsuit|attorney)\b": 0.8,
        r"\b(better\s+business\s+bureau|bbb|complaint)\b": 0.75
    }
    
    HIGH_PATTERNS = {
        # Business impact
        r"\b(deadline|meeting|presentation|launch)\b": 0.7,
        r"\b(blocking|blocked|blocker)\b": 0.65,
        
        # Customer satisfaction
        r"\b(refund|compensation|credit)\b": 0.6,
        r"\b(very\s+(frustrated|upset|angry|disappointed))\b": 0.65,
        
        # Priority indicators
        r"\b(priority|important|soon)\b": 0.6,
        r"\b(manager|supervisor|executive)\b": 0.55,
        
        # Functionality issues
        r"\b(not\s+working|broken|crash|error)\b": 0.55,
        r"\b(failed|failure|failing)\b": 0.55
    }
    
    MEDIUM_PATTERNS = {
        # General issues
        r"\b(issue|problem|trouble|difficulty)\b": 0.4,
        r"\b(help|assist|support|guidance)\b": 0.35,
        r"\b(question|inquiry|wondering)\b": 0.3,
        
        # Minor functionality
        r"\b(workaround|alternative|temporary)\b": 0.35,
        r"\b(slow|delay|lag)\b": 0.4
    }
    
    LOW_PATTERNS = {
        # General inquiries
        r"\b(question|inquiry|wondering|curious)\b": 0.25,
        r"\b(how\s+to|what\s+is|can\s+I)\b": 0.2,
        
        # Feature requests
        r"\b(feature\s+request|suggestion|feedback|idea)\b": 0.2,
        r"\b(would\s+like|wish|hope)\b": 0.2,
        
        # Minor issues
        r"\b(minor|small|little|slight)\b": 0.25,
        r"\b(cosmetic|display|formatting)\b": 0.2,
        
        # Documentation
        r"\b(documentation|docs|tutorial|guide)\b": 0.2
    }
    
    def __init__(self):
        """Initialize the urgency keyword classifier."""
        self.urgency_config = config.urgency
        logger.info("Initialized UrgencyKeywordClassifier")
    
    def classify(self, text: str, ticket_id: str = "") -> UrgencyResult:
        """
        Classify urgency based on keyword patterns.
        
        Args:
            text: Text to analyze for urgency indicators
            ticket_id: Optional ticket identifier
            
        Returns:
            UrgencyResult with classification
        """
        text_lower = text.lower()
        
        # Calculate scores for each urgency level
        critical_score = self._calculate_pattern_score(text_lower, self.CRITICAL_PATTERNS)
        high_score = self._calculate_pattern_score(text_lower, self.HIGH_PATTERNS)
        medium_score = self._calculate_pattern_score(text_lower, self.MEDIUM_PATTERNS)
        low_score = self._calculate_pattern_score(text_lower, self.LOW_PATTERNS)
        
        # Combine scores with weighted average
        total_score = critical_score + high_score + medium_score + low_score
        
        if total_score > 0:
            # Weight by urgency level
            weighted_score = (
                critical_score * 1.0 +
                high_score * 0.7 +
                medium_score * 0.4 +
                low_score * 0.2
            ) / (critical_score + high_score + medium_score + low_score)
        else:
            weighted_score = 0.3  # Default medium-low
        
        # Determine urgency level
        if weighted_score >= self.urgency_config.critical_threshold:
            urgency_level = "Critical"
            response_sla = 1  # 1 hour
            recommended_action = "Immediate escalation required. Notify on-call team."
        elif weighted_score >= self.urgency_config.high_threshold:
            urgency_level = "High"
            response_sla = 4  # 4 hours
            recommended_action = "Priority response needed. Escalate if not resolved in 2 hours."
        elif weighted_score >= self.urgency_config.medium_threshold:
            urgency_level = "Medium"
            response_sla = 24  # 24 hours
            recommended_action = "Standard response time. Monitor for escalation."
        else:
            urgency_level = "Low"
            response_sla = 72  # 72 hours
            recommended_action = "Low priority. Standard queue processing."
        
        # Identify contributing factors
        factors = self._identify_factors(text_lower)
        
        return UrgencyResult(
            ticket_id=ticket_id,
            urgency_level=urgency_level,
            urgency_score=weighted_score,
            confidence=min(1.0, total_score),
            contributing_factors=factors,
            recommended_action=recommended_action,
            response_sla=response_sla
        )
    
    def _calculate_pattern_score(
        self, 
        text: str, 
        patterns: Dict[str, float]
    ) -> float:
        """
        Calculate total score for a set of patterns.
        
        Args:
            text: Text to analyze
            patterns: Dictionary of pattern strings and weights
            
        Returns:
            Total pattern score
        """
        score = 0.0
        
        for pattern, weight in patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                # Apply weight, but don't double count
                score = max(score, weight)
        
        return score
    
    def _identify_factors(self, text: str) -> List[str]:
        """
        Identify factors contributing to urgency classification.
        
        Args:
            text: Text to analyze
            
        Returns:
            List of contributing factors
        """
        factors = []
        
        # Check for specific factor categories
        if re.search(r"\b(system|server|site|app)\s+(down|outage|offline)\b", text):
            factors.append("Service outage detected")
        
        if re.search(r"\b(security|breach|hacked|unauthorized)\b", text):
            factors.append("Security concern identified")
        
        if re.search(r"\b(urgent|asap|immediately|emergency)\b", text):
            factors.append("Urgency keywords present")
        
        if re.search(r"\b(cancel|legal|lawsuit|attorney)\b", text):
            factors.append("Customer escalation risk")
        
        if re.search(r"\b(refund|compensation|credit)\b", text):
            factors.append("Financial impact indicated")
        
        if re.search(r"\b(deadline|meeting|presentation)\b", text):
            factors.append("Time-sensitive situation")
        
        if re.search(r"\b(data\s+loss|lost\s+data|deleted)\b", text):
            factors.append("Data integrity concern")
        
        if re.search(r"\b(pay(ment)?\s+(failed|declined|error))\b", text):
            factors.append("Payment processing issue")
        
        return factors[:5]  # Limit to top 5 factors


# =============================================================================
# URGENCY ML CLASSIFIER
# =============================================================================

class UrgencyMLClassifier:
    """
    Machine learning-based urgency classifier.
    
    Uses extracted features and embeddings to classify ticket urgency
    with sklearn models.
    """
    
    def __init__(self):
        """Initialize the ML classifier."""
        self.urgency_config = config.urgency
        self.model = None
        self.is_trained = False
        logger.info("Initialized UrgencyMLClassifier")
    
    def train(
        self, 
        X: np.ndarray, 
        y: np.ndarray,
        model_type: str = "random_forest"
    ) -> None:
        """
        Train the urgency classifier.
        
        Args:
            X: Feature matrix
            y: Urgency labels
            model_type: Type of classifier to use
        """
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import SVC
        from sklearn.model_selection import cross_val_score
        from sklearn.preprocessing import LabelEncoder
        
        # Encode labels
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Select model
        if model_type == "random_forest":
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
        elif model_type == "logistic_regression":
            self.model = LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        elif model_type == "svm":
            self.model = SVC(
                kernel='rbf',
                probability=True,
                random_state=42
            )
        else:
            self.model = RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )
        
        # Train model
        self.model.fit(X, y_encoded)
        self.is_trained = True
        
        # Cross-validation score
        cv_scores = cross_val_score(self.model, X, y_encoded, cv=5)
        logger.info(f"Model trained. CV accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
    
    def predict(self, X: np.ndarray) -> List[str]:
        """
        Predict urgency levels for feature matrix.
        
        Args:
            X: Feature matrix
            
        Returns:
            List of predicted urgency labels
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        predictions = self.model.predict(X)
        return self.label_encoder.inverse_transform(predictions)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict urgency probabilities for feature matrix.
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of class probabilities
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        return self.model.predict_proba(X)


# =============================================================================
# ENSEMBLE URGENCY CLASSIFIER
# =============================================================================

class EnsembleUrgencyClassifier:
    """
    Ensemble urgency classifier combining keyword and ML approaches.
    
    Combines rule-based keyword classification with machine learning
    for more robust urgency predictions.
    """
    
    def __init__(self):
        """Initialize the ensemble classifier."""
        self.keyword_classifier = UrgencyKeywordClassifier()
        self.ml_classifier = UrgencyMLClassifier()
        self.is_trained = False
        logger.info("Initialized EnsembleUrgencyClassifier")
    
    def train(self, texts: List[str], labels: List[str]) -> None:
        """
        Train the ML component of the ensemble.
        
        Args:
            texts: List of ticket texts
            labels: List of urgency labels
        """
        # Extract features
        features = self._extract_features(texts)
        
        # Train ML classifier
        self.ml_classifier.train(features, np.array(labels))
        self.is_trained = True
        
        logger.info("Ensemble classifier trained successfully")
    
    def classify(
        self, 
        text: str, 
        ticket_id: str = "",
        sentiment_score: float = 0.0
    ) -> UrgencyResult:
        """
        Classify urgency using ensemble approach.
        
        Args:
            text: Text to classify
            ticket_id: Optional ticket identifier
            sentiment_score: Optional sentiment score to incorporate
            
        Returns:
            UrgencyResult with combined classification
        """
        # Get keyword-based classification
        keyword_result = self.keyword_classifier.classify(text, ticket_id)
        
        # Adjust based on sentiment
        adjusted_score = keyword_result.urgency_score
        
        # Negative sentiment increases urgency
        if sentiment_score < -0.3:
            adjusted_score = min(1.0, adjusted_score + 0.15)
        elif sentiment_score < -0.1:
            adjusted_score = min(1.0, adjusted_score + 0.05)
        
        # Recalculate urgency level with adjusted score
        if adjusted_score >= self.keyword_classifier.urgency_config.critical_threshold:
            urgency_level = "Critical"
            response_sla = 1
            recommended_action = "Immediate escalation required. Notify on-call team."
        elif adjusted_score >= self.keyword_classifier.urgency_config.high_threshold:
            urgency_level = "High"
            response_sla = 4
            recommended_action = "Priority response needed. Escalate if not resolved in 2 hours."
        elif adjusted_score >= self.keyword_classifier.urgency_config.medium_threshold:
            urgency_level = "Medium"
            response_sla = 24
            recommended_action = "Standard response time. Monitor for escalation."
        else:
            urgency_level = "Low"
            response_sla = 72
            recommended_action = "Low priority. Standard queue processing."
        
        return UrgencyResult(
            ticket_id=ticket_id,
            urgency_level=urgency_level,
            urgency_score=adjusted_score,
            confidence=keyword_result.confidence,
            contributing_factors=keyword_result.contributing_factors,
            recommended_action=recommended_action,
            response_sla=response_sla
        )
    
    def _extract_features(self, texts: List[str]) -> np.ndarray:
        """
        Extract features for ML classification.
        
        Args:
            texts: List of texts to extract features from
            
        Returns:
            Feature matrix
        """
        features = []
        
        for text in texts:
            text_lower = text.lower()
            
            # Feature vector
            feature = [
                # Keyword counts
                len(re.findall(r"\b(urgent|critical|emergency|asap)\b", text_lower)),
                len(re.findall(r"\b(down|outage|crash|failed)\b", text_lower)),
                len(re.findall(r"\b(issue|problem|error|broken)\b", text_lower)),
                
                # Text characteristics
                len(text),
                len(text.split()),
                text.count('!'),
                text.count('?'),
                
                # Normalized scores
                self._count_patterns(text_lower, 
                    self.keyword_classifier.CRITICAL_PATTERNS),
                self._count_patterns(text_lower, 
                    self.keyword_classifier.HIGH_PATTERNS),
                self._count_patterns(text_lower, 
                    self.keyword_classifier.MEDIUM_PATTERNS),
                self._count_patterns(text_lower, 
                    self.keyword_classifier.LOW_PATTERNS)
            ]
            
            features.append(feature)
        
        return np.array(features)
    
    def _count_patterns(
        self, 
        text: str, 
        patterns: Dict[str, float]
    ) -> float:
        """
        Count pattern matches in text.
        
        Args:
            text: Text to search
            patterns: Pattern dictionary
            
        Returns:
            Total pattern count
        """
        count = 0
        for pattern in patterns.keys():
            matches = re.findall(pattern, text, re.IGNORECASE)
            count += len(matches)
        return count


# =============================================================================
# URGENCY CLASSIFICATION PIPELINE
# =============================================================================

class UrgencyClassificationPipeline:
    """
    Pipeline for batch urgency classification of support tickets.
    
    Provides efficient batch processing with progress tracking and
    result aggregation.
    """
    
    def __init__(self, use_ml: bool = False):
        """
        Initialize the urgency classification pipeline.
        
        Args:
            use_ml: Whether to use ML-based classification
        """
        self.use_ml = use_ml
        
        if use_ml:
            self.classifier = EnsembleUrgencyClassifier()
        else:
            self.classifier = UrgencyKeywordClassifier()
        
        logger.info(f"Initialized UrgencyClassificationPipeline (ML: {use_ml})")
    
    def classify_tickets(
        self,
        texts: List[str],
        ticket_ids: List[str] = None,
        sentiment_scores: List[float] = None,
        show_progress: bool = True
    ) -> List[UrgencyResult]:
        """
        Classify urgency for multiple tickets.
        
        Args:
            texts: List of ticket texts
            ticket_ids: Optional list of ticket IDs
            sentiment_scores: Optional list of sentiment scores
            show_progress: Whether to show progress bar
            
        Returns:
            List of UrgencyResult objects
        """
        if ticket_ids is None:
            ticket_ids = [f"TKT-{i:06d}" for i in range(len(texts))]
        
        if sentiment_scores is None:
            sentiment_scores = [0.0] * len(texts)
        
        results = []
        
        iterator = tqdm(zip(texts, ticket_ids, sentiment_scores), 
                       total=len(texts),
                       desc="Classifying urgency") if show_progress else zip(texts, ticket_ids, sentiment_scores)
        
        for text, ticket_id, sentiment in iterator:
            try:
                if self.use_ml and isinstance(self.classifier, EnsembleUrgencyClassifier):
                    result = self.classifier.classify(text, ticket_id, sentiment)
                else:
                    result = self.classifier.classify(text, ticket_id)
                results.append(result)
            except Exception as e:
                logger.error(f"Error classifying ticket {ticket_id}: {e}")
                results.append(UrgencyResult(ticket_id=ticket_id))
        
        return results
    
    def classify_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str = "full_text",
        id_column: str = "ticket_id",
        sentiment_column: str = "sentiment_score",
        show_progress: bool = True
    ) -> pd.DataFrame:
        """
        Add urgency classification columns to DataFrame.
        
        Args:
            df: DataFrame with ticket data
            text_column: Column containing text
            id_column: Column containing ticket IDs
            sentiment_column: Column containing sentiment scores
            show_progress: Whether to show progress bar
            
        Returns:
            DataFrame with urgency columns added
        """
        result_df = df.copy()
        
        texts = result_df[text_column].fillna("").tolist()
        ticket_ids = result_df[id_column].tolist() if id_column in result_df.columns else None
        sentiment_scores = result_df[sentiment_column].tolist() if sentiment_column in result_df.columns else None
        
        urgency_results = self.classify_tickets(
            texts, ticket_ids, sentiment_scores, show_progress
        )
        
        # Add urgency columns
        result_df["urgency_level"] = [r.urgency_level for r in urgency_results]
        result_df["urgency_score"] = [r.urgency_score for r in urgency_results]
        result_df["urgency_confidence"] = [r.confidence for r in urgency_results]
        result_df["response_sla_hours"] = [r.response_sla for r in urgency_results]
        result_df["recommended_action"] = [r.recommended_action for r in urgency_results]
        result_df["contributing_factors"] = [str(r.contributing_factors) for r in urgency_results]
        
        # Summary statistics
        urgency_dist = result_df["urgency_level"].value_counts()
        logger.info(f"Urgency distribution: {urgency_dist.to_dict()}")
        
        return result_df
    
    def get_summary_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate summary statistics for urgency classification.
        
        Args:
            df: DataFrame with urgency results
            
        Returns:
            Dictionary of summary statistics
        """
        stats = {
            "total_tickets": len(df),
            "urgency_distribution": df["urgency_level"].value_counts().to_dict(),
            "avg_urgency_score": float(df["urgency_score"].mean()),
            "avg_confidence": float(df["urgency_confidence"].mean()),
            "critical_count": int((df["urgency_level"] == "Critical").sum()),
            "high_count": int((df["urgency_level"] == "High").sum()),
            "avg_response_sla": float(df["response_sla_hours"].mean())
        }
        
        return stats


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def classify_urgency(text: str, ticket_id: str = "") -> UrgencyResult:
    """
    Classify urgency for a single text.
    
    Args:
        text: Text to classify
        ticket_id: Optional ticket identifier
        
    Returns:
        UrgencyResult object
    """
    classifier = UrgencyKeywordClassifier()
    return classifier.classify(text, ticket_id)


def batch_classify_urgency(
    texts: List[str],
    ticket_ids: List[str] = None
) -> List[UrgencyResult]:
    """
    Classify urgency for multiple texts.
    
    Args:
        texts: List of texts to classify
        ticket_ids: Optional list of ticket IDs
        
    Returns:
        List of UrgencyResult objects
    """
    pipeline = UrgencyClassificationPipeline()
    return pipeline.classify_tickets(texts, ticket_ids)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Test the urgency classifier
    print("=" * 60)
    print("Urgency Classifier Test")
    print("=" * 60)
    
    test_texts = [
        "URGENT: Our production server is down! This is a critical outage affecting all users!",
        "I need a refund for my last purchase. This is unacceptable.",
        "Quick question about my subscription - how do I upgrade?",
        "Emergency: We've detected unauthorized access to our account!",
        "The app is running a bit slow today, just wanted to let you know.",
        "I have a feature request: can you add dark mode?"
    ]
    
    classifier = UrgencyKeywordClassifier()
    
    print("\nClassifying test texts:")
    for i, text in enumerate(test_texts, 1):
        result = classifier.classify(text, f"TKT-{i:03d}")
        print(f"\n[Text {i}]: {text[:50]}...")
        print(f"  Urgency: {result.urgency_level} (Score: {result.urgency_score:.3f})")
        print(f"  Confidence: {result.confidence:.2f}")
        print(f"  Response SLA: {result.response_sla} hours")
        print(f"  Action: {result.recommended_action}")
        if result.contributing_factors:
            print(f"  Factors: {', '.join(result.contributing_factors)}")
    
    print("\n" + "=" * 60)
    print("Test Complete!")
