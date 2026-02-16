"""
Sentiment Analysis Module for Customer Support AI System.

This module provides sentiment analysis capabilities for customer support
tickets using multiple approaches including VADER, TextBlob, and
transformer-based models for accurate sentiment classification.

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
class SentimentResult:
    """
    Represents sentiment analysis results for a single text.
    
    Attributes:
        text: The analyzed text
        sentiment_score: Numerical sentiment score (-1 to 1)
        sentiment_label: Categorical sentiment label
        confidence: Confidence score for the prediction
        emotions: Dictionary of detected emotions
        key_phrases: List of sentiment-bearing phrases
        is_at_risk: Whether this indicates an at-risk customer
    """
    text: str
    sentiment_score: float = 0.0
    sentiment_label: str = "Neutral"
    confidence: float = 0.0
    emotions: Dict[str, float] = field(default_factory=dict)
    key_phrases: List[str] = field(default_factory=list)
    is_at_risk: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert sentiment result to dictionary format.
        
        Returns:
            Dictionary representation of the sentiment result
        """
        return {
            "sentiment_score": round(self.sentiment_score, 4),
            "sentiment_label": self.sentiment_label,
            "confidence": round(self.confidence, 4),
            "is_at_risk": self.is_at_risk,
            "emotions": self.emotions,
            "key_phrases": self.key_phrases
        }


# =============================================================================
# BASE SENTIMENT ANALYZER
# =============================================================================

class BaseSentimentAnalyzer:
    """
    Base class for sentiment analyzers.
    
    Provides common functionality for text preprocessing and
    sentiment classification.
    """
    
    # Sentiment-bearing phrases for customer support context
    NEGATIVE_PHRASES = [
        "very disappointed", "extremely frustrated", "completely unsatisfied",
        "worst service", "never again", "cancel my subscription",
        "waste of money", "terrible experience", "horrible support",
        "worst company", "don't recommend", "absolutely unacceptable",
        "total disaster", "completely broken", "nothing works",
        "lost all my data", "major issue", "serious problem",
        "this is unacceptable", "completely unacceptable", "furious",
        "outraged", "will be reporting", "legal action", "complaint",
        "demand a refund", "want my money back", "escalate this",
        "speak to manager", "better business bureau", "attorney"
    ]
    
    POSITIVE_PHRASES = [
        "thank you", "great service", "excellent support", "very helpful",
        "appreciate your help", "resolved quickly", "amazing team",
        "best support", "highly recommend", "outstanding service",
        "perfect solution", "exactly what I needed", "works perfectly",
        "so helpful", "very impressed", "love this product",
        "excellent experience", "fantastic support", "quick response",
        "professional team", "great job", "well done", "awesome"
    ]
    
    # Emotion indicators
    EMOTION_PATTERNS = {
        "anger": [
            r"\b(angry|furious|outraged|mad|livid|irate)\b",
            r"\b(hate|loathe|despise)\b",
            r"\!{2,}",  # Multiple exclamation marks
            r"\b(stupid|idiotic|ridiculous|pathetic)\b"
        ],
        "frustration": [
            r"\b(frustrated|annoyed|irritated|fed up)\b",
            r"\b(trying to|attempted to|multiple times)\b",
            r"\b(still not working|still broken|same issue)\b"
        ],
        "disappointment": [
            r"\b(disappointed|let down|underwhelmed)\b",
            r"\b(expected better|thought it would)\b",
            r"\b(not what I|different from)\b"
        ],
        "anxiety": [
            r"\b(worried|concerned|anxious|nervous)\b",
            r"\b(urgent|emergency|asap|immediately)\b",
            r"\b(please help|need help|really need)\b"
        ],
        "gratitude": [
            r"\b(thank|thanks|grateful|appreciate)\b",
            r"\b(amazing|wonderful|fantastic|excellent)\b"
        ],
        "satisfaction": [
            r"\b(satisfied|happy|pleased|content)\b",
            r"\b(resolved|fixed|working|solved)\b"
        ]
    }
    
    def __init__(self):
        """Initialize the base sentiment analyzer."""
        self.sentiment_config = config.sentiment
        logger.info(f"Initialized {self.__class__.__name__}")
    
    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text for sentiment analysis.
        
        Args:
            text: Raw text to preprocess
            
        Returns:
            Preprocessed text
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase for pattern matching
        text = text.strip()
        
        return text
    
    def classify_sentiment(self, score: float) -> str:
        """
        Classify sentiment score into a category.
        
        Args:
            score: Sentiment score (-1 to 1)
            
        Returns:
            Sentiment category label
        """
        if score <= self.sentiment_config.very_negative_threshold:
            return "Very Negative"
        elif score <= self.sentiment_config.negative_threshold:
            return "Negative"
        elif score < self.sentiment_config.positive_threshold:
            return "Neutral"
        elif score < self.sentiment_config.very_positive_threshold:
            return "Positive"
        else:
            return "Very Positive"
    
    def calculate_confidence(self, score: float) -> float:
        """
        Calculate confidence score based on sentiment magnitude.
        
        Args:
            score: Sentiment score (-1 to 1)
            
        Returns:
            Confidence score (0 to 1)
        """
        # Higher magnitude = higher confidence
        magnitude = abs(score)
        
        # Apply sigmoid transformation for smoother confidence
        confidence = 1 / (1 + np.exp(-5 * (magnitude - 0.3)))
        
        return float(confidence)
    
    def detect_emotions(self, text: str) -> Dict[str, float]:
        """
        Detect emotions in text.
        
        Args:
            text: Text to analyze for emotions
            
        Returns:
            Dictionary of emotion scores
        """
        text_lower = text.lower()
        emotions = {}
        
        for emotion, patterns in self.EMOTION_PATTERNS.items():
            matches = 0
            for pattern in patterns:
                matches += len(re.findall(pattern, text_lower, re.IGNORECASE))
            
            if matches > 0:
                # Normalize emotion score
                emotions[emotion] = min(1.0, matches * 0.3)
        
        return emotions
    
    def extract_key_phrases(self, text: str) -> List[str]:
        """
        Extract sentiment-bearing key phrases.
        
        Args:
            text: Text to extract phrases from
            
        Returns:
            List of key phrases
        """
        text_lower = text.lower()
        phrases = []
        
        # Check for negative phrases
        for phrase in self.NEGATIVE_PHRASES:
            if phrase in text_lower:
                phrases.append(phrase)
        
        # Check for positive phrases
        for phrase in self.POSITIVE_PHRASES:
            if phrase in text_lower:
                phrases.append(phrase)
        
        return phrases[:10]  # Limit to top 10 phrases


# =============================================================================
# VADER SENTIMENT ANALYZER
# =============================================================================

class VaderSentimentAnalyzer(BaseSentimentAnalyzer):
    """
    Sentiment analyzer using VADER (Valence Aware Dictionary and sEntiment Reasoner).
    
    VADER is specifically designed for social media and short texts,
    making it ideal for customer support messages.
    """
    
    def __init__(self):
        """Initialize the VADER sentiment analyzer."""
        super().__init__()
        
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self.analyzer = SentimentIntensityAnalyzer()
            self.available = True
            logger.info("VADER sentiment analyzer loaded successfully")
        except ImportError:
            self.available = False
            logger.warning("VADER not available. Install with: pip install vaderSentiment")
    
    def analyze(self, text: str) -> SentimentResult:
        """
        Analyze sentiment using VADER.
        
        Args:
            text: Text to analyze
            
        Returns:
            SentimentResult object with analysis results
        """
        if not self.available:
            return self._fallback_analysis(text)
        
        # Get VADER scores
        scores = self.analyzer.polarity_scores(text)
        
        # Compound score ranges from -1 to 1
        compound_score = scores['compound']
        
        # Classify sentiment
        sentiment_label = self.classify_sentiment(compound_score)
        confidence = self.calculate_confidence(compound_score)
        
        # Detect emotions
        emotions = self.detect_emotions(text)
        
        # Extract key phrases
        key_phrases = self.extract_key_phrases(text)
        
        # Determine if at-risk
        is_at_risk = (
            compound_score < self.sentiment_config.at_risk_sentiment_threshold or
            "anger" in emotions or
            any(phrase in text.lower() for phrase in ["cancel", "legal", "attorney", "lawsuit"])
        )
        
        return SentimentResult(
            text=text,
            sentiment_score=compound_score,
            sentiment_label=sentiment_label,
            confidence=confidence,
            emotions=emotions,
            key_phrases=key_phrases,
            is_at_risk=is_at_risk
        )
    
    def _fallback_analysis(self, text: str) -> SentimentResult:
        """
        Fallback analysis when VADER is not available.
        
        Args:
            text: Text to analyze
            
        Returns:
            Basic SentimentResult
        """
        # Simple keyword-based sentiment
        text_lower = text.lower()
        
        negative_count = sum(1 for phrase in self.NEGATIVE_PHRASES if phrase in text_lower)
        positive_count = sum(1 for phrase in self.POSITIVE_PHRASES if phrase in text_lower)
        
        total = negative_count + positive_count + 1
        score = (positive_count - negative_count) / total
        
        return SentimentResult(
            text=text,
            sentiment_score=score,
            sentiment_label=self.classify_sentiment(score),
            confidence=0.5,
            emotions=self.detect_emotions(text),
            key_phrases=self.extract_key_phrases(text),
            is_at_risk=score < self.sentiment_config.at_risk_sentiment_threshold
        )


# =============================================================================
# TEXTBLOB SENTIMENT ANALYZER
# =============================================================================

class TextBlobSentimentAnalyzer(BaseSentimentAnalyzer):
    """
    Sentiment analyzer using TextBlob.
    
    TextBlob provides a simple API for sentiment analysis with
    polarity and subjectivity scores.
    """
    
    def __init__(self):
        """Initialize the TextBlob sentiment analyzer."""
        super().__init__()
        
        try:
            from textblob import TextBlob
            self.TextBlob = TextBlob
            self.available = True
            logger.info("TextBlob sentiment analyzer loaded successfully")
        except ImportError:
            self.available = False
            logger.warning("TextBlob not available. Install with: pip install textblob")
    
    def analyze(self, text: str) -> SentimentResult:
        """
        Analyze sentiment using TextBlob.
        
        Args:
            text: Text to analyze
            
        Returns:
            SentimentResult object with analysis results
        """
        if not self.available:
            return self._fallback_analysis(text)
        
        # Get TextBlob sentiment
        blob = self.TextBlob(text)
        polarity = blob.sentiment.polarity
        
        # Classify sentiment
        sentiment_label = self.classify_sentiment(polarity)
        confidence = self.calculate_confidence(polarity)
        
        # Detect emotions
        emotions = self.detect_emotions(text)
        
        # Extract key phrases
        key_phrases = self.extract_key_phrases(text)
        
        # Determine if at-risk
        is_at_risk = (
            polarity < self.sentiment_config.at_risk_sentiment_threshold or
            "anger" in emotions
        )
        
        return SentimentResult(
            text=text,
            sentiment_score=polarity,
            sentiment_label=sentiment_label,
            confidence=confidence,
            emotions=emotions,
            key_phrases=key_phrases,
            is_at_risk=is_at_risk
        )
    
    def _fallback_analysis(self, text: str) -> SentimentResult:
        """
        Fallback analysis when TextBlob is not available.
        
        Args:
            text: Text to analyze
            
        Returns:
            Basic SentimentResult
        """
        text_lower = text.lower()
        
        negative_count = sum(1 for phrase in self.NEGATIVE_PHRASES if phrase in text_lower)
        positive_count = sum(1 for phrase in self.POSITIVE_PHRASES if phrase in text_lower)
        
        total = negative_count + positive_count + 1
        score = (positive_count - negative_count) / total
        
        return SentimentResult(
            text=text,
            sentiment_score=score,
            sentiment_label=self.classify_sentiment(score),
            confidence=0.5,
            emotions=self.detect_emotions(text),
            key_phrases=self.extract_key_phrases(text),
            is_at_risk=score < self.sentiment_config.at_risk_sentiment_threshold
        )


# =============================================================================
# ENSEMBLE SENTIMENT ANALYZER
# =============================================================================

class EnsembleSentimentAnalyzer(BaseSentimentAnalyzer):
    """
    Ensemble sentiment analyzer combining multiple approaches.
    
    Combines VADER and TextBlob for more robust sentiment analysis,
    weighting results based on text characteristics.
    """
    
    def __init__(self):
        """Initialize the ensemble sentiment analyzer."""
        super().__init__()
        
        self.vader = VaderSentimentAnalyzer()
        self.textblob = TextBlobSentimentAnalyzer()
        
        logger.info("Initialized Ensemble Sentiment Analyzer")
    
    def analyze(self, text: str) -> SentimentResult:
        """
        Analyze sentiment using ensemble approach.
        
        Args:
            text: Text to analyze
            
        Returns:
            SentimentResult with combined sentiment analysis
        """
        # Get results from both analyzers
        vader_result = self.vader.analyze(text) if self.vader.available else None
        textblob_result = self.textblob.analyze(text) if self.textblob.available else None
        
        # Combine results
        if vader_result and textblob_result:
            # Weight VADER higher for customer support context
            combined_score = (
                0.6 * vader_result.sentiment_score +
                0.4 * textblob_result.sentiment_score
            )
            
            # Combine confidence
            combined_confidence = max(
                vader_result.confidence,
                textblob_result.confidence
            )
            
            # Combine emotions
            emotions = vader_result.emotions.copy()
            for emotion, score in textblob_result.emotions.items():
                if emotion in emotions:
                    emotions[emotion] = max(emotions[emotion], score)
                else:
                    emotions[emotion] = score
            
            # Combine key phrases
            key_phrases = list(set(
                vader_result.key_phrases + textblob_result.key_phrases
            ))
            
            is_at_risk = vader_result.is_at_risk or textblob_result.is_at_risk
            
        elif vader_result:
            combined_score = vader_result.sentiment_score
            combined_confidence = vader_result.confidence
            emotions = vader_result.emotions
            key_phrases = vader_result.key_phrases
            is_at_risk = vader_result.is_at_risk
            
        elif textblob_result:
            combined_score = textblob_result.sentiment_score
            combined_confidence = textblob_result.confidence
            emotions = textblob_result.emotions
            key_phrases = textblob_result.key_phrases
            is_at_risk = textblob_result.is_at_risk
            
        else:
            # Ultimate fallback
            return self._keyword_fallback(text)
        
        return SentimentResult(
            text=text,
            sentiment_score=combined_score,
            sentiment_label=self.classify_sentiment(combined_score),
            confidence=combined_confidence,
            emotions=emotions,
            key_phrases=key_phrases,
            is_at_risk=is_at_risk
        )
    
    def _keyword_fallback(self, text: str) -> SentimentResult:
        """
        Ultimate fallback using keyword matching.
        
        Args:
            text: Text to analyze
            
        Returns:
            Basic SentimentResult
        """
        text_lower = text.lower()
        
        negative_count = sum(1 for phrase in self.NEGATIVE_PHRASES if phrase in text_lower)
        positive_count = sum(1 for phrase in self.POSITIVE_PHRASES if phrase in text_lower)
        
        total = negative_count + positive_count + 1
        score = (positive_count - negative_count) / total
        
        return SentimentResult(
            text=text,
            sentiment_score=score,
            sentiment_label=self.classify_sentiment(score),
            confidence=0.5,
            emotions=self.detect_emotions(text),
            key_phrases=self.extract_key_phrases(text),
            is_at_risk=score < self.sentiment_config.at_risk_sentiment_threshold
        )


# =============================================================================
# SENTIMENT ANALYSIS PIPELINE
# =============================================================================

class SentimentAnalysisPipeline:
    """
    Pipeline for batch sentiment analysis of customer support tickets.
    
    Provides efficient batch processing of tickets with progress tracking
    and result aggregation.
    """
    
    def __init__(self, analyzer_type: str = "ensemble"):
        """
        Initialize the sentiment analysis pipeline.
        
        Args:
            analyzer_type: Type of analyzer ('vader', 'textblob', 'ensemble')
        """
        self.analyzer_type = analyzer_type.lower()
        
        if self.analyzer_type == "vader":
            self.analyzer = VaderSentimentAnalyzer()
        elif self.analyzer_type == "textblob":
            self.analyzer = TextBlobSentimentAnalyzer()
        else:
            self.analyzer = EnsembleSentimentAnalyzer()
        
        logger.info(f"Initialized SentimentAnalysisPipeline with {self.analyzer_type}")
    
    def analyze_tickets(
        self, 
        texts: List[str],
        show_progress: bool = True
    ) -> List[SentimentResult]:
        """
        Analyze sentiment for multiple ticket texts.
        
        Args:
            texts: List of ticket texts to analyze
            show_progress: Whether to show progress bar
            
        Returns:
            List of SentimentResult objects
        """
        results = []
        
        iterator = tqdm(texts, desc="Analyzing sentiment") if show_progress else texts
        
        for text in iterator:
            try:
                result = self.analyzer.analyze(text)
                results.append(result)
            except Exception as e:
                logger.error(f"Error analyzing text: {e}")
                results.append(SentimentResult(text=text))
        
        return results
    
    def analyze_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str = "full_text",
        show_progress: bool = True
    ) -> pd.DataFrame:
        """
        Add sentiment analysis columns to DataFrame.
        
        Args:
            df: DataFrame with ticket data
            text_column: Column containing text to analyze
            show_progress: Whether to show progress bar
            
        Returns:
            DataFrame with sentiment columns added
        """
        result_df = df.copy()
        
        texts = result_df[text_column].fillna("").tolist()
        sentiment_results = self.analyze_tickets(texts, show_progress)
        
        # Add sentiment columns
        result_df["sentiment_score"] = [r.sentiment_score for r in sentiment_results]
        result_df["sentiment_label"] = [r.sentiment_label for r in sentiment_results]
        result_df["sentiment_confidence"] = [r.confidence for r in sentiment_results]
        result_df["is_at_risk"] = [r.is_at_risk for r in sentiment_results]
        result_df["emotions"] = [str(r.emotions) for r in sentiment_results]
        result_df["key_phrases"] = [str(r.key_phrases) for r in sentiment_results]
        
        logger.info(f"Sentiment analysis complete. At-risk tickets: {result_df['is_at_risk'].sum()}")
        
        return result_df
    
    def get_summary_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate summary statistics for sentiment analysis results.
        
        Args:
            df: DataFrame with sentiment analysis results
            
        Returns:
            Dictionary of summary statistics
        """
        stats = {
            "total_tickets": len(df),
            "sentiment_distribution": df["sentiment_label"].value_counts().to_dict(),
            "avg_sentiment_score": float(df["sentiment_score"].mean()),
            "avg_confidence": float(df["sentiment_confidence"].mean()),
            "at_risk_count": int(df["is_at_risk"].sum()),
            "at_risk_percentage": float(df["is_at_risk"].mean() * 100),
            "sentiment_std": float(df["sentiment_score"].std()),
            "min_sentiment": float(df["sentiment_score"].min()),
            "max_sentiment": float(df["sentiment_score"].max())
        }
        
        return stats


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def analyze_sentiment(text: str, analyzer_type: str = "ensemble") -> SentimentResult:
    """
    Analyze sentiment of a single text.
    
    Args:
        text: Text to analyze
        analyzer_type: Type of analyzer to use
        
    Returns:
        SentimentResult object
    """
    if analyzer_type == "vader":
        analyzer = VaderSentimentAnalyzer()
    elif analyzer_type == "textblob":
        analyzer = TextBlobSentimentAnalyzer()
    else:
        analyzer = EnsembleSentimentAnalyzer()
    
    return analyzer.analyze(text)


def batch_analyze_sentiment(
    texts: List[str],
    analyzer_type: str = "ensemble"
) -> List[SentimentResult]:
    """
    Analyze sentiment for multiple texts.
    
    Args:
        texts: List of texts to analyze
        analyzer_type: Type of analyzer to use
        
    Returns:
        List of SentimentResult objects
    """
    pipeline = SentimentAnalysisPipeline(analyzer_type=analyzer_type)
    return pipeline.analyze_tickets(texts)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Test the sentiment analyzer
    print("=" * 60)
    print("Sentiment Analyzer Test")
    print("=" * 60)
    
    test_texts = [
        "I am extremely frustrated with your service! This is completely unacceptable!",
        "Thank you so much for your help! The issue was resolved quickly.",
        "I have a question about my subscription. Can you help?",
        "This is the worst experience I've ever had. I want a refund immediately!",
        "Great support team! Very professional and helpful."
    ]
    
    analyzer = EnsembleSentimentAnalyzer()
    
    print("\nAnalyzing test texts:")
    for i, text in enumerate(test_texts, 1):
        result = analyzer.analyze(text)
        print(f"\n[Text {i}]: {text[:50]}...")
        print(f"  Sentiment: {result.sentiment_label} ({result.sentiment_score:.3f})")
        print(f"  Confidence: {result.confidence:.2f}")
        print(f"  At Risk: {result.is_at_risk}")
        if result.emotions:
            print(f"  Emotions: {result.emotions}")
    
    print("\n" + "=" * 60)
    print("Test Complete!")
