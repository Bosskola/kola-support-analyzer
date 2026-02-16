"""
Category Detection Module for Customer Support AI System.

This module provides automatic ticket categorization using keyword
matching and semantic similarity. It assigns tickets to predefined
categories for efficient routing and reporting.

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
class CategoryResult:
    """
    Represents category classification result for a ticket.
    
    Attributes:
        ticket_id: Unique identifier for the ticket
        primary_category: Main category assignment
        secondary_category: Optional secondary category
        confidence: Confidence score for primary category
        all_scores: Dictionary of all category scores
        matched_keywords: Keywords that influenced classification
        routing_suggestion: Suggested team for handling
    """
    ticket_id: str
    primary_category: str = "Uncategorized"
    secondary_category: Optional[str] = None
    confidence: float = 0.0
    all_scores: Dict[str, float] = field(default_factory=dict)
    matched_keywords: List[str] = field(default_factory=list)
    routing_suggestion: str = "General Support"
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert category result to dictionary format.
        
        Returns:
            Dictionary representation of the category result
        """
        return {
            "primary_category": self.primary_category,
            "secondary_category": self.secondary_category,
            "confidence": round(self.confidence, 4),
            "matched_keywords": self.matched_keywords[:5],
            "routing_suggestion": self.routing_suggestion
        }


# =============================================================================
# CATEGORY DEFINITIONS
# =============================================================================

class CategoryDefinitions:
    """
    Defines category keywords, patterns, and routing rules.
    
    Contains comprehensive definitions for support ticket categories
    with associated keywords, weights, and routing suggestions.
    """
    
    # Category definitions with keywords and weights
    CATEGORIES = {
        "Technical Issue": {
            "keywords": {
                # High weight keywords
                "bug": 1.0, "error": 1.0, "crash": 1.0, "exception": 0.9,
                "not working": 0.9, "broken": 0.9, "failed": 0.85,
                "timeout": 0.85, "connection error": 0.85,
                # Medium weight keywords
                "glitch": 0.7, "issue": 0.6, "problem": 0.6,
                "slow": 0.6, "loading": 0.5, "frozen": 0.7,
                "won't load": 0.8, "blank screen": 0.8, "stuck": 0.7,
                # Technical terms
                "sync": 0.6, "syncing": 0.6, "update failed": 0.8,
                "installation": 0.6, "configure": 0.5, "compatibility": 0.6
            },
            "routing": "Technical Support",
            "priority_boost": 0.1
        },
        
        "Billing & Payments": {
            "keywords": {
                # Payment issues
                "refund": 1.0, "charge": 0.9, "payment": 0.9, "billing": 0.9,
                "invoice": 0.85, "charged twice": 1.0, "overcharged": 1.0,
                # Subscription terms
                "subscription": 0.8, "renewal": 0.8, "cancel subscription": 0.9,
                "upgrade": 0.7, "downgrade": 0.7, "plan": 0.6,
                # Financial terms
                "price": 0.6, "cost": 0.6, "money": 0.5, "credit": 0.7,
                "debit": 0.7, "transaction": 0.8, "receipt": 0.7
            },
            "routing": "Billing Support",
            "priority_boost": 0.15
        },
        
        "Account Management": {
            "keywords": {
                # Login issues
                "login": 0.9, "log in": 0.9, "signin": 0.9, "sign in": 0.9,
                "password": 0.9, "reset password": 1.0, "forgot password": 1.0,
                "locked out": 0.95, "cannot access": 0.9, "access denied": 0.95,
                # Account settings
                "account": 0.7, "profile": 0.6, "settings": 0.6,
                "update profile": 0.7, "change email": 0.8, "change password": 0.8,
                # Authentication
                "authentication": 0.8, "verification": 0.7, "verify": 0.7,
                "two-factor": 0.85, "2fa": 0.85, "mfa": 0.85
            },
            "routing": "Account Support",
            "priority_boost": 0.1
        },
        
        "Feature Request": {
            "keywords": {
                # Request language
                "feature request": 1.0, "suggestion": 0.8, "enhancement": 0.9,
                "new feature": 0.95, "add feature": 0.9, "would be great": 0.6,
                # Wish list
                "wish": 0.6, "would like": 0.6, "could you add": 0.8,
                "missing": 0.5, "not available": 0.5, "need ability": 0.7,
                # Improvement
                "improve": 0.7, "better": 0.5, "more options": 0.6,
                "customization": 0.6, "customize": 0.6
            },
            "routing": "Product Team",
            "priority_boost": -0.1
        },
        
        "Integration Issues": {
            "keywords": {
                # Integration terms
                "integration": 1.0, "api": 0.9, "webhook": 0.9,
                "connect": 0.7, "syncing": 0.8, "third-party": 0.85,
                # Import/export
                "import": 0.8, "export": 0.8, "data transfer": 0.8,
                "migration": 0.85, "migrate": 0.85,
                # Platform names
                "zapier": 0.9, "slack": 0.8, "salesforce": 0.85,
                "hubspot": 0.85, "shopify": 0.85, "stripe": 0.85
            },
            "routing": "Integration Support",
            "priority_boost": 0.05
        },
        
        "General Inquiry": {
            "keywords": {
                # Question indicators
                "how do i": 0.8, "how to": 0.8, "what is": 0.7,
                "question": 0.7, "inquiry": 0.7, "wondering": 0.6,
                # Help seeking
                "help me": 0.6, "need help": 0.6, "can i": 0.6,
                "is it possible": 0.7, "does it": 0.6,
                # Information
                "information": 0.5, "clarification": 0.6, "explain": 0.6,
                "documentation": 0.7, "tutorial": 0.7, "guide": 0.6
            },
            "routing": "General Support",
            "priority_boost": 0.0
        },
        
        "Security Concerns": {
            "keywords": {
                # Security issues
                "security": 1.0, "breach": 1.0, "hacked": 1.0,
                "unauthorized": 0.95, "compromised": 1.0, "suspicious": 0.9,
                # Privacy
                "privacy": 0.85, "data leak": 1.0, "personal data": 0.8,
                # Threats
                "malware": 1.0, "phishing": 1.0, "virus": 0.95,
                "vulnerability": 0.9, "exploit": 0.9
            },
            "routing": "Security Team",
            "priority_boost": 0.25
        },
        
        "Performance Issues": {
            "keywords": {
                # Performance terms
                "slow": 0.9, "lag": 0.9, "lagging": 0.9,
                "performance": 0.85, "speed": 0.8, "latency": 0.85,
                # Load issues
                "timeout": 0.85, "time out": 0.85, "loading": 0.6,
                "taking forever": 0.9, "taking long": 0.85,
                # Resource issues
                "memory": 0.7, "cpu": 0.7, "crashes": 0.7,
                "unresponsive": 0.85, "freezing": 0.8
            },
            "routing": "Technical Support",
            "priority_boost": 0.1
        },
        
        "Shipping & Delivery": {
            "keywords": {
                # Delivery issues
                "shipping": 1.0, "delivery": 1.0, "shipped": 0.8,
                "tracking": 0.9, "package": 0.8, "order status": 0.85,
                # Problems
                "not delivered": 0.95, "late delivery": 0.95,
                "wrong address": 0.9, "lost package": 1.0,
                "damaged": 0.85, "missing item": 0.9
            },
            "routing": "Order Support",
            "priority_boost": 0.1
        },
        
        "Product Defect": {
            "keywords": {
                # Defect indicators
                "defective": 1.0, "damaged": 0.9, "broken": 0.8,
                "not working properly": 0.9, "malfunction": 0.95,
                # Quality issues
                "poor quality": 0.85, "quality issue": 0.85,
                "doesn't work": 0.85, "stopped working": 0.9,
                # Replacement
                "replacement": 0.85, "exchange": 0.8, "return": 0.7
            },
            "routing": "Product Support",
            "priority_boost": 0.15
        }
    }
    
    # Routing team assignments
    ROUTING_TEAMS = {
        "Technical Support": {"sla_hours": 4, "expertise": "Technical"},
        "Billing Support": {"sla_hours": 2, "expertise": "Finance"},
        "Account Support": {"sla_hours": 4, "expertise": "Account Management"},
        "Product Team": {"sla_hours": 72, "expertise": "Product Development"},
        "Integration Support": {"sla_hours": 8, "expertise": "Technical"},
        "General Support": {"sla_hours": 24, "expertise": "General"},
        "Security Team": {"sla_hours": 1, "expertise": "Security"},
        "Order Support": {"sla_hours": 4, "expertise": "Operations"},
        "Product Support": {"sla_hours": 8, "expertise": "Quality"}
    }
    
    @classmethod
    def get_categories(cls) -> List[str]:
        """
        Get list of all category names.
        
        Returns:
            List of category names
        """
        return list(cls.CATEGORIES.keys())
    
    @classmethod
    def get_routing_info(cls, category: str) -> Dict[str, Any]:
        """
        Get routing information for a category.
        
        Args:
            category: Category name
            
        Returns:
            Routing information dictionary
        """
        category_info = cls.CATEGORIES.get(category, {})
        team = category_info.get("routing", "General Support")
        return cls.ROUTING_TEAMS.get(team, {"sla_hours": 24, "expertise": "General"})


# =============================================================================
# KEYWORD-BASED CLASSIFIER
# =============================================================================

class KeywordCategoryClassifier:
    """
    Classifies tickets into categories using keyword matching.
    
    Uses weighted keyword matching with fuzzy matching support
    for robust category classification.
    """
    
    def __init__(self):
        """Initialize the keyword classifier."""
        self.category_config = config.category
        self.definitions = CategoryDefinitions
        logger.info("Initialized KeywordCategoryClassifier")
    
    def classify(
        self, 
        text: str, 
        ticket_id: str = ""
    ) -> CategoryResult:
        """
        Classify ticket text into a category.
        
        Args:
            text: Ticket text to classify
            ticket_id: Optional ticket identifier
            
        Returns:
            CategoryResult with classification
        """
        text_lower = text.lower()
        
        # Calculate scores for each category
        category_scores = {}
        matched_keywords_all = {}
        
        for category, info in self.definitions.CATEGORIES.items():
            score, matched = self._calculate_category_score(
                text_lower, 
                info["keywords"]
            )
            category_scores[category] = score
            if matched:
                matched_keywords_all[category] = matched
        
        # Find primary and secondary categories
        sorted_categories = sorted(
            category_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        primary_category = sorted_categories[0][0]
        primary_score = sorted_categories[0][1]
        
        secondary_category = None
        if len(sorted_categories) > 1 and sorted_categories[1][1] > 0.1:
            secondary_category = sorted_categories[1][0]
        
        # Determine confidence
        if primary_score < self.category_config.min_confidence:
            primary_category = self.category_config.default_category
            confidence = 0.0
        else:
            # Confidence based on score and separation from second best
            if len(sorted_categories) > 1:
                separation = primary_score - sorted_categories[1][1]
                confidence = min(1.0, primary_score + separation * 0.5)
            else:
                confidence = min(1.0, primary_score)
        
        # Get routing suggestion
        routing = self.definitions.CATEGORIES.get(
            primary_category, 
            {"routing": "General Support"}
        ).get("routing", "General Support")
        
        return CategoryResult(
            ticket_id=ticket_id,
            primary_category=primary_category,
            secondary_category=secondary_category,
            confidence=confidence,
            all_scores=category_scores,
            matched_keywords=matched_keywords_all.get(primary_category, []),
            routing_suggestion=routing
        )
    
    def _calculate_category_score(
        self, 
        text: str, 
        keywords: Dict[str, float]
    ) -> Tuple[float, List[str]]:
        """
        Calculate category score based on keyword matches.
        
        Args:
            text: Text to analyze
            keywords: Dictionary of keywords and weights
            
        Returns:
            Tuple of (score, matched_keywords)
        """
        matched_keywords = []
        total_weight = 0.0
        matched_weight = 0.0
        
        for keyword, weight in keywords.items():
            # Check for keyword presence
            if keyword in text:
                matched_keywords.append(keyword)
                matched_weight += weight
            
            total_weight += weight
        
        # Normalize score
        if total_weight > 0:
            # Score based on matched weight
            score = matched_weight / max(total_weight, matched_weight * 2)
            
            # Boost for multiple matches
            if len(matched_keywords) > 1:
                score = min(1.0, score * (1 + 0.1 * len(matched_keywords)))
        else:
            score = 0.0
        
        return score, matched_keywords


# =============================================================================
# SEMANTIC CATEGORY CLASSIFIER
# =============================================================================

class SemanticCategoryClassifier:
    """
    Classifies tickets using semantic similarity.
    
    Uses sentence embeddings to compute semantic similarity between
    ticket text and category descriptions.
    """
    
    def __init__(self, use_embeddings: bool = True):
        """
        Initialize the semantic classifier.
        
        Args:
            use_embeddings: Whether to use sentence embeddings
        """
        self.use_embeddings = use_embeddings
        self.definitions = CategoryDefinitions
        self.model = None
        self.category_embeddings = None
        
        if use_embeddings:
            self._initialize_model()
        
        logger.info(f"Initialized SemanticCategoryClassifier (embeddings: {use_embeddings})")
    
    def _initialize_model(self) -> None:
        """Initialize the sentence transformer model."""
        try:
            from sentence_transformers import SentenceTransformer
            
            model_name = config.model.embedding_model
            self.model = SentenceTransformer(model_name)
            logger.info(f"Loaded embedding model: {model_name}")
            
            # Pre-compute category embeddings
            self._compute_category_embeddings()
            
        except ImportError:
            logger.warning("sentence-transformers not available. Using keyword-only classification.")
            self.use_embeddings = False
        except Exception as e:
            logger.warning(f"Could not load embedding model: {e}")
            self.use_embeddings = False
    
    def _compute_category_embeddings(self) -> None:
        """Compute embeddings for category descriptions."""
        # Create category descriptions
        category_descriptions = []
        self.category_names = []
        
        for category, info in self.definitions.CATEGORIES.items():
            # Combine keywords into a description
            keywords = list(info["keywords"].keys())
            description = f"{category}: {' '.join(keywords[:10])}"
            category_descriptions.append(description)
            self.category_names.append(category)
        
        # Compute embeddings
        self.category_embeddings = self.model.encode(
            category_descriptions,
            convert_to_numpy=True
        )
        
        logger.info("Computed category embeddings")
    
    def classify(
        self, 
        text: str, 
        ticket_id: str = ""
    ) -> CategoryResult:
        """
        Classify ticket using semantic similarity.
        
        Args:
            text: Ticket text to classify
            ticket_id: Optional ticket identifier
            
        Returns:
            CategoryResult with classification
        """
        if not self.use_embeddings or self.model is None:
            # Fall back to keyword classifier
            keyword_classifier = KeywordCategoryClassifier()
            return keyword_classifier.classify(text, ticket_id)
        
        # Compute text embedding
        text_embedding = self.model.encode([text], convert_to_numpy=True)[0]
        
        # Compute similarities
        from sklearn.metrics.pairwise import cosine_similarity
        similarities = cosine_similarity([text_embedding], self.category_embeddings)[0]
        
        # Get top categories
        top_indices = similarities.argsort()[::-1]
        
        primary_idx = top_indices[0]
        primary_category = self.category_names[primary_idx]
        primary_score = similarities[primary_idx]
        
        secondary_idx = top_indices[1] if len(top_indices) > 1 else None
        secondary_category = self.category_names[secondary_idx] if secondary_idx is not None else None
        
        # Get routing
        routing = self.definitions.CATEGORIES.get(
            primary_category, 
            {"routing": "General Support"}
        ).get("routing", "General Support")
        
        # Create score dictionary
        all_scores = {
            self.category_names[i]: float(similarities[i]) 
            for i in range(len(self.category_names))
        }
        
        return CategoryResult(
            ticket_id=ticket_id,
            primary_category=primary_category,
            secondary_category=secondary_category,
            confidence=float(primary_score),
            all_scores=all_scores,
            matched_keywords=[],
            routing_suggestion=routing
        )


# =============================================================================
# ENSEMBLE CATEGORY CLASSIFIER
# =============================================================================

class EnsembleCategoryClassifier:
    """
    Ensemble classifier combining keyword and semantic approaches.
    
    Provides robust classification by combining multiple methods.
    """
    
    def __init__(self, use_semantic: bool = True):
        """
        Initialize the ensemble classifier.
        
        Args:
            use_semantic: Whether to use semantic classification
        """
        self.keyword_classifier = KeywordCategoryClassifier()
        self.semantic_classifier = SemanticCategoryClassifier(
            use_embeddings=use_semantic
        )
        self.definitions = CategoryDefinitions
        
        logger.info("Initialized EnsembleCategoryClassifier")
    
    def classify(
        self, 
        text: str, 
        ticket_id: str = ""
    ) -> CategoryResult:
        """
        Classify using ensemble approach.
        
        Args:
            text: Ticket text to classify
            ticket_id: Optional ticket identifier
            
        Returns:
            CategoryResult with combined classification
        """
        # Get keyword classification
        keyword_result = self.keyword_classifier.classify(text, ticket_id)
        
        # Get semantic classification if available
        if self.semantic_classifier.use_embeddings:
            semantic_result = self.semantic_classifier.classify(text, ticket_id)
            
            # Combine scores (weight keyword higher for precision)
            combined_scores = {}
            for cat in keyword_result.all_scores.keys():
                kw_score = keyword_result.all_scores.get(cat, 0)
                sem_score = semantic_result.all_scores.get(cat, 0)
                combined_scores[cat] = 0.6 * kw_score + 0.4 * sem_score
            
            # Find best category
            best_category = max(combined_scores.keys(), key=lambda k: combined_scores[k])
            best_score = combined_scores[best_category]
            
            # Get second best
            sorted_cats = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
            secondary = sorted_cats[1][0] if len(sorted_cats) > 1 and sorted_cats[1][1] > 0.1 else None
            
            # Get routing
            routing = self.definitions.CATEGORIES.get(
                best_category, 
                {"routing": "General Support"}
            ).get("routing", "General Support")
            
            return CategoryResult(
                ticket_id=ticket_id,
                primary_category=best_category,
                secondary_category=secondary,
                confidence=best_score,
                all_scores=combined_scores,
                matched_keywords=keyword_result.matched_keywords,
                routing_suggestion=routing
            )
        else:
            return keyword_result


# =============================================================================
# CATEGORY CLASSIFICATION PIPELINE
# =============================================================================

class CategoryClassificationPipeline:
    """
    Pipeline for batch category classification.
    
    Provides efficient batch processing with progress tracking.
    """
    
    def __init__(self, use_semantic: bool = True):
        """
        Initialize the classification pipeline.
        
        Args:
            use_semantic: Whether to use semantic classification
        """
        self.classifier = EnsembleCategoryClassifier(use_semantic=use_semantic)
        logger.info("Initialized CategoryClassificationPipeline")
    
    def classify_tickets(
        self,
        texts: List[str],
        ticket_ids: List[str] = None,
        show_progress: bool = True
    ) -> List[CategoryResult]:
        """
        Classify multiple tickets.
        
        Args:
            texts: List of ticket texts
            ticket_ids: Optional list of ticket IDs
            show_progress: Whether to show progress bar
            
        Returns:
            List of CategoryResult objects
        """
        if ticket_ids is None:
            ticket_ids = [f"TKT-{i:06d}" for i in range(len(texts))]
        
        results = []
        
        iterator = tqdm(
            zip(texts, ticket_ids), 
            total=len(texts),
            desc="Classifying categories"
        ) if show_progress else zip(texts, ticket_ids)
        
        for text, ticket_id in iterator:
            try:
                result = self.classifier.classify(text, ticket_id)
                results.append(result)
            except Exception as e:
                logger.error(f"Error classifying ticket {ticket_id}: {e}")
                results.append(CategoryResult(ticket_id=ticket_id))
        
        return results
    
    def classify_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str = "full_text",
        id_column: str = "ticket_id",
        show_progress: bool = True
    ) -> pd.DataFrame:
        """
        Add category columns to DataFrame.
        
        Args:
            df: DataFrame with ticket data
            text_column: Column containing text
            id_column: Column containing ticket IDs
            show_progress: Whether to show progress bar
            
        Returns:
            DataFrame with category columns added
        """
        result_df = df.copy()
        
        texts = result_df[text_column].fillna("").tolist()
        ticket_ids = result_df[id_column].tolist() if id_column in result_df.columns else None
        
        category_results = self.classify_tickets(texts, ticket_ids, show_progress)
        
        # Add category columns
        result_df["category"] = [r.primary_category for r in category_results]
        result_df["secondary_category"] = [r.secondary_category for r in category_results]
        result_df["category_confidence"] = [r.confidence for r in category_results]
        result_df["routing_team"] = [r.routing_suggestion for r in category_results]
        result_df["matched_keywords"] = [str(r.matched_keywords[:5]) for r in category_results]
        
        # Category distribution
        cat_dist = result_df["category"].value_counts()
        logger.info(f"Category distribution: {cat_dist.to_dict()}")
        
        return result_df
    
    def get_summary_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate summary statistics for classification.
        
        Args:
            df: DataFrame with category results
            
        Returns:
            Dictionary of summary statistics
        """
        stats = {
            "total_tickets": len(df),
            "category_distribution": df["category"].value_counts().to_dict(),
            "avg_confidence": float(df["category_confidence"].mean()),
            "routing_distribution": df["routing_team"].value_counts().to_dict(),
            "multicategory_count": int(df["secondary_category"].notna().sum()),
            "uncategorized_count": int((df["category"] == "Uncategorized").sum())
        }
        
        return stats


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def classify_category(text: str, ticket_id: str = "") -> CategoryResult:
    """
    Classify a single ticket text.
    
    Args:
        text: Text to classify
        ticket_id: Optional ticket identifier
        
    Returns:
        CategoryResult object
    """
    classifier = KeywordCategoryClassifier()
    return classifier.classify(text, ticket_id)


def batch_classify_categories(
    texts: List[str],
    ticket_ids: List[str] = None
) -> List[CategoryResult]:
    """
    Classify multiple ticket texts.
    
    Args:
        texts: List of texts to classify
        ticket_ids: Optional list of ticket IDs
        
    Returns:
        List of CategoryResult objects
    """
    pipeline = CategoryClassificationPipeline(use_semantic=False)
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
    
    # Test the category classifier
    print("=" * 60)
    print("Category Classifier Test")
    print("=" * 60)
    
    test_texts = [
        "I found a bug in the payment processing. It crashes when I try to checkout.",
        "How do I upgrade my subscription to the enterprise plan?",
        "I was charged twice for my monthly subscription. I need a refund.",
        "I can't login to my account. It says my password is incorrect but I'm sure it's right.",
        "Would be great if you could add dark mode to the application.",
        "I noticed unauthorized charges on my account. I think my account was hacked!",
        "The application is very slow today. Pages are taking forever to load."
    ]
    
    classifier = KeywordCategoryClassifier()
    
    print("\nClassifying test texts:")
    for i, text in enumerate(test_texts, 1):
        result = classifier.classify(text, f"TKT-{i:03d}")
        print(f"\n[Text {i}]: {text[:50]}...")
        print(f"  Category: {result.primary_category}")
        print(f"  Confidence: {result.confidence:.2f}")
        print(f"  Routing: {result.routing_suggestion}")
        if result.matched_keywords:
            print(f"  Keywords: {', '.join(result.matched_keywords[:5])}")
    
    print("\n" + "=" * 60)
    print("Test Complete!")
