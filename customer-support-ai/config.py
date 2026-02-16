"""
Configuration settings for Customer Support AI System.

This module centralizes all configuration parameters, file paths,
model settings, and thresholds for the ticket analysis pipeline.

Author: Customer Support AI Team
Version: 1.0.0
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any


# =============================================================================
# PATH CONFIGURATION
# =============================================================================

# Base directory (cross-platform compatible)
BASE_DIR = Path(__file__).parent.resolve()

# Data directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUT_DIR = DATA_DIR / "output"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

# File paths
SAMPLE_DATA_PATH = RAW_DATA_DIR / "sample_tickets.csv"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "processed_tickets.csv"
ANALYSIS_OUTPUT_PATH = OUTPUT_DIR / "analysis_results.csv"
DASHBOARD_OUTPUT_PATH = OUTPUT_DIR / "dashboard_report.html"
TREND_OUTPUT_PATH = OUTPUT_DIR / "trend_analysis.csv"


# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

@dataclass
class ModelConfig:
    """Configuration for NLP and ML models."""
    
    # Sentence transformer model for embeddings
    embedding_model: str = "all-MiniLM-L6-v2"
    
    # Sentiment analysis
    sentiment_model: str = "vader"  # Options: "vader", "textblob", "transformers"
    
    # Classification model
    classifier_type: str = "random_forest"  # Options: "random_forest", "logistic_regression", "svm"
    
    # Model hyperparameters
    random_state: int = 42
    test_size: float = 0.2
    cross_validation_folds: int = 5
    
    # Embedding settings
    max_sequence_length: int = 512
    embedding_batch_size: int = 32


# =============================================================================
# URGENCY CLASSIFICATION CONFIGURATION
# =============================================================================

@dataclass
class UrgencyConfig:
    """Configuration for urgency level classification."""
    
    # Urgency levels
    levels: List[str] = field(default_factory=lambda: ["Critical", "High", "Medium", "Low"])
    
    # Keywords that indicate urgency (weighted scoring)
    critical_keywords: List[str] = field(default_factory=lambda: [
        "urgent", "emergency", "critical", "asap", "immediately", "down",
        "outage", "crash", "data loss", "security breach", "hacked",
        "payment failed", "cannot access", "system down", "production"
    ])
    
    high_keywords: List[str] = field(default_factory=lambda: [
        "important", "soon", "quickly", "priority", "blocking",
        "deadline", "meeting", "presentation", "deadline today",
        "escalate", "manager", "complaint", "refund", "legal"
    ])
    
    medium_keywords: List[str] = field(default_factory=lambda: [
        "issue", "problem", "help", "question", "need assistance",
        "not working", "error", "bug", "broken", "failed"
    ])
    
    low_keywords: List[str] = field(default_factory=lambda: [
        "question", "inquiry", "wondering", "suggestion", "feedback",
        "feature request", "enhancement", "minor", "cosmetic"
    ])
    
    # Thresholds for urgency scoring
    critical_threshold: float = 0.8
    high_threshold: float = 0.6
    medium_threshold: float = 0.4


# =============================================================================
# SENTIMENT ANALYSIS CONFIGURATION
# =============================================================================

@dataclass
class SentimentConfig:
    """Configuration for sentiment analysis."""
    
    # Sentiment categories
    categories: List[str] = field(default_factory=lambda: ["Very Negative", "Negative", "Neutral", "Positive", "Very Positive"])
    
    # Thresholds for sentiment classification
    very_negative_threshold: float = -0.6
    negative_threshold: float = -0.2
    positive_threshold: float = 0.2
    very_positive_threshold: float = 0.6
    
    # Churn risk thresholds
    churn_risk_high_threshold: float = 0.7
    churn_risk_medium_threshold: float = 0.4
    
    # At-risk customer flags
    at_risk_sentiment_threshold: float = -0.3
    at_risk_urgency_weight: float = 0.3
    at_risk_history_weight: float = 0.3


# =============================================================================
# CHURN RISK CONFIGURATION
# =============================================================================

@dataclass
class ChurnRiskConfig:
    """Configuration for churn risk prediction."""
    
    # Risk levels
    risk_levels: List[str] = field(default_factory=lambda: ["Very High", "High", "Medium", "Low"])
    
    # Weights for churn prediction features
    sentiment_weight: float = 0.35
    urgency_weight: float = 0.25
    response_time_weight: float = 0.20
    ticket_frequency_weight: float = 0.15
    resolution_status_weight: float = 0.05
    
    # Thresholds
    high_risk_threshold: float = 0.7
    medium_risk_threshold: float = 0.4
    
    # Historical factors
    max_historical_tickets: int = 100
    recency_days: int = 30


# =============================================================================
# CATEGORY DETECTION CONFIGURATION
# =============================================================================

@dataclass
class CategoryConfig:
    """Configuration for automatic ticket categorization."""
    
    # Predefined categories
    categories: Dict[str, List[str]] = field(default_factory=lambda: {
        "Technical Issue": [
            "bug", "error", "crash", "not working", "broken", "failed",
            "exception", "timeout", "connection", "sync", "load", "performance"
        ],
        "Billing & Payments": [
            "refund", "charge", "payment", "invoice", "billing", "subscription",
            "price", "cost", "money", "credit", "debit", "transaction"
        ],
        "Account Management": [
            "login", "password", "account", "profile", "settings", "access",
            "permission", "authentication", "verification", "reset"
        ],
        "Feature Request": [
            "feature", "request", "suggestion", "enhancement", "improve",
            "add", "new", "wish", "would like", "missing"
        ],
        "Integration Issues": [
            "integration", "api", "webhook", "connect", "sync", "import",
            "export", "third-party", "plugin", "extension"
        ],
        "General Inquiry": [
            "question", "how to", "how do", "what is", "wondering",
            "curious", "information", "help", "guidance"
        ],
        "Security Concerns": [
            "security", "breach", "hacked", "unauthorized", "suspicious",
            "malware", "phishing", "privacy", "data leak", "vulnerability"
        ],
        "Performance Issues": [
            "slow", "lag", "performance", "speed", "loading", "timeout",
            "latency", "response time", "optimization"
        ]
    })
    
    # Minimum confidence for category assignment
    min_confidence: float = 0.3
    
    # Default category for unclassified tickets
    default_category: str = "Uncategorized"


# =============================================================================
# DASHBOARD CONFIGURATION
# =============================================================================

@dataclass
class DashboardConfig:
    """Configuration for dashboard and visualization."""
    
    # Figure settings
    figure_width: int = 1200
    figure_height: int = 800
    dpi: int = 100
    
    # Color schemes
    urgency_colors: Dict[str, str] = field(default_factory=lambda: {
        "Critical": "#DC2626",  # Red
        "High": "#EA580C",      # Orange
        "Medium": "#CA8A04",    # Yellow
        "Low": "#16A34A"        # Green
    })
    
    sentiment_colors: Dict[str, str] = field(default_factory=lambda: {
        "Very Negative": "#DC2626",
        "Negative": "#F97316",
        "Neutral": "#6B7280",
        "Positive": "#22C55E",
        "Very Positive": "#15803D"
    })
    
    churn_colors: Dict[str, str] = field(default_factory=lambda: {
        "Very High": "#7F1D1D",
        "High": "#DC2626",
        "Medium": "#F97316",
        "Low": "#22C55E"
    })
    
    # Trend analysis settings
    trend_window_days: int = 7
    moving_average_window: int = 3
    
    # Output format
    export_format: str = "html"  # Options: "html", "png", "pdf"


# =============================================================================
# PROCESSING CONFIGURATION
# =============================================================================

@dataclass
class ProcessingConfig:
    """Configuration for data processing pipeline."""
    
    # Batch processing
    batch_size: int = 100
    
    # Text preprocessing
    min_text_length: int = 10
    max_text_length: int = 5000
    
    # Deduplication
    similarity_threshold: float = 0.95
    
    # Parallel processing
    enable_parallel: bool = True
    max_workers: int = 4
    
    # Caching
    enable_caching: bool = True
    cache_ttl_hours: int = 24


# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================

@dataclass
class LoggingConfig:
    """Configuration for logging system."""
    
    # Log level
    log_level: str = "INFO"
    
    # Log format
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    date_format: str = "%Y-%m-%d %H:%M:%S"
    
    # Log files
    log_file: str = "customer_support_ai.log"
    error_log_file: str = "errors.log"
    
    # Rotation
    max_log_size_mb: int = 10
    backup_count: int = 5


# =============================================================================
# MAIN CONFIGURATION CLASS
# =============================================================================

@dataclass
class Config:
    """
    Main configuration class aggregating all settings.
    
    This class provides a centralized configuration object that can be
    passed throughout the application for consistent settings access.
    """
    
    model: ModelConfig = field(default_factory=ModelConfig)
    urgency: UrgencyConfig = field(default_factory=UrgencyConfig)
    sentiment: SentimentConfig = field(default_factory=SentimentConfig)
    churn: ChurnRiskConfig = field(default_factory=ChurnRiskConfig)
    category: CategoryConfig = field(default_factory=CategoryConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    
    # Project metadata
    project_name: str = "Customer Support AI"
    version: str = "1.0.0"
    author: str = "Customer Support AI Team"
    
    def create_directories(self) -> None:
        """
        Create all necessary directories for the project.
        
        Ensures data, output, models, and logs directories exist.
        """
        directories = [
            DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR,
            OUTPUT_DIR, MODELS_DIR, LOGS_DIR
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    def get_path(self, path_type: str) -> Path:
        """
        Get a specific path by type.
        
        Args:
            path_type: Type of path to retrieve (e.g., 'sample_data', 'output')
            
        Returns:
            Path object for the requested location
            
        Raises:
            ValueError: If path_type is not recognized
        """
        paths = {
            "sample_data": SAMPLE_DATA_PATH,
            "processed": PROCESSED_DATA_PATH,
            "output": ANALYSIS_OUTPUT_PATH,
            "dashboard": DASHBOARD_OUTPUT_PATH,
            "trend": TREND_OUTPUT_PATH,
            "raw_data": RAW_DATA_DIR,
            "data": DATA_DIR,
            "models": MODELS_DIR,
            "logs": LOGS_DIR
        }
        
        if path_type not in paths:
            raise ValueError(f"Unknown path type: {path_type}")
        
        return paths[path_type]


# =============================================================================
# GLOBAL CONFIGURATION INSTANCE
# =============================================================================

# Create a global configuration instance
config = Config()


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_config() -> Config:
    """
    Get the global configuration instance.
    
    Returns:
        Config: The global configuration object
    """
    return config


def initialize_project() -> None:
    """
    Initialize the project by creating all necessary directories.
    
    This function should be called at the start of the main pipeline
    to ensure all required directories exist.
    """
    config.create_directories()


# =============================================================================
# ENVIRONMENT-SPECIFIC OVERRIDES
# =============================================================================

def load_environment_overrides(env_file: str = ".env") -> None:
    """
    Load environment-specific configuration overrides.
    
    Args:
        env_file: Path to the .env file containing overrides
    """
    env_path = BASE_DIR / env_file
    
    if env_path.exists():
        from dotenv import load_dotenv
        load_dotenv(env_path)
        
        # Override configuration from environment variables
        # Example: CUSTOMER_AI_LOG_LEVEL=DEBUG
        import os
        
        if os.getenv("CUSTOMER_AI_LOG_LEVEL"):
            config.logging.log_level = os.getenv("CUSTOMER_AI_LOG_LEVEL")
        
        if os.getenv("CUSTOMER_AI_BATCH_SIZE"):
            config.processing.batch_size = int(os.getenv("CUSTOMER_AI_BATCH_SIZE"))


# =============================================================================
# CONFIGURATION VALIDATION
# =============================================================================

def validate_config() -> bool:
    """
    Validate the current configuration settings.
    
    Returns:
        bool: True if configuration is valid
        
    Raises:
        ValueError: If any configuration setting is invalid
    """
    # Validate threshold relationships
    if config.urgency.critical_threshold <= config.urgency.high_threshold:
        raise ValueError("Critical threshold must be greater than high threshold")
    
    if config.urgency.high_threshold <= config.urgency.medium_threshold:
        raise ValueError("High threshold must be greater than medium threshold")
    
    # Validate weights sum to 1.0
    total_weight = (
        config.churn.sentiment_weight +
        config.churn.urgency_weight +
        config.churn.response_time_weight +
        config.churn.ticket_frequency_weight +
        config.churn.resolution_status_weight
    )
    
    if abs(total_weight - 1.0) > 0.001:
        raise ValueError(f"Churn risk weights must sum to 1.0, got {total_weight}")
    
    return True


if __name__ == "__main__":
    # Test configuration
    print("=" * 60)
    print("Customer Support AI - Configuration Test")
    print("=" * 60)
    
    initialize_project()
    validate_config()
    
    print(f"\nProject: {config.project_name} v{config.version}")
    print(f"Base Directory: {BASE_DIR}")
    print(f"Model: {config.model.embedding_model}")
    print(f"Urgency Levels: {config.urgency.levels}")
    print(f"Categories: {list(config.category.categories.keys())}")
    print("\nConfiguration validated successfully!")
