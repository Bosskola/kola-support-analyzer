"""
Data Processing Module for Customer Support AI System.

This module handles extraction, transformation, and loading (ETL) of
customer support ticket data from CSV exports. It provides robust
data cleaning, validation, and preprocessing capabilities.

Author: Customer Support AI Team
Version: 1.0.0
"""

import os
import re
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass, field

import pandas as pd
import numpy as np
from tqdm import tqdm

from config import config, DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR


# =============================================================================
# LOGGING SETUP
# =============================================================================

logger = logging.getLogger(__name__)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class TicketData:
    """
    Represents a single customer support ticket.
    
    Attributes:
        ticket_id: Unique identifier for the ticket
        customer_id: Unique identifier for the customer
        subject: Subject line of the ticket
        description: Full description/message of the ticket
        status: Current status (Open, Closed, Pending, etc.)
        priority: Original priority level
        created_at: Timestamp when ticket was created
        updated_at: Timestamp when ticket was last updated
        resolved_at: Timestamp when ticket was resolved (if applicable)
        category: Assigned category
        assigned_agent: Agent assigned to the ticket
        response_time_hours: Time to first response in hours
        resolution_time_hours: Time to resolution in hours
        customer_satisfaction: Customer satisfaction score (if available)
        tags: List of tags associated with the ticket
    """
    ticket_id: str
    customer_id: str
    subject: str
    description: str
    status: str = "Open"
    priority: str = "Medium"
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    resolved_at: Optional[datetime] = None
    category: str = "Uncategorized"
    assigned_agent: str = "Unassigned"
    response_time_hours: Optional[float] = None
    resolution_time_hours: Optional[float] = None
    customer_satisfaction: Optional[float] = None
    tags: List[str] = field(default_factory=list)
    
    def get_full_text(self) -> str:
        """
        Get the combined subject and description text.
        
        Returns:
            Combined text of subject and description
        """
        return f"{self.subject} {self.description}".strip()
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert ticket data to dictionary format.
        
        Returns:
            Dictionary representation of the ticket
        """
        return {
            "ticket_id": self.ticket_id,
            "customer_id": self.customer_id,
            "subject": self.subject,
            "description": self.description,
            "status": self.status,
            "priority": self.priority,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "resolved_at": self.resolved_at.isoformat() if self.resolved_at else None,
            "category": self.category,
            "assigned_agent": self.assigned_agent,
            "response_time_hours": self.response_time_hours,
            "resolution_time_hours": self.resolution_time_hours,
            "customer_satisfaction": self.customer_satisfaction,
            "tags": self.tags
        }


# =============================================================================
# DATA EXTRACTOR
# =============================================================================

class DataExtractor:
    """
    Extracts customer support ticket data from CSV files.
    
    This class handles reading various CSV export formats from different
    help desk platforms (Zendesk, Intercom, Freshdesk, etc.).
    """
    
    # Column name mappings for different platforms
    COLUMN_MAPPINGS = {
        "zendesk": {
            "id": "ticket_id",
            "subject": "subject",
            "description": "description",
            "status": "status",
            "priority": "priority",
            "created_at": "created_at",
            "updated_at": "updated_at",
            "requester_id": "customer_id",
            "assignee_id": "assigned_agent",
            "tags": "tags"
        },
        "intercom": {
            "id": "ticket_id",
            "conversation_parts.0.body": "description",
            "state": "status",
            "created_at": "created_at",
            "updated_at": "updated_at",
            "user.id": "customer_id",
            "assignee.id": "assigned_agent"
        },
        "freshdesk": {
            "id": "ticket_id",
            "subject": "subject",
            "description_text": "description",
            "status": "status",
            "priority": "priority",
            "created_at": "created_at",
            "updated_at": "updated_at",
            "requester_id": "customer_id",
            "responder_id": "assigned_agent"
        },
        "generic": {
            "ticket_id": "ticket_id",
            "customer_id": "customer_id",
            "subject": "subject",
            "description": "description",
            "status": "status",
            "priority": "priority",
            "created_at": "created_at",
            "updated_at": "updated_at",
            "category": "category",
            "assigned_agent": "assigned_agent",
            "response_time_hours": "response_time_hours",
            "resolution_time_hours": "resolution_time_hours",
            "customer_satisfaction": "customer_satisfaction",
            "tags": "tags"
        }
    }
    
    def __init__(self, platform: str = "generic"):
        """
        Initialize the DataExtractor.
        
        Args:
            platform: The help desk platform format (zendesk, intercom, freshdesk, generic)
        """
        self.platform = platform.lower()
        self.column_mapping = self.COLUMN_MAPPINGS.get(
            self.platform, 
            self.COLUMN_MAPPINGS["generic"]
        )
        logger.info(f"Initialized DataExtractor for platform: {self.platform}")
    
    def extract_from_csv(self, file_path: Path) -> pd.DataFrame:
        """
        Extract ticket data from a CSV file.
        
        Args:
            file_path: Path to the CSV file
            
        Returns:
            DataFrame containing the extracted ticket data
            
        Raises:
            FileNotFoundError: If the CSV file does not exist
            ValueError: If the CSV file is empty or malformed
        """
        if not file_path.exists():
            raise FileNotFoundError(f"CSV file not found: {file_path}")
        
        logger.info(f"Extracting data from: {file_path}")
        
        try:
            # Read CSV with various encodings to handle different formats
            for encoding in ['utf-8', 'latin-1', 'iso-8859-1']:
                try:
                    df = pd.read_csv(file_path, encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise ValueError(f"Could not decode CSV file: {file_path}")
            
            if df.empty:
                raise ValueError(f"CSV file is empty: {file_path}")
            
            logger.info(f"Extracted {len(df)} records from CSV")
            return df
            
        except pd.errors.EmptyDataError:
            raise ValueError(f"CSV file is empty or malformed: {file_path}")
    
    def normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize column names to standard format.
        
        Args:
            df: DataFrame with original column names
            
        Returns:
            DataFrame with normalized column names
        """
        normalized_df = df.copy()
        
        # Map original columns to standard names
        for original_col, standard_col in self.column_mapping.items():
            if original_col in normalized_df.columns:
                normalized_df.rename(columns={original_col: standard_col}, inplace=True)
        
        # Ensure all required columns exist
        required_columns = [
            "ticket_id", "customer_id", "subject", "description",
            "status", "priority", "created_at"
        ]
        
        for col in required_columns:
            if col not in normalized_df.columns:
                if col in ["subject", "description"]:
                    normalized_df[col] = ""
                elif col == "ticket_id":
                    normalized_df[col] = [f"TKT-{i:06d}" for i in range(len(normalized_df))]
                elif col == "customer_id":
                    normalized_df[col] = [f"CUS-{i:06d}" for i in range(len(normalized_df))]
                else:
                    normalized_df[col] = "Unknown"
        
        return normalized_df


# =============================================================================
# DATA TRANSFORMER
# =============================================================================

class DataTransformer:
    """
    Transforms and cleans raw ticket data.
    
    This class handles text preprocessing, date parsing, data validation,
    and feature engineering for the analysis pipeline.
    """
    
    def __init__(self):
        """Initialize the DataTransformer."""
        self.min_text_length = config.processing.min_text_length
        self.max_text_length = config.processing.max_text_length
        logger.info("Initialized DataTransformer")
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform raw ticket data into processed format.
        
        Args:
            df: Raw DataFrame from extraction
            
        Returns:
            Transformed and cleaned DataFrame
        """
        logger.info("Starting data transformation...")
        
        # Create a copy to avoid modifying original
        transformed_df = df.copy()
        
        # Apply transformations
        transformed_df = self._clean_text_fields(transformed_df)
        transformed_df = self._parse_dates(transformed_df)
        transformed_df = self._standardize_categories(transformed_df)
        transformed_df = self._calculate_time_metrics(transformed_df)
        transformed_df = self._add_derived_features(transformed_df)
        transformed_df = self._remove_invalid_records(transformed_df)
        
        logger.info(f"Transformation complete. Records: {len(transformed_df)}")
        return transformed_df
    
    def _clean_text_fields(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and preprocess text fields.
        
        Args:
            df: DataFrame with text fields
            
        Returns:
            DataFrame with cleaned text
        """
        text_fields = ["subject", "description"]
        
        for field in text_fields:
            if field in df.columns:
                # Convert to string and handle NaN
                df[field] = df[field].fillna("").astype(str)
                
                # Remove HTML tags
                df[field] = df[field].apply(self._remove_html_tags)
                
                # Remove extra whitespace
                df[field] = df[field].apply(self._normalize_whitespace)
                
                # Remove special characters but keep punctuation
                df[field] = df[field].apply(self._clean_special_chars)
        
        # Combine subject and description for analysis
        df["full_text"] = (df["subject"] + " " + df["description"]).str.strip()
        
        return df
    
    def _remove_html_tags(self, text: str) -> str:
        """
        Remove HTML tags from text.
        
        Args:
            text: Text potentially containing HTML
            
        Returns:
            Clean text without HTML tags
        """
        clean = re.compile(r'<[^>]+>')
        return clean.sub('', text)
    
    def _normalize_whitespace(self, text: str) -> str:
        """
        Normalize whitespace in text.
        
        Args:
            text: Text with potentially irregular whitespace
            
        Returns:
            Text with normalized whitespace
        """
        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def _clean_special_chars(self, text: str) -> str:
        """
        Clean special characters while preserving meaningful punctuation.
        
        Args:
            text: Text with special characters
            
        Returns:
            Cleaned text
        """
        # Keep alphanumeric, spaces, and basic punctuation
        text = re.sub(r'[^\w\s.,!?;:\-\'"()@#$%&*+/]', '', text)
        return text
    
    def _parse_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Parse date columns to datetime format.
        
        Args:
            df: DataFrame with date columns
            
        Returns:
            DataFrame with parsed dates
        """
        date_columns = ["created_at", "updated_at", "resolved_at"]
        
        for col in date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        
        return df
    
    def _standardize_categories(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize category names.
        
        Args:
            df: DataFrame with category column
            
        Returns:
            DataFrame with standardized categories
        """
        if "category" not in df.columns:
            df["category"] = "Uncategorized"
        
        # Standardize status values
        if "status" in df.columns:
            status_mapping = {
                "open": "Open",
                "closed": "Closed",
                "pending": "Pending",
                "solved": "Resolved",
                "resolved": "Resolved",
                "new": "New",
                "hold": "On Hold"
            }
            df["status"] = df["status"].str.lower().map(status_mapping).fillna(df["status"])
        
        # Standardize priority values
        if "priority" in df.columns:
            priority_mapping = {
                "urgent": "Critical",
                "critical": "Critical",
                "high": "High",
                "normal": "Medium",
                "medium": "Medium",
                "low": "Low"
            }
            df["priority"] = df["priority"].str.lower().map(priority_mapping).fillna(df["priority"])
        
        return df
    
    def _calculate_time_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate time-based metrics.
        
        Args:
            df: DataFrame with date columns
            
        Returns:
            DataFrame with calculated time metrics
        """
        # Calculate response time if not present
        if "response_time_hours" not in df.columns:
            if "created_at" in df.columns and "updated_at" in df.columns:
                df["response_time_hours"] = (
                    (df["updated_at"] - df["created_at"]).dt.total_seconds() / 3600
                ).fillna(0)
            else:
                df["response_time_hours"] = 0
        
        # Calculate resolution time if not present
        if "resolution_time_hours" not in df.columns:
            if "resolved_at" in df.columns and "created_at" in df.columns:
                df["resolution_time_hours"] = (
                    (df["resolved_at"] - df["created_at"]).dt.total_seconds() / 3600
                ).fillna(0)
            else:
                df["resolution_time_hours"] = 0
        
        return df
    
    def _add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add derived features for analysis.
        
        Args:
            df: DataFrame with base features
            
        Returns:
            DataFrame with additional derived features
        """
        # Text length features
        df["subject_length"] = df["subject"].str.len()
        df["description_length"] = df["description"].str.len()
        df["word_count"] = df["full_text"].str.split().str.len()
        
        # Time-based features
        if "created_at" in df.columns:
            df["created_date"] = df["created_at"].dt.date
            df["created_hour"] = df["created_at"].dt.hour
            df["created_day_of_week"] = df["created_at"].dt.dayofweek
            df["created_month"] = df["created_at"].dt.month
        
        # Calculate customer ticket frequency
        if "customer_id" in df.columns:
            customer_counts = df.groupby("customer_id").size()
            df["customer_ticket_count"] = df["customer_id"].map(customer_counts)
        
        return df
    
    def _remove_invalid_records(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove invalid or incomplete records.
        
        Args:
            df: DataFrame with potential invalid records
            
        Returns:
            DataFrame with valid records only
        """
        initial_count = len(df)
        
        # Remove records with empty text
        df = df[df["full_text"].str.len() >= self.min_text_length]
        
        # Remove duplicates
        df = df.drop_duplicates(subset=["ticket_id"], keep="first")
        
        # Reset index
        df = df.reset_index(drop=True)
        
        removed_count = initial_count - len(df)
        if removed_count > 0:
            logger.info(f"Removed {removed_count} invalid/duplicate records")
        
        return df


# =============================================================================
# DATA LOADER
# =============================================================================

class DataLoader:
    """
    Loads processed data into output files and databases.
    
    This class handles saving processed ticket data to various formats
    including CSV, JSON, and database connections.
    """
    
    def __init__(self, output_dir: Path = None):
        """
        Initialize the DataLoader.
        
        Args:
            output_dir: Directory for output files
        """
        self.output_dir = output_dir or PROCESSED_DATA_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Initialized DataLoader with output: {self.output_dir}")
    
    def save_to_csv(self, df: pd.DataFrame, filename: str) -> Path:
        """
        Save DataFrame to CSV file.
        
        Args:
            df: DataFrame to save
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        output_path = self.output_dir / filename
        df.to_csv(output_path, index=False, encoding='utf-8')
        logger.info(f"Saved {len(df)} records to: {output_path}")
        return output_path
    
    def save_to_json(self, df: pd.DataFrame, filename: str) -> Path:
        """
        Save DataFrame to JSON file.
        
        Args:
            df: DataFrame to save
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        output_path = self.output_dir / filename
        df.to_json(output_path, orient='records', indent=2)
        logger.info(f"Saved {len(df)} records to: {output_path}")
        return output_path
    
    def save_analysis_results(
        self, 
        df: pd.DataFrame, 
        results: Dict[str, Any],
        filename: str
    ) -> Path:
        """
        Save analysis results with ticket data.
        
        Args:
            df: Original ticket DataFrame
            results: Analysis results dictionary
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        # Merge results with original data
        results_df = df.copy()
        
        for key, value in results.items():
            if isinstance(value, (list, np.ndarray)):
                if len(value) == len(results_df):
                    results_df[key] = value
        
        output_path = self.output_dir / filename
        results_df.to_csv(output_path, index=False, encoding='utf-8')
        logger.info(f"Saved analysis results to: {output_path}")
        
        return output_path


# =============================================================================
# TICKET PROCESSOR (MAIN PIPELINE CLASS)
# =============================================================================

class TicketProcessor:
    """
    Main data processing pipeline for customer support tickets.
    
    This class orchestrates the extraction, transformation, and loading
    of ticket data for analysis.
    """
    
    def __init__(self, platform: str = "generic"):
        """
        Initialize the TicketProcessor.
        
        Args:
            platform: The help desk platform format
        """
        self.extractor = DataExtractor(platform=platform)
        self.transformer = DataTransformer()
        self.loader = DataLoader()
        logger.info("Initialized TicketProcessor pipeline")
    
    def process(
        self, 
        input_path: Path, 
        output_filename: str = "processed_tickets.csv"
    ) -> pd.DataFrame:
        """
        Execute the full ETL pipeline.
        
        Args:
            input_path: Path to input CSV file
            output_filename: Name for output file
            
        Returns:
            Processed DataFrame ready for analysis
        """
        logger.info("=" * 60)
        logger.info("Starting Ticket Processing Pipeline")
        logger.info("=" * 60)
        
        # Extract
        logger.info("[1/3] Extracting data...")
        raw_df = self.extractor.extract_from_csv(input_path)
        raw_df = self.extractor.normalize_columns(raw_df)
        
        # Transform
        logger.info("[2/3] Transforming data...")
        processed_df = self.transformer.transform(raw_df)
        
        # Load
        logger.info("[3/3] Saving processed data...")
        output_path = self.loader.save_to_csv(processed_df, output_filename)
        
        logger.info("=" * 60)
        logger.info(f"Pipeline Complete! Output: {output_path}")
        logger.info("=" * 60)
        
        return processed_df
    
    def process_batch(
        self, 
        input_paths: List[Path], 
        output_filename: str = "processed_tickets.csv"
    ) -> pd.DataFrame:
        """
        Process multiple CSV files and combine results.
        
        Args:
            input_paths: List of paths to input CSV files
            output_filename: Name for combined output file
            
        Returns:
            Combined processed DataFrame
        """
        all_dfs = []
        
        for path in tqdm(input_paths, desc="Processing files"):
            try:
                df = self.extractor.extract_from_csv(path)
                df = self.extractor.normalize_columns(df)
                df = self.transformer.transform(df)
                all_dfs.append(df)
            except Exception as e:
                logger.error(f"Error processing {path}: {e}")
        
        if not all_dfs:
            raise ValueError("No valid data files to process")
        
        combined_df = pd.concat(all_dfs, ignore_index=True)
        combined_df = combined_df.drop_duplicates(subset=["ticket_id"], keep="first")
        
        output_path = self.loader.save_to_csv(combined_df, output_filename)
        logger.info(f"Batch processing complete. Total records: {len(combined_df)}")
        
        return combined_df


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def load_tickets_from_csv(file_path: Path) -> List[TicketData]:
    """
    Load ticket data from CSV into TicketData objects.
    
    Args:
        file_path: Path to CSV file
        
    Returns:
        List of TicketData objects
    """
    df = pd.read_csv(file_path)
    tickets = []
    
    for _, row in df.iterrows():
        ticket = TicketData(
            ticket_id=str(row.get("ticket_id", "")),
            customer_id=str(row.get("customer_id", "")),
            subject=str(row.get("subject", "")),
            description=str(row.get("description", "")),
            status=str(row.get("status", "Open")),
            priority=str(row.get("priority", "Medium")),
            created_at=pd.to_datetime(row.get("created_at"), errors='coerce'),
            updated_at=pd.to_datetime(row.get("updated_at"), errors='coerce'),
            resolved_at=pd.to_datetime(row.get("resolved_at"), errors='coerce'),
            category=str(row.get("category", "Uncategorized")),
            assigned_agent=str(row.get("assigned_agent", "Unassigned")),
            response_time_hours=float(row.get("response_time_hours", 0)) if pd.notna(row.get("response_time_hours")) else None,
            resolution_time_hours=float(row.get("resolution_time_hours", 0)) if pd.notna(row.get("resolution_time_hours")) else None,
            customer_satisfaction=float(row.get("customer_satisfaction")) if pd.notna(row.get("customer_satisfaction")) else None,
            tags=row.get("tags", "").split(",") if isinstance(row.get("tags"), str) else []
        )
        tickets.append(ticket)
    
    return tickets


def create_ticket_dataframe(tickets: List[TicketData]) -> pd.DataFrame:
    """
    Convert list of TicketData objects to DataFrame.
    
    Args:
        tickets: List of TicketData objects
        
    Returns:
        DataFrame containing ticket data
    """
    data = [ticket.to_dict() for ticket in tickets]
    return pd.DataFrame(data)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Test the data processor
    print("=" * 60)
    print("Data Processor Test")
    print("=" * 60)
    
    from config import initialize_project
    initialize_project()
    
    # Check for sample data
    if SAMPLE_DATA_PATH.exists():
        processor = TicketProcessor()
        processed_df = processor.process(SAMPLE_DATA_PATH)
        
        print(f"\nProcessed {len(processed_df)} tickets")
        print(f"Columns: {list(processed_df.columns)}")
        print(f"\nSample record:")
        print(processed_df.head(1).T)
    else:
        print(f"\nNo sample data found at: {SAMPLE_DATA_PATH}")
        print("Run generate_sample_data.py to create test data")
