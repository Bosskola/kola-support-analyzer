"""
Main Entry Point for Customer Support AI System.

This module orchestrates the complete ticket analysis pipeline:
1. Data loading and preprocessing
2. Sentiment analysis
3. Urgency classification
4. Churn risk prediction
5. Category detection
6. Dashboard generation

Author: Customer Support AI Team
Version: 1.0.0
"""

import os
import sys
import logging
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

import pandas as pd
import numpy as np
from colorama import init, Fore, Style
from tqdm import tqdm

# Initialize colorama for cross-platform colored output
init(autoreset=True)

# Import local modules
from config import (
    config, initialize_project, validate_config,
    SAMPLE_DATA_PATH, PROCESSED_DATA_PATH, ANALYSIS_OUTPUT_PATH,
    DASHBOARD_OUTPUT_PATH, OUTPUT_DIR, LOGS_DIR
)
from data_processor import TicketProcessor, load_tickets_from_csv
from sentiment_analyzer import SentimentAnalysisPipeline
from urgency_classifier import UrgencyClassificationPipeline
from churn_predictor import ChurnPredictionPipeline
from category_detector import CategoryClassificationPipeline
from dashboard_generator import DashboardGenerator


# =============================================================================
# LOGGING SETUP
# =============================================================================

def setup_logging(log_level: str = "INFO") -> None:
    """
    Configure logging for the application.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
    """
    # Create logs directory
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Log file path
    log_file = LOGS_DIR / f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized. Log file: {log_file}")


logger = logging.getLogger(__name__)


# =============================================================================
# ANALYSIS PIPELINE
# =============================================================================

class CustomerSupportAI:
    """
    Main orchestration class for the Customer Support AI system.
    
    Coordinates all analysis modules and produces comprehensive reports
    and dashboards.
    """
    
    def __init__(self, use_semantic: bool = True, verbose: bool = True):
        """
        Initialize the Customer Support AI system.
        
        Args:
            use_semantic: Whether to use semantic models (requires more memory)
            verbose: Whether to print detailed progress
        """
        self.use_semantic = use_semantic
        self.verbose = verbose
        
        # Initialize pipelines
        self.data_processor = TicketProcessor()
        self.sentiment_pipeline = SentimentAnalysisPipeline(analyzer_type="ensemble")
        self.urgency_pipeline = UrgencyClassificationPipeline(use_ml=False)
        self.churn_pipeline = ChurnPredictionPipeline()
        self.category_pipeline = CategoryClassificationPipeline(use_semantic=use_semantic)
        self.dashboard_generator = DashboardGenerator()
        
        # Results storage
        self.processed_df = None
        self.analysis_results = {}
        
        logger.info("Customer Support AI System initialized")
    
    def run_pipeline(
        self,
        input_path: Path,
        output_dir: Path = None
    ) -> Dict[str, Any]:
        """
        Execute the complete analysis pipeline.
        
        Args:
            input_path: Path to input CSV file
            output_dir: Directory for output files
            
        Returns:
            Dictionary containing all analysis results
        """
        start_time = datetime.now()
        
        self._print_header()
        
        # Step 1: Data Processing
        self._print_step(1, "Data Processing", "Loading and preprocessing ticket data...")
        self.processed_df = self.data_processor.process(input_path)
        
        if len(self.processed_df) == 0:
            raise ValueError("No valid tickets to analyze")
        
        # Step 2: Sentiment Analysis
        self._print_step(2, "Sentiment Analysis", "Analyzing customer sentiment...")
        self.processed_df = self.sentiment_pipeline.analyze_dataframe(
            self.processed_df,
            text_column="full_text",
            show_progress=self.verbose
        )
        self.analysis_results["sentiment"] = self.sentiment_pipeline.get_summary_statistics(
            self.processed_df
        )
        
        # Step 3: Urgency Classification
        self._print_step(3, "Urgency Classification", "Classifying ticket urgency...")
        self.processed_df = self.urgency_pipeline.classify_dataframe(
            self.processed_df,
            text_column="full_text",
            id_column="ticket_id",
            sentiment_column="sentiment_score",
            show_progress=self.verbose
        )
        self.analysis_results["urgency"] = self.urgency_pipeline.get_summary_statistics(
            self.processed_df
        )
        
        # Step 4: Category Detection
        self._print_step(4, "Category Detection", "Categorizing tickets...")
        self.processed_df = self.category_pipeline.classify_dataframe(
            self.processed_df,
            text_column="full_text",
            id_column="ticket_id",
            show_progress=self.verbose
        )
        self.analysis_results["category"] = self.category_pipeline.get_summary_statistics(
            self.processed_df
        )
        
        # Step 5: Churn Risk Prediction
        self._print_step(5, "Churn Risk Prediction", "Predicting customer churn risk...")
        self.processed_df, customer_risks = self.churn_pipeline.analyze(
            self.processed_df,
            customer_id_column="customer_id",
            show_progress=self.verbose
        )
        self.analysis_results["churn"] = self.churn_pipeline.get_summary_statistics(
            customer_risks
        )
        
        # Step 6: Save Results
        self._print_step(6, "Saving Results", "Generating output files...")
        
        output_dir = output_dir or OUTPUT_DIR
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save processed data
        processed_path = output_dir / "analysis_results.csv"
        self.processed_df.to_csv(processed_path, index=False)
        
        # Save customer-level analysis
        customer_df = self._create_customer_summary(customer_risks)
        customer_path = output_dir / "customer_analysis.csv"
        customer_df.to_csv(customer_path, index=False)
        
        # Save at-risk customers
        at_risk = self.churn_pipeline.get_at_risk_customers(customer_risks)
        if at_risk:
            at_risk_df = pd.DataFrame([{
                "customer_id": r.customer_id,
                "risk_level": r.risk_level,
                "risk_score": r.risk_score,
                "churn_probability": r.predicted_churn_probability,
                "risk_factors": ", ".join(r.risk_factors),
                "recommended_actions": "; ".join(r.recommended_actions[:2])
            } for r in at_risk])
            at_risk_path = output_dir / "at_risk_customers.csv"
            at_risk_df.to_csv(at_risk_path, index=False)
        
        # Step 7: Generate Dashboard
        self._print_step(7, "Dashboard Generation", "Creating interactive dashboard...")
        dashboard_path = self.dashboard_generator.generate(
            self.processed_df,
            self.analysis_results,
            "dashboard_report.html"
        )
        
        # Calculate execution time
        end_time = datetime.now()
        execution_time = (end_time - start_time).total_seconds()
        
        # Print summary
        self._print_summary(execution_time, dashboard_path)
        
        return {
            "processed_df": self.processed_df,
            "customer_risks": customer_risks,
            "analysis_results": self.analysis_results,
            "output_files": {
                "processed_data": str(processed_path),
                "customer_analysis": str(customer_path),
                "dashboard": str(dashboard_path)
            },
            "execution_time_seconds": execution_time
        }
    
    def _create_customer_summary(
        self, 
        customer_risks: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Create customer-level summary DataFrame.
        
        Args:
            customer_risks: Dictionary of customer risk results
            
        Returns:
            DataFrame with customer summaries
        """
        records = []
        
        for customer_id, risk_result in customer_risks.items():
            record = {
                "customer_id": customer_id,
                "risk_level": risk_result.risk_level,
                "risk_score": risk_result.risk_score,
                "churn_probability": risk_result.predicted_churn_probability,
                "confidence": risk_result.confidence,
                "risk_factors": ", ".join(risk_result.risk_factors),
                "priority": risk_result.retention_priority
            }
            records.append(record)
        
        return pd.DataFrame(records)
    
    def _print_header(self) -> None:
        """Print the application header."""
        print("\n" + "=" * 70)
        print(f"{Fore.CYAN}🎯 CUSTOMER SUPPORT AI - Ticket Analysis System{Style.RESET_ALL}")
        print("=" * 70)
        print(f"{Fore.WHITE}Analyzing customer support tickets for insights{Style.RESET_ALL}")
        print(f"{Fore.WHITE}Version: {config.version} | Date: {datetime.now().strftime('%Y-%m-%d')}{Style.RESET_ALL}")
        print("=" * 70 + "\n")
    
    def _print_step(self, step: int, title: str, description: str) -> None:
        """
        Print a pipeline step header.
        
        Args:
            step: Step number
            title: Step title
            description: Step description
        """
        print(f"\n{Fore.YELLOW}[Step {step}/7]{Style.RESET_ALL} {Fore.WHITE}{title}{Style.RESET_ALL}")
        print(f"{Fore.WHITE}  → {description}{Style.RESET_ALL}")
    
    def _print_summary(self, execution_time: float, dashboard_path: Path) -> None:
        """
        Print the analysis summary.
        
        Args:
            execution_time: Total execution time in seconds
            dashboard_path: Path to generated dashboard
        """
        print("\n" + "=" * 70)
        print(f"{Fore.GREEN}✅ ANALYSIS COMPLETE!{Style.RESET_ALL}")
        print("=" * 70)
        
        print(f"\n{Fore.CYAN}📊 Summary Statistics:{Style.RESET_ALL}")
        print(f"  • Total Tickets Analyzed: {len(self.processed_df):,}")
        print(f"  • Unique Customers: {self.processed_df['customer_id'].nunique():,}")
        print(f"  • Average Sentiment: {self.processed_df['sentiment_score'].mean():.3f}")
        print(f"  • Critical Tickets: {(self.processed_df['urgency_level'] == 'Critical').sum()}")
        print(f"  • At-Risk Customers: {self.analysis_results['churn'].get('at_risk_total', 0)}")
        
        print(f"\n{Fore.CYAN}⏱️ Performance:{Style.RESET_ALL}")
        print(f"  • Execution Time: {execution_time:.2f} seconds")
        print(f"  • Tickets/Second: {len(self.processed_df)/execution_time:.1f}")
        
        print(f"\n{Fore.CYAN}📁 Output Files:{Style.RESET_ALL}")
        print(f"  • Dashboard: {dashboard_path}")
        print(f"  • Analysis Data: {OUTPUT_DIR / 'analysis_results.csv'}")
        print(f"  • Customer Data: {OUTPUT_DIR / 'customer_analysis.csv'}")
        
        print("\n" + "=" * 70)
        print(f"{Fore.WHITE}💡 Tip: Open {dashboard_path} in a browser to view the dashboard{Style.RESET_ALL}")
        print("=" * 70 + "\n")


# =============================================================================
# COMMAND LINE INTERFACE
# =============================================================================

def main():
    """Main entry point for command-line execution."""
    parser = argparse.ArgumentParser(
        description="Customer Support AI - Ticket Analysis System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                              # Run with sample data
  python main.py --input tickets.csv          # Run with custom data
  python main.py --input tickets.csv --output ./results  # Custom output directory
  python main.py --no-semantic                # Faster mode without semantic models
        """
    )
    
    parser.add_argument(
        "--input", "-i",
        type=str,
        default=None,
        help="Path to input CSV file (default: sample data)"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output directory for results (default: data/output)"
    )
    
    parser.add_argument(
        "--no-semantic",
        action="store_true",
        help="Disable semantic models for faster processing"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        default=True,
        help="Print detailed progress (default: True)"
    )
    
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    
    try:
        # Initialize project
        initialize_project()
        validate_config()
        
        # Determine input path
        if args.input:
            input_path = Path(args.input)
            if not input_path.exists():
                print(f"{Fore.RED}Error: Input file not found: {input_path}{Style.RESET_ALL}")
                sys.exit(1)
        else:
            # Use sample data
            if not SAMPLE_DATA_PATH.exists():
                print(f"{Fore.YELLOW}Sample data not found. Generating sample data...{Style.RESET_ALL}")
                from generate_sample_data import generate_sample_data
                generate_sample_data()
            input_path = SAMPLE_DATA_PATH
        
        # Determine output directory
        output_dir = Path(args.output) if args.output else OUTPUT_DIR
        
        # Run the pipeline
        ai = CustomerSupportAI(
            use_semantic=not args.no_semantic,
            verbose=args.verbose
        )
        
        results = ai.run_pipeline(input_path, output_dir)
        
        # Exit successfully
        sys.exit(0)
        
    except KeyboardInterrupt:
        print(f"\n{Fore.YELLOW}Analysis cancelled by user.{Style.RESET_ALL}")
        sys.exit(1)
        
    except Exception as e:
        logger.exception("An error occurred during analysis")
        print(f"\n{Fore.RED}Error: {e}{Style.RESET_ALL}")
        sys.exit(1)


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()
