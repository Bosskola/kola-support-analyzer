"""
Sample Data Generator for Customer Support AI System.

This module generates realistic sample customer support ticket data
for testing and demonstration purposes.

Author: Customer Support AI Team
Version: 1.0.0
"""

import random
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Any, Tuple
from pathlib import Path

import pandas as pd
import numpy as np
from tqdm import tqdm

from config import (
    config, RAW_DATA_DIR, SAMPLE_DATA_PATH, initialize_project
)


# =============================================================================
# LOGGING SETUP
# =============================================================================

logger = logging.getLogger(__name__)


# =============================================================================
# SAMPLE DATA TEMPLATES
# =============================================================================

# Customer names and IDs
CUSTOMER_NAMES = [
    "Acme Corporation", "TechStart Inc", "Global Solutions Ltd", "Innovate LLC",
    "Future Systems", "DataDriven Co", "CloudFirst Inc", "SmartBusiness Ltd",
    "DigitalEdge Corp", "NextGen Solutions", "ProTech Systems", "Elite Services",
    "PrimeTech Inc", "Velocity Corp", "Alpha Solutions", "Beta Technologies",
    "Gamma Industries", "Delta Services", "Omega Corp", "Quantum Systems"
]

# Agent names
AGENT_NAMES = [
    "Sarah Johnson", "Mike Chen", "Emily Davis", "James Wilson", "Lisa Anderson",
    "David Brown", "Jennifer Martinez", "Robert Taylor", "Maria Garcia", "William Lee",
    "Amanda White", "Christopher Harris", "Jessica Clark", "Daniel Lewis", "Ashley Robinson"
]

# Ticket subjects by category
SUBJECT_TEMPLATES = {
    "Technical Issue": [
        "Application crashes when {}",
        "Error message: {}",
        "Bug report: {}",
        "System not responding when {}",
        "Feature not working: {}",
        "Getting timeout errors while {}",
        "Page not loading properly when {}",
        "Data sync failed during {}",
        "Integration error with {}",
        "Performance issue: {}"
    ],
    "Billing & Payments": [
        "Incorrect charge on invoice #{}",
        "Need refund for {}",
        "Payment failed for order {}",
        "Billing inquiry about {}",
        "Subscription renewal issue: {}",
        "Double charge for {}",
        "Credit not applied for {}",
        "Price discrepancy on {}",
        "Cannot update payment method for {}",
        "Invoice question regarding {}"
    ],
    "Account Management": [
        "Cannot login to my account - {}",
        "Need to reset password for {}",
        "Account locked: {}",
        "Update email address for {}",
        "Two-factor authentication issue: {}",
        "Profile update needed: {}",
        "Account settings question: {}",
        "Permission issue with {}",
        "User management for {}",
        "Account verification for {}"
    ],
    "Feature Request": [
        "Feature request: {}",
        "Suggestion for improvement: {}",
        "Would love to see {}",
        "Enhancement idea: {}",
        "New feature needed: {}",
        "Add support for {}",
        "Request for {}",
        "Could you add {}",
        "Missing functionality: {}",
        "Wishlist item: {}"
    ],
    "Integration Issues": [
        "API integration problem with {}",
        "Webhook not working for {}",
        "Sync failed with {}",
        "Connection error: {}",
        "Third-party integration: {}",
        "Import failed from {}",
        "Export issue to {}",
        "Authentication failed for {}",
        "Data mapping error: {}",
        "Integration timeout: {}"
    ],
    "General Inquiry": [
        "How do I {}",
        "Question about {}",
        "Need help understanding {}",
        "Information request: {}",
        "Clarification needed: {}",
        "Wondering if {}",
        "Can you explain {}",
        "Looking for documentation on {}",
        "Need guidance on {}",
        "Help with {}"
    ],
    "Security Concerns": [
        "Security alert: {}",
        "Suspicious activity on {}",
        "Possible unauthorized access to {}",
        "Security question: {}",
        "Vulnerability report: {}",
        "Privacy concern about {}",
        "Data breach suspicion: {}",
        "Account security: {}",
        "Report security issue: {}",
        "Phishing attempt reported: {}"
    ],
    "Performance Issues": [
        "System running slow during {}",
        "Performance degradation: {}",
        "Latency issue with {}",
        "Application freezing when {}",
        "Memory usage high: {}",
        "Load time too long for {}",
        "CPU spike during {}",
        "Response time issue: {}",
        "Timeout during {}",
        "Slow query on {}"
    ]
}

# Context phrases for filling templates
CONTEXT_PHRASES = {
    "Technical Issue": [
        "uploading files", "saving changes", "generating reports",
        "exporting data", "importing records", "refreshing the page",
        "submitting forms", "loading dashboard", "searching records",
        "printing documents"
    ],
    "Billing & Payments": [
        "last month's subscription", "annual plan", "premium features",
        "extra users", "storage upgrade", "API calls", "support plan",
        "enterprise license", "add-on services", "migration"
    ],
    "Account Management": [
        "my account", "admin access", "team member", "company profile",
        "SSO setup", "domain verification", "user permissions", "role changes",
        "organization settings", "security preferences"
    ],
    "Feature Request": [
        "bulk export feature", "dark mode", "custom reports",
        "API v2 support", "mobile app improvements", "advanced filtering",
        "audit logs", "team collaboration tools", "calendar integration",
        "automated workflows"
    ],
    "Integration Issues": [
        "Salesforce", "Slack", "Jira", "HubSpot", "Zapier",
        "Google Workspace", "Microsoft 365", "Stripe", "Shopify",
        "third-party application"
    ],
    "General Inquiry": [
        "pricing plans", "feature availability", "data retention",
        "compliance requirements", "uptime SLA", "support hours",
        "upgrade process", "migration options", "API limits",
        "best practices"
    ],
    "Security Concerns": [
        "unusual login attempts", "data access logs", "API key usage",
        "suspicious emails", "account activity", "permission changes",
        "data export", "password reset", "IP address access",
        "encryption settings"
    ],
    "Performance Issues": [
        "peak hours", "large dataset queries", "report generation",
        "bulk operations", "real-time sync", "multi-user access",
        "scheduled jobs", "dashboard loading", "data processing",
        "file operations"
    ]
}

# Urgency indicators
URGENCY_INDICATORS = {
    "Critical": [
        "URGENT: {}", "EMERGENCY: {}", "CRITICAL: {}",
        "Production down: {}", "System outage: {}", "Data loss: {}",
        "Security breach: {}", "Cannot access: {}"
    ],
    "High": [
        "Important: {}", "Priority: {}", "Blocking issue: {}",
        "Deadline today: {}", "Escalation needed: {}", "Customer impact: {}"
    ],
    "Medium": [
        "{}", "Issue: {}", "Problem with {}",
        "Need help: {}", "Question about {}"
    ],
    "Low": [
        "Minor issue: {}", "Small question: {}", "Just wondering: {}",
        "Suggestion: {}", "FYI: {}", "Low priority: {}"
    ]
}

# Sentiment phrases
SENTIMENT_PHRASES = {
    "Very Negative": [
        "This is absolutely unacceptable! {}", 
        "I am extremely frustrated with {}",
        "Worst service ever! {}",
        "I want a full refund immediately! {}",
        "This is completely broken! {}",
        "I will be reporting this to management! {}",
        "Unbelievable! {}",
        "This is a disaster! {}"
    ],
    "Negative": [
        "I'm disappointed with {}",
        "This is frustrating {}",
        "Not happy about {}",
        "Still having issues with {}",
        "This doesn't work properly {}",
        "I expected better {}",
        "This is problematic {}"
    ],
    "Neutral": [
        "{}",
        "Regarding {}",
        "About {}",
        "Question about {}",
        "Need help with {}",
        "Looking into {}"
    ],
    "Positive": [
        "Thank you for {}",
        "Great service! {}",
        "Appreciate the help with {}",
        "Well done on {}",
        "Satisfied with {}",
        "Good job on {}"
    ],
    "Very Positive": [
        "Excellent support! {}",
        "Amazing team! {}",
        "Outstanding service! {}",
        "I'm very impressed! {}",
        "Best customer service ever! {}",
        "Highly recommend! {}"
    ]
}


# =============================================================================
# TICKET GENERATOR
# =============================================================================

class TicketGenerator:
    """
    Generates realistic sample customer support tickets.
    
    Creates tickets with varying categories, urgency levels, and sentiments
    for comprehensive testing of the analysis pipeline.
    """
    
    def __init__(self, seed: int = 42):
        """
        Initialize the ticket generator.
        
        Args:
            seed: Random seed for reproducibility
        """
        random.seed(seed)
        np.random.seed(seed)
        
        self.categories = list(SUBJECT_TEMPLATES.keys())
        self.urgency_levels = ["Critical", "High", "Medium", "Low"]
        self.sentiment_levels = ["Very Negative", "Negative", "Neutral", "Positive", "Very Positive"]
        
        logger.info("Initialized TicketGenerator")
    
    def generate_ticket(
        self,
        ticket_id: str,
        customer_id: str,
        created_at: datetime,
        category: str = None,
        urgency: str = None,
        sentiment: str = None
    ) -> Dict[str, Any]:
        """
        Generate a single ticket.
        
        Args:
            ticket_id: Unique ticket identifier
            customer_id: Customer identifier
            created_at: Ticket creation timestamp
            category: Optional specific category
            urgency: Optional specific urgency level
            sentiment: Optional specific sentiment level
            
        Returns:
            Dictionary containing ticket data
        """
        # Randomly select attributes if not specified
        category = category or random.choice(self.categories)
        urgency = urgency or random.choices(
            self.urgency_levels,
            weights=[0.05, 0.15, 0.50, 0.30]
        )[0]
        sentiment = sentiment or random.choices(
            self.sentiment_levels,
            weights=[0.10, 0.20, 0.40, 0.20, 0.10]
        )[0]
        
        # Generate subject
        subject_template = random.choice(SUBJECT_TEMPLATES[category])
        context = random.choice(CONTEXT_PHRASES[category])
        subject = subject_template.format(context)
        
        # Apply urgency indicator
        urgency_template = random.choice(URGENCY_INDICATORS[urgency])
        subject = urgency_template.format(subject)
        
        # Generate description with sentiment
        description_parts = []
        
        # Add sentiment-bearing content
        sentiment_phrase = random.choice(SENTIMENT_PHRASES[sentiment])
        description_parts.append(sentiment_phrase.format(f"the {context} issue"))
        
        # Add detailed context
        description_parts.append(f"\n\nHere are the details:")
        description_parts.append(f"I was trying to {context} when the issue occurred.")
        
        # Add category-specific details
        if category == "Technical Issue":
            error_codes = ["ERR_500", "ERR_TIMEOUT", "ERR_AUTH", "ERR_SYNC", "ERR_NULL"]
            description_parts.append(f"Error code: {random.choice(error_codes)}")
            description_parts.append(f"Browser: {random.choice(['Chrome', 'Firefox', 'Safari', 'Edge'])}")
        
        elif category == "Billing & Payments":
            amounts = [9.99, 19.99, 49.99, 99.99, 199.99, 499.99]
            description_parts.append(f"Amount in question: ${random.choice(amounts)}")
            description_parts.append(f"Payment method: {random.choice(['Credit Card', 'PayPal', 'Bank Transfer'])}")
        
        elif category == "Account Management":
            description_parts.append(f"Account type: {random.choice(['Admin', 'Standard', 'Viewer', 'Guest'])}")
            description_parts.append(f"Last successful login: {(created_at - timedelta(days=random.randint(1, 30))).strftime('%Y-%m-%d')}")
        
        # Add urgency-specific content
        if urgency == "Critical":
            description_parts.append(f"\n\nThis is affecting our entire team and we need immediate assistance!")
        elif urgency == "High":
            description_parts.append(f"\n\nWe have a deadline and need this resolved quickly.")
        
        # Add response time simulation
        response_hours = {
            "Critical": random.uniform(0.5, 2),
            "High": random.uniform(2, 8),
            "Medium": random.uniform(8, 24),
            "Low": random.uniform(24, 72)
        }
        
        response_time = response_hours[urgency]
        resolved_at = created_at + timedelta(hours=response_time + random.uniform(1, 24))
        
        # Determine status
        status_weights = {
            "Critical": ["Open", "Pending", "Resolved", "Closed"],
            "High": ["Open", "Pending", "Resolved", "Closed"],
            "Medium": ["Open", "Resolved", "Closed", "Closed"],
            "Low": ["Resolved", "Closed", "Closed", "Closed"]
        }
        status = random.choice(status_weights[urgency])
        
        # Generate satisfaction score (correlated with sentiment)
        satisfaction_map = {
            "Very Negative": random.uniform(1, 2),
            "Negative": random.uniform(2, 3),
            "Neutral": random.uniform(3, 4),
            "Positive": random.uniform(4, 4.5),
            "Very Positive": random.uniform(4.5, 5)
        }
        
        return {
            "ticket_id": ticket_id,
            "customer_id": customer_id,
            "subject": subject,
            "description": " ".join(description_parts),
            "status": status,
            "priority": urgency,
            "created_at": created_at.isoformat(),
            "updated_at": (created_at + timedelta(hours=random.uniform(1, 48))).isoformat(),
            "resolved_at": resolved_at.isoformat() if status in ["Resolved", "Closed"] else "",
            "category": category,
            "assigned_agent": random.choice(AGENT_NAMES),
            "response_time_hours": round(response_time, 2),
            "resolution_time_hours": round(response_time + random.uniform(1, 24), 2) if status in ["Resolved", "Closed"] else "",
            "customer_satisfaction": round(satisfaction_map[sentiment], 1) if status in ["Resolved", "Closed"] else "",
            "tags": f"{category.lower().replace(' ', '-')},{sentiment.lower().replace(' ', '-')}"
        }
    
    def generate_batch(
        self,
        num_tickets: int = 500,
        num_customers: int = 100,
        start_date: datetime = None,
        end_date: datetime = None
    ) -> List[Dict[str, Any]]:
        """
        Generate a batch of tickets.
        
        Args:
            num_tickets: Number of tickets to generate
            num_customers: Number of unique customers
            start_date: Start date for ticket range
            end_date: End date for ticket range
            
        Returns:
            List of ticket dictionaries
        """
        # Default date range
        if start_date is None:
            start_date = datetime.now() - timedelta(days=30)
        if end_date is None:
            end_date = datetime.now()
        
        # Generate customer IDs
        customers = [f"CUS-{i:05d}" for i in range(1, num_customers + 1)]
        customer_names_dict = {c: random.choice(CUSTOMER_NAMES) for c in customers}
        
        tickets = []
        
        # Generate tickets
        for i in tqdm(range(num_tickets), desc="Generating tickets"):
            ticket_id = f"TKT-{i+1:06d}"
            customer_id = random.choice(customers)
            
            # Random timestamp within range
            time_delta = end_date - start_date
            random_seconds = random.randint(0, int(time_delta.total_seconds()))
            created_at = start_date + timedelta(seconds=random_seconds)
            
            ticket = self.generate_ticket(ticket_id, customer_id, created_at)
            tickets.append(ticket)
        
        # Sort by date
        tickets.sort(key=lambda x: x["created_at"])
        
        logger.info(f"Generated {len(tickets)} tickets for {num_customers} customers")
        return tickets


# =============================================================================
# MAIN GENERATION FUNCTION
# =============================================================================

def generate_sample_data(
    num_tickets: int = 500,
    num_customers: int = 100,
    output_path: Path = None
) -> Path:
    """
    Generate sample ticket data and save to CSV.
    
    Args:
        num_tickets: Number of tickets to generate
        num_customers: Number of unique customers
        output_path: Output file path
        
    Returns:
        Path to generated CSV file
    """
    # Initialize project directories
    initialize_project()
    
    # Default output path
    if output_path is None:
        output_path = SAMPLE_DATA_PATH
    
    # Create output directory if needed
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Generate tickets
    generator = TicketGenerator()
    tickets = generator.generate_batch(num_tickets, num_customers)
    
    # Convert to DataFrame
    df = pd.DataFrame(tickets)
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    
    print(f"\n✅ Generated {len(tickets)} sample tickets")
    print(f"   Output: {output_path}")
    print(f"   Customers: {df['customer_id'].nunique()}")
    print(f"   Date Range: {df['created_at'].min()} to {df['created_at'].max()}")
    
    # Print distribution summary
    print(f"\n📊 Distribution Summary:")
    print(f"   Categories:")
    for cat, count in df['category'].value_counts().items():
        print(f"      - {cat}: {count}")
    
    print(f"\n   Urgency:")
    for urgency, count in df['priority'].value_counts().items():
        print(f"      - {urgency}: {count}")
    
    print(f"\n   Status:")
    for status, count in df['status'].value_counts().items():
        print(f"      - {status}: {count}")
    
    return output_path


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate sample customer support ticket data"
    )
    parser.add_argument(
        "--tickets", "-n",
        type=int,
        default=500,
        help="Number of tickets to generate (default: 500)"
    )
    parser.add_argument(
        "--customers", "-c",
        type=int,
        default=100,
        help="Number of unique customers (default: 100)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output CSV file path"
    )
    
    args = parser.parse_args()
    
    output_path = Path(args.output) if args.output else None
    
    generate_sample_data(
        num_tickets=args.tickets,
        num_customers=args.customers,
        output_path=output_path
    )
