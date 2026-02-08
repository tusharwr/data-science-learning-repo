"""
Intent Extraction Agent

Specialized agent for extracting customer intents from transcripts.
Maps to resume bullet: "identify intents/sentiments/issues"
"""

from typing import List, Optional
from pydantic import BaseModel, Field
from .base_agent import BaseAgent

import logging
logger = logging.getLogger(__name__)


class Intent(BaseModel):
    """Individual intent identified in transcript."""
    intent_type: str = Field(description="Type of intent (e.g., 'billing_inquiry', 'technical_issue')")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score for this intent")
    supporting_text: str = Field(description="Text snippet from transcript supporting this intent")
    priority: str = Field(description="Priority level: 'high', 'medium', 'low'")


class IntentExtractionOutput(BaseModel):
    """Structured output for intent extraction."""
    intents: List[Intent] = Field(description="List of identified intents")
    primary_intent: str = Field(description="Most prominent intent")
    intent_summary: str = Field(description="Summary of all intents")
    requires_escalation: bool = Field(description="Whether this requires human escalation")


class IntentAgent(BaseAgent[IntentExtractionOutput]):
    """
    Agent specialized in extracting customer intents from transcripts.
    
    Uses structured prompting with multi-shot examples to identify:
    - Primary and secondary intents
    - Intent confidence scores
    - Escalation requirements
    """
    
    def __init__(self, model_name: str = "gpt-4", provider: str = "openai", **kwargs):
        super().__init__(model_name=model_name, provider=provider, **kwargs)
    
    def get_output_schema(self) -> type[IntentExtractionOutput]:
        return IntentExtractionOutput
    
    def get_system_prompt(self) -> str:
        return """You are an expert at analyzing customer service transcripts to identify customer intents.

Your task is to:
1. Extract all customer intents from the transcript
2. Identify the primary intent (most prominent)
3. Assign confidence scores to each intent
4. Determine if escalation is required

Intent categories include (but not limited to):
- billing_inquiry: Questions about charges, payments, refunds
- technical_issue: Problems with service, connectivity, devices
- account_management: Changes to account, settings, preferences
- product_inquiry: Questions about products, plans, features
- complaint: Customer complaints or dissatisfaction
- cancellation_request: Requests to cancel service
- repeat_caller: Customer calling about previously unresolved issue

Guidelines:
- Be thorough: identify all intents, not just the primary one
- Use confidence scores to indicate certainty
- Mark as requires_escalation if intent suggests urgent/complex issue
- Extract supporting text snippets for each intent

Output format: JSON with intents array, primary_intent, intent_summary, and requires_escalation flag."""
    
    def extract_intents(self, transcript: str, context: Optional[dict] = None) -> IntentExtractionOutput:
        """
        Extract intents from customer transcript.
        
        Args:
            transcript: Customer service transcript text
            context: Optional context (e.g., customer history, previous calls)
            
        Returns:
            IntentExtractionOutput with identified intents
        """
        logger.info("Extracting intents from transcript")
        result = self.invoke(transcript, context=context)
        logger.info(f"Identified {len(result.intents)} intents, primary: {result.primary_intent}")
        return result
