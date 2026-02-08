"""
Root Cause Analysis Agent

Specialized agent for determining root causes using CoT/ReAct reasoning.
Maps to resume bullet: "determine root causes, select next-best actions"
"""

from typing import Optional, List
from pydantic import BaseModel, Field
from .base_agent import BaseAgent

import logging
logger = logging.getLogger(__name__)


class RootCause(BaseModel):
    """Identified root cause."""
    cause_category: str = Field(description="Category of root cause")
    cause_description: str = Field(description="Detailed description of root cause")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in root cause identification")
    evidence: List[str] = Field(description="Evidence from transcript supporting this root cause")


class NextBestAction(BaseModel):
    """Recommended next best action."""
    action_type: str = Field(description="Type of action: 'api_trigger', 'escalation', 'information_provided'")
    action_description: str = Field(description="Detailed description of action")
    api_endpoint: Optional[str] = Field(default=None, description="API endpoint to trigger if applicable")
    parameters: dict = Field(default_factory=dict, description="Parameters for API call")
    expected_outcome: str = Field(description="Expected outcome of this action")


class RootCauseAnalysisOutput(BaseModel):
    """Structured output for root cause analysis."""
    root_causes: List[RootCause] = Field(description="List of identified root causes (may be multiple)")
    primary_root_cause: RootCause = Field(description="Most likely root cause")
    reasoning_chain: List[str] = Field(description="Chain of reasoning steps (CoT)")
    next_best_actions: List[NextBestAction] = Field(description="Recommended next best actions")
    requires_tier2_escalation: bool = Field(description="Whether this requires Tier-2 escalation")
    resolution_confidence: float = Field(ge=0.0, le=1.0, description="Confidence that action will resolve issue")


class RootCauseAgent(BaseAgent[RootCauseAnalysisOutput]):
    """
    Agent specialized in root cause analysis using Chain-of-Thought (CoT) and ReAct reasoning.
    
    Uses structured reasoning to:
    1. Analyze transcript and identified intents
    2. Build reasoning chain (CoT)
    3. Identify root causes
    4. Select next-best actions
    5. Determine if escalation is needed
    """
    
    def __init__(self, model_name: str = "gpt-4", provider: str = "openai", **kwargs):
        # Use GPT-4 for complex reasoning
        super().__init__(model_name=model_name, provider=provider, temperature=0.1, **kwargs)
    
    def get_output_schema(self) -> type[RootCauseAnalysisOutput]:
        return RootCauseAnalysisOutput
    
    def get_system_prompt(self) -> str:
        return """You are an expert at root cause analysis for customer service issues.

Your task is to:
1. Analyze the customer transcript and identified intents
2. Use Chain-of-Thought (CoT) reasoning to identify root causes
3. Build a reasoning chain showing your thought process
4. Determine the primary root cause
5. Recommend next-best actions
6. Decide if Tier-2 escalation is needed

Reasoning approach (CoT/ReAct):
- Think step by step
- Consider multiple hypotheses
- Evaluate evidence for each hypothesis
- Select most likely root cause
- Propose actions that address root cause, not just symptoms

Root cause categories:
- system_issue: Technical/system problems
- process_issue: Process or policy problems
- communication_issue: Misunderstanding or miscommunication
- billing_issue: Billing or payment problems
- product_issue: Product or service limitations
- customer_expectation: Unmet customer expectations

Next-best actions:
- api_trigger: Automated action via API (e.g., refund, account update)
- information_provided: Provide information or explanation
- escalation: Escalate to Tier-2 or specialized team
- callback_scheduled: Schedule follow-up call
- self_service: Guide to self-service option

Output format: JSON with root_causes array, primary_root_cause, reasoning_chain, next_best_actions, requires_tier2_escalation, and resolution_confidence."""
    
    def analyze_root_cause(
        self,
        transcript: str,
        intents: dict,
        sentiment: dict,
        context: Optional[dict] = None
    ) -> RootCauseAnalysisOutput:
        """
        Analyze root cause from transcript and agent outputs.
        
        Args:
            transcript: Customer service transcript text
            intents: Output from IntentAgent
            sentiment: Output from SentimentAgent
            context: Optional context (e.g., customer history, system status)
            
        Returns:
            RootCauseAnalysisOutput with root cause analysis and next-best actions
        """
        logger.info("Analyzing root cause")
        
        # Build context from other agents' outputs
        analysis_context = {
            "intents": intents,
            "sentiment": sentiment,
            **context if context else {}
        }
        
        # Include intents and sentiment in the prompt
        prompt = f"""Transcript:
{transcript}

Identified Intents:
{self._format_intents(intents)}

Sentiment Analysis:
{self._format_sentiment(sentiment)}

Analyze the root cause and recommend next-best actions."""
        
        result = self.invoke(prompt, context=analysis_context)
        logger.info(f"Root cause identified: {result.primary_root_cause.cause_category}")
        logger.info(f"Next action: {result.next_best_actions[0].action_type if result.next_best_actions else 'None'}")
        return result
    
    def _format_intents(self, intents: dict) -> str:
        """Format intent output for prompt."""
        if isinstance(intents, dict) and "intents" in intents:
            intent_list = intents["intents"]
            formatted = []
            for intent in intent_list:
                formatted.append(f"- {intent.get('intent_type', 'unknown')}: {intent.get('intent_summary', '')}")
            return "\n".join(formatted)
        return str(intents)
    
    def _format_sentiment(self, sentiment: dict) -> str:
        """Format sentiment output for prompt."""
        if isinstance(sentiment, dict):
            return f"Overall: {sentiment.get('overall_sentiment', 'unknown')}, Score: {sentiment.get('sentiment_score', 0):.2f}, Urgency: {sentiment.get('urgency_level', 'unknown')}"
        return str(sentiment)
