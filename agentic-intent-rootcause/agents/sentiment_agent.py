"""
Sentiment Analysis Agent

Specialized agent for analyzing customer sentiment from transcripts.
Maps to resume bullet: "identify intents/sentiments/issues"
"""

from typing import Optional
from pydantic import BaseModel, Field
from .base_agent import BaseAgent

import logging
logger = logging.getLogger(__name__)


class SentimentAnalysisOutput(BaseModel):
    """Structured output for sentiment analysis."""
    overall_sentiment: str = Field(description="Overall sentiment: 'positive', 'neutral', 'negative'")
    sentiment_score: float = Field(ge=-1.0, le=1.0, description="Sentiment score from -1 (very negative) to 1 (very positive)")
    emotion: str = Field(description="Primary emotion detected (e.g., 'frustrated', 'satisfied', 'angry')")
    urgency_level: str = Field(description="Urgency: 'critical', 'high', 'medium', 'low'")
    key_phrases: list[str] = Field(description="Key phrases indicating sentiment")
    sentiment_trend: str = Field(description="Trend: 'improving', 'stable', 'deteriorating'")


class SentimentAgent(BaseAgent[SentimentAnalysisOutput]):
    """
    Agent specialized in analyzing customer sentiment from transcripts.
    
    Identifies:
    - Overall sentiment polarity
    - Emotional state
    - Urgency indicators
    - Sentiment trends throughout conversation
    """
    
    def __init__(self, model_name: str = "gemini-2.5-flash", provider: str = "google", **kwargs):
        # Use Gemini Flash for faster sentiment analysis
        super().__init__(model_name=model_name, provider=provider, **kwargs)
    
    def get_output_schema(self) -> type[SentimentAnalysisOutput]:
        return SentimentAnalysisOutput
    
    def get_system_prompt(self) -> str:
        return """You are an expert at analyzing customer sentiment and emotions in service transcripts.

Your task is to:
1. Determine overall sentiment (positive/neutral/negative)
2. Assign a sentiment score from -1.0 (very negative) to 1.0 (very positive)
3. Identify the primary emotion
4. Assess urgency level
5. Extract key phrases that indicate sentiment
6. Determine if sentiment is improving, stable, or deteriorating

Sentiment indicators:
- Positive: satisfaction, appreciation, helpful, resolved
- Negative: frustration, anger, disappointment, unresolved
- Neutral: factual, informational, no strong emotion

Urgency indicators:
- Critical: threats, legal action, immediate escalation needed
- High: strong negative emotion, repeat calls, time-sensitive
- Medium: moderate concern, standard handling
- Low: informational, routine inquiry

Output format: JSON with overall_sentiment, sentiment_score, emotion, urgency_level, key_phrases, and sentiment_trend."""
    
    def analyze_sentiment(self, transcript: str, context: Optional[dict] = None) -> SentimentAnalysisOutput:
        """
        Analyze sentiment from customer transcript.
        
        Args:
            transcript: Customer service transcript text
            context: Optional context (e.g., previous interactions)
            
        Returns:
            SentimentAnalysisOutput with sentiment analysis
        """
        logger.info("Analyzing sentiment from transcript")
        result = self.invoke(transcript, context=context)
        logger.info(f"Sentiment: {result.overall_sentiment} (score: {result.sentiment_score:.2f})")
        return result
