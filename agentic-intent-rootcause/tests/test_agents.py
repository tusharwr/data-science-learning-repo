"""
Tests for Agent Classes

Unit tests for intent, sentiment, and root cause agents.
"""

import pytest
from unittest.mock import Mock, patch
from agents.intent_agent import IntentAgent, IntentExtractionOutput
from agents.sentiment_agent import SentimentAgent, SentimentAnalysisOutput
from agents.root_cause_agent import RootCauseAgent, RootCauseAnalysisOutput


class TestIntentAgent:
    """Tests for IntentAgent."""
    
    @pytest.fixture
    def intent_agent(self):
        """Create IntentAgent instance."""
        with patch('agents.base_agent.ChatOpenAI'):
            return IntentAgent(model_name="gpt-4", provider="openai")
    
    def test_intent_agent_initialization(self, intent_agent):
        """Test IntentAgent initialization."""
        assert intent_agent.model_name == "gpt-4"
        assert intent_agent.provider == "openai"
    
    def test_get_output_schema(self, intent_agent):
        """Test output schema."""
        schema = intent_agent.get_output_schema()
        assert schema == IntentExtractionOutput
    
    def test_get_system_prompt(self, intent_agent):
        """Test system prompt contains key elements."""
        prompt = intent_agent.get_system_prompt()
        assert "intent" in prompt.lower()
        assert "transcript" in prompt.lower()


class TestSentimentAgent:
    """Tests for SentimentAgent."""
    
    @pytest.fixture
    def sentiment_agent(self):
        """Create SentimentAgent instance."""
        with patch('agents.base_agent.ChatGoogleGenerativeAI'):
            return SentimentAgent(model_name="gemini-2.5-flash", provider="google")
    
    def test_sentiment_agent_initialization(self, sentiment_agent):
        """Test SentimentAgent initialization."""
        assert sentiment_agent.model_name == "gemini-2.5-flash"
        assert sentiment_agent.provider == "google"
    
    def test_get_output_schema(self, sentiment_agent):
        """Test output schema."""
        schema = sentiment_agent.get_output_schema()
        assert schema == SentimentAnalysisOutput


class TestRootCauseAgent:
    """Tests for RootCauseAgent."""
    
    @pytest.fixture
    def root_cause_agent(self):
        """Create RootCauseAgent instance."""
        with patch('agents.base_agent.ChatOpenAI'):
            return RootCauseAgent(model_name="gpt-4", provider="openai")
    
    def test_root_cause_agent_initialization(self, root_cause_agent):
        """Test RootCauseAgent initialization."""
        assert root_cause_agent.model_name == "gpt-4"
        assert root_cause_agent.temperature == 0.1  # Lower temp for reasoning
    
    def test_get_output_schema(self, root_cause_agent):
        """Test output schema."""
        schema = root_cause_agent.get_output_schema()
        assert schema == RootCauseAnalysisOutput
