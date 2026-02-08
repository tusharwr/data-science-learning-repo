"""
Agentic Workflow Orchestrator

LangGraph-based orchestrator for multi-agent customer intent and root cause analysis.
Maps to resume bullet: "Architected the Customer Agentic Hub, a multi-agent decisioning framework"
"""

from typing import Dict, Any, TypedDict, Annotated
import logging
from langgraph.graph import StateGraph, END
import yaml

from agents.intent_agent import IntentAgent
from agents.sentiment_agent import SentimentAgent
from agents.root_cause_agent import RootCauseAgent

logger = logging.getLogger(__name__)


class WorkflowState(TypedDict):
    """State passed between agents in the workflow."""
    transcript: str
    intents: Dict[str, Any]
    sentiment: Dict[str, Any]
    root_cause: Dict[str, Any]
    next_action: Dict[str, Any]
    context: Dict[str, Any]
    metadata: Dict[str, Any]


class AgenticWorkflowOrchestrator:
    """
    Orchestrates multi-agent workflow for customer intent and root cause analysis.
    
    Workflow:
    1. Discovery Agent (Intent + Sentiment) → extracts intents and sentiment
    2. Resolution Agent (Root Cause) → determines root cause and next actions
    3. Routing Agent → executes next-best-action (API trigger or escalation)
    
    Uses LangGraph for state management and agent coordination.
    """
    
    def __init__(self, config_path: str = "config/agent_config.yaml"):
        """
        Initialize orchestrator with configuration.
        
        Args:
            config_path: Path to YAML configuration file
        """
        self.config = self._load_config(config_path)
        self.intent_agent = IntentAgent(
            model_name=self.config.get("intent_agent", {}).get("model", "gpt-4"),
            provider=self.config.get("intent_agent", {}).get("provider", "openai")
        )
        self.sentiment_agent = SentimentAgent(
            model_name=self.config.get("sentiment_agent", {}).get("model", "gemini-2.5-flash"),
            provider=self.config.get("sentiment_agent", {}).get("provider", "google")
        )
        self.root_cause_agent = RootCauseAgent(
            model_name=self.config.get("root_cause_agent", {}).get("model", "gpt-4"),
            provider=self.config.get("root_cause_agent", {}).get("provider", "openai")
        )
        self.graph = self._build_graph()
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning(f"Config file not found: {config_path}, using defaults")
            return {}
    
    def _build_graph(self) -> StateGraph:
        """Build LangGraph workflow graph."""
        workflow = StateGraph(WorkflowState)
        
        # Add nodes
        workflow.add_node("discovery", self._discovery_node)
        workflow.add_node("resolution", self._resolution_node)
        workflow.add_node("routing", self._routing_node)
        
        # Define edges
        workflow.set_entry_point("discovery")
        workflow.add_edge("discovery", "resolution")
        workflow.add_edge("resolution", "routing")
        workflow.add_edge("routing", END)
        
        return workflow.compile()
    
    def _discovery_node(self, state: WorkflowState) -> WorkflowState:
        """
        Discovery agent node: extracts intents and sentiment.
        
        Maps to resume: "analyze transcripts, identify intents/sentiments/issues"
        """
        logger.info("Discovery agent: Extracting intents and sentiment")
        transcript = state["transcript"]
        context = state.get("context", {})
        
        # Extract intents
        intent_result = self.intent_agent.extract_intents(transcript, context)
        intents = intent_result.dict()
        
        # Analyze sentiment
        sentiment_result = self.sentiment_agent.analyze_sentiment(transcript, context)
        sentiment = sentiment_result.dict()
        
        state["intents"] = intents
        state["sentiment"] = sentiment
        state["metadata"] = state.get("metadata", {})
        state["metadata"]["discovery_completed"] = True
        
        return state
    
    def _resolution_node(self, state: WorkflowState) -> WorkflowState:
        """
        Resolution agent node: determines root cause and next-best actions.
        
        Maps to resume: "determine root causes, select next-best actions"
        """
        logger.info("Resolution agent: Analyzing root cause")
        transcript = state["transcript"]
        intents = state["intents"]
        sentiment = state["sentiment"]
        context = state.get("context", {})
        
        # Analyze root cause
        root_cause_result = self.root_cause_agent.analyze_root_cause(
            transcript, intents, sentiment, context
        )
        root_cause = root_cause_result.dict()
        
        state["root_cause"] = root_cause
        state["metadata"]["resolution_completed"] = True
        
        return state
    
    def _routing_node(self, state: WorkflowState) -> WorkflowState:
        """
        Routing agent node: executes next-best-action.
        
        Maps to resume: "autonomously trigger backend APIs or Tier-2/domain escalations"
        """
        logger.info("Routing agent: Executing next-best-action")
        root_cause = state["root_cause"]
        next_actions = root_cause.get("next_best_actions", [])
        
        if next_actions:
            primary_action = next_actions[0]
            action_type = primary_action.get("action_type")
            
            if action_type == "api_trigger":
                # Trigger backend API (in production, this would make actual API call)
                logger.info(f"Triggering API: {primary_action.get('api_endpoint')}")
                state["next_action"] = {
                    "type": "api_trigger",
                    "endpoint": primary_action.get("api_endpoint"),
                    "parameters": primary_action.get("parameters", {}),
                    "status": "triggered"
                }
            elif action_type == "escalation":
                # Escalate to Tier-2
                logger.info("Escalating to Tier-2")
                state["next_action"] = {
                    "type": "escalation",
                    "tier": "Tier-2",
                    "reason": root_cause.get("primary_root_cause", {}).get("cause_description", ""),
                    "status": "escalated"
                }
            else:
                state["next_action"] = {
                    "type": action_type,
                    "description": primary_action.get("action_description"),
                    "status": "completed"
                }
        else:
            state["next_action"] = {"type": "no_action", "status": "none"}
        
        state["metadata"]["routing_completed"] = True
        return state
    
    def run(self, transcript: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Execute the complete workflow.
        
        Args:
            transcript: Customer service transcript text
            context: Optional context (customer history, system status, etc.)
            
        Returns:
            Complete workflow result with intents, sentiment, root cause, and next action
        """
        logger.info("Starting agentic workflow")
        
        initial_state: WorkflowState = {
            "transcript": transcript,
            "intents": {},
            "sentiment": {},
            "root_cause": {},
            "next_action": {},
            "context": context or {},
            "metadata": {}
        }
        
        # Execute workflow
        final_state = self.graph.invoke(initial_state)
        
        # Compile result
        result = {
            "detected_intents": final_state["intents"],
            "sentiment": final_state["sentiment"],
            "root_cause": final_state["root_cause"],
            "next_action": final_state["next_action"],
            "confidence": {
                "intent": final_state["intents"].get("intents", [{}])[0].get("confidence", 0.0) if final_state["intents"].get("intents") else 0.0,
                "root_cause": final_state["root_cause"].get("primary_root_cause", {}).get("confidence", 0.0),
                "resolution": final_state["root_cause"].get("resolution_confidence", 0.0)
            },
            "metadata": final_state["metadata"]
        }
        
        logger.info("Workflow completed successfully")
        return result
