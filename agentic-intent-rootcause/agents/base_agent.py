"""
Base Agent Class

Provides a reusable framework for LLM-powered agents with:
- Structured output using Pydantic schemas
- Error handling and retries
- Token usage tracking
- Logging and observability
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, TypeVar, Generic
import logging
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mistralai import ChatMistralAI

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class BaseAgent(ABC, Generic[T]):
    """
    Base class for all agents in the system.
    
    Provides common functionality:
    - LLM initialization and management
    - Structured output parsing
    - Error handling and retries
    - Token usage tracking
    """
    
    def __init__(
        self,
        model_name: str = "gpt-4",
        provider: str = "openai",
        temperature: float = 0.0,
        max_retries: int = 3,
        **kwargs
    ):
        """
        Initialize base agent.
        
        Args:
            model_name: Name of the LLM model to use
            provider: LLM provider ("openai", "google", "mistral")
            temperature: Sampling temperature (0.0 for deterministic)
            max_retries: Maximum retry attempts on failure
        """
        self.model_name = model_name
        self.provider = provider
        self.temperature = temperature
        self.max_retries = max_retries
        self.llm = self._initialize_llm(**kwargs)
        self.token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        
    def _initialize_llm(self, **kwargs):
        """Initialize LLM based on provider."""
        if self.provider == "openai":
            return ChatOpenAI(
                model_name=self.model_name,
                temperature=self.temperature,
                **kwargs
            )
        elif self.provider == "google":
            return ChatGoogleGenerativeAI(
                model=self.model_name,
                temperature=self.temperature,
                **kwargs
            )
        elif self.provider == "mistral":
            return ChatMistralAI(
                model=self.model_name,
                temperature=self.temperature,
                **kwargs
            )
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")
    
    @abstractmethod
    def get_output_schema(self) -> type[T]:
        """Return Pydantic schema for structured output."""
        pass
    
    @abstractmethod
    def get_system_prompt(self) -> str:
        """Return system prompt for the agent."""
        pass
    
    def _track_token_usage(self, response: Any):
        """Track token usage from LLM response."""
        if hasattr(response, "response_metadata"):
            metadata = response.response_metadata
            if "token_usage" in metadata:
                usage = metadata["token_usage"]
                self.token_usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
                self.token_usage["completion_tokens"] += usage.get("completion_tokens", 0)
                self.token_usage["total_tokens"] += usage.get("total_tokens", 0)
    
    def invoke(
        self,
        user_input: str,
        context: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> T:
        """
        Invoke agent with user input and optional context.
        
        Args:
            user_input: User's input text (e.g., transcript)
            context: Optional context dictionary
            **kwargs: Additional arguments for LLM invocation
            
        Returns:
            Structured output matching agent's schema
        """
        system_prompt = self.get_system_prompt()
        output_schema = self.get_output_schema()
        
        # Build prompt with context if provided
        if context:
            context_str = self._format_context(context)
            full_prompt = f"{system_prompt}\n\nContext:\n{context_str}\n\nUser Input:\n{user_input}"
        else:
            full_prompt = f"{system_prompt}\n\nUser Input:\n{user_input}"
        
        # Retry logic
        last_error = None
        for attempt in range(self.max_retries):
            try:
                # Use structured output if supported
                if hasattr(self.llm, "with_structured_output"):
                    structured_llm = self.llm.with_structured_output(output_schema)
                    response = structured_llm.invoke(full_prompt)
                else:
                    # Fallback: parse JSON from text response
                    response = self.llm.invoke(full_prompt)
                    response = self._parse_response(response, output_schema)
                
                self._track_token_usage(response)
                logger.info(f"Agent {self.__class__.__name__} completed successfully")
                return response
                
            except Exception as e:
                last_error = e
                logger.warning(f"Attempt {attempt + 1} failed: {str(e)}")
                if attempt < self.max_retries - 1:
                    continue
                else:
                    raise RuntimeError(f"Agent failed after {self.max_retries} attempts: {str(last_error)}")
        
        raise RuntimeError(f"Agent invocation failed: {str(last_error)}")
    
    def _format_context(self, context: Dict[str, Any]) -> str:
        """Format context dictionary into string."""
        context_parts = []
        for key, value in context.items():
            context_parts.append(f"{key}: {value}")
        return "\n".join(context_parts)
    
    def _parse_response(self, response: Any, schema: type[T]) -> T:
        """Parse LLM response into Pydantic schema."""
        if isinstance(response, schema):
            return response
        
        # Extract content if it's a message object
        if hasattr(response, "content"):
            content = response.content
        else:
            content = str(response)
        
        # Try to parse as JSON
        import json
        try:
            if isinstance(content, str):
                # Extract JSON from markdown code blocks if present
                if "```json" in content:
                    content = content.split("```json")[1].split("```")[0].strip()
                elif "```" in content:
                    content = content.split("```")[1].split("```")[0].strip()
                
                data = json.loads(content)
            else:
                data = content
            
            return schema(**data)
        except Exception as e:
            logger.error(f"Failed to parse response: {str(e)}")
            raise ValueError(f"Could not parse response into {schema.__name__}: {str(e)}")
    
    def get_token_usage(self) -> Dict[str, int]:
        """Get cumulative token usage statistics."""
        return self.token_usage.copy()
    
    def reset_token_usage(self):
        """Reset token usage counters."""
        self.token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
