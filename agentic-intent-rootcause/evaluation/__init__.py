"""
Evaluation Module

Contains evaluation and monitoring components:
- LLM-as-a-Judge evaluation
- Intent drift detection
- Hallucination control
"""

from .llm_as_judge import LLMJudgeEvaluator
from .intent_drift_metrics import IntentDriftDetector

__all__ = ["LLMJudgeEvaluator", "IntentDriftDetector"]
