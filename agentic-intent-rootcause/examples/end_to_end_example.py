"""
End-to-End Example

Complete workflow demonstration showing:
1. Intent extraction
2. Sentiment analysis
3. Root cause analysis
4. Next-best-action selection
5. Evaluation and drift detection
"""

import json
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from workflows.orchestrator import AgenticWorkflowOrchestrator
from evaluation.llm_as_judge import LLMJudgeEvaluator
from evaluation.intent_drift_metrics import IntentDriftDetector


def load_transcript(transcript_id: str = "12345") -> str:
    """Load sample transcript."""
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample_transcripts.json")
    with open(data_path, 'r') as f:
        data = json.load(f)
    
    for transcript in data["transcripts"]:
        if transcript["id"] == transcript_id:
            return transcript["text"]
    
    raise ValueError(f"Transcript {transcript_id} not found")


def main():
    """Run end-to-end workflow example."""
    print("=" * 70)
    print("Agentic Customer Intent & Root Cause Analysis - End-to-End Example")
    print("=" * 70)
    
    # Load transcript
    transcript = load_transcript("12345")
    print(f"\n📝 Transcript:\n{transcript}\n")
    
    # Initialize orchestrator
    print("🚀 Initializing workflow orchestrator...")
    orchestrator = AgenticWorkflowOrchestrator(config_path="config/agent_config.yaml")
    
    # Execute workflow
    print("\n🔄 Executing multi-agent workflow...")
    result = orchestrator.run(transcript, context={"customer_id": "CUST001"})
    
    # Display results
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    
    print("\n📊 Detected Intents:")
    intents = result["detected_intents"].get("intents", [])
    for intent in intents:
        print(f"  - {intent.get('intent_type', 'unknown')}: {intent.get('supporting_text', '')[:50]}...")
        print(f"    Confidence: {intent.get('confidence', 0):.2f}, Priority: {intent.get('priority', 'unknown')}")
    
    print(f"\n💭 Primary Intent: {result['detected_intents'].get('primary_intent', 'unknown')}")
    
    print("\n😊 Sentiment Analysis:")
    sentiment = result["sentiment"]
    print(f"  - Overall: {sentiment.get('overall_sentiment', 'unknown')}")
    print(f"  - Score: {sentiment.get('sentiment_score', 0):.2f}")
    print(f"  - Emotion: {sentiment.get('emotion', 'unknown')}")
    print(f"  - Urgency: {sentiment.get('urgency_level', 'unknown')}")
    
    print("\n🔍 Root Cause Analysis:")
    root_cause = result["root_cause"]
    primary = root_cause.get("primary_root_cause", {})
    print(f"  - Category: {primary.get('cause_category', 'unknown')}")
    print(f"  - Description: {primary.get('cause_description', 'unknown')}")
    print(f"  - Confidence: {primary.get('confidence', 0):.2f}")
    
    print("\n🎯 Next Best Action:")
    next_action = result["next_action"]
    print(f"  - Type: {next_action.get('type', 'unknown')}")
    if next_action.get("endpoint"):
        print(f"  - API Endpoint: {next_action.get('endpoint')}")
    print(f"  - Status: {next_action.get('status', 'unknown')}")
    
    print("\n📈 Confidence Scores:")
    confidence = result["confidence"]
    print(f"  - Intent: {confidence.get('intent', 0):.2f}")
    print(f"  - Root Cause: {confidence.get('root_cause', 0):.2f}")
    print(f"  - Resolution: {confidence.get('resolution', 0):.2f}")
    
    # Evaluation example
    print("\n" + "=" * 70)
    print("EVALUATION (LLM-as-a-Judge)")
    print("=" * 70)
    
    evaluator = LLMJudgeEvaluator()
    evaluation = evaluator.evaluate(
        predictions=result,
        transcript=transcript
    )
    
    print(f"\n✅ Overall Score: {evaluation.criteria.overall_score:.2f}")
    print(f"  - Accuracy: {evaluation.criteria.accuracy:.2f}")
    print(f"  - Completeness: {evaluation.criteria.completeness:.2f}")
    print(f"  - Reasoning Quality: {evaluation.criteria.reasoning_quality:.2f}")
    print(f"  - Hallucination Detected: {evaluation.criteria.hallucination_detected}")
    
    if evaluation.recommendations:
        print("\n💡 Recommendations:")
        for rec in evaluation.recommendations:
            print(f"  - {rec}")
    
    # Drift detection example
    print("\n" + "=" * 70)
    print("DRIFT DETECTION")
    print("=" * 70)
    
    detector = IntentDriftDetector()
    
    # Baseline distribution (from historical data)
    baseline_intents = {
        "billing_inquiry": 100,
        "technical_issue": 150,
        "account_management": 50,
        "cancellation_request": 30
    }
    
    # Current distribution (simulated)
    current_intents = {
        "billing_inquiry": 120,  # Increased
        "technical_issue": 140,
        "account_management": 45,
        "cancellation_request": 50  # Significantly increased
    }
    
    drift_result = detector.detect_drift(current_intents, baseline_intents)
    
    print(f"\n📊 PSI Score: {drift_result['psi']:.4f}")
    print(f"  - Threshold: {drift_result['psi_threshold']}")
    print(f"  - Drift Detected: {drift_result['drift_detected']}")
    print(f"  - Severity: {drift_result['severity']}")
    
    if drift_result["drift_detected"]:
        print("\n⚠️  Retraining alert triggered!")
        detector.trigger_retraining_alert(drift_result)
    
    print("\n" + "=" * 70)
    print("Example completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    # Note: This requires API keys to be set in environment variables
    # export OPENAI_API_KEY="your-key"
    # export GOOGLE_API_KEY="your-key"
    
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        print("\nNote: Make sure API keys are set in environment variables:")
        print("  - OPENAI_API_KEY")
        print("  - GOOGLE_API_KEY (for Gemini)")
        sys.exit(1)
