"""
Intent Drift Detection

Monitors intent pattern shifts and triggers retraining alerts.
Maps to resume bullet: "drift-aware retraining"
"""

from typing import Dict, List, Any
import numpy as np
from scipy import stats
import logging

logger = logging.getLogger(__name__)


class IntentDriftDetector:
    """
    Detects drift in intent distributions using statistical tests.
    
    Methods:
    - Population Stability Index (PSI)
    - Kolmogorov-Smirnov (KS) test
    - Chi-square test for categorical distributions
    """
    
    def __init__(self, psi_threshold: float = 0.25, ks_threshold: float = 0.05):
        """
        Initialize drift detector.
        
        Args:
            psi_threshold: PSI threshold for drift alert (default: 0.25)
            ks_threshold: KS test p-value threshold (default: 0.05)
        """
        self.psi_threshold = psi_threshold
        self.ks_threshold = ks_threshold
    
    def calculate_psi(self, expected: Dict[str, float], actual: Dict[str, float]) -> float:
        """
        Calculate Population Stability Index (PSI).
        
        PSI < 0.1: No significant change
        PSI 0.1-0.25: Some change, monitor
        PSI > 0.25: Significant change, retraining needed
        
        Args:
            expected: Expected distribution (baseline)
            actual: Actual distribution (current)
            
        Returns:
            PSI score
        """
        psi = 0.0
        
        # Get all unique categories
        all_categories = set(expected.keys()) | set(actual.keys())
        
        for category in all_categories:
            expected_pct = expected.get(category, 0.0001)  # Avoid log(0)
            actual_pct = actual.get(category, 0.0001)
            
            # PSI formula: (actual - expected) * ln(actual / expected)
            psi += (actual_pct - expected_pct) * np.log(actual_pct / expected_pct)
        
        logger.info(f"PSI calculated: {psi:.4f}")
        return psi
    
    def ks_test(self, expected: List[float], actual: List[float]) -> Dict[str, float]:
        """
        Perform Kolmogorov-Smirnov test for distribution shift.
        
        Args:
            expected: Expected values (baseline)
            actual: Actual values (current)
            
        Returns:
            Dictionary with KS statistic and p-value
        """
        if len(expected) == 0 or len(actual) == 0:
            return {"statistic": 0.0, "pvalue": 1.0}
        
        statistic, pvalue = stats.ks_2samp(expected, actual)
        
        logger.info(f"KS test: statistic={statistic:.4f}, p-value={pvalue:.4f}")
        return {"statistic": statistic, "pvalue": pvalue}
    
    def detect_drift(
        self,
        current_intents: Dict[str, int],
        baseline_intents: Dict[str, int]
    ) -> Dict[str, Any]:
        """
        Detect intent drift by comparing current vs baseline distributions.
        
        Args:
            current_intents: Current intent counts
            baseline_intents: Baseline intent counts
            
        Returns:
            Dictionary with drift metrics and alert status
        """
        logger.info("Detecting intent drift")
        
        # Convert counts to distributions
        baseline_total = sum(baseline_intents.values()) or 1
        current_total = sum(current_intents.values()) or 1
        
        baseline_dist = {k: v / baseline_total for k, v in baseline_intents.items()}
        current_dist = {k: v / current_total for k, v in current_intents.items()}
        
        # Calculate PSI
        psi = self.calculate_psi(baseline_dist, current_dist)
        
        # KS test on distributions
        baseline_values = list(baseline_dist.values())
        current_values = list(current_dist.values())
        ks_result = self.ks_test(baseline_values, current_values)
        
        # Determine drift status
        drift_detected = psi > self.psi_threshold or ks_result["pvalue"] < self.ks_threshold
        
        result = {
            "psi": psi,
            "psi_threshold": self.psi_threshold,
            "ks_statistic": ks_result["statistic"],
            "ks_pvalue": ks_result["pvalue"],
            "drift_detected": drift_detected,
            "severity": self._get_severity(psi),
            "baseline_distribution": baseline_dist,
            "current_distribution": current_dist
        }
        
        if drift_detected:
            logger.warning(f"Intent drift detected! PSI: {psi:.4f}, KS p-value: {ks_result['pvalue']:.4f}")
        
        return result
    
    def _get_severity(self, psi: float) -> str:
        """Get drift severity based on PSI."""
        if psi < 0.1:
            return "none"
        elif psi < 0.25:
            return "low"
        elif psi < 0.5:
            return "medium"
        else:
            return "high"
    
    def trigger_retraining_alert(self, drift_result: Dict[str, Any]):
        """
        Trigger retraining alert when drift is detected.
        
        In production, this would:
        - Send alert to monitoring system
        - Trigger retraining pipeline
        - Update baseline distribution
        
        Args:
            drift_result: Result from detect_drift()
        """
        if drift_result["drift_detected"]:
            logger.warning("=" * 50)
            logger.warning("RETRAINING ALERT: Intent drift detected")
            logger.warning(f"PSI: {drift_result['psi']:.4f}")
            logger.warning(f"Severity: {drift_result['severity']}")
            logger.warning("=" * 50)
            
            # In production: send to alerting system (e.g., Grafana, PagerDuty)
            # alerting_system.send_alert({
            #     "type": "intent_drift",
            #     "psi": drift_result["psi"],
            #     "severity": drift_result["severity"]
            # })
