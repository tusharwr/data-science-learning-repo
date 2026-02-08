"""
Tests for statistical computation functions.
"""

import pytest
from src.algorithms.statistics import (
    majority_vote_accuracy,
    expected_value,
    variance
)


class TestMajorityVoteAccuracy:
    """Test cases for majority_vote_accuracy function."""
    
    def test_three_classifiers_eighty_percent(self):
        """Test with 3 classifiers at 80% accuracy."""
        result = majority_vote_accuracy(0.8, 3)
        assert abs(result - 0.896) < 0.001
    
    def test_five_classifiers_seventy_percent(self):
        """Test with 5 classifiers at 70% accuracy."""
        result = majority_vote_accuracy(0.7, 5)
        assert abs(result - 0.83692) < 0.001
    
    def test_perfect_accuracy(self):
        """Test with perfect individual accuracy."""
        assert majority_vote_accuracy(1.0, 3) == 1.0
    
    def test_zero_accuracy(self):
        """Test with zero individual accuracy."""
        assert majority_vote_accuracy(0.0, 3) == 0.0
    
    def test_invalid_accuracy_high(self):
        """Test with accuracy > 1."""
        with pytest.raises(ValueError):
            majority_vote_accuracy(1.5, 3)
    
    def test_invalid_accuracy_negative(self):
        """Test with negative accuracy."""
        with pytest.raises(ValueError):
            majority_vote_accuracy(-0.1, 3)
    
    def test_invalid_classifiers(self):
        """Test with invalid number of classifiers."""
        with pytest.raises(ValueError):
            majority_vote_accuracy(0.8, 0)
        with pytest.raises(ValueError):
            majority_vote_accuracy(0.8, -1)


class TestExpectedValue:
    """Test cases for expected_value function."""
    
    def test_basic_expected_value(self):
        """Test basic expected value calculation."""
        outcomes = [0, 1, 6]
        probabilities = [0.5, 0.4, 0.1]
        result = expected_value(outcomes, probabilities)
        assert abs(result - 1.0) < 0.001
    
    def test_mismatched_lengths(self):
        """Test with mismatched list lengths."""
        with pytest.raises(ValueError):
            expected_value([1, 2], [0.5, 0.3, 0.2])
    
    def test_invalid_probabilities(self):
        """Test with probabilities that don't sum to 1."""
        with pytest.raises(ValueError):
            expected_value([1, 2], [0.5, 0.3])


class TestVariance:
    """Test cases for variance function."""
    
    def test_basic_variance(self):
        """Test basic variance calculation."""
        outcomes = [0, 1, 6]
        probabilities = [0.5, 0.4, 0.1]
        result = variance(outcomes, probabilities)
        assert abs(result - 3.0) < 0.1
    
    def test_mismatched_lengths(self):
        """Test with mismatched list lengths."""
        with pytest.raises(ValueError):
            variance([1, 2], [0.5, 0.3, 0.2])
