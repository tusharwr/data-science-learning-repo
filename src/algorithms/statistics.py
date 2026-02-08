"""
Statistical Computations

This module provides functions for statistical calculations, particularly
useful in machine learning and ensemble methods.
"""

import math
from typing import Union


def majority_vote_accuracy(p: float, n: int) -> float:
    """
    Calculate the accuracy of a majority vote classifier.
    
    Given n independent classifiers, each with accuracy p, this function
    calculates the probability that the majority vote will be correct.
    
    This is computed using the binomial distribution:
    P(majority correct) = Σ(k=majority to n) [C(n,k) * p^k * (1-p)^(n-k)]
    
    Args:
        p (float): Accuracy of each individual classifier (0 <= p <= 1).
        n (int): Number of independent classifiers (must be odd for true majority).
    
    Returns:
        float: The accuracy of the majority vote classifier (0 <= result <= 1).
    
    Examples:
        >>> majority_vote_accuracy(0.8, 3)
        0.896
        
        >>> majority_vote_accuracy(0.7, 5)
        0.83692
        
        >>> majority_vote_accuracy(0.6, 3)
        0.648
    
    Note:
        For even n, majority is defined as n/2 + 1 (more than half).
    """
    if not 0 <= p <= 1:
        raise ValueError("Accuracy p must be between 0 and 1")
    
    if n <= 0:
        raise ValueError("Number of classifiers n must be positive")
    
    majority = n // 2 + 1  # Minimum number of correct votes needed
    accuracy = 0.0
    
    for k in range(majority, n + 1):
        # Binomial probability: C(n,k) * p^k * (1-p)^(n-k)
        ways = math.comb(n, k)
        prob = ways * (p ** k) * ((1 - p) ** (n - k))
        accuracy += prob
    
    return accuracy


def expected_value(outcomes: list, probabilities: list) -> float:
    """
    Calculate the expected value given outcomes and their probabilities.
    
    Args:
        outcomes (list): List of outcome values.
        probabilities (list): List of corresponding probabilities.
    
    Returns:
        float: The expected value.
    
    Raises:
        ValueError: If lists have different lengths or probabilities don't sum to 1.
    
    Example:
        >>> expected_value([0, 1, 6], [0.5, 0.4, 0.1])
        1.0
    """
    if len(outcomes) != len(probabilities):
        raise ValueError("Outcomes and probabilities must have the same length")
    
    if abs(sum(probabilities) - 1.0) > 1e-10:
        raise ValueError("Probabilities must sum to 1")
    
    return sum(o * p for o, p in zip(outcomes, probabilities))


def variance(outcomes: list, probabilities: list) -> float:
    """
    Calculate the variance given outcomes and their probabilities.
    
    Args:
        outcomes (list): List of outcome values.
        probabilities (list): List of corresponding probabilities.
    
    Returns:
        float: The variance.
    
    Example:
        >>> variance([0, 1, 6], [0.5, 0.4, 0.1])
        3.0
    """
    if len(outcomes) != len(probabilities):
        raise ValueError("Outcomes and probabilities must have the same length")
    
    exp = expected_value(outcomes, probabilities)
    return sum(((o - exp) ** 2) * p for o, p in zip(outcomes, probabilities))


if __name__ == "__main__":
    # Example usage
    print("Majority Vote Accuracy Examples:")
    print(f"3 classifiers, 80% accuracy each: {majority_vote_accuracy(0.8, 3):.4f}")
    print(f"5 classifiers, 70% accuracy each: {majority_vote_accuracy(0.7, 5):.4f}")
    print(f"3 classifiers, 60% accuracy each: {majority_vote_accuracy(0.6, 3):.4f}")
