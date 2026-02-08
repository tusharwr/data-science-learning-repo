"""
Usage Examples

This file demonstrates how to use the algorithms and functions in this repository.
"""

from src.algorithms.fibonacci import fibonacci
from src.algorithms.statistics import (
    majority_vote_accuracy,
    expected_value,
    variance
)


def example_fibonacci():
    """Demonstrate Fibonacci series generation."""
    print("=" * 50)
    print("Fibonacci Series Examples")
    print("=" * 50)
    
    # Generate first 10 Fibonacci numbers
    print("\nFirst 10 Fibonacci numbers:")
    result = fibonacci(10)
    print(result)
    
    # Generate first 20 Fibonacci numbers
    print("\nFirst 20 Fibonacci numbers:")
    result = fibonacci(20)
    print(result)
    
    # Edge cases
    print("\nEdge cases:")
    print(f"fibonacci(0): {fibonacci(0)}")
    print(f"fibonacci(1): {fibonacci(1)}")
    print(f"fibonacci(2): {fibonacci(2)}")


def example_majority_vote():
    """Demonstrate majority vote accuracy calculations."""
    print("\n" + "=" * 50)
    print("Majority Vote Accuracy Examples")
    print("=" * 50)
    
    # Example 1: 3 classifiers at 80% accuracy
    accuracy = majority_vote_accuracy(0.8, 3)
    print(f"\n3 classifiers, each with 80% accuracy:")
    print(f"Majority vote accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Example 2: 5 classifiers at 70% accuracy
    accuracy = majority_vote_accuracy(0.7, 5)
    print(f"\n5 classifiers, each with 70% accuracy:")
    print(f"Majority vote accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Example 3: 7 classifiers at 60% accuracy
    accuracy = majority_vote_accuracy(0.6, 7)
    print(f"\n7 classifiers, each with 60% accuracy:")
    print(f"Majority vote accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Comparison: How accuracy improves with more classifiers
    print("\n" + "-" * 50)
    print("Accuracy improvement with more classifiers (70% individual):")
    for n in [3, 5, 7, 9, 11]:
        acc = majority_vote_accuracy(0.7, n)
        print(f"  {n} classifiers: {acc:.4f} ({acc*100:.2f}%)")


def example_statistics():
    """Demonstrate statistical computations."""
    print("\n" + "=" * 50)
    print("Statistical Computations Examples")
    print("=" * 50)
    
    # Expected value example
    outcomes = [0, 1, 6]
    probabilities = [0.5, 0.4, 0.1]
    
    exp = expected_value(outcomes, probabilities)
    var = variance(outcomes, probabilities)
    
    print(f"\nOutcomes: {outcomes}")
    print(f"Probabilities: {probabilities}")
    print(f"Expected Value: {exp:.2f}")
    print(f"Variance: {var:.2f}")
    print(f"Standard Deviation: {var**0.5:.2f}")


def main():
    """Run all examples."""
    example_fibonacci()
    example_majority_vote()
    example_statistics()
    
    print("\n" + "=" * 50)
    print("All examples completed!")
    print("=" * 50)


if __name__ == "__main__":
    main()
