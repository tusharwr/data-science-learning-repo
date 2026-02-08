"""
Fibonacci Series Generator

This module provides functions to generate Fibonacci series up to n terms.
"""

from typing import List


def fibonacci(n: int) -> List[int]:
    """
    Generate Fibonacci series up to n terms.
    
    The Fibonacci sequence is a series of numbers where each number is the sum
    of the two preceding ones, starting from 0 and 1.
    
    Args:
        n (int): Number of terms to generate. Must be a positive integer.
    
    Returns:
        List[int]: A list containing the first n Fibonacci numbers.
                  Returns empty list if n <= 0.
    
    Examples:
        >>> fibonacci(5)
        [0, 1, 1, 2, 3]
        
        >>> fibonacci(10)
        [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]
        
        >>> fibonacci(0)
        []
        
        >>> fibonacci(1)
        [0]
    """
    if n <= 0:
        return []
    elif n == 1:
        return [0]
    elif n == 2:
        return [0, 1]
    
    series = [0, 1]
    for i in range(2, n):
        series.append(series[i-1] + series[i-2])
    
    return series


def main():
    """Interactive main function for command-line usage."""
    try:
        n = int(input("Enter the number of terms for Fibonacci series: "))
        if n <= 0:
            print("Please enter a positive number.")
        else:
            result = fibonacci(n)
            print(f"Fibonacci series with {n} terms:")
            print(result)
    except ValueError:
        print("Please enter a valid number.")


if __name__ == "__main__":
    main()
