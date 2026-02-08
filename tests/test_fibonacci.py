"""
Tests for Fibonacci series generator.
"""

import pytest
from src.algorithms.fibonacci import fibonacci


class TestFibonacci:
    """Test cases for fibonacci function."""
    
    def test_fibonacci_zero(self):
        """Test fibonacci with n=0."""
        assert fibonacci(0) == []
    
    def test_fibonacci_one(self):
        """Test fibonacci with n=1."""
        assert fibonacci(1) == [0]
    
    def test_fibonacci_two(self):
        """Test fibonacci with n=2."""
        assert fibonacci(2) == [0, 1]
    
    def test_fibonacci_five(self):
        """Test fibonacci with n=5."""
        assert fibonacci(5) == [0, 1, 1, 2, 3]
    
    def test_fibonacci_ten(self):
        """Test fibonacci with n=10."""
        expected = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]
        assert fibonacci(10) == expected
    
    def test_fibonacci_negative(self):
        """Test fibonacci with negative input."""
        assert fibonacci(-1) == []
        assert fibonacci(-10) == []
    
    def test_fibonacci_large(self):
        """Test fibonacci with larger input."""
        result = fibonacci(20)
        assert len(result) == 20
        assert result[0] == 0
        assert result[1] == 1
        # Verify Fibonacci property
        for i in range(2, len(result)):
            assert result[i] == result[i-1] + result[i-2]
