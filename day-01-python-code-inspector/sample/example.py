import os
from pathlib import Path


def greet(name: str) -> str:
    """Return a greeting message."""
    return f"Hello, {name}!"


def calculate_sum(numbers: list[int]) -> int:
    """Return the sum of a list of integers."""
    return sum(numbers)


class DataProcessor:
    """Simple example class to demonstrate AST inspection."""

    def __init__(self, source: str) -> None:
        self.source = source

    def process(self) -> int:
        return len(self.source)
