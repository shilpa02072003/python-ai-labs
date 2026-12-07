"""Intentionally flawed module demonstrating rules Q001–Q006."""

import json
import os as operating_system
from pathlib import Path


def undocumented_add(a, b):
    return a + b


def unused_param_example(used_value: int, unused_flag: bool) -> int:
    """Only uses one of its two parameters."""
    return used_value * 2


def too_many_params(alpha: int, beta: int, gamma: int, delta: int) -> int:
    """Exceeds the three-parameter threshold."""
    return alpha + beta + gamma + delta


def overly_long_function(items: list[int]) -> int:
    """Exceeds the 20-line function length limit."""
    total = 0
    total += 1
    total += 2
    total += 3
    total += 4
    total += 5
    total += 6
    total += 7
    total += 8
    total += 9
    total += 10
    total += 11
    total += 12
    total += 13
    total += 14
    total += 15
    total += 16
    total += 17
    for item in items:
        total += item
    return total


def duplicate_worker(value: int) -> int:
    """First definition of duplicate_worker."""
    return value + 1


def duplicate_worker(value: int) -> int:
    """Second definition of duplicate_worker in the same module scope."""
    return value + 2


class DuplicateService:
    """First class definition."""

    def ping(self) -> str:
        """Return a health string."""
        return "pong"


class DuplicateService:
    """Duplicate class name in the same module scope."""

    def ping(self) -> str:
        """Return a different health string."""
        return "pong-v2"


def use_path() -> str:
    """Uses Path so only json and operating_system are unused."""
    return Path(".").name
