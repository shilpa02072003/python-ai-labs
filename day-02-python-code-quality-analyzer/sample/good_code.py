"""Clean example module that satisfies all Q001–Q006 quality checks."""

from dataclasses import dataclass
from math import sqrt as square_root


@dataclass(frozen=True)
class Point:
    """Represents a 2D point on a plane."""

    x: float
    y: float

    def distance_from_origin(self) -> float:
        """Compute Euclidean distance from the origin."""
        return square_root(self.x**2 + self.y**2)

    def scale(self, factor: float) -> "Point":
        """Return a scaled copy of this point."""
        return Point(self.x * factor, self.y * factor)


class Circle:
    """Represents a circle using a center point and radius."""

    def __init__(self, center: Point, radius: float) -> None:
        """Initialize a circle with center and radius."""
        self.center = center
        self.radius = radius

    def scale(self, factor: float) -> "Circle":
        """Return a circle with a scaled radius (different class scope from Point.scale)."""
        return Circle(self.center, self.radius * factor)


def format_summary(label: str, value: float, precision: int = 2) -> str:
    """Format a labeled numeric value cleanly."""
    return f"{label}: {value:.{precision}f}"
