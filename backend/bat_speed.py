import math


def calculate_bat_speed(prev_x, prev_y, x, y):
    """Calculates the Euclidean pixel speed between previous and current bat coordinates."""
    if prev_x is None or prev_y is None or x is None or y is None:
        return 0.0
    return math.sqrt((x - prev_x) ** 2 + (y - prev_y) ** 2)