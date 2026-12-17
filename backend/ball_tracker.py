import math


class BallTracker:

    def __init__(self, max_points=30):
        self.ball_path = []
        self.max_points = max_points

    def update(self, ball_x, ball_y):
        if ball_x is None or ball_y is None:
            return 0.0

        speed = 0.0
        if len(self.ball_path) > 0:
            prev_x, prev_y = self.ball_path[-1]
            speed = math.sqrt((ball_x - prev_x) ** 2 + (ball_y - prev_y) ** 2)

        self.ball_path.append((ball_x, ball_y))
        if len(self.ball_path) > self.max_points:
            self.ball_path.pop(0)

        return speed