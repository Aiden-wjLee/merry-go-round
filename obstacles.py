"""Static obstacles and avoidance circles."""

import random

import numpy as np
from PyQt5.QtCore import QPointF, QRectF
from PyQt5.QtGui import QColor

from utils import euclidean_distance


class CircObstacle:
    def __init__(self, x, y, radius):
        self.center = QPointF(x, y)
        self.center_xy = np.asarray([x, y], dtype=float)
        self.radius = radius
        self.type = "circ"

    def is_point_inside_or_on(self, point):
        return euclidean_distance(point, self.center) <= self.radius


class RectObstacle:
    def __init__(self, x, y, w, h):
        self.rect = QRectF(x, y, w, h)
        self.type = "rect"
        self.center = QPointF(x + w / 2, y + h / 2)
        self.center_xy = np.asarray([x + w / 2, y + h / 2], dtype=float)
        self.width = w
        self.height = h
        self.bounds = np.asarray([x, x + w, y, y + h], dtype=float)
        self.half_diagonal = 0.5 * np.hypot(w, h)
        self.diagonal = np.hypot(w, h)
        self.corners = np.asarray(
            [
                [x, y],
                [x + w, y],
                [x + w, y + h],
                [x, y + h],
            ],
            dtype=float,
        )

    def is_point_inside_or_on(self, point):
        return self.rect.contains(point)


class AvoidanceCircle:
    """Virtual circular region robots orbit to resolve a collision cooperatively."""

    def __init__(self, center, radius):
        self.center = center
        self.radius = radius
        self.agents = set()
        self.color = QColor(
            random.randint(0, 255), random.randint(0, 255), random.randint(0, 255), 100
        )

    def is_point_inside_or_on(self, point):
        return euclidean_distance(point, self.center) <= self.radius
