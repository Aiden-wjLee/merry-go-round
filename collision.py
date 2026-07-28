"""Geometry helpers and collision prediction against static obstacles."""

import math

import numpy as np
from PyQt5.QtCore import QPointF

from params import SAFE_RATIO


def get_closest_point_on_rect(point, rect):
    """Closest point on a rectangle to the given point."""
    x = max(rect.left(), min(point.x(), rect.right()))
    y = max(rect.top(), min(point.y(), rect.bottom()))
    return QPointF(x, y)


def get_closest_point_on_obstacle(point, obstacle):
    """Closest point on an obstacle (rect or circle) to the given point."""
    if obstacle.type == "rect":
        return get_closest_point_on_rect(point, obstacle.rect)

    dx = point.x() - obstacle.center.x()
    dy = point.y() - obstacle.center.y()
    dist = math.sqrt(dx * dx + dy * dy)
    if dist < 1e-10:
        return QPointF(obstacle.center.x() + obstacle.radius, obstacle.center.y())

    ratio = obstacle.radius / dist
    return QPointF(
        obstacle.center.x() + dx * ratio, obstacle.center.y() + dy * ratio
    )


def _point_line_distance(point, line_start, line_end):
    """Distance from a point to a segment, plus the closest point and its t."""
    line_vec = line_end - line_start
    line_len = np.linalg.norm(line_vec)
    if line_len < 1e-10:
        return np.linalg.norm(point - line_start), line_start, 0.0

    t = np.dot(point - line_start, line_vec) / (line_len * line_len)
    if t < 0:
        closest = line_start
    elif t > 1:
        closest = line_end
    else:
        closest = line_start + t * line_vec

    return np.linalg.norm(point - closest), closest, t


def _line_segment_intersection(line1_start, line1_end, line2_start, line2_end):
    """Intersection of two segments and its t on the first, else (None, None)."""
    d1 = line1_end - line1_start
    d2 = line2_end - line2_start

    denominator = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(denominator) < 1e-10:  # parallel
        return None, None

    t = (
        (line2_start[0] - line1_start[0]) * d2[1]
        - (line2_start[1] - line1_start[1]) * d2[0]
    ) / denominator
    u = (
        (line2_start[0] - line1_start[0]) * d1[1]
        - (line2_start[1] - line1_start[1]) * d1[0]
    ) / denominator

    if 0 <= t <= 1 and 0 <= u <= 1:
        return line1_start + t * d1, t

    return None, None


def check_line_collision_with_obstacles(
    start_point, end_point, max_speed, obstacles, time_horizon, agent_radius
):
    """Check the start->end segment against obstacles within time_horizon.

    Uses segment intersection plus closest-distance tests.
    Returns (collision_exists, collision_point, collision_obstacles).
    """
    start = np.array([start_point.x(), start_point.y()])
    end = np.array([end_point.x(), end_point.y()])

    direction = end - start
    direction_length = np.linalg.norm(direction)
    if direction_length < 1e-10:
        return False, None, []

    normalized_direction = direction / direction_length
    velocity = normalized_direction * max_speed

    max_distance = max_speed * time_horizon
    movement_end = start + normalized_direction * min(direction_length, max_distance)

    min_collision_time = float("inf")
    nearest_collision_point = None
    collision_obstacles = []

    for obs in obstacles:
        if obs.type == "circ":
            center = np.array([obs.center.x(), obs.center.y()])
            dist_to_obstacle = np.linalg.norm(start - center) - obs.radius
            if dist_to_obstacle > max_distance + 1:
                continue

            r = start - center
            v = velocity
            a = np.dot(v, v)
            b = 2 * np.dot(r, v)
            c = np.dot(r, r) - (obs.radius + agent_radius * SAFE_RATIO) ** 2

            discriminant = b**2 - 4 * a * c
            if discriminant >= 0:
                t1 = (-b - np.sqrt(discriminant)) / (2 * a)
                t2 = (-b + np.sqrt(discriminant)) / (2 * a)

                collision_time = None
                if -0.01 <= t1 <= time_horizon:
                    collision_time = max(t1, 0)
                elif -0.01 <= t2 <= time_horizon:
                    collision_time = max(t2, 0)

                if collision_time is not None:
                    collision_obstacles.append(obs)
                    if collision_time < min_collision_time:
                        min_collision_time = collision_time
                        collision_point = start + velocity * collision_time
                        nearest_collision_point = center + (
                            collision_point - center
                        ) * (obs.radius / np.linalg.norm(collision_point - center))

        else:  # rect
            rect = obs.rect
            rect_center = np.array([rect.center().x(), rect.center().y()])

            rect_half_diagonal = np.sqrt(
                (rect.width() / 2) ** 2 + (rect.height() / 2) ** 2
            )
            dist_to_rect_center = np.linalg.norm(start - rect_center)
            if dist_to_rect_center > rect_half_diagonal + max_distance + 0.5:
                continue

            closest_point_on_rect = get_closest_point_on_rect(
                QPointF(start[0], start[1]), rect
            )
            closest_point_np = np.array(
                [closest_point_on_rect.x(), closest_point_on_rect.y()]
            )
            current_dist = np.linalg.norm(start - closest_point_np)
            if current_dist < agent_radius * SAFE_RATIO:
                collision_obstacles.append(obs)
                return True, QPointF(start[0], start[1]), collision_obstacles

            rect_points = [
                np.array([rect.left(), rect.top()]),
                np.array([rect.right(), rect.top()]),
                np.array([rect.right(), rect.bottom()]),
                np.array([rect.left(), rect.bottom()]),
            ]
            rect_edges = [
                (rect_points[0], rect_points[1]),  # top
                (rect_points[1], rect_points[2]),  # right
                (rect_points[2], rect_points[3]),  # bottom
                (rect_points[3], rect_points[0]),  # left
            ]

            for edge_start, edge_end in rect_edges:
                intersection, t = _line_segment_intersection(
                    start, movement_end, edge_start, edge_end
                )
                if intersection is not None:
                    collision_time = t * (
                        np.linalg.norm(movement_end - start) / max_speed
                    )
                    if collision_time <= time_horizon:
                        collision_obstacles.append(obs)
                        if collision_time < min_collision_time:
                            min_collision_time = collision_time
                            nearest_collision_point = intersection

                if intersection is None:
                    point_pairs = [
                        (start, edge_start),
                        (start, edge_end),
                        (movement_end, edge_start),
                        (movement_end, edge_end),
                    ]
                    for p1, p2 in point_pairs:
                        dist = np.linalg.norm(p1 - p2)
                        if dist < agent_radius * SAFE_RATIO:
                            collision_obstacles.append(obs)
                            collision_time = np.linalg.norm(p1 - start) / max_speed
                            if collision_time < min_collision_time:
                                min_collision_time = collision_time
                                nearest_collision_point = p2

                    for corner in (edge_start, edge_end):
                        dist, closest, _ = _point_line_distance(
                            corner, start, movement_end
                        )
                        if dist < agent_radius * SAFE_RATIO:
                            collision_obstacles.append(obs)
                            collision_time = (
                                np.linalg.norm(closest - start) / max_speed
                            )
                            if (
                                collision_time < min_collision_time
                                and collision_time <= time_horizon
                            ):
                                min_collision_time = collision_time
                                nearest_collision_point = corner

            if rect.contains(QPointF(start[0], start[1])) or rect.contains(
                QPointF(movement_end[0], movement_end[1])
            ):
                collision_obstacles.append(obs)
                if len(collision_obstacles) == 1:  
                    nearest_collision_point = closest_point_np

    if collision_obstacles and nearest_collision_point is not None:
        return (
            True,
            QPointF(nearest_collision_point[0], nearest_collision_point[1]),
            collision_obstacles,
        )

    return False, None, collision_obstacles
