"""Geometry helpers and collision prediction against static obstacles."""

import math

import numpy as np
from PyQt5.QtCore import QPointF

from params import SAFE_RATIO


_OBSTACLE_GEOMETRY = {}


def _geometry_cache(obstacles):
    """Return immutable NumPy geometry for one static-obstacle list."""
    key = id(obstacles)
    cached = _OBSTACLE_GEOMETRY.get(key)
    if cached is not None and cached["obstacles"] is obstacles:
        return cached

    types = tuple(obstacle.type for obstacle in obstacles)
    cached = {
        "obstacles": obstacles,
        "types": types,
    }
    if obstacles and all(kind == "circ" for kind in types):
        cached.update(
            {
                "kind": "circ",
                "centers": np.asarray(
                    [obstacle.center_xy for obstacle in obstacles],
                    dtype=float,
                ),
                "radii": np.asarray(
                    [obstacle.radius for obstacle in obstacles],
                    dtype=float,
                ),
            }
        )
    elif obstacles and all(kind == "rect" for kind in types):
        cached.update(
            {
                "kind": "rect",
                "centers": np.asarray(
                    [obstacle.center_xy for obstacle in obstacles],
                    dtype=float,
                ),
                "half_diagonals": np.asarray(
                    [obstacle.half_diagonal for obstacle in obstacles],
                    dtype=float,
                ),
                "diagonals": np.asarray(
                    [obstacle.diagonal for obstacle in obstacles],
                    dtype=float,
                ),
                "bounds": np.asarray(
                    [obstacle.bounds for obstacle in obstacles],
                    dtype=float,
                ),
                "corners": np.asarray(
                    [obstacle.corners for obstacle in obstacles],
                    dtype=float,
                ),
            }
        )
    else:
        cached["kind"] = "mixed"
    _OBSTACLE_GEOMETRY[key] = cached
    return cached


def get_closest_points_on_obstacles(point, obstacles):
    """Vectorized closest boundary points in the original obstacle order."""
    if not obstacles:
        return np.empty((0, 2), dtype=float)

    cache = _geometry_cache(obstacles)
    position = np.asarray([point.x(), point.y()], dtype=float)
    if cache["kind"] == "circ":
        points = np.empty_like(cache["centers"])
        for index, (center, radius) in enumerate(
            zip(cache["centers"], cache["radii"])
        ):
            dx = position[0] - center[0]
            dy = position[1] - center[1]
            distance = math.sqrt(dx * dx + dy * dy)
            if distance < 1e-10:
                points[index] = (center[0] + radius, center[1])
            else:
                ratio = radius / distance
                points[index] = (
                    center[0] + dx * ratio,
                    center[1] + dy * ratio,
                )
        return points
    if cache["kind"] == "rect":
        bounds = cache["bounds"]
        return np.column_stack(
            (
                np.clip(position[0], bounds[:, 0], bounds[:, 1]),
                np.clip(position[1], bounds[:, 2], bounds[:, 3]),
            )
        )
    return np.asarray(
        [
            [
                closest.x(),
                closest.y(),
            ]
            for obstacle in obstacles
            for closest in [get_closest_point_on_obstacle(point, obstacle)]
        ],
        dtype=float,
    )


def get_obstacle_communication_limits(obstacles):
    """Broad-phase distances used by the released CBF implementation."""
    if not obstacles:
        return np.empty(0, dtype=float)
    cache = _geometry_cache(obstacles)
    if cache["kind"] == "circ":
        return cache["radii"]
    if cache["kind"] == "rect":
        return cache["diagonals"]
    return np.asarray(
        [
            (
                obstacle.radius
                if obstacle.type == "circ"
                else np.hypot(obstacle.rect.width(), obstacle.rect.height())
            )
            for obstacle in obstacles
        ],
        dtype=float,
    )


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
    cache = _geometry_cache(obstacles)

    if cache["kind"] == "circ":
        centers = cache["centers"]
        radii = cache["radii"]
        a = np.dot(velocity, velocity)
        for index, (center, radius) in enumerate(zip(centers, radii)):
            dist_to_obstacle = np.linalg.norm(start - center) - radius
            if dist_to_obstacle > max_distance + 1:
                continue

            r = start - center
            b = 2 * np.dot(r, velocity)
            c = np.dot(r, r) - (
                radius + agent_radius * SAFE_RATIO
            ) ** 2
            discriminant = b**2 - 4 * a * c
            if discriminant < 0:
                continue

            root = np.sqrt(discriminant)
            t1 = (-b - root) / (2 * a)
            t2 = (-b + root) / (2 * a)
            collision_time = None
            if -0.01 <= t1 <= time_horizon:
                collision_time = max(t1, 0)
            elif -0.01 <= t2 <= time_horizon:
                collision_time = max(t2, 0)
            if collision_time is None:
                continue

            collision_obstacles.append(obstacles[index])
            if collision_time < min_collision_time:
                min_collision_time = collision_time
                collision_point = start + velocity * collision_time
                nearest_collision_point = center + (
                    collision_point - center
                ) * (
                    radius / np.linalg.norm(collision_point - center)
                )

    elif cache["kind"] == "rect":
        center_distances = np.linalg.norm(
            start - cache["centers"], axis=1
        )
        candidate_indices = np.flatnonzero(
            center_distances
            <= cache["half_diagonals"] + max_distance + 0.5
        )
        start_qpoint = QPointF(start[0], start[1])
        movement_qpoint = QPointF(movement_end[0], movement_end[1])
        movement_time = np.linalg.norm(movement_end - start) / max_speed
        for index in candidate_indices:
            obs = obstacles[index]
            rect = obs.rect
            bounds = cache["bounds"][index]
            closest_point_np = np.asarray(
                [
                    np.clip(start[0], bounds[0], bounds[1]),
                    np.clip(start[1], bounds[2], bounds[3]),
                ]
            )
            current_dist = np.linalg.norm(start - closest_point_np)
            if current_dist < agent_radius * SAFE_RATIO:
                collision_obstacles.append(obs)
                return True, start_qpoint, collision_obstacles

            rect_points = cache["corners"][index]
            rect_edges = (
                (rect_points[0], rect_points[1]),
                (rect_points[1], rect_points[2]),
                (rect_points[2], rect_points[3]),
                (rect_points[3], rect_points[0]),
            )
            start_corner_distances = np.asarray(
                [
                    np.linalg.norm(start - corner)
                    for corner in rect_points
                ]
            )
            movement_corner_distances = np.asarray(
                [
                    np.linalg.norm(movement_end - corner)
                    for corner in rect_points
                ]
            )
            corner_line_metrics = [
                _point_line_distance(corner, start, movement_end)
                for corner in rect_points
            ]
            edge_corner_indices = ((0, 1), (1, 2), (2, 3), (3, 0))
            for (edge_start, edge_end), (first, second) in zip(
                rect_edges, edge_corner_indices
            ):
                intersection, t = _line_segment_intersection(
                    start, movement_end, edge_start, edge_end
                )
                if intersection is not None:
                    collision_time = t * movement_time
                    if collision_time <= time_horizon:
                        collision_obstacles.append(obs)
                        if collision_time < min_collision_time:
                            min_collision_time = collision_time
                            nearest_collision_point = intersection

                if intersection is None:
                    point_metrics = (
                        (start_corner_distances[first], 0.0, edge_start),
                        (start_corner_distances[second], 0.0, edge_end),
                        (
                            movement_corner_distances[first],
                            movement_time,
                            edge_start,
                        ),
                        (
                            movement_corner_distances[second],
                            movement_time,
                            edge_end,
                        ),
                    )
                    for dist, collision_time, corner in point_metrics:
                        if dist < agent_radius * SAFE_RATIO:
                            collision_obstacles.append(obs)
                            if collision_time < min_collision_time:
                                min_collision_time = collision_time
                                nearest_collision_point = corner

                    for corner_index in (first, second):
                        corner = rect_points[corner_index]
                        dist, closest, _ = corner_line_metrics[corner_index]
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

            if rect.contains(start_qpoint) or rect.contains(movement_qpoint):
                collision_obstacles.append(obs)
                if len(collision_obstacles) == 1:
                    nearest_collision_point = closest_point_np
    else:
        for obs in obstacles:
            result = check_line_collision_with_obstacles(
                start_point,
                end_point,
                max_speed,
                [obs],
                time_horizon,
                agent_radius,
            )
            if result[0]:
                return result

    if collision_obstacles and nearest_collision_point is not None:
        return (
            True,
            QPointF(nearest_collision_point[0], nearest_collision_point[1]),
            collision_obstacles,
        )

    return False, None, collision_obstacles
