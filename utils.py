"""Shared math and control helpers."""

import math

import numpy as np


def angle_difference_rad(angle1, angle2):
    """Absolute difference between two angles (rad), wrapped to [0, pi]."""
    diff = (angle2 - angle1 + math.pi) % (2 * math.pi) - math.pi
    return abs(diff)


def euclidean_distance(p1, p2):
    """Euclidean distance between two QPointF."""
    return math.hypot(p1.x() - p2.x(), p1.y() - p2.y())


def get_nominal_control(
    x,
    theta,
    x_target,
    linear_velocity_gain=1.0,
    angular_velocity_gain=1.0,
    max_v=0.5,
    max_w=math.pi * 2 / 3,
    arrival_threshold=0.1,
):
    """CLF-based goal tracking control for x = [x, y], heading theta (rad)."""
    pos_error = x_target - x
    dist = np.linalg.norm(pos_error)
    rot_error = np.arctan2(pos_error[1], pos_error[0])

    if dist < arrival_threshold * 3:
        angular_velocity_gain *= 2

    v = linear_velocity_gain * dist * np.cos(rot_error - theta)
    w = angular_velocity_gain * dist * np.sin(rot_error - theta)

    if abs(v) > max_v:
        v = np.sign(v) * max_v
    if abs(w) > max_w:
        w = np.sign(w) * max_w
    return np.array([v, w])


def get_weighted_closest_obstacle_point(
    closest_obstacle_points, agent_pos, agent_heading, agent_temp_target
):
    """Pick the most threatening obstacle point (shortest weighted distance).

    Weighting favours points along the heading and the temporary goal direction.
    """
    if not closest_obstacle_points:
        return None

    agent_pos_np = np.array([agent_pos.x(), agent_pos.y()])
    target_pos_np = np.array([agent_temp_target.x(), agent_temp_target.y()])

    heading_vec = np.array([np.cos(agent_heading), np.sin(agent_heading)])

    to_target = target_pos_np - agent_pos_np
    target_dist = np.linalg.norm(to_target)
    if target_dist > 1e-6:
        target_vec = to_target / target_dist
    else:
        target_vec = heading_vec

    min_weighted_dist = float("inf")
    selected_point = None

    for point in closest_obstacle_points:
        to_obstacle = point - agent_pos_np
        dist = np.linalg.norm(to_obstacle)
        if dist < 1e-6:
            continue

        to_obstacle_norm = to_obstacle / dist
        heading_cos = np.dot(heading_vec, to_obstacle_norm)
        target_cos = np.dot(target_vec, to_obstacle_norm)

        heading_weight = 0.7 + 0.3 * heading_cos
        target_weight = 0.7 + 0.3 * target_cos
        combined_weight = 0.5 * (heading_weight + target_weight)

        weighted_dist = dist / combined_weight
        if weighted_dist < min_weighted_dist:
            min_weighted_dist = weighted_dist
            selected_point = point

    return selected_point
