"""Safe velocity from a Control Barrier Function QP."""

import numpy as np
import cvxopt
from cvxopt import solvers
from PyQt5.QtCore import QPointF

from collision import (
    check_line_collision_with_obstacles,
    get_closest_points_on_obstacles,
    get_obstacle_communication_limits,
)
from params import DELTA_COMM, SAFE_RATIO
from utils import get_weighted_closest_obstacle_point

cvxopt.solvers.options["show_progress"] = False
_QP_P = cvxopt.matrix(np.diag([2.0, 2.0, 1.0]), tc="d")


def _solve_qp(agent, q_np, G_np, h_np):
    """Solve the released three-variable QP with reusable constant data."""
    G = cvxopt.matrix(G_np)
    h = cvxopt.matrix(h_np)
    q = cvxopt.matrix(q_np, tc="d")
    try:
        solution = solvers.qp(_QP_P, q, G, h)
        return np.asarray(
            [solution["x"][0], solution["x"][1]],
            dtype=float,
        )
    except Exception:
        return np.asarray([0.0, 0.0])


def compute_cbf_safe_velocity(sim, agent, desired_vel):
    """Safe velocity honouring every static obstacle and neighbouring robot.

    min_{u, delta}  1/2 ||u||^2 + 1/2 ||u - u_des||^2 + 1/2 p delta^2  s.t.
    1) 2(x - x_goal)^T u + gamma ||x - x_goal||^2 <= delta          goal (CLF)
    2) (x - x_c)^T u + kappa(1/2||x - x_c||^2 - 1/2 r^2) >= 0       obstacle
    3) (x - x_o)^T u + kappa(1/2||x - x_o||^2 - 1/2 D_s^2) >= 0     inter-robot
    4) -v_max <= v <= v_max, -w_max <= w <= w_max                   actuation
    5) delta >= 0                                                   slack
    """
    gamma = 1.0  # goal convergence coefficient
    kappa = 5.0  # avoidance coefficient
    v_max = agent.max_speed

    safe_distance = SAFE_RATIO * 2 * agent.radius  # robot-to-robot
    safe_distance_obs = SAFE_RATIO * agent.radius  # robot-to-obstacle

    x = np.array([agent.position.x(), agent.position.y()])
    x_goal = np.array([agent.temp_target.x(), agent.temp_target.y()])

    obstacle_constraints = []

    if len(sim.static_obstacles) > 0:
        closest_obstacle_dist = float("inf")
        closest_obstacle_point = None
        will_collide = False
        will_collide_with_line = False
        obstacle_points = get_closest_points_on_obstacles(
            agent.position, sim.static_obstacles
        )
        obstacle_deltas = obstacle_points - x
        obstacle_distances = np.linalg.norm(obstacle_deltas, axis=1)
        communication_limits = get_obstacle_communication_limits(
            sim.static_obstacles
        )
        active_obstacles = np.flatnonzero(
            obstacle_distances <= DELTA_COMM + communication_limits
        )
        closest_obstacle_points = [
            obstacle_points[index] for index in active_obstacles
        ]
        if active_obstacles.size:
            closest_index = active_obstacles[
                np.argmin(obstacle_distances[active_obstacles])
            ]
            closest_obstacle_dist = obstacle_distances[closest_index]
            closest_obstacle_point = obstacle_points[closest_index]
            d_c = -obstacle_deltas[active_obstacles]
            dist_c2 = np.einsum("ij,ij->i", d_c, d_c)
            c2 = kappa * 0.5 * (
                dist_c2 - safe_distance_obs * safe_distance_obs
            )
            obstacle_rows = np.column_stack(
                (-d_c, np.zeros(len(active_obstacles)))
            )
            obstacle_constraints = list(zip(obstacle_rows, c2))

        agent.closest_obstacle_dist = closest_obstacle_dist
        agent.closest_obstacle_points = closest_obstacle_points

        if closest_obstacle_point is not None:
            if agent.avoidance_circle is None:
                end_point = agent.original_target
            elif agent.circle_target is not None:
                end_point = agent.circle_target
            else:
                end_point = (
                    agent.temp_target
                    if agent.temp_target is not None
                    else agent.original_target
                )

            def check_line(target_point, horizon):
                return check_line_collision_with_obstacles(
                    start_point=agent.position,
                    end_point=target_point,
                    max_speed=agent.max_speed,
                    obstacles=sim.static_obstacles,
                    time_horizon=horizon,
                    agent_radius=agent.radius,
                )

            will_collide, _, collision_obstacles = check_line(end_point, sim.tau)
            if (
                not will_collide
                and agent.avoidance_circle is None
                and sim.static_obstacles[0].type == "rect"
            ):
                will_collide, _, collision_obstacles = check_line(
                    agent.temp_target, sim.tau
                )
            if agent.avoidance_circle is not None and not will_collide:
                will_collide, _, collision_obstacles = check_line(
                    agent.original_target, sim.tau
                )

            will_collide_with_line, _, collision_obstacles = check_line(
                end_point, sim.tau * 4
            )
            if (
                not will_collide_with_line
                and agent.avoidance_circle is None
                and sim.static_obstacles[0].type == "rect"
            ):
                will_collide_with_line, _, collision_obstacles = check_line(
                    agent.temp_target, sim.tau * 4
                )
            if not will_collide_with_line and agent.avoidance_circle is not None:
                will_collide_with_line, _, collision_obstacles = check_line(
                    agent.original_target, sim.tau * 4
                )

            agent.collision_obstacles = collision_obstacles

        if not agent.goal_rotated and will_collide:
            agent.goal_rotated = True
        elif agent.goal_rotated and not will_collide_with_line:
            agent.temp_target = agent.original_target
            agent.goal_rotated = False

        rotated_by_neighbor = False
        if agent.avoidance_circle is not None and not agent.goal_rotated:
            for other_agent in agent.avoidance_circle.agents:
                if other_agent == agent:
                    continue
                dist_to_other = np.linalg.norm(
                    x - [other_agent.position.x(), other_agent.position.y()]
                )
                if dist_to_other < 2 * agent.radius * (SAFE_RATIO + 0.05):
                    if (
                        other_agent.goal_rotated
                        and other_agent.closest_obstacle_points
                    ):
                        rotated_by_neighbor = True
                        agent.goal_rotated = True
                        agent.closest_obstacle_points = (
                            other_agent.closest_obstacle_points
                        )
                        agent.collision_obstacles = other_agent.collision_obstacles

        if agent.goal_rotated or rotated_by_neighbor:
            near_indices = np.flatnonzero(
                obstacle_distances < DELTA_COMM
            )
            near_obstacle_points = [
                obstacle_points[index] for index in near_indices
            ]
            near_obstacles = [
                sim.static_obstacles[index] for index in near_indices
            ]

            if near_obstacle_points:
                if len(near_obstacle_points) > 1:
                    closest_obstacle_point = get_weighted_closest_obstacle_point(
                        near_obstacle_points,
                        agent.position,
                        agent.heading,
                        agent.temp_target,
                    )
                obstacle_vector = -(
                    x - (closest_obstacle_point[0], closest_obstacle_point[1])
                )

                dist = np.linalg.norm(obstacle_vector)
                distance_factor = min(
                    1.0, max(0.0, dist**2 / (6.0 * agent.radius) ** 2)
                )
                max_rotation = np.pi / 2
                if near_obstacles[-1].type == "rect":
                    max_rotation += np.pi / 10
                avoidance_angle = -max_rotation * (1 - distance_factor)

                rotation_matrix = np.array(
                    [
                        [np.cos(avoidance_angle), -np.sin(avoidance_angle)],
                        [np.sin(avoidance_angle), np.cos(avoidance_angle)],
                    ]
                )
                rotation = rotation_matrix @ obstacle_vector
                rotation = rotation / np.linalg.norm(rotation) * agent.max_speed

                agent.temp_target = QPointF(x[0] + rotation[0], x[1] + rotation[1])
                x_goal = np.array([x[0] + rotation[0] * 10, x[1] + rotation[1] * 10])

                direction_vector = x_goal - x
                norm = np.linalg.norm(direction_vector)
                if norm > 1e-10:
                    new_vel = direction_vector * (agent.max_speed * 0.5 / norm)
                else:
                    new_vel = np.array([0.0, 0.0])
                desired_vel = QPointF(new_vel[0], new_vel[1])

    # --- QP setup ---
    d_g = x - x_goal
    dist_g2 = d_g.dot(d_g)

    u_des = np.array([desired_vel.x(), desired_vel.y()])
    q_np = np.array([-2 * u_des[0], -2 * u_des[1], 0.0])

    G_list = []
    h_list = []

    # (1) 2 d_g^T u + gamma*dist_g^2 <= delta
    G_list.append([2 * d_g[0], 2 * d_g[1], -1.0])
    h_list.append(-gamma * dist_g2)

    # (2) Static obstacles
    for constraint, h_val in obstacle_constraints:
        G_list.append(constraint)
        h_list.append(h_val)

    # (3) Safe distance to other robots
    for other_agent in sim.agents:
        if other_agent is agent:
            continue
        d_x = x[0] - other_agent.position.x()
        d_y = x[1] - other_agent.position.y()
        dist_o2 = d_x * d_x + d_y * d_y
        if np.sqrt(dist_o2) < DELTA_COMM:
            c_o = kappa * 0.5 * (dist_o2 - safe_distance**2)
            G_list.append([-d_x, -d_y, 0.0])
            h_list.append(c_o)

    # (4) Unicycle actuation limits, expressed via the int->uni transform
    theta = agent.heading
    R = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    T_inv = np.array([[1, 0], [0, 1 / agent.lambda_val]])
    A = T_inv @ R

    v_constraint = A[0]
    G_list.append([v_constraint[0], v_constraint[1], 0.0])
    h_list.append(v_max)
    G_list.append([-v_constraint[0], -v_constraint[1], 0.0])
    h_list.append(v_max)

    w_constraint = A[1]
    G_list.append([w_constraint[0], w_constraint[1], 0.0])
    h_list.append(agent.max_angular_velocity)
    G_list.append([-w_constraint[0], -w_constraint[1], 0.0])
    h_list.append(agent.max_angular_velocity)

    # (5) delta >= 0
    G_list.append([0.0, 0.0, -1.0])
    h_list.append(0.0)

    return _solve_qp(
        agent,
        q_np,
        np.asarray(G_list, dtype=float),
        np.asarray(h_list, dtype=float),
    )
