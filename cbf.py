"""Safe velocity from a Control Barrier Function QP."""

import numpy as np
import cvxopt
from cvxopt import solvers
from PyQt5.QtCore import QPointF

from collision import (
    check_line_collision_with_obstacles,
    get_closest_point_on_obstacle,
)
from params import DELTA_COMM, SAFE_RATIO
from utils import get_weighted_closest_obstacle_point

cvxopt.solvers.options["show_progress"] = False


def compute_cbf_safe_velocity(sim, agent, desired_vel):
    """Safe velocity honouring every static obstacle and neighbouring robot.

    min_{u, delta}  1/2 ||u||^2 + 1/2 ||u - u_des||^2 + 1/2 p delta^2  s.t.
    1) 2(x - x_goal)^T u + gamma ||x - x_goal||^2 <= delta          goal (CLF)
    2) (x - x_c)^T u + kappa(1/2||x - x_c||^2 - 1/2 r^2) >= 0       obstacle
    3) (x - x_o)^T u + kappa(1/2||x - x_o||^2 - 1/2 D_s^2) >= 0     inter-robot
    4) -v_max <= v <= v_max, -w_max <= w <= w_max                   actuation
    5) delta >= 0                                                   slack
    """
    p = 1.0  # slack weight
    gamma = 1.0  # goal convergence coefficient
    kappa = 5.0  # avoidance coefficient
    v_max = agent.max_speed

    safe_distance = SAFE_RATIO * 2 * agent.radius  # robot-to-robot
    safe_distance_obs = SAFE_RATIO * agent.radius  # robot-to-obstacle

    x = np.array([agent.position.x(), agent.position.y()])
    x_goal = np.array([agent.temp_target.x(), agent.temp_target.y()])

    obstacle_constraints = []

    if len(sim.static_obstacles) > 0:
        closest_obstacle_points = []
        closest_obstacle_dist = float("inf")
        closest_obstacle_point = None
        will_collide = False
        will_collide_with_line = False

        for obs in sim.static_obstacles:
            pt_c = get_closest_point_on_obstacle(agent.position, obs)
            x_c = np.array([pt_c.x(), pt_c.y()])

            if obs.type == "circ":
                if np.linalg.norm(x - x_c) > DELTA_COMM + obs.radius:
                    continue
            elif obs.type == "rect":
                if np.linalg.norm(x - x_c) > DELTA_COMM + np.sqrt(
                    obs.rect.width() ** 2 + obs.rect.height() ** 2
                ):
                    continue

            closest_obstacle_points.append(x_c)
            distance_to_obstacle = np.linalg.norm(x_c - x)
            if distance_to_obstacle < closest_obstacle_dist:
                closest_obstacle_dist = distance_to_obstacle
                closest_obstacle_point = x_c

            d_c = x - x_c
            dist_c2 = d_c.dot(d_c)
            c2 = kappa * 0.5 * (dist_c2 - safe_distance_obs * safe_distance_obs)
            obstacle_constraints.append(([-d_c[0], -d_c[1], 0.0], c2))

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
            near_obstacle_points = []
            near_obstacles = []
            for obs in sim.static_obstacles:
                pt_c = get_closest_point_on_obstacle(agent.position, obs)
                if np.linalg.norm(x - np.array([pt_c.x(), pt_c.y()])) < DELTA_COMM:
                    near_obstacle_points.append(np.array([pt_c.x(), pt_c.y()]))
                    near_obstacles.append(obs)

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
    P_np = np.diag([2.0, 2.0, p])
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
        if other_agent == agent:
            continue
        other_pos = np.array([other_agent.position.x(), other_agent.position.y()])
        d_o = x - other_pos
        dist_o2 = d_o.dot(d_o)
        dist_o = np.sqrt(dist_o2)

        if dist_o < DELTA_COMM:
            c_o = kappa * 0.5 * (dist_o2 - safe_distance**2)
            G_list.append([-d_o[0], -d_o[1], 0.0])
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

    G = cvxopt.matrix(np.array(G_list, dtype=float))
    h = cvxopt.matrix(np.array(h_list, dtype=float))
    P = cvxopt.matrix(P_np, tc="d")
    q = cvxopt.matrix(q_np, tc="d")

    try:
        sol = solvers.qp(P, q, G, h)
        safe_v = np.array([sol["x"][0], sol["x"][1]], dtype=float)
    except Exception:
        safe_v = np.array([0.0, 0.0])

    return safe_v
