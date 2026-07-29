"""Mobile robot (agent) driven by the simulator."""

import math
import random

import numpy as np
from PyQt5.QtCore import QPointF
from PyQt5.QtGui import QColor

from params import BASE_EXIT_ANGLE_MARGIN, DELTA_COMM, K_P, SAFE_RATIO
from utils import (
    angle_difference_rad,
    euclidean_distance,
    get_nominal_control,
)


class Agent:
    """Unicycle robot moving toward a goal while avoiding others."""

    def __init__(self, radius, scale, start, target, tau, isobs, name=""):
        self.name = name
        self.scale = scale
        self.radius = radius
        self.position = QPointF(start)
        self.start = QPointF(start)
        self.target = QPointF(target)
        self.original_target = QPointF(target)
        self.temp_target = QPointF(target)
        self.circle_target = None
        self.color = QColor(
            random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)
        )
        self.isobs = isobs

        self.tau = tau
        self.avoidance_circle = None
        self.velocity = QPointF(0, 0)
        self.at_target = False
        self.parent = None  # Simulator
        self.arrival_threshold = self.radius / 2
        self.max_speed = 0.8
        self.heading = 0.0
        self.max_angular_velocity = math.pi / 2
        self.lambda_val = 0.01

        self.is_escaping = False
        self.escape_start_time = None
        self.escape_duration = 0.1
        self.stuck_start_time = 0.0
        self.escape_duration_stuck = 1000.0

        self.closest_obstacle_dist = None
        self.closest_obstacle_points = []
        self.collision_obstacles = []
        self.goal_rotated = False

    def int_to_uni(self, dxi, x):
        """Single-integrator velocity -> unicycle (v, omega)."""
        theta = x[2, 0]
        T = np.array([[1, 0], [0, 1 / self.lambda_val]])
        R = np.array(
            [[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]]
        )
        return T @ (R @ dxi)

    def uni_to_int(self, dxu, x):
        """Unicycle (v, omega) -> single-integrator velocity."""
        theta = x[2, 0]
        T_inv = np.array([[1, 0], [0, self.lambda_val]])
        R_inv = np.array(
            [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
        )
        return R_inv @ (T_inv @ dxu)

    def _clamp_unicycle(self, v, omega):
        """Clamp linear and angular velocity to their limits."""
        v = max(min(v, self.max_speed), -self.max_speed)
        omega = max(
            min(omega, self.max_angular_velocity), -self.max_angular_velocity
        )
        return v, omega

    def get_current_angle(self):
        """Current angle (rad) about the avoidance circle centre."""
        if not self.avoidance_circle:
            return 0.0
        center = self.avoidance_circle.center
        return math.atan2(
            self.position.y() - center.y(), self.position.x() - center.x()
        )

    def start_escape(self):
        """Begin leaving the avoidance circle."""
        self.is_escaping = True
        self.escape_start_time = self.parent.sim_time
        if self.avoidance_circle and (self in self.avoidance_circle.agents):
            self.avoidance_circle.agents.remove(self)
        self.avoidance_circle = None
        self.temp_target = self.original_target
        self.stuck_start_time = None

    def update_escape_status(self):
        """Clear the escaping flag once its duration has elapsed."""
        if self.is_escaping:
            now = self.parent.sim_time
            duration = (
                self.escape_duration_stuck
                if self.stuck_start_time is not None
                else self.escape_duration
            )
            if (now - self.escape_start_time) >= duration:
                self.is_escaping = False
                self.escape_start_time = None
                self.stuck_start_time = now

    def decide_velocity(self):
        """Pick the (v, omega) command for the current state."""
        if not self.is_escaping and self.avoidance_circle:
            desired_velocity = self.moveAlongCircle()
        else:
            desired_velocity = self.moveAlongPath()

        safe_vel = self.parent.getCBFSafeVelocity(self, desired_velocity)
        self.velocity = QPointF(safe_vel[0], safe_vel[1])

        x = np.array([[self.position.x()], [self.position.y()], [self.heading]])
        dxi = np.array([[safe_vel[0]], [safe_vel[1]]])
        dxu = self.int_to_uni(dxi, x)
        v, omega = self._clamp_unicycle(dxu[0, 0], dxu[1, 0])
        return v, omega

    def moveAlongPath(self):
        """Default goal-following motion."""
        return self.moveTowardsGoal()

    def moveAlongCircle(self):
        """Orbit along the assigned avoidance circle."""
        if not self.avoidance_circle:
            return self.moveAlongPath()

        self.check_escape_condition()
        if not self.avoidance_circle or self.is_escaping:
            return self.moveAlongPath()

        center = self.avoidance_circle.center
        gain_per_agent = K_P / len(self.avoidance_circle.agents)
        current_r = euclidean_distance(self.position, center)
        current_angle = math.atan2(
            self.position.y() - center.y(), self.position.x() - center.x()
        )

        arc_angle = min(self.max_speed / current_r, math.radians(5))
        target_angle = current_angle - arc_angle
        new_x = center.x() + current_r * math.cos(target_angle)
        new_y = center.y() + current_r * math.sin(target_angle)

        vec_new_to_center = (new_x - center.x(), new_y - center.y())
        if np.linalg.norm(vec_new_to_center) > self.avoidance_circle.radius:
            new_x = center.x() + vec_new_to_center[0] * (1 - gain_per_agent)
            new_y = center.y() + vec_new_to_center[1] * (1 - gain_per_agent)

        self.temp_target = QPointF(new_x, new_y)
        self.circle_target = QPointF(new_x, new_y)

        tv = QPointF(new_x - self.position.x(), new_y - self.position.y())
        dist_v = euclidean_distance(tv, QPointF(0, 0))
        if dist_v > 1e-5:
            tv = QPointF(tv.x() / dist_v, tv.y() / dist_v)
        tv = QPointF(tv.x() * self.max_speed, tv.y() * self.max_speed)

        if current_r >= self.avoidance_circle.radius:
            center_force = QPointF(
                center.x() - self.position.x(), center.y() - self.position.y()
            )
        else:
            center_force = QPointF(
                self.position.x() - center.x(), self.position.y() - center.y()
            )
        dist_c = euclidean_distance(center_force, QPointF(0, 0))
        if dist_c > 1e-5:
            center_force = QPointF(center_force.x() / dist_c, center_force.y() / dist_c)
        radius_diff = current_r - self.avoidance_circle.radius
        center_force = QPointF(
            center_force.x() * radius_diff * gain_per_agent * self.max_speed,
            center_force.y() * radius_diff * gain_per_agent * self.max_speed,
        )
        tv = QPointF(tv.x() + center_force.x(), tv.y() + center_force.y())

        dist_tv = euclidean_distance(tv, QPointF(0, 0))
        if dist_tv > 1e-5:
            tv = QPointF(
                tv.x() / dist_tv * self.max_speed,
                tv.y() / dist_tv * self.max_speed,
            )

        x = np.array([[self.position.x()], [self.position.y()], [self.heading]])
        dxi = np.array([[tv.x()], [tv.y()]])
        dxu = self.int_to_uni(dxi, x)
        v, omega = self._clamp_unicycle(dxu[0, 0], dxu[1, 0])
        dxi = self.uni_to_int(np.array([[v], [omega]]), x)
        return QPointF(dxi[0, 0], dxi[1, 0])

    def check_escape_condition(self):
        """Decide whether it is time to leave the avoidance circle."""
        if not self.avoidance_circle or self.is_escaping:
            return

        if len(self.avoidance_circle.agents) == 1:
            if self in self.avoidance_circle.agents:
                self.avoidance_circle.agents.remove(self)
                self.avoidance_circle = None
                self.temp_target = self.original_target
            return

        if any(
            euclidean_distance(agent.position, self.position)
            < 2 * self.radius * (SAFE_RATIO + 0.1)
            for agent in self.avoidance_circle.agents
            if agent != self
        ):
            return

        if euclidean_distance(self.position, self.target) < 2 * self.radius:
            return
        if self.at_target:
            return

        dist_to_target = euclidean_distance(self.avoidance_circle.center, self.target)
        radius = self.avoidance_circle.radius
        exit_angle_margin = BASE_EXIT_ANGLE_MARGIN
        if dist_to_target >= radius:
            exit_angle_margin += math.acos(radius / dist_to_target)

        aligned_with_exit = (
            angle_difference_rad(self.get_current_angle(), self.exit_angle)
            < exit_angle_margin
        )

        neighbors_clear = all(
            euclidean_distance(self.position, other.position) >= DELTA_COMM
            for other in self.avoidance_circle.agents
            if other != self
        )

        if neighbors_clear or (aligned_with_exit and self.exit_path_clear()):
            self.start_escape()

    def exit_path_clear(self):
        """True if no neighbour has the right of way out of the circle.

        A neighbour at a similar angle but further from the centre leaves first.
        """
        center = self.avoidance_circle.center
        dist_to_center = euclidean_distance(center, self.position)
        delta_e = self.radius / 2
        delta_theta = math.radians(30 if self.isobs else 15)

        for other in self.avoidance_circle.agents:
            if other == self:
                continue
            
            if euclidean_distance(other.position, self.position) > DELTA_COMM:
                continue
            if (
                angle_difference_rad(
                    other.get_current_angle(), self.get_current_angle()
                )
                < delta_theta
            ):
                other_dist = euclidean_distance(other.position, center)
                if other_dist + delta_e > dist_to_center:
                    return False
        return True

    @property
    def exit_angle(self):
        """Angle (rad) at which to leave the circle toward the goal.

        Computed on read, not cached: the centre shifts as members join/leave.
        """
        if not self.avoidance_circle:
            return None
        c = self.avoidance_circle.center
        return math.atan2(self.target.y() - c.y(), self.target.x() - c.x())

    def moveTowardsGoal(self):
        """Move toward the goal using the CLF-based unicycle command."""
        x = np.array([self.position.x(), self.position.y()])
        x_target = np.array([self.temp_target.x(), self.temp_target.y()])

        distance_to_target = euclidean_distance(self.position, self.target)
        if distance_to_target < self.arrival_threshold:
            self.at_target = True
            x_current = x_target 
        else:
            x_current = x

        v_nom = get_nominal_control(
            x_current,
            self.heading,
            x_target,
            1.0,
            1.0,
            self.max_speed,
            self.max_angular_velocity,
            self.arrival_threshold,
        )

        dxu = np.array([[v_nom[0]], [v_nom[1]]])
        x_full = np.array([[x[0]], [x[1]], [self.heading]])
        dxi = self.uni_to_int(dxu, x_full)
        return QPointF(dxi[0, 0], dxi[1, 0])

    def checkAndSetAvoidanceCircleDirectly(self, circle):
        """Join a circle, leaving the previous one if there was one."""
        if self.avoidance_circle is not None and self.avoidance_circle is not circle:
            self.avoidance_circle.agents.discard(self)
        self.avoidance_circle = circle
        circle.agents.add(self)
