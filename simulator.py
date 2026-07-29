"""Multi-robot simulator: collision checks, avoidance circles, placement map."""

import numpy as np
from PyQt5.QtCore import QPointF

from cbf import compute_cbf_safe_velocity
from obstacles import AvoidanceCircle
from params import C_R, DELTA_COMM, K, SAFE_RATIO
from utils import euclidean_distance


class Simulator:
    def __init__(
        self,
        sim_width=300,
        sim_height=300,
        tau=1.0,
        agent_radius=0.06,
        env_scale=4.0,
    ):
        self.sim_width = sim_width
        self.sim_height = sim_height
        self.env_scale = env_scale
        self.scale = self.sim_width / self.env_scale
        self.sim_time = 0.0

        self.tau = tau
        self.static_obstacles = []
        self.avoidance_circles = []
        self.agents = []
        self.agent_radius = agent_radius
        self.received_agents = set()

        self.comm_component = {}

        self.c_r = C_R
        self.max_radius = C_R
        self.radius_increment = 0.1
        self.margin_increment = K
        self.map_safety_margin = agent_radius * 3

    # --- Placement map: where an avoidance circle may be placed ---
    def initPlacementMap(self):
        """Build one placement map per circle size (i.e. agent count)."""
        self.placement_map = np.ones(
            (30, self.sim_height, self.sim_width), dtype=np.uint8
        )
        for i in range(30):
            self.updatePlacementMap(
                self.c_r, i, self.margin_increment * i, self.map_safety_margin
            )

    def updatePlacementMap(self, radius, index, increment, map_safety_margin):
        """Refresh the placement map for one radius."""
        y, x = np.ogrid[: self.sim_height, : self.sim_width]

        radius = int(radius * self.scale)
        increment = int(increment * self.scale)
        map_safety_margin = int(map_safety_margin * self.scale)

        self.placement_map[index, : radius * 3, :] = 0
        self.placement_map[index, -radius * 3 :, :] = 0
        self.placement_map[index, :, : radius * 3] = 0
        self.placement_map[index, :, -radius * 3 :] = 0

        for obstacle in self.static_obstacles:
            if obstacle.type == "rect":
                rect = obstacle.rect
                margin = radius + map_safety_margin + increment
                mask = (
                    (x >= rect.left() * self.scale - margin)
                    & (x <= rect.right() * self.scale + margin)
                    & (y >= rect.top() * self.scale - margin)
                    & (y <= rect.bottom() * self.scale + margin)
                )
                self.placement_map[index][mask] = 0
            elif obstacle.type == "circ":
                dx = x - obstacle.center.x() * self.scale
                dy = y - obstacle.center.y() * self.scale
                distances_squared = dx * dx + dy * dy

                safe_radius = (
                    obstacle.radius * self.scale
                    + radius
                    + map_safety_margin
                    + increment
                )
                mask = distances_squared <= safe_radius * safe_radius
                self.placement_map[index][mask] = 0

    def findOptimalCircleCenter(self, initial_center, num_agents):
        """Find the best centre for an avoidance circle."""
        index = min(num_agents - 1, 29)
        y, x = initial_center.y() * self.scale, initial_center.x() * self.scale

        if 0 <= int(y) < self.sim_height and 0 <= int(x) < self.sim_width:
            if self.placement_map[index, int(y), int(x)] == 1:
                return initial_center

        search_radius = int(self.c_r * 10 * self.scale)
        y_min = max(0, int(y) - search_radius)
        y_max = min(self.sim_height, int(y) + search_radius + 1)
        x_min = max(0, int(x) - search_radius)
        x_max = min(self.sim_width, int(x) + search_radius + 1)

        search_area = self.placement_map[index, y_min:y_max, x_min:x_max]
        y_indices, x_indices = np.where(search_area == 1)
        if len(y_indices) == 0:
            return initial_center 

        y_indices += y_min
        x_indices += x_min

        distances = np.sqrt((y_indices - y) ** 2 + (x_indices - x) ** 2)
        nearest_index = np.argmin(distances)
        return QPointF(
            x_indices[nearest_index] / self.scale, y_indices[nearest_index] / self.scale
        )

    # --- Simulation step ---
    def addAgent(self, agent):
        agent.parent = self
        agent._sim_index = len(self.agents)
        self.agents.append(agent)

    def update(self):
        """Run one step: collision checks and avoidance circle upkeep."""
        self.buildCommGraph()
        self.checkCollisions()
        self.updateAvoidanceCircles()

    # --- Communication graph ---
    def buildCommGraph(self):
        """Label every agent with its connected component of the comm graph.

        Robots within DELTA_COMM exchange messages and relay them hop by hop,
        so a robot knows about every robot reachable through a chain of peers.
        """
        self.comm_component = {}
        if not self.agents:
            return

        positions = np.asarray(
            [[ag.position.x(), ag.position.y()] for ag in self.agents]
        )
        diff = positions[:, None, :] - positions[None, :, :]
        linked = (diff * diff).sum(axis=-1) <= DELTA_COMM * DELTA_COMM
        self._positions = positions
        self._linked = linked

        unassigned = np.ones(len(self.agents), dtype=bool)
        for root in range(len(self.agents)):
            if not unassigned[root]:
                continue
            unassigned[root] = False
            stack = [root]
            self.comm_component[self.agents[root]] = root
            while stack:
                i = stack.pop()
                neighbors = np.flatnonzero(linked[i] & unassigned)
                unassigned[neighbors] = False
                for j in neighbors:
                    self.comm_component[self.agents[j]] = root
                    stack.append(int(j))

    def canCommunicate(self, a1, a2):
        """True if a message can travel from a1 to a2 over one or more hops."""
        if a1 is a2:
            return True
        c1 = self.comm_component.get(a1)
        c2 = self.comm_component.get(a2)
        if c1 is None or c2 is None:
            return euclidean_distance(a1.position, a2.position) <= DELTA_COMM
        return c1 == c2

    def checkCollisions(self):
        """Create or update an avoidance circle for every predicted collision."""
        linked = self._linked
        for i in range(len(self.agents)):
            a1 = self.agents[i]
            if a1 in self.received_agents:
                continue
            if a1.is_escaping:
                continue
            for j in range(i + 1, len(self.agents)):
                a2 = self.agents[j]
                if not linked[i, j]:
                    continue
                if a2.is_escaping:
                    continue
                if (
                    a1.avoidance_circle
                    and a2.avoidance_circle
                    and a1.avoidance_circle == a2.avoidance_circle
                ):
                    continue
                if (
                    a1.at_target
                    and a2.at_target
                    and not a1.avoidance_circle
                    and not a2.avoidance_circle
                ):
                    continue
                if self.willCollide(a1, a2):
                    intersection = self.findIntersection(a1, a2)
                    if intersection is not None:
                        existing_circle = self.findExistingCircle(
                            intersection, (a1, a2)
                        )
                        if existing_circle:
                            self.updateCircleRadius(existing_circle)
                            a1.checkAndSetAvoidanceCircleDirectly(existing_circle)
                            a2.checkAndSetAvoidanceCircleDirectly(existing_circle)
                            self.received_agents.add(a1)
                            self.received_agents.add(a2)
                        else:
                            self.createAvoidanceCircle(intersection, a1, a2)
        self.received_agents.clear()

    def willCollide(self, a1, a2):
        """Estimate whether two agents collide within the horizon tau."""
        dist = euclidean_distance(a1.position, a2.position)
        time_horizon = self.tau
        collision_radius = a1.radius * SAFE_RATIO

        if dist < (SAFE_RATIO + 0.15) * a1.radius + (SAFE_RATIO + 0.15) * a2.radius:
            return True
        if (
            dist
            > (a1.max_speed + a2.max_speed) * time_horizon
            + collision_radius
            + a1.radius
            + a2.radius
        ):
            return False

        p1, p2 = a1.position, a2.position
        v1 = np.array([a1.velocity.x(), a1.velocity.y()])
        v2 = np.array([a2.velocity.x(), a2.velocity.y()])

        r = np.array([p2.x() - p1.x(), p2.y() - p1.y()])
        v = v2 - v1
        dist_now = np.linalg.norm(r)
        v_norm_sq = np.dot(v, v)

        if v_norm_sq < 1e-8:
            return dist_now < collision_radius

        t_star = -np.dot(r, v) / v_norm_sq
        if t_star < 0:
            return dist_now < collision_radius
        elif t_star > time_horizon:
            pos1_future = np.array([p1.x(), p1.y()]) + v1 * time_horizon
            pos2_future = np.array([p2.x(), p2.y()]) + v2 * time_horizon
            return np.linalg.norm(pos2_future - pos1_future) < collision_radius
        else:
            pos1_future = np.array([p1.x(), p1.y()]) + v1 * t_star
            pos2_future = np.array([p2.x(), p2.y()]) + v2 * t_star
            return np.linalg.norm(pos2_future - pos1_future) < collision_radius

    def findIntersection(self, a1, a2):
        """Midpoint between two agents."""
        x_m = 0.5 * (a1.position.x() + a2.position.x())
        y_m = 0.5 * (a1.position.y() + a2.position.y())
        return QPointF(x_m, y_m)

    # --- Avoidance circle management ---
    def findExistingCircle(self, point, seeds):
        """Nearby circle with at least one member reachable from a seed.

        Reachability is multi-hop, so a member beyond DELTA_COMM still counts
        as long as in-range robots relay. An empty circle never qualifies.
        """
        for c in self.avoidance_circles:
            if euclidean_distance(point, c.center) >= c.radius * 6.5:
                continue
            if not c.agents:
                continue
            if not any(
                self.canCommunicate(seed, member)
                for seed in seeds
                for member in c.agents
            ):
                continue
            return c
        return None

    def createAvoidanceCircle(self, initial_center, *agents):
        """Create an avoidance circle, placing its centre via the placement map."""
        num_agents = len(agents)
        radius = self.calculateRadius(num_agents)

        optimized_center = self.findOptimalCircleCenter(initial_center, num_agents)
        circle = AvoidanceCircle(optimized_center, radius)

        existing_circle = self.findExistingCircle(circle.center, agents)
        if existing_circle:
            circle = existing_circle

        if not self.isCircleValid(circle, num_agents):
            return None

        for agent in agents:
            self.received_agents.add(agent)

        if circle not in self.avoidance_circles:
            self.avoidance_circles.append(circle)
        for agent in agents:
            agent.checkAndSetAvoidanceCircleDirectly(circle)
        return circle

    def calculateRadius(self, n):
        return min(self.c_r + n * self.radius_increment, self.max_radius)

    def updateCircleRadius(self, circle):
        n = len(circle.agents)
        agents = circle.agents
        circle.radius = self.calculateRadius(n)
        circle.center = self.findOptimalCircleCenter(circle.center, n)

        existing_circle = self.findExistingCircle(circle.center, agents)
        if existing_circle:
            for agent in list(agents):
                agent.checkAndSetAvoidanceCircleDirectly(existing_circle)

    def isCircleValid(self, circle, num_agents):
        """Check via the placement map that the circle clears static obstacles.

        Rounds (not truncates) so the test lands on the very cell
        findOptimalCircleCenter validated; truncating would reject centres on
        the edge of the free region, where circles next to obstacles sit.
        """
        x = int(round(circle.center.x() * self.scale))
        y = int(round(circle.center.y() * self.scale))
        if not (0 <= y < self.sim_height and 0 <= x < self.sim_width):
            return False

        index = min(max(num_agents - 2, 0), 29)
        return self.placement_map[index, y, x] == 1

    def updateAvoidanceCircles(self):
        """Drop circles once every member has left; resize the rest."""
        remove_list = []
        for c in self.avoidance_circles:
            to_remove = [
                ag for ag in c.agents if ag.avoidance_circle != c or ag.is_escaping
            ]
            for ag in to_remove:
                c.agents.remove(ag)
            if len(c.agents) == 0:
                remove_list.append(c)
            else:
                self.updateCircleRadius(c)
                if len(c.agents) == 0:  
                    remove_list.append(c)

        for rc in remove_list:
            self.avoidance_circles.remove(rc)

    # --- CBF safe velocity ---
    def getCBFSafeVelocity(self, agent, desired_vel):
        """Safe velocity from the CBF-QP (delegated to the cbf module)."""
        return compute_cbf_safe_velocity(self, agent, desired_vel)
