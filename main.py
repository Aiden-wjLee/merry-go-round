"""Entry point: python main.py --instance <path to instance yaml>"""

import argparse
import os
import sys

from PyQt5.QtCore import QPointF
from PyQt5.QtWidgets import QApplication

from agent import Agent
from config import detect_env_type, load_config, scale_coordinates
from obstacles import CircObstacle, RectObstacle
from simulator import Simulator
from visualization import MainWindow

os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

DEFAULT_INSTANCE = "./instances/rect_maps/RectEnv15/agents60/RectEnv_15_60_0.yaml"


def build_simulator(config, env_type, radius, tau, env_scale, sim_scale):
    """Build the simulator, obstacles and agents from a config."""
    scale = sim_scale / env_scale
    sim = Simulator(
        sim_width=sim_scale,
        sim_height=sim_scale,
        tau=tau,
        agent_radius=radius,
        env_scale=env_scale,
    )

    isobs = env_type != "free"
    if isobs:
        for obs in config["obstacles"]:
            center = obs["center"]
            if env_type == "circle":
                sim.static_obstacles.append(
                    CircObstacle(center[0], center[1], obs["radius"])
                )
            elif env_type == "rect":
                width = obs["width"]
                height = obs["height"]
                x = center[0] - width / 2
                y = center[1] - height / 2
                sim.static_obstacles.append(RectObstacle(x, y, width, height))

    sim.initPlacementMap()

    for i in range(config["agentNum"]):
        start_point = config["startPoints"][i]
        goal_point = config["goalPoints"][i]
        agent = Agent(
            radius,
            scale,
            QPointF(start_point[0], start_point[1]),
            QPointF(goal_point[0], goal_point[1]),
            tau,
            isobs,
            name=f"R {i}",
        )
        sim.addAgent(agent)

    return sim


def main():
    parser = argparse.ArgumentParser(
        description="Multi-robot avoidance simulation on a benchmark instance"
    )
    parser.add_argument(
        "--instance",
        type=str,
        default=DEFAULT_INSTANCE,
        help="Path to the instance YAML file",
    )
    args = parser.parse_args()
    instance_path = args.instance
    env_type = detect_env_type(instance_path)

    radius = 0.2  # robot radius (m)
    tau = 0.5  # collision prediction horizon (s)
    env_scale = 16  # environment size (m)
    sim_scale = 600  # window size (px)

    config = load_config(instance_path)
    config = scale_coordinates(config, env_type, env_scale / 40)

    sim = build_simulator(config, env_type, radius, tau, env_scale, sim_scale)

    app = QApplication(sys.argv)
    main_window = MainWindow(sim, dt=0.05, instance_path=instance_path)
    main_window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
